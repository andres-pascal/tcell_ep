"""Build the Offline 4-Layer Evolutionary CD4+ Repertoire Ecology Atlas (`cd4_repertoire_atlas_v4.npz`).

Downloads authentic reviewed proteomes from UniProt REST API (one-time offline build, ~60-90s):
  - Layer 1: Human Swiss-Prot (`UP000005640`, reviewed=true, ~20,400 proteins) stratified into
             1A Ubiquitous/IgG/CD74, 1B mTEC/AIRE/FEZF2/Mimetic, 1C Vital-Organ TRA, 1D CTA
             using `data/curated/hpa_scrna_critical.tsv.gz`.
  - Layer 2: Human Endogenous Retroviruses (HERV Gag/Pro/Pol/Env from UniProt human ERV entries),
             split into 2A thymic-constitutive vs 2B inducible cancer/viral HERV-K/W/H/E.
  - Layer 3: Core Human Commensal Microbiome & Mycobiome (`Bacteroides`, `Faecalibacterium`,
             `E. coli K12`, `S. epidermidis`, `Candida albicans`, `Malassezia`).
  - Layer 4: Endemic Human Virome (HCoV-OC43/HKU1/229E/NL63, Influenza A/B, EBV, HCMV, HSV-1/2,
             RSV, Rhinovirus, Adenovirus) tagged with exact 6-bit virus-family bitmask.
  - Plus human-proteome 3-mer background log-odds rarity table (8,000 floats = 32 KB).

Output: `data/curated/cd4_repertoire_atlas_v4.npz` (<28 MB RAM uncompressed, ~10-12 MB on disk).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
RAW_PROT_DIR = CURATED_DIR / "proteomes_v4_cache"

from tcell_approach.tolerance.repertoire_atlas import (  # noqa: E402
    AA20,
    AA_TO_I,
    N_5MERS,
    VIRUS_FAMILY_BITS,
    compute_core_supertype_mask,
)

# Canonical AIRE / FEZF2 / thymic mimetic-cell / canonical autoantigen gene families (Layer 1B)
_MTEC_AIRE_GENES = {
    "INS", "GAD1", "GAD2", "PTPRN", "SLC30A8", "MBP", "MOG", "PLP1", "MAG", "CNPase",
    "COL2A1", "COL4A3", "CHRNA1", "TSHR", "TG", "TPO", "CYP21A2", "DES", "MYH6", "MYH7",
    "TTN", "TNNI3", "AQP4", "DSG1", "DSG3", "CD74", "IGHG1", "IGHG2", "IGHG3", "IGHG4",
    "IGKC", "IGLC1", "IGLC2", "AIRE", "FEZF2", "FOXP3", "HSPD1", "HSPA8", "HSPA1A",
}
_CTA_PREFIXES = ("MAGE", "CTAG", "SSX", "GAGE", "BAGE", "PAGE", "PRAME", "SYCP", "TEX", "SPANX", "NY-ESO")
_THYMIC_HERV_MARKERS = ("ERV3", "ERVFRD", "ERVW-1", "SYNCYTIN", "ERVH48", "ERVM", "ERVPABLB")

# Precompute fast lookup tables for vectorized 9-mer -> (5-mer index, supertype_mask)
_AA_LUT = np.full(128, -1, dtype=np.int8)
for _ch, _idx in AA_TO_I.items():
    _AA_LUT[ord(_ch)] = _idx

# Vectorized supertype anchor lookup: _SUP_P1[aa_i] = 8-bit mask of supertypes accepting aa_i at P1, etc.
from tcell_approach.tolerance.repertoire_atlas import _SUPERTYPE_ANCHORS  # noqa: E402

_SUP_P1 = np.zeros(20, dtype=np.uint8)
_SUP_P4 = np.zeros(20, dtype=np.uint8)
_SUP_P6 = np.zeros(20, dtype=np.uint8)
_SUP_P9 = np.zeros(20, dtype=np.uint8)
for _b, (_s1, _s4, _s6, _s9) in enumerate(_SUPERTYPE_ANCHORS):
    for _ch in _s1:
        _SUP_P1[AA_TO_I[_ch]] |= (1 << _b)
    for _ch in _s4:
        _SUP_P4[AA_TO_I[_ch]] |= (1 << _b)
    for _ch in _s6:
        _SUP_P6[AA_TO_I[_ch]] |= (1 << _b)
    for _ch in _s9:
        _SUP_P9[AA_TO_I[_ch]] |= (1 << _b)


def _extract_9mer_5mer_and_masks(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy extraction of anchor-permissive (5-mer idx, 8-bit supertype_mask) across all 9-mers."""
    if len(seq) < 9:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8)
    raw = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    arr = _AA_LUT[np.minimum(raw, 127)]
    n = len(arr) - 8
    if n <= 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8)

    # Check all 9 positions valid canonical AAs
    valid = (arr[:n] >= 0)
    for off in range(1, 9):
        valid &= (arr[off : off + n] >= 0)
    if not np.any(valid):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8)

    v_idx = np.nonzero(valid)[0]
    p1 = arr[v_idx]
    p2 = arr[v_idx + 1]
    p3 = arr[v_idx + 2]
    p4 = arr[v_idx + 3]
    p5 = arr[v_idx + 4]
    p6 = arr[v_idx + 5]
    p7 = arr[v_idx + 6]
    p8 = arr[v_idx + 7]
    p9 = arr[v_idx + 8]

    m1 = _SUP_P1[p1]
    m4 = _SUP_P4[p4]
    m6 = _SUP_P6[p6]
    m9 = _SUP_P9[p9]
    # Bitwise >=2 of (m4, m6, m9) AND m1!
    ge2 = (m4 & m6) | (m4 & m9) | (m6 & m9)
    mask = m1 & ge2
    keep = mask != 0
    if not np.any(keep):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8)

    f5 = (
        p2[keep].astype(np.int32) * 160000
        + p3[keep].astype(np.int32) * 8000
        + p5[keep].astype(np.int32) * 400
        + p7[keep].astype(np.int32) * 20
        + p8[keep].astype(np.int32)
    )
    return f5, mask[keep]


def _stream_uniprot_fasta(query: str, cache_name: str, max_size: int | None = None) -> Path:
    RAW_PROT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RAW_PROT_DIR / f"{cache_name}.fasta.gz"
    if out_p.exists() and out_p.stat().st_size > 200:
        return out_p
    q_enc = urllib.parse.quote(query)
    if max_size:
        url = f"https://rest.uniprot.org/uniprotkb/search?format=fasta&query={q_enc}&size={max_size}&compressed=true"
    else:
        url = f"https://rest.uniprot.org/uniprotkb/stream?format=fasta&query={q_enc}&compressed=true"
    req = urllib.request.Request(url, headers={"User-Agent": "tcell-approach-v4/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            # Ensure gzipped on disk
            if data[:2] != b"\x1f\x8b":
                data = gzip.compress(data)
            out_p.write_bytes(data)
            return out_p
        except Exception as exc:
            if attempt == 2:
                print(f"  [WARN] Failed to fetch {cache_name}: {exc}", flush=True)
                out_p.write_bytes(gzip.compress(b""))
                return out_p
            time.sleep(2.0 * (attempt + 1))
    return out_p


def _iter_fasta_gz(path: Path) -> Iterator[tuple[str, str]]:
    if not path.exists() or path.stat().st_size < 30:
        return
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        hdr = ""
        buf: list[str] = []
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if hdr and buf:
                    yield hdr, "".join(buf).upper()
                hdr = s[1:]
                buf = []
            else:
                buf.append(s)
        if hdr and buf:
            yield hdr, "".join(buf).upper()


def _extract_gene_from_header(hdr: str) -> str:
    m = re.search(r"\bGN=([A-Za-z0-9_\-]+)", hdr)
    return m.group(1).upper() if m else ""


def main() -> None:
    t0 = time.perf_counter()
    print("=== Building Offline 4-Layer CD4+ Evolutionary Repertoire Ecology Atlas ===", flush=True)

    # Load HPA scRNA vital-organ & ubiquitous expression map (20,151 human genes)
    hpa = pd.read_csv(CURATED_DIR / "hpa_scrna_critical.tsv.gz", sep="\t")
    hpa_p99: dict[str, float] = dict(zip(hpa["gene_symbol_upper"].astype(str), hpa["scrna_p99_critical"].astype(float)))
    hpa_med: dict[str, float] = dict(zip(hpa["gene_symbol_upper"].astype(str), hpa["scrna_median_all"].astype(float)))

    # --- LAYER 1: Full Human Swiss-Prot (UP000005640, reviewed=true) ---
    print("  [Layer 1] Fetching/loading Human Swiss-Prot (UP000005640, reviewed)...", flush=True)
    p_human = _stream_uniprot_fasta("(proteome:UP000005640) AND (reviewed:true)", "human_swissprot_up000005640")
    l1_sup = np.zeros(N_5MERS, dtype=np.uint8)
    l1_ubiq = np.zeros(N_5MERS, dtype=np.uint8)
    l1_mtec = np.zeros(N_5MERS, dtype=np.uint8)
    l1_vital = np.zeros(N_5MERS, dtype=np.uint8)
    counts_3mer = np.ones(8000, dtype=np.float64)  # Laplace smoothing

    n_prot_l1 = 0
    for hdr, seq in _iter_fasta_gz(p_human):
        n_prot_l1 += 1
        gene = _extract_gene_from_header(hdr)
        p99 = hpa_p99.get(gene, 0.0)
        med = hpa_med.get(gene, 0.0)
        is_cta = any(gene.startswith(px) for px in _CTA_PREFIXES) or ("CANCER/TESTIS" in hdr.upper())
        # Ultra-high-abundance circulating Ig constant domains & invariant chain CD74 (De Groot 2008 Tregitopes;
        # ~12 conserved constant-region chains -> <0.05% of 5-mer space, zero random foreign collisions!)
        is_ultra_circ_self = (
            gene.startswith(("IGHG", "IGHA", "IGHM", "IGKC", "IGLC"))
            and not gene.startswith(("IGHV", "IGKV", "IGLV"))
        ) or gene == "CD74"
        is_igg_or_ubiq = (med >= 10.0) or is_ultra_circ_self or gene.startswith(("IGH", "IGK", "IGL")) or gene in {"HSPA8", "HSPD1", "ACTB", "GAPDH", "EEF1A1"}
        is_mtec = (gene in _MTEC_AIRE_GENES) or is_ultra_circ_self or (not is_cta and not is_igg_or_ubiq and p99 >= 15.0 and med >= 1.0)
        v_code = int(min(255, round(math.log2(p99 + 1.0) * 16.0))) if (not is_cta and p99 >= 5.0) else 0

        # Accumulate 3-mer human background frequencies (fast vectorized)
        raw = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
        arr = _AA_LUT[np.minimum(raw, 127)]
        if len(arr) >= 3:
            v3 = (arr[:-2] >= 0) & (arr[1:-1] >= 0) & (arr[2:] >= 0)
            if np.any(v3):
                idx3 = arr[:-2][v3].astype(np.int32) * 400 + arr[1:-1][v3].astype(np.int32) * 20 + arr[2:][v3].astype(np.int32)
                np.add.at(counts_3mer, idx3, 1.0)

        if is_cta:
            continue  # Layer 1D: Immune-privileged CTA excluded from thymic deletion & vital-organ risk!

        f5, mask = _extract_9mer_5mer_and_masks(seq)
        if len(f5) == 0:
            continue
        np.bitwise_or.at(l1_sup, f5, mask)
        uniq_f5 = np.unique(f5)
        if is_igg_or_ubiq:
            inc_u = 24 if is_ultra_circ_self else 1
            l1_ubiq[uniq_f5] = np.minimum(255, l1_ubiq[uniq_f5].astype(np.uint16) + inc_u).astype(np.uint8)
        if is_mtec:
            inc_m = 8 if is_ultra_circ_self else 1
            l1_mtec[uniq_f5] = np.minimum(255, l1_mtec[uniq_f5].astype(np.uint16) + inc_m).astype(np.uint8)
        if v_code > 0:
            np.maximum.at(l1_vital, uniq_f5, np.uint8(v_code))

    # Human 3-mer log-odds rarity: -log2(p_obs / (1/8000)) -> positive means RARER than uniform (more foreign!)
    p_3mer = counts_3mer / np.sum(counts_3mer)
    human_3mer_log_rarity = (-np.log2(p_3mer * 8000.0)).astype(np.float32)
    print(
        f"  [Layer 1 DONE] {n_prot_l1:,} human proteins | active 5-mers={int(np.sum(l1_sup != 0)):,} "
        f"(1A ubiq={int(np.sum(l1_ubiq > 0)):,}, 1B mTEC={int(np.sum(l1_mtec > 0)):,}, 1C vital={int(np.sum(l1_vital >= 75)):,})",
        flush=True,
    )

    # --- LAYER 2: HERVs (2A thymic-constitutive vs 2B inducible cancer/viral) ---
    print("  [Layer 2] Fetching/loading Human Endogenous Retroviruses (HERVs)...", flush=True)
    p_herv = _stream_uniprot_fasta(
        '(organism_id:9606) AND (protein_name:"Endogenous retrovirus" OR gene:ERV* OR gene:HERV*)',
        "human_hervs_uniprot",
        max_size=500,
    )
    l2_sup_d = np.zeros(N_5MERS, dtype=np.uint8)
    l2_2a_d = np.zeros(N_5MERS, dtype=np.uint8)
    l2_2b_d = np.zeros(N_5MERS, dtype=np.uint8)
    n_herv = 0
    for hdr, seq in _iter_fasta_gz(p_herv):
        n_herv += 1
        hu = hdr.upper()
        is_thy = any(tok in hu for tok in _THYMIC_HERV_MARKERS)
        f5, mask = _extract_9mer_5mer_and_masks(seq)
        if len(f5) == 0:
            continue
        np.bitwise_or.at(l2_sup_d, f5, mask)
        uf = np.unique(f5)
        if is_thy:
            l2_2a_d[uf] = np.minimum(15, l2_2a_d[uf] + 1)
        else:
            l2_2b_d[uf] = np.minimum(15, l2_2b_d[uf] + 1)
    l2_keys = np.nonzero(l2_sup_d != 0)[0].astype(np.uint32)
    l2_sup = l2_sup_d[l2_keys]
    l2_thy_2a = l2_2a_d[l2_keys]
    l2_ind_2b = l2_2b_d[l2_keys]
    print(f"  [Layer 2 DONE] {n_herv:,} HERV ORFs | sparse 5-mers={len(l2_keys):,} (2A={int(np.sum(l2_thy_2a > 0)):,}, 2B={int(np.sum(l2_ind_2b > 0)):,})", flush=True)

    # --- LAYER 3: Core Human Commensal Microbiome & Mycobiome (3A gut pTreg, 3B myco Th17, 3C barrier) ---
    print("  [Layer 3] Fetching/loading Core Human Commensal Microbiome & Mycobiome...", flush=True)
    micro_specs = [
        # (cache_name, uniprot_query, slot: '3a'|'3b'|'3c', max_size)
        ("comm_bacteroides", "(proteome:UP000001414) AND (reviewed:true)", "3a", None),
        ("comm_faecalibacterium", "(organism_id:853) AND (length:[80 TO 1500])", "3a", 500),
        ("comm_bifidobacterium", "(organism_id:216816) AND (reviewed:true)", "3a", None),
        ("comm_clostridia_roseburia", "(organism_id:301301) AND (length:[80 TO 1500])", "3a", 400),
        ("comm_candida_albicans", "(proteome:UP000000559) AND (reviewed:true)", "3b", None),
        ("comm_malassezia", "(organism_id:76775) AND (length:[80 TO 1500])", "3b", 400),
        ("comm_ecoli_k12", "(proteome:UP000000625) AND (reviewed:true)", "3c", None),
        ("comm_staph_epi", "(organism_id:1282) AND (reviewed:true)", "3c", None),
        ("comm_strep_mitis", "(organism_id:28037) AND (length:[80 TO 1500])", "3c", 400),
    ]
    l3_sup = np.zeros(N_5MERS, dtype=np.uint8)
    l3_3a = np.zeros(N_5MERS, dtype=np.uint8)
    l3_3b = np.zeros(N_5MERS, dtype=np.uint8)
    l3_3c = np.zeros(N_5MERS, dtype=np.uint8)
    n_micro_prot = 0
    for cname, q, slot, msz in micro_specs:
        fp = _stream_uniprot_fasta(q, cname, max_size=msz)
        seen_in_genus = np.zeros(N_5MERS, dtype=bool)
        n_g = 0
        for _, seq in _iter_fasta_gz(fp):
            n_g += 1
            f5, mask = _extract_9mer_5mer_and_masks(seq)
            if len(f5) == 0:
                continue
            np.bitwise_or.at(l3_sup, f5, mask)
            seen_in_genus[f5] = True
        n_micro_prot += n_g
        hit_g = np.nonzero(seen_in_genus)[0]
        if slot == "3a":
            l3_3a[hit_g] = np.minimum(15, l3_3a[hit_g] + 1)
        elif slot == "3b":
            l3_3b[hit_g] = np.minimum(3, l3_3b[hit_g] + 1)
        else:
            l3_3c[hit_g] = np.minimum(3, l3_3c[hit_g] + 1)
    l3_eco_packed = (l3_3a & 0x0F) | ((l3_3b & 0x03) << 4) | ((l3_3c & 0x03) << 6)
    print(
        f"  [Layer 3 DONE] {n_micro_prot:,} commensal proteins | active 5-mers={int(np.sum(l3_sup != 0)):,} "
        f"(3A gut={int(np.sum(l3_3a > 0)):,}, 3B myco={int(np.sum(l3_3b > 0)):,}, 3C barrier={int(np.sum(l3_3c > 0)):,})",
        flush=True,
    )

    # --- LAYER 4: Endemic Human Virome / Childhood Exposome (with exact 6-bit virus-family mask!) ---
    print("  [Layer 4] Fetching/loading Endemic Human Virome (6 viral families)...", flush=True)
    vir_specs = [
        ("vir_hcov_oc43_hku1", "(organism_id:31631 OR organism_id:290028 OR organism_id:11137 OR organism_id:277944) AND (reviewed:true)", "coronavirus"),
        ("vir_influenza_ab", "(organism_id:211044 OR organism_id:518987) AND (reviewed:true)", "influenza"),
        ("vir_ebv_cmv_hsv", "(organism_id:10376 OR organism_id:10360 OR organism_id:10298) AND (reviewed:true)", "herpesvirus"),
        ("vir_rsv_measles", "(organism_id:11250 OR organism_id:11234) AND (reviewed:true)", "paramyxo_rsv"),
        ("vir_rhino_entero", "(organism_id:12130 OR organism_id:12080) AND (reviewed:true)", "picorna_rhino"),
        ("vir_adeno_bkv", "(organism_id:28285 OR organism_id:1891762) AND (reviewed:true)", "adeno_polyoma"),
    ]
    l4_sup_d = np.zeros(N_5MERS, dtype=np.uint8)
    l4_fam_d = np.zeros(N_5MERS, dtype=np.uint8)
    n_vir_prot = 0
    for cname, q, fam_name in vir_specs:
        fp = _stream_uniprot_fasta(q, cname, max_size=None)
        fbit = np.uint8(1 << VIRUS_FAMILY_BITS[fam_name])
        for _, seq in _iter_fasta_gz(fp):
            n_vir_prot += 1
            f5, mask = _extract_9mer_5mer_and_masks(seq)
            if len(f5) == 0:
                continue
            np.bitwise_or.at(l4_sup_d, f5, mask)
            l4_fam_d[f5] |= fbit
    l4_keys = np.nonzero(l4_sup_d != 0)[0].astype(np.uint32)
    l4_sup = l4_sup_d[l4_keys]
    l4_fam = l4_fam_d[l4_keys]
    print(f"  [Layer 4 DONE] {n_vir_prot:,} endemic viral proteins | sparse 5-mers={len(l4_keys):,}", flush=True)

    # Save compressed offline binary atlas
    out_npz = CURATED_DIR / "cd4_repertoire_atlas_v4.npz"
    np.savez_compressed(
        out_npz,
        l1_sup_mask=l1_sup,
        l1_ubiq_cnt=l1_ubiq,
        l1_mtec_cnt=l1_mtec,
        l1_vital_scrna=l1_vital,
        l2_keys=l2_keys,
        l2_sup_mask=l2_sup,
        l2_thy_2a=l2_thy_2a,
        l2_ind_2b=l2_ind_2b,
        l3_sup_mask=l3_sup,
        l3_eco_packed=l3_eco_packed,
        l4_keys=l4_keys,
        l4_sup_mask=l4_sup,
        l4_fam_mask=l4_fam,
        human_3mer_log_rarity=human_3mer_log_rarity,
    )
    ram_mb = (
        l1_sup.nbytes * 4 + l2_keys.nbytes + l2_sup.nbytes * 3
        + l3_sup.nbytes * 2 + l4_keys.nbytes + l4_sup.nbytes * 2
        + human_3mer_log_rarity.nbytes
    ) / (1024 * 1024)
    disk_mb = out_npz.stat().st_size / (1024 * 1024)
    sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
    meta = {
        "atlas_file": out_npz.name,
        "sha256": sha,
        "runtime_ram_mb": round(ram_mb, 2),
        "disk_mb": round(disk_mb, 2),
        "human_proteins": n_prot_l1,
        "herv_orfs": n_herv,
        "commensal_proteins": n_micro_prot,
        "virome_proteins": n_vir_prot,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (CURATED_DIR / "cd4_repertoire_atlas_v4_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== ATLAS BUILT -> {out_npz} (RAM={ram_mb:.2f} MB, Disk={disk_mb:.2f} MB, {meta['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
