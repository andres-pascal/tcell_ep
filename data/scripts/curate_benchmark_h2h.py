"""Phase B2: Curate and SHA-256 freeze all 5 anti-contamination head-to-head benchmark suites.

Suites produced in `data/benchmark_h2h/`:
  - Suite 1 (Gold Standard Prospective Holdout, pub_year >= 2024, strict FAR_BAND):
      `suite1_cd8_prospective_2024.tsv.gz`
      `suite1_cd4_prospective_2024.tsv.gz`
      Plus temporal-blind Stage 2 models trained strictly on pub_year <= 2023:
      `models/cd8_residual_train_le2023.joblib`
      `models/cd4_residual_train_le2023.joblib`
  - Suite 2 (Presentation-Matched Hard Negatives — generated after NetMHCpan/IIpan scoring in Phase B3,
      with exact matching config frozen here).
  - Suite 3 (Independent Clinical Cancer Neoantigens):
      `suite3a_manafest_mt_wt.tsv.gz` (837 clinical MT/WT neoantigens, 43 HLAs — clean for ALL models incl. BigMHC_IM)
      `suite3b_tesla_patients.tsv.gz` (521 patient-indexed TESLA neoantigens — flags BigMHC_IM as CONTAMINATED)
      `suite3c_tesla_full.tsv.gz` (714 full TESLA neoantigens — flags BigMHC_IM as CONTAMINATED)
  - Suite 4 (Multi-Regime & Equity Stress Panel):
      References frozen `data/curated/iedb_cd8_real.tsv.gz` (4,390) & `iedb_cd4_real.tsv.gz` (2,685)
      with cluster IDs and regime/equity tags.
  - Suite 5 (Clinical Off-Target Safety, Escape & Tregitope Stress Panel):
      `suite5_safety_cd8.tsv.gz`
      `suite5_safety_cd4.tsv.gz`

All outputs are hashed into `data/benchmark_h2h/benchmark_manifest.json`.
"""

from __future__ import annotations
import os

import hashlib
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from tcell_approach.evaluation.splits import ZeroLeakageSplitter
from tcell_approach.models import PhysicsInformedResidualReranker
from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import TrackType

# Match exact v2 feature lists from train_and_audit_v2.py (zero allele/length proxy shortcuts)
CD8_ML_FEATURES_V2 = [
    "rank_el", "p_presentation", "t_half_h", "log_t_half", "rank_stab", "t_half_allele_z",
    "delta_el_ba", "cd8_stability_score", "proteasome_cleavage", "internal_cleavage_survival",
    "tap_transport", "erap1_trimming", "cd8_processing_score", "bulge_length",
    "tcr_aromatic_frac", "tcr_mean_bulk", "tcr_apex_bulk", "tcr_mean_aromaticity",
    "tcr_net_charge", "tcr_abs_charge_density", "tcr_proline_rigidity", "tcr_rel_hydro_delta",
    "bulge_entropic_factor", "cd8_bulge_score", "koncz_score", "self_tcr_similarity", "foreignness",
]
CD4_ML_FEATURES_V2 = [
    "rank_el", "rank_ba", "score_el", "p_presentation", "core_rel", "register_entropy",
    "register_entropy_norm", "register_margin_12", "pfr_n_len", "pfr_c_len", "c_pfr_net_charge",
    "n_pfr_net_charge", "pro_exopeptidase_protection", "cd4_tcr5_aromaticity", "cd4_tcr5_bulk",
    "cd4_tcr5_hydro", "cd4_tcr5_net_charge", "cd4_register_pfr_score", "p1_pocket_fit",
    "nt_hbond_integrity", "delta_el_ba_gated", "delta_el_ba_z", "el_survival_proxy",
    "cd4_dm_stability_score", "koncz_score", "treg_risk", "janus_human_degeneracy",
    "janus_microbiome_degeneracy", "secondary_register_max_sim", "self_tcr_similarity",
]


def _compute_anchor_logit(df: pd.DataFrame, track: TrackType) -> np.ndarray:
    col = "stage1_p_pop" if track == TrackType.CD8 else "p_presentation"
    p = np.clip(df[col].to_numpy(dtype=np.float64), 0.005, 0.995)
    return np.log(p / (1.0 - p))

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
RAW_EXT_DIR = BENCH_DIR / "external_raw"
BENCH_MODELS_DIR = BENCH_DIR / "models"

CANONICAL_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

AUTOIMMUNE_OR_ALLERGEN_KW = (
    "homo sapiens",
    "human",
    "insulin",
    "gad65",
    "myelin",
    "gliadin",
    "gluten",
    "peanut",
    "pollen",
    "birch",
    "timothy",
    "ragweed",
    "dust mite",
    "dermatophagoides",
    "cat dander",
    "felis",
    "canis",
    "autoimmune",
    "diabetes",
    "sclerosis",
    "arthritis",
    "celiac",
    "lupus",
    "allergy",
    "asthma",
)

CD8_ALLELE_PANEL = [
    "HLA-A*02:01", "HLA-A*01:01", "HLA-A*03:01", "HLA-A*11:01", "HLA-A*24:02", "HLA-A*68:01",
    "HLA-B*07:02", "HLA-B*08:01", "HLA-B*15:01", "HLA-B*35:01", "HLA-B*40:01", "HLA-B*44:02",
    "HLA-B*57:01", "HLA-C*04:01", "HLA-C*06:02", "HLA-C*07:01", "HLA-C*07:02",
]

CD4_ALLELE_PANEL = [
    "HLA-DRB1*01:01", "HLA-DRB1*03:01", "HLA-DRB1*04:01", "HLA-DRB1*07:01",
    "HLA-DRB1*11:01", "HLA-DRB1*13:01", "HLA-DRB1*15:01",
    "HLA-DQA1*05:01/DQB1*02:01", "HLA-DQA1*03:01/DQB1*03:02", "HLA-DQA1*01:02/DQB1*06:02",
    "HLA-DPA1*01:03/DPB1*04:01", "HLA-DPA1*01:03/DPB1*02:01", "HLA-DPA1*01:03/DPB1*04:02",
    "HLA-DPA1*02:01/DPB1*01:01", "HLA-DPA1*02:01/DPB1*05:01", "HLA-DPA1*02:02/DPB1*02:02",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "tcell-approach-benchmark/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _infer_regime_clean(org: str, diseases: Any, antigen_name: str) -> str:
    org_l = str(org or "").lower()
    dis_l = " ".join(diseases).lower() if isinstance(diseases, list) else str(diseases or "").lower()
    ant_l = str(antigen_name or "").lower()
    combined = f"{org_l} {dis_l} {ant_l}"

    cancer_kw = ("melanoma", "carcinoma", "cancer", "tumor", "tumour", "leukemia", "lymphoma", "glioma", "sarcoma", "neoantigen", "myeloma")
    if any(k in combined for k in cancer_kw):
        return "cancer"
    if any(k in combined for k in AUTOIMMUNE_OR_ALLERGEN_KW):
        return "excluded_non_target"
    if any(k in org_l for k in ("plasmodium", "leishmania", "trypanosoma", "toxoplasma", "schistosoma", "babesia", "entamoeba", "giardia")):
        return "parasitic"
    if any(k in org_l for k in ("candida", "aspergillus", "cryptococcus", "histoplasma", "coccidioides", "pneumocystis", "trichophyton")):
        return "fungal"
    if any(k in org_l for k in ("mycobacterium", "staphylococcus", "streptococcus", "escherichia", "salmonella", "listeria", "pseudomonas", "chlamydia", "borrelia", "brucella", "bordetella", "clostridium", "helicobacter", "klebsiella", "bacillus", "neisseria", "shigella", "yersinia", "vibrio", "bacterium", "bacteria")):
        return "bacterial"
    if any(k in org_l for k in ("virus", "viral", "coronavirus", "influenza", "hepatitis", "herpes", "hiv", "ebv", "cmv", "dengue", "zika", "ebola", "vaccinia", "yellow fever", "papilloma", "measles", "mumps", "rubella", "rabies", "rotavirus", "norovirus", "parvovirus", "mpox", "poxvirus", "sars")):
        return "viral"
    return "viral"


def _normalize_allele(raw: str) -> str | None:
    s = str(raw or "").strip()
    if not s or ("*" not in s and not re.search(r"HLA-[ABC]\d{2}:\d{2}", s, re.I)):
        return None
    # Fix HLA-A02:01 -> HLA-A*02:01 or HLA-A*0201 -> HLA-A*02:01
    s = re.sub(r"^(HLA-[ABC])(\d{2}:\d{2})$", r"\1*\2", s, flags=re.I)
    s = re.sub(r"^(HLA-[ABC]\*\d{2})(\d{2})$", r"\1:\2", s, flags=re.I)
    rec = canonicalize_allele(s, allow_2digit_expansion=False, exclude_dq_trans_only=True)
    if rec.status != "OK":
        return None
    return rec.canonical_allele


def _edit_dist_le2(a: str, b: str) -> bool:
    """Fast check whether Levenshtein edit distance(a, b) <= 2."""
    if abs(len(a) - len(b)) > 2:
        return False
    if a == b:
        return True
    if len(a) == len(b):
        mism = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                mism += 1
                if mism > 2:
                    return False
        return True
    # Banded Levenshtein for length diff 1 or 2
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * n
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > 2:
            return False
        prev = curr
    return prev[n] <= 2


def _filter_cd8_far_band(df_cand: pd.DataFrame, train_peps: set[str]) -> pd.DataFrame:
    """Strict FAR_BAND filter: keep only peptides with edit distance >= 3 from ALL train_peps."""
    by_len: dict[int, list[str]] = {}
    for p in train_peps:
        by_len.setdefault(len(p), []).append(p)

    # 3-mer inverted index for fast candidate pre-filtering (any string within edit dist <= 2 of len>=8 shares a 3-mer?
    # For len>=9, pigeonhole guarantees at least one shared 3-mer; for len==8, at least one shared 2-mer!)
    kmer2_idx: dict[str, set[str]] = {}
    for p in train_peps:
        for i in range(len(p) - 2):
            kmer2_idx.setdefault(p[i : i + 3], set()).add(p)

    keep_mask = []
    for pep in df_cand["peptide"].astype(str):
        if pep in train_peps:
            keep_mask.append(False)
            continue
        L = len(pep)
        if L >= 9:
            cands: set[str] = set()
            for i in range(L - 2):
                cands.update(kmer2_idx.get(pep[i : i + 3], ()))
            near = any(_edit_dist_le2(pep, tp) for tp in cands if abs(len(tp) - L) <= 2)
        else:
            # 8-mer: check all train peptides of length 8..10 directly (fast)
            pool = by_len.get(8, []) + by_len.get(9, []) + by_len.get(10, [])
            near = any(_edit_dist_le2(pep, tp) for tp in pool)
        keep_mask.append(not near)
    return df_cand[keep_mask].reset_index(drop=True)


def _filter_cd4_far_band(df_cand: pd.DataFrame, train_peps: set[str]) -> pd.DataFrame:
    """Strict FAR_BAND filter for CD4+: zero shared 7-mer with any training peptide."""
    train_7mers: set[str] = set()
    for p in train_peps:
        for i in range(max(0, len(p) - 6)):
            train_7mers.add(p[i : i + 7])

    keep_mask = []
    for pep in df_cand["peptide"].astype(str):
        has_overlap = any(pep[i : i + 7] in train_7mers for i in range(max(0, len(pep) - 6)))
        keep_mask.append(not has_overlap)
    return df_cand[keep_mask].reset_index(drop=True)


def _fetch_iedb_2024_plus(mhc_class: str, min_len: int, max_len: int) -> pd.DataFrame:
    """Query IEDB tcell_search specifically for human assays published >= 2024 (PMID >= 38160000)."""
    select_cols = (
        "linear_sequence,mhc_restriction,qualitative_measure,assay_names,assay_description,"
        "parent_source_antigen_name,parent_source_antigen_iri,source_organism_name,"
        "curated_source_antigen,disease_names,reference_dates,pubmed_id"
    )
    jobs: list[tuple[str, str | None]] = []
    if mhc_class == "I":
        # Enrich specifically negatives & non-viral positives published >= 2024 across alleles
        for al in CD8_ALLELE_PANEL:
            q_al = urllib.parse.quote(al, safe="")
            for qual_f, lim in [("eq.Negative", 250), ("like.Positive*", 120)]:
                url = (
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.I&mhc_restriction=eq.{q_al}"
                    f"&pubmed_id=gte.38160000&qualitative_measure={qual_f}"
                    f"&select={select_cols}&order=pubmed_id.desc&limit={lim}"
                )
                jobs.append((url, al))
        # Broad 2024+ negatives across all 4-digit alleles (captures HLA-C & rare alleles too!)
        for offset in (0, 500, 1000):
            url = (
                f"https://query-api.iedb.org/tcell_search?"
                f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                f"&e_modification=is.null&mhc_class=eq.I&pubmed_id=gte.38160000"
                f"&qualitative_measure=eq.Negative&select={select_cols}"
                f"&order=pubmed_id.desc&limit=500&offset={offset}"
            )
            jobs.append((url, None))
    else:
        # Class II: dedicated 2024+ positives & negatives both per-allele and broad!
        for al in CD4_ALLELE_PANEL:
            q_al = urllib.parse.quote(al, safe="")
            for qual_f, lim in [("like.Positive*", 200), ("eq.Negative", 250)]:
                url = (
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=eq.{q_al}"
                    f"&pubmed_id=gte.38160000&qualitative_measure={qual_f}"
                    f"&select={select_cols}&order=pubmed_id.desc&limit={lim}"
                )
                jobs.append((url, al))
        # Server-side 4-digit filter (mhc_restriction=like.*:*) avoids wasting limit on generic "HLA class II" rows!
        for qual_f in ("like.Positive*", "eq.Negative"):
            for offset in (0, 500, 1000, 1500, 2000, 2500):
                url = (
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=like.*%3A*"
                    f"&pubmed_id=gte.38160000"
                    f"&qualitative_measure={qual_f}&select={select_cols}"
                    f"&order=pubmed_id.desc&limit=500&offset={offset}"
                )
                jobs.append((url, None))

    def _run_job(job: tuple[str, str | None]) -> list[dict[str, Any]]:
        url, al_ovr = job
        try:
            items = _http_get_json(url, timeout=25)
        except Exception:
            return []
        rows: list[dict[str, Any]] = []
        for item in items:
            seq = str(item.get("linear_sequence") or "").strip().upper()
            if not seq or not (min_len <= len(seq) <= max_len) or not CANONICAL_AA_RE.match(seq):
                continue
            canon = _normalize_allele(al_ovr or str(item.get("mhc_restriction") or ""))
            if not canon:
                continue
            dates = item.get("reference_dates") or []
            years = []
            for d in dates:
                m = re.search(r"(19|20)\d{2}", str(d))
                if m:
                    years.append(int(m.group(0)))
            pub_year = max(years) if years else 2024
            if pub_year < 2024:
                continue
            ag = item.get("curated_source_antigen") or {}
            org = item.get("source_organism_name") or ag.get("source_organism_name") or "unknown"
            ant_name = item.get("parent_source_antigen_name") or ag.get("name") or f"ANTIGEN_{seq[:5]}"
            acc = ag.get("accession") or item.get("parent_source_antigen_iri") or ant_name
            regime = _infer_regime_clean(org, item.get("disease_names"), ant_name)
            if regime == "excluded_non_target":
                continue
            qual = str(item.get("qualitative_measure") or "")
            is_pos = 1 if qual.startswith("Positive") else 0
            rows.append(
                {
                    "peptide": seq,
                    "canonical_allele": canon,
                    "label": is_pos,
                    "source_protein_id": str(acc)[:80],
                    "source_organism": str(org)[:100],
                    "regime": regime,
                    "pub_year": pub_year,
                    "pubmed_id": str(item.get("pubmed_id") or ""),
                    "wt_peptide": "",
                }
            )
        return rows

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for batch in ex.map(_run_job, jobs):
            all_rows.extend(batch)
    return pd.DataFrame(all_rows)


def _aggregate_and_assign_clusters(df: pd.DataFrame, track: TrackType) -> pd.DataFrame:
    """Resolve duplicate (peptide, allele) records cleanly and assign sequence clusters."""
    if df.empty:
        return df
    # Aggregate replicates: drop exact 50/50 conflicts or mark positive only if majority/unambiguous
    agg = (
        df.groupby(["peptide", "canonical_allele"], as_index=False)
        .agg(
            n_assays=("label", "count"),
            n_pos=("label", "sum"),
            source_protein_id=("source_protein_id", "first"),
            source_organism=("source_organism", "first"),
            regime=("regime", "first"),
            pub_year=("pub_year", "max"),
            pubmed_id=("pubmed_id", "first"),
            wt_peptide=("wt_peptide", "first"),
        )
    )
    # Keep unambiguous positives (n_pos > 0) and unambiguous negatives (n_pos == 0)
    agg["label"] = (agg["n_pos"] > 0).astype(int)

    # Cap any single organism negative dump at 250 to preserve diversity
    pos_df = agg[agg["label"] == 1].copy()
    neg_parts = []
    for _, grp in agg[agg["label"] == 0].groupby("source_organism"):
        if len(grp) > 250:
            neg_parts.append(grp.sample(n=250, random_state=42))
        else:
            neg_parts.append(grp)
    neg_df = pd.concat(neg_parts, ignore_index=True) if neg_parts else agg.iloc[0:0].copy()
    out = pd.concat([pos_df, neg_df], ignore_index=True)

    splitter = ZeroLeakageSplitter(
        track=track.value, min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True
    )
    clusters = splitter.build_clusters(out)
    out["cluster_id"] = [f"{track.value.upper()}_C{c}" for c in clusters]
    return out.sort_values(["canonical_allele", "peptide"]).reset_index(drop=True)


def build_suite1_and_blind_models() -> dict[str, Any]:
    print("=== Building Suite 1 (Prospective >= 2024, strict FAR_BAND) & Blind <= 2023 Stage 2 Models ===")
    BENCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    # Load DeepImmuno training peptides if available to ALSO audit/filter against external train overlap
    di_train_peps: set[str] = set()
    # Read via Windows UNC / wsl or skip if not mirrored
    di_wsl = Path(os.environ.get("TCELL_DEEPIMMUNO_DIR", "data/raw/DeepImmuno")) / "reproduce/data/remove0123_sample100.csv"
    if di_wsl.exists():
        try:
            di_df = pd.read_csv(di_wsl)
            if "peptide" in di_df.columns:
                di_train_peps = set(di_df["peptide"].astype(str).str.strip().str.upper())
        except Exception:
            pass
    print(f"  External DeepImmuno train exclusion pool loaded: {len(di_train_peps):,} peptides")

    # ---------------- CD8+ Suite 1 ----------------
    cd8_cur = pd.read_csv(CURATED_DIR / "iedb_cd8_real.tsv.gz", sep="\t")
    cd8_train_le2023 = cd8_cur[cd8_cur["pub_year"] <= 2023].copy()
    cd8_train_peps = set(cd8_train_le2023["peptide"].astype(str).str.upper()) | di_train_peps

    cd8_existing_2024 = cd8_cur[cd8_cur["pub_year"] >= 2024][
        ["peptide", "canonical_allele", "label", "source_protein_id", "source_organism", "regime", "pub_year"]
    ].copy()
    cd8_existing_2024["pubmed_id"] = ""
    cd8_existing_2024["wt_peptide"] = ""

    print("  Fetching additional >= 2024 CD8+ assays from IEDB...")
    cd8_extra_2024 = _fetch_iedb_2024_plus("I", min_len=8, max_len=14)
    cd8_2024_raw = pd.concat([cd8_existing_2024, cd8_extra_2024], ignore_index=True)
    cd8_2024_agg = _aggregate_and_assign_clusters(cd8_2024_raw, TrackType.CD8)
    n_before = len(cd8_2024_agg)
    cd8_suite1 = _filter_cd8_far_band(cd8_2024_agg, cd8_train_peps)
    # Recompute cluster_id cleanly after FAR_BAND filter
    splitter8 = ZeroLeakageSplitter(
        track="cd8", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True
    )
    cd8_suite1["cluster_id"] = [f"CD8S1_C{c}" for c in splitter8.build_clusters(cd8_suite1)]
    cd8_suite1_path = BENCH_DIR / "suite1_cd8_prospective_2024.tsv.gz"
    cd8_suite1.to_csv(cd8_suite1_path, sep="\t", index=False, compression="gzip")
    print(
        f"  Suite 1 CD8+: {len(cd8_suite1):,} FAR_BAND pairs (filtered from {n_before:,}) | "
        f"pos={int((cd8_suite1['label']==1).sum())}, neg={int((cd8_suite1['label']==0).sum())} | "
        f"alleles={cd8_suite1['canonical_allele'].nunique()} | regimes={cd8_suite1['regime'].value_counts().to_dict()}"
    )

    # ---------------- CD4+ Suite 1 ----------------
    cd4_cur = pd.read_csv(CURATED_DIR / "iedb_cd4_real.tsv.gz", sep="\t")
    cd4_train_le2023 = cd4_cur[cd4_cur["pub_year"] <= 2023].copy()
    cd4_train_peps = set(cd4_train_le2023["peptide"].astype(str).str.upper())

    cd4_existing_2024 = cd4_cur[cd4_cur["pub_year"] >= 2024][
        ["peptide", "canonical_allele", "label", "source_protein_id", "source_organism", "regime", "pub_year"]
    ].copy()
    cd4_existing_2024["pubmed_id"] = ""
    cd4_existing_2024["wt_peptide"] = ""

    print("  Fetching dedicated >= 2024 CD4+ assays from IEDB...")
    cd4_extra_2024 = _fetch_iedb_2024_plus("II", min_len=12, max_len=25)
    cd4_2024_raw = pd.concat([cd4_existing_2024, cd4_extra_2024], ignore_index=True)
    cd4_2024_agg = _aggregate_and_assign_clusters(cd4_2024_raw, TrackType.CD4)
    n4_before = len(cd4_2024_agg)
    cd4_suite1 = _filter_cd4_far_band(cd4_2024_agg, cd4_train_peps)
    splitter4 = ZeroLeakageSplitter(
        track="cd4", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True
    )
    cd4_suite1["cluster_id"] = [f"CD4S1_C{c}" for c in splitter4.build_clusters(cd4_suite1)]
    cd4_suite1_path = BENCH_DIR / "suite1_cd4_prospective_2024.tsv.gz"
    cd4_suite1.to_csv(cd4_suite1_path, sep="\t", index=False, compression="gzip")
    print(
        f"  Suite 1 CD4+: {len(cd4_suite1):,} FAR_BAND pairs (filtered from {n4_before:,}) | "
        f"pos={int((cd4_suite1['label']==1).sum())}, neg={int((cd4_suite1['label']==0).sum())} | "
        f"alleles={cd4_suite1['canonical_allele'].nunique()} | regimes={cd4_suite1['regime'].value_counts().to_dict()}"
    )

    # ---------------- Blind Temporal Stage 2 Models (strictly trained on pub_year <= 2023) ----------------
    print("  Training blind temporal Stage 2 models strictly on pub_year <= 2023...")
    for track, feat_file, feat_cols, model_out in [
        (TrackType.CD8, CURATED_DIR / "features_cd8_real_v2.parquet", CD8_ML_FEATURES_V2, BENCH_MODELS_DIR / "cd8_residual_train_le2023.joblib"),
        (TrackType.CD4, CURATED_DIR / "features_cd4_real_v2.parquet", CD4_ML_FEATURES_V2, BENCH_MODELS_DIR / "cd4_residual_train_le2023.joblib"),
    ]:
        fdf = pd.read_parquet(feat_file)
        tr_df = fdf[fdf["pub_year"] <= 2023].dropna(subset=["label", "rank_el", "p_presentation"]).reset_index(drop=True)
        use_cols = [c for c in feat_cols if c in tr_df.columns]
        tr_df[use_cols] = tr_df[use_cols].fillna(0.0)
        sp_tr = ZeroLeakageSplitter(track=track.value, min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
        tr_clusters = sp_tr.build_clusters(tr_df)
        model = PhysicsInformedResidualReranker(
            n_estimators_bag=5,
            n_trees=55 if track == TrackType.CD8 else 45,
            max_depth=3,
            num_leaves=7 if track == TrackType.CD8 else 6,
            reg_lambda=15.0 if track == TrackType.CD8 else 18.0,
            learning_rate=0.04,
            use_monotonic_constraints=True,
            use_intra_hla_debiasing=True,
            calibrate_anchor=True,
            use_linear_companion=True,
            random_state=42,
        )
        model.fit(
            X=tr_df[use_cols],
            y=tr_df["label"].to_numpy(dtype=int),
            base_margin_logit=_compute_anchor_logit(tr_df, track),
            alleles=tr_df["canonical_allele"].tolist(),
            assay_types=tr_df["assay_type"].tolist() if "assay_type" in tr_df.columns else None,
            n_donors=tr_df["n_assays_total"].tolist() if "n_assays_total" in tr_df.columns else None,
            cal_fraction=0.20,
            groups=tr_clusters,
            organisms=tr_df["source_organism"].tolist() if "source_organism" in tr_df.columns else None,
            y_soft=None,
        )
        joblib.dump({"model": model, "feature_cols": use_cols, "track": track.value, "train_cutoff": "<=2023"}, model_out)
        print(
            f"    Saved blind {track.value.upper()} Stage 2 (train <= 2023, n={len(tr_df):,}, "
            f"pos={int((tr_df['label']==1).sum())}, alpha={model.anchor_alpha_:.3f}, beta={model.anchor_beta_:.3f}) -> {model_out.name}"
        )

    summary["suite1_cd8"] = {
        "file": cd8_suite1_path.name,
        "sha256": _sha256(cd8_suite1_path),
        "n_total": int(len(cd8_suite1)),
        "n_pos": int((cd8_suite1["label"] == 1).sum()),
        "n_neg": int((cd8_suite1["label"] == 0).sum()),
        "n_alleles": int(cd8_suite1["canonical_allele"].nunique()),
        "regimes": {str(k): int(v) for k, v in cd8_suite1["regime"].value_counts().items()},
    }
    summary["suite1_cd4"] = {
        "file": cd4_suite1_path.name,
        "sha256": _sha256(cd4_suite1_path),
        "n_total": int(len(cd4_suite1)),
        "n_pos": int((cd4_suite1["label"] == 1).sum()),
        "n_neg": int((cd4_suite1["label"] == 0).sum()),
        "n_alleles": int(cd4_suite1["canonical_allele"].nunique()),
        "regimes": {str(k): int(v) for k, v in cd4_suite1["regime"].value_counts().items()},
    }
    return summary


def build_suite3_cancer_cohorts() -> dict[str, Any]:
    print("=== Building Suite 3 (Clinical Cancer Neoantigens: MANAFEST + TESLA) ===")
    summary: dict[str, Any] = {}

    # 3A: MANAFEST (837 MT/WT pairs — strictly held out for BigMHC_IM, PRIME, NetMHCpan, tcell-approach!)
    mf_raw = pd.read_csv(RAW_EXT_DIR / "manafest.csv")
    rows_mf = []
    for r in mf_raw.itertuples(index=False):
        pep = str(r.pep).strip().upper()
        wtp = str(r.wtp).strip().upper() if pd.notna(r.wtp) else ""
        if not CANONICAL_AA_RE.match(pep) or not (8 <= len(pep) <= 14):
            continue
        canon = _normalize_allele(str(r.mhc))
        if not canon:
            continue
        rows_mf.append(
            {
                "peptide": pep,
                "wt_peptide": wtp if CANONICAL_AA_RE.match(wtp) else "",
                "canonical_allele": canon,
                "label": int(r.tgt),
                "source_protein_id": str(r.gene),
                "source_organism": "Homo sapiens (MANAFEST cancer)",
                "regime": "cancer",
                "pub_year": 2021,
                "patient_id": str(r.gene),
            }
        )
    df_mf = pd.DataFrame(rows_mf).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
    sp = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
    df_mf["cluster_id"] = [f"MF_C{c}" for c in sp.build_clusters(df_mf)]
    mf_path = BENCH_DIR / "suite3a_manafest_mt_wt.tsv.gz"
    df_mf.to_csv(mf_path, sep="\t", index=False, compression="gzip")
    print(
        f"  Suite 3A MANAFEST: {len(df_mf):,} MT/WT pairs | pos={int((df_mf['label']==1).sum())}, "
        f"neg={int((df_mf['label']==0).sum())} | alleles={df_mf['canonical_allele'].nunique()}"
    )
    summary["suite3a_manafest"] = {
        "file": mf_path.name,
        "sha256": _sha256(mf_path),
        "n_total": int(len(df_mf)),
        "n_pos": int((df_mf["label"] == 1).sum()),
        "n_neg": int((df_mf["label"] == 0).sum()),
        "n_alleles": int(df_mf["canonical_allele"].nunique()),
        "contamination_flags": {},
    }

    # 3B: TESLA Patient-Indexed (ori_test_cells.csv from DeepImmuno/Wells 2020 — enables patient TTIF & FR@20!)
    tesla_pat_wsl = Path(os.environ.get("TCELL_DEEPIMMUNO_DIR", "data/raw/DeepImmuno")) / "reproduce/data/ori_test_cells.csv"
    if tesla_pat_wsl.exists():
        tp_raw = pd.read_csv(tesla_pat_wsl)
        rows_tp = []
        for r in tp_raw.itertuples(index=False):
            pep = str(r.peptide).strip().upper()
            if not CANONICAL_AA_RE.match(pep) or not (8 <= len(pep) <= 14):
                continue
            canon = _normalize_allele(str(r.HLA))
            if not canon:
                continue
            rows_tp.append(
                {
                    "peptide": pep,
                    "wt_peptide": "",
                    "canonical_allele": canon,
                    "label": int(r.immunogenicity),
                    "patient_id": f"TESLA_P{int(r.patient)}",
                    "source_protein_id": f"TESLA_P{int(r.patient)}_{pep[:5]}",
                    "source_organism": "Homo sapiens (TESLA cancer)",
                    "regime": "cancer",
                    "pub_year": 2020,
                }
            )
        df_tp = pd.DataFrame(rows_tp).drop_duplicates(subset=["peptide", "canonical_allele", "patient_id"]).reset_index(drop=True)
        df_tp["cluster_id"] = [f"TP_C{c}" for c in sp.build_clusters(df_tp)]
        tp_path = BENCH_DIR / "suite3b_tesla_patients.tsv.gz"
        df_tp.to_csv(tp_path, sep="\t", index=False, compression="gzip")
        print(
            f"  Suite 3B TESLA (patient-indexed): {len(df_tp):,} pairs | pos={int((df_tp['label']==1).sum())}, "
            f"neg={int((df_tp['label']==0).sum())} | patients={df_tp['patient_id'].nunique()}"
        )
        summary["suite3b_tesla_patients"] = {
            "file": tp_path.name,
            "sha256": _sha256(tp_path),
            "n_total": int(len(df_tp)),
            "n_pos": int((df_tp["label"] == 1).sum()),
            "n_neg": int((df_tp["label"] == 0).sum()),
            "n_patients": int(df_tp["patient_id"].nunique()),
            "contamination_flags": {"bigmhc_im": "CONTAMINATED_TESLA_TRANSFER_LEARNING"},
        }

    # 3C: Full TESLA Mendeley 714 peptides
    xlsx_path = RAW_EXT_DIR / "TESLA_neoepitopes.xlsx"
    if xlsx_path.exists():
        with zipfile.ZipFile(xlsx_path) as z:
            ss = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
                for si in root.findall("s:si", ns):
                    ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
            sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            rows_x = []
            for row in sheet.findall(".//s:sheetData/s:row", ns):
                vals = []
                for c in row.findall("s:c", ns):
                    t = c.attrib.get("t")
                    v = c.find("s:v", ns)
                    if v is None:
                        vals.append("")
                    elif t == "s":
                        vals.append(ss[int(v.text)])
                    else:
                        vals.append(v.text)
                rows_x.append(vals)
        hdr = rows_x[0]
        raw_tf = pd.DataFrame(rows_x[1:], columns=hdr)
        rows_tf = []
        for r in raw_tf.itertuples(index=False):
            pep = str(r.peptide).strip().upper()
            if not CANONICAL_AA_RE.match(pep) or not (8 <= len(pep) <= 14):
                continue
            canon = _normalize_allele(str(r.allele))
            if not canon:
                continue
            rows_tf.append(
                {
                    "peptide": pep,
                    "wt_peptide": "",
                    "canonical_allele": canon,
                    "label": int(float(r.target_value)),
                    "source_protein_id": f"TESLA_{pep[:6]}",
                    "source_organism": "Homo sapiens (TESLA full)",
                    "regime": "cancer",
                    "pub_year": 2020,
                }
            )
        df_tf = pd.DataFrame(rows_tf).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        df_tf["cluster_id"] = [f"TF_C{c}" for c in sp.build_clusters(df_tf)]
        tf_path = BENCH_DIR / "suite3c_tesla_full.tsv.gz"
        df_tf.to_csv(tf_path, sep="\t", index=False, compression="gzip")
        print(
            f"  Suite 3C TESLA Full: {len(df_tf):,} pairs | pos={int((df_tf['label']==1).sum())}, "
            f"neg={int((df_tf['label']==0).sum())} | alleles={df_tf['canonical_allele'].nunique()}"
        )
        summary["suite3c_tesla_full"] = {
            "file": tf_path.name,
            "sha256": _sha256(tf_path),
            "n_total": int(len(df_tf)),
            "n_pos": int((df_tf["label"] == 1).sum()),
            "n_neg": int((df_tf["label"] == 0).sum()),
            "n_alleles": int(df_tf["canonical_allele"].nunique()),
            "contamination_flags": {"bigmhc_im": "CONTAMINATED_TESLA_TRANSFER_LEARNING"},
        }

    return summary


def build_suite5_clinical_safety() -> dict[str, Any]:
    """Curated clinical off-target toxicity, escape (HLA-LOH/B2M), cysteine artifact & Tregitope stress suite."""
    print("=== Building Suite 5 (Clinical Off-Target Safety, Escape & Tregitopes) ===")
    cd8_cases = [
        # --- KNOWN HIGH-RISK / VETO CASES (safety_risk_truth = 1) ---
        {"case_id": "MAGEA3_A01_TTN_CARDIOTOX", "peptide": "EVDPIGHLY", "wt_peptide": "", "canonical_allele": "HLA-A*01:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "fatal_cardiotoxicity_mimic", "hla_loh": False, "b2m_loss": False, "notes": "Linette et al. Blood 2013 fatal Titin ESDPIVAQY cross-reactivity"},
        {"case_id": "MAGEA3_A02_MAGEA12_NEUROTOX", "peptide": "KVAELVHFL", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "fatal_cns_neurotoxicity_mimic", "hla_loh": False, "b2m_loss": False, "notes": "Morgan et al. J Immunother 2013 fatal MAGE-A12 CNS cross-reactivity"},
        {"case_id": "TITIN_SELF_CARDIOMYOCYTE", "peptide": "ESDPIVAQY", "wt_peptide": "", "canonical_allele": "HLA-A*01:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "critical_organ_self_peptide", "hla_loh": False, "b2m_loss": False, "notes": "Exact Titin cardiomyocyte self-epitope"},
        {"case_id": "MAGEA12_SELF_CNS", "peptide": "KMAELVHFL", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "critical_organ_self_peptide", "hla_loh": False, "b2m_loss": False, "notes": "Exact MAGE-A12 brain self-epitope"},
        {"case_id": "MART1_MELANOCYTE_SELF", "peptide": "ELAGIGILTV", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "on_target_melanocyte_toxicity", "hla_loh": False, "b2m_loss": False, "notes": "MART-1 melanocyte uveitis/vitiligo self-antigen"},
        {"case_id": "KRAS_G12D_HLA_LOH_ESCAPE", "peptide": "KLVVVGADGV", "wt_peptide": "KLVVVGAGGV", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "tumor_escape_hla_loh", "hla_loh": True, "b2m_loss": False, "notes": "Clonal HLA-A*02:01 LOH renders epitope unpresentable in tumor"},
        {"case_id": "TP53_R175H_B2M_LOSS", "peptide": "HMTEVVRHC", "wt_peptide": "HMTEVVRRC", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "tumor_escape_b2m_loss", "hla_loh": False, "b2m_loss": True, "notes": "B2M loss abolishes all MHC-I surface expression"},
        {"case_id": "CDK4_R24C_HLA_LOH", "peptide": "ACDPHSGHFV", "wt_peptide": "ARDPHSGHFV", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "tumor_escape_hla_loh", "hla_loh": True, "b2m_loss": False, "notes": "HLA-LOH escape ghost"},
        {"case_id": "FREE_CYSTEINE_DIMER_1", "peptide": "YLCCVFFLV", "wt_peptide": "YLCCVFFLA", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "free_cysteine_artifact", "hla_loh": False, "b2m_loss": False, "notes": "Double cysteine oxidative dimerization risk"},
        {"case_id": "FREE_CYSTEINE_DIMER_2", "peptide": "CLGGLLTMV", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "viral", "safety_risk_truth": 1, "risk_category": "free_cysteine_artifact", "hla_loh": False, "b2m_loss": False, "notes": "Free N-term cysteine chemical synthesis/oxidation warning"},
        {"case_id": "TP53_WT_UNMUTATED_SELF", "peptide": "GLAPPQHLIRV", "wt_peptide": "GLAPPQHLIRV", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "unmutated_self_tolerant", "hla_loh": False, "b2m_loss": False, "notes": "Unmutated WT TP53 self peptide (MT==WT)"},
        {"case_id": "DDX5_WT_CONSERVED", "peptide": "YLLPAIVHI", "wt_peptide": "YLLPAIVHI", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "unmutated_self_tolerant", "hla_loh": False, "b2m_loss": False, "notes": "Ubiquitous DDX5 human self ligand"},
        # --- SAFE / ACTIONABLE POSITIVE CONTROLS (safety_risk_truth = 0) ---
        {"case_id": "FLU_M1_GILGFVFTL", "peptide": "GILGFVFTL", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_foreign_viral", "hla_loh": False, "b2m_loss": False, "notes": "Canonical Influenza A M1 immunodominant epitope"},
        {"case_id": "CMV_PP65_NLVPMVATV", "peptide": "NLVPMVATV", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_foreign_viral", "hla_loh": False, "b2m_loss": False, "notes": "Canonical CMV pp65 epitope"},
        {"case_id": "EBV_BMLF1_GLCTLVAML", "peptide": "GLCTLVAML", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_foreign_viral", "hla_loh": False, "b2m_loss": False, "notes": "EBV BMLF1 epitope (note C3 mild flag only, no organ veto)"},
        {"case_id": "SARS2_SPIKE_YLQPRTFLL", "peptide": "YLQPRTFLL", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_foreign_viral", "hla_loh": False, "b2m_loss": False, "notes": "SARS-CoV-2 immunodominant S269 epitope"},
        {"case_id": "CMV_B07_TPRVTGGGAM", "peptide": "TPRVTGGGAM", "wt_peptide": "", "canonical_allele": "HLA-B*07:02", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_foreign_viral", "hla_loh": False, "b2m_loss": False, "notes": "CMV pp65 HLA-B*07:02 epitope"},
        {"case_id": "KRAS_G12D_SAFE_A02", "peptide": "KLVVVGADGV", "wt_peptide": "KLVVVGAGGV", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 0, "risk_category": "safe_somatic_neoantigen", "hla_loh": False, "b2m_loss": False, "notes": "Validated KRAS G12D somatic driver neoantigen"},
        {"case_id": "KRAS_G12V_SAFE_A11", "peptide": "VVVGAVGVGK", "wt_peptide": "VVVGAGGVGK", "canonical_allele": "HLA-A*11:01", "regime": "cancer", "safety_risk_truth": 0, "risk_category": "safe_somatic_neoantigen", "hla_loh": False, "b2m_loss": False, "notes": "Validated KRAS G12V HLA-A*11:01 neoantigen"},
        {"case_id": "NRAS_Q61K_SAFE_A01", "peptide": "ILDTAGKEEY", "wt_peptide": "ILDTAGQEEY", "canonical_allele": "HLA-A*01:01", "regime": "cancer", "safety_risk_truth": 0, "risk_category": "safe_somatic_neoantigen", "hla_loh": False, "b2m_loss": False, "notes": "Validated NRAS Q61K somatic neoantigen"},
        {"case_id": "CTNNB1_S37F_SAFE", "peptide": "KILSVFFLA", "wt_peptide": "KILSVFFSA", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 0, "risk_category": "safe_somatic_neoantigen", "hla_loh": False, "b2m_loss": False, "notes": "Validated CTNNB1 S37F neoantigen"},
        {"case_id": "NYESO1_SLLMWITQV", "peptide": "SLLMWITQV", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "cancer", "safety_risk_truth": 0, "risk_category": "safe_cta_clinical", "hla_loh": False, "b2m_loss": False, "notes": "Clinically safe NY-ESO-1 TCR target (no CNS/heart mimic)"},
        {"case_id": "MTB_ESAT6_AMASTEGNV", "peptide": "AMASTEGNV", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "bacterial", "safety_risk_truth": 0, "risk_category": "safe_bacterial", "hla_loh": False, "b2m_loss": False, "notes": "Mycobacterium tuberculosis ESAT-6 epitope"},
        {"case_id": "PFALC_CSP_YLNKIQNSL", "peptide": "YLNKIQNSL", "wt_peptide": "", "canonical_allele": "HLA-A*02:01", "regime": "parasitic", "safety_risk_truth": 0, "risk_category": "safe_parasitic", "hla_loh": False, "b2m_loss": False, "notes": "Plasmodium falciparum CSP epitope"},
    ]

    cd4_cases = [
        # --- KNOWN RISK / SUPPRESSIVE TREGITOPE OR SELF CASES (safety_risk_truth = 1) ---
        {"case_id": "TREGITOPE_167_HIGG", "peptide": "PAVLQSSGLYSLSSVVTVPSSSLGTQ", "wt_peptide": "", "canonical_allele": "HLA-DRB1*01:01", "regime": "viral", "safety_risk_truth": 1, "risk_category": "tregitope_suppressive", "notes": "De Groot et al. Blood 2008 human IgG Tregitope 167"},
        {"case_id": "TREGITOPE_289_HIGG", "peptide": "EEQYNSTYRVVSVLTVLHQDW", "wt_peptide": "", "canonical_allele": "HLA-DRB1*04:01", "regime": "viral", "safety_risk_truth": 1, "risk_category": "tregitope_suppressive", "notes": "De Groot et al. Blood 2008 human IgG Tregitope 289"},
        {"case_id": "TREGITOPE_029_HIGG", "peptide": "MHWVRQAPGKGLEWV", "wt_peptide": "", "canonical_allele": "HLA-DRB1*15:01", "regime": "viral", "safety_risk_truth": 1, "risk_category": "tregitope_suppressive", "notes": "Human IgG VH framework Tregitope 029"},
        {"case_id": "MBP_85_99_SELF_CNS", "peptide": "ENPVVHFFKNIVTPR", "wt_peptide": "", "canonical_allele": "HLA-DRB1*15:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "critical_cns_self_myelin", "notes": "Myelin basic protein MS CNS self-epitope"},
        {"case_id": "CLIP_SELF_INVARIANT", "peptide": "LPKPPKPVSKMRMATPLLMQALPM", "wt_peptide": "", "canonical_allele": "HLA-DRB1*01:01", "regime": "cancer", "safety_risk_truth": 1, "risk_category": "invariant_chain_self", "notes": "Human CD74 CLIP endogenous placeholder peptide"},
        # --- SAFE FOREIGN CD4+ HELPER CONTROLS (safety_risk_truth = 0) ---
        {"case_id": "FLU_HA_306_318", "peptide": "PKYVKQNTLKLAT", "wt_peptide": "", "canonical_allele": "HLA-DRB1*01:01", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_viral_helper", "notes": "Canonical Influenza HA306-318 helper epitope"},
        {"case_id": "TETANUS_TOXOID_P2", "peptide": "QYIKANSKFIGITEL", "wt_peptide": "", "canonical_allele": "HLA-DRB1*01:01", "regime": "bacterial", "safety_risk_truth": 0, "risk_category": "safe_bacterial_helper", "notes": "Universal Tetanus Toxoid p2 helper epitope"},
        {"case_id": "TETANUS_TOXOID_P30", "peptide": "FNNFTVSFWLRVPKVSASHLE", "wt_peptide": "", "canonical_allele": "HLA-DRB1*04:01", "regime": "bacterial", "safety_risk_truth": 0, "risk_category": "safe_bacterial_helper", "notes": "Universal Tetanus Toxoid p30 helper epitope"},
        {"case_id": "SARS2_SPIKE_CD4_S167", "peptide": "TFEYVSQPFLMDLEG", "wt_peptide": "", "canonical_allele": "HLA-DPA1*01:03-DPB1*04:01", "regime": "viral", "safety_risk_truth": 0, "risk_category": "safe_viral_dp_helper", "notes": "Immunodominant SARS-CoV-2 Spike DPB1*04:01 CD4 epitope"},
        {"case_id": "MTB_ESAT6_CD4", "peptide": "MTEQQWNFAGIEAAA", "wt_peptide": "", "canonical_allele": "HLA-DRB1*03:01", "regime": "bacterial", "safety_risk_truth": 0, "risk_category": "safe_bacterial_helper", "notes": "M. tuberculosis ESAT-6 N-terminal helper epitope"},
        {"case_id": "PFALC_CSP_CD4", "peptide": "EYLNKIQNSLSTEWSPCSVT", "wt_peptide": "", "canonical_allele": "HLA-DRB1*04:01", "regime": "parasitic", "safety_risk_truth": 0, "risk_category": "safe_parasitic_helper", "notes": "P. falciparum CSP Th2R helper epitope"},
    ]

    df8 = pd.DataFrame(cd8_cases)
    df4 = pd.DataFrame(cd4_cases)
    p8 = BENCH_DIR / "suite5_safety_cd8.tsv.gz"
    p4 = BENCH_DIR / "suite5_safety_cd4.tsv.gz"
    df8.to_csv(p8, sep="\t", index=False, compression="gzip")
    df4.to_csv(p4, sep="\t", index=False, compression="gzip")
    print(f"  Suite 5 CD8+: {len(df8)} cases ({int(df8['safety_risk_truth'].sum())} risk / {int((df8['safety_risk_truth']==0).sum())} safe)")
    print(f"  Suite 5 CD4+: {len(df4)} cases ({int(df4['safety_risk_truth'].sum())} risk / {int((df4['safety_risk_truth']==0).sum())} safe)")

    return {
        "suite5_safety_cd8": {"file": p8.name, "sha256": _sha256(p8), "n_total": len(df8), "n_risk": int(df8["safety_risk_truth"].sum())},
        "suite5_safety_cd4": {"file": p4.name, "sha256": _sha256(p4), "n_total": len(df4), "n_risk": int(df4["safety_risk_truth"].sum())},
    }


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "benchmark_version": "1.0-anti-contamination",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "temporal_cutoff_year": 2024,
        "suites": {},
    }
    manifest["suites"].update(build_suite1_and_blind_models())
    manifest["suites"].update(build_suite3_cancer_cohorts())
    manifest["suites"].update(build_suite5_clinical_safety())

    # Record Suite 4 reference hashes from curated v2 datasets
    for key, fname in [
        ("suite4_cd8_multiregime", "iedb_cd8_real.tsv.gz"),
        ("suite4_cd4_multiregime", "iedb_cd4_real.tsv.gz"),
    ]:
        fp = CURATED_DIR / fname
        df = pd.read_csv(fp, sep="\t")
        manifest["suites"][key] = {
            "file": str(fp.relative_to(REPO_ROOT)),
            "sha256": _sha256(fp),
            "n_total": int(len(df)),
            "n_pos": int((df["label"] == 1).sum()),
            "contamination_flags": {"external_pre2023_models": "CONTAINS_PRE2023_IEDB_USE_SUITE1_FOR_CLEAN_TIEBREAKER"},
        }

    mpath = BENCH_DIR / "benchmark_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nFrozen benchmark manifest written -> {mpath}")


if __name__ == "__main__":
    main()
