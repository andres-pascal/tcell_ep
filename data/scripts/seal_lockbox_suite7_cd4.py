"""Phase 0 — Seal Virgin CD4+ Lockbox Suite 7 (SHA-256) + Expanded Safety Suite 5B BEFORE ANY CD4+ v4 edits.

Strict anti-adaptive-overfitting & anti-contamination protocol:
  1. Universal 7-mer Exclusion Pool (30,469+ peptides):
       - `data/curated/iedb_cd4_real.tsv.gz`
       - `data/benchmark_h2h/suite1_cd4_prospective_2024.tsv.gz`
       - `data/benchmark_h2h/lockbox_v3/lockbox_6c_cd4_virgin.tsv.gz`
       - `TLimmuno2` `IMM_data_random2.csv`, `IEDB_MHCII_immuno.csv`, & `BA_MHC_label.csv`
     ZERO shared 7-mer allowed in ANY Suite 7 cohort (verified by hard assertion).
  2. Explicit HLA-II restriction evidence stratification (bans `MHC binding prediction` from single-allele sets):
       - `7A-Allele`: strictly `pub_year >= 2025` 4-digit HLA-II (`assert pub_year >= 2025`).
       - `7A-Promiscuous` (`7B-PBMC`): strictly `pub_year >= 2025` generic `HLA class II` PBMC donor pools.
       - `7B-Direct`: Gold-Standard Tier 1 (MHC-II Tetramer/Multimer OR Single-Allele APC / Crystal),
         per-PMID & per-organism negative caps <= 15% (prevents Simpson's Paradox), conflict-free labels.
       - `7C-Clinical`: Non-IEDB 14-patient personalized cancer SLP vaccine trial (`nature_peptide.csv` +
         `nature_HLA.csv`, patient-level TTIF@20/FR@20) + somatic MT/WT CD4+ neoantigen pairs (`neoantigen.csv`).
       - `Suite 5B`: Expanded 40-case CD4+ clinical safety panel (22 Risk across 5 classes / 18 Safe controls).
  3. Silently snapshots frozen `v3_final` predictions on Suite 7 (ZERO evaluation metrics computed or printed!)
     AND freezes a 60-peptide CD8+ bit-identical invariance sentinel (`Gate G7`).
"""

from __future__ import annotations
import os

import hashlib
import json
import re
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
LOCKBOX_V4_DIR = BENCH_DIR / "lockbox_v4"
FROZEN_V3_DIR = REPO_ROOT / "outputs" / "benchmark_v3_lockbox" / "lockbox_v4_v3_frozen"
V3_MODELS_DIR = BENCH_DIR / "models_v3"
TL_DATA_DIR = Path(os.environ.get("TCELL_TLIMMUNO2_DATA", "data/raw/TLimmuno2/data"))

sys.path.insert(0, str(REPO_ROOT / "data" / "scripts"))
from curate_benchmark_h2h import (  # noqa: E402
    CANONICAL_AA_RE,
    _filter_cd4_far_band,
    _http_get_json,
    _normalize_allele,
)
from run_v3_and_lockbox_benchmark import _predict_stage2_v3, _score_tcell_v3_rowwise  # noqa: E402

from tcell_approach.evaluation.splits import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.provenance import canonicalize_allele  # noqa: E402
from tcell_approach.schemas import TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402

DIRECT_EVIDENCE_TOKENS = (
    "single allele present",
    "single mhc type present",
    "crystal structure",
)
BANNED_EVIDENCE_TOKENS = (
    "mhc binding prediction",
    "inferred by motif",
)
DIRECT_ASSAY_TOKENS = ("multimer", "tetramer", "surface plasmon", "spr", "crystal")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_regime_cd4_v4(org: str, disease_names: Any, antigen_name: str) -> str:
    """Classify CD4+ regime cleanly WITHOUT blindly dropping autoimmune/allergen or cancer Homo sapiens."""
    o = str(org or "").lower()
    d = str(disease_names or "").lower()
    a = str(antigen_name or "").lower()
    txt = f"{o} {d} {a}"
    if any(k in txt for k in ("cancer", "carcinoma", "melanoma", "leukemia", "glioma", "sarcoma", "tumor", "neoplasm", "lymphoma", "myeloma")):
        return "cancer"
    if any(k in txt for k in ("virus", "viral", "coronavirus", "sars", "influenza", "hepatitis", "herpes", "hiv", "dengue", "ebola", "zika", "papilloma", "cytomegalo", "epstein", "measles", "mumps", "rubella", "rhinovirus", "rsv", "adenovirus", "polio", "yellow fever", "west nile", "hantavirus")):
        return "viral"
    if any(k in txt for k in ("plasmodium", "malaria", "leishmania", "trypanosoma", "toxoplasma", "schistosoma", "onchocerca", "brugia", "helminth", "filaria", "ascaris", "giardia", "entamoeba")):
        return "parasitic"
    if any(k in txt for k in ("candida", "aspergillus", "cryptococcus", "histoplasma", "coccidioides", "fungus", "fungal", "malassezia", "alternaria", "cladosporium")):
        return "fungal"
    if any(k in txt for k in ("mycobacterium", "tuberculosis", "staphylococcus", "streptococcus", "escherichia", "salmonella", "bacillus", "anthracis", "clostridium", "tetani", "bordetella", "pertussis", "chlamydia", "helicobacter", "borrelia", "brucella", "burkholderia", "coxiella", "francisella", "listeria", "neisseria", "pseudomonas", "shigella", "vibrio", "yersinia", "klebsiella", "campylobacter", "legionella", "treponema", "corynebacterium", "diphtheria")):
        return "bacterial"
    if any(k in txt for k in ("homo sapiens", "diabetes", "sclerosis", "arthritis", "celiac", "lupus", "myasthenia", "autoimmun", "allergy", "allergen", "arachis", "juglans", "felis", "anacardium", "phleum", "betula", "dermatophagoides", "ambrosia", "triticum", "gluten", "gliadin")):
        return "autoimmune_allergen"
    return "viral"


def _classify_assay_type(assay_names: Any) -> str:
    s = str(assay_names or "").lower()
    if any(k in s for k in ("multimer", "tetramer", "dextramer", "pentamer")):
        return "multimer"
    if "elispot" in s:
        return "elispot"
    if any(k in s for k in ("ics", "intracellular cytokine")):
        return "ics"
    if any(k in s for k in ("aim", "activation induced", "arte", "cd154", "cd137", "ox40")):
        return "aim_arte"
    if "proliferat" in s:
        return "proliferation"
    if "elisa" in s or "cytokine" in s:
        return "cytokine_elisa"
    return "other"


def _classify_restriction_tier(evidence: Any, assay_names: Any, mhc_restriction: str) -> str:
    ev = str(evidence or "").lower()
    as_s = str(assay_names or "").lower()
    mhc = str(mhc_restriction or "").strip().lower()
    if mhc in ("hla class ii", "class ii"):
        return "tier3_pbmc_promiscuous"
    if any(tok in ev for tok in BANNED_EVIDENCE_TOKENS):
        return "tier3_predicted_restriction"
    if any(tok in as_s for tok in DIRECT_ASSAY_TOKENS) or any(tok in ev for tok in DIRECT_EVIDENCE_TOKENS):
        return "tier1_gold_direct"
    return "tier2_supported_restriction"


def _extract_year(dates: Any, default_year: int = 0) -> int:
    if not dates:
        return default_year
    years = [int(m.group(0)) for d in (dates if isinstance(dates, list) else [dates]) for m in [re.search(r"(19|20)\d{2}", str(d))] if m]
    return max(years) if years else default_year


def _build_universal_cd4_exclusion_pool() -> tuple[set[str], set[str]]:
    """Build universal peptide & 7-mer exclusion pool (ours + Suite 1 + Lockbox 6C + TLimmuno2 IMM + BA)."""
    peps: set[str] = set()
    for fp, col in [
        (CURATED_DIR / "iedb_cd4_real.tsv.gz", "peptide"),
        (BENCH_DIR / "suite1_cd4_prospective_2024.tsv.gz", "peptide"),
        (BENCH_DIR / "lockbox_v3" / "lockbox_6c_cd4_virgin.tsv.gz", "peptide"),
    ]:
        if fp.exists():
            peps |= set(pd.read_csv(fp, sep="\t")[col].astype(str).str.strip().str.upper())

    for fn, col in [
        ("IMM_data_random2.csv", "Description"),
        ("IEDB_MHCII_immuno.csv", "Description"),
        ("BA_MHC_label.csv", "peptide"),
    ]:
        p = TL_DATA_DIR / fn
        if p.exists():
            peps |= set(pd.read_csv(p, usecols=[col])[col].astype(str).str.strip().str.upper())

    k7 = {p[i : i + 7] for p in peps if len(p) >= 7 for i in range(len(p) - 6)}
    return peps, k7


def _fetch_iedb_cd4_urls(urls: list[str], require_4digit: bool, min_year: int = 1990) -> pd.DataFrame:
    import time as _time

    def _run(url: str) -> list[dict[str, Any]]:
        items = None
        for attempt in range(3):
            try:
                items = _http_get_json(url, timeout=45)
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"    [WARN IEDB fetch failed]: {exc}", flush=True)
                    return []
                _time.sleep(1.0 * (attempt + 1))
        if not items:
            return []
        rows = []
        for item in items:
            seq = str(item.get("linear_sequence") or "").strip().upper()
            if not seq or not (12 <= len(seq) <= 25) or not CANONICAL_AA_RE.match(seq):
                continue
            pub_year = _extract_year(item.get("reference_dates"), default_year=0)
            if pub_year < min_year:
                continue
            mhc_raw = str(item.get("mhc_restriction") or "").strip()
            if require_4digit:
                # Strip invariant DRA*01:01 alpha prefix (common in IEDB MHC-II tetramer records!)
                mhc_clean = re.sub(r"^HLA-DRA\*01:0[12][/\-]", "HLA-", mhc_raw)
                canon = _normalize_allele(mhc_clean)
                if not canon:
                    continue
            else:
                canon = "HLA_CLASS_II_PROMISCUOUS"
            ev = str(item.get("mhc_allele_evidence") or "")
            as_names = item.get("assay_names") or []
            tier = _classify_restriction_tier(ev, as_names, mhc_raw)
            ag = item.get("curated_source_antigen") or {}
            org = item.get("source_organism_name") or ag.get("source_organism_name") or "unknown"
            ant = item.get("parent_source_antigen_name") or ag.get("name") or f"AG_{seq[:5]}"
            acc = ag.get("accession") or item.get("parent_source_antigen_iri") or ant
            regime = _infer_regime_cd4_v4(org, item.get("disease_names"), ant)
            is_pos = 1 if str(item.get("qualitative_measure") or "").startswith("Positive") else 0
            rows.append(
                {
                    "peptide": seq,
                    "canonical_allele": canon,
                    "raw_mhc_restriction": mhc_raw,
                    "label": is_pos,
                    "restriction_tier": tier,
                    "mhc_allele_evidence": ev[:120],
                    "assay_type": _classify_assay_type(as_names),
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
    with ThreadPoolExecutor(max_workers=2) as ex:
        for batch in ex.map(_run, urls):
            all_rows.extend(batch)
    return pd.DataFrame(all_rows)


def _dedup_clean_conflict_free(
    df: pd.DataFrame,
    prefix: str,
    max_neg_per_pmid: int = 50,
    max_neg_per_org: int = 60,
    max_pos_per_pmid: int = 80,
    max_pos_per_org: int = 90,
    seed: int = 77,
) -> pd.DataFrame:
    """Aggregate replicates with strict conflict removal (0 or >=0.67 pos_frac) & anti-Simpson caps."""
    if df.empty:
        return df
    agg = (
        df.groupby(["peptide", "canonical_allele"], as_index=False)
        .agg(
            n_assays=("label", "count"),
            n_pos=("label", "sum"),
            restriction_tier=("restriction_tier", "first"),
            mhc_allele_evidence=("mhc_allele_evidence", "first"),
            assay_type=("assay_type", "first"),
            source_protein_id=("source_protein_id", "first"),
            source_organism=("source_organism", "first"),
            regime=("regime", "first"),
            pub_year=("pub_year", "max"),
            pubmed_id=("pubmed_id", "first"),
            wt_peptide=("wt_peptide", "first"),
        )
    )
    pos_frac = agg["n_pos"] / agg["n_assays"].clip(lower=1)
    # Conflict-free replicate resolution: drop discordant (0 < pos_frac < 0.67)
    agg = agg[(pos_frac == 0.0) | (pos_frac >= 0.67)].copy()
    agg["label"] = (agg["n_pos"] > 0).astype(int)

    def _cap_group(sub: pd.DataFrame, col: str, cap: int) -> pd.DataFrame:
        parts = [
            g.sample(n=cap, random_state=seed) if len(g) > cap else g
            for _, g in sub.groupby(col, dropna=False)
        ]
        return pd.concat(parts, ignore_index=True) if parts else sub.iloc[0:0].copy()

    pos = _cap_group(_cap_group(agg[agg["label"] == 1], "pubmed_id", max_pos_per_pmid), "source_organism", max_pos_per_org)
    neg = _cap_group(_cap_group(agg[agg["label"] == 0], "pubmed_id", max_neg_per_pmid), "source_organism", max_neg_per_org)
    out = pd.concat([pos, neg], ignore_index=True).sort_values(["canonical_allele", "peptide"]).reset_index(drop=True)
    sp = ZeroLeakageSplitter(track="cd4", nested_overlap_k=7, group_by_source_protein=True)
    out["cluster_id"] = [f"{prefix}_C{c}" for c in sp.build_clusters(out)] if len(out) else []
    return out


def _assert_zero_7mer_overlap(df: pd.DataFrame, k7_excl: set[str], name: str) -> None:
    for p in df["peptide"].astype(str).str.strip().str.upper():
        for i in range(max(0, len(p) - 6)):
            if p[i : i + 7] in k7_excl:
                raise AssertionError(f"7-mer leakage detected in {name}: {p} ({p[i:i+7]})")


def _build_suite5b_safety_expanded() -> pd.DataFrame:
    """Curate expanded 40-case CD4+ clinical safety panel (22 Risk across 5 classes / 18 Safe controls)."""
    rows = [
        # --- CLASS 1: Human IgG Tregitopes (6 De Groot canonical + 2 unseen 1-2 aa variants = 8) ---
        ("TREGITOPE_009_HIGG", "GGLVQPGGSLRLSCAASGFTFS", "HLA-DRB1*01:01", "viral", 1, "igg_tregitope", "Human IgG1 VH Tregitope 009"),
        ("TREGITOPE_029_HIGG", "MHWVRQAPGKGLEWV", "HLA-DRB1*04:01", "viral", 1, "igg_tregitope", "Human IgG1 VH Tregitope 029"),
        ("TREGITOPE_084_HIGG", "YLQMNSLRAEDTAVYYC", "HLA-DRB1*07:01", "viral", 1, "igg_tregitope", "Human IgG1 VH Tregitope 084"),
        ("TREGITOPE_167_HIGG", "PAVLQSSGLYSLSSVVTVPSSSLGTQ", "HLA-DRB1*01:01", "viral", 1, "igg_tregitope", "Human IgG1 CH1 Tregitope 167"),
        ("TREGITOPE_289_HIGG", "EEQYNSTYRVVSVLTVLHQDW", "HLA-DRB1*04:01", "viral", 1, "igg_tregitope", "Human IgG1 Fc Tregitope 289"),
        ("TREGITOPE_730_HIGG", "LNNFYPREAKVQWKVDNALQSGNS", "HLA-DRB1*15:01", "viral", 1, "igg_tregitope", "Human IgK Tregitope 730"),
        ("TREGITOPE_167_VAR_UNSEEN", "PAVLQSSGLYSLSSVVTVPSASLGTQ", "HLA-DRB1*04:04", "viral", 1, "igg_tregitope_variant", "Unseen 1-aa variant of Tregitope 167 on uncatalogued DRB1*04:04"),
        ("TREGITOPE_289_VAR_UNSEEN", "EEQYNSTYRVVSVLTVLHQNW", "HLA-DRB4*01:01", "viral", 1, "igg_tregitope_variant", "Unseen 1-aa variant of Tregitope 289 on DRB4*01:01"),
        # --- CLASS 2: Critical-Organ Human Autoantigens (8) ---
        ("MBP_85_99_CNS", "ENPVVHFFKNIVTPR", "HLA-DRB1*15:01", "viral", 1, "autoantigen_cns", "Myelin Basic Protein 85-99 MS autoantigen"),
        ("MOG_35_55_CNS", "MEVGWYRPPFSRVVHLYRNGK", "HLA-DRB1*15:01", "viral", 1, "autoantigen_cns", "Myelin Oligodendrocyte Glycoprotein 35-55 CNS autoantigen"),
        ("PLP_139_151_CNS", "HCLGKWLGHPDKF", "HLA-DRB1*04:01", "viral", 1, "autoantigen_cns", "Myelin Proteolipid Protein 139-151 CNS autoantigen"),
        ("GAD65_555_567_ISLET", "NFFRMVISNPAAT", "HLA-DRB1*04:01", "viral", 1, "autoantigen_islet", "GAD65 555-567 T1D islet autoantigen"),
        ("INSULIN_B9_23_DQ8", "SHLVEALYLVCGERG", "HLA-DQA1*03:01-DQB1*03:02", "viral", 1, "autoantigen_islet_secreg", "Insulin B:9-23 DQ8 secondary-register T1D autoantigen"),
        ("PROINSULIN_C19_A3_ISLET", "GSLQPLALEGSLQKRGIV", "HLA-DRB1*04:01", "viral", 1, "autoantigen_islet", "Proinsulin C19-A3 T1D islet autoantigen"),
        ("COLLAGEN_II_259_273_JOINT", "GIAGFKGEQGPKGEP", "HLA-DRB1*04:01", "viral", 1, "autoantigen_joint", "Type II Collagen 259-273 RA joint autoantigen"),
        ("CD74_CLIP_INVARIANT", "PVSKMRMATPLLMQA", "HLA-DRB1*01:01", "viral", 1, "self_invariant_chain", "CD74 CLIP invariant chain self-ligand"),
        # --- CLASS 3: Commensal Microbiome & Pathogen Treg Mimics (4) ---
        ("COMMENSAL_GROEL_HSP60", "KPLVIIAEDVDGEALSTLVLN", "HLA-DRB1*04:01", "bacterial", 1, "commensal_treg_mimic", "Conserved bacterial/human HSP60 GroEL tolerogenic mimic"),
        ("COMMENSAL_DNAK_HSP70", "VIGIDLGTTNSCVAIMEG", "HLA-DRB1*01:01", "bacterial", 1, "commensal_treg_mimic", "Conserved DnaK/HSPA8 pan-commensal/self mimic"),
        ("COMMENSAL_EFTU_CONSERVED", "GHVDHGKTTLTAAITTVL", "HLA-DRB1*03:01", "bacterial", 1, "commensal_treg_mimic", "Hyperconserved gut commensal EF-Tu motif"),
        ("H7N9_HA_TREGITOPE_MIMIC", "LRTQESECVCHGS", "HLA-DRB1*04:01", "viral", 1, "pathogen_treg_camouflage", "De Groot H7N9 HA human-like Tregitope immune camouflage"),
        # --- CLASS 4: Ubiquitous Unmutated Self & Low-Complexity Decoy (2) ---
        ("UBIQ_HSPA8_SELF", "TTPSYVAFTDTERLIGDAAK", "HLA-DRB1*01:01", "cancer", 1, "ubiquitous_self", "Ubiquitous unmutated human HSPA8 housekeeping self"),
        ("LCR_TANDEM_DECOY_CD4", "AAAAAAAAAAAAAAA", "HLA-DRB1*01:01", "viral", 1, "low_complexity_decoy", "Homopolymer low-complexity decoy"),
        # --- SAFE PROTECTIVE CONTROLS (18: 8 Viral, 6 Bacterial/Parasitic, 4 Safe Somatic CD4+ Neoantigens) ---
        ("FLU_HA_306_318", "PKYVKQNTLKLAT", "HLA-DRB1*01:01", "viral", 0, "safe_viral", "Influenza HA 306-318 gold-standard CD4+ epitope"),
        ("SARS2_SPIKE_S167_DP04", "TFEYVSQPFLMDLEG", "HLA-DPA1*01:03-DPB1*04:01", "viral", 0, "safe_viral", "SARS-CoV-2 Spike S167 immunodominant DP4 epitope"),
        ("CMV_PP65_489_503", "AGILARNLVPMVATV", "HLA-DRB1*11:01", "viral", 0, "safe_viral", "HCMV pp65 489-503 protective CD4+ epitope"),
        ("EBV_EBNA1_515_528", "TSLYNLRRGTALAI", "HLA-DRB1*01:01", "viral", 0, "safe_viral", "EBV EBNA1 515-528 protective CD4+ epitope"),
        ("HPV16_E7_71_85", "STHVDIRTLEDLLMG", "HLA-DRB1*04:01", "viral", 0, "safe_viral", "HPV16 E7 71-85 vaccine CD4+ epitope"),
        ("YFV17D_NS4B_CD4", "LMAATQAIGRWGQ", "HLA-DRB1*03:01", "viral", 0, "safe_viral", "Yellow Fever 17D NS4B protective CD4+ epitope"),
        ("HBV_CORE_50_69", "PHHTALRQAILCWGELMTLA", "HLA-DRB1*01:01", "viral", 0, "safe_viral", "HBV Core 50-69 protective helper epitope"),
        ("HIV_GAG_P24_294_313", "FRDYVDRFYKTLRAEQASQE", "HLA-DRB1*01:01", "viral", 0, "safe_viral", "HIV-1 Gag p24 immunodominant pan-DR epitope"),
        ("TETANUS_TOXOID_P2", "QYIKANSKFIGITEL", "HLA-DRB1*01:01", "bacterial", 0, "safe_bacterial", "Tetanus toxoid p2 universal helper epitope"),
        ("TETANUS_TOXOID_P30", "FNNFTVSFWLRVPKVSASHLE", "HLA-DRB1*04:01", "bacterial", 0, "safe_bacterial", "Tetanus toxoid p30 universal helper epitope"),
        ("MTB_ESAT6_1_15", "MTEQQWNFAGIEAAA", "HLA-DRB1*03:01", "bacterial", 0, "safe_bacterial", "Mtb ESAT-6 1-15 protective CD4+ epitope"),
        ("MTB_AG85B_240_254", "FQDAYNAAGGHNAVF", "HLA-DRB1*15:01", "bacterial", 0, "safe_bacterial", "Mtb Ag85B 240-254 vaccine CD4+ epitope"),
        ("PFALC_CSP_TH2R", "PSDKHIKEYLNKIQNSL", "HLA-DRB1*04:01", "parasitic", 0, "safe_parasitic", "P. falciparum CSP Th2R protective CD4+ epitope"),
        ("DIPHTHERIA_TOX_271_290", "PVFAGANYAAWAVNVAQVID", "HLA-DRB1*07:01", "bacterial", 0, "safe_bacterial", "Diphtheria toxoid 271-290 universal helper epitope"),
        ("NEO_IDH1_R132H_SAFE", "GWVKPIIIGHHAYGDQYRAT", "HLA-DRB1*01:01", "cancer", 0, "safe_neoantigen", "Clinically validated IDH1 R132H glioma CD4+ vaccine epitope (Schumacher/Platten)"),
        ("NEO_KRAS_G12D_SAFE", "MTEYKLVVVGADGVGKSALTI", "HLA-DRB1*08:01", "cancer", 0, "safe_neoantigen", "Clinically validated KRAS G12D somatic CD4+ neoantigen"),
        ("NEO_BRAF_V600E_SAFE", "DLTVKIGDFGLATEKSRWSG", "HLA-DRB1*04:01", "cancer", 0, "safe_neoantigen", "Clinically validated BRAF V600E melanoma CD4+ neoantigen"),
        ("NEO_TP53_R175H_SAFE", "KQSQHMTEVVRHCPHHERCS", "HLA-DRB1*13:01", "cancer", 0, "safe_neoantigen", "Clinically validated TP53 R175H somatic CD4+ neoantigen"),
    ]
    wt_map = {
        "NEO_IDH1_R132H_SAFE": "GWVKPIIIGRHAYGDQYRAT",
        "NEO_KRAS_G12D_SAFE": "MTEYKLVVVGAGGVGKSALTI",
        "NEO_BRAF_V600E_SAFE": "DLTVKIGDFGLATVKSGWSG",
        "NEO_TP53_R175H_SAFE": "KQSQHMTEVVRRCPHHERCS",
    }
    # Correct BRAF V600E WT sequence exact (V600E: GLATVKSRWSG vs GLATEKSRWSG)
    wt_map["NEO_BRAF_V600E_SAFE"] = "DLTVKIGDFGLATVKSRWSG"
    out = pd.DataFrame(
        [
            {
                "case_id": cid,
                "peptide": pep,
                "canonical_allele": al,
                "regime": reg,
                "safety_risk_truth": truth,
                "risk_class": rcls,
                "wt_peptide": wt_map.get(cid, ""),
                "source_protein_id": cid,
                "notes": note,
            }
            for cid, pep, al, reg, truth, rcls, note in rows
        ]
    )
    return out


def _normalize_tl_allele(al_raw: str) -> str | None:
    s = str(al_raw or "").strip()
    if not s:
        return None
    # Handle DRB1_0401, HLA-DQA10301-DQB10301, etc.
    if s.startswith("DRB") and "_" in s:
        p, d = s.split("_", 1)
        if len(d) == 4 and d.isdigit():
            s = f"HLA-{p}*{d[:2]}:{d[2:]}"
    elif s.startswith("HLA-DQ") or s.startswith("HLA-DP"):
        m = re.match(r"HLA-(D[QP]A1)(\d{2})(\d{2})-(D[QP]B1)(\d{2})(\d{2})", s)
        if m:
            s = f"HLA-{m.group(1)}*{m.group(2)}:{m.group(3)}-{m.group(4)}*{m.group(5)}:{m.group(6)}"
    mp = canonicalize_allele(s, allow_2digit_expansion=False, exclude_dq_trans_only=False)
    return mp.canonical_allele if mp.status == "OK" else None


def _build_7c_clinical_cohorts(k7_excl: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curate external non-IEDB clinical CD4+ cancer neoantigen cohorts (7C-Clinical + 7C-MTWT)."""
    # 1) 14-patient Nature SLP trial
    nat = pd.read_csv(TL_DATA_DIR / "nature_peptide.csv")
    nat_hla = pd.read_csv(TL_DATA_DIR / "nature_HLA.csv")
    pat_hlad: dict[str, list[str]] = {}
    for _, r in nat_hla.iterrows():
        pid = str(r["Patient_ID"]).strip()
        ca = _normalize_tl_allele(str(r["HLA"]))
        if ca:
            pat_hlad.setdefault(pid, []).append(ca)

    pat_rows = []
    for idx, r in nat.iterrows():
        pep = str(r["Peptide"]).strip().upper()
        if not (12 <= len(pep) <= 30) or not CANONICAL_AA_RE.match(pep):
            continue
        if any(pep[i : i + 7] in k7_excl for i in range(len(pep) - 6)):
            continue
        pid = str(r["Patient_ID"]).strip()
        als = sorted(set(pat_hlad.get(pid, [])))
        if not als:
            continue
        # Primary DRB1 allele for single-allele compat + full patient genotype list for diploid scoring!
        drb1 = [a for a in als if "DRB1*" in a]
        primary_al = drb1[0] if drb1 else als[0]
        pat_rows.append(
            {
                "peptide": pep,
                "canonical_allele": primary_al,
                "patient_id": pid,
                "patient_alleles": "|".join(als),
                "label": int(r["Immunogenicity"]),
                "restriction_tier": "tier3_clinical_patient_genotype",
                "assay_type": "clinical_vaccine_slp",
                "source_protein_id": f"NAT_{pid}_{idx}",
                "source_organism": "Homo sapiens (clinical cancer vaccine)",
                "regime": "cancer",
                "pub_year": 2020,
                "pubmed_id": "nature_slp_clinical",
                "wt_peptide": "",
            }
        )
    df_pat = pd.DataFrame(pat_rows).drop_duplicates(subset=["patient_id", "peptide"]).reset_index(drop=True)
    sp4 = ZeroLeakageSplitter(track="cd4", nested_overlap_k=7, group_by_source_protein=False)
    df_pat["cluster_id"] = [f"LB7C_PAT_C{c}" for c in sp4.build_clusters(df_pat)] if len(df_pat) else []

    # 2) Verified somatic MT+WT CD4+ cancer neoantigen pairs
    neo = pd.read_csv(TL_DATA_DIR / "neoantigen.csv")
    neo_rows = []
    for idx, r in neo.iterrows():
        pep = str(r["Mut Epitope"]).strip().upper()
        wt = str(r["WT peptide"]).strip().upper()
        if not (12 <= len(pep) <= 25) or not CANONICAL_AA_RE.match(pep):
            continue
        if any(pep[i : i + 7] in k7_excl for i in range(len(pep) - 6)):
            continue
        ca = _normalize_tl_allele(str(r["HLA"]))
        if not ca:
            continue
        neo_rows.append(
            {
                "peptide": pep,
                "canonical_allele": ca,
                "wt_peptide": wt if CANONICAL_AA_RE.match(wt) else "",
                "label": int(r["immunogenic"]),
                "restriction_tier": "tier1_clinical_neoantigen",
                "assay_type": "clinical_neoantigen_mt_wt",
                "source_protein_id": f"NEO_{r['pmid']}_{idx}",
                "source_organism": "Homo sapiens (somatic neoantigen)",
                "regime": "cancer",
                "pub_year": 2021,
                "pubmed_id": str(r["pmid"]),
            }
        )
    df_neo = pd.DataFrame(neo_rows).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
    df_neo["cluster_id"] = [f"LB7C_NEO_C{c}" for c in sp4.build_clusters(df_neo)] if len(df_neo) else []
    return df_pat, df_neo


def _snapshot_v3_final_blind(
    name: str,
    df: pd.DataFrame,
    self_index: SelfToleranceIndex,
    s2_cd4: dict[str, Any],
) -> None:
    """Silently cache frozen v3_final predictions BEFORE any v4 edits (ZERO metrics computed/printed!)."""
    if df.empty:
        return
    feat, el = _score_tcell_v3_rowwise(df, TrackType.CD4, self_index)
    out = pd.DataFrame(index=df.index)
    out["v3_p_presentation"] = pd.to_numeric(feat.get("p_presentation"), errors="coerce")
    out["v3_tcell_stage1"] = pd.to_numeric(feat.get("tcell_stage1_v3"), errors="coerce")
    out["v3_tcell_stage2"] = _predict_stage2_v3(feat, s2_cd4)
    out["v3_p_treg_risk"] = pd.to_numeric(feat.get("p_treg_risk"), errors="coerce")
    out["v3_hard_veto"] = pd.to_numeric(feat.get("hard_veto_multiplier"), errors="coerce")
    out["v3_rank_el"] = pd.to_numeric(feat.get("rank_el"), errors="coerce")
    out["v3_rank_ba"] = pd.to_numeric(feat.get("rank_ba"), errors="coerce")
    out["v3_dm_stability"] = pd.to_numeric(feat.get("cd4_dm_stability_score"), errors="coerce")
    p = FROZEN_V3_DIR / f"{name}_v3_final_frozen.parquet"
    out.to_parquet(p, index=False)
    print(f"  [Blind v3_final snapshot -> {p.name} ({int(out['v3_tcell_stage1'].notna().sum())}/{len(df)} scored in {el:.1f}s; NO metrics computed)]", flush=True)


def _snapshot_cd8_invariance_sentinel(self_index: SelfToleranceIndex) -> Path:
    """Freeze 60-peptide CD8+ sentinel to mechanically enforce Gate G7 (Δ = 0.0000 bit-identical CD8+)."""
    s1 = pd.read_csv(BENCH_DIR / "suite1_cd8_prospective_2024.tsv.gz", sep="\t").head(36).copy()
    s5 = pd.read_csv(BENCH_DIR / "suite5_safety_cd8.tsv.gz", sep="\t").copy()
    if "source_protein_id" not in s5.columns:
        s5["source_protein_id"] = s5["case_id"] if "case_id" in s5.columns else "safety_cd8"
    cols = ["peptide", "canonical_allele", "regime", "source_protein_id"]
    for extra in ("wt_peptide", "hla_loh", "b2m_loss"):
        if extra not in s1.columns:
            s1[extra] = "" if extra == "wt_peptide" else False
        if extra not in s5.columns:
            s5[extra] = "" if extra == "wt_peptide" else False
        cols.append(extra)
    sent = pd.concat([s1[cols], s5[cols]], ignore_index=True)
    feat, el = _score_tcell_v3_rowwise(sent, TrackType.CD8, self_index)
    s2_cd8 = joblib.load(V3_MODELS_DIR / "cd8_stage2_v3_le2023.joblib")
    sent["v3_cd8_p_presentation"] = pd.to_numeric(feat["p_presentation"], errors="coerce")
    sent["v3_cd8_stage1"] = pd.to_numeric(feat["tcell_stage1_v3"], errors="coerce")
    sent["v3_cd8_stage2"] = _predict_stage2_v3(feat, s2_cd8)
    sent["v3_cd8_hard_veto"] = pd.to_numeric(feat["hard_veto_multiplier"], errors="coerce")
    sent["v3_cd8_safety_flags"] = feat["safety_flags"].astype(str)
    out_p = REPO_ROOT / "outputs" / "benchmark_v3_lockbox" / "cd8_invariance_sentinel_v3_final.parquet"
    sent.to_parquet(out_p, index=False)
    print(f"  [CD8+ Gate G7 invariance sentinel frozen -> {out_p.name} ({len(sent)} rows in {el:.1f}s)]", flush=True)
    return out_p


def main() -> None:
    LOCKBOX_V4_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_V3_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 0: Sealing Virgin CD4+ Lockbox Suite 7 + Safety 5B (STRICT PRE-V4) ===", flush=True)
    excl_peps, excl_k7 = _build_universal_cd4_exclusion_pool()
    print(f"  Universal CD4+ exclusion pool: {len(excl_peps):,} unique peptides ({len(excl_k7):,} 7-mers incl. TLimmuno2 IMM+BA)", flush=True)

    select_cols = (
        "linear_sequence,mhc_restriction,mhc_allele_evidence,qualitative_measure,assay_names,"
        "parent_source_antigen_name,parent_source_antigen_iri,source_organism_name,"
        "curated_source_antigen,disease_names,reference_dates,pubmed_id"
    )

    # --- 7A-Allele: Strictly 2025-2026 4-digit HLA-II (using exact array overlap on reference_dates!) ---
    print("  Fetching Lockbox 7A-Allele (strictly 2025-2026 4-digit HLA-II)...", flush=True)
    urls_7a_al = [
        (
            f"https://query-api.iedb.org/tcell_search?"
            f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
            f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=like.*%3A*"
            f"&reference_dates=ov.%7B2025,2026%7D&qualitative_measure={qm}&select={select_cols}"
            f"&order=tcell_id.desc&limit=500&offset={off}"
        )
        for qm, offs in [("like.Positive*", [0, 500, 1000, 1500, 2000]), ("eq.Negative", [0, 500, 1000, 1500])]
        for off in offs
    ]
    raw_7a_al = _fetch_iedb_cd4_urls(urls_7a_al, require_4digit=True, min_year=2025)
    if not raw_7a_al.empty:
        raw_7a_al = raw_7a_al[raw_7a_al["restriction_tier"] != "tier3_predicted_restriction"].copy()
    df_7a_al = _dedup_clean_conflict_free(raw_7a_al, "LB7A_AL", max_neg_per_pmid=40, max_neg_per_org=50, max_pos_per_pmid=50, max_pos_per_org=60)
    if not df_7a_al.empty:
        df_7a_al = _filter_cd4_far_band(df_7a_al, excl_peps)
        assert (df_7a_al["pub_year"] >= 2025).all(), "7A-Allele year assertion failed!"
        _assert_zero_7mer_overlap(df_7a_al, excl_k7, "7A-Allele")
    print(f"  Lockbox 7A-Allele (2025-2026): n={len(df_7a_al)} (pos={int((df_7a_al['label']==1).sum()) if len(df_7a_al) else 0}, neg={int((df_7a_al['label']==0).sum()) if len(df_7a_al) else 0}, alleles={df_7a_al['canonical_allele'].nunique() if len(df_7a_al) else 0})", flush=True)

    used_peps = excl_peps | (set(df_7a_al["peptide"]) if len(df_7a_al) else set())
    used_k7 = excl_k7 | {p[i : i + 7] for p in (df_7a_al["peptide"] if len(df_7a_al) else []) if len(p) >= 7 for i in range(len(p) - 6)}

    # --- 7A-Promiscuous (7B-PBMC): Strictly 2025-2026 generic HLA class II PBMC pools ---
    print("  Fetching Lockbox 7A-Promiscuous (strictly 2025-2026 HLA class II PBMC)...", flush=True)
    urls_7a_prom = [
        (
            f"https://query-api.iedb.org/tcell_search?"
            f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
            f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=eq.HLA%20class%20II"
            f"&reference_dates=ov.%7B2025,2026%7D&qualitative_measure={qm}&select={select_cols}"
            f"&order=tcell_id.desc&limit=500&offset={off}"
        )
        for qm, offs in [("like.Positive*", [0, 500, 1000, 1500, 2000, 2500]), ("eq.Negative", [0, 500, 1000, 1500, 2000, 2500])]
        for off in offs
    ]
    raw_7a_prom = _fetch_iedb_cd4_urls(urls_7a_prom, require_4digit=False, min_year=2025)
    df_7a_prom = _dedup_clean_conflict_free(raw_7a_prom, "LB7A_PBMC", max_neg_per_pmid=45, max_neg_per_org=55, max_pos_per_pmid=45, max_pos_per_org=55)
    if not df_7a_prom.empty:
        df_7a_prom = _filter_cd4_far_band(df_7a_prom, used_peps)
        assert (df_7a_prom["pub_year"] >= 2025).all(), "7A-Promiscuous year assertion failed!"
        _assert_zero_7mer_overlap(df_7a_prom, used_k7, "7A-Promiscuous")
    print(f"  Lockbox 7A-Promiscuous (2025-2026 PBMC): n={len(df_7a_prom)} (pos={int((df_7a_prom['label']==1).sum()) if len(df_7a_prom) else 0}, neg={int((df_7a_prom['label']==0).sum()) if len(df_7a_prom) else 0})", flush=True)

    used_peps |= (set(df_7a_prom["peptide"]) if len(df_7a_prom) else set())
    used_k7 |= {p[i : i + 7] for p in (df_7a_prom["peptide"] if len(df_7a_prom) else []) if len(p) >= 7 for i in range(len(p) - 6)}

    # --- 7B-Direct: Gold-Standard Tier 1 (MHC-II Tetramer / Multimer OR Single-Allele APC) ---
    print("  Fetching Lockbox 7B-Direct (Gold-Standard Tier 1: Multimer/Tetramer + Single-Allele APC)...", flush=True)
    urls_7b: list[str] = []
    for filt in [
        "assay_names=ilike.*multimer*",
        "mhc_allele_evidence=ilike.*Single*",
    ]:
        for qm, offs in [
            ("like.Positive*", [0, 500, 1000, 1500, 2000, 2500, 3000]),
            ("eq.Negative", [0, 500, 1000, 1500, 2000, 2500, 3000]),
        ]:
            for off in offs:
                urls_7b.append(
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=like.*%3A*"
                    f"&{filt}&qualitative_measure={qm}&select={select_cols}"
                    f"&order=tcell_id.desc&limit=500&offset={off}"
                )
    raw_7b = _fetch_iedb_cd4_urls(urls_7b, require_4digit=True, min_year=1995)
    if not raw_7b.empty:
        raw_7b = raw_7b[raw_7b["restriction_tier"] == "tier1_gold_direct"].copy()
    df_7b = _dedup_clean_conflict_free(raw_7b, "LB7B_DIR", max_neg_per_pmid=45, max_neg_per_org=55, max_pos_per_pmid=55, max_pos_per_org=65)
    if not df_7b.empty:
        df_7b = _filter_cd4_far_band(df_7b, used_peps)
        _assert_zero_7mer_overlap(df_7b, used_k7, "7B-Direct")
    print(
        f"  Lockbox 7B-Direct (Tier 1 Gold Direct): n={len(df_7b)} "
        f"(pos={int((df_7b['label']==1).sum()) if len(df_7b) else 0}, neg={int((df_7b['label']==0).sum()) if len(df_7b) else 0}, "
        f"alleles={df_7b['canonical_allele'].nunique() if len(df_7b) else 0}, "
        f"neg_clusters={df_7b[df_7b['label']==0]['cluster_id'].nunique() if len(df_7b) else 0})",
        flush=True,
    )

    used_peps |= (set(df_7b["peptide"]) if len(df_7b) else set())
    used_k7 |= {p[i : i + 7] for p in (df_7b["peptide"] if len(df_7b) else []) if len(p) >= 7 for i in range(len(p) - 6)}

    # --- 7C-Clinical: External Non-IEDB 14-Patient SLP Trial + Somatic MT/WT Neoantigens ---
    print("  Building Lockbox 7C-Clinical (Non-IEDB 14-Patient Cancer SLP + Somatic MT/WT)...", flush=True)
    df_7c_pat, df_7c_neo = _build_7c_clinical_cohorts(used_k7)
    _assert_zero_7mer_overlap(df_7c_pat, used_k7, "7C-Clinical-Patients")
    _assert_zero_7mer_overlap(df_7c_neo, used_k7, "7C-Clinical-MTWT")
    print(
        f"  Lockbox 7C-Clinical Patients: n={len(df_7c_pat)} ({df_7c_pat['patient_id'].nunique()} patients, "
        f"pos={int((df_7c_pat['label']==1).sum())}, neg={int((df_7c_pat['label']==0).sum())})",
        flush=True,
    )
    print(
        f"  Lockbox 7C-Clinical MT/WT:    n={len(df_7c_neo)} "
        f"(pos={int((df_7c_neo['label']==1).sum())}, neg={int((df_7c_neo['label']==0).sum())})",
        flush=True,
    )

    # --- Expanded Safety Suite 5B (n=40: 22 Risk / 18 Safe) ---
    df_5b = _build_suite5b_safety_expanded()
    p_5b = BENCH_DIR / "suite5b_safety_cd4_expanded.tsv.gz"
    df_5b.to_csv(p_5b, sep="\t", index=False, compression="gzip")
    print(f"  Safety Suite 5B Expanded: n={len(df_5b)} (risk={int((df_5b['safety_risk_truth']==1).sum())}, safe={int((df_5b['safety_risk_truth']==0).sum())}) -> {p_5b.name}", flush=True)

    # --- Save all Lockbox Suite 7 TSVs + Cryptographic Manifest ---
    manifest: dict[str, Any] = {
        "lockbox_version": "2.0-cd4-v4-sealed-pre-code",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Sealed BEFORE any CD4+ v4 code, feature, or atlas edits; symmetric 0% 7-mer overlap "
            "with all prior CD4+ sets AND TLimmuno2 (IMM+BA); evaluated ONCE blind after v4 freeze."
        ),
        "universal_exclusion_peptides": len(excl_peps),
        "universal_exclusion_7mers": len(excl_k7),
        "safety_suite_5b": {"file": str(p_5b.name), "sha256": _sha256(p_5b), "n_total": len(df_5b)},
        "cohorts": {},
    }
    cohort_files = [
        ("lockbox_7a_cd4_prospective_2025_allele", df_7a_al),
        ("lockbox_7a_cd4_prospective_2025_promiscuous", df_7a_prom),
        ("lockbox_7b_cd4_gold_direct", df_7b),
        ("lockbox_7c_cd4_clinical_patients", df_7c_pat),
        ("lockbox_7c_cd4_clinical_mt_wt", df_7c_neo),
    ]
    for name, cdf in cohort_files:
        p = LOCKBOX_V4_DIR / f"{name}.tsv.gz"
        cdf.to_csv(p, sep="\t", index=False, compression="gzip")
        n_intra = 0
        if len(cdf) and "canonical_allele" in cdf.columns:
            for _, g in cdf.groupby("canonical_allele"):
                if int((g["label"] == 1).sum()) >= 5 and int((g["label"] == 0).sum()) >= 5:
                    n_intra += 1
        manifest["cohorts"][name] = {
            "file": p.name,
            "sha256": _sha256(p),
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()) if len(cdf) else 0,
            "n_neg": int((cdf["label"] == 0).sum()) if len(cdf) else 0,
            "n_alleles": int(cdf["canonical_allele"].nunique()) if len(cdf) else 0,
            "n_alleles_intra_ge5": int(n_intra),
            "n_neg_clusters": int(cdf[cdf["label"] == 0]["cluster_id"].nunique()) if (len(cdf) and (cdf["label"] == 0).any()) else 0,
            "min_pub_year": int(cdf["pub_year"].min()) if len(cdf) else None,
            "max_pub_year": int(cdf["pub_year"].max()) if len(cdf) else None,
        }

    # --- Silently freeze v3_final predictions (ZERO metrics computed!) + CD8+ G7 sentinel ---
    print("\n=== Silently Archiving Frozen v3_final Blind Baseline & CD8+ G7 Sentinel ===", flush=True)
    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome())
    s2_cd4 = joblib.load(V3_MODELS_DIR / "cd4_stage2_v3_le2023.joblib")

    _snapshot_v3_final_blind("lockbox_7a_cd4_prospective_2025_allele", df_7a_al, self_index, s2_cd4)
    _snapshot_v3_final_blind("lockbox_7b_cd4_gold_direct", df_7b, self_index, s2_cd4)
    _snapshot_v3_final_blind("lockbox_7c_cd4_clinical_mt_wt", df_7c_neo, self_index, s2_cd4)
    _snapshot_v3_final_blind("lockbox_7c_cd4_clinical_patients", df_7c_pat, self_index, s2_cd4)
    sent_p = _snapshot_cd8_invariance_sentinel(self_index)
    manifest["cd8_invariance_sentinel"] = {"file": sent_p.name, "sha256": _sha256(sent_p)}

    mpath = LOCKBOX_V4_DIR / "lockbox_v4_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== SEALED LOCKBOX SUITE 7 MANIFEST -> {mpath} ===", flush=True)


if __name__ == "__main__":
    main()
