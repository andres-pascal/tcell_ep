"""PHASE 0 (PRE-v7.1 CODE): Seal Strictly Regime-Separated Virgin Lockbox Suite 12 (SHA-256)
+ Silently Archive Frozen v6.0 & v7.0 Baselines on Suite 12 (ZERO metrics printed!).

Strict Anti-Fallacy Protocol:
  1. Excludes ALL peptides from DEV (<=2023 + dev_v6 + dev_v7), Suites 1-11, TESLA 3B, AND MANAFEST 3A
     (`edit < 3` for CD8+; `7-mer` overlap for CD4+).
  2. Strictly regime-separated cohorts (ZERO viral-positive / cancer-negative mixing!):
     - 12A: Foreign/pathogen-only strictly 2-class 4-digit CD8+
     - 12B: Foreign/pathogen-only strictly 2-class 4-digit CD4+ (DR/DQ/DP)
     - 12C: Foreign/pathogen-only strictly 2-class untyped PBMC CD4+
     - 12D: Cancer-only 4-digit CD8+ neoantigens (uncontaminated virgin oncology lockbox!)
  3. Cryptographically sealed with SHA-256 BEFORE any v7.1 edits to `src/`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.evaluation.splits import edit_distance_bounded  # noqa: E402
from tcell_approach.provenance import canonicalize_allele  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, get_default_wt_reconstructor, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace  # noqa: E402

DATA_H2H = ROOT / "data" / "benchmark_h2h"
CURATED_DIR = ROOT / "data" / "curated"
LOCKBOX_V71 = DATA_H2H / "lockbox_v7_1"
FROZEN_SNAP = ROOT / "outputs" / "benchmark_v7_1" / "suite12_frozen_baselines"
MODELS_V6 = DATA_H2H / "models_v6"
MODELS_V7 = DATA_H2H / "models_v7"

LOCKBOX_V71.mkdir(parents=True, exist_ok=True)
FROZEN_SNAP.mkdir(parents=True, exist_ok=True)

AA20_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
EXPORT_COLS = ",".join([
    "assay_id", "reference__pmid", "reference__date", "epitope__name",
    "epitope__source_molecule", "epitope__source_organism", "epitope__species",
    "mhc_restriction__name", "mhc_restriction__class", "mhc_restriction__evidence_code",
    "assay__method", "assay__qualitative_measurement",
    "assay__number_of_subjects_tested", "assay__number_of_subjects_positive",
    "effector_cell__culture_condition", "first_in_vivo_process__process_type",
])
BASE_URL = (
    "https://query-api.iedb.org/tcell_export"
    "?host__name=ilike.*Homo%20sapiens*"
    "&epitope__object_type=eq.Linear%20peptide"
    "&epitope__modifications=is.null"
)
BANNED_EVIDENCE = {"mhc binding prediction", "predicted", "inferred"}
BANNED_CULTURE = {"primary induction in vitro", "engineered", "in vitro", "direct in vitro"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_json(url: str, timeout: int = 35, retries: int = 2) -> list[dict[str, Any]]:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tcell-approach-v71-phase0/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == retries:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def _parse_pos(val: Any) -> int | None:
    s = str(val or "").strip().lower()
    if s.startswith("positive"):
        return 1
    if s == "negative":
        return 0
    return None


def _is_human_self(org: str, sp: str) -> bool:
    txt = f"{org} {sp}".lower()
    return "homo sapiens" in txt or txt.strip() == "human"


def _infer_regime(org: str, sp: str, proc: str) -> str:
    p = str(proc or "").lower()
    if any(k in p for k in ("cancer", "tumor", "neoplasm", "melanoma", "carcinoma", "leukemia", "lymphoma", "glioma")):
        return "cancer"
    if any(k in p for k in ("autoimmune", "diabetes", "sclerosis", "arthritis", "celiac", "lupus")):
        return "autoimmune"
    txt = f"{org} {sp}".lower()
    if any(k in txt for k in ("virus", "viral", "coronavirus", "influenza", "hiv", "herpes", "ebv", "cmv", "dengue", "hepatitis", "sars", "vaccinia", "yellow fever", "zika", "ebola", "papilloma")):
        return "viral"
    if any(k in txt for k in ("plasmodium", "trypanosoma", "leishmania", "toxoplasma", "schistosoma")):
        return "parasitic"
    if any(k in txt for k in ("candida", "aspergillus", "cryptococcus")):
        return "fungal"
    if any(k in txt for k in ("mycobacterium", "salmonella", "staphylococcus", "streptococcus", "escherichia", "bordetella", "chlamydia", "listeria", "clostridium", "helicobacter", "bacillus")):
        return "bacterial"
    if _is_human_self(org, sp):
        return "autoimmune"
    return "viral"


def _assay_group(method: str) -> str:
    m = str(method or "").lower()
    if "multimer" in m or "tetramer" in m or "dextramer" in m:
        return "multimer"
    if "elispot" in m:
        return "elispot"
    if "ics" in m or "intracellular" in m:
        return "ics"
    if "elisa" in m:
        return "elisa"
    if "prolif" in m:
        return "proliferation"
    return "other"


def _collect_all_prior_peptides() -> tuple[set[str], set[str]]:
    """Collect ALL historical CD8 peptides and CD4 7-mers across ALL DEV + Suites 1-11 + TESLA + MANAFEST."""
    cd8_peps: set[str] = set()
    cd4_7mers: set[str] = set()

    files = [
        CURATED_DIR / "iedb_cd8_real.tsv.gz",
        CURATED_DIR / "iedb_cd4_real.tsv.gz",
    ]
    for fp in DATA_H2H.rglob("*.tsv.gz"):
        if "lockbox_v7_1" in str(fp):
            continue
        files.append(fp)

    for fp in sorted(set(files)):
        if not fp.exists():
            continue
        try:
            df = pd.read_csv(fp, sep="\t", usecols=lambda c: c in {"peptide", "wt_peptide"})
        except Exception:
            continue
        name_l = fp.name.lower()
        is_cd4_file = any(k in name_l for k in ("cd4", "7a", "7b", "7c", "8a", "8b", "8c", "9b", "10b", "10c", "10d", "11b", "11c"))
        for col in ("peptide", "wt_peptide"):
            if col not in df.columns:
                continue
            for p in df[col].dropna().astype(str):
                pu = p.strip().upper()
                if not pu or not AA20_RE.match(pu):
                    continue
                if len(pu) <= 13 and not is_cd4_file:
                    cd8_peps.add(pu)
                if len(pu) >= 9 and (is_cd4_file or len(pu) >= 12):
                    for i in range(len(pu) - 6):
                        cd4_7mers.add(pu[i : i + 7])
    return cd8_peps, cd4_7mers


def _build_cd8_excl_index(peps: set[str]) -> dict[str, set[str]]:
    idx: dict[str, set[str]] = {}
    for p in peps:
        if len(p) >= 8:
            for st in range(0, len(p) - 3, 2):
                idx.setdefault(p[st : st + 4], set()).add(p)
    return idx


def _cd8_is_excluded(pep: str, exact_set: set[str], seed_idx: dict[str, set[str]]) -> bool:
    if pep in exact_set:
        return True
    cands: set[str] = set()
    for st in range(0, max(1, len(pep) - 3)):
        hits = seed_idx.get(pep[st : st + 4])
        if hits:
            cands.update(hits)
    for ref in cands:
        if abs(len(ref) - len(pep)) <= 2 and edit_distance_bounded(pep, ref, max_dist=2) <= 2:
            return True
    return False


def _cd4_is_excluded(pep: str, kmer7_set: set[str]) -> bool:
    for i in range(len(pep) - 6):
        if pep[i : i + 7] in kmer7_set:
            return True
    return False


def _fetch_paginated(extra_filter: str, order: str, pages: list[int], page_size: int = 1500) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for off in pages:
        url = f"{BASE_URL}&{extra_filter}&select={EXPORT_COLS}&order={order}&limit={page_size}&offset={off}"
        chunk = _http_get_json(url)
        if not chunk:
            break
        rows.extend(chunk)
        if len(chunk) < page_size:
            break
    return rows


def _aggregate_rows(
    raw_rows: list[dict[str, Any]],
    track: str,
    require_4digit: bool,
    require_direct_exvivo: bool,
    min_year: int,
    max_year: int,
    regime_filter: str,  # "foreign_only" or "cancer_only"
) -> pd.DataFrame:
    agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in raw_rows:
        pep = str(r.get("epitope__name") or "").strip().upper()
        if not pep or not AA20_RE.match(pep):
            continue
        if track == "cd8" and not (8 <= len(pep) <= 13):
            continue
        if track == "cd4" and not (12 <= len(pep) <= 25):
            continue
        try:
            yr = int(str(r.get("reference__date"))[:4])
        except Exception:
            continue
        if not (min_year <= yr <= max_year):
            continue

        ev = str(r.get("mhc_restriction__evidence_code") or "").strip().lower()
        if any(b in ev for b in BANNED_EVIDENCE):
            continue
        cc = str(r.get("effector_cell__culture_condition") or "").strip().lower()
        if any(b in cc for b in BANNED_CULTURE):
            continue
        if require_direct_exvivo and "direct ex vivo" not in cc:
            continue

        y_flag = _parse_pos(r.get("assay__qualitative_measurement"))
        if y_flag is None:
            continue

        org = str(r.get("epitope__source_organism") or "").strip()
        sp = str(r.get("epitope__species") or "").strip()
        proc = str(r.get("first_in_vivo_process__process_type") or "").strip()
        is_self = _is_human_self(org, sp)
        reg = _infer_regime(org, sp, proc)

        if regime_filter == "foreign_only":
            if is_self or reg in {"autoimmune", "cancer"}:
                continue
        elif regime_filter == "cancer_only":
            if reg != "cancer":
                continue

        raw_mhc = str(r.get("mhc_restriction__name") or "").strip()
        if require_4digit:
            mp = canonicalize_allele(raw_mhc, allow_2digit_expansion=False, exclude_dq_trans_only=True)
            if mp.status != "OK":
                continue
            if track == "cd8" and not mp.canonical_allele.startswith(("HLA-A*", "HLA-B*", "HLA-C*")):
                continue
            if track == "cd4" and not mp.canonical_allele.startswith(("HLA-DR", "HLA-DQ", "HLA-DP")):
                continue
            canon = mp.canonical_allele
        else:
            canon = "HLA-CLASSII-PROMISCUOUS"

        pmid = str(r.get("reference__pmid") or f"yr{yr}").strip()
        key = (pep, canon, pmid)
        k_t = r.get("assay__number_of_subjects_tested")
        r_p = r.get("assay__number_of_subjects_positive")
        k_val = float(k_t) if (k_t is not None and str(k_t).strip() not in {"", "None"}) else np.nan
        r_val = float(r_p) if (r_p is not None and str(r_p).strip() not in {"", "None"}) else np.nan
        if np.isfinite(k_val) and k_val <= 0:
            k_val = np.nan
            r_val = np.nan
        if np.isfinite(k_val) and np.isfinite(r_val):
            r_val = min(k_val, max(0.0, r_val))

        rec = agg.get(key)
        if rec is None:
            agg[key] = {
                "peptide": pep,
                "canonical_allele": canon,
                "pubmed_id": pmid,
                "pub_year": yr,
                "n_assays_pos": int(y_flag),
                "n_assays_total": 1,
                "n_subjects_positive": r_val,
                "n_subjects_tested": k_val,
                "source_organism": org or sp or "unknown",
                "regime": reg,
                "source_protein_id": str(r.get("epitope__source_molecule") or "unknown").strip() or "unknown",
                "assay_group": _assay_group(str(r.get("assay__method") or "")),
                "culture_condition": cc,
            }
        else:
            rec["n_assays_pos"] += int(y_flag)
            rec["n_assays_total"] += 1
            if np.isfinite(k_val) and (not np.isfinite(rec["n_subjects_tested"]) or k_val > rec["n_subjects_tested"]):
                rec["n_subjects_tested"] = k_val
                rec["n_subjects_positive"] = r_val

    if not agg:
        return pd.DataFrame()
    df = pd.DataFrame(list(agg.values()))
    df["label"] = (df["n_assays_pos"] > 0).astype(int)
    df["response_fraction_rk"] = np.where(
        df["n_subjects_tested"].notna() & (df["n_subjects_tested"] > 0),
        df["n_subjects_positive"] / df["n_subjects_tested"],
        np.nan,
    )
    return df


def _keep_twoclass_studies(df: pd.DataFrame, min_per_class: int = 1) -> pd.DataFrame:
    if df.empty:
        return df
    g = df.groupby("pubmed_id")["label"].agg(pos=lambda s: int((s == 1).sum()), neg=lambda s: int((s == 0).sum()))
    valid = set(g[(g["pos"] >= min_per_class) & (g["neg"] >= min_per_class)].index)
    return df[df["pubmed_id"].isin(valid)].copy().reset_index(drop=True)


def _archive_frozen_baselines(
    cohort_name: str,
    df: pd.DataFrame,
    track: str,
    promiscuous: bool,
    adapters8: list[Any],
    adapters4: list[Any],
    self_index: SelfToleranceIndex,
    ext_gpu: BigMHCELGPUExtractor,
) -> None:
    """Silently compute & archive frozen v6.0 and v7.0 scores on Suite 12 WITHOUT printing any metrics!"""
    if df.empty:
        return
    if track == "cd8":
        reg_def = RegimeType.CANCER if (df["regime"].astype(str) == "cancer").all() else RegimeType.VIRAL
        cands = [
            PeptideCandidate(
                peptide=str(r["peptide"]),
                allele=str(r["canonical_allele"]),
                track=TrackType.CD8,
                regime=RegimeType(str(r["regime"])) if str(r["regime"]) in {e.value for e in RegimeType} else reg_def,
                source_protein_id=str(r.get("source_protein_id") or "unknown"),
            )
            for r in df.to_dict(orient="records")
        ]
        # v6 baseline
        p6 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6").score_candidates(cands)
        recon = get_default_wt_reconstructor()
        wt_list: list[str | None] = []
        for c in cands:
            if c.regime == RegimeType.CANCER and recon.is_loaded:
                h = recon.reconstruct_wt(c.peptide, max_hamming=2)
                wt_list.append(h.wt_peptide if (h.found and h.edit_distance in (1, 2)) else None)
            else:
                wt_list.append(None)
        emb = ext_gpu.build_feature_table([c.peptide for c in cands], [p.canonical_allele for p in p6], wt_peptides=wt_list, use_gpu=True)
        for p, er in zip(p6, emb.to_dict(orient="records")):
            for k, v in er.items():
                p.features[k] = float(v)
        v6_f1 = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in p6])
        rk_el = np.array([float(p.features.get("rank_el", np.nan)) for p in p6])
        rk_ba = np.array([float(p.features.get("rank_ba", np.nan)) for p in p6])
        th = np.array([float(p.features.get("t_half_h", np.nan)) for p in p6])
        hv = np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in p6])

        ctx = HostContext(calibration_prior_mode="regime_clinical" if reg_def == RegimeType.CANCER else "assay_balanced",
                          target_prevalence=0.06 if reg_def == RegimeType.CANCER else None)
        apply_stage2_bundle_inplace(p6, MODELS_V6 / "cd8_stage2_v6_le2023.joblib", TrackType.CD8, reg_def, ctx)
        v6_full = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in p6])

        # v7 baseline
        p7 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v7").score_candidates(cands)
        for p, er in zip(p7, emb.to_dict(orient="records")):
            for k, v in er.items():
                p.features[k] = float(v)
        v7_f1 = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in p7])
        apply_stage2_bundle_inplace(p7, MODELS_V7 / "cd8_pmhc_crossattn_v7_le2023.pt", TrackType.CD8, reg_def, ctx, candidates=cands)
        v7_full = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in p7])

        pd.DataFrame({
            "v6_fase1": v6_f1, "v6_full_gpu": v6_full,
            "v7_fase1": v7_f1, "v7_full_crossattn": v7_full,
            "rank_el": rk_el, "rank_ba": rk_ba, "t_half_h": th,
            "bigmhc_el_prob": emb["bigmhc_el_prob"].to_numpy(),
            "bigmhc_el_allele_z": emb["bigmhc_el_logit_allele_z"].to_numpy(),
            "hard_veto": hv,
        }).to_parquet(FROZEN_SNAP / f"{cohort_name}_frozen_baselines.parquet", index=False)
    else:
        mode = "promiscuous_panel" if promiscuous else "allele_restricted"
        cands = [
            PeptideCandidate(
                peptide=str(r["peptide"]),
                allele="HLA-DRB1*01:01" if promiscuous else str(r["canonical_allele"]),
                track=TrackType.CD4,
                regime=RegimeType(str(r["regime"])) if str(r["regime"]) in {e.value for e in RegimeType} else RegimeType.VIRAL,
                source_protein_id=str(r.get("source_protein_id") or "unknown"),
            )
            for r in df.to_dict(orient="records")
        ]
        ctx = HostContext(cd4_mode=mode, calibration_prior_mode="assay_balanced")
        pan24 = compute_batch_pan_locus_promiscuity_v6([c.peptide for c in cands], use_netmhciipan_wsl=True)
        p6 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, host_context=ctx, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v6").score_candidates(cands, host_context=ctx, precomputed_promiscuity_v6=pan24)
        v6_f1 = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in p6])
        rk_el = np.array([float(p.features.get("rank_el", np.nan)) for p in p6])
        rk_ba = np.array([float(p.features.get("rank_ba", np.nan)) for p in p6])
        p24_el = np.array([float(p.features.get("prom_24locus_el_score", np.nan)) for p in p6])
        p24_ba = np.array([float(p.features.get("prom_24locus_ba_score", np.nan)) for p in p6])
        p24_jt = np.array([float(p.features.get("prom_24locus_joint_score", np.nan)) for p in p6])
        hv = np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in p6])
        apply_stage2_bundle_inplace(p6, MODELS_V6 / "cd4_stage2_v6_le2023.joblib", TrackType.CD4, RegimeType.VIRAL, ctx)
        v6_full = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in p6])

        p7 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, host_context=ctx, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v7").score_candidates(cands, host_context=ctx, precomputed_promiscuity_v6=pan24)
        v7_f1 = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in p7])
        apply_stage2_bundle_inplace(p7, MODELS_V7 / "cd4_pmhc_crossattn_v7_le2023.pt", TrackType.CD4, RegimeType.VIRAL, ctx, candidates=cands)
        v7_full = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in p7])

        pd.DataFrame({
            "v6_fase1": v6_f1, "v6_full_hybrid": v6_full,
            "v7_fase1": v7_f1, "v7_full_crossattn": v7_full,
            "rank_el": rk_el, "rank_ba": rk_ba,
            "pan24_el": p24_el, "pan24_ba": p24_ba, "pan24_joint": p24_jt,
            "hard_veto": hv,
        }).to_parquet(FROZEN_SNAP / f"{cohort_name}_frozen_baselines.parquet", index=False)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 96)
    print("PHASE 0 (PRE-v7.1): SEALING REGIME-SEPARATED VIRGIN LOCKBOX SUITE 12 (SHA-256)")
    print("=" * 96, flush=True)

    prior_cd8, prior_cd4_7 = _collect_all_prior_peptides()
    cd8_idx = _build_cd8_excl_index(prior_cd8)
    print(f"Exclusion vault loaded: {len(prior_cd8):,} prior CD8 peptides | {len(prior_cd4_7):,} prior CD4 7-mers", flush=True)

    # Query IEDB API across deeper unseen pages (page_size=1500 + explicit order!) excluded from ALL Suites 1-11 & DEV!
    print("Fetching fresh virgin IEDB Class I & Class II records (deep unseen offsets)...", flush=True)
    raw_c1_for = _fetch_paginated(
        "mhc_restriction__class=eq.I&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2014&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[9000, 10500, 12000, 13500, 15000, 16500],
    ) + _fetch_paginated(
        "mhc_restriction__class=eq.I&mhc_restriction__name=like.*:*&reference__date=gte.2020&reference__date=lte.2026",
        order="assay_id.desc",
        pages=[0, 1500, 3000, 4500, 6000],
    )
    raw_c1_cancer = _fetch_paginated(
        "mhc_restriction__class=eq.I&mhc_restriction__name=like.*:*&first_in_vivo_process__process_type=ilike.*cancer*&reference__date=gte.2016&reference__date=lte.2026",
        order="assay_id.desc",
        pages=[0, 1500, 3000, 4500, 6000, 7500],
    )
    raw_c2_4d = _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2012&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[9000, 10500, 12000, 13500, 15000, 16500],
    ) + _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2015&reference__date=lte.2026",
        order="assay_id.desc",
        pages=[7500, 9000, 10500, 12000],
    )
    raw_c2_pbmc = _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=not.like.*:*&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2016&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[9000, 10500, 12000, 13500, 15000, 16500],
    )
    print(f"Fetched raw: C1_for={len(raw_c1_for):,} | C1_cancer={len(raw_c1_cancer):,} | C2_4d={len(raw_c2_4d):,} | C2_pbmc={len(raw_c2_pbmc):,}", flush=True)

    # 12A: Foreign/Pathogen-only strictly 2-class 4-digit CD8+ (0% edit<3 overlap with ALL prior!)
    df12a_all = _aggregate_rows(raw_c1_for, "cd8", require_4digit=True, require_direct_exvivo=False, min_year=2014, max_year=2026, regime_filter="foreign_only")
    if not df12a_all.empty:
        df12a_all = df12a_all[~df12a_all["peptide"].map(lambda p: _cd8_is_excluded(p, prior_cd8, cd8_idx))].copy()
        df12a = _keep_twoclass_studies(df12a_all, min_per_class=2).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        df12a = _keep_twoclass_studies(df12a, min_per_class=2)
        if len(df12a) > 350:
            df12a = df12a.groupby("pubmed_id", group_keys=False).head(80).reset_index(drop=True)
    else:
        df12a = pd.DataFrame()

    for p in df12a.get("peptide", []):
        prior_cd8.add(str(p))
    cd8_idx = _build_cd8_excl_index(prior_cd8)

    # 12D: Strictly Cancer-Only CD8+ neoantigens (0% edit<3 overlap with ALL prior DEV, TESLA, MANAFEST, Suites 1-11, 12A!)
    df12d_all = _aggregate_rows(raw_c1_cancer, "cd8", require_4digit=True, require_direct_exvivo=False, min_year=2016, max_year=2026, regime_filter="cancer_only")
    if not df12d_all.empty:
        df12d_all = df12d_all[~df12d_all["peptide"].map(lambda p: _cd8_is_excluded(p, prior_cd8, cd8_idx))].copy()
        df12d = _keep_twoclass_studies(df12d_all, min_per_class=1).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        df12d = _keep_twoclass_studies(df12d, min_per_class=1)
        if len(df12d) > 400:
            df12d = df12d.groupby("pubmed_id", group_keys=False).head(100).reset_index(drop=True)
    else:
        df12d = pd.DataFrame()

    # 12B: Foreign/Pathogen-only strictly 2-class 4-digit CD4+ (DR/DQ/DP, 0% 7-mer overlap!)
    df12b_all = _aggregate_rows(raw_c2_4d, "cd4", require_4digit=True, require_direct_exvivo=False, min_year=2012, max_year=2026, regime_filter="foreign_only")
    if not df12b_all.empty:
        df12b_all = df12b_all[~df12b_all["peptide"].map(lambda p: _cd4_is_excluded(p, prior_cd4_7))].copy()
        df12b = _keep_twoclass_studies(df12b_all, min_per_class=2).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        df12b = _keep_twoclass_studies(df12b, min_per_class=2)
        if len(df12b) > 350:
            df12b = df12b.groupby("pubmed_id", group_keys=False).head(100).reset_index(drop=True)
    else:
        df12b = pd.DataFrame()

    for p in df12b.get("peptide", []):
        pu = str(p)
        for i in range(len(pu) - 6):
            prior_cd4_7.add(pu[i : i + 7])

    # 12C: Foreign/Pathogen-only strictly 2-class untyped PBMC CD4+ (direct ex vivo, 0% 7-mer overlap!)
    df12c_all = _aggregate_rows(raw_c2_pbmc, "cd4", require_4digit=False, require_direct_exvivo=True, min_year=2016, max_year=2026, regime_filter="foreign_only")
    if not df12c_all.empty:
        df12c_all = df12c_all[~df12c_all["peptide"].map(lambda p: _cd4_is_excluded(p, prior_cd4_7))].copy()
        df12c = _keep_twoclass_studies(df12c_all, min_per_class=2).drop_duplicates(subset=["peptide"]).reset_index(drop=True)
        df12c = _keep_twoclass_studies(df12c, min_per_class=2)
        if len(df12c) > 450:
            df12c = df12c.groupby("pubmed_id", group_keys=False).head(70).reset_index(drop=True)
    else:
        df12c = pd.DataFrame()

    cohorts = [
        ("lockbox_12a_cd8_foreign_twoclass", df12a, "cd8", False),
        ("lockbox_12b_cd4_foreign_twoclass", df12b, "cd4", False),
        ("lockbox_12c_cd4_pbmc_foreign_twoclass", df12c, "cd4", True),
        ("lockbox_12d_cd8_cancer_twoclass", df12d, "cd8", False),
    ]

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    manifest: dict[str, Any] = {
        "lockbox_version": "7.1-suite12-regime-separated-sealed-pre-code",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Sealed BEFORE any v7.1 edits to src/; strictly regime-separated 2-class cohorts; 0% overlap with ALL DEV, Suites 1-11, TESLA, and MANAFEST.",
        "cohorts": {},
    }
    for cname, cdf, trk, is_prom in cohorts:
        if cdf.empty:
            print(f"  [WARN] {cname}: 0 virgin rows found!", flush=True)
            continue
        fp = LOCKBOX_V71 / f"{cname}.tsv.gz"
        cdf.to_csv(fp, sep="\t", index=False, compression="gzip")
        sha = _sha256(fp)
        manifest["cohorts"][cname] = {
            "file": fp.name,
            "track": trk,
            "promiscuous": is_prom,
            "sha256": sha,
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()),
            "n_neg": int((cdf["label"] == 0).sum()),
            "n_studies": int(cdf["pubmed_id"].nunique()),
            "n_alleles": int(cdf["canonical_allele"].nunique()),
            "regimes": sorted(set(cdf["regime"].astype(str).tolist())),
        }
        print(
            f"  [SEALED] {cname}: n={len(cdf)} ({int((cdf['label']==1).sum())}+ / {int((cdf['label']==0).sum())}-), "
            f"studies={cdf['pubmed_id'].nunique()}, alleles={cdf['canonical_allele'].nunique()}, sha256={sha[:12]}...",
            flush=True,
        )
        _archive_frozen_baselines(cname, cdf, trk, is_prom, adapters8, adapters4, self_index, ext_gpu)

    man_p = LOCKBOX_V71 / "lockbox_v7_1_suite12_manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Virgin Suite 12 sealed & frozen v6/v7 baselines archived silently in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
