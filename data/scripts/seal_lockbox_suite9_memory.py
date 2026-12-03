"""Pre-v5.0 Phase 0 — Seal Virgin Memory & Durability Lockbox Suite 9 (SHA-256) BEFORE ANY v5.0 code edits!

Implements Agent 3's strict anti-fallacy memory benchmark hygiene:
  - Queries IEDB `/tcell_export` (162 cols) enforcing:
      * `effector_cell__culture_condition == "Direct Ex Vivo"` (ZERO `Primary induction in vitro` or `Engineered`!)
      * Bans `MHC binding prediction` / `inferred by motif`
      * Captures donor counts (`assay__number_of_subjects_tested`, `assay__number_of_subjects_positive`),
        `first_in_vivo_process__disease_stage`, `second_in_vivo_process__process_type`, `immunization__comments`
  - Enforces universal zero-leakage exclusion pools:
      * CD8+: edit distance >= 3 (and zero substring overlap) against ALL prior CD8+ sets
        (`iedb_cd8_real`, `suite1_cd8`, `suite3a/b/c`, `lockbox_6a/6b`)
      * CD4+: 0% 7-mer overlap against ALL prior CD4+ sets
        (`iedb_cd4_real`, `suite1_cd4`, `lockbox_6c`, ALL Suite 7, ALL Suite 8, TLimmuno2 IMM+BA)
  - Seals 4 strictly stratified virgin memory cohorts:
      * `lockbox_9a_cd8_exvivo_memory_recall`: Direct Ex Vivo CD8+ secondary recall (`second_in_vivo_process`)
        + acute-resolved `Post` (excl. latent CMV/EBV/Mtb/HIV) + Kared 2021 SARS-CoV-2 convalescent CyTOF tetramers
      * `lockbox_9b_cd4_exvivo_memory_recall`: Direct Ex Vivo CD4+ secondary recall + acute-resolved `Post` (4-digit)
      * `lockbox_9c_neovax_longitudinal_4yr`: Hu/Ott Nat Med 2021 (`PMID:33479501`) longitudinal melanoma vaccine
      * `lockbox_9d_cd8_latent_cmv_ebv`: Direct Ex Vivo CD8+ latent herpesvirus (HCMV/EBV) for constitutive-proteasome
        memory inflation hypothesis testing vs. acute-cleared 9A!
  - Silently freezes `CD8+ v3_final` and `CD4+ v4.1` baseline predictions on Suite 9 (ZERO metrics printed!).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
LOCKBOX_V5_DIR = BENCH_DIR / "lockbox_v5"
FROZEN_SNAP_DIR = REPO_ROOT / "outputs" / "benchmark_v5_memory" / "suite9_frozen_baselines"
V3_MODELS_DIR = BENCH_DIR / "models_v3"
V4_MODELS_DIR = BENCH_DIR / "models_v4"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "data" / "scripts"))

from curate_benchmark_h2h import CANONICAL_AA_RE, _filter_cd4_far_band, _filter_cd8_far_band, _http_get_json, _normalize_allele  # noqa: E402
from seal_lockbox_suite7_cd4 import BANNED_EVIDENCE_TOKENS, TL_DATA_DIR, _assert_zero_7mer_overlap, _infer_regime_cd4_v4, _sha256  # noqa: E402
from tcell_approach.adapters import build_configured_adapters  # noqa: E402
from tcell_approach.evaluation.splits import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline, compute_batch_pan_dr_promiscuity  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402

EXPORT_BASE = (
    "https://query-api.iedb.org/tcell_export?"
    "host__iri=eq.http://purl.obolibrary.org/obo/NCBITaxon_9606"
    "&epitope__object_type=eq.Linear%20peptide"
    "&epitope__modifications=is.null"
    "&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo"
)
EXPORT_COLS = (
    "assay_id,epitope__name,mhc_restriction__name,mhc_restriction__class,"
    "mhc_restriction__evidence_code,assay__qualitative_measurement,assay__method,"
    "assay__response_measured,assay__number_of_subjects_tested,assay__number_of_subjects_positive,"
    "assay__response_frequency_,first_in_vivo_process__process_type,first_in_vivo_process__disease,"
    "first_in_vivo_process__disease_stage,second_in_vivo_process__process_type,"
    "second_in_vivo_process__disease_stage,in_vitro_process__process_type,"
    "effector_cell__culture_condition,effector_cell__source_tissue,epitope__source_organism,"
    "epitope__molecule_parent,reference__pmid,reference__date,immunization__comments"
)
LATENT_PATHOGEN_TOKENS = (
    "cytomegalo", "herpesvirus 5", "herpesvirus 4", "epstein", "mycobacterium",
    "tuberculosis", "immunodeficiency virus", "hiv-1", "hepatitis b", "hepatitis c", "hepacivirus",
)


def _build_cd8_exclusion_pool() -> set[str]:
    peps: set[str] = set()
    for fp in [
        CURATED_DIR / "iedb_cd8_real.tsv.gz",
        BENCH_DIR / "suite1_cd8_prospective_2024.tsv.gz",
        BENCH_DIR / "suite3a_manafest_mt_wt.tsv.gz",
        BENCH_DIR / "suite3b_tesla_patients.tsv.gz",
        BENCH_DIR / "suite3c_tesla_full.tsv.gz",
        BENCH_DIR / "lockbox_v3" / "lockbox_6a_cd8_virgin_2025.tsv.gz",
        BENCH_DIR / "lockbox_v3" / "lockbox_6b_cd8_dengue_viral.tsv.gz",
        BENCH_DIR / "lockbox_v3" / "lockbox_6b_cd8_double_cold.tsv.gz",
    ]:
        if fp.exists():
            df = pd.read_csv(fp, sep="\t")
            col = "peptide" if "peptide" in df.columns else df.columns[0]
            peps |= set(df[col].astype(str).str.strip().str.upper())
    return peps


def _build_cd4_exclusion_pool() -> tuple[set[str], set[str]]:
    peps: set[str] = set()
    for fp in [
        CURATED_DIR / "iedb_cd4_real.tsv.gz",
        BENCH_DIR / "suite1_cd4_prospective_2024.tsv.gz",
        BENCH_DIR / "lockbox_v3" / "lockbox_6c_cd4_virgin.tsv.gz",
        BENCH_DIR / "lockbox_v4" / "lockbox_7a_cd4_prospective_2025_allele.tsv.gz",
        BENCH_DIR / "lockbox_v4" / "lockbox_7a_cd4_prospective_2025_promiscuous.tsv.gz",
        BENCH_DIR / "lockbox_v4" / "lockbox_7b_cd4_gold_direct.tsv.gz",
        BENCH_DIR / "lockbox_v4" / "lockbox_7c_cd4_clinical_patients.tsv.gz",
        BENCH_DIR / "lockbox_v4" / "lockbox_7c_cd4_clinical_mt_wt.tsv.gz",
        BENCH_DIR / "lockbox_v4_1" / "lockbox_8a_cd4_tier1_direct.tsv.gz",
        BENCH_DIR / "lockbox_v4_1" / "lockbox_8b_cd4_experimental_4digit.tsv.gz",
        BENCH_DIR / "lockbox_v4_1" / "lockbox_8c_cd4_promiscuous_virgin.tsv.gz",
    ]:
        if fp.exists():
            peps |= set(pd.read_csv(fp, sep="\t")["peptide"].astype(str).str.strip().str.upper())
    for fn, col in [("IMM_data_random2.csv", "Description"), ("IEDB_MHCII_immuno.csv", "Description"), ("BA_MHC_label.csv", "peptide")]:
        p = TL_DATA_DIR / fn
        if p.exists():
            peps |= set(pd.read_csv(p, usecols=[col])[col].astype(str).str.strip().str.upper())
    k7 = {p[i : i + 7] for p in peps if len(p) >= 7 for i in range(len(p) - 6)}
    return peps, k7


def _parse_year(val: Any) -> int:
    m = re.search(r"(19|20)\d{2}", str(val or ""))
    return int(m.group(0)) if m else 0


def _fetch_export_urls(urls: list[str], track: str, min_len: int, max_len: int) -> pd.DataFrame:
    def _run(url: str) -> list[dict[str, Any]]:
        items = None
        for attempt in range(3):
            try:
                items = _http_get_json(url, timeout=45)
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"    [WARN /tcell_export failed]: {exc}", flush=True)
                    return []
                time.sleep(1.0 * (attempt + 1))
        if not items:
            return []
        rows = []
        for it in items:
            # Strict hygiene: ZERO Primary induction in vitro or Engineered!
            inv = str(it.get("in_vitro_process__process_type") or "").lower()
            cult = str(it.get("effector_cell__culture_condition") or "").lower()
            if "primary induction" in inv or "engineered" in cult or "cell line" in cult:
                continue
            ev = str(it.get("mhc_restriction__evidence_code") or "").lower()
            if any(tok in ev for tok in BANNED_EVIDENCE_TOKENS):
                continue
            seq = str(it.get("epitope__name") or "").strip().upper()
            if not seq or not (min_len <= len(seq) <= max_len) or not CANONICAL_AA_RE.match(seq):
                continue
            mhc_raw = str(it.get("mhc_restriction__name") or "").strip()
            mhc_clean = re.sub(r"^HLA-DRA\*01:0[12][/\-]", "HLA-", mhc_raw)
            canon = _normalize_allele(mhc_clean)
            if not canon:
                continue
            # Ensure track-locus match
            if track == "cd8" and not any(canon.startswith(p) for p in ("HLA-A*", "HLA-B*", "HLA-C*")):
                continue
            if track == "cd4" and not any(canon.startswith(p) for p in ("HLA-DR", "HLA-DP", "HLA-DQ")):
                continue
            qm = str(it.get("assay__qualitative_measurement") or "")
            is_pos = 1 if qm.startswith("Positive") else (0 if qm == "Negative" else -1)
            if is_pos < 0:
                continue
            org = str(it.get("epitope__source_organism") or "unknown")
            ant = str(it.get("epitope__molecule_parent") or f"AG_{seq[:5]}")
            dis = str(it.get("first_in_vivo_process__disease") or "")
            reg = _infer_regime_cd4_v4(org, dis, ant)
            if reg == "autoimmune_allergen":
                reg = "viral"
            n_t = it.get("assay__number_of_subjects_tested")
            n_p = it.get("assay__number_of_subjects_positive")
            rows.append(
                {
                    "peptide": seq,
                    "canonical_allele": canon,
                    "track": track,
                    "label": is_pos,
                    "culture_condition": str(it.get("effector_cell__culture_condition") or ""),
                    "in_vitro_process": str(it.get("in_vitro_process__process_type") or "None"),
                    "disease_stage": str(it.get("first_in_vivo_process__disease_stage") or ""),
                    "first_process": str(it.get("first_in_vivo_process__process_type") or ""),
                    "second_process": str(it.get("second_in_vivo_process__process_type") or ""),
                    "source_tissue": str(it.get("effector_cell__source_tissue") or "blood"),
                    "assay_type": str(it.get("assay__method") or "other")[:40],
                    "response_measured": str(it.get("assay__response_measured") or "")[:40],
                    "n_subjects_tested": float(n_t) if n_t is not None else np.nan,
                    "n_subjects_pos": float(n_p) if n_p is not None else np.nan,
                    "source_protein_id": ant[:80],
                    "source_organism": org[:100],
                    "regime": reg,
                    "pub_year": _parse_year(it.get("reference__date")),
                    "pubmed_id": str(it.get("reference__pmid") or ""),
                    "immunization_comments": str(it.get("immunization__comments") or "")[:160],
                }
            )
        return rows

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for batch in ex.map(_run, urls):
            all_rows.extend(batch)
    return pd.DataFrame(all_rows)


def _dedup_memory_cohort(
    df: pd.DataFrame,
    track: str,
    prefix: str,
    max_neg_pmid: int = 80,
    max_pos_pmid: int = 80,
    seed: int = 91,
) -> pd.DataFrame:
    if df.empty:
        return df
    agg = (
        df.groupby(["peptide", "canonical_allele"], as_index=False)
        .agg(
            n_assays=("label", "count"),
            n_pos=("label", "sum"),
            track=("track", "first"),
            culture_condition=("culture_condition", "first"),
            in_vitro_process=("in_vitro_process", "first"),
            disease_stage=("disease_stage", "first"),
            first_process=("first_process", "first"),
            second_process=("second_process", "first"),
            source_tissue=("source_tissue", "first"),
            assay_type=("assay_type", "first"),
            n_subjects_tested=("n_subjects_tested", "max"),
            n_subjects_pos=("n_subjects_pos", "max"),
            source_protein_id=("source_protein_id", "first"),
            source_organism=("source_organism", "first"),
            regime=("regime", "first"),
            pub_year=("pub_year", "max"),
            pubmed_id=("pubmed_id", "first"),
            immunization_comments=("immunization_comments", "first"),
        )
    )
    pos_frac = agg["n_pos"] / agg["n_assays"].clip(lower=1)
    agg = agg[(pos_frac == 0.0) | (pos_frac >= 0.67)].copy()
    agg["label"] = (agg["n_pos"] > 0).astype(int)

    def _cap(sub: pd.DataFrame, cap: int) -> pd.DataFrame:
        parts = [g.sample(n=cap, random_state=seed) if len(g) > cap else g for _, g in sub.groupby("pubmed_id", dropna=False)]
        return pd.concat(parts, ignore_index=True) if parts else sub.iloc[0:0].copy()

    out = pd.concat([_cap(agg[agg["label"] == 1], max_pos_pmid), _cap(agg[agg["label"] == 0], max_neg_pmid)], ignore_index=True)
    out = out.sort_values(["canonical_allele", "peptide"]).reset_index(drop=True)
    sp = ZeroLeakageSplitter(track=track)
    out["cluster_id"] = [f"{prefix}_C{c}" for c in sp.build_clusters(out)] if len(out) else []
    return out


def _snapshot_frozen_baselines(name: str, df: pd.DataFrame, track: str, self_index: SelfToleranceIndex) -> None:
    """Silently freeze current CD8+ v3_final OR CD4+ v4.1 baseline scores on Suite 9 (ZERO metrics computed!)."""
    if df.empty:
        return
    t0 = time.perf_counter()
    valid_reg = {r.value for r in RegimeType}
    tt = TrackType.CD8 if track == "cd8" else TrackType.CD4
    cands = [
        PeptideCandidate(
            peptide=str(r["peptide"]).strip().upper(),
            allele=str(r["canonical_allele"]).strip(),
            track=tt,
            regime=RegimeType(str(r.get("regime", "viral")).lower()) if str(r.get("regime", "viral")).lower() in valid_reg else RegimeType.VIRAL,
            source_protein_id=str(r.get("source_protein_id", "unknown")),
        )
        for _, r in df.iterrows()
    ]
    adapters, _ = build_configured_adapters(track=tt)
    if track == "cd8":
        pipe = CD8TrackPipeline(adapters=adapters, self_index=self_index)
        preds = pipe.score_candidates(cands)
        b8 = joblib.load(V3_MODELS_DIR / "cd8_stage2_v3_le2023.joblib")
        reranker = b8["model"]
        fcols = list(b8["feature_cols"])
        s1 = np.full(len(df), np.nan)
        s2 = np.full(len(df), np.nan)
        p_pr = np.full(len(df), np.nan)
        rk_el = np.full(len(df), np.nan)
        rk_ba = np.full(len(df), np.nan)
        thalf = np.full(len(df), np.nan)
        hv = np.ones(len(df))
        ok_idx, X_rows = [], []
        for i, p in enumerate(preds):
            if p.status != "OK":
                continue
            ok_idx.append(i)
            s1[i] = float(p.p_pop_response)
            p_pr[i] = float(p.p_presentation)
            rk_el[i] = float(p.features.get("rank_el", np.nan))
            rk_ba[i] = float(p.features.get("rank_ba", np.nan))
            thalf[i] = float(p.features.get("t_half_h", np.nan))
            hv[i] = float(p.features.get("hard_veto_multiplier", 1.0))
            X_rows.append({c: float(p.features.get(c, 0.0)) for c in fcols})
        if ok_idx:
            ia = np.array(ok_idx, dtype=int)
            p_s1_c = np.clip(s1[ia], 0.005, 0.995)
            p_pr_c = np.clip(p_pr[ia], 0.005, 0.995)
            s2[ia] = reranker.predict_with_uncertainty(pd.DataFrame(X_rows), np.log(p_s1_c / (1.0 - p_s1_c)), presentation_gate=p_pr_c)["prob_mean"] * hv[ia]
        snap = pd.DataFrame({
            "baseline_p_presentation": p_pr, "baseline_stage1": s1, "baseline_stage2": s2,
            "rank_el": rk_el, "rank_ba": rk_ba, "t_half_h": thalf, "hard_veto": hv,
        })
    else:
        b41 = joblib.load(V4_MODELS_DIR / "cd4_stage2_v4_1_le2023.joblib")
        uniq_peps = sorted(df["peptide"].astype(str).str.strip().str.upper().unique().tolist())
        prom_map = compute_batch_pan_dr_promiscuity(uniq_peps, use_mixmhc2pred_wsl=True)
        pipe = CD4TrackPipeline(
            adapters=adapters, self_index=self_index, host_context=HostContext(cd4_mode="allele_restricted"),
            compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False,
            ablation_weights=b41["surviving_stage1_weights"], cd4_ba_rescue_weight=float(b41.get("cd4_ba_rescue_weight", 0.0)),
        )
        preds = pipe.score_candidates(cands, precomputed_promiscuity=prom_map)
        reranker = b41["model"]
        fcols = list(b41["feature_cols"])
        s1 = np.full(len(df), np.nan)
        s2 = np.full(len(df), np.nan)
        p_pr = np.full(len(df), np.nan)
        rk_el = np.full(len(df), np.nan)
        rk_ba = np.full(len(df), np.nan)
        dm_sc = np.full(len(df), np.nan)
        hv = np.ones(len(df))
        ok_idx, X_rows, eta1_l = [], [], []
        for i, p in enumerate(preds):
            if p.status != "OK":
                continue
            ok_idx.append(i)
            s1[i] = float(p.p_teff if p.p_teff is not None else p.p_pop_response)
            p_pr[i] = float(p.p_presentation)
            rk_el[i] = float(p.features.get("rank_el", np.nan))
            rk_ba[i] = float(p.features.get("rank_ba", np.nan))
            dm_sc[i] = float(p.features.get("cd4_dm_stability_score", np.nan))
            hv[i] = float(p.features.get("hard_veto_multiplier", 1.0))
            eta1_l.append(float(p.features.get("eta_post_mechanistic", 0.0)))
            X_rows.append({c: float(p.features.get(c, 0.0)) for c in fcols})
        if ok_idx:
            ia = np.array(ok_idx, dtype=int)
            e2 = reranker.predict_with_uncertainty(pd.DataFrame(X_rows), np.array(eta1_l, dtype=float), fixed_log_offset=np.zeros(len(ok_idx)))["eta_post_stage2"]
            raw = np.log(np.clip(np.clip(p_pr[ia], 0.0005, 0.9995) * expit(float(b41["eta_gain"]) * e2), 1e-6, 1.0 - 1e-6))
            s2[ia] = expit(float(b41["platt_a"]) * raw + float(b41["platt_b"])) * hv[ia]
        snap = pd.DataFrame({
            "baseline_p_presentation": p_pr, "baseline_stage1": s1, "baseline_stage2": s2,
            "rank_el": rk_el, "rank_ba": rk_ba, "cd4_dm_stability_score": dm_sc, "hard_veto": hv,
        })
    out_p = FROZEN_SNAP_DIR / f"{name}_frozen_baseline.parquet"
    snap.to_parquet(out_p, index=False)
    print(f"  [Blind frozen baseline -> {out_p.name} ({int(snap['baseline_stage1'].notna().sum())}/{len(df)} in {time.perf_counter()-t0:.1f}s; ZERO metrics computed)]", flush=True)


def main() -> None:
    LOCKBOX_V5_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_SNAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PRE-v5.0 PHASE 0: Sealing Virgin Memory & Durability Lockbox Suite 9 (Direct Ex Vivo, SHA-256) ===", flush=True)
    cd8_excl = _build_cd8_exclusion_pool()
    cd4_excl, cd4_k7 = _build_cd4_exclusion_pool()
    print(f"  CD8+ exclusion pool: {len(cd8_excl):,} peptides | CD4+ exclusion pool: {len(cd4_excl):,} peptides ({len(cd4_k7):,} 7-mers)", flush=True)

    # --- 9A: CD8+ Direct Ex Vivo Memory Recall + Acute-Resolved Post + Kared 2021 Convalescent CyTOF ---
    print("  Fetching Lockbox 9A (CD8+ Direct Ex Vivo Recall + Acute-Resolved Post + Kared 2021)...", flush=True)
    urls_9a = [
        f"{EXPORT_BASE}&mhc_restriction__class=eq.I&mhc_restriction__name=like.*%3A*&reference__pmid=eq.33427749&select={EXPORT_COLS}&order=assay_id.desc&limit=500&offset={off}"
        for off in (0, 500)
    ]
    for flt, offs in [
        ("second_in_vivo_process__process_type=not.is.null&assay__qualitative_measurement=like.Positive*", [0, 500, 1000]),
        ("second_in_vivo_process__process_type=not.is.null&assay__qualitative_measurement=eq.Negative", [0, 500, 1000]),
        ("first_in_vivo_process__disease_stage=eq.Post&assay__qualitative_measurement=like.Positive*", [0, 500, 1000, 1500]),
        ("first_in_vivo_process__disease_stage=eq.Post&assay__qualitative_measurement=eq.Negative", [0, 500, 1000, 1500]),
    ]:
        for off in offs:
            urls_9a.append(f"{EXPORT_BASE}&mhc_restriction__class=eq.I&mhc_restriction__name=like.*%3A*&{flt}&select={EXPORT_COLS}&order=assay_id.desc&limit=500&offset={off}")
    raw_9a = _fetch_export_urls(urls_9a, track="cd8", min_len=8, max_len=12)
    if not raw_9a.empty:
        # Exclude latent pathogens from 9A acute-cleared memory cohort (routed to 9D!)
        mask_lat = raw_9a["source_organism"].str.lower().apply(lambda s: any(t in s for t in LATENT_PATHOGEN_TOKENS))
        raw_9a = raw_9a[~mask_lat].copy()
    df_9a = _dedup_memory_cohort(raw_9a, "cd8", "LB9A_CD8", max_neg_pmid=120, max_pos_pmid=100, seed=91)
    if not df_9a.empty:
        df_9a = _filter_cd8_far_band(df_9a, cd8_excl)
    print(f"  Lockbox 9A (CD8+ Direct Ex Vivo Acute/Recall Memory): n={len(df_9a)} (pos={int((df_9a['label']==1).sum()) if len(df_9a) else 0}, neg={int((df_9a['label']==0).sum()) if len(df_9a) else 0}, alleles={df_9a['canonical_allele'].nunique() if len(df_9a) else 0})", flush=True)
    used_cd8 = cd8_excl | (set(df_9a["peptide"]) if len(df_9a) else set())

    # --- 9B: CD4+ Direct Ex Vivo Memory Recall + Acute-Resolved Post + Prophylactic Vaccination (both asc & desc!) ---
    print("  Fetching Lockbox 9B (CD4+ Direct Ex Vivo Recall + Post + Vaccination, 4-digit)...", flush=True)
    urls_9b = []
    for order_s in ("assay_id.desc", "assay_id.asc"):
        for flt, offs in [
            ("second_in_vivo_process__process_type=not.is.null&assay__qualitative_measurement=like.Positive*", [0, 500, 1500]),
            ("second_in_vivo_process__process_type=not.is.null&assay__qualitative_measurement=eq.Negative", [0, 500, 1500]),
            ("first_in_vivo_process__disease_stage=eq.Post&assay__qualitative_measurement=like.Positive*", [0, 500, 1500, 3000]),
            ("first_in_vivo_process__disease_stage=eq.Post&assay__qualitative_measurement=eq.Negative", [0, 500, 1500, 3000]),
            ("first_in_vivo_process__process_type=eq.Prophylactic%20vaccination&assay__qualitative_measurement=like.Positive*", [0, 500, 1500]),
            ("first_in_vivo_process__process_type=eq.Prophylactic%20vaccination&assay__qualitative_measurement=eq.Negative", [0, 500, 1500]),
        ]:
            for off in offs:
                urls_9b.append(f"{EXPORT_BASE}&mhc_restriction__class=eq.II&mhc_restriction__name=like.*%3A*&{flt}&select={EXPORT_COLS}&order={order_s}&limit=500&offset={off}")
    raw_9b = _fetch_export_urls(urls_9b, track="cd4", min_len=12, max_len=25)
    if not raw_9b.empty:
        mask_lat4 = raw_9b["source_organism"].str.lower().apply(lambda s: any(t in s for t in LATENT_PATHOGEN_TOKENS))
        raw_9b = raw_9b[~mask_lat4].copy()
    df_9b = _dedup_memory_cohort(raw_9b, "cd4", "LB9B_CD4", max_neg_pmid=80, max_pos_pmid=80, seed=92)
    if not df_9b.empty:
        df_9b = _filter_cd4_far_band(df_9b, cd4_excl)
        _assert_zero_7mer_overlap(df_9b, cd4_k7, "Lockbox 9B CD4+ Memory")
    print(f"  Lockbox 9B (CD4+ Direct Ex Vivo Acute/Recall Memory): n={len(df_9b)} (pos={int((df_9b['label']==1).sum()) if len(df_9b) else 0}, neg={int((df_9b['label']==0).sum()) if len(df_9b) else 0}, alleles={df_9b['canonical_allele'].nunique() if len(df_9b) else 0})", flush=True)

    # --- 9C: Chronic Cancer / TME Direct Ex Vivo CD8+ (Tests M_chronic_PEX vs Terminal T_EX hypothesis!) ---
    print("  Fetching Lockbox 9C (Chronic Cancer / TME Direct Ex Vivo CD8+ 4-digit)...", flush=True)
    urls_9c = []
    for order_s in ("assay_id.desc", "assay_id.asc"):
        for qm in ("like.Positive*", "eq.Negative"):
            for off in (0, 500, 1000):
                urls_9c.append(
                    f"{EXPORT_BASE}&mhc_restriction__class=eq.I&mhc_restriction__name=like.*%3A*"
                    f"&first_in_vivo_process__process_type=eq.Occurrence%20of%20cancer&assay__qualitative_measurement={qm}"
                    f"&select={EXPORT_COLS}&order={order_s}&limit=500&offset={off}"
                )
    raw_9c = _fetch_export_urls(urls_9c, track="cd8", min_len=8, max_len=12)
    if not raw_9c.empty:
        raw_9c["regime"] = "cancer"
    df_9c = _dedup_memory_cohort(raw_9c, "cd8", "LB9C_CAN", max_neg_pmid=80, max_pos_pmid=80, seed=93)
    if not df_9c.empty:
        df_9c = _filter_cd8_far_band(df_9c, used_cd8)
    print(f"  Lockbox 9C (Chronic Cancer Direct Ex Vivo CD8+):     n={len(df_9c)} (pos={int((df_9c['label']==1).sum()) if len(df_9c) else 0}, neg={int((df_9c['label']==0).sum()) if len(df_9c) else 0}, alleles={df_9c['canonical_allele'].nunique() if len(df_9c) else 0})", flush=True)
    used_cd8 |= (set(df_9c["peptide"]) if len(df_9c) else set())

    # --- 9D: Latent Herpesvirus (HCMV + EBV) Direct Ex Vivo CD8+ for Memory Inflation & c20S Proteasome Test ---
    print("  Fetching Lockbox 9D (Latent HCMV/EBV Direct Ex Vivo CD8+ for Memory Inflation & c20S Test)...", flush=True)
    urls_9d = []
    for org_pat in ("*herpesvirus%205*", "*cytomegalo*", "*herpesvirus%204*", "*Epstein*"):
        for qm in ("like.Positive*", "eq.Negative"):
            for off in (0, 500):
                urls_9d.append(
                    f"{EXPORT_BASE}&mhc_restriction__class=eq.I&mhc_restriction__name=like.*%3A*"
                    f"&epitope__source_organism=ilike.{org_pat}&assay__qualitative_measurement={qm}"
                    f"&select={EXPORT_COLS}&order=assay_id.desc&limit=500&offset={off}"
                )
    raw_9d = _fetch_export_urls(urls_9d, track="cd8", min_len=8, max_len=12)
    df_9d = _dedup_memory_cohort(raw_9d, "cd8", "LB9D_LAT", max_neg_pmid=80, max_pos_pmid=80, seed=94)
    if not df_9d.empty:
        df_9d = _filter_cd8_far_band(df_9d, used_cd8)
    print(f"  Lockbox 9D (Latent HCMV/EBV Direct Ex Vivo CD8+):     n={len(df_9d)} (pos={int((df_9d['label']==1).sum()) if len(df_9d) else 0}, neg={int((df_9d['label']==0).sum()) if len(df_9d) else 0}, alleles={df_9d['canonical_allele'].nunique() if len(df_9d) else 0})", flush=True)

    # Save sealed TSVs + SHA-256 manifest
    manifest: dict[str, Any] = {
        "lockbox_version": "5.0-memory-sealed-pre-code",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Sealed BEFORE any v5.0 memory-fate code edits; strictly Direct Ex Vivo via IEDB /tcell_export "
            "(ZERO Primary induction in vitro or Engineered records; bans predicted HLA restriction); "
            "0% overlap with ALL prior CD8+ (edit<3) and CD4+ (7-mer, incl. Suites 1-8 + TLimmuno2)."
        ),
        "cd8_exclusion_peptides": len(cd8_excl),
        "cd4_exclusion_peptides": len(cd4_excl),
        "cohorts": {},
    }
    cohorts = [
        ("lockbox_9a_cd8_exvivo_memory_recall", df_9a, "cd8"),
        ("lockbox_9b_cd4_exvivo_memory_recall", df_9b, "cd4"),
        ("lockbox_9c_cd8_chronic_cancer", df_9c, "cd8"),
        ("lockbox_9d_cd8_latent_cmv_ebv", df_9d, "cd8"),
    ]
    for name, cdf, trk in cohorts:
        p = LOCKBOX_V5_DIR / f"{name}.tsv.gz"
        cdf.to_csv(p, sep="\t", index=False, compression="gzip")
        n_intra = 0
        if len(cdf):
            for _, g in cdf.groupby("canonical_allele"):
                if int((g["label"] == 1).sum()) >= 5 and int((g["label"] == 0).sum()) >= 5:
                    n_intra += 1
        manifest["cohorts"][name] = {
            "file": p.name,
            "track": trk,
            "sha256": _sha256(p),
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()) if len(cdf) else 0,
            "n_neg": int((cdf["label"] == 0).sum()) if len(cdf) else 0,
            "n_alleles": int(cdf["canonical_allele"].nunique()) if len(cdf) else 0,
            "n_alleles_intra_ge5": int(n_intra),
            "min_pub_year": int(cdf["pub_year"].min()) if len(cdf) else None,
            "max_pub_year": int(cdf["pub_year"].max()) if len(cdf) else None,
        }

    # Silently freeze CD8+ v3_final & CD4+ v4.1 baselines on Suite 9 (ZERO metrics printed!)
    print("\n=== Silently Archiving Frozen CD8+ v3_final & CD4+ v4.1 Baselines on Suite 9 ===", flush=True)
    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome(None))
    for name, cdf, trk in cohorts:
        if len(cdf) >= 10:
            _snapshot_frozen_baselines(name, cdf, trk, self_index)

    mpath = LOCKBOX_V5_DIR / "lockbox_v5_memory_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== SEALED VIRGIN MEMORY LOCKBOX SUITE 9 -> {mpath} ===", flush=True)


if __name__ == "__main__":
    main()
