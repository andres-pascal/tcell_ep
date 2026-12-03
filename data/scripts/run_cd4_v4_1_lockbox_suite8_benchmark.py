"""SINGLE-SHOT BLIND BENCHMARK ON VIRGIN LOCKBOX SUITE 8 CD4+ & RETROSPECTIVE AUDIT ON SUITE 7.

STRICT ANTI-FALLACY PROTOCOL:
  PART A — PRIMARY BLIND EVALUATION (VIRGIN LOCKBOX SUITE 8 CD4+, 0% 7-mer overlap with ALL prior sets
           incl. Suite 7 & TLimmuno2 IMM+BA):
    - Cryptographically verifies SHA-256 digests against `lockbox_v4_1_manifest.json` (sealed pre-v4.1).
    - Compares FROZEN `CD4+ v4.1` against pre-edit FROZEN `CD4+ v4` snapshots AND all external SOTA:
      NetMHCIIpan-4.3k EL/BA, MixMHC2pred-2.1, IEDB CD4 7-allele, and TLimmuno2.
    - Evaluates 8A-Tier1-Direct, 8B-Experimental-4Digit, 8AB-Combined-4Digit, 8AB-HardNeg (Caliper
      presentation-matched on %Rank_EL), and 8C-Promiscuous-Virgin (2024-2026 PBMC).
  PART B — TRANSPARENT RETROSPECTIVE DIAGNOSTIC AUDIT ON SUITE 7 (explicitly labeled NON-VIRGIN):
    - Verifies whether the two targeted mechanistic fixes (`BA+EL joint stability` + `Bayes prior-shift`
      using pre-registered `cancer.yaml` 0.08 prior) resolve the exact v4 G2 & G5 issues without regressing
      G1/G3/G4/G6/G7.
"""

from __future__ import annotations
import os

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from run_cd4_v4_lockbox_suite7_benchmark import _df_to_candidates, _evaluate_suite, _rank_score, _sha256  # noqa: E402
from tcell_approach.adapters import NetMHCIIpanAdapter, SubprocessRunner  # noqa: E402
from tcell_approach.adapters.benchmark_tools import (  # noqa: E402
    run_iedb_cd4_7allele,
    run_mixmhc2pred21,
    run_tlimmuno2,
)
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives  # noqa: E402
from tcell_approach.evaluation.head_to_head import expected_calibration_error  # noqa: E402
from tcell_approach.models import apply_bayes_prior_shift, resolve_target_prior_prevalence  # noqa: E402
from tcell_approach.schemas import CompetingCore, HLAPrediction, HostContext, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline, PAUL_7_DR_ALLELES, compute_batch_pan_dr_promiscuity  # noqa: E402

LOCKBOX_S8_DIR = ROOT / "data" / "benchmark_h2h" / "lockbox_v4_1"
LOCKBOX_S7_DIR = ROOT / "data" / "benchmark_h2h" / "lockbox_v4"
FROZEN_V4_SNAP_DIR = ROOT / "outputs" / "benchmark_v4_1_cd4" / "lockbox_v4_1_v4_frozen"
S7_RAW_DIR = ROOT / "outputs" / "benchmark_v4_cd4" / "raw_suite7_scores"
MODELS_V4_DIR = ROOT / "data" / "benchmark_h2h" / "models_v4"
OUT_DIR = ROOT / "outputs" / "benchmark_v4_1_cd4"
RAW_S8_DIR = OUT_DIR / "raw_suite8_scores"
RAW_S8_DIR.mkdir(parents=True, exist_ok=True)


def _load_cached_hla_map(cache_parquet: Path) -> dict[tuple[str, str], HLAPrediction]:
    df_h = pd.read_parquet(cache_parquet)
    hmap: dict[tuple[str, str], HLAPrediction] = {}
    for _, r in df_h.iterrows():
        ccs = []
        if "competing_cores_json" in r and pd.notna(r["competing_cores_json"]):
            try:
                ccs = [CompetingCore(**c) for c in json.loads(str(r["competing_cores_json"]))]
            except Exception:
                ccs = []
        hp = HLAPrediction(
            peptide=str(r["peptide"]),
            canonical_allele=str(r["canonical_allele"]),
            raw_allele=str(r["canonical_allele"]),
            track=TrackType.CD4,
            backbone_name="netmhciipan",
            backbone_version="4.3k",
            status="OK",
            rank_el=float(r["rank_el"]) if pd.notna(r["rank_el"]) else None,
            rank_ba=float(r["rank_ba"]) if pd.notna(r["rank_ba"]) else None,
            score_el=float(r["score_el"]) if pd.notna(r["score_el"]) else None,
            score_ba=float(r["score_ba"]) if pd.notna(r["score_ba"]) else None,
            ic50_nm=float(r["ic50_nm"]) if pd.notna(r["ic50_nm"]) else None,
            binding_core_9mer=str(r["binding_core_9mer"]),
            core_start_idx=int(r["core_start_idx"]),
            core_rel=float(r["core_rel"]) if pd.notna(r["core_rel"]) else None,
            orientation=int(r["orientation"]),
            pfr_n=str(r["pfr_n"]),
            pfr_c=str(r["pfr_c"]),
            distance_to_train=float(r["distance_to_train"]) if pd.notna(r["distance_to_train"]) else 0.0,
            competing_cores=ccs,
        )
        hmap[(hp.peptide, hp.canonical_allele)] = hp
    return hmap


def _score_v41_on_df(
    df: pd.DataFrame,
    v41_bundle: dict[str, Any],
    self_index: SelfToleranceIndex,
    hla_map: dict[tuple[str, str], HLAPrediction],
    prom_map: dict[str, dict[str, Any]],
    is_promiscuous: bool = False,
    apply_regime_prior: bool = False,
) -> dict[str, np.ndarray]:
    eval_df = df.copy()
    if is_promiscuous:
        best_als = []
        for pep_u in eval_df["peptide"].astype(str).str.strip().str.upper():
            pe = prom_map.get(pep_u)
            if pe and pe.get("ranks_7al"):
                best_als.append(PAUL_7_DR_ALLELES[int(np.argmin(pe["ranks_7al"]))])
            else:
                best_als.append(PAUL_7_DR_ALLELES[0])
        eval_df["canonical_allele"] = best_als

    cands = _df_to_candidates(eval_df)
    surv_w = v41_bundle["surviving_stage1_weights"]
    ba_w = float(v41_bundle.get("cd4_ba_rescue_weight", 0.0))

    pipe_ar = CD4TrackPipeline(
        self_index=self_index,
        host_context=HostContext(cd4_mode="allele_restricted"),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=surv_w,
        cd4_ba_rescue_weight=ba_w,
    )
    preds_ar = pipe_ar.score_candidates(cands, precomputed_hla=hla_map, precomputed_promiscuity=prom_map)
    pipe_pr = CD4TrackPipeline(
        self_index=self_index,
        host_context=HostContext(cd4_mode="promiscuous_panel"),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=surv_w,
        cd4_ba_rescue_weight=ba_w,
    )
    preds_pr = pipe_pr.score_candidates(cands, precomputed_hla=hla_map, precomputed_promiscuity=prom_map)

    feat_cols = list(v41_bundle["feature_cols"])
    v41_model = v41_bundle["model"]
    eta_gain = float(v41_bundle["eta_gain"])
    platt_a = float(v41_bundle["platt_a"])
    platt_b = float(v41_bundle["platt_b"])
    pi_dev = float(v41_bundle.get("train_prevalence", 0.5167))

    n = len(df)
    s1_ar = np.full(n, np.nan, dtype=float)
    s1_pr = np.full(n, np.nan, dtype=float)
    s2_ar = np.full(n, np.nan, dtype=float)
    s2_ar_prior = np.full(n, np.nan, dtype=float)
    s2_pr = np.full(n, np.nan, dtype=float)
    eta2_arr = np.full(n, np.nan, dtype=float)
    rk_el = np.full(n, np.nan, dtype=float)
    rk_ba = np.full(n, np.nan, dtype=float)
    p_pres_arr = np.full(n, np.nan, dtype=float)
    prom7_arr = np.full(n, np.nan, dtype=float)
    hv_arr = np.ones(n, dtype=float)

    ok_idx = []
    X_rows = []
    eta1_list = []
    regimes_ok = []
    for i, (pa, pp) in enumerate(zip(preds_ar, preds_pr)):
        if pa.status != "OK":
            continue
        ok_idx.append(i)
        s1_ar[i] = float(pa.p_teff if pa.p_teff is not None else pa.p_pop_response)
        s1_pr[i] = float(pp.p_teff if pp.p_teff is not None else pp.p_pop_response)
        rk_el[i] = float(pa.features.get("rank_el", np.nan))
        rk_ba[i] = float(pa.features.get("rank_ba", np.nan))
        p_pres_arr[i] = float(pa.p_presentation)
        prom7_arr[i] = float(pa.features.get("prom_7allele_score", np.nan))
        hv_arr[i] = float(pa.features.get("hard_veto_multiplier", 1.0))
        eta1_list.append(float(pa.features.get("eta_post_mechanistic", 0.0)))
        X_rows.append({c: float(pa.features.get(c, 0.0)) for c in feat_cols})
        regimes_ok.append(pa.regime.value)

    if ok_idx:
        idx_arr = np.array(ok_idx, dtype=int)
        ml_out = v41_model.predict_with_uncertainty(
            pd.DataFrame(X_rows), np.array(eta1_list, dtype=float), fixed_log_offset=np.zeros(len(ok_idx), dtype=float)
        )
        e2 = ml_out["eta_post_stage2"]
        eta2_arr[idx_arr] = e2

        p_g_ar = np.clip(p_pres_arr[idx_arr], 0.0005, 0.9995)
        raw_ar = np.log(np.clip(p_g_ar * expit(eta_gain * e2), 1e-6, 1.0 - 1e-6))
        prob_dev_ar = expit(platt_a * raw_ar + platt_b)
        s2_ar[idx_arr] = prob_dev_ar * hv_arr[idx_arr]

        # Exact Bayes prior-shift calibration using pre-registered configs/regimes/<regime>.yaml (auto: cancer -> 0.08)!
        prob_prior = np.array(
            [
                apply_bayes_prior_shift(
                    float(prob_dev_ar[j]),
                    pi_dev=pi_dev,
                    pi_target=resolve_target_prior_prevalence(
                        regimes_ok[j],
                        calibration_prior_mode="auto" if apply_regime_prior else "assay_balanced",
                        pi_dev=pi_dev,
                    ),
                )
                for j in range(len(ok_idx))
            ],
            dtype=float,
        )
        s2_ar_prior[idx_arr] = prob_prior * hv_arr[idx_arr]

        p_g_pr = np.clip(prom7_arr[idx_arr], 0.0005, 0.9995) if is_promiscuous else np.clip(0.45 * p_g_ar + 0.55 * prom7_arr[idx_arr], 0.0005, 0.9995)
        raw_pr = np.log(np.clip(p_g_pr * expit(eta_gain * e2), 1e-6, 1.0 - 1e-6))
        s2_pr[idx_arr] = expit(platt_a * raw_pr + platt_b) * hv_arr[idx_arr]

    return {
        "rank_el": rk_el,
        "rank_ba": rk_ba,
        "netmhciipan43_el": _rank_score(rk_el),
        "netmhciipan43_ba": _rank_score(rk_ba),
        "cd4_v4_1_stage1": s1_ar,
        "cd4_v4_1_stage2": s2_ar,
        "cd4_v4_1_stage2_prior": s2_ar_prior,
        "cd4_v4_1_eta_post2": eta2_arr,
        "cd4_v4_1_promiscuous": s2_pr,
        "cd4_v4_1_stage1_promiscuous": s1_pr,
    }


def _score_suite8_cohort(
    cname: str,
    df_c: pd.DataFrame,
    v41_bundle: dict[str, Any],
    self_index: SelfToleranceIndex,
    is_promiscuous: bool = False,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    cache_p = RAW_S8_DIR / f"{cname}_scored.parquet"
    time_p = RAW_S8_DIR / f"{cname}_timings.json"
    if cache_p.exists() and time_p.exists():
        return pd.read_parquet(cache_p), json.loads(time_p.read_text(encoding="utf-8"))

    print(f"\n>>> BLIND VIRGIN SCORING (SUITE 8): {cname} (n={len(df_c)}, pos={int((df_c['label']==1).sum())}, neg={int((df_c['label']==0).sum())}) <<<", flush=True)
    out = df_c.reset_index(drop=True).copy()
    timings: dict[str, dict[str, Any]] = {}

    # 1. Load pre-v4.1 frozen CD4+ v4 snapshot + exact NetMHCIIpan-4.3k & Pan-DR caches
    v4_snap = pd.read_parquet(FROZEN_V4_SNAP_DIR / f"{cname}_v4_frozen.parquet")
    out["cd4_v4_frozen_stage1"] = v4_snap["v4_stage1"].to_numpy(dtype=float)
    out["cd4_v4_frozen_stage2"] = v4_snap["v4_stage2"].to_numpy(dtype=float)
    out["cd4_v4_frozen_promiscuous"] = v4_snap["v4_promiscuous"].to_numpy(dtype=float)
    out["cd4_v4_frozen_eta_post2"] = v4_snap["v4_eta_post2"].to_numpy(dtype=float)

    hla_map = _load_cached_hla_map(FROZEN_V4_SNAP_DIR / f"{cname}_net2_hla_cache.parquet")
    prom_map = json.loads((FROZEN_V4_SNAP_DIR / f"{cname}_prom_cache.json").read_text(encoding="utf-8"))

    # 2. Score FROZEN CD4+ v4.1 on the exact same HLA inputs
    t_v41 = time.perf_counter()
    v41_scores = _score_v41_on_df(out, v41_bundle, self_index, hla_map, prom_map, is_promiscuous=is_promiscuous, apply_regime_prior=True)
    el_v41 = round(time.perf_counter() - t_v41, 2)
    for k, v in v41_scores.items():
        out[k] = v
    timings["cd4_v4_1_stage1"] = {"elapsed_s": el_v41, "peak_ram_mb": None}
    timings["cd4_v4_1_stage2"] = {"elapsed_s": el_v41, "peak_ram_mb": None}
    timings["cd4_v4_1_promiscuous"] = {"elapsed_s": el_v41, "peak_ram_mb": None}

    # 3. External CD4+ SOTA competitors
    for label, fn in [
        ("mixmhc2pred21", lambda d: run_mixmhc2pred21(d, max_workers=4)),
        ("iedb_cd4_7allele", lambda d: run_iedb_cd4_7allele(d, max_workers=4)),
        ("tlimmuno2", run_tlimmuno2),
    ]:
        if is_promiscuous and label in {"mixmhc2pred21", "tlimmuno2"}:
            continue
        try:
            res = fn(out)
            for col, vals in res.scores.items():
                out[col] = vals
                timings[col] = {"elapsed_s": res.elapsed_s, "peak_ram_mb": res.peak_ram_mb}
            print(f"  [{label:18s}]: valid={res.n_valid}/{len(out)} ({res.n_valid/max(1,len(out)):.1%}) time={res.elapsed_s:.1f}s", flush=True)
        except Exception as exc:
            print(f"  [WARN {label} failed]: {exc}", flush=True)

    out.to_parquet(cache_p, index=False)
    time_p.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return out, timings


def _run_suite7_retrospective_audit(
    v41_bundle: dict[str, Any],
    self_index: SelfToleranceIndex,
) -> dict[str, Any]:
    """Transparent NON-VIRGIN retrospective audit on Suite 7 reusing cached SOTA/v4 outputs."""
    print("\n" + "=" * 94)
    print("PART B — RETROSPECTIVE DIAGNOSTIC AUDIT ON SUITE 7 (EXPLICITLY LABELED NON-VIRGIN)")
    print("=" * 94, flush=True)

    runner = SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04", nice_level=10, max_workers=4)
    net2 = NetMHCIIpanAdapter(
        binary_path=os.environ.get("NETMHCIIPAN_BIN", "$HOME/tcell_tools/dtu/netMHCIIpan-4.3/netMHCIIpan"),
        version="4.3k",
        runner=runner,
    )
    retro: dict[str, Any] = {}
    s7_cohorts = [
        ("lockbox_7b_cd4_gold_direct", False, None),
        ("lockbox_7a_cd4_prospective_2025_allele", False, None),
        ("lockbox_7a_cd4_prospective_2025_promiscuous", True, None),
        ("lockbox_7c_cd4_clinical_patients", False, "patient_id"),
        ("lockbox_7c_cd4_clinical_mt_wt", False, None),
    ]
    scored_s7: dict[str, pd.DataFrame] = {}
    for cname, is_prom, pat_col in s7_cohorts:
        df_base = pd.read_parquet(S7_RAW_DIR / f"{cname}_scored.parquet")
        uniq_peps = sorted(df_base["peptide"].astype(str).str.strip().str.upper().unique().tolist())
        prom_map = compute_batch_pan_dr_promiscuity(uniq_peps, use_mixmhc2pred_wsl=True)

        eval_df = df_base.copy()
        if is_prom:
            best_als = [
                PAUL_7_DR_ALLELES[int(np.argmin(prom_map[p]["ranks_7al"]))] if (p in prom_map and prom_map[p].get("ranks_7al")) else PAUL_7_DR_ALLELES[0]
                for p in eval_df["peptide"].astype(str).str.strip().str.upper()
            ]
            eval_df["canonical_allele"] = best_als

        cands = _df_to_candidates(eval_df)
        hla_preds = net2.predict(cands, score_competing_registers=True)
        hla_map = {(hp.peptide, hp.canonical_allele): hp for hp in hla_preds if hp.status == "OK"}
        for hp in hla_preds:
            if hp.status == "OK":
                hla_map[(hp.peptide, hp.raw_allele)] = hp

        v41_s = _score_v41_on_df(
            df_base, v41_bundle, self_index, hla_map, prom_map,
            is_promiscuous=is_prom, apply_regime_prior=(cname == "lockbox_7c_cd4_clinical_patients"),
        )
        for col in ("cd4_v4_1_stage1", "cd4_v4_1_stage2", "cd4_v4_1_stage2_prior", "cd4_v4_1_eta_post2", "cd4_v4_1_promiscuous", "cd4_v4_1_stage1_promiscuous"):
            df_base[col] = v41_s[col]
        scored_s7[cname] = df_base

        if is_prom:
            cols = ["cd4_v4_1_promiscuous", "cd4_v4_promiscuous", "cd4_v4_1_stage1_promiscuous", "iedb_cd4_7allele"]
            ref = "cd4_v4_1_promiscuous"
        else:
            cols = [
                "cd4_v4_1_stage2_prior" if cname == "lockbox_7c_cd4_clinical_patients" else "cd4_v4_1_stage2",
                "cd4_v4_1_stage2" if cname == "lockbox_7c_cd4_clinical_patients" else "cd4_v4_1_stage1",
                "cd4_v4_1_stage1" if cname == "lockbox_7c_cd4_clinical_patients" else "cd4_v4_stage2",
                "cd4_v4_stage2" if cname == "lockbox_7c_cd4_clinical_patients" else "cd4_v4_stage1",
                "cd4_v4_stage1" if cname == "lockbox_7c_cd4_clinical_patients" else "v3_final_stage2",
                "netmhciipan43_el", "netmhciipan43_ba", "mixmhc2pred21", "iedb_cd4_7allele", "tlimmuno2",
            ]
            # Deduplicate preserving order
            cols = list(dict.fromkeys(cols))
            ref = "cd4_v4_1_stage2_prior" if cname == "lockbox_7c_cd4_clinical_patients" else "cd4_v4_1_stage2"
        retro[cname] = _evaluate_suite(f"[RETRO NON-VIRGIN] {cname}", df_base, {}, cols, ref_col=ref, patient_col=pat_col)

    # Retrospective 7B-Direct HardNeg (exact same caliper & seed=42 as Suite 7 benchmark!)
    df_7b = scored_s7["lockbox_7b_cd4_gold_direct"]
    df_7b_hn = sample_presentation_matched_hard_negatives(
        df_7b[df_7b["rank_el"].notna()].reset_index(drop=True),
        neg_per_pos=5, max_rank_el=15.0, caliper_log10_rank=0.30, length_tolerance=3, drop_unmatched_positives=True, seed=42,
    )
    hn_cols = [
        "cd4_v4_1_stage2", "cd4_v4_1_eta_post2", "cd4_v4_1_stage1",
        "cd4_v4_stage2", "cd4_v4_stage1", "netmhciipan43_el", "netmhciipan43_ba", "mixmhc2pred21", "iedb_cd4_7allele", "tlimmuno2",
    ]
    retro["7b_direct_hardneg_retro"] = _evaluate_suite("[RETRO NON-VIRGIN] 7B-Direct HardNeg", df_7b_hn, {}, hn_cols, ref_col="cd4_v4_1_stage2")

    # Explicit raw ECE comparison on 7C-Clinical Patients: v4 vs v4.1 (assay_balanced) vs v4.1 (cancer prior=0.08)!
    df_7c = scored_s7["lockbox_7c_cd4_clinical_patients"]
    y7c = df_7c["label"].to_numpy(int)
    retro["7c_clinical_prior_shift_ece"] = {
        "prevalence_empirical": round(float(np.mean(y7c)), 4),
        "cancer_yaml_prior": 0.08,
        "ece_raw_v4_stage2": round(float(expected_calibration_error(y7c, df_7c["cd4_v4_stage2"].to_numpy(float))), 4),
        "ece_raw_v4_1_stage2_unshifted": round(float(expected_calibration_error(y7c, df_7c["cd4_v4_1_stage2"].to_numpy(float))), 4),
        "ece_raw_v4_1_stage2_prior08": round(float(expected_calibration_error(y7c, df_7c["cd4_v4_1_stage2_prior"].to_numpy(float))), 4),
        "ece_raw_v4_1_stage1": round(float(expected_calibration_error(y7c, df_7c["cd4_v4_1_stage1"].to_numpy(float))), 4),
    }
    print(f"\n  [7C-Patients Prior-Shift Calibration Audit]: {json.dumps(retro['7c_clinical_prior_shift_ece'])}", flush=True)
    return retro


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 94)
    print("PART A — SINGLE-SHOT BLIND OPENING OF SEALED VIRGIN LOCKBOX SUITE 8 CD4+ (CD4+ v4.1 FROZEN)")
    print("=" * 94, flush=True)

    manifest = json.loads((LOCKBOX_S8_DIR / "lockbox_v4_1_manifest.json").read_text(encoding="utf-8"))
    for cname, info in manifest["cohorts"].items():
        fp = LOCKBOX_S8_DIR / info["file"]
        actual = _sha256(fp)
        assert actual == info["sha256"], f"SUITE 8 INTEGRITY FAILURE on {cname}: {actual} != {info['sha256']}"
    print(f"  [SHA-256 VERIFIED] All 3 sealed Virgin Suite 8 cohorts match pre-v4.1 manifest ({manifest['sealed_utc']}).", flush=True)

    v41_bundle = joblib.load(MODELS_V4_DIR / "cd4_stage2_v4_1_le2023.joblib")
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))

    scored_s8: dict[str, pd.DataFrame] = {}
    timings_s8: dict[str, dict[str, Any]] = {}
    for cname, info in manifest["cohorts"].items():
        df_c = pd.read_csv(LOCKBOX_S8_DIR / info["file"], sep="\t")
        scored_s8[cname], timings_s8[cname] = _score_suite8_cohort(
            cname, df_c, v41_bundle, self_index, is_promiscuous=("promiscuous" in cname)
        )

    # Combine 8A + 8B (all confirmed 4-digit virgin CD4+ peptides, 0% overlap with each other and all prior!)
    df_8ab = pd.concat(
        [scored_s8["lockbox_8a_cd4_tier1_direct"], scored_s8["lockbox_8b_cd4_experimental_4digit"]],
        ignore_index=True,
    )
    df_8ab_hn = sample_presentation_matched_hard_negatives(
        df_8ab[df_8ab["rank_el"].notna()].reset_index(drop=True),
        neg_per_pos=5, max_rank_el=15.0, caliper_log10_rank=0.30, length_tolerance=3, drop_unmatched_positives=True, seed=42,
    )

    cols_4d = [
        "cd4_v4_1_stage2", "cd4_v4_1_stage1", "cd4_v4_1_promiscuous",
        "cd4_v4_frozen_stage2", "cd4_v4_frozen_stage1",
        "netmhciipan43_el", "netmhciipan43_ba", "mixmhc2pred21", "iedb_cd4_7allele", "tlimmuno2",
    ]
    cols_hn = [
        "cd4_v4_1_stage2", "cd4_v4_1_eta_post2", "cd4_v4_1_stage1",
        "cd4_v4_frozen_stage2", "cd4_v4_frozen_eta_post2", "cd4_v4_frozen_stage1",
        "netmhciipan43_el", "netmhciipan43_ba", "mixmhc2pred21", "iedb_cd4_7allele", "tlimmuno2",
    ]
    cols_prom = ["cd4_v4_1_promiscuous", "cd4_v4_frozen_promiscuous", "cd4_v4_1_stage1_promiscuous", "iedb_cd4_7allele"]

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "suite8_manifest_sealed_utc": manifest["sealed_utc"],
        "v4_1_model_version": v41_bundle.get("version"),
        "virgin_suite8": {},
    }
    results["virgin_suite8"]["8a_tier1_direct"] = _evaluate_suite(
        "Virgin Lockbox 8A-Tier1-Direct (0% overlap with Suite 1-7 + TLimmuno2)",
        scored_s8["lockbox_8a_cd4_tier1_direct"], timings_s8["lockbox_8a_cd4_tier1_direct"], cols_4d, ref_col="cd4_v4_1_stage2",
    )
    results["virgin_suite8"]["8b_experimental_4digit"] = _evaluate_suite(
        "Virgin Lockbox 8B-Experimental-4Digit (Confirmed 4-digit, NO prediction)",
        scored_s8["lockbox_8b_cd4_experimental_4digit"], timings_s8["lockbox_8b_cd4_experimental_4digit"], cols_4d, ref_col="cd4_v4_1_stage2",
    )
    results["virgin_suite8"]["8ab_combined_4digit"] = _evaluate_suite(
        "Virgin Lockbox 8A+8B Combined 4-Digit (n=150, 0% overlap)",
        df_8ab, {}, cols_4d, ref_col="cd4_v4_1_stage2",
    )
    results["virgin_suite8"]["8ab_hardneg_caliper"] = _evaluate_suite(
        "Virgin Lockbox 8A+8B HardNeg (Caliper Presentation-Matched on %Rank_EL)",
        df_8ab_hn, {}, cols_hn, ref_col="cd4_v4_1_stage2",
    )
    results["virgin_suite8"]["8c_promiscuous_virgin"] = _evaluate_suite(
        "Virgin Lockbox 8C-Promiscuous PBMC (2024-2026 Generic HLA-II, 0% overlap with 7A)",
        scored_s8["lockbox_8c_cd4_promiscuous_virgin"], timings_s8["lockbox_8c_cd4_promiscuous_virgin"], cols_prom, ref_col="cd4_v4_1_promiscuous",
    )

    # PART B: Retrospective Diagnostic Audit on Suite 7 (explicitly non-virgin!)
    results["retrospective_suite7_non_virgin"] = _run_suite7_retrospective_audit(v41_bundle, self_index)

    out_json = OUT_DIR / "lockbox_suite8_cd4_v4_1_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== COMPLETE SUITE 8 BLIND + SUITE 7 RETRO AUDIT SAVED -> {out_json} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
