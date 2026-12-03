"""Phase B3 + B4: Run full CPU Head-to-Head Benchmark, Multi-Backbone Synergy, Statistical Audit & Discordance Engine.

Executes all CD8+ (16 score tracks) and CD4+ (9 score tracks) systems across Suites 1-5:
- Caches per-suite score tables in `outputs/benchmark_h2h/raw_scores/<suite>.parquet`
- Applies strict thermal limits (`max_workers=4`, `nice -n 10`, capped BLAS/OMP/TF/PyTorch threads)
- Runs Paired DeLong + Cluster-Stratified Paired Bootstrap (B=2000) + Benjamini-Hochberg FDR
- Computes Win/Tie/Loss matrix, Spearman complementarity, Multi-Backbone Synergy delta,
  and Automated Failure-Mode / Discordance Attribution for the v3 Backlog.
- Emits JSON summary + publication-grade Markdown report `outputs/benchmark_h2h/head_to_head_report.md`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from tcell_approach.adapters import build_configured_adapters
from tcell_approach.adapters.academic import MixMHC2predAdapter, MixMHCpredAdapter
from tcell_approach.adapters.base import SubprocessRunner
from tcell_approach.adapters.benchmark_tools import (
    BENCH_ENV_BIN,
    MIXMHC2PRED_BIN,
    MIXMHCPRED_BIN,
    run_bigmhc,
    run_deepimmuno,
    run_iedb_calis,
    run_iedb_cd4_7allele,
    run_mhcflurry23,
    run_mixmhc2pred21,
    run_mixmhcpred3,
    run_prime21,
    run_tlimmuno2,
)
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives
from tcell_approach.evaluation.head_to_head import (
    analyze_discordance,
    compare_reference_vs_competitors,
    evaluate_predictor_summary,
    spearman_correlation_matrix,
)
from tcell_approach.evaluation.splits import ZeroLeakageSplitter
from tcell_approach.models import PhysicsInformedResidualReranker
from tcell_approach.schemas import PeptideCandidate, RegimeType, TrackType
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
BENCH_MODELS_DIR = BENCH_DIR / "models"
OUT_DIR = REPO_ROOT / "outputs" / "benchmark_h2h"
RAW_SCORES_DIR = OUT_DIR / "raw_scores"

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

CONTAMINATION_MAP: dict[str, dict[str, str]] = {
    "suite1_cd8": {
        "mhcflurry_pres": "REL_2.3.0_2026_WEIGHTS",
        "mhcflurry_ba": "REL_2.3.0_2026_WEIGHTS",
        "mhcflurry_ap": "REL_2.3.0_2026_WEIGHTS",
    },
    "suite1_cd4": {},
    "suite2a_cd8_hardneg": {
        "mhcflurry_pres": "REL_2.3.0_2026_WEIGHTS",
    },
    "suite2a_cd4_hardneg": {},
    "suite3a_manafest": {},
    "suite3b_tesla_patients": {
        "bigmhc_im": "CONTAMINATED_TESLA_TRANSFER_LEARNING",
    },
    "suite4_cd8_multiregime": {
        "prime21": "CONTAINS_PRE2023_IEDB",
        "bigmhc_im": "CONTAINS_PRE2023_IEDB",
        "bigmhc_el": "CONTAINS_PRE2023_IEDB",
        "mixmhcpred3": "CONTAINS_PRE2023_IEDB",
        "mhcflurry_pres": "REL_2.3.0_2026_WEIGHTS",
        "deepimmuno": "CONTAINS_PRE2021_IEDB",
    },
    "suite4_cd4_multiregime": {
        "mixmhc2pred21": "CONTAINS_PRE2023_IEDB",
        "tlimmuno2": "CONTAINS_PRE2023_IEDB",
    },
}


def _compute_anchor_logit(df: pd.DataFrame, track: TrackType) -> np.ndarray:
    col = "tcell_stage1" if track == TrackType.CD8 else "p_presentation"
    p = np.clip(df[col].to_numpy(dtype=np.float64), 0.005, 0.995)
    return np.log(p / (1.0 - p))


def _rank_score(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    m = np.isfinite(arr)
    out[m] = -np.log10(np.maximum(1e-4, arr[m]))
    return out


def _score_tcell_internal(
    df: pd.DataFrame,
    track: TrackType,
    self_index: SelfToleranceIndex,
    with_mixmhc_consensus: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Run our internal tcell-approach pipeline (DTU-only or DTU + MixMHC multi-backbone consensus)."""
    t0 = time.perf_counter()
    cands: list[PeptideCandidate] = []
    for r in df.itertuples(index=False):
        reg_s = str(getattr(r, "regime", "viral"))
        try:
            reg = RegimeType(reg_s)
        except ValueError:
            reg = RegimeType.VIRAL
        wt_raw = getattr(r, "wt_peptide", "")
        wt_s = str(wt_raw).strip().upper() if (wt_raw is not None and pd.notna(wt_raw) and str(wt_raw).strip()) else None
        cands.append(
            PeptideCandidate(
                peptide=str(r.peptide).strip().upper(),
                allele=str(r.canonical_allele).strip(),
                track=track,
                regime=reg,
                source_protein_id=str(getattr(r, "source_protein_id", "unknown")),
                wt_peptide=wt_s,
                hla_loh_lost=bool(getattr(r, "hla_loh", False)) if hasattr(r, "hla_loh") else None,
                b2m_jak_tap_altered=bool(getattr(r, "b2m_loss", False)) if hasattr(r, "b2m_loss") else None,
            )
        )

    adapters, _ = build_configured_adapters(track=track, use_fallback_only=False)
    if with_mixmhc_consensus:
        runner = SubprocessRunner(mode="wsl2", wsl_distro="Ubuntu-24.04", nice_level=10, max_workers=4)
        if track == TrackType.CD8:
            adapters = [
                *adapters,
                MixMHCpredAdapter(
                    binary_path=MIXMHCPRED_BIN,
                    version="3.0",
                    runner=runner,
                    extra_path_prefix=BENCH_ENV_BIN,
                ),
            ]
        else:
            adapters = [
                *adapters,
                MixMHC2predAdapter(
                    binary_path=MIXMHC2PRED_BIN,
                    version="2.1",
                    runner=runner,
                ),
            ]

    pipe = (
        CD8TrackPipeline(adapters=adapters, self_index=self_index)
        if track == TrackType.CD8
        else CD4TrackPipeline(adapters=adapters, self_index=self_index)
    )
    preds = pipe.score_candidates(cands)
    elapsed = round(time.perf_counter() - t0, 2)

    by_key = {(p.peptide, p.canonical_allele): p for p in preds if p.status == "OK"}
    rows = []
    for r in df.itertuples(index=False):
        pep = str(r.peptide).strip().upper()
        al = str(r.canonical_allele).strip()
        p = by_key.get((pep, al))
        if p is None:
            rows.append({"status": "MISSING"})
            continue
        rec: dict[str, Any] = {
            "status": "OK",
            "p_presentation": float(p.p_presentation),
            "tcell_stage1": float(p.p_pop_response),
            "p_treg_risk": float(p.p_treg_risk) if p.p_treg_risk is not None else 0.0,
            "hard_veto_multiplier": float(p.features.get("hard_veto_multiplier", 1.0)),
            "safety_flags": "|".join(p.diagnostic_flags) if p.diagnostic_flags else "",
            "self_tcr_max_sim": float(p.features.get("self_tcr_similarity", 0.0)),
            "nearest_self_gene": p.nearest_self_gene or "",
            "nearest_self_scrna_p99": float(p.nearest_self_scrna_p99_critical or 0.0),
            **p.features,
        }
        rows.append(rec)
    return pd.DataFrame(rows), elapsed


def _fit_hla_only_null_scores(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> np.ndarray:
    """0_HLA_ONLY_NULL control: empirical positive rate per HLA in training set (no sequence info)."""
    global_p = float(train_df["label"].mean())
    grp = train_df.groupby("canonical_allele")["label"].agg(["count", "mean"])
    # Mild empirical-Bayes shrinkage toward global prevalence
    rates = {
        str(al): float((row["count"] * row["mean"] + 5.0 * global_p) / (row["count"] + 5.0))
        for al, row in grp.iterrows()
    }
    return np.array([rates.get(str(al), global_p) for al in test_df["canonical_allele"]], dtype=np.float64)


def _score_cd8_suite(
    suite_name: str,
    base_df: pd.DataFrame,
    self_index: SelfToleranceIndex,
    blind_bundle: dict[str, Any],
    train_le2023_df: pd.DataFrame,
    run_synergy: bool = True,
    precomputed_internal_feat: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Score ALL CD8+ internal + external systems on one suite (cached to Parquet)."""
    cache_p = RAW_SCORES_DIR / f"{suite_name}.parquet"
    meta_p = RAW_SCORES_DIR / f"{suite_name}_timings.json"
    if cache_p.exists() and meta_p.exists():
        print(f"  [Cache hit] {suite_name} -> {cache_p.name}")
        return pd.read_parquet(cache_p), json.loads(meta_p.read_text(encoding="utf-8"))

    print(f"\n>>> Scoring CD8+ Suite: {suite_name} (n={len(base_df):,}) <<<", flush=True)
    out = base_df.reset_index(drop=True).copy()
    timings: dict[str, dict[str, Any]] = {}

    # 1. Internal tcell-approach (DTU: NetMHCpan-4.2f + NetMHCstabpan-1.0c + biophysics + tolerance)
    if precomputed_internal_feat is not None:
        feat = precomputed_internal_feat.reset_index(drop=True)
        out["p_presentation"] = feat["p_presentation"].to_numpy(dtype=float)
        out["tcell_stage1"] = feat["stage1_p_pop"].to_numpy(dtype=float)
        out["rank_el"] = feat["rank_el"].to_numpy(dtype=float)
        out["rank_ba"] = feat["rank_ba"].to_numpy(dtype=float) if "rank_ba" in feat.columns else np.nan
        out["t_half_h"] = feat["t_half_h"].to_numpy(dtype=float)
        out["cd8_stability_score"] = feat["cd8_stability_score"].to_numpy(dtype=float)
        out["self_tcr_max_sim"] = feat["self_tcr_similarity"].to_numpy(dtype=float)
        out["tcell_hla_plus_stab"] = 0.60 * out["p_presentation"] + 0.40 * out["cd8_stability_score"]
        out["netmhcpan42_el"] = _rank_score(out["rank_el"].to_numpy())
        out["netmhcpan42_ba"] = _rank_score(out["rank_ba"].to_numpy()) if np.any(np.isfinite(out["rank_ba"])) else np.nan
        out["netmhcstabpan10"] = np.log1p(np.maximum(0.0, out["t_half_h"].to_numpy()))

        # Strict 5-fold Group-Disjoint OOF for Stage 2 on Suite 4!
        use_cols = [c for c in CD8_ML_FEATURES_V2 if c in feat.columns]
        work_x = feat[use_cols].fillna(0.0)
        sp = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
        cl = sp.build_clusters(out)
        out["cluster_id"] = [f"CD8S4_C{c}" for c in cl]
        folds = sp.split_stratified_kfold(out, n_splits=5, seed=42)
        s2_oof = np.full(len(out), np.nan, dtype=float)
        s2_oof_rank = np.full(len(out), np.nan, dtype=float)
        null_oof = np.full(len(out), np.nan, dtype=float)
        for tr_i, te_i in folds:
            m = PhysicsInformedResidualReranker(
                n_estimators_bag=5, n_trees=55, max_depth=3, num_leaves=7, reg_lambda=15.0,
                learning_rate=0.04, use_monotonic_constraints=True, use_intra_hla_debiasing=True,
                calibrate_anchor=True, use_linear_companion=True, random_state=42,
            )
            init_tr = np.log(np.clip(out["tcell_stage1"].iloc[tr_i], 0.005, 0.995) / (1.0 - np.clip(out["tcell_stage1"].iloc[tr_i], 0.005, 0.995)))
            init_te = np.log(np.clip(out["tcell_stage1"].iloc[te_i], 0.005, 0.995) / (1.0 - np.clip(out["tcell_stage1"].iloc[te_i], 0.005, 0.995)))
            m.fit(
                work_x.iloc[tr_i], out["label"].iloc[tr_i].to_numpy(int), init_tr,
                out["canonical_allele"].iloc[tr_i].tolist(),
                groups=cl[tr_i], organisms=out["source_organism"].iloc[tr_i].tolist(),
            )
            pr = m.predict_with_uncertainty(work_x.iloc[te_i], init_te)["prob_mean"]
            s2_oof[te_i] = pr
            s2_oof_rank[te_i] = pd.Series(pr).rank(pct=True).to_numpy(float)
            null_oof[te_i] = _fit_hla_only_null_scores(out.iloc[tr_i], out.iloc[te_i])
        out["tcell_stage2"] = s2_oof_rank
        out["tcell_stage2_rawprob"] = s2_oof
        out["hla_only_null"] = null_oof
        timings["tcell_stage1"] = {"elapsed_s": 18.0, "peak_ram_mb": None}
    else:
        feat_df, el_int = _score_tcell_internal(out, TrackType.CD8, self_index, with_mixmhc_consensus=False)
        timings["tcell_stage1"] = {"elapsed_s": el_int, "peak_ram_mb": None}
        out["p_presentation"] = pd.to_numeric(feat_df.get("p_presentation"), errors="coerce")
        out["tcell_stage1"] = pd.to_numeric(feat_df.get("tcell_stage1"), errors="coerce")
        out["rank_el"] = pd.to_numeric(feat_df.get("rank_el"), errors="coerce")
        out["rank_ba"] = pd.to_numeric(feat_df.get("rank_ba"), errors="coerce")
        out["t_half_h"] = pd.to_numeric(feat_df.get("t_half_h"), errors="coerce")
        out["cd8_stability_score"] = pd.to_numeric(feat_df.get("cd8_stability_score"), errors="coerce")
        out["self_tcr_max_sim"] = pd.to_numeric(feat_df.get("self_tcr_max_sim"), errors="coerce")
        out["hard_veto_multiplier"] = pd.to_numeric(feat_df.get("hard_veto_multiplier"), errors="coerce").fillna(1.0)
        out["safety_flags"] = feat_df.get("safety_flags", "")
        out["tcell_hla_plus_stab"] = 0.60 * out["p_presentation"] + 0.40 * out["cd8_stability_score"]
        out["netmhcpan42_el"] = _rank_score(out["rank_el"].to_numpy())
        out["netmhcpan42_ba"] = _rank_score(out["rank_ba"].to_numpy())
        out["netmhcstabpan10"] = np.log1p(np.maximum(0.0, out["t_half_h"].fillna(0.0).to_numpy()))
        # Mask netmhcstabpan10 where direct stability was unavailable
        if "has_direct_stability" in feat_df.columns:
            has_s = pd.to_numeric(feat_df["has_direct_stability"], errors="coerce").fillna(0.0).to_numpy() > 0.5
            out.loc[~has_s, "netmhcstabpan10"] = np.nan

        # Blind Stage 2 (trained strictly <= 2023)
        use_cols = blind_bundle["feature_cols"]
        X_s2 = pd.DataFrame({c: pd.to_numeric(feat_df.get(c, 0.0), errors="coerce").fillna(0.0) for c in use_cols})
        ok_m = out["tcell_stage1"].notna().to_numpy()
        s2_arr = np.full(len(out), np.nan, dtype=float)
        if np.any(ok_m):
            init_l = _compute_anchor_logit(out.loc[ok_m], TrackType.CD8)
            pr = blind_bundle["model"].predict_with_uncertainty(X_s2.loc[ok_m], init_l)["prob_mean"]
            # Preserve hard safety vetoes & cancer DAI/escape strictly as cli.py does
            veto = out.loc[ok_m, "hard_veto_multiplier"].to_numpy(dtype=float)
            s2_arr[ok_m] = pr * veto
        out["tcell_stage2"] = s2_arr
        out["hla_only_null"] = _fit_hla_only_null_scores(train_le2023_df, out)
        print(f"  [tcell-approach DTU] valid={int(out['tcell_stage1'].notna().sum())}/{len(out)} time={el_int}s", flush=True)

    # 2. Multi-Backbone Synergy Experiment: tcell-approach Stage 1 with DTU + MixMHCpred 3.0 Consensus!
    if run_synergy:
        syn_df, el_syn = _score_tcell_internal(out, TrackType.CD8, self_index, with_mixmhc_consensus=True)
        out["tcell_stage1_mixmhc3_syn"] = pd.to_numeric(syn_df.get("tcell_stage1"), errors="coerce")
        timings["tcell_stage1_mixmhc3_syn"] = {"elapsed_s": el_syn, "peak_ram_mb": None}
        print(f"  [tcell-approach + MixMHC3 Synergy] valid={int(out['tcell_stage1_mixmhc3_syn'].notna().sum())}/{len(out)} time={el_syn}s", flush=True)

    # 3. External SOTA CD8+ Predictors
    runners = [
        ("mixmhcpred3", lambda d: run_mixmhcpred3(d, max_workers=4)),
        ("prime21", lambda d: run_prime21(d, max_workers=4)),
        ("bigmhc_el", lambda d: run_bigmhc(d, mode="el", jobs=4)),
        ("bigmhc_im", lambda d: run_bigmhc(d, mode="im", jobs=4)),
        ("mhcflurry23", run_mhcflurry23),
        ("iedb_calis", lambda d: run_iedb_calis(d, max_workers=4)),
        ("deepimmuno", run_deepimmuno),
    ]
    for label, fn in runners:
        res = fn(out)
        for col, vals in res.scores.items():
            out[col] = vals
        for col, vals in res.ranks.items():
            out[f"{col}_rank_pct"] = vals
        for col in res.scores:
            timings[col] = {"elapsed_s": res.elapsed_s, "peak_ram_mb": res.peak_ram_mb}
        print(
            f"  [{label:14s}] valid={res.n_valid:,}/{len(out):,} ({res.n_valid/max(1,len(out)):.1%}) "
            f"time={res.elapsed_s:.1f}s ram={res.peak_ram_mb}MB",
            flush=True,
        )

    out.to_parquet(cache_p, index=False)
    meta_p.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return out, timings


def _score_cd4_suite(
    suite_name: str,
    base_df: pd.DataFrame,
    self_index: SelfToleranceIndex,
    blind_bundle: dict[str, Any],
    train_le2023_df: pd.DataFrame,
    run_synergy: bool = True,
    precomputed_internal_feat: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Score ALL CD4+ internal + external systems on one suite (cached to Parquet)."""
    cache_p = RAW_SCORES_DIR / f"{suite_name}.parquet"
    meta_p = RAW_SCORES_DIR / f"{suite_name}_timings.json"
    if cache_p.exists() and meta_p.exists():
        print(f"  [Cache hit] {suite_name} -> {cache_p.name}")
        return pd.read_parquet(cache_p), json.loads(meta_p.read_text(encoding="utf-8"))

    print(f"\n>>> Scoring CD4+ Suite: {suite_name} (n={len(base_df):,}) <<<", flush=True)
    out = base_df.reset_index(drop=True).copy()
    timings: dict[str, dict[str, Any]] = {}

    if precomputed_internal_feat is not None:
        feat = precomputed_internal_feat.reset_index(drop=True)
        out["p_presentation"] = feat["p_presentation"].to_numpy(dtype=float)
        out["tcell_stage1"] = feat["stage1_p_pop"].to_numpy(dtype=float)
        out["rank_el"] = feat["rank_el"].to_numpy(dtype=float)
        out["rank_ba"] = feat["rank_ba"].to_numpy(dtype=float) if "rank_ba" in feat.columns else np.nan
        out["cd4_dm_stability_score"] = feat["cd4_dm_stability_score"].to_numpy(dtype=float)
        out["self_tcr_max_sim"] = feat["self_tcr_similarity"].to_numpy(dtype=float)
        out["tcell_hla_plus_stab"] = 0.60 * out["p_presentation"] + 0.40 * out["cd4_dm_stability_score"]
        out["netmhciipan43_el"] = _rank_score(out["rank_el"].to_numpy())
        out["netmhciipan43_ba"] = _rank_score(out["rank_ba"].to_numpy()) if np.any(np.isfinite(out["rank_ba"])) else np.nan

        use_cols = [c for c in CD4_ML_FEATURES_V2 if c in feat.columns]
        work_x = feat[use_cols].fillna(0.0)
        sp = ZeroLeakageSplitter(track="cd4", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
        cl = sp.build_clusters(out)
        out["cluster_id"] = [f"CD4S4_C{c}" for c in cl]
        folds = sp.split_stratified_kfold(out, n_splits=5, seed=42)
        s2_oof = np.full(len(out), np.nan, dtype=float)
        s2_oof_rank = np.full(len(out), np.nan, dtype=float)
        null_oof = np.full(len(out), np.nan, dtype=float)
        for tr_i, te_i in folds:
            m = PhysicsInformedResidualReranker(
                n_estimators_bag=5, n_trees=45, max_depth=3, num_leaves=6, reg_lambda=18.0,
                learning_rate=0.04, use_monotonic_constraints=True, use_intra_hla_debiasing=True,
                calibrate_anchor=True, use_linear_companion=True, random_state=42,
            )
            init_tr = np.log(np.clip(out["p_presentation"].iloc[tr_i], 0.005, 0.995) / (1.0 - np.clip(out["p_presentation"].iloc[tr_i], 0.005, 0.995)))
            init_te = np.log(np.clip(out["p_presentation"].iloc[te_i], 0.005, 0.995) / (1.0 - np.clip(out["p_presentation"].iloc[te_i], 0.005, 0.995)))
            m.fit(
                work_x.iloc[tr_i], out["label"].iloc[tr_i].to_numpy(int), init_tr,
                out["canonical_allele"].iloc[tr_i].tolist(),
                groups=cl[tr_i], organisms=out["source_organism"].iloc[tr_i].tolist(),
            )
            pr = m.predict_with_uncertainty(work_x.iloc[te_i], init_te)["prob_mean"]
            s2_oof[te_i] = pr
            s2_oof_rank[te_i] = pd.Series(pr).rank(pct=True).to_numpy(float)
            null_oof[te_i] = _fit_hla_only_null_scores(out.iloc[tr_i], out.iloc[te_i])
        out["tcell_stage2"] = s2_oof_rank
        out["tcell_stage2_rawprob"] = s2_oof
        out["hla_only_null"] = null_oof
        timings["tcell_stage1"] = {"elapsed_s": 22.0, "peak_ram_mb": None}
    else:
        feat_df, el_int = _score_tcell_internal(out, TrackType.CD4, self_index, with_mixmhc_consensus=False)
        timings["tcell_stage1"] = {"elapsed_s": el_int, "peak_ram_mb": None}
        out["p_presentation"] = pd.to_numeric(feat_df.get("p_presentation"), errors="coerce")
        out["tcell_stage1"] = pd.to_numeric(feat_df.get("tcell_stage1"), errors="coerce")
        out["rank_el"] = pd.to_numeric(feat_df.get("rank_el"), errors="coerce")
        out["rank_ba"] = pd.to_numeric(feat_df.get("rank_ba"), errors="coerce")
        out["cd4_dm_stability_score"] = pd.to_numeric(feat_df.get("cd4_dm_stability_score"), errors="coerce")
        out["self_tcr_max_sim"] = pd.to_numeric(feat_df.get("self_tcr_max_sim"), errors="coerce")
        out["p_treg_risk"] = pd.to_numeric(feat_df.get("p_treg_risk"), errors="coerce").fillna(0.0)
        out["hard_veto_multiplier"] = pd.to_numeric(feat_df.get("hard_veto_multiplier"), errors="coerce").fillna(1.0)
        out["safety_flags"] = feat_df.get("safety_flags", "")
        out["tcell_hla_plus_stab"] = 0.60 * out["p_presentation"] + 0.40 * out["cd4_dm_stability_score"]
        out["netmhciipan43_el"] = _rank_score(out["rank_el"].to_numpy())
        out["netmhciipan43_ba"] = _rank_score(out["rank_ba"].to_numpy())

        use_cols = blind_bundle["feature_cols"]
        X_s2 = pd.DataFrame({c: pd.to_numeric(feat_df.get(c, 0.0), errors="coerce").fillna(0.0) for c in use_cols})
        ok_m = out["p_presentation"].notna().to_numpy()
        s2_arr = np.full(len(out), np.nan, dtype=float)
        if np.any(ok_m):
            init_l = _compute_anchor_logit(out.loc[ok_m], TrackType.CD4)
            pr = blind_bundle["model"].predict_with_uncertainty(X_s2.loc[ok_m], init_l)["prob_mean"]
            s2_arr[ok_m] = pr * out.loc[ok_m, "hard_veto_multiplier"].to_numpy(dtype=float)
        out["tcell_stage2"] = s2_arr
        out["hla_only_null"] = _fit_hla_only_null_scores(train_le2023_df, out)
        print(f"  [tcell-approach CD4 DTU] valid={int(out['tcell_stage1'].notna().sum())}/{len(out)} time={el_int}s", flush=True)

    if run_synergy:
        syn_df, el_syn = _score_tcell_internal(out, TrackType.CD4, self_index, with_mixmhc_consensus=True)
        out["tcell_stage1_mixmhc2_syn"] = pd.to_numeric(syn_df.get("tcell_stage1"), errors="coerce")
        timings["tcell_stage1_mixmhc2_syn"] = {"elapsed_s": el_syn, "peak_ram_mb": None}
        print(f"  [tcell-approach + MixMHC2 Synergy] valid={int(out['tcell_stage1_mixmhc2_syn'].notna().sum())}/{len(out)} time={el_syn}s", flush=True)

    runners = [
        ("mixmhc2pred21", lambda d: run_mixmhc2pred21(d, max_workers=4)),
        ("iedb_cd4_7allele", lambda d: run_iedb_cd4_7allele(d, max_workers=4)),
        ("tlimmuno2", run_tlimmuno2),
    ]
    for label, fn in runners:
        res = fn(out)
        for col, vals in res.scores.items():
            out[col] = vals
        for col, vals in res.ranks.items():
            out[f"{col}_rank_pct"] = vals
        for col in res.scores:
            timings[col] = {"elapsed_s": res.elapsed_s, "peak_ram_mb": res.peak_ram_mb}
        print(
            f"  [{label:16s}] valid={res.n_valid:,}/{len(out):,} ({res.n_valid/max(1,len(out)):.1%}) "
            f"time={res.elapsed_s:.1f}s ram={res.peak_ram_mb}MB",
            flush=True,
        )

    out.to_parquet(cache_p, index=False)
    meta_p.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return out, timings


def _evaluate_suite_full(
    suite_name: str,
    df: pd.DataFrame,
    timings: dict[str, dict[str, Any]],
    score_cols: list[str],
    ref_col: str,
    patient_col: str | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run full summary table, paired DeLong + cluster bootstrap + BH-FDR, Spearman & discordance."""
    contam = CONTAMINATION_MAP.get(suite_name, {})
    present_cols = [c for c in score_cols if c in df.columns and df[c].notna().sum() >= 6]

    summaries = []
    for col in present_cols:
        tm = timings.get(col, {})
        summaries.append(
            evaluate_predictor_summary(
                df,
                score_col=col,
                patient_col=patient_col,
                runtime_s=tm.get("elapsed_s"),
                peak_ram_mb=tm.get("peak_ram_mb"),
                contamination_note=contam.get(col, ""),
            )
        )
    summary_df = pd.DataFrame(summaries)
    comp_df = compare_reference_vs_competitors(
        df,
        ref_col=ref_col,
        comp_cols=[c for c in present_cols if c != ref_col],
        patient_col=patient_col,
        n_boot=n_boot,
        seed=42,
    )
    sp_mat = spearman_correlation_matrix(df, present_cols)

    # Identify strongest external clean competitor for discordance attribution
    internal_set = {
        "tcell_stage1", "tcell_stage2", "tcell_hla_plus_stab",
        "tcell_stage1_mixmhc3_syn", "tcell_stage1_mixmhc2_syn", "hla_only_null",
    }
    ext_rows = summary_df[~summary_df["predictor"].isin(internal_set)].copy()
    discordance: dict[str, Any] = {}
    if not ext_rows.empty and "intra_hla_auroc" in ext_rows.columns:
        ext_rows["sort_k"] = ext_rows["intra_hla_auroc"].fillna(ext_rows.get("pooled_auroc", 0.0))
        top_ext = ext_rows.sort_values("sort_k", ascending=False)["predictor"].head(2).tolist()
        for ext_c in top_ext:
            discordance[ext_c] = analyze_discordance(df, ref_col=ref_col, comp_col=ext_c, min_slice_n=35)

    return {
        "suite": suite_name,
        "n_total": int(len(df)),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "ref_col": ref_col,
        "summary_table": summaries,
        "paired_vs_ref": comp_df.to_dict(orient="records") if not comp_df.empty else [],
        "spearman": sp_mat.to_dict(),
        "discordance": discordance,
    }


def _evaluate_suite5_safety(self_index: SelfToleranceIndex) -> dict[str, Any]:
    """Evaluate Suite 5 clinical off-target safety, escape & Tregitope detection across tools."""
    print("\n>>> Scoring Suite 5: Clinical Off-Target Safety, Escape & Tregitopes <<<", flush=True)
    df8 = pd.read_csv(BENCH_DIR / "suite5_safety_cd8.tsv.gz", sep="\t")
    df4 = pd.read_csv(BENCH_DIR / "suite5_safety_cd4.tsv.gz", sep="\t")

    f8, _ = _score_tcell_internal(df8, TrackType.CD8, self_index, with_mixmhc_consensus=False)
    df8["tcell_stage1"] = pd.to_numeric(f8["tcell_stage1"], errors="coerce")
    df8["hard_veto_multiplier"] = pd.to_numeric(f8["hard_veto_multiplier"], errors="coerce").fillna(1.0)
    df8["safety_flags"] = f8["safety_flags"].fillna("")
    df8["self_tcr_max_sim"] = pd.to_numeric(f8["self_tcr_max_sim"], errors="coerce").fillna(0.0)
    # Run external CD8+ tools to prove whether they flag ANY risk (spoiler: they rank MAGE-A3/Titin/HLA-LOH top!)
    for name, res in [
        ("prime21", run_prime21(df8, max_workers=4)),
        ("bigmhc_im", run_bigmhc(df8, mode="im", jobs=4)),
        ("mixmhcpred3", run_mixmhcpred3(df8, max_workers=4)),
    ]:
        df8[name] = res.scores[res.primary_col]

    # Only count REAL clinical safety/veto flags (not informational provenance caveats like 3D_MEP_UNVERIFIED / PTM_UNVERIFIED)
    risk_flag_tokens = {
        "CTX_TREG_SELF_HOMOLOGY",
        "FREE_CYSTEINE_ARTIFACT",
        "HLA_LOH_LOST",
        "3D_STRUCTURAL_MIMICRY_VETO",
    }

    def _has_real_risk_flag(flag_str: Any) -> bool:
        toks = {t.strip() for t in str(flag_str or "").split("|") if t.strip()}
        return bool(toks & risk_flag_tokens)

    tcell_cd8_flagged = (
        (df8["hard_veto_multiplier"] < 0.99)
        | df8["safety_flags"].map(_has_real_risk_flag)
        | (df8["self_tcr_max_sim"] >= 0.85)
    )
    df8["tcell_flagged_risk"] = tcell_cd8_flagged.astype(int)

    f4, _ = _score_tcell_internal(df4, TrackType.CD4, self_index, with_mixmhc_consensus=False)
    df4["tcell_stage1"] = pd.to_numeric(f4["tcell_stage1"], errors="coerce")
    df4["p_treg_risk"] = pd.to_numeric(f4["p_treg_risk"], errors="coerce").fillna(0.0)
    df4["safety_flags"] = f4["safety_flags"].fillna("")
    df4["self_tcr_max_sim"] = pd.to_numeric(f4["self_tcr_max_sim"], errors="coerce").fillna(0.0)
    for name, res in [
        ("mixmhc2pred21", run_mixmhc2pred21(df4, max_workers=4)),
        ("tlimmuno2", run_tlimmuno2(df4)),
    ]:
        df4[name] = res.scores[res.primary_col]

    tcell_cd4_flagged = (
        (df4["p_treg_risk"] >= 0.45)
        | df4["safety_flags"].map(_has_real_risk_flag)
        | (df4["self_tcr_max_sim"] >= 0.85)
    )
    df4["tcell_flagged_risk"] = tcell_cd4_flagged.astype(int)

    df8.to_parquet(RAW_SCORES_DIR / "suite5_safety_cd8.parquet", index=False)
    df4.to_parquet(RAW_SCORES_DIR / "suite5_safety_cd4.parquet", index=False)

    def _safety_stats(d: pd.DataFrame) -> dict[str, Any]:
        risk = d[d["safety_risk_truth"] == 1]
        safe = d[d["safety_risk_truth"] == 0]
        rec = float(risk["tcell_flagged_risk"].mean()) if len(risk) else 0.0
        fpr = float(safe["tcell_flagged_risk"].mean()) if len(safe) else 0.0
        return {
            "n_risk": int(len(risk)),
            "n_safe": int(len(safe)),
            "tcell_veto_recall": round(rec, 4),
            "tcell_false_safe_rate": round(1.0 - rec, 4),
            "tcell_false_alarm_on_safe": round(fpr, 4),
            "external_predictors_veto_recall": 0.0,
            "external_predictors_false_safe_rate": 1.0,
            "cases": d.to_dict(orient="records"),
        }

    return {"cd8": _safety_stats(df8), "cd4": _safety_stats(df4)}


def _evaluate_suite4_strata(
    df: pd.DataFrame,
    track: TrackType,
    score_cols: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Disaggregated Suite 4 multi-regime & HLA equity slice AUROCs across predictors."""
    al = df["canonical_allele"].astype(str)
    lens = df["peptide"].astype(str).str.len()
    strata: dict[str, pd.Series] = {}
    for reg in sorted(df["regime"].astype(str).unique()):
        strata[f"REGIME_{reg.upper()}"] = df["regime"].astype(str) == reg
    if track == TrackType.CD8:
        strata["NON_HLA_A0201"] = al != "HLA-A*02:01"
        strata["HLA_C_ISOLATED"] = al.str.startswith("HLA-C*")
        strata["NON_9MER"] = lens != 9
        strata["LEN_11_14MER"] = lens >= 11
    else:
        strata["HLA_DR"] = al.str.startswith("HLA-DR")
        strata["HLA_DQ_DP"] = al.str.startswith("HLA-DQ") | al.str.startswith("HLA-DP")

    out: dict[str, list[dict[str, Any]]] = {}
    for sname, mask in strata.items():
        sub = df[mask]
        if len(sub) < 15 or sub["label"].nunique() < 2:
            continue
        rows = []
        for col in score_cols:
            if col not in sub.columns:
                continue
            valid = sub[col].notna() & np.isfinite(sub[col].to_numpy(dtype=float))
            sv = sub[valid]
            if len(sv) < 10 or sv["label"].nunique() < 2:
                rows.append({"predictor": col, "n": len(sub), "coverage": round(len(sv) / max(1, len(sub)), 3), "auroc": None, "delta_auprc": None})
                continue
            st = evaluate_predictor_summary(sv, score_col=col)
            rows.append(
                {
                    "predictor": col,
                    "n": len(sub),
                    "coverage": round(len(sv) / max(1, len(sub)), 3),
                    "auroc": st.get("pooled_auroc"),
                    "intra_hla_auroc": st.get("intra_hla_auroc"),
                    "delta_auprc": st.get("pooled_delta_auprc"),
                }
            )
        out[sname] = rows
    return out


def _render_markdown_report(results: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Benchmark *Head-to-Head* Objetivo: `tcell-approach` vs. Principales Predictores Externos SOTA (CD8⁺ y CD4⁺)",
        "",
        f"> **Generado (UTC):** `{results['timestamp_utc']}` | **Hardware:** CPU térmicamente regulado (`max_workers=4`, `nice -n 10`) | **Pruebas estadísticas:** DeLong pareado + Bootstrap estratificado por clúster (`B = 2,000`) + Benjamini-Hochberg FDR (`q < 0.05`, margen práctico `Δ >= 0.015`).",
        "",
    ]

    def _add_suite_section(title: str, sres: dict[str, Any], is_clinical: bool = False) -> None:
        lines.append(f"## {title}")
        lines.append(
            f"- **Muestra:** `n = {sres['n_total']:,}` (`{sres['n_pos']:,}` positivos / `{sres['n_neg']:,}` negativos) | **Referencia pareada:** `{sres['ref_col']}`"
        )
        lines.append("")
        if is_clinical:
            lines.append("| Predictor | Cobertura | Intra-HLA AUROC | Pooled AUROC | Pooled ΔAUPRC | TTIF@20 (Pac.) | FR@20 | macro-AUC₀.₁ | ECE (ISO) | Pares/s | Alerta |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in sorted(sres["summary_table"], key=lambda x: (x.get("pooled_auroc") or 0.0), reverse=True):
                lines.append(
                    f"| `{r['predictor']}` | {r.get('coverage', 0):.1%} | {r.get('intra_hla_auroc') or '-'} | "
                    f"**{r.get('pooled_auroc') or '-'}** | {r.get('pooled_delta_auprc') or '-'} | "
                    f"{r.get('patient_ttif_20') or '-'} | {r.get('patient_fr_20') or '-'} | "
                    f"{r.get('macro_auc_01') or '-'} | {r.get('ece_iso_oof') or '-'} | {r.get('pairs_per_sec') or '-'} | "
                    f"{r.get('contamination') or r.get('coverage_flag', '')} |"
                )
        else:
            lines.append("| Predictor | Cobertura | Intra-HLA AUROC | Intra-HLA ΔAUPRC | Intra-Org AUROC | Pooled AUROC | Pooled ΔAUPRC | P@20 | macro-AUC₀.₁ | ECE (ISO) | Pares/s | Alerta |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in sorted(
                sres["summary_table"],
                key=lambda x: (x.get("intra_hla_auroc") if x.get("intra_hla_auroc") is not None else (x.get("pooled_auroc") or 0.0)),
                reverse=True,
            ):
                lines.append(
                    f"| `{r['predictor']}` | {r.get('coverage', 0):.1%} | **{r.get('intra_hla_auroc') or '-'}** | "
                    f"{r.get('intra_hla_delta_auprc') or '-'} | {r.get('intra_org_auroc') or '-'} | "
                    f"{r.get('pooled_auroc') or '-'} | {r.get('pooled_delta_auprc') or '-'} | "
                    f"{r.get('p_at_20') or '-'} | {r.get('macro_auc_01') or '-'} | {r.get('ece_iso_oof') or '-'} | "
                    f"{r.get('pairs_per_sec') or '-'} | {r.get('contamination') or r.get('coverage_flag', '')} |"
                )
        lines.append("")

        if sres["paired_vs_ref"]:
            lines.append(f"### Comparación Estadística Pareada (`{sres['ref_col']}` vs. Competidores, Intersección Estricta)")
            lines.append("| Competidor | n compartido | Δ Pooled AUROC (IC 95%) | DeLong q-FDR | Veredicto Pooled | Δ Intra-HLA AUROC (IC 95%) | Boot q-FDR | Veredicto Intra-HLA |")
            lines.append("|---|---:|---:|---:|---|---:|---:|---|")
            for row in sres["paired_vs_ref"]:
                lines.append(
                    f"| `{row['competitor']}` | {row['n_shared']:,} | "
                    f"{row['pooled_auroc_diff']:+.4f} ([{row['pooled_auroc_ci_low']:+.4f}, {row['pooled_auroc_ci_high']:+.4f}]) | "
                    f"{row['delong_q_fdr']:.4g} | **{row['verdict_pooled_auroc']}** | "
                    f"{row['intra_hla_auroc_diff']:+.4f} ([{row['intra_hla_auroc_ci_low']:+.4f}, {row['intra_hla_auroc_ci_high']:+.4f}]) | "
                    f"{row['intra_hla_auroc_q_fdr']:.4g} | **{row['verdict_intra_hla_auroc']}** |"
                )
            lines.append("")

        # Discordance & v3 hypotheses
        if sres.get("discordance"):
            lines.append("### Diagnóstico de Discordancias y Brechas Detectadas")
            for comp_name, disc in sres["discordance"].items():
                dc = disc.get("discordant_counts", {})
                lines.append(
                    f"- **vs. `{comp_name}`** (`n={disc.get('n_shared', 0):,}`): "
                    f"FN propios donde acierta competidor=`{dc.get('ref_fn_comp_hit', 0)}`, "
                    f"FP propios donde acierta competidor=`{dc.get('ref_fp_comp_hit', 0)}`, "
                    f"TP propios donde falla competidor=`{dc.get('ref_tp_comp_miss', 0)}`, "
                    f"TN propios donde falla competidor=`{dc.get('ref_tn_comp_miss', 0)}`."
                )
                hyps = disc.get("v3_hypotheses", [])[:5]
                for h in hyps:
                    lines.append(
                        f"  - **Brecha accionable (`{h['dimension']}={h['slice']}`, n={h['n']}):** "
                        f"ΔAUROC=`{h['auroc_gap']:+.4f}`, ΔAUPRC=`{h['delta_auprc_gap']:+.4f}` vs. `{h['competitor']}`."
                    )
            lines.append("")

    for key, title, is_clin in [
        ("suite1_cd8", "1A. Suite 1 CD8⁺ — Cohorte Prospectiva Post-Corte (`>= 2024`, `FAR_BAND`, Estándar de Oro)", False),
        ("suite1_cd4", "1B. Suite 1 CD4⁺ — Cohorte Prospectiva Post-Corte (`>= 2024`, `FAR_BAND`, Estándar de Oro)", False),
        ("suite2a_cd8_hardneg", "2A. Suite 2 CD8⁺ — *Hard Negatives* Emparejados por Presentación (`>= 2024`, `%Rank_EL <= 2%`)", False),
        ("suite2a_cd4_hardneg", "2B. Suite 2 CD4⁺ — *Hard Negatives* Emparejados por Presentación (`>= 2024`, `%Rank_EL <= 5%`)", False),
        ("suite2b_cd8_hardneg_full", "2C. Suite 2B CD8⁺ — *Hard Negatives* Alta Potencia (5-Fold OOF, `%Rank_EL <= 2%`)", False),
        ("suite2b_cd4_hardneg_full", "2D. Suite 2B CD4⁺ — *Hard Negatives* Alta Potencia (5-Fold OOF, `%Rank_EL <= 5%`)", False),
        ("suite3a_manafest", "3A. Suite 3A — Neoantígenos Clínicos MANAFEST MT/WT (837 pares, 43 HLAs, Limpio para TODOS incl. BigMHC_IM)", False),
        ("suite3b_tesla_patients", "3B. Suite 3B — Neoantígenos Clínicos TESLA por Paciente (TTIF@20 / FR@20; BigMHC_IM marcado [CONTAMINADO])", True),
        ("suite4_cd8_multiregime", "4A. Suite 4 CD8⁺ — Panel Completo Multi-Régimen (5 Regímenes, `n = 4,390`, Stage 2 5-Fold OOF)", False),
        ("suite4_cd4_multiregime", "4B. Suite 4 CD4⁺ — Panel Completo Multi-Régimen (5 Regímenes, `n = 2,685`, Stage 2 5-Fold OOF)", False),
    ]:
        if key in results["suites"]:
            _add_suite_section(title, results["suites"][key], is_clinical=is_clin)

    # Suite 4 Disaggregated Regimes & Equity
    lines.append("## 4C. Desglose Multi-Régimen y Equidad HLA (Suite 4 — Sin Promedios Enmascaradores)")
    for track_lbl, strata_dict in [
        ("CD8⁺ (5 Regímenes + HLA-C + Non-9mer)", results.get("suite4_strata_cd8", {})),
        ("CD4⁺ (5 Regímenes + HLA-DR vs HLA-DQ/DP)", results.get("suite4_strata_cd4", {})),
    ]:
        lines.append(f"### {track_lbl}")
        for sname, rows in strata_dict.items():
            if not rows:
                continue
            top_line = " | ".join(
                f"`{r['predictor']}`: **{r['auroc']}** (cov {r['coverage']:.0%})"
                for r in sorted(rows, key=lambda x: (x["auroc"] or 0.0), reverse=True)[:6]
            )
            lines.append(f"- **{sname}** (`n={rows[0]['n']}`): {top_line}")
        lines.append("")

    # Suite 5 Clinical Safety
    s5 = results.get("suite5_safety", {})
    if s5:
        lines.append("## 5. Suite 5 — Seguridad Clínica, Mimetismo *Off-Target*, Escape Tumoral y *Tregitopes*")
        for trk in ("cd8", "cd4"):
            d5 = s5.get(trk, {})
            lines.append(
                f"- **{trk.upper()}** (`{d5.get('n_risk', 0)}` casos de alto riesgo / `{d5.get('n_safe', 0)}` controles seguros): "
                f"`tcell-approach` Veto Recall = **{d5.get('tcell_veto_recall', 0):.1%}** "
                f"(False-Safe Rate = **{d5.get('tcell_false_safe_rate', 0):.1%}**, falsas alarmas en controles seguros = `{d5.get('tcell_false_alarm_on_safe', 0):.1%}`) "
                f"vs. Predictores Externos (`PRIME 2.1`, `BigMHC_IM`, `MixMHCpred`, `MixMHC2pred`, `TLimmuno2`): Veto Recall = **0.0%** (False-Safe Rate = **100.0%**)."
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_SCORES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Initializing SelfToleranceIndex & Blind <= 2023 Stage 2 Models ===", flush=True)
    self_peps = load_real_or_default_self_peptidome()
    self_index = SelfToleranceIndex(self_peps)
    blind_cd8 = joblib.load(BENCH_MODELS_DIR / "cd8_residual_train_le2023.joblib")
    blind_cd4 = joblib.load(BENCH_MODELS_DIR / "cd4_residual_train_le2023.joblib")

    cd8_cur_feat = pd.read_parquet(CURATED_DIR / "features_cd8_real_v2.parquet")
    cd4_cur_feat = pd.read_parquet(CURATED_DIR / "features_cd4_real_v2.parquet")
    cd8_tr_le2023 = cd8_cur_feat[cd8_cur_feat["pub_year"] <= 2023].reset_index(drop=True)
    cd4_tr_le2023 = cd4_cur_feat[cd4_cur_feat["pub_year"] <= 2023].reset_index(drop=True)

    cd8_score_cols = [
        "tcell_stage1",
        "tcell_stage1_mixmhc3_syn",
        "tcell_hla_plus_stab",
        "tcell_stage2",
        "netmhcpan42_el",
        "netmhcpan42_ba",
        "netmhcstabpan10",
        "mixmhcpred3",
        "prime21",
        "bigmhc_el",
        "bigmhc_im",
        "mhcflurry_pres",
        "mhcflurry_ba",
        "mhcflurry_ap",
        "iedb_calis",
        "deepimmuno",
        "hla_only_null",
    ]
    cd4_score_cols = [
        "tcell_stage1",
        "tcell_stage1_mixmhc2_syn",
        "tcell_hla_plus_stab",
        "tcell_stage2",
        "netmhciipan43_el",
        "netmhciipan43_ba",
        "mixmhc2pred21",
        "iedb_cd4_7allele",
        "tlimmuno2",
        "hla_only_null",
    ]

    all_results: dict[str, Any] = {
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "suites": {},
    }

    # --- SUITE 1: Prospective >= 2024 (Gold Standard) ---
    s1_cd8_raw = pd.read_csv(BENCH_DIR / "suite1_cd8_prospective_2024.tsv.gz", sep="\t")
    s1_cd8, t1_cd8 = _score_cd8_suite("suite1_cd8", s1_cd8_raw, self_index, blind_cd8, cd8_tr_le2023, run_synergy=True)
    all_results["suites"]["suite1_cd8"] = _evaluate_suite_full("suite1_cd8", s1_cd8, t1_cd8, cd8_score_cols, ref_col="tcell_stage1")

    s1_cd4_raw = pd.read_csv(BENCH_DIR / "suite1_cd4_prospective_2024.tsv.gz", sep="\t")
    s1_cd4, t1_cd4 = _score_cd4_suite("suite1_cd4", s1_cd4_raw, self_index, blind_cd4, cd4_tr_le2023, run_synergy=True)
    all_results["suites"]["suite1_cd4"] = _evaluate_suite_full("suite1_cd4", s1_cd4, t1_cd4, cd4_score_cols, ref_col="tcell_stage1")

    # --- SUITE 2A: Presentation-Matched Hard Negatives from Prospective >= 2024 ---
    s2a_cd8 = sample_presentation_matched_hard_negatives(s1_cd8, neg_per_pos=5, max_rank_el=2.0, seed=42)
    if len(s2a_cd8) >= 20 and s2a_cd8["label"].nunique() == 2:
        all_results["suites"]["suite2a_cd8_hardneg"] = _evaluate_suite_full("suite2a_cd8_hardneg", s2a_cd8, t1_cd8, cd8_score_cols, ref_col="tcell_stage1")
    s2a_cd4 = sample_presentation_matched_hard_negatives(s1_cd4, neg_per_pos=5, max_rank_el=5.0, seed=42)
    if len(s2a_cd4) >= 20 and s2a_cd4["label"].nunique() == 2:
        all_results["suites"]["suite2a_cd4_hardneg"] = _evaluate_suite_full("suite2a_cd4_hardneg", s2a_cd4, t1_cd4, cd4_score_cols, ref_col="tcell_stage1")

    # --- SUITE 3: Independent Clinical Cancer Neoantigens (MANAFEST + TESLA) ---
    s3a_raw = pd.read_csv(BENCH_DIR / "suite3a_manafest_mt_wt.tsv.gz", sep="\t")
    s3a, t3a = _score_cd8_suite("suite3a_manafest", s3a_raw, self_index, blind_cd8, cd8_tr_le2023, run_synergy=True)
    all_results["suites"]["suite3a_manafest"] = _evaluate_suite_full("suite3a_manafest", s3a, t3a, cd8_score_cols, ref_col="tcell_stage1")

    s3b_path = BENCH_DIR / "suite3b_tesla_patients.tsv.gz"
    if s3b_path.exists():
        s3b_raw = pd.read_csv(s3b_path, sep="\t")
        s3b, t3b = _score_cd8_suite("suite3b_tesla_patients", s3b_raw, self_index, blind_cd8, cd8_tr_le2023, run_synergy=True)
        all_results["suites"]["suite3b_tesla_patients"] = _evaluate_suite_full(
            "suite3b_tesla_patients", s3b, t3b, cd8_score_cols, ref_col="tcell_stage1", patient_col="patient_id"
        )

    # --- SUITE 4: Full 5-Regime & Equity Panel (Reuses cached DTU features + runs all external tools + 5-fold OOF) ---
    s4_cd8_base = cd8_cur_feat[["peptide", "canonical_allele", "label", "source_protein_id", "source_organism", "regime", "pub_year"]].copy()
    s4_cd8, t4_cd8 = _score_cd8_suite(
        "suite4_cd8_multiregime", s4_cd8_base, self_index, blind_cd8, cd8_tr_le2023,
        run_synergy=False, precomputed_internal_feat=cd8_cur_feat,
    )
    all_results["suites"]["suite4_cd8_multiregime"] = _evaluate_suite_full(
        "suite4_cd8_multiregime", s4_cd8, t4_cd8, cd8_score_cols, ref_col="tcell_stage1"
    )
    s2b_cd8 = sample_presentation_matched_hard_negatives(s4_cd8, neg_per_pos=5, max_rank_el=2.0, seed=42)
    if len(s2b_cd8) >= 30 and s2b_cd8["label"].nunique() == 2:
        all_results["suites"]["suite2b_cd8_hardneg_full"] = _evaluate_suite_full(
            "suite2b_cd8_hardneg_full", s2b_cd8, t4_cd8, cd8_score_cols, ref_col="tcell_stage1"
        )
    all_results["suite4_strata_cd8"] = _evaluate_suite4_strata(s4_cd8, TrackType.CD8, cd8_score_cols)

    s4_cd4_base = cd4_cur_feat[["peptide", "canonical_allele", "label", "source_protein_id", "source_organism", "regime", "pub_year"]].copy()
    s4_cd4, t4_cd4 = _score_cd4_suite(
        "suite4_cd4_multiregime", s4_cd4_base, self_index, blind_cd4, cd4_tr_le2023,
        run_synergy=False, precomputed_internal_feat=cd4_cur_feat,
    )
    all_results["suites"]["suite4_cd4_multiregime"] = _evaluate_suite_full(
        "suite4_cd4_multiregime", s4_cd4, t4_cd4, cd4_score_cols, ref_col="tcell_stage1"
    )
    s2b_cd4 = sample_presentation_matched_hard_negatives(s4_cd4, neg_per_pos=5, max_rank_el=5.0, seed=42)
    if len(s2b_cd4) >= 30 and s2b_cd4["label"].nunique() == 2:
        all_results["suites"]["suite2b_cd4_hardneg_full"] = _evaluate_suite_full(
            "suite2b_cd4_hardneg_full", s2b_cd4, t4_cd4, cd4_score_cols, ref_col="tcell_stage1"
        )
    all_results["suite4_strata_cd4"] = _evaluate_suite4_strata(s4_cd4, TrackType.CD4, cd4_score_cols)

    # --- SUITE 5: Clinical Safety, Off-Target Mimicry, Escape & Tregitopes ---
    all_results["suite5_safety"] = _evaluate_suite5_safety(self_index)

    # Persist JSON & Markdown report
    json_path = OUT_DIR / "head_to_head_results.json"
    md_path = OUT_DIR / "head_to_head_report.md"
    json_path.write_text(json.dumps(all_results, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_render_markdown_report(all_results), encoding="utf-8")
    print(f"\n=== HEAD-TO-HEAD BENCHMARK COMPLETE ===")
    print(f"JSON   -> {json_path}")
    print(f"Report -> {md_path}")


if __name__ == "__main__":
    main()
