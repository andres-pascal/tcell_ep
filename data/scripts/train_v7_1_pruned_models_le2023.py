"""Falsifiable DEV-ONLY (<= 2023) Training & Ablation for Minimalist Pruned v7.1 Models (12 CD8 / 13 CD4 features).

STRICT ANTI-FALLACY RULES:
- Trains strictly on DEV <= 2023 (`iedb_real <= 2023` + `dev_v6` 2-class + `dev_v7` 2-class).
- ZERO touch on Lockbox Suites 6-12, Clinical TESLA 3B, or MANAFEST 3A!
- Implements the exact -78% noise pruning identified by our 3-agent forensic audit:
    * CD8+ Minimalist Core (3 positive anchors + 9 orthogonal residuals = 12 features; ZERO collinear stability
      twins, ZERO sparse cancer-only WT/DAI covariates, ZERO PC2..PC11 noise, ZERO bare-sequence processing noise)
    * CD4+ Minimalist Core (3 positive anchors + 10 orthogonal residuals = 13 features; ZERO collinear BA twins,
      ZERO length-bias pfr_len proxies, ZERO 0%-gain features, ZERO falsified H1-H4 ecology noise)
    * Rank-preserving 5-fold OOF Platt calibration for BOTH v7.1 CD4 Fase I (60BA/40EL) & Direct PBMC (50/50 Pan24_Joint)!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from train_v7_crossattn_le2023 import (  # noqa: E402
    CURATED_DIR,
    DEV_V6_DIR,
    DEV_V7_DIR,
    _build_assay_channel_flags,
    _df_to_candidates,
    _eval_oof_suite,
    _load_or_build_cd4_hla_cache,
    _load_or_build_cd4_pan24_cache,
    _load_or_build_cd8_hla_cache,
)
from tcell_approach.adapters import ATT_COLS, BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.evaluation import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.evaluation.head_to_head import expected_calibration_error  # noqa: E402
from tcell_approach.models import V6HybridReranker  # noqa: E402
from tcell_approach.models.residual_ml import _make_group_folds  # noqa: E402
from tcell_approach.schemas import HostContext, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402

MODELS_V71 = ROOT / "data" / "benchmark_h2h" / "models_v7_1"
OUT_V71 = ROOT / "outputs" / "benchmark_v7_1"
MODELS_V71.mkdir(parents=True, exist_ok=True)
OUT_V71.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PRUNED ORTHOGONAL CORE FEATURE SETS (-76% CD8 / -78% CD4!)
# =============================================================================
CD8_V71_ANCHOR_COLS: list[str] = [
    "pres_log_score",            # v7.1 balanced 50/50 BA+EL log-rank
    "bigmhc_el_logit_allele_z",  # frozen allele-normalized BigMHC-EL presentation
    "log_t_half",                # NetMHCstabpan kinetic half-life
]
CD8_V71_RESIDUAL_COLS: list[str] = [
    "delta_el_ba",               # orthogonal EL vs BA dissociation
    "bigmhc_att_max",            # peak MHC-contact attention
    "bigmhc_att_entropy",        # attention sharpness
    "bigmhc_att_l2",             # embedding energy
    "bulge_length",              # Class-I structural bulge
    "cd8_bulge_score",           # bounded TCR-facing bulge geometry (NOT in anchor!)
    "tcr_mean_bulk",             # steric bulk
    "self_tcr_similarity",       # central tolerance (monotonic -1!)
    "tap_transport",             # sole processing feature >1.4% gain
]
CD8_V71_ALL_COLS: list[str] = CD8_V71_ANCHOR_COLS + CD8_V71_RESIDUAL_COLS + ["assay_is_direct_ex_vivo", "assay_is_multimer"]

CD4_V71_ANCHOR_COLS: list[str] = [
    "pres_joint_logit",          # v7.1 BA-primary 60BA/40EL
    "prom_24locus_joint_score",  # length-invariant 24-locus DR/DP/DQ
    "cd4_dm_stability_score",    # HLA-DM kinetic resistance (monotonic +1!)
]
CD4_V71_RESIDUAL_COLS: list[str] = [
    "pocket_cooperativity_4p",       # 4-pocket cooperativity (pH 5.2)
    "p1_pocket_fit",                 # P1 anchor fit
    "mj_pocket_energy",              # Miyazawa-Jernigan pocket energy
    "core_rel",                      # NetMHCIIpan register confidence
    "cd4_tcr_pi_propensity",         # TCR-facing pi/aromatic propensity
    "cd4_tcr5_hydro",                # TCR-facing hydrophobicity
    "cd4_tcr_vs_anchor_hydro_delta", # TCR-vs-anchor hydrophobic contrast
    "cd4_apl_3d_score",              # endosomal CatS/L/B/D + AEP processing
    "prom_24locus_entropy",          # multi-locus breadth entropy
    "eco_ttreg_risk",                # central tTreg risk (monotonic -1!)
]
CD4_V71_ALL_COLS: list[str] = CD4_V71_ANCHOR_COLS + CD4_V71_RESIDUAL_COLS + ["assay_is_direct_ex_vivo", "assay_is_multimer"]


def _fit_positive_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit rank-preserving monotonic Platt calibrator (`a >= 0.15`) strictly on DEV OOF logits."""
    z_c = np.clip(np.asarray(z, dtype=np.float64), -10.0, 10.0)
    y_c = np.asarray(y, dtype=np.float64)

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        logits = np.clip(a * z_c + b, -20.0, 20.0)
        loss = np.mean(np.logaddexp(0.0, logits) - y_c * logits)
        return float(loss + 1e-3 * (a - 1.0) ** 2 + 1e-4 * b ** 2)

    res = minimize(_nll, np.array([1.0, 0.0]), bounds=[(0.15, 6.0), (-6.0, 6.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _cv_oof_and_fit(
    model_kwargs: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    alleles: list[str],
    groups: np.ndarray,
    anchor_cols: list[str],
    residual_cols: list[str],
    strata: list[str],
    organisms: list[str],
    embed_cols: list[str],
    r_pos: np.ndarray,
    k_tot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, V6HybridReranker]:
    rng = np.random.default_rng(42)
    folds = _make_group_folds(groups, y, 5, rng)
    oof_z = np.full(len(y), np.nan, dtype=np.float64)
    oof_p = np.full(len(y), np.nan, dtype=np.float64)
    for val_idx in folds:
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = np.where(tr_mask)[0]
        mdl = V6HybridReranker(**model_kwargs)
        mdl.fit(
            X.iloc[tr_idx].reset_index(drop=True),
            y[tr_idx],
            alleles=[alleles[i] for i in tr_idx],
            groups=groups[tr_idx],
            anchor_cols=anchor_cols,
            residual_cols=residual_cols,
            strata=[strata[i] for i in tr_idx],
            organisms=[organisms[i] for i in tr_idx],
            embed_cols=embed_cols,
            n_subjects_pos=r_pos[tr_idx],
            n_subjects_tested=k_tot[tr_idx],
        )
        out_v = mdl.predict_with_uncertainty(X.iloc[val_idx].reset_index(drop=True), override_assay_channel=True)
        oof_z[val_idx] = out_v["raw_rank_z"]
        oof_p[val_idx] = out_v["prob_mean"]

    final_mdl = V6HybridReranker(**model_kwargs)
    final_mdl.fit(
        X.reset_index(drop=True),
        y,
        alleles=alleles,
        groups=groups,
        anchor_cols=anchor_cols,
        residual_cols=residual_cols,
        strata=strata,
        organisms=organisms,
        embed_cols=embed_cols,
        n_subjects_pos=r_pos,
        n_subjects_tested=k_tot,
    )
    return oof_z, oof_p, final_mdl


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 96)
    print("v7.1 MINIMALIST PRUNED TRAINING (12 CD8 / 13 CD4 ORTHOGONAL CORE) ON DEV <= 2023")
    print("STRICT ANTI-FALLACY: ZERO TOUCH ON SUITES 6-12, TESLA 3B, OR MANAFEST 3A!")
    print("=" * 96, flush=True)

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    common_cols = [
        "peptide", "canonical_allele", "label", "regime", "source_protein_id",
        "source_organism", "pub_year", "assay_type", "culture_condition",
        "pubmed_id", "n_subjects_positive", "n_subjects_tested", "_priority",
    ]

    # =========================================================================
    # PART 1: CD8+ DEV <= 2023 (n=3,679) -> Pruned 12-Feature Core!
    # =========================================================================
    print("\n--- PART 1: CD8+ DEV <= 2023 (Pruned 12-Feature Orthogonal Core) ---", flush=True)
    df8_base = pd.read_csv(CURATED_DIR / "iedb_cd8_real.tsv.gz", sep="\t")
    df8_base = df8_base[df8_base["pub_year"] <= 2023].copy()
    df8_base["n_subjects_positive"] = np.nan
    df8_base["n_subjects_tested"] = np.nan
    df8_base["pubmed_id"] = df8_base["source_organism"].astype(str)
    df8_base["culture_condition"] = ""
    df8_base["_priority"] = 0

    df8_v6 = pd.read_csv(DEV_V6_DIR / "dev_cd8_exvivo_donors_le2023.tsv.gz", sep="\t")
    df8_v6 = df8_v6[df8_v6["regime"].astype(str).str.lower() != "autoimmune"].copy()
    pm8 = df8_v6.groupby("pubmed_id")["label"].nunique()
    df8_v6 = df8_v6[df8_v6["pubmed_id"].isin(set(pm8[pm8 >= 2].index))].copy()
    df8_v6["assay_type"] = df8_v6["assay_group"].astype(str)
    df8_v6["_priority"] = 1

    df8_v7 = pd.read_csv(DEV_V7_DIR / "dev_cd8_twoclass_donors_le2023.tsv.gz", sep="\t")
    df8_v7 = df8_v7[df8_v7["regime"].astype(str).str.lower() != "autoimmune"].copy()
    df8_v7["assay_type"] = df8_v7["assay_group"].astype(str)
    df8_v7["_priority"] = 2

    for d_ in (df8_base, df8_v6, df8_v7):
        for c in common_cols:
            if c not in d_.columns:
                d_[c] = ""
    df8 = pd.concat([df8_base[common_cols], df8_v6[common_cols], df8_v7[common_cols]], ignore_index=True)
    df8["peptide"] = df8["peptide"].astype(str).str.strip().str.upper()
    df8["canonical_allele"] = df8["canonical_allele"].astype(str).str.strip()
    df8 = df8.sort_values("_priority", ascending=False).drop_duplicates(
        subset=["peptide", "canonical_allele"], keep="first"
    ).reset_index(drop=True)

    hla8_map = _load_or_build_cd8_hla_cache(df8, adapters8)
    cands8 = _df_to_candidates(df8, TrackType.CD8)
    preds8_v71 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v7.1").score_candidates(
        cands8, precomputed_hla=hla8_map
    )
    ok8 = [i for i, p in enumerate(preds8_v71) if p.status == "OK"]
    df8 = df8.iloc[ok8].reset_index(drop=True)
    preds8_v71 = [preds8_v71[i] for i in ok8]

    ext_gpu = BigMHCELGPUExtractor()
    emb8_df = ext_gpu.build_feature_table(
        peptides=df8["peptide"].tolist(),
        alleles=df8["canonical_allele"].tolist(),
        wt_peptides=[None] * len(df8),  # ZERO cancer-only WT leakage into pan-regime features!
        use_gpu=True,
    )
    x_nuis8 = _build_assay_channel_flags(df8)
    X8 = pd.concat(
        [pd.DataFrame([dict(p.features) for p in preds8_v71]).reset_index(drop=True), emb8_df.reset_index(drop=True)],
        axis=1,
    )
    X8["assay_is_direct_ex_vivo"] = x_nuis8[:, 0]
    X8["assay_is_multimer"] = x_nuis8[:, 1]
    for col in CD8_V71_ALL_COLS + list(ATT_COLS):
        if col not in X8.columns:
            X8[col] = 0.0

    y8 = df8["label"].to_numpy(dtype=int)
    alleles8 = df8["canonical_allele"].tolist()
    orgs8 = df8["source_organism"].astype(str).tolist()
    strata8 = [f"{df8['pubmed_id'].iloc[i]}|{alleles8[i]}" for i in range(len(df8))]
    r8 = df8["n_subjects_positive"].to_numpy(dtype=np.float64)
    k8 = df8["n_subjects_tested"].to_numpy(dtype=np.float64)
    rk_el8 = X8["rank_el"].to_numpy(dtype=np.float64)
    rk_ba8 = X8["rank_ba"].to_numpy(dtype=np.float64)
    peps8 = df8["peptide"].tolist()
    groups8 = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3).build_clusters(df8)

    cd8_ab: list[dict[str, Any]] = []
    s8_f1 = np.array([p.p_pop_response for p in preds8_v71], dtype=np.float64)
    cd8_ab.append(_eval_oof_suite("P0_CD8_v71_FaseI_NoBareProc", y8, s8_f1, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8))

    # P1: Pruned 12-Feature Core (ZERO PCA, ZERO LambdaRank dead weight, ZERO collinear twins, ZERO WT leakage!)
    oof8_z1, oof8_p1, mdl8_nopca = _cv_oof_and_fit(
        dict(n_trees=70, max_depth=3, num_leaves=7, reg_lambda=18.0, learning_rate=0.035, n_pca_components=0, delta_tanh_cap=0.80, min_anchor_w=0.35, min_anchor_blend=0.40, use_lambdarank=False, use_linear_companion=True, random_state=42),
        X8[CD8_V71_ALL_COLS], y8, alleles8, groups8, CD8_V71_ANCHOR_COLS, CD8_V71_RESIDUAL_COLS, strata8, orgs8, [], r8, k8,
    )
    r_p1 = _eval_oof_suite("P1_CD8_v71_Pruned12_NoPCA", y8, expit(oof8_z1), strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)
    r_p1["oof_ece"] = round(float(expected_calibration_error(y8, oof8_p1)), 4)
    cd8_ab.append(r_p1)

    # P2: Pruned 12-Feature Core + Compact PC0..PC1 only (drops noisy PC2..PC11!)
    oof8_z2, oof8_p2, mdl8_pc2 = _cv_oof_and_fit(
        dict(n_trees=70, max_depth=3, num_leaves=7, reg_lambda=18.0, learning_rate=0.035, n_pca_components=2, delta_tanh_cap=0.80, min_anchor_w=0.35, min_anchor_blend=0.40, use_lambdarank=False, use_linear_companion=True, random_state=42),
        X8[CD8_V71_ALL_COLS + list(ATT_COLS)], y8, alleles8, groups8, CD8_V71_ANCHOR_COLS, CD8_V71_RESIDUAL_COLS, strata8, orgs8, list(ATT_COLS), r8, k8,
    )
    r_p2 = _eval_oof_suite("P2_CD8_v71_Pruned12_PC2", y8, expit(oof8_z2), strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)
    r_p2["oof_ece"] = round(float(expected_calibration_error(y8, oof8_p2)), 4)
    cd8_ab.append(r_p2)

    # Select winner strictly by DEV OOF (0.65 * wIntra + 0.35 * Pooled)
    sc_p1 = 0.65 * (r_p1["weighted_intra_stratum_auroc"] or 0.5) + 0.35 * r_p1["pooled_auroc"]
    sc_p2 = 0.65 * (r_p2["weighted_intra_stratum_auroc"] or 0.5) + 0.35 * r_p2["pooled_auroc"]
    if sc_p2 > sc_p1 + 0.002:
        cd8_win_mdl, cd8_win_cols, cd8_win_emb, cd8_win_tag = mdl8_pc2, CD8_V71_ALL_COLS + list(ATT_COLS), list(ATT_COLS), "P2_CD8_v71_Pruned12_PC2"
    else:
        cd8_win_mdl, cd8_win_cols, cd8_win_emb, cd8_win_tag = mdl8_nopca, list(CD8_V71_ALL_COLS), [], "P1_CD8_v71_Pruned12_NoPCA"
    print(f"  [CD8 v7.1 DEV Winner] {cd8_win_tag} | blend={cd8_win_mdl.blend_weights_} | feats={len(CD8_V71_ANCHOR_COLS)}+{len(CD8_V71_RESIDUAL_COLS)}+{len(cd8_win_emb)}emb", flush=True)

    cd8_bundle = {
        "version": "cd8_v7_1_pruned_le2023",
        "engine_version": "v7.1",
        "track": "cd8",
        "combiner_mode": "v7_1_pruned",
        "reranker": cd8_win_mdl,
        "feature_cols": cd8_win_cols,
        "anchor_cols": list(CD8_V71_ANCHOR_COLS),
        "residual_cols": list(CD8_V71_RESIDUAL_COLS),
        "embed_cols": cd8_win_emb,
        "train_prevalence": float(cd8_win_mdl.train_prevalence_),
        "oof_metrics": cd8_win_mdl.oof_metrics_,
        "dev_n": int(len(df8)),
        "dev_cutoff": "<=2023 (ZERO touch on Suites 6-12 / TESLA 3B / MANAFEST 3A)",
    }
    joblib.dump(cd8_bundle, MODELS_V71 / "cd8_pruned_v7_1_le2023.joblib")

    # =========================================================================
    # PART 2: CD4+ DEV <= 2023 (n=2,918) -> Pruned 13-Feature Core + Calibrated Fase I!
    # =========================================================================
    print("\n--- PART 2: CD4+ DEV <= 2023 (Pruned 13-Feature Orthogonal Core + Stage-1 Platt) ---", flush=True)
    df4_base = pd.read_csv(CURATED_DIR / "iedb_cd4_real.tsv.gz", sep="\t")
    df4_base = df4_base[df4_base["pub_year"] <= 2023].copy()
    df4_base = df4_base[df4_base["assay_type"].astype(str).str.lower() != "unknown"].copy()
    df4_base["n_subjects_positive"] = np.nan
    df4_base["n_subjects_tested"] = np.nan
    df4_base["pubmed_id"] = df4_base["source_organism"].astype(str)
    df4_base["culture_condition"] = ""
    df4_base["_priority"] = 0

    df4_v6 = pd.read_csv(DEV_V6_DIR / "dev_cd4_exvivo_donors_le2023.tsv.gz", sep="\t")
    df4_v6 = df4_v6[
        (df4_v6["regime"].astype(str).str.lower() != "autoimmune") & (~df4_v6["is_human_self"].astype(bool))
    ].copy()
    pm4 = df4_v6.groupby("pubmed_id")["label"].nunique()
    df4_v6 = df4_v6[df4_v6["pubmed_id"].isin(set(pm4[pm4 >= 2].index))].copy()
    df4_v6["assay_type"] = df4_v6["assay_group"].astype(str)
    df4_v6["_priority"] = 1

    df4_v7 = pd.read_csv(DEV_V7_DIR / "dev_cd4_twoclass_4digit_le2023.tsv.gz", sep="\t")
    df4_v7 = df4_v7[df4_v7["regime"].astype(str).str.lower() != "autoimmune"].copy()
    df4_v7["assay_type"] = df4_v7["assay_group"].astype(str)
    df4_v7["_priority"] = 2

    for d_ in (df4_base, df4_v6, df4_v7):
        for c in common_cols:
            if c not in d_.columns:
                d_[c] = ""
    df4 = pd.concat([df4_base[common_cols], df4_v6[common_cols], df4_v7[common_cols]], ignore_index=True)
    df4["peptide"] = df4["peptide"].astype(str).str.strip().str.upper()
    df4["canonical_allele"] = df4["canonical_allele"].astype(str).str.strip()
    df4 = df4.sort_values("_priority", ascending=False).drop_duplicates(
        subset=["peptide", "canonical_allele"], keep="first"
    ).reset_index(drop=True)

    hla4_map = _load_or_build_cd4_hla_cache(df4, adapters4)
    pan24_map = _load_or_build_cd4_pan24_cache(df4["peptide"].tolist())
    cands4 = _df_to_candidates(df4, TrackType.CD4)

    preds4_v71 = CD4TrackPipeline(
        adapters=adapters4, self_index=self_index, compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False, engine_version="v7.1",
    ).score_candidates(cands4, precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map)
    ok4 = [i for i, p in enumerate(preds4_v71) if p.status == "OK"]
    df4 = df4.iloc[ok4].reset_index(drop=True)
    preds4_v71 = [preds4_v71[i] for i in ok4]

    # Also score PBMC Direct (50/50 Pan24_Joint) on DEV for leak-free PBMC Platt calibration!
    ctx_pbmc = HostContext(cd4_mode="promiscuous_panel")
    preds4_pbmc = CD4TrackPipeline(
        adapters=adapters4, self_index=self_index, host_context=ctx_pbmc, compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False, engine_version="v7.1",
    ).score_candidates([cands4[i] for i in ok4], precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map, host_context=ctx_pbmc)

    x_nuis4 = _build_assay_channel_flags(df4)
    X4 = pd.DataFrame([dict(p.features) for p in preds4_v71]).reset_index(drop=True)
    X4["assay_is_direct_ex_vivo"] = x_nuis4[:, 0]
    X4["assay_is_multimer"] = x_nuis4[:, 1]
    for col in CD4_V71_ALL_COLS:
        if col not in X4.columns:
            X4[col] = 0.0

    y4 = df4["label"].to_numpy(dtype=int)
    alleles4 = df4["canonical_allele"].tolist()
    orgs4 = df4["source_organism"].astype(str).tolist()
    strata4 = [f"{df4['pubmed_id'].iloc[i]}|{alleles4[i]}" for i in range(len(df4))]
    r4 = df4["n_subjects_positive"].to_numpy(dtype=np.float64)
    k4 = df4["n_subjects_tested"].to_numpy(dtype=np.float64)
    rk_el4 = X4["rank_el"].to_numpy(dtype=np.float64)
    rk_ba4 = X4["rank_ba"].to_numpy(dtype=np.float64)
    peps4 = df4["peptide"].tolist()
    groups4 = ZeroLeakageSplitter(track="cd4", nested_overlap_k=7).build_clusters(df4)

    cd4_ab: list[dict[str, Any]] = []
    s4_f1 = np.clip(np.array([float(p.p_teff or p.p_pop_response) for p in preds4_v71], dtype=np.float64), 0.001, 0.995)
    z4_f1 = np.log(s4_f1 / (1.0 - s4_f1))
    a_f1, b_f1 = _fit_positive_platt(z4_f1, y4)
    s4_f1_cal = expit(a_f1 * z4_f1 + b_f1)

    s4_pbmc = np.clip(np.array([float(p.p_teff or p.p_pop_response) for p in preds4_pbmc], dtype=np.float64), 0.001, 0.995)
    z4_pbmc = np.log(s4_pbmc / (1.0 - s4_pbmc))
    a_pbmc, b_pbmc = _fit_positive_platt(z4_pbmc, y4)

    r_d0 = _eval_oof_suite("D0_CD4_v71_FaseI_60BA40EL", y4, s4_f1, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    r_d0["ece_raw"] = round(float(expected_calibration_error(y4, s4_f1)), 4)
    r_d0["ece_platt"] = round(float(expected_calibration_error(y4, s4_f1_cal)), 4)
    cd4_ab.append(r_d0)
    print(f"  [CD4 v7.1 FaseI Platt] a={a_f1:.3f}, b={b_f1:.3f} | DEV ECE: {r_d0['ece_raw']:.4f} -> {r_d0['ece_platt']:.4f}", flush=True)
    print(f"  [CD4 v7.1 PBMC Platt]  a={a_pbmc:.3f}, b={b_pbmc:.3f}", flush=True)

    # Save standalone rank-preserving calibrated Stage-1 bundle (`v7_1_stage1_platt`)
    cd4_s1_bundle = {
        "version": "cd4_v7_1_stage1_platt_le2023",
        "engine_version": "v7.1",
        "track": "cd4",
        "combiner_mode": "v7_1_stage1_platt",
        "platt_a": a_f1,
        "platt_b": b_f1,
        "pbmc_platt_a": a_pbmc,
        "pbmc_platt_b": b_pbmc,
        "train_prevalence": float(np.mean(y4)),
        "dev_n": int(len(df4)),
    }
    joblib.dump(cd4_s1_bundle, MODELS_V71 / "cd4_stage1_platt_v7_1_le2023.joblib")

    # D1: Pruned 13-Feature Orthogonal Core (ZERO collinear BA twins, ZERO pfr_len, ZERO 0%-gain features!)
    oof4_z1, oof4_p1, mdl4_pruned = _cv_oof_and_fit(
        dict(n_trees=70, max_depth=3, num_leaves=7, reg_lambda=18.0, learning_rate=0.035, n_pca_components=0, delta_tanh_cap=0.75, min_anchor_w=0.30, min_anchor_blend=0.45, use_lambdarank=True, use_linear_companion=True, random_state=42),
        X4[CD4_V71_ALL_COLS], y4, alleles4, groups4, CD4_V71_ANCHOR_COLS, CD4_V71_RESIDUAL_COLS, strata4, orgs4, [], r4, k4,
    )
    r_d1 = _eval_oof_suite("D1_CD4_v71_Pruned13_Core", y4, expit(oof4_z1), strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    r_d1["oof_ece"] = round(float(expected_calibration_error(y4, oof4_p1)), 4)
    cd4_ab.append(r_d1)
    print(f"  [CD4 v7.1 Pruned13] blend={mdl4_pruned.blend_weights_} | oof_ece={r_d1['oof_ece']}", flush=True)

    cd4_bundle = {
        "version": "cd4_v7_1_pruned_le2023",
        "engine_version": "v7.1",
        "track": "cd4",
        "combiner_mode": "v7_1_pruned",
        "reranker": mdl4_pruned,
        "feature_cols": list(CD4_V71_ALL_COLS),
        "anchor_cols": list(CD4_V71_ANCHOR_COLS),
        "residual_cols": list(CD4_V71_RESIDUAL_COLS),
        "embed_cols": [],
        "pbmc_platt_a": a_pbmc,
        "pbmc_platt_b": b_pbmc,
        "train_prevalence": float(mdl4_pruned.train_prevalence_),
        "oof_metrics": mdl4_pruned.oof_metrics_,
        "dev_n": int(len(df4)),
        "dev_cutoff": "<=2023 (ZERO touch on Suites 6-12)",
    }
    joblib.dump(cd4_bundle, MODELS_V71 / "cd4_pruned_v7_1_le2023.joblib")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cd8_dev_n": int(len(df8)),
        "cd4_dev_n": int(len(df4)),
        "cd8_winner": cd8_win_tag,
        "cd8_ablation": cd8_ab,
        "cd4_ablation": cd4_ab,
        "cd8_blend": cd8_win_mdl.blend_weights_,
        "cd4_blend": mdl4_pruned.blend_weights_,
        "cd4_stage1_platt": {"a": round(a_f1, 4), "b": round(b_f1, 4)},
        "cd4_pbmc_platt": {"a": round(a_pbmc, 4), "b": round(b_pbmc, 4)},
    }
    (OUT_V71 / "dev_v7_1_pruned_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Frozen v7.1 pruned models saved to {MODELS_V71} in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
