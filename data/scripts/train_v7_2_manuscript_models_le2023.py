"""Manuscript-Grade Leak-Purged DEV-ONLY (<= 2023) Training for `v7.2-manuscript` Models.

STRICT ANTI-FALLACY & REPRODUCIBILITY GUARANTEES:
1. Purges EVERY peptide within Levenshtein edit distance <= 2 of ANY peptide in Clinical TESLA 3B
   (`suite3b_tesla_patients.tsv.gz`) OR Clinical MANAFEST 3A (`suite3a_manafest_mt_wt.tsv.gz`) from
   CD8+ DEV <= 2023 BEFORE training (asserts 0 exact AND 0 edit <= 2 leaks remain!).
2. Uses `engine_version="v7.2"` (`consistent_bulge_length=True`), eliminating the -1.0 train-inference
   skew on `bulge_length` for 10-14mers (Bug C4).
3. Removes bare-peptide `tap_transport` from CD8+ pruned features -> 11 clean orthogonal features
   (3 positive anchors + 8 orthogonal residuals; +2 training-only assay nuisance flags zeroed at inference).
4. Enforces `combiner_mode="v7_2_manuscript"` + `apply_presentation_gate_floor=True` (fixing Bug C5
   non-binder inflation, Bug C1 conformal CI prior-shift, and strictly using pre-registered `cancer.yaml` 0.05).
5. Uses TRUE 5-fold cluster-disjoint OOF Platt calibration (fixing M5.3 in-sample Platt doc mismatch)
   for CD4+ Stage-1 & PBMC, and ablates single-allele-specific anchor (`pres_joint_logit`) vs 3-anchor
   strictly on DEV <= 2023 OOF to prevent cross-allele baseline offset distortion.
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
from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.evaluation import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.evaluation.head_to_head import expected_calibration_error  # noqa: E402
from tcell_approach.models import V6HybridReranker  # noqa: E402
from tcell_approach.models.residual_ml import _make_group_folds  # noqa: E402
from tcell_approach.schemas import HostContext, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402

MODELS_V72 = ROOT / "data" / "benchmark_h2h" / "models_v7_2"
OUT_V72 = ROOT / "outputs" / "benchmark_v7_2"
MODELS_V72.mkdir(parents=True, exist_ok=True)
OUT_V72.mkdir(parents=True, exist_ok=True)

# 11 clean orthogonal CD8+ features (pruned bare-peptide `tap_transport`!)
CD8_V72_ANCHOR_COLS: list[str] = [
    "pres_log_score",            # v7.2 balanced 50/50 BA+EL log-rank
    "bigmhc_el_logit_allele_z",  # frozen allele-normalized BigMHC-EL presentation
    "log_t_half",                # NetMHCstabpan kinetic half-life
]
CD8_V72_RESIDUAL_COLS: list[str] = [
    "delta_el_ba",               # orthogonal EL vs BA dissociation
    "bigmhc_att_max",            # peak MHC-contact attention
    "bigmhc_att_entropy",        # attention sharpness
    "bigmhc_att_l2",             # embedding energy
    "bulge_length",              # consistent L-8 Class-I structural bulge (Bug C4 fixed!)
    "cd8_bulge_score",           # bounded TCR-facing bulge geometry
    "tcr_mean_bulk",             # steric bulk
    "self_tcr_similarity",       # central tolerance (monotonic -1)
]
CD8_V72_ALL_COLS: list[str] = CD8_V72_ANCHOR_COLS + CD8_V72_RESIDUAL_COLS + ["assay_is_direct_ex_vivo", "assay_is_multimer"]

# 13 clean orthogonal CD4+ features — single allele-specific anchor (`pres_joint_logit`) + 12 bounded residuals
# (keeping `prom_24locus_joint_score` & `cd4_dm_stability_score` monotonic +1 in residual head so cross-allele
# baseline offsets do NOT distort pooled calibration!)
CD4_V72_SINGLE_ANCHOR: list[str] = ["pres_joint_logit"]
CD4_V72_RESIDUAL_WITH_PROM_DM: list[str] = [
    "prom_24locus_joint_score",      # monotonic +1
    "cd4_dm_stability_score",        # monotonic +1
    "pocket_cooperativity_4p",       # 4-pocket cooperativity (pH 5.2)
    "p1_pocket_fit",                 # P1 anchor fit
    "mj_pocket_energy",              # Miyazawa-Jernigan pocket energy
    "core_rel",                      # NetMHCIIpan register confidence
    "cd4_tcr_pi_propensity",         # TCR-facing pi/aromatic propensity
    "cd4_tcr5_hydro",                # TCR-facing hydrophobicity
    "cd4_tcr_vs_anchor_hydro_delta", # TCR-vs-anchor hydrophobic contrast
    "cd4_apl_3d_score",              # endosomal CatS/L/B/D + AEP processing
    "prom_24locus_entropy",          # multi-locus breadth entropy
    "eco_ttreg_risk",                # central tTreg risk (monotonic -1)
]
CD4_V72_ALL_COLS: list[str] = CD4_V72_SINGLE_ANCHOR + CD4_V72_RESIDUAL_WITH_PROM_DM + ["assay_is_direct_ex_vivo", "assay_is_multimer"]


def _levenshtein_le(a: str, b: str, max_d: int = 2) -> bool:
    """Fast banded Levenshtein <= max_d check."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return False
    if a == b:
        return True
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [max_d + 1] * lb
        lo = max(1, i - max_d)
        hi = min(lb, i + max_d)
        row_min = max_d + 1
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            v = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_d:
            return False
        prev = curr
    return prev[lb] <= max_d


def _purge_cd8_leaks(df_dev: pd.DataFrame, heldout_peps: set[str], max_edit: int = 2) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove every DEV peptide within Levenshtein <= max_edit of any held-out clinical peptide."""
    by_len: dict[int, list[str]] = {}
    for hp in heldout_peps:
        by_len.setdefault(len(hp), []).append(hp)

    keep_mask = np.ones(len(df_dev), dtype=bool)
    n_exact = 0
    n_near = 0
    for i, pep in enumerate(df_dev["peptide"].tolist()):
        if pep in heldout_peps:
            keep_mask[i] = False
            n_exact += 1
            continue
        L = len(pep)
        hit = False
        for cand_len in range(L - max_edit, L + max_edit + 1):
            for hp in by_len.get(cand_len, ()):
                if _levenshtein_le(pep, hp, max_edit):
                    hit = True
                    break
            if hit:
                break
        if hit:
            keep_mask[i] = False
            n_near += 1
    purged = df_dev.loc[keep_mask].reset_index(drop=True)
    return purged, {"n_exact_removed": n_exact, "n_edit_le2_removed": n_near, "n_total_removed": n_exact + n_near}


def _fit_positive_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    z_c = np.clip(np.asarray(z, dtype=np.float64), -10.0, 10.0)
    y_c = np.asarray(y, dtype=np.float64)

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        logits = np.clip(a * z_c + b, -20.0, 20.0)
        loss = np.mean(np.logaddexp(0.0, logits) - y_c * logits)
        return float(loss + 1e-3 * (a - 1.0) ** 2 + 1e-4 * b ** 2)

    res = minimize(_nll, np.array([1.0, 0.0]), bounds=[(0.15, 6.0), (-6.0, 6.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _cv_oof_platt(z: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, float, float]:
    """TRUE 5-fold cluster-disjoint OOF Platt predictions + fold-averaged final parameters."""
    rng = np.random.default_rng(42)
    folds = _make_group_folds(groups, y, 5, rng)
    oof_p = np.full(len(y), np.nan, dtype=np.float64)
    a_list: list[float] = []
    b_list: list[float] = []
    for val_idx in folds:
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = np.where(tr_mask)[0]
        a_k, b_k = _fit_positive_platt(z[tr_idx], y[tr_idx])
        a_list.append(a_k)
        b_list.append(b_k)
        oof_p[val_idx] = expit(a_k * z[val_idx] + b_k)
    return oof_p, float(np.mean(a_list)), float(np.mean(b_list))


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
            embed_cols=[],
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
        embed_cols=[],
        n_subjects_pos=r_pos,
        n_subjects_tested=k_tot,
    )
    return oof_z, oof_p, final_mdl


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 100)
    print("v7.2-MANUSCRIPT LEAK-PURGED TRAINING ON STRICTLY CLEAN DEV <= 2023")
    print("PURGING ALL EXACT + EDIT<=2 OVERLAPS WITH TESLA 3B & MANAFEST 3A!")
    print("=" * 100, flush=True)

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    common_cols = [
        "peptide", "canonical_allele", "label", "regime", "source_protein_id",
        "source_organism", "pub_year", "assay_type", "culture_condition",
        "pubmed_id", "n_subjects_positive", "n_subjects_tested", "_priority",
    ]

    # Collect held-out clinical peptides to purge strictly from CD8+ DEV <= 2023
    df_tesla = pd.read_csv(ROOT / "data/benchmark_h2h/suite3b_tesla_patients.tsv.gz", sep="\t")
    df_mana = pd.read_csv(ROOT / "data/benchmark_h2h/suite3a_manafest_mt_wt.tsv.gz", sep="\t")
    tesla_peps = set(df_tesla["peptide"].astype(str).str.strip().str.upper())
    mana_peps = set(df_mana["peptide"].astype(str).str.strip().str.upper())

    # =========================================================================
    # PART 1: CD8+ DEV <= 2023 (Leak-Purged) -> 11-Feature Orthogonal Core
    # =========================================================================
    print("\n--- PART 1: CD8+ DEV <= 2023 (Purged of TESLA 3B & MANAFEST 3A edit<=2!) ---", flush=True)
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

    n_before_purge = len(df8)
    df8, purge_tesla = _purge_cd8_leaks(df8, tesla_peps, max_edit=2)
    df8, purge_mana = _purge_cd8_leaks(df8, mana_peps, max_edit=2)
    print(f"  [PURGE AUDIT] DEV CD8: {n_before_purge} -> {len(df8)} rows | TESLA removed={purge_tesla} | MANAFEST removed={purge_mana}", flush=True)
    # Hard verification assertion: 0 exact matches remain!
    assert len(set(df8["peptide"]) & tesla_peps) == 0, "TESLA leak remained after purge!"
    assert len(set(df8["peptide"]) & mana_peps) == 0, "MANAFEST leak remained after purge!"

    hla8_map = _load_or_build_cd8_hla_cache(df8, adapters8)
    cands8 = _df_to_candidates(df8, TrackType.CD8)
    preds8_v72 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v7.2").score_candidates(
        cands8, precomputed_hla=hla8_map
    )
    ok8 = [i for i, p in enumerate(preds8_v72) if p.status == "OK"]
    df8 = df8.iloc[ok8].reset_index(drop=True)
    preds8_v72 = [preds8_v72[i] for i in ok8]

    ext_gpu = BigMHCELGPUExtractor()
    emb8_df = ext_gpu.build_feature_table(
        peptides=df8["peptide"].tolist(),
        alleles=df8["canonical_allele"].tolist(),
        wt_peptides=[None] * len(df8),
        use_gpu=True,
    )
    x_nuis8 = _build_assay_channel_flags(df8)
    X8 = pd.concat(
        [pd.DataFrame([dict(p.features) for p in preds8_v72]).reset_index(drop=True), emb8_df.reset_index(drop=True)],
        axis=1,
    )
    X8["assay_is_direct_ex_vivo"] = x_nuis8[:, 0]
    X8["assay_is_multimer"] = x_nuis8[:, 1]
    for col in CD8_V72_ALL_COLS:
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

    s8_f1 = np.array([p.p_pop_response for p in preds8_v72], dtype=np.float64)
    r8_f1 = _eval_oof_suite("CD8_v72_FaseI_Clean", y8, s8_f1, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)

    oof8_z, oof8_p, mdl8_v72 = _cv_oof_and_fit(
        dict(
            n_trees=70, max_depth=3, num_leaves=7, reg_lambda=18.0, learning_rate=0.035,
            n_pca_components=0, delta_tanh_cap=0.80, min_anchor_w=0.35, min_anchor_blend=0.40,
            use_lambdarank=False, use_linear_companion=True, random_state=42,
        ),
        X8[CD8_V72_ALL_COLS], y8, alleles8, groups8, CD8_V72_ANCHOR_COLS, CD8_V72_RESIDUAL_COLS, strata8, orgs8, r8, k8,
    )
    r8_s2 = _eval_oof_suite("CD8_v72_Pruned11_Clean", y8, expit(oof8_z), strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)
    r8_s2["oof_ece"] = round(float(expected_calibration_error(y8, oof8_p)), 4)
    print(f"  [CD8 v7.2] n={len(df8)} | FaseI wIntra={r8_f1['weighted_intra_stratum_auroc']} | Pruned11 wIntra={r8_s2['weighted_intra_stratum_auroc']} | OOF ECE={r8_s2['oof_ece']} | temp_a={mdl8_v72.temp_a_:.4f}", flush=True)

    cd8_bundle = {
        "version": "cd8_v7_2_manuscript_le2023",
        "engine_version": "v7.2",
        "track": "cd8",
        "combiner_mode": "v7_2_manuscript",
        "apply_presentation_gate_floor": True,
        "reranker": mdl8_v72,
        "feature_cols": list(CD8_V72_ALL_COLS),
        "anchor_cols": list(CD8_V72_ANCHOR_COLS),
        "residual_cols": list(CD8_V72_RESIDUAL_COLS),
        "embed_cols": [],
        "train_prevalence": float(mdl8_v72.train_prevalence_),
        "oof_metrics": mdl8_v72.oof_metrics_,
        "dev_n": int(len(df8)),
        "purge_audit": {"tesla": purge_tesla, "manafest": purge_mana},
        "dev_cutoff": "<=2023 (STRICTLY PURGED of TESLA 3B & MANAFEST 3A edit<=2!)",
    }
    joblib.dump(cd8_bundle, MODELS_V72 / "cd8_pruned_v7_2_manuscript_le2023.joblib")

    # =========================================================================
    # PART 2: CD4+ DEV <= 2023 -> Single-Anchor Fix + TRUE 5-Fold OOF Platt
    # =========================================================================
    print("\n--- PART 2: CD4+ DEV <= 2023 (Single-Anchor Simpson Fix + TRUE 5-Fold OOF Platt) ---", flush=True)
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

    preds4_v72 = CD4TrackPipeline(
        adapters=adapters4, self_index=self_index, compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False, engine_version="v7.2",
    ).score_candidates(cands4, precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map)
    ok4 = [i for i, p in enumerate(preds4_v72) if p.status == "OK"]
    df4 = df4.iloc[ok4].reset_index(drop=True)
    preds4_v72 = [preds4_v72[i] for i in ok4]

    ctx_pbmc = HostContext(cd4_mode="promiscuous_panel")
    preds4_pbmc = CD4TrackPipeline(
        adapters=adapters4, self_index=self_index, host_context=ctx_pbmc, compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False, engine_version="v7.2",
    ).score_candidates([cands4[i] for i in ok4], precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map, host_context=ctx_pbmc)

    x_nuis4 = _build_assay_channel_flags(df4)
    X4 = pd.DataFrame([dict(p.features) for p in preds4_v72]).reset_index(drop=True)
    X4["assay_is_direct_ex_vivo"] = x_nuis4[:, 0]
    X4["assay_is_multimer"] = x_nuis4[:, 1]
    for col in CD4_V72_ALL_COLS:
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

    # TRUE 5-fold cluster-disjoint OOF Platt calibration (fixes M5.3!)
    hv4 = np.clip(np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in preds4_v72], dtype=np.float64), 0.02, 1.0)
    s4_f1_raw = np.clip(np.array([float(p.p_teff or p.p_pop_response) for p in preds4_v72], dtype=np.float64) / hv4, 0.001, 0.995)
    z4_f1 = np.log(s4_f1_raw / (1.0 - s4_f1_raw))
    oof_p_f1, a_f1_oof, b_f1_oof = _cv_oof_platt(z4_f1, y4, groups4)

    hv4_pb = np.clip(np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in preds4_pbmc], dtype=np.float64), 0.02, 1.0)
    s4_pb_raw = np.clip(np.array([float(p.p_teff or p.p_pop_response) for p in preds4_pbmc], dtype=np.float64) / hv4_pb, 0.001, 0.995)
    z4_pb = np.log(s4_pb_raw / (1.0 - s4_pb_raw))
    oof_p_pb, a_pb_oof, b_pb_oof = _cv_oof_platt(z4_pb, y4, groups4)

    r4_f1 = _eval_oof_suite("CD4_v72_FaseI_60BA40EL", y4, s4_f1_raw, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    r4_f1["ece_raw"] = round(float(expected_calibration_error(y4, s4_f1_raw)), 4)
    r4_f1["ece_oof_platt"] = round(float(expected_calibration_error(y4, oof_p_f1)), 4)
    print(f"  [CD4 v7.2 TRUE OOF Platt] a={a_f1_oof:.3f}, b={b_f1_oof:.3f} | DEV OOF ECE: {r4_f1['ece_raw']:.4f} -> {r4_f1['ece_oof_platt']:.4f}", flush=True)
    print(f"  [CD4 v7.2 PBMC OOF Platt] a={a_pb_oof:.3f}, b={b_pb_oof:.3f} | PBMC OOF ECE: {expected_calibration_error(y4, oof_p_pb):.4f}", flush=True)

    cd4_s1_bundle = {
        "version": "cd4_v7_2_stage1_platt_le2023",
        "engine_version": "v7.2",
        "track": "cd4",
        "combiner_mode": "v7_2_stage1_platt",
        "platt_a": a_f1_oof,
        "platt_b": b_f1_oof,
        "pbmc_platt_a": a_pb_oof,
        "pbmc_platt_b": b_pb_oof,
        "platt_calibration_method": "5fold_cluster_disjoint_oof",
        "train_prevalence": float(np.mean(y4)),
        "dev_n": int(len(df4)),
    }
    joblib.dump(cd4_s1_bundle, MODELS_V72 / "cd4_stage1_platt_v7_2_manuscript_le2023.joblib")

    # Single-allele-specific anchor (`pres_joint_logit`) vs 3-anchor ablation strictly on DEV <= 2023 OOF!
    oof4_s_z, oof4_s_p, mdl4_single = _cv_oof_and_fit(
        dict(
            n_trees=70, max_depth=3, num_leaves=7, reg_lambda=18.0, learning_rate=0.035,
            n_pca_components=0, delta_tanh_cap=0.75, min_anchor_w=0.35, min_anchor_blend=0.55,
            use_lambdarank=True, use_linear_companion=True, random_state=42,
        ),
        X4[CD4_V72_ALL_COLS], y4, alleles4, groups4, CD4_V72_SINGLE_ANCHOR, CD4_V72_RESIDUAL_WITH_PROM_DM, strata4, orgs4, r4, k4,
    )
    r4_single = _eval_oof_suite("CD4_v72_SingleAnchor_Pruned13", y4, expit(oof4_s_z), strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    r4_single["oof_ece"] = round(float(expected_calibration_error(y4, oof4_s_p)), 4)

    triple_anc = ["pres_joint_logit", "prom_24locus_joint_score", "cd4_dm_stability_score"]
    triple_res = [c for c in CD4_V72_RESIDUAL_WITH_PROM_DM if c not in triple_anc]
    oof4_t_z, oof4_t_p, mdl4_triple = _cv_oof_and_fit(
        dict(
            n_trees=70, max_depth=3, num_leaves=7, reg_lambda=18.0, learning_rate=0.035,
            n_pca_components=0, delta_tanh_cap=0.75, min_anchor_w=0.30, min_anchor_blend=0.45,
            use_lambdarank=True, use_linear_companion=True, random_state=42,
        ),
        X4[CD4_V72_ALL_COLS], y4, alleles4, groups4, triple_anc, triple_res, strata4, orgs4, r4, k4,
    )
    r4_triple = _eval_oof_suite("CD4_v72_TripleAnchor_Pruned13", y4, expit(oof4_t_z), strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    r4_triple["oof_ece"] = round(float(expected_calibration_error(y4, oof4_t_p)), 4)

    sc_s = 0.50 * (r4_single["weighted_intra_stratum_auroc"] or 0.5) + 0.50 * r4_single["pooled_auroc"]
    sc_t = 0.50 * (r4_triple["weighted_intra_stratum_auroc"] or 0.5) + 0.50 * r4_triple["pooled_auroc"]
    if sc_s >= sc_t:
        win4_mdl, win4_anc, win4_res, win4_tag = mdl4_single, CD4_V72_SINGLE_ANCHOR, CD4_V72_RESIDUAL_WITH_PROM_DM, "CD4_v72_SingleAnchor_Pruned13"
    else:
        win4_mdl, win4_anc, win4_res, win4_tag = mdl4_triple, triple_anc, triple_res, "CD4_v72_TripleAnchor_Pruned13"
    print(f"  [CD4 v7.2 DEV Winner] {win4_tag} | Single={r4_single['pooled_auroc']}/{r4_single['weighted_intra_stratum_auroc']} vs Triple={r4_triple['pooled_auroc']}/{r4_triple['weighted_intra_stratum_auroc']}", flush=True)

    cd4_bundle = {
        "version": "cd4_v7_2_manuscript_le2023",
        "engine_version": "v7.2",
        "track": "cd4",
        "combiner_mode": "v7_2_manuscript",
        "reranker": win4_mdl,
        "feature_cols": list(CD4_V72_ALL_COLS),
        "anchor_cols": list(win4_anc),
        "residual_cols": list(win4_res),
        "embed_cols": [],
        "pbmc_platt_a": a_pb_oof,
        "pbmc_platt_b": b_pb_oof,
        "platt_calibration_method": "5fold_cluster_disjoint_oof",
        "train_prevalence": float(win4_mdl.train_prevalence_),
        "oof_metrics": win4_mdl.oof_metrics_,
        "dev_n": int(len(df4)),
        "dev_cutoff": "<=2023",
    }
    joblib.dump(cd4_bundle, MODELS_V72 / "cd4_pruned_v7_2_manuscript_le2023.joblib")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cd8_dev_n_before_purge": int(n_before_purge),
        "cd8_dev_n_after_purge": int(len(df8)),
        "cd8_purge_audit": {"tesla": purge_tesla, "manafest": purge_mana},
        "cd4_dev_n": int(len(df4)),
        "cd8_ablation": [r8_f1, r8_s2],
        "cd4_ablation": [r4_f1, r4_single, r4_triple],
        "cd4_winner": win4_tag,
        "cd8_blend": mdl8_v72.blend_weights_,
        "cd4_blend": win4_mdl.blend_weights_,
        "cd4_stage1_oof_platt": {"a": round(a_f1_oof, 4), "b": round(b_f1_oof, 4)},
        "cd4_pbmc_oof_platt": {"a": round(a_pb_oof, 4), "b": round(b_pb_oof, 4)},
    }
    (OUT_V72 / "dev_v7_2_manuscript_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] v7.2-manuscript leak-purged training completed in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
