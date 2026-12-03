"""Phase 3 Offline Training, Zero-Leakage Far-Band Auditing, and Real-Data Ablation Benchmark (CPU).

Runs 100% offline on frozen snapshots in `data/curated/` using:
- Real DTU academic binaries (`NetMHCpan-4.2f`, `NetMHCstabpan-1.0c`, `NetMHCIIpan-4.3k`)
  with thermal-safe bounded parallelism (max_workers=4, nice -n 10, OMP_NUM_THREADS=1).
- Real MS-confirmed human self-peptidome joined with real HPA single-cell RNA p99 expression.
- Strict Zero-Leakage Far-Band splits (edit dist >= 3 for CD8+; core/nested-set/source for CD4+)
  AND strict Temporal split (<=2021 -> >=2022 Far-Band).
- Presentation-matched hard negatives (%Rank_EL <= 2.0 CD8+, <= 5.0 CD4+).
- Blocking debiasing tests: HLA-Only Null Baseline + Permuted-Label TreeSHAP Audit + nnPU Watchdog.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tcell_approach.adapters import build_configured_adapters
from tcell_approach.evaluation import (
    ZeroLeakageSplitter,
    assert_zero_leakage,
    auprc_with_baseline,
    classify_near_far_band,
    expected_calibration_error,
    macro_auc_partial,
    precision_at_k,
    run_hla_only_null_baseline,
    run_permuted_label_shap_audit,
    sample_presentation_matched_hard_negatives,
    stratified_evaluation_report,
)
from tcell_approach.models import (
    PhysicsInformedResidualReranker,
    nnpu_pi_sensitivity_sweep,
)
from tcell_approach.schemas import PeptideCandidate, RegimeType, TrackType
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
MODELS_DIR = REPO_ROOT / "models"
OUT_DIR = REPO_ROOT / "outputs" / "phase3_benchmark"

# Strict Rule #4 compliance: ZERO pure allele-identity proxies (no tapasin_dependence / allele_dm_stringency!)
CD8_ML_FEATURES = [
    "rank_el",
    "p_presentation",
    "t_half_h",
    "delta_el_ba",
    "cd8_stability_score",
    "proteasome_cleavage",
    "tap_transport",
    "erap1_trimming",
    "cd8_processing_score",
    "peptide_length",
    "bulge_length",
    "tcr_aromatic_frac",
    "tcr_mean_bulk",
    "tcr_mean_aromaticity",
    "tcr_abs_charge_density",
    "tcr_rel_hydro_delta",
    "bulge_entropic_factor",
    "cd8_bulge_score",
    "koncz_score",
    "self_tcr_similarity",
    "self_scrna_p99",
    "foreignness",
    "shannon_entropy",
    "max_repeat_fraction",
]

CD4_ML_FEATURES = [
    "rank_el",
    "p_presentation",
    "register_entropy",
    "register_entropy_norm",
    "register_margin_12",
    "c_pfr_net_charge",
    "n_pfr_net_charge",
    "pro_exopeptidase_protection",
    "cd4_tcr5_aromaticity",
    "cd4_tcr5_bulk",
    "cd4_register_pfr_score",
    "productive_flank_cleavage",
    "destructive_core_cleavage",
    "cd4_apl_3d_score",
    "p1_pocket_fit",
    "nt_hbond_integrity",
    "delta_el_ba_cd4",
    "cd4_dm_stability_score",
    "koncz_score",
    "treg_risk",
    "janus_human_degeneracy",
    "janus_microbiome_degeneracy",
    "secondary_register_max_sim",
    "self_tcr_similarity",
    "self_scrna_p99",
    "shannon_entropy",
]


def compute_anchor_margin(df: pd.DataFrame, anchor_mode: str) -> np.ndarray:
    """Deterministic Stage-2 anchor margin shared across training, SHAP audit, temporal split, and CLI."""
    if anchor_mode == "stage1_margin":
        return df["base_margin_logit"].to_numpy(dtype=np.float64)
    p_pres = np.clip(df["p_presentation"].to_numpy(dtype=np.float64), 0.01, 0.99)
    return 0.65 * np.log(p_pres / (1.0 - p_pres))


def _extract_features_for_track(
    track: TrackType,
    input_path: Path,
    cache_path: Path,
    self_index: SelfToleranceIndex,
) -> pd.DataFrame:
    if cache_path.exists():
        print(f"  [Cache hit] Loading pre-scored real DTU features from {cache_path}")
        return pd.read_parquet(cache_path)

    raw_df = pd.read_csv(input_path, sep="\t")
    print(f"  Scoring {len(raw_df):,} real {track.value.upper()} pairs with configured DTU binaries (4 CPU workers, nice 10) ...")
    t0 = time.perf_counter()

    candidates: list[PeptideCandidate] = []
    meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in raw_df.itertuples(index=False):
        reg_str = str(getattr(row, "regime", "viral"))
        try:
            reg = RegimeType(reg_str)
        except ValueError:
            reg = RegimeType.VIRAL
        pep = str(row.peptide).strip().upper()
        al = str(row.canonical_allele).strip()
        cand = PeptideCandidate(
            peptide=pep,
            allele=al,
            track=track,
            regime=reg,
            source_protein_id=str(getattr(row, "source_protein_id", "unknown")),
            label=int(row.label),
            assay_type=str(getattr(row, "assay_type", "unknown")),
            n_donors_tested=int(getattr(row, "n_assays_total", 1)),
            n_donors_responded=int(getattr(row, "n_assays_pos", 0)),
        )
        candidates.append(cand)
        meta_by_key[(pep, al)] = {
            "label": int(row.label),
            "n_assays_pos": int(getattr(row, "n_assays_pos", 0)),
            "n_assays_total": int(getattr(row, "n_assays_total", 1)),
            "empirical_rf": float(getattr(row, "empirical_rf", 0.0)),
            "assay_type": str(getattr(row, "assay_type", "unknown")),
            "source_organism": str(getattr(row, "source_organism", "unknown")),
            "pub_year": int(getattr(row, "pub_year", 2020)),
        }

    adapters, versions = build_configured_adapters(track=track, use_fallback_only=False)
    print(f"    Active backbones: {versions}")
    pipeline = (
        CD8TrackPipeline(adapters=adapters, self_index=self_index)
        if track == TrackType.CD8
        else CD4TrackPipeline(adapters=adapters, self_index=self_index)
    )
    preds = pipeline.score_candidates(candidates)
    elapsed = time.perf_counter() - t0
    print(f"    Scored {len(preds):,} pairs in {elapsed:.1f}s ({len(preds)/max(0.1, elapsed):.1f} pairs/s on CPU)")

    rows: list[dict[str, Any]] = []
    for p in preds:
        if p.status != "OK":
            continue
        meta = meta_by_key.get((p.peptide, p.canonical_allele), {})
        rec: dict[str, Any] = {
            "peptide": p.peptide,
            "canonical_allele": p.canonical_allele,
            "regime": p.regime.value,
            "source_protein_id": p.source_protein_id,
            "p_presentation": p.p_presentation,
            "stage1_p_pop": p.p_pop_response,
            "stage1_epistemic": p.epistemic_uncertainty,
            "p_treg_risk": p.p_treg_risk if p.p_treg_risk is not None else 0.0,
            "p_tfh_b_help": p.p_tfh_b_help if p.p_tfh_b_help is not None else 0.0,
            "allele_evidence_tier": p.allele_evidence_tier.value,
            **meta,
            **p.features,
        }
        rows.append(rec)

    feat_df = pd.DataFrame(rows)
    feat_df.to_parquet(cache_path, index=False)
    print(f"    Cached {len(feat_df):,} OK scored rows -> {cache_path}")
    return feat_df


def _quick_metrics(df_eval: pd.DataFrame, score_col: str) -> dict[str, float | int | None]:
    if len(df_eval) == 0:
        return {"n": 0}
    y = df_eval["label"].to_numpy(dtype=int)
    s = df_eval[score_col].to_numpy(dtype=float)
    ap = auprc_with_baseline(y, s)
    auroc = round(float(roc_auc_score(y, s)), 4) if len(set(y.tolist())) >= 2 else None
    return {
        "n": int(len(df_eval)),
        "n_pos": int(y.sum()),
        "auroc": auroc,
        "auprc": ap["auprc"],
        "prevalence_pi": ap["prevalence_pi"],
        "delta_auprc": ap["delta_auprc"],
        "p_at_20": precision_at_k(y, s, 20),
        "macro_auc_01": macro_auc_partial(df_eval, label_col="label", score_col=score_col),
        "ece": expected_calibration_error(y, np.clip(s, 0.0, 1.0)),
    }


def _train_and_audit_track(
    track: TrackType,
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    hard_neg_rank_thresh: float,
    model_out_path: Path,
) -> dict[str, Any]:
    print(f"\n==================== AUDITING TRACK {track.value.upper()} ====================")
    use_cols = [c for c in feature_cols if c in feat_df.columns]
    work = feat_df.dropna(subset=["label", "rank_el", "base_margin_logit"]).reset_index(drop=True)
    work[use_cols] = work[use_cols].fillna(0.0)

    # 1. Strict Zero-Leakage Far-Band Split (edit dist >= 3 CD8+; nested-set/core/source CD4+)
    splitter = ZeroLeakageSplitter(
        track=track.value,
        min_edit_distance_cd8=3,
        nested_overlap_k=7,
        group_by_source_protein=True,
    )
    tr_idx, te_idx = splitter.split_cold_peptide(work, test_fraction=0.25, seed=42)
    train_df = work.iloc[tr_idx].reset_index(drop=True)
    test_df = work.iloc[te_idx].reset_index(drop=True)

    # Blocking leakage assertion!
    assert_zero_leakage(train_df, test_df, track=track.value, min_edit_dist_cd8=3, nested_overlap_k=7)
    test_df["band"] = classify_near_far_band(train_df["peptide"].tolist(), test_df["peptide"].tolist())
    far_frac = float((test_df["band"] == "FAR_BAND").mean())
    print(
        f"  Zero-leakage verified! Train={len(train_df)} (pos={int(train_df['label'].sum())}), "
        f"Test={len(test_df)} (pos={int(test_df['label'].sum())}, FAR_BAND={far_frac:.1%})"
    )

    # Anchor Stage 2 residual cleanly and consistently across main split, SHAP audit, temporal split, & CLI
    anchor_mode = "presentation_logit" if track == TrackType.CD8 else "stage1_margin"
    init_tr = compute_anchor_margin(train_df, anchor_mode)
    init_te = compute_anchor_margin(test_df, anchor_mode)

    reranker = PhysicsInformedResidualReranker(
        n_estimators_bag=7,
        n_trees=65 if track == TrackType.CD8 else 30,
        max_depth=4 if track == TrackType.CD8 else 2,
        num_leaves=10 if track == TrackType.CD8 else 4,
        reg_lambda=10.0 if track == TrackType.CD8 else 35.0,
        learning_rate=0.04,
        use_monotonic_constraints=True,
        use_intra_hla_debiasing=True,
        random_state=42,
    )
    reranker.fit(
        X=train_df[use_cols],
        y=train_df["label"].to_numpy(dtype=int),
        base_margin_logit=init_tr,
        alleles=train_df["canonical_allele"].tolist(),
        assay_types=train_df["assay_type"].tolist(),
        n_donors=train_df["n_assays_total"].tolist(),
        cal_fraction=0.20,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"reranker": reranker, "feature_cols": use_cols, "track": track.value, "anchor_mode": anchor_mode},
        model_out_path,
    )

    # Predict on strictly unseen Far-Band test set
    stage2_out = reranker.predict_with_uncertainty(
        test_df[use_cols],
        init_te,
    )

    # Construct ablation comparison scores on test_df
    eval_df = test_df.copy()
    # Baseline 0: HLA-only empirical prior from train_df
    tr_y = train_df["label"].to_numpy(dtype=int)
    global_pi = float(tr_y.mean())
    pos_c = train_df.groupby("canonical_allele")["label"].sum().to_dict()
    tot_c = train_df.groupby("canonical_allele")["label"].count().to_dict()
    eval_df["score_hla_only"] = [
        (pos_c.get(al, 0) + 2.0 * global_pi) / (tot_c.get(al, 0) + 2.0) for al in eval_df["canonical_allele"]
    ]
    # Baseline 1: Pure HLA Backbone Presentation (NetMHCpan-4.2f / NetMHCIIpan-4.3k)
    eval_df["score_hla_backbone"] = eval_df["p_presentation"]
    # Baseline 2: HLA Backbone + Stability (NetMHCstabpan / DM stability)
    stab_col = "cd8_stability_score" if track == TrackType.CD8 else "cd4_dm_stability_score"
    eval_df["score_hla_plus_stab"] = 0.60 * eval_df["p_presentation"] + 0.40 * eval_df[stab_col]
    # Baseline 3: Stage 1 Mechanistic Cascade (zero training on IEDB labels!)
    eval_df["score_stage1_mech"] = eval_df["stage1_p_pop"]
    # Model 4: Stage 2 Physics-Informed Residual LightGBM
    eval_df["p_pop_response"] = stage2_out["prob_mean"]
    eval_df["epistemic_uncertainty"] = stage2_out["epistemic_std"]

    # Presentation-matched hard-negative subset (strict EL <= 2% CD8+ / <= 5% CD4+)
    hard_df = sample_presentation_matched_hard_negatives(
        eval_df, neg_per_pos=5, max_rank_el=hard_neg_rank_thresh, seed=42
    )
    # Also evaluate purely on all presented test candidates (rank_el <= threshold)
    pres_df = eval_df[eval_df["rank_el"] <= hard_neg_rank_thresh].reset_index(drop=True)

    ablation_full = {
        "0_HLA_ONLY_NULL": _quick_metrics(eval_df, "score_hla_only"),
        "1_HLA_BACKBONE_ONLY": _quick_metrics(eval_df, "score_hla_backbone"),
        "2_HLA_PLUS_STABILITY": _quick_metrics(eval_df, "score_hla_plus_stab"),
        "3_STAGE1_MECHANISTIC": _quick_metrics(eval_df, "score_stage1_mech"),
        "4_STAGE2_RESIDUAL_ML": _quick_metrics(eval_df, "p_pop_response"),
    }
    ablation_hard = {
        "0_HLA_ONLY_NULL": _quick_metrics(hard_df, "score_hla_only"),
        "1_HLA_BACKBONE_ONLY": _quick_metrics(hard_df, "score_hla_backbone"),
        "2_HLA_PLUS_STABILITY": _quick_metrics(hard_df, "score_hla_plus_stab"),
        "3_STAGE1_MECHANISTIC": _quick_metrics(hard_df, "score_stage1_mech"),
        "4_STAGE2_RESIDUAL_ML": _quick_metrics(hard_df, "p_pop_response"),
    }
    ablation_presented_all = {
        "0_HLA_ONLY_NULL": _quick_metrics(pres_df, "score_hla_only"),
        "1_HLA_BACKBONE_ONLY": _quick_metrics(pres_df, "score_hla_backbone"),
        "2_HLA_PLUS_STABILITY": _quick_metrics(pres_df, "score_hla_plus_stab"),
        "3_STAGE1_MECHANISTIC": _quick_metrics(pres_df, "score_stage1_mech"),
        "4_STAGE2_RESIDUAL_ML": _quick_metrics(pres_df, "p_pop_response"),
    }

    # 3. Blocking Debiasing Tests (Zhang et al. 2026 & Gonzalez 2026)
    hla_null_full = run_hla_only_null_baseline(
        train_df["canonical_allele"].tolist(),
        train_df["label"].to_numpy(dtype=int),
        eval_df["canonical_allele"].tolist(),
        eval_df["label"].to_numpy(dtype=int),
        eval_df["p_pop_response"].to_numpy(dtype=float),
    )
    hla_null_hard = run_hla_only_null_baseline(
        train_df["canonical_allele"].tolist(),
        train_df["label"].to_numpy(dtype=int),
        hard_df["canonical_allele"].tolist(),
        hard_df["label"].to_numpy(dtype=int),
        hard_df["p_pop_response"].to_numpy(dtype=float),
    )

    real_shap = reranker.explain_treeshap(eval_df[use_cols])
    shap_audit = run_permuted_label_shap_audit(
        train_df[use_cols],
        train_df["label"].to_numpy(dtype=int),
        init_tr,
        train_df["canonical_allele"].tolist(),
        eval_df[use_cols],
        real_shap,
        n_perms=3,
        seed=42,
        model_kwargs={
            "n_estimators_bag": 3,
            "n_trees": reranker.n_trees,
            "max_depth": reranker.max_depth,
            "num_leaves": reranker.num_leaves,
            "reg_lambda": reranker.reg_lambda,
            "learning_rate": reranker.learning_rate,
            "use_monotonic_constraints": reranker.use_monotonic_constraints,
            "use_intra_hla_debiasing": reranker.use_intra_hla_debiasing,
        },
    )

    # 4. nnPU Watchdog sensitivity sweep on test probabilities
    pos_probs = eval_df.loc[eval_df["label"] == 1, "p_pop_response"].to_numpy()
    unlab_probs = eval_df["p_pop_response"].to_numpy()
    pi_emp = float(train_df["label"].mean())
    nnpu_sweep = [
        {
            "pi_p": r.pi_p,
            "nnpu_risk": r.nnpu_risk,
            "clipping_rate": r.clipping_rate,
            "alert": r.alert_overestimated_pi,
        }
        for r in nnpu_pi_sensitivity_sweep(pos_probs, unlab_probs, pi_hat=min(0.40, pi_emp))
    ]

    # 5. Mandatory Stratified Evaluation Report
    stratified = stratified_evaluation_report(eval_df, score_col="p_pop_response", label_col="label")
    stratified_backbone = stratified_evaluation_report(eval_df, score_col="score_hla_backbone", label_col="label")

    # 6. Strict Temporal Split (<= 2021 train -> >= 2022 Far-Band test)
    temp_result: dict[str, Any] = {"skipped": True}
    temp_tr = work[work["pub_year"] <= 2021].reset_index(drop=True)
    temp_te_raw = work[work["pub_year"] >= 2022].reset_index(drop=True)
    if len(temp_tr) >= 80 and len(temp_te_raw) >= 30:
        bands_t = classify_near_far_band(temp_tr["peptide"].tolist(), temp_te_raw["peptide"].tolist())
        temp_te = temp_te_raw[[b == "FAR_BAND" for b in bands_t]].reset_index(drop=True)
        # Also remove shared source proteins
        tr_prots = set(temp_tr["source_protein_id"]) - {"unknown"}
        temp_te = temp_te[~temp_te["source_protein_id"].isin(tr_prots)].reset_index(drop=True)
        if len(temp_te) >= 25 and temp_te["label"].nunique() == 2:
            m_temp = PhysicsInformedResidualReranker(
                n_estimators_bag=7,
                n_trees=65 if track == TrackType.CD8 else 30,
                max_depth=4 if track == TrackType.CD8 else 2,
                num_leaves=10 if track == TrackType.CD8 else 4,
                reg_lambda=10.0 if track == TrackType.CD8 else 35.0,
                learning_rate=0.04,
                use_monotonic_constraints=True,
                use_intra_hla_debiasing=True,
                random_state=42,
            )
            init_t_tr = compute_anchor_margin(temp_tr, anchor_mode)
            init_t_te = compute_anchor_margin(temp_te, anchor_mode)
            m_temp.fit(
                temp_tr[use_cols],
                temp_tr["label"].to_numpy(dtype=int),
                init_t_tr,
                temp_tr["canonical_allele"].tolist(),
                cal_fraction=0.20,
            )
            t_out = m_temp.predict_with_uncertainty(temp_te[use_cols], init_t_te)
            temp_te["p_pop_response"] = t_out["prob_mean"]
            temp_te["score_hla_backbone"] = temp_te["p_presentation"]
            temp_te["score_stage1_mech"] = temp_te["stage1_p_pop"]
            temp_result = {
                "skipped": False,
                "n_train_le_2021": int(len(temp_tr)),
                "n_test_ge_2022_farband": int(len(temp_te)),
                "n_pos_test": int(temp_te["label"].sum()),
                "backbone_only": _quick_metrics(temp_te, "score_hla_backbone"),
                "stage1_mechanistic": _quick_metrics(temp_te, "score_stage1_mech"),
                "stage2_residual_ml": _quick_metrics(temp_te, "p_pop_response"),
            }

    # Top verified non-artifact features sorted by mean |SHAP|
    top_shap = sorted(shap_audit["real_mean_abs_shap"].items(), key=lambda kv: kv[1], reverse=True)[:10]

    return {
        "track": track.value,
        "dataset_summary": {
            "n_total_ok": int(len(work)),
            "n_train": int(len(train_df)),
            "n_test_farband": int(len(eval_df)),
            "n_hard_neg_eval": int(len(hard_df)),
            "n_presented_eval": int(len(pres_df)),
            "hard_neg_rank_thresh": hard_neg_rank_thresh,
            "n_alleles": int(work["canonical_allele"].nunique()),
            "regimes": work["regime"].value_counts().to_dict(),
        },
        "ablation_farband_full": ablation_full,
        "ablation_hard_negatives_matched": ablation_hard,
        "ablation_presented_only": ablation_presented_all,
        "blocking_test_hla_only_full": hla_null_full,
        "blocking_test_hla_only_hard": hla_null_hard,
        "blocking_test_permuted_shap": {
            "passed": shap_audit["passed"],
            "signal_to_null_ratio": shap_audit["signal_to_null_ratio"],
            "verified_features": shap_audit["verified_non_artifact_features"],
            "top_10_mean_abs_shap": top_shap,
        },
        "nnpu_watchdog_sweep": nnpu_sweep,
        "stratified_stage2": stratified,
        "stratified_backbone": stratified_backbone,
        "temporal_split_le2021_to_ge2022_farband": temp_result,
        "model_path": str(model_out_path),
    }


def _render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# Reporte de Cierre Fase 3 — Entrenamiento, Ablaciones y Auditoría Cero-Fugas (*Far-Band*) en Datos Reales",
        "",
        "> [!IMPORTANT]",
        "> Todas las evaluaciones se ejecutaron **100% offline en CPU** usando scores reales de **`NetMHCpan-4.2f`**, **`NetMHCstabpan-1.0c`** y **`NetMHCIIpan-4.3k`**, autopeptidoma humano real MS-confirmado + **HPA scRNA-seq p99**, particiones estrictas **`FAR_BAND`** verificadas con `assert_zero_leakage`, y pruebas bloqueantes contra atajos intra-HLA.",
        "",
    ]

    for key in ("cd8", "cd4"):
        res = results[key]
        ds = res["dataset_summary"]
        lines.extend([
            f"## Track {key.upper()} — Resultados en Datos Reales IEDB + DTU",
            "",
            f"- **Total pares reales válidos:** `{ds['n_total_ok']}` (`train={ds['n_train']}`, `test FAR_BAND={ds['n_test_farband']}`, `hard-negatives emparejados={ds['n_hard_neg_eval']}`, `presentados EL≤{ds['hard_neg_rank_thresh']}%={ds['n_presented_eval']}`)",
            f"- **Alelos HLA distintos:** `{ds['n_alleles']}` | **Regímenes:** `{ds['regimes']}`",
            "",
            "### Ablación en Test Completo (*FAR_BAND* Cero-Fugas)",
            "",
            "| Modelo | AUROC | AUPRC (π base) | ΔAUPRC | P@20 (TTIF) | macro-AUC₀.₁ | ECE |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mname, m in res["ablation_farband_full"].items():
            lines.append(
                f"| `{mname}` | {m.get('auroc')} | **{m.get('auprc')}** ({m.get('prevalence_pi')}) | "
                f"{m.get('delta_auprc'):+.4f} | {m.get('p_at_20')} | {m.get('macro_auc_01')} | {m.get('ece')} |"
            )

        lines.extend([
            "",
            f"### Ablación en *Hard Negatives* Emparejados por Presentación (`%Rank_EL ≤ {ds['hard_neg_rank_thresh']}%`, Mismo Alelo y Longitud)",
            "",
            "| Modelo | n (pos) | AUROC | AUPRC (π base) | ΔAUPRC | P@20 | macro-AUC₀.₁ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mname, m in res["ablation_hard_negatives_matched"].items():
            if m.get("n", 0) == 0:
                continue
            lines.append(
                f"| `{mname}` | {m['n']} ({m['n_pos']}) | {m.get('auroc')} | **{m.get('auprc')}** ({m.get('prevalence_pi')}) | "
                f"{m.get('delta_auprc'):+.4f} | {m.get('p_at_20')} | {m.get('macro_auc_01')} |"
            )

        h_full = res["blocking_test_hla_only_full"]
        h_hard = res["blocking_test_hla_only_hard"]
        sh = res["blocking_test_permuted_shap"]
        lines.extend([
            "",
            "### Pruebas Bloqueantes de *Debiasing* y Watchdog",
            f"- **Prueba 1 — Baseline Solo-HLA (Test Completo):** `passed={h_full.get('passed')}` | **Intra-HLA Macro AUROC={h_full.get('intra_hla_macro_auroc')}** (Solo-HLA=0.5000), **Intra-HLA Macro ΔAUPRC=`{h_full.get('intra_hla_macro_delta_auprc', 0):+.4f}`** en `{h_full.get('n_alleles_evaluated_intra')}` alelos *(Pooled Stage 2 AUPRC={h_full.get('model_auprc')} vs Solo-HLA={h_full.get('hla_only_auprc')}; el score pooled de Solo-HLA refleja la paradoja de Simpson por alelos con 95% positivos en IEDB)*",
            f"- **Prueba 1b — Baseline Solo-HLA (*Hard Negatives* Emparejados):** `passed={h_hard.get('passed')}` | **Intra-HLA Macro AUROC={h_hard.get('intra_hla_macro_auroc')}**, **Intra-HLA Macro ΔAUPRC=`{h_hard.get('intra_hla_macro_delta_auprc', 0):+.4f}`** en `{h_hard.get('n_alleles_evaluated_intra')}` alelos",
            f"- **Prueba 2 — Auditoría TreeSHAP Etiquetas Permutadas:** `passed={sh['passed']}`, ratio señal/nulo = `{sh['signal_to_null_ratio']}×`, features verificadas = `{len(sh['verified_features'])}`",
            f"- **Top 5 features TreeSHAP reales:** `{sh['top_10_mean_abs_shap'][:5]}`",
        ])

        lines.extend([
            "",
            "### Cortes Estratificados Obligatorios (Stage 2 vs. Backbone HLA Solo)",
            "",
            "| Estrato | n (pos) | Backbone AUPRC | Stage 2 AUPRC | Backbone AUROC | Stage 2 AUROC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sl_name in ("FAR_BAND", "NON_HLA_A0201", "HLA_C_ISOLATED", "NON_9MER", "HLA_DQ_DP", "REGIME_VIRAL", "REGIME_BACTERIAL", "REGIME_CANCER"):
            s2 = res["stratified_stage2"].get(sl_name, {})
            sb = res["stratified_backbone"].get(sl_name, {})
            if s2.get("n", 0) >= 10 and s2.get("n_pos", 0) >= 2:
                lines.append(
                    f"| `{sl_name}` | {s2['n']} ({s2['n_pos']}) | {sb.get('auprc')} | **{s2.get('auprc')}** | "
                    f"{sb.get('auroc')} | **{s2.get('auroc')}** |"
                )

        tmp = res["temporal_split_le2021_to_ge2022_farband"]
        if not tmp.get("skipped"):
            lines.extend([
                "",
                f"### Validación Temporal Estricta (≤ 2021 → ≥ 2022 *FAR_BAND*, n={tmp['n_test_ge_2022_farband']}, pos={tmp['n_pos_test']})",
                f"- **Backbone HLA solo:** AUROC={tmp['backbone_only'].get('auroc')}, AUPRC={tmp['backbone_only'].get('auprc')}",
                f"- **Stage 1 Mecanicista:** AUROC={tmp['stage1_mechanistic'].get('auroc')}, AUPRC={tmp['stage1_mechanistic'].get('auprc')}",
                f"- **Stage 2 Residual ML:** AUROC={tmp['stage2_residual_ml'].get('auroc')}, AUPRC={tmp['stage2_residual_ml'].get('auprc')}",
            ])
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading real HLA-restricted self-peptidome + HPA single-cell RNA p99 ...")
    self_entries = load_real_or_default_self_peptidome(CURATED_DIR / "self_peptidome_real.tsv.gz")
    self_index = SelfToleranceIndex(entries=self_entries)
    print(f"  Loaded {len(self_entries):,} self-peptidome entries into CPU SelfToleranceIndex.")

    cd8_feats = _extract_features_for_track(
        TrackType.CD8,
        CURATED_DIR / "iedb_cd8_real.tsv.gz",
        CURATED_DIR / "features_cd8_real.parquet",
        self_index,
    )
    cd4_feats = _extract_features_for_track(
        TrackType.CD4,
        CURATED_DIR / "iedb_cd4_real.tsv.gz",
        CURATED_DIR / "features_cd4_real.parquet",
        self_index,
    )

    cd8_audit = _train_and_audit_track(
        TrackType.CD8, cd8_feats, CD8_ML_FEATURES, hard_neg_rank_thresh=2.0, model_out_path=MODELS_DIR / "cd8_residual_v1.joblib"
    )
    cd4_audit = _train_and_audit_track(
        TrackType.CD4, cd4_feats, CD4_ML_FEATURES, hard_neg_rank_thresh=5.0, model_out_path=MODELS_DIR / "cd4_residual_v1.joblib"
    )

    results = {"cd8": cd8_audit, "cd4": cd4_audit}
    json_path = OUT_DIR / "phase3_audit_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md = _render_markdown(results)
    md_path = OUT_DIR / "phase3_benchmark_report.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"\nPhase 3 benchmark & models complete!\n  Report: {md_path}\n  JSON:   {json_path}")


if __name__ == "__main__":
    main()
