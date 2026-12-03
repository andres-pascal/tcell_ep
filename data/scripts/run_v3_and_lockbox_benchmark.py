"""Phase V3 Verification: Non-Regression on Suites 1-5 + Single-Shot Blind Evaluation on Virgin Lockbox 6A-6C.

Strict anti-adaptive-overfitting design:
  1. Trains decoupled Stage 2 v3 models strictly on `pub_year <= 2023` binders ONLY,
     with ZERO raw presentation features (`rank_el`/`rank_ba`/`p_presentation`) in trees,
     `min_anchor_alpha=0.75`, `residual_scale=0.50`, and `presentation_gate=p_presentation`.
  2. Runs Non-Regression Audit on Suites 1-5 (explicitly labeled `[DEV / NON-REGRESSION]`),
     reusing cached external SOTA scores from `outputs/benchmark_h2h/raw_scores/`.
  3. Opens the SHA-256 sealed Virgin Suite 6 Lockbox (`6A CD8 2025-2026`, `6B CD8 Double-Cold
     16 Unseen Global Alleles`, `6C CD4 Virgin Double-Cold/Recent` — 1,910 FAR_BAND pairs)
     EXACTLY ONCE, comparing frozen v2 vs v3 (`Stage 1 v3`, `Stage 2 v3`, `v3 + Orthogonal`)
     vs ALL external SOTA predictors with Paired DeLong + Cluster Bootstrap (B=2,000) + BH-FDR.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
LOCKBOX_DIR = BENCH_DIR / "lockbox_v3"
FROZEN_V2_DIR = REPO_ROOT / "outputs" / "benchmark_h2h" / "lockbox_v2_frozen"
RAW_V2_DIR = REPO_ROOT / "outputs" / "benchmark_h2h" / "raw_scores"
OUT_V3_DIR = REPO_ROOT / "outputs" / "benchmark_v3_lockbox"
V3_MODELS_DIR = BENCH_DIR / "models_v3"

sys.path.insert(0, str(REPO_ROOT / "data" / "scripts"))
from tcell_approach.adapters import build_configured_adapters  # noqa: E402
from tcell_approach.adapters.benchmark_tools import (  # noqa: E402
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
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives  # noqa: E402
from tcell_approach.evaluation.head_to_head import (  # noqa: E402
    compare_reference_vs_competitors,
    evaluate_predictor_summary,
)
from tcell_approach.evaluation.splits import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.models import PhysicsInformedResidualReranker, combine_orthogonal_scores  # noqa: E402
from tcell_approach.schemas import PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402

# PURE POST-PRESENTATION FEATURES FOR DECOUPLED STAGE 2 v3 (ZERO rank_el / rank_ba / p_presentation!)
CD8_POST_PRES_FEATURES_V3 = [
    "t_half_h", "log_t_half", "rank_stab", "t_half_allele_z", "delta_el_ba",
    "cd8_stability_score", "proteasome_cleavage", "internal_cleavage_survival",
    "tap_transport", "erap1_trimming", "cd8_processing_score", "bulge_length",
    "tcr_aromatic_frac", "tcr_mean_bulk", "tcr_apex_bulk", "tcr_mean_aromaticity",
    "tcr_net_charge", "tcr_abs_charge_density", "tcr_proline_rigidity",
    "tcr_rel_hydro_delta", "bulge_entropic_factor", "cd8_bulge_score",
    "koncz_score", "self_tcr_similarity", "foreignness",
]
CD4_POST_PRES_FEATURES_V3 = [
    "core_rel", "register_entropy", "register_entropy_norm", "register_margin_12",
    "pfr_n_len", "pfr_c_len", "c_pfr_net_charge", "n_pfr_net_charge",
    "pro_exopeptidase_protection", "cd4_tcr5_aromaticity", "cd4_tcr5_bulk",
    "cd4_tcr5_hydro", "cd4_tcr5_net_charge", "cd4_register_pfr_score",
    "p1_pocket_fit", "nt_hbond_integrity", "delta_el_ba_gated", "delta_el_ba_z",
    "el_survival_proxy", "cd4_dm_stability_score", "koncz_score", "treg_risk",
    "janus_human_degeneracy", "janus_microbiome_degeneracy",
    "secondary_register_max_sim", "self_tcr_similarity",
]

RISK_FLAG_TOKENS = {
    "CTX_TREG_SELF_HOMOLOGY",
    "FREE_CYSTEINE_ARTIFACT",
    "HLA_LOH_LOST",
    "3D_STRUCTURAL_MIMICRY_VETO",
}


def _rank_score(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    m = np.isfinite(arr)
    out[m] = -np.log10(np.maximum(1e-4, arr[m]))
    return out


def _score_tcell_v3_rowwise(
    df: pd.DataFrame,
    track: TrackType,
    self_index: SelfToleranceIndex,
) -> tuple[pd.DataFrame, float]:
    """Run v3 internal pipeline returning 1:1 row-indexed features (fixes duplicate peptide-allele overwrite!)."""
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
    pipe = (
        CD8TrackPipeline(adapters=adapters, self_index=self_index)
        if track == TrackType.CD8
        else CD4TrackPipeline(adapters=adapters, self_index=self_index)
    )
    preds = pipe.score_candidates(cands)
    elapsed = round(time.perf_counter() - t0, 2)

    # 1:1 positional preservation (len(preds) == len(cands) strictly in CD8/CD4 pipelines!)
    rows = []
    for p in preds:
        if p.status != "OK":
            rows.append({"status": p.status})
            continue
        rows.append(
            {
                "status": "OK",
                "p_presentation": float(p.p_presentation),
                "tcell_stage1_v3": float(p.p_pop_response),
                "p_treg_risk": float(p.p_treg_risk) if p.p_treg_risk is not None else 0.0,
                "hard_veto_multiplier": float(p.features.get("hard_veto_multiplier", 1.0)),
                "safety_flags": "|".join(p.diagnostic_flags) if p.diagnostic_flags else "",
                "self_tcr_max_sim": float(p.features.get("self_tcr_similarity", 0.0)),
                **p.features,
            }
        )
    return pd.DataFrame(rows), elapsed


def _train_decoupled_stage2_v3() -> tuple[dict[str, Any], dict[str, Any]]:
    """Train decoupled post-presentation Stage 2 v3 models strictly on pub_year <= 2023 binders."""
    print("=== Training Decoupled Post-Presentation Stage 2 v3 Models (strictly train <= 2023 binders) ===", flush=True)
    V3_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundles = []
    for track, feat_p, feat_cols, max_rk, out_p in [
        (TrackType.CD8, CURATED_DIR / "features_cd8_real_v2.parquet", CD8_POST_PRES_FEATURES_V3, 5.0, V3_MODELS_DIR / "cd8_stage2_v3_le2023.joblib"),
        (TrackType.CD4, CURATED_DIR / "features_cd4_real_v2.parquet", CD4_POST_PRES_FEATURES_V3, 10.0, V3_MODELS_DIR / "cd4_stage2_v3_le2023.joblib"),
    ]:
        fdf = pd.read_parquet(feat_p)
        tr = fdf[(fdf["pub_year"] <= 2023) & (fdf["rank_el"] <= max_rk)].dropna(subset=["label", "stage1_p_pop", "p_presentation"]).reset_index(drop=True)
        use_cols = [c for c in feat_cols if c in tr.columns]
        tr[use_cols] = tr[use_cols].fillna(0.0)
        sp = ZeroLeakageSplitter(track=track.value, min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
        cl = sp.build_clusters(tr)
        p_anc = np.clip(tr["stage1_p_pop"].to_numpy(dtype=np.float64), 0.005, 0.995)
        init_l = np.log(p_anc / (1.0 - p_anc))

        model = PhysicsInformedResidualReranker(
            n_estimators_bag=5,
            n_trees=45 if track == TrackType.CD8 else 40,
            max_depth=3,
            num_leaves=6,
            reg_lambda=20.0,
            learning_rate=0.04,
            use_monotonic_constraints=True,
            use_intra_hla_debiasing=True,
            calibrate_anchor=True,
            use_linear_companion=True,
            min_anchor_alpha=0.75,
            residual_scale=0.50,
            random_state=42,
        )
        model.fit(
            X=tr[use_cols],
            y=tr["label"].to_numpy(dtype=int),
            base_margin_logit=init_l,
            alleles=tr["canonical_allele"].tolist(),
            assay_types=tr["assay_type"].tolist() if "assay_type" in tr.columns else None,
            n_donors=tr["n_assays_total"].tolist() if "n_assays_total" in tr.columns else None,
            cal_fraction=0.20,
            groups=cl,
            organisms=tr["source_organism"].tolist() if "source_organism" in tr.columns else None,
        )
        bundle = {"model": model, "feature_cols": use_cols, "track": track.value, "train_cutoff": "<=2023_binders_only"}
        joblib.dump(bundle, out_p)
        print(
            f"  Saved {track.value.upper()} Stage 2 v3 (n={len(tr):,} binders <=2023, "
            f"alpha={model.anchor_alpha_:.3f}, beta={model.anchor_beta_:.3f}, lin_w={model.linear_blend_w_:.2f}) -> {out_p.name}",
            flush=True,
        )
        bundles.append(bundle)
    return bundles[0], bundles[1]


def _predict_stage2_v3(feat_df: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    use_cols = bundle["feature_cols"]
    X = pd.DataFrame({c: pd.to_numeric(feat_df.get(c, 0.0), errors="coerce").fillna(0.0) for c in use_cols})
    s1 = pd.to_numeric(feat_df.get("tcell_stage1_v3"), errors="coerce").to_numpy(dtype=float)
    pp = pd.to_numeric(feat_df.get("p_presentation"), errors="coerce").to_numpy(dtype=float)
    veto = pd.to_numeric(feat_df.get("hard_veto_multiplier", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    out = np.full(len(feat_df), np.nan, dtype=float)
    ok = np.isfinite(s1) & np.isfinite(pp)
    if np.any(ok):
        p_anc = np.clip(s1[ok], 0.005, 0.995)
        init_l = np.log(p_anc / (1.0 - p_anc))
        pr = bundle["model"].predict_with_uncertainty(X.loc[ok], init_l, presentation_gate=pp[ok])["prob_mean"]
        out[ok] = pr * veto[ok]
    return out


def _run_dev_non_regression(
    self_index: SelfToleranceIndex,
    s2_cd8_v3: dict[str, Any],
    s2_cd4_v3: dict[str, Any],
) -> dict[str, Any]:
    """Step 5: Verify v3 vs v2 non-regression across Suites 1-5 (explicitly labeled DEV / NON-REGRESSION)."""
    print("\n================ STEP 5: NON-REGRESSION AUDIT ON SUITES 1-5 (DEV) ================", flush=True)
    dev_res: dict[str, Any] = {}

    suite_specs = [
        ("suite1_cd8", TrackType.CD8, None),
        ("suite3a_manafest", TrackType.CD8, None),
        ("suite3b_tesla_patients", TrackType.CD8, "patient_id"),
        ("suite4_cd8_multiregime", TrackType.CD8, None),
        ("suite1_cd4", TrackType.CD4, None),
        ("suite4_cd4_multiregime", TrackType.CD4, None),
    ]

    for sname, track, pat_col in suite_specs:
        df = pd.read_parquet(RAW_V2_DIR / f"{sname}.parquet")
        feat_v3, el = _score_tcell_v3_rowwise(df, track, self_index)
        df["tcell_stage1_v2"] = df["tcell_stage1"]
        df["tcell_stage2_v2"] = df["tcell_stage2"]
        df["tcell_stage1_v3"] = pd.to_numeric(feat_v3["tcell_stage1_v3"], errors="coerce")
        df["tcell_stage2_v3"] = _predict_stage2_v3(feat_v3, s2_cd8_v3 if track == TrackType.CD8 else s2_cd4_v3)
        veto = pd.to_numeric(feat_v3.get("hard_veto_multiplier", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)

        # Opt-in orthogonal consensus (fixed a-priori 0.65 / 0.35 weights!)
        if track == TrackType.CD8:
            ext_d = {k: df[k].to_numpy(dtype=float) for k in ("prime21", "mixmhcpred3") if k in df.columns}
        else:
            ext_d = {k: df[k].to_numpy(dtype=float) for k in ("mixmhc2pred21", "tlimmuno2") if k in df.columns}
        df["tcell_v3_ortho"] = combine_orthogonal_scores(
            df["tcell_stage1_v3"].to_numpy(dtype=float), ext_d, hard_veto_multipliers=veto, tcell_weight=0.65
        )
        df.to_parquet(OUT_V3_DIR / f"dev_{sname}_v3.parquet", index=False)

        cols_show = (
            ["tcell_stage1_v2", "tcell_stage1_v3", "tcell_stage2_v2", "tcell_stage2_v3", "tcell_v3_ortho", "prime21", "bigmhc_im", "mixmhcpred3", "iedb_calis", "netmhcpan42_el"]
            if track == TrackType.CD8
            else ["tcell_stage1_v2", "tcell_stage1_v3", "tcell_stage2_v2", "tcell_stage2_v3", "tcell_v3_ortho", "tlimmuno2", "mixmhc2pred21", "netmhciipan43_el", "netmhciipan43_ba"]
        )
        cols_show = [c for c in cols_show if c in df.columns]
        summaries = [evaluate_predictor_summary(df, c, patient_col=pat_col) for c in cols_show]
        paired = compare_reference_vs_competitors(
            df, "tcell_stage1_v3", [c for c in cols_show if c != "tcell_stage1_v3"],
            patient_col=pat_col, n_boot=2000, seed=42,
        )
        dev_res[sname] = {
            "n_total": len(df),
            "summaries": summaries,
            "paired_vs_v3": paired.to_dict(orient="records"),
        }
        sm_map = {r["predictor"]: r for r in summaries}
        print(
            f"  [DEV {sname:22s}] v2_S1={sm_map['tcell_stage1_v2'].get('intra_hla_auroc')}/{sm_map['tcell_stage1_v2'].get('pooled_auroc')} "
            f"-> v3_S1={sm_map['tcell_stage1_v3'].get('intra_hla_auroc')}/{sm_map['tcell_stage1_v3'].get('pooled_auroc')} | "
            f"v2_S2={sm_map['tcell_stage2_v2'].get('intra_hla_auroc')}/{sm_map['tcell_stage2_v2'].get('pooled_auroc')} "
            f"-> v3_S2={sm_map['tcell_stage2_v3'].get('intra_hla_auroc')}/{sm_map['tcell_stage2_v3'].get('pooled_auroc')} | "
            f"v3_Ortho={sm_map['tcell_v3_ortho'].get('intra_hla_auroc')}/{sm_map['tcell_v3_ortho'].get('pooled_auroc')} ({el}s)",
            flush=True,
        )

        # Also check Suite 2A / 2B hard negatives on Suite 1 & Suite 4
        if sname in ("suite1_cd8", "suite4_cd4_multiregime"):
            rk_lim = 2.0 if track == TrackType.CD8 else 5.0
            hn = sample_presentation_matched_hard_negatives(df, neg_per_pos=5, max_rank_el=rk_lim, seed=42)
            if len(hn) >= 20 and hn["label"].nunique() == 2:
                hn_name = f"{sname}_hardneg"
                hn_sum = [evaluate_predictor_summary(hn, c) for c in cols_show]
                hn_pair = compare_reference_vs_competitors(hn, "tcell_stage1_v3", [c for c in cols_show if c != "tcell_stage1_v3"], n_boot=2000, seed=42)
                dev_res[hn_name] = {"n_total": len(hn), "summaries": hn_sum, "paired_vs_v3": hn_pair.to_dict(orient="records")}
                hm = {r["predictor"]: r for r in hn_sum}
                print(
                    f"  [DEV {hn_name:22s}] v2_S1={hm['tcell_stage1_v2'].get('intra_hla_auroc')}/{hm['tcell_stage1_v2'].get('pooled_auroc')} "
                    f"-> v3_S1={hm['tcell_stage1_v3'].get('intra_hla_auroc')}/{hm['tcell_stage1_v3'].get('pooled_auroc')} | "
                    f"v3_S2={hm['tcell_stage2_v3'].get('intra_hla_auroc')}/{hm['tcell_stage2_v3'].get('pooled_auroc')} | "
                    f"v3_Ortho={hm['tcell_v3_ortho'].get('intra_hla_auroc')}/{hm['tcell_v3_ortho'].get('pooled_auroc')}",
                    flush=True,
                )

    # Suite 5 Safety v3 verification (1:1 row-indexed, ZERO duplicate-key bug!)
    print("\n  [DEV Suite 5 Clinical Safety v3 Verification]", flush=True)
    safety_out: dict[str, Any] = {}
    for trk_key, track, fname in [
        ("cd8", TrackType.CD8, "suite5_safety_cd8.tsv.gz"),
        ("cd4", TrackType.CD4, "suite5_safety_cd4.tsv.gz"),
    ]:
        d5 = pd.read_csv(BENCH_DIR / fname, sep="\t")
        f5, _ = _score_tcell_v3_rowwise(d5, track, self_index)
        d5["tcell_stage1_v3"] = pd.to_numeric(f5["tcell_stage1_v3"], errors="coerce")
        d5["hard_veto_multiplier"] = pd.to_numeric(f5["hard_veto_multiplier"], errors="coerce").fillna(1.0)
        d5["p_treg_risk"] = pd.to_numeric(f5["p_treg_risk"], errors="coerce").fillna(0.0)
        d5["self_tcr_max_sim"] = pd.to_numeric(f5["self_tcr_max_sim"], errors="coerce").fillna(0.0)
        d5["safety_flags"] = f5["safety_flags"].fillna("")
        has_rf = d5["safety_flags"].map(lambda s: bool({t.strip() for t in str(s).split("|")} & RISK_FLAG_TOKENS))
        if track == TrackType.CD8:
            flagged = (d5["hard_veto_multiplier"] < 0.99) | has_rf | (d5["self_tcr_max_sim"] >= 0.85)
        else:
            flagged = (d5["p_treg_risk"] >= 0.45) | has_rf | (d5["self_tcr_max_sim"] >= 0.85)
        d5["v3_flagged_risk"] = flagged.astype(int)
        r_m = d5[d5["safety_risk_truth"] == 1]["v3_flagged_risk"]
        s_m = d5[d5["safety_risk_truth"] == 0]["v3_flagged_risk"]
        safety_out[trk_key] = {
            "n_risk": int(len(r_m)),
            "n_safe": int(len(s_m)),
            "v3_veto_recall": round(float(r_m.mean()), 4),
            "v3_false_safe_rate": round(1.0 - float(r_m.mean()), 4),
            "v3_false_alarm_on_safe": round(float(s_m.mean()), 4),
            "cases": d5[["case_id", "safety_risk_truth", "v3_flagged_risk", "hard_veto_multiplier", "tcell_stage1_v3", "p_treg_risk", "self_tcr_max_sim"]].to_dict(orient="records"),
        }
        print(
            f"    Suite 5 {trk_key.upper()}: Veto Recall = {r_m.mean():.1%} ({int(r_m.sum())}/{len(r_m)}) | "
            f"False-Safe = {1.0 - r_m.mean():.1%} | Safe-Control False-Alarm = {s_m.mean():.1%} ({int(s_m.sum())}/{len(s_m)})",
            flush=True,
        )
    dev_res["suite5_safety_v3"] = safety_out
    return dev_res


def _run_virgin_lockbox_single_shot(
    self_index: SelfToleranceIndex,
    s2_cd8_v3: dict[str, Any],
    s2_cd4_v3: dict[str, Any],
) -> dict[str, Any]:
    """Step 6: SINGLE-SHOT BLIND EVALUATION ON SEALED VIRGIN SUITE 6 LOCKBOX (1,910 FAR_BAND PAIRS)."""
    print("\n================ STEP 6: SINGLE-SHOT BLIND EVALUATION ON VIRGIN SUITE 6 LOCKBOX ================", flush=True)
    lb_res: dict[str, Any] = {}

    specs = [
        ("lockbox_6a_cd8_virgin_2025", TrackType.CD8),
        ("lockbox_6b_cd8_double_cold", TrackType.CD8),
        ("lockbox_6c_cd4_virgin", TrackType.CD4),
    ]
    for name, track in specs:
        df = pd.read_csv(LOCKBOX_DIR / f"{name}.tsv.gz", sep="\t")
        v2_snap = pd.read_parquet(FROZEN_V2_DIR / f"{name}_v2_frozen.parquet")
        for c in v2_snap.columns:
            df[c] = v2_snap[c].to_numpy()
        print(f"\n>>> Opening Virgin Lockbox: {name} (n={len(df):,}, pos={int((df['label']==1).sum())}, neg={int((df['label']==0).sum())}) <<<", flush=True)

        # 1. Score v3 internal (Stage 1 v3 + Decoupled Stage 2 v3)
        feat_v3, el_v3 = _score_tcell_v3_rowwise(df, track, self_index)
        df["tcell_stage1_v3"] = pd.to_numeric(feat_v3["tcell_stage1_v3"], errors="coerce")
        df["tcell_stage2_v3"] = _predict_stage2_v3(feat_v3, s2_cd8_v3 if track == TrackType.CD8 else s2_cd4_v3)
        df["rank_el"] = pd.to_numeric(feat_v3.get("rank_el"), errors="coerce")
        df["rank_ba"] = pd.to_numeric(feat_v3.get("rank_ba"), errors="coerce")
        veto = pd.to_numeric(feat_v3.get("hard_veto_multiplier", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)

        timings: dict[str, dict[str, Any]] = {"tcell_stage1_v3": {"elapsed_s": el_v3, "peak_ram_mb": None}}

        if track == TrackType.CD8:
            df["netmhcpan42_el"] = _rank_score(df["rank_el"].to_numpy())
            df["netmhcpan42_ba"] = _rank_score(df["rank_ba"].to_numpy())
            df["netmhcstabpan10"] = np.log1p(np.maximum(0.0, pd.to_numeric(feat_v3.get("t_half_h"), errors="coerce").fillna(0.0).to_numpy()))
            ext_runners = [
                ("mixmhcpred3", lambda d: run_mixmhcpred3(d, max_workers=4)),
                ("prime21", lambda d: run_prime21(d, max_workers=4)),
                ("bigmhc_el", lambda d: run_bigmhc(d, mode="el", jobs=4)),
                ("bigmhc_im", lambda d: run_bigmhc(d, mode="im", jobs=4)),
                ("mhcflurry23", run_mhcflurry23),
                ("iedb_calis", lambda d: run_iedb_calis(d, max_workers=4)),
                ("deepimmuno", run_deepimmuno),
            ]
        else:
            df["netmhciipan43_el"] = _rank_score(df["rank_el"].to_numpy())
            df["netmhciipan43_ba"] = _rank_score(df["rank_ba"].to_numpy())
            ext_runners = [
                ("mixmhc2pred21", lambda d: run_mixmhc2pred21(d, max_workers=4)),
                ("iedb_cd4_7allele", lambda d: run_iedb_cd4_7allele(d, max_workers=4)),
                ("tlimmuno2", run_tlimmuno2),
            ]

        for lbl, fn in ext_runners:
            res = fn(df)
            for col, vals in res.scores.items():
                df[col] = vals
                timings[col] = {"elapsed_s": res.elapsed_s, "peak_ram_mb": res.peak_ram_mb}
            print(f"  [{lbl:16s}] valid={res.n_valid:,}/{len(df):,} ({res.n_valid/len(df):.1%}) time={res.elapsed_s:.1f}s", flush=True)

        # Opt-in orthogonal consensus (fixed a-priori 0.65 / 0.35 weights!)
        if track == TrackType.CD8:
            ext_d = {k: df[k].to_numpy(dtype=float) for k in ("prime21", "mixmhcpred3") if k in df.columns}
            score_cols = [
                "tcell_stage1_v3", "tcell_stage2_v3", "tcell_v3_ortho",
                "v2_tcell_stage1", "v2_tcell_stage2", "v2_tcell_hla_plus_stab",
                "netmhcpan42_el", "netmhcpan42_ba", "netmhcstabpan10",
                "mixmhcpred3", "prime21", "bigmhc_el", "bigmhc_im",
                "mhcflurry_pres", "mhcflurry_ba", "mhcflurry_ap", "iedb_calis", "deepimmuno",
            ]
        else:
            ext_d = {k: df[k].to_numpy(dtype=float) for k in ("mixmhc2pred21", "tlimmuno2") if k in df.columns}
            score_cols = [
                "tcell_stage1_v3", "tcell_stage2_v3", "tcell_v3_ortho",
                "v2_tcell_stage1", "v2_tcell_stage2", "v2_tcell_hla_plus_stab",
                "netmhciipan43_el", "netmhciipan43_ba",
                "mixmhc2pred21", "iedb_cd4_7allele", "tlimmuno2",
            ]
        df["tcell_v3_ortho"] = combine_orthogonal_scores(
            df["tcell_stage1_v3"].to_numpy(dtype=float), ext_d, hard_veto_multipliers=veto, tcell_weight=0.65
        )
        df.to_parquet(OUT_V3_DIR / f"{name}_full_scores.parquet", index=False)

        present_cols = [c for c in score_cols if c in df.columns and df[c].notna().sum() >= 6]
        summaries = [
            evaluate_predictor_summary(df, c, runtime_s=timings.get(c, {}).get("elapsed_s"), peak_ram_mb=timings.get(c, {}).get("peak_ram_mb"))
            for c in present_cols
        ]
        paired_s1 = compare_reference_vs_competitors(df, "tcell_stage1_v3", [c for c in present_cols if c != "tcell_stage1_v3"], n_boot=2000, seed=42)
        paired_ortho = compare_reference_vs_competitors(df, "tcell_v3_ortho", [c for c in present_cols if c != "tcell_v3_ortho"], n_boot=2000, seed=42)

        lb_res[name] = {
            "n_total": int(len(df)),
            "n_pos": int((df["label"] == 1).sum()),
            "n_neg": int((df["label"] == 0).sum()),
            "n_alleles": int(df["canonical_allele"].nunique()),
            "summaries": summaries,
            "paired_vs_v3_stage1": paired_s1.to_dict(orient="records"),
            "paired_vs_v3_ortho": paired_ortho.to_dict(orient="records"),
        }

        print(f"  --- Lockbox {name} Top Summary (sorted by Intra-HLA AUROC) ---", flush=True)
        for r in sorted(summaries, key=lambda x: (x.get("intra_hla_auroc") or x.get("pooled_auroc") or 0.0), reverse=True):
            print(
                f"    {r['predictor']:24s} cov={r['coverage']:.1%} | Intra-HLA={str(r.get('intra_hla_auroc')):>6s} "
                f"| Pooled={str(r.get('pooled_auroc')):>6s} | dAUPRC={str(r.get('pooled_delta_auprc')):>7s} | P@20={str(r.get('p_at_20')):>5s}",
                flush=True,
            )

        # Also evaluate Lockbox Hard Negatives automatically!
        rk_lim = 2.0 if track == TrackType.CD8 else 5.0
        hn = sample_presentation_matched_hard_negatives(df, neg_per_pos=5, max_rank_el=rk_lim, seed=42)
        if len(hn) >= 25 and hn["label"].nunique() == 2:
            hn_key = f"{name}_hardneg"
            hn_sum = [evaluate_predictor_summary(hn, c) for c in present_cols]
            hn_pair = compare_reference_vs_competitors(hn, "tcell_stage1_v3", [c for c in present_cols if c != "tcell_stage1_v3"], n_boot=2000, seed=42)
            lb_res[hn_key] = {"n_total": len(hn), "n_pos": int((hn["label"] == 1).sum()), "n_neg": int((hn["label"] == 0).sum()), "summaries": hn_sum, "paired_vs_v3_stage1": hn_pair.to_dict(orient="records")}
            print(f"  --- Lockbox {hn_key} (n={len(hn)}, pos={int(hn['label'].sum())}) ---", flush=True)
            for r in sorted(hn_sum, key=lambda x: (x.get("intra_hla_auroc") or x.get("pooled_auroc") or 0.0), reverse=True)[:8]:
                print(
                    f"    {r['predictor']:24s} cov={r['coverage']:.1%} | Intra-HLA={str(r.get('intra_hla_auroc')):>6s} "
                    f"| Pooled={str(r.get('pooled_auroc')):>6s} | P@20={str(r.get('p_at_20')):>5s}",
                    flush=True,
                )

    return lb_res


def main() -> None:
    OUT_V3_DIR.mkdir(parents=True, exist_ok=True)
    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome())
    s2_cd8_v3, s2_cd4_v3 = _train_decoupled_stage2_v3()
    dev_res = _run_dev_non_regression(self_index, s2_cd8_v3, s2_cd4_v3)
    lb_res = _run_virgin_lockbox_single_shot(self_index, s2_cd8_v3, s2_cd4_v3)

    payload = {
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "dev_non_regression_suites_1_to_5": dev_res,
        "virgin_lockbox_suite_6": lb_res,
    }
    jp = OUT_V3_DIR / "v3_lockbox_results.json"
    jp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\n=== V3 NON-REGRESSION + SINGLE-SHOT VIRGIN LOCKBOX COMPLETE -> {jp} ===", flush=True)


if __name__ == "__main__":
    main()
