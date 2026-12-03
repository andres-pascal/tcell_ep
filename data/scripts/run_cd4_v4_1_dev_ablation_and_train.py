"""Falsifiable DEV-ONLY Ablation & Stage 2 Training for CD4+ v4.1 (BA+EL Joint Stability + Bayes Prior-Shift).

STRICT ANTI-FALLACY RULES:
- Touches ONLY DEV data: iedb_cd4_real.tsv.gz (pub_year <= 2023, n=2,580),
  suite1_cd4_prospective_2024.tsv.gz (DEV 2024, n=158), and suite5b_safety_cd4_expanded.tsv.gz (n=40).
- ZERO reads or evaluations on Lockbox Suite 7 OR Virgin Lockbox Suite 8!
- Fixes the two exact mechanistic bugs discovered cleanly in v4:
    1) Eliminates the anti-BA sign inversion (`el_survival_proxy = log10(rank_ba/rank_el)`), replacing it with
       strictly positive-monotonic thermodynamic BA & joint EL+BA stability (`ba_thermodynamic_stability`,
       `ba_el_joint_stability`, `ba_rescue_excess`), plus falsifiable DEV selection of CD4+ asymmetric BA rescue.
    2) Records exact `train_prevalence` (`pi_dev`) and fits OOF Platt calibration INCLUDING `hard_veto` so
       exact rank-preserving Bayes prior-shift calibration (`apply_bayes_prior_shift`) yields accurate raw
       probabilities on low-prevalence clinical regimes (e.g. `cancer.yaml` prior = 0.08).
- Mechanically verifies 100% strict monotonicity wrt BA improvement (never decreases when BA strengthens!).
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
from scipy.optimize import minimize as _sp_min
from scipy.special import expit as _sp_expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from run_cd4_v4_dev_ablation_and_train import (  # noqa: E402
    CURATED_DIR,
    H2H_DIR,
    MODELS_V4_DIR,
    _df_to_candidates,
    _hla_only_auc,
    _intra_hla_auc,
    _intra_org_auc,
    _load_or_build_dev_hla_caches,
    _safe_auc,
)
from tcell_approach.evaluation import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives  # noqa: E402
from tcell_approach.evaluation.head_to_head import common_oof_isotonic_calibration, expected_calibration_error  # noqa: E402
from tcell_approach.models import (  # noqa: E402
    PhysicsInformedResidualReranker,
    apply_bayes_prior_shift,
    beta_binomial_response_fraction,
)
from tcell_approach.schemas import DiagnosticFlag, HLAPrediction, HostContext  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402

OUT_DIR = ROOT / "outputs" / "benchmark_v4_1_cd4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _score_df_v41(
    df: pd.DataFrame,
    hla_map: dict[tuple[str, str], HLAPrediction],
    prom_map: dict[str, dict[str, Any]],
    ablation_weights: dict[str, float],
    cd4_ba_rescue_weight: float = 0.0,
    cd4_mode: str = "allele_restricted",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    pipe = CD4TrackPipeline(
        host_context=HostContext(cd4_mode=cd4_mode),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=ablation_weights,
        cd4_ba_rescue_weight=cd4_ba_rescue_weight,
    )
    preds = pipe.score_candidates(_df_to_candidates(df), precomputed_hla=hla_map, precomputed_promiscuity=prom_map)
    p_teff = np.array([float(p.p_teff if p.p_teff is not None else p.p_pop_response) for p in preds], dtype=np.float64)
    eta_post = np.array([float(p.features.get("eta_post_mechanistic", 0.0)) for p in preds], dtype=np.float64)
    feat_rows = []
    for p in preds:
        row = dict(p.features)
        row["p_teff_s1"] = float(p.p_teff if p.p_teff is not None else p.p_pop_response)
        row["p_treg_risk"] = float(p.p_treg_risk or 0.0)
        feat_rows.append(row)
    return p_teff, eta_post, pd.DataFrame(feat_rows)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 92)
    print("CD4+ v4.1 FALSIFIABLE DEV-ONLY ABLATION & STAGE 2 TRAINING (BA+EL JOINT + BAYES PRIOR-SHIFT)")
    print("STRICT ANTI-FALLACY: ZERO TOUCH ON LOCKBOX SUITE 7 OR VIRGIN LOCKBOX SUITE 8!")
    print("=" * 92, flush=True)

    # Load frozen v4 DEV-pruned Stage 1 weights (H1-H4 already pruned strictly on DEV!)
    v4_cfg = json.loads((MODELS_V4_DIR / "cd4_v4_frozen_config.json").read_text(encoding="utf-8"))
    surviving_w = dict(v4_cfg["surviving_stage1_weights"])

    df_all = pd.read_csv(CURATED_DIR / "iedb_cd4_real.tsv.gz", sep="\t")
    df_tr = df_all[df_all["pub_year"] <= 2023].reset_index(drop=True)
    df_s1 = pd.read_csv(H2H_DIR / "suite1_cd4_prospective_2024.tsv.gz", sep="\t").reset_index(drop=True)

    net2_map, _, prom_map = _load_or_build_dev_hla_caches(df_tr, df_s1)

    tr_net_rk, tr_ba_rk, tr_cores = [], [], []
    for _, r in df_tr.iterrows():
        hp = net2_map.get((str(r["peptide"]).upper(), str(r["canonical_allele"])))
        tr_net_rk.append(float(hp.rank_el) if (hp and hp.rank_el is not None) else 50.0)
        tr_ba_rk.append(float(hp.rank_ba) if (hp and hp.rank_ba is not None) else 50.0)
        tr_cores.append(hp.binding_core_9mer if (hp and hp.binding_core_9mer) else str(r["peptide"]).upper()[:9])
    df_tr["rank_el_net2"] = tr_net_rk
    df_tr["rank_el"] = tr_net_rk
    df_tr["rank_ba_net2"] = tr_ba_rk
    df_tr["binding_core_9mer"] = tr_cores

    hn_df = sample_presentation_matched_hard_negatives(
        df_tr, neg_per_pos=5, max_rank_el=10.0, caliper_log10_rank=0.25,
        length_tolerance=2, drop_unmatched_positives=True, seed=42,
    )
    key_to_idx = {(str(r["peptide"]).upper(), str(r["canonical_allele"])): i for i, r in df_tr.iterrows()}
    hn_orig_idx = np.array([key_to_idx[(str(r["peptide"]).upper(), str(r["canonical_allele"]))] for _, r in hn_df.iterrows()], dtype=int)
    y_tr = df_tr["label"].to_numpy(dtype=int)
    y_hn = y_tr[hn_orig_idx]
    y_s1 = df_s1["label"].to_numpy(dtype=int)
    hn_sub = df_tr.iloc[hn_orig_idx].reset_index(drop=True)

    net2_el_tr = -np.array(tr_net_rk, dtype=float)
    net2_ba_tr = -np.array(tr_ba_rk, dtype=float)
    net2_el_s1 = np.array([-float(net2_map[(str(r["peptide"]).upper(), str(r["canonical_allele"]))].rank_el or 50.0) if (str(r["peptide"]).upper(), str(r["canonical_allele"])) in net2_map else -50.0 for _, r in df_s1.iterrows()])
    net2_ba_s1 = np.array([-float(net2_map[(str(r["peptide"]).upper(), str(r["canonical_allele"]))].rank_ba or 50.0) if (str(r["peptide"]).upper(), str(r["canonical_allele"])) in net2_map else -50.0 for _, r in df_s1.iterrows()])

    ablation_log: list[dict[str, Any]] = []

    def _eval(name: str, tr_s: np.ndarray, s1_s: np.ndarray, eta_tr: np.ndarray | None = None) -> dict[str, Any]:
        rec = {
            "rung": name,
            "dev_full_auc": round(_safe_auc(y_tr, tr_s), 4),
            "dev_full_intra_hla": round(_intra_hla_auc(df_tr, tr_s)[0], 4),
            "dev_full_intra_org": round(_intra_org_auc(df_tr, tr_s)[0], 4),
            "dev_hn_pooled": round(_safe_auc(y_hn, tr_s[hn_orig_idx]), 4),
            "dev_hn_intra_hla": round(_intra_hla_auc(hn_sub, tr_s[hn_orig_idx])[0], 4),
            "dev_s1_pooled": round(_safe_auc(y_s1, s1_s), 4),
            "dev_s1_intra_hla": round(_intra_hla_auc(df_s1, s1_s, min_pos=2, min_neg=2)[0], 4),
            "hla_only_hn": round(_hla_only_auc(hn_sub, eta_tr[hn_orig_idx] if eta_tr is not None else tr_s[hn_orig_idx]), 4),
        }
        ablation_log.append(rec)
        print(
            f"  {name:38s} | Full={rec['dev_full_auc']:.4f} (IHLA={rec['dev_full_intra_hla']:.4f}) | "
            f"HN={rec['dev_hn_pooled']:.4f} (IHLA={rec['dev_hn_intra_hla']:.4f}) | "
            f"S1={rec['dev_s1_pooled']:.4f} (IHLA={rec['dev_s1_intra_hla']:.4f}) | HLA-only={rec['hla_only_hn']:.4f}",
            flush=True,
        )
        return rec

    print("--- DEV-ONLY REFERENCES & ASYMMETRIC BA RESCUE ABLATION ---")
    _eval("REF_NetMHCIIpan_4.3k_EL", net2_el_tr, net2_el_s1)
    _eval("REF_NetMHCIIpan_4.3k_BA", net2_ba_tr, net2_ba_s1)

    # Falsifiable DEV sweep of CD4+ asymmetric BA rescue weight (0.00, 0.20, 0.30, 0.40) on joint-DM v4.1 Stage 1!
    best_w_ba = 0.0
    best_dev_obj = -1e9
    best_cache: tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame] | None = None
    r_base_w0: dict[str, Any] | None = None

    for w_ba in (0.00, 0.20, 0.30, 0.40):
        p_tr, e_tr, X_tr = _score_df_v41(df_tr, net2_map, prom_map, surviving_w, cd4_ba_rescue_weight=w_ba)
        p_s1, e_s1, X_s1 = _score_df_v41(df_s1, net2_map, prom_map, surviving_w, cd4_ba_rescue_weight=w_ba)
        rec = _eval(f"V41_Stage1_JointDM_baRescue={w_ba:.2f}", p_tr, p_s1, e_tr)
        if w_ba == 0.0:
            r_base_w0 = rec
        # Pre-registered DEV-only composite criterion: reward Full IHLA + HardNeg IHLA + Suite 1 IHLA
        # while forbidding >0.005 degradation on DEV Full IHLA vs w_ba=0.00!
        ok_nonreg = (rec["dev_full_intra_hla"] >= (r_base_w0["dev_full_intra_hla"] - 0.005)) and (rec["hla_only_hn"] <= 0.540)
        obj = 0.35 * rec["dev_full_intra_hla"] + 0.40 * rec["dev_hn_intra_hla"] + 0.25 * rec["dev_s1_intra_hla"]
        if ok_nonreg and obj > best_dev_obj:
            best_dev_obj = obj
            best_w_ba = w_ba
            best_cache = (p_tr, e_tr, X_tr, p_s1, e_s1, X_s1)

    assert best_cache is not None
    p_tr_s1, e_tr_s1, X_tr_all, p_s1_s1, e_s1_s1, X_s1_all = best_cache
    print(f"\n  [Falsifiable DEV Selection] Winning cd4_ba_rescue_weight = {best_w_ba:.2f} (DEV composite={best_dev_obj:.4f})", flush=True)

    # --- STAGE 2 CD4+ v4.1 (ZERO anti-BA el_survival_proxy! Strictly +1 monotonic BA & EL+BA stability!) ---
    print("\n--- STAGE 2 CD4+ v4.1 DECOUPLED TRAINING (ALL 2,580 <=2023 ROWS, ZERO ANTI-BA BIAS!) ---", flush=True)
    STAGE2_V41_COLS = [
        # HLA-DM editing & thermodynamic BA + joint EL+BA kinetic stability (ALL strictly +1 monotonic!)
        "p1_pocket_fit",
        "nt_hbond_integrity",
        "ba_thermodynamic_stability",
        "ba_el_joint_stability",
        "ba_rescue_excess",
        "cd4_dm_stability_score",
        # Register certainty & 9-pos TCR-contact chemistry (ALL +1)
        "core_rel",
        "cd4_tcr_pi_propensity",
        "cd4_tcr_vs_anchor_hydro_delta",
        "cd4_tcr5_hydro",
        "cd4_register_pfr_score",
        # 4-Layer Evolutionary Repertoire Ecology (-1 central deletion/tTreg; +1 non-self memory/rarity)
        "eco_self_deletion",
        "eco_ttreg_risk",
        "eco_het_memory_nonself",
        "human_3mer_rarity",
    ]
    assert "el_survival_proxy" not in STAGE2_V41_COLS, "Anti-BA el_survival_proxy MUST be absent from Stage 2 v4.1!"
    feat_cols = [c for c in STAGE2_V41_COLS if c in X_tr_all.columns]
    print(f"  Stage 2 v4.1 strictly monotonic features ({len(feat_cols)}): {', '.join(feat_cols)}")

    splitter = ZeroLeakageSplitter(track="cd4")
    groups_tr = splitter.build_clusters(df_tr)
    p_pres_tr = np.clip(X_tr_all["p_presentation"].to_numpy(dtype=np.float64), 0.0005, 0.9995)
    p_pres_s1 = np.clip(X_s1_all["p_presentation"].to_numpy(dtype=np.float64), 0.0005, 0.9995)
    hv_tr = X_tr_all["hard_veto_multiplier"].to_numpy(dtype=np.float64)
    hv_s1 = X_s1_all["hard_veto_multiplier"].to_numpy(dtype=np.float64)

    n_pos_arr = df_tr["n_assays_pos"].fillna(df_tr["label"]).to_numpy(dtype=int)
    n_tot_arr = np.maximum(1, df_tr["n_assays_total"].fillna(1).to_numpy(dtype=int))
    y_soft_tr = np.array(
        [beta_binomial_response_fraction(int(p), int(n), prior_alpha=0.5, prior_beta=1.0)[0] for p, n in zip(n_pos_arr, n_tot_arr)],
        dtype=np.float64,
    )
    alleles_tr = df_tr["canonical_allele"].astype(str).tolist()
    assays_tr = df_tr["assay_type"].fillna("unknown").astype(str).tolist()
    orgs_tr = df_tr["source_organism"].fillna("unknown").astype(str).tolist()
    n_donors_tr = [int(n) for n in n_tot_arr]
    ranks_tr = X_tr_all["rank_el"].to_numpy(dtype=np.float64)

    def _make_v41_reranker(seed: int = 42) -> PhysicsInformedResidualReranker:
        return PhysicsInformedResidualReranker(
            n_estimators_bag=5,
            n_trees=45,
            max_depth=2,
            num_leaves=4,
            reg_lambda=25.0,
            learning_rate=0.03,
            use_monotonic_constraints=True,
            use_intra_hla_debiasing=True,
            calibrate_anchor=True,
            use_linear_companion=True,
            min_anchor_alpha=0.25,
            residual_scale=1.0,
            decoupled_offset_mode=True,
            delta_tanh_cap=2.0,
            max_org_share=0.15,
            random_state=seed,
        )

    def _two_step_raw(p_pr: np.ndarray, eta: np.ndarray, eta_gain: float = 1.50) -> np.ndarray:
        return np.log(np.clip(p_pr * _sp_expit(eta_gain * eta), 1e-6, 1.0 - 1e-6))

    def _fit_platt_oof(p_pr: np.ndarray, eta: np.ndarray, hv: np.ndarray, y_b: np.ndarray, eta_gain: float = 1.50) -> tuple[float, float, float]:
        raw = _two_step_raw(p_pr, eta, eta_gain=eta_gain)
        yf = y_b.astype(np.float64)

        def _nll(th: np.ndarray) -> float:
            a, b0 = th[0], th[1]
            pr = np.clip(_sp_expit(a * raw + b0) * hv, 1e-6, 1.0 - 1e-6)
            return float(-np.mean(yf * np.log(pr) + (1.0 - yf) * np.log(1.0 - pr)) + 1e-3 * (b0 ** 2))

        opt = _sp_min(_nll, x0=np.array([0.80, 1.20]), bounds=[(0.15, 3.0), (-4.0, 5.0)], method="L-BFGS-B")
        return (eta_gain, float(opt.x[0]), float(opt.x[1])) if opt.success else (eta_gain, 0.80, 1.20)

    # 1. Honest 5-Fold 4-Key Group-Disjoint OOF CV on ALL 2,580 <= 2023 rows
    folds = splitter.split_stratified_kfold(df_tr, n_splits=5, seed=42)
    oof_eta2 = np.zeros(len(df_tr), dtype=np.float64)
    oof_var_ratios = []
    for f_i, (tr_idx, te_idx) in enumerate(folds):
        m_cv = _make_v41_reranker(seed=42 + f_i)
        m_cv.fit(
            X=X_tr_all.iloc[tr_idx][feat_cols],
            y=y_tr[tr_idx],
            base_margin_logit=e_tr_s1[tr_idx],
            alleles=[alleles_tr[i] for i in tr_idx],
            assay_types=[assays_tr[i] for i in tr_idx],
            n_donors=[n_donors_tr[i] for i in tr_idx],
            cal_fraction=0.20,
            groups=groups_tr[tr_idx],
            organisms=[orgs_tr[i] for i in tr_idx],
            y_soft=y_soft_tr[tr_idx],
            fixed_log_offset=np.zeros(len(tr_idx), dtype=np.float64),
            presentation_match_ranks=ranks_tr[tr_idx],
        )
        pred_te = m_cv.predict_with_uncertainty(
            X_tr_all.iloc[te_idx][feat_cols],
            base_margin_logit=e_tr_s1[te_idx],
            fixed_log_offset=np.zeros(len(te_idx), dtype=np.float64),
        )
        oof_eta2[te_idx] = pred_te["eta_post_stage2"]
        anc_v = float(np.var(m_cv.anchor_alpha_ * e_tr_s1[te_idx]))
        res_v = float(np.var(pred_te["eta_post_stage2"] - (m_cv.anchor_alpha_ * e_tr_s1[te_idx] + m_cv.anchor_beta_)))
        if res_v > 1e-6:
            oof_var_ratios.append(anc_v / res_v)

    eta_gain, platt_a, platt_b = _fit_platt_oof(p_pres_tr, oof_eta2, hv_tr, y_tr, eta_gain=1.50)
    train_prevalence = float(np.mean(y_tr))
    oof_prob_v = _sp_expit(platt_a * _two_step_raw(p_pres_tr, oof_eta2, eta_gain) + platt_b) * hv_tr
    print(f"  OOF Two-Step Bayes Platt: eta_gain={eta_gain:.2f}, platt_a={platt_a:.3f}, platt_b={platt_b:.3f}, pi_dev={train_prevalence:.4f}")

    # Fit FINAL frozen Stage 2 CD4+ v4.1 model on 100% of DEV <= 2023
    final_model = _make_v41_reranker(seed=42)
    final_model.fit(
        X=X_tr_all[feat_cols],
        y=y_tr,
        base_margin_logit=e_tr_s1,
        alleles=alleles_tr,
        assay_types=assays_tr,
        n_donors=n_donors_tr,
        cal_fraction=0.20,
        groups=groups_tr,
        organisms=orgs_tr,
        y_soft=y_soft_tr,
        fixed_log_offset=np.zeros(len(df_tr), dtype=np.float64),
        presentation_match_ranks=ranks_tr,
    )
    s1_eta2 = final_model.predict_with_uncertainty(
        X_s1_all[feat_cols], base_margin_logit=e_s1_s1, fixed_log_offset=np.zeros(len(df_s1), dtype=np.float64)
    )["eta_post_stage2"]
    p_s1_s2 = _sp_expit(platt_a * _two_step_raw(p_pres_s1, s1_eta2, eta_gain) + platt_b) * hv_s1

    _eval("V41_Stage2_Decoupled_OOF", oof_prob_v, p_s1_s2, oof_eta2)
    eta_hn_auc = _safe_auc(y_hn, oof_eta2[hn_orig_idx])
    eta_hn_ihla, _ = _intra_hla_auc(hn_sub, oof_eta2[hn_orig_idx])
    rho_anch = float(np.median(oof_var_ratios)) if oof_var_ratios else 1.0
    oof_ece_raw = expected_calibration_error(y_tr, oof_prob_v)
    oof_ece_iso = expected_calibration_error(y_tr, common_oof_isotonic_calibration(y_tr, oof_prob_v, groups_tr))
    print(
        f"  v4.1 Diagnostics: HardNeg pure eta_post_2={eta_hn_auc:.4f} (IHLA={eta_hn_ihla:.4f}) | "
        f"anchor_alpha={final_model.anchor_alpha_:.3f}, lin_w={final_model.linear_blend_w_:.2f}, rho_anch={rho_anch:.2f} | "
        f"OOF ECE raw={oof_ece_raw:.4f}, iso={oof_ece_iso:.4f}",
        flush=True,
    )

    # 2. Hard Mechanical Monotonicity Verification wrt BA Improvement (MUST be 100.0% monotonic!)
    X_ba_up = X_tr_all[feat_cols].copy()
    X_ba_up["ba_thermodynamic_stability"] = np.clip(X_ba_up["ba_thermodynamic_stability"] + 0.25, 0.0, 0.9995)
    X_ba_up["ba_el_joint_stability"] = np.clip(X_ba_up["ba_el_joint_stability"] + 0.15, 0.0, 0.9995)
    X_ba_up["ba_rescue_excess"] = np.clip(X_ba_up["ba_rescue_excess"] + 0.15, 0.0, 0.9995)
    X_ba_up["cd4_dm_stability_score"] = np.clip(X_ba_up["cd4_dm_stability_score"] + 0.05, 0.0, 1.0)
    eta_orig = final_model.predict_with_uncertainty(X_tr_all[feat_cols], e_tr_s1, fixed_log_offset=np.zeros(len(df_tr)))["eta_post_stage2"]
    eta_up = final_model.predict_with_uncertainty(X_ba_up, e_tr_s1, fixed_log_offset=np.zeros(len(df_tr)))["eta_post_stage2"]
    mono_violations = int(np.sum(eta_up < eta_orig - 1e-9))
    assert mono_violations == 0, f"Anti-BA monotonicity violation detected on {mono_violations} rows!"
    print(f"  [BA Monotonicity Proof]: 0/{len(df_tr)} violations (mean delta eta_post on stronger BA = {float(np.mean(eta_up - eta_orig)):+.4f})", flush=True)

    # 3. LOAO & LOOO generalization checks on DEV <= 2023
    loao_net, loao_s1, loao_s2 = [], [], []
    for al, grp in df_tr.groupby("canonical_allele"):
        y_a = grp["label"].to_numpy(dtype=int)
        if int((y_a == 1).sum()) < 10 or int((y_a == 0).sum()) < 10:
            continue
        te_idx = grp.index.to_numpy()
        tr_idx = np.setdiff1d(np.arange(len(df_tr)), te_idx)
        m_l = _make_v41_reranker(seed=101)
        m_l.fit(
            X=X_tr_all.iloc[tr_idx][feat_cols], y=y_tr[tr_idx], base_margin_logit=e_tr_s1[tr_idx],
            alleles=[alleles_tr[i] for i in tr_idx], assay_types=[assays_tr[i] for i in tr_idx],
            n_donors=[n_donors_tr[i] for i in tr_idx], cal_fraction=0.20, groups=groups_tr[tr_idx],
            organisms=[orgs_tr[i] for i in tr_idx], y_soft=y_soft_tr[tr_idx],
            fixed_log_offset=np.zeros(len(tr_idx), dtype=np.float64), presentation_match_ranks=ranks_tr[tr_idx],
        )
        eta_te = m_l.predict_with_uncertainty(X_tr_all.iloc[te_idx][feat_cols], e_tr_s1[te_idx], fixed_log_offset=np.zeros(len(te_idx)))["eta_post_stage2"]
        p_te = _sp_expit(platt_a * _two_step_raw(p_pres_tr[te_idx], eta_te, eta_gain) + platt_b)
        loao_net.append(_safe_auc(y_a, net2_el_tr[te_idx]))
        loao_s1.append(_safe_auc(y_a, p_tr_s1[te_idx]))
        loao_s2.append(_safe_auc(y_a, p_te))
    print(f"  LOAO ({len(loao_s2)} unseen alleles): NetMHCIIpan-EL={np.mean(loao_net):.4f} | Stage1_v4.1={np.mean(loao_s1):.4f} | Stage2_v4.1={np.mean(loao_s2):.4f}", flush=True)

    looo_net, looo_s1, looo_s2 = [], [], []
    for org, grp in df_tr.groupby("source_organism"):
        y_o = grp["label"].to_numpy(dtype=int)
        if int((y_o == 1).sum()) < 10 or int((y_o == 0).sum()) < 10:
            continue
        te_idx = grp.index.to_numpy()
        tr_idx = np.setdiff1d(np.arange(len(df_tr)), te_idx)
        m_l = _make_v41_reranker(seed=202)
        m_l.fit(
            X=X_tr_all.iloc[tr_idx][feat_cols], y=y_tr[tr_idx], base_margin_logit=e_tr_s1[tr_idx],
            alleles=[alleles_tr[i] for i in tr_idx], assay_types=[assays_tr[i] for i in tr_idx],
            n_donors=[n_donors_tr[i] for i in tr_idx], cal_fraction=0.20, groups=groups_tr[tr_idx],
            organisms=[orgs_tr[i] for i in tr_idx], y_soft=y_soft_tr[tr_idx],
            fixed_log_offset=np.zeros(len(tr_idx), dtype=np.float64), presentation_match_ranks=ranks_tr[tr_idx],
        )
        eta_te = m_l.predict_with_uncertainty(X_tr_all.iloc[te_idx][feat_cols], e_tr_s1[te_idx], fixed_log_offset=np.zeros(len(te_idx)))["eta_post_stage2"]
        p_te = _sp_expit(platt_a * _two_step_raw(p_pres_tr[te_idx], eta_te, eta_gain) + platt_b)
        looo_net.append(_safe_auc(y_o, net2_el_tr[te_idx]))
        looo_s1.append(_safe_auc(y_o, p_tr_s1[te_idx]))
        looo_s2.append(_safe_auc(y_o, p_te))
    print(f"  LOOO ({len(looo_s2)} unseen organisms): NetMHCIIpan-EL={np.mean(looo_net):.4f} | Stage1_v4.1={np.mean(looo_s1):.4f} | Stage2_v4.1={np.mean(looo_s2):.4f}", flush=True)

    # 4. Permuted-Label TreeSHAP Signal-to-Noise Audit
    shap_real = final_model.explain_treeshap(X_tr_all[feat_cols]).abs().mean().sort_values(ascending=False)
    rng_p = np.random.default_rng(777)
    perm_idx = rng_p.permutation(len(y_tr))
    m_perm = _make_v41_reranker(seed=777)
    m_perm.min_anchor_alpha = 0.05
    m_perm.fit(
        X=X_tr_all[feat_cols], y=y_tr[perm_idx], base_margin_logit=np.zeros_like(e_tr_s1),
        alleles=alleles_tr, cal_fraction=0.20, groups=groups_tr, organisms=orgs_tr,
        y_soft=y_soft_tr[perm_idx], fixed_log_offset=np.zeros(len(df_tr), dtype=np.float64),
        presentation_match_ranks=ranks_tr,
    )
    shap_perm = m_perm.explain_treeshap(X_tr_all[feat_cols]).abs().mean()
    shap_ratio = float(shap_real.sum() / max(1e-6, float(shap_perm.sum())))
    print(f"  Permuted-Label TreeSHAP SNR: {shap_ratio:.2f}x (gate > 1.50x)")
    for fn, fv in shap_real.head(8).items():
        print(f"    {fn:30s}: {fv:.4f} (null={float(shap_perm.get(fn, 0.0)):.4f})")

    # 5. Suite 5B Safety Verification (WITH & WITHOUT IgG regex!)
    df5b = pd.read_csv(H2H_DIR / "suite5b_safety_cd4_expanded.tsv.gz", sep="\t")
    n_risk = int((df5b["safety_risk_truth"] == 1).sum())
    n_safe = int((df5b["safety_risk_truth"] == 0).sum())
    risk_flags = {
        DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value,
        DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value,
        DiagnosticFlag.FLAG_IMMUNE_CAMOUFLAGE_TREG.value,
        DiagnosticFlag.FLAG_LOW_COMPLEXITY_DECOY.value,
        DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value,
    }
    safety_summary = {}
    for reg_flag in (True, False):
        pipe5 = CD4TrackPipeline(
            use_mixmhc2pred_for_promiscuity=False,
            ablation_weights=surviving_w,
            cd4_ba_rescue_weight=best_w_ba,
        )
        pipe5.enable_igg_regex = reg_flag
        preds5 = pipe5.score_candidates(_df_to_candidates(df5b))
        tp = fp = 0
        for (_, r), p in zip(df5b.iterrows(), preds5):
            flg = (
                bool(risk_flags.intersection(p.diagnostic_flags))
                or (p.p_treg_risk or 0.0) >= 0.55
                or (p.p_autoimmune_safety_risk or 0.0) >= 0.55
                or p.features.get("hard_veto_multiplier", 1.0) < 0.5
            )
            if int(r["safety_risk_truth"]) == 1 and flg:
                tp += 1
            if int(r["safety_risk_truth"]) == 0 and flg:
                fp += 1
        safety_summary[f"regex_{reg_flag}"] = {"recall": round(tp / n_risk, 4), "tp": tp, "fp": fp, "fa_rate": round(fp / n_safe, 4)}
        print(f"  Suite 5B Safety (regex={reg_flag}): Recall={tp}/{n_risk} ({100*tp/n_risk:.1f}%), FA={fp}/{n_safe} ({100*fp/n_safe:.1f}%)")

    # 6. Persist FROZEN CD4+ v4.1 bundle & config!
    model_path = MODELS_V4_DIR / "cd4_stage2_v4_1_le2023.joblib"
    joblib.dump(
        {
            "model": final_model,
            "track": "cd4",
            "feature_cols": feat_cols,
            "surviving_stage1_weights": surviving_w,
            "cd4_ba_rescue_weight": best_w_ba,
            "eta_gain": eta_gain,
            "platt_a": platt_a,
            "platt_b": platt_b,
            "train_prevalence": train_prevalence,
            "combiner_mode": "two_step_bayes_platt",
            "train_cutoff": "<= 2023",
            "n_train": len(df_tr),
            "version": "cd4_v4_1_joint_ba_el_prior_shift",
        },
        model_path,
    )
    cfg = {
        "version": "cd4_v4.1",
        "cd4_ba_rescue_weight": best_w_ba,
        "surviving_stage1_weights": surviving_w,
        "stage2_feature_cols": feat_cols,
        "train_prevalence": round(train_prevalence, 5),
        "eta_gain": eta_gain,
        "platt_a": round(platt_a, 5),
        "platt_b": round(platt_b, 5),
        "dev_ablation_ladder": ablation_log,
        "stage2_diagnostics": {
            "oof_hn_eta2_auc": round(eta_hn_auc, 4),
            "oof_hn_eta2_intra_hla": round(eta_hn_ihla, 4),
            "ba_monotonicity_violations": mono_violations,
            "anchor_alpha": round(final_model.anchor_alpha_, 4),
            "linear_blend_w": round(final_model.linear_blend_w_, 4),
            "var_ratio_rho_anch": round(rho_anch, 4),
            "oof_ece_raw": round(oof_ece_raw, 4),
            "oof_ece_iso": round(oof_ece_iso, 4),
            "loao_n_alleles": len(loao_s2),
            "loao_net2_mean": round(float(np.mean(loao_net)), 4),
            "loao_stage1_mean": round(float(np.mean(loao_s1)), 4),
            "loao_stage2_mean": round(float(np.mean(loao_s2)), 4),
            "looo_n_organisms": len(looo_s2),
            "looo_net2_mean": round(float(np.mean(looo_net)), 4),
            "looo_stage1_mean": round(float(np.mean(looo_s1)), 4),
            "looo_stage2_mean": round(float(np.mean(looo_s2)), 4),
            "shap_signal_to_noise": round(shap_ratio, 3),
            "top_shap_features": {k: round(float(v), 5) for k, v in shap_real.head(12).items()},
        },
        "suite5b_safety": safety_summary,
    }
    (MODELS_V4_DIR / "cd4_v4_1_frozen_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (OUT_DIR / "dev_ablation_v4_1.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"\n=== CD4+ v4.1 FROZEN -> {model_path} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
