"""Tests for zero-leakage splits, hard negatives, nnPU watchdog, residual ML, conformal UQ, and debiasing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcell_approach.evaluation import (
    ZeroLeakageSplitter,
    assert_zero_leakage,
    classify_near_far_band,
    run_hla_only_null_baseline,
    run_permuted_label_shap_audit,
    sample_presentation_matched_hard_negatives,
    stratified_evaluation_report,
)
from tcell_approach.models import (
    PhysicsInformedResidualReranker,
    beta_binomial_response_fraction,
    compute_intra_hla_debias_weights,
    compute_noisy_negative_weights,
    evaluate_nnpu_risk_with_watchdog,
)


def test_zero_leakage_cd8_and_cd4_splits() -> None:
    # CD8 dataset with homologous pairs (edit dist <= 2) & shared source proteins
    df_cd8 = pd.DataFrame(
        {
            "peptide": [
                "GILGFVFTL", "GILGFVFTM",  # edit dist 1 -> MUST stay in same split!
                "NLVPMVATV", "NLVPMVATI",  # edit dist 1 -> MUST stay in same split!
                "GLCTLVAML", "GLCTLVAMV",  # edit dist 1
                "SLYNTVATL", "KQIINMWQE", "LLWNGPMAV", "YLQPRTFLL",
                "SPRWYFYYL", "TTDPSFLGR",
            ],
            "canonical_allele": ["HLA-A*02:01"] * 6 + ["HLA-B*07:02"] * 6,
            "source_protein_id": [
                "P1", "P1", "P2", "P2", "P3", "P3", "P4", "P5", "P6", "P7", "P8", "P9"
            ],
            "label": [1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0],
        }
    )
    splitter = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3)
    tr_idx, te_idx = splitter.split_cold_peptide(df_cd8, test_fraction=0.33, seed=42)
    train_df = df_cd8.iloc[tr_idx]
    test_df = df_cd8.iloc[te_idx]

    # Automated leakage assertion must PASS
    assert_zero_leakage(train_df, test_df, track="cd8", min_edit_dist_cd8=3)

    # Every test peptide must be classified FAR_BAND under this clean split!
    bands = classify_near_far_band(train_df["peptide"].tolist(), test_df["peptide"].tolist())
    assert all(b == "FAR_BAND" for b in bands)

    # CD4 nested-set & core leakage prevention
    df_cd4 = pd.DataFrame(
        {
            "peptide": [
                "AAKYVKQNTLKLAT", "PKYVKQNTLKLATAA",  # Nested set sharing KYVKQNTLK!
                "DDDFWYLVASTKLM", "EEEFWYLVASTKLMN",  # Nested set sharing FWYLVASTK!
                "QQQIIIRRRTTTVVV", "MMMHHHDDDEEEFFF", "CCCWWWPPPGGGNNN", "RRRLLLKKKIIIAAA",
            ],
            "binding_core_9mer": [
                "KYVKQNTLK", "KYVKQNTLK",
                "FWYLVASTK", "FWYLVASTK",
                "IIIRRRTTT", "HHHDDDEEE", "WWWPPPGGG", "LLLKKKIII",
            ],
            "canonical_allele": ["HLA-DRB1*01:01"] * 4 + ["HLA-DRB1*04:01"] * 4,
            "source_protein_id": ["HA", "HA", "NP", "NP", "S1", "S2", "S3", "S4"],
        }
    )
    sp4 = ZeroLeakageSplitter(track="cd4")
    tr4, te4 = sp4.split_cold_peptide(df_cd4, test_fraction=0.35, seed=7)
    assert_zero_leakage(df_cd4.iloc[tr4], df_cd4.iloc[te4], track="cd4")

    # Deliberate leakage MUST trigger AssertionError
    with pytest.raises(AssertionError):
        assert_zero_leakage(df_cd4.iloc[[0, 2]], df_cd4.iloc[[1, 4]], track="cd4")


def test_hard_negatives_and_nnpu_watchdog() -> None:
    df = pd.DataFrame(
        {
            "peptide": [f"PEP{i:06d}" for i in range(30)],
            "canonical_allele": ["HLA-A*02:01"] * 20 + ["HLA-B*07:02"] * 10,
            "rank_el": [0.4] * 4 + [0.8] * 10 + [15.0] * 6 + [0.5] * 2 + [0.9] * 4 + [20.0] * 4,
            "label": [1] * 4 + [0] * 16 + [1] * 2 + [0] * 8,
        }
    )
    hard = sample_presentation_matched_hard_negatives(df, neg_per_pos=2, max_rank_el=2.0)
    assert all(hard[hard["label"] == 0]["rank_el"] <= 2.0)
    assert int((hard["label"] == 1).sum()) == 6
    assert int((hard["label"] == 0).sum()) == 12

    # nnPU watchdog: deliberately overestimated pi_p (0.90) triggers clipping alert!
    rng = np.random.default_rng(1)
    p_pos = rng.uniform(0.65, 0.90, size=128)
    p_u = rng.uniform(0.05, 0.25, size=128)
    w_ok = evaluate_nnpu_risk_with_watchdog(p_pos, p_u, pi_p=0.05, batch_size=32)
    w_bad = evaluate_nnpu_risk_with_watchdog(p_pos, p_u, pi_p=0.90, batch_size=32)
    assert w_ok.alert_overestimated_pi is False
    assert w_bad.alert_overestimated_pi is True
    assert w_bad.clipping_rate > 0.30

    # Assay observability weighting & Beta-Binomial shrinkage
    w_obs = compute_noisy_negative_weights(np.array([1, 0, 0]), assay_types=["elispot", "multimer", "elispot"], n_donors=[1, 1, 10])
    assert w_obs[2] > w_obs[1]
    mean_low_n, var_low_n = beta_binomial_response_fraction(1, 2)
    mean_high_n, var_high_n = beta_binomial_response_fraction(5, 10)
    assert var_high_n < var_low_n and 0.0 < mean_low_n < 1.0 and 0.0 < mean_high_n < 1.0


def test_residual_ml_passes_hla_null_and_permuted_shap_audits() -> None:
    """Verify Stage 2 Residual Reranker defeats HLA-ratio confounding and passes permuted SHAP audit."""
    rng = np.random.default_rng(42)
    n = 360
    # Deliberately create strong HLA confounding: HLA-A*02:01 has 65% positives, HLA-C*07:02 has 15% positives!
    alleles = ["HLA-A*02:01"] * 180 + ["HLA-B*07:02"] * 90 + ["HLA-C*07:02"] * 90
    p_pres = rng.uniform(0.4, 0.98, size=n)
    stab = rng.uniform(0.2, 0.95, size=n)
    koncz = rng.uniform(0.1, 0.95, size=n)
    treg = rng.uniform(0.0, 0.8, size=n)
    noise_feat = rng.normal(size=n)

    # True biological logit depends on stability + koncz - treg (NOT just HLA!)
    bio_signal = 2.8 * (stab - 0.5) + 2.6 * (koncz - 0.5) - 1.8 * treg + 1.5 * (p_pres - 0.5)
    # Add allele sampling shift in training set
    hla_bias = np.array([0.8 if a == "HLA-A*02:01" else (-0.8 if a == "HLA-C*07:02" else 0.0) for a in alleles])
    probs_true = 1.0 / (1.0 + np.exp(-(bio_signal + 0.5 * hla_bias)))
    y = (rng.uniform(size=n) < probs_true).astype(int)

    X = pd.DataFrame(
        {
            "p_presentation": p_pres,
            "cd8_stability_score": stab,
            "koncz_score": koncz,
            "treg_risk": treg,
            "noise_feat": noise_feat,
        }
    )
    base_margin = 1.0 * (p_pres - 0.5)

    # Clean train/test split
    tr = np.arange(0, 260)
    te = np.arange(260, n)

    # Check intra-HLA debias weights balance each allele
    w_hla = compute_intra_hla_debias_weights(y[tr], [alleles[i] for i in tr])
    assert np.isclose(np.mean(w_hla), 1.0, atol=1e-3)

    reranker = PhysicsInformedResidualReranker(
        n_estimators_bag=4,
        n_trees=50,
        max_depth=4,
        use_monotonic_constraints=True,
        use_intra_hla_debiasing=True,
        random_state=42,
    )
    reranker.fit(X.iloc[tr], y[tr], base_margin[tr], [alleles[i] for i in tr], cal_fraction=0.20)
    pred = reranker.predict_with_uncertainty(X.iloc[te], base_margin[te])

    # Blocking Test 1: Must decisively beat HLA-Identity-Only Null Baseline!
    hla_audit = run_hla_only_null_baseline(
        [alleles[i] for i in tr], y[tr], [alleles[i] for i in te], y[te], pred["prob_mean"]
    )
    assert hla_audit["passed"] is True, f"Failed HLA-only null baseline: {hla_audit}"

    # Blocking Test 2: Real TreeSHAP must exceed permuted-label null TreeSHAP!
    real_shap = reranker.explain_treeshap(X.iloc[te])
    shap_audit = run_permuted_label_shap_audit(
        X.iloc[tr], y[tr], base_margin[tr], [alleles[i] for i in tr], X.iloc[te], real_shap, n_perms=2
    )
    assert shap_audit["passed"] is True, f"Failed permuted-label SHAP audit: {shap_audit}"

    # Conformal intervals & stratified report check
    assert "p_low" in pred and "abstain_conformal" in pred
    eval_df = pd.DataFrame(
        {
            "peptide": [f"GILGFVFT{chr(65 + i % 20)}" + ("A" if i % 3 == 0 else "") for i in range(len(te))],
            "canonical_allele": [alleles[i] for i in te],
            "label": y[te],
            "p_pop_response": pred["prob_mean"],
            "epistemic_uncertainty": pred["epistemic_std"],
            "band": ["FAR_BAND"] * len(te),
            "regime": ["cancer"] * len(te),
        }
    )
    rep = stratified_evaluation_report(eval_df)
    assert rep["FAR_BAND"]["n"] == len(te)
    assert rep["HLA_C_ISOLATED"]["n"] > 0
    assert rep["NON_9MER"]["n"] > 0
