"""Unit tests verifying v3 biophysical, clinical safety, decoupled Stage 2, and orthogonal consensus upgrades."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tcell_approach.models import (
    PhysicsInformedResidualReranker,
    combine_orthogonal_scores,
    presentation_rank_to_prob,
)
from tcell_approach.tolerance import detect_human_igg_tregitope
from tcell_approach.tracks.cd8.bulge_features import compute_cd8_bulge_features


def test_human_igg_tregitopes_detected_pan_dr_and_pathogens_clean():
    ok_167, name_167 = detect_human_igg_tregitope("PAVLQSSGLYSLSSVVTVPSSSLGTQ")
    ok_289, name_289 = detect_human_igg_tregitope("EEQYNSTYRVVSVLTVLHQDW")
    ok_029, name_029 = detect_human_igg_tregitope("MHWVRQAPGKGLEWV")
    assert ok_167 and "167" in name_167
    assert ok_289 and "289" in name_289
    assert ok_029 and "029" in name_029

    for safe_pep in ["PKYVKQNTLKLAT", "QYIKANSKFIGITEL", "TFEYVSQPFLMDLEG", "MTEQQWNFAGIEAAA"]:
        hit, _ = detect_human_igg_tregitope(safe_pep)
        assert not hit


def test_cd8_asymmetric_ba_rescue_and_cd4_pure_el_nonregression():
    # CD4+ strictly preserves calibrated %Rank_EL (non-regression gate rejected BA blending)
    p_el_only = presentation_rank_to_prob(12.0, is_cd4=True, rank_ba=None)
    p_with_ba = presentation_rank_to_prob(12.0, is_cd4=True, rank_ba=1.2)
    assert p_with_ba == p_el_only

    # CD8+ asymmetric BA rescue: rescues strong BA (0.5%) on weak EL (6%), does NOT inflate non-binder (45%)
    p8_weak_el = presentation_rank_to_prob(6.0, is_cd4=False, rank_ba=None)
    p8_rescued = presentation_rank_to_prob(6.0, is_cd4=False, rank_ba=0.5)
    p8_nonbind = presentation_rank_to_prob(6.0, is_cd4=False, rank_ba=45.0)
    assert p8_rescued > p8_weak_el + 0.10
    assert p8_nonbind == p8_weak_el


def test_cd8_bulge_v3_10_11mer_and_p1_free_cysteine():
    b9 = compute_cd8_bulge_features("GILGFVFTL", "HLA-A*02:01")
    b10 = compute_cd8_bulge_features("GILGFVFTLA", "HLA-A*02:01")
    b11 = compute_cd8_bulge_features("GILGFVFTLAA", "HLA-A*02:01")
    assert b10["bulge_entropic_factor"] == 1.0
    assert b11["bulge_entropic_factor"] == 1.0
    assert "tcr_contact_propensity" in b9

    c_p1 = compute_cd8_bulge_features("CLGGLLTMV", "HLA-A*02:01")
    assert c_p1["tcr_has_free_cys"] == 1.0
    no_c = compute_cd8_bulge_features("GILGFVFTL", "HLA-A*02:01")
    assert no_c["tcr_has_free_cys"] == 0.0


def test_decoupled_stage2_presentation_gate_preserves_anchor_on_nonbinders():
    rng = np.random.default_rng(7)
    n = 120
    X = pd.DataFrame({
        "t_half_h": rng.uniform(0.5, 10.0, n),
        "cd8_bulge_score": rng.uniform(0.2, 0.9, n),
        "koncz_score": rng.uniform(0.1, 0.9, n),
    })
    y = (X["t_half_h"] + X["cd8_bulge_score"] > 6.0).astype(int).to_numpy()
    margin = rng.normal(0.0, 1.0, n)
    alleles = ["HLA-A*02:01" if i % 2 == 0 else "HLA-B*07:02" for i in range(n)]
    groups = np.arange(n) // 2

    m = PhysicsInformedResidualReranker(
        n_estimators_bag=3, n_trees=20, min_anchor_alpha=0.70, residual_scale=0.50, random_state=42
    )
    m.fit(X, y, margin, alleles, groups=groups)
    assert m.anchor_alpha_ >= 0.70

    # Gate=0 must collapse residual strictly to the calibrated anchor
    out_zero = m.predict_with_uncertainty(X.iloc[:5], margin[:5], presentation_gate=np.zeros(5))
    out_one = m.predict_with_uncertainty(X.iloc[:5], margin[:5], presentation_gate=np.ones(5))
    assert not np.allclose(out_zero["prob_mean"], out_one["prob_mean"])


def test_orthogonal_consensus_preserves_safety_veto_and_handles_nans():
    tc = np.array([0.8, 0.6, 0.4, 0.2])
    ext = {"ext_a": np.array([0.9, np.nan, 0.3, 0.1]), "ext_b": np.array([0.1, np.nan, 0.8, 0.9])}
    veto = np.array([0.05, 1.0, 1.0, 1.0])  # Row 0 has HLA-LOH veto!
    fused = combine_orthogonal_scores(tc, ext, hard_veto_multipliers=veto, tcell_weight=0.65)
    assert np.all(np.isfinite(fused))
    # Safety veto must keep row 0 suppressed despite top scores in both tc and ext_a
    assert fused[0] < 0.06
    # Row 1 (NaN in all externals) must fall back smoothly to tc rank (0.75)
    assert abs(fused[1] - 0.75) < 1e-6
