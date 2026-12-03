"""Comprehensive verification suite for v6.0 Multidisciplinary Leap (Fase 0 + Fase I + Fase II).

Covers:
  - Gate G6 safety invariance on CD4+ v6.0 (Suite 5B 22/22 recall, 0/18 FA WITH & WITHOUT IgG regex)
  - Immunogenetics (DRB3/4/5 evidence tiers, expression stoichiometry, ERAP2 sensitivity)
  - Human SwissProt WT neoantigen reconstructor & full-protein context hydrator + Boltzmann competition
  - Evaluation upgrades (weighted intra-stratum AUROC, symmetric joint EL+BA HardNeg, continuous r/k)
  - CD4+ v6.0 biophysics (endosomal pH 5.2 His +0.85, 24-locus DR/DP/DQ Noisy-OR, balanced EL+BA gate, autoimmune regime)
  - CD8+ v6.0 biophysics (un-saturated pres_log_score, P2-Pro precursor TAP, NetMHCstabpan blind-spot damping,
    unclipped t_half_z, regime-invariant ranking logit, anchor-mutated neoantigen Koncz rescue)
  - Memory v6.0 (neutralized f_tonic_cd5_u == 1.0)
  - V6HybridReranker (positive anchor + additive assay offset + Beta-Binomial + LambdaRank + fold-local PCA)
  - End-to-end CLI `--engine-version v6` & `--regime autoimmune` + frozen v6.0 bundles
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcell_approach.cli import main as cli_main
from tcell_approach.evaluation.hard_negatives import sample_symmetric_joint_hard_negatives
from tcell_approach.evaluation.metrics import continuous_donor_rk_metrics, weighted_intra_stratum_auroc
from tcell_approach.models import (
    V6HybridReranker,
    compute_polyclonal_contraction_survival,
    compute_v6_beta_binomial_targets_and_weights,
    presentation_rank_to_prob_v6_cd4,
    presentation_rank_to_prob_v6_cd8,
)
from tcell_approach.preprocessing import (
    compute_antigen_boltzmann_competition,
    hydrate_candidates_from_proteome,
)
from tcell_approach.provenance import (
    canonicalize_allele,
    check_erap2_sensitivity,
    get_allele_expression_stoichiometry,
)
from tcell_approach.schemas import (
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tolerance import get_default_wt_reconstructor
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd4.dm_editing import compute_cd4_dm_editing_features
from tcell_approach.tracks.cd4.promiscuity import (
    compute_batch_pan_locus_promiscuity_v6,
    summarize_pan_locus_promiscuity_v6,
)
from tcell_approach.tracks.cd8 import CD8TrackPipeline
from tcell_approach.tracks.cd8.processing import compute_cd8_processing_features
from tcell_approach.tracks.cd8.stability import compute_cd8_stability_features


def test_v6_immunogenetics_stoichiometry_and_erap2() -> None:
    """Verify DRB3/4/5 evidence table, IMGT expression stoichiometry, and ERAP2 rs2248374 polymorphism check."""
    for al in ("HLA-DRB3*01:01", "HLA-DRB3*02:02", "HLA-DRB4*01:01", "HLA-DRB5*01:01"):
        m = canonicalize_allele(al)
        assert m.status == "OK"
        assert m.training_ligand_count > 500

    s_drb1 = get_allele_expression_stoichiometry("HLA-DRB1*01:01")["stoichiometry"]
    s_drb5 = get_allele_expression_stoichiometry("HLA-DRB5*01:01")["stoichiometry"]
    s_drb3 = get_allele_expression_stoichiometry("HLA-DRB3*01:01")["stoichiometry"]
    s_drb4 = get_allele_expression_stoichiometry("HLA-DRB4*01:01")["stoichiometry"]
    s_drb4n = get_allele_expression_stoichiometry("HLA-DRB4*01:03N")["stoichiometry"]
    assert s_drb1 > s_drb5 > s_drb3 > s_drb4 > s_drb4n == 0.0

    s_c_hi = get_allele_expression_stoichiometry("HLA-C*06:02")["stoichiometry"]
    s_c_lo = get_allele_expression_stoichiometry("HLA-C*07:02")["stoichiometry"]
    assert s_c_hi > s_c_lo

    e_basic = check_erap2_sensitivity("KLVVVGADGV", flank_n="TEY")
    e_neut = check_erap2_sensitivity("GILGFVFTL", flank_n="AAA")
    assert e_basic["erap2_p1_destruction_risk"] is True
    assert e_basic["erap2_population_polymorphic"] is True
    assert e_neut["erap2_population_polymorphic"] is False


def test_v6_wt_reconstructor_and_protein_hydrator() -> None:
    """Verify Human SwissProt WT reconstruction on KRAS G12D + full-protein hydration + Boltzmann competition."""
    recon = get_default_wt_reconstructor()
    if not recon.is_loaded:
        pytest.skip("Human SwissProt FASTA cache absent")

    hit = recon.reconstruct_wt("KLVVVGADGV", max_hamming=1)
    assert hit.found is True
    assert hit.wt_peptide == "KLVVVGAGGV"
    assert hit.edit_distance == 1
    assert hit.mutated_positions == (8,)
    assert len(hit.flank_n) >= 3 and len(hit.flank_c) >= 3

    # Hydrator restores flanks + wt_peptide without mutating original candidate
    c_raw = PeptideCandidate(peptide="KLVVVGADGV", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.CANCER)
    hydrated, meta = hydrate_candidates_from_proteome([c_raw])
    assert c_raw.wt_peptide is None  # Original untouched
    assert hydrated[0].wt_peptide == "KLVVVGAGGV"
    assert len(hydrated[0].flank_n) >= 3
    assert meta[0]["ctx_hydrated_human_proteome"] == 1.0

    # Within-antigen Boltzmann competition discounts weak binder competing against ultra-strong binder on same protein
    p_strong = IntegrativePrediction(
        peptide="GILGFVFTL", canonical_allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL,
        source_protein_id="FLU_M1", status="OK", p_presentation=0.98, p_pop_response=0.80,
        p_pop_low=0.6, p_pop_high=0.9, aleatoric_variance=0.16, epistemic_uncertainty=0.1,
    )
    p_weak = p_strong.model_copy(update={"peptide": "AAAAAAAAV", "p_presentation": 0.15})
    shares = compute_antigen_boltzmann_competition([p_strong, p_weak])
    assert shares[0] > shares[1] + 0.5


def test_v6_evaluation_metrics_and_symmetric_hard_negatives() -> None:
    """Verify weighted intra-stratum AUROC, symmetric joint (EL, BA) HardNeg matching, and continuous r/k."""
    df = pd.DataFrame(
        {
            "peptide": [f"PEPTIDE{i:02d}" for i in range(40)],
            "canonical_allele": ["HLA-A*02:01"] * 30 + ["HLA-B*07:02"] * 10,
            "label": ([1] * 15 + [0] * 15) + ([1] * 5 + [0] * 5),
            "rank_el": np.concatenate([np.linspace(0.1, 2.0, 15), np.linspace(0.12, 2.1, 15), np.linspace(0.2, 1.5, 5), np.linspace(0.22, 1.6, 5)]),
            "rank_ba": np.concatenate([np.linspace(0.2, 3.0, 15), np.linspace(0.22, 3.1, 15), np.linspace(0.3, 2.0, 5), np.linspace(0.32, 2.1, 5)]),
            "score": np.concatenate([np.linspace(0.9, 0.5, 15), np.linspace(0.4, 0.1, 15), np.linspace(0.6, 0.4, 5), np.linspace(0.5, 0.3, 5)]),
        }
    )
    ist = weighted_intra_stratum_auroc(df, score_col="score", group_cols="canonical_allele")
    assert ist["n_strata"] == 2
    assert ist["weighted_auroc"] is not None and ist["weighted_auroc"] > 0.85

    hn = sample_symmetric_joint_hard_negatives(df, caliper_log10_joint=0.35)
    assert len(hn) >= 20
    assert hn["label"].nunique() == 2

    rk = continuous_donor_rk_metrics(
        r_responded=np.array([0, 1, 3, 6, 8, 10]),
        k_tested=np.array([10, 10, 10, 10, 10, 10]),
        y_score=np.array([0.05, 0.12, 0.32, 0.62, 0.81, 0.94]),
    )
    assert rk["spearman_rho"] == 1.0
    assert rk["binomial_nll_per_donor"] is not None and rk["binomial_nll_per_donor"] < 0.50


def test_v6_cd4_biophysics_ph52_pan24_autoimmune_and_gate_g6() -> None:
    """Verify CD4+ v6 endosomal pH 5.2 His (+0.85), 24-locus DR/DP/DQ fallback, autoimmune mode, and Gate G6 22/22 & 0/18."""
    # 1. Endosomal pH 5.2 protonates Histidine (+0.85): stabilizes acidic P4 pocket (DRB1*04:02) vs basic P4 (DRB1*03:01)
    p_acid = HLAPrediction(
        peptide="AAAFAAHAAAAA", canonical_allele="HLA-DRB1*04:02", raw_allele="HLA-DRB1*04:02",
        track=TrackType.CD4, backbone_name="test", binding_core_9mer="FAAHAAAAA", rank_el=1.0, rank_ba=1.0,
    )
    p_basic = p_acid.model_copy(update={"canonical_allele": "HLA-DRB1*03:01", "raw_allele": "HLA-DRB1*03:01"})
    dm_ac_v4 = compute_cd4_dm_editing_features(p_acid, endosomal_ph52=False)
    dm_ac_v6 = compute_cd4_dm_editing_features(p_acid, endosomal_ph52=True)
    dm_ba_v4 = compute_cd4_dm_editing_features(p_basic, endosomal_ph52=False)
    dm_ba_v6 = compute_cd4_dm_editing_features(p_basic, endosomal_ph52=True)
    assert dm_ac_v6["pocket_cooperativity_4p"] > dm_ac_v4["pocket_cooperativity_4p"]
    assert dm_ba_v6["pocket_cooperativity_4p"] < dm_ba_v4["pocket_cooperativity_4p"]

    # 2. Balanced joint EL+BA presentation rescues Cys/20-mer MS-EL dropouts when BA is strong
    g_for = presentation_rank_to_prob_v6_cd4(rank_el=25.0, rank_ba=0.5, is_autoimmune=False)
    g_auto = presentation_rank_to_prob_v6_cd4(rank_el=25.0, rank_ba=0.5, is_autoimmune=True)
    assert g_for["p_joint"] > g_for["p_el"] + 0.15
    assert g_auto["p_joint"] > g_for["p_joint"]

    # 3. 24-locus Pan-Class II DR/DP/DQ fallback runs without argmin hallucination
    pan24 = compute_batch_pan_locus_promiscuity_v6(["PKYVKQNTLKLATAA"], use_netmhciipan_wsl=False)
    s24 = summarize_pan_locus_promiscuity_v6(pan24["PKYVKQNTLKLATAA"], "YVKQNTLKL", 1.5)
    assert 0.0 < s24["prom_24locus_joint_score"] < 1.0
    assert 0.0 <= s24["prom_dp_dq_max_score"] <= 1.0

    # 4. Autoimmune regime disables foreign 0.12x self-deletion veto on known self autoantigen (GAD65)
    c_vir = PeptideCandidate(peptide="NFIRMVISNPAAT", allele="HLA-DRB1*04:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="GAD2")
    c_auto = c_vir.model_copy(update={"regime": RegimeType.AUTOIMMUNE})
    hla_gad = {
        ("NFIRMVISNPAAT", "HLA-DRB1*04:01"): HLAPrediction(
            peptide="NFIRMVISNPAAT", canonical_allele="HLA-DRB1*04:01", raw_allele="HLA-DRB1*04:01",
            track=TrackType.CD4, backbone_name="test", rank_el=8.0, rank_ba=0.8, binding_core_9mer="FIRMVISNP", core_start_idx=1,
        )
    }
    pipe4_v6 = CD4TrackPipeline(compute_promiscuity=False, engine_version="v6")
    p_vir, p_auto = pipe4_v6.score_candidates([c_vir, c_auto], precomputed_hla=hla_gad)
    assert p_auto.features["hard_veto_multiplier"] > p_vir.features["hard_veto_multiplier"]
    assert p_auto.p_teff > p_vir.p_teff

    # 5. Sacred Gate G6 on CD4+ v6.0: Suite 5B 22/22 recall & 0/18 FA WITH & WITHOUT IgG regex!
    df5b = pd.read_csv(Path("data/benchmark_h2h/suite5b_safety_cd4_expanded.tsv.gz"), sep="\t")
    risk_flags = {
        DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value,
        DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value,
        DiagnosticFlag.FLAG_IMMUNE_CAMOUFLAGE_TREG.value,
        DiagnosticFlag.FLAG_LOW_COMPLEXITY_DECOY.value,
        DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value,
    }
    valid_reg = {r.value for r in RegimeType}
    cands5b = [
        PeptideCandidate(
            peptide=str(r["peptide"]),
            allele=str(r["canonical_allele"]),
            track=TrackType.CD4,
            regime=RegimeType(str(r["regime"]).lower()) if str(r["regime"]).lower() in valid_reg else RegimeType.VIRAL,
            wt_peptide=str(r["wt_peptide"]) if pd.notna(r.get("wt_peptide")) and str(r["wt_peptide"]).strip() else None,
            source_protein_id=str(r["case_id"]),
        )
        for _, r in df5b.iterrows()
    ]
    for use_rx in (True, False):
        p6 = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False, engine_version="v6")
        p6.enable_igg_regex = use_rx
        preds = p6.score_candidates(cands5b)
        tp = fp = 0
        for (_, r), pr in zip(df5b.iterrows(), preds):
            flagged = (
                bool(risk_flags.intersection(pr.diagnostic_flags))
                or (pr.p_treg_risk or 0.0) >= 0.55
                or (pr.p_autoimmune_safety_risk or 0.0) >= 0.55
                or pr.features.get("hard_veto_multiplier", 1.0) < 0.5
            )
            if int(r["safety_risk_truth"]) == 1 and flagged:
                tp += 1
            if int(r["safety_risk_truth"]) == 0 and flagged:
                fp += 1
        assert tp == 22, f"Gate G6 CD4 v6 recall failed (regex={use_rx}): {tp}/22"
        assert fp == 0, f"Gate G6 CD4 v6 false alarms (regex={use_rx}): {fp}/18"


def test_v6_cd8_biophysics_and_memory_tonic_neutralization() -> None:
    """Verify CD8+ v6 strong-binder spread, P2-Pro TAP fix, stabpan blind-spot rescue, regime invariance, and Memory f_tonic=1.0."""
    # 1. Strong-binder continuous log-rank spread (0.002% vs 0.20%)
    _, z_ultra = presentation_rank_to_prob_v6_cd8(rank_el=0.002, rank_ba=0.01)
    _, z_mod = presentation_rank_to_prob_v6_cd8(rank_el=0.20, rank_ba=0.25)
    assert z_ultra - z_mod >= 1.8

    # 2. P2-Pro precursor TAP rescue on HLA-B*07 supertype epitope
    c_b07 = PeptideCandidate(peptide="TPRVTGGGAM", allele="HLA-B*07:02", track=TrackType.CD8, regime=RegimeType.VIRAL, flank_n="ALR")
    proc_v3 = compute_cd8_processing_features(c_b07, v6_precursor_tap=False)
    proc_v6 = compute_cd8_processing_features(c_b07, v6_precursor_tap=True)
    assert float(proc_v6["tap_transport"]) > float(proc_v3["tap_transport"]) + 0.15
    assert "erap2_sensitive" in proc_v6

    # 3. NetMHCstabpan blind-spot damping on HLA-C* + unclipped t_half_allele_z
    hp_c = HLAPrediction(
        peptide="KTDTGVHATL", canonical_allele="HLA-C*07:01", raw_allele="HLA-C*07:01",
        track=TrackType.CD8, backbone_name="netmhcpan", rank_el=0.08, rank_ba=0.20,
        stability_t_half_h=0.22, rank_stab=18.0,
    )
    st_v3 = compute_cd8_stability_features(hp_c, v6_mode=False)
    st_v6 = compute_cd8_stability_features(hp_c, v6_mode=True)
    assert st_v6["cd8_stability_score"] > st_v3["cd8_stability_score"] + 0.30
    assert st_v6["is_stab_blind_spot"] == 1.0

    hp_hi = HLAPrediction(
        peptide="GILGFVFTL", canonical_allele="HLA-A*02:01", raw_allele="HLA-A*02:01",
        track=TrackType.CD8, backbone_name="netmhcpan", rank_el=0.02, rank_ba=0.05,
        stability_t_half_h=28.0, rank_stab=0.10,
    )
    st_hi = compute_cd8_stability_features(hp_hi, allele_bg_stats={"log_thalf_med": 0.40, "log_thalf_iqr": 0.35}, v6_mode=True)
    assert st_hi["t_half_allele_z"] == 4.0
    assert st_hi["t_half_allele_z_unclipped"] > 4.5

    # 4. Regime-invariant ranking logit in CD8+ v6 (cures Suite 9A Simpson's paradox!)
    hp_m1 = HLAPrediction(
        peptide="GILGFVFTL", canonical_allele="HLA-A*02:01", raw_allele="HLA-A*02:01",
        track=TrackType.CD8, backbone_name="netmhcpan", rank_el=0.05, rank_ba=0.10, stability_t_half_h=6.0, rank_stab=0.5,
    )
    c_v = PeptideCandidate(peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL)
    c_c = c_v.model_copy(update={"regime": RegimeType.CANCER})
    pipe8_v6 = CD8TrackPipeline(engine_version="v6", auto_reconstruct_wt=False)
    pv, pc = pipe8_v6.score_candidates([c_v, c_c], precomputed_hla={("GILGFVFTL", "HLA-A*02:01"): hp_m1})
    assert abs(pv.p_pop_response - pc.p_pop_response) < 0.02

    # 5. Memory v6: double-falsified f_tonic_cd5_u neutralized to 1.0
    poly = compute_polyclonal_contraction_survival(0.0, 0.05, tonic_neighbor_density=0.90, public_tcr_accessibility=0.80, p_activation=0.75)
    assert poly["f_tonic_cd5_u"] == 1.0


def test_v6_hybrid_reranker_and_cli_autoimmune(tmp_path: Path) -> None:
    """Verify V6HybridReranker (positive anchor + Beta-Binomial + LambdaRank + fold-local PCA) and CLI v6."""
    rng = np.random.default_rng(7)
    n = 180
    anc = rng.normal(0.0, 1.0, size=n)
    res1 = rng.normal(0.0, 1.0, size=n)
    res2 = rng.normal(0.0, 1.0, size=n)
    emb = rng.normal(0.0, 1.0, size=(n, 10))
    prob = 1.0 / (1.0 + np.exp(-(1.2 * anc + 0.8 * res1 + 0.5 * emb[:, 0])))
    y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)
    k = rng.integers(1, 15, size=n).astype(float)
    r = np.where(y == 1, np.maximum(1.0, np.round(k * 0.7)), 0.0)
    y_tgt, w_prec, rel = compute_v6_beta_binomial_targets_and_weights(y, r, k)
    assert float(np.max(y_tgt)) > 0.85 and float(np.min(y_tgt)) < 0.10
    assert float(np.max(w_prec)) > 1.5 and int(np.max(rel)) == 3

    df_x = pd.DataFrame(
        {
            "pres_log_score": anc,
            "res_bio": res1,
            "res_noise": res2,
            "assay_is_direct_ex_vivo": rng.integers(0, 2, size=n).astype(float),
            "assay_is_multimer": rng.integers(0, 2, size=n).astype(float),
            **{f"e_{j}": emb[:, j] for j in range(10)},
        }
    )
    mdl = V6HybridReranker(n_trees=25, n_pca_components=4, random_state=7)
    mdl.fit(
        df_x,
        y,
        alleles=["HLA-A*02:01" if i % 2 == 0 else "HLA-B*07:02" for i in range(n)],
        groups=np.arange(n) // 3,
        anchor_cols=["pres_log_score"],
        residual_cols=["res_bio", "res_noise"],
        embed_cols=[f"e_{j}" for j in range(10)],
        n_subjects_pos=r,
        n_subjects_tested=k,
    )
    pred = mdl.predict_with_uncertainty(df_x.iloc[:10])
    assert pred["prob_mean"].shape == (10,)
    assert np.all((pred["prob_mean"] > 0.0) & (pred["prob_mean"] < 1.0))
    shap = mdl.explain_treeshap(df_x.iloc[:10])
    assert shap.shape == (10, 6)  # 2 residual + 4 fold-local PCA

    # CLI end-to-end with --engine-version v6 and --regime autoimmune
    in_tsv = tmp_path / "auto.tsv"
    pd.DataFrame(
        [
            {"peptide": "NFIRMVISNPAAT", "allele": "HLA-DRB1*04:01", "source_protein_id": "GAD2"},
            {"peptide": "SHLVEALYLVCGERG", "allele": "HLA-DQA1*03:01-DQB1*03:02", "source_protein_id": "INS"},
        ]
    ).to_csv(in_tsv, sep="\t", index=False)
    out_dir = tmp_path / "out_v6_auto"
    cli_main(
        [
            "run",
            "--track",
            "cd4",
            "--regime",
            "autoimmune",
            "--engine-version",
            "v6",
            "--input",
            str(in_tsv),
            "--output-dir",
            str(out_dir),
            "--use-fallback-only",
        ]
    )
    df_out = pd.read_csv(out_dir / "predictions.tsv", sep="\t")
    assert len(df_out) == 2
    assert (df_out["status"] == "OK").all()
