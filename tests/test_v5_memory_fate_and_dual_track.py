"""Verification suite for v5.0: Orthogonal Step-3 Memory Fate, Gate G8 Counterfactuals, Gate M4 Abstention,
ANM 3N x 3N 3D mechanics, Dual Regional sPC90, Dual Portfolio, Dual Concatenation, and CLI `--track dual`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tcell_approach.cli import main as cli_main
from tcell_approach.models.memory_fate import (
    MemoryFateModel,
    compute_dc_transit_kinetic_integral,
)
from tcell_approach.portfolio import (
    optimize_dual_memory_portfolio,
    optimize_dual_track_concatenation,
)
from tcell_approach.provenance import compute_dual_regional_spc90
from tcell_approach.schemas import (
    AntigenKinetics,
    CytokineMilieu,
    DeliveryTissueRoute,
    DiagnosticFlag,
    HostContext,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.structure3d import AnisotropicNetworkModelCPU
from tcell_approach.tracks import DualTrackCoupler, DualTrackImmunogenicityEngine


def _mock_pred(
    peptide: str,
    allele: str,
    track: TrackType,
    source_protein_id: str = "Spike",
    p_pres: float = 0.85,
    p_pop: float = 0.72,
    p_treg: float | None = None,
    p_anergy: float | None = None,
    features: dict[str, float] | None = None,
    flags: list[str] | None = None,
) -> IntegrativePrediction:
    return IntegrativePrediction(
        peptide=peptide,
        canonical_allele=allele,
        track=track,
        regime=RegimeType.VIRAL,
        source_protein_id=source_protein_id,
        status="OK",
        p_presentation=p_pres,
        p_pop_response=p_pop,
        p_pop_low=max(0.0, p_pop - 0.1),
        p_pop_high=min(1.0, p_pop + 0.1),
        aleatoric_variance=round(p_pop * (1.0 - p_pop), 4),
        epistemic_uncertainty=0.12,
        p_teff=p_pop if track == TrackType.CD4 else None,
        p_treg_risk=p_treg if track == TrackType.CD4 else None,
        p_tfh_b_help=0.65 if track == TrackType.CD4 else None,
        p_anergy_risk=p_anergy if track == TrackType.CD4 else None,
        diagnostic_flags=list(flags or []),
        features=dict(features or {}),
    )


def test_gate_g8a_g8b_g8c_cd4_help_treg_sabotage_and_unknown_non_linkage():
    """Gate G8 (a, b, c): Linked CD4+ rescues CD8+ memory; Tregitope sabotages licensing; 'unknown' NEVER links."""
    coupler = DualTrackCoupler()
    ctx = HostContext(
        antigen_kinetics=AntigenKinetics.ACUTE_CLEARED,
        delivery_tissue_route=DeliveryTissueRoute.SYSTEMIC_IM,
        cytokine_milieu=CytokineMilieu.BALANCED_MEMORY,
    )

    c8_spike = PeptideCandidate(peptide="YLQPRTFLL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="Spike")
    c4_helper = PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="Spike")
    c4_treg = PeptideCandidate(peptide="EEQYNSTYRVVSVLT", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="Spike")

    # (a) Helped vs Unhelped CD8+
    p8_helped = _mock_pred("YLQPRTFLL", "HLA-A*02:01", TrackType.CD8, "Spike", features={"t_half_h": 5.0})
    p4_good = _mock_pred("PKYVKQNTLKLATAA", "HLA-DRB1*01:01", TrackType.CD4, "Spike", p_pop=0.80, p_treg=0.05, p_anergy=0.02, features={"cd4_dm_stability_score": 0.85})
    p8_step2_before = p8_helped.p_pop_response

    coupler.couple_and_score_memory([c8_spike], [p8_helped], [c4_helper], [p4_good], host_context=ctx)
    assert p8_helped.p_pop_response == p8_step2_before  # Strict read-only orthogonality!
    assert p8_helped.memory_fate is not None
    assert p8_helped.memory_fate.linked_antigen_group_id == "Spike"
    assert "PKYVKQNTLKLATAA" in p8_helped.memory_fate.linked_cd4_epitopes
    assert DiagnosticFlag.FLAG_CD8_UNHELPED_MEMORY_DEFECT.value not in p8_helped.memory_fate.memory_diagnostic_flags

    p8_unhelped = _mock_pred("YLQPRTFLL", "HLA-A*02:01", TrackType.CD8, "Spike", features={"t_half_h": 5.0})
    coupler.couple_and_score_memory([c8_spike], [p8_unhelped], [], [], host_context=ctx, strict_antigen_linkage=True)
    assert p8_unhelped.memory_fate is not None
    assert p8_unhelped.memory_fate.p_memory_durable < p8_helped.memory_fate.p_memory_durable - 0.08
    assert DiagnosticFlag.FLAG_CD8_UNHELPED_MEMORY_DEFECT.value in p8_unhelped.memory_fate.memory_diagnostic_flags

    # (b) Linked bystander Tregitope suppresses CD8+ licensing & flags FLAG_TREG_HELP_ANTAGONISM
    p8_treg_sab = _mock_pred("YLQPRTFLL", "HLA-A*02:01", TrackType.CD8, "Spike", features={"t_half_h": 5.0})
    p4_treg = _mock_pred("EEQYNSTYRVVSVLT", "HLA-DRB1*01:01", TrackType.CD4, "Spike", p_pres=0.92, p_pop=0.08, p_treg=0.92, p_anergy=0.05)
    coupler.couple_and_score_memory([c8_spike], [p8_treg_sab], [c4_helper, c4_treg], [p4_good, p4_treg], host_context=ctx)
    assert p8_treg_sab.memory_fate is not None
    assert p8_treg_sab.memory_fate.bystander_treg_suppression >= 0.45
    assert p8_treg_sab.memory_fate.cd4_help_licensing_score < p8_helped.memory_fate.cd4_help_licensing_score
    assert p8_treg_sab.memory_fate.p_memory_durable < p8_helped.memory_fate.p_memory_durable
    assert DiagnosticFlag.FLAG_TREG_HELP_ANTAGONISM.value in p8_treg_sab.memory_fate.memory_diagnostic_flags

    # (c) 'unknown' source proteins are NEVER falsely linked!
    c8_unk = PeptideCandidate(peptide="YLQPRTFLL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="unknown")
    c4_unk = PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="unknown")
    p8_unk = _mock_pred("YLQPRTFLL", "HLA-A*02:01", TrackType.CD8, "unknown")
    p4_unk = _mock_pred("PKYVKQNTLKLATAA", "HLA-DRB1*01:01", TrackType.CD4, "unknown", p_pop=0.85, p_treg=0.02)
    coupler.couple_and_score_memory([c8_unk], [p8_unk], [c4_unk], [p4_unk], host_context=ctx)
    assert p8_unk.memory_fate is not None
    assert p8_unk.memory_fate.linked_antigen_group_id is None
    assert p8_unk.memory_fate.linked_cd4_epitopes == []
    assert DiagnosticFlag.CTX_CD4_HELP_UNOBSERVED.value in p8_unk.memory_fate.memory_diagnostic_flags


def test_gate_g8d_g8e_g8f_g8g_kinetics_trm_inflation_and_gc_tfh():
    """Gate G8 (d, e, f, g): Chronic TME T_PEX/T_EX shift, c20S mucosal T_RM, latent IE inflation, BCR-occluded T_FH."""
    model = MemoryFateModel()

    # (d) Acute -> TME shifts T_CM -> T_EX/T_PEX, CD4+ help rescues T_PEX, and chronic bandpass penalizes ultra-high signal
    cand_c = PeptideCandidate(peptide="KLVVVGADGV", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="KRAS", tpm=60.0, ccf=0.95, is_oncogene=True)
    pred_c = _mock_pred("KLVVVGADGV", "HLA-A*02:01", TrackType.CD8, "KRAS", p_pres=0.90, p_pop=0.75, features={"t_half_h": 14.0})
    mf_acute = model.predict_memory_fate(
        cand_c, pred_c,
        host_context=HostContext(antigen_kinetics=AntigenKinetics.ACUTE_CLEARED, delivery_tissue_route=DeliveryTissueRoute.SYSTEMIC_IM),
        cd4_help_licensing=0.85,
    )
    mf_tme_nohelp = model.predict_memory_fate(
        cand_c, pred_c,
        host_context=HostContext(antigen_kinetics=AntigenKinetics.TUMOR_MICROENVIRONMENT, delivery_tissue_route=DeliveryTissueRoute.INTRATUMORAL),
        cd4_help_licensing=0.05,
    )
    mf_tme_helped = model.predict_memory_fate(
        cand_c, pred_c,
        host_context=HostContext(antigen_kinetics=AntigenKinetics.TUMOR_MICROENVIRONMENT, delivery_tissue_route=DeliveryTissueRoute.INTRATUMORAL),
        cd4_help_licensing=0.90,
    )
    assert mf_tme_nohelp.p_exhaustion_risk is not None and mf_acute.p_exhaustion_risk is not None
    assert mf_tme_nohelp.p_exhaustion_risk > mf_acute.p_exhaustion_risk + 0.15
    assert mf_tme_nohelp.p_tcm_tscm < mf_acute.p_tcm_tscm
    assert mf_tme_helped.p_tpex_stem_potential is not None and mf_tme_nohelp.p_tpex_stem_potential is not None
    assert mf_tme_helped.p_tpex_stem_potential > mf_tme_nohelp.p_tpex_stem_potential
    assert mf_tme_helped.p_exhaustion_risk < mf_tme_nohelp.p_exhaustion_risk
    # Chronic bandpass (Equation 1): intermediate persistence outperforms extreme supra-threshold overstimulation
    k_mid = compute_dc_transit_kinetic_integral(p_presentation=0.85, t_half_h=6.0, tpm=25.0, ccf=0.95)
    k_ext = compute_dc_transit_kinetic_integral(p_presentation=0.98, t_half_h=60.0, tpm=5000.0, ccf=1.0)
    assert k_mid["m_chronic_tpex"] > k_ext["m_chronic_tpex"]
    assert k_ext["chronic_overstim_drive"] > k_mid["chronic_overstim_drive"]

    # (e) Mucosal delivery increases p_trm_potential MORE when c20S visibility is high vs low
    cand_hi_c20s = PeptideCandidate(peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="M1", constitutive_proteasome_score=0.95)
    cand_lo_c20s = PeptideCandidate(peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="M1", constitutive_proteasome_score=0.05)
    pred_m1 = _mock_pred("GILGFVFTL", "HLA-A*02:01", TrackType.CD8, "M1", p_pres=0.90, p_pop=0.80, features={"t_half_h": 6.0})
    ctx_im = HostContext(antigen_kinetics=AntigenKinetics.ACUTE_CLEARED, delivery_tissue_route=DeliveryTissueRoute.SYSTEMIC_IM)
    ctx_muc = HostContext(antigen_kinetics=AntigenKinetics.ACUTE_CLEARED, delivery_tissue_route=DeliveryTissueRoute.MUCOSAL_RESPIRATORY)
    delta_hi = (
        model.predict_memory_fate(cand_hi_c20s, pred_m1, ctx_muc, cd4_help_licensing=0.8).p_trm_potential
        - model.predict_memory_fate(cand_hi_c20s, pred_m1, ctx_im, cd4_help_licensing=0.8).p_trm_potential
    )
    mf_lo_muc = model.predict_memory_fate(cand_lo_c20s, pred_m1, ctx_muc, cd4_help_licensing=0.8)
    delta_lo = mf_lo_muc.p_trm_potential - model.predict_memory_fate(cand_lo_c20s, pred_m1, ctx_im, cd4_help_licensing=0.8).p_trm_potential
    assert delta_hi > delta_lo + 0.04
    assert DiagnosticFlag.FLAG_TRM_CONSTITUTIVE_PROTEASOME_BLIND.value in mf_lo_muc.memory_diagnostic_flags

    # (f) Latent reactivating + IE + high c20S triggers FLAG_MEMORY_INFLATION_CANDIDATE
    cand_cmv = PeptideCandidate(
        peptide="NLVPMVATV", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL,
        source_protein_id="HCMV_IE1", kinetic_phase="IE", expression_persistence_phase="latent_reactivating",
        constitutive_proteasome_score=0.92,
    )
    pred_cmv = _mock_pred("NLVPMVATV", "HLA-A*02:01", TrackType.CD8, "HCMV_IE1", p_pres=0.92, p_pop=0.85, features={"t_half_h": 8.0})
    mf_cmv = model.predict_memory_fate(
        cand_cmv, pred_cmv,
        host_context=HostContext(antigen_kinetics=AntigenKinetics.LATENT_REACTIVATING, delivery_tissue_route=DeliveryTissueRoute.SYSTEMIC_IM),
        cd4_help_licensing=0.85,
    )
    mf_cmv_acute = model.predict_memory_fate(
        cand_cmv, pred_cmv,
        host_context=HostContext(antigen_kinetics=AntigenKinetics.ACUTE_CLEARED, delivery_tissue_route=DeliveryTissueRoute.SYSTEMIC_IM),
        cd4_help_licensing=0.85,
    )
    assert mf_cmv.p_tem_inflation > mf_cmv_acute.p_tem_inflation + 0.25
    assert DiagnosticFlag.FLAG_MEMORY_INFLATION_CANDIDATE.value in mf_cmv.memory_diagnostic_flags

    # (g) BCR-occluded CD4+ collapses p_tfh_memory & emits FLAG_TFH_BCR_OCCLUDED_MEMORY_LOSS
    cand_cd4 = PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="HA", subcellular_loc="surface")
    pred_cd4_open = _mock_pred("PKYVKQNTLKLATAA", "HLA-DRB1*01:01", TrackType.CD4, "HA", p_pop=0.82, p_treg=0.05, features={"cd4_dm_stability_score": 0.88, "cd4_tb_cooperation_score": 0.85, "core_rel": 0.90, "tb_bcr_footprint_occluded": 0.0})
    pred_cd4_occ = _mock_pred("PKYVKQNTLKLATAA", "HLA-DRB1*01:01", TrackType.CD4, "HA", p_pop=0.82, p_treg=0.05, features={"cd4_dm_stability_score": 0.88, "cd4_tb_cooperation_score": 0.85, "core_rel": 0.90, "tb_bcr_footprint_occluded": 1.0})
    mf_open = model.predict_memory_fate(cand_cd4, pred_cd4_open, host_context=ctx_im)
    mf_occ = model.predict_memory_fate(cand_cd4, pred_cd4_occ, host_context=ctx_im)
    assert mf_open.p_tfh_memory is not None and mf_occ.p_tfh_memory is not None
    assert mf_occ.p_tfh_memory < mf_open.p_tfh_memory * 0.30
    assert DiagnosticFlag.FLAG_TFH_BCR_OCCLUDED_MEMORY_LOSS.value in mf_occ.memory_diagnostic_flags


def test_gate_m4_hard_abstention_when_context_unobserved():
    """Gate M4: Default HostContext() with UNKNOWN kinetics & route MUST abstain on T_RM, T_EX, T_PEX."""
    model = MemoryFateModel()
    cand = PeptideCandidate(peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="M1")
    pred = _mock_pred("GILGFVFTL", "HLA-A*02:01", TrackType.CD8, "M1", p_pres=0.88, p_pop=0.76, features={"t_half_h": 5.0})
    mf = model.predict_memory_fate(cand, pred, host_context=HostContext())

    assert mf.p_trm_potential is None
    assert mf.p_exhaustion_risk is None
    assert mf.p_tpex_stem_potential is None
    assert 0.0 < mf.p_trm_constitutive_visibility <= 1.0
    assert {"p_trm_potential", "p_exhaustion_risk", "p_tpex_stem_potential"}.issubset(set(mf.memory_abstained_context_heads))
    assert DiagnosticFlag.CTX_MEMORY_KINETICS_UNOBSERVED.value in mf.memory_diagnostic_flags
    assert DiagnosticFlag.CTX_MEMORY_ROUTE_UNOBSERVED.value in mf.memory_diagnostic_flags
    assert mf.p_memory_durable + mf.p_slec_attrition_risk <= 1.001


def test_anm_3d_vectorial_mechanics_on_real_pandora_pdbs():
    """Verify 3N x 3N ANM runs cleanly on real cached PANDORA Class I & Class II PDBs."""
    pdb_c1 = Path("outputs/phase4_live_3d/cd8_kras_g12d_vs_wt/KLVVVGADGV_HLA_A0201/KLVVVGADGV_HLA_A0201.BL00020001.pdb")
    pdb_c2 = Path("outputs/phase4_live_3d/cd4_ha_drb1_0101/PKYVKQNTLKLAT_HLA_DRB10101/PKYVKQNTLKLAT_HLA_DRB10101.BL00020001.pdb")
    if not (pdb_c1.exists() and pdb_c2.exists()):
        pytest.skip("Cached PANDORA PDBs not found in outputs/phase4_live_3d/")

    anm = AnisotropicNetworkModelCPU()
    res1 = anm.score_pmhc_anm_mechanics(pdb_c1, mhc_class="I")
    res2 = anm.score_pmhc_anm_mechanics(pdb_c2, mhc_class="II", core_start_idx=2)
    for res in (res1, res2):
        assert res["anm_anchor_peel_compliance"] > 0.0
        assert res["anm_shear_to_normal_anisotropy"] > 0.0
        assert res["anm_tcr_upward_sasa_a2"] > 50.0
        assert 0.0 < res["anm_z_catch_support"] < 1.0


def test_dual_spc90_portfolio_and_dual_concatenation():
    """Verify co-licensed sPC90 (I AND II), dual memory portfolio co-licensing, and dual concatenation."""
    spc = compute_dual_regional_spc90(
        cd8_alleles=["HLA-A*02:01", "HLA-B*07:02"],
        cd4_alleles=["HLA-DRB1*01:01", "HLA-DRB1*15:01"],
    )
    for reg in spc["co_licensed"]:
        expected = round(spc["cd8"][reg] * spc["cd4"][reg], 4)
        assert spc["co_licensed"][reg] == expected
        assert spc["co_licensed"][reg] <= min(spc["cd8"][reg], spc["cd4"][reg]) + 1e-6

    # Dual memory portfolio prefers antigen-matched CD4+ helpers + CD8+ CTLs and vetoes Tregitopes
    coupler = DualTrackCoupler()
    ctx = HostContext(antigen_kinetics=AntigenKinetics.ACUTE_CLEARED, delivery_tissue_route=DeliveryTissueRoute.MUCOSAL_RESPIRATORY)
    c8s = [
        PeptideCandidate(peptide="YLQPRTFLL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="Spike"),
        PeptideCandidate(peptide="RLQSLQTYV", allele="HLA-B*07:02", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="Spike"),
        PeptideCandidate(peptide="KLPDDFTGCV", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="Orf3a"),
    ]
    c4s = [
        PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="Spike"),
        PeptideCandidate(peptide="TRFQTLLALHRSYLT", allele="HLA-DRB1*15:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="Spike"),
        PeptideCandidate(peptide="EEQYNSTYRVVSVLT", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="Spike"),
    ]
    p8s = [
        _mock_pred("YLQPRTFLL", "HLA-A*02:01", TrackType.CD8, "Spike", p_pop=0.80, features={"t_half_h": 6.0}),
        _mock_pred("RLQSLQTYV", "HLA-B*07:02", TrackType.CD8, "Spike", p_pop=0.72, features={"t_half_h": 5.0}),
        _mock_pred("KLPDDFTGCV", "HLA-A*02:01", TrackType.CD8, "Orf3a", p_pop=0.68, features={"t_half_h": 4.0}),
    ]
    p4s = [
        _mock_pred("PKYVKQNTLKLATAA", "HLA-DRB1*01:01", TrackType.CD4, "Spike", p_pop=0.78, p_treg=0.05),
        _mock_pred("TRFQTLLALHRSYLT", "HLA-DRB1*15:01", TrackType.CD4, "Spike", p_pop=0.74, p_treg=0.08),
        _mock_pred("EEQYNSTYRVVSVLT", "HLA-DRB1*01:01", TrackType.CD4, "Spike", p_pop=0.60, p_treg=0.85),  # Treg vetoed!
    ]
    coupler.couple_and_score_memory(c8s, p8s, c4s, p4s, host_context=ctx)
    port = optimize_dual_memory_portfolio(
        cd8_predictions=p8s, cd4_predictions=p4s, portfolio_size=4, k_target=2,
        portfolio_objective="memory_durable", min_cd4_helpers=2, min_cd8_ctls=2,
    )
    sel_peps = {p.peptide for p in port.selected_candidates}
    assert "EEQYNSTYRVVSVLT" not in sel_peps
    assert sum(1 for p in port.selected_candidates if p.track == TrackType.CD8) == 2
    assert sum(1 for p in port.selected_candidates if p.track == TrackType.CD4) == 2
    assert port.co_licensed_cd8_fraction is not None and port.co_licensed_cd8_fraction >= 0.5
    assert port.expected_durable_memory_count is not None and port.expected_durable_memory_count > 0.0
    assert port.regional_spc90_co_licensed is not None

    # Dual concatenation segregates CD8 + CD4 domains cleanly
    seq, cost, info = optimize_dual_track_concatenation(
        cd8_epitopes=["YLQPRTFLL", "RLQSLQTYV"],
        cd4_epitopes=["PKYVKQNTLKLATAA", "TRFQTLLALHRSYLT"],
        cd8_alleles=["HLA-A*02:01", "HLA-B*07:02"],
        cd4_alleles=["HLA-DRB1*01:01", "HLA-DRB1*15:01"],
    )
    for ep in ("YLQPRTFLL", "RLQSLQTYV", "PKYVKQNTLKLATAA", "TRFQTLLALHRSYLT"):
        assert ep in seq
    assert cost >= 0.0
    assert info["orientation"] in {"cd8_then_cd4", "cd4_then_cd8"}


def test_cli_dual_track_unified_tsv_and_fasta_end_to_end(tmp_path: Path):
    """End-to-end CLI `--track dual` smoke test on both unified TSV and FASTA with fallback PWM."""
    tsv = tmp_path / "dual_candidates.tsv"
    tsv.write_text(
        "peptide\tallele\ttrack\tsource_protein_id\tconstitutive_proteasome_score\n"
        "YLQPRTFLL\tHLA-A*02:01\tcd8\tSpike\t0.85\n"
        "RLQSLQTYV\tHLA-A*02:01\tcd8\tSpike\t0.78\n"
        "PKYVKQNTLKLATAA\tHLA-DRB1*01:01\tcd4\tSpike\t\n"
        "TRFQTLLALHRSYLT\tHLA-DRB1*04:01\tcd4\tSpike\t\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "out_dual_tsv"
    cli_main([
        "run", "--track", "dual", "--regime", "viral",
        "--input", str(tsv), "--output-dir", str(out1),
        "--use-fallback-only", "--optimize-string",
        "--antigen-kinetics", "acute_cleared",
        "--delivery-route", "mucosal_respiratory",
        "--portfolio-objective", "memory_durable",
        "--portfolio-size", "4", "--k-target", "2",
    ])
    df = pd.read_csv(out1 / "predictions.tsv", sep="\t")
    assert len(df) == 4
    assert {"mem_p_durable", "mem_p_pop_durable", "mem_p_trm", "mem_cd4_help_licensing", "mem_dominant_fate"}.issubset(set(df.columns))
    report = (out1 / "study_report.md").read_text(encoding="utf-8")
    assert "sPC90 Co-Licensed" in report
    assert "Orthogonal Step-3" in report

    # FASTA dual-track run
    fa = tmp_path / "antigen.fasta"
    fa.write_text(">SpikeFrag\nMFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPDKVFRSSVLHSTQDLFLPFFSNVTWFH\n", encoding="utf-8")
    out2 = tmp_path / "out_dual_fasta"
    cli_main([
        "run", "--track", "dual", "--regime", "viral",
        "--input", str(fa), "--output-dir", str(out2),
        "--use-fallback-only",
        "--alleles-cd8", "HLA-A*02:01",
        "--alleles-cd4", "HLA-DRB1*01:01",
        "--lengths-cd8", "9", "--lengths-cd4", "15",
        "--antigen-kinetics", "prime_boost_vaccine",
        "--delivery-route", "systemic_im",
    ])
    df2 = pd.read_csv(out2 / "predictions.tsv", sep="\t")
    assert (df2["track"] == "cd8").any() and (df2["track"] == "cd4").any()
    assert (out2 / "portfolio.json").exists()
    assert (out2 / "run_manifest.json").exists()
