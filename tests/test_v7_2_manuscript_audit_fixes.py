"""Regression & Audit-Fix Tests for `v7.2-manuscript` (Verifies C1-C6, M0-M6 & Leak Purge)."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import joblib
import pytest

from tcell_approach.adapters.deep_embeddings import _win_to_wsl_path
from tcell_approach.cli import build_parser, run_pipeline_cli
from tcell_approach.models.memory_fate import MemoryFateModel
from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import (
    AlleleEvidenceTier,
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6
from tcell_approach.tracks.cd8 import CD8TrackPipeline
from tcell_approach.tracks.cd8.bulge_features import compute_cd8_bulge_features
from tcell_approach.tracks.cd8.processing import clean_flank_sequence
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_V72 = REPO_ROOT / "data" / "benchmark_h2h" / "models_v7_2"


def test_c4_m0_m1_m2_biophysical_and_allele_audit_fixes() -> None:
    """Verify C4 consistent bulge_length, M0 Tier-A alleles, M1 flank sentinels, and M2 3D gating."""
    # C4: 10-mer bulge_length must be 2.0 identically whether bulge_il=0 (cache) or bulge_il=1 (live NetMHCpan)
    b_cache = compute_cd8_bulge_features("KLVVVGADGV", "HLA-A*02:01", bulge_il=0, consistent_bulge_length=True)
    b_live = compute_cd8_bulge_features("KLVVVGADGV", "HLA-A*02:01", bulge_il=1, bulge_ip=5, consistent_bulge_length=True)
    assert b_cache["bulge_length"] == 2.0
    assert b_live["bulge_length"] == 2.0

    # M0: Major Tier-A alleles must NOT be falsely classified as TIER_D OOD
    for al in ("HLA-B*27:05", "HLA-B*51:01", "HLA-DRB1*04:04", "HLA-DRB1*09:01", "HLA-DRB1*13:02"):
        mp = canonicalize_allele(al)
        assert mp.evidence_tier == AlleleEvidenceTier.TIER_A_DIRECT_HIGH, f"{al} misclassified as {mp.evidence_tier}"

    # M1: Sentinel strings & whitespace must normalize to empty flanks (zero bare-sequence processing leakage)
    for bad in ("", "   ", "unknown", "UNKNOWN", "NA", "N/A", "none", "null", "-", "ABC123"):
        assert clean_flank_sequence(bad) == ""
    assert clean_flank_sequence("  acdef ") == "ACDEF"

    # M2: MemoryFateModel must NOT fabricate 3D burial when `has_antigen_3d == 0.0` (default core_cb_contacts=7.5)
    mem = MemoryFateModel()
    c4 = PeptideCandidate(peptide="PKYVKQNTLKLAT", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL)
    pred_seq_only = IntegrativePrediction(
        peptide="PKYVKQNTLKLAT", canonical_allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL,
        status="OK", p_presentation=0.80, p_pop_response=0.60, p_teff=0.60, p_pop_low=0.4, p_pop_high=0.8,
        aleatoric_variance=0.24, epistemic_uncertainty=0.10,
        features={"has_antigen_3d": 0.0, "core_cb_contacts": 7.5},
    )
    pred_no_cb = pred_seq_only.model_copy(update={"features": {"has_antigen_3d": 0.0}})
    mf1 = mem.predict_memory_fate(c4, pred_seq_only)
    mf2 = mem.predict_memory_fate(c4, pred_no_cb)
    assert mf1.p_memory_durable == mf2.p_memory_durable
    assert mf1.memory_axis_contributions["r_escape_3d"] == pytest.approx(0.58, abs=1e-4)


def test_c6_pbmc_autoimmune_vital_organ_tra_flag_not_suppressed() -> None:
    """Verify C6: Insulin B:9-23 emits FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA in PBMC mode even when dummy allele binds weakly."""
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ctx = HostContext(cd4_mode="promiscuous_panel")
    pipe = CD4TrackPipeline(self_index=self_index, host_context=ctx, compute_promiscuity=True, engine_version="v7.2")
    cand = PeptideCandidate(
        peptide="SHLVEALYLVCGERG",
        allele="HLA-DRB1*01:01",
        track=TrackType.CD4,
        regime=RegimeType.VIRAL,
        source_protein_id="INS_HUMAN",
    )
    # Weak dummy-allele presentation (rank_el=40%) paired with strong Pan-24 population presentation (0.85)
    weak_dummy_hla = {
        ("SHLVEALYLVCGERG", "HLA-DRB1*01:01"): HLAPrediction(
            peptide="SHLVEALYLVCGERG",
            canonical_allele="HLA-DRB1*01:01",
            raw_allele="HLA-DRB1*01:01",
            track=TrackType.CD4,
            backbone_name="mock",
            backbone_version="1.0",
            status="OK",
            rank_el=40.0,
            rank_ba=40.0,
            score_el=0.05,
            ic50_nm=8000.0,
            binding_core_9mer="LVEALYLVC",
            core_start_idx=2,
        )
    }
    strong_pan24 = {
        "SHLVEALYLVCGERG": {
            "prom_24locus_el_score": 0.85,
            "prom_24locus_ba_score": 0.85,
            "prom_24locus_joint_score": 0.85,
            "prom_dr_score": 0.80,
            "prom_dp_score": 0.40,
            "prom_dq_score": 0.65,
            "prom_dp_dq_max_score": 0.65,
            "prom_n_loci_bound": 3.0,
            "prom_24locus_entropy": 0.72,
            "prom_24locus_min_rank_el": 0.8,
            "prom_24locus_min_rank_ba": 0.8,
            "prom_24locus_consensus_core": "LVEALYLVC",
            "prom_24locus_core_post_probs": {"LVEALYLVC": 0.90},
            "prom_24locus_used_netmhciipan": True,
        }
    }
    preds = pipe.score_candidates(
        [cand],
        precomputed_hla=weak_dummy_hla,
        precomputed_promiscuity_v6=strong_pan24,
        host_context=ctx,
    )
    assert len(preds) == 1
    assert preds[0].p_autoimmune_safety_risk is not None and preds[0].p_autoimmune_safety_risk >= 0.55
    assert DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value in preds[0].diagnostic_flags


def test_c2_c3_portability_and_fallback_warnings() -> None:
    """Verify C2 POSIX path handling and C3 Pan-24 explicit warning on missing NetMHCIIpan binary."""
    p_posix = _win_to_wsl_path(REPO_ROOT / "README.md")
    assert isinstance(p_posix, str) and p_posix.endswith("README.md")

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = compute_batch_pan_locus_promiscuity_v6(
            ["PKYVKQNTLKLAT"],
            use_netmhciipan_wsl=True,
            netmhciipan_binary="/nonexistent/path/to/netMHCIIpan",
        )
    assert "PKYVKQNTLKLAT" in res
    assert res["PKYVKQNTLKLAT"]["prom_24locus_used_netmhciipan"] is False
    assert any("PWM fallback" in str(w.message) for w in wrec)


def test_c1_c5_m6_v7_2_conformal_prior_shift_nonbinder_gate_and_manifest(tmp_path: Path) -> None:
    """Verify C1 conformal CI contains point estimate under cancer prior, C5 non-binder gate, and M6 manifest."""
    cd8_bundle_p = MODELS_V72 / "cd8_pruned_v7_2_manuscript_le2023.joblib"
    if not cd8_bundle_p.exists():
        pytest.skip("v7.2-manuscript frozen CD8 bundle not yet trained")

    b8 = joblib.load(cd8_bundle_p)
    assert b8["engine_version"] == "v7.2"
    assert b8["combiner_mode"] == "v7_2_manuscript"
    assert "tap_transport" not in b8["residual_cols"]
    assert len(b8["anchor_cols"]) == 3 and len(b8["residual_cols"]) == 8
    assert b8["purge_audit"]["tesla"]["n_exact_removed"] >= 10

    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    pipe = CD8TrackPipeline(self_index=self_index, engine_version="v7.2")
    cands = [
        PeptideCandidate(peptide="KLVVVGADGV", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.CANCER),
        PeptideCandidate(peptide="AAAAAAAAA", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL),
    ]
    mock_hla = {
        ("KLVVVGADGV", "HLA-A*02:01"): HLAPrediction(
            peptide="KLVVVGADGV", canonical_allele="HLA-A*02:01", raw_allele="HLA-A*02:01",
            track=TrackType.CD8, backbone_name="mock", backbone_version="1.0", status="OK",
            rank_el=0.4, rank_ba=0.5, score_el=0.85, ic50_nm=25.0, stability_t_half_h=6.5, bulge_il=1, bulge_ip=5,
        ),
        ("AAAAAAAAA", "HLA-A*02:01"): HLAPrediction(
            peptide="AAAAAAAAA", canonical_allele="HLA-A*02:01", raw_allele="HLA-A*02:01",
            track=TrackType.CD8, backbone_name="mock", backbone_version="1.0", status="OK",
            rank_el=50.0, rank_ba=60.0, score_el=0.001, ic50_nm=35000.0, stability_t_half_h=0.2,
        ),
    }
    preds = pipe.score_candidates(cands, precomputed_hla=mock_hla)
    # Pre-populate BigMHC features so test stays fast & offline
    for p, z in zip(preds, (1.8, -2.5)):
        p.features.update({"bigmhc_el_logit": z, "bigmhc_el_logit_allele_z": z, "bigmhc_att_max": 0.4, "bigmhc_att_entropy": 0.85, "bigmhc_att_l2": 1.4})

    # C1: Cancer prior-shift must shift conformal [p_low, p_high] so point estimate sits INSIDE its own CI!
    p_cancer = [preds[0].model_copy(deep=True)]
    apply_stage2_bundle_inplace(
        p_cancer, cd8_bundle_p, TrackType.CD8, RegimeType.CANCER,
        HostContext(calibration_prior_mode="regime_clinical"),
        preloaded_bundle=b8,
    )
    assert p_cancer[0].p_pop_low <= p_cancer[0].p_pop_response <= p_cancer[0].p_pop_high
    assert p_cancer[0].p_pop_response < 0.25  # genuinely shifted to clinical cancer prior (~0.05)

    # C5: Total non-binder (`rank_el=50%`) must stay strongly suppressed (NOT inflated to ~0.50!)
    p_nb = [preds[1].model_copy(deep=True)]
    apply_stage2_bundle_inplace(
        p_nb, cd8_bundle_p, TrackType.CD8, RegimeType.VIRAL,
        HostContext(calibration_prior_mode="assay_balanced"),
        preloaded_bundle=b8,
    )
    assert p_nb[0].p_pop_response < 0.10, f"Non-binder inflated to {p_nb[0].p_pop_response}!"

    # M6: CLI run_manifest.json records exact engine_version (`v7.2`)
    tsv = tmp_path / "in.tsv"
    tsv.write_text("peptide\tallele\tsource_protein_id\nGILGFVFTL\tHLA-A*02:01\tFLU_M1\n", encoding="utf-8")
    out_dir = tmp_path / "out_v72"
    parser = build_parser()
    args = parser.parse_args(
        ["run", "--track", "cd8", "--regime", "viral", "--engine-version", "v7.2", "--use-fallback-only", "--input", str(tsv), "--output-dir", str(out_dir)]
    )
    run_pipeline_cli(args)
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["engine_version"] == "v7.2"


def test_b1_v72_pbmc_zeros_dummy_allele_and_autoimmune_cryptic_escape() -> None:
    """Verify B1 fix: v7.2 zeros dummy-allele dm_stability/register_pfr in PBMC and keeps autoimmune cryptic escape."""
    # 1. PBMC direct mode must zero dm_stability and register_pfr identically to v7.1
    ctx_pb = HostContext(cd4_mode="promiscuous_panel")
    cands = [
        PeptideCandidate(peptide="PKYVKQNTLKLAT", allele="HLA-II-PROMISCUOUS", track=TrackType.CD4, regime=RegimeType.VIRAL),
        PeptideCandidate(peptide="SHLVEALYLVCGERG", allele="HLA-II", track=TrackType.CD4, regime=RegimeType.VIRAL),
    ]
    pipe72 = CD4TrackPipeline(compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v7.2")
    preds = pipe72.score_candidates(cands, host_context=ctx_pb)
    assert all(p.status == "OK" for p in preds)
    assert all(p.canonical_allele == "HLA-II-PROMISCUOUS" for p in preds)
    for p in preds:
        assert p.axis_contributions["dm_stability"] == 0.0
        assert p.axis_contributions["register_pfr"] == 0.0

    # 2. Autoimmune cryptic thymic escape on Insulin B:9-23 / HLA-DQ8 must match v7.1 (positive eco_central_tol!)
    ins = [PeptideCandidate(peptide="SHLVEALYLVCGERG", allele="HLA-DQA1*03:01-DQB1*03:02", track=TrackType.CD4, regime=RegimeType.AUTOIMMUNE)]
    mock_dq8 = {
        ("SHLVEALYLVCGERG", "HLA-DQA1*03:01-DQB1*03:02"): HLAPrediction(
            peptide="SHLVEALYLVCGERG",
            canonical_allele="HLA-DQA1*03:01-DQB1*03:02",
            raw_allele="HLA-DQA1*03:01-DQB1*03:02",
            track=TrackType.CD4,
            backbone_name="mock",
            backbone_version="1.0",
            status="OK",
            rank_el=25.0,
            rank_ba=1.2,
            score_el=0.05,
            score_ba=0.75,
            ic50_nm=90.0,
            binding_core_9mer="VEALYLVCG",
        )
    }
    p71 = CD4TrackPipeline(compute_promiscuity=False, engine_version="v7.1").score_candidates(ins, precomputed_hla=mock_dq8)[0]
    p72 = CD4TrackPipeline(compute_promiscuity=False, engine_version="v7.2").score_candidates(ins, precomputed_hla=mock_dq8)[0]
    assert p72.axis_contributions["ecology_central_tol"] > 0.0
    assert abs(p72.axis_contributions["ecology_central_tol"] - p71.axis_contributions["ecology_central_tol"]) < 1e-6


def test_b2_b3_v72_cd8_prior_shift_strictly_rank_preserving_and_mondrian_propagated() -> None:
    """Verify B2 (soft_gate before Bayes prior-shift -> exact ΔAUROC == 0.0000) and B3 (Mondrian flags propagated)."""
    from scipy.stats import spearmanr

    cd8_bundle_p = MODELS_V72 / "cd8_pruned_v7_2_manuscript_le2023.joblib"
    if not cd8_bundle_p.exists():
        pytest.skip("v7.2-manuscript frozen CD8 bundle not yet trained")
    b8 = joblib.load(cd8_bundle_p)

    peps = [
        ("GILGFVFTL", 0.15, 0.20, 4.5, 2.1),
        ("NLVPMVATV", 0.30, 0.40, 3.2, 1.4),
        ("KLVVVGADGV", 0.65, 0.80, 2.5, 0.8),
        ("YMLDLQPET", 1.20, 1.50, 1.8, 0.3),
        ("FLWGPRALV", 2.80, 3.10, 1.1, -0.4),
        ("CLGGLLTMV", 6.50, 7.00, 0.6, -1.2),
        ("AAAAAAAAA", 45.0, 50.0, 0.2, -2.5),
    ]
    cands = [PeptideCandidate(peptide=s, allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.CANCER) for s, *_ in peps]
    mock_hla = {
        (s, "HLA-A*02:01"): HLAPrediction(
            peptide=s, canonical_allele="HLA-A*02:01", raw_allele="HLA-A*02:01",
            track=TrackType.CD8, backbone_name="mock", backbone_version="1.0", status="OK",
            rank_el=rel, rank_ba=rba, score_el=max(0.001, 1.0 - rel / 100.0), ic50_nm=50.0 * rel, stability_t_half_h=th,
        )
        for s, rel, rba, th, _ in peps
    }
    base_preds = CD8TrackPipeline(engine_version="v7.2").score_candidates(cands, precomputed_hla=mock_hla)
    for p, (_, _, _, _, z) in zip(base_preds, peps):
        p.features.update({"bigmhc_el_logit": z, "bigmhc_el_logit_allele_z": z, "bigmhc_att_max": 0.45, "bigmhc_att_entropy": 0.80, "bigmhc_att_l2": 1.35})

    scores_by_pi: dict[float, list[float]] = {}
    for pi in (0.02, 0.05, 0.20, 0.50):
        pc = [p.model_copy(deep=True) for p in base_preds]
        apply_stage2_bundle_inplace(
            pc, cd8_bundle_p, TrackType.CD8, RegimeType.CANCER,
            HostContext(calibration_prior_mode="regime_clinical", target_prevalence=pi),
            preloaded_bundle=b8,
        )
        scores_by_pi[pi] = [p.p_pop_response for p in pc]
        for p in pc:
            assert "conformal_include_zero" in p.features
            assert "conformal_include_one" in p.features
            assert "conformal_abstain" in p.features
            assert "p_cal_before_safety_veto" in p.features

    ref = scores_by_pi[0.50]
    for pi in (0.02, 0.05, 0.20):
        rho = float(spearmanr(ref, scores_by_pi[pi]).statistic)
        assert abs(rho - 1.0) < 1e-12, f"Bayes prior-shift broke monotonicity at pi={pi}: Spearman={rho}"


def test_b4_resolve_netmhciipan_binary_reads_academic_backbones_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify B4 fix: _resolve_netmhciipan_binary reads academic_backbones.netmhciipan.binary_path."""
    from tcell_approach.tracks.cd4.promiscuity import _resolve_netmhciipan_binary

    monkeypatch.delenv("NETMHCIIPAN_BIN", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    resolved = _resolve_netmhciipan_binary(None)
    assert resolved is not None and "netMHCIIpan" in resolved
    assert not resolved.startswith("/home/")
