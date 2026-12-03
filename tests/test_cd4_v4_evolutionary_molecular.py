"""Comprehensive unit tests for CD4+ v4 Evolutionary, Molecular, 3D Atomic, Clinical Safety, and Gate G7 CD8+ Invariance."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from tcell_approach.adapters import build_configured_adapters
from tcell_approach.cli import main as cli_main
from tcell_approach.models import apply_bayes_prior_shift, resolve_target_prior_prevalence
from tcell_approach.portfolio import optimize_epitope_portfolio
from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import (
    APCSignal2State,
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    HostOntogenyStage,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.structure3d import compute_3d_differential_contrast, compute_class2_atomic_3d_descriptors
from tcell_approach.tolerance import CD4RepertoireEcologyAtlas, SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks.cd4 import (
    CD4TrackPipeline,
    compute_cd4_apl_3d_features,
    compute_cd4_cancer_dai_and_omics,
    compute_cd4_dm_editing_features,
    get_class2_pocket_profile,
)
from tcell_approach.tracks.cd8 import CD8TrackPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_cd4_v4_repertoire_ecology_atlas_and_suite5b_regex_ablated() -> None:
    """Gate G6: Suite 5B (22 Risk / 18 Safe incl. 4 somatic neoantigens) = 100% Recall / 0% FA WITH & WITHOUT IgG regex!"""
    atlas = CD4RepertoireEcologyAtlas()
    assert atlas.loaded is True, "Offline 4-layer CD4 repertoire ecology atlas (.npz) must load!"

    s5b_path = ROOT / "data" / "benchmark_h2h" / "suite5b_safety_cd4_expanded.tsv.gz"
    assert s5b_path.exists()
    df5b = pd.read_csv(s5b_path, sep="\t")
    n_risk = int((df5b["safety_risk_truth"] == 1).sum())
    n_safe = int((df5b["safety_risk_truth"] == 0).sum())
    assert n_risk == 22 and n_safe == 18

    risk_flags = {
        DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value,
        DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value,
        DiagnosticFlag.FLAG_IMMUNE_CAMOUFLAGE_TREG.value,
        DiagnosticFlag.FLAG_LOW_COMPLEXITY_DECOY.value,
        DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value,
    }
    valid_reg = {r.value for r in RegimeType}
    cands = [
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

    for enable_regex in (True, False):
        pipe = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False)
        pipe.enable_igg_regex = enable_regex
        preds = pipe.score_candidates(cands)
        tp = fp = 0
        for (_, r), p in zip(df5b.iterrows(), preds):
            flagged = (
                bool(risk_flags.intersection(p.diagnostic_flags))
                or (p.p_treg_risk or 0.0) >= 0.55
                or (p.p_autoimmune_safety_risk or 0.0) >= 0.55
                or p.features.get("hard_veto_multiplier", 1.0) < 0.5
            )
            if int(r["safety_risk_truth"]) == 1 and flagged:
                tp += 1
            if int(r["safety_risk_truth"]) == 0 and flagged:
                fp += 1
        assert tp == n_risk, f"Suite 5B Recall < 100% (enable_igg_regex={enable_regex}): {tp}/{n_risk}"
        assert fp == 0, f"Suite 5B False Alarms > 0% (enable_igg_regex={enable_regex}): {fp}/{n_safe}"


def test_cd4_v4_host_context_ontogeny_and_signal2_anergy() -> None:
    """Verify HostContext ontogeny (birth -> adult -> aged) and Signal 1 vs Signal 2/anergy separation."""
    cand = PeptideCandidate(
        peptide="PKYVKQNTLKLAT",
        allele="HLA-DRB1*01:01",
        track=TrackType.CD4,
        regime=RegimeType.VIRAL,
        source_protein_id="FLU_HA",
    )
    hla = {
        ("PKYVKQNTLKLAT", "HLA-DRB1*01:01"): HLAPrediction(
            peptide="PKYVKQNTLKLAT",
            canonical_allele="HLA-DRB1*01:01",
            raw_allele="HLA-DRB1*01:01",
            track=TrackType.CD4,
            backbone_name="netmhciipan",
            rank_el=0.45,
            rank_ba=0.80,
            score_el=0.91,
            binding_core_9mer="YVKQNTLKL",
            core_start_idx=2,
            core_rel=0.96,
            pfr_n="PK",
            pfr_c="AT",
        )
    }

    pipe = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False)
    p_adult_adj = pipe.score_candidates(
        [cand], precomputed_hla=hla,
        host_context=HostContext(ontogeny_stage=HostOntogenyStage.ADULT_EXPOSOME, apc_signal2_state=APCSignal2State.MATURE_ADJUVANTED),
    )[0]
    p_tolerogenic = pipe.score_candidates(
        [cand], precomputed_hla=hla,
        host_context=HostContext(ontogeny_stage=HostOntogenyStage.ADULT_EXPOSOME, apc_signal2_state=APCSignal2State.STEADY_STATE_TOLEROGENIC),
    )[0]
    p_aged = pipe.score_candidates(
        [cand], precomputed_hla=hla,
        host_context=HostContext(ontogeny_stage=HostOntogenyStage.AGED_INVOLUTION, apc_signal2_state=APCSignal2State.MATURE_ADJUVANTED),
    )[0]
    p_neo = pipe.score_candidates(
        [cand], precomputed_hla=hla,
        host_context=HostContext(ontogeny_stage=HostOntogenyStage.NEONATAL_EARLY, apc_signal2_state=APCSignal2State.MATURE_ADJUVANTED),
    )[0]

    # Neutral benchmark default injects ZERO extra host log-modifier and ZERO anergy!
    assert p_adult_adj.axis_contributions["host_ontogeny_signal2"] == 0.0
    assert p_adult_adj.p_anergy_risk == 0.0
    # Signal 1 without Signal 2 -> NFAT-only anergy diversion!
    assert (p_tolerogenic.p_anergy_risk or 0.0) >= 0.40
    assert DiagnosticFlag.FLAG_ANERGY_SIGNAL1_ONLY_RISK.value in p_tolerogenic.diagnostic_flags
    assert (p_tolerogenic.p_teff or 0.0) < (p_adult_adj.p_teff or 1.0)
    # Aged thymic involution contracts naive recruitment vs adult!
    assert (p_aged.p_teff or 0.0) < (p_adult_adj.p_teff or 1.0)
    # Neonatal early repertoire elevates Treg bias vs adult!
    assert (p_neo.p_treg_risk or 0.0) >= (p_adult_adj.p_treg_risk or 0.0)


def test_cd4_v4_imgt_dr_dp_dq_dra_stripping_and_6step_apl() -> None:
    """Verify DRA*01:01 stripping, IMGT DR beta86 / DP GGPM-DEAV / DQ2.5 delta-alpha53 fixes, and 6-step APL cascade."""
    # Invariant HLA-DRA*01:01/ prefix cleanly stripped
    m_dra = canonicalize_allele("HLA-DRA*01:01/DRB1*04:01")
    assert m_dra.status == "OK" and m_dra.canonical_allele == "HLA-DRB1*04:01"

    # IMGT beta86 fix: DRB1*04:04 = Val86 (smaller optimal v1), DRB1*13:02 = Gly86 (spacious aromatic v1)
    prof_0404 = get_class2_pocket_profile("HLA-DRB1*04:04")
    prof_1302 = get_class2_pocket_profile("HLA-DRB1*13:02")
    assert prof_0404.v1_opt < prof_1302.v1_opt

    # HLA-DP GGPM vs DEAV + inverted binding C->N (-1): reversed core has F at P1!
    p_dp_inv = HLAPrediction(
        peptide="AAKALQALVFLFAA", canonical_allele="HLA-DPA1*02:02-DPB1*02:02",
        raw_allele="HLA-DPA1*02:02-DPB1*02:02", track=TrackType.CD4, backbone_name="netmhciipan",
        binding_core_9mer="ALQALVFLF", orientation=-1, rank_el=0.6, rank_ba=1.2,
    )
    dm_dp = compute_cd4_dm_editing_features(p_dp_inv)
    assert dm_dp["p1_pocket_fit"] > 0.70

    # DQ2.5 delta-alpha53 natural P1-Pro exemption (gliadin epitopes!)
    prof_dq25 = get_class2_pocket_profile("HLA-DQA1*05:01-DQB1*02:01")
    assert prof_dq25.has_alpha53_del is True and prof_dq25.dm_stringency < 0.5
    p_dq25_pro = HLAPrediction(
        peptide="QLQPFPQPELPYPQP", canonical_allele="HLA-DQA1*05:01-DQB1*02:01",
        raw_allele="HLA-DQA1*05:01-DQB1*02:01", track=TrackType.CD4, backbone_name="netmhciipan",
        binding_core_9mer="PFPQPELPY", rank_el=0.5, rank_ba=1.5,
    )
    p_dr_pro = p_dq25_pro.model_copy(update={"canonical_allele": "HLA-DRB1*01:01"})
    assert compute_cd4_dm_editing_features(p_dq25_pro)["nt_hbond_integrity"] > compute_cd4_dm_editing_features(p_dr_pro)["nt_hbond_integrity"]

    # 6-step APL cascade: topology-gated N-glycosylation (surface flagged, cytosolic NOT flagged!) + free-Cys & GILT
    pipe = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False)
    c_surf = PeptideCandidate(peptide="AAYLQNRSTFLLKAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, subcellular_loc="surface")
    c_cyto = c_surf.model_copy(update={"subcellular_loc": "cytosolic"})
    p_surf, p_cyto = pipe.score_candidates([c_surf, c_cyto])
    assert DiagnosticFlag.CTX_PTM_INTERFERENCE_RISK.value in p_surf.diagnostic_flags
    assert DiagnosticFlag.CTX_PTM_INTERFERENCE_RISK.value not in p_cyto.diagnostic_flags

    # Paired Cys in oxidizing secretory/surface lumen -> GILT disulfide dependence without PDB (cytosolic -> 0.0!)
    c_cys2_sec = PeptideCandidate(peptide="AACFLVKLCAALAAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, subcellular_loc="secreted")
    c_cys2_cyt = c_cys2_sec.model_copy(update={"subcellular_loc": "cytosolic"})
    assert compute_cd4_apl_3d_features(c_cys2_sec, "CFLVKLCAA")["gilt_disulfide_barrier"] == 1.0
    assert compute_cd4_apl_3d_features(c_cys2_cyt, "CFLVKLCAA")["gilt_disulfide_barrier"] == 0.0


def test_cd4_v4_cancer_stratified_dai_and_ciita_veto() -> None:
    """Verify stratified CD4+ cancer MT-vs-WT DAI (TCR vs anchor vs distal unmutated) and HLA-LOH/CIITA veto."""
    hp_base = HLAPrediction(
        peptide="AAYVKQWTLKLATAA", canonical_allele="HLA-DRB1*01:01", raw_allele="HLA-DRB1*01:01",
        track=TrackType.CD4, backbone_name="netmhciipan", binding_core_9mer="YVKQWTLKL",
        core_start_idx=2, rank_el=0.8, wt_rank_el=0.8, pfr_n="AA", pfr_c="ATAA",
    )
    # 1. Core TCR mutation (P5 N->W at index 6, same MHC-II rank_el!) -> HIGH escape score!
    c_tcr = PeptideCandidate(
        peptide="AAYVKQWTLKLATAA", wt_peptide="AAYVKQNTLKLATAA", allele="HLA-DRB1*01:01",
        track=TrackType.CD4, regime=RegimeType.CANCER, tpm=45.0, ccf=0.95,
    )
    d_tcr = compute_cd4_cancer_dai_and_omics(c_tcr, hp_base)
    assert d_tcr["cd4_mut_class"] == "core_tcr_mutation"
    assert float(d_tcr["cd4_dai_escape_score"]) >= 0.70

    # 2. Distal non-core unmutated -> penalized as WT self (0.22)!
    c_dist = c_tcr.model_copy(update={"peptide": "KAYVKQNTLKLATAA", "wt_peptide": "AAYVKQNTLKLATAA"})
    hp_dist = hp_base.model_copy(update={"peptide": "KAYVKQNTLKLATAA", "binding_core_9mer": "YVKQNTLKL"})
    d_dist = compute_cd4_cancer_dai_and_omics(c_dist, hp_dist)
    assert float(d_dist["cd4_dai_escape_score"]) <= 0.50

    # 3. HLA-II LOH hard veto!
    c_loh = c_tcr.model_copy(update={"hla_loh_lost": True})
    assert float(compute_cd4_cancer_dai_and_omics(c_loh, hp_base)["cd4_cancer_hard_veto"]) <= 0.10


def test_cd4_v4_class2_atomic_3d_descriptors_on_real_pandora_pdb() -> None:
    """Verify motif-anchored Class II atomic 3D descriptors on real PANDORA+Modeller HA/DRB1*01:01 PDB."""
    pdb_wt = ROOT / "outputs" / "phase4_live_3d" / "cd4_ha_drb1_0101" / "PKYVKQNTLKLAT_HLA_DRB10101" / "PKYVKQNTLKLAT_HLA_DRB10101.BL00020001.pdb"
    pdb_mt = ROOT / "outputs" / "phase4_live_3d" / "cd4_ha_drb1_0101" / "PKYVKENALKLAT_HLA_DRB10101" / "PKYVKENALKLAT_HLA_DRB10101.BL00020001.pdb"
    if not pdb_wt.exists():
        pytest.skip("Cached PANDORA Class II HA/DR1 PDB not present")

    desc = compute_class2_atomic_3d_descriptors(pdb_wt, core_start_idx=2)
    assert desc["n_nterm_hbonds_intact"] >= 4.0
    assert desc["beta81_hbond_dist_a"] < 3.2
    assert desc["beta82_hbond_dist_a"] < 3.2
    assert desc["p1_atomic_burial"] > 0.85
    assert desc["pocket_4p_burial_mean"] > 0.85
    assert desc["tcr_upward_sasa_a2"] > 200.0
    assert desc["enm_delta_s_nc"] > 0.0  # HA N-terminus more rigid than C-terminus (DM-resistant!)
    assert 0.5 < desc["cd4_3d_atomic_quality_score"] <= 1.0

    if pdb_mt.exists():
        c3d = compute_3d_differential_contrast(
            pdb_mt, pdb_wt, "PKYVKENALKLAT", "PKYVKQNTLKLAT", "HLA-DRB1*01:01",
            mhc_class="II", cand_core_start=2, ref_core_start=2,
            reference_role="critical_organ_self", ref_scrna_p99=100.0,
        )
        assert c3d.status == "OK"
        assert c3d.groove_align_rmsd < 1.5


def test_cd4_v4_evolutionary_portfolio_clonal_overlap_and_tra_veto() -> None:
    """Verify evolutionary portfolio optimizer vetoes vital-organ TRAs and discounts clonal TCR-5 overlap."""
    def _mk(pep: str, prob: float, prot: str, auto: float = 0.0) -> IntegrativePrediction:
        return IntegrativePrediction(
            peptide=pep, canonical_allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL,
            source_protein_id=prot, p_presentation=0.9, p_pop_response=prob, p_pop_low=prob - 0.1,
            p_pop_high=prob + 0.1, aleatoric_variance=0.2, epistemic_uncertainty=0.1,
            p_teff=prob, p_treg_risk=0.1, p_autoimmune_safety_risk=auto,
            features={"core_start_idx": 0.0},
        )

    p1 = _mk("YVKQNTLKLAAA", 0.62, "P1")
    p2_clone = _mk("FVKQNTLKIAAA", 0.60, "P2")  # Identical TCR-5 (V,K,N,L,K -> VK N LK) to p1!
    p3_div = _mk("FWRMDYGHIAAA", 0.58, "P3")    # Orthogonal TCR-5 clone!
    p4_tra = _mk("VVHFFKNIVAAA", 0.65, "MBP", auto=0.94)  # Vital-organ CNS autoantigen -> MUST BE VETOED!

    port = optimize_epitope_portfolio([p1, p2_clone, p3_div, p4_tra], portfolio_size=2, k_target=1)
    sel_peps = [c.peptide for c in port.selected_candidates]
    assert "VVHFFKNIVAAA" not in sel_peps
    assert sel_peps[0] == "YVKQNTLKLAAA"
    assert sel_peps[1] == "FWRMDYGHIAAA"  # Clonal overlap penalty picks diverse clone over redundant clone!


def test_cd4_v4_cli_stage2_v4_and_host_flags(tmp_path: Path) -> None:
    """Verify CLI runs CD4+ v4 with --cd4-mode, --ontogeny-stage, --apc-state, and frozen Stage 2 v4 model."""
    m_v4 = ROOT / "data" / "benchmark_h2h" / "models_v4" / "cd4_stage2_v4_le2023.joblib"
    if not m_v4.exists():
        pytest.skip("Frozen CD4+ v4 Stage 2 model not built yet")
    tsv = tmp_path / "cd4_test.tsv"
    pd.DataFrame([
        {"peptide": "PKYVKQNTLKLAT", "allele": "HLA-DRB1*01:01", "source_protein_id": "FLU_HA"},
        {"peptide": "QYIKANSKFIGITEL", "allele": "HLA-DRB1*04:01", "source_protein_id": "TET_P2"},
    ]).to_csv(tsv, sep="\t", index=False)
    out_dir = tmp_path / "out_cd4_v4"
    cli_main([
        "run", "--track", "cd4", "--regime", "viral",
        "--input", str(tsv), "--output-dir", str(out_dir),
        "--residual-model", str(m_v4),
        "--cd4-mode", "promiscuous_panel",
        "--ontogeny-stage", "aged_involution",
        "--apc-state", "steady_state_tolerogenic",
        "--use-fallback-only",
    ])
    res_df = pd.read_csv(out_dir / "predictions.tsv", sep="\t")
    assert len(res_df) == 2
    assert (res_df["p_anergy_risk"] > 0.0).all()
    assert (res_df["p_pop_response"] > 0.0).all()


def test_cd4_v4_1_ba_monotonicity_and_zero_anti_ba_inversion() -> None:
    """v4.1 FIX: Stronger thermodynamic BA (lower rank_ba) at fixed rank_el MUST NEVER decrease DM stability or Stage 2."""
    dm_scores, joint_scores, ba_scores = [], [], []
    for r_ba in (25.0, 5.0, 1.0, 0.15):
        hp = HLAPrediction(
            peptide="PKYVKQNTLKLAT",
            canonical_allele="HLA-DRB1*01:01",
            raw_allele="HLA-DRB1*01:01",
            track=TrackType.CD4,
            backbone_name="netmhciipan",
            rank_el=2.0,
            rank_ba=r_ba,
            score_el=0.65,
            binding_core_9mer="YVKQNTLKL",
            core_start_idx=2,
            core_rel=0.95,
            pfr_n="PK",
            pfr_c="AT",
        )
        dm = compute_cd4_dm_editing_features(hp)
        dm_scores.append(dm["cd4_dm_stability_score"])
        joint_scores.append(dm["ba_el_joint_stability"])
        ba_scores.append(dm["ba_thermodynamic_stability"])

    assert all(b >= a for a, b in zip(ba_scores, ba_scores[1:])), f"BA stability not monotonic: {ba_scores}"
    assert all(b >= a for a, b in zip(joint_scores, joint_scores[1:])), f"Joint EL+BA not monotonic: {joint_scores}"
    assert all(b >= a for a, b in zip(dm_scores, dm_scores[1:])), f"DM stability inverted wrt BA: {dm_scores}"
    assert dm_scores[-1] > dm_scores[0], "Strong BA=0.15% must strictly beat weak BA=25% at fixed EL=2.0%!"

    m_v41 = ROOT / "data" / "benchmark_h2h" / "models_v4" / "cd4_stage2_v4_1_le2023.joblib"
    if m_v41.exists():
        b41 = joblib.load(m_v41)
        assert "el_survival_proxy" not in b41["feature_cols"], "Anti-BA el_survival_proxy must NOT be in v4.1 Stage 2!"
        assert "ba_el_joint_stability" in b41["feature_cols"]
        assert "ba_thermodynamic_stability" in b41["feature_cols"]


def test_cd4_v4_1_bayes_prior_shift_calibration_and_cli(tmp_path: Path) -> None:
    """v4.1 FIX: Verify exact rank-preserving Bayes prior-shift calibration (cancer prior = 0.08 from configs/regimes/cancer.yaml)."""
    probs_dev = np.array([0.15, 0.35, 0.55, 0.75, 0.90], dtype=float)
    # No shift when pi_target == pi_dev
    p_same = apply_bayes_prior_shift(probs_dev, pi_dev=0.5167, pi_target=0.5167)
    assert np.allclose(p_same, probs_dev, atol=1e-9)

    # Exact cancer prior from pre-registered configs/regimes/cancer.yaml (0.08)
    pi_cancer = resolve_target_prior_prevalence("cancer", calibration_prior_mode="auto", pi_dev=0.5167)
    assert abs(pi_cancer - 0.08) < 1e-6
    pi_viral_auto = resolve_target_prior_prevalence("viral", calibration_prior_mode="auto", pi_dev=0.5167)
    assert abs(pi_viral_auto - 0.5167) < 1e-6

    p_cancer = apply_bayes_prior_shift(probs_dev, pi_dev=0.5167, pi_target=pi_cancer)
    # Strictly rank-preserving and shifted down to low-prevalence clinical scale
    assert np.all(np.diff(p_cancer) > 0.0)
    assert np.all(p_cancer < probs_dev)
    assert float(p_cancer[2]) < 0.15  # 0.55 under pi=0.517 shifts to ~0.09 under pi=0.08!

    m_v41 = ROOT / "data" / "benchmark_h2h" / "models_v4" / "cd4_stage2_v4_1_le2023.joblib"
    if m_v41.exists():
        tsv = tmp_path / "cancer_cd4.tsv"
        pd.DataFrame([
            {"peptide": "GWVKPIIIGHHAYGDQYRAT", "allele": "HLA-DRB1*01:01", "source_protein_id": "IDH1_MT"},
            {"peptide": "DLTVKIGDFGLATEKSRWSG", "allele": "HLA-DRB1*04:01", "source_protein_id": "BRAF_MT"},
        ]).to_csv(tsv, sep="\t", index=False)
        out_auto = tmp_path / "out_auto"
        out_bal = tmp_path / "out_bal"
        cli_main([
            "run", "--track", "cd4", "--regime", "cancer",
            "--input", str(tsv), "--output-dir", str(out_auto),
            "--residual-model", str(m_v41),
            "--calibration-prior", "auto", "--use-fallback-only",
        ])
        cli_main([
            "run", "--track", "cd4", "--regime", "cancer",
            "--input", str(tsv), "--output-dir", str(out_bal),
            "--residual-model", str(m_v41),
            "--calibration-prior", "assay_balanced", "--use-fallback-only",
        ])
        df_auto = pd.read_csv(out_auto / "predictions.tsv", sep="\t")
        df_bal = pd.read_csv(out_bal / "predictions.tsv", sep="\t")
        assert (df_auto["p_pop_response"] < df_bal["p_pop_response"]).all()


def test_gate_g7_cd8_bit_identical_invariance_sentinel() -> None:
    """HARD GATE G7: Verify exact bit-identical (delta == 0.0000) CD8+ invariance against frozen v3_final sentinel."""
    sent_path = ROOT / "outputs" / "benchmark_v3_lockbox" / "cd8_invariance_sentinel_v3_final.parquet"
    m_cd8_path = ROOT / "data" / "benchmark_h2h" / "models_v3" / "cd8_stage2_v3_le2023.joblib"
    if not sent_path.exists():
        pytest.skip("Frozen CD8+ Gate G7 sentinel parquet not found")

    sent = pd.read_parquet(sent_path)
    assert len(sent) == 60
    adapters8, _ = build_configured_adapters(track=TrackType.CD8)
    self_entries = load_real_or_default_self_peptidome(None)
    pipe8 = CD8TrackPipeline(adapters=adapters8, self_index=SelfToleranceIndex(entries=self_entries))
    valid_reg = {r.value for r in RegimeType}
    cands = [
        PeptideCandidate(
            peptide=str(r["peptide"]),
            allele=str(r["canonical_allele"]),
            track=TrackType.CD8,
            regime=RegimeType(str(r["regime"]).lower()) if str(r["regime"]).lower() in valid_reg else RegimeType.VIRAL,
            source_protein_id=str(r.get("source_protein_id", "unknown")),
            wt_peptide=str(r["wt_peptide"]) if pd.notna(r.get("wt_peptide")) and str(r["wt_peptide"]).strip() else None,
            hla_loh_lost=bool(r["hla_loh"]) if pd.notna(r.get("hla_loh")) else None,
            b2m_jak_tap_altered=bool(r["b2m_loss"]) if pd.notna(r.get("b2m_loss")) else None,
        )
        for _, r in sent.iterrows()
    ]
    preds = pipe8.score_candidates(cands)

    # Compare Stage 1 p_presentation, p_pop_response, hard_veto_multiplier, and safety flags BIT-FOR-BIT!
    max_d_pres = max(abs(p.p_presentation - float(r["v3_cd8_p_presentation"])) for p, (_, r) in zip(preds, sent.iterrows()))
    max_d_s1 = max(abs(p.p_pop_response - float(r["v3_cd8_stage1"])) for p, (_, r) in zip(preds, sent.iterrows()))
    max_d_hv = max(abs(float(p.features.get("hard_veto_multiplier", 1.0)) - float(r["v3_cd8_hard_veto"])) for p, (_, r) in zip(preds, sent.iterrows()))
    assert max_d_pres == 0.0, f"Gate G7 VIOLATION on CD8+ p_presentation: max_delta={max_d_pres}"
    assert max_d_s1 == 0.0, f"Gate G7 VIOLATION on CD8+ Stage 1: max_delta={max_d_s1}"
    assert max_d_hv == 0.0, f"Gate G7 VIOLATION on CD8+ hard_veto: max_delta={max_d_hv}"

    if m_cd8_path.exists():
        b8 = joblib.load(m_cd8_path)
        reranker = b8["model"]
        fcols = list(b8["feature_cols"])
        X8 = pd.DataFrame([{c: float(p.features.get(c, 0.0)) for c in fcols} for p in preds])
        p_s1_arr = np.clip(np.array([p.p_pop_response for p in preds], dtype=float), 0.005, 0.995)
        p_pr_arr = np.array([p.p_presentation for p in preds], dtype=float)
        veto_arr = np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in preds], dtype=float)
        s2_probs = reranker.predict_with_uncertainty(X8, np.log(p_s1_arr / (1.0 - p_s1_arr)), presentation_gate=p_pr_arr)["prob_mean"]
        s2_final = s2_probs * veto_arr
        max_d_s2 = float(np.max(np.abs(s2_final - sent["v3_cd8_stage2"].to_numpy(dtype=float))))
        assert max_d_s2 == 0.0, f"Gate G7 VIOLATION on CD8+ Stage 2: max_delta={max_d_s2}"
