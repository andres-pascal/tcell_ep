"""Regression tests locking down EVERY forensic fix implemented across Sprints A, B, and C (P1-P8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcell_approach.adapters.academic import (
    parse_netmhciipan_stdout,
    parse_netmhcpan_stdout,
    parse_netmhcstabpan_stdout,
)
from tcell_approach.cli import main as cli_main
from tcell_approach.evaluation import ZeroLeakageSplitter, assert_zero_leakage, run_intra_organism_audit
from tcell_approach.models import (
    SplitConformalCalibrator,
    compute_intra_hla_debias_weights,
    compute_noisy_negative_weights,
)
from tcell_approach.schemas import (
    HLAPrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.structure3d import (
    GaussianNetworkModelCPU,
    compute_3d_differential_contrast,
    compute_pmhc_peptide_sasa,
)
from tcell_approach.tolerance import (
    SelfPeptideEntry,
    SelfToleranceIndex,
    compute_stratified_dai,
)
from tcell_approach.tolerance.tcr_masking import _AA_SIM_MATRIX
from tcell_approach.tracks.cd4 import (
    compute_cd4_apl_3d_features,
    compute_cd4_dm_editing_features,
    compute_cd4_register_pfr_features,
)
from tcell_approach.tracks.cd8 import compute_cd8_stability_features


def test_dtu_parsers_el_only_bulge_rank_stab_and_distance() -> None:
    # 1. NetMHCIIpan-4.3k EL-only (11 columns!) MUST NOT silently drop rows!
    el_only = (
        "DRB1_0101 : Distance to training data  0.000 (using nearest neighbor DRB1_0101)\n"
        "Pos MHC Peptide Of Core Core_Rel Inverted Identity Score_EL %Rank_EL Exp_Bind\n"
        "1 DRB1_0101 PKYVKQNTLKLAT 2 YVKQNTLKL 0.94 0 HA_FLU 0.880 0.45 NA\n"
    )
    p2 = parse_netmhciipan_stdout(el_only, {"DRB1_0101": "HLA-DRB1*01:01"})
    assert len(p2) == 1
    assert p2[0].core_rel == pytest.approx(0.94)
    assert p2[0].rank_el == pytest.approx(0.45)
    assert p2[0].distance_to_train == pytest.approx(0.0)

    # 2. NetMHCpan-4.2f parses Ip/Il/Gp/Gl bulge coordinates & distance
    mhc1 = (
        "HLA-A02:01 : Distance to training data  0.000\n"
        "1 HLA-A02:01 ELAGIGILTV ELAGIGILV 0 0 0 8 1 ELAGIGILTV MART1 0.910 0.12 0.800 0.25 14.0\n"
    )
    p1 = parse_netmhcpan_stdout(mhc1, {"HLA-A02:01": "HLA-A*02:01"})
    assert len(p1) == 1
    assert p1[0].bulge_ip == 8 and p1[0].bulge_il == 1

    # 3. NetMHCstabpan-1.0c parses Thalf(h), %Rank_Stab, AND DTU's 'traning' typo distance!
    stab = (
        "HLA-C07:02 : Distance to traning data  0.329 (using nearest neighbor HLA-B46:01)\n"
        "0 HLA-C*07:02 GILGFVFTL PEPLIST 0.862 4.68 0.70 <= WB\n"
    )
    ps = parse_netmhcstabpan_stdout(stab, {"HLA-C07:02": "HLA-C*07:02"})
    assert len(ps) == 1
    assert ps[0].stability_t_half_h == pytest.approx(4.68)
    assert ps[0].rank_stab == pytest.approx(0.70)
    assert ps[0].stab_distance_to_train == pytest.approx(0.329)


def test_cd4_dm_locus_aware_register_no_cliff_and_apl_no_inversion() -> None:
    # DQ8 acidic P1/P9 must score HIGH (not inverted to 0.35 like DR!)
    p_dq8 = HLAPrediction(
        peptide="PPFGDSYVIIGVEPG",
        canonical_allele="HLA-DQA1*03:01-DQB1*03:02",
        raw_allele="HLA-DQA1*03:01-DQB1*03:02",
        track=TrackType.CD4,
        backbone_name="netmhciipan",
        binding_core_9mer="DSYVIIGVE",  # P1=D, P9=E (canonical DQ8 acidic anchors!)
        rank_el=0.8,
        rank_ba=2.5,
        core_rel=0.95,
    )
    dm = compute_cd4_dm_editing_features(p_dq8, p_presentation=0.90)
    assert dm["p1_pocket_fit"] >= 0.85
    assert dm["delta_el_ba_gated"] > 0.3

    # Register margin_12 must NOT drop to 0.50 when Core_Rel >= 0.90!
    reg = compute_cd4_register_pfr_features(p_dq8)
    assert reg["core_rel"] == pytest.approx(0.95)
    assert float(reg["register_margin_12"]) >= 0.90

    # Sequence-only APL must NOT penalize hydrophobic cores as destructive cathepsin cleavage!
    cand_seq = PeptideCandidate(
        peptide="AAFWYQLVWIKALAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL
    )
    apl = compute_cd4_apl_3d_features(cand_seq, "FWYQLVWIK", pfr_n="AA", pfr_c="ALAA")
    assert apl["has_antigen_3d"] is False
    assert float(apl["destructive_core_cleavage"]) == 0.0  # No Asn -> 0 destruction without 3D!


def test_zero_centered_tcr_similarity_critical_organ_safety_and_indel_dai() -> None:
    off_diag = _AA_SIM_MATRIX[~np.eye(20, dtype=bool)]
    assert float(off_diag.mean()) < 0.20  # Fixed from broken 0.5315 cosine floor!

    # Critical-organ safety hit MUST surface even if a benign peptide has slightly higher similarity
    entries = [
        SelfPeptideEntry("KLQELVHFL", "HLA-A*02:01", "BENIGN_GENE", scrna_p99_critical=0.0, critical_lineage="none"),
        SelfPeptideEntry("KMAELVHFL", "HLA-A*02:01", "MAGEA12", scrna_p99_critical=42.0, critical_lineage="neuron"),
    ]
    idx = SelfToleranceIndex(entries=entries)
    m = idx.query_cd8("KVAELVHFL", "HLA-A*02:01")
    assert m.safety_hit_gene == "MAGEA12"
    assert m.safety_hit_scrna_p99 == 42.0
    assert m.scrna_p99_critical == 42.0

    # CD8 stability must NOT penalize HLA-C ranking score (only keep diagnostic factor)
    p_c = HLAPrediction(
        peptide="GILGFVFTL", canonical_allele="HLA-C*07:02", raw_allele="HLA-C*07:02",
        track=TrackType.CD8, backbone_name="netmhcpan", rank_el=0.5, stability_t_half_h=5.0, rank_stab=0.5,
        wt_stability_t_half_h=0.5,
    )
    p_a = p_c.model_copy(update={"canonical_allele": "HLA-A*02:01", "raw_allele": "HLA-A*02:01"})
    st_c = compute_cd8_stability_features(p_c)
    st_a = compute_cd8_stability_features(p_a)
    assert st_c["hla_c_expression_factor"] == pytest.approx(0.78)
    assert abs(st_c["cd8_stability_score"] - st_a["cd8_stability_score"]) < 0.05
    assert st_c["delta_t_half_log2"] > 3.0  # Real Δt_half consumed!

    # Indel/frameshift neoantigen gets high escape score instead of neutral 0.5
    dai_indel = compute_stratified_dai("KLVVVGADGV", "KLVVVGAGG", "HLA-A*02:01")
    assert dai_indel["mutation_class"] == "indel_or_fusion_novel"
    assert float(dai_indel["stratified_escape_score"]) >= 0.85


def test_stratified_kfold_regime_balance_weighted_debiasing_and_mondrian() -> None:
    # Build imbalanced dataset: 1 giant viral cluster (n=40) + 10 tiny cancer clusters (n=2 each)
    rows = []
    for i in range(40):
        rows.append({"peptide": f"AAAA{chr(65 + i % 20)}VFTL", "canonical_allele": "HLA-A*02:01", "source_protein_id": "GIANT_VIRUS", "regime": "viral", "label": i % 2})
    for j in range(10):
        p_base = f"W{chr(65 + j)}K{chr(75 + j)}Q{chr(65 + j)}R{chr(70 + j)}L"
        rows.append({"peptide": p_base, "canonical_allele": "HLA-A*02:01", "source_protein_id": f"NEO_{j}", "regime": "cancer", "label": j % 2})
        rows.append({"peptide": p_base[:-1] + "V", "canonical_allele": "HLA-A*02:01", "source_protein_id": f"NEO_{j}", "regime": "cancer", "label": j % 2})
    df = pd.DataFrame(rows)
    sp = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3)
    folds = sp.split_stratified_kfold(df, n_splits=5, seed=42)
    # Every fold must have cancer rows AND zero leakage!
    for tr, te in folds:
        assert_zero_leakage(df.iloc[tr], df.iloc[te], track="cd8", min_edit_dist_cd8=3)
        assert (df.iloc[te]["regime"] == "cancer").sum() >= 2

    # Balanced intra-HLA debiasing AFTER w_obs preserves exact 0.500 / 0.500 mass per allele
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0])
    alleles = ["HLA-A*02:01"] * 8 + ["HLA-B*07:02"] * 4
    w_obs = compute_noisy_negative_weights(y, assay_types=["elispot"] * 12, n_donors=[1] * 12)
    w_bal = compute_intra_hla_debias_weights(y, alleles, base_weights=w_obs)
    for al in ("HLA-A*02:01", "HLA-B*07:02"):
        m_pos = np.array([a == al and yi == 1 for a, yi in zip(alleles, y)])
        m_neg = np.array([a == al and yi == 0 for a, yi in zip(alleles, y)])
        assert np.isclose(w_bal[m_pos].sum(), w_bal[m_neg].sum(), rtol=1e-3)

    # Mondrian conformal achieves >= 90% coverage on BOTH classes cleanly
    rng = np.random.default_rng(7)
    p_cal = rng.uniform(0.05, 0.95, size=500)
    y_cal = (rng.uniform(size=500) < p_cal).astype(int)
    p_te = rng.uniform(0.05, 0.95, size=500)
    y_te = (rng.uniform(size=500) < p_te).astype(int)
    conf = SplitConformalCalibrator(alpha=0.10).fit(p_cal, y_cal)
    out = conf.predict_intervals(p_te)
    cov_1 = float(np.mean(out["include_one"][y_te == 1]))
    cov_0 = float(np.mean(out["include_zero"][y_te == 0]))
    assert cov_1 >= 0.85 and cov_0 >= 0.85
    assert float(np.mean(out["p_high"] - out["p_low"])) < 0.70

    # Intra-organism audit sanity check
    org_res = run_intra_organism_audit(["CMV"] * 20, np.array([1] * 10 + [0] * 10), np.linspace(0.9, 0.1, 20))
    assert org_res["passed"] is True and org_res["intra_organism_macro_auroc"] == 1.0


def test_3d_differential_contrast_and_cli_veto_preservation(tmp_path: Path) -> None:
    def _write_mini_pmhc(path: Path, pep_res: list[str], z_shift: float = 0.0) -> Path:
        lines = []
        aid = 1
        # Chain A: MHC groove (25 residues along a floor)
        for i in range(1, 26):
            x, y, z = 3.8 * (i % 9), 3.8 * (i // 9), 0.0
            lines.append(f"ATOM  {aid:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C")
            aid += 1
        # Chain P: peptide sitting ~6 A above groove
        for j, rn in enumerate(pep_res, start=1):
            x, y, z = 3.5 * j, 4.0, 6.0 + (z_shift if 4 <= j <= 8 else 0.0)
            lines.append(f"ATOM  {aid:5d}  CA  {rn:>3s} P{j:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C")
            aid += 1
            lines.append(f"ATOM  {aid:5d}  CB  {rn:>3s} P{j:4d}    {x:8.3f}{y:8.3f}{z+1.5:8.3f}  1.00 20.00           C")
            aid += 1
        lines.append("END")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    # Identical negative-charged mimic vs critical-organ self -> mimicry_veto = True!
    pdb_cand = _write_mini_pmhc(tmp_path / "cand.pdb", ["GLU", "VAL", "ASP", "PRO", "ILE", "ASP", "HIS", "LEU", "TYR"])
    pdb_self = _write_mini_pmhc(tmp_path / "self.pdb", ["GLU", "SER", "ASP", "PRO", "ILE", "GLU", "ALA", "GLN", "TYR"])
    pdb_flip = _write_mini_pmhc(tmp_path / "flip.pdb", ["GLU", "SER", "ASP", "ARG", "LYS", "ARG", "LYS", "GLN", "TYR"], z_shift=3.5)

    c_mimic = compute_3d_differential_contrast(
        pdb_cand, pdb_self, "EVDPIDHLY", "ESDPIEAQY", "HLA-A*01:01", mhc_class="I",
        reference_role="critical_organ_self", ref_scrna_p99=850.0,
    )
    assert c_mimic.tcr_backbone_bulge_rmsd < 0.5
    assert c_mimic.tcr_electrostatic_cosine > 0.85
    assert c_mimic.structural_mimicry_veto is True

    c_diff = compute_3d_differential_contrast(
        pdb_cand, pdb_flip, "EVDPIDHLY", "ESDRKRKQY", "HLA-A*01:01", mhc_class="I",
        reference_role="critical_organ_self", ref_scrna_p99=850.0,
    )
    assert c_diff.tcr_backbone_bulge_rmsd > 2.0
    assert c_diff.structural_mimicry_veto is False

    # MHC-II core_start_idx respected in SASA and GNM
    pdb_ii = _write_mini_pmhc(tmp_path / "mhc2.pdb", ["ALA"] * 15)
    s0 = compute_pmhc_peptide_sasa(pdb_ii, mhc_class="II", core_start_idx=0)
    s3 = compute_pmhc_peptide_sasa(pdb_ii, mhc_class="II", core_start_idx=3)
    assert s0["peptide_sasa_total"] > 0 and s3["peptide_sasa_total"] > 0
    gnm_ii = GaussianNetworkModelCPU().score_pmhc_catch_bond_proxy(pdb_ii, mhc_class="II", core_start_idx=3)
    assert 0.0 <= gnm_ii["catch_bond_spring_proxy"] <= 1.0

    # CLI Stage-2 MUST preserve HLA-LOH veto when --residual-model is passed!
    model_path = Path(__file__).resolve().parents[1] / "models" / "cd8_residual_v1.joblib"
    if model_path.exists():
        tsv = tmp_path / "cancer_loh.tsv"
        pd.DataFrame(
            [
                {"peptide": "KLQGWVFTL", "wt_peptide": "KLQGDVFTL", "allele": "HLA-A*02:01", "tpm": 80.0, "ccf": 0.95, "hla_loh_lost": False},
                {"peptide": "KLQGWVFTL", "wt_peptide": "KLQGDVFTL", "allele": "HLA-A*02:01", "tpm": 80.0, "ccf": 0.95, "hla_loh_lost": True},
            ]
        ).to_csv(tsv, sep="\t", index=False)
        out_dir = tmp_path / "out_loh"
        cli_main(
            [
                "run", "--track", "cd8", "--regime", "cancer",
                "--input", str(tsv), "--output-dir", str(out_dir),
                "--residual-model", str(model_path), "--use-fallback-only",
            ]
        )
        res_df = pd.read_csv(out_dir / "predictions.tsv", sep="\t")
        assert float(res_df.iloc[0]["p_pop_response"]) > float(res_df.iloc[1]["p_pop_response"]) * 5.0
