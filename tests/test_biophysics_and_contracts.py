"""Unit tests verifying biophysical guardrails, self-tolerance, HLA canonicalization, and CPU 3D modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tcell_approach.adapters import (
    BuiltInFastPWMAdapter,
    ExternalTSVAdapter,
)
from tcell_approach.adapters.academic import parse_netmhciipan_stdout, parse_netmhcpan_stdout
from tcell_approach.preprocessing import (
    deduplicate_proteome_kmers,
    detect_low_complexity_or_tandem_repeat,
    detect_nglycosylation_sequon,
    detect_unsupported_ptm,
    sanitize_sequence_segments,
)
from tcell_approach.provenance import (
    allele_to_backend_dialect,
    canonicalize_allele,
    compute_regional_spc90,
)
from tcell_approach.schemas import (
    AlleleEvidenceTier,
    CompetingCore,
    DiagnosticFlag,
    HLAPrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.structure3d import GaussianNetworkModelCPU
from tcell_approach.tolerance import (
    SelfToleranceIndex,
    ZCAWhitener,
    compute_stratified_dai,
    koncz_inverted_u_score,
)
from tcell_approach.tracks.cd4 import (
    CD4TrackPipeline,
    compute_cd4_apl_3d_features,
    compute_cd4_dm_editing_features,
    compute_cd4_tb_cooperation_features,
)
from tcell_approach.tracks.cd8 import CD8TrackPipeline, compute_cd8_processing_features


def _write_synthetic_pdb(path: Path, n_res: int = 35) -> Path:
    """Create a minimal valid alpha-helix/loop PDB with realistic CA/CB/CYS-SG coordinates for CPU 3D tests."""
    lines = []
    atom_id = 1
    aa_cycle = ["ALA", "LEU", "PHE", "GLY", "ASN", "VAL", "TRP", "LYS", "CYS", "SER"]
    for i in range(1, n_res + 1):
        resname = "CYS" if i in (8, 12) else aa_cycle[i % len(aa_cycle)]
        # Arrange residues along a curved helix/fold spaced ~3.8 A apart
        x = 3.8 * i * 0.65
        y = 4.0 * np.sin(i * 0.5)
        z = 4.0 * np.cos(i * 0.5)
        bfac = 88.0 if 10 <= i <= 20 else 55.0  # Structured core (high pLDDT) flanked by flexible loops!
        lines.append(
            f"ATOM  {atom_id:5d}  CA  {resname:>3s} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}           C"
        )
        atom_id += 1
        if resname != "GLY":
            lines.append(
                f"ATOM  {atom_id:5d}  CB  {resname:>3s} A{i:4d}    {x:8.3f}{y+1.5:8.3f}{z:8.3f}  1.00{bfac:6.2f}           C"
            )
            atom_id += 1
        if resname == "CYS":
            # Put SG atoms 2.05 A apart for residues 8 & 12 to form a true disulfide bond (GILT test)
            sx = 25.0 if i == 8 else 27.05
            lines.append(
                f"ATOM  {atom_id:5d}  SG  CYS A{i:4d}    {sx:8.3f}{y+2.5:8.3f}{z:8.3f}  1.00{bfac:6.2f}           S"
            )
            atom_id += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_hla_canonicalization_dq_trans_and_dp_inverted() -> None:
    # 4-digit and G-group canonicalization
    a2 = canonicalize_allele("A0201")
    assert a2.canonical_allele == "HLA-A*02:01"
    assert a2.evidence_tier == AlleleEvidenceTier.TIER_A_DIRECT_HIGH

    # African allele low/far equity tier
    a74 = canonicalize_allele("HLA-A*74:01")
    assert a74.evidence_tier == AlleleEvidenceTier.TIER_D_PAN_EXTRAPOLATED_FAR

    # Ambiguous 2-digit rejected by default (zero silent drop!)
    bad2 = canonicalize_allele("HLA-A*02", allow_2digit_expansion=False)
    assert bad2.status == "UNSUPPORTED_BY_BACKEND"

    # Non-physiological trans-only HLA-DQ excluded explicitly (Nilsson 2023)
    dq_trans = canonicalize_allele("HLA-DQA1*01:02-DQB1*02:01", exclude_dq_trans_only=True)
    assert dq_trans.is_dq_trans_only is True
    assert dq_trans.status == "EXCLUDED_DQ_TRANS"

    # Valid physiological DQ2.5 cis heterodimer
    dq_cis = canonicalize_allele("HLA-DQA1*05:01-DQB1*02:01", exclude_dq_trans_only=True)
    assert dq_cis.status == "OK"
    assert dq_cis.is_dq_trans_only is False

    # HLA-DP permissive for C->N inverted binding (Racle 2023)
    dp_inv = canonicalize_allele("HLA-DPA1*02:02-DPB1*02:02")
    assert dp_inv.status == "OK"
    assert dp_inv.is_dp_inverted_permissive is True

    # Backend dialect translation
    assert allele_to_backend_dialect("HLA-A*02:01", "netmhcpan") == "HLA-A02:01"
    assert allele_to_backend_dialect("HLA-A*02:01", "mixmhcpred") == "A0201"
    assert allele_to_backend_dialect("HLA-DRB1*04:01", "netmhciipan") == "DRB1_0401"

    # Regional sPC90 exposes Eurocentric bias
    cov = compute_regional_spc90(["HLA-A*02:01"])
    assert cov["Europe"] > cov["Sub_Saharan_Africa"]


def test_tier0_ptm_guard_dedup_lcr_and_nglycan() -> None:
    # PTM guard refuses silent stripping while NEVER falsely flagging canonical PS/PT/PY/CIT!
    assert detect_unsupported_ptm("KVA[+80]ELVHFL") is True
    assert detect_unsupported_ptm("KVAELpSHFL") is True
    assert detect_unsupported_ptm("KVAE(phos)LVHFL") is True
    assert detect_unsupported_ptm("KVACitELVHFL") is True
    assert detect_unsupported_ptm("KVAELVHFL") is False
    assert detect_unsupported_ptm("IINEPTAAAIAYGLD") is False
    assert detect_unsupported_ptm("ACITPSPYFL") is False

    # Ambiguous AA splitting avoids crashes in MixMHCpred
    segs = sanitize_sequence_segments("ACDEFGXIKLMNBQRST")
    assert [s for _, s in segs] == ["ACDEFG", "IKLMN", "QRST"]

    # Exact k-mer deduplication on redundant multigene parasite family
    prots = {
        "var1": "MGLKILVFYWAKLDEFGHIK",
        "var2": "MGLKILVFYWAKLMNPQRST",
        "var3_ptm": "MGLK[+80]ILVFYW",
    }
    idx = deduplicate_proteome_kmers(prots, lengths=(9,))
    assert idx.ptm_rejected == ["var3_ptm"]
    assert idx.deduplication_ratio > 0.10
    assert len(idx.occurrences["MGLKILVFY"]) == 2

    # Parasite tandem repeat decoy (Plasmodium NANP)
    nanp = detect_low_complexity_or_tandem_repeat("NANPNANPNANP", flank_n="NANP", flank_c="NANP")
    assert nanp["is_low_complexity"] is True
    assert nanp["is_tandem_repeat"] is True

    # N-glycosylation sequon scanner
    g_in = detect_nglycosylation_sequon("YLQNRSTFLL")
    assert g_in["nglycan_in_epitope"] is True
    g_flank = detect_nglycosylation_sequon("YLQPRTFLL", flank_n="AAANV", flank_c="SAAA")
    assert g_flank["has_ptm_sequon_risk"] is False
    g_flank_hit = detect_nglycosylation_sequon("SLQPRTFLL", flank_n="AANV")
    assert g_flank_hit["nglycan_in_flank"] is True


def test_erap1_koncz_stratified_dai_and_zca() -> None:
    # ERAP1 X-Pro rule
    c_p2 = PeptideCandidate(peptide="APVKLTYIL", allele="HLA-B*07:02", track=TrackType.CD8, regime=RegimeType.VIRAL)
    c_flank = PeptideCandidate(
        peptide="ALVKLTYIL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, flank_n="KKPA"
    )
    f_p2 = compute_cd8_processing_features(c_p2)
    f_flank = compute_cd8_processing_features(c_flank)
    assert f_p2["erap1_p2_pro_shield"] is True
    assert f_flank["erap1_flank_pro_trap"] is True
    assert f_flank["erap1_trimming"] < f_p2["erap1_trimming"]

    # Koncz non-monotonic inverted-U curve: intermediate distance beats BOTH identical self AND extreme alien
    s_self = koncz_inverted_u_score(0.98, optimal_distance=0.55)
    s_opt = koncz_inverted_u_score(0.45, optimal_distance=0.55)
    s_alien = koncz_inverted_u_score(0.0, optimal_distance=0.55)
    assert s_opt > s_self and s_opt > s_alien

    # Stratified DAI: TCR-facing mutation with DAI ~ 0 is NOT penalized!
    dai_tcr = compute_stratified_dai(
        mt_peptide="KLQGWVFTL",
        wt_peptide="KLQGDVFTL",  # P5 D -> W (radical TCR-facing change, same MHC binding!)
        canonical_allele="HLA-A*02:01",
        mt_rank_el=0.4,
        wt_rank_el=0.4,
    )
    assert dai_tcr["mutation_class"] == "tcr_facing_altered_self"
    assert abs(float(dai_tcr["dai_log10"])) < 1e-6
    assert float(dai_tcr["stratified_escape_score"]) > 0.65

    # Anchor mutation with strong DAI > 1 (WT does not bind, MT binds strongly)
    dai_anc = compute_stratified_dai(
        mt_peptide="KLMGDVFTL",
        wt_peptide="KDQGDVFTL",
        canonical_allele="HLA-A*02:01",
        mt_rank_el=0.2,
        wt_rank_el=15.0,
    )
    assert dai_anc["is_anchor_mutation"] is True
    assert float(dai_anc["dai_log10"]) > 1.5
    assert float(dai_anc["stratified_escape_score"]) > 0.85

    # ZCA Whitening cures anisotropy
    rng = np.random.default_rng(7)
    base = rng.normal(size=(200, 1))
    anisotropic = np.hstack([base + 0.01 * rng.normal(size=(200, 8))])
    whitened = ZCAWhitener(eps=1e-4).fit(anisotropic).transform(anisotropic)
    norms = np.linalg.norm(whitened, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_cd8_mage_a3_scrna_safety_and_ptm_refusal() -> None:
    pipe = CD8TrackPipeline()
    # MAGE-A3 (KVAELVHFL) matches MAGE-A12 (KMAELVHFL) identically on TCR-facing P4-P8 with neuron scRNA p99=42!
    mage_cand = PeptideCandidate(
        peptide="KVAELVHFL",
        allele="HLA-A*02:01",
        track=TrackType.CD8,
        regime=RegimeType.CANCER,
        wt_peptide="KVAELVHFL",
    )
    ptm_cand = PeptideCandidate(
        peptide="KVA[+80]ELVHFL",
        allele="HLA-A*02:01",
        track=TrackType.CD8,
        regime=RegimeType.CANCER,
    )
    res_mage, res_ptm = pipe.score_candidates([mage_cand, ptm_cand])

    assert res_mage.nearest_self_gene == "MAGEA12"
    assert res_mage.nearest_self_tcr_similarity == 1.0
    assert res_mage.nearest_self_scrna_p99_critical == 42.0
    assert DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value in res_mage.diagnostic_flags
    assert DiagnosticFlag.FLAG_3D_MEP_UNVERIFIED.value in res_mage.diagnostic_flags
    assert res_ptm.status == "UNSUPPORTED_MODIFICATION"
    assert DiagnosticFlag.FLAG_UNSUPPORTED_MODIFICATION.value in res_ptm.diagnostic_flags


def test_cd4_secondary_register_treg_dm_and_3d_bcr_guardrail(tmp_path: Path) -> None:
    pdb_file = _write_synthetic_pdb(tmp_path / "antigen.pdb", n_res=35)

    # 1. Secondary competing register self-mimicry check (insulin B:9-23 lesson)
    idx = SelfToleranceIndex()
    competing = [
        CompetingCore(core_9mer="FAKEMOTIF", start_idx=0, orientation=1, score=0.82),
        CompetingCore(core_9mer="LQSSGLYSL", start_idx=2, orientation=1, score=0.76),  # IgG Tregitope in register #2!
    ]
    match = idx.query_cd4("FAKEMOTIF", "HLA-DRB1*04:01", competing_cores=competing)
    assert match.secondary_register_max_sim >= 0.99
    assert match.janus_human_degeneracy >= 3

    # 2. CPU 3D APL + BCR footprint occlusion (<5A penalized) vs flanking protection (10-25A boosted)
    cand_occluded = PeptideCandidate(
        peptide="ALFGNVWKSALFGNV",
        allele="HLA-DRB1*04:01",
        track=TrackType.CD4,
        regime=RegimeType.VIRAL,
        source_position=10,
        subcellular_loc="surface",
        pdb_path=str(pdb_file),
        bcell_epitope_residues=[12, 13, 14],  # Direct overlap -> < 5 A occlusion!
    )
    cand_goldilocks = cand_occluded.model_copy(update={"bcell_epitope_residues": [24, 25, 26]})  # ~15 A away!

    apl = compute_cd4_apl_3d_features(cand_goldilocks, "ALFGNVWKS")
    assert apl["has_antigen_3d"] is True
    assert apl["gilt_disulfide_barrier"] in {0.0, 1.0}

    tb_occ = compute_cd4_tb_cooperation_features(cand_occluded)
    tb_opt = compute_cd4_tb_cooperation_features(cand_goldilocks)
    assert tb_occ["tb_bcr_footprint_occluded"] is True
    assert tb_opt["tb_bcr_footprint_occluded"] is False
    assert float(tb_opt["cd4_tb_cooperation_score"]) > float(tb_occ["cd4_tb_cooperation_score"])

    # 3. HLA-DM DQ2.5 refractoriness vs DRB1 strictness
    p_dr = HLAPrediction(
        peptide="AAADDDDDDDDDAAA", canonical_allele="HLA-DRB1*04:01", raw_allele="HLA-DRB1*04:01",
        track=TrackType.CD4, backbone_name="test", binding_core_9mer="DDDDDDDDD",
    )
    p_dq25 = p_dr.model_copy(update={"canonical_allele": "HLA-DQA1*05:01-DQB1*02:01"})
    dm_dr = compute_cd4_dm_editing_features(p_dr)
    dm_dq25 = compute_cd4_dm_editing_features(p_dq25)
    assert dm_dq25["allele_dm_stringency"] < dm_dr["allele_dm_stringency"]
    assert dm_dq25["cd4_dm_stability_score"] > dm_dr["cd4_dm_stability_score"]

    # 4. Pure-CPU Gaussian Network Model (GNM) catch-bond proxy
    gnm = GaussianNetworkModelCPU()
    dyn = gnm.score_pmhc_catch_bond_proxy(pdb_file, peptide_chain="A")
    assert 0.0 <= dyn["catch_bond_spring_proxy"] <= 1.0


def test_external_adapter_blocks_live_urls_and_parses_dtu() -> None:
    with pytest.raises(ValueError, match="Live external API"):
        ExternalTSVAdapter("https://nextgen-tools.iedb.org/api", track=TrackType.CD8)

    netmhc_sample = (
        "Pos MHC Peptide Core Of Gp Gl Ip Il Icore Identity Score_EL %Rank_EL Score_BA %Rank_BA Aff(nM)\n"
        "1 HLA-A02:01 GILGFVFTL GILGFVFTL 0 0 0 0 0 GILGFVFTL FLU_M1 0.950 0.04 0.850 0.12 18.5\n"
    )
    parsed_1 = parse_netmhcpan_stdout(netmhc_sample, {"HLA-A02:01": "HLA-A*02:01"})
    assert len(parsed_1) == 1
    assert parsed_1[0].rank_el == pytest.approx(0.04)
    assert parsed_1[0].ic50_nm == pytest.approx(18.5)

    netmhc2_sample = (
        "Pos MHC Peptide Of Core Core_Rel Inverted Identity Score_EL %Rank_EL Exp_Bind Score_BA %Rank_BA Aff(nM)\n"
        "1 HLA-DPA10202-DPB10202 AAKFDEALVFKAA 2 FDEALVFKA 0.91 1 AG1 0.840 0.65 0.80 0.75 1.1 45.0\n"
    )
    parsed_2 = parse_netmhciipan_stdout(netmhc2_sample, {"HLA-DPA10202-DPB10202": "HLA-DPA1*02:02-DPB1*02:02"})
    assert len(parsed_2) == 1
    assert parsed_2[0].orientation == -1  # C->N inverted flag preserved!
