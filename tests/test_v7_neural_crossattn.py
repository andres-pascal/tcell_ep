"""Comprehensive verification suite for v7.0 Deep Cross-Attention pMHC-TCR + BA-Primary Architecture.

Covers:
  - Official 34-aa IMGT/DTU MHC-I & MHC-II binding-groove pseudosequence atlas (`A/B/C/DR/DQ/DP`)
  - Exact CD8+ anchor/TCR-bulge/mutation roles & CD4+ 13-slot register alignment (incl. inverted HLA-DP!)
  - v7.0 BA-primary presentation gates (CD8+ 50/50 BA+EL + MS-dropout protection; CD4+ 60/40 & 70/30 autoimmune)
  - Direct Pan24-BA PBMC mode (zeroing dummy-allele DM/register noise in `promiscuous_panel`)
  - Sacred Gate G6 safety invariance on CD4+ v7.0 (`Suite 5B` 22/22 recall, 0/18 FA WITH & WITHOUT IgG regex!)
  - Frozen `ESM-2 35M` residue embeddings + exact `KRAS G12D` MT-vs-WT structural perturbation (`Delta_h_ESM2`)
  - End-to-end `v7.0` GPU Cross-Attention `.pt` ensemble inference via `DualTrackImmunogenicityEngine` & CLI
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcell_approach.adapters import ESM2GPUResidueEmbedder
from tcell_approach.cli import main as cli_main
from tcell_approach.models import (
    presentation_rank_to_prob_v6_cd4,
    presentation_rank_to_prob_v7_cd4,
    presentation_rank_to_prob_v7_cd8,
)
from tcell_approach.provenance import (
    ROLE_ANCHOR_PRIMARY,
    ROLE_MUTATED_ANCHOR,
    ROLE_MUTATED_TCR,
    ROLE_PAD,
    ROLE_TCR_FACING,
    build_cd4_aligned_13mer_window,
    build_cd8_structural_roles,
    get_mhc_groove_pseudosequence,
)
from tcell_approach.schemas import (
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tracks import DualTrackImmunogenicityEngine
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline


def test_v7_mhc_pseudosequence_and_structural_roles() -> None:
    """Verify official 34-aa MHC-I/II groove pseudosequences and exact structural role tensors."""
    # Class I (A, B, C)
    ps_a02 = get_mhc_groove_pseudosequence("HLA-A*02:01", track="cd8")
    ps_b07 = get_mhc_groove_pseudosequence("HLA-B*07:02", track="cd8")
    ps_c07 = get_mhc_groove_pseudosequence("HLA-C*07:02", track="cd8")
    for ps in (ps_a02, ps_b07, ps_c07):
        assert len(ps) == 34 and ps.isalpha()
    assert len({ps_a02, ps_b07, ps_c07}) == 3

    # Class II (DR, DQ, DP)
    ps_dr01 = get_mhc_groove_pseudosequence("HLA-DRB1*01:01", track="cd4")
    ps_dq25 = get_mhc_groove_pseudosequence("HLA-DQA1*05:01-DQB1*02:01", track="cd4")
    ps_dp04 = get_mhc_groove_pseudosequence("HLA-DPA1*01:03-DPB1*04:01", track="cd4")
    for ps in (ps_dr01, ps_dq25, ps_dp04):
        assert len(ps) == 34 and ps.isalpha()
    assert len({ps_dr01, ps_dq25, ps_dp04}) == 3

    # CD8+ roles: KRAS G12D mutation at P8 (idx 7) -> ROLE_MUTATED_TCR; anchor mutation at P2 -> ROLE_MUTATED_ANCHOR
    roles_tcr, mask_tcr = build_cd8_structural_roles("KLVVVGADGV", wt_peptide="KLVVVGAGGV")
    assert sum(mask_tcr) == 10
    assert roles_tcr[1] == ROLE_ANCHOR_PRIMARY
    assert roles_tcr[9] == ROLE_ANCHOR_PRIMARY
    assert roles_tcr[7] == ROLE_MUTATED_TCR
    assert roles_tcr[10] == ROLE_PAD

    roles_anc, _ = build_cd8_structural_roles("KMVVVGAGGV", wt_peptide="KLVVVGAGGV")
    assert roles_anc[1] == ROLE_MUTATED_ANCHOR

    # CD4+ 13-slot register alignment (normal N->C vs inverted C->N HLA-DP!)
    src_n, roles_n, mask_n = build_cd4_aligned_13mer_window("AAPKYVKQNTLKLAT", core_start_idx=3, orientation=1)
    assert src_n[2] == 3  # P1 slot -> idx 3 ('K')
    assert src_n[10] == 11  # P9 slot -> idx 11 ('K')
    assert roles_n[2] == ROLE_ANCHOR_PRIMARY and roles_n[5] == ROLE_ANCHOR_PRIMARY
    assert roles_n[3] == ROLE_TCR_FACING and sum(mask_n) == 13

    src_inv, roles_inv, _ = build_cd4_aligned_13mer_window("AAPKYVKQNTLKLAT", core_start_idx=3, orientation=-1)
    assert src_inv[2] == 11  # Inverted: P1 slot maps to core_start + 8!
    assert src_inv[10] == 3  # Inverted: P9 slot maps to core_start + 0!
    assert roles_inv[2] == ROLE_ANCHOR_PRIMARY


def test_v7_ba_primary_biophysics_and_direct_pan24_pbmc() -> None:
    """Verify v7.0 BA-primary gates (CD8 & CD4) and Direct Pan24-BA PBMC mode (zero dummy-allele noise)."""
    # 1. CD8+ v7 protects strong thermodynamic BA binders when MS-EL drops out
    p_el_drop, z_el_drop = presentation_rank_to_prob_v7_cd8(rank_el=12.0, rank_ba=0.30)
    p_both_weak, z_both_weak = presentation_rank_to_prob_v7_cd8(rank_el=12.0, rank_ba=12.0)
    assert p_el_drop > p_both_weak + 0.30
    assert z_el_drop > z_both_weak + 0.80

    # 2. CD4+ v7 is BA-primary (higher rescue than v6's 70/30 EL-heavy gate when BA >> EL)
    g6 = presentation_rank_to_prob_v6_cd4(rank_el=15.0, rank_ba=0.80, is_autoimmune=False)
    g7 = presentation_rank_to_prob_v7_cd4(rank_el=15.0, rank_ba=0.80, is_autoimmune=False)
    assert g7["p_joint"] > g6["p_joint"] + 0.08
    g7_auto = presentation_rank_to_prob_v7_cd4(rank_el=15.0, rank_ba=0.80, is_autoimmune=True)
    assert g7_auto["p_joint"] >= g7["p_joint"]

    # 3. Direct Pan24-BA PBMC mode zeros out dummy-allele dm_stability & register_pfr noise!
    cand = PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL)
    hp = HLAPrediction(
        peptide="PKYVKQNTLKLATAA", canonical_allele="HLA-DRB1*01:01", raw_allele="HLA-DRB1*01:01",
        track=TrackType.CD4, backbone_name="test", rank_el=4.0, rank_ba=1.0, binding_core_9mer="YVKQNTLKL", core_start_idx=2,
    )
    pipe_pbmc = CD4TrackPipeline(
        host_context=HostContext(cd4_mode="promiscuous_panel"),
        use_mixmhc2pred_for_promiscuity=False,
        engine_version="v7",
    )
    pred_pbmc = pipe_pbmc.score_candidates(
        [cand],
        precomputed_hla={("PKYVKQNTLKLATAA", "HLA-DRB1*01:01"): hp},
        precomputed_promiscuity_v6={
            "PKYVKQNTLKLATAA": {
                "prom_24locus_el_score": 0.40,
                "prom_24locus_ba_score": 0.90,
                "prom_24locus_joint_score": 0.65,
                "prom_dr_score": 0.85,
                "prom_dp_score": 0.50,
                "prom_dq_score": 0.40,
                "prom_dp_dq_max_score": 0.50,
                "prom_n_loci_bound": 3.0,
                "prom_24locus_entropy": 0.80,
                "prom_24locus_min_rank_el": 2.0,
                "prom_24locus_min_rank_ba": 0.5,
                "prom_24locus_core_post_probs": {"YVKQNTLKL": 0.85},
            }
        },
    )[0]
    assert pred_pbmc.axis_contributions["dm_stability"] == 0.0
    assert pred_pbmc.axis_contributions["register_pfr"] == 0.0
    assert abs(pred_pbmc.features["prom_24locus_v7_ba_primary"] - 0.75) < 1e-3


def test_v7_gate_g6_safety_invariance_with_and_without_regex() -> None:
    """Sacred Gate G6 on CD4+ v7.0: Suite 5B 22/22 recall & 0/18 FA WITH and WITHOUT IgG regex."""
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
        p7 = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False, engine_version="v7")
        p7.enable_igg_regex = use_rx
        preds = p7.score_candidates(cands5b)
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
        assert tp == 22, f"Gate G6 CD4 v7 recall failed (regex={use_rx}): {tp}/22"
        assert fp == 0, f"Gate G6 CD4 v7 false alarms (regex={use_rx}): {fp}/18"


def test_v7_esm2_perturbation_and_cli_integration(tmp_path: Path) -> None:
    """Verify ESM-2 35M KRAS G12D MT-vs-WT perturbation and end-to-end v7 CLI (+ frozen .pt models if present)."""
    emb = ESM2GPUResidueEmbedder()
    reqs = [
        ("KLVVVGADGV", "MTEY", "KSAL"),
        ("KLVVVGAGGV", "MTEY", "KSAL"),
    ]
    out_e = emb.extract_batch(reqs, use_gpu=True)
    k_mt = emb.make_key("KLVVVGADGV", "MTEY", "KSAL")
    k_wt = emb.make_key("KLVVVGAGGV", "MTEY", "KSAL")
    if k_mt in out_e and k_wt in out_e:
        assert out_e[k_mt].shape == (10, 480)
        pert = emb.compute_mt_wt_perturbation(out_e[k_mt], out_e[k_wt], "KLVVVGADGV", "KLVVVGAGGV")
        assert pert["esm2_has_wt_pair"] == 1.0
        assert pert["esm2_mut_site_l2"] > 1.0
        assert pert["esm2_tcr_face_shift_l2"] > 0.5

    # End-to-end CLI with --engine-version v7 (+ frozen .pt bundle if trained!)
    in_tsv = tmp_path / "cd8_v7.tsv"
    pd.DataFrame(
        [
            {"peptide": "KLVVVGADGV", "allele": "HLA-A*02:01", "wt_peptide": "KLVVVGAGGV", "source_protein_id": "KRAS"},
            {"peptide": "GILGFVFTL", "allele": "HLA-A*02:01", "source_protein_id": "FLU_M1"},
        ]
    ).to_csv(in_tsv, sep="\t", index=False)
    out_dir = tmp_path / "out_v7"
    cli_args = [
        "run", "--track", "cd8", "--regime", "cancer", "--engine-version", "v7",
        "--input", str(in_tsv), "--output-dir", str(out_dir), "--use-fallback-only",
    ]
    pt8 = Path("data/benchmark_h2h/models_v7/cd8_pmhc_crossattn_v7_le2023.pt")
    if pt8.exists() and pt8.with_suffix(".meta.json").exists():
        cli_args.extend(["--residual-model", str(pt8)])
    cli_main(cli_args)
    df_out = pd.read_csv(out_dir / "predictions.tsv", sep="\t")
    assert len(df_out) == 2
    assert (df_out["status"] == "OK").all()
    if pt8.exists():
        assert "v7_raw_rank_z" in df_out.columns
        assert "v7_top_attn_pos" in df_out.columns
        assert float(df_out.loc[df_out["peptide"] == "KLVVVGADGV", "esm2_mut_site_l2"].iloc[0]) > 1.0

    # Also test DualTrackImmunogenicityEngine auto-detection with frozen CD4+ .pt if present
    pt4 = Path("data/benchmark_h2h/models_v7/cd4_pmhc_crossattn_v7_le2023.pt")
    if pt8.exists() and pt4.exists():
        eng = DualTrackImmunogenicityEngine(
            use_fallback_only=True,
            cd8_residual_model_path=pt8,
            cd4_residual_model_path=pt4,
            engine_version="auto",
        )
        assert eng.cd8_pipeline.engine_version == "v7"
        assert eng.cd4_pipeline.engine_version == "v7"
        c8 = [PeptideCandidate(peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL, source_protein_id="M1")]
        c4 = [PeptideCandidate(peptide="PKYVKQNTLKLAT", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="M1")]
        res = eng.score_dual(c8, c4, RegimeType.VIRAL)
        assert res["cd8_predictions"][0].status == "OK"
        assert res["cd4_predictions"][0].status == "OK"
        assert "v7_raw_rank_z" in res["cd8_predictions"][0].features
        assert "v7_raw_rank_z" in res["cd4_predictions"][0].features
