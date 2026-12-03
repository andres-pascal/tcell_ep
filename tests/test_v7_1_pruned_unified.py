"""Verification suite for v7.1 Minimalist Pruned (-78% noise) + Unified Engine & 3 Silent Bug Fixes.

Covers:
  - Bug Fix 1: `MemoryFateModel` reads `core_cb_contacts` exported by `apl_3d.py`
  - Bug Fix 2: `v7.1` CD8+ gates bare-sequence `processing` to `0.0` when flanks absent
  - Bug Fix 3: `v7.1` CD4+ skips redundant MixMHC2pred 7-DR & uses direct 50/50 Pan24_Joint in PBMC mode
  - Bug Fix 4: `.joblib` (`v6_hybrid` / `v7_1_pruned`) executes unified PBMC direct bypass (`v71_pbmc_direct_bypass`)
  - Feature Hygiene: Frozen `v7.1` pruned bundles contain ZERO cancer-only WT/DAI covariates and ZERO falsified H1-H4 cols
  - Sacred Gate G6 on `v7.1` (`Suite 5B` 22/22 recall & 0/18 FA WITH and WITHOUT IgG regex, Stage-1 AND Stage-2!)
  - End-to-end CLI `--engine-version v7.1` & `DualTrackImmunogenicityEngine`
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from tcell_approach.cli import main as cli_main
from tcell_approach.models.memory_fate import MemoryFateModel
from tcell_approach.schemas import (
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tracks import DualTrackImmunogenicityEngine
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace


def test_v7_1_bug_fixes_core_cb_contacts_bare_proc_and_pbmc_5050() -> None:
    """Verify core_cb_contacts fix, bare-sequence processing gating, and balanced 50/50 Pan24 PBMC direct mode."""
    # 1. MemoryFateModel reads `core_cb_contacts` (not just legacy `apl_cb_contacts`)
    mem = MemoryFateModel()
    c4 = PeptideCandidate(peptide="PKYVKQNTLKLAT", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL)
    base_pred = IntegrativePrediction(
        peptide="PKYVKQNTLKLAT", canonical_allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL,
        status="OK", p_presentation=0.80, p_pop_response=0.60, p_teff=0.60, p_pop_low=0.4, p_pop_high=0.8,
        aleatoric_variance=0.24, epistemic_uncertainty=0.10,
    )
    p_buried = base_pred.model_copy(update={"features": {"core_cb_contacts": 14.0}})
    p_exposed = base_pred.model_copy(update={"features": {"core_cb_contacts": 2.0}})
    mf_buried = mem.predict_memory_fate(c4, p_buried)
    mf_exposed = mem.predict_memory_fate(c4, p_exposed)
    assert mf_buried.p_memory_durable > mf_exposed.p_memory_durable

    # 2. CD8+ v7.1 gates bare-sequence processing to 0.0 unless native flanks exist
    hp8 = HLAPrediction(
        peptide="GILGFVFTL", canonical_allele="HLA-A*02:01", raw_allele="HLA-A*02:01",
        track=TrackType.CD8, backbone_name="test", rank_el=0.05, rank_ba=0.10, stability_t_half_h=8.0, rank_stab=0.4,
    )
    c_bare = PeptideCandidate(peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL)
    c_flank = c_bare.model_copy(update={"flank_n": "ALR", "flank_c": "KGA"})
    pipe8 = CD8TrackPipeline(engine_version="v7.1", auto_reconstruct_wt=False)
    pr_bare, pr_flank = pipe8.score_candidates([c_bare, c_flank], precomputed_hla={("GILGFVFTL", "HLA-A*02:01"): hp8})
    assert pr_bare.axis_contributions["processing"] == 0.0
    assert pr_flank.axis_contributions["processing"] != 0.0

    # 3. CD4+ v7.1 PBMC direct uses 50/50 Pan24_Joint (NOT 70/30 BA skew) and zeros dummy-allele DM/register
    hp4 = HLAPrediction(
        peptide="PKYVKQNTLKLATAA", canonical_allele="HLA-DRB1*01:01", raw_allele="HLA-DRB1*01:01",
        track=TrackType.CD4, backbone_name="test", rank_el=4.0, rank_ba=1.0, binding_core_9mer="YVKQNTLKL", core_start_idx=2,
    )
    c_pbmc = PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL)
    ctx_p = HostContext(cd4_mode="promiscuous_panel")
    pipe4 = CD4TrackPipeline(host_context=ctx_p, use_mixmhc2pred_for_promiscuity=False, engine_version="v7.1")
    pr4 = pipe4.score_candidates(
        [c_pbmc],
        precomputed_hla={("PKYVKQNTLKLATAA", "HLA-DRB1*01:01"): hp4},
        precomputed_promiscuity_v6={
            "PKYVKQNTLKLATAA": {
                "prom_24locus_el_score": 0.40,
                "prom_24locus_ba_score": 0.90,
                "prom_24locus_joint_score": 0.60,
                "prom_dr_score": 0.70,
                "prom_dp_score": 0.40,
                "prom_dq_score": 0.30,
                "prom_dp_dq_max_score": 0.40,
                "prom_n_loci_bound": 2.0,
                "prom_24locus_entropy": 0.75,
                "prom_24locus_min_rank_el": 2.5,
                "prom_24locus_min_rank_ba": 0.8,
                "prom_24locus_core_post_probs": {"YVKQNTLKL": 0.80},
            }
        },
    )[0]
    assert pr4.axis_contributions["dm_stability"] == 0.0
    assert pr4.axis_contributions["register_pfr"] == 0.0
    # phi_pres should match prom_24locus_joint_score (0.60 -> 0.60/0.40 = 1.50), NOT 70/30 BA (0.75 -> 3.0)!
    assert abs(pr4.features["phi_pres"] - 1.50) < 0.02


def test_v7_1_gate_g6_safety_invariance_stage1_and_stage2() -> None:
    """Sacred Gate G6 on CD4+ v7.1: Suite 5B 22/22 recall & 0/18 FA WITH and WITHOUT IgG regex."""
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
    b4_p = Path("data/benchmark_h2h/models_v7_1/cd4_pruned_v7_1_le2023.joblib")
    for use_rx in (True, False):
        p71 = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False, engine_version="v7.1")
        p71.enable_igg_regex = use_rx
        preds = p71.score_candidates(cands5b)
        if b4_p.exists():
            apply_stage2_bundle_inplace(preds, b4_p, TrackType.CD4, RegimeType.VIRAL, HostContext())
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
        assert tp == 22, f"Gate G6 CD4 v7.1 recall failed (regex={use_rx}): {tp}/22"
        assert fp == 0, f"Gate G6 CD4 v7.1 false alarms (regex={use_rx}): {fp}/18"


def test_v7_1_pruned_bundle_hygiene_pbmc_bypass_and_cli(tmp_path: Path) -> None:
    """Verify frozen v7.1 bundles enforce -78% feature pruning, PBMC direct bypass, and CLI end-to-end."""
    b8_p = Path("data/benchmark_h2h/models_v7_1/cd8_pruned_v7_1_le2023.joblib")
    b4_p = Path("data/benchmark_h2h/models_v7_1/cd4_pruned_v7_1_le2023.joblib")
    if b8_p.exists():
        b8 = joblib.load(b8_p)
        banned_cd8 = {
            "dai_escape_score", "dai_log10", "esm2_has_wt_pair", "esm2_mut_site_l2",
            "is_anchor_mutation", "cd8_stability_score", "proteasome_cleavage",
        }
        assert not banned_cd8.intersection(b8["feature_cols"])
        assert len(b8["anchor_cols"]) == 3
        assert len(b8["residual_cols"]) == 9
    if b4_p.exists():
        b4 = joblib.load(b4_p)
        banned_cd4 = {
            "ba_rescue_excess", "pfr_n_len", "pfr_c_len", "gilt_disulfide_barrier",
            "register_entropy_norm", "eco_tonic_neighbor_density", "esm2_has_wt_pair",
        }
        assert not banned_cd4.intersection(b4["feature_cols"])
        assert len(b4["anchor_cols"]) == 3
        assert len(b4["residual_cols"]) == 10

        # Verify unified PBMC direct bypass fires on `.joblib` bundle!
        ctx_p = HostContext(cd4_mode="promiscuous_panel")
        p71 = CD4TrackPipeline(host_context=ctx_p, use_mixmhc2pred_for_promiscuity=False, engine_version="v7.1")
        c4 = [PeptideCandidate(peptide="PKYVKQNTLKLATAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL)]
        preds4 = p71.score_candidates(c4)
        info = apply_stage2_bundle_inplace(preds4, b4_p, TrackType.CD4, RegimeType.VIRAL, ctx_p)
        assert info["mode"] == "pbmc_direct_bypass"
        assert preds4[0].features.get("v71_pbmc_direct_bypass") == 1.0

    # End-to-end CLI with --engine-version v7.1 + DualTrackImmunogenicityEngine auto-detection
    in_tsv = tmp_path / "cd8_v71.tsv"
    pd.DataFrame([
        {"peptide": "KLVVVGADGV", "allele": "HLA-A*02:01", "source_protein_id": "KRAS"},
        {"peptide": "GILGFVFTL", "allele": "HLA-A*02:01", "source_protein_id": "FLU_M1"},
    ]).to_csv(in_tsv, sep="\t", index=False)
    out_dir = tmp_path / "out_v71"
    cli_args = [
        "run", "--track", "cd8", "--regime", "cancer", "--engine-version", "v7.1",
        "--input", str(in_tsv), "--output-dir", str(out_dir), "--use-fallback-only",
    ]
    if b8_p.exists():
        cli_args.extend(["--residual-model", str(b8_p)])
    cli_main(cli_args)
    df_out = pd.read_csv(out_dir / "predictions.tsv", sep="\t")
    assert len(df_out) == 2 and (df_out["status"] == "OK").all()

    if b8_p.exists() and b4_p.exists():
        eng = DualTrackImmunogenicityEngine(
            use_fallback_only=True,
            cd8_residual_model_path=b8_p,
            cd4_residual_model_path=b4_p,
            engine_version="auto",
        )
        assert eng.cd8_pipeline.engine_version == "v7.1"
        assert eng.cd4_pipeline.engine_version == "v7.1"
