#!/usr/bin/env python3
"""Example 03: Unified Dual-Track (CD8+ + CD4+) Vaccine Design, Tier-3 Abstention & Portfolio Optimization.

Demonstrates:
  - Unified `DualTrackImmunogenicityEngine` scoring both MHC-I (`CD8+`) and MHC-II (`CD4+`) tracks.
  - Explicit Tier-3 Epistemic Hygiene (`Gate M4`): Step-3 memory fate abstains (`100%`) when antigen
    kinetics and delivery route are unobserved, and activates read-only co-licensing hypotheses only
    when host vaccination context is explicitly provided (never altering Step-1/2 scores!).
  - Submodular dual-track portfolio selection & string-of-beads construct optimization.
"""

from __future__ import annotations

from pathlib import Path

from tcell_approach.portfolio import optimize_dual_memory_portfolio, optimize_dual_track_concatenation
from tcell_approach.schemas import (
    AntigenKinetics,
    DeliveryTissueRoute,
    HostContext,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tracks import DualTrackImmunogenicityEngine

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # Co-located CD8+ and CD4+ viral candidates sharing a physical vaccine antigen ("SARS2_S")
    cd8_candidates = [
        PeptideCandidate(
            peptide="YLQPRTFLL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL,
            source_protein_id="SARS2_S", tpm=120.0, kinetic_phase="L",
        ),
        PeptideCandidate(
            peptide="SPRWYFYYL", allele="HLA-B*07:02", track=TrackType.CD8, regime=RegimeType.VIRAL,
            source_protein_id="SARS2_N", tpm=220.0, kinetic_phase="E",
        ),
        PeptideCandidate(
            peptide="GILGFVFTL", allele="HLA-A*02:01", track=TrackType.CD8, regime=RegimeType.VIRAL,
            source_protein_id="FLU_M1", tpm=140.0, kinetic_phase="IE",
        ),
    ]
    cd4_candidates = [
        PeptideCandidate(
            peptide="AAFWYQKMWIKALAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.VIRAL,
            source_protein_id="SARS2_S", subcellular_loc="surface",
        ),
        PeptideCandidate(
            peptide="QYIKANSKFIGITEL", allele="HLA-DRB1*04:01", track=TrackType.CD4, regime=RegimeType.VIRAL,
            source_protein_id="SARS2_N", subcellular_loc="cytosolic",
        ),
    ]

    engine = DualTrackImmunogenicityEngine(use_fallback_only=True, engine_version="v7.2")

    # 1. Tier-3 Epistemic Abstention Check: unknown kinetics/delivery -> memory module MUST abstain
    ctx_unknown = HostContext(
        antigen_kinetics=AntigenKinetics.UNKNOWN,
        delivery_route=DeliveryTissueRoute.UNKNOWN,
    )
    res_abstain = engine.score_dual(cd8_candidates, cd4_candidates, regime=RegimeType.VIRAL, host_context=ctx_unknown)
    print("=== 1. Tier-3 Memory Fate under UNKNOWN Context (Gate M4 Abstention) ===")
    for p in res_abstain["cd8_predictions"]:
        mf = p.memory_fate
        print(f"  {p.peptide} ({p.canonical_allele}) | p_pop={p.p_pop_response:.4f} | flags={mf.memory_diagnostic_flags}")
        assert "CTX_MEMORY_KINETICS_UNOBSERVED" in mf.memory_diagnostic_flags
        assert "CTX_MEMORY_ROUTE_UNOBSERVED" in mf.memory_diagnostic_flags

    # 2. Prime-boost intramuscular vaccination context -> read-only cDC1 co-licensing hypotheses
    ctx_vax = HostContext(
        antigen_kinetics=AntigenKinetics.PRIME_BOOST_VACCINE,
        delivery_route=DeliveryTissueRoute.SYSTEMIC_IM,
        prime_boost_doses=2,
    )
    res_vax = engine.score_dual(
        cd8_candidates, cd4_candidates, regime=RegimeType.VIRAL, host_context=ctx_vax, linkage_mode="same_antigen"
    )
    print("\n=== 2. Dual-Track Prime-Boost Vaccine Context (Read-Only Step-3 Co-Licensing) ===")
    for p_unk, p_vax in zip(res_abstain["cd8_predictions"], res_vax["cd8_predictions"]):
        # Gate G7 / Read-only invariant: Step-3 context MUST NEVER alter Step-2 p_pop_response
        assert p_unk.p_pop_response == p_vax.p_pop_response
        mf = p_vax.memory_fate
        print(
            f"  {p_vax.peptide} ({p_vax.canonical_allele}) | p_pop={p_vax.p_pop_response:.4f} "
            f"| linked_group={mf.linked_antigen_group_id} | cd4_help={mf.cd4_help_licensing_score:.3f} "
            f"| p_durable={mf.p_memory_durable:.3f} | fate={mf.dominant_memory_fate}"
        )

    # 3. Submodular Dual-Track Portfolio & String-of-Beads Optimization
    portfolio = optimize_dual_memory_portfolio(
        res_vax["cd8_predictions"],
        res_vax["cd4_predictions"],
        portfolio_size=4,
        k_target=1,
        portfolio_objective="memory_durable",
        min_cd4_helpers=1,
        min_cd8_ctls=2,
    )
    sel_cd8 = [p for p in portfolio.selected_candidates if p.track == TrackType.CD8]
    sel_cd4 = [p for p in portfolio.selected_candidates if p.track == TrackType.CD4]
    construct_seq, junc_risk, _meta = optimize_dual_track_concatenation(
        cd8_epitopes=[p.peptide for p in sel_cd8],
        cd4_epitopes=[p.peptide for p in sel_cd4],
        cd8_alleles=[p.canonical_allele for p in sel_cd8],
        cd4_alleles=[p.canonical_allele for p in sel_cd4],
    )
    print("\n=== 3. Dual-Track Portfolio & String-of-Beads Construct ===")
    print(f"  Selected epitopes ({len(portfolio.selected_candidates)}): {[p.peptide for p in portfolio.selected_candidates]}")
    print(f"  Co-licensed CD8 fraction: {portfolio.co_licensed_cd8_fraction:.2f} | Expected durable hits: {portfolio.expected_durable_memory_count:.2f}")
    print(f"  Construct length: {len(construct_seq)} aa | Junction risk: {junc_risk:.4f}")
    print(f"  Construct sequence: {construct_seq}")


if __name__ == "__main__":
    main()
