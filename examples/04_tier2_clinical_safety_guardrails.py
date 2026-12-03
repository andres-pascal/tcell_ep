#!/usr/bin/env python3
"""Example 04: Tier-2 Deterministic Clinical Safety Guardrails & Metadata Escape Vetoes.

Demonstrates the explicit epistemic boundary of Tier 2 (`Gate G6`):
  - Curated cardiotoxicity/neurotoxicity cross-reactivity guardrails (`MAGE-A3/Titin`, `MAGE-A3/MAGE-A12`).
  - Human IgG Tregitope detection (De Groot et al. 2008) & lightweight MIT offline TCR-face atlas.
  - Metadata-driven tumor immune-escape vetoes (`hla_loh_lost`, `b2m_jak_tap_altered`) cleanly separated
    from upstream presentation/calibration (`p_cal_before_safety_veto` vs final `p_pop_response`).
  - Honest scope: Tier 2 is a deterministic policy guardrail, NOT a de novo structural cross-reactivity
    caller (pair with CrossDome / Expitope 2.0) or genomic WES/RNA-seq LOH caller (pair with NeoDisc).
"""

from __future__ import annotations

import pandas as pd

from tcell_approach.adapters import BuiltInFastPWMAdapter
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType
from tcell_approach.tolerance import (
    SelfToleranceIndex,
    detect_human_igg_tregitope,
    load_real_or_default_self_peptidome,
)
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline


def main() -> None:
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))

    # 1. CD8+ Cancer Guardrail Panel: clean SNV vs HLA-LOH escape vs MAGE-A3/Titin & MAGE-A3/MAGE-A12
    cd8_cases = [
        PeptideCandidate(
            peptide="KLQGWVFTL", wt_peptide="KLQGDVFTL", allele="HLA-A*02:01",
            track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="TP53_CLEAN_SNV",
            tpm=90.0, vaf=0.45, ccf=0.95, hla_loh_lost=False, is_oncogene=True,
        ),
        PeptideCandidate(
            peptide="KLQGWVFTL", wt_peptide="KLQGDVFTL", allele="HLA-A*02:01",
            track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="TP53_HLA_LOH_LOST",
            tpm=90.0, vaf=0.45, ccf=0.95, hla_loh_lost=True, is_oncogene=True,
        ),
        PeptideCandidate(
            peptide="EVDPIGHLY", wt_peptide="EVDPIGHLY", allele="HLA-A*01:01",
            track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="MAGEA3_TITIN_CARDIOTOX",
            tpm=60.0, vaf=0.50, ccf=0.80,
        ),
        PeptideCandidate(
            peptide="KVAELVHFL", wt_peptide="KVAELVHFL", allele="HLA-A*02:01",
            track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="MAGEA3_NEUROTOX",
            tpm=60.0, vaf=0.50, ccf=0.80,
        ),
    ]
    cd8_pipe = CD8TrackPipeline(
        adapters=[BuiltInFastPWMAdapter(TrackType.CD8)],
        self_index=self_index,
        engine_version="v7.2",
    )
    cd8_preds = cd8_pipe.score_candidates(cd8_cases)

    print("=== 1. Tier-2 CD8+ Clinical Safety & Metadata Escape Guardrails ===")
    rows = []
    for c, p in zip(cd8_cases, cd8_preds):
        key_flags = [
            f for f in p.diagnostic_flags
            if not f.startswith(("3D_", "CTX_COMP", "CTX_CROSS", "CTX_DARK", "CTX_HOST", "PTM_"))
        ]
        rows.append(
            {
                "case": c.source_protein_id,
                "peptide": p.peptide,
                "allele": p.canonical_allele,
                "self_sim": round(float(p.features.get("safety_hit_similarity", p.features.get("self_tcr_similarity", 0.0))), 3),
                "hard_veto": round(float(p.features.get("hard_veto_multiplier", 1.0)), 4),
                "p_final": round(float(p.p_pop_response), 5),
                "key_flags": ";".join(key_flags) or "CLEAN",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    # 2. CD4+ IgG Tregitope Guardrail vs Foreign Helper Epitope
    cd4_cases = [
        PeptideCandidate(
            peptide="PAVLQSSGLYSLSSV", allele="HLA-DRB1*04:01",
            track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="IGG_TREGITOPE_167",
        ),
        PeptideCandidate(
            peptide="QYIKANSKFIGITEL", allele="HLA-DRB1*04:01",
            track=TrackType.CD4, regime=RegimeType.VIRAL, source_protein_id="TT_P2_HELPER",
        ),
    ]
    ctx = HostContext(cd4_mode="allele_restricted")
    cd4_pipe = CD4TrackPipeline(
        adapters=[BuiltInFastPWMAdapter(TrackType.CD4)],
        self_index=self_index,
        host_context=ctx,
        engine_version="v7.2",
    )
    cd4_preds = cd4_pipe.score_candidates(cd4_cases, host_context=ctx)

    print("\n=== 2. Tier-2 CD4+ IgG Tregitope Detection (De Groot 2008) ===")
    for c, p in zip(cd4_cases, cd4_preds):
        treg_hit = detect_human_igg_tregitope(c.peptide)
        print(
            f"  {c.source_protein_id:20s} | {c.peptide} | igg_match={treg_hit} "
            f"| p_treg_risk={p.p_treg_risk:.3f} | p_teff={p.p_teff:.4f} | flags={p.diagnostic_flags}"
        )


if __name__ == "__main__":
    main()
