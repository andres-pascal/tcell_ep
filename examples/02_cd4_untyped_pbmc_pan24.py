#!/usr/bin/env python3
"""Example 02: Defensive Untyped-PBMC CD4+ Routing (`Pan-24` Direct Bypass, B1).

Demonstrates Differentiator #4 of `tcell-approach v7.2.1`:
  - Native acceptance of untyped PBMC HLA-II tokens (`HLA-II-PROMISCUOUS`, `HLA-II`).
  - Direct bypass to `Pan-24 DR/DP/DQ` stoichiometry-weighted Noisy-OR promiscuity & entropy.
  - Strict zeroing of placeholder dummy-allele `cd4_dm_stability_score` and `cd4_register_pfr_score`
    (preventing the spurious dummy-allele leakage exposed in B1 on Suite 11C).
  - Transparent separation of `p_cal_before_safety_veto` from IgG Tregitope safety vetoes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tcell_approach.adapters import BuiltInFastPWMAdapter
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace

ROOT = Path(__file__).resolve().parents[1]
PBMC_TSV = ROOT / "examples" / "pbmc_untyped_cd4.tsv"
CD4_BUNDLE = ROOT / "data" / "benchmark_h2h" / "models_v7_2" / "cd4_pruned_v7_2_manuscript_le2023.joblib"


def main() -> None:
    df = pd.read_csv(PBMC_TSV, sep="\t")
    candidates = [
        PeptideCandidate(
            peptide=str(r["peptide"]),
            allele=str(r["allele"]),
            track=TrackType.CD4,
            regime=RegimeType.VIRAL,
            source_protein_id=str(r["source_protein_id"]),
            subcellular_loc=str(r["subcellular_loc"]),
            kinetic_phase=str(r["kinetic_phase"]),
            flank_n=str(r["flank_n"]),
            flank_c=str(r["flank_c"]),
        )
        for r in df.to_dict(orient="records")
    ]

    ctx = HostContext(cd4_mode="promiscuous_panel", calibration_prior_mode="assay_balanced")
    pipeline = CD4TrackPipeline(
        adapters=[BuiltInFastPWMAdapter(TrackType.CD4)],
        host_context=ctx,
        engine_version="v7.2",
    )
    preds = pipeline.score_candidates(candidates, host_context=ctx)
    info = apply_stage2_bundle_inplace(
        preds, CD4_BUNDLE, TrackType.CD4, RegimeType.VIRAL, ctx, candidates=candidates
    )

    rows = []
    for c, p in zip(candidates, preds):
        dm_contrib = float(p.axis_contributions.get("dm_stability", -1.0))
        reg_contrib = float(p.axis_contributions.get("register_pfr", -1.0))
        # B1 invariant: untyped PBMC mode MUST zero dummy-allele groove axis contributions
        assert dm_contrib == 0.0, f"Expected dummy-allele axis dm_stability == 0.0, got {dm_contrib}"
        assert reg_contrib == 0.0, f"Expected dummy-allele axis register_pfr == 0.0, got {reg_contrib}"
        rows.append(
            {
                "source_protein": c.source_protein_id,
                "input_allele": c.allele,
                "canonical_allele": p.canonical_allele,
                "pan24_prom": round(float(p.features.get("prom_24locus_joint_score", 0.0)), 4),
                "pan24_entropy": round(float(p.features.get("prom_24locus_entropy", 0.0)), 4),
                "p_treg_risk": round(float(p.p_treg_risk or 0.0), 4),
                "p_cal_pre_veto": p.features.get("p_cal_before_safety_veto"),
                "p_final_teff": p.p_teff,
                "bypass_active": bool(p.features.get("v71_pbmc_direct_bypass", 0.0) > 0.5),
            }
        )

    print(f"=== Example 02: CD4+ Untyped PBMC Direct Pan-24 Routing (mode={info['mode']}) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("OK: B1 verified (dummy-allele dm_stability == 0.0 & register_pfr == 0.0 on 100% of rows).")


if __name__ == "__main__":
    main()
