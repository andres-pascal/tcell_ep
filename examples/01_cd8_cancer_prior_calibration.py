#!/usr/bin/env python3
"""Example 01: Rank-Preserving Clinical Prior-Shift Calibration & Mondrian UQ Audit (CD8+ Cancer).

Demonstrates Differentiators #1 & #2 of `tcell-approach v7.2.1`:
  - Offline `--hla-table` ingestion (`examples/precomputed_hla_cd8.tsv`) with zero DTU binary dependencies.
  - Frozen leak-purged `v7.2-manuscript` CD8+ Stage-2 bundle (`11` biophysical features).
  - Exact rank invariance across target priors pi in {0.02, 0.05, 0.20, 0.50} (B2: soft_gate before Bayes shift).
  - Explicit separation of unshifted Mondrian conformal flags (`conformal_include_zero/one/abstain`)
    from heuristic uncertainty bounds `[p_pop_low, p_pop_high]` (B3) and clinical safety vetoes (`p_cal_before_safety_veto`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tcell_approach.adapters import ExternalTSVAdapter
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType
from tcell_approach.tracks.cd8 import CD8TrackPipeline
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_TSV = ROOT / "examples" / "cancer_cd8.tsv"
HLA_TABLE_TSV = ROOT / "examples" / "precomputed_hla_cd8.tsv"
BUNDLE_PATH = ROOT / "data" / "benchmark_h2h" / "models_v7_2" / "cd8_pruned_v7_2_manuscript_le2023.joblib"


def load_cancer_candidates(path: Path) -> list[PeptideCandidate]:
    df = pd.read_csv(path, sep="\t")
    out: list[PeptideCandidate] = []
    for row in df.to_dict(orient="records"):
        out.append(
            PeptideCandidate(
                peptide=str(row["peptide"]),
                wt_peptide=str(row["wt_peptide"]) if pd.notna(row.get("wt_peptide")) else None,
                allele=str(row["allele"]),
                track=TrackType.CD8,
                regime=RegimeType.CANCER,
                source_protein_id=str(row["source_protein_id"]),
                tpm=float(row["tpm"]),
                vaf=float(row["vaf"]),
                ccf=float(row["ccf"]),
                hla_loh_lost=str(row["hla_loh_lost"]).lower() == "true",
                is_oncogene=str(row["is_oncogene"]).lower() == "true",
                protein_half_life_class=str(row["protein_half_life_class"]),
            )
        )
    return out


def main() -> None:
    candidates = load_cancer_candidates(CANDIDATES_TSV)
    adapter = ExternalTSVAdapter(HLA_TABLE_TSV, track=TrackType.CD8)
    pipeline = CD8TrackPipeline(adapters=[adapter], engine_version="v7.2")

    priors = [0.02, 0.05, 0.20, 0.50]
    pre_veto_by_prior: dict[float, np.ndarray] = {}
    summary_rows = []

    for pi in priors:
        preds = pipeline.score_candidates(candidates)
        ctx = HostContext(calibration_prior_mode="regime_clinical", target_prevalence=pi)
        apply_stage2_bundle_inplace(
            preds,
            BUNDLE_PATH,
            TrackType.CD8,
            RegimeType.CANCER,
            ctx,
            candidates=candidates,
        )
        pre_veto_by_prior[pi] = np.array(
            [float(p.features["p_cal_before_safety_veto"]) for p in preds], dtype=float
        )
        if pi == 0.05:
            for c, p in zip(candidates, preds):
                summary_rows.append(
                    {
                        "source_protein": c.source_protein_id,
                        "peptide": p.peptide,
                        "p_cal_pre_veto": p.features["p_cal_before_safety_veto"],
                        "p_final_P05": p.p_pop_response,
                        "heuristic_band": f"[{p.p_pop_low:.4f}, {p.p_pop_high:.4f}]",
                        "mondrian_set": (
                            f"{{{','.join([k for k, v in [('0', p.features.get('conformal_include_zero', 0.0)), ('1', p.features.get('conformal_include_one', 0.0))] if v > 0.5])}}}"
                        ),
                        "abstain": bool(p.features.get("conformal_abstain", 0.0) > 0.5),
                        "veto_mult": round(float(p.features.get("hard_veto_multiplier", 1.0)), 4),
                        "flags": ";".join(
                            [f for f in p.diagnostic_flags if not f.startswith(("3D_", "CTX_"))]
                        ) or "CLEAN",
                    }
                )

    print("=== Example 01: CD8+ Clinical Oncology @ Pre-Registered Prior pi = 0.05 ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n=== Prior-Shift Rank Invariance Check (B2: soft_gate strictly before Bayes shift) ===")
    ref = pre_veto_by_prior[0.05]
    for pi in priors:
        arr = pre_veto_by_prior[pi]
        rho = float(spearmanr(ref, arr).statistic)
        print(
            f"  target_prior={pi:.2f} | mean(p_cal_pre_veto)={arr.mean():.5f} "
            f"| Spearman vs pi=0.05: {rho:.6f}"
        )
        assert abs(rho - 1.0) < 1e-9, f"Rank invariance violated at pi={pi}: rho={rho}"
    print("OK: Exact rank preservation verified across all target clinical priors.")


if __name__ == "__main__":
    main()
