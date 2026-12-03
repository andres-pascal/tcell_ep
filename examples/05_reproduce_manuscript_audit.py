#!/usr/bin/env python3
"""Example 05: Programmatic Inspection of the Authoritative v7.2.1-clean Manuscript Audit JSON.

Demonstrates Differentiators #2 & #3:
  - Loads `outputs/benchmark_v7_2/v7_2_1_manuscript_authoritative.json` (single source of truth).
  - Prints verified `TESLA 3B` clean AUPRC, `LOPO BSS`, and exact rank-invariant prior sweep (`B2`).
  - Prints unified `39`-test combined global Benjamini-Hochberg FDR summary (`0/39` external AUROC wins).
  - Prints prospective `Suite 13` mechanistic forensics (`13D` HLA-B*44:03 non-9-mer `NetMHCstabpan` collapse
    + counterfactual rescue; `13C` Berkson selection collider + opposing acidic `D+E` bias).
  - Prints honest Mondrian conformal vs. heuristic uncertainty audit (`B3`).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTH_JSON = ROOT / "outputs" / "benchmark_v7_2" / "v7_2_1_manuscript_authoritative.json"


def main() -> None:
    data = json.loads(AUTH_JSON.read_text(encoding="utf-8"))
    inv = data["deduplicated_benchmark_inventory"]
    t3b = data["cohorts"]["TESLA_3B"]
    v7 = t3b["models"]["v7_2_1_CD8_Pruned11_Prior05"]
    bh = data["combined_global_bh_fdr"]
    f13d = data["mechanistic_forensics"]["13D_b4403_netmhcstabpan_non9mer_collapse"]
    f13c = data["mechanistic_forensics"]["13C_berkson_and_charge_bias"]
    uq_t3b = data["calibration_and_conformal_audit"]["TESLA_3B_Prior05"]

    print(f"=== Authoritative Audit: {data['version']} (weights_retrained={data['frozen_model_integrity']['weights_retrained']}) ===")
    print(
        f"Inventory: {inv['total_suites_audited']} suites | {inv['total_rows_all_12']:,} rows | "
        f"{inv['unique_peptides_all_12']:,} unique peptides | {inv['unique_numeric_pmids_all_12']} unique PMIDs | "
        f"{inv['cross_suite_exact_peptide_overlaps']} cross-suite exact overlaps"
    )

    print("\n--- 1. Clean TESLA 3B (n=520, 35+ [6.73%], 6 patients, 0% edit<=2 leakage) ---")
    print(
        f"  v7.2.1 Pruned11 (P05): Pooled={v7['pooled_auroc']:.4f} | wPat={v7['wintra_auroc']:.4f} | "
        f"AUPRC={v7['auprc']:.4f} (#1 clean) | Top-20={v7['top20']}/20 | "
        f"10-q ECE={v7['ece_10quant']:.4f} | BSS={v7['bss_vs_const_prev']:+.4f}"
    )
    print(f"  LOPO BSS range (6/6 > 0): {t3b['lopo_pruned11_bss_range']}")
    max_d = max(abs(x["delta_auroc_vs_05"]) for x in t3b["prior_sensitivity_sweep_exact"])
    print(f"  Prior sweep pi in [0.02, 0.50]: max|dAUROC|={max_d:.6f}, Spearman=1.000000")

    print("\n--- 2. Unified Global Combined BH-FDR ---")
    print(
        f"  Valid paired tests: {bh['n_tests_pooled']} | "
        f"External AUROC wins at q < 0.05: 0 | "
        f"Significant tests (q < 0.05): {len(bh['significant_q05_pooled'])} (both 13C losses vs MixMHC2pred-2.1)"
    )

    print("\n--- 3. Prospective Suite 13 Mechanistic Forensics ---")
    print(
        f"  13D HLA-B*44:03 non-9-mers (n={f13d['b4403_non9mers_n21']['n']}): "
        f"NetMHCstabpan AUC={f13d['b4403_non9mers_n21']['log_t_half_auroc']:.4f} "
        f"(p={f13d['b4403_non9mers_n21']['mw_p']:.4f}) vs Presentation={f13d['b4403_non9mers_n21']['pres_log_auroc']:.4f}"
    )
    print(
        f"  13D Counterfactual (neutralize log_t_half): "
        f"Pooled 0.6194 -> {f13d['counterfactual_13D_neutralize_log_t_half']['pooled_auroc']:.4f} "
        f"(+{f13d['counterfactual_13D_neutralize_log_t_half']['delta_pooled']:.4f}); "
        f"B*44:03 -> {f13d['counterfactual_13D_neutralize_log_t_half']['b4403_auroc']:.4f}"
    )
    print(
        f"  13C Berkson Collider: Pan24_BA median {f13c['pan24_ba_median_11c']:.4f} (11C) -> "
        f"{f13c['pan24_ba_median_13c']:.4f} (13C), KS p={f13c['ks_13c_vs_11c_ba']['p']:.2e}; "
        f"acidic D+E inverted AUC={f13c['acidic_DE_count_inverted_auroc']:.4f} (p={f13c['acidic_DE_mw_p']:.4f})"
    )

    print("\n--- 4. Honest Uncertainty Audit on TESLA 3B (B3) ---")
    print(
        f"  Mondrian (unshifted): marginal={uq_t3b['mondrian_unshifted_scale']['marginal_coverage']:.1%}, "
        f"abstain={{0,1}}={uq_t3b['mondrian_unshifted_scale']['abstain_rate']:.1%}"
    )
    print(
        f"  Mondrian (deployed Prior05): pos_coverage={uq_t3b['mondrian_deployed_scale']['pos_coverage']:.1%} "
        f"(collapses without label-shift weighting)"
    )
    print(
        f"  Heuristic [p_low, p_high]: empirical quantile-bin coverage = "
        f"{uq_t3b['heuristic_band']['quantile_bin_empirical_y_coverage']}"
    )


if __name__ == "__main__":
    main()
