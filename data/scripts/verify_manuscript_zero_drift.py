#!/usr/bin/env python3
"""Automated zero-drift numeric, anti-fallacy, and artifact-completeness verifier
for the `tcell-approach v7.2.1-clean` manuscript package.

Reads ONLY `outputs/benchmark_v7_2/v7_2_1_manuscript_authoritative.json` as ground truth
and audits:
  1. `manuscript/manuscript_v7_2_1_clean.md`
  2. `manuscript/supplementary_information_v7_2_1.md`
  3. `manuscript/tables/tables_v7_2_1.md`
  4. `manuscript/tables/tables_v7_2_1.tex`
  5. All 5 publication figures (PNG + PDF in repo; PNG staged in artifact dir if provided).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "outputs" / "benchmark_v7_2" / "v7_2_1_manuscript_authoritative.json"
MS_PATH = ROOT / "manuscript" / "manuscript_v7_2_1_clean.md"
SUPP_PATH = ROOT / "manuscript" / "supplementary_information_v7_2_1.md"
TAB_MD_PATH = ROOT / "manuscript" / "tables" / "tables_v7_2_1.md"
TAB_TEX_PATH = ROOT / "manuscript" / "tables" / "tables_v7_2_1.tex"
FIG_DIR = ROOT / "manuscript" / "figures"

EXPECTED_FIGURES = [
    "fig1_architecture_and_epistemic_scope",
    "fig2_clinical_oncology_tesla_and_manafest",
    "fig3_prospective_suite13_blind_benchmark",
    "fig4_prospective_failure_mode_forensics",
    "fig5_calibration_uncertainty_and_retrospective_summary",
]


def fmt4(v: float) -> str:
    return f"{v:.4f}"


def fmt3(v: float) -> str:
    return f"{v:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    ms = MS_PATH.read_text(encoding="utf-8")
    supp = SUPP_PATH.read_text(encoding="utf-8")
    tab_md = TAB_MD_PATH.read_text(encoding="utf-8")
    tab_tex = TAB_TEX_PATH.read_text(encoding="utf-8")

    failures: list[str] = []
    checks_passed = 0

    def check(cond: bool, desc: str) -> None:
        nonlocal checks_passed
        if cond:
            checks_passed += 1
        else:
            failures.append(desc)

    # 1. File existence & non-empty checks
    for p in [JSON_PATH, MS_PATH, SUPP_PATH, TAB_MD_PATH, TAB_TEX_PATH]:
        check(p.exists() and p.stat().st_size > 500, f"Missing or empty core file: {p}")

    for stem in EXPECTED_FIGURES:
        png = FIG_DIR / f"{stem}.png"
        pdf = FIG_DIR / f"{stem}.pdf"
        check(png.exists() and png.stat().st_size > 20_000, f"Missing/tiny PNG: {png}")
        check(pdf.exists() and pdf.stat().st_size > 10_000, f"Missing/tiny PDF: {pdf}")
        check(f"figures/{stem}.png" in ms, f"Manuscript missing figure reference: figures/{stem}.png")
        if args.artifact_dir is not None:
            apng = args.artifact_dir / f"{stem}.png"
            check(apng.exists() and apng.stat().st_size > 20_000, f"Missing staged artifact PNG: {apng}")

    # 2. Frozen model integrity & deduplicated inventory
    fmi = data["frozen_model_integrity"]
    check(fmi["weights_retrained"] is False, "JSON weights_retrained must be False")
    inv = data["deduplicated_benchmark_inventory"]
    for token, label in [
        (f"{fmi['cd8_bundle']['dev_n']:,}", "CD8 dev_n"),
        (f"{fmi['cd4_bundle']['dev_n']:,}", "CD4 dev_n"),
        (f"{inv['total_rows_all_12']:,}", "total_rows_all_12"),
        (f"{inv['unique_peptides_all_12']:,}", "unique_peptides_all_12"),
        (f"{inv['unique_peptides_cd8']:,}", "unique_peptides_cd8"),
        (f"{inv['unique_peptides_cd4']:,}", "unique_peptides_cd4"),
        (str(inv["unique_numeric_pmids_all_12"]), "unique_numeric_pmids_all_12"),
    ]:
        check(token in ms, f"Manuscript missing inventory value {label}={token}")
        check(token in supp or label in ("CD8 dev_n", "CD4 dev_n"), f"Supplement missing inventory value {label}={token}")

    # 3. Exhaustive cohort metric assertions against authoritative JSON
    cohorts = data["cohorts"]

    # TESLA 3B
    t3b = cohorts["TESLA_3B"]
    t_v7 = t3b["models"]["v7_2_1_CD8_Pruned11_Prior05"]
    t_f1 = t3b["models"]["v7_2_CD8_FaseI"]
    t_el = t3b["models"]["NetMHCpan-4.2_EL"]
    t_pr = t3b["models"]["PRIME-2.1"]
    t_mx = t3b["models"]["MixMHCpred-3.0"]
    t_bm_r = t3b["models"]["BigMHC-IM_SOTA_raw"]
    t_bm_p = t3b["models"]["BigMHC-IM_SOTA_Prior05"]
    t_df5 = t3b["cluster_df5_patient_audit"]["v7_2_1_CD8_Pruned11_Prior05"]
    lopo_au = t3b["lopo_pruned11_pooled_range"]
    lopo_bss = t3b["lopo_pruned11_bss_range"]
    sweep = t3b["prior_sensitivity_sweep_exact"]
    max_delta_prior = max(abs(x["delta_auroc_vs_05"]) for x in sweep)

    expected_ms_tokens = [
        # TESLA 3B
        ("TESLA v7.2.1 Pooled", fmt4(t_v7["pooled_auroc"])),
        ("TESLA v7.2.1 wPat", fmt4(t_v7["wintra_auroc"])),
        ("TESLA v7.2.1 AUPRC", fmt4(t_v7["auprc"])),
        ("TESLA v7.2.1 ECE10q", fmt4(t_v7["ece_10quant"])),
        ("TESLA v7.2.1 Brier", fmt4(t_v7["brier"])),
        ("TESLA v7.2.1 BSS", f"+{t_v7['bss_vs_const_prev']:.4f}"),
        ("TESLA FaseI Pooled", fmt4(t_f1["pooled_auroc"])),
        ("TESLA FaseI AUPRC", fmt4(t_f1["auprc"])),
        ("TESLA EL Pooled", fmt4(t_el["pooled_auroc"])),
        ("TESLA PRIME Pooled", fmt4(t_pr["pooled_auroc"])),
        ("TESLA MixMHCpred Pooled", fmt4(t_mx["pooled_auroc"])),
        ("TESLA BigMHC raw Pooled", fmt4(t_bm_r["pooled_auroc"])),
        ("TESLA BigMHC raw AUPRC", fmt4(t_bm_r["auprc"])),
        ("TESLA BigMHC raw ECE", fmt4(t_bm_r["ece_10quant"])),
        ("TESLA BigMHC P05 BSS", f"+{t_bm_p['bss_vs_const_prev']:.4f}"),
        ("TESLA df=5 mean", fmt4(t_df5["unweighted_mean"])),
        ("TESLA df=5 CI lo", fmt4(t_df5["df5_t_ci95"][0])),
        ("TESLA df=5 CI hi", fmt4(t_df5["df5_t_ci95"][1])),
        ("TESLA LOPO Pooled lo", fmt4(lopo_au[0])),
        ("TESLA LOPO Pooled hi", fmt4(lopo_au[1])),
        ("TESLA LOPO BSS lo", f"+{lopo_bss[0]:.4f}"),
        ("TESLA LOPO BSS hi", f"+{lopo_bss[1]:.4f}"),
        ("TESLA max|dAUROC| prior sweep", f"{max_delta_prior:.6f}"),
        # MANAFEST 3A
        ("MANAFEST v7.2.1 Pooled", fmt4(cohorts["MANAFEST_3A"]["models"]["v7_2_1_CD8_Pruned11_Prior05"]["pooled_auroc"])),
        ("MANAFEST v7.2.1 wHLA", fmt4(cohorts["MANAFEST_3A"]["models"]["v7_2_1_CD8_Pruned11_Prior05"]["wintra_auroc"])),
        ("MANAFEST FaseI wHLA", fmt4(cohorts["MANAFEST_3A"]["models"]["v7_2_CD8_FaseI"]["wintra_auroc"])),
        ("MANAFEST BigMHC wHLA", fmt4(cohorts["MANAFEST_3A"]["models"]["BigMHC-IM_SOTA"]["wintra_auroc"])),
        ("MANAFEST BigMHC AUPRC", fmt4(cohorts["MANAFEST_3A"]["models"]["BigMHC-IM_SOTA"]["auprc"])),
        # Suite 13A
        ("13A v7.2.1 Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["v7_2_1_CD8_Pruned11_Clean"]["pooled_auroc"])),
        ("13A v7.2.1 wIntra", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["v7_2_1_CD8_Pruned11_Clean"]["wintra_auroc"])),
        ("13A FaseI Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["v7_2_CD8_FaseI"]["pooled_auroc"])),
        ("13A FaseI BSS", f"+{cohorts['13A_cd8_foreign_2024']['models']['v7_2_CD8_FaseI']['bss_vs_const_prev']:.4f}"),
        ("13A IEDB Calis Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["IEDB_Calis"]["pooled_auroc"])),
        ("13A BigMHC-IM Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["BigMHC-IM_SOTA"]["pooled_auroc"])),
        ("13A PRIME-2.1 Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["PRIME-2.1"]["pooled_auroc"])),
        ("13A NetMHCpan EL Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["NetMHCpan-4.2_EL"]["pooled_auroc"])),
        ("13A MHCflurry Pooled", fmt4(cohorts["13A_cd8_foreign_2024"]["models"]["MHCflurry-2.3"]["pooled_auroc"])),
        # Suite 13D
        ("13D v7.2.1 P05 Pooled", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Prior05"]["pooled_auroc"])),
        ("13D v7.2.1 Bal Pooled", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Bal"]["pooled_auroc"])),
        ("13D v7.2.1 Bal Brier", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Bal"]["brier"])),
        ("13D v7.2.1 Bal ECE10q", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Bal"]["ece_10quant"])),
        ("13D BigMHC-IM Pooled", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["BigMHC-IM_SOTA"]["pooled_auroc"])),
        ("13D MHCflurry Pooled", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["MHCflurry-2.3"]["pooled_auroc"])),
        ("13D v6 Full GPU Pooled", fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v6_CD8_Full_GPU"]["pooled_auroc"])),
        # Suite 13C
        ("13C v7.2.1 Raw Pooled", fmt4(cohorts["13C_cd4_pbmc_15mer_2024"]["models"]["v7_2_1_CD4_PBMC_Raw"]["pooled_auroc"])),
        ("13C v7.2.1 Clin20 Pooled", fmt4(cohorts["13C_cd4_pbmc_15mer_2024"]["models"]["v7_2_1_CD4_PBMC_Clinical20"]["pooled_auroc"])),
        ("13C Pan24 Joint", fmt4(cohorts["13C_cd4_pbmc_15mer_2024"]["models"]["Pan24_Joint_50_50"]["pooled_auroc"])),
        ("13C IEDB 7-Allele", fmt4(cohorts["13C_cd4_pbmc_15mer_2024"]["models"]["IEDB_7Allele"]["pooled_auroc"])),
        ("13C MixMHC2pred", fmt4(cohorts["13C_cd4_pbmc_15mer_2024"]["models"]["MixMHC2pred_7DR"]["pooled_auroc"])),
        # Secondary suites
        ("11A v7.2.1 Pooled", fmt4(cohorts["11A_cd8_novel_retrospective"]["models"]["v7_2_1_CD8_Pruned11_Clean"]["pooled_auroc"])),
        ("11A v7.2.1 wIntra", fmt4(cohorts["11A_cd8_novel_retrospective"]["models"]["v7_2_1_CD8_Pruned11_Clean"]["wintra_auroc"])),
        ("11A v7.2.1 BSS", f"+{cohorts['11A_cd8_novel_retrospective']['models']['v7_2_1_CD8_Pruned11_Clean']['bss_vs_const_prev']:.4f}"),
        ("11C v7.2.1 Pooled", fmt4(cohorts["11C_cd4_pbmc_retrospective"]["models"]["v7_2_1_CD4_PBMC_Raw"]["pooled_auroc"])),
        ("11C v7.2.1 wIntra", fmt4(cohorts["11C_cd4_pbmc_retrospective"]["models"]["v7_2_1_CD4_PBMC_Raw"]["wintra_auroc"])),
        ("12C 15mer v7.2.1 Pooled", fmt4(cohorts["12C_cd4_pbmc_15mer"]["models"]["v7_2_1_CD4_PBMC_Raw"]["pooled_auroc"])),
        ("12C 15mer v7.2.1 wIntra", fmt4(cohorts["12C_cd4_pbmc_15mer"]["models"]["v7_2_1_CD4_PBMC_Raw"]["wintra_auroc"])),
        ("11B PMID 22966084 BA", fmt4(cohorts["11B_pmid22966084_clean_n60"]["models"]["NetMHCIIpan-4.3_BA"]["pooled_auroc"])),
        ("11B PMID 22966084 FaseI", fmt4(cohorts["11B_pmid22966084_clean_n60"]["models"]["v7_2_CD4_FaseI_Platt"]["pooled_auroc"])),
        ("11B PMID 22966084 SingleAnchor", fmt4(cohorts["11B_pmid22966084_clean_n60"]["models"]["v7_2_CD4_SingleAnchor_Pruned13"]["pooled_auroc"])),
        # BH-FDR
        ("BH-FDR n_tests", str(data["combined_global_bh_fdr"]["n_tests_pooled"])),
        ("BH-FDR 13C Pan24 q_pool", f"{data['combined_global_bh_fdr']['significant_q05_pooled'][1]['q_bh_pooled_combined']:.4f}"),
        ("BH-FDR 13C v721 q_pool", f"{data['combined_global_bh_fdr']['significant_q05_pooled'][0]['q_bh_pooled_combined']:.4f}"),
        # Forensics
        ("13D B44:03 non9mer AUC", fmt4(data["mechanistic_forensics"]["13D_b4403_netmhcstabpan_non9mer_collapse"]["b4403_non9mers_n21"]["log_t_half_auroc"])),
        ("13D B44:03 non9mer p", fmt4(data["mechanistic_forensics"]["13D_b4403_netmhcstabpan_non9mer_collapse"]["b4403_non9mers_n21"]["mw_p"])),
        ("13D counterfactual pooled", fmt4(data["mechanistic_forensics"]["13D_b4403_netmhcstabpan_non9mer_collapse"]["counterfactual_13D_neutralize_log_t_half"]["pooled_auroc"])),
        ("13D counterfactual B44:03", fmt4(data["mechanistic_forensics"]["13D_b4403_netmhcstabpan_non9mer_collapse"]["counterfactual_13D_neutralize_log_t_half"]["b4403_auroc"])),
        ("13C Pan24_BA median 13C", fmt4(data["mechanistic_forensics"]["13C_berkson_and_charge_bias"]["pan24_ba_median_13c"])),
        ("13C Pan24_BA median 11C", fmt4(data["mechanistic_forensics"]["13C_berkson_and_charge_bias"]["pan24_ba_median_11c"])),
        ("13C acidic DE inv AUC", fmt4(data["mechanistic_forensics"]["13C_berkson_and_charge_bias"]["acidic_DE_count_inverted_auroc"])),
        ("13C acidic DE p", fmt4(data["mechanistic_forensics"]["13C_berkson_and_charge_bias"]["acidic_DE_mw_p"])),
        ("PANDORA null SE", fmt4(data["mechanistic_forensics"]["pandora_3d_pilot_n20"]["null_se_n20_5pos"])),
        ("PANDORA MDE", f"+{data['mechanistic_forensics']['pandora_3d_pilot_n20']['mde_delta_auroc_80pct_power']:.4f}"),
        ("Suite 5B live recall", data["mechanistic_forensics"]["suite5b_v721_policy_audit"]["real_netmhciipan43_10596_self"]["recall"]),
        ("Suite 5B live FP", data["mechanistic_forensics"]["suite5b_v721_policy_audit"]["real_netmhciipan43_10596_self"]["false_alarms"]),
    ]

    for label, token in expected_ms_tokens:
        check(token in ms, f"Manuscript missing exact JSON value for {label}: {token}")

    # 4. Verify exact 13D Prior05 == Bal rank parity in authoritative JSON
    p05_13d = cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Prior05"]["pooled_auroc"]
    bal_13d = cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Bal"]["pooled_auroc"]
    check(abs(p05_13d - bal_13d) == 0.0, f"13D Prior05 ({p05_13d}) != Bal ({bal_13d})")

    # 5. Verify Table 1 consistency between manuscript and tables_v7_2_1.md / .tex
    for key_num in [
        fmt4(t_v7["pooled_auroc"]),
        fmt4(t_v7["auprc"]),
        fmt4(t_v7["ece_10quant"]),
        fmt4(cohorts["13D_cd8_cancer_cedar_2024_2025"]["models"]["v7_2_1_CD8_Pruned11_Bal"]["pooled_auroc"]),
        fmt4(cohorts["13C_cd4_pbmc_15mer_2024"]["models"]["MixMHC2pred_7DR"]["pooled_auroc"]),
    ]:
        check(key_num in tab_md, f"tables_v7_2_1.md missing {key_num}")
        check(key_num in tab_tex, f"tables_v7_2_1.tex missing {key_num}")

    # 6. Anti-fallacy RED-list phrase & personal-path scrub checks across ALL 4 text files
    banned_patterns = [
        (r"100%\s+conformal\s+coverage", "Banned RED-list claim: 100% conformal coverage"),
        (r"r\s*=\s*0\.99", "Banned RED-list claim: fabricated r = 0.99"),
        (r"\b89%\s+unmutated\b", "Banned RED-list claim: false 89% unmutated on 13D"),
        (r"\bPrior10\b", "Banned RED-list claim: post-hoc Prior10"),
        (r"/home/[A-Za-z0-9._-]+/|C:\\Users\\|\\\\wsl\.localhost\\", "Personal path / username leakage"),
        (r"0\.78\s*[–-]\s*0\.85", "Banned legacy 11C/12C AUROC 0.78-0.85"),
        (r"de\s+novo\s+cross-reactivity\s+benchmark", "Banned overclaim for Suite 5B"),
    ]
    for name, text in [
        ("manuscript_v7_2_1_clean.md", ms),
        ("supplementary_information_v7_2_1.md", supp),
        ("tables_v7_2_1.md", tab_md),
        ("tables_v7_2_1.tex", tab_tex),
    ]:
        for pat, reason in banned_patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            check(m is None, f"{name} failed anti-fallacy check ({reason}): matched {m.group(0)!r}" if m else "")

    # 7. KaTeX / stray `$` hygiene check on markdown files (ignore code blocks)
    for name, text in [
        ("manuscript_v7_2_1_clean.md", ms),
        ("supplementary_information_v7_2_1.md", supp),
        ("tables_v7_2_1.md", tab_md),
    ]:
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        stripped = re.sub(r"`[^`]*`", "", stripped)
        dollar_hits = re.findall(r"(?<!\\)\$", stripped)
        check(len(dollar_hits) == 0, f"{name} contains {len(dollar_hits)} unescaped `$` outside code spans")

    print(f"ZERO-DRIFT VERIFICATION COMPLETE: {checks_passed} checks passed, {len(failures)} failures.")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
