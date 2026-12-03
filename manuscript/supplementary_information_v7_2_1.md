# Supplementary Information — `tcell-approach v7.2.1-clean`

*Companion to: "Parsimonious Prior-Calibrated Dual-Track (`CD8⁺`/`CD4⁺`) T-Cell Immunogenicity Prediction and Prospective Failure-Mode Forensics"*  
*All numerical values verified programmatically against `outputs/benchmark_v7_2/v7_2_1_manuscript_authoritative.json`.*

---

## Supplementary Table S1. Complete Deduplicated 12-Suite Benchmark Inventory & Confounder Audit

| Suite | Track | `n` (`+ / -`, prev.) | Unique Peps | Numeric PMIDs / Clusters | Audit Role | Key Confounder / Provenance Disclosure |
|---|---|---:|---:|---|---|---|
| `TESLA 3B` | CD8⁺ | `520` (`35/485`, `6.73%`) | `520` | `6` patients | **Primary** | 60% pos in 2 patients (`P3=12, P1=9`); 83.8% EL ≤ 2%; `0` overlap w/ `DEV ≤ 2023` |
| `MANAFEST 3A` | CD8⁺ | `837` (`167/670`, `19.95%`) | `830` | `439` genes / `43` HLAs | **Primary (`wHLA`)** | `patient_id` = genes (160 nested 7-mer clusters); HLA-C 2.8% vs A/B 25–27% (allele prior `0.860`) |
| `13A` (2024) | CD8⁺ | `209` (`53/156`, `25.36%`) | `206` | `1` PMID (`38608022`) / `7` HLAs | **Prospective** | 23 viruses; 100% multimer+ in raw IEDB (post-multimer activation); 63.6% A*02:01 |
| `13D` (2024–25) | CD8⁺ | `66` (`35/31`, `53.03%`) | `66` | `3` PMIDs / `6` strata | **Prospective** | 53 ELISpot + 13 bioassay; 86.4% somatic SNVs; 100% predicted HLA (97% EL ≤ 2%); 50% B*44:03 |
| `13C` (2024) | CD4⁺ | `1,111` (`111/1,000`, `9.99%`) | `1,111` | `1` PMID (`38278794`) | **Prospective** | Uniform 15-mer Direct Ex Vivo Mtb; 100% Berkson pre-filtered (`KS p=1.44e-25`); subsampled from 0.61% |
| `11A` (2016–20) | CD8⁺ | `149` (`77/72`, `51.68%`) | `146` | `6` PMIDs / `20` seq clust. | **Secondary** | Retrospective; `7.45×` seq-cluster inflation; combined `q_BH = 0.0875` vs EL |
| `12A` (2021, 25) | CD8⁺ | `130` (`24/106`, `18.46%`) | `129` | `2` PMIDs / `4` HLAs | **Secondary** | Allele-prior AUROC `0.793`; `0` BH-FDR wins |
| `12D` (2019–23) | CD8⁺ | `179` (`68/111`, `37.99%`) | `174` | `6` PMIDs / `31` seq clust. | **Secondary** | 82.1% from 1 study (`31741759`); 3 viral rows inside cancer |
| `11C` (2016–23) | CD4⁺ | `569` (`199/370`, `34.97%`) | `569` | `13` PMIDs (2 shared w/ 12C) | **Secondary** | Mammalian/cancer rows + length bias (`ρ = +0.198`); B1 dummy-allele artifact removed |
| `12C` (2008–22) | CD4⁺ | `759` (`418/341`, `55.07%`) | `759` | `20` PMIDs (2 shared w/ 11C) | **Secondary** | 70 mouse rows; length bias (`ρ = −0.117`); uniform 15-mer slice `n = 316` |
| `11B` (`22966084`) | CD4⁺ | `60` (`5/55`, `8.33%`) | `60` | `1` PMID (`2012`) | **Secondary (tiny)** | Clean Vaccinia `DRB1*01:01` 18-mer ELISpot (`n_pos = 5`); pooled `11B` (`n=156`) **demoted** (69% allergens) |
| `11D` (2014–20) | CD8⁺ | `200` (`162/38`; cancer `40`) | `199` | `29` PMIDs (`0` 2-class) | **Demoted** | Study-prior AUROC `1.000`; `n_pos = 2` in cancer slice; 1 viral `edit=2` leak |

**Deduplicated totals across all 12 suites:** `4,885` rows (`4,885` unique `(peptide, allele)` pairs), `4,849` unique peptides (`2,270` CD8⁺, `2,579` CD4⁺), `0/66` cross-suite exact peptide overlaps, and `80` unique numeric PMIDs (`11C` and `12C` share `PMID 29899743` and `PMID 31044023` with disjoint peptides).

---

## Supplementary Table S2. External SOTA Temporal Cutoffs & Training-Overlap Matrix

| Predictor / Tool | Verified Version & Release Date | `TESLA 3B` (`2020`) | `MANAFEST 3A` (`2021`) | `Suite 13` (`2024–2025`) |
|---|---|---|---|---|
| `tcell-approach v7.2.1` | `DEV ≤ 2023` (purged TESLA/MANAFEST; uses `NetMHCpan-4.2f -BA`) | Clean (`0` exact / `0 edit ≤ 2`) | Clean (`0` exact / `0 edit ≤ 2`) | **Strictly blind Stage-2** |
| `BigMHC-EL / IM` | July `2023` (*Nat. Mach. Intell.*); IM trained on `PRIME-1.0/2.0` | **Contaminated** (`PRIME` included `TESLA`) | Clean (`imtest` holdout) | **Strictly blind (fairest match)** |
| `NetMHCIIpan-4.3k` | November `2023` (*Sci. Adv.*) | N/A | N/A | **Strictly blind** (Berkson on `13C`) |
| `NetMHCstabpan-1.0` | June `2016` (`68` HLA-A/B alleles, `0` HLA-C) | Strictly blind | Strictly blind | **Strictly blind** (OOD `B*44:03` non-9-mer) |
| `IEDB Calis` / `7-Allele` | `2013` / `2015` (7-Allele wrapper uses `NetMHCIIpan-4.3k %Rank_EL`) | Strictly blind | Strictly blind | **Strictly blind** (Berkson on `13C`) |
| `PRIME-2.1` | `2024` / May `2025` (builds on `PRIME-2.0`) | **Contaminated pool** | Likely clean | Borderline / Post-`2023` |
| `NetMHCpan-4.2f` | August `2025` (`-BA` only; `-pathogen`/`-neo` never invoked) | Post-date (EL/BA only) | Post-date (EL/BA only) | Post-`2023` (shared backbone) |
| `MixMHCpred-3.0` | `2025` (*Genome Med.*) | Post-date (EL only) | Post-date (EL only) | Post-`2023` (EL only) |
| `MixMHC2pred-2.1-beta1.2` | **July–August `2026`** (`NEWS.md`) | N/A | N/A | **Mid-2026 (+2.6 yr advantage over `v7.2`)** |
| `MHCflurry-2.3.0` | **September `2026`** weights (`20260928`) | N/A | N/A | **Late-2026 (+2.8 yr advantage over `v7.2`)** |

---

## Supplementary Note S1. Confounder Dissection of Demoted Suites (`11B` Pooled and `11D`)

- **`11B` Pooled (`n = 156`, `97+ / 59-`):** Forensics revealed five extreme confounders rendering pooled `11B` invalid as a benchmark: (i) `96/156` (`61.5%`) rows have `pubmed_id = "unknown"` (`92+/4-`) vs. `PMID 22966084` (`5+/55-`); (ii) `67/97` (`69.1%`) positives are environmental allergens (grass, dust mite, wasp, birch, cat) erroneously assigned to `"viral"` by a legacy fallback (organism-prior AUROC `0.976`, `LOO 0.952`); (iii) assay confounding (`multimer`: `91+/4-` [`95.8%`] vs. `ELISpot`: `5+/55-` [`8.3%`] + `1` `ELISA+`; prior AUROC `0.941`); (iv) culture confounding (`Short Term` `95.7%` vs. `Clone` `9.8%`; prior AUROC `0.936`); and (v) strong length inversion (`16.33` vs. `18.14` aa, `ρ = −0.591`, `p = 4.7 × 10⁻¹⁶`). Only the single internally clean study `PMID 22966084` (`n = 60`, `5+`, Vaccinia `DRB1*01:01` `18-mers`, `2012`) is retained as a tiny secondary sanity check.
- **`11D` (`n = 200`, `162+ / 38-`):** Contains `0/30` two-class studies (study-prior AUROC = `1.000`). Even restricting to cancer (`n = 40`), all `38` negatives derive from `PMID 32314731` (multimer) while the only `2` positives derive from `PMID 30193086` and `PMID 32157447` (making asymptotic DeLong invalid), and the full viral slice contains one `edit = 2` overlap (`ELNRKMIYM` vs. `ELKRKMMYM` in `CD8_DEV`). Accordingly, `11D` is completely removed from performance claims.

---

## Supplementary Note S2. Exact Frozen `.joblib` Bundle Specifications & Feature Lists

- **`cd8_pruned_v7_2_manuscript_le2023.joblib`:** `dev_n = 3,664` (`2,176+ / 1,488-`, `train_prevalence = 0.593886`). `11` biophysical inference features = `3` anchors (`pres_log_score`, `bigmhc_el_logit_allele_z`, `log_t_half`; all 5 folds clamped at lower bound `w_anc = [0.35, 0.35, 0.35]`) + `8` residuals (`delta_el_ba`, `bigmhc_att_max`, `bigmhc_att_entropy`, `bigmhc_att_l2`, `bulge_length`, `cd8_bulge_score`, `tcr_mean_bulk`, `self_tcr_similarity`) + `2` training-only assay nuisance offsets (`assay_is_direct_ex_vivo`, `assay_is_multimer`, zeroed at inference). Blend weights: `anchor = 0.40`, `logloss = 0.35`, `rank = 0.00`, `linear = 0.25`. Platt scaling hit lower bound `temp_a = 0.150000`, `temp_b = 0.382193`. Mondrian quantiles (`α = 0.10`): `q_hat_0 = 0.6344`, `q_hat_1 = 0.4478`, `bin_half_width = 0.0800`. Pruned (absent from Stage-2): `erap1_trimming`, `tap_transport`, `proteasome_cleavage`, `koncz_score`, `foreignness`, `dai_log10`, `omics_context`, `memory_fate`, `ESM-2`, and `PANDORA` 3D.
- **`cd4_pruned_v7_2_manuscript_le2023.joblib`:** `dev_n = 2,918` (`1,604+ / 1,314-`, `train_prevalence = 0.549692`). `13` biophysical inference features = `1` anchor (`pres_joint_logit`, mean `w_anc = 0.4995`) + `12` residuals (`prom_24locus_joint_score`, `cd4_dm_stability_score`, `pocket_cooperativity_4p`, `p1_pocket_fit`, `mj_pocket_energy`, `core_rel`, `cd4_tcr_pi_propensity`, `cd4_tcr5_hydro`, `cd4_tcr_vs_anchor_hydro_delta`, `cd4_apl_3d_score` [100% sequence-only in all benchmarks], `prom_24locus_entropy`, `eco_ttreg_risk`) + `2` training-only assay offsets. Blend weights: `anchor = 0.55`, `logloss = 0.20`, `rank = 0.00`, `linear = 0.25`. Platt: `temp_a = 0.631686`, `temp_b = 0.229763`; PBMC 5-fold OOF Platt: `a = 0.901623`, `b = 0.964486`. Mondrian quantiles (`α = 0.10`): `q_hat_0 = 0.7125`, `q_hat_1 = 0.5930`, `bin_half_width = 0.1302`.
- **`cd4_stage1_platt_v7_2_manuscript_le2023.joblib`:** Pure 5-fold cluster-disjoint OOF Platt wrapper on `CD4_DEV` (`platt_a = 0.590996`, `platt_b = 1.463535`; `pbmc_platt_a = 0.901623`, `pbmc_platt_b = 0.964486`).

---

## Supplementary Note S3. Verification & Reproducibility Commands

```bash
# 1. Verify all 62 unit, safety (Suite 5B), v3 invariance, and v7.2.1 B1-B5 regression tests
pytest -v

# 2. Reproduce the authoritative v7.2.1 manuscript JSON & raw score parquets (zero weight retraining)
python data/scripts/build_v7_2_1_authoritative_manuscript_json.py

# 3. Programmatically render Figures 1-5 (300 DPI PNG + vector PDF) & Tables (Markdown + LaTeX)
python data/scripts/generate_manuscript_figures_and_tables_v7_2_1.py
python data/scripts/render_v7_2_1_authoritative_report.py
```
