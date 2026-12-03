# Publication Tables (`v7.2.1-clean` — Programmatically Generated from Frozen Authoritative JSON)

## Table 1. Primary Clinical Oncology (`TESLA 3B`, `MANAFEST 3A`) and Prospective Blind (`Lockbox Suite 13`, `2024–2025`) Head-to-Head Results

| Cohort (`n`, pos, prev.) | Model (Release Cutoff) | Pooled AUROC `[95% CI]` | Stratified AUROC (`wPat`/`wHLA`/`wIntra`) `[95% CI]` | AUPRC | Top-20 `[95% CI]` | `10-q ECE` | Brier (`BSS`) |
|---|---|---:|---:|---:|---:|---:|---:|
| TESLA 3B (`520`, `35+`, `6.73%`, 6 pat.) | **v7.2.1 Pruned11 (≤2023, P05)** | `0.8148` [0.759, 0.871] | `0.8105` [0.745, 0.869] | `0.2653` | 7 [3, 11] | `0.0570` | `0.0619` (`+0.0141`) |
|  | v7.2 FaseI (zero-ML) | `0.8221` [0.771, 0.873] | `0.8184` [0.756, 0.873] | `0.2283` | 6 [2, 9] | `0.2695` | `0.1331` (`-1.1209`) |
|  | NetMHCpan-4.2 EL (2025) | `0.7983` [0.737, 0.855] | `0.7923` [0.729, 0.852] | `0.2342` | 6 [3, 11] | — | — |
|  | PRIME-2.1* (2024/25) | `0.8023` [0.752, 0.852] | `0.7746` [0.710, 0.833] | `0.1719` | 4 [1, 7] | — | — |
|  | MixMHCpred-3.0 (2025) | `0.8108` [0.760, 0.860] | `0.7951` [0.732, 0.854] | `0.2020` | 3 [1, 8] | — | — |
|  | BigMHC-IM* raw (2023) | `0.8744` [0.830, 0.917] | `0.8965` [0.850, 0.939] | `0.3751` | 10 [6, 14] | `0.1753` | `0.0914` (`-0.4559`) |
|  | BigMHC-IM* P05-shifted (2023) | `0.8744` [0.830, 0.917] | `0.8965` [0.850, 0.939] | `0.3751` | 10 [6, 14] | `0.0533` | `0.0601` (`+0.0419`) |
| MANAFEST 3A (`837`, `167+`, `19.95%`, 43 HLAs) | **v7.2.1 Pruned11 (≤2023)** | `0.5308` [0.493, 0.571] | `0.5187` [0.467, 0.573] | `0.2056` | 3 [0, 5] | `0.1543` | `0.1832` (`-0.1469`) |
|  | v7.2 FaseI (zero-ML) | `0.5193` [0.481, 0.561] | `0.5223` [0.470, 0.576] | `0.2002` | 2 [0, 5] | `0.0875` | `0.1739` (`-0.0887`) |
|  | NetMHCpan-4.2 EL (2025) | `0.5208` [0.481, 0.565] | `0.5126` [0.463, 0.567] | `0.2071` | 3 [0, 6] | — | — |
|  | PRIME-2.1 (2024/25) | `0.5223` [0.481, 0.565] | `0.4948` [0.443, 0.552] | `0.2037` | 3 [0, 7] | — | — |
|  | BigMHC-IM (2023) | `0.5202` [0.486, 0.555] | `0.4467` [0.393, 0.501] | `0.3030` | 14 [11, 17] | `0.1606` | `0.1918` (`-0.2007`) |
| Suite 13A (`209`, `53+`, `25.36%`, 2024 viral) | **v7.2.1 Pruned11 (≤2023)** | `0.6380` [0.555, 0.715] | `0.6110` [0.527, 0.692] | `0.3561` | 9 [4, 12] | `0.2654` | `0.2596` (`-0.3714`) |
|  | v7.2 FaseI (zero-ML) | `0.6430` [0.558, 0.722] | `0.6264` [0.542, 0.707] | `0.3631` | 8 [4, 12] | `0.0836` | `0.1846` (`+0.0246`) |
|  | IEDB Calis (2013) | `0.6652` [0.586, 0.746] | `0.6588` [0.573, 0.746] | `0.3892` | 8 [3, 12] | — | — |
|  | BigMHC-IM (2023) | `0.6503` [0.577, 0.720] | `0.6542` [0.573, 0.730] | `0.3768` | 10 [6, 13] | `0.1640` | `0.1998` (`-0.0553`) |
|  | PRIME-2.1 (2024/25) | `0.6404` [0.561, 0.719] | `0.6381` [0.556, 0.718] | `0.3561` | 6 [3, 11] | — | — |
|  | MHCflurry-2.3 (Sept 2026)† | `0.6177` [0.530, 0.703] | `0.6129` [0.525, 0.700] | `0.3875` | 9 [5, 13] | — | — |
|  | NetMHCpan-4.2 EL (2025) | `0.6050` [0.522, 0.687] | `0.6043` [0.523, 0.688] | `0.3372` | 7 [4, 12] | — | — |
| Suite 13D (`66`, `35+`, `53.03%`, 2024–25 cancer) | **v7.2.1 Pruned11 (P05)** | `0.6194` [0.493, 0.733] | `0.5660` [0.438, 0.683] | `0.6709` | 14 [11, 17] | `0.4761` | `0.4743` (`-0.9042`) |
|  | **v7.2.1 Pruned11 (Bal)** | `0.6194` [0.493, 0.733] | `0.5660` [0.438, 0.683] | `0.6709` | 14 [11, 17] | `0.1758` | `0.2501` (`-0.0040`) |
|  | BigMHC-IM (2023) | `0.6977` [0.590, 0.791] | `0.6812` [0.547, 0.808] | `0.7461` | 14 [10, 17] | `0.2720` | `0.2821` (`-0.1324`) |
|  | MHCflurry-2.3 (Sept 2026)† | `0.7106` [0.594, 0.812] | `0.6676` [0.532, 0.783] | `0.7497` | 14 [11, 17] | — | — |
|  | v6 Full GPU (60 feat) | `0.6811` [0.569, 0.782] | `0.6221` [0.496, 0.732] | `0.7110` | 14 [11, 17] | `0.4642` | `0.4623` (`-0.8560`) |
|  | NetMHCpan-4.2 EL (2025) | `0.6447` [0.517, 0.765] | `0.6085` [0.465, 0.737] | `0.6540` | 13 [10, 16] | — | — |
| Suite 13C (`1,111`, `111+`, `9.99%`, 2024 Mtb PBMC) | **v7.2.1 PBMC Raw (≤2023)** | `0.4658` [0.409, 0.520] | `0.4658` [0.409, 0.520] | `0.0933` | 1 [0, 4] | `0.2102` | `0.1458` (`-0.6208`) |
|  | **v7.2.1 PBMC Clin20 (≤2023)** | `0.4619` [0.405, 0.517] | `0.4619` [0.405, 0.517] | `0.0927` | 1 [0, 4] | `0.1211` | `0.1084` (`-0.2049`) |
|  | Pan-24 Joint (NetMHCIIpan-4.3) | `0.4590` [0.403, 0.515] | `0.4590` [0.403, 0.515] | `0.0917` | 1 [0, 4] | — | — |
|  | IEDB 7-Allele (NetMHCIIpan-4.3) | `0.4788` [0.419, 0.537] | `0.4788` [0.419, 0.537] | `0.1075` | 2 [0, 5] | — | — |
|  | MixMHC2pred-2.1 (Jul 2026)† | `0.5684` [0.513, 0.627] | `0.5684` [0.513, 0.627] | `0.1236` | 3 [0, 6] | — | — |

*Note: `*` indicates TESLA 3B training-pool overlap (`BigMHC-IM`, `PRIME-2.1`); `†` indicates external baselines released 2.5–3 years after `v7.2`'s `≤2023` cutoff. Cluster-level 95% CIs: `TESLA 3B` `df=5` patient t-CI `[0.743, 0.902]` (LOPO BSS `[+0.0068, +0.0197]`); `13A` HLA-clustered `[0.426, 0.713]`; `13D` stratum-clustered `[0.435, 0.786]`; `13C` 7-mer/protein-cluster `p = 0.0045 / 0.0065` vs `MixMHC2pred-2.1`.*

---

## Table 2. Audit of Benchmark Confounders, Uncertainty Quantification (Mondrian vs Heuristic), and Mechanistic Failure Modes

| Cohort / Audit Axis | Key Quantitative Finding (Verified Directly from Frozen Data) | Direct Methodological / Clinical Implication |
|---|---|---|
| **Global Combined BH-FDR (`39` tests)** | `0/39` external AUROC wins at `q < 0.05` (`11A vs EL q = 0.087`); only `2/39` significant differences are `13C` losses vs Jul-2026 `MixMHC2pred-2.1` (`q = 0.016, 0.021`) | Sequence-only immunogenicity ensembles yield statistically indistinguishable AUROC across heterogeneous studies; value shifts to calibration, AUPRC, and safety guardrails. |
| **`TESLA 3B` Prior-Sensitivity (`B2`)** | Exact rank invariance across `π ∈ [0.02, 0.50]` (`max|ΔAUROC| = 0.000029`, `Spearman = 1.000`); positive `BSS` across `[0.04, 0.08]` (`+0.0141` at `0.05`, LOPO `[+0.0068, +0.0197]`) | Applying presentation gating *before* Bayes prior-shift achieves exact rank preservation while matching clinical prevalence without retraining. |
| **Mondrian vs Heuristic UQ (`B3`)** | Unshifted Mondrian sets hit `88.5–93.9%` coverage only by abstaining (`{0,1}`) on **`66.5–84.4%`** of peptides and collapse to **`0.0%` positive coverage** under `Prior05`; heuristic quantile-bin coverage spans `0%–100%` | Never equate heuristic interval self-containment (`100%`) with conformal coverage; conformal quantiles require explicit prior-shift calibration. |
| **`13D` `HLA-B*44:03` Failure Mode** | `NetMHCstabpan-1.0` (68 HLA-A/B alleles, 0 HLA-C) lacks `B*44:03` (extrapolated from tapasin-independent `B*44:05` at `d=0.098 < 0.25`); **non-9-mers (`n=21`) collapse to `AUC = 0.1444` (`p = 0.0141`)** vs `0.7000` presentation; neutralizing `log_t_half` lifts `13D` `0.6194 → 0.6857` (`B*44:03` `→ 0.7143`) | Parsimonious pruning (`w_anc = [0.35]×3`) lowers fault tolerance when an upstream biophysical oracle suffers allele × length OOD collapse; motivates allele- and length-tiered stability gating (`v8.0`). |
| **`13C` Berkson + Acidic-Charge Bias** | `100%` `MHC binding prediction`; `Pan24_BA` median shifts `0.595 (11C) → 0.780 (13C)` (**KS `p = 1.44e-25`**); acidic `D+E` count alone achieves inverted **`AUC = 0.5822` (`p = 0.0033`)** opposing `Pan24_EL` | Conditioning screening libraries on `NetMHCIIpan` induces Berkson collapse across all `NetMHCIIpan`-anchored predictors, requiring orthogonal MS-motif diversity (`MixMHC2pred`). |
| **7-Cohort `FaseI` Calibration Audit** | Fixed-intercept `v7.2_FaseI` yields negative `BSS` on **`6/7`** CD8⁺ cohorts (`−1.121` to `−0.009`), crossing positive (`+0.0246`) only at `13A` (`25.4%` prev. ≈ `25.3%` mean) | No fixed-intercept mechanistic or ML model stays calibrated across `6.7%–53.0%` base rates; explicit target-prior specification is mandatory. |
| **`Suite 5B` Live Safety Trade-Off** | Deterministic curated policy regression (`20/22` hardcoded cores/IgG; `e_1c_tra ≤ 0.35` cap): `22/22` recall with **`2/18` (`11.1%`) false alarms** (`PFALC_CSP_TH2R`, `NEO_KRAS_G12D_SAFE`) under live `NetMHCIIpan-4.3` + `10,596` MS self entries (`9,300` unique) | Transparently bounds safety layer as an auditable clinical guardrail with an explicit sensitivity–specificity trade-off, not de novo cross-reactivity prediction. |

---

## Supplementary Table S1. Complete Deduplicated 12-Suite Benchmark Inventory & Confounder Audit

| Suite | Track | `n` (`+ / -`, prev.) | Unique Peps | Numeric PMIDs / Clusters | Audit Role | Key Confounder / Provenance Disclosure |
|---|---|---:|---:|---|---|---|
| `TESLA 3B` | CD8⁺ | `520` (`35/485`, `6.73%`) | `520` | `6` patients | **Primary** | 60% pos in 2 patients; 83.8% EL ≤ 2%; `0` overlap w/ `DEV ≤ 2023` |
| `MANAFEST 3A` | CD8⁺ | `837` (`167/670`, `19.95%`) | `830` | `439` genes / `43` HLAs | **Primary (`wHLA`)** | `patient_id` = genes (160 7-mer clusters); HLA-C 2.8% vs A/B 25–27% |
| `13A` (2024) | CD8⁺ | `209` (`53/156`, `25.36%`) | `206` | `1` PMID (`38608022`) / `7` HLAs | **Prospective** | 23 viruses; 100% multimer+ in raw IEDB (post-multimer activation); 63.6% A*02:01 |
| `13D` (2024–25) | CD8⁺ | `66` (`35/31`, `53.03%`) | `66` | `3` PMIDs / `6` strata | **Prospective** | 53 ELISpot + 13 bioassay; 86.4% somatic SNVs; 100% predicted HLA; 50% B*44:03 |
| `13C` (2024) | CD4⁺ | `1,111` (`111/1,000`, `9.99%`) | `1,111` | `1` PMID (`38278794`) | **Prospective** | Uniform 15-mer Direct Ex Vivo Mtb; 100% Berkson pre-filtered; subsampled from 0.61% |
| `11A` (2016–20) | CD8⁺ | `149` (`77/72`, `51.68%`) | `146` | `6` PMIDs / `20` seq clust. | **Secondary** | Retrospective; `7.45×` seq-cluster inflation; `q_comb = 0.087` vs EL |
| `12A` (2021, 25) | CD8⁺ | `130` (`24/106`, `18.46%`) | `129` | `2` PMIDs / `4` HLAs | **Secondary** | Allele-prior AUROC `0.793`; `0` BH-FDR wins |
| `12D` (2019–23) | CD8⁺ | `179` (`68/111`, `37.99%`) | `174` | `6` PMIDs / `31` seq clust. | **Secondary** | 82.1% from 1 study (`31741759`); 3 viral rows inside cancer |
| `11C` (2016–23) | CD4⁺ | `569` (`199/370`, `34.97%`) | `569` | `13` PMIDs (2 shared w/ 12C) | **Secondary** | Mammalian/cancer rows + length bias (`ρ = +0.198`); B1 artifact removed |
| `12C` (2008–22) | CD4⁺ | `759` (`418/341`, `55.07%`) | `759` | `20` PMIDs (2 shared w/ 11C) | **Secondary** | 70 mouse rows; length bias (`ρ = −0.117`); uniform 15-mer slice `n = 316` |
| `11B` (`22966084`) | CD4⁺ | `60` (`5/55`, `8.33%`) | `60` | `1` PMID (`2012`) | **Secondary (tiny)** | Clean Vaccinia `DRB1*01:01` 18-mer ELISpot (`n_pos = 5`); pooled `11B` (`n=156`) **demoted** (69% allergens) |
| `11D` (2014–20) | CD8⁺ | `200` (`162/38`; cancer `40`) | `199` | `29` PMIDs (`0` 2-class) | **Demoted** | Study-prior AUROC `1.000`; `n_pos = 2` in cancer slice; 1 viral `edit=2` leak |

