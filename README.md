# tcell-approach (`v7.2.1`)

**A leak-purged, parsimonious dual-track (`CD8⁺` / `CD4⁺`) T-cell epitope scoring, calibration-auditing, and deterministic clinical safety framework.**

`tcell-approach` pairs frozen mass-spectrometry eluted-ligand neural attention summaries (`BigMHC-EL`, strictly zero `BigMHC-IM` transfer weights) with **exact rank-preserving Bayes prior-shift calibration**, **explicit three-tier epistemic separation**, **defensive untyped-PBMC `Pan-24` routing**, and **reproducible SHA-256 prospective failure-mode forensics**.

> **Research & Preclinical Scope:** `tcell-approach` is an open-source (MIT) downstream peptide–HLA scoring, calibration, and policy-flagging engine designed to **complement** upstream genomics/proteogenomics pipelines (`pVACtools`, `NeoDisc`, `LENS`). It is **not** a clinical diagnostic device and cannot substitute for patient-specific WES/RNA-seq (`TPM`, `VAF`, `CCF`, `HLA-LOH`, `B2M/JAK/TAP` calling), TCR repertoire sequencing, or wet-lab validation.

![Architecture & Epistemic Scope](manuscript/figures/fig1_architecture_and_epistemic_scope.png)

---

## Why `tcell-approach`? (Real Differentiators vs. What It Is *Not*)

Modern sequence-based T-cell immunogenicity predictors (`NetMHCpan-4.2`, `BigMHC`, `PRIME-2.1`, `MixMHCpred-3.0`, `MHCflurry-2.3`, `NeoDisc`, `IMPROVE`) already achieve strong discrimination on peptide–MHC presentation. Rather than claiming universal AUROC breakthroughs—which our own unified **39-test global Benjamini–Hochberg FDR audit** falsifies (**`0/39` external AUROC wins at `q < 0.05`**)—`tcell-approach v7.2.1` differentiates on **four concrete, empirically audited translational properties** that no single open-source MHC-I/II tool currently combines:

1. **Leak-Free Distillation of Frozen `BigMHC-EL` Positional Attention + Unlabeled Allele Z-Scoring (`11` CD8⁺ Features):**
   - Extracts frozen penultimate MHC-pseudosequence attention summaries (`bigmhc_att_entropy`, `bigmhc_att_l2`, `bigmhc_att_max`) and an unlabeled Swiss-Prot 9-mer allele z-score (`bigmhc_el_logit_allele_z`) strictly from MS-eluted `BigMHC-EL` models (`bat512..bat32768`; **zero** `BigMHC-IM` immunogenicity transfer weights).
   - Feeds them as a residual atop a compact monotonic biophysical anchor (`NetMHCpan-4.2` `50/50 BA+EL`, `BigMHC-EL`, `NetMHCstabpan-1.0`) with training-only assay nuisance covariates zeroed at inference—delivering **`72.6%` of CD8⁺ residual LightGBM gain** at verified **`0.0%` (`edit ≤ 2`) sequence leakage** against `TESLA 3B` (`#1` clean `AUPRC = 0.2653`, `Top-20 = 7/20`), `MANAFEST 3A`, and prospective `Suite 13`.
2. **Exact Rank-Invariant Clinical Prior-Shift Calibration (`B2`) & Empirical Mondrian UQ Audit (`B3`):**
   - Enforces smooth non-binder presentation gating (`soft_gate`) *strictly before* Bayes log-odds prior shifting (`59.4% DEV → 5.0%` clinical oncology prior), achieving **exact rank invariance** across `π ∈ [0.02, 0.50]` (`Spearman ρ = 1.0000`, `max|ΔAUROC| = 0.000029`) and **strictly positive `BSS` on `6/6` leave-one-patient-out (`LOPO`) folds** of `TESLA 3B` (`+0.0068` to `+0.0197`; pooled `BSS = +0.0141`, `10-q ECE = 0.0570`).
   - Explicitly decouples heuristic uncertainty bounds `[p_pop_low, p_pop_high]` from class-conditional **Mondrian conformal sets** (`conformal_include_zero/one/abstain`), exposing that unshifted Mondrian sets reach `88.5–93.9%` coverage only via `66.5–84.4%` `{0,1}` abstention and collapse to **`0.0%` positive coverage** under `Prior05`—quantifying why label-shift conformal weighting is essential in oncology.
3. **SHA-256 Sealed Prospective `2024–2025` Failure-Mode Forensics (`Lockbox Suite 13`):**
   - Ships the zero-touch `2024–2025` prospective blind benchmark (`13A` pan-viral CD8⁺ `n = 209`; `13D` CEDAR clinical oncology CD8⁺ `n = 66`; `13C` uniform `15-mer` *M. tuberculosis* PBMC CD4⁺ `n = 1,111`) alongside counterfactual scripts dissecting two previously unquantified field-wide failure modes:
     - **`13D` (`HLA-B*44:03` × Non-9-mer `NetMHCstabpan-1.0` Collapse):** `NetMHCstabpan-1.0` (`68` trained HLA-A/B alleles, `0` HLA-C) silently extrapolates tapasin-dependent `B*44:03` from tapasin-independent `B*44:05` at `d = 0.098 < 0.25`, causing catastrophic inversion on non-9-mers (`n = 21`, `AUC = 0.1444`, `MW p = 0.0141`) while presentation holds at `0.7000`; neutralizing `log_t_half` alone rescues `13D` Pooled AUROC `0.6194 → 0.6857` (`B*44:03`: `0.5754 → 0.7143`).
     - **`13C` (Berkson's Selection Collider × Acidic-Charge LC-MS/MS Bias):** `100%` `NetMHCIIpan` pre-filtering (`Pan24_BA` median `0.595 → 0.780`, `KS p = 1.44 × 10⁻²⁵`) compounded by opposing acidic (`D+E`) residue depletion (`inv AUC = 0.5822`, `p = 0.0033`) collapses all `NetMHCIIpan-4.3`-anchored predictors (`0.459–0.479`) while an orthogonal MS-motif model (`MixMHC2pred-2.1`) retains `0.5684` (`q_BH = 0.016–0.021`).
4. **Explicit Three-Tier Epistemic Separation & Defensive Untyped-PBMC Routing (`B1`):**
   - Quarantines **Tier 1** empirically validated scoring from **Tier 2** deterministic clinical safety guardrails and **Tier 3** read-only unvalidated hypotheses (memory fate & underpowered `n = 20` 3D pilot) directly in code, outputs, and CI gates (`62/62 pytest`).
   - In untyped PBMC mode (`--cd4-mode promiscuous_panel`), natively accepts untyped HLA-II tokens (`HLA-II`, `HLA-II-PROMISCUOUS`), bypasses allele-restricted trees, and zeroes placeholder dummy-allele groove terms (`B1`) to eliminate spurious dummy-allele leakage.

### Explicit Boundaries — What `tcell-approach` Is *Not*
- **Not a global AUROC SOTA breakthrough:** Sequence-only immunogenicity predictors exhibit statistical AUROC parity across heterogeneous benchmarks (`0/39` external wins at global BH-FDR `q < 0.05`); on prospective `13D` and `13C`, `BigMHC-IM` / `MHCflurry-2.3` and `MixMHC2pred-2.1` respectively score higher (disclosed transparently in `manuscript/manuscript_v7_2_1_clean.md`).
- **Not an end-to-end WES/RNA-seq/MS pipeline:** Unlike `NeoDisc` or `pVACtools`/`LENS`, `tcell-approach` does not call somatic variants, expression, or `HLA-LOH`/`B2M` alterations from sequencing reads—it consumes user-supplied boolean/omics metadata fields as downstream scoring inputs.
- **Not LD-haplotype population genetics:** `Pan-24` is a continuous, stoichiometry-weighted independent-locus DR/DP/DQ promiscuity heuristic (building on Greenbaum *et al.* 2011 and IEDB `7-allele`); for true linkage-disequilibrium multi-locus HLA haplotype coverage, use `OptiVax`/`EvalVax` (Liu *et al.*, *Cell Syst* 2020/2021).
- **Not de novo structural cross-reactivity discovery:** `Suite 5B` is a deterministic curated policy guardrail (incorporating IgG Tregitopes [De Groot 2008], a lightweight MIT offline TCR-face index inspired by `JanusMatrix` [Moise 2013], and a `10,596`-entry healthy-tissue MS self-peptidome subset) with `20/22` curated targets and a quantified `2/18` (`11.1%`) live false-alarm rate. For de novo structural off-target screening, pair with `CrossDome` (2023), `Expitope 2.0` (2017), and the full `HLA Ligand Atlas` (2021).
- **Not solved conformal prediction under label shift:** Building on recent UQ benchmarks (`PUFFIN`, `ImmUQBench`, `Bekov et al. 2026`), `v7.2.1` exposes the unshifted Mondrian collapse under clinical priors (`0.0%` positive coverage at `Prior05`); likelihood-ratio weighted conformal calibration (Podkopaev & Ramdas 2021) is targeted for `v8.0`.

---

## Comparison Against Existing Tools

| Framework / Tool | Track & Role | Multi-Omics Calling (WES/RNA/MS) | `TESLA` Leakage Hygiene | Deployment-Time Prior-Shift (`BSS`/`ECE`) | Conformal UQ & Label-Shift Audit | Safety / Evasion Layer | Primary Advantage vs. `tcell-approach` |
|---|---|---|---|---|---|---|---|
| **`tcell-approach v7.2.1`** (MIT code) | Downstream `CD8⁺` + `CD4⁺` + untyped PBMC scoring, calibration & audit | No (metadata inputs) | **Verified `0.0%`** (`edit ≤ 2` / `7-mer`) | **Yes** (`Spearman = 1.0`, `6/6 LOPO BSS > 0`) | **Yes** (Mondrian sets + collapse audit) | Tier 2 deterministic policy (`Suite 5B`, `11.1%` live FA) | — |
| **`NeoDisc`** (Huber *et al.*, *Nat Biotechnol* 2024/25) | Clinical proteogenomic pipeline (`CD8⁺` ML + `CD4⁺` rules) | **Yes** (WES/RNA/MS) | Includes `TESLA` in harmonized cohort | No | No | **WES/RNA HLA-LOH & APPM evasion** | Full clinical WES/RNA/MS discovery, non-canonical targets & real genomic LOH/APPM calling |
| **`BigMHC` (`EL`/`IM`)** (Albert *et al.*, *Nat Mach Intell* 2023) | Standalone `CD8⁺` LSTM+attention (`EL` & `IM`) | No | `EL`: clean; `IM`: `PRIME` overlaps `TESLA` | No (raw `IM` `TESLA BSS = −0.456`) | No | No | Stronger raw AUROC on prospective `13D` (`0.698`) & `13A` (`0.650`); `MANAFEST` Top-20 (`14/20`) |
| **`PRIME-2.1` / `MixMHCpred-3.0` / `MixMHC2pred-2.1`** (Gfeller lab, 2023–2026) | Standalone `CD8⁺` & `CD4⁺` MS-motif + TCR recognition | No | `PRIME` pool overlaps `TESLA` | No (`%Rank` scores) | No | No | Fast, zero-`NetMHCstabpan` dependency; `MixMHC2pred-2.1` wins Berkson-filtered `13C` (`0.568`, `q = 0.021`) |
| **`NetMHCpan-4.2` / `NetMHCIIpan-4.3`** (DTU, 2023–2025) | Pan-allele presentation oracles (`EL`/`BA`) | No | Shared presentation backbone | No (`%Rank` scores) | No | No | Gold-standard pan-allele presentation backbone (`v7.2.1` builds on top of them) |
| **`pVACtools` + `NeoFox`** (Hundal 2020; Lang 2021) | Open-source neoantigen workflow, UI & feature annotator | **Yes** (VCF/RNA) | Inherits wrapped predictors | No | No | `pVACvector` junctional + `NeoFox` annotations | Complete VCF/RNA-seq clinical workflow, fusions/indels, `pVACview` UI & vaccine vector assembly |
| **`IMPROVE`** (Borch *et al.*, *Front Immunol* 2024) | Standalone `CD8⁺` neoepitope RF (27 features) | No | Independent 70-pt cohort | No | No | No | Trained on large homogeneous 70-patient experimental neoepitope screen |
| **`OptiVax`/`EvalVax`** (Liu 2020) & **`CrossDome`** (2023) | LD-haplotype population coverage / structural cross-reactivity | No / Proteomics | N/A | N/A | N/A | **De novo structural cross-reactivity (`CrossDome`)** | Rigorous LD-haplotype population genetics (`EvalVax`) and de novo `MAGE-A3/Titin` recovery (`CrossDome`) |

---

## Key Verified Results (`v7.2.1-clean`, Zero-Drift Audited)

All metrics below are verified programmatically (`156/156` checks passed) against [v7_2_1_manuscript_authoritative.json](outputs/benchmark_v7_2/v7_2_1_manuscript_authoritative.json). See the full paper in [manuscript/manuscript_v7_2_1_clean.md](manuscript/manuscript_v7_2_1_clean.md) and [manuscript/supplementary_information_v7_2_1.md](manuscript/supplementary_information_v7_2_1.md).

| Cohort (`n`, positives, prev.) | `v7.2.1` Pooled AUROC | Stratified (`wPat`/`wHLA`/`wIntra`) | AUPRC (Top-20) | `10-q ECE` | Brier (`BSS`) | Key Audit Takeaway |
|---|---:|---:|---:|---:|---:|---|
| **`TESLA 3B`** (`520`, `35+`, `6.73%`, `6` pat.) | `0.8148` | `0.8105` (`df=5` CI `[0.743, 0.902]`) | **`0.2653`** (`7/20`) | **`0.0570`** | `0.0619` (**`+0.0141`**) | `#1` clean AUPRC & Top-20; `6/6` positive `LOPO BSS` (`[+0.0068, +0.0197]`); exact rank invariance across `π ∈ [0.02, 0.50]` |
| **`MANAFEST 3A`** (`837`, `167+`, `19.95%`, `43` HLAs) | `0.5308` | `0.5187` (`wHLA`) | `0.2056` (`3/20`) | `0.1543` | `0.1832` (`−0.1469`) | Avoids `BigMHC-IM`'s within-allele inversion (`0.4467`); `wHLA` mandatory due to `HLA-C` `2.8%` locus skew |
| **`Suite 13A`** (`209`, `53+`, `25.36%`, 2024 viral) | `0.6380` | `0.6110` | `0.3561` (`9/20`) | `0.2654` | `0.2596` (`−0.3714`) | `100%` multimer+ post-binding screen; `0` FDR-significant pairwise differences (`all q ≥ 0.37`) |
| **`Suite 13D`** (`66`, `35+`, `53.03%`, 2024–25 cancer) | `0.6194` | `0.5660` (`Prior05 == Bal`) | `0.6709` (`14/20`) | `0.1758` *(Bal)* | `0.2501` (`−0.0040`, *Bal*) | Exact `Prior05 == Bal` rank parity (`Δ = 0.000000`); `log_t_half` ablation on `B*44:03` non-9-mers rescues AUROC to **`0.6857`** |
| **`Suite 13C`** (`1,111`, `111+`, `9.99%`, 2024 Mtb PBMC) | `0.4658` | `0.4658` | `0.0933` (`1/20`) | `0.1211` *(Clin20)* | `0.1084` (`−0.2049`) | `100%` `NetMHCIIpan` Berkson pre-filtering (`KS p = 1.44e-25`) + acidic bias; orthogonal `MixMHC2pred-2.1` wins (`0.5684`, `q = 0.021`) |

---

## Installation

```bash
git clone https://github.com/andres-pascal/tcell_ep.git
cd tcell_ep
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[ml,dev]"
pytest -v                      # Expected: 62 passed
```

### Environment Variables & Portability (Linux / macOS / Windows+WSL2)
No personal filesystem paths are required anywhere in the repository. All examples run **completely offline** using `--use-fallback-only` or `--hla-table`. To connect optional external academic backbones, edit `configs/backbones.yaml` (or create a gitignored `configs/local_backbones.yaml`) or export:
- `NETMHCIIPAN_BIN` / `NETMHCSTABPAN_BIN` / `MIXMHC2PRED_BIN`: executable paths (auto-resolved from `configs/backbones.yaml` or `PATH`).
- `TCELL_BIGMHC_DIR`: path to local `KarchinLab/bigmhc` clone (`bat512..bat32768` EL models only; without it, Stage-2 runs cleanly with a visible `BIGMHC_EL_UNAVAILABLE_ZEROED` flag).
- `TCELL_WSL_DISTRO` / `TCELL_WSL_PYTHON`: optional WSL2 bridge settings on Windows hosts (Linux/macOS use native `sys.executable`).

---

## Quickstart CLI Examples (Copy-Paste Runnable)

All five commands below run out-of-the-box on a clean clone (use `--use-fallback-only` for instant deterministic scoring without DTU binaries, or omit it when `NetMHCpan-4.2` / `NetMHCIIpan-4.3` are installed):

```bash
# 1. CD8+ Clinical Oncology with Pre-Registered 5% Prior Calibration (TESLA regime)
tcell-approach run --track cd8 --regime cancer --engine-version v7.2 \
  --residual-model data/benchmark_h2h/models_v7_2/cd8_pruned_v7_2_manuscript_le2023.joblib \
  --calibration-prior regime_clinical \
  --hla-table examples/precomputed_hla_cd8.tsv \
  --input examples/cancer_cd8.tsv --output-dir outputs/demo_cd8_cancer

# 2. CD8+ Viral Candidates (instant offline mode, zero external binaries)
tcell-approach run --track cd8 --regime viral --engine-version v7.2 \
  --residual-model data/benchmark_h2h/models_v7_2/cd8_pruned_v7_2_manuscript_le2023.joblib \
  --use-fallback-only \
  --input examples/viral_cd8.tsv --output-dir outputs/demo_cd8_viral

# 3. CD4+ Untyped PBMC Direct Pan-24 Routing (zero dummy-allele leakage, B1)
tcell-approach run --track cd4 --regime viral --engine-version v7.2 \
  --cd4-mode promiscuous_panel --use-fallback-only \
  --input examples/pbmc_untyped_cd4.tsv --output-dir outputs/demo_cd4_pbmc

# 4. CD4+ 4-Digit Allele-Restricted Mode (with rank-preserving Platt or pruned Stage-2)
tcell-approach run --track cd4 --regime fungal --engine-version v7.2 \
  --cd4-mode allele_restricted --use-fallback-only \
  --residual-model data/benchmark_h2h/models_v7_2/cd4_pruned_v7_2_manuscript_le2023.joblib \
  --input examples/fungal_cd4.tsv --output-dir outputs/demo_cd4_4digit

# 5. Unified Dual-Track (CD8+ + CD4+) Vaccine Design with Step-3 Memory Fate & Portfolio Optimization
tcell-approach run --track dual --regime viral --engine-version v7.2 \
  --use-fallback-only --enable-memory-fate \
  --antigen-kinetics prime_boost_vaccine --delivery-route systemic_im --prime-boost-doses 2 \
  --input-cd8 examples/viral_cd8.tsv --input-cd4 examples/fungal_cd4.tsv \
  --optimize-string --output-dir outputs/demo_dual_vaccine
```

Every run writes `predictions.tsv`, Hive-partitioned `parquet/`, `portfolio.json`, `study_report.md`, and a SHA-256 `run_manifest.json`.

---

## Runnable Python Examples (`examples/`)

Every script in [`examples/`](examples/README.md) is self-contained and verified offline without third-party binaries:

| Script | Differentiator Demonstrated | Command |
|---|---|---|
| [`01_cd8_cancer_prior_calibration.py`](examples/01_cd8_cancer_prior_calibration.py) | Exact rank-preserving Bayes prior-shift sweep (`π = 0.02 → 0.50`, `Spearman = 1.000`) + Mondrian conformal vs. heuristic `[p_pop_low, p_pop_high]` inspection using frozen `v7.2.1` CD8⁺ bundle & `--hla-table` | `python examples/01_cd8_cancer_prior_calibration.py` |
| [`02_cd4_untyped_pbmc_pan24.py`](examples/02_cd4_untyped_pbmc_pan24.py) | Untyped PBMC (`HLA-II-PROMISCUOUS`) direct `Pan-24` routing (`B1`), verifying `dm_stability == 0.0` & `register_pfr == 0.0` alongside `Pan-24` promiscuity and entropy | `python examples/02_cd4_untyped_pbmc_pan24.py` |
| [`03_dual_track_vaccine_portfolio.py`](examples/03_dual_track_vaccine_portfolio.py) | Unified `DualTrackImmunogenicityEngine`, Tier-3 memory-fate `100%` abstention on unknown context vs. prime-boost vaccine context, and submodular portfolio + string-of-beads design | `python examples/03_dual_track_vaccine_portfolio.py` |
| [`04_tier2_clinical_safety_guardrails.py`](examples/04_tier2_clinical_safety_guardrails.py) | Tier-2 deterministic clinical safety policy: `MAGE-A3`/`Titin` cross-reactivity flag, human `IgG` Tregitope detection, metadata `HLA-LOH`/`B2M` veto separation (`p_cal_before_safety_veto`), and offline `SelfToleranceIndex` | `python examples/04_tier2_clinical_safety_guardrails.py` |
| [`05_reproduce_manuscript_audit.py`](examples/05_reproduce_manuscript_audit.py) | Programmatic inspection of `v7_2_1_manuscript_authoritative.json`: `TESLA 3B` `LOPO BSS`, `39`-test combined BH-FDR, `13D` `HLA-B*44:03` counterfactual rescue, and `13C` Berkson + acidic-bias forensics | `python examples/05_reproduce_manuscript_audit.py` |

---

## Architecture & Three-Tier Epistemic Scope

1. **Tier 1 — Empirically Validated Inference Core (`Steps 1–2`, `v7.2.1`):**
   - **CD8⁺ (`11` biophysical features + `2` train-only assay covariates):** `NetMHCpan-4.2` `50/50 BA+EL`, frozen `BigMHC-EL` allele z-score & positional attention summaries (`max`, `entropy`, `L2`), `NetMHCstabpan-1.0` `log_t_half`, `Auto-WT` Swiss-Prot SNV reconstruction, `L − 8` bulge geometry, TCR bulkiness, and self-peptidome TCR-face similarity inside a 5-fold group-disjoint monotonic-anchor + LightGBM residual + sign-constrained linear ensemble.
   - **CD4⁺ (`13` biophysical features + `2` train-only assay covariates + untyped PBMC bypass):** `NetMHCIIpan-4.3` `60BA/40EL` (`70BA/30EL` autoimmune), `Pan-24 DR/DP/DQ` stoichiometry-weighted Noisy-OR promiscuity & entropy, sequence-only proteolysis proxy (`cd4_apl_3d_score`), plus rank-preserving OOF Platt calibrator and direct PBMC routing.
2. **Tier 2 — Deterministic Clinical Safety & Policy Layer (`Gate G6`, `Gate G7`):**
   - Curated vital-organ cross-reactivity blocklists (`MAGE-A3/Titin`, `MAGE-A3/MAGE-A12`, `MBP_85_99`), human `IgG` Tregitopes, metadata-driven `HLA-LOH`/`B2M/JAK/TAP` vetoes, offline `10,596`-entry MS self-peptidome (`9,300` unique sequences), decoupled `--regime autoimmune`, and bit-identical `v3` backward compatibility (`Gate G7`).
3. **Tier 3 — Quarantined Hypothesis & Pilot Modules (Not Clinically Validated):**
   - **Step-3 Memory Fate & cDC1 Co-Licensing:** Read-only mechanistic hypothesis layer abstaining `100%` when antigen kinetics/delivery context is unknown (`Gate M4`).
   - **Optional `PANDORA 2.1 + ANM` 3D Inspection (`--run-pandora-top-k`):** Zero 3D features enter `v7.2.1` Stage-2 (`n = 20` pilot was statistically underpowered, MDE `+0.4279`).

---

## Third-Party Licensing & Reproducibility

`tcell-approach` is released under the **[MIT License](LICENSE)** and **does not redistribute** third-party academic binaries:

| Dependency | License | Role | Usage |
|---|---|---|---|
| `NetMHCpan-4.2`, `NetMHCIIpan-4.3`, `NetMHCstabpan-1.0` (DTU) | Academic non-commercial | Recommended presentation & stability backbones | Install locally / mount into container, or supply offline `--hla-table` |
| `BigMHC-EL` (`KarchinLab/bigmhc`, `bat512..bat32768` only) | MIT | Frozen MS-EL positional attention (`CD8⁺` Stage-2) | Clone locally (`TCELL_BIGMHC_DIR`); `im/` weights strictly excluded |
| `MHCflurry` / `Pepsickle` | Apache-2.0 / GPL-3.0 | Optional open-source presentation / cleavage adapters | Optional pip install |
| `PANDORA 2.1` + `MODELLER 10.x` | Apache-2.0 / Academic (`KEY_MODELLER`) | Optional Tier-3 post-hoc 3D inspection | Pass `KEY_MODELLER` via environment variable |
| `MixMHCpred-3.0`, `MixMHC2pred-2.1`, `PRIME-2.1` | Academic non-commercial | Benchmark comparators only (**not** required at runtime) | Optional for benchmark reproduction |

---

## Reproducing Manuscript Verification & Figures

```bash
# 1. Verify all 62 unit, clinical safety (Suite 5B), invariance (Gate G7), and v7.2.1 B1-B5 tests
pytest -v

# 2. Verify zero numeric drift (156/156 checks) across manuscript, supplement, tables & figures
python data/scripts/verify_manuscript_zero_drift.py

# 3. Re-generate publication Figures 1-5 (300 DPI PNG + vector PDF) & Tables (Markdown + LaTeX)
python data/scripts/generate_manuscript_figures_and_tables_v7_2_1.py

# 4. Full end-to-end rebuild from raw backbones (requires local DTU + BigMHC-EL tools)
python data/scripts/train_v7_2_manuscript_models_le2023.py
python data/scripts/build_v7_2_1_authoritative_manuscript_json.py
```

---

## Citation & Artifacts

- **Manuscript (English, submission-ready):** [`manuscript/manuscript_v7_2_1_clean.md`](manuscript/manuscript_v7_2_1_clean.md)
- **Supplementary Information (`Tables S1–S2`, `Notes S1–S3`):** [`manuscript/supplementary_information_v7_2_1.md`](manuscript/supplementary_information_v7_2_1.md)
- **Authoritative Verification JSON:** [`outputs/benchmark_v7_2/v7_2_1_manuscript_authoritative.json`](outputs/benchmark_v7_2/v7_2_1_manuscript_authoritative.json)
- **Sealed Prospective `2024–2025` Lockbox (`Suite 13`):** [`data/benchmark_h2h/lockbox_v7_2_suite13/`](data/benchmark_h2h/lockbox_v7_2_suite13/)
