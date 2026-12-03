# Runnable Examples — `tcell-approach v7.2.1`

All examples in this directory run **100% offline** on a clean clone (no DTU academic binary installation or GPU required).

## Sample Input Tables

| File | Track | Purpose |
|---|---|---|
| `cancer_cd8.tsv` | `CD8⁺` | Clinical neoantigen cases including clean SNVs (`TP53`, `KRAS`), metadata `HLA-LOH` escape (`hla_loh_lost=True`), and `MAGE-A3` neurotoxicity risk |
| `precomputed_hla_cd8.tsv` | `CD8⁺` | Precomputed `NetMHCpan-4.2` + `NetMHCstabpan-1.0` table for offline `--hla-table` execution |
| `viral_cd8.tsv` | `CD8⁺` | Viral vaccine candidates (`Flu M1`, `YFV NS4B`, `SARS-CoV-2 N/S`) with native flanks |
| `fungal_cd4.tsv` | `CD4⁺` | 4-digit HLA-DR/DP/DQ candidates including an `IgG` Tregitope mimic (`PAVLQSSGLYSLSSV`) |
| `pbmc_untyped_cd4.tsv` | `CD4⁺` | Untyped PBMC `15-mer` peptides using native `HLA-II-PROMISCUOUS` / `HLA-II` allele tokens |

## Python API Examples (Run from Repository Root)

```bash
python examples/01_cd8_cancer_prior_calibration.py
python examples/02_cd4_untyped_pbmc_pan24.py
python examples/03_dual_track_vaccine_portfolio.py
python examples/04_tier2_clinical_safety_guardrails.py
python examples/05_reproduce_manuscript_audit.py
```

## CLI Smoke Commands (Offline)

```bash
# Clinical CD8+ cancer with precomputed HLA table & 5% oncology prior
tcell-approach run --track cd8 --regime cancer --engine-version v7.2 \
  --residual-model data/benchmark_h2h/models_v7_2/cd8_pruned_v7_2_manuscript_le2023.joblib \
  --calibration-prior regime_clinical \
  --hla-table examples/precomputed_hla_cd8.tsv \
  --input examples/cancer_cd8.tsv --output-dir outputs/demo_cd8_cancer

# Untyped PBMC CD4+ Pan-24 direct bypass (B1)
tcell-approach run --track cd4 --regime viral --engine-version v7.2 \
  --cd4-mode promiscuous_panel --use-fallback-only \
  --input examples/pbmc_untyped_cd4.tsv --output-dir outputs/demo_cd4_pbmc

# Dual-track CD8+ + CD4+ prime-boost vaccine portfolio & string-of-beads construct
tcell-approach run --track dual --regime viral --engine-version v7.2 \
  --use-fallback-only --enable-memory-fate \
  --antigen-kinetics prime_boost_vaccine --delivery-route systemic_im --prime-boost-doses 2 \
  --input-cd8 examples/viral_cd8.tsv --input-cd4 examples/fungal_cd4.tsv \
  --optimize-string --output-dir outputs/demo_dual_vaccine
```
