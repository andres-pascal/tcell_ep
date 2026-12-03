# Curación Offline de Datasets Públicos (Sin APIs Vivas en Producción)

Para entrenar el **Reranker Residual ML (Fase 3)** o indexar el **Autopeptidoma Completo $\mathcal{S}_{\text{HLA}}$** de forma 100% reproducible, descarga los archivos localmente y registra sus hashes SHA-256 en `run_manifest.json`:

1. **Etiquetas de Inmunogenicidad T (CD8⁺ y CD4⁺):**
   - **IEDB** (`tcell_full_v3.zip` / exportaciones curadas con `assay_type`, `n_donors_tested`, `n_donors_responded`).
   - **CEDAR** (oncología / neoepítopos con contraparte `wt_peptide`).
   - **TESLA** (Wells et al., *Cell* 2020) y cohorte armonizada **Müller et al.** (*Immunity* 2023).
2. **Inmunopeptidómica MS-EL y Autopeptidoma Sano:**
   - **HLA Ligand Atlas** (tejidos sanos humanos, marcado como `ms_confirmed_hla_ligand_atlas=True` — bandera positiva, nunca filtro excluyente).
   - **SysteMHC Atlas v2.0** (ligandos naturales HLA-I y HLA-II).
3. **Expresión Unicelular para Seguridad *Off-Target*:**
   - **Human Protein Atlas (HPA) Single Cell RNA** (`rna_single_cell_type.tsv`): calcular el **máximo / p99** sobre linajes críticos (`cardiomyocytes`, `excitatory/inhibitory neurons`, `hepatocytes`, `alveolar/airway epithelial`, `pancreatic endocrine`) y alimentar la columna `scrna_p99_critical` del autopeptidoma.
4. **Estructuras 3D de Antígenos Fuente (para APL 3D y Cooperación T–B en CPU):**
   - Descargar `AF-<UniProtID>-F1-model_v4.pdb` desde AlphaFold DB o `.cif` desde RCSB PDB en `data/cache/structures/`.
