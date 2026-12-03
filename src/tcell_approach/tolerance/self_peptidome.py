"""HLA-restricted human & microbiome self-peptidome catalog with single-cell safety annotations.

Key hardened design rules:
- Stores single-cell critical-organ p99/max expression (cardiomyocytes, neurons, hepatocytes,
  lung epithelium, islets) rather than bulk tissue medians (defeating MAGE-A3/MAGE-A12 blindness).
- Uses HLA Ligand Atlas MS confirmation strictly as a positive risk flag, NEVER as an exclusionary filter.
- Supports loading custom UniProt + thymic ncORF/ERE + HPA scRNA-seq + HLA Ligand Atlas TSV/Parquet files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SelfPeptideEntry:
    peptide: str
    canonical_allele: str
    gene_symbol: str
    core_9mer: str | None = None
    thymic_mtec_weight: float = 0.5       # [0, 1] AIRE/FEZF2/mimetic cell expression weight
    scrna_p99_critical: float = 0.0       # Normalized TPM / expression p99 in vital cell lineages
    critical_lineage: str = "none"        # cardiomyocyte | neuron | hepatocyte | lung | islet | ubiquitous
    ms_confirmed_hla_ligand_atlas: bool = False
    source_catalog: str = "human_canonical"  # human_canonical | thymic_ncorf_ere | commensal_microbiome


# Published human IgG pan-DR Tregitope sequences (De Groot et al., Blood 2008; Cousens et al., 2013)
HUMAN_IGG_TREGITOPE_MOTIFS: dict[str, tuple[str, ...]] = {
    "TREGITOPE_009_IGHG": ("GGLVQPGGSLRLSCA", "LVQPGGSLR", "VQPGGSLRL"),
    "TREGITOPE_029_IGHV": ("MHWVRQAPGKGLEWV", "WVRQAPGKG", "VRQAPGKGL", "MHWVRQAPG"),
    "TREGITOPE_084_IGHG": ("LQMNSLRAEDTAVYY", "MNSLRAEDT", "LRAEDTAVY"),
    "TREGITOPE_167_IGHG": ("PAVLQSSGLYSLSSVVTVPSSSLGTQ", "LQSSGLYSL", "YSLSSVVTV", "SSVVTVPSS"),
    "TREGITOPE_289_IGHG": ("EEQYNSTYRVVSVLTVLHQDW", "YNSTYRVVS", "YRVVSVLTV", "VVSVLTVLH"),
    "TREGITOPE_730_IGHG": ("FNWYVDGVEVHNAKTKP", "WYVDGVEVH", "VDGVEVHNA"),
}


def detect_human_igg_tregitope(peptide: str, core_9mer: str | None = None) -> tuple[bool, str]:
    """Detect conserved pan-DR human IgG Tregitopes (exact 9-mer or >=8/9 identity in peptide/core)."""
    pep = peptide.strip().upper()
    core = (core_9mer or "").strip().upper()
    for name, motifs in HUMAN_IGG_TREGITOPE_MOTIFS.items():
        full_seq = motifs[0]
        # Exact overlap of >=9 aa with canonical Tregitope sequence
        if len(pep) >= 9 and (pep in full_seq or full_seq in pep):
            return True, name
        for m in motifs[1:]:
            if m in pep or (core and m == core):
                return True, name
            if len(m) == 9 and len(pep) >= 9:
                for i in range(len(pep) - 8):
                    sub = pep[i : i + 9]
                    if sum(1 for a, b in zip(sub, m) if a == b) >= 8:
                        return True, name
    return False, ""


def build_default_self_peptidome() -> list[SelfPeptideEntry]:
    """Return a curated built-in starter catalog including iconic clinical cross-reactivity & Treg benchmarks."""
    return [
        # --- Iconic CD8+ clinical cross-reactivity & self-tolerance benchmarks ---
        SelfPeptideEntry(
            peptide="KMAELVHFL",
            canonical_allele="HLA-A*02:01",
            gene_symbol="MAGEA12",
            thymic_mtec_weight=0.25,
            scrna_p99_critical=42.0,  # Expressed in rare brain neuron subpopulation (diluted in bulk RNA!)
            critical_lineage="neuron",
            ms_confirmed_hla_ligand_atlas=False,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="ESDPIVAQY",
            canonical_allele="HLA-A*01:01",
            gene_symbol="TTN",
            thymic_mtec_weight=0.40,
            scrna_p99_critical=850.0,  # Massive expression in beating cardiomyocytes
            critical_lineage="cardiomyocyte",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="EAAGIGILTV",
            canonical_allele="HLA-A*02:01",
            gene_symbol="MLANA",
            thymic_mtec_weight=0.30,
            scrna_p99_critical=180.0,
            critical_lineage="melanocyte",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="ALWGPDPAAA",
            canonical_allele="HLA-A*02:01",
            gene_symbol="INS",
            thymic_mtec_weight=0.85,
            scrna_p99_critical=950.0,
            critical_lineage="islet",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="LLDFVRFMGV",
            canonical_allele="HLA-A*02:01",
            gene_symbol="ACTB_LIKE",
            thymic_mtec_weight=0.95,
            scrna_p99_critical=600.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="KLVANNTRL",
            canonical_allele="HLA-A*02:01",
            gene_symbol="HSP90AA1",
            thymic_mtec_weight=0.92,
            scrna_p99_critical=420.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="FLLTRILTI",
            canonical_allele="HLA-A*02:01",
            gene_symbol="TUBB_HOMOLOG",
            thymic_mtec_weight=0.90,
            scrna_p99_critical=380.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        # --- Iconic CD4+ human self-peptides, IgG Tregitopes & commensal microbiome mimics ---
        # IgG Fc Tregitope-289 motif (EEQYNSTYR / FNWYVDGVEVHNAKTKP)
        SelfPeptideEntry(
            peptide="EEQYNSTYRVVSVLT",
            core_9mer="YNSTYRVVS",
            canonical_allele="HLA-DRB1*04:01",
            gene_symbol="IGHG1",
            thymic_mtec_weight=0.95,
            scrna_p99_critical=500.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="PAVLQSSGLYSLSSV",
            core_9mer="LQSSGLYSL",
            canonical_allele="HLA-DRB1*04:01",
            gene_symbol="IGHG1_TREG2",
            thymic_mtec_weight=0.95,
            scrna_p99_critical=500.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="VALQSSGLYSLKQ",
            core_9mer="LQSSGLYSL",
            canonical_allele="HLA-DRB1*04:01",
            gene_symbol="IGHG2_TREG",
            thymic_mtec_weight=0.92,
            scrna_p99_critical=480.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="KILQSSGLYSLAA",
            core_9mer="LQSSGLYSL",
            canonical_allele="HLA-DRB1*04:01",
            gene_symbol="IGHG3_TREG",
            thymic_mtec_weight=0.90,
            scrna_p99_critical=450.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        # Human eukaryotic fungal homolog (HSP70 / ENO1 conserved core)
        SelfPeptideEntry(
            peptide="IINEPTAAAIAYGLD",
            core_9mer="INEPTAAAI",
            canonical_allele="HLA-DRB1*01:01",
            gene_symbol="HSPA8",
            thymic_mtec_weight=0.96,
            scrna_p99_critical=720.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="YINEPTAAAIAYG",
            core_9mer="INEPTAAAI",
            canonical_allele="HLA-DRB1*01:01",
            gene_symbol="HSPA1A",
            thymic_mtec_weight=0.94,
            scrna_p99_critical=650.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="VINEPTAAAIAYG",
            core_9mer="INEPTAAAI",
            canonical_allele="HLA-DRB1*01:01",
            gene_symbol="HSPA5",
            thymic_mtec_weight=0.91,
            scrna_p99_critical=600.0,
            critical_lineage="ubiquitous",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        # Commensal microbiome conserved bacterial GroEL / HSP60 mimic
        SelfPeptideEntry(
            peptide="KFGADARALMLQGVD",
            core_9mer="FGADARALM",
            canonical_allele="HLA-DRB1*01:01",
            gene_symbol="MICROBIOME_GROEL_1",
            thymic_mtec_weight=0.20,
            scrna_p99_critical=0.0,
            critical_lineage="none",
            ms_confirmed_hla_ligand_atlas=False,
            source_catalog="commensal_microbiome",
        ),
        SelfPeptideEntry(
            peptide="RFGADARALMLQG",
            core_9mer="FGADARALM",
            canonical_allele="HLA-DRB1*01:01",
            gene_symbol="MICROBIOME_GROEL_2",
            thymic_mtec_weight=0.20,
            scrna_p99_critical=0.0,
            critical_lineage="none",
            ms_confirmed_hla_ligand_atlas=False,
            source_catalog="commensal_microbiome",
        ),
        SelfPeptideEntry(
            peptide="KFGADARALMLEN",
            core_9mer="FGADARALM",
            canonical_allele="HLA-DRB1*01:01",
            gene_symbol="HSPD1_HUMAN",
            thymic_mtec_weight=0.90,
            scrna_p99_critical=400.0,
            critical_lineage="cardiomyocyte",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        # Insulin B:9-23 secondary register self-mimicry example (HLA-DQ / DR)
        SelfPeptideEntry(
            peptide="SHLVEALYLVCGERG",
            core_9mer="LVEALYLVC",
            canonical_allele="HLA-DQA1*03:01-DQB1*03:02",
            gene_symbol="INS",
            thymic_mtec_weight=0.80,
            scrna_p99_critical=950.0,
            critical_lineage="islet",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        SelfPeptideEntry(
            peptide="SHLVEALYLVCGERG",
            core_9mer="VEALYLVCG",
            canonical_allele="HLA-DQA1*03:01-DQB1*03:02",
            gene_symbol="INS_REG2",
            thymic_mtec_weight=0.75,
            scrna_p99_critical=950.0,
            critical_lineage="islet",
            ms_confirmed_hla_ligand_atlas=True,
            source_catalog="human_canonical",
        ),
        # --- Conserved human gut/skin commensal microbiome CD8+ & CD4+ housekeeping motifs (GroEL/DnaK/EF-Tu) ---
        SelfPeptideEntry("SLIGRLEEL", "HLA-A*02:01", "ECOLI_GROEL", None, 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("KLLPGLVSL", "HLA-A*02:01", "BACTEROIDES_EFTU", None, 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("ALQDGVTVL", "HLA-A*02:01", "STAPH_DNAK", None, 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("RPRNLVTLL", "HLA-B*07:02", "FAECALIBACT_RPOB", None, 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("KTDVLKAKY", "HLA-A*01:01", "STREP_GROEL", None, 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("VVDQIKKAL", "HLA-A*02:01", "LACTOBACILLUS_DNAK", None, 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("AAAVKFGADARALML", "HLA-DRB1*04:01", "ECOLI_GROEL_II", "FGADARALM", 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("GIVHVSAKDKGTGRE", "HLA-DRB1*03:01", "BACTEROIDES_DNAK_II", "VHVSAKDKG", 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("LVIYAAKIGAGTVVT", "HLA-DRB1*07:01", "FAECALIBACT_EFTU_II", "IYAAKIGAG", 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
        SelfPeptideEntry("KVEAIKAGANVLLTT", "HLA-DRB1*15:01", "STAPH_GROEL_II", "IKAGANVLL", 0.45, 0.0, "commensal_microbiome", False, "commensal_microbiome"),
    ]


def load_self_peptidome_table(path: str | Path) -> list[SelfPeptideEntry]:
    """Load custom HLA-restricted self-peptidome from TSV/TSV.GZ/CSV/Parquet."""
    p = Path(path)
    name_low = p.name.lower()
    if name_low.endswith(".parquet"):
        df = pd.read_parquet(p)
    elif name_low.endswith(".tsv") or name_low.endswith(".tsv.gz"):
        df = pd.read_csv(p, sep="\t")
    else:
        df = pd.read_csv(p)
    entries: list[SelfPeptideEntry] = []
    for row in df.itertuples(index=False):
        pep = str(getattr(row, "peptide")).strip().upper()
        mhc_cls = str(getattr(row, "mhc_class", ""))
        core = (
            str(getattr(row, "core_9mer")).strip().upper()
            if hasattr(row, "core_9mer") and pd.notna(getattr(row, "core_9mer"))
            else None
        )
        # For Class II MS-confirmed self-peptides without pre-aligned core, take central 9-mer window
        if core is None and mhc_cls == "II" and len(pep) >= 9:
            mid = (len(pep) - 9) // 2
            core = pep[mid : mid + 9]
        entries.append(
            SelfPeptideEntry(
                peptide=pep,
                canonical_allele=str(getattr(row, "canonical_allele")).strip(),
                gene_symbol=str(getattr(row, "gene_symbol", "unknown")),
                core_9mer=core,
                thymic_mtec_weight=float(getattr(row, "thymic_mtec_weight", 0.65)),
                scrna_p99_critical=float(getattr(row, "scrna_p99_critical", 0.0)),
                critical_lineage=str(getattr(row, "critical_lineage", "none")),
                ms_confirmed_hla_ligand_atlas=bool(getattr(row, "ms_confirmed_hla_ligand_atlas", False)),
                source_catalog=str(getattr(row, "source_catalog", "human_canonical")),
            )
        )
    return entries


def load_real_or_default_self_peptidome(curated_path: str | Path | None = None) -> list[SelfPeptideEntry]:
    """Merge curated clinical benchmarks with real offline MS/HPA self-peptidome if present."""
    defaults = build_default_self_peptidome()
    repo_default = Path(__file__).resolve().parents[3] / "data" / "curated" / "self_peptidome_real.tsv.gz"
    target = Path(curated_path) if curated_path is not None else repo_default
    if target.exists():
        real_entries = load_self_peptidome_table(target)
        return defaults + real_entries
    return defaults
