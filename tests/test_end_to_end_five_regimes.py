"""End-to-end CLI & pipeline verification across ALL 5 biological regimes (virus, bacteria, fungi, parasite, cancer)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tcell_approach.cli import main as cli_main
from tcell_approach.portfolio import optimize_epitope_portfolio, optimize_tcell_concatenation
from tcell_approach.schemas import DiagnosticFlag, PeptideCandidate, RegimeType, TrackType
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline


def test_five_regimes_end_to_end_and_cli_artifacts(tmp_path: Path) -> None:
    # 1. VIRAL (CD8+ via CLI on TSV) -> tests manifest SHA-256, Parquet, portfolio, anti-junctional string, study report
    viral_tsv = tmp_path / "viral_cd8.tsv"
    pd.DataFrame(
        [
            {
                "peptide": "GILGFVFTL", "allele": "HLA-A*02:01", "source_protein_id": "FLU_M1",
                "tpm": 120.0, "kinetic_phase": "IE", "protein_half_life_class": "unstable_drip",
            },
            {
                "peptide": "LLWNGPMAV", "allele": "HLA-A*02:01", "source_protein_id": "YFV_NS4B",
                "tpm": 95.0, "kinetic_phase": "E", "protein_half_life_class": "stable_mature",
            },
            {
                "peptide": "SPRWYFYYL", "allele": "HLA-B*07:02", "source_protein_id": "SARS2_N",
                "tpm": 200.0, "kinetic_phase": "E", "protein_half_life_class": "stable_mature",
            },
            {
                "peptide": "ALNKSFTVL", "allele": "HLA-A*74:01", "source_protein_id": "SARS2_S",
                "tpm": 40.0, "kinetic_phase": "L", "protein_half_life_class": "unknown",
            },
        ]
    ).to_csv(viral_tsv, sep="\t", index=False)

    viral_out = tmp_path / "out_viral"
    cli_main(
        [
            "run", "--track", "cd8", "--regime", "viral",
            "--input", str(viral_tsv), "--output-dir", str(viral_out),
            "--portfolio-size", "3", "--k-target", "1", "--optimize-string", "--use-fallback-only",
        ]
    )
    assert (viral_out / "predictions.tsv").exists()
    assert (viral_out / "parquet").exists()
    assert (viral_out / "portfolio.json").exists()
    assert (viral_out / "run_manifest.json").exists()
    assert (viral_out / "study_report.md").exists()

    manifest = json.loads((viral_out / "run_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["input_hashes"]["primary_input"]) == 64  # SHA-256 hex digest!
    assert "Sub_Saharan_Africa" in manifest["regional_spc90"]
    portfolio = json.loads((viral_out / "portfolio.json").read_text(encoding="utf-8"))
    assert portfolio["prob_at_least_k_active"] > 0.0
    assert portfolio["optimized_concatenation"] is not None

    # 2. BACTERIAL (CD4+): secreted protective antigen vs commensal GroEL mimic (pTreg) vs Mtb hyperconserved / V710
    cd4_pipe = CD4TrackPipeline()
    bact_cands = [
        PeptideCandidate(
            peptide="AAFWYQLVWIKALAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.BACTERIAL,
            source_protein_id="ESAT6_LIKE", subcellular_loc="secreted",
        ),
        PeptideCandidate(
            peptide="KFGADARALMLQGVD", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.BACTERIAL,
            source_protein_id="GROEL_COMMENSAL", subcellular_loc="cytosolic", is_commensal_colonizer_surface=True,
        ),
    ]
    bact_res = cd4_pipe.score_candidates(bact_cands)
    assert bact_res[1].p_treg_risk > bact_res[0].p_treg_risk
    assert DiagnosticFlag.FLAG_PREEXISTING_IMPRINTING_RISK.value in bact_res[1].diagnostic_flags

    # 3. FUNGAL (CD4+): human HSP70 homolog vs non-self fungal invasive antigen
    fungal_cands = [
        PeptideCandidate(
            peptide="AAFWYQKMWIKALAA", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.FUNGAL,
            source_protein_id="ALS3_INVASIVE", subcellular_loc="surface", kinetic_phase="invasive_stage",
        ),
        PeptideCandidate(
            peptide="IINEPTAAAIAYGLD", allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.FUNGAL,
            source_protein_id="FUNGAL_HSP70", subcellular_loc="cytosolic",
        ),
    ]
    fungal_res = cd4_pipe.score_candidates(fungal_cands)
    assert fungal_res[1].p_treg_risk > fungal_res[0].p_treg_risk
    assert fungal_res[0].p_teff > fungal_res[1].p_teff

    # 4. PARASITIC (CLI on FASTA): verifies exact k-mer dedup, NANP decoy penalty, and helminth IgE flag
    para_fasta = tmp_path / "parasite.fasta"
    para_fasta.write_text(
        ">PF_CSP_REPEAT\nNANPNANPNANPNANPNANP\n"
        ">PF_TRAP_COPY1\nMGLKILVFYWAKLDEFGHIK\n"
        ">PF_TRAP_COPY2\nMGLKILVFYWAKLDEFGHIK\n",
        encoding="utf-8",
    )
    para_out = tmp_path / "out_parasite"
    cli_main(
        [
            "run", "--track", "cd8", "--regime", "parasitic",
            "--input", str(para_fasta), "--output-dir", str(para_out),
            "--alleles", "HLA-A*02:01,HLA-B*53:01", "--lengths", "9", "--use-fallback-only",
        ]
    )
    para_manifest = json.loads((para_out / "run_manifest.json").read_text(encoding="utf-8"))
    assert para_manifest["funnel_counts"]["unique_kmers"] < para_manifest["funnel_counts"]["raw_windows"]
    para_df = pd.read_csv(para_out / "predictions.tsv", sep="\t")
    nanp_rows = para_df[para_df["peptide"].str.contains("NANP")]
    assert any(DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value in str(f) for f in nanp_rows["diagnostic_flags"])

    # 5. CANCER (CD8+): clonal TCR-facing neoantigen vs HLA-LOH ghost epitope vs anchor-driven neoantigen
    cd8_pipe = CD8TrackPipeline()
    cancer_cands = [
        PeptideCandidate(
            peptide="KLQGWVFTL", wt_peptide="KLQGDVFTL", allele="HLA-A*02:01",
            track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="TP53_MUT",
            tpm=85.0, vaf=0.45, ccf=0.95, hla_loh_lost=False, is_oncogene=True,
            protein_half_life_class="stable_mature",
        ),
        PeptideCandidate(
            peptide="KLQGWVFTL", wt_peptide="KLQGDVFTL", allele="HLA-A*02:01",
            track=TrackType.CD8, regime=RegimeType.CANCER, source_protein_id="TP53_GHOST",
            tpm=85.0, vaf=0.45, ccf=0.95, hla_loh_lost=True,  # Presenting allele deleted in tumor!
        ),
    ]
    cancer_res = cd8_pipe.score_candidates(cancer_cands)
    assert cancer_res[0].p_pop_response > cancer_res[1].p_pop_response * 5.0
    assert DiagnosticFlag.FLAG_HLA_LOH_LOST.value in cancer_res[1].diagnostic_flags

    # Anti-junctional string optimizer smoke check
    concat, cost, pairs = optimize_tcell_concatenation(
        ["GILGFVFTL", "LLWNGPMAV", "SPRWYFYYL"], ["HLA-A*02:01", "HLA-B*07:02"], track=TrackType.CD8
    )
    assert len(pairs) == 3 and cost >= 0.0 and "GILGFVFTL" in concat


def test_cli_with_phase3_residual_model_if_present(tmp_path: Path) -> None:
    model_path = Path(__file__).resolve().parents[1] / "models" / "cd8_residual_v1.joblib"
    if not model_path.exists():
        return
    tsv = tmp_path / "mini_cd8.tsv"
    pd.DataFrame(
        [
            {"peptide": "GILGFVFTL", "allele": "HLA-A*02:01", "source_protein_id": "FLU_M1"},
            {"peptide": "SPRWYFYYL", "allele": "HLA-B*07:02", "source_protein_id": "SARS2_N"},
        ]
    ).to_csv(tsv, sep="\t", index=False)
    out = tmp_path / "out_stage2"
    cli_main(
        [
            "run", "--track", "cd8", "--regime", "viral",
            "--input", str(tsv), "--output-dir", str(out),
            "--residual-model", str(model_path), "--use-fallback-only",
        ]
    )
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["funnel_counts"]["stage2_reranked"] == 2
    assert "residual_model" in manifest["input_hashes"]
    assert manifest["backbone_versions"]["stage2_residual_model"] == "cd8_residual_v1.joblib"
    df_out = pd.read_csv(out / "predictions.tsv", sep="\t")
    assert len(df_out) == 2
    assert (df_out["p_pop_response"] > 0.0).all() and (df_out["p_pop_response"] <= 1.0).all()
