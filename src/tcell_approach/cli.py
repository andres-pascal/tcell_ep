"""Command-line interface (`tcell-approach`) ready for Nextflow/Snakemake and interactive scientific study."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tcell_approach.adapters import ExternalTSVAdapter, build_configured_adapters
from tcell_approach.adapters.base import SubprocessRunner
from tcell_approach.config import load_backbones_config
from tcell_approach.evaluation import generate_study_markdown_report
from tcell_approach.models.memory_fate import MemoryFateModel
from tcell_approach.portfolio import (
    optimize_dual_memory_portfolio,
    optimize_dual_track_concatenation,
    optimize_epitope_portfolio,
    optimize_tcell_concatenation,
)
from tcell_approach.preprocessing import deduplicate_proteome_kmers, write_partitioned_parquet
from tcell_approach.provenance import (
    build_run_manifest,
    canonicalize_allele,
    compute_dual_regional_spc90,
    compute_regional_spc90,
    save_run_manifest,
)
from tcell_approach.schemas import (
    APCSignal2State,
    AntigenKinetics,
    CytokineMilieu,
    DeliveryTissueRoute,
    DiagnosticFlag,
    HostContext,
    HostOntogenyStage,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    RunTrackMode,
    TrackType,
)
from tcell_approach.structure3d import (
    AnisotropicNetworkModelCPU,
    PandoraCPUAdapter,
    compute_class2_atomic_3d_descriptors,
)
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks import DualTrackImmunogenicityEngine
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline


def _read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, list[str]] = {}
    cur_id: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            cur_id = s[1:].split()[0]
            records[cur_id] = []
        elif cur_id is not None:
            records[cur_id].append(s)
    return {k: "".join(v) for k, v in records.items()}


def _load_candidates_from_tsv(
    path: Path,
    track: TrackType | None,
    regime: RegimeType,
) -> list[PeptideCandidate]:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep)
    cands: list[PeptideCandidate] = []
    for row in df.to_dict(orient="records"):
        bcell_raw = row.get("bcell_epitope_residues")
        bcell_list: list[int] = []
        if isinstance(bcell_raw, str) and bcell_raw.strip():
            bcell_list = [int(x) for x in bcell_raw.split(",") if x.strip().isdigit()]

        def _opt(key: str, default=None):
            val = row.get(key, default)
            return default if pd.isna(val) else val

        row_track_raw = _opt("track")
        if track is not None:
            cand_track = track
        elif row_track_raw is not None:
            cand_track = TrackType(str(row_track_raw).strip().lower())
        else:
            # Infer CD8 vs CD4 from allele locus when unified dual TSV omits track column
            al_up = str(row["allele"]).strip().upper()
            cand_track = TrackType.CD4 if any(k in al_up for k in ("DRB", "DQA", "DQB", "DPA", "DPB")) else TrackType.CD8

        cands.append(
            PeptideCandidate(
                peptide=str(row["peptide"]).strip(),
                allele=str(row["allele"]).strip(),
                track=cand_track,
                regime=regime,
                source_protein_id=str(_opt("source_protein_id", "unknown")),
                source_position=int(_opt("source_position")) if _opt("source_position") is not None else None,
                flank_n=str(_opt("flank_n", "")),
                flank_c=str(_opt("flank_c", "")),
                wt_peptide=str(_opt("wt_peptide")) if _opt("wt_peptide") is not None else None,
                tpm=float(_opt("tpm")) if _opt("tpm") is not None else None,
                vaf=float(_opt("vaf")) if _opt("vaf") is not None else None,
                ccf=float(_opt("ccf")) if _opt("ccf") is not None else None,
                hla_loh_lost=bool(_opt("hla_loh_lost")) if _opt("hla_loh_lost") is not None else None,
                b2m_jak_tap_altered=bool(_opt("b2m_jak_tap_altered")) if _opt("b2m_jak_tap_altered") is not None else None,
                is_oncogene=bool(_opt("is_oncogene", False)),
                in_presentation_hotspot=bool(_opt("in_presentation_hotspot", False)),
                protein_half_life_class=str(_opt("protein_half_life_class", "unknown")),
                subcellular_loc=str(_opt("subcellular_loc", "unknown")),
                kinetic_phase=str(_opt("kinetic_phase", "unknown")),
                is_multigene_variable_family=bool(_opt("is_multigene_variable_family", False)),
                is_hyperconserved_pathogen_epitope=bool(_opt("is_hyperconserved_pathogen_epitope", False)),
                is_commensal_colonizer_surface=bool(_opt("is_commensal_colonizer_surface", False)),
                is_helminth_secreted=bool(_opt("is_helminth_secreted", False)),
                is_noncanonical_nuorf=bool(_opt("is_noncanonical_nuorf", False)),
                pdb_path=str(_opt("pdb_path")) if _opt("pdb_path") is not None else None,
                pdb_chain=str(_opt("pdb_chain", "A")),
                bcell_epitope_residues=bcell_list,
                construct_id=str(_opt("construct_id")) if _opt("construct_id") is not None else None,
                constitutive_proteasome_score=(
                    float(_opt("constitutive_proteasome_score"))
                    if _opt("constitutive_proteasome_score") is not None
                    else None
                ),
                expression_persistence_phase=str(_opt("expression_persistence_phase", "unknown")),
                tissue_expression_compartment=str(_opt("tissue_expression_compartment", "unknown")),
                memory_label=int(_opt("memory_label")) if _opt("memory_label") is not None else None,
                memory_phenotype_label=(
                    str(_opt("memory_phenotype_label")) if _opt("memory_phenotype_label") is not None else None
                ),
                timepoint_days=int(_opt("timepoint_days")) if _opt("timepoint_days") is not None else None,
            )
        )
    return cands


def _build_host_context(args: argparse.Namespace) -> HostContext:
    return HostContext(
        ontogeny_stage=HostOntogenyStage(getattr(args, "ontogeny_stage", "adult_exposome")),
        apc_signal2_state=APCSignal2State(getattr(args, "apc_state", "mature_adjuvanted")),
        cd4_mode=str(getattr(args, "cd4_mode", "allele_restricted")),
        calibration_prior_mode=str(getattr(args, "calibration_prior", "auto")),
        target_prevalence=getattr(args, "target_prevalence", None),
        antigen_kinetics=AntigenKinetics(getattr(args, "antigen_kinetics", "unknown")),
        delivery_tissue_route=DeliveryTissueRoute(getattr(args, "delivery_route", "unknown")),
        cytokine_milieu=CytokineMilieu(getattr(args, "cytokine_milieu", "unspecified")),
        cd4_help_available=getattr(args, "cd4_help_prior", None),
        prime_boost_doses=int(getattr(args, "prime_boost_doses", 1)),
    )


def _run_pandora_top_k(
    predictions: list[IntegrativePrediction],
    candidates: list[PeptideCandidate],
    top_k: int,
    out_dir: Path,
    backbones_config: str | None,
    backbone_versions: dict[str, str],
    funnel_counts: dict[str, int],
) -> int:
    bcfg = load_backbones_config(Path(backbones_config) if backbones_config else None)
    p_cfg = bcfg.get("structure3d", {}).get("pandora", {})
    exec_cfg = bcfg.get("execution", {})
    pandora = PandoraCPUAdapter(
        binary_path=str(p_cfg.get("binary_path", "$HOME/miniconda3/envs/tcell_bio/bin/pandora-run")),
        runner=SubprocessRunner(
            mode=str(exec_cfg.get("mode", "auto")),
            wsl_distro=str(exec_cfg.get("wsl_distro", "Ubuntu-24.04")),
        ),
        loop_models=int(p_cfg.get("loop_models", 2)),
        clip_c_domain=bool(p_cfg.get("clip_c_domain", True)),
    )
    if not pandora.is_available():
        return 0

    backbone_versions["pandora"] = f"{p_cfg.get('version', '2.1')}+modeller-{p_cfg.get('modeller_version', '10.8')}"
    wt_by_key = {
        (c.peptide.strip().upper(), canonicalize_allele(c.allele).canonical_allele): c.wt_peptide
        for c in candidates
        if c.wt_peptide
    }
    ok_sorted = sorted([p for p in predictions if p.status == "OK"], key=lambda x: x.p_pop_response, reverse=True)
    struct_dir = out_dir / "structures_3d"
    anm_model = AnisotropicNetworkModelCPU()
    modeled = 0
    contrasts_run = 0
    for pred in ok_sorted[:top_k]:
        c_start = int(pred.features.get("core_start_idx", 0))
        wt_seq = wt_by_key.get((pred.peptide, pred.canonical_allele))
        ref_pep: str | None = None
        ref_role = "critical_organ_self"
        ref_scrna = 0.0
        if wt_seq and wt_seq.strip().upper() != pred.peptide:
            ref_pep = wt_seq.strip().upper()
            ref_role = "wt_neoantigen"
        elif (
            pred.nearest_self_peptide
            and pred.nearest_self_scrna_p99_critical is not None
            and pred.nearest_self_scrna_p99_critical >= 10.0
            and (pred.nearest_self_tcr_similarity or 0.0) >= 0.70
        ):
            ref_pep = pred.nearest_self_peptide.strip().upper()
            ref_role = "critical_organ_self"
            ref_scrna = float(pred.nearest_self_scrna_p99_critical)

        if ref_pep:
            mres, _, c3d = pandora.model_pmhc_contrast(
                candidate_peptide=pred.peptide,
                reference_peptide=ref_pep,
                canonical_allele=pred.canonical_allele,
                track=pred.track,
                output_dir=struct_dir,
                cand_core_start=c_start,
                ref_core_start=c_start if ref_role == "wt_neoantigen" else 0,
                reference_role=ref_role,
                ref_scrna_p99=ref_scrna,
            )
            if c3d.status == "OK":
                contrasts_run += 1
                pred.features["pmhc_3d_bulge_rmsd"] = c3d.tcr_backbone_bulge_rmsd
                pred.features["pmhc_3d_apex_shift"] = c3d.apex_shift_angstrom
                pred.features["pmhc_3d_delta_tcr_sasa"] = c3d.delta_tcr_sasa
                pred.features["pmhc_3d_elec_cosine"] = c3d.tcr_electrostatic_cosine
                pred.features["pmhc_3d_delta_gnm_rigidity"] = c3d.delta_gnm_anchor_rigidity
                pred.features["pmhc_3d_delta_contacts"] = float(c3d.delta_pmhc_contacts_45a)
                pred.features["pmhc_3d_mimicry_veto"] = 1.0 if c3d.structural_mimicry_veto else 0.0
                if c3d.structural_mimicry_veto:
                    if DiagnosticFlag.FLAG_3D_STRUCTURAL_MIMICRY_VETO.value not in pred.diagnostic_flags:
                        pred.diagnostic_flags = sorted(
                            set(pred.diagnostic_flags) | {DiagnosticFlag.FLAG_3D_STRUCTURAL_MIMICRY_VETO.value}
                        )
                    pred.p_pop_response = round(max(0.0005, pred.p_pop_response * 0.10), 4)
        else:
            mres = pandora.model_pmhc(
                peptide=pred.peptide,
                canonical_allele=pred.canonical_allele,
                track=pred.track,
                output_dir=struct_dir,
                core_start_idx=c_start,
            )
        if mres.status == "OK":
            modeled += 1
            pred.features["pmhc_3d_sasa_total"] = mres.peptide_sasa_total
            pred.features["pmhc_3d_tcr_sasa"] = mres.tcr_facing_sasa_total
            pred.features["pmhc_3d_tcr_sasa_frac"] = mres.tcr_facing_sasa_fraction
            pred.features["pmhc_3d_gnm_anchor_rigidity"] = mres.gnm_anchor_rigidity
            pred.features["pmhc_3d_catch_bond_proxy"] = mres.catch_bond_spring_proxy
            if mres.pdb_path is not None:
                mhc_cls = "I" if pred.track == TrackType.CD8 else "II"
                anm = anm_model.score_pmhc_anm_mechanics(
                    mres.pdb_path, mhc_class=mhc_cls, core_start_idx=c_start
                )
                pred.features["pmhc_3d_anm_peel"] = anm["anm_anchor_peel_compliance"]
                pred.features["pmhc_3d_anm_shear"] = anm["anm_shear_to_normal_anisotropy"]
                pred.features["pmhc_3d_anm_z_catch"] = anm["anm_z_catch_support"]
                if pred.track == TrackType.CD4:
                    c2_3d = compute_class2_atomic_3d_descriptors(
                        mres.pdb_path,
                        core_start_idx=c_start,
                        orientation=-1 if bool(pred.features.get("is_inverted_binding", 0.0)) else 1,
                    )
                    pred.features["pmhc2_nterm_hbonds"] = c2_3d["n_nterm_hbonds_intact"]
                    pred.features["pmhc2_pocket_burial"] = c2_3d["pocket_4p_burial_mean"]
                    pred.features["pmhc2_enm_delta_s_nc"] = c2_3d["enm_delta_s_nc"]
                    pred.features["pmhc2_3d_atomic_quality"] = c2_3d["cd4_3d_atomic_quality_score"]
    funnel_counts["pandora_3d_modeled"] = modeled
    funnel_counts["pandora_3d_contrasts"] = contrasts_run
    return modeled


def _export_predictions_tables(predictions: list[IntegrativePrediction], out_dir: Path) -> None:
    rows = []
    for p in predictions:
        d = p.model_dump(exclude={"features", "axis_contributions", "memory_fate"})
        d["diagnostic_flags"] = ";".join(p.diagnostic_flags)
        for ax, val in p.axis_contributions.items():
            d[f"axis_{ax}"] = val
        for fk in (
            "t_half_h", "rank_el", "rank_stab", "pmhc_3d_tcr_sasa", "pmhc_3d_catch_bond_proxy",
            "pmhc_3d_anm_z_catch", "pmhc_3d_anm_peel", "pmhc_3d_anm_shear",
            "pmhc_3d_bulge_rmsd", "pmhc_3d_elec_cosine", "pmhc_3d_mimicry_veto",
            "pmhc2_nterm_hbonds", "pmhc2_pocket_burial", "pmhc2_enm_delta_s_nc", "pmhc2_3d_atomic_quality",
            "v7_raw_rank_z", "v7_delta_neural", "v7_top_attn_pos", "v7_top_attn_weight",
            "esm2_mt_wt_l2", "esm2_mut_site_l2",
        ):
            if fk in p.features:
                d[fk] = p.features[fk]
        if p.memory_fate is not None:
            mf = p.memory_fate
            d["mem_p_durable"] = mf.p_memory_durable
            d["mem_p_pop_durable"] = mf.p_pop_durable_memory
            d["mem_p_tcm_tscm"] = mf.p_tcm_tscm
            d["mem_p_trm"] = mf.p_trm_potential
            d["mem_trm_c20s_vis"] = mf.p_trm_constitutive_visibility
            d["mem_p_tem_inflation"] = mf.p_tem_inflation
            d["mem_p_tfh"] = mf.p_tfh_memory
            d["mem_p_exhaustion"] = mf.p_exhaustion_risk
            d["mem_p_tpex"] = mf.p_tpex_stem_potential
            d["mem_p_slec_attrition"] = mf.p_slec_attrition_risk
            d["mem_cd4_help_licensing"] = mf.cd4_help_licensing_score
            d["mem_linked_group"] = mf.linked_antigen_group_id
            d["mem_linked_cd4_epitopes"] = ";".join(mf.linked_cd4_epitopes)
            d["mem_bystander_treg_supp"] = mf.bystander_treg_suppression
            d["mem_dominant_fate"] = mf.dominant_memory_fate
            d["mem_flags"] = ";".join(mf.memory_diagnostic_flags)
        rows.append(d)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "predictions.tsv", sep="\t", index=False)
    if not df_out.empty:
        write_partitioned_parquet(df_out, out_dir / "parquet", partition_cols=["canonical_allele"])


def _run_dual_pipeline_cli(args: argparse.Namespace) -> Path:
    regime = RegimeType(args.regime.lower())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    host_ctx = _build_host_context(args)
    linkage_mode = str(getattr(args, "linkage_mode", "same_antigen"))

    cd8_candidates: list[PeptideCandidate] = []
    cd4_candidates: list[PeptideCandidate] = []
    funnel_counts: dict[str, int] = {}
    input_paths: dict[str, Path] = {}

    if getattr(args, "input_cd8", None) or getattr(args, "input_cd4", None):
        if getattr(args, "input_cd8", None):
            p8 = Path(args.input_cd8)
            input_paths["input_cd8"] = p8
            cd8_candidates = _load_candidates_from_tsv(p8, TrackType.CD8, regime)
        if getattr(args, "input_cd4", None):
            p4 = Path(args.input_cd4)
            input_paths["input_cd4"] = p4
            cd4_candidates = _load_candidates_from_tsv(p4, TrackType.CD4, regime)
    else:
        if not args.input:
            raise ValueError("Provide --input (FASTA or unified TSV) or --input-cd8 / --input-cd4 for --track dual.")
        in_path = Path(args.input)
        input_paths["primary_input"] = in_path
        if in_path.suffix.lower() in {".fa", ".fasta", ".faa"}:
            proteins = _read_fasta(in_path)
            lens8 = tuple(int(x) for x in str(getattr(args, "lengths_cd8", "9")).split(","))
            lens4 = tuple(int(x) for x in str(getattr(args, "lengths_cd4", "15")).split(","))
            al8 = [a.strip() for a in str(getattr(args, "alleles_cd8", "HLA-A*02:01")).split(",") if a.strip()]
            al4 = [a.strip() for a in str(getattr(args, "alleles_cd4", "HLA-DRB1*01:01")).split(",") if a.strip()]
            k8 = deduplicate_proteome_kmers(proteins, lengths=lens8)
            k4 = deduplicate_proteome_kmers(proteins, lengths=lens4)
            for pep, occs in k8.occurrences.items():
                occ0 = occs[0]
                for al in al8:
                    cd8_candidates.append(
                        PeptideCandidate(
                            peptide=pep,
                            allele=al,
                            track=TrackType.CD8,
                            regime=regime,
                            source_protein_id=occ0.protein_id,
                            source_position=occ0.start_pos + 1,
                            flank_n=occ0.flank_n,
                            flank_c=occ0.flank_c,
                        )
                    )
            for pep, occs in k4.occurrences.items():
                occ0 = occs[0]
                for al in al4:
                    cd4_candidates.append(
                        PeptideCandidate(
                            peptide=pep,
                            allele=al,
                            track=TrackType.CD4,
                            regime=regime,
                            source_protein_id=occ0.protein_id,
                            source_position=occ0.start_pos + 1,
                            flank_n=occ0.flank_n,
                            flank_c=occ0.flank_c,
                        )
                    )
            funnel_counts["raw_proteins"] = len(proteins)
            funnel_counts["cd8_unique_kmers"] = k8.unique_kmer_count
            funnel_counts["cd4_unique_kmers"] = k4.unique_kmer_count
        else:
            all_cands = _load_candidates_from_tsv(in_path, None, regime)
            cd8_candidates = [c for c in all_cands if c.track == TrackType.CD8]
            cd4_candidates = [c for c in all_cands if c.track == TrackType.CD4]

    funnel_counts["cd8_input_candidates"] = len(cd8_candidates)
    funnel_counts["cd4_input_candidates"] = len(cd4_candidates)

    self_entries = load_real_or_default_self_peptidome(args.self_peptidome)
    self_index = SelfToleranceIndex(entries=self_entries)
    funnel_counts["self_peptidome_entries"] = len(self_entries)

    cd8_rm = getattr(args, "cd8_residual_model", None)
    cd4_rm = getattr(args, "cd4_residual_model", None)
    if cd8_rm:
        input_paths["cd8_residual_model"] = Path(cd8_rm)
    if cd4_rm:
        input_paths["cd4_residual_model"] = Path(cd4_rm)
    if args.self_peptidome:
        input_paths["self_peptidome"] = Path(args.self_peptidome)

    engine = DualTrackImmunogenicityEngine(
        self_index=self_index,
        host_context=host_ctx,
        backbones_cfg_path=args.backbones_config,
        use_fallback_only=args.use_fallback_only,
        cd8_residual_model_path=cd8_rm,
        cd4_residual_model_path=cd4_rm,
        engine_version=str(getattr(args, "engine_version", "auto")),
    )
    res = engine.score_dual(
        cd8_candidates=cd8_candidates,
        cd4_candidates=cd4_candidates,
        regime=regime,
        host_context=host_ctx,
        linkage_mode=linkage_mode,
    )
    cd8_preds: list[IntegrativePrediction] = res["cd8_predictions"]
    cd4_preds: list[IntegrativePrediction] = res["cd4_predictions"]
    all_preds: list[IntegrativePrediction] = res["all_predictions"]
    backbone_versions: dict[str, str] = res["backbone_versions"]
    funnel_counts.update(res["funnel_counts"])

    cd8_hyd = (
        engine.cd8_pipeline.last_hydrated_candidates_
        if len(engine.cd8_pipeline.last_hydrated_candidates_) == len(cd8_preds)
        else cd8_candidates
    )
    if args.run_pandora_top_k > 0:
        n_3d = _run_pandora_top_k(
            all_preds,
            [*cd8_hyd, *cd4_candidates],
            args.run_pandora_top_k,
            out_dir,
            args.backbones_config,
            backbone_versions,
            funnel_counts,
        )
        if n_3d > 0:
            # Refresh Step-3 memory fate with ANM 3D catch-bond support
            engine.coupler.couple_and_score_memory(
                cd8_candidates=cd8_hyd,
                cd8_predictions=cd8_preds,
                cd4_candidates=cd4_candidates,
                cd4_predictions=cd4_preds,
                host_context=host_ctx,
                linkage_mode=linkage_mode,
            )

    _export_predictions_tables(all_preds, out_dir)

    port_obj = getattr(args, "portfolio_objective", None) or "memory_durable"
    portfolio = optimize_dual_memory_portfolio(
        cd8_predictions=cd8_preds,
        cd4_predictions=cd4_preds,
        portfolio_size=args.portfolio_size,
        k_target=args.k_target,
        portfolio_objective=port_obj,
    )
    if args.optimize_string and portfolio.selected_candidates:
        sel8 = [c for c in portfolio.selected_candidates if c.track == TrackType.CD8]
        sel4 = [c for c in portfolio.selected_candidates if c.track == TrackType.CD4]
        seq_str, j_cost, _ = optimize_dual_track_concatenation(
            cd8_epitopes=[c.peptide for c in sel8],
            cd4_epitopes=[c.peptide for c in sel4],
            cd8_alleles=sorted({c.canonical_allele for c in sel8}),
            cd4_alleles=sorted({c.canonical_allele for c in sel4}),
        )
        portfolio.optimized_concatenation = seq_str
        portfolio.junctional_neoepitope_score = j_cost

    (out_dir / "portfolio.json").write_text(portfolio.model_dump_json(indent=2), encoding="utf-8")

    raw_alleles = sorted({c.allele for c in [*cd8_candidates, *cd4_candidates]})
    mappings = [canonicalize_allele(a) for a in raw_alleles]
    ok8_al = [m.canonical_allele for m in mappings if m.status == "OK" and m.locus in {"HLA-A", "HLA-B", "HLA-C"}]
    ok4_al = [m.canonical_allele for m in mappings if m.status == "OK" and m.locus in {"HLA-DR", "HLA-DQ", "HLA-DP"}]
    dual_spc = compute_dual_regional_spc90(ok8_al, ok4_al)
    manifest = build_run_manifest(
        track=RunTrackMode.DUAL,
        regime=regime,
        allele_mappings=mappings,
        funnel_counts=funnel_counts,
        regional_spc90=dual_spc["co_licensed"],
        input_paths=input_paths,
        backbone_versions=backbone_versions,
        prng_seed=args.seed,
        engine_version=f"cd8:{engine.cd8_pipeline.engine_version}|cd4:{engine.cd4_pipeline.engine_version}",
    )
    save_run_manifest(manifest, out_dir / "run_manifest.json")
    generate_study_markdown_report(all_preds, manifest, portfolio=portfolio, output_path=out_dir / "study_report.md")
    return out_dir


def run_pipeline_cli(args: argparse.Namespace) -> Path:
    if args.track.lower() == "dual":
        return _run_dual_pipeline_cli(args)

    track = TrackType(args.track.lower())
    regime = RegimeType(args.regime.lower())
    if not args.input:
        raise ValueError("--input is required for single-track runs.")
    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    funnel_counts: dict[str, int] = {}
    if in_path.suffix.lower() in {".fa", ".fasta", ".faa"}:
        proteins = _read_fasta(in_path)
        lengths = tuple(int(x) for x in args.lengths.split(","))
        kmer_idx = deduplicate_proteome_kmers(proteins, lengths=lengths)
        alleles = [a.strip() for a in args.alleles.split(",") if a.strip()]
        candidates: list[PeptideCandidate] = []
        for pep, occs in kmer_idx.occurrences.items():
            occ0 = occs[0]
            for al in alleles:
                candidates.append(
                    PeptideCandidate(
                        peptide=pep,
                        allele=al,
                        track=track,
                        regime=regime,
                        source_protein_id=occ0.protein_id,
                        source_position=occ0.start_pos + 1,
                        flank_n=occ0.flank_n,
                        flank_c=occ0.flank_c,
                    )
                )
        funnel_counts["raw_proteins"] = len(proteins)
        funnel_counts["raw_windows"] = kmer_idx.raw_window_count
        funnel_counts["unique_kmers"] = kmer_idx.unique_kmer_count
        funnel_counts["ptm_rejected_proteins"] = len(kmer_idx.ptm_rejected)
    else:
        candidates = _load_candidates_from_tsv(in_path, track, regime)
        funnel_counts["input_candidates"] = len(candidates)

    if args.hla_table:
        ext = ExternalTSVAdapter(args.hla_table, track=track, allow_live_apis=False)
        adapters = [ext]
        backbone_versions = {"external_hla_table": str(args.hla_table)}
    else:
        adapters, backbone_versions = build_configured_adapters(
            track=track,
            backbones_cfg_path=args.backbones_config,
            use_fallback_only=args.use_fallback_only,
        )

    self_entries = load_real_or_default_self_peptidome(args.self_peptidome)
    self_index = SelfToleranceIndex(entries=self_entries)
    funnel_counts["self_peptidome_entries"] = len(self_entries)

    host_ctx = _build_host_context(args)
    bundle_pre: dict | None = None
    cd4_ba_rescue_w = 0.0
    cd4_ablation_w: dict[str, float] | None = None
    req_eng = str(getattr(args, "engine_version", "auto")).lower()
    cd8_eng = req_eng if req_eng in {"v6", "v7", "v7.1", "v7.2"} else "v3"
    cd4_eng = req_eng if req_eng in {"v6", "v7", "v7.1", "v7.2"} else "v4"
    if args.residual_model:
        rm_p = Path(args.residual_model)
        if rm_p.suffix.lower() == ".pt":
            if req_eng == "auto":
                cd8_eng = "v7"
                cd4_eng = "v7"
        else:
            bundle_pre = joblib.load(rm_p)
            if isinstance(bundle_pre, dict):
                if req_eng == "auto" and str(bundle_pre.get("engine_version", "")).lower() in {"v6", "v7", "v7.1", "v7.2"}:
                    cd8_eng = str(bundle_pre["engine_version"]).lower()
                    cd4_eng = str(bundle_pre["engine_version"]).lower()
                if track == TrackType.CD4:
                    cd4_ba_rescue_w = float(bundle_pre.get("cd4_ba_rescue_weight", 0.0))
                    if "surviving_stage1_weights" in bundle_pre:
                        cd4_ablation_w = dict(bundle_pre["surviving_stage1_weights"])

    pipeline = (
        CD8TrackPipeline(adapters=adapters, self_index=self_index, engine_version=cd8_eng)
        if track == TrackType.CD8
        else CD4TrackPipeline(
            adapters=adapters,
            self_index=self_index,
            host_context=host_ctx,
            ablation_weights=cd4_ablation_w,
            cd4_ba_rescue_weight=cd4_ba_rescue_w,
            engine_version=cd4_eng,
        )
    )
    predictions = pipeline.score_candidates(candidates)
    funnel_counts["scored_total"] = len(predictions)
    funnel_counts["scored_ok"] = sum(1 for p in predictions if p.status == "OK")

    hyd_cands = (
        pipeline.last_hydrated_candidates_
        if (track == TrackType.CD8 and len(getattr(pipeline, "last_hydrated_candidates_", [])) == len(predictions))
        else candidates
    )
    # Optional Stage 2 Physics-Informed Residual LightGBM / V6 Hybrid reranker
    if args.residual_model:
        from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace

        info_s2 = apply_stage2_bundle_inplace(
            predictions=predictions,
            bundle_path=args.residual_model,
            track=track,
            regime=regime,
            host_context=host_ctx,
            candidates=hyd_cands,
            preloaded_bundle=bundle_pre,
        )
        backbone_versions["stage2_residual_model"] = info_s2["model_name"]
        funnel_counts["stage2_reranked"] = int(info_s2["reranked"])

    # Optional Tier 2 CPU 3D pMHC modeling + ANM 3N x 3N mechanics + Differential Contrast BEFORE Step 3 & portfolio!
    if args.run_pandora_top_k > 0:
        _run_pandora_top_k(
            predictions,
            hyd_cands,
            args.run_pandora_top_k,
            out_dir,
            args.backbones_config,
            backbone_versions,
            funnel_counts,
        )

    # Optional Orthogonal Step-3 Memory Fate (strictly READ-ONLY on Step-1/2!)
    enable_mem = bool(getattr(args, "enable_memory_fate", False))
    if enable_mem:
        mem_model = MemoryFateModel()
        for cand, pred in zip(hyd_cands, predictions):
            if pred.status == "OK":
                pred.memory_fate = mem_model.predict_memory_fate(cand, pred, host_context=host_ctx)
        funnel_counts["memory_fate_scored"] = sum(1 for p in predictions if p.memory_fate is not None)

    _export_predictions_tables(predictions, out_dir)

    # Optimize resilient multi-epitope portfolio (legacy single-track unchanged unless memory objective requested)
    port_obj = getattr(args, "portfolio_objective", None) or ("memory_durable" if enable_mem else "acute")
    if enable_mem and port_obj != "acute":
        portfolio = optimize_dual_memory_portfolio(
            cd8_predictions=predictions if track == TrackType.CD8 else [],
            cd4_predictions=predictions if track == TrackType.CD4 else [],
            portfolio_size=args.portfolio_size,
            k_target=args.k_target,
            portfolio_objective=port_obj,
            min_cd4_helpers=0 if track == TrackType.CD8 else 1,
            min_cd8_ctls=0 if track == TrackType.CD4 else 1,
        )
    else:
        portfolio = optimize_epitope_portfolio(
            predictions,
            portfolio_size=args.portfolio_size,
            k_target=args.k_target,
        )
    if args.optimize_string and portfolio.selected_candidates:
        seq_str, j_cost, _ = optimize_tcell_concatenation(
            [c.peptide for c in portfolio.selected_candidates],
            alleles=portfolio.unique_alleles,
            track=track,
        )
        portfolio.optimized_concatenation = seq_str
        portfolio.junctional_neoepitope_score = j_cost

    (out_dir / "portfolio.json").write_text(portfolio.model_dump_json(indent=2), encoding="utf-8")

    # Build cryptographic provenance manifest + regional sPC90
    raw_alleles = sorted({c.allele for c in candidates})
    mappings = [canonicalize_allele(a) for a in raw_alleles]
    ok_alleles = [m.canonical_allele for m in mappings if m.status == "OK"]
    spc90 = compute_regional_spc90(ok_alleles)
    input_paths = {"primary_input": in_path}
    if args.hla_table:
        input_paths["hla_table"] = Path(args.hla_table)
    if args.residual_model:
        input_paths["residual_model"] = Path(args.residual_model)
    if args.self_peptidome:
        input_paths["self_peptidome"] = Path(args.self_peptidome)
    manifest = build_run_manifest(
        track=track,
        regime=regime,
        allele_mappings=mappings,
        funnel_counts=funnel_counts,
        regional_spc90=spc90,
        input_paths=input_paths,
        backbone_versions=backbone_versions,
        prng_seed=args.seed,
        engine_version=cd8_eng if track == TrackType.CD8 else cd4_eng,
    )
    save_run_manifest(manifest, out_dir / "run_manifest.json")
    generate_study_markdown_report(predictions, manifest, portfolio=portfolio, output_path=out_dir / "study_report.md")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tcell-approach",
        description="CPU-first dual-track (CD8+/CD4+/dual) integrative T-cell immunogenicity & memory fate pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Run integrative CD8+, CD4+, or dual-track scoring and portfolio optimization.")
    p_run.add_argument("--track", choices=["cd8", "cd4", "dual"], required=True)
    p_run.add_argument(
        "--regime",
        choices=["viral", "bacterial", "fungal", "parasitic", "cancer", "autoimmune"],
        required=True,
    )
    p_run.add_argument(
        "--engine-version",
        choices=["auto", "v3", "v4", "v6", "v7", "v7.1", "v7.2"],
        default="auto",
        help="Biophysical engine version ('auto' uses v7.2/v7.1/v7/v6 from Stage-2 bundle, else legacy v3/v4).",
    )
    p_run.add_argument("--input", default=None, help="Input TSV/CSV candidate table or FASTA proteome.")
    p_run.add_argument("--input-cd8", default=None, help="Optional CD8+ TSV/CSV input for --track dual.")
    p_run.add_argument("--input-cd4", default=None, help="Optional CD4+ TSV/CSV input for --track dual.")
    p_run.add_argument("--output-dir", required=True, help="Directory for TSV, Parquet, report, and manifest.")
    p_run.add_argument("--hla-table", default=None, help="Optional precomputed DTU/MixMHC/MHCflurry/IEDB TSV/Parquet.")
    p_run.add_argument("--backbones-config", default=None, help="Path to backbones.yaml (academic/open-source paths).")
    p_run.add_argument("--self-peptidome", default=None, help="Optional HLA-restricted self-peptidome TSV/Parquet.")
    p_run.add_argument("--residual-model", default=None, help="Optional Stage-2 residual reranker (.joblib) for single-track runs.")
    p_run.add_argument("--cd8-residual-model", default=None, help="Optional frozen CD8+ Stage-2 bundle (.joblib) for --track dual.")
    p_run.add_argument("--cd4-residual-model", default=None, help="Optional frozen CD4+ Stage-2 bundle (.joblib) for --track dual.")
    p_run.add_argument("--use-fallback-only", action="store_true", help="Force fast built-in PWM fallback (skip WSL/DTU).")
    p_run.add_argument("--run-pandora-top-k", type=int, default=0, help="Run Tier-2 PANDORA+Modeller 3D + ANM on Top-K finalists.")
    p_run.add_argument("--alleles", default="HLA-A*02:01", help="Comma-separated HLA alleles (for single-track FASTA input).")
    p_run.add_argument("--alleles-cd8", default="HLA-A*02:01", help="Comma-separated MHC-I alleles (for --track dual FASTA input).")
    p_run.add_argument("--alleles-cd4", default="HLA-DRB1*01:01", help="Comma-separated MHC-II alleles (for --track dual FASTA input).")
    p_run.add_argument("--lengths", default="9", help="Comma-separated peptide lengths for single-track FASTA sliding windows.")
    p_run.add_argument("--lengths-cd8", default="9", help="Comma-separated MHC-I peptide lengths for --track dual FASTA.")
    p_run.add_argument("--lengths-cd4", default="15", help="Comma-separated MHC-II peptide lengths for --track dual FASTA.")
    p_run.add_argument("--portfolio-size", type=int, default=10)
    p_run.add_argument("--k-target", type=int, default=2)
    p_run.add_argument("--optimize-string", action="store_true", help="Compute anti-junctional T-cell string.")
    p_run.add_argument(
        "--cd4-mode",
        choices=["allele_restricted", "promiscuous_panel"],
        default="allele_restricted",
        help="CD4+ scoring mode: single assigned allele vs Pan-DR promiscuous PBMC/vaccine mode.",
    )
    p_run.add_argument(
        "--ontogeny-stage",
        choices=["neonatal_early", "adult_exposome", "aged_involution"],
        default="adult_exposome",
        help="Host immune ontogeny stage (birth/neonatal -> adult exposome -> aged thymic involution).",
    )
    p_run.add_argument(
        "--apc-state",
        choices=["mature_adjuvanted", "acute_infection_pamp", "steady_state_tolerogenic", "tumor_checkpoint_inhibited"],
        default="mature_adjuvanted",
        help="APC Signal 2/3 costimulation state (separates productive priming from Signal-1-only anergy).",
    )
    p_run.add_argument(
        "--calibration-prior",
        choices=["auto", "assay_balanced", "regime_clinical"],
        default="auto",
        help="Bayes prior-shift calibration mode for CD4+ Stage 2 (auto applies 0.08 cancer prior from configs/regimes/cancer.yaml).",
    )
    p_run.add_argument(
        "--target-prevalence",
        type=float,
        default=None,
        help="Optional explicit target base-rate prevalence in (0.005, 0.995) for exact rank-preserving Bayes prior-shift.",
    )
    # Orthogonal Step-3 Memory Fate & Cross-Track Cooperation flags (`v5.0`)
    p_run.add_argument(
        "--enable-memory-fate",
        action="store_true",
        help="Attach orthogonal Step-3 post-activation memory fate predictions on single-track runs (always enabled for --track dual).",
    )
    p_run.add_argument(
        "--antigen-kinetics",
        choices=[e.value for e in AntigenKinetics],
        default="unknown",
        help="Extrinsic antigen kinetics context (acute_cleared, prime_boost_vaccine, latent_reactivating, chronic_persistent, tumor_microenvironment, unknown).",
    )
    p_run.add_argument(
        "--delivery-route",
        choices=[e.value for e in DeliveryTissueRoute],
        default="unknown",
        help="Delivery / anatomical niche context (systemic_im, mucosal_respiratory, mucosal_gut, intratumoral, unknown).",
    )
    p_run.add_argument(
        "--cytokine-milieu",
        choices=[e.value for e in CytokineMilieu],
        default="unspecified",
        help="Signal-3 inflammatory cytokine milieu governing MPEC/T_CM vs SLEC vs T_RM vs T_FH polarization.",
    )
    p_run.add_argument(
        "--cd4-help-prior",
        type=float,
        default=None,
        help="Optional explicit CD4+ help licensing prior in [0, 1] when running single-track CD8+ memory fate.",
    )
    p_run.add_argument(
        "--prime-boost-doses",
        type=int,
        default=1,
        help="Number of prime-boost dosing cycles (1..5; boosts T_EM/memory durability in Step 3).",
    )
    p_run.add_argument(
        "--linkage-mode",
        choices=["same_antigen", "shared_construct"],
        default="same_antigen",
        help="Physical cDC1 antigen-uptake linkage rule for CD4+ -> CD8+ co-licensing in --track dual.",
    )
    p_run.add_argument(
        "--portfolio-objective",
        choices=["acute", "memory_durable", "trm_mucosal", "tumor_tpex"],
        default=None,
        help="Portfolio optimization objective (defaults to 'memory_durable' for dual/memory runs, 'acute' for legacy single-track).",
    )
    p_run.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        out = run_pipeline_cli(args)
        print(f"Completed run. Artifacts written to: {out}")


if __name__ == "__main__":
    main()
