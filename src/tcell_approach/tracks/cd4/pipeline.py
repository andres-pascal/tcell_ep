"""End-to-end CPU-first CD4+ v4 (MHC-II) evolutionary-molecular pipeline.

Integrates:
  - Dual-backbone HLA-II consensus (NetMHCIIpan-4.3k + MixMHC2pred-2.1) & pan-DR 7-allele promiscuity
  - 6-step end-to-end MHC-II antigen presentation cascade (CatS/L/B/D + AEP + GILT redox + Rose/TOP-IDP APL
    + HLA-DM 4-pocket cooperativity / IMGT beta86 / DQ2.5 delta-alpha53 / DP GGPM-DEAV inverted binding
    + 9-pos TCR contact & pH-7.4 PFR survival)
  - 4-layer offline Evolutionary Repertoire Ecology Atlas (Human Self 1A/1B/1C -> HERV 2A/2B -> Commensal 3A/3B/3C -> Virome 4)
  - Explicit HostContext (ontogeny from birth -> adult -> aged; APC Signal 2/3 licensing & anergy diversion)
  - Stratified CD4+ cancer MT-vs-WT DAI & tumor omics / CIITA-HLA-II loss veto
  - Factorized Gamma-Poisson (Negative-Binomial) clonal precursor recruitment law with decoupled
    Teff / Treg / Tfh-B / Anergy / Autoimmune Safety heads (ZERO CD8+ Koncz or Treg double-counting!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from tcell_approach.adapters import BuiltInFastPWMAdapter, ConsensusAggregator, HLABackboneAdapter
from tcell_approach.config import load_regime_config
from tcell_approach.models.mechanistic import (
    presentation_rank_to_prob,
    presentation_rank_to_prob_v6_cd4,
    presentation_rank_to_prob_v7_cd4,
    score_mechanistic_cd4,
)
from tcell_approach.preprocessing import (
    detect_low_complexity_or_tandem_repeat,
    detect_nglycosylation_sequon,
    detect_unsupported_ptm,
)
from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import (
    AlleleEvidenceTier,
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tolerance import (
    CD4RepertoireEcologyAtlas,
    SelfToleranceIndex,
    detect_human_igg_tregitope,
)

from .apl_3d import compute_cd4_apl_3d_features
from .cancer_dai import compute_cd4_cancer_dai_and_omics
from .dm_editing import compute_cd4_dm_editing_features
from .promiscuity import (
    compute_batch_pan_dr_promiscuity,
    compute_batch_pan_locus_promiscuity_v6,
    summarize_pan_locus_promiscuity_v6,
    summarize_promiscuity_for_candidate,
)
from .register_pfr import compute_cd4_register_pfr_features
from .tb_cooperation import compute_cd4_tb_cooperation_features

_DEFAULT_ECOLOGY_ATLAS: CD4RepertoireEcologyAtlas | None = None


def _get_default_ecology_atlas() -> CD4RepertoireEcologyAtlas:
    global _DEFAULT_ECOLOGY_ATLAS
    if _DEFAULT_ECOLOGY_ATLAS is None:
        _DEFAULT_ECOLOGY_ATLAS = CD4RepertoireEcologyAtlas()
    return _DEFAULT_ECOLOGY_ATLAS


def _load_allele_background_stats(track_key: str) -> dict[str, dict[str, float]]:
    p = Path(__file__).resolve().parents[4] / "data" / "curated" / "allele_background_stats.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return dict(data.get(track_key, {}))
        except Exception:
            return {}
    return {}


class CD4TrackPipeline:
    """Integrative CD4+ v4 pipeline (evolutionary ecology + molecular pMHC-II physics + Gamma-Poisson law)."""

    def __init__(
        self,
        adapters: list[HLABackboneAdapter] | None = None,
        self_index: SelfToleranceIndex | None = None,
        ecology_atlas: CD4RepertoireEcologyAtlas | None = None,
        host_context: HostContext | None = None,
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
        verified_3d_mep: bool = False,
        allele_bg_stats: dict[str, dict[str, float]] | None = None,
        compute_promiscuity: bool = True,
        use_mixmhc2pred_for_promiscuity: bool | None = None,
        ablation_weights: dict[str, float] | None = None,
        cd4_ba_rescue_weight: float = 0.0,
        engine_version: str = "v4",
    ) -> None:
        self.adapters = adapters or [BuiltInFastPWMAdapter(TrackType.CD4)]
        self.self_index = self_index or SelfToleranceIndex()
        self.ecology_atlas = ecology_atlas if ecology_atlas is not None else _get_default_ecology_atlas()
        self.host_context = host_context or HostContext()
        self.allow_2digit_expansion = allow_2digit_expansion
        self.exclude_dq_trans_only = exclude_dq_trans_only
        self.verified_3d_mep = verified_3d_mep
        self.allele_bg_stats = allele_bg_stats if allele_bg_stats is not None else _load_allele_background_stats("cd4")
        self.compute_promiscuity = compute_promiscuity
        if use_mixmhc2pred_for_promiscuity is None:
            self.use_mixmhc2pred_for_promiscuity = any(
                getattr(a, "name", "") in {"netmhciipan", "mixmhc2pred"} for a in self.adapters
            )
        else:
            self.use_mixmhc2pred_for_promiscuity = bool(use_mixmhc2pred_for_promiscuity)
        self.ablation_weights = ablation_weights
        self.cd4_ba_rescue_weight = float(cd4_ba_rescue_weight)
        self.engine_version = str(engine_version or "v4").lower()
        self.enable_igg_regex = True

    def score_candidates(
        self,
        candidates: list[PeptideCandidate],
        precomputed_hla: dict[tuple[str, str], HLAPrediction] | None = None,
        precomputed_promiscuity: dict[str, dict[str, Any]] | None = None,
        host_context: HostContext | None = None,
        precomputed_promiscuity_v6: dict[str, dict[str, Any]] | None = None,
    ) -> list[IntegrativePrediction]:
        ctx = host_context or self.host_context
        host_mods = ctx.signal2_modifiers()
        is_v7 = self.engine_version in {"v7", "v7.1", "v7.2"}
        is_v6 = self.engine_version in {"v6", "v7", "v7.1", "v7.2"}
        # Prune redundant MixMHC2pred 7-DR WSL subprocess in v6 / v7.1 / v7.2 (Pan-24 DR/DP/DQ strictly subsumes 7-DR!)
        run_legacy_prom7 = self.engine_version not in {"v6", "v7.1", "v7.2"}

        # In untyped PBMC (`promiscuous_panel`) mode, cleanly map placeholder/untyped HLA-II labels
        # (e.g. "HLA-II", "HLA-II-PROMISCUOUS", "PROMISCUOUS", "") to HLA-DRB1*01:01 for adapter invocation
        # while preserving "HLA-II-PROMISCUOUS" on output (dummy-allele DM/register terms are zeroed in v7.1/v7.2!).
        _untyped_pbmc_tokens = {"", "HLA-II", "HLA-II-PROMISCUOUS", "PROMISCUOUS", "HLA-DR", "HLA-CLASS-II", "UNTYPED", "ANY", "PBMC"}
        is_pbmc_mode = ctx.cd4_mode == "promiscuous_panel"
        adapter_cands: list[PeptideCandidate] = []
        pbmc_untyped_flags: list[bool] = []
        for c in candidates:
            raw_al = str(c.allele or "").strip()
            is_untyped_al = is_pbmc_mode and (
                raw_al.upper() in _untyped_pbmc_tokens
                or canonicalize_allele(
                    raw_al,
                    allow_2digit_expansion=self.allow_2digit_expansion,
                    exclude_dq_trans_only=self.exclude_dq_trans_only,
                ).status != "OK"
            )
            pbmc_untyped_flags.append(is_untyped_al)
            adapter_cands.append(c.model_copy(update={"allele": "HLA-DRB1*01:01"}) if is_untyped_al else c)

        hla_map: dict[tuple[str, str], HLAPrediction] = dict(precomputed_hla or {})
        missing = [c for c in adapter_cands if (c.peptide.strip().upper(), c.allele.strip()) not in hla_map]
        if missing:
            raw_preds: list[HLAPrediction] = []
            for adapter in self.adapters:
                if adapter.is_available():
                    raw_preds.extend(
                        adapter.predict(
                            missing,
                            allow_2digit_expansion=self.allow_2digit_expansion,
                            exclude_dq_trans_only=self.exclude_dq_trans_only,
                        )
                    )
            for cons in ConsensusAggregator.aggregate(raw_preds):
                hla_map[(cons.peptide, cons.canonical_allele)] = cons
                hla_map[(cons.peptide, cons.raw_allele)] = cons

        # Pan-DR 7-allele promiscuity (v4.1) AND v6.0 24-allele Pan-Locus (DR+DP+DQ) length-invariant EL+BA promiscuity
        prom_map: dict[str, dict[str, Any]] = dict(precomputed_promiscuity or {})
        prom24_map: dict[str, dict[str, Any]] = dict(precomputed_promiscuity_v6 or {})
        if self.compute_promiscuity:
            if run_legacy_prom7:
                need_prom = [
                    c.peptide.strip().upper()
                    for c in candidates
                    if not detect_unsupported_ptm(c.peptide) and c.peptide.strip().upper() not in prom_map
                ]
                if need_prom:
                    prom_map.update(
                        compute_batch_pan_dr_promiscuity(
                            need_prom,
                            use_mixmhc2pred_wsl=self.use_mixmhc2pred_for_promiscuity,
                        )
                    )
            if is_v6:
                need_prom24 = [
                    c.peptide.strip().upper()
                    for c in candidates
                    if not detect_unsupported_ptm(c.peptide) and c.peptide.strip().upper() not in prom24_map
                ]
                if need_prom24:
                    netmhc2_adp = next((a for a in self.adapters if getattr(a, "name", "") == "netmhciipan"), None)
                    use_netmhc2_pan24 = netmhc2_adp is not None
                    prom24_map.update(
                        compute_batch_pan_locus_promiscuity_v6(
                            need_prom24,
                            use_netmhciipan_wsl=use_netmhc2_pan24,
                            netmhciipan_binary=getattr(netmhc2_adp, "binary_path", None) if netmhc2_adp is not None else None,
                            runner=getattr(netmhc2_adp, "runner", None) if netmhc2_adp is not None else None,
                        )
                    )

        results: list[IntegrativePrediction] = []
        for cand, eff_cand, is_untyped_pbmc in zip(candidates, adapter_cands, pbmc_untyped_flags):
            regime_cfg = load_regime_config(cand.regime.value)
            flags: list[str] = []
            # Flag unobserved host state when running under default prior
            if (
                ctx.ontogeny_stage.value == "adult_exposome"
                and ctx.apc_signal2_state.value == "mature_adjuvanted"
            ):
                flags.append(DiagnosticFlag.CTX_HOST_STATE_UNOBSERVED.value)
            if not self.verified_3d_mep:
                flags.append(DiagnosticFlag.FLAG_3D_MEP_UNVERIFIED.value)
            flags.append(DiagnosticFlag.FLAG_PTM_UNVERIFIED.value)

            if detect_unsupported_ptm(cand.peptide):
                flags.append(DiagnosticFlag.FLAG_UNSUPPORTED_MODIFICATION.value)
                results.append(
                    IntegrativePrediction(
                        peptide=cand.peptide,
                        canonical_allele=cand.allele,
                        track=TrackType.CD4,
                        regime=cand.regime,
                        source_protein_id=cand.source_protein_id,
                        status="UNSUPPORTED_MODIFICATION",
                        p_presentation=0.0,
                        p_pop_response=0.0,
                        p_pop_low=0.0,
                        p_pop_high=0.0,
                        aleatoric_variance=0.0,
                        epistemic_uncertainty=1.0,
                        abstain_ood=True,
                        p_teff=0.0,
                        p_treg_risk=0.0,
                        p_tfh_b_help=0.0,
                        p_anergy_risk=0.0,
                        p_autoimmune_safety_risk=0.0,
                        allele_evidence_tier=AlleleEvidenceTier.UNSUPPORTED_BY_BACKEND,
                        diagnostic_flags=sorted(set(flags)),
                    )
                )
                continue

            mapping = canonicalize_allele(
                eff_cand.allele,
                allow_2digit_expansion=self.allow_2digit_expansion,
                exclude_dq_trans_only=self.exclude_dq_trans_only,
            )
            if mapping.status != "OK":
                if mapping.status == "EXCLUDED_DQ_TRANS":
                    flags.append(DiagnosticFlag.FLAG_DQ_TRANS_EXCLUDED.value)
                results.append(
                    IntegrativePrediction(
                        peptide=cand.peptide,
                        canonical_allele=mapping.canonical_allele,
                        track=TrackType.CD4,
                        regime=cand.regime,
                        source_protein_id=cand.source_protein_id,
                        status=mapping.status,
                        p_presentation=0.0,
                        p_pop_response=0.0,
                        p_pop_low=0.0,
                        p_pop_high=0.0,
                        aleatoric_variance=0.0,
                        epistemic_uncertainty=1.0,
                        abstain_ood=True,
                        p_teff=0.0,
                        p_treg_risk=0.0,
                        p_tfh_b_help=0.0,
                        p_anergy_risk=0.0,
                        p_autoimmune_safety_risk=0.0,
                        allele_evidence_tier=mapping.evidence_tier,
                        diagnostic_flags=sorted(set(flags)),
                    )
                )
                continue

            canon = mapping.canonical_allele
            out_allele = "HLA-II-PROMISCUOUS" if is_untyped_pbmc else canon
            pep = cand.peptide.strip().upper()
            hla_pred = hla_map.get((pep, canon)) or hla_map.get((pep, eff_cand.allele.strip()))
            if hla_pred is None or hla_pred.status != "OK":
                results.append(
                    IntegrativePrediction(
                        peptide=pep,
                        canonical_allele=canon,
                        track=TrackType.CD4,
                        regime=cand.regime,
                        source_protein_id=cand.source_protein_id,
                        status=hla_pred.status if hla_pred else "UNSUPPORTED_BY_BACKEND",
                        p_presentation=0.0,
                        p_pop_response=0.0,
                        p_pop_low=0.0,
                        p_pop_high=0.0,
                        aleatoric_variance=0.0,
                        epistemic_uncertainty=1.0,
                        abstain_ood=True,
                        p_teff=0.0,
                        p_treg_risk=0.0,
                        p_tfh_b_help=0.0,
                        p_anergy_risk=0.0,
                        p_autoimmune_safety_risk=0.0,
                        allele_evidence_tier=mapping.evidence_tier,
                        diagnostic_flags=sorted(set(flags)),
                    )
                )
                continue

            if mapping.evidence_tier in {
                AlleleEvidenceTier.TIER_B_DIRECT_LOW,
                AlleleEvidenceTier.TIER_D_PAN_EXTRAPOLATED_FAR,
            }:
                flags.append(DiagnosticFlag.FLAG_ALLELE_LOW_EVIDENCE_EQUITY.value)

            # Tier 0 diagnostics
            lcr = detect_low_complexity_or_tandem_repeat(
                pep,
                cand.flank_n,
                cand.flank_c,
                min_entropy=float(regime_cfg["processing"].get("min_shannon_entropy", 2.15)),
            )
            hard_veto = 1.0
            if lcr["is_low_complexity"]:
                flags.append(DiagnosticFlag.FLAG_LOW_COMPLEXITY_DECOY.value)
                if regime_cfg["processing"].get("filter_low_complexity_repeats", False):
                    hard_veto *= 0.25
            if lcr["is_tandem_repeat"]:
                flags.append(DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value)
                if regime_cfg["processing"].get("filter_low_complexity_repeats", False):
                    hard_veto *= 0.20

            # Topology-gated N-glycosylation (ER-lumen only: never falsely penalize cytosolic/nuclear proteins!)
            glyc = detect_nglycosylation_sequon(pep, cand.flank_n, cand.flank_c)
            is_er_accessible = cand.subcellular_loc not in {"cytosolic", "nuclear"}
            if (
                is_er_accessible
                and glyc["has_ptm_sequon_risk"]
                and regime_cfg["processing"].get("flag_nglycosylation_sequons", True)
            ):
                flags.append(DiagnosticFlag.CTX_PTM_INTERFERENCE_RISK.value)

            # Pillar II: 6-step molecular presentation & processing modules
            core = hla_pred.binding_core_9mer or pep[:9]
            is_autoimmune = (cand.regime == RegimeType.AUTOIMMUNE) or bool(
                regime_cfg.get("tolerance", {}).get("disable_foreign_self_veto", False)
            )
            ba_rescue_w = float((self.ablation_weights or {}).get("cd4_ba_rescue_weight", self.cd4_ba_rescue_weight))
            p_pres_el_only = presentation_rank_to_prob(hla_pred.rank_el, hla_pred.score_el, is_cd4=True, cd4_ba_rescue_weight=0.0)
            if is_v7:
                p_v7 = presentation_rank_to_prob_v7_cd4(
                    rank_el=hla_pred.rank_el,
                    score_el=hla_pred.score_el,
                    rank_ba=hla_pred.rank_ba,
                    score_ba=hla_pred.score_ba,
                    is_autoimmune=is_autoimmune,
                )
                p_pres = p_v7["p_joint"]
                p_pres_ba_only = p_v7["p_ba"]
                pres_joint_logit = p_v7["pres_joint_logit"]
            elif is_v6:
                p_v6 = presentation_rank_to_prob_v6_cd4(
                    rank_el=hla_pred.rank_el,
                    score_el=hla_pred.score_el,
                    rank_ba=hla_pred.rank_ba,
                    score_ba=hla_pred.score_ba,
                    is_autoimmune=is_autoimmune,
                )
                p_pres = p_v6["p_joint"]
                p_pres_ba_only = p_v6["p_ba"]
                pres_joint_logit = p_v6["pres_joint_logit"]
            else:
                p_pres = presentation_rank_to_prob(
                    hla_pred.rank_el,
                    hla_pred.score_el,
                    is_cd4=True,
                    rank_ba=hla_pred.rank_ba,
                    cd4_ba_rescue_weight=ba_rescue_w,
                )
                p_pres_ba_only = p_pres
                pres_joint_logit = math.log(min(0.995, max(0.005, p_pres)) / (1.0 - min(0.995, max(0.005, p_pres))))

            reg_pfr = compute_cd4_register_pfr_features(hla_pred)
            if reg_pfr["is_inverted_binding"]:
                flags.append(DiagnosticFlag.FLAG_DP_INVERTED_BINDING.value)

            apl = compute_cd4_apl_3d_features(
                cand,
                core,
                core_start_in_peptide=hla_pred.core_start_idx,
                pfr_n=hla_pred.pfr_n,
                pfr_c=hla_pred.pfr_c,
            )
            if float(apl.get("gilt_disulfide_barrier", 0.0)) >= 0.5:
                flags.append(DiagnosticFlag.FLAG_GILT_DISULFIDE_DEPENDENCE.value)
            if float(apl.get("free_cys_redox_risk", 0.0)) >= 0.5:
                flags.append(DiagnosticFlag.FLAG_FREE_CYSTEINE_ARTIFACT.value)

            dm = compute_cd4_dm_editing_features(
                hla_pred,
                p_presentation=p_pres_el_only,
                allele_bg_stats=self.allele_bg_stats.get(canon),
                endosomal_ph52=is_v6,
            )
            tb = compute_cd4_tb_cooperation_features(cand, core_start_in_peptide=hla_pred.core_start_idx)
            if tb["tb_bcr_footprint_occluded"]:
                flags.append(DiagnosticFlag.FLAG_BCR_FOOTPRINT_OCCLUDED.value)

            # Pan-DR 7-allele promiscuity (v4.1) + 24-allele Pan-Locus DR/DP/DQ EL+BA promiscuity (v6.0)
            prom_feats = summarize_promiscuity_for_candidate(
                prom_map.get(pep),
                query_core_9mer=core,
                query_rank_el=hla_pred.rank_el,
            )
            prom24_feats = (
                summarize_pan_locus_promiscuity_v6(
                    prom24_map.get(pep),
                    query_core_9mer=core,
                    query_rank_el=hla_pred.rank_el,
                )
                if is_v6
                else {}
            )

            # Stratified CD4+ cancer MT-vs-WT DAI & tumor omics / CIITA-HLA-II loss veto
            cancer_feats = compute_cd4_cancer_dai_and_omics(cand, hla_pred)
            if cand.hla_loh_lost is True:
                flags.append(DiagnosticFlag.FLAG_HLA_LOH_LOST.value)
            hard_veto *= float(cancer_feats["cd4_cancer_hard_veto"])

            # Pillar I: 4-Layer Evolutionary Repertoire Ecology + legacy SelfToleranceIndex cross-check
            tol_cfg = regime_cfg["tolerance"]
            self_match = self.self_index.query_cd4(
                core,
                canon,
                competing_cores=hla_pred.competing_cores,
                include_microbiome=bool(tol_cfg.get("check_microbiome_treg", True)),
                orientation=hla_pred.orientation,
            )
            p_pres_for_eco = (
                float(prom24_feats.get("prom_24locus_joint_score", p_pres))
                if (ctx.cd4_mode == "promiscuous_panel" and prom24_feats)
                else p_pres
            )
            eco = self.ecology_atlas.score_repertoire_ecology(
                peptide=pep,
                core_9mer=core,
                canonical_allele=canon,
                regime=cand.regime.value,
                p_presentation=p_pres_for_eco,
                competing_cores=hla_pred.competing_cores,
                orientation=hla_pred.orientation,
                source_organism=cand.source_protein_id,
                host_context=ctx,
                wt_peptide=cand.wt_peptide,
                enable_igg_regex=self.enable_igg_regex,
            )

            # Combine SelfToleranceIndex (for any custom test entries) with the 4-layer offline ecological atlas
            total_deg = self_match.janus_human_degeneracy + self_match.janus_microbiome_degeneracy
            treg_thresh = float(tol_cfg.get("treg_janus_threshold", 2.5))
            deg_risk = 1.0 / (1.0 + math.exp(-1.5 * (total_deg - treg_thresh + 0.5))) if total_deg > 0 else 0.04
            eff_sim = max(self_match.tcr_similarity, 0.90 * self_match.secondary_register_max_sim)
            sim_risk = max(0.0, (eff_sim - 0.68) / 0.32) if eff_sim >= 0.68 else 0.0
            legacy_treg = min(0.98, max(deg_risk, 0.85 * sim_risk))
            is_igg_treg, _igg_name = detect_human_igg_tregitope(pep, core) if self.enable_igg_regex else (False, None)
            if is_igg_treg or eco.is_igg_tregitope:
                legacy_treg = max(legacy_treg, 0.92)

            treg_risk = min(0.98, max(legacy_treg, eco.eco_ttreg_risk, 0.90 * eco.eco_ptreg_commensal))

            # High-precision clinical safety / Tregitope / vital-organ autoantigen suppression (NEVER hits safe controls!)
            # v6.0 AUTOIMMUNE REGIME: decouples autoimmune self-antigen modeling from foreign-vaccine safety vetoes!
            if not (is_v6 and is_autoimmune) and (
                eco.self_exact_deletion_gate >= 0.85
                or eco.is_igg_tregitope
                or eco.eco_autoimmune_tra_risk >= 0.80
                or eco.eco_ptreg_commensal >= 0.80
                or (self_match.scrna_p99_critical >= 10.0 and eff_sim >= 0.88)
            ):
                hard_veto *= 0.12

            if treg_risk >= 0.55 or total_deg >= treg_thresh or is_igg_treg or eco.is_curated_safety_hit:
                flags.append(DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value)
            if eco.eco_camouflage_ici >= 2.25:
                flags.append(DiagnosticFlag.FLAG_IMMUNE_CAMOUFLAGE_TREG.value)

            # Kingdom-specific biological alerts
            missing_ctx = 0
            if cand.tpm is None and cand.regime.value in {"cancer", "parasitic"}:
                flags.append(DiagnosticFlag.CTX_MISSING_EXPRESSION.value)
                missing_ctx += 1
            if cand.kinetic_phase == "vector_stage":
                hard_veto *= 0.08
            if cand.is_multigene_variable_family:
                hard_veto *= 0.40
            if cand.is_hyperconserved_pathogen_epitope:
                flags.append(DiagnosticFlag.FLAG_HYPERCONSERVED_DECOY_RISK.value)
            if cand.is_commensal_colonizer_surface:
                flags.append(DiagnosticFlag.FLAG_PREEXISTING_IMPRINTING_RISK.value)
            if cand.is_helminth_secreted:
                flags.append(DiagnosticFlag.FLAG_ENDEMIC_IGE_RISK.value)
            if cand.regime.value == "fungal" and (
                self_match.janus_microbiome_degeneracy > 0 or eco.eco_th17_myco_risk >= 0.35
            ):
                flags.append(DiagnosticFlag.FLAG_TH17_CROSS_IMMUNOPATHOLOGY_RISK.value)

            eco_dict = {
                "eco_self_deletion": eco.eco_self_deletion,
                "eco_ttreg_risk": eco.eco_ttreg_risk,
                "eco_ptreg_commensal": eco.eco_ptreg_commensal,
                "eco_th17_myco_risk": eco.eco_th17_myco_risk,
                "eco_het_memory_nonself": eco.eco_het_memory_nonself,
                "eco_tonic_neighbor_density": eco.eco_tonic_neighbor_density,
                "eco_autoimmune_tra_risk": eco.eco_autoimmune_tra_risk,
                "eco_camouflage_ici": eco.eco_camouflage_ici,
                "human_3mer_rarity": eco.human_3mer_rarity,
                "self_exact_deletion_gate": eco.self_exact_deletion_gate,
            }
            axes = {
                "register_pfr": float(reg_pfr["cd4_register_pfr_score"]),
                "apl_3d_processing": float(apl["cd4_apl_3d_score"]),
                "dm_stability": float(dm["cd4_dm_stability_score"]),
            }
            has_cancer_omics = bool(
                cand.regime.value == "cancer"
                and (cand.tpm is not None or cand.ccf is not None or cand.vaf is not None or cand.is_oncogene)
            )
            scored = score_mechanistic_cd4(
                axes=axes,
                regime_cfg=regime_cfg,
                p_presentation=p_pres,
                treg_risk=treg_risk,
                tb_cooperation=float(tb["cd4_tb_cooperation_score"]),
                allele_tier=mapping.evidence_tier,
                backbone_agreement_std=hla_pred.backbone_agreement_std,
                missing_flag_count=missing_ctx,
                hard_veto_multiplier=hard_veto,
                has_antigen_3d=bool(apl["has_antigen_3d"]),
                has_tb_context=bool(cand.bcell_epitope_residues or cand.bcell_scores_by_res or tb["tb_used_3d"]),
                ecology=eco_dict,
                host_modifiers=host_mods,
                cd4_mode=ctx.cd4_mode,
                prom_7allele_score=float(prom_feats["prom_7allele_score"]),
                prom_core_concordance=float(prom_feats["prom_core_concordance"]),
                cancer_dai_score=float(cancer_feats["cd4_dai_escape_score"]),
                cancer_omics_score=float(cancer_feats["cd4_omics_context_score"]),
                has_cancer_wt=bool(cancer_feats["cd4_has_wt_context"]),
                has_cancer_omics=has_cancer_omics,
                ablation_weights=self.ablation_weights,
                engine_version=self.engine_version,
                prom_24locus_score=prom24_feats.get("prom_24locus_joint_score") if is_v6 else None,
                is_autoimmune=is_autoimmune,
                ba_rescue_excess=float(dm.get("ba_rescue_excess", 0.0)),
                prom_24locus_ba_score=prom24_feats.get("prom_24locus_ba_score") if is_v7 else None,
                prom_24locus_el_score=prom24_feats.get("prom_24locus_el_score") if is_v7 else None,
            )
            if scored["abstain_ood"]:
                flags.append(DiagnosticFlag.FLAG_ABSTAIN_OOD.value)
            if scored["p_anergy_risk"] >= 0.30:
                flags.append(DiagnosticFlag.FLAG_ANERGY_SIGNAL1_ONLY_RISK.value)
            if scored["p_autoimmune_safety_risk"] >= 0.55:
                flags.append(DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value)

            # Resolve best self/safety hit metadata for traceability
            nearest_gene = self_match.nearest_gene
            nearest_sim = self_match.tcr_similarity
            nearest_scrna = self_match.scrna_p99_critical
            if eco.is_curated_safety_hit and eco.safety_hit_sim >= 0.85 and (
                eco.safety_hit_sim >= nearest_sim or eco.safety_hit_scrna_p99 > nearest_scrna
            ):
                nearest_gene = eco.safety_hit_label or nearest_gene
                nearest_sim = max(nearest_sim, eco.safety_hit_sim)
                nearest_scrna = max(nearest_scrna, eco.safety_hit_scrna_p99)

            flat_features: dict[str, float] = {
                "rank_el": float(hla_pred.rank_el if hla_pred.rank_el is not None else 50.0),
                "rank_ba": float(hla_pred.rank_ba if hla_pred.rank_ba is not None else 50.0),
                "score_el": float(hla_pred.score_el if hla_pred.score_el is not None else 0.0),
                "score_ba": float(hla_pred.score_ba if hla_pred.score_ba is not None else 0.0),
                "ic50_nm": float(hla_pred.ic50_nm if hla_pred.ic50_nm is not None else 50000.0),
                "core_start_idx": float(hla_pred.core_start_idx),
                "distance_to_train": float(hla_pred.distance_to_train or 0.0),
                "dual_backbone_core_agree": (
                    float(hla_pred.dual_backbone_core_agree)
                    if hla_pred.dual_backbone_core_agree is not None
                    else 0.5
                ),
                "p_presentation": p_pres,
                "p_presentation_el_only": p_pres_el_only,
                "p_presentation_ba_only": p_pres_ba_only,
                "pres_joint_logit": round(pres_joint_logit, 4),
                "is_autoimmune_regime": 1.0 if is_autoimmune else 0.0,
                "phi_pres": float(scored["phi_pres"]),
                "eta_post_mechanistic": float(scored["eta_post_mechanistic"]),
                "base_margin_logit": float(scored["base_margin_logit"]),
                "hard_veto_multiplier": round(hard_veto, 5),
                "treg_risk": float(scored["p_treg_risk"]),
                "p_anergy_risk": float(scored["p_anergy_risk"]),
                "p_autoimmune_safety_risk": float(scored["p_autoimmune_safety_risk"]),
                "janus_human_degeneracy": float(self_match.janus_human_degeneracy),
                "janus_microbiome_degeneracy": float(self_match.janus_microbiome_degeneracy),
                "secondary_register_max_sim": self_match.secondary_register_max_sim,
                "self_tcr_similarity": nearest_sim,
                "self_scrna_p99": nearest_scrna,
                "shannon_entropy": float(lcr["shannon_entropy"]),
                "max_repeat_fraction": float(lcr["max_repeat_fraction"]),
                "nglycan_er_risk": 1.0 if (is_er_accessible and glyc["has_ptm_sequon_risk"]) else 0.0,
                **eco_dict,
                **prom_feats,
                **prom24_feats,
                **(
                    {
                        "prom_24locus_v7_ba_primary": round(
                            0.70 * float(prom24_feats.get("prom_24locus_ba_score", 0.30))
                            + 0.30 * float(prom24_feats.get("prom_24locus_el_score", 0.30)),
                            4,
                        )
                    }
                    if self.engine_version == "v7" and prom24_feats
                    else {}
                ),
                **{k: float(v) for k, v in cancer_feats.items() if isinstance(v, (int, float, bool))},
                **{k: float(v) for k, v in reg_pfr.items() if isinstance(v, (int, float, bool))},
                **{k: float(v) for k, v in apl.items() if isinstance(v, (int, float, bool))},
                **{k: float(v) for k, v in dm.items()},
                **{k: float(v) for k, v in tb.items() if isinstance(v, (int, float, bool))},
            }

            results.append(
                IntegrativePrediction(
                    peptide=pep,
                    canonical_allele=out_allele,
                    track=TrackType.CD4,
                    regime=cand.regime,
                    source_protein_id=cand.source_protein_id,
                    status="OK",
                    p_presentation=scored["p_presentation"],
                    p_pop_response=scored["p_pop_response"],
                    p_pop_low=scored["p_pop_low"],
                    p_pop_high=scored["p_pop_high"],
                    aleatoric_variance=scored["aleatoric_variance"],
                    epistemic_uncertainty=scored["epistemic_uncertainty"],
                    abstain_ood=scored["abstain_ood"],
                    p_teff=scored["p_teff"],
                    p_treg_risk=scored["p_treg_risk"],
                    p_tfh_b_help=scored["p_tfh_b_help"],
                    p_anergy_risk=scored["p_anergy_risk"],
                    p_autoimmune_safety_risk=scored["p_autoimmune_safety_risk"],
                    axis_contributions=scored["axis_contributions"],
                    nearest_self_peptide=self_match.nearest_peptide,
                    nearest_self_gene=nearest_gene,
                    nearest_self_tcr_similarity=nearest_sim,
                    nearest_self_scrna_p99_critical=nearest_scrna,
                    nearest_self_ms_confirmed=self_match.ms_confirmed,
                    janus_tcr_degeneracy=total_deg,
                    secondary_register_self_risk=max(self_match.secondary_register_max_sim, eco.safety_hit_sim),
                    allele_evidence_tier=mapping.evidence_tier,
                    diagnostic_flags=sorted(set(flags)),
                    features=flat_features,
                )
            )
        return results
