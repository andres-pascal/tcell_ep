"""End-to-end CPU-first CD8+ (MHC-I) integrative prediction track."""

from __future__ import annotations

import json
import math
from pathlib import Path

from tcell_approach.adapters import BuiltInFastPWMAdapter, ConsensusAggregator, HLABackboneAdapter
from tcell_approach.config import load_regime_config
from tcell_approach.models.mechanistic import (
    presentation_rank_to_prob,
    presentation_rank_to_prob_v6_cd8,
    presentation_rank_to_prob_v7_cd8,
    score_mechanistic_cd8,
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
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tolerance import (
    SelfToleranceIndex,
    compute_foreignness_score,
    compute_stratified_dai,
    extract_cd8_tcr_face,
    get_default_wt_reconstructor,
    koncz_inverted_u_score,
)

from .bulge_features import compute_cd8_bulge_features
from .processing import clean_flank_sequence, compute_cd8_processing_features
from .stability import compute_cd8_stability_features


# Clinically validated testis-restricted Cancer-Testis Antigens (zero vital-organ expression).
# Explicitly EXCLUDES MAGEA3/MAGEA12 (CNS cross-reactivity) and MLANA (melanocyte toxicity).
_SAFE_CANCER_TESTIS_GENES = {
    "CTAG1B", "CTAG1A", "CTAG2", "CANCER/TESTIS", "SSX1", "SSX2", "PRAME",
    "MAGEA1", "MAGEA4", "MAGEA10", "BAGE", "GAGE1", "PAGE4", "XAGE1B",
}


def _load_allele_background_stats(track_key: str) -> dict[str, dict[str, float]]:
    p = Path(__file__).resolve().parents[4] / "data" / "curated" / "allele_background_stats.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return dict(data.get(track_key, {}))
        except Exception:
            return {}
    return {}


class CD8TrackPipeline:
    """Integrative CD8+ immunogenicity pipeline stacking biological/tolerance layers on HLA-I backbones."""

    def __init__(
        self,
        adapters: list[HLABackboneAdapter] | None = None,
        self_index: SelfToleranceIndex | None = None,
        allow_2digit_expansion: bool = False,
        verified_3d_mep: bool = False,
        allele_bg_stats: dict[str, dict[str, float]] | None = None,
        engine_version: str = "v3",
        auto_reconstruct_wt: bool | None = None,
    ) -> None:
        self.adapters = adapters or [BuiltInFastPWMAdapter(TrackType.CD8)]
        self.self_index = self_index or SelfToleranceIndex()
        self.allow_2digit_expansion = allow_2digit_expansion
        self.verified_3d_mep = verified_3d_mep
        self.allele_bg_stats = allele_bg_stats if allele_bg_stats is not None else _load_allele_background_stats("cd8")
        self.engine_version = str(engine_version or "v3").lower()
        self.auto_reconstruct_wt = (self.engine_version in {"v6", "v7", "v7.1", "v7.2"}) if auto_reconstruct_wt is None else bool(auto_reconstruct_wt)
        self.last_hydrated_candidates_: list[PeptideCandidate] = []

    def score_candidates(
        self,
        candidates: list[PeptideCandidate],
        precomputed_hla: dict[tuple[str, str], HLAPrediction] | None = None,
    ) -> list[IntegrativePrediction]:
        is_v7 = self.engine_version in {"v7", "v7.1", "v7.2"}
        is_v6 = self.engine_version in {"v6", "v7", "v7.1", "v7.2"}
        work_candidates: list[PeptideCandidate] = list(candidates)
        wt_recon_meta: dict[int, dict[str, float]] = {}

        # v6.0 AUTO-WT & NATIVE-FLANK HYDRATION FOR CANCER NEOANTIGENS (before HLA adapter pass!)
        if is_v6 and self.auto_reconstruct_wt:
            need_wt_idx = [
                i
                for i, c in enumerate(work_candidates)
                if c.regime == RegimeType.CANCER
                and not c.wt_peptide
                and not detect_unsupported_ptm(c.peptide)
                and 8 <= len(c.peptide.strip()) <= 14
            ]
            if need_wt_idx:
                try:
                    recon = get_default_wt_reconstructor()
                    if recon.is_loaded:
                        uniq_q = sorted({work_candidates[i].peptide.strip().upper() for i in need_wt_idx})
                        hits = recon.reconstruct_batch(uniq_q)
                        for idx_c in need_wt_idx:
                            c = work_candidates[idx_c]
                            h = hits.get(c.peptide.strip().upper())
                            if h is not None and h.found and h.edit_distance in (1, 2) and h.wt_peptide:
                                updates: dict[str, object] = {"wt_peptide": h.wt_peptide}
                                if not c.flank_n and h.flank_n:
                                    updates["flank_n"] = h.flank_n
                                if not c.flank_c and h.flank_c:
                                    updates["flank_c"] = h.flank_c
                                if (not c.source_protein_id or c.source_protein_id == "unknown") and h.gene_symbol:
                                    updates["source_protein_id"] = h.gene_symbol
                                work_candidates[idx_c] = c.model_copy(update=updates)
                                wt_recon_meta[idx_c] = {
                                    "wt_reconstructed": 1.0,
                                    "wt_edit_distance": float(h.edit_distance),
                                    "wt_mutated_pos": float(h.mutated_positions[0] if h.mutated_positions else 0),
                                }
                except Exception:
                    pass
        self.last_hydrated_candidates_ = list(work_candidates)

        # 1. Gather HLA backbone predictions (unless fully precomputed)
        hla_map: dict[tuple[str, str], HLAPrediction] = dict(precomputed_hla or {})
        missing = [c for c in work_candidates if (c.peptide.strip().upper(), c.allele.strip()) not in hla_map]
        if missing:
            raw_preds: list[HLAPrediction] = []
            for adapter in self.adapters:
                if adapter.is_available():
                    raw_preds.extend(adapter.predict(missing, allow_2digit_expansion=self.allow_2digit_expansion))
            for cons in ConsensusAggregator.aggregate(raw_preds):
                hla_map[(cons.peptide, cons.canonical_allele)] = cons
                hla_map[(cons.peptide, cons.raw_allele)] = cons

        # v6.0: If precomputed_hla supplied MT predictions WITHOUT wt_rank_el, batch-score reconstructed WT peptides!
        if is_v6 and precomputed_hla:
            wt_needed_cands: list[PeptideCandidate] = []
            seen_wt_pairs: set[tuple[str, str]] = set()
            for c in work_candidates:
                if not c.wt_peptide or detect_unsupported_ptm(c.wt_peptide):
                    continue
                pep_u = c.peptide.strip().upper()
                wt_u = c.wt_peptide.strip().upper()
                mp = canonicalize_allele(c.allele, allow_2digit_expansion=self.allow_2digit_expansion)
                if mp.status != "OK":
                    continue
                hp = hla_map.get((pep_u, mp.canonical_allele)) or hla_map.get((pep_u, c.allele.strip()))
                if hp is not None and hp.wt_rank_el is None and (wt_u, mp.canonical_allele) not in seen_wt_pairs:
                    seen_wt_pairs.add((wt_u, mp.canonical_allele))
                    if (wt_u, mp.canonical_allele) not in hla_map:
                        wt_needed_cands.append(
                            PeptideCandidate(
                                peptide=wt_u,
                                allele=mp.canonical_allele,
                                track=TrackType.CD8,
                                regime=c.regime,
                            )
                        )
            if wt_needed_cands:
                wt_raw: list[HLAPrediction] = []
                for adapter in self.adapters:
                    if adapter.is_available():
                        wt_raw.extend(adapter.predict(wt_needed_cands, allow_2digit_expansion=self.allow_2digit_expansion))
                for cons in ConsensusAggregator.aggregate(wt_raw):
                    hla_map[(cons.peptide, cons.canonical_allele)] = cons

        results: list[IntegrativePrediction] = []
        for idx_cand, cand in enumerate(work_candidates):
            regime_cfg = load_regime_config(cand.regime.value)
            flags: list[str] = [DiagnosticFlag.CTX_HOST_STATE_UNOBSERVED.value]
            if not self.verified_3d_mep:
                flags.append(DiagnosticFlag.FLAG_3D_MEP_UNVERIFIED.value)
            flags.append(DiagnosticFlag.FLAG_PTM_UNVERIFIED.value)
            if not cand.is_noncanonical_nuorf:
                flags.append(DiagnosticFlag.CTX_DARK_PEPTIDOME_BLIND.value)

            # Guard 1: Never strip PTMs silently!
            if detect_unsupported_ptm(cand.peptide):
                flags.append(DiagnosticFlag.FLAG_UNSUPPORTED_MODIFICATION.value)
                results.append(
                    IntegrativePrediction(
                        peptide=cand.peptide,
                        canonical_allele=cand.allele,
                        track=TrackType.CD8,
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
                        allele_evidence_tier=AlleleEvidenceTier.UNSUPPORTED_BY_BACKEND,
                        diagnostic_flags=sorted(set(flags)),
                    )
                )
                continue

            mapping = canonicalize_allele(cand.allele, allow_2digit_expansion=self.allow_2digit_expansion)
            if mapping.status != "OK":
                results.append(
                    IntegrativePrediction(
                        peptide=cand.peptide,
                        canonical_allele=mapping.canonical_allele,
                        track=TrackType.CD8,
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
                        allele_evidence_tier=mapping.evidence_tier,
                        diagnostic_flags=sorted(set(flags)),
                    )
                )
                continue

            canon = mapping.canonical_allele
            pep = cand.peptide.strip().upper()
            hla_pred = hla_map.get((pep, canon)) or hla_map.get((pep, cand.allele.strip()))
            if is_v6 and hla_pred is not None and hla_pred.status == "OK" and cand.wt_peptide and hla_pred.wt_rank_el is None:
                wt_hp = hla_map.get((cand.wt_peptide.strip().upper(), canon))
                if wt_hp is not None and wt_hp.status == "OK":
                    hla_pred = hla_pred.model_copy(
                        update={
                            "wt_rank_el": wt_hp.rank_el,
                            "wt_rank_ba": wt_hp.rank_ba,
                            "wt_ic50_nm": wt_hp.ic50_nm,
                            "wt_stability_t_half_h": wt_hp.stability_t_half_h,
                        }
                    )
            if hla_pred is None or hla_pred.status != "OK":
                results.append(
                    IntegrativePrediction(
                        peptide=pep,
                        canonical_allele=canon,
                        track=TrackType.CD8,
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
                        allele_evidence_tier=mapping.evidence_tier,
                        diagnostic_flags=sorted(set(flags)),
                    )
                )
                continue

            # Equity & locus flags
            if mapping.evidence_tier in {
                AlleleEvidenceTier.TIER_B_DIRECT_LOW,
                AlleleEvidenceTier.TIER_D_PAN_EXTRAPOLATED_FAR,
            }:
                flags.append(DiagnosticFlag.FLAG_ALLELE_LOW_EVIDENCE_EQUITY.value)
            is_hla_c = canon.startswith("HLA-C*")
            if is_hla_c:
                flags.append(DiagnosticFlag.FLAG_HLA_C_LOW_EXPRESSION.value)

            # Tier 0 sequence diagnostics (LCR/tandem repeat decoys & N-glycan sequons)
            lcr = detect_low_complexity_or_tandem_repeat(
                pep, cand.flank_n, cand.flank_c,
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

            glyc = detect_nglycosylation_sequon(pep, cand.flank_n, cand.flank_c)
            if glyc["has_ptm_sequon_risk"] and regime_cfg["processing"].get("flag_nglycosylation_sequons", True):
                flags.append(DiagnosticFlag.CTX_PTM_INTERFERENCE_RISK.value)

            # Core biological feature modules
            proc = compute_cd8_processing_features(
                cand,
                backbone_processing_score=hla_pred.processing_score,
                prefer_immunoproteasome=bool(regime_cfg["processing"].get("prefer_immunoproteasome", True)),
                v6_precursor_tap=is_v6,
            )
            stab = compute_cd8_stability_features(
                hla_pred,
                tpm=cand.tpm,
                allele_bg_stats=self.allele_bg_stats.get(canon),
                v6_mode=is_v6,
            )
            bulge = compute_cd8_bulge_features(
                pep,
                canon,
                wt_peptide=cand.wt_peptide,
                bulge_ip=hla_pred.bulge_ip,
                bulge_il=hla_pred.bulge_il,
                gap_gp=hla_pred.gap_gp,
                gap_gl=hla_pred.gap_gl,
                consistent_bulge_length=(self.engine_version == "v7.2"),
            )
            if bulge["is_noncanonical_length"] > 0.5:
                flags.append(DiagnosticFlag.FLAG_NONCANONICAL_LENGTH.value)
            if bulge["tcr_has_free_cys"] > 0.5:
                flags.append(DiagnosticFlag.FLAG_FREE_CYSTEINE_ARTIFACT.value)

            # Self-tolerance & foreignness
            tol_cfg = regime_cfg["tolerance"]
            self_match = self.self_index.query_cd8(
                pep, canon, include_microbiome=bool(tol_cfg.get("check_microbiome_treg", False))
            )
            # Penalize severe single-cell critical-organ cross-reactivity risk (MAGE-A3/MAGE-A12/TTN guardrail)
            crit_sim = max(
                self_match.tcr_similarity if self_match.scrna_p99_critical >= 10.0 else 0.0,
                self_match.safety_hit_similarity if self_match.safety_hit_scrna_p99 >= 10.0 else 0.0,
            )
            crit_scrna = max(
                self_match.scrna_p99_critical if self_match.tcr_similarity >= 0.85 else 0.0,
                self_match.safety_hit_scrna_p99 if self_match.safety_hit_similarity >= 0.85 else 0.0,
            )
            # Exempt testis-restricted CTAs (e.g. NY-ESO-1 / CTAG1B) in cancer ONLY when verified zero vital-organ expression!
            nearest_g_up = (self_match.nearest_gene or "").strip().upper()
            is_safe_cta = (
                cand.regime.value == "cancer"
                and nearest_g_up in _SAFE_CANCER_TESTIS_GENES
                and crit_scrna < 5.0
                and self_match.scrna_p99_critical < 5.0
            )
            eff_thymic_sim = min(self_match.thymic_weighted_similarity, 0.35) if is_safe_cta else self_match.thymic_weighted_similarity
            eff_tcr_sim = min(self_match.tcr_similarity, 0.35) if is_safe_cta else self_match.tcr_similarity

            koncz_score = koncz_inverted_u_score(
                eff_thymic_sim,
                optimal_distance=float(tol_cfg["koncz_optimal_distance"]),
                bandwidth=float(tol_cfg["koncz_bandwidth"]),
            )
            dai = compute_stratified_dai(
                pep,
                cand.wt_peptide,
                canon,
                mt_rank_el=hla_pred.rank_el,
                wt_rank_el=hla_pred.wt_rank_el,
                mt_rank_ba=hla_pred.rank_ba,
                wt_rank_ba=hla_pred.wt_rank_ba,
                mt_ic50=hla_pred.ic50_nm,
                wt_ic50=hla_pred.wt_ic50_nm,
                mt_t_half_h=float(stab["t_half_h"]),
                wt_t_half_h=hla_pred.wt_stability_t_half_h,
            )
            if tol_cfg.get("use_dai_stratification", False) and dai["has_wt_pair"]:
                if is_v6 and dai["is_anchor_mutation"] and float(dai["dai_log10"]) >= 0.40:
                    # v6.0 BIOPHYSICS FIX: Anchor-mutated neoantigen whose WT is unpresented (e.g. KSFKEIKLW)
                    # escapes thymic deletion even when TCR-face self_sim is high -> never crush via Koncz!
                    # Critical-organ clinical safety guardrail (below) remains 100% intact!
                    tol_combined = max(
                        float(dai["stratified_escape_score"]),
                        0.75 * float(dai["stratified_escape_score"]) + 0.25 * koncz_score,
                    )
                else:
                    tol_combined = 0.55 * float(dai["stratified_escape_score"]) + 0.45 * koncz_score
            else:
                tol_combined = koncz_score

            if crit_sim >= 0.85 and crit_scrna >= 10.0:
                flags.append(DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value)
                if not (is_v6 and cand.regime == RegimeType.AUTOIMMUNE):
                    tol_combined *= 0.25
                if is_v6 and cand.regime != RegimeType.AUTOIMMUNE:
                    hard_veto *= 0.25

            tcr_face, _ = extract_cd8_tcr_face(pep, canon)
            foreignness = compute_foreignness_score(tcr_face, query_peptide=pep)

            # Multi-omics & regime-specific context gate (decouple expression supply from clonal CCF truncal gate!)
            omics_score = 0.55
            missing_ctx = 0
            if cand.tpm is None:
                flags.append(DiagnosticFlag.CTX_MISSING_EXPRESSION.value)
                missing_ctx += 1
            else:
                vaf_mod = min(1.0, max(0.25, (cand.vaf / 0.25) if cand.vaf is not None else 1.0))
                omics_score = min(1.0, (math.log1p(cand.tpm) / math.log1p(100.0)) * vaf_mod)

            if cand.protein_half_life_class == "unknown":
                flags.append(DiagnosticFlag.CTX_CROSS_PRIMING_BLIND.value)
                missing_ctx += 1
            if cand.kinetic_phase == "unknown":
                flags.append(DiagnosticFlag.CTX_COMPETITION_UNMODELED.value)

            if cand.regime.value == "cancer":
                if cand.hla_loh_lost is None and cand.b2m_jak_tap_altered is None:
                    flags.append(DiagnosticFlag.CTX_MISSING_TUMOR_GIE.value)
                    missing_ctx += 1
                if cand.hla_loh_lost:
                    flags.append(DiagnosticFlag.FLAG_HLA_LOH_LOST.value)
                    hard_veto *= 0.05  # Presenting HLA allele deleted in tumor ("ghost epitope")
                if cand.b2m_jak_tap_altered:
                    hard_veto *= 0.15
                if cand.ccf is not None:
                    # Smooth clonal truncal gate: ccf >= 0.8 -> ~0.88+, subclonal ccf < 0.3 -> ~0.21
                    clonal_gate = 1.0 / (1.0 + math.exp(-(cand.ccf - 0.50) / 0.15))
                    omics_score = 0.50 * omics_score + 0.50 * clonal_gate
                if cand.is_oncogene:
                    omics_score = min(1.0, omics_score + 0.12)
                if cand.in_presentation_hotspot:
                    omics_score = min(1.0, omics_score + 0.10)

            # Pathogen-specific forensic alerts
            if cand.is_hyperconserved_pathogen_epitope:
                flags.append(DiagnosticFlag.FLAG_HYPERCONSERVED_DECOY_RISK.value)
            if cand.is_commensal_colonizer_surface:
                flags.append(DiagnosticFlag.FLAG_PREEXISTING_IMPRINTING_RISK.value)
            if cand.is_multigene_variable_family:
                hard_veto *= 0.45

            if is_v7:
                p_pres, pres_log_score = presentation_rank_to_prob_v7_cd8(
                    hla_pred.rank_el, hla_pred.score_el, rank_ba=hla_pred.rank_ba
                )
            elif is_v6:
                p_pres, pres_log_score = presentation_rank_to_prob_v6_cd8(
                    hla_pred.rank_el, hla_pred.score_el, rank_ba=hla_pred.rank_ba
                )
            else:
                p_pres = presentation_rank_to_prob(
                    hla_pred.rank_el, hla_pred.score_el, is_cd4=False, rank_ba=hla_pred.rank_ba
                )
                pres_log_score = None

            axes = {
                "stability": float(stab["cd8_stability_score"]),
                "processing": float(proc["cd8_processing_score"]),
                "bulge_tcr": float(bulge["cd8_bulge_score"]),
                "tolerance_koncz": float(tol_combined),
                "foreignness": float(foreignness),
                "omics_context": float(omics_score),
            }
            has_omics_ctx = bool(
                cand.tpm is not None or cand.ccf is not None or cand.vaf is not None or cand.is_oncogene
            )
            scored = score_mechanistic_cd8(
                axes=axes,
                regime_cfg=regime_cfg,
                p_presentation=p_pres,
                allele_tier=mapping.evidence_tier,
                backbone_agreement_std=hla_pred.backbone_agreement_std,
                missing_flag_count=missing_ctx,
                is_noncanonical_len=bulge["is_noncanonical_length"] > 0.5,
                is_hla_c=is_hla_c,
                hard_veto_multiplier=hard_veto,
                engine_version=self.engine_version,
                pres_log_score=pres_log_score,
                has_omics_context=has_omics_ctx,
                has_flanks=bool(clean_flank_sequence(cand.flank_n) or clean_flank_sequence(cand.flank_c)),
            )
            if scored["abstain_ood"]:
                flags.append(DiagnosticFlag.FLAG_ABSTAIN_OOD.value)

            flat_features: dict[str, float] = {
                "rank_el": float(hla_pred.rank_el if hla_pred.rank_el is not None else 50.0),
                "rank_ba": float(hla_pred.rank_ba if hla_pred.rank_ba is not None else 50.0),
                "score_el": float(hla_pred.score_el if hla_pred.score_el is not None else 0.0),
                "p_presentation": p_pres,
                "base_margin_logit": float(scored["base_margin_logit"]),
                "hard_veto_multiplier": round(hard_veto, 5),
                "distance_to_train": float(hla_pred.distance_to_train or 0.0),
                "koncz_score": koncz_score,
                "dai_log10": float(dai["dai_log10"]),
                "dai_ba_log10": float(dai["dai_ba_log10"]),
                "dai_escape_score": float(dai["stratified_escape_score"]),
                "is_anchor_mutation": 1.0 if dai["is_anchor_mutation"] else 0.0,
                "is_tcr_facing_mutation": 1.0 if dai["is_tcr_facing_mutation"] else 0.0,
                "tcr_delta_phys": float(dai["tcr_delta_phys"]),
                "foreignness": foreignness,
                "omics_context": round(omics_score, 4),
                "shannon_entropy": float(lcr["shannon_entropy"]),
                "max_repeat_fraction": float(lcr["max_repeat_fraction"]),
                "self_tcr_similarity": eff_tcr_sim,
                "self_scrna_p99": self_match.scrna_p99_critical,
                "safety_hit_similarity": self_match.safety_hit_similarity,
                "safety_hit_scrna_p99": self_match.safety_hit_scrna_p99,
                **{k: float(v) for k, v in proc.items() if isinstance(v, (int, float, bool))},
                **{k: float(v) for k, v in stab.items()},
                **{k: float(v) for k, v in bulge.items()},
            }
            if is_v6:
                flat_features["pres_log_score"] = float(pres_log_score or 0.0)
                flat_features["wt_reconstructed"] = float(wt_recon_meta.get(idx_cand, {}).get("wt_reconstructed", 0.0))
                flat_features["wt_edit_distance"] = float(wt_recon_meta.get(idx_cand, {}).get("wt_edit_distance", 0.0))
                flat_features["wt_mutated_pos"] = float(wt_recon_meta.get(idx_cand, {}).get("wt_mutated_pos", 0.0))

            results.append(
                IntegrativePrediction(
                    peptide=pep,
                    canonical_allele=canon,
                    track=TrackType.CD8,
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
                    axis_contributions=scored["axis_contributions"],
                    nearest_self_peptide=self_match.nearest_peptide,
                    nearest_self_gene=self_match.nearest_gene,
                    nearest_self_tcr_similarity=self_match.tcr_similarity,
                    nearest_self_scrna_p99_critical=self_match.scrna_p99_critical,
                    nearest_self_ms_confirmed=self_match.ms_confirmed,
                    janus_tcr_degeneracy=self_match.janus_human_degeneracy + self_match.janus_microbiome_degeneracy,
                    allele_evidence_tier=mapping.evidence_tier,
                    diagnostic_flags=sorted(set(flags)),
                    features=flat_features,
                )
            )
        return results
