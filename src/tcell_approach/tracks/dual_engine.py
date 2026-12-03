"""Cross-Track CD4+ <-> CD8+ cDC1 Cooperation Coupler & Unified Dual-Track Engine (`v5.0`).

Hard Invariance Contract (Gate G7 / G6):
  - Composes existing immutable `CD8TrackPipeline` and `CD4TrackPipeline` instances read-only.
  - NEVER modifies Step-1 `p_presentation`, Step-2 `p_pop_response`, `p_teff`, `p_treg_risk`,
    `hard_veto_multiplier`, or single-track `diagnostic_flags`.
  - Attaches `IntegrativePrediction.memory_fate` (`MemoryFatePrediction`) orthogonally.
  - Enforces strict physical linkage rules: `"unknown"` source proteins are NEVER linked across tracks!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from tcell_approach.adapters import build_configured_adapters
from tcell_approach.adapters.base import HLABackboneAdapter
from tcell_approach.models.memory_fate import MemoryFateModel
from tcell_approach.provenance import compute_dual_regional_spc90
from tcell_approach.schemas import (
    HostContext,
    IntegrativePrediction,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tolerance import SelfToleranceIndex
from tcell_approach.tracks.cd4 import CD4TrackPipeline
from tcell_approach.tracks.cd8 import CD8TrackPipeline

_UNLINKABLE_IDS = {"", "unknown", "none", "na", "nan", "null"}


def resolve_antigen_link_key(candidate: PeptideCandidate, linkage_mode: str = "same_antigen") -> str | None:
    """Resolve physical cDC1 antigen-uptake linkage key. NEVER links 'unknown' proteins."""
    cid = str(candidate.construct_id or "").strip()
    pid = str(candidate.source_protein_id or "").strip()
    cid_ok = cid if cid.lower() not in _UNLINKABLE_IDS else None
    pid_ok = pid if pid.lower() not in _UNLINKABLE_IDS else None
    if linkage_mode == "shared_construct":
        return cid_ok or pid_ok
    return pid_ok or cid_ok


def compute_cd4_helper_potency(pred: IntegrativePrediction) -> float:
    """Compute single-epitope CD4+ helper licensing potency h_j in [0, 1] for XCR1+ cDC1."""
    if pred.status != "OK" or pred.track != TrackType.CD4:
        return 0.0
    p_teff = float(pred.p_teff if pred.p_teff is not None else pred.p_pop_response)
    p_treg = float(pred.p_treg_risk or 0.0)
    p_anergy = float(pred.p_anergy_risk or 0.0)
    dm_s = float(pred.features.get("cd4_dm_stability_score", 0.55))
    h_j = p_teff * max(0.0, 1.0 - p_treg) * max(0.0, 1.0 - 0.70 * p_anergy) * (0.55 + 0.45 * dm_s)
    return min(1.0, max(0.0, h_j))


def compute_cd4_bystander_treg_suppression(pred: IntegrativePrediction) -> float:
    """Compute dominant bystander Treg suppression signal on a co-presenting cDC1."""
    if pred.status != "OK" or pred.track != TrackType.CD4:
        return 0.0
    p_treg = float(pred.p_treg_risk or 0.0)
    if p_treg <= 0.45:
        return 0.0
    p_pres = float(pred.p_presentation)
    return min(1.0, max(0.0, p_pres * ((p_treg - 0.45) / 0.55)))


def _apply_clinical_safety_guardrails_inplace(
    ok_preds: list[IntegrativePrediction],
    prob_mean: np.ndarray,
    epistemic_std: np.ndarray,
    track: TrackType,
    regime: RegimeType,
    p_low: np.ndarray | None = None,
    p_high: np.ndarray | None = None,
    apply_legacy_cancer_mod: bool = False,
    conformal_include_zero: np.ndarray | None = None,
    conformal_include_one: np.ndarray | None = None,
    conformal_abstain: np.ndarray | None = None,
) -> None:
    """Single shared clinical safety veto & UQ propagation block for ALL Stage-2 backends (.joblib & .pt)."""
    for idx, pred in enumerate(ok_preds):
        pred.features["stage1_p_pop_response"] = pred.p_pop_response
        eff_regime = pred.regime or regime
        raw_p = float(prob_mean[idx])
        pred.features["p_cal_before_safety_veto"] = round(max(0.0001, min(0.9999, raw_p)), 6)
        hard_veto = float(pred.features.get("hard_veto_multiplier", 1.0))
        crit_sim = float(pred.features.get("safety_hit_similarity", pred.features.get("self_tcr_similarity", 0.0)))
        crit_scrna = float(pred.features.get("safety_hit_scrna_p99", pred.features.get("self_scrna_p99", 0.0)))
        if crit_sim >= 0.85 and crit_scrna >= 10.0 and eff_regime != RegimeType.AUTOIMMUNE:
            hard_veto *= 0.30
        if track == TrackType.CD4 and (pred.p_treg_risk or 0.0) >= 0.55 and eff_regime != RegimeType.AUTOIMMUNE:
            hard_veto *= max(0.05, 1.0 - 0.85 * float(pred.p_treg_risk))
        if apply_legacy_cancer_mod and eff_regime == RegimeType.CANCER and track == TrackType.CD8:
            dai_esc = float(pred.features.get("dai_escape_score", 0.5))
            omics_c = float(pred.features.get("omics_context", 0.55))
            context_mod = max(0.35, min(1.35, 0.70 + 0.35 * (dai_esc - 0.5) + 0.40 * (omics_c - 0.55)))
            raw_p = min(0.99, raw_p * context_mod)

        final_p = max(0.0005, min(0.999, raw_p * hard_veto))
        ep_s = float(epistemic_std[idx])
        # Use 6-decimal precision so compressed clinical priors (e.g. 0.05) never introduce rounding rank ties!
        pred.p_pop_response = round(final_p, 6)
        if p_low is not None and p_high is not None:
            lo_val = max(0.0, float(p_low[idx]) * min(1.0, hard_veto))
            hi_val = min(1.0, float(p_high[idx]) * min(1.0, hard_veto))
            pred.p_pop_low = round(min(lo_val, final_p), 4)
            pred.p_pop_high = round(max(hi_val, final_p), 4)
        else:
            pred.p_pop_low = round(max(0.0, final_p - 1.64 * ep_s), 4)
            pred.p_pop_high = round(min(1.0, final_p + 1.64 * ep_s), 4)
        if conformal_include_zero is not None:
            pred.features["conformal_include_zero"] = float(bool(conformal_include_zero[idx]))
        if conformal_include_one is not None:
            pred.features["conformal_include_one"] = float(bool(conformal_include_one[idx]))
        if conformal_abstain is not None:
            pred.features["conformal_abstain"] = float(bool(conformal_abstain[idx]))
        pred.aleatoric_variance = round(final_p * (1.0 - final_p), 4)
        pred.epistemic_uncertainty = round(min(0.85, max(pred.epistemic_uncertainty, ep_s)), 4)
        if track == TrackType.CD4:
            pred.p_teff = pred.p_pop_response


def _extract_hydrated_wt_and_flanks(
    predictions: list[IntegrativePrediction],
    ok_indices: list[int],
    ok_preds: list[IntegrativePrediction],
    track: TrackType,
    regime: RegimeType,
    candidates: list[PeptideCandidate] | None,
) -> tuple[list[str], list[str], list[str]]:
    """Reuse already-hydrated WT/flanks from candidates; reconstruct only if still missing for cancer CD8+."""
    wt_list = [""] * len(ok_preds)
    fn_list = [""] * len(ok_preds)
    fc_list = [""] * len(ok_preds)
    if candidates is not None and len(candidates) == len(predictions):
        for k_ok, orig_i in enumerate(ok_indices):
            c = candidates[orig_i]
            wt_list[k_ok] = str(c.wt_peptide or "").strip().upper()
            fn_list[k_ok] = str(c.flank_n or "").strip().upper()
            fc_list[k_ok] = str(c.flank_c or "").strip().upper()

    if track == TrackType.CD8 and regime == RegimeType.CANCER and any(not w for w in wt_list):
        try:
            from tcell_approach.tolerance import get_default_wt_reconstructor

            recon = get_default_wt_reconstructor()
            if recon.is_loaded:
                q_peps = sorted({ok_preds[k].peptide for k, w in enumerate(wt_list) if not w})
                hits = recon.reconstruct_batch(q_peps)
                for k, p in enumerate(ok_preds):
                    if not wt_list[k]:
                        h = hits.get(p.peptide)
                        if h is not None and h.found and h.edit_distance in (1, 2) and h.wt_peptide:
                            wt_list[k] = h.wt_peptide
                            if not fn_list[k] and h.flank_n:
                                fn_list[k] = h.flank_n
                            if not fc_list[k] and h.flank_c:
                                fc_list[k] = h.flank_c
        except Exception:
            pass
    return wt_list, fn_list, fc_list


def apply_stage2_bundle_inplace(
    predictions: list[IntegrativePrediction],
    bundle_path: str | Path,
    track: TrackType,
    regime: RegimeType,
    host_context: HostContext,
    candidates: list[PeptideCandidate] | None = None,
    preloaded_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a frozen Stage-2 reranker (`.joblib` v3/v4/v6/v7.1 or `.pt` v7 GPU Cross-Attention) cleanly in-place."""
    model_path = Path(bundle_path)
    ok_indices = [i for i, p in enumerate(predictions) if p.status == "OK"]
    ok_preds = [predictions[i] for i in ok_indices]
    if not ok_preds:
        return {"model_name": model_path.name, "reranked": 0}

    # --- v7.0 PyTorch GPU PMHCTCRCrossAttentionNet (.pt + .meta.json) ---
    if model_path.suffix.lower() == ".pt":
        meta_path = model_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing v7 model metadata sidecar: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bundle_track = str(meta.get("track", track.value)).lower()
        if bundle_track != track.value:
            raise ValueError(f"v7 model track mismatch: model={bundle_track} vs track={track.value}")

        # In untyped PBMC promiscuous mode, preserve direct Pan24 scoring (zero dummy-allele groove noise!)
        if track == TrackType.CD4 and host_context.cd4_mode == "promiscuous_panel":
            for pred in ok_preds:
                pred.features["v7_pbmc_direct_pan24_ba"] = 1.0
            return {"model_name": model_path.name, "reranked": len(ok_preds), "mode": "v7_pbmc_direct_pan24"}

        wt_list, fn_list, fc_list = _extract_hydrated_wt_and_flanks(
            predictions, ok_indices, ok_preds, track, regime, candidates
        )

        # Attach frozen BigMHC-EL GPU features for CD8+ if not already present
        if track == TrackType.CD8 and any("bigmhc_el_logit" not in p.features for p in ok_preds):
            try:
                from tcell_approach.adapters import BigMHCELGPUExtractor

                ext = BigMHCELGPUExtractor()
                emb_df = ext.build_feature_table(
                    peptides=[p.peptide for p in ok_preds],
                    alleles=[p.canonical_allele for p in ok_preds],
                    wt_peptides=[w if w else None for w in wt_list],
                    use_gpu=True,
                )
                for p, erow in zip(ok_preds, emb_df.to_dict(orient="records")):
                    for k_e, v_e in erow.items():
                        p.features[k_e] = float(v_e)
            except Exception:
                pass

        df_ok = pd.DataFrame([dict(p.features) for p in ok_preds])
        df_ok["peptide"] = [p.peptide for p in ok_preds]
        df_ok["canonical_allele"] = [p.canonical_allele for p in ok_preds]
        df_ok["wt_peptide"] = wt_list
        df_ok["flank_n"] = fn_list
        df_ok["flank_c"] = fc_list

        tgt_prev = host_context.target_prevalence
        if (
            tgt_prev is None
            and track == TrackType.CD8
            and host_context.calibration_prior_mode in {"auto", "regime_clinical"}
            and regime == RegimeType.CANCER
        ):
            tgt_prev = 0.06

        from tcell_approach.models.neural_crossattn import V7CrossAttentionClient

        client = V7CrossAttentionClient()
        nn_out = client.predict_ensemble(
            df=df_ok,
            model_path=model_path,
            track=track.value,
            regime=regime.value,
            calibration_prior_mode=host_context.calibration_prior_mode,
            target_prevalence=tgt_prev,
            return_attn=True,
            use_gpu_esm2=True,
        )
        enr_df = nn_out["enriched_df"]
        attn_w = nn_out.get("attn_weights")  # (N, 13, 34)

        for idx, pred in enumerate(ok_preds):
            pred.features["v7_raw_rank_z"] = round(float(nn_out["raw_rank_z"][idx]), 4)
            pred.features["v7_anchor_logit"] = round(float(nn_out["anchor_mean"][idx]), 4)
            pred.features["v7_delta_neural"] = round(float(nn_out["delta_neural_mean"][idx]), 4)
            for ek in ("esm2_has_wt_pair", "esm2_mt_wt_l2", "esm2_mt_wt_cos_dist", "esm2_mut_site_l2", "esm2_tcr_face_shift_l2"):
                if ek in enr_df.columns:
                    pred.features[ek] = round(float(enr_df[ek].iloc[idx]), 5)
            if attn_w is not None:
                pos_focus = attn_w[idx].max(axis=-1)
                top_pos = int(np.argmax(pos_focus))
                pred.features["v7_top_attn_pos"] = float(top_pos + 1)
                pred.features["v7_top_attn_weight"] = round(float(pos_focus[top_pos]), 4)

        _apply_clinical_safety_guardrails_inplace(
            ok_preds=ok_preds,
            prob_mean=np.asarray(nn_out["prob_mean"], dtype=float),
            epistemic_std=np.asarray(nn_out["prob_std"], dtype=float),
            track=track,
            regime=regime,
            apply_legacy_cancer_mod=False,
        )
        return {"model_name": model_path.name, "reranked": len(ok_preds), "mode": "v7_crossattn_gpu"}

    bundle = preloaded_bundle if preloaded_bundle is not None else joblib.load(model_path)
    bundle_track = bundle.get("track") or ("cd4" if "cd4_v4" in str(bundle.get("version", "")) else track.value)
    if bundle_track != track.value:
        raise ValueError(f"Residual model track mismatch: model={bundle_track} vs track={track.value}")

    combiner_mode = str(bundle.get("combiner_mode", ""))
    is_v72_manuscript = combiner_mode in {"v7_2_manuscript", "v7_2_stage1_platt"}
    is_v6_or_v71 = combiner_mode in {"v6_hybrid", "v7_1_pruned", "v7_1_stage1_platt", "v7_2_manuscript", "v7_2_stage1_platt"}
    is_stage1_platt = combiner_mode in {"v7_1_stage1_platt", "v7_2_stage1_platt"}

    # v7.1 / v7.2 UNIFIED PBMC BYPASS: In untyped PBMC promiscuous_panel mode, NEVER run dummy-allele trees!
    # Preserves direct Pan24 scoring (fixing the Suite 11C 0.6033 -> 0.5247 regression cleanly!).
    if is_v6_or_v71 and track == TrackType.CD4 and host_context.cd4_mode == "promiscuous_panel":
        from scipy.special import expit as _expit
        from tcell_approach.models.mechanistic import apply_bayes_prior_shift, resolve_target_prior_prevalence

        hv_arr = np.clip(np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in ok_preds], dtype=float), 0.02, 1.0)
        p_raw = np.clip(
            np.array([float(p.p_teff if p.p_teff is not None else p.p_pop_response) for p in ok_preds], dtype=float) / hv_arr,
            0.001,
            0.995,
        )
        if "pbmc_platt_a" in bundle and "pbmc_platt_b" in bundle:
            z_raw = np.log(p_raw / (1.0 - p_raw))
            p_cal = _expit(float(bundle["pbmc_platt_a"]) * z_raw + float(bundle["pbmc_platt_b"]))
            pi_dev = float(bundle.get("train_prevalence", 0.55))
            pi_tgt = resolve_target_prior_prevalence(
                regime=regime.value,
                calibration_prior_mode=host_context.calibration_prior_mode,
                explicit_target_prevalence=host_context.target_prevalence,
                pi_dev=pi_dev,
            )
            p_cal = np.asarray(apply_bayes_prior_shift(p_cal, pi_dev=pi_dev, pi_target=pi_tgt), dtype=float)
            _apply_clinical_safety_guardrails_inplace(
                ok_preds=ok_preds,
                prob_mean=p_cal,
                epistemic_std=np.array([p.epistemic_uncertainty for p in ok_preds], dtype=float),
                track=track,
                regime=regime,
                apply_legacy_cancer_mod=False,
            )
        for pred in ok_preds:
            pred.features["v71_pbmc_direct_bypass"] = 1.0
        return {"model_name": model_path.name, "reranked": len(ok_preds), "mode": "pbmc_direct_bypass"}

    # Optional rank-preserving calibrated Stage-1 bundle (`v7_1_stage1_platt` / `v7_2_stage1_platt`)
    if is_stage1_platt:
        from scipy.special import expit as _expit
        from tcell_approach.models.mechanistic import apply_bayes_prior_shift, resolve_target_prior_prevalence

        hv_arr = np.clip(np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in ok_preds], dtype=float), 0.02, 1.0)
        p_raw = np.clip(
            np.array([float(p.p_teff if p.p_teff is not None else p.p_pop_response) for p in ok_preds], dtype=float) / hv_arr,
            0.001,
            0.995,
        )
        z_raw = np.log(p_raw / (1.0 - p_raw))
        p_dev = _expit(float(bundle["platt_a"]) * z_raw + float(bundle["platt_b"]))
        pi_dev = float(bundle.get("train_prevalence", 0.55))
        pi_tgt = resolve_target_prior_prevalence(
            regime=regime.value,
            calibration_prior_mode=host_context.calibration_prior_mode,
            explicit_target_prevalence=host_context.target_prevalence,
            pi_dev=pi_dev,
        )
        p_cal = np.asarray(apply_bayes_prior_shift(p_dev, pi_dev=pi_dev, pi_target=pi_tgt), dtype=float)
        _apply_clinical_safety_guardrails_inplace(
            ok_preds=ok_preds,
            prob_mean=p_cal,
            epistemic_std=np.array([p.epistemic_uncertainty for p in ok_preds], dtype=float),
            track=track,
            regime=regime,
            apply_legacy_cancer_mod=False,
        )
        return {"model_name": model_path.name, "reranked": len(ok_preds), "mode": combiner_mode}

    reranker = bundle.get("reranker") or bundle["model"]
    feat_cols: list[str] = list(bundle["feature_cols"])
    is_cd4_v4_decoupled = combiner_mode == "two_step_bayes_platt"
    is_v3_decoupled = ("model" in bundle and "reranker" not in bundle) and not is_cd4_v4_decoupled and not is_v6_or_v71
    anchor_mode = str(
        bundle.get(
            "anchor_mode",
            "stage1_logit" if is_v3_decoupled else ("presentation_logit" if track == TrackType.CD8 else "stage1_margin"),
        )
    )

    # v6.0 / v7.1 / v7.2 CD8+: automatically attach frozen BigMHC-EL embeddings (with explicit warning/flag on failure!)
    if is_v6_or_v71 and track == TrackType.CD8 and any(c.startswith("bigmhc_") for c in feat_cols):
        need_emb = any("bigmhc_el_logit" not in p.features for p in ok_preds)
        if need_emb:
            need_delta_wt = any(c.startswith("delta_bigmhc_") or c.startswith("delta_att_") for c in feat_cols)
            try:
                from tcell_approach.adapters import BigMHCELGPUExtractor

                if need_delta_wt:
                    wt_list, _, _ = _extract_hydrated_wt_and_flanks(
                        predictions, ok_indices, ok_preds, track, regime, candidates
                    )
                    wt_arg = [w if w else None for w in wt_list]
                else:
                    wt_arg = [None] * len(ok_preds)
                ext = BigMHCELGPUExtractor()
                emb_df = ext.build_feature_table(
                    peptides=[p.peptide for p in ok_preds],
                    alleles=[p.canonical_allele for p in ok_preds],
                    wt_peptides=wt_arg,
                    use_gpu=True,
                )
                for p, erow in zip(ok_preds, emb_df.to_dict(orient="records")):
                    for k, v in erow.items():
                        p.features[k] = float(v)
                if getattr(ext, "last_extraction_error_", None):
                    for p in ok_preds:
                        if float(p.features.get("bigmhc_att_l2", 0.0)) == 0.0 and "BIGMHC_EL_UNAVAILABLE_ZEROED" not in p.diagnostic_flags:
                            p.diagnostic_flags.append("BIGMHC_EL_UNAVAILABLE_ZEROED")
            except Exception as exc:
                warnings.warn(
                    f"BigMHC-EL feature extraction failed ({exc}); BigMHC-EL features defaulted to 0.0 and flagged.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for p in ok_preds:
                    if "BIGMHC_EL_UNAVAILABLE_ZEROED" not in p.diagnostic_flags:
                        p.diagnostic_flags.append("BIGMHC_EL_UNAVAILABLE_ZEROED")

    X_ok = pd.DataFrame([{c: float(p.features.get(c, 0.0)) for c in feat_cols} for p in ok_preds])
    p_pres_ok = np.clip(np.array([p.p_presentation for p in ok_preds], dtype=float), 0.0005, 0.9995)

    if is_v6_or_v71:
        from tcell_approach.config import load_regime_config
        from tcell_approach.models.mechanistic import apply_bayes_prior_shift, resolve_target_prior_prevalence

        ml_out = reranker.predict_with_uncertainty(X_ok, override_assay_channel=True)
        pi_dev = float(bundle.get("train_prevalence", getattr(reranker, "train_prevalence_", 0.50)))
        pi_target: float | None = None
        if track == TrackType.CD4:
            pi_target = resolve_target_prior_prevalence(
                regime=regime.value,
                calibration_prior_mode=host_context.calibration_prior_mode,
                explicit_target_prevalence=host_context.target_prevalence,
                pi_dev=pi_dev,
            )
        elif host_context.target_prevalence is not None or (
            host_context.calibration_prior_mode == "regime_clinical"
        ) or (
            host_context.calibration_prior_mode == "auto" and regime == RegimeType.CANCER
        ):
            if host_context.target_prevalence is not None:
                pi_target = float(host_context.target_prevalence)
            elif is_v72_manuscript:
                # Strictly pre-registered configs/regimes/<regime>.yaml CD8 prior (cancer=0.05) — never ad-hoc 0.06!
                pi_target = float(load_regime_config(regime.value)["prior_prevalence"].get("cd8_presented", 0.05))
            else:
                pi_target = 0.06

        # v7.2.1 B2 fix: apply smooth physics non-binder presentation gate BEFORE Bayes prior-shift so
        # apply_bayes_prior_shift() is 100% strictly rank-preserving (exact ΔAUROC == 0.0000 across all priors)!
        if track == TrackType.CD8 and (is_v72_manuscript or bool(bundle.get("apply_presentation_gate_floor", False))):
            pls_arr = np.array(
                [
                    float(
                        p.features.get(
                            "pres_log_score",
                            np.log(np.clip(p.p_presentation, 0.001, 0.999) / (1.0 - np.clip(p.p_presentation, 0.001, 0.999))) / 2.3,
                        )
                    )
                    for p in ok_preds
                ],
                dtype=float,
            )
            soft_gate = 1.0 / (1.0 + np.exp(-4.0 * (pls_arr + 0.70)))
            ml_out["prob_mean"] = np.asarray(ml_out["prob_mean"], dtype=float) * soft_gate
            if "p_low" in ml_out:
                ml_out["p_low"] = np.asarray(ml_out["p_low"], dtype=float) * soft_gate
            if "p_high" in ml_out:
                ml_out["p_high"] = np.asarray(ml_out["p_high"], dtype=float) * soft_gate

        # v7.2 C1 fix: apply Bayes prior shift monotonically to prob_mean AND heuristic [p_low, p_high]!
        if pi_target is not None:
            ml_out["prob_mean"] = apply_bayes_prior_shift(ml_out["prob_mean"], pi_dev=pi_dev, pi_target=pi_target)
            if "p_low" in ml_out:
                ml_out["p_low"] = apply_bayes_prior_shift(ml_out["p_low"], pi_dev=pi_dev, pi_target=pi_target)
            if "p_high" in ml_out:
                ml_out["p_high"] = apply_bayes_prior_shift(ml_out["p_high"], pi_dev=pi_dev, pi_target=pi_target)
    elif is_cd4_v4_decoupled:
        from scipy.special import expit as _expit
        from tcell_approach.models.mechanistic import apply_bayes_prior_shift, resolve_target_prior_prevalence

        eta1_ok = np.array([float(p.features.get("eta_post_mechanistic", 0.0)) for p in ok_preds], dtype=float)
        ml_out = reranker.predict_with_uncertainty(
            X_ok, eta1_ok, fixed_log_offset=np.zeros(len(ok_preds), dtype=float)
        )
        eta2_ok = ml_out["eta_post_stage2"]
        eta_gain = float(bundle.get("eta_gain", 1.50))
        platt_a = float(bundle.get("platt_a", 0.727))
        platt_b = float(bundle.get("platt_b", 2.028))
        pi_dev = float(bundle.get("train_prevalence", 0.5171))
        p_gate = p_pres_ok
        if host_context.cd4_mode == "promiscuous_panel":
            prom7 = np.array([float(p.features.get("prom_7allele_score", p.p_presentation)) for p in ok_preds], dtype=float)
            p_gate = np.clip(0.45 * p_pres_ok + 0.55 * prom7, 0.0005, 0.9995)
        raw_two_step = np.log(np.clip(p_gate * _expit(eta_gain * eta2_ok), 1e-6, 1.0 - 1e-6))
        prob_dev = _expit(platt_a * raw_two_step + platt_b)
        pi_target = resolve_target_prior_prevalence(
            regime=regime.value,
            calibration_prior_mode=host_context.calibration_prior_mode,
            explicit_target_prevalence=host_context.target_prevalence,
            pi_dev=pi_dev,
        )
        ml_out["prob_mean"] = apply_bayes_prior_shift(prob_dev, pi_dev=pi_dev, pi_target=pi_target)
        if "p_low" in ml_out:
            ml_out["p_low"] = apply_bayes_prior_shift(ml_out["p_low"], pi_dev=pi_dev, pi_target=pi_target)
        if "p_high" in ml_out:
            ml_out["p_high"] = apply_bayes_prior_shift(ml_out["p_high"], pi_dev=pi_dev, pi_target=pi_target)
    else:
        p_pres_c = np.clip(p_pres_ok, 0.005, 0.995)
        if anchor_mode == "stage1_margin":
            margin_ok = np.array([float(p.features.get("base_margin_logit", 0.0)) for p in ok_preds], dtype=float)
        elif anchor_mode == "stage1_logit":
            p_s1 = np.clip(np.array([p.p_pop_response for p in ok_preds], dtype=float), 0.005, 0.995)
            margin_ok = np.log(p_s1 / (1.0 - p_s1))
        else:
            margin_ok = np.log(p_pres_c / (1.0 - p_pres_c))
        gate_ok = p_pres_c if is_v3_decoupled else None
        ml_out = reranker.predict_with_uncertainty(X_ok, margin_ok, presentation_gate=gate_ok)

    _apply_clinical_safety_guardrails_inplace(
        ok_preds=ok_preds,
        prob_mean=np.asarray(ml_out["prob_mean"], dtype=float),
        epistemic_std=np.asarray(ml_out["epistemic_std"], dtype=float),
        track=track,
        regime=regime,
        p_low=np.asarray(ml_out["p_low"], dtype=float) if "p_low" in ml_out else None,
        p_high=np.asarray(ml_out["p_high"], dtype=float) if "p_high" in ml_out else None,
        apply_legacy_cancer_mod=(not is_v6_or_v71),
        conformal_include_zero=np.asarray(ml_out["include_zero"], dtype=bool) if "include_zero" in ml_out else None,
        conformal_include_one=np.asarray(ml_out["include_one"], dtype=bool) if "include_one" in ml_out else None,
        conformal_abstain=np.asarray(ml_out["abstain_conformal"], dtype=bool) if "abstain_conformal" in ml_out else None,
    )

    shap_df = reranker.explain_treeshap(X_ok)
    for idx, pred in enumerate(ok_preds):
        row_shap = shap_df.iloc[idx]
        top_f = row_shap.abs().sort_values(ascending=False).head(3).index.tolist()
        for rank_i, fname in enumerate(top_f, start=1):
            pred.features[f"shap_top{rank_i}_{fname}"] = round(float(row_shap[fname]), 4)

    return {"model_name": model_path.name, "reranked": len(ok_preds), "mode": combiner_mode or "legacy"}


class DualTrackCoupler:
    """Computes physical cDC1 CD4+ <-> CD8+ licensing, bystander Treg sabotage, and orthogonal Step-3 memory fate."""

    def __init__(self, memory_model: MemoryFateModel | None = None) -> None:
        self.memory_model = memory_model or MemoryFateModel()

    def couple_and_score_memory(
        self,
        cd8_candidates: list[PeptideCandidate],
        cd8_predictions: list[IntegrativePrediction],
        cd4_candidates: list[PeptideCandidate],
        cd4_predictions: list[IntegrativePrediction],
        host_context: HostContext | None = None,
        linkage_mode: str = "same_antigen",
        strict_antigen_linkage: bool = True,
    ) -> dict[str, Any]:
        """Attach `memory_fate` to every CD8+ and CD4+ prediction without mutating Step-1/2 fields."""
        if len(cd8_candidates) != len(cd8_predictions):
            raise ValueError("cd8_candidates and cd8_predictions must have identical length.")
        if len(cd4_candidates) != len(cd4_predictions):
            raise ValueError("cd4_candidates and cd4_predictions must have identical length.")

        ctx = host_context or HostContext()

        # Index valid CD4+ helpers and bystander Tregs by physical antigen/construct linkage group
        cd4_groups: dict[str, list[tuple[PeptideCandidate, IntegrativePrediction, float, float]]] = {}
        for cand, pred in zip(cd4_candidates, cd4_predictions):
            lk = resolve_antigen_link_key(cand, linkage_mode=linkage_mode)
            if lk is None or pred.status != "OK":
                continue
            h_j = compute_cd4_helper_potency(pred)
            t_j = compute_cd4_bystander_treg_suppression(pred)
            cd4_groups.setdefault(lk, []).append((cand, pred, h_j, t_j))

        group_stats: dict[str, dict[str, Any]] = {}
        for lk, items in cd4_groups.items():
            # Noisy-OR helper pool: H_help(g) = 1 - prod_j (1 - 0.85 * h_j)
            prod_no_help = 1.0
            for _, _, h_j, _ in items:
                prod_no_help *= max(0.0, 1.0 - 0.85 * h_j)
            h_help = 1.0 - prod_no_help
            t_supp = max((t_j for _, _, _, t_j in items), default=0.0)
            net_lic = min(1.0, max(0.0, h_help * (1.0 - 0.65 * t_supp)))
            ranked_helpers = sorted(items, key=lambda x: x[2], reverse=True)
            linked_eps = [p.peptide for _, p, h_j, _ in ranked_helpers if h_j >= 0.10][:5]
            group_stats[lk] = {
                "h_help_raw": round(h_help, 4),
                "t_supp": round(t_supp, 4),
                "net_licensing": round(net_lic, 4),
                "linked_cd4_epitopes": linked_eps,
                "n_cd4_linked": len(items),
            }

        # Score CD8+ memory fate with linked cDC1 licensing
        n_cd8_licensed = 0
        n_cd8_unhelped = 0
        for cand, pred in zip(cd8_candidates, cd8_predictions):
            if pred.status != "OK":
                continue
            lk = resolve_antigen_link_key(cand, linkage_mode=linkage_mode)
            if lk is not None and lk in group_stats:
                gs = group_stats[lk]
                lic = float(gs["net_licensing"])
                t_supp = float(gs["t_supp"])
                linked_eps = list(gs["linked_cd4_epitopes"])
                n_cd8_licensed += 1
            elif lk is not None:
                # Known antigen/construct but ZERO linked CD4+ helpers evaluated on this antigen!
                if ctx.cd4_help_available is not None:
                    lic = float(ctx.cd4_help_available)
                elif strict_antigen_linkage:
                    lic = 0.0
                    n_cd8_unhelped += 1
                else:
                    lic = None
                t_supp = 0.0
                linked_eps = []
            else:
                # 'unknown' source protein -> NEVER link! Respect explicit prior or emit CTX_CD4_HELP_UNOBSERVED
                lic = None
                t_supp = 0.0
                linked_eps = []

            pred.memory_fate = self.memory_model.predict_memory_fate(
                candidate=cand,
                prediction=pred,
                host_context=ctx,
                cd4_help_licensing=lic,
                linked_antigen_group_id=lk,
                linked_cd4_epitopes=linked_eps,
                bystander_treg_suppression=t_supp,
            )

        # Score CD4+ memory fate (T_CM, T_RM, germinal-center T_FH memory)
        for cand, pred in zip(cd4_candidates, cd4_predictions):
            if pred.status != "OK":
                continue
            lk = resolve_antigen_link_key(cand, linkage_mode=linkage_mode)
            t_supp = float(group_stats[lk]["t_supp"]) if (lk is not None and lk in group_stats) else 0.0
            pred.memory_fate = self.memory_model.predict_memory_fate(
                candidate=cand,
                prediction=pred,
                host_context=ctx,
                cd4_help_licensing=None,
                linked_antigen_group_id=lk,
                linked_cd4_epitopes=[],
                bystander_treg_suppression=t_supp,
            )

        return {
            "linkage_mode": linkage_mode,
            "n_linked_antigen_groups": len(group_stats),
            "n_cd8_co_licensed": n_cd8_licensed,
            "n_cd8_unhelped": n_cd8_unhelped,
            "group_stats": group_stats,
        }


class DualTrackImmunogenicityEngine:
    """Unified dual-track engine composing frozen CD8+ (v3) & CD4+ (v4.1) tracks + Step-3 memory coupler."""

    def __init__(
        self,
        cd8_adapters: list[HLABackboneAdapter] | None = None,
        cd4_adapters: list[HLABackboneAdapter] | None = None,
        self_index: SelfToleranceIndex | None = None,
        host_context: HostContext | None = None,
        backbones_cfg_path: str | Path | None = None,
        use_fallback_only: bool = False,
        cd8_residual_model_path: str | Path | None = None,
        cd4_residual_model_path: str | Path | None = None,
        engine_version: str = "auto",
    ) -> None:
        self.host_context = host_context or HostContext()
        self.cd8_residual_model_path = Path(cd8_residual_model_path) if cd8_residual_model_path else None
        self.cd4_residual_model_path = Path(cd4_residual_model_path) if cd4_residual_model_path else None
        self.backbone_versions: dict[str, str] = {}

        if cd8_adapters is None:
            cd8_adapters, v8 = build_configured_adapters(
                track=TrackType.CD8,
                backbones_cfg_path=backbones_cfg_path,
                use_fallback_only=use_fallback_only,
            )
            for k, v in v8.items():
                self.backbone_versions[f"cd8_{k}"] = v
        if cd4_adapters is None:
            cd4_adapters, v4 = build_configured_adapters(
                track=TrackType.CD4,
                backbones_cfg_path=backbones_cfg_path,
                use_fallback_only=use_fallback_only,
            )
            for k, v in v4.items():
                self.backbone_versions[f"cd4_{k}"] = v

        # Inspect Stage-2 bundles ONCE (eliminating double joblib.load!) for engine_version & CD4 weights
        cd4_ba_rescue_w = 0.0
        cd4_ablation_w: dict[str, float] | None = None
        self._cd8_bundle_cache: dict[str, Any] | None = None
        self._cd4_bundle_cache: dict[str, Any] | None = None
        eng_req = str(engine_version or "auto").lower()
        cd8_eng = "v3" if eng_req == "auto" else (eng_req if eng_req in {"v6", "v7", "v7.1", "v7.2"} else "v3")
        cd4_eng = "v4" if eng_req == "auto" else (eng_req if eng_req in {"v6", "v7", "v7.1", "v7.2"} else "v4")
        if self.cd8_residual_model_path is not None:
            if self.cd8_residual_model_path.suffix.lower() == ".pt":
                if eng_req == "auto":
                    cd8_eng = "v7"
            else:
                b8 = joblib.load(self.cd8_residual_model_path)
                if isinstance(b8, dict):
                    self._cd8_bundle_cache = b8
                    if eng_req == "auto" and str(b8.get("engine_version", "")).lower() in {"v6", "v7", "v7.1", "v7.2"}:
                        cd8_eng = str(b8["engine_version"]).lower()
        if self.cd4_residual_model_path is not None:
            if self.cd4_residual_model_path.suffix.lower() == ".pt":
                if eng_req == "auto":
                    cd4_eng = "v7"
            else:
                b4 = joblib.load(self.cd4_residual_model_path)
                if isinstance(b4, dict):
                    self._cd4_bundle_cache = b4
                    if eng_req == "auto" and str(b4.get("engine_version", "")).lower() in {"v6", "v7", "v7.1", "v7.2"}:
                        cd4_eng = str(b4["engine_version"]).lower()
                    cd4_ba_rescue_w = float(b4.get("cd4_ba_rescue_weight", 0.0))
                    if "surviving_stage1_weights" in b4:
                        cd4_ablation_w = dict(b4["surviving_stage1_weights"])

        self.cd8_pipeline = CD8TrackPipeline(adapters=cd8_adapters, self_index=self_index, engine_version=cd8_eng)
        self.cd4_pipeline = CD4TrackPipeline(
            adapters=cd4_adapters,
            self_index=self_index,
            host_context=self.host_context,
            ablation_weights=cd4_ablation_w,
            cd4_ba_rescue_weight=cd4_ba_rescue_w,
            engine_version=cd4_eng,
        )
        self.coupler = DualTrackCoupler()

    def score_dual(
        self,
        cd8_candidates: list[PeptideCandidate],
        cd4_candidates: list[PeptideCandidate],
        regime: RegimeType,
        host_context: HostContext | None = None,
        linkage_mode: str = "same_antigen",
        strict_antigen_linkage: bool = True,
    ) -> dict[str, Any]:
        ctx = host_context or self.host_context
        cd8_preds = self.cd8_pipeline.score_candidates(cd8_candidates) if cd8_candidates else []
        cd4_preds = self.cd4_pipeline.score_candidates(cd4_candidates) if cd4_candidates else []

        funnel_counts: dict[str, int] = {
            "cd8_scored_total": len(cd8_preds),
            "cd8_scored_ok": sum(1 for p in cd8_preds if p.status == "OK"),
            "cd4_scored_total": len(cd4_preds),
            "cd4_scored_ok": sum(1 for p in cd4_preds if p.status == "OK"),
        }

        cd8_hyd = (
            self.cd8_pipeline.last_hydrated_candidates_
            if len(self.cd8_pipeline.last_hydrated_candidates_) == len(cd8_preds)
            else cd8_candidates
        )
        if self.cd8_residual_model_path is not None and cd8_preds:
            info8 = apply_stage2_bundle_inplace(
                cd8_preds,
                self.cd8_residual_model_path,
                TrackType.CD8,
                regime,
                ctx,
                candidates=cd8_hyd,
                preloaded_bundle=self._cd8_bundle_cache,
            )
            self.backbone_versions["cd8_stage2_residual_model"] = info8["model_name"]
            funnel_counts["cd8_stage2_reranked"] = int(info8["reranked"])

        if self.cd4_residual_model_path is not None and cd4_preds:
            info4 = apply_stage2_bundle_inplace(
                cd4_preds,
                self.cd4_residual_model_path,
                TrackType.CD4,
                regime,
                ctx,
                candidates=cd4_candidates,
                preloaded_bundle=self._cd4_bundle_cache,
            )
            self.backbone_versions["cd4_stage2_residual_model"] = info4["model_name"]
            funnel_counts["cd4_stage2_reranked"] = int(info4["reranked"])

        coupling_summary = self.coupler.couple_and_score_memory(
            cd8_candidates=cd8_hyd,
            cd8_predictions=cd8_preds,
            cd4_candidates=cd4_candidates,
            cd4_predictions=cd4_preds,
            host_context=ctx,
            linkage_mode=linkage_mode,
            strict_antigen_linkage=strict_antigen_linkage,
        )
        funnel_counts["linked_antigen_groups"] = int(coupling_summary["n_linked_antigen_groups"])
        funnel_counts["cd8_co_licensed"] = int(coupling_summary["n_cd8_co_licensed"])
        funnel_counts["cd8_unhelped"] = int(coupling_summary["n_cd8_unhelped"])

        ok8_alleles = sorted({p.canonical_allele for p in cd8_preds if p.status == "OK"})
        ok4_alleles = sorted({p.canonical_allele for p in cd4_preds if p.status == "OK"})
        dual_spc90 = compute_dual_regional_spc90(ok8_alleles, ok4_alleles)

        return {
            "cd8_predictions": cd8_preds,
            "cd4_predictions": cd4_preds,
            "all_predictions": [*cd8_preds, *cd4_preds],
            "coupling_summary": coupling_summary,
            "regional_spc90_dual": dual_spc90,
            "funnel_counts": funnel_counts,
            "backbone_versions": dict(self.backbone_versions),
        }
