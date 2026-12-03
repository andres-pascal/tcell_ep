"""Stage 1 Calibrated Mechanistic Cascade with Two Decoupled Heads (Presentation + p_pop Beta-Binomial)."""

from __future__ import annotations

import math
from typing import Any

from tcell_approach.schemas import AlleleEvidenceTier


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def presentation_rank_to_prob(
    rank_el: float | None,
    score_el: float | None = None,
    is_cd4: bool = False,
    rank_ba: float | None = None,
    cd4_ba_rescue_weight: float = 0.0,
) -> float:
    """Calibrated mapping from HLA percentile rank (%Rank_EL + asymmetric %Rank_BA rescue) to Head A.

    Preserves continuous resolution across strong binders (0.01% vs 0.5%) without premature clipping.
    For CD8+ (MHC-I), BIT-IDENTICAL to v3_final (enforced by Gate G7): incorporates 0.20 asymmetric
    binding affinity (%Rank_BA) rescue so genuine T-cell epitopes missed by MS-EL detectability bias
    are not crushed to zero. For CD4+ (MHC-II), supports optional asymmetric %Rank_BA rescue
    (`cd4_ba_rescue_weight`, default 0.0 for full backward compatibility; tuned strictly on DEV <= 2023).
    """
    mid = 5.0 if is_cd4 else 2.0
    slope = 1.15 if is_cd4 else 1.45

    p_el: float | None = None
    if rank_el is not None:
        logit_el = -slope * math.log(max(0.005, rank_el) / mid)
        p_el = min(0.9995, max(0.0005, _sigmoid(logit_el)))
    elif score_el is not None:
        p_el = min(0.9995, max(0.0005, score_el))

    if is_cd4:
        w_ba = max(0.0, min(0.60, float(cd4_ba_rescue_weight)))
        if w_ba > 0.0 and rank_ba is not None and rank_ba > 0.0:
            logit_ba = -slope * math.log(max(0.005, rank_ba) / mid)
            p_ba_c4 = min(0.9995, max(0.0005, _sigmoid(logit_ba)))
            if p_el is not None:
                p_comb = ((1.0 - w_ba) * p_el + w_ba * p_ba_c4) if p_ba_c4 > p_el else p_el
                return round(min(0.9995, max(0.0005, p_comb)), 5)
            return round(p_ba_c4, 5)
        return round(p_el, 5) if p_el is not None else 0.10

    p_ba: float | None = None
    if rank_ba is not None and rank_ba > 0.0:
        logit_ba = -slope * math.log(max(0.005, rank_ba) / mid)
        p_ba = min(0.9995, max(0.0005, _sigmoid(logit_ba)))

    if p_el is not None and p_ba is not None:
        # Asymmetric BA rescue for CD8+ when BA indicates binding despite weak MS-EL detectability
        p_comb = (0.80 * p_el + 0.20 * p_ba) if p_ba > p_el else p_el
        return round(min(0.9995, max(0.0005, p_comb)), 5)
    if p_el is not None:
        return round(p_el, 5)
    if p_ba is not None:
        return round(p_ba, 5)
    return 0.10


def presentation_rank_to_prob_v6_cd8(
    rank_el: float | None,
    score_el: float | None = None,
    rank_ba: float | None = None,
) -> tuple[float, float]:
    """v6.0 CD8+ presentation mapping preserving continuous resolution across strong binders (0.002%..0.30%).

    Cures the TESLA top-250 saturation bug in v3 (`std(log p) = 0.0169`, 13.7x smaller than Stage 1) by
    returning BOTH:
      1. `p_pres`: calibrated surface presentation probability in [0.0005, 0.9995]
      2. `pres_log_score`: unclipped continuous `-log10(rank_eff / 2.0)` preserving full 100x rank spread
         between ultra-strong (0.002%) and moderate (0.20%) binders.
    """
    r_el = max(0.001, float(rank_el)) if (rank_el is not None and rank_el > 0.0) else None
    r_ba = max(0.001, float(rank_ba)) if (rank_ba is not None and rank_ba > 0.0) else None

    if r_el is not None and r_ba is not None:
        # Gentle asymmetric BA rescue on rank scale when BA is stronger than MS-EL detectability
        r_eff = min(r_el, (r_el ** 0.78) * (r_ba ** 0.22)) if r_ba < r_el else r_el
    elif r_el is not None:
        r_eff = r_el
    elif r_ba is not None:
        r_eff = r_ba
    elif score_el is not None:
        p_s = min(0.9995, max(0.0005, float(score_el)))
        r_eff = max(0.002, min(50.0, 2.0 * ((1.0 - p_s) / p_s) ** (1.0 / 1.15)))
    else:
        return 0.10, -1.0

    p_pres = min(0.9995, max(0.0005, _sigmoid(-1.15 * math.log(max(0.002, r_eff) / 1.5))))
    # Continuous log10 rank score centered at 2.0% (+3.0 at 0.002%, +1.0 at 0.2%, 0.0 at 2.0%, -1.0 at 20%)
    pres_log_score = max(-1.7, min(3.3, -math.log10(max(0.001, r_eff) / 2.0)))
    return round(p_pres, 5), round(pres_log_score, 4)


def presentation_rank_to_prob_v6_cd4(
    rank_el: float | None,
    score_el: float | None = None,
    rank_ba: float | None = None,
    score_ba: float | None = None,
    is_autoimmune: bool = False,
) -> dict[str, float]:
    """v6.0 CD4+ balanced joint EL+BA presentation gate (cures the 13x outer MS-EL variance chokehold!).

    Combines NetMHCIIpan-4.3 EL (MS detectability) and BA (thermodynamic affinity) geometrically so MS-EL's
    Cysteine oxidation (p=0.0013) and 20-mer length (p=0.0089) dropouts do not crush genuine CD4+ epitopes.
    In `autoimmune` mode, shifts weight toward BA (0.35 EL / 0.65 BA) to capture cryptic thymic escape.
    """
    mid = 5.0
    slope = 0.95

    if rank_el is not None and rank_el > 0.0:
        p_el = min(0.995, max(0.005, _sigmoid(-slope * math.log(max(0.005, float(rank_el)) / mid))))
    elif score_el is not None:
        p_el = min(0.995, max(0.005, float(score_el)))
    else:
        p_el = 0.15

    if rank_ba is not None and rank_ba > 0.0:
        p_ba = min(0.995, max(0.005, _sigmoid(-slope * math.log(max(0.005, float(rank_ba)) / mid))))
    elif score_ba is not None:
        p_ba = min(0.995, max(0.005, float(score_ba)))
    else:
        p_ba = p_el

    w_el = 0.35 if is_autoimmune else 0.70
    w_ba = 1.0 - w_el
    p_joint = min(0.995, max(0.005, (p_el ** w_el) * (p_ba ** w_ba)))
    # Asymmetric BA rescue for Cys/20-mer MS-EL dropouts where thermodynamic BA strongly contradicts EL
    if not is_autoimmune and p_ba > p_el + 0.25:
        p_joint = min(0.995, max(p_joint, 0.55 * p_el + 0.45 * p_ba))
    pres_joint_logit = math.log(p_joint / (1.0 - p_joint))
    return {
        "p_el": round(p_el, 5),
        "p_ba": round(p_ba, 5),
        "p_joint": round(p_joint, 5),
        "pres_joint_logit": round(pres_joint_logit, 4),
    }


def presentation_rank_to_prob_v7_cd8(
    rank_el: float | None,
    score_el: float | None = None,
    rank_ba: float | None = None,
) -> tuple[float, float]:
    """v7.0 CD8+ BA-balanced presentation mapping (50/50 EL+BA + strong-BA MS-dropout rescue).

    Preserves full continuous log10 rank resolution down to 0.001% (`pres_log_score`) while elevating
    thermodynamic binding affinity (%Rank_BA) to equal footing with MS-EL detectability so direct ex vivo
    viral/pathogen epitopes missed by MS ionization are never suppressed.
    """
    r_el = max(0.001, float(rank_el)) if (rank_el is not None and rank_el > 0.0) else None
    r_ba = max(0.001, float(rank_ba)) if (rank_ba is not None and rank_ba > 0.0) else None

    if r_el is not None and r_ba is not None:
        r_geom = math.sqrt(r_el * r_ba)
        # Protect genuine thermodynamic binders when MS-EL severely under-detects (e.g., Cys / non-tryptic)
        if r_ba < 0.5 * r_el:
            r_eff = min(r_geom, (r_el ** 0.35) * (r_ba ** 0.65))
        else:
            r_eff = r_geom
    elif r_el is not None:
        r_eff = r_el
    elif r_ba is not None:
        r_eff = r_ba
    elif score_el is not None:
        p_s = min(0.9995, max(0.0005, float(score_el)))
        r_eff = max(0.002, min(50.0, 2.0 * ((1.0 - p_s) / p_s) ** (1.0 / 1.15)))
    else:
        return 0.10, -1.0

    p_pres = min(0.9995, max(0.0005, _sigmoid(-1.15 * math.log(max(0.002, r_eff) / 1.5))))
    pres_log_score = max(-1.7, min(3.3, -math.log10(max(0.001, r_eff) / 2.0)))
    return round(p_pres, 5), round(pres_log_score, 4)


def presentation_rank_to_prob_v7_cd4(
    rank_el: float | None,
    score_el: float | None = None,
    rank_ba: float | None = None,
    score_ba: float | None = None,
    is_autoimmune: bool = False,
) -> dict[str, float]:
    """v7.0 CD4+ BA-primary presentation gate (0.60 BA / 0.40 EL foreign & cancer; 0.70 BA / 0.30 EL autoimmune).

    Directly addresses the blind Suite 10 finding that endosomal thermodynamic affinity (%Rank_BA)
    systematically outperforms MS-EL detectability on direct ex vivo CD4+ T-cell priming across both
    4-digit restricted alleles and untyped PBMC cohorts, eliminating Cys oxidation and 20-mer MS-EL biases.
    """
    mid = 5.0
    slope = 0.95

    if rank_el is not None and rank_el > 0.0:
        p_el = min(0.995, max(0.005, _sigmoid(-slope * math.log(max(0.005, float(rank_el)) / mid))))
    elif score_el is not None:
        p_el = min(0.995, max(0.005, float(score_el)))
    else:
        p_el = 0.15

    if rank_ba is not None and rank_ba > 0.0:
        p_ba = min(0.995, max(0.005, _sigmoid(-slope * math.log(max(0.005, float(rank_ba)) / mid))))
    elif score_ba is not None:
        p_ba = min(0.995, max(0.005, float(score_ba)))
    else:
        p_ba = p_el

    w_ba = 0.70 if is_autoimmune else 0.60
    w_el = 1.0 - w_ba
    p_joint = min(0.995, max(0.005, (p_el ** w_el) * (p_ba ** w_ba)))
    # Asymmetric BA rescue if BA strongly confirms thermodynamic binding despite MS-EL dropout
    if p_ba > p_el + 0.20:
        p_joint = min(0.995, max(p_joint, 0.30 * p_el + 0.70 * p_ba))
    pres_joint_logit = math.log(p_joint / (1.0 - p_joint))
    return {
        "p_el": round(p_el, 5),
        "p_ba": round(p_ba, 5),
        "p_joint": round(p_joint, 5),
        "pres_joint_logit": round(pres_joint_logit, 4),
    }


def apply_bayes_prior_shift(
    prob_dev: float | Any,
    pi_dev: float,
    pi_target: float | None,
) -> Any:
    """Exact rank-preserving Bayes prior-shift calibration (Saerens et al. 2002 / Elkan 2001).

    Maps calibrated probabilities trained under base rate `pi_dev` to a deployment regime with
    pre-registered biological prior prevalence `pi_target`:
        logit(p_cal) = logit(p_dev) + log(pi_target / (1 - pi_target)) - log(pi_dev / (1 - pi_dev))

    Strictly monotonic increasing within a regime (preserves AUROC, AUPRC, and TTIF@20 identically!).
    """
    if pi_target is None:
        return prob_dev
    pd_c = min(0.995, max(0.005, float(pi_dev)))
    pt_c = min(0.995, max(0.005, float(pi_target)))
    shift = math.log(pt_c / (1.0 - pt_c)) - math.log(pd_c / (1.0 - pd_c))
    if abs(shift) < 1e-9:
        return prob_dev
    if isinstance(prob_dev, (int, float)):
        p = min(1.0 - 1e-6, max(1e-6, float(prob_dev)))
        return _sigmoid(math.log(p / (1.0 - p)) + shift)
    import numpy as np

    arr = np.clip(np.asarray(prob_dev, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z = np.log(arr / (1.0 - arr)) + shift
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def resolve_target_prior_prevalence(
    regime: str,
    calibration_prior_mode: str = "auto",
    explicit_target_prevalence: float | None = None,
    pi_dev: float = 0.5171,
) -> float:
    """Resolve deployment prior prevalence WITHOUT ever inspecting test labels.

    Modes:
    - explicit `target_prevalence` (if provided): exact user-specified clinical prior.
    - `assay_balanced`: no prior shift (`pi_dev`, standard for balanced assay benchmarks).
    - `regime_clinical`: uses pre-registered `configs/regimes/<regime>.yaml -> prior_prevalence.cd4_presented`.
    - `auto` (default): applies pre-registered `cancer.yaml` (`0.08`) for low-prevalence clinical neoantigen
      screening (`regime == 'cancer'`), and keeps `pi_dev` for targeted pathogen assay regimes.
    """
    if explicit_target_prevalence is not None:
        return min(0.995, max(0.005, float(explicit_target_prevalence)))
    mode = str(calibration_prior_mode or "auto").lower()
    if mode == "assay_balanced":
        return float(pi_dev)
    reg_s = str(regime or "viral").lower()
    if mode == "regime_clinical" or (mode == "auto" and reg_s == "cancer"):
        try:
            from tcell_approach.config import load_regime_config

            cfg = load_regime_config(reg_s)
            return float(cfg.get("prior_prevalence", {}).get("cd4_presented", pi_dev))
        except Exception:
            return 0.08 if reg_s == "cancer" else float(pi_dev)
    return float(pi_dev)


def compute_epistemic_uncertainty(
    allele_tier: AlleleEvidenceTier,
    backbone_agreement_std: float | None,
    missing_flag_count: int,
    is_noncanonical_len: bool = False,
    is_hla_c: bool = False,
) -> tuple[float, bool]:
    """Estimate epistemic uncertainty & OOD abstention flag (separately from irreducible aleatoric variance)."""
    tier_base = {
        AlleleEvidenceTier.TIER_A_DIRECT_HIGH: 0.05,
        AlleleEvidenceTier.TIER_B_DIRECT_LOW: 0.14,
        AlleleEvidenceTier.TIER_C_PAN_EXTRAPOLATED_NEAR: 0.18,
        AlleleEvidenceTier.TIER_D_PAN_EXTRAPOLATED_FAR: 0.34,
        AlleleEvidenceTier.UNSUPPORTED_BY_BACKEND: 0.50,
    }[allele_tier]

    disagree = min(0.20, 0.02 * (backbone_agreement_std or 0.0))
    ctx_pen = min(0.18, 0.03 * missing_flag_count)
    edge_pen = (0.08 if is_noncanonical_len else 0.0) + (0.07 if is_hla_c else 0.0)
    epistemic = min(0.60, tier_base + disagree + ctx_pen + edge_pen)

    abstain = (
        allele_tier in {AlleleEvidenceTier.TIER_D_PAN_EXTRAPOLATED_FAR, AlleleEvidenceTier.UNSUPPORTED_BY_BACKEND}
        or epistemic >= 0.38
    )
    return round(epistemic, 4), abstain


def score_mechanistic_cd8(
    axes: dict[str, float],
    regime_cfg: dict[str, Any],
    p_presentation: float,
    allele_tier: AlleleEvidenceTier,
    backbone_agreement_std: float | None,
    missing_flag_count: int,
    is_noncanonical_len: bool,
    is_hla_c: bool,
    hard_veto_multiplier: float = 1.0,
    engine_version: str = "v3",
    pres_log_score: float | None = None,
    has_omics_context: bool = False,
    has_flanks: bool = False,
) -> dict[str, Any]:
    """Compute calibrated dual-head CD8+ output with explicit axis breakdown & aleatoric/epistemic split.

    - `engine_version == "v3"` (default): BIT-IDENTICAL to frozen v3_final (enforced by Gate G7!).
    - `engine_version == "v6"`:
        * Preserves continuous log-rank resolution down to 0.001% (`pres_log_score`) inside strong binders.
        * Uses a regime-invariant mechanistic ranking logit (eliminating the -0.070 Simpson's paradox in
          mixed cancer+viral cohorts while keeping regime prior calibration separate via Bayes prior shift).
        * Downweights inverted bare-sequence `processing` (`0.12` vs `0.55`).
    - `engine_version == "v7"`: adds 50/50 BA+EL balanced presentation (`proc_w=0.10`).
    - `engine_version == "v7.1"`: prunes bare-sequence `processing` to `0.0` unless real native flanks exist!
    """
    if engine_version in {"v6", "v7", "v7.1", "v7.2"}:
        max_penetrance = 0.65
        pls = float(pres_log_score) if pres_log_score is not None else math.log(
            min(0.999, max(0.001, p_presentation)) / (1.0 - min(0.999, max(0.001, p_presentation)))
        ) / 2.3
        # Regime-invariant ranking logit: zero artificial cancer(-2.10) vs viral(-1.15) offset!
        if engine_version in {"v7.1", "v7.2"}:
            proc_w = 0.10 if has_flanks else 0.0
        elif engine_version == "v7":
            proc_w = 0.10
        else:
            proc_w = 0.12
        contributions_v6: dict[str, float] = {
            "intercept": -0.85,
            "presentation_log": 0.72 * pls,
            "stability": 0.85 * (axes["stability"] - 0.50),
            "processing": proc_w * (axes["processing"] - 0.50),
            "bulge_tcr": 0.60 * (axes["bulge_tcr"] - 0.50),
            "tolerance_koncz": 0.70 * (axes["tolerance_koncz"] - 0.50),
            "foreignness": 0.45 * (axes["foreignness"] - 0.35),
            "omics_context": (0.45 * (axes["omics_context"] - 0.55)) if has_omics_context else 0.0,
        }
        logit_rank = sum(contributions_v6.values())
        # Smooth non-binder gate (near 1.0 for binders <= 2%, decays cleanly for non-binders > 10%)
        soft_pres_gate = _sigmoid(2.0 * (pls + 0.75))
        p_pop = (max_penetrance * soft_pres_gate * _sigmoid(logit_rank)) * hard_veto_multiplier
        p_pop = round(min(max_penetrance, max(0.001, p_pop)), 4)

        aleatoric_var = round(p_pop * (1.0 - p_pop), 4)
        epistemic, abstain = compute_epistemic_uncertainty(
            allele_tier, backbone_agreement_std, missing_flag_count, is_noncanonical_len, is_hla_c
        )
        half_width = 1.64 * math.sqrt(epistemic ** 2 + 0.15 * aleatoric_var)
        return {
            "p_presentation": p_presentation,
            "p_pop_response": p_pop,
            "p_pop_low": round(max(0.0, p_pop - half_width), 4),
            "p_pop_high": round(min(1.0, p_pop + half_width), 4),
            "aleatoric_variance": aleatoric_var,
            "epistemic_uncertainty": epistemic,
            "abstain_ood": abstain,
            "base_margin_logit": round(logit_rank, 4),
            "axis_contributions": {k: round(v, 4) for k, v in contributions_v6.items()},
        }

    w = regime_cfg["weights_cd8"]
    max_penetrance = float(regime_cfg["prior_prevalence"].get("max_penetrance_c", 0.55))

    # Exact Bayes factorization: p_presentation multiplies outside, so keep inside-logit
    # presentation contribution gentle (0.50x) to prevent double-counting & preserve post-presentation signal.
    contributions: dict[str, float] = {
        "intercept": float(w["intercept"]),
        "presentation": 0.50 * float(w["presentation"]) * (p_presentation - 0.5),
        "stability": float(w["stability"]) * (axes["stability"] - 0.5),
        "processing": float(w["processing"]) * (axes["processing"] - 0.5),
        "bulge_tcr": float(w["bulge_tcr"]) * (axes["bulge_tcr"] - 0.5),
        "tolerance_koncz": float(w["tolerance_koncz"]) * (axes["tolerance_koncz"] - 0.5),
        "foreignness": float(w["foreignness"]) * (axes["foreignness"] - 0.35),
        "omics_context": float(w["omics_context"]) * (axes["omics_context"] - 0.5),
    }
    logit_cond = sum(contributions.values())

    # Smooth multiplicative biophysical coupling strictly bounded in (0, max_penetrance) without top-rank clipping!
    p_cond_given_pres = _sigmoid(logit_cond)
    p_pop = (max_penetrance * p_presentation * p_cond_given_pres) * hard_veto_multiplier
    p_pop = round(min(max_penetrance, max(0.001, p_pop)), 4)

    aleatoric_var = round(p_pop * (1.0 - p_pop), 4)
    epistemic, abstain = compute_epistemic_uncertainty(
        allele_tier, backbone_agreement_std, missing_flag_count, is_noncanonical_len, is_hla_c
    )
    half_width = 1.64 * math.sqrt(epistemic ** 2 + 0.15 * aleatoric_var)
    p_low = round(max(0.0, p_pop - half_width), 4)
    p_high = round(min(1.0, p_pop + half_width), 4)

    return {
        "p_presentation": p_presentation,
        "p_pop_response": p_pop,
        "p_pop_low": p_low,
        "p_pop_high": p_high,
        "aleatoric_variance": aleatoric_var,
        "epistemic_uncertainty": epistemic,
        "abstain_ood": abstain,
        "base_margin_logit": round(logit_cond, 4),
        "axis_contributions": {k: round(v, 4) for k, v in contributions.items()},
    }


def cd4_presentation_density(p_presentation: float, prom_7allele_score: float | None = None, cd4_mode: str = "allele_restricted") -> float:
    """Calibrated MHC-II presentation odds Phi_pres = p / (1 - p) for the Gamma-Poisson recruitment law.

    Preserves full log-odds resolution across strong binders (0.05% vs 0.5% vs 5% Rank_EL) without
    top-end compression, while keeping Phi_pres strictly outside eta_post (zero anchor chokehold!).
    """
    p = min(0.985, max(0.002, float(p_presentation)))
    phi_al = p / (1.0 - p)
    if cd4_mode == "promiscuous_panel" and prom_7allele_score is not None:
        pp = min(0.985, max(0.002, float(prom_7allele_score)))
        phi_prom = pp / (1.0 - pp)
        return 0.45 * phi_al + 0.55 * phi_prom
    return phi_al


def gamma_poisson_recruitment(
    phi_pres: float,
    eta_post: float,
    max_penetrance: float = 0.65,
    nu_r: float = 1.5,
    hard_veto_multiplier: float = 1.0,
    p_presentation: float | None = None,
) -> float:
    """Two-Step Conditional Gamma-Poisson (Negative-Binomial) clonal precursor recruitment law.

    Step 1 (Surface Presentation Gate): p_pres = P(presented on APC surface)
    Step 2 (Conditional Clonal Recruitment): P(>=1 clone | presented) = 1 - (1 + exp(eta_post) / nu_r)^(-nu_r)

    P(Teff) = c_r * p_pres * [1 - (1 + exp(eta_post) / nu_r)^(-nu_r)] * V_hard

    - On full scans, non-binders (p_pres -> 0) can NEVER be spuriously rescued by post-presentation features.
    - On presentation-matched HardNeg cohorts (p_pres ~= const), ranking is strictly monotonic in eta_post
      with ZERO presentation double-counting and ZERO Stage-2 anchor chokehold!
    """
    p_gate = float(p_presentation) if p_presentation is not None else float(phi_pres) / (1.0 + max(0.0, float(phi_pres)))
    p_gate = min(0.9995, max(0.0005, p_gate))
    eta_c = max(-8.0, min(8.0, float(eta_post)))
    lam = math.exp(eta_c)
    nu = max(0.25, float(nu_r))
    p_cond_recruit = 1.0 - (1.0 + lam / nu) ** (-nu)
    p_val = float(max_penetrance) * p_gate * p_cond_recruit * float(hard_veto_multiplier)
    return round(min(float(max_penetrance), max(0.001, p_val)), 4)


def score_mechanistic_cd4(
    axes: dict[str, float],
    regime_cfg: dict[str, Any],
    p_presentation: float,
    treg_risk: float,
    tb_cooperation: float,
    allele_tier: AlleleEvidenceTier,
    backbone_agreement_std: float | None,
    missing_flag_count: int,
    hard_veto_multiplier: float = 1.0,
    has_antigen_3d: bool = False,
    has_tb_context: bool = False,
    ecology: dict[str, float] | None = None,
    host_modifiers: dict[str, float] | None = None,
    cd4_mode: str = "allele_restricted",
    prom_7allele_score: float | None = None,
    prom_core_concordance: float | None = None,
    cancer_dai_score: float | None = None,
    cancer_omics_score: float | None = None,
    has_cancer_wt: bool = False,
    has_cancer_omics: bool = False,
    ablation_weights: dict[str, float] | None = None,
    engine_version: str = "v4",
    prom_24locus_score: float | None = None,
    is_autoimmune: bool = False,
    ba_rescue_excess: float = 0.0,
    prom_24locus_ba_score: float | None = None,
    prom_24locus_el_score: float | None = None,
) -> dict[str, Any]:
    """Compute calibrated CD4+ v4 Gamma-Poisson recruitment + decoupled Teff/Treg/Tfh/Anergy/Autoimmune heads.

    Key v4 fixes:
    - Strictly factorizes presentation density Phi_pres OUTSIDE eta_post (zero double-counting / chokehold).
    - Removes toxic CD8+ Koncz inverted-U from CD4+ and eliminates Treg double/triple-counting.
    - Integrates 4-layer evolutionary repertoire ecology (1A/1B/2A deletion+tTreg, 3A pTreg, 4/2B non-self memory,
      1C vital-organ TRA autoimmune safety) and HostContext ontogeny + Signal 2/anergy modulation (neutral 0.0
      under default adult_exposome + mature_adjuvanted).
    """
    w = regime_cfg["weights_cd4"]
    max_penetrance = float(regime_cfg["prior_prevalence"].get("max_penetrance_c", 0.55))
    regime_name = str(regime_cfg.get("regime", "viral"))
    nu_r = 1.0 if regime_name in {"cancer", "fungal"} else 1.5

    aw = ablation_weights or {}
    w_dm = float(aw.get("dm_stability", 0.55))
    w_reg = float(aw.get("register_pfr", 0.50))
    w_apl = float(aw.get("apl_processing", 0.45 if has_antigen_3d else 0.25))
    w_del = float(aw.get("eco_self_deletion", 0.40))
    w_ttreg = float(aw.get("eco_ttreg_risk", 0.40))
    w_ptreg = float(aw.get("eco_ptreg_commensal", 0.0))
    w_het = float(aw.get("eco_het_memory", 0.0))
    # H1-H4 pruned to 0.0 in Stage 1 by falsifiable DEV ablation (available in Stage 2 & clinical diagnostics!)
    w_tonic = float(aw.get("eco_tonic", 0.0))
    w_rarity = float(aw.get("human_3mer_rarity", 0.0))
    w_prom_7al = float(aw.get("prom_7allele_score", 0.0))
    w_prom_conc = float(aw.get("prom_core_concordance", 0.0))

    eco = ecology or {}
    eco_del = float(eco.get("eco_self_deletion", 0.0))
    eco_ttreg = float(eco.get("eco_ttreg_risk", treg_risk))
    eco_ptreg = float(eco.get("eco_ptreg_commensal", 0.0))
    eco_het = float(eco.get("eco_het_memory_nonself", 0.0))
    eco_tonic = float(eco.get("eco_tonic_neighbor_density", 0.0))
    eco_auto = float(eco.get("eco_autoimmune_tra_risk", 0.0))
    eco_rarity = float(eco.get("human_3mer_rarity", 0.0))

    mods = host_modifiers or {
        "naive_precursor_scale": 1.0,
        "virome_memory_scale": 1.0,
        "treg_ontogeny_bias": 1.0,
        "signal2_licensing": 1.0,
        "anergy_diversion": 0.0,
        "ptreg_microenv_scale": 1.0,
    }
    # Host ontogeny & Signal 2 log-multiplier (EXACTLY 0.0 under neutral benchmark defaults!)
    host_log_mod = math.log(max(0.15, float(mods["naive_precursor_scale"]) * float(mods["signal2_licensing"])))

    # Pure post-presentation log-hazard eta_post (ZERO p_presentation inside!)
    is_v6_or_v7 = engine_version in {"v6", "v7", "v7.1", "v7.2"}
    if is_v6_or_v7 and is_autoimmune:
        # Autoimmune self-antigen mode: disable foreign-vaccine self-deletion suppression and score
        # cryptic thymic escape (strong thermodynamic BA binding despite moderate/low constitutive thymic EL)
        eco_central_term = 0.55 * float(ba_rescue_excess)
    else:
        eco_central_term = -w_del * eco_del - w_ttreg * max(eco_ttreg, treg_risk)

    # v7.0 / v7.1 / v7.2 Direct Pan24 PBMC mode: when HLA is untyped (promiscuous_panel), zero out dummy-allele
    # DM/register terms so placeholder allele noise cannot degrade Pan24 PBMC ranking!
    is_v7_pbmc_direct = (engine_version in {"v7", "v7.1", "v7.2"}) and (cd4_mode == "promiscuous_panel")

    contributions: dict[str, float] = {
        "intercept": 0.40 * float(w.get("intercept", -1.10)),
        "dm_stability": 0.0 if is_v7_pbmc_direct else (w_dm * (float(axes["dm_stability"]) - 0.50)),
        "register_pfr": 0.0 if is_v7_pbmc_direct else (w_reg * (float(axes["register_pfr"]) - 0.50)),
        "apl_processing": w_apl * (float(axes["apl_3d_processing"]) - 0.50),
        "ecology_central_tol": eco_central_term,
        "ecology_commensal_ptreg": 0.0 if (is_v6_or_v7 and is_autoimmune) else (-w_ptreg * eco_ptreg),
        "ecology_het_memory": w_het * eco_het,
        "ecology_tonic_h1": w_tonic * (eco_tonic - 0.35),
        "human_3mer_rarity": w_rarity * max(-1.5, min(1.5, eco_rarity)),
        "promiscuity_7allele": (
            w_prom_7al * (float(prom_7allele_score) - 0.50)
            if (prom_7allele_score is not None and w_prom_7al != 0.0)
            else 0.0
        ),
        "promiscuity_concordance": (
            w_prom_conc * (float(prom_core_concordance) - 0.50)
            if (prom_core_concordance is not None and w_prom_conc != 0.0)
            else 0.0
        ),
        "cancer_dai": (
            1.05 * (float(cancer_dai_score) - 0.50)
            if (has_cancer_wt and cancer_dai_score is not None)
            else 0.0
        ),
        "cancer_omics": (
            0.70 * (float(cancer_omics_score) - 0.50)
            if (has_cancer_omics and cancer_omics_score is not None)
            else 0.0
        ),
        "tb_linkage": (float(w.get("tb_linkage", 0.50)) * (tb_cooperation - 0.50)) if has_tb_context else 0.0,
        "host_ontogeny_signal2": host_log_mod,
    }
    eta_post = sum(contributions.values())

    if engine_version in {"v7.1", "v7.2"}:
        # v7.1 PRUNED UNIFIED FUSION:
        # - Untyped PBMC (`promiscuous_panel`): Direct balanced 50/50 Pan24_Joint (zero dummy-allele noise & zero 70/30 BA skew!)
        # - 4-digit restricted (`allele_restricted`): BA-primary 60BA/40EL (70BA/30EL autoimmune) + allele-specific physics
        if cd4_mode == "promiscuous_panel":
            if prom_24locus_score is not None:
                p_gate_eff = min(0.995, max(0.005, float(prom_24locus_score)))
            elif prom_24locus_ba_score is not None and prom_24locus_el_score is not None:
                p_gate_eff = min(0.995, max(0.005, 0.50 * float(prom_24locus_ba_score) + 0.50 * float(prom_24locus_el_score)))
            elif prom_7allele_score is not None:
                p_gate_eff = min(0.995, max(0.005, 0.35 * p_presentation + 0.65 * float(prom_7allele_score)))
            else:
                p_gate_eff = min(0.995, max(0.005, float(p_presentation)))
            phi_pres = p_gate_eff / (1.0 - p_gate_eff)
            logit_pres = math.log(phi_pres)
            z_fused = 0.85 * logit_pres + 0.90 * eta_post
        else:
            p_gate_eff = min(0.995, max(0.005, float(p_presentation)))
            phi_pres = p_gate_eff / (1.0 - p_gate_eff)
            logit_pres = math.log(phi_pres)
            z_fused = 0.78 * logit_pres + 1.15 * eta_post
        soft_binder_floor = _sigmoid(2.0 * (logit_pres + 2.4))
        p_teff = round(
            min(
                float(max_penetrance),
                max(0.001, float(max_penetrance) * soft_binder_floor * _sigmoid(z_fused) * float(hard_veto_multiplier)),
            ),
            4,
        )
    elif engine_version == "v7":
        # v7.0 BA-PRIMARY PRESENTATION FUSION + DIRECT PAN24-BA PBMC MODE
        if cd4_mode == "promiscuous_panel":
            if prom_24locus_ba_score is not None and prom_24locus_el_score is not None:
                p_pan_v7 = 0.70 * float(prom_24locus_ba_score) + 0.30 * float(prom_24locus_el_score)
                p_gate_eff = min(0.995, max(0.005, p_pan_v7))
            elif prom_24locus_score is not None:
                p_gate_eff = min(0.995, max(0.005, float(prom_24locus_score)))
            elif prom_7allele_score is not None:
                p_gate_eff = min(0.995, max(0.005, 0.35 * p_presentation + 0.65 * float(prom_7allele_score)))
            else:
                p_gate_eff = min(0.995, max(0.005, float(p_presentation)))
            phi_pres = p_gate_eff / (1.0 - p_gate_eff)
            logit_pres = math.log(phi_pres)
            # Direct Pan24-BA PBMC scoring: strong thermodynamic population presentation + allele-agnostic ecology/APL
            z_fused = 0.90 * logit_pres + 0.85 * eta_post
        else:
            p_gate_eff = min(0.995, max(0.005, float(p_presentation)))
            phi_pres = p_gate_eff / (1.0 - p_gate_eff)
            logit_pres = math.log(phi_pres)
            z_fused = 0.78 * logit_pres + 1.15 * eta_post
        soft_binder_floor = _sigmoid(2.0 * (logit_pres + 2.4))
        p_teff = round(
            min(
                float(max_penetrance),
                max(0.001, float(max_penetrance) * soft_binder_floor * _sigmoid(z_fused) * float(hard_veto_multiplier)),
            ),
            4,
        )
    elif engine_version == "v6":
        # v6.0 BALANCED JOINT EL+BA LOGIT FUSION (cures the 13x outer MS-EL variance chokehold!)
        if cd4_mode == "promiscuous_panel" and prom_24locus_score is not None:
            p_gate_eff = min(0.995, max(0.005, float(prom_24locus_score)))
        elif cd4_mode == "promiscuous_panel" and prom_7allele_score is not None:
            p_gate_eff = min(0.995, max(0.005, 0.35 * p_presentation + 0.65 * float(prom_7allele_score)))
        else:
            p_gate_eff = min(0.995, max(0.005, float(p_presentation)))
        phi_pres = p_gate_eff / (1.0 - p_gate_eff)
        logit_pres = math.log(phi_pres)
        # Balanced 0.72 * logit(p_joint) + 1.25 * eta_post prevents MS-EL from drowning post-presentation physics
        # while a smooth non-binder floor keeps complete non-binders suppressed!
        z_fused = 0.72 * logit_pres + 1.25 * eta_post
        soft_binder_floor = _sigmoid(2.0 * (logit_pres + 2.4))
        p_teff = round(
            min(
                float(max_penetrance),
                max(0.001, float(max_penetrance) * soft_binder_floor * _sigmoid(z_fused) * float(hard_veto_multiplier)),
            ),
            4,
        )
    else:
        phi_pres = cd4_presentation_density(
            p_presentation=p_presentation,
            prom_7allele_score=prom_7allele_score,
            cd4_mode=cd4_mode,
        )
        p_gate_eff = p_presentation
        if cd4_mode == "promiscuous_panel" and prom_7allele_score is not None:
            p_gate_eff = 0.45 * p_presentation + 0.55 * float(prom_7allele_score)
        p_teff = gamma_poisson_recruitment(
            phi_pres=phi_pres,
            eta_post=eta_post,
            max_penetrance=max_penetrance,
            nu_r=nu_r,
            hard_veto_multiplier=hard_veto_multiplier,
            p_presentation=p_gate_eff,
        )

    # Decoupled functional heads (never conflated into a single ambiguous number!)
    # v7.2 C6 fix: in untyped PBMC (`promiscuous_panel`) mode, use population Pan-24 `p_gate_eff` instead of
    # the placeholder dummy allele's `p_presentation` so vital-organ TRA & anergy safety flags cannot be suppressed.
    p_eff_safety = float(p_gate_eff) if cd4_mode == "promiscuous_panel" else float(p_presentation)
    p_treg_combined = round(min(0.98, max(0.0, max(treg_risk, eco_ttreg, 0.90 * eco_ptreg))), 4)
    anergy_div = float(mods.get("anergy_diversion", 0.0))
    p_anergy = round(min(0.95, max(0.0, p_eff_safety * anergy_div * (1.0 - 0.45 * eco_del))), 4)
    # Vital-organ TRA autoimmune safety risk increases when peptide is strongly presented & NOT shielded by Treg!
    p_auto = round(
        min(0.98, max(0.0, eco_auto * (0.45 + 0.55 * p_eff_safety))),
        4,
    )
    p_tfh_b = round(
        min(0.95, max(0.001, p_teff * (0.45 + 0.55 * float(axes["dm_stability"])) * (0.30 + 0.85 * tb_cooperation))),
        4,
    )

    aleatoric_var = round(p_teff * (1.0 - p_teff), 4)
    epistemic, abstain = compute_epistemic_uncertainty(
        allele_tier, backbone_agreement_std, missing_flag_count, False, False
    )
    half_width = 1.64 * math.sqrt(epistemic ** 2 + 0.15 * aleatoric_var)

    return {
        "p_presentation": p_presentation,
        "phi_pres": round(phi_pres, 5),
        "p_pop_response": p_teff,
        "p_pop_low": round(max(0.0, p_teff - half_width), 4),
        "p_pop_high": round(min(1.0, p_teff + half_width), 4),
        "aleatoric_variance": aleatoric_var,
        "epistemic_uncertainty": epistemic,
        "abstain_ood": abstain,
        "p_teff": p_teff,
        "p_treg_risk": p_treg_combined,
        "p_tfh_b_help": p_tfh_b,
        "p_anergy_risk": p_anergy,
        "p_autoimmune_safety_risk": p_auto,
        "eta_post_mechanistic": round(eta_post, 4),
        "base_margin_logit": round(eta_post, 4),
        "axis_contributions": {k: round(v, 4) for k, v in contributions.items()},
    }
