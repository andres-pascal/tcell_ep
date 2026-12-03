"""PU-learning, noisy-negative assay weighting, intra-HLA debiasing, and nnPU prior watchdog.

Hardened against:
- Intra-HLA positive/negative ratio shortcutting (Zhang et al., Cell Genomics 2026)
- nnPU class-prior pi_p misspecification & SCAR violations (Kiryo 2017; Bekker & Davis 2020)
- Single-donor false negatives in heterogeneous immunological assays (ELISpot vs multimer vs AIM)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Approximate single-donor detection sensitivity per experimental assay type
ASSAY_SENSITIVITY: dict[str, float] = {
    "aim_arte": 0.72,
    "elispot": 0.65,
    "proliferation": 0.62,
    "ics": 0.60,
    "multimer": 0.52,  # Higher KD/k_off threshold -> misses low-affinity functional CD8+/CD4+ clones
    "tetramer": 0.52,
    "unknown": 0.50,
}


def beta_binomial_response_fraction(
    n_responded: int,
    n_tested: int,
    prior_alpha: float = 0.5,
    prior_beta: float = 2.0,
) -> tuple[float, float]:
    """Empirical Bayes Beta-Binomial posterior mean & variance of population response fraction."""
    r = max(0, n_responded)
    t = max(r, n_tested)
    a = prior_alpha + r
    b = prior_beta + (t - r)
    mean = a / (a + b)
    var = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
    return round(float(mean), 4), round(float(var), 4)


def compute_noisy_negative_weights(
    y: np.ndarray,
    assay_types: list[str] | None = None,
    n_donors: list[int | None] | None = None,
    unlabeled_weight: float = 0.35,
) -> np.ndarray:
    """Weight negative samples by observability confidence w_i = 1 - (1 - alpha_a)^n_i.

    A negative tested in 1 donor via multimer gets low weight (high false-negative probability);
    a negative tested in 15 donors via ELISpot/AIM gets weight ~1.0.
    Positives receive weight 1.0; unlabeled decoys (y == -1) receive unlabeled_weight.
    """
    n = len(y)
    weights = np.ones(n, dtype=np.float64)
    for i in range(n):
        if y[i] == 1:
            weights[i] = 1.0
        elif y[i] == -1:
            weights[i] = unlabeled_weight
        else:
            assay = (assay_types[i] if assay_types and i < len(assay_types) else "unknown") or "unknown"
            alpha = ASSAY_SENSITIVITY.get(assay.lower(), 0.50)
            donors = n_donors[i] if (n_donors and i < len(n_donors) and n_donors[i] is not None) else 1
            donors = max(1, int(donors))
            weights[i] = 1.0 - ((1.0 - alpha) ** donors)
    return weights


def compute_intra_hla_debias_weights(
    y: np.ndarray,
    alleles: list[str],
    base_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Inverse-frequency stratum reweighting per (HLA, y) to eliminate intra-HLA ratio shortcuts.

    Accepts optional `base_weights` (e.g. noisy-negative assay observability weights `w_obs`) and
    balances total WEIGHTED positive mass == total WEIGHTED negative mass (0.500 / 0.500) within
    every two-class HLA allele, preventing `w_obs` from re-introducing allele skew!
    """
    n = len(y)
    bw = np.ones(n, dtype=np.float64) if base_weights is None else np.asarray(base_weights, dtype=np.float64).copy()
    w = bw.copy()
    y_bin = (y == 1).astype(int)
    by_allele: dict[str, list[int]] = {}
    for idx, al in enumerate(alleles):
        by_allele.setdefault(al, []).append(idx)

    for idxs in by_allele.values():
        pos_idxs = [i for i in idxs if y_bin[i] == 1]
        neg_idxs = [i for i in idxs if y_bin[i] == 0]
        if pos_idxs and neg_idxs:
            mass_pos = float(np.sum(bw[pos_idxs])) + 1e-12
            mass_neg = float(np.sum(bw[neg_idxs])) + 1e-12
            target = 0.5 * (mass_pos + mass_neg)
            scale_pos = min(8.0, max(0.15, target / mass_pos))
            scale_neg = min(8.0, max(0.15, target / mass_neg))
            for i in pos_idxs:
                w[i] = bw[i] * scale_pos
            for i in neg_idxs:
                w[i] = bw[i] * scale_neg
    return w / (np.mean(w) + 1e-12)


def compute_organism_cap_weights(
    y: np.ndarray,
    organisms: list[str] | None,
    max_class_share: float = 0.25,
) -> np.ndarray:
    """Cap any single pathogen/organism's share of total positives or negatives to block GC/AT shortcuts."""
    n = len(y)
    w = np.ones(n, dtype=np.float64)
    if not organisms or len(organisms) != n:
        return w
    y_bin = (y == 1).astype(int)
    for cls in (0, 1):
        cls_idxs = [i for i in range(n) if y_bin[i] == cls]
        if len(cls_idxs) < 20:
            continue
        by_org: dict[str, list[int]] = {}
        for i in cls_idxs:
            org = str(organisms[i] or "unknown").strip().lower()
            by_org.setdefault(org, []).append(i)
        if len(by_org) < 3:
            continue
        cap_count = max(10.0, max_class_share * len(cls_idxs))
        for org_idxs in by_org.values():
            if len(org_idxs) > cap_count:
                scale = cap_count / len(org_idxs)
                for i in org_idxs:
                    w[i] *= scale
    return w / (np.mean(w) + 1e-12)


@dataclass
class NNPUWatchdogResult:
    pi_p: float
    nnpu_risk: float
    clipping_rate: float
    alert_overestimated_pi: bool
    message: str


def evaluate_nnpu_risk_with_watchdog(
    probs_pos: np.ndarray,
    probs_unlabeled: np.ndarray,
    pi_p: float,
    batch_size: int = 32,
    clip_alert_threshold: float = 0.30,
) -> NNPUWatchdogResult:
    """Evaluate non-negative PU risk (Kiryo 2017) with mandatory clipping-rate watchdog.

    If max(0, R_u^- - pi_p * R_p^-) clips in > 30% of mini-batches, triggers alert for
    likely pi_p overestimation / SCAR violation.
    """
    eps = 1e-6
    p_pos = np.clip(np.asarray(probs_pos, dtype=np.float64), eps, 1.0 - eps)
    p_u = np.clip(np.asarray(probs_unlabeled, dtype=np.float64), eps, 1.0 - eps)

    # Logistic loss per sample
    loss_pos_plus = -np.log(p_pos)
    loss_pos_minus = -np.log(1.0 - p_pos)
    loss_u_minus = -np.log(1.0 - p_u)

    n_batches = max(1, min(len(p_pos), len(p_u)) // max(1, batch_size))
    clipped_batches = 0
    batch_risks = []
    for b in range(n_batches):
        s_p = slice(b * batch_size, (b + 1) * batch_size) if n_batches > 1 else slice(None)
        s_u = slice(b * batch_size, (b + 1) * batch_size) if n_batches > 1 else slice(None)
        rp_plus = float(np.mean(loss_pos_plus[s_p]))
        rp_minus = float(np.mean(loss_pos_minus[s_p]))
        ru_minus = float(np.mean(loss_u_minus[s_u]))
        neg_term = ru_minus - pi_p * rp_minus
        if neg_term < 0.0:
            clipped_batches += 1
            neg_term = 0.0
        batch_risks.append(pi_p * rp_plus + neg_term)

    clip_rate = clipped_batches / n_batches
    alert = clip_rate > clip_alert_threshold
    msg = (
        f"ALERT: nnPU clipping triggered in {clip_rate:.1%} of batches (> {clip_alert_threshold:.0%}). "
        "Likely pi_p overestimation or SCAR violation; switch to PU Bagging / recalibrate pi_p."
        if alert
        else f"OK: nnPU clipping rate {clip_rate:.1%} within safe threshold."
    )
    return NNPUWatchdogResult(
        pi_p=round(pi_p, 4),
        nnpu_risk=round(float(np.mean(batch_risks)), 4),
        clipping_rate=round(clip_rate, 4),
        alert_overestimated_pi=alert,
        message=msg,
    )


def nnpu_pi_sensitivity_sweep(
    probs_pos: np.ndarray,
    probs_unlabeled: np.ndarray,
    pi_hat: float,
    multipliers: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    batch_size: int = 32,
) -> list[NNPUWatchdogResult]:
    """Run mandatory sensitivity sweep over {0.5, 1.0, 1.5, 2.0} * pi_hat."""
    return [
        evaluate_nnpu_risk_with_watchdog(
            probs_pos, probs_unlabeled, min(0.95, max(0.005, pi_hat * m)), batch_size=batch_size
        )
        for m in multipliers
    ]
