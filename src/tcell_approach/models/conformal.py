"""Class-Conditional (Mondrian) Split Conformal Prediction with optional covariate-shift weights."""

from __future__ import annotations

import numpy as np


def _weighted_quantile(values: np.ndarray, level: float, weights: np.ndarray | None = None) -> float:
    """Finite-sample conservative (weighted) quantile for conformal calibration."""
    n = len(values)
    if n == 0:
        return 0.5
    if weights is None:
        q_lvl = min(1.0, float(np.ceil((n + 1) * level) / max(1, n)))
        return float(np.quantile(values, q_lvl, method="higher"))
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = np.asarray(weights, dtype=np.float64)[order]
    w_sorted = np.maximum(1e-8, w_sorted)
    # Include conservative point-mass at +inf (Tibshirani et al., NeurIPS 2019)
    total_w = float(np.sum(w_sorted)) + float(np.mean(w_sorted))
    cdf = np.cumsum(w_sorted) / total_w
    idx = int(np.searchsorted(cdf, min(1.0, level), side="left"))
    return float(v_sorted[min(idx, n - 1)])


class SplitConformalCalibrator:
    """Class-conditional (Mondrian) distribution-free conformal calibrator with informative intervals.

    Separately calibrates `q_hat_0_` on negative calibration examples (`score = p`) and `q_hat_1_`
    on positive calibration examples (`score = 1 - p`), guaranteeing >= (1 - alpha) coverage
    independently for BOTH true epitopes and true negatives without degenerate [0, 1] intervals.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat_: float | None = None
        self.q_hat_0_: float | None = None
        self.q_hat_1_: float | None = None
        self.bin_half_width_: float = 0.25

    def fit(
        self,
        probs_cal: np.ndarray,
        y_cal: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> SplitConformalCalibrator:
        """Fit Mondrian non-conformity quantiles on a strictly group-disjoint (OOF) calibration fold."""
        p = np.clip(np.asarray(probs_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = (np.asarray(y_cal, dtype=np.float64) >= 0.5).astype(int)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        scores_all = np.where(y == 1, 1.0 - p, p)
        self.q_hat_ = _weighted_quantile(scores_all, 1.0 - self.alpha, w)

        mask_0 = y == 0
        mask_1 = y == 1
        if int(np.sum(mask_0)) >= 10:
            self.q_hat_0_ = _weighted_quantile(p[mask_0], 1.0 - self.alpha, None if w is None else w[mask_0])
        else:
            self.q_hat_0_ = self.q_hat_
        if int(np.sum(mask_1)) >= 10:
            self.q_hat_1_ = _weighted_quantile(1.0 - p[mask_1], 1.0 - self.alpha, None if w is None else w[mask_1])
        else:
            self.q_hat_1_ = self.q_hat_

        # Calibration-bin empirical residual width (for informative continuous probability bounds [p_low, p_high])
        n_bins = min(10, max(3, len(p) // 35))
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        bin_errs = []
        for i in range(n_bins):
            m = (p >= edges[i]) & (p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1])
            if int(np.sum(m)) >= 8:
                bin_errs.append(abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
        self.bin_half_width_ = float(np.clip(max(bin_errs) if bin_errs else 0.15, 0.08, 0.35))
        return self

    def predict_intervals(self, probs: np.ndarray) -> dict[str, np.ndarray]:
        """Return Mondrian conformal prediction sets and heuristic calibration-error uncertainty bounds.

        Notes:
            - ``include_zero``, ``include_one``, and ``abstain_conformal`` are the genuine class-conditional
              (Mondrian) split-conformal prediction sets computed from ``q_hat_0_`` and ``q_hat_1_`` on the
              calibration (unshifted) probability scale.
            - ``p_low`` / ``p_high`` (also exposed as ``heuristic_p_low`` / ``heuristic_p_high``) are
              heuristic continuous uncertainty bands combining empirical calibration-bin error and aleatoric
              spread; they are NOT finite-sample conformal quantiles for the true binary label.
        """
        if self.q_hat_ is None:
            raise RuntimeError("SplitConformalCalibrator must be fitted before predict_intervals().")
        p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
        q0 = float(getattr(self, "q_hat_0_", None) or self.q_hat_)
        q1 = float(getattr(self, "q_hat_1_", None) or self.q_hat_)
        bin_hw = float(getattr(self, "bin_half_width_", 0.20))

        # Class-conditional (Mondrian) prediction set {0, 1}
        include_zero = p <= q0
        include_one = (1.0 - p) <= q1
        abstain = include_one & include_zero  # Ambiguous band where both 0 and 1 remain plausible

        # Heuristic continuous probability uncertainty band (NOT Mondrian conformal quantiles)
        aleatoric_var = p * (1.0 - p)
        half_w = np.minimum(0.45, bin_hw + 0.35 * np.sqrt(aleatoric_var))
        low = np.clip(p - half_w, 0.0, 1.0)
        high = np.clip(p + half_w, 0.0, 1.0)

        return {
            "p_low": low,
            "p_high": high,
            "heuristic_p_low": low,
            "heuristic_p_high": high,
            "include_one": include_one,
            "include_zero": include_zero,
            "abstain_conformal": abstain,
            "aleatoric_variance": aleatoric_var,
        }
