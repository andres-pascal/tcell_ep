"""Real-world triage metrics (Precision@K, TTIF, AUPRC, macro-AUC_0.1, ECE, AURC) & stratified slices."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 20) -> float:
    """Fraction of true positives inside the top-K ranked candidates (TTIF when K=20)."""
    y = (np.asarray(y_true) == 1).astype(int)
    s = np.asarray(y_score, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    eff_k = min(k, len(y))
    order = np.argsort(-s)[:eff_k]
    return round(float(np.mean(y[order])), 4)


def auprc_with_baseline(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute AUPRC explicitly paired with base prevalence pi and delta/fold-enrichment."""
    y = (np.asarray(y_true) == 1).astype(int)
    s = np.asarray(y_score, dtype=np.float64)
    pi = float(np.mean(y)) if len(y) else 0.0
    if len(set(y.tolist())) < 2:
        return {"auprc": 0.0, "prevalence_pi": round(pi, 4), "delta_auprc": 0.0, "auprc_fold": 0.0}
    ap = float(average_precision_score(y, s))
    return {
        "auprc": round(ap, 4),
        "prevalence_pi": round(pi, 4),
        "delta_auprc": round(ap - pi, 4),
        "auprc_fold": round(ap / max(1e-6, pi), 3),
    }


def partial_auc_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.10) -> float:
    """Normalized partial ROC-AUC in the critical low-FPR regime (FPR <= 0.10; IMMREP25 standard)."""
    y = (np.asarray(y_true) == 1).astype(int)
    s = np.asarray(y_score, dtype=np.float64)
    if len(set(y.tolist())) < 2:
        return 0.5
    fpr, tpr, _ = roc_curve(y, s)
    # Interpolate TPR at exact max_fpr boundary
    mask = fpr <= max_fpr
    fpr_sub = np.append(fpr[mask], max_fpr)
    tpr_at_bound = float(np.interp(max_fpr, fpr, tpr))
    tpr_sub = np.append(tpr[mask], tpr_at_bound)
    area = float(np.trapezoid(tpr_sub, fpr_sub))
    # Normalize to [0, 1] (random classifier = 0.5 * max_fpr -> normalized 0.5 via McClish scaling)
    # Raw normalized area in [0, 1] is area / max_fpr (random = 0.5 * max_fpr / max_fpr = 0.05 -> scale by 1/max_fpr)
    # Standard IMMREP reporting scales raw area by 1/max_fpr so perfect = 1.0, random = 0.5 * max_fpr -> or McClish:
    # McClish standardized pAUC: 0.5 * (1 + (area - min_area) / (max_area - min_area)) -> random = 0.5, perfect = 1.0
    min_area = 0.5 * (max_fpr ** 2)
    max_area = max_fpr
    standardized = 0.5 * (1.0 + (area - min_area) / max(1e-9, max_area - min_area))
    return round(float(standardized), 4)


def macro_auc_partial(
    df: pd.DataFrame,
    group_col: str = "canonical_allele",
    label_col: str = "label",
    score_col: str = "p_pop_response",
    max_fpr: float = 0.10,
) -> float:
    """Macro-averaged partial AUC_0.1 across alleles/patients/antigens (IMMREP25 standard)."""
    vals = []
    for _, grp in df.groupby(group_col):
        y = (grp[label_col].to_numpy() == 1).astype(int)
        if len(set(y.tolist())) < 2:
            continue
        vals.append(partial_auc_at_fpr(y, grp[score_col].to_numpy(), max_fpr=max_fpr))
    return round(float(np.mean(vals)), 4) if vals else 0.5


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) comparing predicted probabilities to empirical frequencies."""
    y = (np.asarray(y_true) == 1).astype(float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 4)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = (np.asarray(y_true) == 1).astype(float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return round(float(np.mean((y - p) ** 2)), 4) if len(y) else 0.0


def aurc_risk_coverage(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Area Under Risk-Coverage Curve (lower is better; evaluates selective OOD abstention)."""
    y = (np.asarray(y_true) == 1).astype(int)
    p = np.asarray(y_prob, dtype=float)
    u = np.asarray(uncertainty, dtype=float)
    n = len(y)
    if n == 0:
        return 0.0
    order = np.argsort(u)  # Most confident first
    preds = (p[order] >= threshold).astype(int)
    errors = (preds != y[order]).astype(float)
    cum_errors = np.cumsum(errors)
    coverages = np.arange(1, n + 1) / n
    risks = cum_errors / np.arange(1, n + 1)
    return round(float(np.trapezoid(risks, coverages)), 4)


def _eval_slice(sub: pd.DataFrame, score_col: str, label_col: str) -> dict[str, Any]:
    if len(sub) == 0:
        return {"n": 0}
    y = (sub[label_col].to_numpy() == 1).astype(int)
    s = sub[score_col].to_numpy(dtype=float)
    ap = auprc_with_baseline(y, s)
    auroc = round(float(roc_auc_score(y, s)), 4) if len(set(y.tolist())) >= 2 else None
    out: dict[str, Any] = {
        "n": int(len(sub)),
        "n_pos": int(np.sum(y)),
        "auroc": auroc,
        **ap,
        "p_at_10": precision_at_k(y, s, 10),
        "p_at_20_ttif": precision_at_k(y, s, 20),
        "macro_auc_01": macro_auc_partial(sub, label_col=label_col, score_col=score_col),
        "ece": expected_calibration_error(y, s),
        "brier": brier_score(y, s),
    }
    if "epistemic_uncertainty" in sub.columns:
        out["aurc"] = aurc_risk_coverage(y, s, sub["epistemic_uncertainty"].to_numpy(dtype=float))
    return out


def stratified_evaluation_report(
    df: pd.DataFrame,
    score_col: str = "p_pop_response",
    label_col: str = "label",
) -> dict[str, dict[str, Any]]:
    """Mandatory stratified audit: NEVER report only a pooled global average!"""
    report: dict[str, dict[str, Any]] = {"ALL_POOLED": _eval_slice(df, score_col, label_col)}

    if "band" in df.columns:
        report["FAR_BAND"] = _eval_slice(df[df["band"] == "FAR_BAND"], score_col, label_col)
        report["NEAR_BAND"] = _eval_slice(df[df["band"] == "NEAR_BAND"], score_col, label_col)

    if "canonical_allele" in df.columns:
        al = df["canonical_allele"].astype(str)
        report["NON_HLA_A0201"] = _eval_slice(df[al != "HLA-A*02:01"], score_col, label_col)
        report["HLA_C_ISOLATED"] = _eval_slice(df[al.str.startswith("HLA-C*")], score_col, label_col)
        report["HLA_DQ_DP"] = _eval_slice(df[al.str.startswith("HLA-DQ") | al.str.startswith("HLA-DP")], score_col, label_col)

    if "peptide" in df.columns:
        lens = df["peptide"].astype(str).str.len()
        report["NON_9MER"] = _eval_slice(df[lens != 9], score_col, label_col)

    if "regime" in df.columns:
        for reg, grp in df.groupby("regime"):
            report[f"REGIME_{str(reg).upper()}"] = _eval_slice(grp, score_col, label_col)

    return report


def weighted_intra_stratum_auroc(
    df: pd.DataFrame,
    score_col: str,
    group_cols: str | list[str] = "canonical_allele",
    label_col: str = "label",
    min_per_class: int = 2,
) -> dict[str, Any]:
    """Effective-pair-weighted intra-stratum AUROC: w_g = (n_+ * n_-) / (n_+ + n_-).

    Exact minimum-variance linear estimator of common within-stratum discrimination that prevents
    tiny confounded micro-alleles/studies (e.g. n=8) from drowning large well-powered strata (n=370).
    """
    cols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    valid_cols = [c for c in cols if c in df.columns]
    if not valid_cols or score_col not in df.columns:
        return {"weighted_auroc": None, "unweighted_auroc": None, "n_strata": 0, "total_eff_weight": 0.0}

    sub = df.dropna(subset=[score_col, label_col]).copy()
    aucs: list[float] = []
    weights: list[float] = []
    for _, grp in sub.groupby(valid_cols, dropna=False):
        y = (grp[label_col].to_numpy() == 1).astype(int)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if n_pos < min_per_class or n_neg < min_per_class:
            continue
        s = grp[score_col].to_numpy(dtype=float)
        if not np.all(np.isfinite(s)):
            continue
        aucs.append(float(roc_auc_score(y, s)))
        weights.append(float(n_pos * n_neg) / float(n_pos + n_neg))

    if not aucs:
        return {"weighted_auroc": None, "unweighted_auroc": None, "n_strata": 0, "total_eff_weight": 0.0}
    w_arr = np.asarray(weights, dtype=float)
    a_arr = np.asarray(aucs, dtype=float)
    return {
        "weighted_auroc": round(float(np.sum(w_arr * a_arr) / np.sum(w_arr)), 4),
        "unweighted_auroc": round(float(np.mean(a_arr)), 4),
        "n_strata": len(aucs),
        "total_eff_weight": round(float(np.sum(w_arr)), 2),
    }


def continuous_donor_rk_metrics(
    r_responded: np.ndarray,
    k_tested: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float | int | None]:
    """Evaluate continuous multi-donor response fraction r/k (restores Theta(k) Fisher information!)."""
    r = np.asarray(r_responded, dtype=float)
    k = np.asarray(k_tested, dtype=float)
    s = np.asarray(y_score, dtype=float)
    mask = np.isfinite(r) & np.isfinite(k) & np.isfinite(s) & (k > 0)
    r, k, s = r[mask], k[mask], s[mask]
    if len(r) < 5:
        return {"n_valid": int(len(r)), "spearman_rho": None, "spearman_p": None, "binomial_nll_per_donor": None}
    rf = np.clip(r / k, 0.0, 1.0)
    rho, pval = spearmanr(rf, s)
    p_clip = np.clip(s, 1e-4, 1.0 - 1e-4)
    # Only interpret binomial NLL when scores are in [0, 1]
    if float(np.min(s)) >= 0.0 and float(np.max(s)) <= 1.0:
        nll = -float(np.sum(r * np.log(p_clip) + (k - r) * np.log(1.0 - p_clip)) / np.sum(k))
    else:
        nll = None
    return {
        "n_valid": int(len(r)),
        "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
        "spearman_p": round(float(pval), 6) if np.isfinite(pval) else None,
        "binomial_nll_per_donor": round(nll, 4) if nll is not None else None,
    }
