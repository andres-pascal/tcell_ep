"""Objective head-to-head external predictor evaluation, statistical testing & error attribution.

Implements:
- Exact fast Sun & Xu (2014) paired DeLong test for correlated ROC AUCs.
- Cluster-stratified paired bootstrap (resampling sequence clusters, never raw rows)
  with Benjamini-Hochberg FDR control.
- Intra-HLA Macro AUROC / Delta-AUPRC, Intra-Organism Macro AUROC, clinical patient TTIF / FR@K,
  and fair OOF isotonic calibration comparison.
- Strict Win / Tie / Loss decision matrix with practical effect-size margin & coverage auditing.
- Spearman rank complementarity & automated discordance / failure-mode attribution for v3 roadmap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from tcell_approach.evaluation.metrics import (
    auprc_with_baseline,
    brier_score,
    expected_calibration_error,
    macro_auc_partial,
    precision_at_k,
)


# ---------------------------------------------------------------------------
# 1. Exact Fast Paired DeLong Test (Sun & Xu 2014)
# ---------------------------------------------------------------------------


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute exact 1-based midranks for tied values (O(n log n))."""
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong_components(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (aucs, v10, v01) for a 2D array `scores` of shape (n_models, n_samples)."""
    y = (np.asarray(y_true) == 1).astype(int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m = len(pos_idx)
    n = len(neg_idx)
    if m == 0 or n == 0:
        raise ValueError("DeLong test requires both positive and negative examples.")

    n_models = scores.shape[0]
    tx = np.empty((n_models, m), dtype=np.float64)
    ty = np.empty((n_models, n), dtype=np.float64)
    tz = np.empty((n_models, m + n), dtype=np.float64)
    for r in range(n_models):
        pos_s = scores[r, pos_idx]
        neg_s = scores[r, neg_idx]
        tx[r] = _compute_midrank(pos_s)
        ty[r] = _compute_midrank(neg_s)
        tz[r] = _compute_midrank(np.concatenate([pos_s, neg_s]))

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v10 = (tz[:, :m] - tx) / n
    v01 = 1.0 - (tz[:, m:] - ty) / m
    return aucs, v10, v01


def delong_paired_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
) -> dict[str, float]:
    """Two-sided paired DeLong test for H0: AUC(score_a) == AUC(score_b)."""
    y = (np.asarray(y_true) == 1).astype(int)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    mask = np.isfinite(sa) & np.isfinite(sb)
    y, sa, sb = y[mask], sa[mask], sb[mask]
    m = int(np.sum(y == 1))
    n = int(np.sum(y == 0))
    if m < 2 or n < 2:
        return {
            "auc_a": float("nan"),
            "auc_b": float("nan"),
            "diff": 0.0,
            "se": float("nan"),
            "z": 0.0,
            "p_value": 1.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n_shared": int(len(y)),
        }

    aucs, v10, v01 = _fast_delong_components(y, np.vstack([sa, sb]))
    sx = np.cov(v10, ddof=1)
    sy = np.cov(v01, ddof=1)
    cov = sx / m + sy / n
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    var = max(0.0, var)
    se = math.sqrt(var)
    if se <= 1e-12:
        z = 0.0
        p_val = 1.0
    else:
        z = diff / se
        p_val = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "diff": round(diff, 4),
        "se": round(se, 5),
        "z": round(float(z), 4),
        "p_value": float(min(1.0, max(0.0, p_val))),
        "ci_low": round(diff - 1.959964 * se, 4),
        "ci_high": round(diff + 1.959964 * se, 4),
        "n_shared": int(len(y)),
    }


# ---------------------------------------------------------------------------
# 2. Benjamini-Hochberg FDR & Cluster-Stratified Paired Bootstrap
# ---------------------------------------------------------------------------


def benjamini_hochberg_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Exact step-up Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    p_clean = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean)
    ranked = p_clean[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_ranked = ranked * n / ranks
    # Enforce monotonicity from right to left
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q_ranked
    return out


def cluster_paired_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    cluster_ids: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray, np.ndarray | None], float],
    group_ids: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster-aware paired bootstrap (resamples sequence clusters, never individual rows)."""
    y = (np.asarray(y_true) == 1).astype(int)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    gids = np.asarray(group_ids) if group_ids is not None else None

    mask = np.isfinite(sa) & np.isfinite(sb)
    y, sa, sb, cids = y[mask], sa[mask], sb[mask], cids[mask]
    if gids is not None:
        gids = gids[mask]

    if len(y) < 4 or len(set(y.tolist())) < 2:
        return {
            "metric_a": float("nan"),
            "metric_b": float("nan"),
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n_clusters": 0,
            "n_shared": int(len(y)),
        }

    obs_a = float(metric_fn(y, sa, gids))
    obs_b = float(metric_fn(y, sb, gids))
    obs_diff = obs_a - obs_b

    # Pre-index row indices per unique cluster for fast vectorized resampling
    uniq_clusters, inv = np.unique(cids, return_inverse=True)
    n_clust = len(uniq_clusters)
    cluster_rows = [np.where(inv == idx)[0] for idx in range(n_clust)]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    valid_count = 0
    for b in range(n_boot):
        drawn = rng.integers(0, n_clust, size=n_clust)
        idx = np.concatenate([cluster_rows[c] for c in drawn])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        gb = gids[idx] if gids is not None else None
        ma = metric_fn(yb, sa[idx], gb)
        mb = metric_fn(yb, sb[idx], gb)
        if np.isfinite(ma) and np.isfinite(mb):
            diffs[valid_count] = ma - mb
            valid_count += 1

    if valid_count < 20:
        return {
            "metric_a": round(obs_a, 4),
            "metric_b": round(obs_b, 4),
            "diff": round(obs_diff, 4),
            "ci_low": round(obs_diff, 4),
            "ci_high": round(obs_diff, 4),
            "p_value": 1.0,
            "n_clusters": int(n_clust),
            "n_shared": int(len(y)),
        }

    d = diffs[:valid_count]
    ci_low, ci_high = np.percentile(d, [2.5, 97.5])
    # Two-sided bootstrap p-value (exact fraction crossing zero)
    p_le = (np.sum(d <= 0.0) + 1.0) / (valid_count + 1.0)
    p_ge = (np.sum(d >= 0.0) + 1.0) / (valid_count + 1.0)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "metric_a": round(obs_a, 4),
        "metric_b": round(obs_b, 4),
        "diff": round(obs_diff, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "p_value": p_val,
        "n_clusters": int(n_clust),
        "n_shared": int(len(y)),
    }


# ---------------------------------------------------------------------------
# 3. Primary & Clinical Metric Functions (C-speed NumPy, exact sklearn parity)
# ---------------------------------------------------------------------------


def _fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (1e-15 identical to sklearn, ~25x faster)."""
    n_tot = len(y)
    m = int(np.sum(y))
    n = n_tot - m
    if m == 0 or n == 0:
        return float("nan")
    ranks = stats.rankdata(s, method="average")
    return float((np.sum(ranks[y == 1]) - 0.5 * m * (m + 1)) / (m * n))


def _fast_delta_auprc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact tie-aware (Average Precision - prevalence), 1e-15 identical to sklearn, ~35x faster."""
    n_tot = len(y)
    m = int(np.sum(y))
    if m == 0 or m == n_tot:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order]
    distinct = np.where(np.diff(s_desc))[0]
    thresh_idx = np.r_[distinct, n_tot - 1]
    tps = np.cumsum(y_desc)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    prec = tps / (tps + fps)
    rec_diff = np.diff(np.r_[0.0, tps / m])
    ap = float(np.sum(rec_diff * prec))
    return ap - (m / n_tot)


def metric_pooled_auroc(y: np.ndarray, s: np.ndarray, g: np.ndarray | None = None) -> float:
    return _fast_auroc(y, s)


def metric_pooled_delta_auprc(y: np.ndarray, s: np.ndarray, g: np.ndarray | None = None) -> float:
    return _fast_delta_auprc(y, s)


def _intra_group_fast(
    y: np.ndarray,
    s: np.ndarray,
    g_codes: np.ndarray,
    n_groups: int,
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    min_pos: int = 5,
    min_neg: int = 5,
) -> float:
    vals: list[float] = []
    vals_relax: list[float] = []
    for gid in range(n_groups):
        m = g_codes == gid
        if not np.any(m):
            continue
        yg = y[m]
        n_pos = int(np.sum(yg))
        n_neg = len(yg) - n_pos
        if n_pos >= min_pos and n_neg >= min_neg:
            vals.append(stat_fn(yg, s[m]))
        elif not vals and n_pos >= 2 and n_neg >= 2:
            vals_relax.append(stat_fn(yg, s[m]))
    if vals:
        return float(np.mean(vals))
    if vals_relax:
        return float(np.mean(vals_relax))
    return float("nan")


def metric_intra_group_macro_auroc(
    y: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray | None,
    min_pos: int = 5,
    min_neg: int = 5,
) -> float:
    """Macro-averaged AUROC computed strictly within each group (HLA or organism)."""
    if groups is None:
        return _fast_auroc(y, s)
    uniq, codes = np.unique(groups, return_inverse=True)
    return _intra_group_fast(y, s, codes, len(uniq), _fast_auroc, min_pos=min_pos, min_neg=min_neg)


def metric_intra_group_macro_delta_auprc(
    y: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray | None,
    min_pos: int = 5,
    min_neg: int = 5,
) -> float:
    """Macro-averaged (AUPRC - prevalence) strictly within each group."""
    if groups is None:
        return _fast_delta_auprc(y, s)
    uniq, codes = np.unique(groups, return_inverse=True)
    return _intra_group_fast(y, s, codes, len(uniq), _fast_delta_auprc, min_pos=min_pos, min_neg=min_neg)


def metric_patient_ttif(
    y: np.ndarray,
    s: np.ndarray,
    patients: np.ndarray | None,
    k: int = 20,
) -> float:
    """Mean Top-K Immunogenic Fraction (TTIF = Precision@K) across clinical patients."""
    if patients is None:
        return precision_at_k(y, s, k=k)
    vals = []
    for pat in np.unique(patients):
        m = patients == pat
        yp = y[m]
        if np.sum(yp == 1) == 0:
            continue
        vals.append(precision_at_k(yp, s[m], k=k))
    return float(np.mean(vals)) if vals else float("nan")


def metric_patient_fr(
    y: np.ndarray,
    s: np.ndarray,
    patients: np.ndarray | None,
    k: int = 20,
) -> float:
    """Mean Fraction Ranked (FR@K = recall@K of immunogenic neoantigens) across patients."""
    if patients is None:
        n_pos = int(np.sum(y == 1))
        if n_pos == 0:
            return 0.0
        order = np.argsort(-s)[: min(k, len(y))]
        return float(np.sum(y[order] == 1) / n_pos)
    vals = []
    for pat in np.unique(patients):
        m = patients == pat
        yp = y[m]
        n_pos = int(np.sum(yp == 1))
        if n_pos == 0:
            continue
        order = np.argsort(-s[m])[: min(k, len(yp))]
        vals.append(float(np.sum(yp[order] == 1) / n_pos))
    return float(np.mean(vals)) if vals else float("nan")


def common_oof_isotonic_calibration(
    y_true: np.ndarray,
    scores: np.ndarray,
    cluster_ids: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Cluster-disjoint OOF isotonic calibration so rank-only tools can be compared fairly on ECE/Brier."""
    y = (np.asarray(y_true) == 1).astype(float)
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(cluster_ids)
    out = np.full(len(y), np.nan, dtype=np.float64)
    valid = np.isfinite(s)
    if int(np.sum(valid)) < 20:
        return out
    yv, sv, cv = y[valid], s[valid], c[valid]
    n_uniq = len(np.unique(cv))
    k = min(n_splits, n_uniq)
    if k < 2:
        out[valid] = np.clip(sv, 0.0, 1.0)
        return out
    # Use StratifiedGroupKFold so large single-study negative clusters cannot collapse a fold's class balance
    y_int = (yv >= 0.5).astype(int)
    min_cls = int(min(np.sum(y_int == 1), np.sum(y_int == 0)))
    k_eff = min(k, min_cls) if min_cls >= 2 else k
    try:
        if k_eff >= 2:
            splitter = StratifiedGroupKFold(n_splits=k_eff)
            splits = list(splitter.split(sv.reshape(-1, 1), y_int, groups=cv))
        else:
            splits = list(GroupKFold(n_splits=k).split(sv.reshape(-1, 1), yv, groups=cv))
    except Exception:
        splits = list(GroupKFold(n_splits=k).split(sv.reshape(-1, 1), yv, groups=cv))

    preds = np.empty(len(yv), dtype=np.float64)
    for tr, va in splits:
        if len(set(yv[tr].tolist())) < 2:
            preds[va] = float(np.mean(yv[tr]))
        else:
            iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
            iso.fit(sv[tr], yv[tr])
            preds[va] = iso.predict(sv[va])
    out[valid] = preds
    return out


# ---------------------------------------------------------------------------
# 4. Win / Tie / Loss Engine & Full Suite Comparison
# ---------------------------------------------------------------------------


def classify_win_tie_loss(
    diff: float,
    q_fdr: float,
    practical_margin: float = 0.015,
    alpha: float = 0.05,
) -> str:
    """Objective statistical + practical relevance verdict (WIN / TIE / LOSS)."""
    if not np.isfinite(diff) or not np.isfinite(q_fdr):
        return "TIE"
    if q_fdr < alpha and diff >= practical_margin:
        return "WIN"
    if q_fdr < alpha and diff <= -practical_margin:
        return "LOSS"
    return "TIE"


def evaluate_predictor_summary(
    df: pd.DataFrame,
    score_col: str,
    label_col: str = "label",
    allele_col: str = "canonical_allele",
    organism_col: str = "source_organism",
    cluster_col: str = "cluster_id",
    patient_col: str | None = None,
    runtime_s: float | None = None,
    peak_ram_mb: float | None = None,
    contamination_note: str = "",
) -> dict[str, Any]:
    """Compute complete primary, secondary, calibration, and coverage stats for one predictor."""
    n_total = len(df)
    valid_mask = df[score_col].notna() & np.isfinite(df[score_col].to_numpy(dtype=float))
    sub = df[valid_mask].copy()
    n_valid = len(sub)
    coverage = n_valid / max(1, n_total)

    if n_valid < 4 or sub[label_col].nunique() < 2:
        return {
            "predictor": score_col,
            "n_total": int(n_total),
            "n_valid": int(n_valid),
            "coverage": round(coverage, 4),
            "coverage_flag": "PARTIAL_COVERAGE" if coverage < 0.90 else "OK",
            "contamination": contamination_note,
        }

    y = (sub[label_col].to_numpy() == 1).astype(int)
    s = sub[score_col].to_numpy(dtype=float)
    alleles = sub[allele_col].astype(str).to_numpy() if allele_col in sub.columns else None
    orgs = sub[organism_col].astype(str).to_numpy() if organism_col in sub.columns else None
    clusters = (
        sub[cluster_col].astype(str).to_numpy()
        if cluster_col in sub.columns
        else np.arange(n_valid).astype(str)
    )

    ap = auprc_with_baseline(y, s)
    pooled_auroc = float(roc_auc_score(y, s))
    intra_hla_auroc = metric_intra_group_macro_auroc(y, s, alleles)
    intra_hla_dap = metric_intra_group_macro_delta_auprc(y, s, alleles)
    intra_org_auroc = metric_intra_group_macro_auroc(y, s, orgs)
    m_auc01 = macro_auc_partial(sub, group_col=allele_col, label_col=label_col, score_col=score_col)

    # Fair OOF isotonic calibration
    iso_p = common_oof_isotonic_calibration(y, s, clusters, n_splits=5)
    iso_mask = np.isfinite(iso_p)
    ece_iso = expected_calibration_error(y[iso_mask], iso_p[iso_mask]) if np.any(iso_mask) else float("nan")
    brier_iso = brier_score(y[iso_mask], iso_p[iso_mask]) if np.any(iso_mask) else float("nan")

    # Raw ECE/Brier only meaningful if score is already in [0, 1]
    is_prob = bool(np.nanmin(s) >= 0.0 and np.nanmax(s) <= 1.0)
    ece_raw = expected_calibration_error(y, s) if is_prob else float("nan")
    brier_raw = brier_score(y, s) if is_prob else float("nan")

    # Count effective intra-HLA alleles (min_pos>=5 & min_neg>=5) and negative clusters for power auditing
    n_alleles_intra = 0
    if alleles is not None:
        for al in np.unique(alleles):
            ma = alleles == al
            if int(np.sum(y[ma] == 1)) >= 5 and int(np.sum(y[ma] == 0)) >= 5:
                n_alleles_intra += 1
    n_neg_clusters = int(len(np.unique(clusters[y == 0]))) if np.any(y == 0) else 0

    out: dict[str, Any] = {
        "predictor": score_col,
        "n_total": int(n_total),
        "n_valid": int(n_valid),
        "n_pos": int(np.sum(y)),
        "n_alleles_intra": int(n_alleles_intra),
        "n_neg_clusters": int(n_neg_clusters),
        "coverage": round(coverage, 4),
        "coverage_flag": "PARTIAL_COVERAGE" if coverage < 0.90 else "OK",
        "intra_hla_auroc": round(intra_hla_auroc, 4) if np.isfinite(intra_hla_auroc) else None,
        "intra_hla_delta_auprc": round(intra_hla_dap, 4) if np.isfinite(intra_hla_dap) else None,
        "intra_org_auroc": round(intra_org_auroc, 4) if np.isfinite(intra_org_auroc) else None,
        "pooled_auroc": round(pooled_auroc, 4),
        "pooled_auprc": ap["auprc"],
        "prevalence_pi": ap["prevalence_pi"],
        "pooled_delta_auprc": ap["delta_auprc"],
        "p_at_20": precision_at_k(y, s, 20),
        "macro_auc_01": m_auc01,
        "ece_raw": ece_raw if np.isfinite(ece_raw) else None,
        "brier_raw": brier_raw if np.isfinite(brier_raw) else None,
        "ece_iso_oof": ece_iso if np.isfinite(ece_iso) else None,
        "brier_iso_oof": brier_iso if np.isfinite(brier_iso) else None,
        "pairs_per_sec": round(n_valid / runtime_s, 1) if (runtime_s and runtime_s > 0) else None,
        "peak_ram_mb": round(peak_ram_mb, 1) if peak_ram_mb is not None else None,
        "contamination": contamination_note,
    }
    if patient_col and patient_col in sub.columns:
        pats = sub[patient_col].astype(str).to_numpy()
        out["patient_ttif_20"] = round(metric_patient_ttif(y, s, pats, k=20), 4)
        out["patient_fr_20"] = round(metric_patient_fr(y, s, pats, k=20), 4)
        out["patient_fr_50"] = round(metric_patient_fr(y, s, pats, k=50), 4)
    return out


def _multi_metric_cluster_bootstrap(
    y: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
    cids: np.ndarray,
    gids: np.ndarray | None,
    pids: np.ndarray | None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Single-pass cluster-stratified paired bootstrap for Intra-HLA AUROC, ΔAUPRC & optional TTIF."""
    if gids is not None:
        uniq_g, g_codes = np.unique(gids, return_inverse=True)
        n_g = len(uniq_g)
    else:
        g_codes, n_g = None, 0

    def _calc_pair(yy: np.ndarray, aa: np.ndarray, bb: np.ndarray, gg: np.ndarray | None) -> tuple[float, float, float, float]:
        if gg is None:
            return _fast_auroc(yy, aa), _fast_auroc(yy, bb), _fast_delta_auprc(yy, aa), _fast_delta_auprc(yy, bb)
        # Single group scan computes BOTH AUROC and ΔAUPRC per group simultaneously!
        auc_a_l, auc_b_l, dap_a_l, dap_b_l = [], [], [], []
        auc_ar, auc_br, dap_ar, dap_br = [], [], [], []
        for gid in range(n_g):
            m = gg == gid
            if not np.any(m):
                continue
            yg = yy[m]
            n_pos = int(np.sum(yg))
            n_neg = len(yg) - n_pos
            if n_pos >= 5 and n_neg >= 5:
                sa_g, sb_g = aa[m], bb[m]
                auc_a_l.append(_fast_auroc(yg, sa_g))
                auc_b_l.append(_fast_auroc(yg, sb_g))
                dap_a_l.append(_fast_delta_auprc(yg, sa_g))
                dap_b_l.append(_fast_delta_auprc(yg, sb_g))
            elif not auc_a_l and n_pos >= 2 and n_neg >= 2:
                sa_g, sb_g = aa[m], bb[m]
                auc_ar.append(_fast_auroc(yg, sa_g))
                auc_br.append(_fast_auroc(yg, sb_g))
                dap_ar.append(_fast_delta_auprc(yg, sa_g))
                dap_br.append(_fast_delta_auprc(yg, sb_g))
        if auc_a_l:
            return float(np.mean(auc_a_l)), float(np.mean(auc_b_l)), float(np.mean(dap_a_l)), float(np.mean(dap_b_l))
        if auc_ar:
            return float(np.mean(auc_ar)), float(np.mean(auc_br)), float(np.mean(dap_ar)), float(np.mean(dap_br))
        return float("nan"), float("nan"), float("nan"), float("nan")

    obs_aa, obs_ab, obs_da, obs_db = _calc_pair(y, sa, sb, g_codes)
    obs_ta = metric_patient_ttif(y, sa, pids, k=20) if pids is not None else float("nan")
    obs_tb = metric_patient_ttif(y, sb, pids, k=20) if pids is not None else float("nan")

    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    cluster_rows = [np.where(inv == idx)[0] for idx in range(n_c)]
    rng = np.random.default_rng(seed)

    d_auc = np.empty(n_boot, dtype=np.float64)
    d_dap = np.empty(n_boot, dtype=np.float64)
    d_ttif = np.empty(n_boot, dtype=np.float64)
    vc_auc = vc_dap = vc_ttif = 0

    for _ in range(n_boot):
        drawn = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cluster_rows[c] for c in drawn])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        gg = g_codes[idx] if g_codes is not None else None
        aa, ab, da, db = _calc_pair(yb, sa[idx], sb[idx], gg)
        if np.isfinite(aa) and np.isfinite(ab):
            d_auc[vc_auc] = aa - ab
            vc_auc += 1
        if np.isfinite(da) and np.isfinite(db):
            d_dap[vc_dap] = da - db
            vc_dap += 1
        if pids is not None:
            ta = metric_patient_ttif(yb, sa[idx], pids[idx], k=20)
            tb = metric_patient_ttif(yb, sb[idx], pids[idx], k=20)
            if np.isfinite(ta) and np.isfinite(tb):
                d_ttif[vc_ttif] = ta - tb
                vc_ttif += 1

    def _summarize(oa: float, ob: float, arr: np.ndarray, cnt: int) -> dict[str, float]:
        od = oa - ob
        if cnt < 20 or not np.isfinite(od):
            return {"metric_a": round(oa, 4) if np.isfinite(oa) else float("nan"), "metric_b": round(ob, 4) if np.isfinite(ob) else float("nan"), "diff": round(od, 4) if np.isfinite(od) else 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
        d = arr[:cnt]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_le = (np.sum(d <= 0.0) + 1.0) / (cnt + 1.0)
        p_ge = (np.sum(d >= 0.0) + 1.0) / (cnt + 1.0)
        return {
            "metric_a": round(oa, 4),
            "metric_b": round(ob, 4),
            "diff": round(od, 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "p_value": float(min(1.0, 2.0 * min(p_le, p_ge))),
        }

    out = {
        "intra_hla_auroc": _summarize(obs_aa, obs_ab, d_auc, vc_auc),
        "intra_hla_dap": _summarize(obs_da, obs_db, d_dap, vc_dap),
    }
    if pids is not None:
        out["ttif"] = _summarize(obs_ta, obs_tb, d_ttif, vc_ttif)
    return out


def compare_reference_vs_competitors(
    df: pd.DataFrame,
    ref_col: str,
    comp_cols: list[str],
    label_col: str = "label",
    allele_col: str = "canonical_allele",
    cluster_col: str = "cluster_id",
    patient_col: str | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    practical_margin: float = 0.015,
) -> pd.DataFrame:
    """Run paired DeLong + fast single-pass cluster-stratified paired bootstrap + BH-FDR."""
    rows: list[dict[str, Any]] = []
    y_all = (df[label_col].to_numpy() == 1).astype(int)
    c_all = (
        df[cluster_col].astype(str).to_numpy()
        if cluster_col in df.columns
        else np.arange(len(df)).astype(str)
    )
    a_all = df[allele_col].astype(str).to_numpy() if allele_col in df.columns else None
    p_all = df[patient_col].astype(str).to_numpy() if (patient_col and patient_col in df.columns) else None
    s_ref = df[ref_col].to_numpy(dtype=float)

    for comp in comp_cols:
        if comp == ref_col or comp not in df.columns:
            continue
        s_comp = df[comp].to_numpy(dtype=float)
        shared = np.isfinite(s_ref) & np.isfinite(s_comp)
        n_sh = int(np.sum(shared))
        if n_sh < 6 or len(set(y_all[shared].tolist())) < 2:
            continue

        dl = delong_paired_test(y_all[shared], s_ref[shared], s_comp[shared])
        boots = _multi_metric_cluster_bootstrap(
            y_all[shared],
            s_ref[shared],
            s_comp[shared],
            c_all[shared],
            gids=a_all[shared] if a_all is not None else None,
            pids=p_all[shared] if p_all is not None else None,
            n_boot=n_boot,
            seed=seed,
        )
        boot_ihla = boots["intra_hla_auroc"]
        boot_dap = boots["intra_hla_dap"]
        row: dict[str, Any] = {
            "reference": ref_col,
            "competitor": comp,
            "n_shared": n_sh,
            "pooled_auroc_ref": dl["auc_a"],
            "pooled_auroc_comp": dl["auc_b"],
            "pooled_auroc_diff": dl["diff"],
            "pooled_auroc_ci_low": dl["ci_low"],
            "pooled_auroc_ci_high": dl["ci_high"],
            "delong_p": dl["p_value"],
            "intra_hla_auroc_ref": boot_ihla["metric_a"],
            "intra_hla_auroc_comp": boot_ihla["metric_b"],
            "intra_hla_auroc_diff": boot_ihla["diff"],
            "intra_hla_auroc_ci_low": boot_ihla["ci_low"],
            "intra_hla_auroc_ci_high": boot_ihla["ci_high"],
            "intra_hla_auroc_p": boot_ihla["p_value"],
            "intra_hla_dap_ref": boot_dap["metric_a"],
            "intra_hla_dap_comp": boot_dap["metric_b"],
            "intra_hla_dap_diff": boot_dap["diff"],
            "intra_hla_dap_p": boot_dap["p_value"],
        }
        if "ttif" in boots:
            bt = boots["ttif"]
            row["ttif_ref"] = bt["metric_a"]
            row["ttif_comp"] = bt["metric_b"]
            row["ttif_diff"] = bt["diff"]
            row["ttif_p"] = bt["p_value"]
        rows.append(row)

    res = pd.DataFrame(rows)
    if res.empty:
        return res

    res["delong_q_fdr"] = np.round(benjamini_hochberg_fdr(res["delong_p"].to_numpy()), 5)
    res["intra_hla_auroc_q_fdr"] = np.round(benjamini_hochberg_fdr(res["intra_hla_auroc_p"].to_numpy()), 5)
    res["intra_hla_dap_q_fdr"] = np.round(benjamini_hochberg_fdr(res["intra_hla_dap_p"].to_numpy()), 5)

    res["verdict_pooled_auroc"] = [
        classify_win_tie_loss(d, q, practical_margin=practical_margin)
        for d, q in zip(res["pooled_auroc_diff"], res["delong_q_fdr"])
    ]
    res["verdict_intra_hla_auroc"] = [
        classify_win_tie_loss(d, q, practical_margin=practical_margin)
        for d, q in zip(res["intra_hla_auroc_diff"], res["intra_hla_auroc_q_fdr"])
    ]
    res["verdict_intra_hla_dap"] = [
        classify_win_tie_loss(d, q, practical_margin=practical_margin)
        for d, q in zip(res["intra_hla_dap_diff"], res["intra_hla_dap_q_fdr"])
    ]
    if "ttif_p" in res.columns:
        res["ttif_q_fdr"] = np.round(benjamini_hochberg_fdr(res["ttif_p"].to_numpy()), 5)
        res["verdict_ttif"] = [
            classify_win_tie_loss(d, q, practical_margin=0.05)
            for d, q in zip(res["ttif_diff"], res["ttif_q_fdr"])
        ]
    return res


# ---------------------------------------------------------------------------
# 5. Spearman Complementarity & Automated Failure-Mode / Discordance Attribution
# ---------------------------------------------------------------------------


def spearman_correlation_matrix(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Pairwise Spearman rank correlation matrix across predictors."""
    cols = [c for c in score_cols if c in df.columns]
    mat = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    for i, c1 in enumerate(cols):
        v1 = df[c1].to_numpy(dtype=float)
        mat.loc[c1, c1] = 1.0
        for c2 in cols[i + 1 :]:
            v2 = df[c2].to_numpy(dtype=float)
            m = np.isfinite(v1) & np.isfinite(v2)
            if int(np.sum(m)) >= 10:
                rho, _ = stats.spearmanr(v1[m], v2[m])
                mat.loc[c1, c2] = round(float(rho), 4)
                mat.loc[c2, c1] = round(float(rho), 4)
    return mat


def _infer_hla_locus(allele: str) -> str:
    al = str(allele).upper()
    for prefix in ("HLA-A", "HLA-B", "HLA-C", "HLA-DR", "HLA-DQ", "HLA-DP"):
        if al.startswith(prefix):
            return prefix
    return "OTHER"


def analyze_discordance(
    df: pd.DataFrame,
    ref_col: str,
    comp_col: str,
    label_col: str = "label",
    allele_col: str = "canonical_allele",
    min_slice_n: int = 40,
    gap_threshold: float = 0.020,
) -> dict[str, Any]:
    """Automated failure-mode attribution comparing `ref_col` (tcell-approach) vs `comp_col`."""
    s_ref = df[ref_col].to_numpy(dtype=float)
    s_comp = df[comp_col].to_numpy(dtype=float)
    mask = np.isfinite(s_ref) & np.isfinite(s_comp)
    sub = df[mask].copy()
    if len(sub) < 10:
        return {"n_shared": int(len(sub)), "slices": [], "v3_hypotheses": [], "discordant_counts": {}}

    sub["_ref_pct"] = sub[ref_col].rank(pct=True)
    sub["_comp_pct"] = sub[comp_col].rank(pct=True)
    y = (sub[label_col].to_numpy() == 1).astype(int)

    # Four extreme discordance quadrants
    ref_fn_comp_hit = sub[(y == 1) & (sub["_ref_pct"] <= 0.30) & (sub["_comp_pct"] >= 0.70)]
    ref_fp_comp_hit = sub[(y == 0) & (sub["_ref_pct"] >= 0.70) & (sub["_comp_pct"] <= 0.30)]
    ref_tp_comp_miss = sub[(y == 1) & (sub["_ref_pct"] >= 0.70) & (sub["_comp_pct"] <= 0.30)]
    ref_tn_comp_miss = sub[(y == 0) & (sub["_ref_pct"] <= 0.30) & (sub["_comp_pct"] >= 0.70)]

    # Build explanatory slice dimensions
    sub["_locus"] = sub[allele_col].map(_infer_hla_locus) if allele_col in sub.columns else "ALL"
    if "peptide" in sub.columns:
        lens = sub["peptide"].astype(str).str.len()
        sub["_len_bin"] = np.where(
            lens == 9,
            "9mer",
            np.where(lens <= 8, "8mer", np.where(lens <= 11, "10_11mer", "12plus")),
        )
    if "rank_el" in sub.columns:
        rk = pd.to_numeric(sub["rank_el"], errors="coerce")
        sub["_rank_bin"] = pd.cut(
            rk,
            bins=[-1.0, 0.5, 2.0, 5.0, 100.0],
            labels=["strong_<=0.5%", "binder_0.5_2%", "weak_2_5%", "nonbinder_>5%"],
        ).astype(str)
    if "self_tcr_max_sim" in sub.columns:
        sm = pd.to_numeric(sub["self_tcr_max_sim"], errors="coerce")
        sub["_self_bin"] = np.where(sm >= 0.70, "high_self_>=0.70", "low_self_<0.70")

    slice_dims = [c for c in ("_locus", "_len_bin", "regime", "_rank_bin", "_self_bin") if c in sub.columns]
    slice_rows: list[dict[str, Any]] = []
    hypotheses: list[dict[str, Any]] = []

    for dim in slice_dims:
        for val, grp in sub.groupby(dim):
            yg = (grp[label_col].to_numpy() == 1).astype(int)
            if len(grp) < 15 or len(set(yg.tolist())) < 2:
                continue
            auc_r = float(roc_auc_score(yg, grp[ref_col].to_numpy(dtype=float)))
            auc_c = float(roc_auc_score(yg, grp[comp_col].to_numpy(dtype=float)))
            ap_r = float(average_precision_score(yg, grp[ref_col].to_numpy(dtype=float)) - np.mean(yg))
            ap_c = float(average_precision_score(yg, grp[comp_col].to_numpy(dtype=float)) - np.mean(yg))
            diff_auc = auc_r - auc_c
            diff_ap = ap_r - ap_c
            entry = {
                "dimension": dim.lstrip("_"),
                "slice": str(val),
                "n": int(len(grp)),
                "n_pos": int(np.sum(yg)),
                "auroc_ref": round(auc_r, 4),
                "auroc_comp": round(auc_c, 4),
                "auroc_gap": round(diff_auc, 4),
                "delta_auprc_ref": round(ap_r, 4),
                "delta_auprc_comp": round(ap_c, 4),
                "delta_auprc_gap": round(diff_ap, 4),
            }
            slice_rows.append(entry)
            if len(grp) >= min_slice_n and (diff_auc <= -gap_threshold or diff_ap <= -gap_threshold):
                hypotheses.append(
                    {
                        "priority_gap": round(min(diff_auc, diff_ap), 4),
                        "competitor": comp_col,
                        "dimension": entry["dimension"],
                        "slice": entry["slice"],
                        "n": entry["n"],
                        "auroc_gap": entry["auroc_gap"],
                        "delta_auprc_gap": entry["delta_auprc_gap"],
                    }
                )

    hypotheses.sort(key=lambda x: x["priority_gap"])
    return {
        "n_shared": int(len(sub)),
        "ref_col": ref_col,
        "comp_col": comp_col,
        "discordant_counts": {
            "ref_fn_comp_hit": int(len(ref_fn_comp_hit)),
            "ref_fp_comp_hit": int(len(ref_fp_comp_hit)),
            "ref_tp_comp_miss": int(len(ref_tp_comp_miss)),
            "ref_tn_comp_miss": int(len(ref_tn_comp_miss)),
        },
        "top_ref_fn_examples": (
            ref_fn_comp_hit[["peptide", allele_col, ref_col, comp_col]].head(8).to_dict(orient="records")
            if "peptide" in sub.columns and allele_col in sub.columns
            else []
        ),
        "top_ref_fp_examples": (
            ref_fp_comp_hit[["peptide", allele_col, ref_col, comp_col]].head(8).to_dict(orient="records")
            if "peptide" in sub.columns and allele_col in sub.columns
            else []
        ),
        "slices": slice_rows,
        "v3_hypotheses": hypotheses,
    }
