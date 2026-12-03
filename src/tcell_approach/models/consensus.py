"""Opt-in orthogonal consensus fusion combining tcell-approach with external SOTA predictors.

Key design rules (zero test-set overfitting):
- Uses fixed a-priori biophysical weights (no tuning on held-out suites).
- Strictly preserves `hard_veto_multiplier` (HLA-LOH, B2M loss, critical-organ mimicry,
  3D structural mimicry) so external predictors can NEVER override clinical safety vetoes.
- Gracefully handles partial coverage of external models (e.g., TLimmuno2 >21-mers or DeepImmuno
  non-9/10mers) by falling back smoothly to `tcell-approach` for rows where an external score is NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def combine_orthogonal_scores(
    tcell_scores: np.ndarray,
    external_scores: dict[str, np.ndarray],
    hard_veto_multipliers: np.ndarray | None = None,
    tcell_weight: float = 0.65,
) -> np.ndarray:
    """Rank-calibrated a-priori fusion of tcell-approach with orthogonal external predictors.

    Returns values in [0, 1] scaled by `hard_veto_multipliers` when provided.
    """
    tc = np.asarray(tcell_scores, dtype=np.float64)
    n = len(tc)
    if n == 0:
        return np.array([], dtype=np.float64)

    tc_rank = pd.Series(tc).rank(pct=True, na_option="keep").to_numpy(dtype=np.float64)
    ext_ranks: list[np.ndarray] = []
    for vals in external_scores.values():
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) != n:
            continue
        r = pd.Series(arr).rank(pct=True, na_option="keep").to_numpy(dtype=np.float64)
        ext_ranks.append(r)

    if not ext_ranks:
        fused = tc_rank.copy()
    else:
        ext_stack = np.vstack(ext_ranks)
        valid_cnt = np.sum(np.isfinite(ext_stack), axis=0)
        has_ext = valid_cnt > 0
        ext_sum = np.nansum(ext_stack, axis=0)
        ext_mean = np.divide(ext_sum, np.maximum(1, valid_cnt))
        w_tc = max(0.0, min(1.0, float(tcell_weight)))
        fused = np.where(has_ext, w_tc * tc_rank + (1.0 - w_tc) * ext_mean, tc_rank)

    if hard_veto_multipliers is not None:
        veto = np.clip(np.asarray(hard_veto_multipliers, dtype=np.float64), 0.0, 1.0)
        fused = fused * veto
    return fused
