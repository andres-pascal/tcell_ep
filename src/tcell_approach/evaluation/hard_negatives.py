"""Presentation-matched hard negative sampler (eliminates trivial non-binder decoy inflation)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_presentation_matched_hard_negatives(
    df: pd.DataFrame,
    neg_per_pos: int = 5,
    max_rank_el: float = 2.0,
    seed: int = 42,
    drop_unmatched_positives: bool = True,
    caliper_log10_rank: float | None = None,
    length_tolerance: int = 0,
) -> pd.DataFrame:
    """Match positives strictly against EL-presented non-immunogenic negatives within allele & length.

    Upgrades (v4 anti-fallacy):
    - `drop_unmatched_positives=True`: drops positives whose (allele, length) stratum has 0 matched
      negatives, preventing class-imbalance leaks and residual inter-allele presentation bias.
    - `caliper_log10_rank`: optional propensity caliper `|log10(rank_el_pos) - log10(rank_el_neg)| <= caliper`
      so presentation-only baselines stay near AUROC ~0.50 by construction on HardNeg cohorts.
    - `length_tolerance`: optional `+-k` aa length matching window (useful for heterogeneous CD4+ 12-25mers).
    """
    rng = np.random.default_rng(seed)
    work = df.copy()
    work["_len"] = work["peptide"].astype(str).str.len()
    work["_log_rk"] = np.log10(np.maximum(1e-4, pd.to_numeric(work["rank_el"], errors="coerce").to_numpy(dtype=float)))

    # CRITICAL: BOTH positives AND negatives must satisfy rank_el <= max_rank_el
    # so presentation is genuinely matched (otherwise filtering only negatives inverts rank_el!).
    positives = work[(work["label"] == 1) & (work["rank_el"] <= max_rank_el)]
    neg_pool = work[(work["label"] == 0) & (work["rank_el"] <= max_rank_el)]

    selected_pos: list[int] = []
    selected_neg: list[int] = []
    used_neg: set[int] = set()

    if caliper_log10_rank is not None:
        # Per-positive greedy random caliper matching (deterministic under seed)
        pos_order = rng.permutation(positives.index.to_numpy())
        for pidx in pos_order:
            prow = work.loc[pidx]
            allele = prow["canonical_allele"]
            plen = int(prow["_len"])
            plog = float(prow["_log_rk"])
            cand_neg = neg_pool[
                (neg_pool["canonical_allele"] == allele)
                & ((neg_pool["_len"] - plen).abs() <= length_tolerance)
                & ((neg_pool["_log_rk"] - plog).abs() <= caliper_log10_rank)
                & (~neg_pool.index.isin(used_neg))
            ]
            if len(cand_neg) == 0:
                if not drop_unmatched_positives:
                    selected_pos.append(int(pidx))
                continue
            take = min(neg_per_pos, len(cand_neg))
            # Prefer closest log10(rank_el) with small random tie-breaking jitter
            dists = np.abs(cand_neg["_log_rk"].to_numpy() - plog) + rng.uniform(0.0, 1e-4, size=len(cand_neg))
            order = np.argsort(dists)[:take]
            chosen = cand_neg.index.to_numpy()[order]
            selected_pos.append(int(pidx))
            selected_neg.extend(int(x) for x in chosen.tolist())
            used_neg.update(int(x) for x in chosen.tolist())
    else:
        for (allele, length), pos_grp in positives.groupby(["canonical_allele", "_len"]):
            needed = len(pos_grp) * neg_per_pos
            cand_neg = neg_pool[
                (neg_pool["canonical_allele"] == allele)
                & ((neg_pool["_len"] - int(length)).abs() <= length_tolerance)
                & (~neg_pool.index.isin(used_neg))
            ]
            if len(cand_neg) == 0:
                if not drop_unmatched_positives:
                    selected_pos.extend(int(x) for x in pos_grp.index.tolist())
                continue
            take = min(needed, len(cand_neg))
            chosen = rng.choice(cand_neg.index.to_numpy(), size=take, replace=False)
            selected_pos.extend(int(x) for x in pos_grp.index.tolist())
            selected_neg.extend(int(x) for x in chosen.tolist())
            used_neg.update(int(x) for x in chosen.tolist())

    selected_indices = sorted(set(selected_pos) | set(selected_neg))
    if not selected_indices:
        return work.iloc[0:0].drop(columns=["_len", "_log_rk"]).reset_index(drop=True)
    out = work.loc[selected_indices].drop(columns=["_len", "_log_rk"]).reset_index(drop=True)
    return out


def sample_symmetric_joint_hard_negatives(
    df: pd.DataFrame,
    neg_per_pos: int = 3,
    max_joint_rank: float = 10.0,
    caliper_log10_joint: float = 0.30,
    length_tolerance: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Symmetric joint (EL, BA) propensity caliper matcher — eliminates Berkson's collider inversion!

    Matches positives and negatives within the same `canonical_allele` on the symmetric geometric mean
    `0.5 * log10(rank_el) + 0.5 * log10(rank_ba)` (falls back to rank_el if rank_ba is missing).
    """
    rng = np.random.default_rng(seed)
    work = df.copy()
    work["_len"] = work["peptide"].astype(str).str.len()
    rk_el = np.maximum(1e-4, pd.to_numeric(work["rank_el"], errors="coerce").to_numpy(dtype=float))
    if "rank_ba" in work.columns and work["rank_ba"].notna().any():
        rk_ba = np.maximum(1e-4, pd.to_numeric(work["rank_ba"], errors="coerce").fillna(work["rank_el"]).to_numpy(dtype=float))
        joint_rk = np.sqrt(rk_el * rk_ba)
    else:
        joint_rk = rk_el
    work["_joint_rk"] = joint_rk
    work["_log_j"] = np.log10(joint_rk)

    positives = work[(work["label"] == 1) & (work["_joint_rk"] <= max_joint_rank)]
    neg_pool = work[(work["label"] == 0) & (work["_joint_rk"] <= max_joint_rank)]
    selected_pos: list[int] = []
    selected_neg: list[int] = []
    used_neg: set[int] = set()

    for pidx in rng.permutation(positives.index.to_numpy()):
        prow = work.loc[pidx]
        cand_neg = neg_pool[
            (neg_pool["canonical_allele"] == prow["canonical_allele"])
            & ((neg_pool["_len"] - int(prow["_len"])).abs() <= length_tolerance)
            & ((neg_pool["_log_j"] - float(prow["_log_j"])).abs() <= caliper_log10_joint)
            & (~neg_pool.index.isin(used_neg))
        ]
        if len(cand_neg) == 0:
            continue
        take = min(neg_per_pos, len(cand_neg))
        dists = np.abs(cand_neg["_log_j"].to_numpy() - float(prow["_log_j"])) + rng.uniform(0.0, 1e-4, size=len(cand_neg))
        chosen = cand_neg.index.to_numpy()[np.argsort(dists)[:take]]
        selected_pos.append(int(pidx))
        selected_neg.extend(int(x) for x in chosen.tolist())
        used_neg.update(int(x) for x in chosen.tolist())

    sel = sorted(set(selected_pos) | set(selected_neg))
    drop_c = ["_len", "_joint_rk", "_log_j"]
    if not sel:
        return work.iloc[0:0].drop(columns=drop_c).reset_index(drop=True)
    return work.loc[sel].drop(columns=drop_c).reset_index(drop=True)
