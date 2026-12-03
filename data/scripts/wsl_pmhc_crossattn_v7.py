"""PyTorch GPU v7.0 PMHCTCRCrossAttentionNet: Training & Inference Engine (WSL2 RTX 2000 Ada).

Pure `torch` + `numpy` + Python stdlib (zero pandas/sklearn dependency so it runs cleanly inside
the WSL2 CUDA `deepseek` environment).

Architecture (~135K trainable parameters):
  1. Frozen ESM-2 35M residue embeddings (`L <= 13`, `d=480`) + learned structural role embeddings
     (anchor vs TCR-facing bulge vs PFR vs mutated site) + positional embeddings -> `d=64`.
  2. Frozen ESM-2 35M residue embeddings of the exact 34-aa IMGT/DTU MHC-I or MHC-II binding groove
     pseudosequence (`34 x 480`) + groove positional embeddings -> `d=64`.
  3. 4-Head Peptide-to-MHC Cross-Attention + Residual FFN modeling exact pocket fit & TCR presentation.
  4. Role-Stratified Attention Pooling (separate TCR-facing pool & MHC-anchor pool) fused with
     standardized biophysical + MT-vs-WT `Delta_h_ESM2` scalars -> bounded neural residual `delta_neural`.
  5. Strictly Positive-Constrained Biophysical `BA`-Primary Anchor (`w_anc = softplus(raw_w) + min_w`)
     ensuring physical monotonicity + training-only additive assay-nuisance offset (ZEROED at inference!).

Loss Function:
  L = w_pair * Intra-(Study, Allele) Pairwise Logistic Margin Loss
    + w_al   * Within-Allele Pairwise Fallback Loss
    + w_bb   * Donor-Weighted Beta-Binomial Cross-Entropy
    + w_reg  * ||delta_neural||_2^2

CLI modes:
  - `train`: runs 5-fold leak-free group-disjoint CV on RTX 2000 Ada, saves `.pt` ensemble + OOF metrics `.json`
  - `infer`: loads frozen `.pt` ensemble on GPU/CPU, runs fast batched inference, saves `.npz` predictions
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROLE_PAD = 0
ROLE_ANCHOR_PRIMARY = 1
ROLE_ANCHOR_AUX = 2
ROLE_TCR_FACING = 3
ROLE_MUTATED_TCR = 4
ROLE_MUTATED_ANCHOR = 5


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fast_auroc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC in pure NumPy (zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(np.sum(y > 0.5))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted > 0.5]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def compute_wintra_auroc_np(y_true: np.ndarray, scores: np.ndarray, strata: np.ndarray) -> tuple[float, int]:
    """Weighted intra-stratum AUROC across all two-class `(study, allele)` strata."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    st = np.asarray(strata, dtype=np.int64)
    num = 0.0
    den = 0.0
    n_strata = 0
    for sid in np.unique(st):
        mask = st == sid
        ys = y[mask]
        n_pos = int(np.sum(ys > 0.5))
        n_neg = int(len(ys) - n_pos)
        if n_pos >= 1 and n_neg >= 1:
            auc = fast_auroc_np(ys, s[mask])
            if np.isfinite(auc):
                w = float(len(ys))
                num += w * auc
                den += w
                n_strata += 1
    if den <= 0.0:
        return fast_auroc_np(y, s), 0
    return num / den, n_strata


def fit_platt_calibrator_torch(
    logits: np.ndarray,
    y_target: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    """Fit monotonic positive-slope Platt calibrator `p = sigmoid(a * z + b)` (`a > 0`) on OOF logits."""
    z = torch.tensor(logits, dtype=torch.float32, device=device)
    y = torch.tensor(np.clip(y_target, 0.001, 0.999), dtype=torch.float32, device=device)
    w = torch.tensor(np.maximum(1e-4, weights), dtype=torch.float32, device=device)
    w = w / torch.mean(w)

    log_a = nn.Parameter(torch.zeros(1, device=device))
    b = nn.Parameter(torch.zeros(1, device=device))
    opt = torch.optim.LBFGS([log_a, b], lr=0.5, max_iter=60)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        a = F.softplus(log_a) + 0.05
        pred = a * z + b
        loss = torch.mean(w * F.binary_cross_entropy_with_logits(pred, y, reduction="none"))
        loss = loss + 1e-3 * (a - 1.0) ** 2 + 1e-4 * (b ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    a_val = float((F.softplus(log_a) + 0.05).detach().cpu().item())
    b_val = float(b.detach().cpu().item())
    return a_val, b_val


class MaskedAttentionPool(nn.Module):
    """Single-query masked softmax attention pooling with safe fallback when subset mask is empty."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.query = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(
        self,
        h: torch.Tensor,            # (B, L, D)
        subset_mask: torch.Tensor,  # (B, L) float {0, 1}
        fallback_mask: torch.Tensor,  # (B, L) float {0, 1}
    ) -> torch.Tensor:
        has_sub = (subset_mask.sum(dim=1, keepdim=True) > 0.5).float()
        eff_mask = has_sub * subset_mask + (1.0 - has_sub) * fallback_mask
        # Guarantee at least one position unmasked so softmax never yields NaN
        any_valid = (eff_mask.sum(dim=1, keepdim=True) > 0.5).float()
        safe_mask = eff_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] + (1.0 - any_valid[:, 0])

        scores = torch.tanh(self.proj(h)) @ self.query  # (B, L)
        scores = scores.masked_fill(safe_mask < 0.5, -1e4)
        weights = torch.softmax(scores, dim=-1)  # (B, L)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1)


class PMHCTCRCrossAttentionNet(nn.Module):
    """Compact (~135K params) Physics-Informed Peptide-MHC Structural Cross-Attention Network."""

    def __init__(
        self,
        d_esm: int = 480,
        d_model: int = 64,
        n_heads: int = 4,
        d_anc: int = 4,
        d_phys: int = 20,
        d_nuis: int = 0,
        dropout: float = 0.30,
        residual_cap: float = 1.75,
        min_anchor_w: float = 0.05,
        arch_mode: str = "crossattn_full",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_anc = d_anc
        self.d_phys = d_phys
        self.d_nuis = d_nuis
        self.residual_cap = float(residual_cap)
        self.min_anchor_w = float(min_anchor_w)
        self.arch_mode = str(arch_mode)

        # Strictly positive-constrained biophysical anchor: start small (`softplus(-1.2)+0.02 ~= 0.28`)
        # so total anchor std ~= 0.9 and anchor weights adapt smoothly to each track's physics!
        self.raw_w_anc = nn.Parameter(torch.full((d_anc,), -1.20))
        self.b_anc = nn.Parameter(torch.zeros(1))
        # Learnable neural residual gate (starts near 0.25 so epoch 1 never destabilizes the anchor!)
        self.raw_res_gate = nn.Parameter(torch.tensor(-1.0))

        # Training-only additive nuisance head (ZEROED at eval/inference!)
        if d_nuis > 0:
            self.w_nuis = nn.Parameter(torch.zeros(d_nuis))
        else:
            self.register_parameter("w_nuis", None)

        # Biophysical scalar encoder
        self.phys_proj = nn.Sequential(
            nn.Linear(max(1, d_phys), 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if self.arch_mode in {"crossattn_full", "crossattn_no_mhc"}:
            self.esm_in_drop = nn.Dropout(min(0.45, dropout + 0.10))
            self.pep_proj = nn.Sequential(
                nn.Linear(d_esm, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.role_emb = nn.Embedding(6, d_model, padding_idx=0)
            self.pep_pos_emb = nn.Embedding(13, d_model)

            if self.arch_mode == "crossattn_full":
                self.mhc_proj = nn.Sequential(
                    nn.Linear(d_esm, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.mhc_pos_emb = nn.Embedding(34, d_model)
                self.cross_attn = nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=n_heads,
                    dropout=min(0.30, dropout),
                    batch_first=True,
                )
            else:
                self.self_attn = nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=n_heads,
                    dropout=min(0.30, dropout),
                    batch_first=True,
                )

            self.norm1 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )
            self.norm2 = nn.LayerNorm(d_model)
            self.drop_attn = nn.Dropout(dropout)

            self.tcr_pool = MaskedAttentionPool(d_model)
            self.anc_pool = MaskedAttentionPool(d_model)
            head_in = d_model * 2 + 32 + 2
        else:
            # Tabular scalar MLP baseline ablation (no ESM-2, no MHC groove)
            head_in = 32

        self.res_mlp = nn.Sequential(
            nn.Linear(head_in, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )
        # Initialize last layer tiny so training starts cleanly from the biophysical anchor!
        nn.init.normal_(self.res_mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.res_mlp[-1].bias)

    def forward(
        self,
        pep_esm: torch.Tensor,          # (B, 13, 480)
        pep_roles: torch.Tensor,        # (B, 13) long
        pep_mask: torch.Tensor,         # (B, 13) float
        mhc_esm: torch.Tensor,          # (B, 34, 480)
        x_anchor: torch.Tensor,         # (B, d_anc)
        x_phys: torch.Tensor,           # (B, d_phys)
        x_nuis: torch.Tensor | None = None,
        use_nuisance: bool = False,
        return_attn: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = pep_esm.size(0)
        device = pep_esm.device

        # Strictly positive biophysical anchor
        w_anc = F.softplus(self.raw_w_anc) + self.min_anchor_w
        eta_anchor = torch.sum(x_anchor * w_anc.unsqueeze(0), dim=-1) + self.b_anc  # (B,)

        h_phys = self.phys_proj(x_phys)  # (B, 32)
        attn_weights_out: torch.Tensor | None = None

        if self.arch_mode in {"crossattn_full", "crossattn_no_mhc"}:
            pos_p = torch.arange(13, device=device).unsqueeze(0).expand(B, 13)
            h_p = self.pep_proj(self.esm_in_drop(pep_esm)) + self.role_emb(pep_roles) + self.pep_pos_emb(pos_p)

            if self.arch_mode == "crossattn_full":
                pos_m = torch.arange(34, device=device).unsqueeze(0).expand(B, 34)
                h_m = self.mhc_proj(self.esm_in_drop(mhc_esm)) + self.mhc_pos_emb(pos_m)
                attn_out, attn_w = self.cross_attn(
                    query=h_p,
                    key=h_m,
                    value=h_m,
                    need_weights=True,
                    average_attn_weights=True,
                )
                attn_weights_out = attn_w  # (B, 13, 34)
                # Structural attention concentration stats (mean max-focus on anchors vs TCR face)
                aw_max = attn_w.max(dim=-1).values  # (B, 13)
                tcr_m = ((pep_roles == ROLE_TCR_FACING) | (pep_roles == ROLE_MUTATED_TCR)).float() * pep_mask
                anc_m = (
                    (pep_roles == ROLE_ANCHOR_PRIMARY)
                    | (pep_roles == ROLE_ANCHOR_AUX)
                    | (pep_roles == ROLE_MUTATED_ANCHOR)
                ).float() * pep_mask
                tcr_focus = (aw_max * tcr_m).sum(dim=1) / torch.clamp(tcr_m.sum(dim=1), min=1.0)
                anc_focus = (aw_max * anc_m).sum(dim=1) / torch.clamp(anc_m.sum(dim=1), min=1.0)
                attn_stats = torch.stack([tcr_focus, anc_focus], dim=-1)  # (B, 2)
            else:
                kpm = pep_mask < 0.5
                # Guarantee first token unmasked for MHA safety
                kpm = kpm.clone()
                kpm[:, 0] = False
                attn_out, _ = self.self_attn(
                    query=h_p,
                    key=h_p,
                    value=h_p,
                    key_padding_mask=kpm,
                    need_weights=False,
                )
                tcr_m = ((pep_roles == ROLE_TCR_FACING) | (pep_roles == ROLE_MUTATED_TCR)).float() * pep_mask
                anc_m = (
                    (pep_roles == ROLE_ANCHOR_PRIMARY)
                    | (pep_roles == ROLE_ANCHOR_AUX)
                    | (pep_roles == ROLE_MUTATED_ANCHOR)
                ).float() * pep_mask
                attn_stats = torch.zeros((B, 2), device=device, dtype=h_p.dtype)

            h_p1 = self.norm1(h_p + self.drop_attn(attn_out))
            h_p2 = self.norm2(h_p1 + self.ffn(h_p1))
            h_p2 = h_p2 * pep_mask.unsqueeze(-1)

            pool_tcr = self.tcr_pool(h_p2, tcr_m, pep_mask)
            pool_anc = self.anc_pool(h_p2, anc_m, pep_mask)
            h_cat = torch.cat([pool_tcr, pool_anc, h_phys, attn_stats], dim=-1)
        else:
            h_cat = h_phys

        raw_delta = self.res_mlp(h_cat).squeeze(-1)  # (B,)
        res_gate = torch.sigmoid(self.raw_res_gate)  # (0, 1)
        delta_neural = res_gate * self.residual_cap * torch.tanh(raw_delta / max(0.5, self.residual_cap))
        eta_clean = eta_anchor + delta_neural

        if use_nuisance and self.w_nuis is not None and x_nuis is not None and x_nuis.shape[1] == self.d_nuis:
            eta_out = eta_clean + torch.matmul(x_nuis, self.w_nuis)
        else:
            eta_out = eta_clean

        out: dict[str, torch.Tensor] = {
            "eta": eta_out,
            "eta_clean": eta_clean,
            "eta_anchor": eta_anchor,
            "delta_neural": delta_neural,
        }
        if return_attn and attn_weights_out is not None:
            out["attn_weights"] = attn_weights_out
        return out


def compute_pairwise_ranking_loss(
    eta: torch.Tensor,
    y_bin: torch.Tensor,
    weights: torch.Tensor,
    group_ids: torch.Tensor,
    margin: float = 0.15,
) -> torch.Tensor:
    """Exact intra-group logistic pairwise ranking loss averaged equally across valid 2-class groups."""
    uniq = torch.unique(group_ids)
    losses: list[torch.Tensor] = []
    for gid in uniq:
        mask = group_ids == gid
        ys = y_bin[mask]
        pos_m = ys > 0.5
        neg_m = ~pos_m
        if not (torch.any(pos_m) and torch.any(neg_m)):
            continue
        es = eta[mask]
        ws = weights[mask]
        e_pos = es[pos_m].unsqueeze(1)   # (P, 1)
        e_neg = es[neg_m].unsqueeze(0)   # (1, N)
        w_pair = torch.sqrt(torch.clamp(ws[pos_m].unsqueeze(1) * ws[neg_m].unsqueeze(0), min=1e-4))
        diff = e_pos - e_neg - margin
        l_mat = F.softplus(-diff)
        l_g = torch.sum(w_pair * l_mat) / torch.clamp(torch.sum(w_pair), min=1e-4)
        losses.append(l_g)
    if not losses:
        return torch.zeros((), device=eta.device, dtype=eta.dtype)
    return torch.stack(losses).mean()


def build_stratum_batches(
    indices: np.ndarray,
    stratum_ids: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Pack complete `(study, allele)` strata together into balanced minibatches so 100% of 2-class strata fire."""
    by_s: dict[int, list[int]] = {}
    for idx in indices:
        sid = int(stratum_ids[idx])
        by_s.setdefault(sid, []).append(int(idx))

    groups = list(by_s.values())
    rng.shuffle(groups)
    batches: list[np.ndarray] = []
    cur: list[int] = []
    for g in groups:
        if len(g) > batch_size:
            # Split very large single strata while preserving class balance
            g_arr = np.asarray(g, dtype=np.int64)
            rng.shuffle(g_arr)
            for start in range(0, len(g_arr), batch_size):
                chunk = g_arr[start : start + batch_size]
                if len(chunk) >= 8:
                    batches.append(chunk)
                else:
                    cur.extend(chunk.tolist())
            continue
        if cur and len(cur) + len(g) > batch_size:
            batches.append(np.asarray(cur, dtype=np.int64))
            cur = []
        cur.extend(g)
    if cur:
        batches.append(np.asarray(cur, dtype=np.int64))
    rng.shuffle(batches)
    return batches


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(x, axis=0).astype(np.float32)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    xc = np.where(np.isfinite(x), x, med[None, :]).astype(np.float32)
    mean = xc.mean(axis=0).astype(np.float32)
    std = xc.std(axis=0).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return mean, std


def _standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray, clip_val: float = 5.0) -> np.ndarray:
    xc = np.where(np.isfinite(x), x, mean[None, :]).astype(np.float32)
    z = (xc - mean[None, :]) / std[None, :]
    return np.clip(z, -clip_val, clip_val).astype(np.float32)


def run_train(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    set_deterministic_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    ))

    with np.load(args.input, allow_pickle=False) as zf:
        pep_esm_np = zf["pep_esm"].astype(np.float32)       # (N, 13, 480)
        pep_roles_np = zf["pep_roles"].astype(np.int64)     # (N, 13)
        pep_mask_np = zf["pep_mask"].astype(np.float32)     # (N, 13)
        mhc_bank_np = zf["mhc_bank"].astype(np.float32)     # (U, 34, 480)
        mhc_idx_np = zf["mhc_idx"].astype(np.int64)         # (N,)
        x_anchor_np = zf["x_anchor"].astype(np.float32)     # (N, d_anc)
        x_phys_np = zf["x_phys"].astype(np.float32)         # (N, d_phys)
        y_bin_np = zf["y_bin"].astype(np.float32)           # (N,)
        y_target_np = zf["y_target"].astype(np.float32)     # (N,)
        sw_np = zf["sample_weight"].astype(np.float32)      # (N,)
        stratum_np = zf["stratum_id"].astype(np.int64)      # (N,)
        allele_np = zf["allele_id"].astype(np.int64)        # (N,)
        fold_np = zf["fold_id"].astype(np.int64)            # (N,)
        x_nuis_np = zf["x_nuisance"].astype(np.float32) if "x_nuisance" in zf.files else np.zeros((len(y_bin_np), 0), dtype=np.float32)

    N = len(y_bin_np)
    d_anc = x_anchor_np.shape[1]
    d_phys = x_phys_np.shape[1]
    d_nuis = x_nuis_np.shape[1]
    folds = sorted(int(f) for f in np.unique(fold_np) if f >= 0)

    # Pre-stage read-only tensors on GPU (tiny ~20-40 MB total for N=5000 -> blazing fast training!)
    pep_esm_t = torch.from_numpy(pep_esm_np).to(device)
    pep_roles_t = torch.from_numpy(pep_roles_np).to(device)
    pep_mask_t = torch.from_numpy(pep_mask_np).to(device)
    mhc_bank_t = torch.from_numpy(mhc_bank_np).to(device)
    mhc_idx_t = torch.from_numpy(mhc_idx_np).to(device)
    y_bin_t = torch.from_numpy(y_bin_np).to(device)
    y_target_t = torch.from_numpy(y_target_np).to(device)
    sw_t = torch.from_numpy(sw_np).to(device)
    stratum_t = torch.from_numpy(stratum_np).to(device)
    allele_t = torch.from_numpy(allele_np).to(device)
    x_nuis_t = torch.from_numpy(x_nuis_np).to(device) if d_nuis > 0 else None

    oof_raw = np.zeros(N, dtype=np.float64)
    oof_centered = np.zeros(N, dtype=np.float64)
    oof_anchor_only = np.zeros(N, dtype=np.float64)
    fold_checkpoints: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []

    for f_id in folds:
        set_deterministic_seed(args.seed + 101 * f_id)
        tr_idx = np.where(fold_np != f_id)[0]
        va_idx = np.where(fold_np == f_id)[0]

        # Strictly leak-free standardization fit ONLY on training fold!
        anc_mean, anc_std = _standardize_fit(x_anchor_np[tr_idx])
        phys_mean, phys_std = _standardize_fit(x_phys_np[tr_idx])

        x_anc_all = torch.from_numpy(_standardize_apply(x_anchor_np, anc_mean, anc_std, clip_val=4.5)).to(device)
        x_phys_all = torch.from_numpy(_standardize_apply(x_phys_np, phys_mean, phys_std, clip_val=4.5)).to(device)

        model = PMHCTCRCrossAttentionNet(
            d_esm=pep_esm_np.shape[2],
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_anc=d_anc,
            d_phys=d_phys,
            d_nuis=d_nuis,
            dropout=args.dropout,
            residual_cap=args.residual_cap,
            min_anchor_w=args.min_anchor_w,
            arch_mode=args.arch_mode,
        ).to(device)

        # Separate higher learning rate for low-dim biophysical anchor & nuisance so anchor calibrates rapidly!
        anchor_params = []
        neural_params = []
        for pname, pval in model.named_parameters():
            if not pval.requires_grad:
                continue
            if pname in {"raw_w_anc", "b_anc", "w_nuis"}:
                anchor_params.append(pval)
            else:
                neural_params.append(pval)
        optimizer = torch.optim.AdamW(
            [
                {"params": anchor_params, "lr": args.lr * 10.0, "weight_decay": 1e-3},
                {"params": neural_params, "lr": args.lr, "weight_decay": args.weight_decay},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        best_val_wintra = 0.5
        best_val_pooled = 0.5
        patience_left = args.patience
        rng = np.random.default_rng(args.seed + 37 * f_id)

        va_idx_t = torch.from_numpy(va_idx).to(device)
        tr_idx_t = torch.from_numpy(tr_idx).to(device)

        for epoch in range(1, args.epochs + 1):
            model.train()
            batches = build_stratum_batches(tr_idx, stratum_np, args.batch_size, rng)
            for b_np in batches:
                b_t = torch.from_numpy(b_np).to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(
                    pep_esm=pep_esm_t[b_t],
                    pep_roles=pep_roles_t[b_t],
                    pep_mask=pep_mask_t[b_t],
                    mhc_esm=mhc_bank_t[mhc_idx_t[b_t]],
                    x_anchor=x_anc_all[b_t],
                    x_phys=x_phys_all[b_t],
                    x_nuis=x_nuis_t[b_t] if x_nuis_t is not None else None,
                    use_nuisance=(d_nuis > 0),
                )
                eta_tr = out["eta"]
                delta_n = out["delta_neural"]
                yb = y_bin_t[b_t]
                yt = y_target_t[b_t]
                wb = sw_t[b_t]

                l_pair = compute_pairwise_ranking_loss(eta_tr, yb, wb, stratum_t[b_t], margin=args.pair_margin)
                l_al = compute_pairwise_ranking_loss(eta_tr, yb, wb, allele_t[b_t], margin=args.pair_margin)
                bce_raw = F.binary_cross_entropy_with_logits(eta_tr, yt, reduction="none")
                l_bb = torch.sum(wb * bce_raw) / torch.clamp(torch.sum(wb), min=1e-4)
                l_reg = torch.mean(delta_n ** 2)

                loss = (
                    args.w_pair * l_pair
                    + args.w_allele_pair * l_al
                    + args.w_bb * l_bb
                    + args.w_reg * l_reg
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            # Evaluate strictly WITHOUT nuisance offset on validation fold!
            model.eval()
            with torch.no_grad():
                va_out = model(
                    pep_esm=pep_esm_t[va_idx_t],
                    pep_roles=pep_roles_t[va_idx_t],
                    pep_mask=pep_mask_t[va_idx_t],
                    mhc_esm=mhc_bank_t[mhc_idx_t[va_idx_t]],
                    x_anchor=x_anc_all[va_idx_t],
                    x_phys=x_phys_all[va_idx_t],
                    use_nuisance=False,
                )
                va_eta = va_out["eta_clean"].cpu().numpy()

            va_wintra, _ = compute_wintra_auroc_np(y_bin_np[va_idx], va_eta, stratum_np[va_idx])
            va_pooled = fast_auroc_np(y_bin_np[va_idx], va_eta)
            if not np.isfinite(va_wintra):
                va_wintra = va_pooled if np.isfinite(va_pooled) else 0.5
            if not np.isfinite(va_pooled):
                va_pooled = va_wintra
            sel_metric = 0.70 * va_wintra + 0.30 * va_pooled

            if sel_metric > best_score + 1e-4:
                best_score = sel_metric
                best_epoch = epoch
                best_val_wintra = va_wintra
                best_val_pooled = va_pooled
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_left = args.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            tr_eta_clean = model(
                pep_esm=pep_esm_t[tr_idx_t],
                pep_roles=pep_roles_t[tr_idx_t],
                pep_mask=pep_mask_t[tr_idx_t],
                mhc_esm=mhc_bank_t[mhc_idx_t[tr_idx_t]],
                x_anchor=x_anc_all[tr_idx_t],
                x_phys=x_phys_all[tr_idx_t],
                use_nuisance=False,
            )["eta_clean"].cpu().numpy()
            va_out_best = model(
                pep_esm=pep_esm_t[va_idx_t],
                pep_roles=pep_roles_t[va_idx_t],
                pep_mask=pep_mask_t[va_idx_t],
                mhc_esm=mhc_bank_t[mhc_idx_t[va_idx_t]],
                x_anchor=x_anc_all[va_idx_t],
                x_phys=x_phys_all[va_idx_t],
                use_nuisance=False,
            )
            va_eta_best = va_out_best["eta_clean"].cpu().numpy()
            va_anc_best = va_out_best["eta_anchor"].cpu().numpy()

        # Leak-free fold centering using ONLY training-fold mean & std!
        tr_mean = float(np.mean(tr_eta_clean))
        tr_std = max(0.25, float(np.std(tr_eta_clean)))
        oof_raw[va_idx] = va_eta_best
        oof_centered[va_idx] = (va_eta_best - tr_mean) / tr_std
        oof_anchor_only[va_idx] = va_anc_best

        w_anc_learned = (F.softplus(model.raw_w_anc) + model.min_anchor_w).detach().cpu().numpy().tolist()
        fold_checkpoints.append(
            {
                "fold_id": f_id,
                "state_dict": best_state,
                "anc_mean": anc_mean.tolist(),
                "anc_std": anc_std.tolist(),
                "phys_mean": phys_mean.tolist(),
                "phys_std": phys_std.tolist(),
                "tr_logit_mean": tr_mean,
                "tr_logit_std": tr_std,
                "best_epoch": best_epoch,
                "val_wintra": round(float(best_val_wintra), 5),
                "val_pooled": round(float(best_val_pooled), 5),
                "w_anc_learned": [round(float(v), 4) for v in w_anc_learned],
            }
        )
        fold_metrics.append(
            {
                "fold_id": f_id,
                "n_val": int(len(va_idx)),
                "best_epoch": best_epoch,
                "val_wintra": round(float(best_val_wintra), 5),
                "val_pooled": round(float(best_val_pooled), 5),
                "w_anc_learned": [round(float(v), 4) for v in w_anc_learned],
            }
        )

    # Leak-free OOF evaluation & Platt calibration on centered OOF logits
    oof_wintra, n_strata = compute_wintra_auroc_np(y_bin_np, oof_centered, stratum_np)
    oof_pooled = fast_auroc_np(y_bin_np, oof_centered)
    oof_anc_wintra, _ = compute_wintra_auroc_np(y_bin_np, oof_anchor_only, stratum_np)
    oof_anc_pooled = fast_auroc_np(y_bin_np, oof_anchor_only)

    platt_a, platt_b = fit_platt_calibrator_torch(oof_centered, y_target_np, sw_np, device)
    oof_prob = 1.0 / (1.0 + np.exp(-np.clip(platt_a * oof_centered + platt_b, -25.0, 25.0)))
    pi_dev = float(np.mean(y_bin_np > 0.5))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bundle = {
        "bundle_format": "v7_pmhc_crossattn_ensemble",
        "arch_mode": args.arch_mode,
        "d_esm": int(pep_esm_np.shape[2]),
        "d_model": int(args.d_model),
        "n_heads": int(args.n_heads),
        "d_anc": int(d_anc),
        "d_phys": int(d_phys),
        "d_nuis": int(d_nuis),
        "dropout": float(args.dropout),
        "residual_cap": float(args.residual_cap),
        "min_anchor_w": float(args.min_anchor_w),
        "n_params_per_fold": int(n_params),
        "platt_a": float(platt_a),
        "platt_b": float(platt_b),
        "pi_dev": float(pi_dev),
        "folds": fold_checkpoints,
    }
    out_pt = Path(args.output)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_pt)

    summary = {
        "bundle_path": str(out_pt),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_samples": int(N),
        "n_folds": len(folds),
        "n_params_per_fold": int(n_params),
        "arch_mode": args.arch_mode,
        "oof_wintra_auroc": round(float(oof_wintra), 5),
        "oof_pooled_auroc": round(float(oof_pooled), 5),
        "oof_n_strata": int(n_strata),
        "oof_anchor_only_wintra": round(float(oof_anc_wintra), 5),
        "oof_anchor_only_pooled": round(float(oof_anc_pooled), 5),
        "platt_a": round(float(platt_a), 5),
        "platt_b": round(float(platt_b), 5),
        "pi_dev": round(float(pi_dev), 5),
        "fold_metrics": fold_metrics,
    }
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.oof_npz:
        Path(args.oof_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.oof_npz,
            oof_raw=oof_raw.astype(np.float32),
            oof_centered=oof_centered.astype(np.float32),
            oof_prob=oof_prob.astype(np.float32),
            oof_anchor_only=oof_anchor_only.astype(np.float32),
        )
    print(json.dumps(summary))


def run_infer(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    ))
    bundle = torch.load(args.model, map_location="cpu", weights_only=False)

    with np.load(args.input, allow_pickle=False) as zf:
        pep_esm_np = zf["pep_esm"].astype(np.float32)
        pep_roles_np = zf["pep_roles"].astype(np.int64)
        pep_mask_np = zf["pep_mask"].astype(np.float32)
        mhc_bank_np = zf["mhc_bank"].astype(np.float32)
        mhc_idx_np = zf["mhc_idx"].astype(np.int64)
        x_anchor_np = zf["x_anchor"].astype(np.float32)
        x_phys_np = zf["x_phys"].astype(np.float32)

    N = pep_esm_np.shape[0]
    folds = bundle["folds"]
    K = len(folds)
    fold_z = np.zeros((K, N), dtype=np.float64)
    fold_anchor = np.zeros((K, N), dtype=np.float64)
    fold_delta = np.zeros((K, N), dtype=np.float64)
    attn_sum = np.zeros((N, 13, 34), dtype=np.float32) if (args.return_attn and bundle["arch_mode"] == "crossattn_full") else None

    pep_esm_t = torch.from_numpy(pep_esm_np).to(device)
    pep_roles_t = torch.from_numpy(pep_roles_np).to(device)
    pep_mask_t = torch.from_numpy(pep_mask_np).to(device)
    mhc_bank_t = torch.from_numpy(mhc_bank_np).to(device)
    mhc_idx_t = torch.from_numpy(mhc_idx_np).to(device)

    bs = int(args.batch_size)
    with torch.no_grad():
        for k_i, fc in enumerate(folds):
            model = PMHCTCRCrossAttentionNet(
                d_esm=bundle["d_esm"],
                d_model=bundle["d_model"],
                n_heads=bundle["n_heads"],
                d_anc=bundle["d_anc"],
                d_phys=bundle["d_phys"],
                d_nuis=bundle["d_nuis"],
                dropout=bundle["dropout"],
                residual_cap=bundle["residual_cap"],
                min_anchor_w=bundle["min_anchor_w"],
                arch_mode=bundle["arch_mode"],
            ).to(device)
            model.load_state_dict({k: v.to(device) for k, v in fc["state_dict"].items()})
            model.eval()

            anc_mean = np.asarray(fc["anc_mean"], dtype=np.float32)
            anc_std = np.asarray(fc["anc_std"], dtype=np.float32)
            phys_mean = np.asarray(fc["phys_mean"], dtype=np.float32)
            phys_std = np.asarray(fc["phys_std"], dtype=np.float32)
            x_anc_t = torch.from_numpy(_standardize_apply(x_anchor_np, anc_mean, anc_std, clip_val=4.5)).to(device)
            x_phys_t = torch.from_numpy(_standardize_apply(x_phys_np, phys_mean, phys_std, clip_val=4.5)).to(device)

            eta_list: list[np.ndarray] = []
            anc_list: list[np.ndarray] = []
            del_list: list[np.ndarray] = []
            for st in range(0, N, bs):
                en = min(N, st + bs)
                out = model(
                    pep_esm=pep_esm_t[st:en],
                    pep_roles=pep_roles_t[st:en],
                    pep_mask=pep_mask_t[st:en],
                    mhc_esm=mhc_bank_t[mhc_idx_t[st:en]],
                    x_anchor=x_anc_t[st:en],
                    x_phys=x_phys_t[st:en],
                    use_nuisance=False,
                    return_attn=(attn_sum is not None),
                )
                eta_list.append(out["eta_clean"].cpu().numpy())
                anc_list.append(out["eta_anchor"].cpu().numpy())
                del_list.append(out["delta_neural"].cpu().numpy())
                if attn_sum is not None and "attn_weights" in out:
                    attn_sum[st:en] += out["attn_weights"].cpu().numpy() / float(K)

            eta_k = np.concatenate(eta_list, axis=0)
            tr_m = float(fc["tr_logit_mean"])
            tr_s = max(0.25, float(fc["tr_logit_std"]))
            fold_z[k_i] = (eta_k - tr_m) / tr_s
            fold_anchor[k_i] = np.concatenate(anc_list, axis=0)
            fold_delta[k_i] = np.concatenate(del_list, axis=0)

    z_mean = np.mean(fold_z, axis=0)
    z_std = np.std(fold_z, axis=0)
    platt_a = float(bundle["platt_a"])
    platt_b = float(bundle["platt_b"])
    fold_probs = 1.0 / (1.0 + np.exp(-np.clip(platt_a * fold_z + platt_b, -25.0, 25.0)))
    prob_mean = 1.0 / (1.0 + np.exp(-np.clip(platt_a * z_mean + platt_b, -25.0, 25.0)))
    prob_std = np.std(fold_probs, axis=0)

    out_dict: dict[str, np.ndarray] = {
        "prob_mean": prob_mean.astype(np.float32),
        "prob_std": prob_std.astype(np.float32),
        "raw_rank_z": z_mean.astype(np.float32),
        "raw_rank_z_std": z_std.astype(np.float32),
        "anchor_mean": np.mean(fold_anchor, axis=0).astype(np.float32),
        "delta_neural_mean": np.mean(fold_delta, axis=0).astype(np.float32),
    }
    if attn_sum is not None:
        out_dict["attn_weights"] = attn_sum.astype(np.float16)

    out_npz = Path(args.output)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **out_dict)
    print(json.dumps({"n_scored": int(N), "n_folds": int(K), "device": str(device), "elapsed_s": round(time.perf_counter() - t0, 3)}))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--input", required=True)
    pt.add_argument("--output", required=True)
    pt.add_argument("--summary-json", default="")
    pt.add_argument("--oof-npz", default="")
    pt.add_argument("--device", default="auto")
    pt.add_argument("--arch-mode", default="crossattn_full", choices=["crossattn_full", "crossattn_no_mhc", "anchor_plus_mlp"])
    pt.add_argument("--d-model", type=int, default=32)
    pt.add_argument("--n-heads", type=int, default=4)
    pt.add_argument("--dropout", type=float, default=0.40)
    pt.add_argument("--residual-cap", type=float, default=1.40)
    pt.add_argument("--min-anchor-w", type=float, default=0.02)
    pt.add_argument("--lr", type=float, default=1.5e-3)
    pt.add_argument("--weight-decay", type=float, default=2e-2)
    pt.add_argument("--epochs", type=int, default=45)
    pt.add_argument("--patience", type=int, default=10)
    pt.add_argument("--batch-size", type=int, default=160)
    pt.add_argument("--pair-margin", type=float, default=0.15)
    pt.add_argument("--w-pair", type=float, default=0.55)
    pt.add_argument("--w-allele-pair", type=float, default=0.15)
    pt.add_argument("--w-bb", type=float, default=0.45)
    pt.add_argument("--w-reg", type=float, default=0.025)
    pt.add_argument("--seed", type=int, default=42)

    pi = sub.add_parser("infer")
    pi.add_argument("--model", required=True)
    pi.add_argument("--input", required=True)
    pi.add_argument("--output", required=True)
    pi.add_argument("--device", default="auto")
    pi.add_argument("--batch-size", type=int, default=512)
    pi.add_argument("--return-attn", action="store_true")

    args = p.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_infer(args)


if __name__ == "__main__":
    main()
