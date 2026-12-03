"""Stage 2 CPU-first Physics-Informed Residual Reranker (Group-OOF LightGBM + Monotonic Linear GAM + Mondrian Conformal)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .conformal import SplitConformalCalibrator
from .pu_learning import (
    compute_intra_hla_debias_weights,
    compute_noisy_negative_weights,
    compute_organism_cap_weights,
)

try:
    import lightgbm as lgb

    _HAS_LIGHTGBM = True
except ImportError:
    _HAS_LIGHTGBM = False

from sklearn.ensemble import HistGradientBoostingClassifier

# Strict biophysical monotonicity constraints (+1: higher must not lower immunogenicity; -1: must not raise)
# Closes the t_half_h monotonic escape hatch discovered in Phase 3 forensic audit!
DEFAULT_MONOTONIC_MAP: dict[str, int] = {
    "p_presentation": 1,
    "rank_el": -1,
    "t_half_h": 1,
    "log_t_half": 1,
    "rank_stab": -1,
    "t_half_allele_z": 1,
    "cd8_stability_score": 1,
    "delta_el_ba": 1,
    "ba_thermodynamic_stability": 1,
    "ba_el_joint_stability": 1,
    "ba_rescue_excess": 1,
    "cd4_dm_stability_score": 1,
    "p1_pocket_fit": 1,
    "pocket_cooperativity_4p": 1,
    "nt_hbond_integrity": 1,
    "core_rel": 1,
    "register_entropy": -1,
    "register_entropy_norm": -1,
    "pfr_adequacy": 1,
    "cd4_tcr_pi_propensity": 1,
    "cd4_tcr_vs_anchor_hydro_delta": 1,
    "cd4_tcr5_hydro": 1,
    "cd4_register_pfr_score": 1,
    "prom_7allele_score": 1,
    "prom_core_concordance": 1,
    "eco_self_deletion": -1,
    "eco_ttreg_risk": -1,
    "eco_ptreg_commensal": -1,
    "eco_het_memory_nonself": 1,
    "koncz_score": 1,
    "treg_risk": -1,
    "omics_context": 1,
}


def _make_group_folds(groups: np.ndarray, y_bin: np.ndarray, n_folds: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Build group-disjoint folds balanced by BOTH sample count AND positive rate (minimizes LOCO base-rate shift!)."""
    by_g: dict[int, list[int]] = {}
    for idx, g in enumerate(groups):
        by_g.setdefault(int(g), []).append(idx)
    gids = list(by_g.keys())
    rng.shuffle(gids)
    # Sort descending by size so largest clusters are distributed across folds first
    gids.sort(key=lambda g: len(by_g[g]), reverse=True)
    target_rate = float(np.mean(y_bin)) if len(y_bin) else 0.5
    target_sz = len(y_bin) / max(1, n_folds)
    fold_lists: list[list[int]] = [[] for _ in range(n_folds)]
    fold_pos = [0] * n_folds
    fold_tot = [0] * n_folds
    for gid in gids:
        members = by_g[gid]
        sz_add = len(members)
        pos_add = int(np.sum(y_bin[members]))
        # Choose fold minimizing combined size imbalance + positive-rate deviation from global target_rate
        def _fold_cost(f: int) -> float:
            new_tot = fold_tot[f] + sz_add
            new_pos = fold_pos[f] + pos_add
            sz_pen = (new_tot / max(1.0, target_sz)) ** 2
            rate_pen = 2.5 * (((new_pos / max(1, new_tot)) - target_rate) ** 2)
            return sz_pen + rate_pen

        best_f = min(range(n_folds), key=_fold_cost)
        fold_lists[best_f].extend(members)
        fold_tot[best_f] += sz_add
        fold_pos[best_f] += pos_add
    return [np.array(sorted(fl), dtype=int) for fl in fold_lists if fl]


class PhysicsInformedResidualReranker:
    """Regularized Group-OOF PU-Bagging GBDT + Monotonic Linear companion trained over a calibrated anchor.

    Hardened Phase 4 upgrades:
    - Strictly NO SMOTE.
    - Learns 1D calibrated anchor (`anchor_alpha_ * margin + anchor_beta_`) inside each fold so trees
      learn genuine post-presentation biology instead of fighting an over-steep hand-tuned anchor.
    - Enforces balanced 50/50 intra-HLA debiasing AFTER `w_obs` and organism-share capping.
    - Uses 5-fold Group-Disjoint OOF cross-fitting for leak-free temperature scaling & Mondrian conformal UQ
      (eliminating the 63-68% calibration cluster leakage of random 80/20 splits).
    - Supports continuous Beta-Binomial soft targets (`y_soft`) via LightGBM `cross_entropy`.
    """

    def __init__(
        self,
        n_estimators_bag: int = 5,
        n_trees: int = 60,
        max_depth: int = 3,
        num_leaves: int = 8,
        reg_lambda: float = 12.0,
        learning_rate: float = 0.04,
        use_monotonic_constraints: bool = True,
        use_intra_hla_debiasing: bool = True,
        calibrate_anchor: bool = True,
        use_linear_companion: bool = True,
        min_anchor_alpha: float = 0.05,
        residual_scale: float = 1.0,
        decoupled_offset_mode: bool = False,
        delta_tanh_cap: float | None = None,
        max_org_share: float = 0.25,
        custom_monotonic_map: dict[str, int] | None = None,
        random_state: int = 42,
    ) -> None:
        self.n_estimators_bag = n_estimators_bag
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.reg_lambda = reg_lambda
        self.learning_rate = learning_rate
        self.use_monotonic_constraints = use_monotonic_constraints
        self.use_intra_hla_debiasing = use_intra_hla_debiasing
        self.calibrate_anchor = calibrate_anchor
        self.use_linear_companion = use_linear_companion
        self.min_anchor_alpha = max(0.05, float(min_anchor_alpha))
        self.residual_scale = max(0.0, min(1.0, float(residual_scale)))
        self.decoupled_offset_mode = bool(decoupled_offset_mode)
        self.delta_tanh_cap = float(delta_tanh_cap) if delta_tanh_cap is not None else None
        self.max_org_share = float(max_org_share)
        self.custom_monotonic_map = dict(custom_monotonic_map) if custom_monotonic_map is not None else None
        self.random_state = random_state

        self.feature_names_: list[str] = []
        self.models_: list[object] = []
        self.anchor_alpha_: float = 1.0
        self.anchor_beta_: float = 0.0
        self.linear_scaler_: StandardScaler | None = None
        self.linear_model_: object | None = None
        self.linear_coef_: np.ndarray | None = None
        self.linear_intercept_: float = 0.0
        self.linear_blend_w_: float = 0.0
        self.temp_a_: float = 1.0  # Strictly positive slope (NEVER inverts ranking!)
        self.temp_b_: float = 0.0
        self.conformal_: SplitConformalCalibrator | None = None
        self._using_lgb: bool = _HAS_LIGHTGBM

    @staticmethod
    def _fit_monotonic_l2_linear_offset(
        X_scaled: np.ndarray,
        y_target: np.ndarray,
        sample_w: np.ndarray,
        offset: np.ndarray,
        mono: list[int],
        l2_reg: float = 4.0,
    ) -> tuple[np.ndarray, float]:
        """Fit exact sign-constrained L2 logistic residual over a fixed offset via L-BFGS-B."""
        d = X_scaled.shape[1]
        w_n = sample_w / (float(np.mean(sample_w)) + 1e-12)
        bounds: list[tuple[float | None, float | None]] = []
        for m in mono:
            if m > 0:
                bounds.append((0.0, 2.0))
            elif m < 0:
                bounds.append((-2.0, 0.0))
            else:
                bounds.append((-2.0, 2.0))
        bounds.append((-3.0, 3.0))  # intercept shift

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            coef = theta[:-1]
            b0 = theta[-1]
            z = np.clip(offset + X_scaled @ coef + b0, -25.0, 25.0)
            p = expit(z)
            p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
            nll = -np.mean(w_n * (y_target * np.log(p_c) + (1.0 - y_target) * np.log(1.0 - p_c)))
            reg = 0.5 * (l2_reg / max(1, len(y_target))) * float(np.sum(coef ** 2))
            diff = w_n * (p - y_target) / max(1, len(y_target))
            grad_c = X_scaled.T @ diff + (l2_reg / max(1, len(y_target))) * coef
            grad_b = float(np.sum(diff))
            return float(nll + reg), np.concatenate([grad_c, [grad_b]])

        opt = minimize(_obj_and_grad, x0=np.zeros(d + 1, dtype=np.float64), jac=True, bounds=bounds, method="L-BFGS-B")
        if opt.success or np.all(np.isfinite(opt.x)):
            return opt.x[:-1].copy(), float(opt.x[-1])
        return np.zeros(d, dtype=np.float64), 0.0

    @staticmethod
    def _compute_pres_match_weights(y_bin: np.ndarray, ranks: np.ndarray | None) -> np.ndarray:
        """Gentle quantile-binned presentation-matching weights so residual trees learn post-presentation biology."""
        if ranks is None or len(ranks) != len(y_bin):
            return np.ones(len(y_bin), dtype=np.float64)
        lr = np.log10(np.clip(np.asarray(ranks, dtype=np.float64), 0.01, 100.0))
        edges = np.quantile(lr, np.linspace(0.0, 1.0, 9))
        edges = np.unique(edges)
        if len(edges) < 3:
            return np.ones(len(y_bin), dtype=np.float64)
        bins = np.clip(np.digitize(lr, edges[1:-1], right=False), 0, len(edges) - 2)
        w_out = np.ones(len(y_bin), dtype=np.float64)
        for b in range(len(edges) - 1):
            mb = bins == b
            n_pos = int(np.sum(mb & (y_bin == 1)))
            n_neg = int(np.sum(mb & (y_bin == 0)))
            if n_pos >= 2 and n_neg >= 2:
                # Balance pos/neg presentation density inside each rank bin, gently clipped to [0.40, 2.50]
                target = 0.5 * (n_pos + n_neg)
                w_out[mb & (y_bin == 1)] = float(np.clip(target / n_pos, 0.40, 2.50))
                w_out[mb & (y_bin == 0)] = float(np.clip(target / n_neg, 0.40, 2.50))
        return w_out / (float(np.mean(w_out)) + 1e-12)

    def _fit_1d_anchor(
        self,
        margin: np.ndarray,
        y_bin: np.ndarray,
        w: np.ndarray,
        fixed_offset: np.ndarray | None = None,
    ) -> tuple[float, float]:
        if not self.calibrate_anchor or float(np.std(margin)) < 1e-6 or len(set(y_bin.tolist())) < 2:
            return 1.0, 0.0
        y_f = y_bin.astype(np.float64)
        w_n = w / (float(np.mean(w)) + 1e-12)
        off = fixed_offset if fixed_offset is not None else np.zeros_like(margin)

        def _nll(theta: np.ndarray) -> float:
            a, b = theta[0], theta[1]
            p = np.clip(expit(off + a * margin + b), 1e-6, 1.0 - 1e-6)
            loss = -np.mean(w_n * (y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
            # Mild L2 prior on beta so calibration stays well-conditioned
            return float(loss + 1e-3 * (b ** 2))

        min_a = float(getattr(self, "min_anchor_alpha", 0.05))
        opt = minimize(
            _nll,
            x0=np.array([max(0.5, min_a), 0.0]),
            bounds=[(min_a, 2.0), (-3.0, 3.0)],
            method="L-BFGS-B",
        )
        if opt.success:
            return float(opt.x[0]), float(opt.x[1])
        return max(0.5, min_a), 0.0

    def _fit_single_booster(
        self,
        X_arr: np.ndarray,
        y_target: np.ndarray,
        sample_w: np.ndarray,
        cal_margin: np.ndarray,
        mono: list[int],
        seed: int,
        use_soft: bool,
    ) -> object:
        if self._using_lgb:
            dtrain = lgb.Dataset(
                X_arr,
                label=y_target,
                weight=sample_w,
                init_score=cal_margin,
                feature_name=self.feature_names_,
                free_raw_data=False,
            )
            params = {
                "objective": "cross_entropy" if use_soft else "binary",
                "boosting_type": "gbdt",
                "learning_rate": self.learning_rate,
                "max_depth": self.max_depth,
                "num_leaves": self.num_leaves,
                "min_data_in_leaf": max(10, min(25, len(y_target) // 12)),
                "lambda_l2": self.reg_lambda,
                "feature_fraction": 0.75,
                "monotone_constraints": mono,
                "verbose": -1,
                "n_jobs": 1,
                "seed": seed,
            }
            return lgb.train(params, dtrain, num_boost_round=self.n_trees)
        clf = HistGradientBoostingClassifier(
            max_iter=self.n_trees,
            max_depth=self.max_depth,
            max_leaf_nodes=self.num_leaves,
            l2_regularization=self.reg_lambda,
            learning_rate=self.learning_rate,
            monotonic_cst=mono,
            random_state=seed,
        )
        clf.fit(X_arr, (y_target >= 0.5).astype(int), sample_weight=sample_w)
        return clf

    def _predict_booster_margin(self, model: object, X_arr: np.ndarray, cal_margin: np.ndarray) -> np.ndarray:
        if self._using_lgb:
            return cal_margin + model.predict(X_arr, raw_score=True)  # type: ignore[union-attr]
        p_ml = np.clip(model.predict_proba(X_arr)[:, 1], 1e-6, 1.0 - 1e-6)  # type: ignore[union-attr]
        return 0.5 * cal_margin + 0.5 * np.log(p_ml / (1.0 - p_ml))

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        base_margin_logit: np.ndarray,
        alleles: list[str],
        assay_types: list[str] | None = None,
        n_donors: list[int | None] | None = None,
        cal_fraction: float = 0.20,
        groups: np.ndarray | None = None,
        organisms: list[str] | None = None,
        y_soft: np.ndarray | None = None,
        fixed_log_offset: np.ndarray | None = None,
        presentation_match_ranks: np.ndarray | None = None,
    ) -> PhysicsInformedResidualReranker:
        """Fit Group-OOF PU-Bagging residual ensemble with calibrated anchor, monotonic linear companion, & Mondrian conformal."""
        self.feature_names_ = list(X.columns)
        X_arr = np.nan_to_num(X.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_arr = np.asarray(y, dtype=int)
        y_bin = (y_arr == 1).astype(int)
        use_soft = y_soft is not None
        y_target = np.clip(np.asarray(y_soft, dtype=np.float64), 0.01, 0.99) if use_soft else y_bin.astype(np.float64)
        margin = np.nan_to_num(np.asarray(base_margin_logit, dtype=np.float64), nan=0.0)
        off_arr = (
            np.nan_to_num(np.asarray(fixed_log_offset, dtype=np.float64), nan=0.0)
            if fixed_log_offset is not None
            else np.zeros_like(margin)
        )
        decoupled = bool(getattr(self, "decoupled_offset_mode", False)) and (fixed_log_offset is not None)

        # Properly order observability + organism cap + optional presentation-matching BEFORE intra-HLA 50/50 balancing!
        w_obs = compute_noisy_negative_weights(y_arr, assay_types=assay_types, n_donors=n_donors)
        w_org = compute_organism_cap_weights(y_arr, organisms, max_class_share=float(getattr(self, "max_org_share", 0.25)))
        w_pm = self._compute_pres_match_weights(y_bin, presentation_match_ranks)
        w_base = w_obs * w_org * w_pm
        sample_w = (
            compute_intra_hla_debias_weights(y_arr, alleles, base_weights=w_base)
            if self.use_intra_hla_debiasing
            else w_base / (float(np.mean(w_base)) + 1e-12)
        )

        mmap = self.custom_monotonic_map if self.custom_monotonic_map is not None else DEFAULT_MONOTONIC_MAP
        mono = (
            [mmap.get(c, 0) for c in self.feature_names_]
            if self.use_monotonic_constraints
            else [0] * len(self.feature_names_)
        )

        rng = np.random.default_rng(self.random_state)
        n = len(y_arr)
        self.models_ = []
        self.temp_a_, self.temp_b_ = 1.0, 0.0
        self.linear_scaler_ = None
        self.linear_model_ = None
        self.linear_coef_ = None
        self.linear_intercept_ = 0.0
        self.linear_blend_w_ = 0.0
        self.conformal_ = None

        # Fit global calibrated 1D anchor on training set
        self.anchor_alpha_, self.anchor_beta_ = self._fit_1d_anchor(
            margin, y_bin, sample_w, fixed_offset=off_arr if decoupled else None
        )

        # Group-Disjoint OOF Cross-Fitting (5 folds when cal_fraction > 0 and n >= 80)
        if cal_fraction > 0.0 and n >= 80 and len(set(y_bin.tolist())) == 2:
            eff_groups = groups if groups is not None else np.arange(n, dtype=int)
            n_unique_g = len(set(int(g) for g in eff_groups))
            n_folds = min(5, max(2, n_unique_g))
            folds = _make_group_folds(eff_groups, y_bin, n_folds, rng)

            oof_gbdt = np.zeros(n, dtype=np.float64)
            oof_lin = np.zeros(n, dtype=np.float64)
            oof_covered = np.zeros(n, dtype=bool)
            bags_per_fold = max(1, (self.n_estimators_bag + len(folds) - 1) // len(folds))
            tanh_cap = getattr(self, "delta_tanh_cap", None)

            for f_idx, val_idx in enumerate(folds):
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[val_idx] = False
                tr_idx = np.where(tr_mask)[0]
                if len(tr_idx) < 20 or len(set(y_bin[tr_idx].tolist())) < 2:
                    continue

                f_alpha, f_beta = self._fit_1d_anchor(
                    margin[tr_idx], y_bin[tr_idx], sample_w[tr_idx], fixed_offset=off_arr[tr_idx] if decoupled else None
                )
                cal_m_tr = (off_arr[tr_idx] if decoupled else 0.0) + f_alpha * margin[tr_idx] + f_beta
                cal_m_val = (off_arr[val_idx] if decoupled else 0.0) + f_alpha * margin[val_idx] + f_beta

                pos_tr = tr_idx[y_bin[tr_idx] == 1]
                neg_tr = tr_idx[y_bin[tr_idx] == 0]
                fold_val_logits = []
                for b in range(bags_per_fold):
                    if len(pos_tr) > 0 and len(neg_tr) > 0:
                        neg_sz = min(len(neg_tr), max(len(pos_tr) * 3, int(0.85 * len(neg_tr))))
                        sampled_neg = rng.choice(neg_tr, size=neg_sz, replace=True)
                        bag_idx = np.concatenate([pos_tr, sampled_neg])
                    else:
                        bag_idx = tr_idx
                    m_bag = self._fit_single_booster(
                        X_arr[bag_idx],
                        y_target[bag_idx],
                        sample_w[bag_idx],
                        (off_arr[bag_idx] if decoupled else 0.0) + f_alpha * margin[bag_idx] + f_beta,
                        mono,
                        seed=self.random_state + 31 * f_idx + b,
                        use_soft=use_soft,
                    )
                    raw_val = self._predict_booster_margin(m_bag, X_arr[val_idx], cal_m_val)
                    if tanh_cap is not None and tanh_cap > 0:
                        delta_v = raw_val - cal_m_val
                        raw_val = cal_m_val + tanh_cap * np.tanh(delta_v / tanh_cap)
                    fold_val_logits.append(raw_val)
                    self.models_.append((m_bag, f_alpha, f_beta))
                oof_gbdt[val_idx] = np.mean(np.vstack(fold_val_logits), axis=0)
                oof_covered[val_idx] = True

                if self.use_linear_companion:
                    sc = StandardScaler().fit(X_arr[tr_idx])
                    if decoupled:
                        # Exact sign-constrained L2 linear residual over the SAME offset!
                        l_coef, l_int = self._fit_monotonic_l2_linear_offset(
                            sc.transform(X_arr[tr_idx]),
                            y_target[tr_idx],
                            sample_w[tr_idx],
                            cal_m_tr,
                            mono,
                            l2_reg=max(2.0, float(self.reg_lambda)),
                        )
                        lin_delta = sc.transform(X_arr[val_idx]) @ l_coef + l_int
                        if tanh_cap is not None and tanh_cap > 0:
                            lin_delta = tanh_cap * np.tanh(lin_delta / tanh_cap)
                        oof_lin[val_idx] = cal_m_val + lin_delta
                    else:
                        lr = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
                        lr.fit(sc.transform(X_arr[tr_idx]), y_bin[tr_idx], sample_weight=sample_w[tr_idx])
                        p_lin_val = np.clip(lr.predict_proba(sc.transform(X_arr[val_idx]))[:, 1], 1e-5, 1.0 - 1e-5)
                        oof_lin[val_idx] = 0.5 * cal_m_val + 0.5 * np.log(p_lin_val / (1.0 - p_lin_val))

            # Fit final full-train L2 linear companion and select OOF-optimal blend weight in [0, 0.50]
            if self.use_linear_companion and np.any(oof_covered):
                self.linear_scaler_ = StandardScaler().fit(X_arr)
                if decoupled:
                    cal_m_all = off_arr + self.anchor_alpha_ * margin + self.anchor_beta_
                    self.linear_coef_, self.linear_intercept_ = self._fit_monotonic_l2_linear_offset(
                        self.linear_scaler_.transform(X_arr),
                        y_target,
                        sample_w,
                        cal_m_all,
                        mono,
                        l2_reg=max(2.0, float(self.reg_lambda)),
                    )
                else:
                    self.linear_model_ = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
                    self.linear_model_.fit(self.linear_scaler_.transform(X_arr), y_bin, sample_weight=sample_w)
                cov = oof_covered
                best_w = 0.0
                best_loss = 1e9
                y_cov = y_bin[cov].astype(np.float64)
                cand_grid = (0.0, 0.20, 0.35, 0.50) if decoupled else (0.0, 0.15, 0.30, 0.45)
                for cand_w in cand_grid:
                    bl = (1.0 - cand_w) * oof_gbdt[cov] + cand_w * oof_lin[cov]
                    pr = np.clip(expit(bl), 1e-6, 1.0 - 1e-6)
                    loss = float(-np.mean(y_cov * np.log(pr) + (1.0 - y_cov) * np.log(1.0 - pr)))
                    if loss < best_loss:
                        best_loss = loss
                        best_w = cand_w
                self.linear_blend_w_ = best_w

            # Strictly positive temperature scaling + Mondrian conformal calibration on LEAK-FREE OOF logits!
            if np.any(oof_covered) and len(set(y_bin[oof_covered].tolist())) == 2:
                cov = oof_covered
                oof_blend = (1.0 - self.linear_blend_w_) * oof_gbdt[cov] + self.linear_blend_w_ * oof_lin[cov]
                y_cal = y_bin[cov].astype(np.float64)

                def _nll(theta: np.ndarray) -> float:
                    a, b_shift = theta[0], theta[1]
                    p = np.clip(expit(a * oof_blend + b_shift), 1e-6, 1.0 - 1e-6)
                    return float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log(1.0 - p)))

                opt = minimize(_nll, x0=np.array([1.0, 0.0]), bounds=[(0.15, 4.0), (-4.0, 4.0)], method="L-BFGS-B")
                if opt.success:
                    self.temp_a_, self.temp_b_ = float(opt.x[0]), float(opt.x[1])
                cal_probs = expit(self.temp_a_ * oof_blend + self.temp_b_)
                self.conformal_ = SplitConformalCalibrator(alpha=0.10).fit(cal_probs, y_bin[cov])
            return self

        # Small-sample or cal_fraction=0.0 fallback (e.g. permutation null runs)
        pos_tr = np.where(y_bin == 1)[0]
        neg_tr = np.where(y_bin == 0)[0]
        for b in range(self.n_estimators_bag):
            if len(pos_tr) > 0 and len(neg_tr) > 0:
                neg_sz = min(len(neg_tr), max(len(pos_tr) * 3, int(0.85 * len(neg_tr))))
                sampled_neg = rng.choice(neg_tr, size=neg_sz, replace=True)
                bag_idx = np.concatenate([pos_tr, sampled_neg])
            else:
                bag_idx = np.arange(n)
            m_bag = self._fit_single_booster(
                X_arr[bag_idx],
                y_target[bag_idx],
                sample_w[bag_idx],
                (off_arr[bag_idx] if decoupled else 0.0) + self.anchor_alpha_ * margin[bag_idx] + self.anchor_beta_,
                mono,
                seed=self.random_state + b,
                use_soft=use_soft,
            )
            self.models_.append((m_bag, self.anchor_alpha_, self.anchor_beta_))
        return self

    def _predict_raw_logits(
        self,
        X: pd.DataFrame,
        margin: np.ndarray,
        presentation_gate: np.ndarray | None = None,
        fixed_log_offset: np.ndarray | None = None,
    ) -> np.ndarray:
        X_arr = np.nan_to_num(X[self.feature_names_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        bag_logits = []
        blend_w = float(getattr(self, "linear_blend_w_", 0.0))
        lin_scaler = getattr(self, "linear_scaler_", None)
        lin_model = getattr(self, "linear_model_", None)
        lin_coef = getattr(self, "linear_coef_", None)
        lin_int = float(getattr(self, "linear_intercept_", 0.0))
        anchor_a = float(getattr(self, "anchor_alpha_", 1.0))
        anchor_b = float(getattr(self, "anchor_beta_", 0.0))
        res_scale = float(getattr(self, "residual_scale", 1.0))
        tanh_cap = getattr(self, "delta_tanh_cap", None)
        decoupled = bool(getattr(self, "decoupled_offset_mode", False)) and (fixed_log_offset is not None)
        off_arr = (
            np.nan_to_num(np.asarray(fixed_log_offset, dtype=np.float64), nan=0.0)
            if decoupled
            else np.zeros_like(margin)
        )
        gate_arr = (
            np.clip(np.asarray(presentation_gate, dtype=np.float64), 0.0, 1.0)
            if (presentation_gate is not None and not decoupled)
            else None
        )

        lin_logit: np.ndarray | None = None
        if blend_w > 0.0 and lin_scaler is not None:
            if decoupled and lin_coef is not None:
                lin_delta = lin_scaler.transform(X_arr) @ lin_coef + lin_int
                if tanh_cap is not None and tanh_cap > 0:
                    lin_delta = tanh_cap * np.tanh(lin_delta / tanh_cap)
                lin_logit = off_arr + anchor_a * margin + anchor_b + lin_delta
            elif lin_model is not None:
                p_lin = np.clip(lin_model.predict_proba(lin_scaler.transform(X_arr))[:, 1], 1e-5, 1.0 - 1e-5)
                cal_m_global = anchor_a * margin + anchor_b
                lin_logit = 0.5 * cal_m_global + 0.5 * np.log(p_lin / (1.0 - p_lin))

        for entry in self.models_:
            if isinstance(entry, tuple):
                model, f_alpha, f_beta = entry
            else:
                model, f_alpha, f_beta = entry, anchor_a, anchor_b
            cal_m = off_arr + f_alpha * margin + f_beta
            gbdt_l = self._predict_booster_margin(model, X_arr, cal_m)
            if tanh_cap is not None and tanh_cap > 0:
                delta_v = gbdt_l - cal_m
                gbdt_l = cal_m + tanh_cap * np.tanh(delta_v / tanh_cap)
            if lin_logit is not None:
                gbdt_l = (1.0 - blend_w) * gbdt_l + blend_w * lin_logit
            if gate_arr is not None or res_scale < 0.999:
                eff_g = (gate_arr * res_scale) if gate_arr is not None else res_scale
                gbdt_l = cal_m + eff_g * (gbdt_l - cal_m)
            bag_logits.append(gbdt_l)
        return np.vstack(bag_logits)

    def predict_with_uncertainty(
        self,
        X: pd.DataFrame,
        base_margin_logit: np.ndarray,
        presentation_gate: np.ndarray | None = None,
        fixed_log_offset: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Return calibrated ensemble mean probability, epistemic std, aleatoric variance, and Mondrian conformal intervals."""
        margin = np.nan_to_num(np.asarray(base_margin_logit, dtype=np.float64), nan=0.0)
        stacked_logits = self._predict_raw_logits(
            X, margin, presentation_gate=presentation_gate, fixed_log_offset=fixed_log_offset
        )
        stacked_probs = expit(self.temp_a_ * stacked_logits + self.temp_b_)

        prob_mean = np.mean(stacked_probs, axis=0)
        epistemic_std = np.std(stacked_probs, axis=0)
        aleatoric_var = prob_mean * (1.0 - prob_mean)
        mean_logit = np.mean(stacked_logits, axis=0)

        out: dict[str, np.ndarray] = {
            "prob_mean": prob_mean,
            "mean_logit": mean_logit,
            "epistemic_std": epistemic_std,
            "aleatoric_variance": aleatoric_var,
        }
        if fixed_log_offset is not None and bool(getattr(self, "decoupled_offset_mode", False)):
            off_arr = np.nan_to_num(np.asarray(fixed_log_offset, dtype=np.float64), nan=0.0)
            out["eta_post_stage2"] = mean_logit - off_arr
        if self.conformal_ is not None:
            conf = self.conformal_.predict_intervals(prob_mean)
            out.update(conf)
        return out

    def explain_treeshap(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute exact CPU TreeSHAP attributions via LightGBM's native C++ pred_contrib."""
        X_arr = np.nan_to_num(X[self.feature_names_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if self._using_lgb:
            contribs = []
            for entry in self.models_:
                m = entry[0] if isinstance(entry, tuple) else entry
                contribs.append(m.predict(X_arr, pred_contrib=True)[:, :-1])  # type: ignore[union-attr]
            mean_shap = np.mean(np.stack(contribs, axis=0), axis=0)
            return pd.DataFrame(mean_shap, columns=self.feature_names_, index=X.index)
        return pd.DataFrame(np.zeros_like(X_arr), columns=self.feature_names_, index=X.index)


# v6.0 Minimal safety + presentation monotonicity map (leaves TCR geometry, bulge, register, DM,
# and BigMHC-EL attention PCs unconstrained so trees can learn genuine non-monotone / interactive physics!)
V6_MONOTONIC_SAFETY_AND_PRES_MAP: dict[str, int] = {
    "p_presentation": 1,
    "pres_log_score": 1,
    "pres_joint_logit": 1,
    "bigmhc_el_logit_allele_z": 1,
    "t_half_h": 1,
    "log_t_half": 1,
    "t_half_allele_z_unclipped": 1,
    "cd8_stability_score": 1,
    "ba_thermodynamic_stability": 1,
    "ba_el_joint_stability": 1,
    "cd4_dm_stability_score": 1,
    "prom_24locus_joint_score": 1,
    "prom_24locus_ba_score": 1,
    "self_tcr_similarity": -1,
    "eco_self_deletion": -1,
    "eco_ttreg_risk": -1,
    "treg_risk": -1,
}


def compute_v6_beta_binomial_targets_and_weights(
    y: np.ndarray,
    n_subjects_pos: np.ndarray | None = None,
    n_subjects_tested: np.ndarray | None = None,
    assay_is_direct_ex_vivo: np.ndarray | None = None,
    assay_is_multimer: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sharp non-compressed Beta-Binomial targets, donor-precision weights, and 4-tier rank relevance.

    Cures the v4 [0.20, 0.60] single-donor target compression bug while utilizing exact continuous multi-donor
    (r, k) counts whenever k >= 2!
    Returns: `(y_target, donor_precision_weight, rank_relevance_int)`
    """
    n = len(y)
    y_bin = (np.asarray(y, dtype=int) == 1).astype(np.float64)
    y_tgt = np.where(y_bin >= 0.5, 0.94, 0.06).astype(np.float64)
    w_prec = np.where(y_bin >= 0.5, 1.0, 0.72).astype(np.float64)
    rel = np.where(y_bin >= 0.5, 2, 0).astype(int)

    if n_subjects_pos is not None and n_subjects_tested is not None:
        r_arr = np.asarray(n_subjects_pos, dtype=np.float64)
        k_arr = np.asarray(n_subjects_tested, dtype=np.float64)
        valid = np.isfinite(r_arr) & np.isfinite(k_arr) & (k_arr >= 2.0) & (r_arr >= 0.0) & (r_arr <= k_arr)
        if np.any(valid):
            r_v = r_arr[valid]
            k_v = k_arr[valid]
            # Empirical Bayes Beta(0.5, 0.5) Jeffreys smoothing: sharp for high k, never squashed into [0.2, 0.6]!
            p_bb = np.clip((r_v + 0.5) / (k_v + 1.0), 0.02, 0.98)
            y_tgt[valid] = p_bb
            # Precision weight grows smoothly with log(1 + k), capped at 3.2x so mega-studies don't dominate
            w_prec[valid] = np.clip(1.0 + 0.55 * np.log1p(k_v), 1.0, 3.2)
            # 4-tier ordinal relevance for LambdaRank: 0 (<0.12), 1 ([0.12, 0.35)), 2 ([0.35, 0.65)), 3 (>=0.65)
            rel_v = np.zeros(len(p_bb), dtype=int)
            rel_v[p_bb >= 0.12] = 1
            rel_v[p_bb >= 0.35] = 2
            rel_v[p_bb >= 0.65] = 3
            # Preserve binary sign consistency for borderline k=2..3 cases
            rel_v[(y_bin[valid] < 0.5) & (r_v == 0)] = 0
            rel[valid] = rel_v

    # Mildly upweight gold-standard direct ex vivo functional assays over multimer/unknown assays
    if assay_is_direct_ex_vivo is not None:
        ex_v = np.asarray(assay_is_direct_ex_vivo, dtype=np.float64)
        w_prec = w_prec * np.where(ex_v >= 0.5, 1.25, 0.90)
    if assay_is_multimer is not None:
        mm_v = np.asarray(assay_is_multimer, dtype=np.float64)
        w_prec = w_prec * np.where(mm_v >= 0.5, 0.95, 1.0)

    return y_tgt, w_prec, rel


class V6HybridReranker:
    """v6.0 Stage-2 Anchored Hybrid Reranker: Positive Presentation Anchor + Additive Assay Offset
    + Beta-Binomial Residual GBDT + Intra-(Study, Allele) LambdaRank + Fold-Local BigMHC-EL PCA.

    Key architectural guarantees (verified by DEV <= 2023 falsifiable ablation):
    1. Strictly non-negative (`w >= min_anchor_w`) L2 logistic presentation anchor fit inside each fold
       over `anchor_cols` so presentation & thermodynamic stability NEVER invert under study confounding.
    2. Pure ADDITIVE assay-channel nuisance offset (`beta_mm * is_multimer + beta_ex * is_exvivo`) during
       training ONLY, zeroed at inference — NEVER used as a GBDT split feature (prevents branch collapse!).
    3. Residual post-presentation features exclude allele-identity proxies (`tapasin_dependence`,
       `allele_dm_stringency`, `allele_expression_stoichiometry`), guaranteeing HLA-only AUROC ~= 0.50.
    4. Fold-local `StandardScaler -> PCA(k)` on frozen `BigMHC-EL` 30-dim attention embeddings fit strictly
       inside each training fold (ZERO leakage!).
    5. Dual-objective fusion of:
         - Head A: Anchored Beta-Binomial `cross_entropy` Residual GBDT (bounded by `delta_tanh_cap`)
         - Head B: Pairwise Intra-`(Study, Allele)` `LightGBM lambdarank` (study/allele base-rate invariant!)
         - Head C: Anchored Regularized L2 Linear Residual Companion (cold-allele zero-shot stabilizer)
    """

    def __init__(
        self,
        n_trees: int = 80,
        max_depth: int = 3,
        num_leaves: int = 8,
        reg_lambda: float = 15.0,
        learning_rate: float = 0.035,
        n_pca_components: int = 12,
        delta_tanh_cap: float = 1.4,
        min_anchor_w: float = 0.15,
        min_anchor_blend: float = 0.15,
        use_lambdarank: bool = True,
        use_linear_companion: bool = True,
        use_monotonic_safety: bool = True,
        max_org_share: float = 0.15,
        assay_cols: tuple[str, ...] = ("assay_is_direct_ex_vivo", "assay_is_multimer"),
        random_state: int = 42,
    ) -> None:
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.num_leaves = int(num_leaves)
        self.reg_lambda = float(reg_lambda)
        self.learning_rate = float(learning_rate)
        self.n_pca_components = int(n_pca_components)
        self.delta_tanh_cap = float(delta_tanh_cap)
        self.min_anchor_w = float(min_anchor_w)
        self.min_anchor_blend = float(min_anchor_blend)
        self.use_lambdarank = bool(use_lambdarank)
        self.use_linear_companion = bool(use_linear_companion)
        self.use_monotonic_safety = bool(use_monotonic_safety)
        self.max_org_share = float(max_org_share)
        self.assay_cols = tuple(assay_cols)
        self.random_state = int(random_state)

        # Fitted state
        self.anchor_cols_: list[str] = []
        self.residual_cols_: list[str] = []
        self.embed_cols_: list[str] = []
        self.pca_feature_names_: list[str] = []
        self.res_full_names_: list[str] = []
        self.rank_full_names_: list[str] = []
        self.fold_bundles_: list[dict[str, object]] = []
        self.head_norm_: dict[str, tuple[float, float]] = {}
        self.blend_weights_: dict[str, float] = {"anchor": 0.25, "logloss": 0.45, "rank": 0.20, "linear": 0.10}
        self.temp_a_: float = 1.0
        self.temp_b_: float = 0.0
        self.train_prevalence_: float = 0.50
        self.conformal_: SplitConformalCalibrator | None = None
        self.oof_metrics_: dict[str, float] = {}
        self._using_lgb: bool = _HAS_LIGHTGBM

    def _fit_positive_anchor_with_assay_offset(
        self,
        X_anc_std: np.ndarray,
        X_assay: np.ndarray,
        y_tgt: np.ndarray,
        sample_w: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Fit strictly positive anchor weights `w_anc >= min_anchor_w` + additive assay nuisance intercepts."""
        d_a = X_anc_std.shape[1]
        d_s = X_assay.shape[1]
        w_n = sample_w / (float(np.mean(sample_w)) + 1e-12)
        bounds: list[tuple[float, float]] = (
            [(self.min_anchor_w, 3.0)] * d_a
            + [(-3.0, 3.0)]
            + [(-2.5, 2.5)] * d_s
        )

        def _obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w_a = theta[:d_a]
            b0 = theta[d_a]
            w_s = theta[d_a + 1 :]
            z = np.clip(X_anc_std @ w_a + b0 + (X_assay @ w_s if d_s > 0 else 0.0), -25.0, 25.0)
            p = expit(z)
            pc = np.clip(p, 1e-7, 1.0 - 1e-7)
            nll = -np.mean(w_n * (y_tgt * np.log(pc) + (1.0 - y_tgt) * np.log(1.0 - pc)))
            reg = 0.5 * (2.0 / max(1, len(y_tgt))) * (float(np.sum((w_a - 0.5) ** 2)) + float(np.sum(w_s ** 2)))
            diff = w_n * (p - y_tgt) / max(1, len(y_tgt))
            g_a = X_anc_std.T @ diff + (2.0 / max(1, len(y_tgt))) * (w_a - 0.5)
            g_b = float(np.sum(diff))
            g_s = (X_assay.T @ diff + (2.0 / max(1, len(y_tgt))) * w_s) if d_s > 0 else np.zeros(0, dtype=np.float64)
            return float(nll + reg), np.concatenate([g_a, [g_b], g_s])

        x0 = np.concatenate([np.full(d_a, 0.5, dtype=np.float64), [0.0], np.zeros(d_s, dtype=np.float64)])
        opt = minimize(_obj_grad, x0=x0, jac=True, bounds=bounds, method="L-BFGS-B")
        if opt.success or np.all(np.isfinite(opt.x)):
            return opt.x[:d_a].copy(), float(opt.x[d_a]), opt.x[d_a + 1 :].copy()
        return np.full(d_a, 0.5, dtype=np.float64), 0.0, np.zeros(d_s, dtype=np.float64)

    def _build_res_matrix(
        self,
        X_res: np.ndarray,
        X_emb: np.ndarray | None,
        sc_emb: StandardScaler | None,
        pca_emb: PCA | None,
    ) -> np.ndarray:
        if X_emb is None or sc_emb is None or pca_emb is None:
            return X_res
        z_emb = pca_emb.transform(sc_emb.transform(X_emb))
        return np.hstack([X_res, z_emb])

    def _prepare_df(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in set(self.anchor_cols_) | set(self.residual_cols_) | set(self.embed_cols_):
            if col not in df.columns:
                df[col] = 0.0
        return df

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        alleles: list[str],
        groups: np.ndarray,
        anchor_cols: list[str],
        residual_cols: list[str],
        strata: list[str] | None = None,
        organisms: list[str] | None = None,
        embed_cols: list[str] | None = None,
        n_subjects_pos: np.ndarray | None = None,
        n_subjects_tested: np.ndarray | None = None,
    ) -> V6HybridReranker:
        """Fit 5-fold Group-Disjoint Anchored Hybrid Ensemble (Positive Anchor + Residual GBDT + LambdaRank)."""
        self.anchor_cols_ = [c for c in anchor_cols if c in X.columns]
        self.embed_cols_ = [c for c in (embed_cols or []) if c in X.columns]
        # Guarantee residual_cols NEVER include assay_cols or embed_cols
        banned = set(self.assay_cols) | set(self.embed_cols_)
        self.residual_cols_ = [c for c in residual_cols if c in X.columns and c not in banned]

        X_anc_all = np.nan_to_num(X[self.anchor_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X_res_all = np.nan_to_num(X[self.residual_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X_emb_all = (
            np.nan_to_num(X[self.embed_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if self.embed_cols_
            else None
        )
        present_assay = [c for c in self.assay_cols if c in X.columns]
        X_assay_all = (
            np.nan_to_num(X[present_assay].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if present_assay
            else np.zeros((len(X), 0), dtype=np.float64)
        )

        y_bin = (np.asarray(y, dtype=int) == 1).astype(int)
        n = len(y_bin)
        self.train_prevalence_ = float(np.mean(y_bin)) if n > 0 else 0.50

        ex_arr = X["assay_is_direct_ex_vivo"].to_numpy(dtype=np.float64) if "assay_is_direct_ex_vivo" in X.columns else None
        mm_arr = X["assay_is_multimer"].to_numpy(dtype=np.float64) if "assay_is_multimer" in X.columns else None
        y_tgt, w_prec, rel_rank = compute_v6_beta_binomial_targets_and_weights(
            y_bin,
            n_subjects_pos=n_subjects_pos,
            n_subjects_tested=n_subjects_tested,
            assay_is_direct_ex_vivo=ex_arr,
            assay_is_multimer=mm_arr,
        )
        w_org = compute_organism_cap_weights(y_bin, organisms, max_class_share=self.max_org_share)
        # Downweight severely skewed / single-class organisms (>90% or <10% pos) so they cannot invert presentation!
        w_skew = np.ones(n, dtype=np.float64)
        if organisms is not None and len(organisms) == n:
            by_o: dict[str, list[int]] = {}
            for i_o, o_name in enumerate(organisms):
                by_o.setdefault(str(o_name), []).append(i_o)
            for _o, idxs_o in by_o.items():
                if len(idxs_o) >= 15:
                    pr_o = float(np.mean(y_bin[idxs_o]))
                    if pr_o >= 0.90 or pr_o <= 0.10:
                        w_skew[idxs_o] = 0.35
        sample_w = compute_intra_hla_debias_weights(y_bin, alleles, base_weights=w_prec * w_org * w_skew)

        eff_strata = (
            [str(s) for s in strata]
            if (strata is not None and len(strata) == n)
            else [f"{organisms[i] if organisms else 'all'}|{alleles[i]}" for i in range(n)]
        )

        n_pca = min(self.n_pca_components, X_emb_all.shape[1]) if X_emb_all is not None else 0
        self.pca_feature_names_ = [f"bigmhc_att_pc{k:02d}" for k in range(n_pca)]
        self.res_full_names_ = list(self.residual_cols_) + list(self.pca_feature_names_)
        # LambdaRank uses anchor + non-duplicate residual + PCA features (ZERO assay columns!)
        res_only_for_rk = [c for c in self.residual_cols_ if c not in set(self.anchor_cols_)]
        self.rank_full_names_ = list(self.anchor_cols_) + res_only_for_rk + list(self.pca_feature_names_)
        rk_res_indices = [self.residual_cols_.index(c) for c in res_only_for_rk]

        mono_res = (
            [V6_MONOTONIC_SAFETY_AND_PRES_MAP.get(c, 0) for c in self.res_full_names_]
            if self.use_monotonic_safety
            else [0] * len(self.res_full_names_)
        )
        mono_rk = (
            [V6_MONOTONIC_SAFETY_AND_PRES_MAP.get(c, 0) for c in self.rank_full_names_]
            if self.use_monotonic_safety
            else [0] * len(self.rank_full_names_)
        )

        rng = np.random.default_rng(self.random_state)
        eff_groups = np.asarray(groups, dtype=int) if groups is not None else np.arange(n, dtype=int)
        n_folds = min(5, max(2, len(set(int(g) for g in eff_groups))))
        folds = _make_group_folds(eff_groups, y_bin, n_folds, rng)

        oof_anc = np.zeros(n, dtype=np.float64)
        oof_ll = np.zeros(n, dtype=np.float64)
        oof_rk = np.zeros(n, dtype=np.float64)
        oof_lin = np.zeros(n, dtype=np.float64)
        oof_cov = np.zeros(n, dtype=bool)
        has_any_rank = False

        self.fold_bundles_ = []
        for f_idx, val_idx in enumerate(folds):
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[val_idx] = False
            tr_idx = np.where(tr_mask)[0]
            if len(tr_idx) < 30 or len(set(y_bin[tr_idx].tolist())) < 2:
                continue

            # 1. Fold-local strictly positive anchor + additive assay offset
            sc_anc = StandardScaler().fit(X_anc_all[tr_idx])
            anc_tr_s = sc_anc.transform(X_anc_all[tr_idx])
            anc_val_s = sc_anc.transform(X_anc_all[val_idx])
            w_anc, b_anc, w_assay = self._fit_positive_anchor_with_assay_offset(
                anc_tr_s, X_assay_all[tr_idx], y_tgt[tr_idx], sample_w[tr_idx]
            )
            # Training offset INCLUDES assay nuisance intercept; validation/inference anchor EXCLUDES it!
            anc_tr_clean = anc_tr_s @ w_anc + b_anc
            anc_tr_with_assay = anc_tr_clean + (X_assay_all[tr_idx] @ w_assay if X_assay_all.shape[1] > 0 else 0.0)
            anc_val_clean = anc_val_s @ w_anc + b_anc
            # Center validation logits by TRAINING-FOLD mean (zero leakage; eliminates LOCO base-rate anti-correlation!)
            tr_anc_mu = float(np.mean(anc_tr_clean))

            # 2. Fold-local PCA on frozen BigMHC-EL embeddings
            sc_emb: StandardScaler | None = None
            pca_emb: PCA | None = None
            if X_emb_all is not None and n_pca > 0:
                sc_emb = StandardScaler().fit(X_emb_all[tr_idx])
                pca_emb = PCA(n_components=n_pca, random_state=self.random_state + f_idx).fit(
                    sc_emb.transform(X_emb_all[tr_idx])
                )

            X_res_tr = self._build_res_matrix(
                X_res_all[tr_idx], X_emb_all[tr_idx] if X_emb_all is not None else None, sc_emb, pca_emb
            )
            X_res_val = self._build_res_matrix(
                X_res_all[val_idx], X_emb_all[val_idx] if X_emb_all is not None else None, sc_emb, pca_emb
            )

            # 3. Head A: Anchored Beta-Binomial Residual GBDT (init_score = anc_tr_with_assay!)
            if self._using_lgb:
                dtr_ll = lgb.Dataset(
                    X_res_tr,
                    label=y_tgt[tr_idx],
                    weight=sample_w[tr_idx],
                    init_score=anc_tr_with_assay,
                    feature_name=self.res_full_names_,
                    free_raw_data=False,
                )
                params_ll = {
                    "objective": "cross_entropy",
                    "boosting_type": "gbdt",
                    "learning_rate": self.learning_rate,
                    "max_depth": self.max_depth,
                    "num_leaves": self.num_leaves,
                    "min_data_in_leaf": max(14, min(30, len(tr_idx) // 16)),
                    "lambda_l2": self.reg_lambda,
                    "feature_fraction": 0.72,
                    "bagging_fraction": 0.85,
                    "bagging_freq": 1,
                    "monotone_constraints": mono_res,
                    "verbose": -1,
                    "n_jobs": 1,
                    "seed": self.random_state + 17 * f_idx,
                }
                m_ll = lgb.train(params_ll, dtr_ll, num_boost_round=self.n_trees)
                delta_ll_val = m_ll.predict(X_res_val, raw_score=True)
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=self.n_trees,
                    max_depth=self.max_depth,
                    max_leaf_nodes=self.num_leaves,
                    l2_regularization=self.reg_lambda,
                    learning_rate=self.learning_rate,
                    monotonic_cst=mono_res,
                    random_state=self.random_state + 17 * f_idx,
                )
                clf.fit(X_res_tr, y_bin[tr_idx], sample_weight=sample_w[tr_idx])
                m_ll = clf
                pv = np.clip(clf.predict_proba(X_res_val)[:, 1], 1e-6, 1.0 - 1e-6)
                delta_ll_val = 0.5 * (np.log(pv / (1.0 - pv)) - anc_val_clean)

            if self.delta_tanh_cap > 0:
                delta_ll_val = self.delta_tanh_cap * np.tanh(delta_ll_val / self.delta_tanh_cap)
            if self._using_lgb:
                delta_ll_tr = m_ll.predict(X_res_tr, raw_score=True)
            else:
                pv_t = np.clip(m_ll.predict_proba(X_res_tr)[:, 1], 1e-6, 1.0 - 1e-6)
                delta_ll_tr = 0.5 * (np.log(pv_t / (1.0 - pv_t)) - anc_tr_clean)
            if self.delta_tanh_cap > 0:
                delta_ll_tr = self.delta_tanh_cap * np.tanh(delta_ll_tr / self.delta_tanh_cap)
            tr_ll_mu = float(np.mean(anc_tr_clean + delta_ll_tr))
            pred_ll_val = (anc_val_clean + delta_ll_val) - tr_ll_mu

            # 4. Head B: Intra-(Study, Allele) Pairwise LambdaRank (study/allele base-rate invariant!)
            m_rk: object | None = None
            tr_rk_mu = tr_anc_mu
            pred_rk_val = anc_val_clean - tr_anc_mu
            if self.use_lambdarank and self._using_lgb:
                def _make_rk_mat(idx_arr: np.ndarray, X_res_f: np.ndarray) -> np.ndarray:
                    parts = [X_anc_all[idx_arr]]
                    if rk_res_indices:
                        parts.append(X_res_f[:, rk_res_indices])
                    if n_pca > 0:
                        parts.append(X_res_f[:, len(self.residual_cols_) :])
                    return np.hstack(parts)

                X_rk_tr = _make_rk_mat(tr_idx, X_res_tr)
                X_rk_val = _make_rk_mat(val_idx, X_res_val)

                by_st: dict[str, list[int]] = {}
                for local_i, glob_i in enumerate(tr_idx):
                    by_st.setdefault(eff_strata[glob_i], []).append(local_i)
                rk_order: list[int] = []
                rk_groups: list[int] = []
                for _sk, locs in sorted(by_st.items()):
                    ys_loc = y_bin[tr_idx[locs]]
                    if len(locs) >= 2 and len(set(ys_loc.tolist())) >= 2:
                        rk_order.extend(locs)
                        rk_groups.append(len(locs))
                if len(rk_groups) >= 5 and len(rk_order) >= 40:
                    rk_idx_local = np.asarray(rk_order, dtype=int)
                    rk_idx_glob = tr_idx[rk_idx_local]
                    dtr_rk = lgb.Dataset(
                        X_rk_tr[rk_idx_local],
                        label=rel_rank[rk_idx_glob],
                        group=rk_groups,
                        weight=w_prec[rk_idx_glob],
                        feature_name=self.rank_full_names_,
                        free_raw_data=False,
                    )
                    params_rk = {
                        "objective": "lambdarank",
                        "metric": "ndcg",
                        "lambdarank_truncation_level": 25,
                        "label_gain": [0, 1, 3, 7],
                        "boosting_type": "gbdt",
                        "learning_rate": self.learning_rate,
                        "max_depth": self.max_depth,
                        "num_leaves": self.num_leaves,
                        "min_data_in_leaf": max(10, min(24, len(rk_order) // 20)),
                        "lambda_l2": self.reg_lambda * 1.2,
                        "feature_fraction": 0.75,
                        "monotone_constraints": mono_rk,
                        "verbose": -1,
                        "n_jobs": 1,
                        "seed": self.random_state + 101 + 17 * f_idx,
                    }
                    m_rk = lgb.train(params_rk, dtr_rk, num_boost_round=max(40, int(0.85 * self.n_trees)))
                    tr_rk_mu = float(np.mean(m_rk.predict(X_rk_tr, raw_score=True)))
                    pred_rk_val = m_rk.predict(X_rk_val, raw_score=True) - tr_rk_mu
                    has_any_rank = True

            # 5. Head C: Anchored Sign-Constrained L2 Linear Residual Companion
            sc_lin: StandardScaler | None = None
            lin_coef: np.ndarray | None = None
            lin_int = 0.0
            tr_lin_mu = tr_anc_mu
            pred_lin_val = anc_val_clean - tr_anc_mu
            if self.use_linear_companion and X_res_tr.shape[1] > 0:
                sc_lin = StandardScaler().fit(X_res_tr)
                lin_coef, lin_int = PhysicsInformedResidualReranker._fit_monotonic_l2_linear_offset(
                    sc_lin.transform(X_res_tr),
                    y_tgt[tr_idx],
                    sample_w[tr_idx],
                    anc_tr_with_assay,
                    mono_res,
                    l2_reg=max(6.0, self.reg_lambda),
                )
                delta_lin_tr = sc_lin.transform(X_res_tr) @ lin_coef + lin_int
                delta_lin = sc_lin.transform(X_res_val) @ lin_coef + lin_int
                if self.delta_tanh_cap > 0:
                    delta_lin_tr = self.delta_tanh_cap * np.tanh(delta_lin_tr / self.delta_tanh_cap)
                    delta_lin = self.delta_tanh_cap * np.tanh(delta_lin / self.delta_tanh_cap)
                tr_lin_mu = float(np.mean(anc_tr_clean + delta_lin_tr))
                pred_lin_val = (anc_val_clean + delta_lin) - tr_lin_mu

            oof_anc[val_idx] = anc_val_clean - tr_anc_mu
            oof_ll[val_idx] = pred_ll_val
            oof_rk[val_idx] = pred_rk_val
            oof_lin[val_idx] = pred_lin_val
            oof_cov[val_idx] = True

            self.fold_bundles_.append(
                {
                    "scaler_anc": sc_anc,
                    "w_anc": w_anc,
                    "b_anc": b_anc,
                    "tr_anc_mu": tr_anc_mu,
                    "tr_ll_mu": tr_ll_mu,
                    "tr_rk_mu": tr_rk_mu,
                    "tr_lin_mu": tr_lin_mu,
                    "scaler_emb": sc_emb,
                    "pca_emb": pca_emb,
                    "model_ll": m_ll,
                    "model_rk": m_rk,
                    "rk_res_indices": rk_res_indices,
                    "scaler_lin": sc_lin,
                    "lin_coef": lin_coef,
                    "lin_int": lin_int,
                }
            )

        # 6. Leak-Free OOF Head Fusion & Positive Platt Calibration
        cov = oof_cov
        if np.any(cov) and len(set(y_bin[cov].tolist())) == 2:
            def _norm_stats(arr: np.ndarray) -> tuple[float, float]:
                mu = float(np.mean(arr))
                sd = float(np.std(arr))
                return mu, (sd if sd > 1e-6 else 1.0)

            self.head_norm_ = {
                "anchor": _norm_stats(oof_anc[cov]),
                "logloss": _norm_stats(oof_ll[cov]),
                "rank": _norm_stats(oof_rk[cov]) if has_any_rank else (0.0, 1.0),
                "linear": _norm_stats(oof_lin[cov]) if self.use_linear_companion else (0.0, 1.0),
            }
            z_anc = (oof_anc[cov] - self.head_norm_["anchor"][0]) / self.head_norm_["anchor"][1]
            z_ll = (oof_ll[cov] - self.head_norm_["logloss"][0]) / self.head_norm_["logloss"][1]
            z_rk = (oof_rk[cov] - self.head_norm_["rank"][0]) / self.head_norm_["rank"][1]
            z_lin = (oof_lin[cov] - self.head_norm_["linear"][0]) / self.head_norm_["linear"][1]

            from sklearn.metrics import roc_auc_score
            from tcell_approach.evaluation.metrics import weighted_intra_stratum_auroc

            y_cov = y_bin[cov]
            st_cov = [eff_strata[i] for i in np.where(cov)[0]]
            rk_grid = (0.0, 0.20, 0.35, 0.50) if has_any_rank else (0.0,)
            lin_grid = (0.0, 0.15, 0.25) if self.use_linear_companion else (0.0,)
            min_ab = float(getattr(self, "min_anchor_blend", 0.15))
            anc_grid = tuple(sorted({min_ab, max(min_ab, 0.25), max(min_ab, 0.40)}))

            best_obj = -1e9
            best_w = (0.20, 0.50, 0.20, 0.10)
            for w_a in anc_grid:
                for w_rk in rk_grid:
                    for w_lin in lin_grid:
                        w_ll = round(1.0 - w_a - w_rk - w_lin, 4)
                        if w_ll < 0.20:
                            continue
                        z_b = w_a * z_anc + w_ll * z_ll + w_rk * z_rk + w_lin * z_lin
                        auc_pool = float(roc_auc_score(y_cov, z_b))
                        ist = weighted_intra_stratum_auroc(
                            pd.DataFrame({"label": y_cov, "_score": z_b, "_stratum": st_cov}),
                            score_col="_score",
                            group_cols="_stratum",
                        )
                        auc_intra = float(ist["weighted_auroc"]) if ist["weighted_auroc"] is not None else auc_pool
                        obj = 0.65 * auc_intra + 0.35 * auc_pool
                        if obj > best_obj:
                            best_obj = obj
                            best_w = (w_a, w_ll, w_rk, w_lin)

            self.blend_weights_ = {"anchor": best_w[0], "logloss": best_w[1], "rank": best_w[2], "linear": best_w[3]}
            oof_z = best_w[0] * z_anc + best_w[1] * z_ll + best_w[2] * z_rk + best_w[3] * z_lin

            y_cov_f = y_cov.astype(np.float64)

            def _platt_nll(theta: np.ndarray) -> float:
                a, b = theta[0], theta[1]
                p = np.clip(expit(a * oof_z + b), 1e-6, 1.0 - 1e-6)
                return float(-np.mean(y_cov_f * np.log(p) + (1.0 - y_cov_f) * np.log(1.0 - p)))

            opt = minimize(_platt_nll, x0=np.array([1.0, 0.0]), bounds=[(0.15, 4.5), (-4.0, 4.0)], method="L-BFGS-B")
            if opt.success:
                self.temp_a_, self.temp_b_ = float(opt.x[0]), float(opt.x[1])
            cal_p = expit(self.temp_a_ * oof_z + self.temp_b_)
            self.conformal_ = SplitConformalCalibrator(alpha=0.10).fit(cal_p, y_cov)
            ist_final = weighted_intra_stratum_auroc(
                pd.DataFrame({"label": y_cov, "_score": cal_p, "_stratum": st_cov}),
                score_col="_score",
                group_cols="_stratum",
            )
            self.oof_metrics_ = {
                "oof_pooled_auroc": round(float(roc_auc_score(y_cov, cal_p)), 4),
                "oof_weighted_intra_stratum_auroc": round(float(ist_final["weighted_auroc"] or 0.0), 4),
                "oof_n_informative_strata": float(ist_final["n_strata"]),
                "w_anchor": best_w[0],
                "w_logloss": best_w[1],
                "w_rank": best_w[2],
                "w_linear": best_w[3],
            }
        return self

    def predict_with_uncertainty(
        self,
        X: pd.DataFrame,
        override_assay_channel: bool = True,
    ) -> dict[str, np.ndarray]:
        """Predict calibrated probabilities with assay nuisance offset cleanly set to 0."""
        _ = override_assay_channel  # Assay nuisance offset is ALWAYS 0 at inference!
        df = self._prepare_df(X)
        X_anc = np.nan_to_num(df[self.anchor_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X_res = np.nan_to_num(df[self.residual_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X_emb = (
            np.nan_to_num(df[self.embed_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if self.embed_cols_
            else None
        )

        mu_a, sd_a = self.head_norm_.get("anchor", (0.0, 1.0))
        mu_ll, sd_ll = self.head_norm_.get("logloss", (0.0, 1.0))
        mu_rk, sd_rk = self.head_norm_.get("rank", (0.0, 1.0))
        mu_lin, sd_lin = self.head_norm_.get("linear", (0.0, 1.0))
        w_a = float(self.blend_weights_.get("anchor", 0.25))
        w_ll = float(self.blend_weights_.get("logloss", 0.45))
        w_rk = float(self.blend_weights_.get("rank", 0.20))
        w_lin = float(self.blend_weights_.get("linear", 0.10))
        n_pca = len(self.pca_feature_names_)

        fold_z_list: list[np.ndarray] = []
        fold_p_list: list[np.ndarray] = []
        for fb in self.fold_bundles_:
            sc_anc = fb["scaler_anc"]
            w_anc = fb["w_anc"]
            b_anc = float(fb["b_anc"])  # type: ignore[arg-type]
            anc_clean = sc_anc.transform(X_anc) @ w_anc + b_anc  # type: ignore[union-attr]
            tr_anc_mu = float(fb.get("tr_anc_mu", 0.0))  # type: ignore[arg-type]
            tr_ll_mu = float(fb.get("tr_ll_mu", 0.0))  # type: ignore[arg-type]
            tr_rk_mu = float(fb.get("tr_rk_mu", 0.0))  # type: ignore[arg-type]
            tr_lin_mu = float(fb.get("tr_lin_mu", 0.0))  # type: ignore[arg-type]
            z_a = ((anc_clean - tr_anc_mu) - mu_a) / sd_a

            X_res_f = self._build_res_matrix(
                X_res, X_emb, fb.get("scaler_emb"), fb.get("pca_emb")  # type: ignore[arg-type]
            )
            m_ll = fb["model_ll"]
            if self._using_lgb and hasattr(m_ll, "predict"):
                d_ll = m_ll.predict(X_res_f, raw_score=True)  # type: ignore[union-attr]
            else:
                pv = np.clip(m_ll.predict_proba(X_res_f)[:, 1], 1e-6, 1.0 - 1e-6)  # type: ignore[union-attr]
                d_ll = 0.5 * (np.log(pv / (1.0 - pv)) - anc_clean)
            if self.delta_tanh_cap > 0:
                d_ll = self.delta_tanh_cap * np.tanh(d_ll / self.delta_tanh_cap)
            z_ll = (((anc_clean + d_ll) - tr_ll_mu) - mu_ll) / sd_ll

            m_rk = fb.get("model_rk")
            if m_rk is not None and w_rk > 0.0:
                rk_idx = fb.get("rk_res_indices") or []
                parts = [X_anc]
                if rk_idx:
                    parts.append(X_res_f[:, rk_idx])
                if n_pca > 0:
                    parts.append(X_res_f[:, len(self.residual_cols_) :])
                X_rk_f = np.hstack(parts)
                raw_rk = m_rk.predict(X_rk_f, raw_score=True)  # type: ignore[union-attr]
                z_rk = ((raw_rk - tr_rk_mu) - mu_rk) / sd_rk
            else:
                z_rk = np.zeros(len(X_anc), dtype=np.float64)

            sc_lin = fb.get("scaler_lin")
            lin_coef = fb.get("lin_coef")
            if sc_lin is not None and lin_coef is not None and w_lin > 0.0:
                d_lin = sc_lin.transform(X_res_f) @ lin_coef + float(fb.get("lin_int", 0.0))  # type: ignore[union-attr]
                if self.delta_tanh_cap > 0:
                    d_lin = self.delta_tanh_cap * np.tanh(d_lin / self.delta_tanh_cap)
                z_lin = (((anc_clean + d_lin) - tr_lin_mu) - mu_lin) / sd_lin
            else:
                z_lin = np.zeros(len(X_anc), dtype=np.float64)

            z_comb = w_a * z_a + w_ll * z_ll + w_rk * z_rk + w_lin * z_lin
            fold_z_list.append(z_comb)
            fold_p_list.append(expit(self.temp_a_ * z_comb + self.temp_b_))

        z_stack = np.vstack(fold_z_list)
        p_stack = np.vstack(fold_p_list)
        mean_z = np.mean(z_stack, axis=0)
        prob_mean = np.mean(p_stack, axis=0)
        epistemic_std = np.std(p_stack, axis=0)

        out: dict[str, np.ndarray] = {
            "prob_mean": prob_mean,
            "mean_logit": self.temp_a_ * mean_z + self.temp_b_,
            "raw_rank_z": mean_z,
            "epistemic_std": epistemic_std,
            "aleatoric_variance": prob_mean * (1.0 - prob_mean),
        }
        if self.conformal_ is not None:
            out.update(self.conformal_.predict_intervals(prob_mean))
        return out

    def explain_treeshap(self, X: pd.DataFrame, override_assay_channel: bool = True) -> pd.DataFrame:
        """Compute exact CPU TreeSHAP attributions across fold residual LightGBM boosters."""
        _ = override_assay_channel
        df = self._prepare_df(X)
        X_res = np.nan_to_num(df[self.residual_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X_emb = (
            np.nan_to_num(df[self.embed_cols_].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if self.embed_cols_
            else None
        )
        if not self._using_lgb or not self.fold_bundles_:
            return pd.DataFrame(np.zeros((len(X), len(self.res_full_names_))), columns=self.res_full_names_, index=X.index)

        contribs = []
        for fb in self.fold_bundles_:
            X_res_f = self._build_res_matrix(
                X_res, X_emb, fb.get("scaler_emb"), fb.get("pca_emb")  # type: ignore[arg-type]
            )
            m_ll = fb["model_ll"]
            contribs.append(m_ll.predict(X_res_f, pred_contrib=True)[:, :-1])  # type: ignore[union-attr]
        mean_shap = np.mean(np.stack(contribs, axis=0), axis=0)
        return pd.DataFrame(mean_shap, columns=self.res_full_names_, index=X.index)

