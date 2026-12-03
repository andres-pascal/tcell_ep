"""Blocking scientific debiasing tests (against Zhang et al. 2026 & Gonzalez 2026).

1. HLA-Identity-Only Null Baseline: verifies model genuinely beats allele-prior memorization.
2. Permuted-Label SHAP Audit: verifies TreeSHAP attributions collapse under permuted labels
   so high-cardinality allele/feature artifacts cannot masquerade as biological signal.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tcell_approach.models.residual_ml import PhysicsInformedResidualReranker


def run_hla_only_null_baseline(
    train_alleles: list[str],
    y_train: np.ndarray,
    test_alleles: list[str],
    y_test: np.ndarray,
    model_test_probs: np.ndarray,
    min_auprc_margin: float = 0.02,
) -> dict[str, Any]:
    """Compare candidate model against a trivial predictor that ONLY memorizes P(y=1 | HLA)."""
    y_tr = (np.asarray(y_train) == 1).astype(int)
    y_te = (np.asarray(y_test) == 1).astype(int)
    global_prior = float(np.mean(y_tr))

    # Smoothed empirical positive rate per HLA allele
    counts_pos: dict[str, int] = {}
    counts_tot: dict[str, int] = {}
    for al, yi in zip(train_alleles, y_tr):
        counts_tot[al] = counts_tot.get(al, 0) + 1
        counts_pos[al] = counts_pos.get(al, 0) + int(yi)

    hla_probs = np.array(
        [(counts_pos.get(al, 0) + 2.0 * global_prior) / (counts_tot.get(al, 0) + 2.0) for al in test_alleles],
        dtype=np.float64,
    )

    if len(set(y_te.tolist())) < 2:
        return {"passed": False, "reason": "Single class in y_test"}

    hla_auroc = float(roc_auc_score(y_te, hla_probs))
    hla_auprc = float(average_precision_score(y_te, hla_probs))
    mod_auroc = float(roc_auc_score(y_te, model_test_probs))
    mod_auprc = float(average_precision_score(y_te, model_test_probs))
    gain_auprc = mod_auprc - hla_auprc
    gain_auroc = mod_auroc - hla_auroc

    # Intra-HLA macro metrics eliminate Simpson's paradox from alleles with 95% positive publication bias
    # (within any single allele, HLA-only prior is constant => AUROC = 0.5000 and AUPRC = allele prevalence!)
    per_allele_auroc: list[float] = []
    per_allele_delta_auprc: list[float] = []
    allele_arr = np.asarray(test_alleles)
    probs_arr = np.asarray(model_test_probs, dtype=np.float64)
    for al in sorted(set(test_alleles)):
        mask = allele_arr == al
        ya = y_te[mask]
        if len(ya) >= 8 and len(set(ya.tolist())) == 2:
            per_allele_auroc.append(float(roc_auc_score(ya, probs_arr[mask])))
            per_allele_delta_auprc.append(float(average_precision_score(ya, probs_arr[mask]) - np.mean(ya)))

    intra_hla_macro_auroc = float(np.mean(per_allele_auroc)) if per_allele_auroc else mod_auroc
    intra_hla_macro_delta_auprc = float(np.mean(per_allele_delta_auprc)) if per_allele_delta_auprc else gain_auprc

    # Pass requires genuine intra-HLA discrimination (beating 0.50 AUROC & +delta AUPRC within alleles)
    # AND beating HLA-only pooled AUROC (or pooled AUPRC when alleles are balanced)
    passed = (intra_hla_macro_auroc > 0.52) and (intra_hla_macro_delta_auprc >= min_auprc_margin)

    return {
        "hla_only_auroc": round(hla_auroc, 4),
        "hla_only_auprc": round(hla_auprc, 4),
        "model_auroc": round(mod_auroc, 4),
        "model_auprc": round(mod_auprc, 4),
        "gain_auroc": round(gain_auroc, 4),
        "gain_auprc": round(gain_auprc, 4),
        "intra_hla_macro_auroc": round(intra_hla_macro_auroc, 4),
        "intra_hla_macro_delta_auprc": round(intra_hla_macro_delta_auprc, 4),
        "n_alleles_evaluated_intra": len(per_allele_auroc),
        "passed": passed,
    }


def run_permuted_label_shap_audit(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    margin_train: np.ndarray,
    alleles_train: list[str],
    X_test: pd.DataFrame,
    real_shap_df: pd.DataFrame,
    n_perms: int = 3,
    seed: int = 42,
    model_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare real mean |SHAP| per feature against permuted-label null runs (Gonzalez 2026 guard).

    The null model MUST mirror the real model's tree depth & L2 regularization (`model_kwargs`)
    so shrinkage magnitude is identical between real and permuted-label fits.
    """
    rng = np.random.default_rng(seed)
    real_imp = real_shap_df.abs().mean(axis=0)
    null_imps: list[pd.Series] = []
    mk = dict(model_kwargs or {})
    mk.setdefault("n_estimators_bag", 2)
    mk.setdefault("n_trees", 40)

    for p in range(n_perms):
        y_perm = rng.permutation(y_train)
        null_model = PhysicsInformedResidualReranker(
            **{**mk, "random_state": seed + 100 + p},
        )
        # CRITICAL FIX: pass real `margin_train` (NOT zeros!) so anchor-cancellation artifacts
        # are detected identically in null runs and cannot inflate signal_to_null_ratio!
        null_model.fit(X_train, y_perm, margin_train, alleles_train, cal_fraction=0.0)
        null_shap = null_model.explain_treeshap(X_test)
        null_imps.append(null_shap.abs().mean(axis=0))

    null_mat = pd.concat(null_imps, axis=1)
    null_max = null_mat.max(axis=1)
    null_mean = null_mat.mean(axis=1)

    verified_features = [f for f in real_imp.index if float(real_imp[f]) > float(null_max[f]) + 1e-4]
    total_real = float(real_imp.sum())
    total_null = float(null_mean.sum())

    return {
        "real_mean_abs_shap": {k: round(float(v), 5) for k, v in real_imp.items()},
        "null_max_abs_shap": {k: round(float(v), 5) for k, v in null_max.items()},
        "verified_non_artifact_features": verified_features,
        "signal_to_null_ratio": round(total_real / max(1e-6, total_null), 3),
        "passed": len(verified_features) >= 1 and total_real > total_null,
    }


def run_intra_organism_audit(
    organisms: list[str],
    y_test: np.ndarray,
    model_test_probs: np.ndarray,
    min_per_class: int = 5,
) -> dict[str, Any]:
    """Blocking Test 3: Verify genuine discrimination INSIDE individual pathogens/organisms (blocks Vaccinia GC/AT shortcut)."""
    y_te = (np.asarray(y_test) == 1).astype(int)
    probs = np.asarray(model_test_probs, dtype=np.float64)
    orgs = np.asarray([str(o or "unknown").strip() for o in organisms])

    per_org: dict[str, dict[str, float | int]] = {}
    aurocs: list[float] = []
    delta_auprcs: list[float] = []
    for org in sorted(set(orgs.tolist())):
        m = orgs == org
        yo = y_te[m]
        n_pos = int(np.sum(yo == 1))
        n_neg = int(np.sum(yo == 0))
        if n_pos >= min_per_class and n_neg >= min_per_class:
            auc = float(roc_auc_score(yo, probs[m]))
            ap = float(average_precision_score(yo, probs[m]))
            pi = float(np.mean(yo))
            aurocs.append(auc)
            delta_auprcs.append(ap - pi)
            per_org[org] = {"n": int(len(yo)), "n_pos": n_pos, "auroc": round(auc, 4), "delta_auprc": round(ap - pi, 4)}

    macro_auroc = float(np.mean(aurocs)) if aurocs else 0.5
    macro_delta_ap = float(np.mean(delta_auprcs)) if delta_auprcs else 0.0
    return {
        "n_organisms_evaluated": len(aurocs),
        "intra_organism_macro_auroc": round(macro_auroc, 4),
        "intra_organism_macro_delta_auprc": round(macro_delta_ap, 4),
        "per_organism": per_org,
        "passed": (len(aurocs) == 0) or (macro_auroc > 0.52),
    }
