"""Zero-leakage splits, hard negatives, blocking debiasing tests, triage metrics, and study reports."""

from .debias_tests import run_hla_only_null_baseline, run_intra_organism_audit, run_permuted_label_shap_audit
from .hard_negatives import sample_presentation_matched_hard_negatives, sample_symmetric_joint_hard_negatives
from .metrics import (
    auprc_with_baseline,
    aurc_risk_coverage,
    brier_score,
    continuous_donor_rk_metrics,
    expected_calibration_error,
    macro_auc_partial,
    precision_at_k,
    stratified_evaluation_report,
    weighted_intra_stratum_auroc,
)
from .splits import ZeroLeakageSplitter, assert_zero_leakage, classify_near_far_band
from .study_report import generate_study_markdown_report

__all__ = [
    "ZeroLeakageSplitter",
    "assert_zero_leakage",
    "auprc_with_baseline",
    "aurc_risk_coverage",
    "brier_score",
    "classify_near_far_band",
    "continuous_donor_rk_metrics",
    "expected_calibration_error",
    "generate_study_markdown_report",
    "macro_auc_partial",
    "precision_at_k",
    "run_hla_only_null_baseline",
    "run_intra_organism_audit",
    "run_permuted_label_shap_audit",
    "sample_presentation_matched_hard_negatives",
    "sample_symmetric_joint_hard_negatives",
    "stratified_evaluation_report",
    "weighted_intra_stratum_auroc",
]
