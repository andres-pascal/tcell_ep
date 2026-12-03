"""Calibrated mechanistic cascade, physics-informed residual ML, PU-learning, and conformal UQ."""

from .conformal import SplitConformalCalibrator
from .consensus import combine_orthogonal_scores
from .mechanistic import (
    apply_bayes_prior_shift,
    cd4_presentation_density,
    compute_epistemic_uncertainty,
    gamma_poisson_recruitment,
    presentation_rank_to_prob,
    presentation_rank_to_prob_v6_cd4,
    presentation_rank_to_prob_v6_cd8,
    presentation_rank_to_prob_v7_cd4,
    presentation_rank_to_prob_v7_cd8,
    resolve_target_prior_prevalence,
    score_mechanistic_cd4,
    score_mechanistic_cd8,
)
from .memory_fate import (
    MemoryFateModel,
    compute_dc_transit_kinetic_integral,
    compute_dual_proteasome_concordance,
    compute_gc_tfh_memory_score,
    compute_polyclonal_contraction_survival,
    compute_structural_escape_and_persistence,
)
from .neural_crossattn import (
    V7_CD4_ANCHOR_COLS,
    V7_CD4_PHYS_COLS,
    V7_CD8_ANCHOR_COLS,
    V7_CD8_PHYS_COLS,
    V7CrossAttentionClient,
)
from .pu_learning import (
    ASSAY_SENSITIVITY,
    NNPUWatchdogResult,
    beta_binomial_response_fraction,
    compute_intra_hla_debias_weights,
    compute_noisy_negative_weights,
    compute_organism_cap_weights,
    evaluate_nnpu_risk_with_watchdog,
    nnpu_pi_sensitivity_sweep,
)
from .residual_ml import (
    PhysicsInformedResidualReranker,
    V6HybridReranker,
    compute_v6_beta_binomial_targets_and_weights,
)

__all__ = [
    "ASSAY_SENSITIVITY",
    "MemoryFateModel",
    "NNPUWatchdogResult",
    "PhysicsInformedResidualReranker",
    "SplitConformalCalibrator",
    "V6HybridReranker",
    "V7CrossAttentionClient",
    "V7_CD4_ANCHOR_COLS",
    "V7_CD4_PHYS_COLS",
    "V7_CD8_ANCHOR_COLS",
    "V7_CD8_PHYS_COLS",
    "apply_bayes_prior_shift",
    "beta_binomial_response_fraction",
    "cd4_presentation_density",
    "combine_orthogonal_scores",
    "compute_dc_transit_kinetic_integral",
    "compute_dual_proteasome_concordance",
    "compute_epistemic_uncertainty",
    "compute_gc_tfh_memory_score",
    "compute_intra_hla_debias_weights",
    "compute_noisy_negative_weights",
    "compute_organism_cap_weights",
    "compute_polyclonal_contraction_survival",
    "compute_structural_escape_and_persistence",
    "compute_v6_beta_binomial_targets_and_weights",
    "evaluate_nnpu_risk_with_watchdog",
    "gamma_poisson_recruitment",
    "nnpu_pi_sensitivity_sweep",
    "presentation_rank_to_prob",
    "presentation_rank_to_prob_v6_cd4",
    "presentation_rank_to_prob_v6_cd8",
    "presentation_rank_to_prob_v7_cd4",
    "presentation_rank_to_prob_v7_cd8",
    "resolve_target_prior_prevalence",
    "score_mechanistic_cd4",
    "score_mechanistic_cd8",
]
