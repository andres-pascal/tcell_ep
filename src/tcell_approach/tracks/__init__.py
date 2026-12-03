"""Dual-track CD8+ (MHC-I), CD4+ (MHC-II), and cross-track cDC1 cooperation engines."""

from .dual_engine import (
    DualTrackCoupler,
    DualTrackImmunogenicityEngine,
    apply_stage2_bundle_inplace,
    compute_cd4_bystander_treg_suppression,
    compute_cd4_helper_potency,
    resolve_antigen_link_key,
)

__all__ = [
    "DualTrackCoupler",
    "DualTrackImmunogenicityEngine",
    "apply_stage2_bundle_inplace",
    "compute_cd4_bystander_treg_suppression",
    "compute_cd4_helper_potency",
    "resolve_antigen_link_key",
]
