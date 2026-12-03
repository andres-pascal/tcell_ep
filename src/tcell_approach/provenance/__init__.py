"""HLA canonicalization, HLAEquity telemetry, and cryptographic run manifests."""

from .hla_canon import (
    allele_to_backend_dialect,
    canonicalize_allele,
    check_erap2_sensitivity,
    compute_dual_regional_spc90,
    compute_regional_spc90,
    expand_dq_dp_haplotypes,
    get_allele_expression_stoichiometry,
)
from .manifest import build_run_manifest, save_run_manifest, sha256_file, sha256_text
from .mhc_pseudoseq import (
    ROLE_ANCHOR_AUX,
    ROLE_ANCHOR_PRIMARY,
    ROLE_MUTATED_ANCHOR,
    ROLE_MUTATED_TCR,
    ROLE_PAD,
    ROLE_TCR_FACING,
    build_cd4_aligned_13mer_window,
    build_cd8_structural_roles,
    get_mhc_groove_pseudosequence,
)

__all__ = [
    "ROLE_ANCHOR_AUX",
    "ROLE_ANCHOR_PRIMARY",
    "ROLE_MUTATED_ANCHOR",
    "ROLE_MUTATED_TCR",
    "ROLE_PAD",
    "ROLE_TCR_FACING",
    "allele_to_backend_dialect",
    "build_cd4_aligned_13mer_window",
    "build_cd8_structural_roles",
    "build_run_manifest",
    "canonicalize_allele",
    "check_erap2_sensitivity",
    "compute_dual_regional_spc90",
    "compute_regional_spc90",
    "expand_dq_dp_haplotypes",
    "get_allele_expression_stoichiometry",
    "get_mhc_groove_pseudosequence",
    "save_run_manifest",
    "sha256_file",
    "sha256_text",
]
