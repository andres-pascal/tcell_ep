"""Shared CPU self-tolerance, TCR-facing masking, JanusMatrix-like search, WT reconstruction, and foreignness engine."""

from .index_search import SelfToleranceIndex, SelfToleranceMatch, ZCAWhitener
from .metrics import (
    compute_foreignness_score,
    compute_relative_hydrophobicity_delta,
    compute_stratified_dai,
    koncz_inverted_u_score,
)
from .repertoire_atlas import (
    CD4RepertoireEcologyAtlas,
    RepertoireEcologyResult,
    allele_to_supertype_weights,
    compute_core_supertype_mask,
)
from .self_peptidome import (
    HUMAN_IGG_TREGITOPE_MOTIFS,
    SelfPeptideEntry,
    build_default_self_peptidome,
    detect_human_igg_tregitope,
    load_real_or_default_self_peptidome,
    load_self_peptidome_table,
)
from .tcr_masking import (
    AA_PHYSICOCHEMICAL,
    extract_cd4_tcr_face,
    extract_cd8_tcr_face,
    tcr_facing_similarity,
)
from .wt_reconstructor import (
    HumanProteomeWTReconstructor,
    WTMatchResult,
    get_default_wt_reconstructor,
)

__all__ = [
    "AA_PHYSICOCHEMICAL",
    "CD4RepertoireEcologyAtlas",
    "HUMAN_IGG_TREGITOPE_MOTIFS",
    "HumanProteomeWTReconstructor",
    "RepertoireEcologyResult",
    "SelfPeptideEntry",
    "SelfToleranceIndex",
    "SelfToleranceMatch",
    "WTMatchResult",
    "ZCAWhitener",
    "allele_to_backend_dialect",
    "build_default_self_peptidome",
    "compute_core_supertype_mask",
    "compute_foreignness_score",
    "compute_relative_hydrophobicity_delta",
    "compute_stratified_dai",
    "detect_human_igg_tregitope",
    "extract_cd4_tcr_face",
    "extract_cd8_tcr_face",
    "get_default_wt_reconstructor",
    "koncz_inverted_u_score",
    "load_real_or_default_self_peptidome",
    "load_self_peptidome_table",
    "tcr_facing_similarity",
]
