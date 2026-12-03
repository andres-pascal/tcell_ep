"""Tier 0 CPU preprocessing: sanitization, exact k-mer dedup, PTM guard, LCR/repeat & sequon scanners."""

from .protein_hydrator import (
    compute_antigen_boltzmann_competition,
    hydrate_candidates_from_proteome,
)
from .tier0_funnel import (
    DeduplicatedKmerIndex,
    KmerOccurrence,
    deduplicate_proteome_kmers,
    detect_low_complexity_or_tandem_repeat,
    detect_nglycosylation_sequon,
    detect_unsupported_ptm,
    sanitize_sequence_segments,
    shannon_entropy,
    write_partitioned_parquet,
)

__all__ = [
    "DeduplicatedKmerIndex",
    "KmerOccurrence",
    "compute_antigen_boltzmann_competition",
    "deduplicate_proteome_kmers",
    "detect_low_complexity_or_tandem_repeat",
    "detect_nglycosylation_sequon",
    "detect_unsupported_ptm",
    "hydrate_candidates_from_proteome",
    "sanitize_sequence_segments",
    "shannon_entropy",
    "write_partitioned_parquet",
]
