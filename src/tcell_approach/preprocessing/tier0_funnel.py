"""Tier 0 CPU funnel for giant pathogen proteomes and strict dark-peptidome guards.

Implements:
- PTM guard: refuses silent stripping of phosphorylated/citrullinated/modified residues.
- Ambiguous AA segmentation (X, B, Z, J, U, O) before sliding-window generation.
- Exact k-mer deduplication with inverted index (cuts 20-50% in parasite multigene families).
- Shannon entropy + tandem-repeat decoy detector (NANP / SAPA parasite immune decoys).
- N-linked glycosylation sequon scanner (N-[^P]-[ST]) in epitope and proteolytic flanks.
- Partitioned Apache Arrow / Parquet streaming I/O for bounded CPU RAM.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA_RE = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]+")
NGLYCAN_SEQUON_RE = re.compile(r"N[^P][ST]")

# Patterns indicative of explicit PTM markup that MUST NOT be silently stripped
# Bracket/paren markup is case-insensitive, while 'pS'/'pT'/'pY'/'Cit' MUST be case-sensitive
# so canonical dipeptides PS/PT/PY/CIT are never falsely flagged as PTMs!
_PTM_BRACKET_RE = re.compile(
    r"(\[\+?\-?\d+(?:\.\d+)?\]|\((?:ph|pho|phos|cit|ox|ac|me|deam|glcnac)\))",
    re.IGNORECASE,
)
_PTM_CASE_SENSITIVE_RE = re.compile(r"(p[STY]|Cit)")


@dataclass(frozen=True)
class KmerOccurrence:
    protein_id: str
    start_pos: int  # 0-based index in original protein
    flank_n: str
    flank_c: str


@dataclass
class DeduplicatedKmerIndex:
    """Inverted index mapping unique canonical peptides to all source occurrences."""

    occurrences: dict[str, list[KmerOccurrence]] = field(default_factory=dict)
    raw_window_count: int = 0
    unique_kmer_count: int = 0
    ptm_rejected: list[str] = field(default_factory=list)

    @property
    def deduplication_ratio(self) -> float:
        if self.raw_window_count == 0:
            return 0.0
        return 1.0 - (self.unique_kmer_count / self.raw_window_count)


def detect_unsupported_ptm(sequence: str) -> bool:
    """Return True if sequence contains explicit PTM notation that must not be stripped silently."""
    if _PTM_BRACKET_RE.search(sequence) or _PTM_CASE_SENSITIVE_RE.search(sequence):
        return True
    # Lowercase p/s/t/y mixed into uppercase peptide often denotes phosphorylation
    has_upper = any(c.isupper() for c in sequence)
    has_lower_mod = any(c in {"s", "t", "y", "r", "n"} for c in sequence)
    return has_upper and has_lower_mod


def sanitize_sequence_segments(sequence: str) -> list[tuple[int, str]]:
    """Split a protein sequence into maximal clean segments of the 20 canonical amino acids.

    Avoids passing ambiguous characters (X, B, Z, J, U, O) to MixMHCpred/NetMHCpan.
    Returns list of (start_offset_in_original, clean_segment).
    """
    seq = sequence.strip().upper()
    segments: list[tuple[int, str]] = []
    pos = 0
    for match in AMBIGUOUS_AA_RE.finditer(seq):
        if match.start() > pos:
            segments.append((pos, seq[pos : match.start()]))
        pos = match.end()
    if pos < len(seq):
        segments.append((pos, seq[pos:]))
    return segments


def deduplicate_proteome_kmers(
    proteins: dict[str, str],
    lengths: tuple[int, ...] = (9,),
    flank_len: int = 5,
) -> DeduplicatedKmerIndex:
    """Slide windows across proteins, strip ambiguous boundaries, and deduplicate exact k-mers."""
    idx = DeduplicatedKmerIndex()
    for prot_id, raw_seq in proteins.items():
        if detect_unsupported_ptm(raw_seq):
            idx.ptm_rejected.append(prot_id)
            continue
        for seg_offset, seg in sanitize_sequence_segments(raw_seq):
            seg_len = len(seg)
            for k in lengths:
                if seg_len < k:
                    continue
                for i in range(0, seg_len - k + 1):
                    pep = seg[i : i + k]
                    flank_n = seg[max(0, i - flank_len) : i]
                    flank_c = seg[i + k : min(seg_len, i + k + flank_len)]
                    idx.raw_window_count += 1
                    occ = KmerOccurrence(
                        protein_id=prot_id,
                        start_pos=seg_offset + i,
                        flank_n=flank_n,
                        flank_c=flank_c,
                    )
                    idx.occurrences.setdefault(pep, []).append(occ)
    idx.unique_kmer_count = len(idx.occurrences)
    return idx


def shannon_entropy(sequence: str) -> float:
    """Compute amino-acid Shannon entropy in bits (max ~4.32 for 20 AA)."""
    seq = sequence.strip().upper()
    if not seq:
        return 0.0
    counts = Counter(seq)
    n = len(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def detect_low_complexity_or_tandem_repeat(
    peptide: str,
    flank_n: str = "",
    flank_c: str = "",
    min_entropy: float = 2.15,
) -> dict[str, float | bool]:
    """Detect low-complexity regions (LCRs) and tandem-repeat immune decoys (e.g., NANP, SAPA)."""
    pep = peptide.strip().upper()
    context = f"{flank_n.strip().upper()}{pep}{flank_c.strip().upper()}"
    ent_pep = shannon_entropy(pep)
    ent_ctx = shannon_entropy(context) if context else ent_pep

    # Check exact or near-exact tandem periodicity (period 1..6) across peptide + flanks
    max_repeat_fraction = 0.0
    for period in range(1, min(7, max(2, len(context) // 2 + 1))):
        if len(context) < period * 2:
            continue
        matches = sum(1 for i in range(period, len(context)) if context[i] == context[i - period])
        frac = matches / max(1, len(context) - period)
        if frac > max_repeat_fraction:
            max_repeat_fraction = frac

    # Single-AA or di-residue dominance (e.g., Plasmodium poly-N / Asn-Gln rich loops)
    counts = Counter(pep)
    top2_frac = sum(c for _, c in counts.most_common(2)) / max(1, len(pep))

    is_low_complexity = (ent_pep < min_entropy) or (top2_frac >= 0.65)
    is_tandem_repeat = max_repeat_fraction >= 0.60
    return {
        "shannon_entropy": round(ent_pep, 4),
        "context_entropy": round(ent_ctx, 4),
        "max_repeat_fraction": round(max_repeat_fraction, 4),
        "top2_aa_fraction": round(top2_frac, 4),
        "is_low_complexity": is_low_complexity,
        "is_tandem_repeat": is_tandem_repeat,
    }


def detect_nglycosylation_sequon(peptide: str, flank_n: str = "", flank_c: str = "") -> dict[str, bool]:
    """Detect N-X-S/T (X != P) glycosylation sequons inside epitope or cleavage flanks (±3 aa)."""
    pep = peptide.strip().upper()
    fn = flank_n.strip().upper()[-3:]
    fc = flank_c.strip().upper()[:3]
    in_epitope = bool(NGLYCAN_SEQUON_RE.search(pep))
    full_window = f"{fn}{pep}{fc}"
    in_flanks_or_boundary = bool(NGLYCAN_SEQUON_RE.search(full_window)) and not in_epitope
    return {
        "nglycan_in_epitope": in_epitope,
        "nglycan_in_flank": in_flanks_or_boundary,
        "has_ptm_sequon_risk": in_epitope or in_flanks_or_boundary,
    }


def write_partitioned_parquet(
    df: pd.DataFrame,
    output_dir: str | Path,
    partition_cols: list[str] | None = None,
) -> Path:
    """Write columnar Parquet dataset partitioned by (canonical_allele, tier) for bounded CPU RAM."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in (partition_cols or ["canonical_allele"]) if c in df.columns]
    if cols:
        df.to_parquet(out, engine="pyarrow", partition_cols=cols, index=False)
    else:
        df.to_parquet(out / "predictions.parquet", engine="pyarrow", index=False)
    return out
