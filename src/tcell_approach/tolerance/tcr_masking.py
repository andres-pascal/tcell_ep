"""TCR-facing vs anchor-masked sequence projections and physicochemical similarity kernels.

Design principles (hardened):
- CD8+ (8-14mers): native multi-length partitioning into terminal anchors vs central bulge
  (never destructively truncating 10-14mers into pseudo-9mers).
- CD4+ (core 9-mer + PFRs): projects strictly onto TCR-facing core residues (P2, P3, P5, P7, P8)
  plus active flanking residues (P-2, P-1, P10, P11), respecting C->N inverted orientation.
- Uses BLOSUM62/physicochemical positioned vectors rather than raw frozen pLMs on short peptides.
"""

from __future__ import annotations

import numpy as np

# Normalized physicochemical descriptors per canonical AA:
# [kyte_doolittle_hydrophobicity, aromaticity_bulk, net_charge, volume_norm, polarity_norm]
AA_PHYSICOCHEMICAL: dict[str, tuple[float, float, float, float, float]] = {
    "A": (0.40, 0.00, 0.0, 0.20, 0.30),
    "R": (-1.00, 0.15, 1.0, 0.78, 0.90),
    "N": (-0.78, 0.00, 0.0, 0.42, 0.95),
    "D": (-0.78, 0.00, -1.0, 0.38, 1.00),
    "C": (0.56, 0.00, 0.0, 0.35, 0.15),
    "Q": (-0.78, 0.00, 0.0, 0.56, 0.88),
    "E": (-0.78, 0.00, -1.0, 0.54, 0.98),
    "G": (-0.09, 0.00, 0.0, 0.05, 0.40),
    "H": (-0.71, 0.65, 0.5, 0.62, 0.82),
    "I": (1.00, 0.35, 0.0, 0.66, 0.05),
    "L": (0.84, 0.35, 0.0, 0.66, 0.05),
    "K": (-0.87, 0.00, 1.0, 0.68, 0.92),
    "M": (0.42, 0.25, 0.0, 0.64, 0.18),
    "F": (0.62, 1.00, 0.0, 0.82, 0.05),
    "P": (-0.36, 0.00, 0.0, 0.36, 0.32),
    "S": (-0.18, 0.00, 0.0, 0.22, 0.65),
    "T": (-0.16, 0.00, 0.0, 0.36, 0.60),
    "W": (-0.20, 1.00, 0.0, 1.00, 0.12),
    "Y": (-0.29, 0.95, 0.0, 0.85, 0.30),
    "V": (0.93, 0.25, 0.0, 0.52, 0.10),
}

# Allele-specific auxiliary anchor indices (0-based) for CD8+ beyond primary P2 (idx 1) and P_omega (idx L-1)
CD8_AUX_ANCHORS: dict[str, set[int]] = {
    "HLA-B*08:01": {2, 4},
    "HLA-A*01:01": {2},
    "HLA-B*07:02": {0, 2},
    "HLA-B*35:01": {0},
    "HLA-A*03:01": {2},
    "HLA-A*11:01": {2},
    "HLA-B*44:02": {2},
    "HLA-B*44:03": {2},
}

# Standard BLOSUM62 symmetric matrix (order: A R N D C Q E G H I L K M F P S T W Y V)
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_RAW = np.array(
    [
        [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
        [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
        [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
        [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
        [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
        [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
        [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
        [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
        [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
        [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
        [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
        [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
        [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
        [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
        [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
        [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
        [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
        [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
        [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
        [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
    ],
    dtype=np.float64,
)

# Zero-centered physicochemical + positive-truncated BLOSUM62 similarity matrix in [0, 1].
# Fixes the non-negative cosine floor (0.53 -> ~0.12 for unrelated AA pairs) so random peptides
# no longer trigger false Treg/self-similarity penalties!
_AA_LIST = list(_BLOSUM62_ORDER)
_AA_IDX: dict[str, int] = {a: i for i, a in enumerate(_AA_LIST)}
_PHYS_MAT = np.array([AA_PHYSICOCHEMICAL[a] for a in _AA_LIST], dtype=np.float64)
_PHYS_Z = (_PHYS_MAT - _PHYS_MAT.mean(axis=0, keepdims=True)) / (_PHYS_MAT.std(axis=0, keepdims=True) + 1e-8)
_PHYS_Z_UNIT = _PHYS_Z / (np.linalg.norm(_PHYS_Z, axis=1, keepdims=True) + 1e-8)
_PHYS_COS_POS = np.clip(_PHYS_Z_UNIT @ _PHYS_Z_UNIT.T, 0.0, 1.0)

_B62_DIAG = np.sqrt(np.diag(_BLOSUM62_RAW))
_B62_NORM = np.clip(_BLOSUM62_RAW / np.outer(_B62_DIAG, _B62_DIAG), 0.0, 1.0)

# Blend: exact identity = 1.0; conservative substitution (I/L, F/Y, D/E, K/R) ~ 0.55-0.78; unrelated ~ 0.0-0.15
_AA_SIM_MATRIX = (0.55 * _B62_NORM + 0.45 * _PHYS_COS_POS).astype(np.float32)
np.fill_diagonal(_AA_SIM_MATRIX, 1.0)
# Extra row/col index 20 for unknown/non-standard characters (similarity = 0.0)
_AA_SIM_MATRIX_PADDED = np.zeros((21, 21), dtype=np.float32)
_AA_SIM_MATRIX_PADDED[:20, :20] = _AA_SIM_MATRIX
_AA_PAIR_SIM: dict[tuple[str, str], float] = {
    (a, b): float(_AA_SIM_MATRIX[i, j])
    for i, a in enumerate(_AA_LIST)
    for j, b in enumerate(_AA_LIST)
}


def encode_face_indices(seq: str) -> np.ndarray:
    """Encode an amino acid motif into uint8 indices into `_AA_SIM_MATRIX_PADDED`."""
    return np.fromiter((_AA_IDX.get(c, 20) for c in seq.upper()), dtype=np.uint8, count=len(seq))


def aa_similarity(a: str, b: str) -> float:
    """Immunological substitution similarity in [0, 1] combining identity and physicochemical alignment."""
    return _AA_PAIR_SIM.get((a, b), _AA_PAIR_SIM.get((a.upper(), b.upper()), 0.0))


def extract_cd8_tcr_face(peptide: str, canonical_allele: str = "") -> tuple[str, list[float]]:
    """Extract TCR-facing central bulge residues (P4..P(Omega-1)) and continuous exposure weights.

    Preserves native 8-14mer bulge geometry instead of truncating to 9-mer.
    """
    pep = peptide.strip().upper()
    L = len(pep)
    if L < 5:
        return pep, [1.0] * L
    aux = CD8_AUX_ANCHORS.get(canonical_allele, set())
    # Primary anchors: P2 (idx 1) and P_omega (idx L-1). Secondary terminal contacts: P1 (0), P3 (2).
    tcr_chars: list[str] = []
    weights: list[float] = []
    for i in range(3, L - 1):
        if i in aux:
            continue
        tcr_chars.append(pep[i])
        # Higher exposure weight near apex of central bulge
        center = (3 + (L - 2)) / 2.0
        dist_from_center = abs(i - center) / max(1.0, (L - 4) / 2.0)
        weights.append(round(1.0 - 0.25 * dist_from_center, 3))
    if not tcr_chars:
        return pep[2:-1], [1.0] * max(1, L - 3)
    return "".join(tcr_chars), weights


def extract_cd4_tcr_face(
    core_9mer: str,
    pfr_n: str = "",
    pfr_c: str = "",
    orientation: int = 1,
) -> tuple[str, str, str]:
    """Extract the 5 TCR-facing core residues (P2, P3, P5, P7, P8) and active flanking residues.

    For C->N inverted binding (orientation == -1), core_9mer is already aligned P1..P9 in groove order;
    flanking residues P-2..P-1 and P10..P11 are ordered relative to groove orientation.
    """
    core = core_9mer.strip().upper()
    if len(core) != 9:
        raise ValueError(f"MHC-II binding core must be 9 aa, got '{core}' ({len(core)} aa).")
    # 0-based indices for P2, P3, P5, P7, P8 -> 1, 2, 4, 6, 7
    tcr_5mer = f"{core[1]}{core[2]}{core[4]}{core[6]}{core[7]}"
    if orientation == 1:
        active_n = pfr_n.strip().upper()[-2:]
        active_c = pfr_c.strip().upper()[:2]
    else:
        # In C->N inverted binding, genomic C-flank lies near groove P1 (N-side of groove) and N-flank near P9
        active_n = pfr_c.strip().upper()[:2][::-1]
        active_c = pfr_n.strip().upper()[-2:][::-1]
    return tcr_5mer, active_n, active_c


def tcr_facing_similarity(
    face_a: str,
    face_b: str,
    weights_a: list[float] | None = None,
) -> float:
    """Compute weighted TCR-facing similarity in [0, 1], supporting modest length differences (bulges)."""
    a = face_a.strip().upper()
    b = face_b.strip().upper()
    if not a or not b:
        return 0.0
    if len(a) == len(b):
        w = weights_a if (weights_a and len(weights_a) == len(a)) else [1.0] * len(a)
        num = sum(wi * aa_similarity(ca, cb) for wi, ca, cb in zip(w, a, b))
        den = sum(w) + 1e-8
        return float(num / den)

    # Align central bulge apex when lengths differ by 1-2 aa (penalizing length mismatch mildly)
    short, long = (a, b) if len(a) < len(b) else (b, a)
    diff = len(long) - len(short)
    best = 0.0
    for shift in range(diff + 1):
        sub = long[shift : shift + len(short)]
        sc = sum(aa_similarity(ca, cb) for ca, cb in zip(short, sub)) / len(short)
        if sc > best:
            best = sc
    length_penalty = max(0.5, 1.0 - 0.12 * diff)
    return float(best * length_penalty)
