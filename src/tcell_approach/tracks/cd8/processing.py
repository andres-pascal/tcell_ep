"""CD8+ intracellular processing: proteasome/immunoproteasome, Peters SMM-TAP, ERAP1 molecular ruler, direct vs cross-priming."""

from __future__ import annotations

import math

from tcell_approach.adapters.opensource import PepsickleAdapter
from tcell_approach.provenance import check_erap2_sensitivity
from tcell_approach.schemas import PeptideCandidate

_PEPSICKLE = PepsickleAdapter()

# Published Peters et al. (2003, J Immunol) SMM-TAP affinity matrix (higher = stronger TAP transport; negated log10 IC50 weights)
# Positions: P1 (N-term), P2, P3, and P_omega (C-term)
_SMM_TAP_P1: dict[str, float] = {
    "A": 0.10, "C": -0.10, "D": -0.55, "E": -0.45, "F": 0.25, "G": -0.20, "H": 0.05, "I": 0.10,
    "K": 0.35, "L": 0.15, "M": 0.15, "N": 0.15, "P": -0.35, "Q": 0.10, "R": 0.45, "S": 0.05,
    "T": 0.05, "V": 0.10, "W": 0.20, "Y": 0.20,
}
_SMM_TAP_P2: dict[str, float] = {
    "A": 0.05, "C": 0.00, "D": -0.40, "E": -0.35, "F": 0.20, "G": -0.15, "H": 0.05, "I": 0.15,
    "K": 0.10, "L": 0.15, "M": 0.15, "N": 0.05, "P": -0.95, "Q": 0.05, "R": 0.15, "S": 0.00,
    "T": 0.05, "V": 0.15, "W": 0.15, "Y": 0.20,
}
_SMM_TAP_P3: dict[str, float] = {
    "A": 0.05, "C": 0.00, "D": -0.35, "E": -0.30, "F": 0.30, "G": -0.15, "H": 0.10, "I": 0.15,
    "K": 0.05, "L": 0.15, "M": 0.15, "N": -0.05, "P": -0.45, "Q": 0.00, "R": 0.10, "S": 0.00,
    "T": 0.00, "V": 0.10, "W": 0.35, "Y": 0.35,
}
_SMM_TAP_C: dict[str, float] = {
    "A": -0.10, "C": -0.05, "D": -0.65, "E": -0.60, "F": 0.55, "G": -0.45, "H": 0.10, "I": 0.20,
    "K": 0.40, "L": 0.35, "M": 0.25, "N": -0.25, "P": -0.65, "Q": -0.15, "R": 0.45, "S": -0.20,
    "T": -0.15, "V": 0.15, "W": 0.55, "Y": 0.60,
}

# ERAP1 P1 susceptibility (Hearn/York/Stratikos: hydrophobic/basic trimmed rapidly; acidic/Pro resisted)
_ERAP1_FAST_P1 = set("LMFYWKRIAV")
_ERAP1_SLOW_P1 = set("DEP")


def _score_smm_tap(pep: str, allow_precursor_p2_pro_rescue: bool = False) -> float:
    if len(pep) < 4:
        return 0.5
    p2_w = 0.05 if (allow_precursor_p2_pro_rescue and pep[1] == "P") else _SMM_TAP_P2.get(pep[1], 0.0)
    raw = (
        0.22 * _SMM_TAP_P1.get(pep[0], 0.0)
        + 0.26 * p2_w
        + 0.22 * _SMM_TAP_P3.get(pep[2], 0.0)
        + 0.30 * _SMM_TAP_C.get(pep[-1], 0.0)
    )
    # Length moderation: TAP prefers 8-12mers (extended precursors still transported up to ~16 aa)
    len_mod = -0.06 * max(0, len(pep) - 12)
    return round(1.0 / (1.0 + math.exp(-3.2 * (raw + len_mod + 0.08))), 4)


_INVALID_FLANK_SENTINELS = frozenset({"", "UNKNOWN", "NONE", "NA", "N/A", "NULL", "NAN", "-", "."})
_VALID_FLANK_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def clean_flank_sequence(raw: str | None) -> str:
    """Return canonical uppercase AA flank string, or '' for whitespace / sentinel / non-AA placeholders."""
    s = str(raw or "").strip().upper()
    if s in _INVALID_FLANK_SENTINELS:
        return ""
    if not all(ch in _VALID_FLANK_AA for ch in s):
        return ""
    return s


def compute_cd8_processing_features(
    cand: PeptideCandidate,
    backbone_processing_score: float | None = None,
    prefer_immunoproteasome: bool = True,
    v6_precursor_tap: bool = False,
) -> dict[str, float | bool]:
    """Compute biophysical CD8+ antigen processing & supply features on CPU."""
    pep = cand.peptide.strip().upper()
    flank_n = clean_flank_sequence(cand.flank_n)
    flank_c = clean_flank_sequence(cand.flank_c)
    has_flanks = bool(flank_n or flank_c)

    # 1. C-terminal proteasome / immunoproteasome cleavage + internal destructive cleavage check
    if backbone_processing_score is not None:
        cleav_score = float(backbone_processing_score)
    else:
        raw_clv = _PEPSICKLE.score_cleavage(pep, flank_c, immunoproteasome=prefer_immunoproteasome)
        # Attenuate pure C-term anchor proxy toward neutral 0.55 when C-flank is absent
        cleav_score = raw_clv if flank_c else (0.55 + 0.35 * (raw_clv - 0.55))

    # Internal destructive proteasomal cleavage inside pep[1:-2] (shreds epitope before TAP transport)
    if len(pep) >= 6:
        int_scores = [
            _PEPSICKLE.score_cleavage(pep[: i + 1], pep[i + 1 : i + 5], immunoproteasome=prefer_immunoproteasome)
            for i in range(2, len(pep) - 2)
        ]
        max_internal_cleavage = max(int_scores) if int_scores else 0.3
    else:
        max_internal_cleavage = 0.3
    internal_survival = max(0.15, min(1.0, 1.0 - 0.45 * max(0.0, max_internal_cleavage - 0.55)))

    # 2. Peters et al. (2003) SMM-TAP transport score (quantitative 20x4 matrix)
    # v6.0 BIOPHYSICS FIX: Mature HLA-B*07/35/51/53 epitopes with P2=Pro are transported as N-extended
    # precursors into the ER and trimmed by ERAP1 up to the X-Pro stop signal (Neefjes/York).
    # Scoring bare mature P2=Pro with -0.95 falsely crushed HLA-B*07 supertype positives!
    if v6_precursor_tap and len(pep) >= 4 and pep[1] == "P":
        if flank_n:
            precursors = [flank_n[-k:] + pep for k in (1, 2, 3) if len(flank_n) >= k]
            tap_score = max([_score_smm_tap(pr, allow_precursor_p2_pro_rescue=False) for pr in precursors] + [_score_smm_tap(pep, allow_precursor_p2_pro_rescue=True)])
        else:
            tap_score = _score_smm_tap(pep, allow_precursor_p2_pro_rescue=True)
    else:
        tap_score = _score_smm_tap(pep)

    # 3. ERAP1 N-terminal trimming & molecular ruler (X-Pro shield vs N-flank Pro trap vs over-trimming)
    erap1_p2_pro_block = len(pep) >= 2 and pep[1] == "P"
    erap1_flank_pro_trap = len(flank_n) >= 2 and "P" in flank_n[-2:]
    p1_aa = pep[0] if pep else "A"
    L = len(pep)
    erap1_score = 0.72
    if erap1_flank_pro_trap:
        erap1_score = 0.30  # Proline in N-flank blocks trimming down to mature N-terminus
    elif erap1_p2_pro_block:
        erap1_score = 0.86  # X-Pro at P2 shields mature epitope from ERAP1 over-trimming!
    elif L <= 9 and p1_aa in _ERAP1_FAST_P1:
        erap1_score = 0.64  # Slight over-trimming susceptibility for 8-9mers with susceptible P1
    elif L <= 9 and p1_aa in _ERAP1_SLOW_P1:
        erap1_score = 0.78
    elif L >= 10 and p1_aa in _ERAP1_FAST_P1:
        erap1_score = 0.76  # Longer precursors efficiently trimmed by ERAP1 molecular ruler

    # 4. Direct presentation (DRiPs) vs cDC1 cross-priming asymmetry + intracellular/extracellular bacterial routing
    if cand.protein_half_life_class == "unstable_drip":
        direct_pres_prior = 0.90
        cross_priming_prior = 0.30
    elif cand.protein_half_life_class == "stable_mature":
        direct_pres_prior = 0.65
        cross_priming_prior = 0.90
    else:
        direct_pres_prior = 0.65
        cross_priming_prior = 0.55

    # Incorporate subcellular_loc & is_intracellular_bacteria when provided
    if cand.regime.value == "bacterial":
        if cand.is_intracellular_bacteria is True or cand.subcellular_loc in {"cytosolic", "secreted"}:
            direct_pres_prior = max(direct_pres_prior, 0.85)
        elif cand.is_intracellular_bacteria is False or cand.subcellular_loc == "surface":
            direct_pres_prior = min(direct_pres_prior, 0.40)
            cross_priming_prior = max(cross_priming_prior, 0.78)
    elif cand.subcellular_loc in {"secreted", "surface"}:
        cross_priming_prior = max(cross_priming_prior, 0.75)

    if cand.regime.value == "cancer":
        route_supply = 0.45 * direct_pres_prior + 0.55 * cross_priming_prior
    elif cand.regime.value == "viral":
        route_supply = 0.75 * direct_pres_prior + 0.25 * cross_priming_prior
    else:
        route_supply = 0.50 * direct_pres_prior + 0.50 * cross_priming_prior

    # 5. Kinetic phase / lifecycle stage modifier
    phase_map = {
        "IE": 1.00,
        "E": 0.85,
        "L": 0.35,
        "human_stage": 0.95,
        "invasive_stage": 0.95,
        "vector_stage": 0.05,
        "unknown": 0.70,
    }
    phase_factor = phase_map.get(cand.kinetic_phase, 0.70)

    combined = (
        0.30 * cleav_score + 0.15 * internal_survival + 0.25 * tap_score + 0.15 * erap1_score + 0.15 * route_supply
    ) * (0.55 + 0.45 * phase_factor)
    out: dict[str, float | bool] = {
        "has_flanks": 1.0 if has_flanks else 0.0,
        "proteasome_cleavage": round(cleav_score, 4),
        "internal_cleavage_survival": round(internal_survival, 4),
        "tap_transport": round(tap_score, 4),
        "erap1_trimming": round(erap1_score, 4),
        "erap1_p2_pro_shield": erap1_p2_pro_block,
        "erap1_flank_pro_trap": erap1_flank_pro_trap,
        "direct_presentation_prior": round(direct_pres_prior, 4),
        "cross_priming_prior": round(cross_priming_prior, 4),
        "kinetic_phase_factor": round(phase_factor, 4),
        "cd8_processing_score": round(min(1.0, max(0.0, combined)), 4),
    }
    if v6_precursor_tap:
        erap2 = check_erap2_sensitivity(pep, flank_n)
        out["erap2_sensitive"] = bool(erap2["erap2_population_polymorphic"])
        out["erap2_trimming_risk"] = 1.0 if erap2["erap2_p1_destruction_risk"] else (0.5 if erap2["erap2_n_flank_trim_dependence"] else 0.0)
    return out
