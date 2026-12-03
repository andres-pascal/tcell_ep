"""Biophysical tolerance & foreignness metrics (Koncz inverted-U, stratified DAI, relative deltas)."""

from __future__ import annotations

import math

from .tcr_masking import AA_PHYSICOCHEMICAL, CD8_AUX_ANCHORS, aa_similarity, tcr_facing_similarity

# Expanded curated multi-pathogen reference TCR-facing motifs (viral, bacterial, parasitic)
# Exclude exact/near-exact query self-match automatically in compute_foreignness_score to prevent leaks!
_KNOWN_PATHOGEN_TCR_FACES = [
    ("GILGFVFTL", "GILGFVFTL"[3:-1]),    # Influenza M1
    ("GLCTLVAML", "GLCTLVAML"[3:-1]),    # EBV BMLF1
    ("LLWNGPMAV", "LLWNGPMAV"[3:-1]),    # Yellow Fever YFV-17D
    ("YLQPRTFLL", "YLQPRTFLL"[3:-1]),    # SARS-CoV-2 Spike
    ("TTDPSFLGRY", "TTDPSFLGRY"[3:-1]),  # SARS-CoV-2 ORF1ab
    ("SPRWYFYYL", "SPRWYFYYL"[3:-1]),    # SARS-CoV-2 Nucleocapsid
    ("SLYNTVATL", "SLYNTVATL"[3:-1]),    # HIV Gag
    ("FMYSDFHFI", "FMYSDFHFI"[3:-1]),    # Influenza PB1
    ("CLGGLLTMV", "CLGGLLTMV"[3:-1]),    # EBV LMP2
    ("KLVALGINAV", "KLVALGINAV"[3:-1]),  # HCV NS3
    ("FLPSDFFPSV", "FLPSDFFPSV"[3:-1]),  # HBV Core
    ("VTEHDTLLY", "VTEHDTLLY"[3:-1]),    # HCMV pp50
    ("ELRRKMMYM", "ELRRKMMYM"[3:-1]),    # HCMV IE1
    ("IMYNYPAM", "IMYNYPAM"[3:-1]),      # M. tuberculosis TB10.4
    ("YLNKIQNSL", "YLNKIQNSL"[3:-1]),    # P. falciparum CSP
    ("PKYVKQNTLKLAT", "YVKQN"),          # Influenza HA CD4 TCR-5
    ("QYIKANSKFIGITE", "IKSKG"),         # C. tetani Tetanus Toxoid CD4 TCR-5
]


def koncz_inverted_u_score(
    tcr_similarity_to_self: float,
    optimal_distance: float = 0.55,
    bandwidth: float = 0.28,
) -> float:
    """Non-monotonic inverted-U immunogenicity score on distance to HLA-presented self (Koncz et al., PNAS 2021)."""
    sim = min(1.0, max(0.0, tcr_similarity_to_self))
    dist = 1.0 - sim
    sigma = bandwidth * 0.70 if dist < optimal_distance else bandwidth * 1.35
    score = math.exp(-0.5 * ((dist - optimal_distance) / max(0.05, sigma)) ** 2)
    if sim >= 0.95:
        score *= 0.15
    return round(float(score), 4)


def compute_stratified_dai(
    mt_peptide: str,
    wt_peptide: str | None,
    canonical_allele: str,
    mt_rank_el: float | None = None,
    wt_rank_el: float | None = None,
    mt_rank_ba: float | None = None,
    wt_rank_ba: float | None = None,
    mt_ic50: float | None = None,
    wt_ic50: float | None = None,
    mt_t_half_h: float | None = None,
    wt_t_half_h: float | None = None,
    is_indel_or_fusion: bool = False,
) -> dict[str, float | str | bool]:
    """Stratify neoantigen mutations into Anchor-Driven (DAI + Δt_half), TCR-Facing Altered-Self, or Indel/Fusion.

    Critical guardrail: TCR-facing mutations with DAI ~ 0 are NEVER penalized!
    """
    if is_indel_or_fusion or (wt_peptide is not None and len(mt_peptide) != len(wt_peptide)):
        # Frameshift / indel / gene-fusion neoantigens are truly novel non-self sequences!
        return {
            "has_wt_pair": wt_peptide is not None,
            "mutation_class": "indel_or_fusion_novel",
            "is_anchor_mutation": False,
            "is_tcr_facing_mutation": True,
            "dai_log10": 1.5,
            "dai_ba_log10": 1.5,
            "delta_t_half_log2": 2.0,
            "wt_is_presented": False,
            "tcr_delta_phys": 0.92,
            "stratified_escape_score": 0.90,
        }
    if not wt_peptide:
        return {
            "has_wt_pair": False,
            "mutation_class": "none",
            "is_anchor_mutation": False,
            "is_tcr_facing_mutation": False,
            "dai_log10": 0.0,
            "dai_ba_log10": 0.0,
            "delta_t_half_log2": 0.0,
            "wt_is_presented": False,
            "tcr_delta_phys": 0.0,
            "stratified_escape_score": 0.5,
        }

    mt = mt_peptide.strip().upper()
    wt = wt_peptide.strip().upper()
    L = len(mt)
    mut_positions = [i for i in range(L) if mt[i] != wt[i]]
    if not mut_positions:
        return {
            "has_wt_pair": True,
            "mutation_class": "identical_wt",
            "is_anchor_mutation": False,
            "is_tcr_facing_mutation": False,
            "dai_log10": 0.0,
            "dai_ba_log10": 0.0,
            "delta_t_half_log2": 0.0,
            "wt_is_presented": bool(wt_rank_el is not None and wt_rank_el <= 2.0),
            "tcr_delta_phys": 0.0,
            "stratified_escape_score": 0.05,
        }

    primary_anchors = {1, L - 1}
    aux_anchors = CD8_AUX_ANCHORS.get(canonical_allele, set())
    anchor_set = primary_anchors | aux_anchors

    is_anchor = any(p in anchor_set for p in mut_positions)
    # P1 (idx 0) and non-anchor P3 (idx 2) are solvent/TCR-proximal; P4..P(Omega-1) are central TCR face
    is_tcr = any((p not in anchor_set) and (p == 0 or 2 <= p <= L - 2) for p in mut_positions)

    # Separate EL and BA agretopicity + TESLA kinetic stability agretopicity (Δt_half)
    if wt_rank_el is not None and mt_rank_el is not None and mt_rank_el > 0:
        dai_log10 = math.log10(max(1e-4, wt_rank_el) / max(1e-4, mt_rank_el))
    elif wt_ic50 is not None and mt_ic50 is not None and mt_ic50 > 0:
        dai_log10 = math.log10(max(0.1, wt_ic50) / max(0.1, mt_ic50))
    else:
        dai_log10 = 0.0

    if wt_rank_ba is not None and mt_rank_ba is not None and mt_rank_ba > 0:
        dai_ba_log10 = math.log10(max(1e-4, wt_rank_ba) / max(1e-4, mt_rank_ba))
    elif wt_ic50 is not None and mt_ic50 is not None and mt_ic50 > 0:
        dai_ba_log10 = math.log10(max(0.1, wt_ic50) / max(0.1, mt_ic50))
    else:
        dai_ba_log10 = dai_log10

    if mt_t_half_h is not None and wt_t_half_h is not None:
        delta_t_half_log2 = math.log2((max(0.05, mt_t_half_h) + 0.05) / (max(0.05, wt_t_half_h) + 0.05))
    else:
        delta_t_half_log2 = 0.0

    wt_is_presented = bool(wt_rank_el is not None and wt_rank_el <= 2.0)

    deltas = []
    for p in mut_positions:
        va = AA_PHYSICOCHEMICAL.get(mt[p], (0, 0, 0, 0, 0))
        vb = AA_PHYSICOCHEMICAL.get(wt[p], (0, 0, 0, 0, 0))
        l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb))) / 2.2
        dissim = 1.0 - aa_similarity(mt[p], wt[p])
        deltas.append(min(1.0, 0.5 * l2 + 0.5 * dissim))
    tcr_delta = max(deltas) if deltas else 0.0

    # Combine EL agretopicity + kinetic stability agretopicity (Δt_half) + de novo WT non-presentation bonus
    eff_anchor_drive = dai_log10 + 0.35 * max(-2.0, min(3.0, delta_t_half_log2)) + (0.25 if not wt_is_presented else 0.0)
    if is_anchor and not is_tcr:
        mut_class = "anchor_driven"
        escape = 1.0 / (1.0 + math.exp(-2.2 * (eff_anchor_drive - 0.6)))
    elif is_tcr and not is_anchor:
        mut_class = "tcr_facing_altered_self"
        # NEVER penalize DAI ~ 0 here! Score purely on visible TCR surface divergence
        escape = min(0.95, max(0.15, 0.20 + 0.78 * tcr_delta))
    else:
        mut_class = "mixed_anchor_and_tcr"
        anchor_term = 1.0 / (1.0 + math.exp(-2.0 * (eff_anchor_drive - 0.5)))
        tcr_term = min(0.95, 0.20 + 0.78 * tcr_delta)
        escape = max(anchor_term, tcr_term)

    return {
        "has_wt_pair": True,
        "mutation_class": mut_class,
        "is_anchor_mutation": is_anchor,
        "is_tcr_facing_mutation": is_tcr,
        "dai_log10": round(dai_log10, 4),
        "dai_ba_log10": round(dai_ba_log10, 4),
        "delta_t_half_log2": round(delta_t_half_log2, 4),
        "wt_is_presented": wt_is_presented,
        "tcr_delta_phys": round(tcr_delta, 4),
        "stratified_escape_score": round(escape, 4),
    }


def compute_relative_hydrophobicity_delta(
    tcr_face: str,
    wt_tcr_face: str | None = None,
    protein_mean_hydro: float | None = None,
) -> float:
    """Compute relative hydrophobicity delta to prevent MS/DMSO/transmembrane shortcutting."""
    if not tcr_face:
        return 0.0
    hyd = sum(AA_PHYSICOCHEMICAL.get(c, (0.0,))[0] for c in tcr_face.upper()) / len(tcr_face)
    if wt_tcr_face:
        wt_hyd = sum(AA_PHYSICOCHEMICAL.get(c, (0.0,))[0] for c in wt_tcr_face.upper()) / max(1, len(wt_tcr_face))
        return round(hyd - wt_hyd, 4)
    baseline = protein_mean_hydro if protein_mean_hydro is not None else 0.0
    return round(hyd - baseline, 4)


def compute_foreignness_score(
    tcr_face: str,
    pathogen_catalog: list[str] | None = None,
    query_peptide: str | None = None,
) -> float:
    """Luksza-style Boltzmann partition foreignness score over pathogen TCR faces (leak-safe)."""
    if not tcr_face:
        return 0.0
    q_pep = query_peptide.strip().upper() if query_peptide else None
    if pathogen_catalog is not None:
        faces = [f for f in pathogen_catalog if f and f != tcr_face]
    else:
        faces = [face for pep, face in _KNOWN_PATHOGEN_TCR_FACES if pep != q_pep and face != tcr_face]
    if not faces:
        return 0.0
    sims = [tcr_facing_similarity(tcr_face, ref) for ref in faces]
    # Luksza et al. (Nature 2022) Boltzmann partition: R = Z / (1 + Z) where Z = sum exp(beta * (sim - thresh))
    beta = 10.0
    thresh = 0.58
    z = sum(math.exp(beta * (s - thresh)) for s in sims)
    prob = z / (1.0 + z)
    return round(float(prob), 4)
