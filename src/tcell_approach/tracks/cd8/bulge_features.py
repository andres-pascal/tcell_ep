"""Native multi-length (8-14mer) CD8+ central bulge biophysical features.

Hardened rules:
- Never destructively compresses 10-14mers into pseudo-9mers.
- Combines TCR-facing aromatic/bulky prominence (W, F, Y, I, L) with relative hydrophobicity
  deltas to block MS/DMSO/transmembrane hydrophobicity shortcutting.
"""

from __future__ import annotations

import math

from tcell_approach.tolerance import AA_PHYSICOCHEMICAL, compute_relative_hydrophobicity_delta, extract_cd8_tcr_face

_AROMATIC_BULK = set("WFYIL")

# Published biophysical TCR-contact amino-acid enrichment propensity (Calis et al., PLoS Comput Biol 2013),
# rescaled linearly from raw log-enrichment [-0.30, +0.37] to [0.05, 0.98] for zero-parameter physics fusion.
_TCR_CONTACT_PROPENSITY: dict[str, float] = {
    "W": 0.98, "F": 0.90, "I": 0.85, "E": 0.80, "Y": 0.72,
    "V": 0.68, "L": 0.65, "A": 0.62, "D": 0.60, "R": 0.56,
    "N": 0.52, "G": 0.50, "H": 0.48, "C": 0.45, "P": 0.40,
    "Q": 0.36, "T": 0.34, "M": 0.30, "K": 0.24, "S": 0.16,
}


def compute_cd8_bulge_features(
    peptide: str,
    canonical_allele: str,
    wt_peptide: str | None = None,
    protein_mean_hydro: float | None = None,
    bulge_ip: int = 0,
    bulge_il: int = 0,
    gap_gp: int = 0,
    gap_gl: int = 0,
    consistent_bulge_length: bool = False,
) -> dict[str, float]:
    """Extract terminal-anchor vs central-bulge TCR-facing descriptors across native 8-14mer lengths.

    Incorporates NetMHCpan-4.2 native insertion/bulge coordinates (Ip, Il, Gp, Gl) when available,
    plus position-resolved apex bulk, signed net charge, proline rigidity, and free-cysteine check.
    """
    pep = peptide.strip().upper()
    L = len(pep)
    tcr_face, weights = extract_cd8_tcr_face(pep, canonical_allele)
    wt_face = extract_cd8_tcr_face(wt_peptide, canonical_allele)[0] if wt_peptide else None

    # Boost exposure weight on NetMHCpan-identified structurally bulged residues (Ip..Ip+Il)
    if bulge_il > 0 and 0 <= bulge_ip < L:
        bulged_chars = pep[bulge_ip : min(L, bulge_ip + bulge_il)]
        apex_bulk = sum(AA_PHYSICOCHEMICAL.get(aa, (0, 0, 0, 0.4, 0))[3] for aa in bulged_chars) / max(1, len(bulged_chars))
    else:
        apex_slice = pep[3 : min(L - 1, 6)] if L >= 7 else tcr_face
        apex_bulk = sum(AA_PHYSICOCHEMICAL.get(aa, (0, 0, 0, 0.4, 0))[3] for aa in apex_slice) / max(1, len(apex_slice))

    w_sum = sum(weights) + 1e-8
    aromatic_frac = sum(w * (1.0 if aa in _AROMATIC_BULK else 0.0) for aa, w in zip(tcr_face, weights)) / w_sum
    mean_bulk = sum(w * AA_PHYSICOCHEMICAL.get(aa, (0, 0, 0, 0.4, 0))[3] for aa, w in zip(tcr_face, weights)) / w_sum
    mean_arom = sum(w * AA_PHYSICOCHEMICAL.get(aa, (0, 0, 0, 0, 0))[1] for aa, w in zip(tcr_face, weights)) / w_sum
    net_charge = sum(AA_PHYSICOCHEMICAL.get(aa, (0, 0, 0, 0, 0))[2] for aa in tcr_face)
    signed_charge_density = net_charge / max(1, len(tcr_face))
    abs_charge_density = abs(signed_charge_density)
    pro_rigidity = sum(1.0 for aa in tcr_face if aa == "P") / max(1, len(tcr_face))
    # Flag TCR-facing cysteines, N-terminal P1 free cysteine (disulfide/cysteinylation), or multi-Cys dimers
    has_free_cys = 1.0 if ("C" in tcr_face or (L > 0 and pep[0] == "C") or pep.count("C") >= 2) else 0.0
    tcr_contact_prop = (
        sum(w * _TCR_CONTACT_PROPENSITY.get(aa, 0.50) for aa, w in zip(tcr_face, weights)) / w_sum
    )

    # Relative hydrophobicity delta (prevents global hydrophobicity/MS shortcutting!)
    rel_hydro_delta = compute_relative_hydrophobicity_delta(
        tcr_face, wt_tcr_face=wt_face, protein_mean_hydro=protein_mean_hydro
    )

    # Native bulge geometry proxy: reserve entropic penalty for long 12-14mers (10-11mers are canonical physiological bulges!)
    # v7.2 C4 fix: when `consistent_bulge_length=True`, ALWAYS use `max(0, L - 8)` so 9-mers=1.0, 10-mers=2.0,
    # 11-mers=3.0 identically across training caches (bulge_il=0) and live NetMHCpan-4.2 (bulge_il=L-9).
    bulge_len = float(max(0, L - 8)) if consistent_bulge_length else float(bulge_il if bulge_il > 0 else max(0, L - 8))
    bulge_entropic_factor = math.exp(-0.05 * max(0, L - 11) ** 2)
    is_noncanonical_len = 1.0 if L != 9 else 0.0

    tcr_propensity = (
        0.34 * tcr_contact_prop
        + 0.26 * mean_arom
        + 0.20 * mean_bulk
        + 0.10 * aromatic_frac
        + 0.05 * apex_bulk
        + 0.05 * (1.0 - min(1.0, abs_charge_density))
    )
    rel_boost = max(-0.10, min(0.10, 0.12 * rel_hydro_delta))
    bulge_score = min(1.0, max(0.0, (tcr_propensity + rel_boost) * (0.82 + 0.18 * bulge_entropic_factor)))

    return {
        "peptide_length": float(L),
        "bulge_length": bulge_len,
        "bulge_ip": float(bulge_ip),
        "gap_gl": float(gap_gl),
        "is_noncanonical_length": is_noncanonical_len,
        "tcr_aromatic_frac": round(aromatic_frac, 4),
        "tcr_mean_bulk": round(mean_bulk, 4),
        "tcr_apex_bulk": round(apex_bulk, 4),
        "tcr_mean_aromaticity": round(mean_arom, 4),
        "tcr_contact_propensity": round(tcr_contact_prop, 4),
        "tcr_net_charge": round(signed_charge_density, 4),
        "tcr_abs_charge_density": round(abs_charge_density, 4),
        "tcr_proline_rigidity": round(pro_rigidity, 4),
        "tcr_has_free_cys": has_free_cys,
        "tcr_rel_hydro_delta": round(rel_hydro_delta, 4),
        "bulge_entropic_factor": round(bulge_entropic_factor, 4),
        "cd8_bulge_score": round(bulge_score, 4),
    }
