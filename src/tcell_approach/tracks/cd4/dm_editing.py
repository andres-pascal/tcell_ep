"""CD4+ HLA-DM catalytic editing resistance, IMGT pocket cooperativity (P1-P4-P6-P9), and MJ/Atchley kernels.

Upgrades in v4 (verified against IMGT/HLA & Dev forensics):
- Centralized IMGT/HLA Class II pocket polymorphism profiles:
  * HLA-DR: fixes beta-86 Gly/Val (DRB1*04:04 = Val86, DRB1*13:02 = Gly86!) + DRB3/4/5 + beta70-74 P4 charge
  * HLA-DP: stratifies beta84-87 GGPM vs DEAV, beta69 E vs K, and respects C->N inverted orientation (-1)
  * HLA-DQ: fixes DQ2.5 alpha-53 deletion sign inversion (CLIP retention lowers baseline unless anchor-stable)
    AND exempts P1 Proline penalty on DQA1*05 (missing alpha53 carbonyl!), plus beta57 Asp vs non-Asp P9 pocket
- 4-pocket allosteric cooperativity S_coop (P1-P4-P6-P9) & backbone conformational entropy F_bb
- Continuous Miyazawa-Jernigan & Atchley-5 pocket-anchor contact potentials (generalizes zero-shot to cold alleles)
- Decoupled conditional DM survival (eliminates v3 triple-counting of p_presentation and anti-BA distortion!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tcell_approach.provenance import get_allele_expression_stoichiometry
from tcell_approach.schemas import HLAPrediction

# Verified IMGT/HLA-DR beta-86 polymorphism (Gly86 = spacious aromatic P1; Val86 = constricted aliphatic P1)
_DR_VAL86 = {
    "HLA-DRB1*03:01", "HLA-DRB1*03:02", "HLA-DRB1*04:04", "HLA-DRB1*04:08",
    "HLA-DRB1*08:01", "HLA-DRB1*08:02", "HLA-DRB1*11:02", "HLA-DRB1*11:03",
    "HLA-DRB1*11:04", "HLA-DRB1*12:01", "HLA-DRB1*13:01", "HLA-DRB1*14:01",
    "HLA-DRB1*14:02", "HLA-DRB1*15:01", "HLA-DRB1*15:02", "HLA-DRB1*16:01",
    "HLA-DRB3*01:01", "HLA-DRB3*02:02", "HLA-DRB3*03:01", "HLA-DRB4*01:01",
    "HLA-DRB4*01:03",
}
_DR_GLY86 = {
    "HLA-DRB1*01:01", "HLA-DRB1*01:02", "HLA-DRB1*01:03", "HLA-DRB1*04:01",
    "HLA-DRB1*04:02", "HLA-DRB1*04:03", "HLA-DRB1*04:05", "HLA-DRB1*04:07",
    "HLA-DRB1*07:01", "HLA-DRB1*09:01", "HLA-DRB1*10:01", "HLA-DRB1*11:01",
    "HLA-DRB1*13:02", "HLA-DRB1*13:03", "HLA-DRB5*01:01", "HLA-DRB5*02:02",
}
# DR beta70-74 P4 pocket electrostatics
_DR_P4_BASIC = {"HLA-DRB1*01:01", "HLA-DRB1*04:01", "HLA-DRB1*04:04", "HLA-DRB1*04:05", "HLA-DRB1*04:08", "HLA-DRB1*10:01", "HLA-DRB1*14:02"}
_DR_P4_ACIDIC = {"HLA-DRB1*04:02", "HLA-DRB1*13:01", "HLA-DRB1*13:02", "HLA-DRB1*11:02", "HLA-DRB1*11:03"}
_DR_P4_ARG74 = {"HLA-DRB1*03:01", "HLA-DRB1*03:02", "HLA-DRB3*01:01"}

# HLA-DP beta84-87 (GGPM hydrophobic P1 vs DEAV acidic wall P1) & beta69 (E69 favors K/R at P4 vs K69)
_DP_GGPM = ("DPB1*02:01", "DPB1*02:02", "DPB1*04:01", "DPB1*04:02", "DPB1*23:01")
_DP_DEAV = ("DPB1*01:01", "DPB1*03:01", "DPB1*05:01", "DPB1*06:01", "DPB1*09:01", "DPB1*10:01", "DPB1*11:01", "DPB1*13:01", "DPB1*14:01", "DPB1*17:01")
_DP_E69 = ("DPB1*02:01", "DPB1*02:02", "DPB1*06:01", "DPB1*09:01", "DPB1*10:01", "DPB1*13:01", "DPB1*17:01")

# HLA-DQ beta57 polymorphism (non-Asp57 exposes alpha76-Arg -> strongly favors acidic D/E at P9!)
_DQ_NON_ASP57 = ("DQB1*02:01", "DQB1*02:02", "DQB1*03:02", "DQB1*05:01", "DQB1*05:02", "DQB1*06:04", "DQB1*06:09")
_DQ_ASP57 = ("DQB1*03:01", "DQB1*03:03", "DQB1*04:02", "DQB1*06:01", "DQB1*06:02", "DQB1*06:03")

# Normalized AA biophysical descriptors: (kd_hydro [-1..+1], phys_charge_pH74 [-1..+1], norm_vol [0..1], rotamer_TdS [kcal/mol], atchley_pol [-2..+2])
_AA_BIOPHYS: dict[str, tuple[float, float, float, float, float]] = {
    "A": (0.40, 0.00, 0.22, 0.00, -0.59),
    "C": (0.56, 0.00, 0.35, 0.50, -1.34),
    "D": (-0.78, -1.00, 0.38, 0.75, 1.05),
    "E": (-0.78, -1.00, 0.52, 1.75, 1.36),
    "F": (0.62, 0.00, 0.85, 0.85, -1.01),
    "G": (-0.09, 0.00, 0.05, 0.00, -0.38),
    "H": (-0.71, 0.10, 0.65, 0.85, 0.34),
    "I": (1.00, 0.00, 0.68, 0.75, -1.24),
    "K": (-0.87, 1.00, 0.72, 2.10, 1.83),
    "L": (0.84, 0.00, 0.68, 0.85, -1.02),
    "M": (0.42, 0.00, 0.66, 1.55, -0.66),
    "N": (-0.78, 0.00, 0.42, 0.75, 0.95),
    "P": (-0.36, 0.00, 0.40, 0.00, 0.19),
    "Q": (-0.78, 0.00, 0.58, 1.75, 0.93),
    "R": (-1.00, 1.00, 0.82, 2.15, 1.54),
    "S": (-0.18, 0.00, 0.24, 0.65, -0.23),
    "T": (-0.16, 0.00, 0.38, 0.65, -0.03),
    "V": (0.93, 0.00, 0.54, 0.50, -1.34),
    "W": (-0.20, 0.00, 1.00, 0.95, -0.60),
    "Y": (-0.29, 0.00, 0.88, 0.85, 0.26),
}

# Representative Miyazawa-Jernigan hydrophobicity/contact preference scale (standardized, higher = stronger burial)
_MJ_BURIAL: dict[str, float] = {
    "C": 0.92, "F": 1.00, "I": 0.96, "L": 0.98, "V": 0.86, "W": 0.88, "M": 0.78, "Y": 0.65,
    "A": 0.35, "H": 0.25, "T": 0.10, "G": 0.05, "S": -0.05, "P": -0.10, "N": -0.35,
    "Q": -0.38, "R": -0.45, "D": -0.65, "E": -0.68, "K": -0.82,
}


@dataclass(frozen=True)
class Class2PocketProfile:
    locus: str                 # DR | DP | DQ | OTHER
    chi1: float                # P1 hydrophobic weight
    q1: float                  # P1 pocket charge (+ favors D/E, - favors K/R)
    v1_opt: float              # P1 optimal normalized volume
    v1_sig: float
    q4: float                  # P4 pocket charge
    chi6: float                # P6 hydrophobic weight
    v6_opt: float
    q9: float                  # P9 pocket charge (+ favors D/E, - favors K/R)
    v9_opt: float
    has_alpha53_del: bool      # DQA1*05:* natural alpha-53 deletion
    dm_stringency: float       # 1.0 normal DM; 0.35 DQ2.5 DM-refractory


def get_class2_pocket_profile(canonical_allele: str) -> Class2PocketProfile:
    """Centralized IMGT/HLA Class II pocket parameterization covering DR, DP, DQ, and cold alleles."""
    al = str(canonical_allele or "").upper()
    if al.startswith("HLA-DRB"):
        is_val86 = al in _DR_VAL86
        v1_opt, v1_sig = (0.62, 0.18) if is_val86 else (0.86, 0.24)
        if al in _DR_P4_BASIC:
            q4 = 0.85
        elif al in _DR_P4_ARG74:
            q4 = 1.05
        elif al in _DR_P4_ACIDIC:
            q4 = -0.90
        else:
            q4 = 0.0
        return Class2PocketProfile("DR", 1.20, 0.0, v1_opt, v1_sig, q4, 0.35, 0.36, 0.0, 0.58, False, 1.0)

    if al.startswith("HLA-DP"):
        is_deav = any(t in al for t in _DP_DEAV)
        is_e69 = any(t in al for t in _DP_E69)
        if is_deav:
            chi1, q1, v1_opt, v1_sig = 0.50, -0.85, 0.72, 0.25
        else:
            # GGPM hydrophobic/aromatic P1
            chi1, q1, v1_opt, v1_sig = 1.15, 0.0, 0.85, 0.22
        q4 = -0.95 if is_e69 else 0.75
        return Class2PocketProfile("DP", chi1, q1, v1_opt, v1_sig, q4, 1.00, 0.76, 0.0, 0.58, False, 1.0)

    if al.startswith("HLA-DQ"):
        has_a53 = "DQA1*05:" in al
        dm_str = 0.35 if ("DQA1*05:01-DQB1*02:01" in al or "DQA1*05:05-DQB1*02:01" in al) else (0.50 if has_a53 else 0.85)
        is_non_asp57 = any(t in al for t in _DQ_NON_ASP57)
        is_asp57 = any(t in al for t in _DQ_ASP57)
        q9 = 1.15 if is_non_asp57 else (-0.45 if is_asp57 else 0.0)
        if "DQB1*02:" in al:
            # DQ2.5/2.2: acidic P4/P6/P7/P9 + tolerant P1
            return Class2PocketProfile("DQ", 0.55, 0.15, 0.65, 0.28, 1.10, -0.25, 0.45, q9, 0.56, has_a53, dm_str)
        if "DQB1*03:02" in al:
            # DQ8: positively charged polar P1 & P9 pockets strongly favor acidic D/E anchors (Arg52a/His81b/Arg76a)
            return Class2PocketProfile("DQ", -0.15, 1.35, 0.45, 0.28, 0.25, 0.20, 0.42, q9, 0.52, has_a53, dm_str)
        if "DQB1*06:02" in al:
            return Class2PocketProfile("DQ", 0.70, 0.0, 0.48, 0.22, 0.0, 0.45, 0.38, q9, 0.45, has_a53, dm_str)
        return Class2PocketProfile("DQ", 0.45, 0.0, 0.55, 0.28, 0.0, 0.25, 0.44, q9, 0.50, has_a53, dm_str)

    return Class2PocketProfile("OTHER", 0.70, 0.0, 0.65, 0.28, 0.0, 0.30, 0.45, 0.0, 0.55, False, 1.0)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _score_pocket(
    aa: str,
    chi: float,
    q_pock: float,
    v_opt: float,
    v_sig: float,
    endosomal_ph52: bool = False,
) -> float:
    h, q, v, _, _ = _AA_BIOPHYS.get(aa, (0.0, 0.0, 0.5, 0.7, 0.0))
    # v6.0 BIOPHYSICS FIX: In late endosome/MIIC (pH 5.0-5.5), Histidine (pKa ~6.0-6.5) is strongly protonated (+0.85),
    # NOT near-neutral (+0.10 at pH 7.4)! This governs electrostatic loading in acidic vs basic MHC-II pockets.
    if endosomal_ph52 and aa == "H":
        q = 0.85
    # Electrostatic complementarity: positive pocket favors negative residue (q_pock * (-q))
    e = 0.85 * chi * h + 0.95 * q_pock * (-q) - 0.80 * (((v - v_opt) / max(0.08, v_sig)) ** 2)
    return _sigmoid(1.35 * (e + 0.15))


def compute_cd4_dm_editing_features(
    hla_pred: HLAPrediction,
    p_presentation: float | None = None,
    allele_bg_stats: dict[str, float] | None = None,
    endosomal_ph52: bool = False,
) -> dict[str, float]:
    """Estimate pMHC-II kinetic stability, 4-pocket cooperativity, backbone entropy, and DM resistance."""
    raw_core = (hla_pred.binding_core_9mer or hla_pred.peptide[:9]).upper()
    orient = int(hla_pred.orientation)
    # Respect C->N inverted HLA-DP binding orientation cleanly!
    core = raw_core[::-1] if orient == -1 else raw_core
    allele = hla_pred.canonical_allele
    prof = get_class2_pocket_profile(allele)

    p1 = core[0] if len(core) >= 1 else "A"
    p2 = core[1] if len(core) >= 2 else "A"
    p4 = core[3] if len(core) >= 4 else "A"
    p6 = core[5] if len(core) >= 6 else "A"
    p7 = core[6] if len(core) >= 7 else "A"
    p9 = core[8] if len(core) >= 9 else "A"

    # 1. IMGT-verified 4-pocket fit & allosteric cooperativity (P1-P4-P6-P9)
    s1 = _score_pocket(p1, prof.chi1, prof.q1, prof.v1_opt, prof.v1_sig, endosomal_ph52=endosomal_ph52)
    s4 = _score_pocket(p4, 0.35 if prof.locus != "DQ" else 0.15, prof.q4, 0.55, 0.28, endosomal_ph52=endosomal_ph52)
    s6 = _score_pocket(p6, prof.chi6, 0.80 if ("DQB1*02:" in allele) else 0.0, prof.v6_opt, 0.26, endosomal_ph52=endosomal_ph52)
    s9 = _score_pocket(p9, 0.45 if prof.locus != "DQ" else 0.20, prof.q9, prof.v9_opt, 0.26, endosomal_ph52=endosomal_ph52)
    if "DQB1*02:" in allele and p7 in ("D", "E"):
        s6 = min(0.98, s6 + 0.12)

    if prof.locus == "DR":
        w1, w4, w6, w9 = 0.40, 0.25, 0.18, 0.17
    elif prof.locus == "DP":
        w1, w4, w6, w9 = 0.35, 0.20, 0.30, 0.15
    else:
        w1, w4, w6, w9 = 0.22, 0.28, 0.25, 0.25

    coop_base = w1 * s1 + w4 * s4 + w6 * s6 + w9 * s9
    coop_synergy = 0.16 * math.sqrt(max(1e-8, s1 * s4 * s6 * s9))
    weak_n_pen = 0.30 * (max(0.0, 0.45 - min(s1, s4)) ** 2)
    pocket_coop = min(1.0, max(0.0, coop_base + coop_synergy - weak_n_pen))

    # Continuous Miyazawa-Jernigan pocket burial energy (allele-aware for polar DQ vs hydro DR/DP)
    if prof.locus == "DQ" and (prof.q9 > 0.5 or prof.q4 > 0.5):
        # Acidic/polar DQ groove: MJ burial blended with electrostatic pocket score
        mj_pocket = 0.5 * (0.25 * sum(_MJ_BURIAL.get(r, 0.0) for r in (p1, p4, p6, p9))) + 0.5 * (2.0 * pocket_coop - 1.0)
    else:
        mj_pocket = 0.25 * sum(_MJ_BURIAL.get(r, 0.0) for r in (p1, p4, p6, p9))

    # 2. Backbone conformational entropy & obligate amide H-bond integrity (P-1..P9)
    # Respect orientation == -1: P-1 maps to genomic pfr_c[0] instead of pfr_n[-1]!
    if orient == -1:
        p_minus1 = hla_pred.pfr_c.upper()[0] if hla_pred.pfr_c else ""
    else:
        p_minus1 = hla_pred.pfr_n.upper()[-1] if hla_pred.pfr_n else ""

    # Obligate amide NH donors to conserved MHC-II H-bond ladder; DQA1*05 (delta-alpha53) exempts P1 Pro!
    nh_weights = {2: 0.72, 4: 0.25, 6: 0.28, 9: 0.22}
    if not prof.has_alpha53_del:
        nh_weights[1] = 0.65

    gly_pen = sum((1.3 if k <= 4 else 0.8) for k, aa in enumerate(core[:9], start=1) if aa == "G")
    pro_nh_pen = sum(nh_weights.get(k, 0.0) for k, aa in enumerate(core[:9], start=1) if aa == "P")
    pro_non_nh_bonus = sum(0.07 for k, aa in enumerate(core[:9], start=1) if aa == "P" and k not in nh_weights)
    rot_cost = sum(_AA_BIOPHYS.get(r, (0, 0, 0.5, 0.7, 0))[3] for r in (p1, p4, p6, p9))
    f_bb = math.exp(-0.12 * gly_pen - pro_nh_pen + pro_non_nh_bonus - 0.035 * rot_cost)
    if p_minus1 == "P":
        f_bb *= 0.84
    nt_hbond_integrity = min(1.0, max(0.15, f_bb))

    # 3. Thermodynamic BA & Joint EL+BA Kinetic Stability (v4.1 FIX: eliminates anti-BA sign inversion!)
    # Previous v4 el_survival_proxy = sigmoid(z(log10(rank_ba/rank_el))) actively PENALIZED strong BA when EL was
    # matched (causing Stage 2 to lose on EL-matched tetramers). Joint geometric stability sqrt(p_el * p_ba) is
    # strictly monotonic (+1) in BOTH thermodynamic affinity (BA) and eluted-ligand presentation (EL)!
    if hla_pred.rank_el is not None and hla_pred.rank_el > 0.0:
        p_el_eff = min(0.9995, max(0.0005, _sigmoid(-1.15 * math.log(max(0.005, float(hla_pred.rank_el)) / 5.0))))
    elif p_presentation is not None:
        p_el_eff = min(0.9995, max(0.0005, float(p_presentation)))
    elif hla_pred.score_el is not None:
        p_el_eff = min(0.9995, max(0.0005, float(hla_pred.score_el)))
    else:
        p_el_eff = 0.15

    if hla_pred.rank_ba is not None and hla_pred.rank_ba > 0.0:
        p_ba_eff = min(0.9995, max(0.0005, _sigmoid(-1.15 * math.log(max(0.005, float(hla_pred.rank_ba)) / 5.0))))
    elif hla_pred.score_ba is not None:
        p_ba_eff = min(0.9995, max(0.0005, float(hla_pred.score_ba)))
    else:
        p_ba_eff = p_el_eff

    ba_el_joint_stability = math.sqrt(max(1e-8, p_el_eff * p_ba_eff))
    ba_rescue_excess = max(0.0, p_ba_eff - p_el_eff)

    # Legacy diagnostic el_survival_proxy retained ONLY for audit traceability (NEVER enters dm_intrinsic or Stage 2 v4.1!)
    if hla_pred.rank_el is not None and hla_pred.rank_ba is not None:
        delta_el_ba = math.log10(max(0.05, hla_pred.rank_ba) / max(0.05, hla_pred.rank_el))
    else:
        delta_el_ba = 0.0

    _LOCUS_FALLBACK_BG = {
        "DR": {"delta_el_ba_med": -0.15, "delta_el_ba_iqr": 0.65},
        "DP": {"delta_el_ba_med": -0.20, "delta_el_ba_iqr": 0.70},
        "DQ": {"delta_el_ba_med": -0.25, "delta_el_ba_iqr": 0.75},
        "OTHER": {"delta_el_ba_med": -0.15, "delta_el_ba_iqr": 0.70},
    }
    bg = (
        allele_bg_stats
        if (allele_bg_stats and "delta_el_ba_med" in allele_bg_stats and allele_bg_stats.get("delta_el_ba_iqr", 0.0) > 1e-4)
        else _LOCUS_FALLBACK_BG[prof.locus]
    )
    delta_el_ba_z = max(-3.5, min(3.5, (delta_el_ba - bg["delta_el_ba_med"]) / bg["delta_el_ba_iqr"]))
    delta_el_ba_gated = p_el_eff * delta_el_ba
    z_bounded = max(-3.0, min(2.0, delta_el_ba_z))
    el_survival_proxy = _sigmoid(0.95 * z_bounded)

    # 4. Direct kinetic stability t_half when provided; otherwise 80% pocket/H-bond physics + 20% joint EL+BA stability
    if hla_pred.stability_t_half_h is not None:
        t_half_score = 1.0 - math.exp(-max(0.05, hla_pred.stability_t_half_h) / 4.0)
        dm_intrinsic = 0.42 * t_half_score + 0.28 * pocket_coop + 0.14 * nt_hbond_integrity + 0.16 * ba_el_joint_stability
    else:
        dm_intrinsic = 0.34 * s1 + 0.24 * pocket_coop + 0.22 * nt_hbond_integrity + 0.20 * ba_el_joint_stability

    # 5. v4 FIX (DM-1): HLA-DQ2.5 alpha-53 deletion impairs DM-catalyzed CLIP removal (Fallang 2009) ->
    # NEVER artificially inflate weak DQ2.5 binders toward 0.78! Modulate gently downward unless pocket_coop is high.
    dm_str = prof.dm_stringency
    if dm_str < 0.99:
        clip_displacement_factor = 0.80 + 0.20 * dm_str + 0.15 * (1.0 - dm_str) * pocket_coop
        effective_dm_survival = dm_intrinsic * min(1.0, clip_displacement_factor)
    else:
        effective_dm_survival = dm_intrinsic

    return {
        "p1_pocket_fit": round(s1, 4),
        "pocket_cooperativity_4p": round(pocket_coop, 4),
        "mj_pocket_energy": round(mj_pocket, 4),
        "nt_hbond_integrity": round(nt_hbond_integrity, 4),
        "ba_thermodynamic_stability": round(p_ba_eff, 4),
        "ba_el_joint_stability": round(ba_el_joint_stability, 4),
        "ba_rescue_excess": round(ba_rescue_excess, 4),
        "delta_el_ba_cd4": round(delta_el_ba, 4),
        "delta_el_ba_gated": round(delta_el_ba_gated, 4),
        "delta_el_ba_z": round(delta_el_ba_z, 4),
        "el_survival_proxy": round(el_survival_proxy, 4),
        "allele_dm_stringency": round(dm_str, 3),
        "allele_expression_stoichiometry": round(float(get_allele_expression_stoichiometry(allele)["stoichiometry"]), 3),
        "cd4_dm_stability_score": round(min(1.0, max(0.0, effective_dm_survival)), 4),
    }
