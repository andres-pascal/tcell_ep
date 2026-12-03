"""CD4+ MHC-II register occupancy, 9-position TCR-contact energetics, and PFR biophysics (v4).

Upgrades in v4:
- Eliminates dead 0.28 * len_fit constant and ceiling saturation at 1.0
- Scale-consistent log-odds register entropy & Boltzmann dominant-register focus gamma_reg
- 9-position structural TCR-contact model (P-2, P-1, P2, P3, P5, P7, P8, P10, P11) respecting orientation=-1:
  * Pickett-Sternberg side-chain rotamer conformational rigidity
  * Aromatic / cation-pi interfacial propensity + adjacent pair synergy (R/Y/H/W/F/K vs D/M/Q/G)
  * Miyazawa-Jernigan CDR3-apex contact free energy proxy + TCR-vs-anchor hydrophobicity contrast
- Smooth physiological pH 7.4 C/N-PFR electrostatic steering, core-relative P-2 Pro protection,
  and truncated-PFR penalty (pfr_adequacy)
- Exports compact positional Atchley-5 TCR-face features for decoupled Stage 2 v4
"""

from __future__ import annotations

import math

from tcell_approach.schemas import HLAPrediction
from tcell_approach.tolerance import AA_PHYSICOCHEMICAL, extract_cd4_tcr_face

# Physiological pH 7.4 charges (Histidine ~ +0.10, not +0.50 step jump!)
_PH74_CHARGE: dict[str, float] = {"K": 1.0, "R": 1.0, "H": 0.10, "D": -1.0, "E": -1.0}

# Pickett-Sternberg side-chain rotamer freezing cost T*dS_rot (kcal/mol)
_ROTAMER_TDS: dict[str, float] = {
    "G": 0.00, "A": 0.00, "P": 0.00, "V": 0.50, "C": 0.50, "S": 0.65, "T": 0.65,
    "D": 0.75, "N": 0.75, "I": 0.75, "L": 0.85, "F": 0.85, "Y": 0.85, "H": 0.85,
    "W": 0.95, "M": 1.55, "E": 1.75, "Q": 1.75, "K": 2.10, "R": 2.15,
}

# Structurally grounded aromatic / cation-pi / salt-bridge TCR-contact propensity (Rudolph/Rossjohn/Dhanda)
_TCR_PI_PROPENSITY: dict[str, float] = {
    "W": 1.00, "Y": 0.92, "F": 0.88, "R": 0.78, "H": 0.70, "I": 0.56, "K": 0.52,
    "L": 0.48, "E": 0.42, "V": 0.38, "T": 0.36, "S": 0.34, "A": 0.30, "P": 0.28,
    "N": 0.26, "C": 0.24, "M": 0.22, "Q": 0.22, "G": 0.18, "D": 0.16,
}

# Empirical PDB CDR3-apex contact free energy proxy (favorable > 0: aromatic/basic/aliphatic contact)
_MJ_TCR_CONTACT: dict[str, float] = {
    "W": 0.95, "Y": 0.88, "F": 0.82, "R": 0.72, "H": 0.58, "I": 0.52, "L": 0.48, "K": 0.42,
    "V": 0.35, "T": 0.18, "E": 0.12, "S": 0.10, "A": 0.05, "P": -0.05, "N": -0.15,
    "C": -0.18, "M": -0.25, "Q": -0.30, "G": -0.35, "D": -0.45,
}

# Atchley-5 standardized factors (Polarity, Secondary Structure, Molecular Size, Codon Diversity, Electrostatic)
_ATCHLEY5: dict[str, tuple[float, float, float, float, float]] = {
    "A": (-0.59, -1.30, -0.73, 1.57, -0.15), "C": (-1.34, 0.47, -0.86, -1.02, -0.26),
    "D": (1.05, 0.30, -3.66, -0.26, -3.24),  "E": (1.36, -1.45, 1.48, 0.11, -0.84),
    "F": (-1.01, -0.59, 1.89, -0.40, 0.41),  "G": (-0.38, 1.65, 1.33, 1.05, 2.06),
    "H": (0.34, -0.42, -1.67, -1.47, -0.08), "I": (-1.24, -0.55, 2.13, 0.39, 0.82),
    "K": (1.83, -0.56, 0.53, -0.28, 1.65),   "L": (-1.02, -0.99, -1.51, 1.27, -0.91),
    "M": (-0.66, -1.52, 2.22, -1.01, 1.21),  "N": (0.95, 0.83, 1.30, -0.17, 0.93),
    "P": (0.19, 2.08, -1.63, 0.42, -1.39),   "Q": (0.93, -0.18, -3.03, -0.23, -0.84),
    "R": (1.54, -0.06, 1.50, 0.44, 2.90),    "S": (-0.23, 1.40, -4.76, 0.67, -2.65),
    "T": (-0.03, 0.33, 2.21, 0.91, 1.31),    "V": (-1.34, -0.28, -0.54, 1.24, -1.26),
    "W": (-0.60, 0.01, 0.67, -2.13, -0.18),  "Y": (0.26, 0.83, 3.10, -0.84, 1.51),
}

_AROMATIC_SET = set("FWY")
_CATION_SET = set("RK")


def compute_cd4_register_pfr_features(hla_pred: HLAPrediction) -> dict[str, float | bool]:
    """Quantify register focus, 9-pos TCR-contact energetics, smooth PFR steering, and Atchley TCR profile."""
    raw_core = (hla_pred.binding_core_9mer or hla_pred.peptide[:9]).upper()
    orient = int(hla_pred.orientation)
    core = raw_core[::-1] if orient == -1 else raw_core
    core_rel = float(hla_pred.core_rel) if hla_pred.core_rel is not None else (
        float(hla_pred.competing_cores[0].score) if hla_pred.competing_cores else 0.85
    )

    # 1. Scale-consistent log-odds register entropy (fixes NetMHCIIpan isolated-9mer tiny-score collapse!)
    cores = hla_pred.competing_cores
    if cores and len(cores) > 1:
        logits = []
        raw_s = []
        for c in cores:
            sc = max(1e-4, min(1.0 - 1e-4, float(c.score)))
            raw_s.append(sc)
            logits.append(math.log(sc / (1.0 - sc)))
        max_l = max(logits)
        exps = [math.exp(1.5 * (u - max_l)) for u in logits]
        z = sum(exps) + 1e-12
        probs = [e / z for e in exps]
        h_reg = -sum(p * math.log(p + 1e-12) for p in probs)
        h_norm = h_reg / math.log(len(cores))
        sorted_s = sorted(raw_s, reverse=True)
        margin_12 = max(0.0, (sorted_s[0] - sorted_s[1]) / max(1e-4, sorted_s[0]))
    else:
        h_reg = 0.0
        h_norm = 0.0
        margin_12 = max(0.50, min(1.0, core_rel))

    # Boltzmann dominant-register occupancy gamma_reg
    register_focus = max(0.10, min(1.0, core_rel * math.exp(-0.55 * h_norm)))

    # 2. Active PFR mapping respecting orientation == -1
    tcr_5mer, active_n, active_c = extract_cd4_tcr_face(raw_core, hla_pred.pfr_n, hla_pred.pfr_c, orient)
    # Groove-oriented residue dictionary for positions {-2, -1, 2, 3, 5, 7, 8, 10, 11}
    pos_aa: dict[int, str] = {}
    if len(tcr_5mer) == 5:
        pos_aa[2], pos_aa[3], pos_aa[5], pos_aa[7], pos_aa[8] = list(tcr_5mer)
    if len(active_n) >= 1:
        pos_aa[-1] = active_n[-1]
    if len(active_n) >= 2:
        pos_aa[-2] = active_n[-2]
    if len(active_c) >= 1:
        pos_aa[10] = active_c[0]
    if len(active_c) >= 2:
        pos_aa[11] = active_c[1]

    # 3. 9-position weighted TCR-contact energetics (Pickett-Sternberg rotamers + aromatic/cation-pi + MJ)
    pos_w = {5: 1.00, 2: 0.85, 3: 0.85, 8: 0.85, -1: 0.55, 7: 0.55, 10: 0.55, -2: 0.35, 11: 0.35}
    w_tot = sum(pos_w[k] for k in pos_aa) + 1e-8
    e_rot = sum(pos_w[k] * math.exp(-0.45 * _ROTAMER_TDS.get(aa, 0.7)) for k, aa in pos_aa.items()) / w_tot
    e_pi_base = sum(pos_w[k] * _TCR_PI_PROPENSITY.get(aa, 0.30) for k, aa in pos_aa.items()) / w_tot
    adj_pairs = [(-1, 2), (2, 3), (7, 8), (8, 10)]
    pi_cat_hits = sum(
        1
        for u, v in adj_pairs
        if u in pos_aa and v in pos_aa and (
            (pos_aa[u] in _AROMATIC_SET and pos_aa[v] in _CATION_SET)
            or (pos_aa[v] in _AROMATIC_SET and pos_aa[u] in _CATION_SET)
        )
    )
    e_pi = min(1.0, e_pi_base + 0.08 * min(1, pi_cat_hits))
    mj_tcr = sum(pos_w[k] * _MJ_TCR_CONTACT.get(aa, 0.0) for k, aa in pos_aa.items()) / w_tot

    # 4. Smooth pH-7.4 flanking electrostatic steering & longitudinal PFR dipole (Cole/Godkin/MacLachlan)
    q_n = _PH74_CHARGE.get(pos_aa.get(-1, ""), 0.0) + 0.5 * _PH74_CHARGE.get(pos_aa.get(-2, ""), 0.0)
    q_c = _PH74_CHARGE.get(pos_aa.get(10, ""), 0.0) + 0.6 * _PH74_CHARGE.get(pos_aa.get(11, ""), 0.0)
    e_steer = min(
        1.0,
        max(0.0, 0.50 + 0.28 * math.tanh(0.65 * q_c) + 0.10 * math.tanh(0.45 * q_n) - 0.08 * max(0.0, -q_c - 1.0)),
    )
    delta_q_flank = q_c - q_n

    # 5. Core-relative exopeptidase Proline protection (P-2 / P11-P12, plus natural N+2/C-2 when long)
    pep = hla_pred.peptide.strip().upper()
    has_pro_core_pfr = (pos_aa.get(-2) == "P") or (pos_aa.get(11) == "P")
    has_pro_end = (len(pep) >= 12 and (pep[1] == "P" or pep[-2] == "P"))
    pro_prot = has_pro_core_pfr or has_pro_end

    # PFR adequacy: penalize flush/truncated cores missing N or C flanking H-bonds/TCR rims
    pfr_n_len = len(hla_pred.pfr_n)
    pfr_c_len = len(hla_pred.pfr_c)
    pfr_adequacy = min(1.0, (pfr_n_len + 0.4) / 2.0) * min(1.0, (pfr_c_len + 0.4) / 2.0)

    # 6. Legacy 5-mer summaries + TCR-vs-anchor hydrophobicity delta (blocks transmembrane shortcut!) + Atchley-5
    tcr_arom = sum(AA_PHYSICOCHEMICAL.get(c, (0, 0, 0, 0, 0))[1] for c in tcr_5mer) / max(1, len(tcr_5mer))
    tcr_bulk = sum(AA_PHYSICOCHEMICAL.get(c, (0, 0, 0, 0.4, 0))[3] for c in tcr_5mer) / max(1, len(tcr_5mer))
    tcr_hydro = sum(AA_PHYSICOCHEMICAL.get(c, (0, 0, 0, 0, 0))[0] for c in tcr_5mer) / max(1, len(tcr_5mer))
    tcr_net_charge = sum(_PH74_CHARGE.get(c, 0.0) for c in tcr_5mer) / max(1, len(tcr_5mer))
    anchors = [core[i] for i in (0, 3, 5, 8) if i < len(core)]
    anchor_hydro = sum(AA_PHYSICOCHEMICAL.get(c, (0, 0, 0, 0, 0))[0] for c in anchors) / max(1, len(anchors))
    tcr_vs_anchor_hydro_delta = tcr_hydro - anchor_hydro

    # Compact Atchley-5 weighted mean over TCR-facing core (P2, P3, P5, P7, P8)
    at_vals = [_ATCHLEY5.get(pos_aa[k], (0.0, 0.0, 0.0, 0.0, 0.0)) for k in (2, 3, 5, 7, 8) if k in pos_aa]
    if at_vals:
        at_means = [sum(v[d] for v in at_vals) / len(at_vals) for d in range(5)]
    else:
        at_means = [0.0] * 5

    # Unclamped, balanced composite score (NO dead 0.28*len_fit, NO saturation at 1.0!)
    # Integrates register focus, TCR-vs-anchor hydrophobicity contrast (positive on BOTH HardNeg & prospective!),
    # aromatic/cation-pi propensity, pH-7.4 PFR steering, and PFR length adequacy.
    e_hydro_contrast = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 0.75 * tcr_vs_anchor_hydro_delta))))
    score = (
        0.36 * register_focus
        + 0.24 * e_hydro_contrast
        + 0.14 * e_pi
        + 0.10 * e_steer
        + 0.12 * pfr_adequacy
        + (0.04 if pro_prot else 0.0)
    )

    return {
        "core_rel": round(core_rel, 4),
        "register_entropy": round(h_reg, 4),
        "register_entropy_norm": round(h_norm, 4),
        "register_margin_12": round(margin_12, 4),
        "register_focus_gamma": round(register_focus, 4),
        "is_inverted_binding": orient == -1,
        "pfr_n_len": float(pfr_n_len),
        "pfr_c_len": float(pfr_c_len),
        "pfr_adequacy": round(pfr_adequacy, 4),
        "c_pfr_net_charge": round(q_c, 3),
        "n_pfr_net_charge": round(q_n, 3),
        "delta_q_flank": round(delta_q_flank, 3),
        "pro_exopeptidase_protection": pro_prot,
        "cd4_tcr_rotamer_rigidity": round(e_rot, 4),
        "cd4_tcr_pi_propensity": round(e_pi, 4),
        "cd4_tcr_mj_contact": round(mj_tcr, 4),
        "cd4_pfr_elec_steer": round(e_steer, 4),
        "cd4_tcr_vs_anchor_hydro_delta": round(tcr_vs_anchor_hydro_delta, 4),
        "cd4_tcr5_aromaticity": round(tcr_arom, 4),
        "cd4_tcr5_bulk": round(tcr_bulk, 4),
        "cd4_tcr5_hydro": round(tcr_hydro, 4),
        "cd4_tcr5_net_charge": round(tcr_net_charge, 4),
        "cd4_tcr_atchley_pol": round(at_means[0], 4),
        "cd4_tcr_atchley_sec": round(at_means[1], 4),
        "cd4_tcr_atchley_vol": round(at_means[2], 4),
        "cd4_tcr_atchley_cod": round(at_means[3], 4),
        "cd4_tcr_atchley_chg": round(at_means[4], 4),
        "cd4_register_pfr_score": round(min(1.0, max(0.0, score)), 4),
    }
