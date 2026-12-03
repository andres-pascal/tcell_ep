"""CPU-native 6-Step Antigen Presentation Cascade & 3D/Sequence APL for CD4+ MHC-II endosomal processing (v4).

Upgrades in v4:
- Fixes chimeric flank splice bug (never concatenates flank_n + flank_c across a non-existent bond!)
- P2-P1-P1' subsite specificity matrices for Cathepsins S, L, B, D (capturing dominant S2 hydrophobic pocket!)
- Proline- and topology-gated N-glycan-aware Legumain (AEP: N|[^P]) cleavage
- Sequence-only disulfide Cys redox / GILT (IFI30) dependence prior & unpaired free-Cys artifact detection
- Fast sequence-only local folding energy (IUPred-like contact propensity) + Rose (1985) RSA contrast when PDB is absent
- Auto-detects X-ray B-factor vs AlphaFold pLDDT sign (corr(bfac, sasa) > 0 => X-ray, invert!) + LRU PDB cache
- Preserves backward-compatible `destructive_core_cleavage == 0.0` invariant on hydrophobic cores without 3D PDB
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.SASA import ShrakeRupley

from tcell_approach.schemas import PeptideCandidate

_MAX_SASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

# Rose et al. (1985) mean fractional burial scale for sequence-only relative solvent accessibility
_ROSE_BURIAL: dict[str, float] = {
    "C": 0.91, "I": 0.88, "F": 0.88, "V": 0.86, "L": 0.85, "M": 0.85, "W": 0.85,
    "H": 0.78, "Y": 0.76, "A": 0.74, "G": 0.72, "T": 0.70, "S": 0.66, "R": 0.64,
    "P": 0.64, "N": 0.63, "D": 0.62, "Q": 0.62, "E": 0.62, "K": 0.52,
}

# Order-promoting vs disorder-promoting residue folding energy (TOP-IDP / IUPred stabilization proxy; <0 = folded)
_FOLD_PROP: dict[str, float] = {
    "W": -0.88, "F": -0.70, "Y": -0.51, "I": -0.49, "M": -0.40, "L": -0.33, "V": -0.12,
    "N": 0.01, "C": 0.02, "T": 0.06, "A": 0.06, "G": 0.17, "R": 0.18, "D": 0.19,
    "H": 0.30, "Q": 0.32, "K": 0.59, "S": 0.34, "E": 0.74, "P": 0.99,
}

# Endosomal Cathepsin P2-P1-P1' subsite log-odds (Biniossek 2011; Choe 2006)
_CAT_S_P2 = {"V": 1.3, "L": 1.2, "M": 1.0, "I": 0.9, "F": 0.7, "K": 0.5, "D": -1.5, "E": -1.5, "P": -1.8}
_CAT_S_P1 = {"K": 0.8, "R": 0.8, "Q": 0.6, "E": 0.5, "G": 0.5, "A": 0.4, "L": 0.4, "P": -2.0}
_CAT_L_P2 = {"F": 1.5, "Y": 1.3, "W": 1.1, "L": 1.1, "V": 0.8, "I": 0.6, "D": -1.5, "E": -1.5, "K": -1.2, "R": -1.2, "P": -1.8}
_CAT_B_P2 = {"R": 1.3, "F": 1.1, "V": 0.9, "Y": 0.8, "L": 0.8, "K": 0.5, "D": -1.4, "E": -1.4, "P": -1.8}
_CAT_B_P1 = {"G": 0.8, "R": 0.8, "K": 0.7, "A": 0.5, "Q": 0.4, "P": -2.0}
_CAT_D_P1 = {"L": 1.3, "F": 1.3, "Y": 1.1, "W": 1.0, "M": 0.8, "P": -2.0, "D": -1.5, "E": -1.5, "K": -1.5, "R": -1.5}
_CAT_D_P1P = {"L": 1.2, "F": 1.2, "Y": 1.0, "W": 1.0, "I": 0.9, "V": 0.8, "P": -2.2, "D": -1.4, "E": -1.4}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


@lru_cache(maxsize=64)
def _extract_structure_residue_stats_cached(pdb_path_str: str, chain_id: str) -> tuple[dict[int, dict[str, float]], bool]:
    """Cached per-residue relative SASA, B-factor/pLDDT, C-beta contacts, disulfide distance, and X-ray detection."""
    pdb_path = Path(pdb_path_str)
    parser = MMCIFParser(QUIET=True) if pdb_path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("ag", str(pdb_path))
    model = next(structure.get_models())
    chain = model[chain_id] if chain_id in model else next(model.get_chains())

    sr = ShrakeRupley()
    sr.compute(chain, level="R")

    residues = [r for r in chain.get_residues() if r.id[0] == " " and "CA" in r]
    if not residues:
        return {}, False

    cb_coords = []
    res_nums = []
    sg_coords = []
    for r in residues:
        res_nums.append(int(r.id[1]))
        atom = r["CB"] if "CB" in r else r["CA"]
        cb_coords.append(atom.get_coord())
        if r.get_resname().strip() == "CYS" and "SG" in r:
            sg_coords.append(r["SG"].get_coord())

    cb_arr = np.asarray(cb_coords, dtype=np.float64)
    diffs = cb_arr[:, None, :] - cb_arr[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    contacts = (dists < 8.0).sum(axis=1) - 1

    disulfide_centers: list[np.ndarray] = []
    if len(sg_coords) >= 2:
        sg_arr = np.asarray(sg_coords, dtype=np.float64)
        for i in range(len(sg_arr)):
            for j in range(i + 1, len(sg_arr)):
                if float(np.linalg.norm(sg_arr[i] - sg_arr[j])) < 2.5:
                    disulfide_centers.append(0.5 * (sg_arr[i] + sg_arr[j]))

    sasas_all = []
    bfacs_all = []
    stats: dict[int, dict[str, float]] = {}
    for idx, r in enumerate(residues):
        rnum = res_nums[idx]
        max_s = _MAX_SASA.get(r.get_resname().strip(), 200.0)
        rel_sasa = min(1.0, float(getattr(r, "sasa", 0.0)) / max_s)
        bfac = float(r["CA"].get_bfactor())
        sasas_all.append(rel_sasa)
        bfacs_all.append(bfac)
        min_ss = min(float(np.linalg.norm(cb_arr[idx] - c)) for c in disulfide_centers) if disulfide_centers else 99.0
        stats[rnum] = {
            "rel_sasa": rel_sasa,
            "bfactor_or_plddt": bfac,
            "cb_contacts": float(contacts[idx]),
            "min_disulfide_dist": min_ss,
        }

    # Auto-detect X-ray B-factor (higher = flexible -> positive corr with SASA) vs AlphaFold pLDDT (negative corr!)
    is_xray_bfac = False
    if len(sasas_all) >= 12 and float(np.std(bfacs_all)) > 1e-3 and float(np.std(sasas_all)) > 1e-3:
        corr = float(np.corrcoef(sasas_all, bfacs_all)[0, 1])
        is_xray_bfac = corr > 0.10
    return stats, is_xray_bfac


def _extract_structure_residue_stats(pdb_path: Path, chain_id: str) -> dict[int, dict[str, float]]:
    stats, _ = _extract_structure_residue_stats_cached(str(pdb_path.resolve()), chain_id)
    return stats


def _bond_protease_hazard(window: str, idx: int, is_oxidizing_loc: bool) -> tuple[float, float]:
    """Score scissile bond after residue `idx` (P2=idx-1, P1=idx, P1'=idx+1) for CatS/L/B/D & AEP."""
    if idx < 1 or idx + 1 >= len(window):
        return 0.0, 0.0
    p2, p1, p1p = window[idx - 1], window[idx], window[idx + 1]
    p1p_pro_block = -2.4 if p1p == "P" else 0.0

    z_s = 0.55 * _CAT_S_P2.get(p2, 0.0) + 0.25 * _CAT_S_P1.get(p1, 0.0) + 0.20 * p1p_pro_block
    z_l = 0.55 * _CAT_L_P2.get(p2, 0.0) + 0.25 * _CAT_S_P1.get(p1, 0.0) + 0.20 * p1p_pro_block
    z_b = 0.55 * _CAT_B_P2.get(p2, 0.0) + 0.25 * _CAT_B_P1.get(p1, 0.0) + 0.20 * p1p_pro_block
    z_d = 0.20 * (0.5 if p2 in "LFYWIV" else 0.0) + 0.45 * _CAT_D_P1.get(p1, 0.0) + 0.35 * _CAT_D_P1P.get(p1p, 0.0)

    h_cath = 1.0 - (
        (1.0 - 0.45 * _sigmoid(z_s - 0.45))
        * (1.0 - 0.30 * _sigmoid(z_l - 0.50))
        * (1.0 - 0.20 * _sigmoid(z_b - 0.45))
        * (1.0 - 0.25 * _sigmoid(z_d - 0.55))
    )

    # Legumain (AEP): strict Asn|[^P], strongly shielded if N-glycosylated (N-[^P]-[ST]) in secretory pathway!
    h_aep = 0.0
    if p1 == "N" and p1p != "P":
        is_nglyc = (idx + 2 < len(window)) and (window[idx + 2] in ("S", "T")) and is_oxidizing_loc
        h_aep = 0.12 if is_nglyc else 0.72
    return h_cath, h_aep


def _proteolysis_balance_v4(
    peptide: str,
    core_9mer: str,
    flank_n: str,
    flank_c: str,
    core_exposed: float,
    flank_exposed: float,
    has_3d: bool = False,
    subcellular_loc: str = "unknown",
) -> dict[str, float]:
    """Compute true-boundary flanking liberation vs destructive intra-core proteolysis (NO chimeric splice!)."""
    pep = peptide.upper()
    core = core_9mer.upper()
    fn = flank_n.upper()
    fc = flank_c.upper()
    is_ox_loc = subcellular_loc in {"secreted", "surface", "endosomal", "unknown"}

    # True physical boundary windows (never splice flank_n directly to flank_c!)
    w_n = (fn[-5:] + pep[:3]) if fn else ""
    w_c = (pep[-3:] + fc[:5]) if fc else ""
    w_core = (fn[-1:] if fn else "A") + core + (fc[:1] if fc else "A")

    flank_hazards: list[float] = []
    for w in (w_n, w_c):
        if len(w) >= 3:
            for i in range(1, len(w) - 1):
                hc, ha = _bond_protease_hazard(w, i, is_ox_loc)
                flank_hazards.append(1.0 - (1.0 - hc) * (1.0 - ha))

    core_cath_vals: list[float] = []
    core_aep_vals: list[float] = []
    for i in range(2, min(len(w_core) - 1, 9)):  # internal core bonds P2..P8
        hc, ha = _bond_protease_hazard(w_core, i, is_ox_loc)
        core_cath_vals.append(hc)
        core_aep_vals.append(ha)

    # Length-normalized productive flanking liberation (max/mean, never raw unnormalized count!)
    prod_raw = (0.60 * max(flank_hazards) + 0.40 * float(np.mean(flank_hazards))) if flank_hazards else 0.35
    productive = min(1.0, prod_raw * (0.45 + 0.55 * flank_exposed))

    # Rich accessibility-gated sequence hazard exported separately for Stage-2 ablation
    seq_core_cath = float(np.mean(core_cath_vals)) if core_cath_vals else 0.0
    seq_core_aep = max(core_aep_vals) if core_aep_vals else 0.0
    seq_destructive_hazard = min(1.0, (0.45 * seq_core_aep + 0.55 * seq_core_cath) * (0.35 + 0.65 * core_exposed))

    # Backward-compatible `destructive_core_cleavage`: strictly 0.0 on hydrophobic cores without 3D SASA & no Asn!
    aep_core_count = sum(1 for i in range(len(core)) if core[i] == "N" and (i + 1 >= len(core) or core[i + 1] != "P"))
    if has_3d and core_exposed > 0.45:
        destructive = min(1.0, (0.30 * seq_core_aep + 0.55 * seq_core_cath) * (0.4 + 0.6 * core_exposed))
    else:
        destructive = min(0.45, 0.14 * aep_core_count)

    balance = max(0.0, min(1.0, 0.55 + 0.40 * productive - 0.45 * destructive))
    return {
        "productive": productive,
        "destructive": destructive,
        "seq_destructive_hazard": seq_destructive_hazard,
        "seq_aep_core_hazard": seq_core_aep,
        "balance": balance,
    }


def _sequence_apl_and_redox(
    peptide: str,
    core_9mer: str,
    flank_n: str,
    flank_c: str,
    subcellular_loc: str,
) -> dict[str, float]:
    """Fast sequence-only Rose accessibility, TOP-IDP folding contrast, and GILT disulfide/free-Cys redox."""
    pep = peptide.upper()
    core = core_9mer.upper()
    fn = flank_n.upper()[-8:]
    fc = flank_c.upper()[:8]
    full = fn + pep + fc

    core_acc = float(np.mean([1.0 - _ROSE_BURIAL.get(a, 0.70) for a in core])) if core else 0.30
    core_fold = float(np.mean([_FOLD_PROP.get(a, 0.0) for a in core])) if core else 0.0

    flank_res = fn + fc
    if flank_res:
        flank_acc = float(np.mean([1.0 - _ROSE_BURIAL.get(a, 0.70) for a in flank_res]))
        flank_fold = float(np.mean([_FOLD_PROP.get(a, 0.0) for a in flank_res]))
        seq_apl_contrast = (flank_acc - core_acc) + 0.45 * (flank_fold - core_fold)
    else:
        flank_acc = 0.34
        seq_apl_contrast = 0.0

    # Goldilocks sequence folding stability (neither ultra-buried hydrophobic core nor completely disordered)
    seq_fold_goldilocks = math.exp(-0.5 * ((core_fold - (-0.15)) / 0.45) ** 2)

    # Disulfide Cys redox / GILT prior + unpaired free-Cys artifact detection
    cys_pos = [i for i, ch in enumerate(full) if ch == "C"]
    core_start = full.find(core)
    cys_in_core = [i for i in cys_pos if core_start >= 0 and (core_start - 2 <= i <= core_start + 10)]
    has_cys_pair = any(2 <= abs(cys_pos[i] - cys_pos[j]) <= 12 for i in range(len(cys_pos)) for j in range(i + 1, len(cys_pos)))
    is_ox = subcellular_loc in {"secreted", "surface", "endosomal"}
    seq_gilt_prior = min(1.0, (0.55 if (is_ox and len(cys_in_core) >= 2) else 0.0) + (0.35 if (is_ox and has_cys_pair) else 0.0))
    free_cys_risk = 1.0 if ("C" in pep and not (is_ox and has_cys_pair)) else 0.0

    return {
        "seq_core_acc": round(core_acc, 4),
        "seq_flank_acc": round(flank_acc, 4),
        "seq_apl_contrast": round(seq_apl_contrast, 4),
        "seq_fold_goldilocks": round(seq_fold_goldilocks, 4),
        "seq_gilt_disulfide_prior": round(seq_gilt_prior, 4),
        "free_cys_redox_risk": free_cys_risk,
    }


def compute_cd4_apl_3d_features(
    cand: PeptideCandidate,
    core_9mer: str,
    core_start_in_peptide: int = 0,
    pfr_n: str = "",
    pfr_c: str = "",
) -> dict[str, float | bool]:
    """Compute 6-step Antigen Presentation Cascade APL (3D PDB/AlphaFold when present + sequence physics always)."""
    loc_priors = {
        "secreted": 0.95,
        "surface": 0.92,
        "endosomal": 0.90,
        "cytosolic": 0.48,
        "nuclear": 0.40,
        "unknown": 0.65,
    }
    loc_prior = loc_priors.get(cand.subcellular_loc, 0.65)

    eff_flank_n = cand.flank_n or pfr_n
    eff_flank_c = cand.flank_c or pfr_c
    seq_phys = _sequence_apl_and_redox(cand.peptide, core_9mer, eff_flank_n, eff_flank_c, cand.subcellular_loc)

    has_3d = False
    core_sasa = seq_phys["seq_core_acc"]
    flank_sasa = seq_phys["seq_flank_acc"]
    core_contacts = 7.5
    min_ss_dist = 25.0
    plddt_contrast = 0.5

    if cand.pdb_path and Path(cand.pdb_path).exists():
        stats, is_xray_bfac = _extract_structure_residue_stats_cached(str(Path(cand.pdb_path).resolve()), cand.pdb_chain)
        if stats:
            has_3d = True
            start_res = (cand.source_position or 1) + core_start_in_peptide
            core_ids = [r for r in range(start_res, start_res + 9) if r in stats]
            flank_ids = [
                r
                for r in list(range(start_res - 5, start_res)) + list(range(start_res + 9, start_res + 14))
                if r in stats
            ]
            if core_ids:
                core_sasa = float(np.mean([stats[r]["rel_sasa"] for r in core_ids]))
                core_contacts = float(np.mean([stats[r]["cb_contacts"] for r in core_ids]))
                min_ss_dist = float(np.min([stats[r]["min_disulfide_dist"] for r in core_ids]))
                core_bfac = float(np.mean([stats[r]["bfactor_or_plddt"] for r in core_ids]))
                if flank_ids:
                    flank_sasa = float(np.mean([stats[r]["rel_sasa"] for r in flank_ids]))
                    flank_bfac = float(np.mean([stats[r]["bfactor_or_plddt"] for r in flank_ids]))
                    # v4 FIX: X-ray B-factors are HIGHER in flexible flanks; AlphaFold pLDDT is LOWER in flexible flanks!
                    delta_rigidity = (flank_bfac - core_bfac) if is_xray_bfac else (core_bfac - flank_bfac)
                    plddt_contrast = min(1.0, max(0.0, 0.5 + delta_rigidity / 35.0))

    goldilocks_contacts = math.exp(-0.5 * ((core_contacts - 7.5) / 4.2) ** 2)
    goldilocks_sasa = math.exp(-0.5 * ((core_sasa - 0.35) / 0.26) ** 2)
    flank_exposure_bonus = min(1.0, max(0.0, 0.5 + 1.2 * (flank_sasa - core_sasa)))

    gilt_disulfide_barrier = 1.0 if (min_ss_dist < 6.0 or seq_phys["seq_gilt_disulfide_prior"] >= 0.55) else 0.0
    gilt_penalty = 0.85 if min_ss_dist < 6.0 else 1.0

    prot = _proteolysis_balance_v4(
        cand.peptide,
        core_9mer,
        eff_flank_n,
        eff_flank_c,
        core_sasa,
        flank_sasa,
        has_3d=has_3d,
        subcellular_loc=cand.subcellular_loc,
    )

    if has_3d:
        apl_score = (
            0.25 * goldilocks_contacts
            + 0.20 * goldilocks_sasa
            + 0.14 * flank_exposure_bonus
            + 0.18 * prot["balance"]
            + 0.11 * loc_prior
            + 0.12 * plddt_contrast
        ) * gilt_penalty
    else:
        # Sequence-only 6-step presentation cascade score (active when flanks or subcellular_loc are provided!)
        seq_contrast_sig = _sigmoid(2.2 * seq_phys["seq_apl_contrast"])
        apl_score = (
            0.30 * seq_phys["seq_fold_goldilocks"]
            + 0.25 * seq_contrast_sig
            + 0.25 * prot["balance"]
            + 0.20 * loc_prior
        )

    return {
        "has_antigen_3d": has_3d,
        "has_flank_context": bool(cand.flank_n or cand.flank_c),
        "has_subcellular_context": cand.subcellular_loc != "unknown",
        "core_rel_sasa": round(core_sasa, 4),
        "flank_rel_sasa": round(flank_sasa, 4),
        "core_cb_contacts": round(core_contacts, 3),
        "min_disulfide_dist_a": round(min_ss_dist, 3),
        "gilt_disulfide_barrier": gilt_disulfide_barrier,
        "productive_flank_cleavage": round(prot["productive"], 4),
        "destructive_core_cleavage": round(prot["destructive"], 4),
        "seq_destructive_core_hazard": round(prot["seq_destructive_hazard"], 4),
        "seq_aep_core_hazard": round(prot["seq_aep_core_hazard"], 4),
        "subcellular_uptake_prior": round(loc_prior, 4),
        "seq_apl_contrast": seq_phys["seq_apl_contrast"],
        "seq_fold_goldilocks": seq_phys["seq_fold_goldilocks"],
        "seq_gilt_disulfide_prior": seq_phys["seq_gilt_disulfide_prior"],
        "free_cys_redox_risk": seq_phys["free_cys_redox_risk"],
        "cd4_apl_3d_score": round(min(1.0, max(0.0, apl_score)), 4),
    }
