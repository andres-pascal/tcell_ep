"""CPU-native 3D T-B Cooperation & Anti-BCR-Occlusion Guardrail (Sette 2008; Simitsek/Watts 1995).

Implements:
- Native protein/domain linked recognition (rejects linear 'beads-on-a-string' B-epitope assumptions).
- Ingests external conformational B-cell epitope residues (e.g. DiscoTope-3.0 / BepiPred-3.0) OR computes
  a fast CPU geometric protrusion index (ElliPro-style distance from centroid + high SASA) from PDB/AlphaFold DB.
- Goldilocks 3D spatial coupling kernel:
    * d_3D < 5.0 A (direct BCR paratope footprint overlap) -> PENALTY + FLAG_BCR_FOOTPRINT_OCCLUDED
    * 10.0 A <= d_3D <= 25.0 A inside same structural domain -> PEAK BONUS (flanking protease protection!)
    * d_3D > 35 A or incompatible intracellular compartment -> decay
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.SASA import ShrakeRupley

from tcell_approach.schemas import PeptideCandidate


@lru_cache(maxsize=64)
def _extract_ca_and_protrusion_cached(pdb_path_str: str, chain_id: str) -> tuple[dict[int, tuple[float, float, float]], tuple[int, ...]]:
    """Extract C-alpha 3D coordinates and CPU geometric protrusion B-cell patch candidates (cached)."""
    pdb_path = Path(pdb_path_str)
    parser = MMCIFParser(QUIET=True) if pdb_path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("ag", str(pdb_path))
    model = next(structure.get_models())
    chain = model[chain_id] if chain_id in model else next(model.get_chains())

    sr = ShrakeRupley()
    sr.compute(chain, level="R")

    ca_map: dict[int, tuple[float, float, float]] = {}
    sasa_map: dict[int, float] = {}
    for r in chain.get_residues():
        if r.id[0] == " " and "CA" in r:
            rnum = int(r.id[1])
            c = r["CA"].get_coord()
            ca_map[rnum] = (float(c[0]), float(c[1]), float(c[2]))
            sasa_map[rnum] = float(getattr(r, "sasa", 0.0))

    if not ca_map:
        return {}, ()

    coords = np.asarray(list(ca_map.values()), dtype=np.float64)
    centroid = coords.mean(axis=0)
    radii = {rnum: float(np.linalg.norm(np.asarray(c) - centroid)) for rnum, c in ca_map.items()}
    r_thresh = float(np.percentile(list(radii.values()), 75))
    s_thresh = float(np.percentile(list(sasa_map.values()), 65))
    inferred_bcell = tuple(r for r in ca_map if radii[r] >= r_thresh and sasa_map[r] >= s_thresh)
    return ca_map, inferred_bcell


def _extract_ca_and_protrusion(pdb_path: Path, chain_id: str) -> tuple[dict[int, np.ndarray], list[int]]:
    ca_raw, b_raw = _extract_ca_and_protrusion_cached(str(pdb_path.resolve()), chain_id)
    return {k: np.asarray(v, dtype=np.float64) for k, v in ca_raw.items()}, list(b_raw)


def goldilocks_bcr_distance_kernel(min_dist_angstrom: float, same_domain: bool = True) -> tuple[float, bool]:
    """Compute T-B coupling score from 3D distance to B-cell epitope patch (Simitsek 1995; Sette 2008).

    Returns (score in [0, 1], is_occluded_in_bcr_footprint).
    """
    if min_dist_angstrom < 5.0:
        # Steric occlusion inside high-affinity BCR footprint suppresses endosomal MHC-II loading!
        return 0.15, True
    if not same_domain:
        return 0.30, False
    # Peak protection & linked delivery at 10-25 A flanking the BCR footprint
    if 10.0 <= min_dist_angstrom <= 25.0:
        return 0.95, False
    if 5.0 <= min_dist_angstrom < 10.0:
        # Smooth ramp out of direct footprint boundary
        return round(0.40 + 0.55 * ((min_dist_angstrom - 5.0) / 5.0), 4), False
    # Gentle decay beyond 25 A within the same intact protein/domain
    decay = 0.95 * math.exp(-0.5 * ((min_dist_angstrom - 25.0) / 18.0) ** 2)
    return round(max(0.25, decay), 4), False


def compute_cd4_tb_cooperation_features(
    cand: PeptideCandidate,
    core_start_in_peptide: int = 0,
) -> dict[str, float | bool]:
    """Evaluate linked T-B cooperation potential and BCR steric occlusion guardrail on CPU."""
    # Surface/secreted native antigens are accessible to intact BCR capture; strict nuclear/cytosolic rarely are
    bcr_capture_compat = {
        "secreted": 1.00,
        "surface": 1.00,
        "endosomal": 0.70,
        "cytosolic": 0.25,
        "nuclear": 0.15,
        "unknown": 0.65,
    }.get(cand.subcellular_loc, 0.65)

    start_res = (cand.source_position or 1) + core_start_in_peptide
    core_res = list(range(start_res, start_res + 9))

    bcell_res = list(cand.bcell_epitope_residues)
    if not bcell_res and cand.bcell_scores_by_res:
        bcell_res = [r for r, sc in cand.bcell_scores_by_res.items() if sc >= 0.5]

    min_dist_a = 18.0  # neutral default when 3D structure is absent
    used_3d = False
    is_occluded = False

    if cand.pdb_path and Path(cand.pdb_path).exists():
        ca_map, inferred_b = _extract_ca_and_protrusion(Path(cand.pdb_path), cand.pdb_chain)
        target_b = [r for r in (bcell_res or inferred_b) if r in ca_map]
        core_coords = [ca_map[r] for r in core_res if r in ca_map]
        if core_coords and target_b:
            used_3d = True
            b_coords = np.stack([ca_map[r] for r in target_b])
            c_arr = np.stack(core_coords)
            # Minimum heavy C-alpha distance between CD4 core and B-cell epitope patch
            dmat = np.linalg.norm(c_arr[:, None, :] - b_coords[None, :, :], axis=-1)
            min_dist_a = float(np.min(dmat))
            # Check coarse structural co-domain proximity (centroid distance < 45 A)
            centroid_dist = float(np.linalg.norm(c_arr.mean(axis=0) - b_coords.mean(axis=0)))
            same_domain = centroid_dist < 45.0
            kernel_score, is_occluded = goldilocks_bcr_distance_kernel(min_dist_a, same_domain=same_domain)
        else:
            kernel_score, is_occluded = 0.55, False
    elif bcell_res:
        # Sequence-distance fallback when B-cell residues are provided without PDB
        seq_dist = min(abs(c - b) for c in core_res for b in bcell_res)
        # Rough conversion (~3.2 A per residue along extended chain, cap overlap at 0-1 residues)
        min_dist_a = float(seq_dist * 3.2)
        kernel_score, is_occluded = goldilocks_bcr_distance_kernel(min_dist_a, same_domain=(seq_dist <= 80))
    else:
        kernel_score = 0.55

    tb_score = min(1.0, max(0.0, kernel_score * bcr_capture_compat))
    return {
        "tb_used_3d": used_3d,
        "tb_min_dist_bcell_a": round(min_dist_a, 3),
        "tb_bcr_footprint_occluded": is_occluded,
        "tb_bcr_capture_compat": round(bcr_capture_compat, 3),
        "cd4_tb_cooperation_score": round(tb_score, 4),
    }
