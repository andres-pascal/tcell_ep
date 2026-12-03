"""Tier 2 optional CPU 3D structural modeling (PANDORA 2.1 + Modeller 10.8) & pure-CPU GNM dynamics.

Implements:
- PandoraCPUAdapter: executes pandora-run (natively or via WSL2 Ubuntu-24.04 with Modeller 10.8)
  for Top-K pMHC-I and pMHC-II finalists, returning the lowest-molpdf PDB model, 3D peptide
  TCR-facing solvent-accessible surface area (SASA), and GNM catch-bond spring proxy.
- GaussianNetworkModelCPU: pure NumPy/SciPy Kirchhoff Elastic Network Model (milliseconds on CPU)
  measuring anchor-pocket rigidity vs central bulge flexibility.
"""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser, Superimposer
from Bio.PDB.SASA import ShrakeRupley

from tcell_approach.adapters.base import SubprocessRunner
from tcell_approach.schemas import TrackType

_AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
# Max theoretical side-chain + residue SASA (Tien et al., PLoS ONE 2013, A^2)
_MAX_RES_SASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

_APOLAR_RES3 = {"PHE", "TRP", "TYR", "ILE", "LEU", "VAL", "MET", "ALA", "PRO"}
_RES3_CHARGE = {"ARG": 1.0, "LYS": 1.0, "HIS": 0.35, "ASP": -1.0, "GLU": -1.0}
_RES3_POLARITY = {
    "ASP": -0.9, "GLU": -0.9, "ARG": 0.9, "LYS": 0.9, "HIS": 0.5,
    "ASN": 0.4, "GLN": 0.4, "SER": 0.3, "THR": 0.25, "TYR": 0.1,
    "TRP": -0.1, "PHE": -0.6, "ILE": -0.7, "LEU": -0.7, "VAL": -0.6, "MET": -0.4,
}


@dataclass
class Differential3DContrast:
    """Paired 3D structural contrast between candidate pMHC and WT / nearest critical-organ self s*."""

    candidate_peptide: str
    reference_peptide: str
    reference_role: str  # "wt_neoantigen" | "critical_organ_self"
    canonical_allele: str
    mhc_class: str
    groove_align_rmsd: float
    tcr_backbone_bulge_rmsd: float
    apex_shift_angstrom: float
    delta_tcr_sasa: float
    delta_apolar_tcr_sasa: float
    tcr_electrostatic_cosine: float
    delta_gnm_anchor_rigidity: float
    delta_gnm_bulge_msf: float
    delta_pmhc_contacts_45a: int
    structural_mimicry_veto: bool = False
    status: str = "OK"
    error_message: str | None = None

try:
    import PANDORA  # type: ignore[import-not-found]

    _HAS_PANDORA = True
except ImportError:
    _HAS_PANDORA = False


@dataclass
class PandoraModelResult:
    peptide: str
    canonical_allele: str
    mhc_class: str
    pdb_path: Path | None
    peptide_sasa_total: float
    tcr_facing_sasa_total: float
    tcr_facing_sasa_fraction: float
    gnm_anchor_rigidity: float
    gnm_bulge_window: float
    catch_bond_spring_proxy: float
    status: str = "OK"
    error_message: str | None = None


def locate_cached_structure(uniprot_id: str, cache_dir: str | Path) -> Path | None:
    """Resolve pre-downloaded AlphaFold DB or PDB structure locally (no live network calls)."""
    base = Path(cache_dir)
    for pattern in (
        f"AF-{uniprot_id}-F1-model_v4.pdb",
        f"AF-{uniprot_id}-F1-model_v4.cif",
        f"{uniprot_id}.pdb",
        f"{uniprot_id}.cif",
    ):
        candidate = base / pattern
        if candidate.exists():
            return candidate
    return None


def compute_pmhc_peptide_sasa(
    pdb_path: str | Path,
    peptide_chain: str = "P",
    mhc_class: str = "I",
    core_start_idx: int = 0,
) -> dict[str, float]:
    """Compute real 3D SASA (total, TCR-facing, and apolar TCR-facing) respecting MHC-II core_start_idx."""
    p = Path(pdb_path)
    parser = MMCIFParser(QUIET=True) if p.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    struct = parser.get_structure("pmhc", str(p))
    model = next(struct.get_models())

    sr = ShrakeRupley()
    sr.compute(model, level="R")

    if peptide_chain not in model:
        chains = sorted(
            [c for c in model.get_chains()],
            key=lambda c: sum(1 for r in c.get_residues() if r.id[0] == " "),
        )
        if not chains:
            return {
                "peptide_sasa_total": 0.0,
                "tcr_facing_sasa_total": 0.0,
                "tcr_apolar_sasa_total": 0.0,
                "tcr_facing_sasa_fraction": 0.0,
            }
        p_chain = chains[0]
    else:
        p_chain = model[peptide_chain]

    res_list = [r for r in p_chain.get_residues() if r.id[0] == " "]
    if not res_list:
        return {
            "peptide_sasa_total": 0.0,
            "tcr_facing_sasa_total": 0.0,
            "tcr_apolar_sasa_total": 0.0,
            "tcr_facing_sasa_fraction": 0.0,
        }

    sasas = [float(getattr(r, "sasa", 0.0)) for r in res_list]
    resnames = [r.get_resname().strip().upper() for r in res_list]
    total_sasa = sum(sasas)
    L = len(sasas)
    if mhc_class == "I":
        tcr_idxs = list(range(3, max(4, L - 1))) if L >= 5 else list(range(L))
    else:
        # FIXED MHC-II indexing (v4): exclude anchors P1/P4/P6/P9 AND long overhanging tails (k <= -3 or k >= 12)
        anchor_idxs = {core_start_idx + i for i in (0, 3, 5, 8)}
        tcr_idxs = [
            idx for idx in range(L)
            if (idx not in anchor_idxs) and (-2 <= (idx - core_start_idx) <= 11)
        ]
        if not tcr_idxs:
            tcr_idxs = [idx for idx in range(L) if idx not in anchor_idxs]

    tcr_sasa = sum(sasas[i] for i in tcr_idxs)
    tcr_apolar = sum(sasas[i] for i in tcr_idxs if resnames[i] in _APOLAR_RES3)

    return {
        "peptide_sasa_total": round(total_sasa, 2),
        "tcr_facing_sasa_total": round(tcr_sasa, 2),
        "tcr_apolar_sasa_total": round(tcr_apolar, 2),
        "tcr_facing_sasa_fraction": round(tcr_sasa / max(1e-6, total_sasa), 4),
    }


class GaussianNetworkModelCPU:
    """Pure NumPy/SciPy Elastic Network Model (GNM) estimating per-residue conformational fluctuations (RMSF proxy)."""

    def __init__(self, cutoff_angstrom: float = 10.0) -> None:
        self.cutoff = cutoff_angstrom

    def compute_relative_msf(self, ca_coords: np.ndarray) -> np.ndarray:
        """Compute normalized mean-square fluctuations from Kirchhoff matrix pseudoinverse (milliseconds on CPU)."""
        coords = np.asarray(ca_coords, dtype=np.float64)
        n = len(coords)
        if n <= 2:
            return np.ones(n, dtype=np.float64)
        diffs = coords[:, None, :] - coords[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        adj = ((dists > 0.0) & (dists <= self.cutoff)).astype(np.float64)
        kirchhoff = np.diag(adj.sum(axis=1)) - adj

        eigvals, eigvecs = np.linalg.eigh(kirchhoff)
        pos_mask = eigvals > 1e-6
        if not np.any(pos_mask):
            return np.ones(n, dtype=np.float64)
        inv_eig = 1.0 / eigvals[pos_mask]
        msf = (eigvecs[:, pos_mask] ** 2) @ inv_eig
        return msf / (np.mean(msf) + 1e-12)

    def score_pmhc_catch_bond_proxy(
        self,
        pdb_path: str | Path,
        peptide_chain: str = "P",
        mhc_class: str = "I",
        core_start_idx: int = 0,
    ) -> dict[str, float]:
        """Compute anchor rigidity vs central bulge adaptability proxy on a 3D pMHC-I or pMHC-II complex on CPU."""
        p = Path(pdb_path)
        parser = MMCIFParser(QUIET=True) if p.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
        struct = parser.get_structure("pmhc", str(p))
        model = next(struct.get_models())

        target_chain_id = peptide_chain
        if target_chain_id not in model:
            chains = sorted(
                [c for c in model.get_chains()],
                key=lambda c: sum(1 for r in c.get_residues() if r.id[0] == " "),
            )
            if chains:
                target_chain_id = chains[0].id

        all_ca = []
        pep_indices = []
        for chain in model.get_chains():
            for res in chain.get_residues():
                if res.id[0] == " " and "CA" in res:
                    if chain.id == target_chain_id:
                        pep_indices.append(len(all_ca))
                    all_ca.append(res["CA"].get_coord())

        if not pep_indices:
            return {
                "anchor_msf": 1.0,
                "bulge_msf": 1.0,
                "anchor_rigidity": 0.5,
                "bulge_flexibility_window": 0.5,
                "catch_bond_spring_proxy": 0.5,
            }

        msf = self.compute_relative_msf(np.asarray(all_ca))
        pep_msf = msf[pep_indices]
        L = len(pep_msf)
        if mhc_class == "II":
            # FIXED MHC-II anchor/TCR indexing: P1/P4/P6/P9 anchors vs P2/P3/P5/P7/P8 TCR-facing core
            anc_idx = [core_start_idx + i for i in (0, 3, 5, 8) if 0 <= core_start_idx + i < L]
            tcr_idx = [core_start_idx + i for i in (1, 2, 4, 6, 7) if 0 <= core_start_idx + i < L]
            anchor_msf = float(np.mean(pep_msf[anc_idx])) if anc_idx else float(np.mean(pep_msf))
            center_msf = float(np.mean(pep_msf[tcr_idx])) if tcr_idx else anchor_msf
        else:
            anchor_msf = float(np.mean([pep_msf[min(1, L - 1)], pep_msf[-1]]))
            center_msf = float(np.mean(pep_msf[2 : max(3, L - 1)])) if L >= 4 else anchor_msf

        anchor_rigidity = float(np.exp(-0.7 * anchor_msf))
        bulge_window = float(np.exp(-0.5 * ((center_msf - 1.05) / 0.65) ** 2))
        proxy = round(min(1.0, max(0.0, 0.55 * anchor_rigidity + 0.45 * bulge_window)), 4)

        return {
            "anchor_msf": round(anchor_msf, 4),
            "bulge_msf": round(center_msf, 4),
            "anchor_rigidity": round(anchor_rigidity, 4),
            "bulge_flexibility_window": round(bulge_window, 4),
            "catch_bond_spring_proxy": proxy,
        }


def _extract_pmhc_chains(pdb_path: Path, peptide_chain: str = "P"):
    parser = MMCIFParser(QUIET=True) if pdb_path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    struct = parser.get_structure("pmhc", str(pdb_path))
    model = next(struct.get_models())
    sr = ShrakeRupley()
    sr.compute(model, level="R")
    chains = [c for c in model.get_chains()]
    if peptide_chain in model:
        p_chain = model[peptide_chain]
    else:
        p_chain = min(chains, key=lambda c: sum(1 for r in c.get_residues() if r.id[0] == " "))
    mhc_chains = [c for c in chains if c.id != p_chain.id]
    return model, p_chain, mhc_chains


def _count_pmhc_heavy_contacts(p_chain, mhc_chains, cutoff: float = 4.5) -> int:
    p_coords = np.array(
        [a.get_coord() for r in p_chain.get_residues() if r.id[0] == " " for a in r.get_atoms() if a.element != "H"],
        dtype=np.float64,
    )
    m_coords = np.array(
        [
            a.get_coord()
            for mc in mhc_chains
            for r in mc.get_residues()
            if r.id[0] == " "
            for a in r.get_atoms()
            if a.element != "H"
        ],
        dtype=np.float64,
    )
    if len(p_coords) == 0 or len(m_coords) == 0:
        return 0
    # Vectorized heavy-atom contact count (< 4.5 A)
    d2 = np.sum((p_coords[:, None, :] - m_coords[None, :, :]) ** 2, axis=-1)
    return int(np.sum(d2 <= cutoff * cutoff))


def compute_3d_differential_contrast(
    cand_pdb: str | Path,
    ref_pdb: str | Path,
    candidate_peptide: str,
    reference_peptide: str,
    canonical_allele: str,
    mhc_class: str = "I",
    cand_core_start: int = 0,
    ref_core_start: int = 0,
    reference_role: str = "critical_organ_self",
    ref_scrna_p99: float = 0.0,
) -> Differential3DContrast:
    """Superpose candidate vs reference (WT or s*) pMHC on the MHC binding groove and quantify 3D contrast.

    Computes TCR-facing bulge RMSD, vertical apex shift, ΔTCR-SASA, pure-CPU 3D electrostatic surface
    field cosine (detecting MAGE-A3 vs TTN mimicry vs charge-inversion altered-self), ΔGNM rigidity,
    and heavy-atom pMHC contact count delta.
    """
    c_path, r_path = Path(cand_pdb), Path(ref_pdb)
    _, c_pep, c_mhc = _extract_pmhc_chains(c_path)
    _, r_pep, r_mhc = _extract_pmhc_chains(r_path)

    # 1. Superpose MHC binding groove CA atoms (alpha1/alpha2 for Class I; alpha1+beta1 for Class II)
    if mhc_class == "II" and len(c_mhc) >= 2 and len(r_mhc) >= 2:
        # FIXED Class II groove truncation: take up to 85 alpha1 + 92 beta1 residues per chain
        # instead of truncating the concatenated list at [:180] (which dropped beta1 on unclipped PDBs!)
        c_mhc_ca = []
        r_mhc_ca = []
        for idx_ch, (cm, rm) in enumerate(zip(c_mhc[:2], r_mhc[:2])):
            cap = 85 if idx_ch == 0 else 92
            ca_c = [r["CA"] for r in cm.get_residues() if r.id[0] == " " and "CA" in r][:cap]
            ca_r = [r["CA"] for r in rm.get_residues() if r.id[0] == " " and "CA" in r][:cap]
            k_m = min(len(ca_c), len(ca_r))
            c_mhc_ca.extend(ca_c[:k_m])
            r_mhc_ca.extend(ca_r[:k_m])
        n_align = min(len(c_mhc_ca), len(r_mhc_ca))
    else:
        c_mhc_ca = [r["CA"] for mc in c_mhc for r in list(mc.get_residues())[:180] if r.id[0] == " " and "CA" in r]
        r_mhc_ca = [r["CA"] for mc in r_mhc for r in list(mc.get_residues())[:180] if r.id[0] == " " and "CA" in r]
        n_align = min(len(c_mhc_ca), len(r_mhc_ca), 180)
    groove_rmsd = 0.0
    if n_align >= 20:
        sup = Superimposer()
        sup.set_atoms(c_mhc_ca[:n_align], r_mhc_ca[:n_align])
        # Transform ALL atoms of reference complex into candidate MHC groove frame
        r_all_atoms = [a for mc in [r_pep, *r_mhc] for r in mc.get_residues() for a in r.get_atoms()]
        sup.apply(r_all_atoms)
        groove_rmsd = float(sup.rms or 0.0)

    c_res = [r for r in c_pep.get_residues() if r.id[0] == " " and "CA" in r]
    r_res = [r for r in r_pep.get_residues() if r.id[0] == " " and "CA" in r]

    def _tcr_indices(L: int, c_start: int) -> list[int]:
        if mhc_class == "I":
            return list(range(3, max(4, L - 1))) if L >= 5 else list(range(L))
        return [c_start + i for i in (1, 2, 4, 6, 7) if 0 <= c_start + i < L]

    c_tcr_idx = _tcr_indices(len(c_res), cand_core_start)
    r_tcr_idx = _tcr_indices(len(r_res), ref_core_start)
    c_tcr_ca = np.array([c_res[i]["CA"].get_coord() for i in c_tcr_idx], dtype=np.float64)
    r_tcr_ca = np.array([r_res[i]["CA"].get_coord() for i in r_tcr_idx], dtype=np.float64)

    # 2. Central bulge backbone CA RMSD (aligning central residues when lengths match or differ by <= 2)
    m_len = min(len(c_tcr_ca), len(r_tcr_ca))
    if m_len > 0:
        c_off = (len(c_tcr_ca) - m_len) // 2
        r_off = (len(r_tcr_ca) - m_len) // 2
        diff_ca = c_tcr_ca[c_off : c_off + m_len] - r_tcr_ca[r_off : r_off + m_len]
        bulge_rmsd = float(np.sqrt(np.mean(np.sum(diff_ca ** 2, axis=-1))))
    else:
        bulge_rmsd = 0.0

    # 3. Vertical apex shift normal to MHC groove floor (vector from MHC groove centroid -> peptide centroid)
    mhc_center = np.mean([a.get_coord() for a in c_mhc_ca[:n_align]], axis=0) if n_align > 0 else np.zeros(3)
    pep_center = np.mean(c_tcr_ca, axis=0) if len(c_tcr_ca) > 0 else np.array([0.0, 0.0, 1.0])
    normal_vec = pep_center - mhc_center
    normal_vec = normal_vec / (float(np.linalg.norm(normal_vec)) + 1e-8)
    c_apex = float(np.max((c_tcr_ca - mhc_center) @ normal_vec)) if len(c_tcr_ca) > 0 else 0.0
    r_apex = float(np.max((r_tcr_ca - mhc_center) @ normal_vec)) if len(r_tcr_ca) > 0 else 0.0
    apex_shift = c_apex - r_apex

    # 4. Pure-CPU 3D TCR-facing electrostatic/polarity surface field cosine on probe plane 4.5 A above peptide
    def _surface_field(res_list, idxs, probe_pts: np.ndarray) -> np.ndarray:
        vals = np.zeros(len(probe_pts), dtype=np.float64)
        for idx in idxs:
            res = res_list[idx]
            rn = res.get_resname().strip().upper()
            q = _RES3_CHARGE.get(rn, 0.0) + 0.45 * _RES3_POLARITY.get(rn, 0.0)
            sasa_w = min(1.5, float(getattr(res, "sasa", 20.0)) / 80.0)
            # Use side-chain centroid (CB or mean non-backbone heavy atom) for true surface projection
            sc_atoms = [a.get_coord() for a in res.get_atoms() if a.name not in {"N", "CA", "C", "O"} and a.element != "H"]
            center = np.mean(sc_atoms, axis=0) if sc_atoms else res["CA"].get_coord()
            dists = np.linalg.norm(probe_pts - center[None, :], axis=-1) + 1.5
            # Screened Debye-Huckel Coulomb potential (kappa ~ 0.125 A^-1 at physiological 150 mM NaCl)
            vals += (q * sasa_w) * np.exp(-0.125 * dists) / dists
        return vals

    if len(c_tcr_ca) > 0:
        if mhc_class == "II" and len(c_tcr_ca) >= 2:
            # Class II 2D Debye-Huckel grid (7 x 5 probes at z_rim + 4.0 A above the flat PPII groove!)
            p_axis = c_tcr_ca[-1] - c_tcr_ca[0]
            p_axis = p_axis - np.dot(p_axis, normal_vec) * normal_vec
            p_norm = float(np.linalg.norm(p_axis))
            u_vec = p_axis / p_norm if p_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
            v_vec = np.cross(normal_vec, u_vec)
            v_norm = float(np.linalg.norm(v_vec))
            v_vec = v_vec / v_norm if v_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
            center_plane = pep_center + 4.0 * normal_vec
            grid_pts = [
                center_plane + du * u_vec + dv * v_vec
                for du in np.linspace(-10.5, 10.5, 7)
                for dv in np.linspace(-6.0, 6.0, 5)
            ]
            probes = np.asarray(grid_pts, dtype=np.float64)
        else:
            # Build 3D TCR-contact probe points 4.0 A and 6.0 A above aligned peptide CA coordinates
            probes = np.vstack([c_tcr_ca + 4.0 * normal_vec[None, :], c_tcr_ca + 6.0 * normal_vec[None, :]])
        f_c = _surface_field(c_res, c_tcr_idx, probes)
        f_r = _surface_field(r_res, r_tcr_idx, probes)
        n_c, n_r = float(np.linalg.norm(f_c)), float(np.linalg.norm(f_r))
        elec_cos = float(np.dot(f_c, f_r) / (n_c * n_r)) if (n_c > 1e-8 and n_r > 1e-8) else 0.0
    else:
        elec_cos = 0.0

    # 5. SASA, GNM rigidity, and heavy-atom contact deltas
    c_sasa = compute_pmhc_peptide_sasa(c_path, mhc_class=mhc_class, core_start_idx=cand_core_start)
    r_sasa = compute_pmhc_peptide_sasa(r_path, mhc_class=mhc_class, core_start_idx=ref_core_start)
    gnm = GaussianNetworkModelCPU()
    c_gnm = gnm.score_pmhc_catch_bond_proxy(c_path, mhc_class=mhc_class, core_start_idx=cand_core_start)
    r_gnm = gnm.score_pmhc_catch_bond_proxy(r_path, mhc_class=mhc_class, core_start_idx=ref_core_start)
    c_contacts = _count_pmhc_heavy_contacts(c_pep, c_mhc)
    r_contacts = _count_pmhc_heavy_contacts(r_pep, r_mhc)

    # Hard structural mimicry safety veto against critical-organ self-peptides (e.g. MAGE-A3 vs Titin!)
    if mhc_class == "II" and m_len > 0:
        # Class II peptides adopt a flat conserved PPII backbone (CA RMSD ~ 0.1-0.4 A even for unrelated sequences!);
        # measure side-chain centroid RMSD on TCR-facing positions to prevent false-positive mimicry vetoes!
        def _sc_center(res) -> np.ndarray:
            sc = [a.get_coord() for a in res.get_atoms() if a.name not in {"N", "CA", "C", "O"} and a.element != "H"]
            return np.mean(sc, axis=0) if sc else res["CA"].get_coord()

        c_off = (len(c_tcr_idx) - m_len) // 2
        r_off = (len(r_tcr_idx) - m_len) // 2
        sc_diffs = [
            _sc_center(c_res[c_tcr_idx[c_off + k]]) - _sc_center(r_res[r_tcr_idx[r_off + k]])
            for k in range(m_len)
        ]
        sc_rmsd = float(np.sqrt(np.mean(np.sum(np.asarray(sc_diffs) ** 2, axis=-1))))
        mimicry_veto = bool(
            reference_role == "critical_organ_self"
            and ref_scrna_p99 >= 10.0
            and sc_rmsd < 1.15
            and elec_cos > 0.85
        )
    else:
        mimicry_veto = bool(
            reference_role == "critical_organ_self"
            and ref_scrna_p99 >= 10.0
            and bulge_rmsd < 1.25
            and elec_cos > 0.80
        )

    return Differential3DContrast(
        candidate_peptide=candidate_peptide,
        reference_peptide=reference_peptide,
        reference_role=reference_role,
        canonical_allele=canonical_allele,
        mhc_class=mhc_class,
        groove_align_rmsd=round(groove_rmsd, 3),
        tcr_backbone_bulge_rmsd=round(bulge_rmsd, 3),
        apex_shift_angstrom=round(apex_shift, 3),
        delta_tcr_sasa=round(c_sasa["tcr_facing_sasa_total"] - r_sasa["tcr_facing_sasa_total"], 2),
        delta_apolar_tcr_sasa=round(c_sasa["tcr_apolar_sasa_total"] - r_sasa["tcr_apolar_sasa_total"], 2),
        tcr_electrostatic_cosine=round(elec_cos, 4),
        delta_gnm_anchor_rigidity=round(c_gnm["anchor_rigidity"] - r_gnm["anchor_rigidity"], 4),
        delta_gnm_bulge_msf=round(c_gnm["bulge_msf"] - r_gnm["bulge_msf"], 4),
        delta_pmhc_contacts_45a=c_contacts - r_contacts,
        structural_mimicry_veto=mimicry_veto,
        status="OK",
    )


class PandoraCPUAdapter:
    """Tier 2 CPU homology modeling wrapper for PANDORA 2.1 + Modeller 10.8 (Top-K finalists)."""

    def __init__(
        self,
        binary_path: str = "$HOME/miniconda3/envs/tcell_bio/bin/pandora-run",
        runner: SubprocessRunner | None = None,
        loop_models: int = 2,
        clip_c_domain: bool = True,
    ) -> None:
        self.binary_path = binary_path
        self.runner = runner or SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04")
        self.loop_models = loop_models
        self.clip_c_domain = clip_c_domain

    def is_available(self) -> bool:
        mode = self.runner.resolve_mode()
        if mode == "native":
            return _HAS_PANDORA or Path(self.binary_path).exists() or shutil.which("pandora-run") is not None
        if mode == "wsl2":
            try:
                res = self.runner.run(["test", "-x", self.binary_path], timeout_s=10)
                return res.returncode == 0
            except Exception:
                return False
        return False

    @staticmethod
    def _format_pandora_allele(canonical_allele: str, track: TrackType) -> str:
        # PANDORA expects 'HLA-A*02:01' for Class I, or comma-separated alpha,beta for Class II
        if track == TrackType.CD4 and "-" in canonical_allele.replace("HLA-", ""):
            parts = canonical_allele.replace("HLA-", "").split("-")
            return ",".join(f"HLA-{p}" for p in parts)
        if track == TrackType.CD4 and canonical_allele.startswith("HLA-DRB"):
            return f"HLA-DRA*01:01,{canonical_allele}"
        return canonical_allele

    def model_pmhc(
        self,
        peptide: str,
        canonical_allele: str,
        track: TrackType,
        output_dir: str | Path,
        core_start_idx: int = 0,
        timeout_s: int = 300,
    ) -> PandoraModelResult:
        """Model a single 3D pMHC complex on CPU with PANDORA + Modeller 10.8 and score SASA + GNM."""
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        pep = peptide.strip().upper()
        mhc_class = "I" if track == TrackType.CD8 else "II"
        case_id = f"{pep}_{canonical_allele.replace('*', '').replace(':', '').replace('-', '_')}"
        pandora_allele = self._format_pandora_allele(canonical_allele, track)

        if track == TrackType.CD8:
            anchors_list = [2, len(pep)]
        else:
            # 1-based anchor indices P1, P4, P6, P9 from NetMHCIIpan core offset
            p1 = core_start_idx + 1
            anchors_list = [p1, p1 + 3, p1 + 5, p1 + 8]

        alleles_list = [a.strip() for a in pandora_allele.split(",") if a.strip()]
        cli_out = self.runner.to_wsl_path(out_root) if self.runner.resolve_mode() == "wsl2" else str(out_root)
        bin_dir = str(Path(self.binary_path).parent).replace("\\", "/")
        py_bin = f"{bin_dir}/python"

        # Call PANDORA Python API directly (bypasses PANDORA 2.1.0b2 `pandora-run` CLI bug that ignores `-m II`!)
        py_code = (
            "import os; "
            f"os.makedirs({cli_out!r}, exist_ok=True); os.chdir({cli_out!r}); "
            "from PANDORA import Target, Pandora, Database; "
            "db = Database.load(); "
            f"t = Target(id={case_id!r}, allele_type={alleles_list!r}, peptide={pep!r}, "
            f"MHC_class={mhc_class!r}, anchors={anchors_list!r}, use_netmhcpan=False); "
            "case = Pandora.Pandora(t, db); "
            f"case.model(n_loop_models={int(self.loop_models)}, clip_C_domain={bool(self.clip_c_domain)})"
        )
        cmd = [
            "env",
            f"PATH={bin_dir}:/usr/bin:/bin",
            py_bin,
            "-c",
            py_code,
        ]

        try:
            self.runner.run(cmd, timeout_s=timeout_s)
        except Exception as exc:
            return PandoraModelResult(
                peptide=pep,
                canonical_allele=canonical_allele,
                mhc_class=mhc_class,
                pdb_path=None,
                peptide_sasa_total=0.0,
                tcr_facing_sasa_total=0.0,
                tcr_facing_sasa_fraction=0.0,
                gnm_anchor_rigidity=0.5,
                gnm_bulge_window=0.5,
                catch_bond_spring_proxy=0.5,
                status="MODELING_FAILED",
                error_message=str(exc),
            )

        # Locate best ranked PDB output (molpdf_DOPE.tsv or *.pdb inside case_dir)
        case_dir = out_root / case_id
        best_pdb: Path | None = None
        score_tsv = case_dir / "molpdf_DOPE.tsv"
        if score_tsv.exists():
            lines = [ln.strip() for ln in score_tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                first_pdb = lines[0].split("\t")[0]
                cand_p = case_dir / first_pdb
                if cand_p.exists():
                    best_pdb = cand_p
        if best_pdb is None and case_dir.exists():
            # FIXED fallback: prefer Modeller refined loop models (*.BL*.pdb / *.B9999*.pdb) over template crystals (e.g. 1R5I.pdb)!
            pdbs = (
                sorted(case_dir.glob("*.BL*.pdb"))
                or sorted(case_dir.glob("*.B9999*.pdb"))
                or sorted(case_dir.glob("*.pdb"))
            )
            if pdbs:
                best_pdb = pdbs[0]

        if best_pdb is None:
            return PandoraModelResult(
                peptide=pep,
                canonical_allele=canonical_allele,
                mhc_class=mhc_class,
                pdb_path=None,
                peptide_sasa_total=0.0,
                tcr_facing_sasa_total=0.0,
                tcr_facing_sasa_fraction=0.0,
                gnm_anchor_rigidity=0.5,
                gnm_bulge_window=0.5,
                catch_bond_spring_proxy=0.5,
                status="NO_PDB_PRODUCED",
            )

        sasa = compute_pmhc_peptide_sasa(
            best_pdb, peptide_chain="P", mhc_class=mhc_class, core_start_idx=core_start_idx
        )
        gnm = GaussianNetworkModelCPU().score_pmhc_catch_bond_proxy(
            best_pdb, peptide_chain="P", mhc_class=mhc_class, core_start_idx=core_start_idx
        )
        return PandoraModelResult(
            peptide=pep,
            canonical_allele=canonical_allele,
            mhc_class=mhc_class,
            pdb_path=best_pdb,
            peptide_sasa_total=sasa["peptide_sasa_total"],
            tcr_facing_sasa_total=sasa["tcr_facing_sasa_total"],
            tcr_facing_sasa_fraction=sasa["tcr_facing_sasa_fraction"],
            gnm_anchor_rigidity=gnm["anchor_rigidity"],
            gnm_bulge_window=gnm["bulge_flexibility_window"],
            catch_bond_spring_proxy=gnm["catch_bond_spring_proxy"],
            status="OK",
        )

    def model_pmhc_contrast(
        self,
        candidate_peptide: str,
        reference_peptide: str,
        canonical_allele: str,
        track: TrackType,
        output_dir: str | Path,
        cand_core_start: int = 0,
        ref_core_start: int = 0,
        reference_role: str = "critical_organ_self",
        ref_scrna_p99: float = 0.0,
        timeout_s: int = 300,
    ) -> tuple[PandoraModelResult, PandoraModelResult, Differential3DContrast]:
        """Model candidate and reference (WT or s*) pMHC on CPU and compute full 3D differential contrast."""
        cand_res = self.model_pmhc(
            candidate_peptide, canonical_allele, track, output_dir, core_start_idx=cand_core_start, timeout_s=timeout_s
        )
        ref_res = self.model_pmhc(
            reference_peptide, canonical_allele, track, output_dir, core_start_idx=ref_core_start, timeout_s=timeout_s
        )
        mhc_class = "I" if track == TrackType.CD8 else "II"
        if cand_res.status != "OK" or ref_res.status != "OK" or not cand_res.pdb_path or not ref_res.pdb_path:
            return (
                cand_res,
                ref_res,
                Differential3DContrast(
                    candidate_peptide=candidate_peptide,
                    reference_peptide=reference_peptide,
                    reference_role=reference_role,
                    canonical_allele=canonical_allele,
                    mhc_class=mhc_class,
                    groove_align_rmsd=0.0,
                    tcr_backbone_bulge_rmsd=0.0,
                    apex_shift_angstrom=0.0,
                    delta_tcr_sasa=0.0,
                    delta_apolar_tcr_sasa=0.0,
                    tcr_electrostatic_cosine=0.0,
                    delta_gnm_anchor_rigidity=0.0,
                    delta_gnm_bulge_msf=0.0,
                    delta_pmhc_contacts_45a=0,
                    structural_mimicry_veto=False,
                    status="CONTRAST_FAILED",
                    error_message=cand_res.error_message or ref_res.error_message,
                ),
            )
        contrast = compute_3d_differential_contrast(
            cand_res.pdb_path,
            ref_res.pdb_path,
            candidate_peptide=candidate_peptide,
            reference_peptide=reference_peptide,
            canonical_allele=canonical_allele,
            mhc_class=mhc_class,
            cand_core_start=cand_core_start,
            ref_core_start=ref_core_start,
            reference_role=reference_role,
            ref_scrna_p99=ref_scrna_p99,
        )
        return cand_res, ref_res, contrast


def _identify_class2_chains_and_sites(model, peptide_chain: str = "P") -> dict[str, object]:
    """Identify Class II (alpha, beta, peptide) chains and conserved functional residues by sequence motifs.

    Immune to PANDORA / PDB renumbering shifts across HLA-DR, HLA-DP (beta81->79/80), and HLA-DQ (DQA1*05 delta-alpha53):
      - alpha-chain motif: W[RH][LP]E[EF] -> W43; checks F at +11 vs +10 to detect delta-alpha53 deletion
      - beta-chain motif: C[RK]HN[YF] -> C79; H81=+2, N82=+3, beta86=+7, W61=-18, beta57=-22
    """
    chains = [c for c in model.get_chains()]
    if peptide_chain in model:
        p_chain = model[peptide_chain]
    else:
        p_chain = min(chains, key=lambda c: sum(1 for r in c.get_residues() if r.id[0] == " "))

    mhc_chains = [c for c in chains if c.id != p_chain.id]
    alpha_chain = None
    beta_chain = None
    alpha_sites: dict[str, object] = {}
    beta_sites: dict[str, object] = {}
    has_delta_a53 = False

    for ch in mhc_chains:
        res_list = [r for r in ch.get_residues() if r.id[0] == " " and "CA" in r]
        seq = "".join(_AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in res_list)
        m_a = re.search(r"W[RHKQ][LPVI][ED][EFY]", seq)
        if m_a and alpha_chain is None:
            alpha_chain = ch
            w43 = m_a.start()
            # Check F54 at w43+11 (canonical) vs w43+10 (DQA1*05 delta-alpha53)
            shift = 0
            if w43 + 10 < len(seq) and seq[w43 + 10] in {"F", "Y"} and (w43 + 11 >= len(seq) or seq[w43 + 11] not in {"F", "Y"}):
                shift = -1
                has_delta_a53 = True
            for name, off in (("W43", 0), ("F51", 8), ("A52", 9), ("S53", 10 + shift), ("N62", 19 + shift), ("N69", 26 + shift)):
                idx = w43 + off
                if 0 <= idx < len(res_list):
                    alpha_sites[name] = res_list[idx]
            continue
        m_b = re.search(r"C[RKHQ]HN[YF]", seq)
        if m_b and beta_chain is None:
            beta_chain = ch
            c79 = m_b.start()
            for name, off in (("W61", -18), ("B57", -22), ("C79", 0), ("H81", 2), ("N82", 3), ("B86", 7)):
                idx = c79 + off
                if 0 <= idx < len(res_list):
                    beta_sites[name] = res_list[idx]

    # Graceful fallback for synthetic test PDBs without biological MHC sequences
    if alpha_chain is None and mhc_chains:
        alpha_chain = mhc_chains[0]
    if beta_chain is None and len(mhc_chains) >= 2:
        beta_chain = next((c for c in mhc_chains if c.id != alpha_chain.id), mhc_chains[1])

    return {
        "p_chain": p_chain,
        "alpha_chain": alpha_chain,
        "beta_chain": beta_chain,
        "alpha_sites": alpha_sites,
        "beta_sites": beta_sites,
        "has_delta_a53": has_delta_a53,
    }


def _min_atom_dist(res_a, atoms_a: tuple[str, ...], res_b, atoms_b: tuple[str, ...]) -> float:
    if res_a is None or res_b is None:
        return 9.9
    best = 9.9
    for an in atoms_a:
        if an not in res_a:
            continue
        ca = res_a[an].get_coord()
        for bn in atoms_b:
            if bn not in res_b:
                continue
            d = float(np.linalg.norm(ca - res_b[bn].get_coord()))
            if d < best:
                best = d
    return best


def compute_class2_atomic_3d_descriptors(
    pdb_path: str | Path,
    core_start_idx: int = 0,
    orientation: int = 1,
    peptide_chain: str = "P",
) -> dict[str, float]:
    """Compute Tier-2 Class II atomic 3D descriptors (<25 ms CPU on PANDORA/Modeller or crystal PDBs).

    Extracts 4 biophysical axes directly from 3D heavy-atom geometry:
      (A) 6 conserved N-terminal MHC-II backbone H-bonds (alpha51, alpha53, beta81 His, beta82 Asn <-> P-1/P1/P2)
      (B) Atomic-level (ShrakeRupley level='A') pocket burial & 4.5 A heavy-atom packing at P1, P4, P6, P9
      (C) Upward TCR-facing SASA, protrusion height above groove floor, and exposed electrostatic dipole (P-1..P11)
      (D) Heavy-atom-weighted Elastic Network Model (N~190 alpha1+beta1+pep nodes) -> N-vs-C stiffness asymmetry
          delta_S_NC (3D HLA-DM resistance proxy) and alphaW43-P1 mechanical coupling C_(W43,P1).
    """
    p = Path(pdb_path)
    parser = MMCIFParser(QUIET=True) if p.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    struct = parser.get_structure("pmhc2", str(p))
    model = next(struct.get_models())

    # Atomic-level SASA so anchor side-chain burial and upward TCR exposure are exact!
    sr = ShrakeRupley()
    sr.compute(model, level="A")

    info = _identify_class2_chains_and_sites(model, peptide_chain=peptide_chain)
    p_chain = info["p_chain"]
    alpha_chain = info["alpha_chain"]
    beta_chain = info["beta_chain"]
    a_sites: dict = info["alpha_sites"]  # type: ignore[assignment]
    b_sites: dict = info["beta_sites"]  # type: ignore[assignment]

    p_res = [r for r in p_chain.get_residues() if r.id[0] == " " and "CA" in r]
    if orientation == -1:
        p_res = list(reversed(p_res))
        c_start = max(0, len(p_res) - core_start_idx - 9)
    else:
        c_start = int(core_start_idx)

    L = len(p_res)
    if L == 0:
        return {
            "n_nterm_hbonds_intact": 0.0,
            "nterm_hbond_score": 0.0,
            "beta81_hbond_dist_a": 9.9,
            "beta82_hbond_dist_a": 9.9,
            "p1_atomic_burial": 0.0,
            "p4_atomic_burial": 0.0,
            "p6_atomic_burial": 0.0,
            "p9_atomic_burial": 0.0,
            "pocket_4p_burial_mean": 0.0,
            "p1_heavy_contacts_45a": 0.0,
            "tcr_upward_sasa_a2": 0.0,
            "tcr_upward_apolar_sasa_a2": 0.0,
            "tcr_mean_protrusion_a": 0.0,
            "tcr_exposed_dipole_mag": 0.0,
            "enm_delta_s_nc": 0.0,
            "enm_w43_p1_coupling": 0.0,
            "cd4_3d_atomic_quality_score": 0.0,
        }

    def _pep_at(pos_1based: int):
        # pos_1based: P-1 => 0 (idx c_start-1), P1 => 1 (idx c_start), ..., P9 => 9 (idx c_start+8)
        idx = c_start + (pos_1based - 1) if pos_1based >= 1 else c_start + pos_1based
        return p_res[idx] if 0 <= idx < L else None

    # --- (A) 6 Conserved N-terminal MHC-II H-bonds (Stern 1994; key determinants of HLA-DM resistance!) ---
    r_pm2 = _pep_at(-2)
    r_pm1 = _pep_at(-1)
    r_p1 = _pep_at(1)
    r_p2 = _pep_at(2)
    hbond_dists = [
        _min_atom_dist(a_sites.get("F51"), ("O",), r_pm2, ("N",)),          # 1. alpha51 O <-> P-2 N
        _min_atom_dist(a_sites.get("S53"), ("N",), r_pm2, ("O",)),          # 2. alpha53 N <-> P-2 O
        _min_atom_dist(a_sites.get("S53"), ("O",), r_p1, ("N",)),           # 3. alpha53 O <-> P1 N
        _min_atom_dist(b_sites.get("H81"), ("NE2", "ND1"), r_pm1, ("O",)),  # 4. beta81 His <-> P-1 O
        _min_atom_dist(b_sites.get("N82"), ("ND2", "OD1"), r_p2, ("O",)),   # 5. beta82 Asn <-> P2 O
        _min_atom_dist(b_sites.get("N82"), ("OD1", "ND2"), r_p2, ("N",)),   # 6. beta82 Asn <-> P2 N
    ]
    # Smooth Gaussian H-bond integrity score (optimal <= 3.1 A, cutoff ~ 3.6 A)
    hb_scores = [
        1.0 if d <= 3.15 else (math.exp(-((d - 3.15) / 0.65) ** 2) if d < 6.0 else 0.0)
        for d in hbond_dists
    ]
    n_hb_intact = sum(1 for d in hbond_dists if d <= 3.55)
    nterm_hb_score = float(np.mean(hb_scores))
    b81_d = hbond_dists[3]
    b82_d = min(hbond_dists[4], hbond_dists[5])

    # Collect MHC groove heavy atoms (alpha1[:85] + beta1[:92]) for pocket packing & ENM
    mhc_groove_res = []
    if alpha_chain is not None:
        mhc_groove_res.extend([r for r in alpha_chain.get_residues() if r.id[0] == " " and "CA" in r][:85])
    if beta_chain is not None:
        mhc_groove_res.extend([r for r in beta_chain.get_residues() if r.id[0] == " " and "CA" in r][:92])
    mhc_heavy = np.array(
        [a.get_coord() for r in mhc_groove_res for a in r.get_atoms() if a.element != "H"],
        dtype=np.float64,
    ) if mhc_groove_res else np.zeros((0, 3), dtype=np.float64)

    # --- (B) Atomic Pocket Burial (1 - SASA/MaxSASA) & Heavy-Atom Packing at P1, P4, P6, P9 ---
    def _res_sasa(res) -> float:
        return float(sum(float(getattr(a, "sasa", 0.0)) for a in res.get_atoms()))

    def _pocket_burial(pos_1based: int) -> tuple[float, int]:
        r = _pep_at(pos_1based)
        if r is None:
            return 0.5, 0
        rn = r.get_resname().strip().upper()
        max_s = _MAX_RES_SASA.get(rn, 190.0)
        burial = max(0.0, min(1.0, 1.0 - _res_sasa(r) / max_s))
        sc_coords = np.array(
            [a.get_coord() for a in r.get_atoms() if a.element != "H"],
            dtype=np.float64,
        )
        n_c = 0
        if len(sc_coords) > 0 and len(mhc_heavy) > 0:
            d2 = np.sum((sc_coords[:, None, :] - mhc_heavy[None, :, :]) ** 2, axis=-1)
            n_c = int(np.sum(d2 <= 4.5 * 4.5))
        return burial, n_c

    p1_bur, p1_cnt = _pocket_burial(1)
    p4_bur, _ = _pocket_burial(4)
    p6_bur, _ = _pocket_burial(6)
    p9_bur, _ = _pocket_burial(9)
    pocket_bur_mean = 0.35 * p1_bur + 0.25 * p4_bur + 0.20 * p6_bur + 0.20 * p9_bur

    # --- (C) Upward TCR-Facing Exposure, Protrusion & Dipole across P-1..P11 non-anchors ---
    mhc_ca = np.array([r["CA"].get_coord() for r in mhc_groove_res], dtype=np.float64) if mhc_groove_res else np.zeros((1, 3))
    pep_ca_all = np.array([r["CA"].get_coord() for r in p_res], dtype=np.float64)
    groove_center = np.mean(mhc_ca, axis=0)
    pep_center = np.mean(pep_ca_all, axis=0)
    normal_vec = pep_center - groove_center
    normal_vec = normal_vec / (float(np.linalg.norm(normal_vec)) + 1e-8)

    anchor_idxs = {c_start + k for k in (0, 3, 5, 8)}
    tcr_idxs = [i for i in range(L) if (i not in anchor_idxs) and (-1 <= (i - c_start) <= 10)]
    if not tcr_idxs:
        tcr_idxs = [i for i in range(L) if i not in anchor_idxs]

    up_sasa = 0.0
    up_apolar = 0.0
    protrusions: list[float] = []
    dipole_vec = np.zeros(3, dtype=np.float64)
    for i in tcr_idxs:
        r = p_res[i]
        rn = r.get_resname().strip().upper()
        ca = r["CA"].get_coord()
        sc_atoms = [a for a in r.get_atoms() if a.name not in {"N", "CA", "C", "O"} and a.element != "H"]
        sc_c = np.mean([a.get_coord() for a in sc_atoms], axis=0) if sc_atoms else ca
        # Side-chain orientation cos(theta) with groove->TCR normal (upward > 0)
        sc_dir = sc_c - ca
        sc_norm = float(np.linalg.norm(sc_dir))
        up_w = max(0.15, 0.5 + 0.5 * float(np.dot(sc_dir / sc_norm, normal_vec))) if sc_norm > 0.2 else 0.5
        rs = _res_sasa(r)
        up_sasa += rs * up_w
        if rn in _APOLAR_RES3:
            up_apolar += rs * up_w
        protrusions.append(float(np.dot(sc_c - groove_center, normal_vec)))
        q = _RES3_CHARGE.get(rn, 0.0) + 0.30 * _RES3_POLARITY.get(rn, 0.0)
        dipole_vec += q * up_w * (sc_c - pep_center)

    mean_prot = float(np.mean(protrusions)) if protrusions else 0.0
    dipole_mag = float(np.linalg.norm(dipole_vec))

    # --- (D) Heavy-Atom-Weighted Elastic Network Model (N~190 nodes, <3 ms CPU!) ---
    # Spring constant k_ij scales with heavy-atom contacts (<=5.0 A) so side-chain substitutions truly alter dynamics!
    enm_res = [*mhc_groove_res, *p_res]
    n_nodes = len(enm_res)
    delta_s_nc = 0.0
    w43_p1_coup = 0.0
    if n_nodes >= 12:
        # Compute residue heavy-atom centroids & radii for fast coarse filter, then exact heavy contact count
        heavy_lists = [
            np.array([a.get_coord() for a in r.get_atoms() if a.element != "H"], dtype=np.float64)
            for r in enm_res
        ]
        ca_arr = np.array([r["CA"].get_coord() for r in enm_res], dtype=np.float64)
        ca_d = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
        K_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        # Base backbone/CA ENM (cutoff 9.0 A) + heavy-atom contact reinforcement (cutoff 5.0 A)
        base_adj = (ca_d > 0.0) & (ca_d <= 9.0)
        K_mat[base_adj] = 1.0
        pairs_i, pairs_j = np.where(np.triu((ca_d > 0.0) & (ca_d <= 11.5), k=1))
        for ii, jj in zip(pairs_i, pairs_j):
            hi, hj = heavy_lists[ii], heavy_lists[jj]
            if len(hi) == 0 or len(hj) == 0:
                continue
            d2 = np.sum((hi[:, None, :] - hj[None, :, :]) ** 2, axis=-1)
            nc = int(np.sum(d2 <= 25.0))
            if nc > 0:
                w_ij = 1.0 + 0.45 * math.log1p(nc)
                K_mat[ii, jj] = w_ij
                K_mat[jj, ii] = w_ij
        L_mat = np.diag(K_mat.sum(axis=1)) - K_mat
        eigvals, eigvecs = np.linalg.eigh(L_mat)
        pos = eigvals > 1e-6
        if np.any(pos):
            inv_e = 1.0 / eigvals[pos]
            msf_all = (eigvecs[:, pos] ** 2) @ inv_e
            msf_all = msf_all / (float(np.mean(msf_all)) + 1e-12)
            p_off = len(mhc_groove_res)
            n_idxs = [p_off + c_start + k for k in (0, 1, 2, 3) if 0 <= c_start + k < L]
            c_idxs = [p_off + c_start + k for k in (5, 6, 7, 8) if 0 <= c_start + k < L]
            if n_idxs and c_idxs:
                # Positive delta_s_nc => N-terminus is MORE rigid (lower MSF) than C-terminus => DM-resistant!
                msf_n = float(np.mean(msf_all[n_idxs]))
                msf_c = float(np.mean(msf_all[c_idxs]))
                delta_s_nc = (msf_c - msf_n) / (msf_c + msf_n + 1e-6)
            # Mechanical cross-correlation C_(W43, P1) from covariance matrix L^+
            w43_res = a_sites.get("W43")
            if w43_res is not None and 0 <= c_start < L:
                w43_idx = next((idx for idx, rr in enumerate(mhc_groove_res) if rr is w43_res), None)
                p1_idx = p_off + c_start
                if w43_idx is not None:
                    cov_wp = float(np.sum(eigvecs[w43_idx, pos] * eigvecs[p1_idx, pos] * inv_e))
                    var_w = float(np.sum((eigvecs[w43_idx, pos] ** 2) * inv_e))
                    var_p = float(np.sum((eigvecs[p1_idx, pos] ** 2) * inv_e))
                    w43_p1_coup = cov_wp / math.sqrt(max(1e-12, var_w * var_p))

    # Composite atomic quality score in [0, 1]
    enm_sig = 1.0 / (1.0 + math.exp(-3.5 * delta_s_nc))
    tcr_exp_norm = min(1.0, up_sasa / 650.0)
    qual = min(
        1.0,
        max(
            0.0,
            0.35 * nterm_hb_score
            + 0.30 * pocket_bur_mean
            + 0.20 * tcr_exp_norm
            + 0.15 * enm_sig,
        ),
    )

    return {
        "n_nterm_hbonds_intact": float(n_hb_intact),
        "nterm_hbond_score": round(nterm_hb_score, 4),
        "beta81_hbond_dist_a": round(b81_d, 3),
        "beta82_hbond_dist_a": round(b82_d, 3),
        "p1_atomic_burial": round(p1_bur, 4),
        "p4_atomic_burial": round(p4_bur, 4),
        "p6_atomic_burial": round(p6_bur, 4),
        "p9_atomic_burial": round(p9_bur, 4),
        "pocket_4p_burial_mean": round(pocket_bur_mean, 4),
        "p1_heavy_contacts_45a": float(p1_cnt),
        "tcr_upward_sasa_a2": round(up_sasa, 2),
        "tcr_upward_apolar_sasa_a2": round(up_apolar, 2),
        "tcr_mean_protrusion_a": round(mean_prot, 3),
        "tcr_exposed_dipole_mag": round(dipole_mag, 3),
        "enm_delta_s_nc": round(delta_s_nc, 4),
        "enm_w43_p1_coupling": round(w43_p1_coup, 4),
        "cd4_3d_atomic_quality_score": round(qual, 4),
    }


class AnisotropicNetworkModelCPU:
    """Pure-CPU heavy-atom-weighted 3N x 3N Anisotropic Network Model (ANM) for vectorial catch-bond mechanics.

    Complements isotropic Kirchhoff GNM by projecting the 3N x 3N compliance tensor C = H^+ onto the
    groove-intrinsic orthonormal frame {u_pep, v_lat, n_norm} and canonical 45-deg TCR shear axis t_TCR:
      - `anm_anchor_peel_compliance` (c_peel): vertical anchor displacement under normal TCR apex tension
      - `anm_shear_to_normal_anisotropy` (eta_shear): tangential shear vs normal recoil compliance at apex
      - `anm_z_catch_support` (Z_catch^ANM): pMHC-intrinsic mechanical support for force-induced catch bonds
        (explicitly documented as the pMHC-intrinsic half of the bimolecular TCR-pMHC catch-bond circuit).
    """

    def __init__(self, cutoff_angstrom: float = 12.0, heavy_cutoff: float = 5.0) -> None:
        self.cutoff = float(cutoff_angstrom)
        self.heavy_cutoff = float(heavy_cutoff)

    def score_pmhc_anm_mechanics(
        self,
        pdb_path: str | Path,
        mhc_class: str = "I",
        peptide_chain: str = "P",
        core_start_idx: int = 0,
    ) -> dict[str, float]:
        p_path = Path(pdb_path)
        model, p_chain, mhc_chains = _extract_pmhc_chains(p_path, peptide_chain=peptide_chain)
        ShrakeRupley().compute(model, level="R")
        p_res = [r for r in p_chain.get_residues() if r.id[0] == " " and "CA" in r]
        L = len(p_res)
        if L < 5:
            return {
                "anm_anchor_peel_compliance": 1.0,
                "anm_shear_to_normal_anisotropy": 1.0,
                "anm_tcr_upward_sasa_a2": 0.0,
                "anm_z_catch_support": 0.5,
            }

        # Extract MHC groove residues (alpha1/alpha2 <=180 for Class I; alpha1 <=85 + beta1 <=92 for Class II)
        mhc_res = []
        if mhc_class == "II" and len(mhc_chains) >= 2:
            mhc_res.extend([r for r in mhc_chains[0].get_residues() if r.id[0] == " " and "CA" in r][:85])
            mhc_res.extend([r for r in mhc_chains[1].get_residues() if r.id[0] == " " and "CA" in r][:92])
        else:
            for mc in mhc_chains[:1]:
                mhc_res.extend([r for r in mc.get_residues() if r.id[0] == " " and "CA" in r][:180])

        nodes = [*mhc_res, *p_res]
        n = len(nodes)
        if n < 15:
            return {
                "anm_anchor_peel_compliance": 1.0,
                "anm_shear_to_normal_anisotropy": 1.0,
                "anm_tcr_upward_sasa_a2": 0.0,
                "anm_z_catch_support": 0.5,
            }

        ca = np.array([r["CA"].get_coord() for r in nodes], dtype=np.float64)
        heavy_lists = [
            np.array([a.get_coord() for a in r.get_atoms() if a.element != "H"], dtype=np.float64)
            for r in nodes
        ]

        # Build heavy-atom-weighted 3N x 3N ANM Hessian H
        H = np.zeros((3 * n, 3 * n), dtype=np.float64)
        diff = ca[:, None, :] - ca[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        pi_arr, pj_arr = np.where(np.triu((dist > 0.0) & (dist <= self.cutoff), k=1))
        h2_cut = self.heavy_cutoff ** 2
        for i, j in zip(pi_arr, pj_arr):
            dij = dist[i, j]
            u_ij = (ca[j] - ca[i]) / dij
            nc = 0
            if dij <= 10.5 and len(heavy_lists[i]) and len(heavy_lists[j]):
                d2 = np.sum((heavy_lists[i][:, None, :] - heavy_lists[j][None, :, :]) ** 2, axis=-1)
                nc = int(np.sum(d2 <= h2_cut))
            gamma = 1.0 + 0.45 * math.log1p(nc)
            blk = gamma * np.outer(u_ij, u_ij)
            si, sj = 3 * i, 3 * j
            H[si : si + 3, sj : sj + 3] -= blk
            H[sj : sj + 3, si : si + 3] -= blk
            H[si : si + 3, si : si + 3] += blk
            H[sj : sj + 3, sj : sj + 3] += blk

        eigvals, eigvecs = np.linalg.eigh(H)
        # Drop 6 rigid-body zero modes cleanly
        pos = eigvals > 1e-5
        if int(np.sum(pos)) < 3:
            return {
                "anm_anchor_peel_compliance": 1.0,
                "anm_shear_to_normal_anisotropy": 1.0,
                "anm_tcr_upward_sasa_a2": 0.0,
                "anm_z_catch_support": 0.5,
            }
        # Only compute compliance blocks needed for peptide nodes (fast O(L * 3N)!)
        p_off = len(mhc_res)
        V_pos = eigvecs[:, pos]
        inv_l = 1.0 / eigvals[pos]

        # Build groove-intrinsic orthonormal frame {u_pep, v_lat, n_norm}
        mhc_center = np.mean(ca[:p_off], axis=0)
        pep_ca = ca[p_off:]
        u_pep = pep_ca[-1] - pep_ca[0]
        u_pep = u_pep / (float(np.linalg.norm(u_pep)) + 1e-12)
        n_raw = np.mean(pep_ca, axis=0) - mhc_center
        n_raw = n_raw - float(np.dot(n_raw, u_pep)) * u_pep
        n_norm = n_raw / (float(np.linalg.norm(n_raw)) + 1e-12)
        v_lat = np.cross(n_norm, u_pep)
        v_lat = v_lat / (float(np.linalg.norm(v_lat)) + 1e-12)
        t_tcr = (u_pep + v_lat) / math.sqrt(2.0)

        if mhc_class == "II":
            anc_rel = [core_start_idx + k for k in (0, 3, 5, 8) if 0 <= core_start_idx + k < L]
            tcr_rel = [core_start_idx + k for k in (1, 2, 4, 6, 7) if 0 <= core_start_idx + k < L]
        else:
            anc_rel = [min(1, L - 1), L - 1]
            tcr_rel = list(range(2, max(3, L - 1)))
        if not anc_rel or not tcr_rel:
            anc_rel, tcr_rel = [0, L - 1], [L // 2]

        def _c_block(idx_a: int, idx_b: int) -> np.ndarray:
            va = V_pos[3 * idx_a : 3 * idx_a + 3]
            vb = V_pos[3 * idx_b : 3 * idx_b + 3]
            return (va * inv_l[None, :]) @ vb.T

        # Mean trace normalization across peptide nodes so peel compliance is scale-invariant
        pep_traces = [float(np.trace(_c_block(p_off + k, p_off + k))) for k in range(L)]
        scale_c = max(1e-6, float(np.mean(pep_traces)) / 3.0)

        peel_vals = []
        for a in anc_rel:
            for j in tcr_rel:
                c_aj = _c_block(p_off + a, p_off + j)
                peel_vals.append(abs(float(n_norm @ c_aj @ n_norm)) / scale_c)
        c_peel = float(np.mean(peel_vals))

        shear_sum = 0.0
        norm_sum = 0.0
        tcr_up_sasa = 0.0
        for j in tcr_rel:
            c_jj = _c_block(p_off + j, p_off + j)
            shear_sum += max(0.0, float(t_tcr @ c_jj @ t_tcr))
            norm_sum += max(0.0, float(n_norm @ c_jj @ n_norm))
            tcr_up_sasa += float(getattr(p_res[j], "sasa", 0.0))
        eta_shear = shear_sum / (norm_sum + 1e-6)

        # pMHC-intrinsic catch-bond mechanical support in [0, 1]
        peel_term = math.exp(-1.15 * c_peel)
        shear_term = math.exp(-0.5 * ((math.log(max(0.15, eta_shear)) - 0.15) / 0.70) ** 2)
        sasa_term = 1.0 / (1.0 + math.exp(-(tcr_up_sasa - 220.0) / 85.0))
        z_catch = min(1.0, max(0.0, peel_term * (0.45 + 0.55 * shear_term) * (0.35 + 0.65 * sasa_term)))

        return {
            "anm_anchor_peel_compliance": round(c_peel, 4),
            "anm_shear_to_normal_anisotropy": round(eta_shear, 4),
            "anm_tcr_upward_sasa_a2": round(tcr_up_sasa, 2),
            "anm_z_catch_support": round(z_catch, 4),
        }
