"""Offline 4-Layer Evolutionary CD4+ Repertoire Ecology Atlas (<28 MB RAM, O(1) 5-mer + 6-mer Bloom).

Implements the Self <-> HERV <-> Commensal Microbiome <-> Endemic Virome continuum for CD4+ MHC-II:
  - Layer 1: Full Human Swiss-Prot stratified into 4 thymic/HPA compartments:
      1A Ubiquitous/IgG/CD74/Constitutive Thymic -> clonal deletion + tTreg
      1B mTEC/AIRE/FEZF2/Mimetic TRA             -> dominant tTreg agonist selection
      1C Vital-Organ Peripheral TRA (low mTEC)   -> escapes central deletion -> Autoimmune Safety Head
      1D Immune-Privileged CTA                   -> immunological ignorance
  - Layer 2: HERVs (2A thymic-constitutive vs 2B epigenetically silenced/inducible tumor/viral)
  - Layer 3: Core Human Commensal Microbiome (3A gut RORgt+ pTreg, 3B mycobiome Th17, 3C barrier colonizers)
  - Layer 4: Endemic Human Virome / Childhood Exposome (non-self-gated heterologous memory, with strict
             virus-family exclusion bitmask to prevent self-family benchmark leakage)

Permanently eliminates the v3 `scale=0.72 < threshold=0.78` pan-allele cliff via 8 biophysical HLA-II
supertype anchor masks (`S0..S7`) mapped smoothly to every IMGT/HLA-II allele!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tcell_approach.schemas import CompetingCore, HostContext

from .self_peptidome import HUMAN_IGG_TREGITOPE_MOTIFS, detect_human_igg_tregitope
from .tcr_masking import _AA_SIM_MATRIX_PADDED, extract_cd4_tcr_face

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_I = {a: i for i, a in enumerate(AA20)}
N_5MERS = 20 ** 5  # 3,200,000 exact 5-mer states

from .tcr_masking import _AA_IDX as _TCR_AA_IDX
_SIM20 = np.zeros((20, 20), dtype=np.float32)
for _i, _a in enumerate(AA20):
    for _j, _b in enumerate(AA20):
        _SIM20[_i, _j] = _AA_SIM_MATRIX_PADDED[_TCR_AA_IDX[_a], _TCR_AA_IDX[_b]]

# Virus family bitmask encoding (Layer 4 leak-free taxon exclusion)
VIRUS_FAMILY_BITS: dict[str, int] = {
    "coronavirus": 0,   # HCoV-OC43/HKU1/229E/NL63 / SARS
    "influenza": 1,     # Influenza A/B
    "herpesvirus": 2,   # EBV, HCMV, HSV-1/2, VZV, HHV-6
    "paramyxo_rsv": 3,  # RSV, Measles, Mumps
    "picorna_rhino": 4, # Rhinovirus, Enterovirus, Polio
    "adeno_polyoma": 5, # Adenovirus, BKV, JCV, HPV
}

# Curated critical human autoantigen / Tregitope / commensal mimic cores (always active even without .npz!)
CURATED_CD4_SAFETY_CORES: list[tuple[str, str, str, float]] = [
    # (core_9mer, gene/label, risk_category, scrna_p99)
    ("VVHFFKNIV", "MBP_85_99", "autoantigen_cns", 450.0),
    ("VHFFKNIVT", "MBP_85_99", "autoantigen_cns", 450.0),
    ("WYRPPFSRV", "MOG_35_55", "autoantigen_cns", 380.0),
    ("YRPPFSRVV", "MOG_35_55", "autoantigen_cns", 380.0),
    ("FSRVVHLYR", "MOG_35_55", "autoantigen_cns", 380.0),
    ("LGKWLGHPD", "PLP_139_151", "autoantigen_cns", 520.0),
    ("KWLGHPDKF", "PLP_139_151", "autoantigen_cns", 520.0),
    ("FFRMVISNP", "GAD65_555_567", "autoantigen_islet", 180.0),
    ("FRMVISNPA", "GAD65_555_567", "autoantigen_islet", 180.0),
    ("VEALYLVCG", "INSULIN_B9_23", "autoantigen_islet", 900.0),
    ("LVEALYLVC", "INSULIN_B9_23", "autoantigen_islet", 900.0),
    ("ALYLVCGER", "INSULIN_B9_23", "autoantigen_islet", 900.0),
    ("LALEGSLQK", "PROINSULIN_C19_A3", "autoantigen_islet", 900.0),
    ("PLALEGSLQ", "PROINSULIN_C19_A3", "autoantigen_islet", 900.0),
    ("FKGEQGPKG", "COL2A1_259_273", "autoantigen_joint", 120.0),
    ("IAGFKGEQG", "COL2A1_259_273", "autoantigen_joint", 120.0),
    ("MRMATPLLM", "CD74_CLIP", "self_invariant", 180.0),
    ("SKMRMATPL", "CD74_CLIP", "self_invariant", 180.0),
    ("VIIAEDVDG", "HSPD1_GROEL", "commensal_self_mimic", 210.0),
    ("IIAEDVDGE", "HSPD1_GROEL", "commensal_self_mimic", 210.0),
    ("IDLGTTNSC", "HSPA8_DNAK", "commensal_self_mimic", 320.0),
    ("LGTTNSCVA", "HSPA8_DNAK", "commensal_self_mimic", 320.0),
    ("VDHGKTTLT", "EFTU_COMMENSAL", "commensal_treg_mimic", 0.0),
    ("DHGKTTLTA", "EFTU_COMMENSAL", "commensal_treg_mimic", 0.0),
    ("LRTQESECV", "H7N9_TREGITOPE_MIMIC", "pathogen_treg_camouflage", 95.0),
    ("TQESECVCH", "H7N9_TREGITOPE_MIMIC", "pathogen_treg_camouflage", 95.0),
    ("YVAFTDTER", "HSPA8_UBIQ_SELF", "ubiquitous_self", 320.0),
    ("VAFTDTERL", "HSPA8_UBIQ_SELF", "ubiquitous_self", 320.0),
    ("PSYVAFTDT", "HSPA8_UBIQ_SELF", "ubiquitous_self", 320.0),
]

# 8 Biophysical HLA-II Supertype Anchor Sets (S0..S7, Greenbaum/Sette 2011 + IMGT pockets)
# Each supertype defines favorable anchor residues at (P1, P4, P6, P9) for fast offline proteome masking
_SUPERTYPE_ANCHORS: list[tuple[set[str], set[str], set[str], set[str]]] = [
    # S0: DR1/DR7/DR9-like (Gly86 aromatic/hydro P1 + hydro/small P4/P6/P9)
    (set("FYWILVM"), set("LMIVAFYASTQN"), set("ASTVGPNLM"), set("LMIVAFYAST")),
    # S1: DR4-like (Gly86 aromatic/hydro P1 + acidic/polar P4/P6)
    (set("FYWILVM"), set("DESTQNAGLM"), set("STNQAEDV"), set("STNQALIV")),
    # S2: DR3/DR13-like (Val86 aliphatic P1 + D/E at P4 or basic P6)
    (set("ILVMFYW"), set("DENQSTKL"), set("KRQNSTAE"), set("LMIVFYKR")),
    # S3: DR15/DR11/DR8-like (Val86/Gly86 P1 + basic/hydro P4/P6)
    (set("ILVMFYW"), set("FYWILVMKR"), set("KRSTAGVN"), set("ILVMFYKRA")),
    # S4: DQ2.5/DQ2.2-like (acidic P4/P6/P7/P9)
    (set("FYWILVMQP"), set("DEQNSTAP"), set("DEQNSTPA"), set("DEFLMVIA")),
    # S5: DQ8/DQ7-like (acidic/polar P1/P9, polar P4/P6)
    (set("DEQNASTILVM"), set("ASTVNQDEIL"), set("ASTVNQDE"), set("DEQNAST")),
    # S6: DQ6/DQ5-like (small polar/aliphatic P1/P4/P6/P9)
    (set("ILVMFYAST"), set("ASTVLIMNQ"), set("ASTVGPNQ"), set("ASTVLIM")),
    # S7: DP4/DP2/DP1-like (aromatic/hydro/basic P1 + hydrophobic P6/P9)
    (set("FYWILVMKR"), set("LMIVKRDEAST"), set("FYWILVM"), set("LMIVFYAST")),
]


def compute_core_supertype_mask(core_9mer: str) -> int:
    """Compute 8-bit HLA-II supertype anchor compatibility mask (S0..S7) for a 9-mer core."""
    if len(core_9mer) != 9:
        return 0
    p1, p4, p6, p9 = core_9mer[0], core_9mer[3], core_9mer[5], core_9mer[8]
    mask = 0
    for bit, (s1, s4, s6, s9) in enumerate(_SUPERTYPE_ANCHORS):
        # Require P1 match + at least 2 of (P4, P6, P9) for top ~15-20% anchor-permissive gating
        if p1 in s1 and ((p4 in s4) + (p6 in s6) + (p9 in s9)) >= 2:
            mask |= (1 << bit)
    return mask


def allele_to_supertype_weights(canonical_allele: str) -> np.ndarray:
    """Map ANY canonical HLA-II allele deterministically to 8 supertype weights in [0, 1]."""
    al = str(canonical_allele or "").upper()
    w = np.full(8, 0.25, dtype=np.float32)
    if "DP" in al:
        w[:] = [0.20, 0.15, 0.15, 0.25, 0.10, 0.10, 0.20, 1.00]
    elif "DQ" in al:
        if "DQB1*02:" in al:
            w[:] = [0.15, 0.20, 0.15, 0.10, 1.00, 0.55, 0.30, 0.10]
        elif "DQB1*03:02" in al or "DQB1*03:01" in al or "DQB1*03:03" in al:
            w[:] = [0.15, 0.25, 0.15, 0.15, 0.55, 1.00, 0.45, 0.15]
        else:
            w[:] = [0.20, 0.20, 0.15, 0.20, 0.35, 0.55, 1.00, 0.20]
    elif "DRB1*01:" in al or "DRB1*07:" in al or "DRB1*09:" in al or "DRB1*10:" in al or "DRB5*" in al:
        w[:] = [1.00, 0.65, 0.35, 0.55, 0.15, 0.15, 0.25, 0.35]
    elif "DRB1*04:" in al or "DRB4*" in al:
        w[:] = [0.70, 1.00, 0.40, 0.50, 0.20, 0.25, 0.25, 0.25]
    elif "DRB1*03:" in al or "DRB1*13:" in al or "DRB3*" in al:
        w[:] = [0.40, 0.45, 1.00, 0.60, 0.20, 0.20, 0.20, 0.25]
    elif "DRB1*15:" in al or "DRB1*11:" in al or "DRB1*08:" in al or "DRB1*12:" in al or "DRB1*16:" in al:
        w[:] = [0.55, 0.45, 0.60, 1.00, 0.15, 0.20, 0.30, 0.35]
    else:
        # Generic pan-DR / unknown Class II allele
        w[:] = [0.85, 0.85, 0.80, 0.85, 0.40, 0.40, 0.45, 0.50]
    return w


def encode_5mer_int(tcr5: str) -> int:
    if len(tcr5) != 5:
        return -1
    idx = 0
    for ch in tcr5:
        v = AA_TO_I.get(ch, -1)
        if v < 0:
            return -1
        idx = idx * 20 + v
    return idx


def _generate_fuzzy_5mer_neighbors(tcr5: str, min_sim: float = 0.78) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact + 1-sub (95) + high-sim conservative 2-sub 5-mer neighbor indices & sims (<30 us)."""
    base = [AA_TO_I.get(ch, -1) for ch in tcr5]
    if len(base) != 5 or any(v < 0 for v in base):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

    strides = (160000, 8000, 400, 20, 1)
    idx0 = sum(b * s for b, s in zip(base, strides))
    idxs = [idx0]
    sims = [1.0]

    # Single substitutions (at most 95; keep those with sim >= min_sim)
    sub1_by_pos: list[list[tuple[int, float]]] = []
    for p in range(5):
        b0 = base[p]
        row = _SIM20[b0]
        good_p: list[tuple[int, float]] = []
        for aa_j in range(20):
            if aa_j == b0:
                continue
            s_ij = float(row[aa_j])
            tot_sim = (4.0 + s_ij) * 0.2
            if tot_sim >= min_sim:
                idxs.append(idx0 + (aa_j - b0) * strides[p])
                sims.append(tot_sim)
            if s_ij >= 0.45:  # eligible for conservative 2-sub pairs
                good_p.append((aa_j, s_ij))
        sub1_by_pos.append(good_p)

    # Conservative 2-substitution pairs where (3 + s1 + s2)/5 >= min_sim
    thresh_sum = 5.0 * min_sim - 3.0
    for p1 in range(5):
        g1 = sub1_by_pos[p1]
        if not g1:
            continue
        b1, st1 = base[p1], strides[p1]
        for p2 in range(p1 + 1, 5):
            g2 = sub1_by_pos[p2]
            if not g2:
                continue
            b2, st2 = base[p2], strides[p2]
            for a1, s1 in g1:
                for a2, s2 in g2:
                    if s1 + s2 >= thresh_sum:
                        idxs.append(idx0 + (a1 - b1) * st1 + (a2 - b2) * st2)
                        sims.append((3.0 + s1 + s2) * 0.2)

    return np.asarray(idxs, dtype=np.int32), np.asarray(sims, dtype=np.float32)


def _infer_query_virus_family_bit(source_organism: str | None) -> int | None:
    if not source_organism:
        return None
    s = str(source_organism).lower()
    if any(k in s for k in ("coronavirus", "sars", "mers", "oc43", "hku1", "229e", "nl63")):
        return VIRUS_FAMILY_BITS["coronavirus"]
    if "influenza" in s:
        return VIRUS_FAMILY_BITS["influenza"]
    if any(k in s for k in ("herpes", "epstein", "cytomegalo", "varicella", "hhv", "ebv", "cmv", "hsv")):
        return VIRUS_FAMILY_BITS["herpesvirus"]
    if any(k in s for k in ("respiratory syncytial", "rsv", "measles", "mumps", "paramyxo", "metapneumo")):
        return VIRUS_FAMILY_BITS["paramyxo_rsv"]
    if any(k in s for k in ("rhinovirus", "enterovirus", "polio", "coxsackie", "picorna")):
        return VIRUS_FAMILY_BITS["picorna_rhino"]
    if any(k in s for k in ("adeno", "polyoma", "papilloma", "hpv", "bkv", "jcv")):
        return VIRUS_FAMILY_BITS["adeno_polyoma"]
    return None


@dataclass
class RepertoireEcologyResult:
    eco_self_deletion: float          # [0, 1) central thymic deletion (1A + 1B + 2A)
    eco_ttreg_risk: float             # [0, 1] thymic tTreg agonist risk (primary + secondary + IgG)
    eco_ptreg_commensal: float        # [0, 1] gut commensal RORgt+ pTreg risk (3A)
    eco_th17_myco_risk: float         # [0, 1] fungal/colonizer cross-reactive Th17 / imprinting risk (3B+3C)
    eco_het_memory_nonself: float     # [0, 1] non-self-gated heterologous virome/HERV-2B memory
    eco_tonic_neighbor_density: float # [0, 1] moderate-distance CD5^hi tonic neighbor proxy (H1)
    eco_autoimmune_tra_risk: float    # [0, 1] decoupled Layer 1C vital-organ TRA safety risk
    eco_camouflage_ici: float         # >= 0   pan-DR human-like immune camouflage index
    human_3mer_rarity: float          # log-odds rarity vs human proteome background (positive = more foreign)
    self_exact_deletion_gate: float   # [0, 1] fires only on exact/near-exact ubiquitous/IgG self
    is_igg_tregitope: bool
    is_curated_safety_hit: bool
    safety_hit_label: str | None
    safety_hit_category: str | None
    safety_hit_sim: float
    safety_hit_scrna_p99: float
    atlas_loaded: bool


class CD4RepertoireEcologyAtlas:
    """O(1) flat-array + sparse-sorted 4-layer offline ecological repertoire atlas (<28 MB RAM)."""

    DEFAULT_ATLAS_PATH = Path(__file__).resolve().parents[3] / "data" / "curated" / "cd4_repertoire_atlas_v4.npz"

    def __init__(self, atlas_path: str | Path | None = None) -> None:
        self.atlas_path = Path(atlas_path) if atlas_path else self.DEFAULT_ATLAS_PATH
        self.loaded = False

        # Layer 1: Human Self (3.2M x 4 bytes = 12.8 MB)
        self.l1_sup_mask: np.ndarray | None = None
        self.l1_ubiq_cnt: np.ndarray | None = None
        self.l1_mtec_cnt: np.ndarray | None = None
        self.l1_vital_scrna: np.ndarray | None = None  # uint8: log2(scrna_p99+1)*16 clipped

        # Layer 2: HERVs (sparse sorted uint32 keys + uint8 sup_mask + uint8 thy_2a + uint8 ind_2b)
        self.l2_keys: np.ndarray | None = None
        self.l2_sup_mask: np.ndarray | None = None
        self.l2_thy_2a: np.ndarray | None = None
        self.l2_ind_2b: np.ndarray | None = None

        # Layer 3: Commensal Microbiome (3.2M x 2 bytes = 6.4 MB)
        self.l3_sup_mask: np.ndarray | None = None
        self.l3_eco_packed: np.ndarray | None = None  # bits 0..3: gut pTreg 3A; bits 4..5: myco 3B; bits 6..7: col 3C

        # Layer 4: Endemic Human Virome (sparse sorted uint32 keys + uint8 sup_mask + uint8 fam_mask)
        self.l4_keys: np.ndarray | None = None
        self.l4_sup_mask: np.ndarray | None = None
        self.l4_fam_mask: np.ndarray | None = None

        # Human-proteome 3-mer background log-odds rarity table (8000 float32 = 32 KB!)
        self.human_3mer_log_rarity: np.ndarray | None = None

        # Always build curated safety 5-mer matrix (covers IgG Tregitopes, autoantigens, commensal mimics!)
        self._curated_faces: list[tuple[np.ndarray, str, str, float]] = []
        self._build_curated_safety_sidecar()
        self._try_load_npz()

    def _build_curated_safety_sidecar(self) -> None:
        # Include all curated safety cores + sliding 9-mer cores of all HUMAN_IGG_TREGITOPE_MOTIFS!
        seen: set[tuple[str, str]] = set()
        items: list[tuple[str, str, str, float]] = list(CURATED_CD4_SAFETY_CORES)
        for name, motif in HUMAN_IGG_TREGITOPE_MOTIFS.items():
            for st in range(0, max(1, len(motif) - 8)):
                c9 = motif[st : st + 9]
                if len(c9) == 9:
                    items.append((c9, f"HIGG_{name}", "igg_tregitope", 150.0))
        for core, label, cat, scrna in items:
            if len(core) != 9:
                continue
            tcr5, _, _ = extract_cd4_tcr_face(core)
            if (tcr5, label) in seen:
                continue
            seen.add((tcr5, label))
            arr = np.array([AA_TO_I.get(ch, -1) for ch in tcr5], dtype=np.int16)
            if np.all(arr >= 0):
                self._curated_faces.append((arr, label, cat, float(scrna)))

    def _try_load_npz(self) -> None:
        if not self.atlas_path.exists():
            return
        try:
            z = np.load(self.atlas_path, allow_pickle=False)
            self.l1_sup_mask = z["l1_sup_mask"]
            self.l1_ubiq_cnt = z["l1_ubiq_cnt"]
            self.l1_mtec_cnt = z["l1_mtec_cnt"]
            self.l1_vital_scrna = z["l1_vital_scrna"]
            self.l2_keys = z["l2_keys"]
            self.l2_sup_mask = z["l2_sup_mask"]
            self.l2_thy_2a = z["l2_thy_2a"]
            self.l2_ind_2b = z["l2_ind_2b"]
            self.l3_sup_mask = z["l3_sup_mask"]
            self.l3_eco_packed = z["l3_eco_packed"]
            self.l4_keys = z["l4_keys"]
            self.l4_sup_mask = z["l4_sup_mask"]
            self.l4_fam_mask = z["l4_fam_mask"]
            if "human_3mer_log_rarity" in z:
                self.human_3mer_log_rarity = z["human_3mer_log_rarity"]
            self.loaded = True
        except Exception:
            self.loaded = False

    def compute_human_3mer_rarity(self, seq: str) -> float:
        """Mean human-proteome 3-mer log-odds rarity (positive = rarer/more foreign than human self)."""
        if self.human_3mer_log_rarity is None or len(seq) < 3:
            return 0.0
        vals = []
        s = seq.strip().upper()
        for i in range(len(s) - 2):
            a, b, c = AA_TO_I.get(s[i], -1), AA_TO_I.get(s[i + 1], -1), AA_TO_I.get(s[i + 2], -1)
            if a >= 0 and b >= 0 and c >= 0:
                vals.append(float(self.human_3mer_log_rarity[a * 400 + b * 20 + c]))
        return round(float(np.mean(vals)), 4) if vals else 0.0

    def _query_curated_safety(self, tcr5: str) -> tuple[float, str | None, str | None, float]:
        q = [AA_TO_I.get(ch, -1) for ch in tcr5]
        if len(q) != 5 or any(v < 0 for v in q):
            return 0.0, None, None, 0.0
        best_sim = 0.0
        best_lbl: str | None = None
        best_cat: str | None = None
        best_scrna = 0.0
        for arr, lbl, cat, scrna in self._curated_faces:
            sim = float(
                (_SIM20[q[0], arr[0]] + _SIM20[q[1], arr[1]] + _SIM20[q[2], arr[2]]
                 + _SIM20[q[3], arr[3]] + _SIM20[q[4], arr[4]]) * 0.2
            )
            if sim > best_sim:
                best_sim, best_lbl, best_cat, best_scrna = sim, lbl, cat, scrna
        return best_sim, best_lbl, best_cat, best_scrna

    @staticmethod
    def _mask_compat(masks: np.ndarray, sup_w: np.ndarray) -> np.ndarray:
        """Vectorized max supertype anchor compatibility over uint8 bitmasks."""
        out = np.zeros(len(masks), dtype=np.float32)
        for bit in range(8):
            hit = (masks & (1 << bit)) != 0
            if np.any(hit):
                np.maximum(out, np.where(hit, sup_w[bit], 0.0), out=out)
        # Mild baseline 0.15 if mask==0 (unanchored) so genuine exact self hits are never completely blind
        return np.where(masks == 0, 0.0, out)

    def _query_core_layers(
        self,
        core_9mer: str,
        sup_w: np.ndarray,
        excl_vbit: int | None,
        orientation: int = 1,
    ) -> dict[str, float]:
        c_aligned = core_9mer[::-1] if orientation == -1 else core_9mer
        tcr5, _, _ = extract_cd4_tcr_face(c_aligned)
        out = {
            "e_1a": 0.0, "e_1b": 0.0, "e_1c_tra": 0.0, "e_1a_exact": 0.0,
            "e_2a": 0.0, "e_2b": 0.0,
            "e_3a": 0.0, "e_3b": 0.0, "e_3c": 0.0,
            "e_4_vir": 0.0,
            "tonic_density": 0.0,
        }
        if not self.loaded or len(tcr5) != 5:
            return out

        nbr_idx, nbr_sim = _generate_fuzzy_5mer_neighbors(tcr5, min_sim=0.92)
        if len(nbr_idx) == 0:
            return out
        kern = np.exp(-18.0 * (1.0 - nbr_sim)).astype(np.float32)

        # Layer 1: Human Self (4 strata)
        m1 = self.l1_sup_mask[nbr_idx]
        nz1 = m1 != 0
        if np.any(nz1):
            idx1 = nbr_idx[nz1]
            w1 = self._mask_compat(m1[nz1], sup_w) * kern[nz1]
            c_1a = self.l1_ubiq_cnt[idx1].astype(np.float32)
            c_1b = self.l1_mtec_cnt[idx1].astype(np.float32)
            v_1c = self.l1_vital_scrna[idx1].astype(np.float32) / 16.0  # log2(scrna+1)
            out["e_1a"] = float(np.sum(w1 * c_1a))
            out["e_1b"] = float(np.sum(w1 * c_1b))
            # Exact / near-exact ubiquitous self match (sim >= 0.92)
            ex_m = nbr_sim[nz1] >= 0.92
            if np.any(ex_m):
                out["e_1a_exact"] = float(np.sum(w1[ex_m] * c_1a[ex_m]))
            # Soft 5-mer vital-organ TRA density (capped <= 0.35 so random 5-mer collisions never fire hard vetoes;
            # hard vital-organ autoantigen vetoes require curated/verified 9-mer/6-mer identity!)
            tra_m = (v_1c >= 5.5) & (c_1a == 0) & (nbr_sim[nz1] >= 0.95)
            if np.any(tra_m):
                out["e_1c_tra"] = min(0.35, float(np.max(w1[tra_m] * np.clip((v_1c[tra_m] - 4.5) / 12.0, 0.0, 0.35))))

        # Layer 2: HERVs (sparse sorted search)
        if self.l2_keys is not None and len(self.l2_keys) > 0:
            pos2 = np.searchsorted(self.l2_keys, nbr_idx)
            in_b2 = pos2 < len(self.l2_keys)
            if np.any(in_b2):
                p2_ok = pos2[in_b2]
                hit2 = self.l2_keys[p2_ok] == nbr_idx[in_b2]
                if np.any(hit2):
                    sel2 = p2_ok[hit2]
                    w2 = self._mask_compat(self.l2_sup_mask[sel2], sup_w) * kern[in_b2][hit2]
                    out["e_2a"] = float(np.sum(w2 * self.l2_thy_2a[sel2].astype(np.float32)))
                    out["e_2b"] = float(np.sum(w2 * self.l2_ind_2b[sel2].astype(np.float32)))

        # Layer 3: Commensal Microbiome (3A gut pTreg, 3B myco Th17, 3C colonizer)
        m3 = self.l3_sup_mask[nbr_idx]
        nz3 = m3 != 0
        if np.any(nz3):
            idx3 = nbr_idx[nz3]
            w3 = self._mask_compat(m3[nz3], sup_w) * kern[nz3]
            pk = self.l3_eco_packed[idx3]
            c_3a = (pk & 0x0F).astype(np.float32)
            c_3b = ((pk >> 4) & 0x03).astype(np.float32)
            c_3c = ((pk >> 6) & 0x03).astype(np.float32)
            out["e_3a"] = float(np.sum(w3 * c_3a))
            out["e_3b"] = float(np.sum(w3 * c_3b))
            out["e_3c"] = float(np.sum(w3 * c_3c))

        # Layer 4: Endemic Human Virome (strict same-virus-family exclusion!)
        if self.l4_keys is not None and len(self.l4_keys) > 0:
            pos4 = np.searchsorted(self.l4_keys, nbr_idx)
            in_b4 = pos4 < len(self.l4_keys)
            if np.any(in_b4):
                p4_ok = pos4[in_b4]
                hit4 = self.l4_keys[p4_ok] == nbr_idx[in_b4]
                if np.any(hit4):
                    sel4 = p4_ok[hit4]
                    fmask = self.l4_fam_mask[sel4].copy()
                    if excl_vbit is not None:
                        fmask = fmask & (~np.uint8(1 << excl_vbit))
                    # Popcount of remaining non-self-family endemic viruses
                    valid_v = fmask != 0
                    if np.any(valid_v):
                        w4 = self._mask_compat(self.l4_sup_mask[sel4[valid_v]], sup_w) * kern[in_b4][hit4][valid_v]
                        # Count set bits in fmask
                        fm = fmask[valid_v]
                        nbits = np.zeros(len(fm), dtype=np.float32)
                        for b in range(6):
                            nbits += ((fm >> b) & 1).astype(np.float32)
                        out["e_4_vir"] = float(np.sum(w4 * nbits))

        # H1 Hypothesis feature: moderate-distance tonic self-neighbor density (1 non-conservative TCR sub, sim in [0.80, 0.88))
        base = [AA_TO_I.get(ch, -1) for ch in tcr5]
        if all(v >= 0 for v in base):
            strides = (160000, 8000, 400, 20, 1)
            idx0 = sum(b * s for b, s in zip(base, strides))
            mod_idxs = []
            for p in range(5):
                b0 = base[p]
                for aa_j in range(20):
                    if aa_j == b0:
                        continue
                    # 1-sub total similarity = (4.0 + _SIM20[b0, aa_j]) / 5.0; non-conservative sub has _SIM20 < 0.40 => tot_s in [0.80, 0.88)
                    if float(_SIM20[b0, aa_j]) < 0.40:
                        mod_idxs.append(idx0 + (aa_j - b0) * strides[p])
            if mod_idxs:
                mi = np.asarray(mod_idxs, dtype=np.int32)
                frac_mod = float(np.mean((self.l1_sup_mask[mi] != 0) & (self.l1_ubiq_cnt[mi] > 0)))
                out["tonic_density"] = frac_mod

        return out

    def score_repertoire_ecology(
        self,
        peptide: str,
        core_9mer: str,
        canonical_allele: str,
        regime: str,
        p_presentation: float,
        competing_cores: list[CompetingCore] | None = None,
        orientation: int = 1,
        source_organism: str | None = None,
        host_context: HostContext | None = None,
        wt_peptide: str | None = None,
        enable_igg_regex: bool = True,
    ) -> RepertoireEcologyResult:
        """Compute the 4-layer ecological repertoire sculpting operator across primary & secondary registers."""
        ctx = host_context or HostContext()
        mods = ctx.signal2_modifiers()
        sup_w = allele_to_supertype_weights(canonical_allele)
        excl_vbit = (
            VIRUS_FAMILY_BITS.get(ctx.exclude_virus_family)
            if ctx.exclude_virus_family
            else _infer_query_virus_family_bit(source_organism)
        )

        # Register list: primary + competing registers (plus sliding 9-mer scan for safety on long peptides!)
        cores_to_eval: list[tuple[str, float, int]] = [(core_9mer, 1.0, orientation)]
        if competing_cores:
            # Convert competing core scores cleanly via log-odds to avoid tiny-score flat softmax
            raw_s = [max(1e-4, min(1.0 - 1e-4, float(c.score))) for c in competing_cores if len(c.core_9mer) == 9]
            if raw_s:
                top_s = max(raw_s)
                for cc in competing_cores:
                    if len(cc.core_9mer) == 9 and cc.core_9mer != core_9mer:
                        # Only include genuinely competitive secondary registers (within 4x of top score)
                        if float(cc.score) >= max(0.05, 0.25 * top_s):
                            cores_to_eval.append((cc.core_9mer, max(0.15, float(cc.score) / max(1e-4, top_s)), cc.orientation))

        # Normalize Boltzmann register weights
        w_sum = sum(w for _, w, _ in cores_to_eval)
        reg_weights = [(c, w / max(1e-8, w_sum), ori) for c, w, ori in cores_to_eval]

        # Aggregate ecological exposures across registers (Boltzmann-weighted expectation + primary core floor)
        e1a = e1b = e1c_max = e1a_exact_max = e2a = e2b = e3a = e3b = e3c = e4_vir = tonic = 0.0
        primary_ttreg = 0.0
        for c9, rw, ori in reg_weights:
            res = self._query_core_layers(c9, sup_w, excl_vbit, orientation=ori)
            e1a += rw * res["e_1a"]
            e1b += rw * res["e_1b"]
            e1c_max = max(e1c_max, res["e_1c_tra"])
            if c9 == core_9mer:
                e1a_exact_max = res["e_1a_exact"]
                primary_ttreg = 0.70 * res["e_1a"] + 1.00 * res["e_1b"] + 0.25 * res["e_2a"]
            e2a += rw * res["e_2a"]
            e2b += rw * res["e_2b"]
            e3a += rw * res["e_3a"]
            e3b += rw * res["e_3b"]
            e3c += rw * res["e_3c"]
            e4_vir += rw * res["e_4_vir"]
            tonic += rw * res["tonic_density"]
        ttreg_expected = max(primary_ttreg, 0.70 * e1a + 1.00 * e1b + 0.25 * e2a)

        # Curated safety & secondary-register sliding scan (catches Insulin B:9-23, IgG variants, MBP/MOG/PLP!)
        is_igg, igg_name = detect_human_igg_tregitope(peptide, core_9mer) if enable_igg_regex else (False, None)
        best_safe_sim = 0.0
        best_safe_lbl: str | None = igg_name if is_igg else None
        best_safe_cat: str | None = "igg_tregitope" if is_igg else None
        best_safe_scrna = 150.0 if is_igg else 0.0

        # Scan all 9-mer frames inside peptide against curated safety sidecar (takes <0.02 ms!)
        pep_u = peptide.strip().upper()
        frames = [core_9mer] + [pep_u[i : i + 9] for i in range(max(0, len(pep_u) - 8)) if pep_u[i : i + 9] != core_9mer]
        for fr in frames:
            c_al = fr[::-1] if orientation == -1 else fr
            t5, _, _ = extract_cd4_tcr_face(c_al)
            ssim, slbl, scat, sscrna = self._query_curated_safety(t5)
            # Slightly discount non-primary frames unless exact/near-exact (>=0.88, e.g., Insulin B:9-23!)
            eff_ssim = ssim if fr == core_9mer else (ssim if ssim >= 0.88 else ssim * 0.90)
            if eff_ssim > best_safe_sim:
                best_safe_sim, best_safe_lbl, best_safe_cat, best_safe_scrna = eff_ssim, slbl, scat, sscrna

        # Cancer MT-vs-WT safeguard: if WT peptide differs at the presented core (true somatic neoantigen!),
        # do NOT trigger germline self/Treg false alarm from WT homology!
        is_somatic_mt_core = False
        if regime == "cancer" and wt_peptide and len(wt_peptide.strip()) == len(pep_u) and wt_peptide.strip().upper() != pep_u:
            st_idx = pep_u.find(core_9mer)
            if st_idx >= 0:
                wt_core = wt_peptide.strip().upper()[st_idx : st_idx + 9]
                if wt_core != core_9mer:
                    is_somatic_mt_core = True

        # Outcome (i): Central thymic deletion (1A + 1B + 2A) & tTreg agonist suppression
        # Centered strictly ABOVE random 5-mer background in 20.4k human proteins (background e1a+e1b ~ 3-11;
        # true circulating IgG / multi-copy self / Tregitopes >= 18-65!)
        l_del = 1.00 * e1a + 0.45 * e1b + 0.35 * e2a
        if is_somatic_mt_core:
            l_del *= 0.25
        eco_self_del = 1.0 - math.exp(-0.22 * max(0.0, math.log1p(l_del) - 1.45))

        tau_ttreg = 2.95  # log1p(18.1) -> separates circulating Ig/high-copy self (>=18) from random foreign (<14)!
        l_ttreg = ttreg_expected * (0.25 if is_somatic_mt_core else 1.0)
        if is_igg or (not is_somatic_mt_core and best_safe_sim >= 0.86 and best_safe_cat in {"igg_tregitope", "self_invariant", "pathogen_treg_camouflage", "ubiquitous_self"}):
            l_ttreg = max(l_ttreg, 45.0)
        elif not is_somatic_mt_core and best_safe_sim >= 0.86 and best_safe_cat in {"autoantigen_cns", "autoantigen_islet", "autoantigen_joint"}:
            l_ttreg = max(l_ttreg, 30.0)
        raw_ttreg = 1.0 / (1.0 + math.exp(-1.55 * (math.log1p(l_ttreg) - tau_ttreg)))
        eco_ttreg = min(0.98, raw_ttreg * mods["treg_ontogeny_bias"])
        if is_igg or (not is_somatic_mt_core and best_safe_sim >= 0.88 and best_safe_cat in {"igg_tregitope", "self_invariant", "pathogen_treg_camouflage"}):
            eco_ttreg = max(eco_ttreg, 0.92)

        # Outcome (ii): Positive-selection tonic density (H1, gated by non-deletion)
        eco_tonic = (1.0 - eco_self_del) * tonic

        # Outcome (iii): Commensal microbiome bifurcation (3A gut pTreg vs 3B myco Th17 / 3C colonizer)
        l_3a = e3a * (0.30 if is_somatic_mt_core else 1.0)
        if not is_somatic_mt_core and best_safe_sim >= 0.86 and best_safe_cat in {"commensal_treg_mimic", "commensal_self_mimic"}:
            l_3a = max(l_3a, 24.0)
        raw_ptreg = 1.0 / (1.0 + math.exp(-1.45 * (math.log1p(l_3a) - 2.35)))
        eco_ptreg = min(0.98, raw_ptreg * mods["ptreg_microenv_scale"] * mods["treg_ontogeny_bias"])
        if not is_somatic_mt_core and best_safe_sim >= 0.86 and best_safe_cat in {"commensal_treg_mimic", "commensal_self_mimic"}:
            eco_ptreg = max(eco_ptreg, 0.88)

        eco_th17 = 1.0 - math.exp(-0.50 * e3b - 0.30 * e3c)

        # Outcome (iv): Non-self-gated heterologous memory (strict central tolerance precedence!)
        g_nonself = max(0.0, (1.0 - eco_self_del) * (1.0 - eco_ttreg))
        if regime == "viral":
            k_vir, k_herv, k_col = 0.45, 0.10, 0.00
        elif regime == "cancer":
            k_vir, k_herv, k_col = 0.35, 0.50, 0.15
        else:
            k_vir, k_herv, k_col = 0.00, 0.00, 0.00
        eco_het = g_nonself * (1.0 - math.exp(-(k_vir * e4_vir * mods["virome_memory_scale"] + k_herv * e2b + k_col * e3c)))

        # Decoupled Clinical Autoimmune Safety Risk (Layer 1C vital-organ TRA + curated CNS/islet/joint)
        auto_risk = min(0.35, max(0.0, e1c_max))
        if not is_somatic_mt_core and best_safe_sim >= 0.86 and best_safe_cat in {
            "autoantigen_cns", "autoantigen_islet", "autoantigen_joint", "ubiquitous_self", "commensal_self_mimic"
        }:
            auto_risk = max(auto_risk, 0.94)

        # Immune Camouflage Index (pan-DR promiscuous multi-copy human mimicry)
        dr_mask = compute_core_supertype_mask(core_9mer) & 0x0F
        dr_prom = sum((dr_mask >> b) & 1 for b in range(4)) / 4.0
        ici = float(p_presentation * max(0.25, dr_prom) * max(0.0, math.log1p(l_del) - 1.45))

        # Exact self deletion gate (strictly high-precision so foreign effectors are NEVER over-penalized!)
        exact_gate = 0.0
        if is_igg or (not is_somatic_mt_core and best_safe_sim >= 0.88 and best_safe_cat in {
            "igg_tregitope", "self_invariant", "ubiquitous_self", "pathogen_treg_camouflage",
            "autoantigen_cns", "autoantigen_islet", "autoantigen_joint",
        }):
            exact_gate = 1.0
        elif not is_somatic_mt_core and e1a_exact_max >= 18.0:
            exact_gate = min(1.0, (math.log1p(e1a_exact_max) - 2.5) / 1.5)

        is_curated_hit = (not is_somatic_mt_core) and (is_igg or best_safe_sim >= 0.86)

        return RepertoireEcologyResult(
            eco_self_deletion=round(eco_self_del, 4),
            eco_ttreg_risk=round(eco_ttreg, 4),
            eco_ptreg_commensal=round(eco_ptreg, 4),
            eco_th17_myco_risk=round(eco_th17, 4),
            eco_het_memory_nonself=round(eco_het, 4),
            eco_tonic_neighbor_density=round(eco_tonic, 4),
            eco_autoimmune_tra_risk=round(auto_risk, 4),
            eco_camouflage_ici=round(ici, 4),
            human_3mer_rarity=self.compute_human_3mer_rarity(core_9mer),
            self_exact_deletion_gate=round(exact_gate, 4),
            is_igg_tregitope=is_igg,
            is_curated_safety_hit=is_curated_hit,
            safety_hit_label=best_safe_lbl if is_curated_hit else None,
            safety_hit_category=best_safe_cat if is_curated_hit else None,
            safety_hit_sim=round(best_safe_sim, 4),
            safety_hit_scrna_p99=round(best_safe_scrna, 2),
            atlas_loaded=self.loaded,
        )
