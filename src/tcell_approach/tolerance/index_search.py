"""Fast CPU self-tolerance nearest-neighbor search, open-source JanusMatrix, and ZCA whitening."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from tcell_approach.schemas import CompetingCore

from .self_peptidome import SelfPeptideEntry, build_default_self_peptidome
from .tcr_masking import (
    _AA_SIM_MATRIX_PADDED,
    encode_face_indices,
    extract_cd4_tcr_face,
    extract_cd8_tcr_face,
    tcr_facing_similarity,
)


@dataclass
class SelfToleranceMatch:
    nearest_peptide: str | None
    nearest_gene: str | None
    tcr_similarity: float
    thymic_weighted_similarity: float
    scrna_p99_critical: float
    critical_lineage: str
    ms_confirmed: bool
    janus_human_degeneracy: int
    janus_microbiome_degeneracy: int
    secondary_register_max_sim: float = 0.0
    # Dedicated critical-organ safety hit so TTN/MAGE-A12 mimics are NEVER shadowed by benign nearest self!
    safety_hit_peptide: str | None = None
    safety_hit_gene: str | None = None
    safety_hit_similarity: float = 0.0
    safety_hit_scrna_p99: float = 0.0
    safety_hit_lineage: str = "none"


class _VectorizedFaceBucket:
    """Contiguous uint8 matrix of equal-length TCR faces for fast vectorized CPU similarity."""

    def __init__(self, entries: list[SelfPeptideEntry], faces: list[str]) -> None:
        self.entries = entries
        self.length = len(faces[0]) if faces else 0
        self.mat = np.vstack([encode_face_indices(f) for f in faces]) if faces else np.zeros((0, 0), dtype=np.uint8)
        self.is_micro = np.array([e.source_catalog == "commensal_microbiome" for e in entries], dtype=bool)
        self.is_crit_organ = np.array([e.scrna_p99_critical >= 10.0 for e in entries], dtype=bool)
        self.scrna_p99 = np.array([e.scrna_p99_critical for e in entries], dtype=np.float32)

    def score_query(self, q_idx: np.ndarray, q_weights: np.ndarray | None = None) -> np.ndarray:
        # q_idx shape (L,), self.mat shape (N, L) -> sims shape (N,)
        pair_sims = _AA_SIM_MATRIX_PADDED[self.mat, q_idx[None, :]]  # (N, L)
        if q_weights is not None and len(q_weights) == self.length:
            w = q_weights / (float(np.sum(q_weights)) + 1e-8)
            return pair_sims @ w
        return pair_sims.mean(axis=1)


class SelfToleranceIndex:
    """Vectorized allele-partitioned CPU index for TCR-facing self-tolerance, safety & JanusMatrix."""

    def __init__(self, entries: list[SelfPeptideEntry] | None = None) -> None:
        self.entries = entries if entries is not None else build_default_self_peptidome()
        self._by_allele_cd8: dict[str, list[tuple[SelfPeptideEntry, str, list[float]]]] = defaultdict(list)
        self._by_allele_cd4: dict[str, list[tuple[SelfPeptideEntry, str]]] = defaultdict(list)
        self._vec_cd8: dict[str, dict[int, _VectorizedFaceBucket]] = {}
        self._vec_cd4: dict[str, _VectorizedFaceBucket] = {}
        self._pan_cd8: dict[int, _VectorizedFaceBucket] = {}
        self._pan_cd4: _VectorizedFaceBucket | None = None
        self._build()

    def _build(self) -> None:
        cd8_by_al_len: dict[str, dict[int, tuple[list[SelfPeptideEntry], list[str]]]] = defaultdict(
            lambda: defaultdict(lambda: ([], []))
        )
        pan_cd8_len: dict[int, tuple[list[SelfPeptideEntry], list[str]]] = defaultdict(lambda: ([], []))
        cd4_by_al: dict[str, tuple[list[SelfPeptideEntry], list[str]]] = defaultdict(lambda: ([], []))
        pan_cd4_entries: list[SelfPeptideEntry] = []
        pan_cd4_faces: list[str] = []

        for entry in self.entries:
            if entry.core_9mer and len(entry.core_9mer) == 9:
                tcr5, _, _ = extract_cd4_tcr_face(entry.core_9mer)
                self._by_allele_cd4[entry.canonical_allele].append((entry, tcr5))
                cd4_by_al[entry.canonical_allele][0].append(entry)
                cd4_by_al[entry.canonical_allele][1].append(tcr5)
                pan_cd4_entries.append(entry)
                pan_cd4_faces.append(tcr5)
            else:
                face, weights = extract_cd8_tcr_face(entry.peptide, entry.canonical_allele)
                if not face:
                    continue
                self._by_allele_cd8[entry.canonical_allele].append((entry, face, weights))
                cd8_by_al_len[entry.canonical_allele][len(face)][0].append(entry)
                cd8_by_al_len[entry.canonical_allele][len(face)][1].append(face)
                pan_cd8_len[len(face)][0].append(entry)
                pan_cd8_len[len(face)][1].append(face)

        for al, by_len in cd8_by_al_len.items():
            self._vec_cd8[al] = {L: _VectorizedFaceBucket(es, fs) for L, (es, fs) in by_len.items()}
        self._pan_cd8 = {L: _VectorizedFaceBucket(es, fs) for L, (es, fs) in pan_cd8_len.items()}
        for al, (es, fs) in cd4_by_al.items():
            self._vec_cd4[al] = _VectorizedFaceBucket(es, fs)
        if pan_cd4_entries:
            self._pan_cd4 = _VectorizedFaceBucket(pan_cd4_entries, pan_cd4_faces)

    def _scan_buckets(
        self,
        buckets: dict[int, _VectorizedFaceBucket],
        q_face: str,
        q_weights: list[float] | None,
        scale: float,
        include_microbiome: bool,
        degeneracy_threshold: float,
    ) -> tuple[float, SelfPeptideEntry | None, int, int, float, SelfPeptideEntry | None]:
        q_len = len(q_face)
        q_idx = encode_face_indices(q_face)
        q_w = np.asarray(q_weights, dtype=np.float32) if (q_weights and len(q_weights) == q_len) else None

        best_sim = 0.0
        best_entry: SelfPeptideEntry | None = None
        best_safe_sim = 0.0
        best_safe_entry: SelfPeptideEntry | None = None
        human_deg = 0
        micro_deg = 0

        for L, bucket in buckets.items():
            if len(bucket.entries) == 0:
                continue
            if L == q_len:
                sims = bucket.score_query(q_idx, q_w) * scale
            elif abs(L - q_len) <= 2:
                # Vectorized sliding alignment for modest 1-2 aa bulge length differences
                diff = abs(L - q_len)
                length_pen = max(0.5, 1.0 - 0.12 * diff)
                if L > q_len:
                    best_sub = np.zeros(len(bucket.entries), dtype=np.float32)
                    for sh in range(diff + 1):
                        sub_s = _AA_SIM_MATRIX_PADDED[bucket.mat[:, sh : sh + q_len], q_idx[None, :]].mean(axis=1)
                        np.maximum(best_sub, sub_s, out=best_sub)
                    sims = best_sub * (length_pen * scale)
                else:
                    best_sub = np.zeros(len(bucket.entries), dtype=np.float32)
                    for sh in range(diff + 1):
                        sub_s = _AA_SIM_MATRIX_PADDED[bucket.mat, q_idx[None, sh : sh + L]].mean(axis=1)
                        np.maximum(best_sub, sub_s, out=best_sub)
                    sims = best_sub * (length_pen * scale)
            else:
                continue

            if not include_microbiome and np.any(bucket.is_micro):
                sims = np.where(bucket.is_micro, -1.0, sims)

            deg_mask = sims >= degeneracy_threshold
            if np.any(deg_mask):
                micro_deg += int(np.sum(deg_mask & bucket.is_micro))
                human_deg += int(np.sum(deg_mask & (~bucket.is_micro)))

            top_i = int(np.argmax(sims))
            top_v = float(sims[top_i])
            if top_v > best_sim:
                best_sim = top_v
                best_entry = bucket.entries[top_i]

            # Track highest-similarity critical-organ self-peptide (scrna_p99 >= 10) separately!
            crit_mask = bucket.is_crit_organ & (sims >= 0.0)
            if np.any(crit_mask):
                crit_sims = np.where(crit_mask, sims, -1.0)
                ci = int(np.argmax(crit_sims))
                cv = float(crit_sims[ci])
                if cv > best_safe_sim:
                    best_safe_sim = cv
                    best_safe_entry = bucket.entries[ci]

        return best_sim, best_entry, human_deg, micro_deg, best_safe_sim, best_safe_entry

    def query_cd8(
        self,
        peptide: str,
        canonical_allele: str,
        include_microbiome: bool = False,
        degeneracy_threshold: float = 0.78,
    ) -> SelfToleranceMatch:
        buckets = self._vec_cd8.get(canonical_allele)
        allele_restricted = bool(buckets)
        if not buckets:
            buckets = self._pan_cd8
        if not buckets:
            return SelfToleranceMatch(None, None, 0.0, 0.0, 0.0, "none", False, 0, 0)

        q_face, q_weights = extract_cd8_tcr_face(peptide, canonical_allele)
        scale = 1.0 if allele_restricted else 0.70
        best_sim, best_entry, human_deg, micro_deg, safe_sim, safe_entry = self._scan_buckets(
            buckets, q_face, q_weights, scale, include_microbiome, degeneracy_threshold
        )

        if best_entry is None:
            return SelfToleranceMatch(None, None, 0.0, 0.0, 0.0, "none", False, 0, 0)

        # If a high-risk critical-organ mimic (e.g. MAGE-A12 / TTN) is >= 0.85 similarity, surface its risk!
        eff_scrna = best_entry.scrna_p99_critical
        eff_lineage = best_entry.critical_lineage
        if safe_entry is not None and safe_sim >= 0.85 and safe_entry.scrna_p99_critical > eff_scrna:
            eff_scrna = safe_entry.scrna_p99_critical
            eff_lineage = safe_entry.critical_lineage

        thymic_sim = best_sim * (0.5 + 0.5 * best_entry.thymic_mtec_weight)
        return SelfToleranceMatch(
            nearest_peptide=best_entry.peptide,
            nearest_gene=best_entry.gene_symbol,
            tcr_similarity=round(best_sim, 4),
            thymic_weighted_similarity=round(thymic_sim, 4),
            scrna_p99_critical=eff_scrna,
            critical_lineage=eff_lineage,
            ms_confirmed=best_entry.ms_confirmed_hla_ligand_atlas,
            janus_human_degeneracy=human_deg,
            janus_microbiome_degeneracy=micro_deg,
            safety_hit_peptide=safe_entry.peptide if safe_entry else None,
            safety_hit_gene=safe_entry.gene_symbol if safe_entry else None,
            safety_hit_similarity=round(safe_sim, 4),
            safety_hit_scrna_p99=safe_entry.scrna_p99_critical if safe_entry else 0.0,
            safety_hit_lineage=safe_entry.critical_lineage if safe_entry else "none",
        )

    def _query_single_cd4_core(
        self,
        core_9mer: str,
        canonical_allele: str,
        include_microbiome: bool,
        degeneracy_threshold: float,
        orientation: int = 1,
    ) -> tuple[float, SelfPeptideEntry | None, int, int, float, SelfPeptideEntry | None]:
        c_al = core_9mer[::-1] if orientation == -1 else core_9mer
        q_tcr5, _, _ = extract_cd4_tcr_face(c_al)

        bucket = self._vec_cd4.get(canonical_allele)
        allele_restricted = bucket is not None and len(bucket.entries) >= 30
        if allele_restricted and bucket is not None:
            return self._scan_buckets(
                {5: bucket}, q_tcr5, None, 1.0, include_microbiome, degeneracy_threshold
            )

        # Scan allele-specific bucket (if any entries exist) at scale=1.0 AND pan-CD4 at scale=0.92
        # (v4 FIX: 0.92 > 0.78 so cold alleles never have JanusMatrix silently disabled!)
        res_pan = (
            self._scan_buckets({5: self._pan_cd4}, q_tcr5, None, 0.92, include_microbiome, degeneracy_threshold)
            if (self._pan_cd4 is not None and len(self._pan_cd4.entries) > 0)
            else (0.0, None, 0, 0, 0.0, None)
        )
        if bucket is not None and len(bucket.entries) > 0:
            res_al = self._scan_buckets({5: bucket}, q_tcr5, None, 1.0, include_microbiome, degeneracy_threshold)
            best_sim, best_entry = (res_al[0], res_al[1]) if res_al[0] >= res_pan[0] else (res_pan[0], res_pan[1])
            safe_sim, safe_entry = (res_al[4], res_al[5]) if res_al[4] >= res_pan[4] else (res_pan[4], res_pan[5])
            return best_sim, best_entry, max(res_al[2], res_pan[2]), max(res_al[3], res_pan[3]), safe_sim, safe_entry
        return res_pan

    def query_cd4(
        self,
        core_9mer: str,
        canonical_allele: str,
        competing_cores: list[CompetingCore] | None = None,
        include_microbiome: bool = True,
        degeneracy_threshold: float = 0.78,
        secondary_score_margin: float = 0.15,
        orientation: int = 1,
    ) -> SelfToleranceMatch:
        """Scan primary 9-mer core AND competing secondary registers (insulin B:9-23 guardrail)."""
        best_sim, best_entry, human_deg, micro_deg, safe_sim, safe_entry = self._query_single_cd4_core(
            core_9mer, canonical_allele, include_microbiome, degeneracy_threshold, orientation=orientation
        )

        # Audit competing registers within score margin so hidden Treg/self mimics are caught!
        secondary_max = 0.0
        if competing_cores:
            top_score = max(c.score for c in competing_cores)
            for cc in competing_cores:
                if cc.core_9mer == core_9mer:
                    continue
                if (top_score - cc.score) <= secondary_score_margin and len(cc.core_9mer) == 9:
                    s_sim, s_entry, s_hdeg, s_mdeg, s_safe_sim, s_safe_entry = self._query_single_cd4_core(
                        cc.core_9mer,
                        canonical_allele,
                        include_microbiome,
                        degeneracy_threshold,
                        orientation=cc.orientation,
                    )
                    if s_sim > secondary_max:
                        secondary_max = s_sim
                    if s_safe_sim > safe_sim:
                        safe_sim, safe_entry = s_safe_sim, s_safe_entry
                    if s_sim >= degeneracy_threshold:
                        human_deg = max(human_deg, s_hdeg)
                        micro_deg = max(micro_deg, s_mdeg)
                        if s_entry and s_sim > best_sim:
                            best_entry = s_entry

        if best_entry is None:
            return SelfToleranceMatch(None, None, 0.0, 0.0, 0.0, "none", False, 0, 0, secondary_max)

        eff_sim = max(best_sim, 0.85 * secondary_max)
        thymic_sim = eff_sim * (0.5 + 0.5 * best_entry.thymic_mtec_weight)
        return SelfToleranceMatch(
            nearest_peptide=best_entry.peptide,
            nearest_gene=best_entry.gene_symbol,
            tcr_similarity=round(best_sim, 4),
            thymic_weighted_similarity=round(thymic_sim, 4),
            scrna_p99_critical=best_entry.scrna_p99_critical,
            critical_lineage=best_entry.critical_lineage,
            ms_confirmed=best_entry.ms_confirmed_hla_ligand_atlas,
            janus_human_degeneracy=human_deg,
            janus_microbiome_degeneracy=micro_deg,
            secondary_register_max_sim=round(secondary_max, 4),
            safety_hit_peptide=safe_entry.peptide if safe_entry else None,
            safety_hit_gene=safe_entry.gene_symbol if safe_entry else None,
            safety_hit_similarity=round(safe_sim, 4),
            safety_hit_scrna_p99=safe_entry.scrna_p99_critical if safe_entry else 0.0,
            safety_hit_lineage=safe_entry.critical_lineage if safe_entry else "none",
        )


class ZCAWhitener:
    """Mandatory ZCA whitening filter to cure pLM embedding anisotropy & hubness (Bouras & Edwards 2026).

    Must be fitted on a fixed reference database before any cosine/k-NN retrieval on optional pLM embeddings.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.whitening_matrix_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> ZCAWhitener:
        arr = np.asarray(X, dtype=np.float64)
        self.mean_ = arr.mean(axis=0, keepdims=True)
        centered = arr - self.mean_
        cov = (centered.T @ centered) / max(1, arr.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + self.eps)
        self.whitening_matrix_ = (eigvecs * inv_sqrt) @ eigvecs.T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.whitening_matrix_ is None:
            raise RuntimeError("ZCAWhitener must be fitted before calling transform().")
        arr = np.asarray(X, dtype=np.float64)
        whitened = (arr - self.mean_) @ self.whitening_matrix_
        norms = np.linalg.norm(whitened, axis=1, keepdims=True) + 1e-12
        return whitened / norms
