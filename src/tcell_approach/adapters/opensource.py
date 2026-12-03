"""Open-source CPU adapters (MHCflurry 2.0, Pepsickle) + zero-dependency Tier 1 PWM fallback."""

from __future__ import annotations

import math

from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import CompetingCore, HLAPrediction, PeptideCandidate, TrackType

from .base import HLABackboneAdapter

try:
    from mhcflurry import Class1PresentationPredictor  # type: ignore[import-not-found]

    _HAS_MHCFLURRY = True
except ImportError:
    _HAS_MHCFLURRY = False

try:
    import pepsickle  # type: ignore[import-not-found]

    _HAS_PEPSICKLE = True
except ImportError:
    _HAS_PEPSICKLE = False


class MHCflurryAdapter(HLABackboneAdapter):
    """Open-source Apache-2.0 MHC-I adapter (BA + AP + Presentation) running on CPU."""

    name = "mhcflurry"
    version = "2.0"
    supported_track = TrackType.CD8

    def __init__(self) -> None:
        self._predictor = None

    def is_available(self) -> bool:
        return _HAS_MHCFLURRY

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        if not self.is_available():
            raise RuntimeError("mhcflurry is not installed in the current environment.")
        if self._predictor is None:
            self._predictor = Class1PresentationPredictor.load()

        outputs: list[HLAPrediction] = []
        valid_cands: list[tuple[PeptideCandidate, str]] = []
        for cand in candidates:
            canon, err = self.guard_candidate(cand, allow_2digit_expansion, exclude_dq_trans_only)
            if err:
                outputs.append(
                    HLAPrediction(
                        peptide=cand.peptide,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=TrackType.CD8,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status=err,
                    )
                )
            else:
                valid_cands.append((cand, canon))

        if not valid_cands:
            return outputs

        # Group by allele: Class1PresentationPredictor treats list `alleles` as a genotype set (max 6),
        # NOT pairwise (peptide_i, allele_i)! Grouping by allele guarantees exact pairwise scoring.
        by_allele: dict[str, list[PeptideCandidate]] = {}
        for cand, canon in valid_cands:
            by_allele.setdefault(canon, []).append(cand)
        for canon, grp in by_allele.items():
            df = self._predictor.predict(
                peptides=[c.peptide for c in grp],
                alleles=[canon],
                n_flanks=[c.flank_n for c in grp],
                c_flanks=[c.flank_c for c in grp],
                verbose=0,
            )
            for cand, row in zip(grp, df.itertuples(index=False)):
                outputs.append(
                    HLAPrediction(
                        peptide=cand.peptide,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=TrackType.CD8,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status="OK",
                        rank_el=float(getattr(row, "presentation_percentile", 50.0)),
                        rank_ba=float(getattr(row, "affinity_percentile", 50.0)),
                        score_el=float(getattr(row, "presentation_score", 0.0)),
                        ic50_nm=float(getattr(row, "affinity", 50000.0)),
                        processing_score=float(getattr(row, "processing_score", 0.5)),
                    )
                )
        return outputs


class PepsickleAdapter:
    """Optional wrapper for Pepsickle constitutive vs immunoproteasome cleavage prediction."""

    def is_available(self) -> bool:
        return _HAS_PEPSICKLE

    def score_cleavage(self, peptide: str, flank_c: str = "", immunoproteasome: bool = True) -> float:
        if _HAS_PEPSICKLE and hasattr(pepsickle, "predict"):
            try:
                res = pepsickle.predict(f"{peptide}{flank_c[:5]}", immuno=immunoproteasome)
                return float(res[len(peptide) - 1])
            except Exception:
                pass
        # Deterministic biophysical fallback (C-terminal proteasome / immunoproteasome cleavage motif)
        c_term = peptide[-1].upper() if peptide else "A"
        if immunoproteasome:
            # Immunoproteasome favors hydrophobic (L, F, Y, W, I, V, M) and basic (K, R) at P1
            favorable = {"L": 0.90, "F": 0.88, "Y": 0.88, "W": 0.85, "I": 0.82, "V": 0.80, "M": 0.82, "K": 0.84, "R": 0.84}
            penalized = {"D": 0.20, "E": 0.22, "P": 0.15, "G": 0.35}
        else:
            favorable = {"L": 0.85, "F": 0.82, "Y": 0.80, "V": 0.78, "K": 0.76, "R": 0.76, "E": 0.72, "D": 0.65}
            penalized = {"P": 0.15, "G": 0.35}
        base = favorable.get(c_term, penalized.get(c_term, 0.55))
        # P1' proline strongly suppresses proteasomal C-terminal cleavage
        if flank_c and flank_c[0].upper() == "P":
            base *= 0.45
        return round(min(1.0, max(0.0, base)), 4)


# Curated anchor preference tables for fast Tier-1 CPU pre-filtering & zero-dependency fallback
_CLASS1_MOTIFS: dict[str, dict[str, set[str]]] = {
    "HLA-A*02:01": {"p2": set("LMIVQT"), "po": set("VLIMA")},
    "HLA-A*01:01": {"p2": set("TSDE"), "po": set("YF")},
    "HLA-A*03:01": {"p2": set("LVMITA"), "po": set("KRY")},
    "HLA-A*11:01": {"p2": set("VTLMIS"), "po": set("KR")},
    "HLA-A*24:02": {"p2": set("YFW"), "po": set("FLIW")},
    "HLA-B*07:02": {"p2": set("P"), "po": set("LMVIF")},
    "HLA-B*08:01": {"p2": set("ALKV"), "p5": set("KR"), "po": set("LFMI")},
    "HLA-B*44:02": {"p2": set("E"), "po": set("FYWL")},
    "HLA-B*44:05": {"p2": set("E"), "po": set("FYWL")},
    "HLA-B*35:01": {"p2": set("P"), "po": set("YFML")},
    "HLA-C*07:02": {"p2": set("RYKF"), "po": set("YFLM")},
}

_CLASS2_MOTIFS: dict[str, dict[int, set[str]]] = {
    # 0-indexed positions in 9-mer core: P1=0, P4=3, P6=5, P9=8
    "HLA-DRB1*01:01": {0: set("YFWLVI"), 3: set("LMVAIQ"), 5: set("ASTG"), 8: set("LMVAIF")},
    "HLA-DRB1*04:01": {0: set("FWYILV"), 3: set("DEQST"), 5: set("STNV"), 8: set("ALVMIT")},
    "HLA-DRB1*15:01": {0: set("ILVMF"), 3: set("FYWIV"), 5: set("IVLA"), 8: set("ALVMI")},
    "HLA-DRB1*03:01": {0: set("ILVMF"), 3: set("D"), 5: set("KRQ"), 8: set("YFLIV")},
    "HLA-DRB1*07:01": {0: set("FWYIL"), 3: set("DEQNS"), 5: set("STNA"), 8: set("LMVIY")},
    "HLA-DQA1*05:01-DQB1*02:01": {0: set("FWYILV"), 3: set("DE"), 5: set("DE"), 8: set("DEYFL")},
    "HLA-DPA1*01:03-DPB1*04:01": {0: set("FLYWVI"), 3: set("FLVAI"), 5: set("ALVMI"), 8: set("FLVMI")},
    "HLA-DPA1*02:02-DPB1*02:02": {0: set("FLYWVI"), 3: set("DEQST"), 5: set("ALIV"), 8: set("FLYWVI")},
}


class BuiltInFastPWMAdapter(HLABackboneAdapter):
    """Zero-dependency CPU Tier-1 motif/PWM scorer for rapid prototyping and pre-filtering.

    Explicitly tagged as 'builtin_pwm_fallback' so users distinguish it from NetMHCpan/MixMHCpred.
    Supports CD8+ (8-14mers) and CD4+ (core scanning + C->N inverted binding in permissive HLA-DP).
    """

    name = "builtin_pwm_fallback"
    version = "0.2.0"

    def __init__(self, track: TrackType) -> None:
        self.supported_track = track

    def is_available(self) -> bool:
        return True

    def _score_cd8(self, peptide: str, canonical_allele: str) -> tuple[float, float, float, float]:
        pep = peptide.upper()
        motif = _CLASS1_MOTIFS.get(canonical_allele, {"p2": set("LMIVYFPAET"), "po": set("VLIMAFYKRW")})
        p2_hit = 1.0 if len(pep) >= 2 and pep[1] in motif["p2"] else 0.15
        po_hit = 1.0 if pep[-1] in motif["po"] else 0.15
        aux_hit = 1.0
        if "p5" in motif and len(pep) >= 5:
            aux_hit = 1.0 if pep[4] in motif["p5"] else 0.35
        # Mild length prior centered at 9-mer (without truncating!)
        len_pen = math.exp(-0.18 * abs(len(pep) - 9))
        score_el = min(0.99, max(0.01, (0.45 * p2_hit + 0.45 * po_hit + 0.10 * aux_hit) * (0.75 + 0.25 * len_pen)))
        rank_el = round(max(0.05, min(95.0, 25.0 * math.exp(-5.0 * score_el))), 3)
        ic50 = round(10.0 ** (4.7 - 3.6 * score_el), 2)
        t_half = round(max(0.2, 8.0 * (score_el ** 2.2)), 2)
        return score_el, rank_el, ic50, t_half

    def _score_cd4_core(self, core_9mer: str, canonical_allele: str) -> float:
        motif = _CLASS2_MOTIFS.get(
            canonical_allele,
            {0: set("FWYLVI"), 3: set("LMVADEQ"), 5: set("ASTNV"), 8: set("LMVAIFY")},
        )
        weights = {0: 0.38, 3: 0.24, 5: 0.18, 8: 0.20}
        total = 0.0
        for pos, w in weights.items():
            total += w * (1.0 if core_9mer[pos] in motif[pos] else 0.15)
        return total

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        outputs: list[HLAPrediction] = []
        for cand in candidates:
            canon, err = self.guard_candidate(cand, allow_2digit_expansion, exclude_dq_trans_only)
            if err:
                outputs.append(
                    HLAPrediction(
                        peptide=cand.peptide,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=self.supported_track,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status=err,
                    )
                )
                continue

            pep = cand.peptide.strip().upper()
            if self.supported_track == TrackType.CD8:
                score_el, rank_el, ic50, t_half = self._score_cd8(pep, canon)
                wt_rank_el = wt_ic50 = wt_t_half = None
                if cand.wt_peptide and not detect_unsupported_ptm(cand.wt_peptide):
                    _, wt_rank_el, wt_ic50, wt_t_half = self._score_cd8(cand.wt_peptide.strip().upper(), canon)
                outputs.append(
                    HLAPrediction(
                        peptide=pep,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=TrackType.CD8,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status="OK",
                        rank_el=rank_el,
                        rank_ba=round(min(99.0, rank_el * 1.15), 3),
                        score_el=round(score_el, 4),
                        ic50_nm=ic50,
                        binding_core_9mer=pep[:9] if len(pep) >= 9 else pep,
                        stability_t_half_h=t_half,
                        wt_rank_el=wt_rank_el,
                        wt_ic50_nm=wt_ic50,
                        wt_stability_t_half_h=wt_t_half,
                    )
                )
            else:
                # MHC-II: enumerate all 9-mer registers (+ C->N inverted registers for permissive HLA-DP!)
                mapping = canonicalize_allele(
                    cand.allele,
                    allow_2digit_expansion=allow_2digit_expansion,
                    exclude_dq_trans_only=exclude_dq_trans_only,
                )
                if len(pep) < 9:
                    outputs.append(
                        HLAPrediction(
                            peptide=pep,
                            canonical_allele=canon,
                            raw_allele=cand.allele,
                            track=TrackType.CD4,
                            backbone_name=self.name,
                            backbone_version=self.version,
                            status="UNSUPPORTED_BY_BACKEND",
                        )
                    )
                    continue
                competing: list[CompetingCore] = []
                for start in range(0, len(pep) - 9 + 1):
                    sub = pep[start : start + 9]
                    sc_fwd = self._score_cd4_core(sub, canon)
                    competing.append(CompetingCore(core_9mer=sub, start_idx=start, orientation=1, score=round(sc_fwd, 4)))
                    if mapping.is_dp_inverted_permissive:
                        inv_sub = sub[::-1]
                        # Slight prior penalty unless inverted anchor fit clearly exceeds forward fit
                        sc_inv = self._score_cd4_core(inv_sub, canon) * 0.98
                        competing.append(
                            CompetingCore(core_9mer=inv_sub, start_idx=start, orientation=-1, score=round(sc_inv, 4))
                        )
                competing.sort(key=lambda c: c.score, reverse=True)
                best = competing[0]
                score_el = best.score
                rank_el = round(max(0.1, min(95.0, 35.0 * math.exp(-4.2 * score_el))), 3)
                ic50 = round(10.0 ** (4.6 - 3.1 * score_el), 2)
                pfr_n = pep[: best.start_idx]
                pfr_c = pep[best.start_idx + 9 :]
                outputs.append(
                    HLAPrediction(
                        peptide=pep,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=TrackType.CD4,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status="OK",
                        rank_el=rank_el,
                        rank_ba=round(min(99.0, rank_el * 1.2), 3),
                        score_el=round(score_el, 4),
                        ic50_nm=ic50,
                        binding_core_9mer=best.core_9mer,
                        core_start_idx=best.start_idx,
                        orientation=best.orientation,
                        pfr_n=pfr_n,
                        pfr_c=pfr_c,
                        competing_cores=competing[:5],
                    )
                )
        return outputs


def detect_unsupported_ptm(seq: str) -> bool:
    from tcell_approach.preprocessing import detect_unsupported_ptm as _det

    return _det(seq)
