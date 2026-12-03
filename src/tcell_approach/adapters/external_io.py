"""External precomputed TSV/CSV/Parquet ingestion adapter (DTU, IEDB offline, nf-core)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tcell_approach.schemas import CompetingCore, HLAPrediction, PeptideCandidate, TrackType

from .base import HLABackboneAdapter

# Flexible column aliases for seamless ingestion from NetMHCpan, MixMHCpred, MHCflurry, IEDB, nf-core
_COL_ALIASES = {
    "peptide": ["peptide", "Peptide", "sequence", "epitope"],
    "allele": ["allele", "MHC", "HLA", "canonical_allele", "BestAllele"],
    "rank_el": ["rank_el", "%Rank_EL", "EL_Rank", "presentation_percentile", "%Rank_best", "percentile_rank"],
    "rank_ba": ["rank_ba", "%Rank_BA", "BA_Rank", "affinity_percentile"],
    "score_el": ["score_el", "Score_EL", "presentation_score", "Score_best"],
    "score_ba": ["score_ba", "Score_BA", "affinity_score"],
    "ic50_nm": ["ic50_nm", "Aff(nM)", "IC50", "affinity", "ic50"],
    "binding_core_9mer": ["binding_core_9mer", "Core", "core", "Icore", "Core_best"],
    "core_rel": ["core_rel", "Core_Rel", "core_reliability"],
    "core_start_idx": ["core_start_idx", "Of", "core_offset"],
    "orientation": ["orientation", "Orientation", "Inverted"],
    "stability_t_half_h": ["stability_t_half_h", "Thalf(h)", "t_half_h", "stability_h"],
    "processing_score": ["processing_score", "AP_score", "cleavage_score"],
    "wt_rank_el": ["wt_rank_el", "WT_%Rank_EL"],
    "wt_ic50_nm": ["wt_ic50_nm", "WT_IC50", "wt_ic50"],
    "wt_stability_t_half_h": ["wt_stability_t_half_h", "WT_Thalf(h)"],
    "backbone_name": ["backbone_name", "method", "predictor"],
    "backbone_version": ["backbone_version", "version"],
}


def _find_col(df: pd.DataFrame, canonical_field: str) -> str | None:
    for alias in _COL_ALIASES.get(canonical_field, [canonical_field]):
        if alias in df.columns:
            return alias
    return None


class ExternalTSVAdapter(HLABackboneAdapter):
    """Ingests precomputed HLA prediction files offline (forbids live HTTP URLs for reproducibility)."""

    name = "external_precomputed"
    version = "1.0"

    def __init__(self, table_path: str | Path, track: TrackType, allow_live_apis: bool = False) -> None:
        raw_str = str(table_path)
        if (raw_str.startswith("http://") or raw_str.startswith("https://")) and not allow_live_apis:
            raise ValueError(
                "Live external API/URL ingestion is prohibited in reproducible runs. "
                "Download the file locally and record its SHA-256 in run_manifest.json."
            )
        self.table_path = Path(table_path)
        self.supported_track = track

    def is_available(self) -> bool:
        return self.table_path.exists() and self.table_path.is_file()

    def _load_df(self) -> pd.DataFrame:
        suffix = self.table_path.suffix.lower()
        if suffix == ".parquet":
            return pd.read_parquet(self.table_path)
        sep = "\t" if suffix in {".tsv", ".txt"} else ","
        return pd.read_csv(self.table_path, sep=sep)

    def predict(
        self,
        candidates: list[PeptideCandidate] | None = None,
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        df = self._load_df()
        c_pep = _find_col(df, "peptide")
        c_all = _find_col(df, "allele")
        if not c_pep or not c_all:
            raise ValueError(f"External table {self.table_path} must contain peptide and allele columns.")

        filter_keys = None
        if candidates is not None:
            filter_keys = {(c.peptide.strip().upper(), c.allele.strip()) for c in candidates}

        outputs: list[HLAPrediction] = []
        for _, row in df.iterrows():
            pep = str(row[c_pep]).strip()
            raw_all = str(row[c_all]).strip()
            if filter_keys is not None and (pep.upper(), raw_all) not in filter_keys:
                continue

            dummy = PeptideCandidate(
                peptide=pep,
                allele=raw_all,
                track=self.supported_track,
                regime="viral",  # type: ignore[arg-type]
            )
            canon, err = self.guard_candidate(dummy, allow_2digit_expansion, exclude_dq_trans_only)
            if err:
                outputs.append(
                    HLAPrediction(
                        peptide=pep,
                        canonical_allele=canon,
                        raw_allele=raw_all,
                        track=self.supported_track,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status=err,
                    )
                )
                continue

            def _opt_float(field: str) -> float | None:
                col = _find_col(df, field)
                if col is None or pd.isna(row[col]):
                    return None
                return float(row[col])

            c_core = _find_col(df, "binding_core_9mer")
            core = str(row[c_core]).strip() if c_core and not pd.isna(row[c_core]) else None
            c_of = _find_col(df, "core_start_idx")
            core_idx = int(row[c_of]) if c_of and not pd.isna(row[c_of]) else (pep.find(core) if core else 0)
            c_ori = _find_col(df, "orientation")
            orient = 1
            if c_ori and not pd.isna(row[c_ori]):
                val = str(row[c_ori]).strip()
                if val in {"-1", "inverted", "Inverted"} or (c_ori == "Inverted" and val == "1"):
                    orient = -1

            pfr_n = pep[: max(0, core_idx)] if core and core_idx >= 0 else ""
            pfr_c = pep[core_idx + len(core) :] if core and core_idx >= 0 else ""
            c_bn = _find_col(df, "backbone_name")
            c_bv = _find_col(df, "backbone_version")
            bname = str(row[c_bn]) if c_bn and not pd.isna(row[c_bn]) else self.name
            bver = str(row[c_bv]) if c_bv and not pd.isna(row[c_bv]) else self.version

            competing = []
            if core:
                sc = _opt_float("score_el") or max(0.01, 1.0 - (_opt_float("rank_el") or 50.0) / 100.0)
                competing.append(CompetingCore(core_9mer=core, start_idx=max(0, core_idx), orientation=orient, score=sc))

            outputs.append(
                HLAPrediction(
                    peptide=pep.upper(),
                    canonical_allele=canon,
                    raw_allele=raw_all,
                    track=self.supported_track,
                    backbone_name=bname,
                    backbone_version=bver,
                    status="OK",
                    rank_el=_opt_float("rank_el"),
                    rank_ba=_opt_float("rank_ba"),
                    score_el=_opt_float("score_el"),
                    score_ba=_opt_float("score_ba"),
                    ic50_nm=_opt_float("ic50_nm"),
                    binding_core_9mer=core,
                    core_rel=_opt_float("core_rel"),
                    core_start_idx=max(0, core_idx),
                    orientation=orient,
                    pfr_n=pfr_n,
                    pfr_c=pfr_c,
                    competing_cores=competing,
                    stability_t_half_h=_opt_float("stability_t_half_h"),
                    processing_score=_opt_float("processing_score"),
                    wt_rank_el=_opt_float("wt_rank_el"),
                    wt_ic50_nm=_opt_float("wt_ic50_nm"),
                    wt_stability_t_half_h=_opt_float("wt_stability_t_half_h"),
                )
            )
        return outputs
