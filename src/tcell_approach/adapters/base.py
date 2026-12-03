"""Base adapter interface, Linux/WSL2/Docker subprocess bridge, and multi-backbone consensus."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path

import numpy as np

from tcell_approach.preprocessing import detect_unsupported_ptm
from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import HLAPrediction, PeptideCandidate, TrackType


class SubprocessRunner:
    """Executes local Linux academic binaries natively, via WSL2 on Windows, or via Docker."""

    _wsl_home_cache: dict[str, str] = {}

    def __init__(
        self,
        mode: str = "auto",
        wsl_distro: str = "Ubuntu-24.04",
        docker_image: str | None = None,
        nice_level: int = 10,
        max_workers: int = 4,
    ) -> None:
        self.mode = mode
        self.wsl_distro = os.environ.get("TCELL_WSL_DISTRO", wsl_distro)
        self.docker_image = docker_image
        self.nice_level = nice_level
        self.max_workers = max(1, min(8, int(max_workers)))  # Thermal cap for hybrid Intel P/E CPUs

    def resolve_mode(self) -> str:
        if self.mode != "auto":
            return self.mode
        if platform.system().lower() == "windows":
            if shutil.which("wsl"):
                return "wsl2"
            if self.docker_image and shutil.which("docker"):
                return "docker"
            return "external_only"
        return "native"

    def _get_wsl_home(self) -> str:
        if self.wsl_distro not in self._wsl_home_cache:
            try:
                cp = subprocess.run(
                    ["wsl", "-d", self.wsl_distro, "--", "sh", "-c", 'printf %s "$HOME"'],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=True,
                )
                self._wsl_home_cache[self.wsl_distro] = cp.stdout.strip() or "/root"
            except Exception:
                self._wsl_home_cache[self.wsl_distro] = ""
        return self._wsl_home_cache[self.wsl_distro]

    def resolve_path(self, path_str: str) -> str:
        """Expand portable `$HOME` / `~` placeholders for native POSIX or WSL2 execution."""
        s = str(path_str or "").strip()
        if not s:
            return s
        effective = self.resolve_mode()
        if effective == "wsl2":
            if "$HOME" in s or "${HOME}" in s or s.startswith("~/"):
                home = self._get_wsl_home()
                if home:
                    s = s.replace("${HOME}", home).replace("$HOME", home)
                    if s.startswith("~/"):
                        s = home.rstrip("/") + s[1:]
            return s
        return os.path.expanduser(os.path.expandvars(s))

    @staticmethod
    def to_wsl_path(win_path: str | Path) -> str:
        p = Path(win_path).resolve()
        if not p.drive:
            return p.as_posix()
        drive = p.drive.rstrip(":").lower()
        rest = p.as_posix().split(":", 1)[-1]
        return f"/mnt/{drive}{rest}"

    def run(self, argv: list[str], timeout_s: int = 600) -> subprocess.CompletedProcess[str]:
        effective = self.resolve_mode()
        resolved_argv = [
            self.resolve_path(a) if ("$HOME" in str(a) or "${HOME}" in str(a) or str(a).startswith("~/")) else str(a)
            for a in argv
        ]
        env_prefix = [
            "env",
            "OMP_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            "nice",
            "-n",
            str(self.nice_level),
        ]
        if effective == "native":
            cmd = [*env_prefix, *resolved_argv] if platform.system().lower() != "windows" else resolved_argv
        elif effective == "wsl2":
            cmd = ["wsl", "-d", self.wsl_distro, "--", *env_prefix, *resolved_argv]
        elif effective == "docker":
            if not self.docker_image:
                raise RuntimeError("Docker mode requested but docker_image is not configured.")
            cmd = ["docker", "run", "--rm", self.docker_image, *env_prefix, *resolved_argv]
        else:
            raise RuntimeError(
                "No native Linux/WSL2/Docker runtime available for academic binaries; "
                "use ExternalTSVAdapter or open-source CPU adapters."
            )
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=True)


class HLABackboneAdapter(ABC):
    """Abstract interface implemented by every academic, open-source, or external HLA adapter."""

    name: str = "abstract"
    version: str = "0.0"
    supported_track: TrackType = TrackType.CD8

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the underlying binary/library/file is ready to run."""

    @abstractmethod
    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        """Run HLA presentation prediction and return normalized HLAPrediction objects."""

    def guard_candidate(
        self,
        cand: PeptideCandidate,
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> tuple[str, str | None]:
        """Validate PTM policy and HLA canonicalization with zero silent drops."""
        if detect_unsupported_ptm(cand.peptide):
            return cand.allele, "UNSUPPORTED_MODIFICATION"
        mapping = canonicalize_allele(
            cand.allele,
            allow_2digit_expansion=allow_2digit_expansion,
            exclude_dq_trans_only=exclude_dq_trans_only,
        )
        if mapping.status != "OK":
            return mapping.canonical_allele, mapping.status
        return mapping.canonical_allele, None


class ConsensusAggregator:
    """Combines normalized predictions from multiple HLA backbones into a robust consensus."""

    @staticmethod
    def aggregate(predictions: list[HLAPrediction]) -> list[HLAPrediction]:
        grouped: dict[tuple[str, str, TrackType], list[HLAPrediction]] = defaultdict(list)
        for pred in predictions:
            grouped[(pred.peptide, pred.canonical_allele, pred.track)].append(pred)

        merged: list[HLAPrediction] = []
        for (peptide, allele, track), items in grouped.items():
            ok_items = [x for x in items if x.status == "OK"]
            if not ok_items:
                # Zero silent drops: preserve explicit failure/exclusion status
                merged.append(items[0])
                continue

            ranks_el = [x.rank_el for x in ok_items if x.rank_el is not None]
            ranks_ba = [x.rank_ba for x in ok_items if x.rank_ba is not None]
            scores_el = [x.score_el for x in ok_items if x.score_el is not None]
            scores_ba = [x.score_ba for x in ok_items if x.score_ba is not None]
            ic50s = [x.ic50_nm for x in ok_items if x.ic50_nm is not None and x.ic50_nm > 0]
            stabs = [x.stability_t_half_h for x in ok_items if x.stability_t_half_h is not None]
            rank_stabs = [x.rank_stab for x in ok_items if x.rank_stab is not None]
            dists = [x.distance_to_train for x in ok_items if x.distance_to_train is not None]
            stab_dists = [x.stab_distance_to_train for x in ok_items if x.stab_distance_to_train is not None]
            procs = [x.processing_score for x in ok_items if x.processing_score is not None]
            wt_ranks = [x.wt_rank_el for x in ok_items if x.wt_rank_el is not None]
            wt_ranks_ba = [x.wt_rank_ba for x in ok_items if x.wt_rank_ba is not None]
            wt_ic50s = [x.wt_ic50_nm for x in ok_items if x.wt_ic50_nm is not None and x.wt_ic50_nm > 0]
            wt_stabs = [x.wt_stability_t_half_h for x in ok_items if x.wt_stability_t_half_h is not None]

            # Geometric mean of percentile ranks prevents one extreme outlier from dominating
            cons_rank_el = float(np.exp(np.mean(np.log(np.clip(ranks_el, 1e-4, 100.0))))) if ranks_el else None
            cons_rank_ba = float(np.exp(np.mean(np.log(np.clip(ranks_ba, 1e-4, 100.0))))) if ranks_ba else None
            cons_score_el = float(np.mean(scores_el)) if scores_el else None
            cons_score_ba = float(np.mean(scores_ba)) if scores_ba else None
            cons_ic50 = float(np.exp(np.mean(np.log(ic50s)))) if ic50s else None
            cons_stab = float(np.mean(stabs)) if stabs else None
            cons_rank_stab = float(np.exp(np.mean(np.log(np.clip(rank_stabs, 1e-4, 100.0))))) if rank_stabs else None
            cons_dist = float(np.mean(dists)) if dists else None
            cons_stab_dist = float(np.mean(stab_dists)) if stab_dists else None
            cons_proc = float(np.mean(procs)) if procs else None
            cons_wt_rank = float(np.exp(np.mean(np.log(np.clip(wt_ranks, 1e-4, 100.0))))) if wt_ranks else None
            cons_wt_rank_ba = float(np.exp(np.mean(np.log(np.clip(wt_ranks_ba, 1e-4, 100.0))))) if wt_ranks_ba else None
            cons_wt_ic50 = float(np.exp(np.mean(np.log(wt_ic50s)))) if wt_ic50s else None
            cons_wt_stab = float(np.mean(wt_stabs)) if wt_stabs else None
            agreement_std = float(np.std(ranks_el)) if len(ranks_el) > 1 else 0.0
            dual_core_agree: float | None = None
            if track == TrackType.CD4 and len(ok_items) >= 2:
                cores_present = [x.binding_core_9mer for x in ok_items if x.binding_core_9mer]
                if len(cores_present) >= 2:
                    dual_core_agree = 1.0 if len(set(cores_present)) == 1 else 0.0

            # Pick primary core / orientation from highest-priority backbone with a binding core
            primary = next((x for x in ok_items if x.binding_core_9mer), ok_items[0])
            all_competing = []
            seen_cores = set()
            for x in ok_items:
                for cc in x.competing_cores:
                    key = (cc.core_9mer, cc.start_idx, cc.orientation)
                    if key not in seen_cores:
                        seen_cores.add(key)
                        all_competing.append(cc)

            names = "+".join(sorted({x.backbone_name for x in ok_items}))
            versions = "+".join(sorted({f"{x.backbone_name}:{x.backbone_version}" for x in ok_items}))

            merged.append(
                HLAPrediction(
                    peptide=peptide,
                    canonical_allele=allele,
                    raw_allele=primary.raw_allele,
                    track=track,
                    backbone_name=names,
                    backbone_version=versions,
                    status="OK",
                    rank_el=cons_rank_el,
                    rank_ba=cons_rank_ba,
                    score_el=cons_score_el,
                    score_ba=cons_score_ba,
                    ic50_nm=cons_ic50,
                    binding_core_9mer=primary.binding_core_9mer,
                    core_start_idx=primary.core_start_idx,
                    core_rel=primary.core_rel,
                    orientation=primary.orientation,
                    pfr_n=primary.pfr_n,
                    pfr_c=primary.pfr_c,
                    competing_cores=all_competing,
                    bulge_ip=primary.bulge_ip,
                    bulge_il=primary.bulge_il,
                    gap_gp=primary.gap_gp,
                    gap_gl=primary.gap_gl,
                    stability_t_half_h=cons_stab,
                    rank_stab=cons_rank_stab,
                    distance_to_train=cons_dist,
                    stab_distance_to_train=cons_stab_dist,
                    processing_score=cons_proc,
                    wt_rank_el=cons_wt_rank,
                    wt_rank_ba=cons_wt_rank_ba,
                    wt_ic50_nm=cons_wt_ic50,
                    wt_stability_t_half_h=cons_wt_stab,
                    backbone_agreement_std=agreement_std,
                    dual_backbone_core_agree=dual_core_agree,
                )
            )
        return merged
