"""Academic local binary adapters for DTU (NetMHCpan/IIpan/stabpan) and Gfeller (MixMHCpred/2pred).

Verified live against:
- NetMHCpan 4.2f (EL + BA + WT pairing + distance-to-training-data)
- NetMHCIIpan 4.3k (EL + BA + Core_Rel + C->N Inverted flag)
- NetMHCstabpan 1.0c (kinetic stability Thalf(h) + WT pairing)
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tcell_approach.preprocessing import detect_unsupported_ptm
from tcell_approach.provenance import allele_to_backend_dialect, canonicalize_allele
from tcell_approach.schemas import CompetingCore, HLAPrediction, PeptideCandidate, TrackType

from .base import HLABackboneAdapter, SubprocessRunner

logger = logging.getLogger(__name__)
# Matches BOTH "training" and DTU's "traning" typo across NetMHCpan / NetMHCIIpan / NetMHCstabpan
_DIST_LINE_RE = re.compile(r"([A-Za-z0-9_:*\-]+)\s*:\s*Distance to trai?ning data\s+([0-9.]+)", re.IGNORECASE)


def _extract_distances(stdout: str, raw_allele_map: dict[str, str]) -> dict[str, float]:
    dists: dict[str, float] = {}
    for line in stdout.splitlines():
        m = _DIST_LINE_RE.search(line)
        if m:
            canon = _resolve_canonical_from_output(m.group(1), raw_allele_map)
            try:
                dists[canon] = float(m.group(2))
            except ValueError:
                pass
    return dists


def _resolve_canonical_from_output(mhc_raw: str, raw_allele_map: dict[str, str]) -> str:
    if mhc_raw in raw_allele_map:
        return raw_allele_map[mhc_raw]
    m = canonicalize_allele(mhc_raw, allow_2digit_expansion=False, exclude_dq_trans_only=False)
    return m.canonical_allele if m.status == "OK" else mhc_raw


def parse_netmhcpan_stdout(
    stdout: str,
    raw_allele_map: dict[str, str],
    version: str = "4.2f",
) -> list[HLAPrediction]:
    """Parse standard NetMHCpan 4.1/4.2 (-BA) tabular output including bulge/gap alignment & distance."""
    dists = _extract_distances(stdout, raw_allele_map)
    results: list[HLAPrediction] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-") or s.startswith("Pos "):
            continue
        parts = s.split()
        # Verified columns (NetMHCpan-4.2f -BA):
        # [0]=Pos [1]=MHC [2]=Peptide [3]=Core [4]=Of [5]=Gp [6]=Gl [7]=Ip [8]=Il [9]=Icore
        # [10]=Identity [11]=Score_EL [12]=%Rank_EL [13]=Score_BA [14]=%Rank_BA [15]=Aff(nM)
        if len(parts) < 13 or not parts[0].isdigit():
            continue
        mhc_raw = parts[1]
        peptide = parts[2].upper()
        core = parts[3].upper()
        try:
            of_idx = int(parts[4])
            gp = int(parts[5])
            gl = int(parts[6])
            ip = int(parts[7])
            il = int(parts[8])
            score_el = float(parts[11])
            rank_el = float(parts[12])
            score_ba = float(parts[13]) if len(parts) >= 14 else None
            rank_ba = float(parts[14]) if len(parts) >= 15 else None
            ic50 = float(parts[15]) if len(parts) >= 16 else None
        except ValueError:
            continue
        canon = _resolve_canonical_from_output(mhc_raw, raw_allele_map)
        results.append(
            HLAPrediction(
                peptide=peptide,
                canonical_allele=canon,
                raw_allele=mhc_raw,
                track=TrackType.CD8,
                backbone_name="netmhcpan",
                backbone_version=version,
                status="OK",
                rank_el=rank_el,
                rank_ba=rank_ba,
                score_el=score_el,
                score_ba=score_ba,
                ic50_nm=ic50,
                binding_core_9mer=core,
                core_start_idx=max(0, of_idx),
                bulge_ip=ip,
                bulge_il=il,
                gap_gp=gp,
                gap_gl=gl,
                distance_to_train=dists.get(canon),
            )
        )
    return results


def parse_netmhciipan_stdout(
    stdout: str,
    raw_allele_map: dict[str, str],
    version: str = "4.3k",
) -> list[HLAPrediction]:
    """Parse NetMHCIIpan 4.3k (both EL-only and -BA) including Core_Rel, Inverted flag, and distance."""
    dists = _extract_distances(stdout, raw_allele_map)
    results: list[HLAPrediction] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-") or s.startswith("Pos "):
            continue
        parts = s.split()
        # Verified columns (NetMHCIIpan-4.3k):
        # EL-only (11 cols): [0]=Pos [1]=MHC [2]=Peptide [3]=Of [4]=Core [5]=Core_Rel [6]=Inverted [7]=Identity [8]=Score_EL [9]=%Rank_EL [10]=Exp_Bind
        # -BA (14 cols): ... + [11]=Score_BA [12]=%Rank_BA [13]=Affinity(nM)
        if len(parts) < 10 or not parts[0].isdigit():
            continue
        mhc_raw = parts[1]
        peptide = parts[2].upper()
        try:
            of_idx = int(parts[3])
        except ValueError:
            continue
        core = parts[4].upper()
        try:
            core_rel = float(parts[5])
        except ValueError:
            core_rel = 0.85

        orientation = 1
        offset = 0
        # Fixed EL-only parser bug: NetMHCIIpan-4.3k EL-only has 11 tokens with Inverted at parts[6]!
        if len(parts) >= 10 and parts[6] in {"0", "1"}:
            orientation = -1 if parts[6] == "1" else 1
            offset = 1
        try:
            score_el = float(parts[7 + offset])
            rank_el = float(parts[8 + offset])
            score_ba = float(parts[10 + offset]) if len(parts) > 12 + offset else None
            rank_ba = float(parts[11 + offset]) if len(parts) > 11 + offset else None
            ic50 = float(parts[12 + offset]) if len(parts) > 12 + offset else None
        except (ValueError, IndexError):
            continue
        canon = _resolve_canonical_from_output(mhc_raw, raw_allele_map)
        pfr_n = peptide[: max(0, of_idx)]
        pfr_c = peptide[min(len(peptide), of_idx + len(core)) :]

        competing = [CompetingCore(core_9mer=core, start_idx=max(0, of_idx), orientation=orientation, score=core_rel)]
        if core_rel < 0.90 and len(peptide) > 9:
            rem_prob = max(0.05, 1.0 - core_rel)
            for alt_idx in (of_idx - 1, of_idx + 1):
                if 0 <= alt_idx <= len(peptide) - 9:
                    alt_sub = peptide[alt_idx : alt_idx + 9]
                    if alt_sub != core:
                        competing.append(
                            CompetingCore(
                                core_9mer=alt_sub,
                                start_idx=alt_idx,
                                orientation=orientation,
                                score=round(rem_prob * 0.5, 4),
                            )
                        )

        results.append(
            HLAPrediction(
                peptide=peptide,
                canonical_allele=canon,
                raw_allele=mhc_raw,
                track=TrackType.CD4,
                backbone_name="netmhciipan",
                backbone_version=version,
                status="OK",
                rank_el=rank_el,
                rank_ba=rank_ba,
                score_el=score_el,
                score_ba=score_ba,
                ic50_nm=ic50,
                binding_core_9mer=core,
                core_start_idx=max(0, of_idx),
                core_rel=core_rel,
                orientation=orientation,
                pfr_n=pfr_n,
                pfr_c=pfr_c,
                competing_cores=competing,
                distance_to_train=dists.get(canon),
            )
        )
    return results


def parse_netmhcstabpan_stdout(
    stdout: str,
    raw_allele_map: dict[str, str],
    version: str = "1.0c",
) -> list[HLAPrediction]:
    """Parse NetMHCstabpan-1.0c output for Thalf(h), %Rank_Stab, and distance-to-training."""
    dists = _extract_distances(stdout, raw_allele_map)
    results: list[HLAPrediction] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-") or s.startswith("pos "):
            continue
        parts = s.split()
        # Verified columns: [0]=pos [1]=HLA [2]=peptide [3]=Identity [4]=Pred [5]=Thalf(h) [6]=%Rank_Stab
        if len(parts) < 7 or not parts[0].isdigit():
            continue
        mhc_raw = parts[1]
        peptide = parts[2].upper()
        try:
            thalf = float(parts[5])
            rank_stab = float(parts[6])
        except ValueError:
            continue
        canon = _resolve_canonical_from_output(mhc_raw, raw_allele_map)
        results.append(
            HLAPrediction(
                peptide=peptide,
                canonical_allele=canon,
                raw_allele=mhc_raw,
                track=TrackType.CD8,
                backbone_name="netmhcstabpan",
                backbone_version=version,
                status="OK",
                stability_t_half_h=thalf,
                rank_stab=rank_stab,
                stab_distance_to_train=dists.get(canon),
            )
        )
    return results


class _BaseAcademicAdapter(HLABackboneAdapter):
    def __init__(
        self,
        binary_path: str,
        version: str,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self.binary_path = binary_path
        self.version = version
        self.runner = runner or SubprocessRunner()

    def is_available(self) -> bool:
        mode = self.runner.resolve_mode()
        resolved = self.runner.resolve_path(self.binary_path)
        if mode == "native":
            return Path(resolved).exists() or shutil.which(resolved) is not None
        if mode == "wsl2":
            try:
                res = self.runner.run(["test", "-x", resolved], timeout_s=10)
                return res.returncode == 0
            except Exception:
                return False
        return False


class NetMHCpanAdapter(_BaseAcademicAdapter):
    name = "netmhcpan"
    supported_track = TrackType.CD8

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        outputs: list[HLAPrediction] = []
        by_allele: dict[str, set[str]] = defaultdict(set)
        dialect_to_canon: dict[str, str] = {}
        wt_lookup: dict[tuple[str, str], str] = {}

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
                continue
            dialect = allele_to_backend_dialect(canon, self.name)
            dialect_to_canon[dialect] = canon
            dialect_to_canon[canon] = canon
            pep = cand.peptide.strip().upper()
            by_allele[dialect].add(pep)
            # Also batch-score WT peptide for real cancer DAI computation!
            if cand.wt_peptide and not detect_unsupported_ptm(cand.wt_peptide):
                wt = cand.wt_peptide.strip().upper()
                by_allele[dialect].add(wt)
                wt_lookup[(pep, canon)] = wt

        if not by_allele:
            return outputs

        parsed_all: list[HLAPrediction] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            def _run_allele(item: tuple[str, set[str]]) -> list[HLAPrediction]:
                dialect, peps = item
                pep_file = Path(tmpdir) / f"peps_{dialect.replace(':', '_')}.pep"
                pep_file.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
                cli_path = (
                    self.runner.to_wsl_path(pep_file)
                    if self.runner.resolve_mode() == "wsl2"
                    else str(pep_file)
                )
                proc = self.runner.run([self.binary_path, "-p", cli_path, "-a", dialect, "-BA"])
                return parse_netmhcpan_stdout(proc.stdout, dialect_to_canon, self.version)

            items = list(by_allele.items())
            workers = min(self.runner.max_workers, len(items))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for batch in ex.map(_run_allele, items):
                        parsed_all.extend(batch)
            else:
                for it in items:
                    parsed_all.extend(_run_allele(it))

        # Attach WT rank_el & IC50 onto mutant predictions when WT was scored in the same batch
        index = {(p.peptide, p.canonical_allele): p for p in parsed_all}
        requested = {(c.peptide.strip().upper(), canonicalize_allele(c.allele, allow_2digit_expansion, exclude_dq_trans_only).canonical_allele) for c in candidates if not detect_unsupported_ptm(c.peptide)}
        for pred in parsed_all:
            key = (pred.peptide, pred.canonical_allele)
            if key not in requested:
                continue
            wt_seq = wt_lookup.get(key)
            if wt_seq and (wt_seq, pred.canonical_allele) in index:
                wt_p = index[(wt_seq, pred.canonical_allele)]
                pred = pred.model_copy(
                    update={"wt_rank_el": wt_p.rank_el, "wt_rank_ba": wt_p.rank_ba, "wt_ic50_nm": wt_p.ic50_nm}
                )
            outputs.append(pred)
        return outputs


def _format_netmhciipan_context(peptide: str, flank_n: str, flank_c: str) -> str:
    """Build NetMHCIIpan-4.3k 12-aa context string: flank_n[-3:] + pep[:3] + pep[-3:] + flank_c[:3]."""
    fn = flank_n.strip().upper()[-3:].rjust(3, "X")
    fc = flank_c.strip().upper()[:3].ljust(3, "X")
    return f"{fn}{peptide[:3]}{peptide[-3:]}{fc}"


class NetMHCIIpanAdapter(_BaseAcademicAdapter):
    name = "netmhciipan"
    supported_track = TrackType.CD4

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
        score_competing_registers: bool = True,
    ) -> list[HLAPrediction]:
        outputs: list[HLAPrediction] = []
        by_allele_plain: dict[str, set[str]] = defaultdict(set)
        by_allele_ctx: dict[str, dict[str, str]] = defaultdict(dict)
        dialect_to_canon: dict[str, str] = {}
        wt_lookup: dict[tuple[str, str], str] = {}

        for cand in candidates:
            canon, err = self.guard_candidate(cand, allow_2digit_expansion, exclude_dq_trans_only)
            if err:
                outputs.append(
                    HLAPrediction(
                        peptide=cand.peptide,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=TrackType.CD4,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status=err,
                    )
                )
                continue
            pep = cand.peptide.strip().upper()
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
            dialect = allele_to_backend_dialect(canon, self.name)
            dialect_to_canon[dialect] = canon
            dialect_to_canon[canon] = canon
            from tcell_approach.tracks.cd8.processing import clean_flank_sequence

            fn_clean = clean_flank_sequence(cand.flank_n)
            fc_clean = clean_flank_sequence(cand.flank_c)
            if fn_clean or fc_clean:
                by_allele_ctx[dialect][pep] = _format_netmhciipan_context(pep, fn_clean, fc_clean)
            else:
                by_allele_plain[dialect].add(pep)
            # Also batch-score WT peptide for CD4+ cancer neoantigens!
            if cand.wt_peptide and not detect_unsupported_ptm(cand.wt_peptide) and len(cand.wt_peptide.strip()) >= 9:
                wt = cand.wt_peptide.strip().upper()
                by_allele_plain[dialect].add(wt)
                wt_lookup[(pep, canon)] = wt

        if not by_allele_plain and not by_allele_ctx:
            return outputs

        parsed_all: list[HLAPrediction] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            def _run_plain(item: tuple[str, set[str]]) -> list[HLAPrediction]:
                dialect, peps = item
                pep_file = Path(tmpdir) / f"peps_{dialect}.pep"
                pep_file.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
                cli_path = (
                    self.runner.to_wsl_path(pep_file)
                    if self.runner.resolve_mode() == "wsl2"
                    else str(pep_file)
                )
                proc = self.runner.run([self.binary_path, "-inptype", "1", "-f", cli_path, "-a", dialect, "-BA"])
                return parse_netmhciipan_stdout(proc.stdout, dialect_to_canon, self.version)

            def _run_ctx(item: tuple[str, dict[str, str]]) -> list[HLAPrediction]:
                dialect, pep_ctx = item
                pep_file = Path(tmpdir) / f"ctx_{dialect}.pep"
                lines = [f"{p} {ctx}" for p, ctx in sorted(pep_ctx.items())]
                pep_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                cli_path = (
                    self.runner.to_wsl_path(pep_file)
                    if self.runner.resolve_mode() == "wsl2"
                    else str(pep_file)
                )
                proc = self.runner.run(
                    [self.binary_path, "-inptype", "2", "-context", "-f", cli_path, "-a", dialect, "-BA"]
                )
                return parse_netmhciipan_stdout(proc.stdout, dialect_to_canon, self.version)

            plain_items = list(by_allele_plain.items())
            ctx_items = list(by_allele_ctx.items())
            workers = min(self.runner.max_workers, max(1, len(plain_items) + len(ctx_items)))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for batch in ex.map(_run_plain, plain_items):
                        parsed_all.extend(batch)
                    for batch in ex.map(_run_ctx, ctx_items):
                        parsed_all.extend(batch)
            else:
                for it in plain_items:
                    parsed_all.extend(_run_plain(it))
                for it in ctx_items:
                    parsed_all.extend(_run_ctx(it))

            # Optional real multi-register scan for ambiguous binders (rank_el <= 10% and core_rel < 0.90)
            if score_competing_registers:
                ambig_9mers: dict[str, set[str]] = defaultdict(set)
                ambig_preds: list[int] = []
                for idx_p, pr in enumerate(parsed_all):
                    if (
                        len(pr.peptide) > 9
                        and (pr.rank_el is not None and pr.rank_el <= 10.0)
                        and (pr.core_rel is not None and pr.core_rel < 0.90)
                    ):
                        dialect = allele_to_backend_dialect(pr.canonical_allele, self.name)
                        for s_i in range(len(pr.peptide) - 8):
                            ambig_9mers[dialect].add(pr.peptide[s_i : s_i + 9])
                        ambig_preds.append(idx_p)
                if ambig_9mers:
                    sub_scores: dict[tuple[str, str], tuple[float, int]] = {}
                    sub_items = list(ambig_9mers.items())
                    def _run_9mers(item: tuple[str, set[str]]) -> list[HLAPrediction]:
                        dialect, peps = item
                        pf = Path(tmpdir) / f"reg9_{dialect}.pep"
                        pf.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
                        cp = self.runner.to_wsl_path(pf) if self.runner.resolve_mode() == "wsl2" else str(pf)
                        proc = self.runner.run([self.binary_path, "-inptype", "1", "-f", cp, "-a", dialect])
                        return parse_netmhciipan_stdout(proc.stdout, dialect_to_canon, self.version)

                    w_sub = min(self.runner.max_workers, len(sub_items))
                    sub_batches = []
                    if w_sub > 1:
                        with ThreadPoolExecutor(max_workers=w_sub) as ex:
                            sub_batches = list(ex.map(_run_9mers, sub_items))
                    else:
                        sub_batches = [_run_9mers(it) for it in sub_items]
                    for batch in sub_batches:
                        for sp in batch:
                            if sp.score_el is not None:
                                sub_scores[(sp.peptide, sp.canonical_allele)] = (sp.score_el, sp.orientation)
                    for idx_p in ambig_preds:
                        pr = parsed_all[idx_p]
                        real_cores: list[CompetingCore] = []
                        for s_i in range(len(pr.peptide) - 8):
                            w9 = pr.peptide[s_i : s_i + 9]
                            if (w9, pr.canonical_allele) in sub_scores:
                                sc_el, ori = sub_scores[(w9, pr.canonical_allele)]
                                real_cores.append(CompetingCore(core_9mer=w9, start_idx=s_i, orientation=ori, score=round(sc_el, 5)))
                        if len(real_cores) >= 2:
                            real_cores.sort(key=lambda c: c.score, reverse=True)
                            parsed_all[idx_p] = pr.model_copy(update={"competing_cores": real_cores[:4]})

        index = {(p.peptide, p.canonical_allele): p for p in parsed_all}
        requested = {
            (
                c.peptide.strip().upper(),
                canonicalize_allele(c.allele, allow_2digit_expansion, exclude_dq_trans_only).canonical_allele,
            )
            for c in candidates
            if not detect_unsupported_ptm(c.peptide) and len(c.peptide.strip()) >= 9
        }
        seen_out: set[tuple[str, str]] = set()
        for pred in parsed_all:
            key = (pred.peptide, pred.canonical_allele)
            if key not in requested or key in seen_out:
                continue
            seen_out.add(key)
            wt_seq = wt_lookup.get(key)
            if wt_seq and (wt_seq, pred.canonical_allele) in index:
                wt_p = index[(wt_seq, pred.canonical_allele)]
                pred = pred.model_copy(
                    update={"wt_rank_el": wt_p.rank_el, "wt_rank_ba": wt_p.rank_ba, "wt_ic50_nm": wt_p.ic50_nm}
                )
            outputs.append(pred)
        return outputs


class NetMHCstabpanAdapter(_BaseAcademicAdapter):
    name = "netmhcstabpan"
    supported_track = TrackType.CD8

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        outputs: list[HLAPrediction] = []
        # CRITICAL FIX: NetMHCstabpan-1.0c aborts on mixed-length .pep files!
        # Group strictly by (dialect, peptide_length) for native supported lengths 8..12.
        by_allele_len: dict[tuple[str, int], set[str]] = defaultdict(set)
        dialect_to_canon: dict[str, str] = {}
        wt_lookup: dict[tuple[str, str], str] = {}

        for cand in candidates:
            canon, err = self.guard_candidate(cand, allow_2digit_expansion, exclude_dq_trans_only)
            if err:
                continue
            pep = cand.peptide.strip().upper()
            if not (8 <= len(pep) <= 12):
                continue
            dialect = allele_to_backend_dialect(canon, self.name)
            dialect_to_canon[dialect] = canon
            dialect_to_canon[canon] = canon
            by_allele_len[(dialect, len(pep))].add(pep)
            if cand.wt_peptide and not detect_unsupported_ptm(cand.wt_peptide):
                wt = cand.wt_peptide.strip().upper()
                if 8 <= len(wt) <= 12:
                    by_allele_len[(dialect, len(wt))].add(wt)
                    wt_lookup[(pep, canon)] = wt

        if not by_allele_len:
            return outputs

        parsed_all: list[HLAPrediction] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            def _run_allele_len_stab(item: tuple[tuple[str, int], set[str]]) -> list[HLAPrediction]:
                (dialect, pep_len), peps = item
                pep_file = Path(tmpdir) / f"stab_{dialect.replace(':', '_')}_L{pep_len}.pep"
                pep_file.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
                cli_path = (
                    self.runner.to_wsl_path(pep_file)
                    if self.runner.resolve_mode() == "wsl2"
                    else str(pep_file)
                )
                try:
                    proc = self.runner.run([self.binary_path, "-p", cli_path, "-a", dialect, "-l", str(pep_len)])
                except Exception as exc:
                    logger.warning("NetMHCstabpan failed for (%s, L=%d): %s", dialect, pep_len, exc)
                    return []
                return parse_netmhcstabpan_stdout(proc.stdout, dialect_to_canon, self.version)

            items = list(by_allele_len.items())
            workers = min(self.runner.max_workers, len(items))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for batch in ex.map(_run_allele_len_stab, items):
                        parsed_all.extend(batch)
            else:
                for it in items:
                    parsed_all.extend(_run_allele_len_stab(it))

        index = {(p.peptide, p.canonical_allele): p for p in parsed_all}
        requested = {
            (
                c.peptide.strip().upper(),
                canonicalize_allele(c.allele, allow_2digit_expansion, exclude_dq_trans_only).canonical_allele,
            )
            for c in candidates
            if not detect_unsupported_ptm(c.peptide)
        }
        for pred in parsed_all:
            key = (pred.peptide, pred.canonical_allele)
            if key not in requested:
                continue
            wt_seq = wt_lookup.get(key)
            if wt_seq and (wt_seq, pred.canonical_allele) in index:
                pred = pred.model_copy(
                    update={"wt_stability_t_half_h": index[(wt_seq, pred.canonical_allele)].stability_t_half_h}
                )
            outputs.append(pred)
        return outputs


class MixMHCpredAdapter(_BaseAcademicAdapter):
    """MixMHCpred 3.0 pan-allele MHC-I adapter (Tadros et al., Genome Medicine 2025)."""

    name = "mixmhcpred"
    supported_track = TrackType.CD8

    def __init__(
        self,
        binary_path: str,
        version: str = "3.0",
        runner: SubprocessRunner | None = None,
        extra_path_prefix: str = "$HOME/miniconda3/envs/tcell_bench/bin",
    ) -> None:
        super().__init__(binary_path=binary_path, version=version, runner=runner)
        self.extra_path_prefix = extra_path_prefix

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        outputs: list[HLAPrediction] = []
        by_allele: dict[str, set[str]] = defaultdict(set)
        dialect_to_canon: dict[str, str] = {}
        wt_lookup: dict[tuple[str, str], str] = {}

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
                continue
            pep = cand.peptide.strip().upper()
            if not (8 <= len(pep) <= 14):
                continue
            dialect = allele_to_backend_dialect(canon, self.name)
            dialect_to_canon[dialect] = canon
            by_allele[dialect].add(pep)
            if cand.wt_peptide and not detect_unsupported_ptm(cand.wt_peptide):
                wt = cand.wt_peptide.strip().upper()
                if 8 <= len(wt) <= 14:
                    by_allele[dialect].add(wt)
                    wt_lookup[(pep, canon)] = wt

        if not by_allele:
            return outputs

        parsed_all: list[HLAPrediction] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            def _run_allele(item: tuple[str, set[str]]) -> list[HLAPrediction]:
                dialect, peps = item
                safe_d = re.sub(r"[^A-Za-z0-9_]", "_", dialect)
                in_file = Path(tmpdir) / f"mix_{safe_d}.txt"
                out_file = Path(tmpdir) / f"mix_{safe_d}_out.txt"
                in_file.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
                in_arg = self.runner.to_wsl_path(in_file) if self.runner.resolve_mode() == "wsl2" else str(in_file)
                out_arg = self.runner.to_wsl_path(out_file) if self.runner.resolve_mode() == "wsl2" else str(out_file)
                env_cmd = (
                    ["env", f"PATH={self.extra_path_prefix}:/usr/local/bin:/usr/bin:/bin", self.binary_path]
                    if self.extra_path_prefix
                    else [self.binary_path]
                )
                try:
                    self.runner.run([*env_cmd, "-i", in_arg, "-o", out_arg, "-a", dialect])
                except Exception as exc:
                    logger.warning("MixMHCpred failed for %s: %s", dialect, exc)
                    return []
                if not out_file.exists():
                    return []
                res_list: list[HLAPrediction] = []
                header_idx: dict[str, int] | None = None
                for line in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t")
                    if header_idx is None and cols[0] == "Peptide":
                        header_idx = {h.strip(): i for i, h in enumerate(cols)}
                        continue
                    if header_idx is None or len(cols) < 4:
                        continue
                    pep = cols[header_idx.get("Peptide", 0)].strip().upper()
                    sc_idx = header_idx.get(f"Score_{dialect}", header_idx.get("Score_bestAllele", 1))
                    rk_idx = header_idx.get(f"%Rank_{dialect}", header_idx.get("%Rank_bestAllele", 3))
                    try:
                        score = float(cols[sc_idx])
                        rank = float(cols[rk_idx])
                    except (ValueError, IndexError):
                        continue
                    res_list.append(
                        HLAPrediction(
                            peptide=pep,
                            canonical_allele=dialect_to_canon[dialect],
                            raw_allele=dialect,
                            track=TrackType.CD8,
                            backbone_name=self.name,
                            backbone_version=self.version,
                            status="OK",
                            rank_el=rank,
                            score_el=1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score)))),
                        )
                    )
                return res_list

            items = list(by_allele.items())
            workers = min(self.runner.max_workers, len(items))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for batch in ex.map(_run_allele, items):
                        parsed_all.extend(batch)
            else:
                for it in items:
                    parsed_all.extend(_run_allele(it))

        index = {(p.peptide, p.canonical_allele): p for p in parsed_all}
        requested = {
            (
                c.peptide.strip().upper(),
                canonicalize_allele(c.allele, allow_2digit_expansion, exclude_dq_trans_only).canonical_allele,
            )
            for c in candidates
            if not detect_unsupported_ptm(c.peptide)
        }
        seen_out: set[tuple[str, str]] = set()
        for pred in parsed_all:
            key = (pred.peptide, pred.canonical_allele)
            if key not in requested or key in seen_out:
                continue
            seen_out.add(key)
            wt_seq = wt_lookup.get(key)
            if wt_seq and (wt_seq, pred.canonical_allele) in index:
                wt_p = index[(wt_seq, pred.canonical_allele)]
                pred = pred.model_copy(update={"wt_rank_el": wt_p.rank_el})
            outputs.append(pred)
        return outputs


class MixMHC2predAdapter(_BaseAcademicAdapter):
    """MixMHC2pred 2.1 pan-allele MHC-II adapter (Racle et al., Immunity 2023)."""

    name = "mixmhc2pred"
    supported_track = TrackType.CD4

    def predict(
        self,
        candidates: list[PeptideCandidate],
        allow_2digit_expansion: bool = False,
        exclude_dq_trans_only: bool = True,
    ) -> list[HLAPrediction]:
        outputs: list[HLAPrediction] = []
        by_allele: dict[str, set[str]] = defaultdict(set)
        dialect_to_canon: dict[str, str] = {}
        wt_lookup: dict[tuple[str, str], str] = {}

        for cand in candidates:
            canon, err = self.guard_candidate(cand, allow_2digit_expansion, exclude_dq_trans_only)
            if err:
                outputs.append(
                    HLAPrediction(
                        peptide=cand.peptide,
                        canonical_allele=canon,
                        raw_allele=cand.allele,
                        track=TrackType.CD4,
                        backbone_name=self.name,
                        backbone_version=self.version,
                        status=err,
                    )
                )
                continue
            pep = cand.peptide.strip().upper()
            if not (12 <= len(pep) <= 25):
                continue
            dialect = allele_to_backend_dialect(canon, self.name)
            dialect_to_canon[dialect] = canon
            by_allele[dialect].add(pep)
            if cand.wt_peptide and not detect_unsupported_ptm(cand.wt_peptide):
                wt = cand.wt_peptide.strip().upper()
                if 12 <= len(wt) <= 25:
                    by_allele[dialect].add(wt)
                    wt_lookup[(pep, canon)] = wt

        if not by_allele:
            return outputs

        parsed_all: list[HLAPrediction] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            def _run_allele(item: tuple[str, set[str]]) -> list[HLAPrediction]:
                dialect, peps = item
                safe_d = re.sub(r"[^A-Za-z0-9_]", "_", dialect)
                in_file = Path(tmpdir) / f"mix2_{safe_d}.txt"
                out_file = Path(tmpdir) / f"mix2_{safe_d}_out.txt"
                in_file.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
                in_arg = self.runner.to_wsl_path(in_file) if self.runner.resolve_mode() == "wsl2" else str(in_file)
                out_arg = self.runner.to_wsl_path(out_file) if self.runner.resolve_mode() == "wsl2" else str(out_file)
                try:
                    self.runner.run(
                        [self.binary_path, "--input", in_arg, "--output", out_arg, "--alleles", dialect, "--no_context"]
                    )
                except Exception as exc:
                    logger.warning("MixMHC2pred failed for %s: %s", dialect, exc)
                    return []
                if not out_file.exists():
                    return []
                res_list: list[HLAPrediction] = []
                header_idx: dict[str, int] | None = None
                for line in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t")
                    if header_idx is None and cols[0] == "Peptide":
                        header_idx = {h.strip(): i for i, h in enumerate(cols)}
                        continue
                    if header_idx is None or len(cols) < 4:
                        continue
                    pep = cols[header_idx.get("Peptide", 0)].strip().upper()
                    rk_idx = header_idx.get(f"%Rank_{dialect}", header_idx.get("%Rank_best", 2))
                    core_idx_col = header_idx.get("Core_best")
                    p1_col = header_idx.get(f"CoreP1_{dialect}", header_idx.get("CoreP1_best"))
                    sub_col = header_idx.get(f"SubSpec_{dialect}", header_idx.get("SubSpec_best"))
                    try:
                        rank = float(cols[rk_idx])
                    except (ValueError, IndexError):
                        continue
                    core = cols[core_idx_col].strip().upper() if (core_idx_col is not None and core_idx_col < len(cols)) else pep[:9]
                    orient = 1
                    if sub_col is not None and sub_col < len(cols):
                        try:
                            if int(float(cols[sub_col])) < 0:
                                orient = -1
                        except ValueError:
                            pass
                    idx = 0
                    if p1_col is not None and p1_col < len(cols):
                        try:
                            idx = max(0, int(cols[p1_col]) - 1)
                        except ValueError:
                            idx = max(0, pep.find(core))
                    else:
                        idx = max(0, pep.find(core) if orient == 1 else pep.find(core[::-1]))
                    pfr_n = pep[:idx]
                    pfr_c = pep[idx + len(core) :]
                    res_list.append(
                        HLAPrediction(
                            peptide=pep,
                            canonical_allele=dialect_to_canon[dialect],
                            raw_allele=dialect,
                            track=TrackType.CD4,
                            backbone_name=self.name,
                            backbone_version=self.version,
                            status="OK",
                            rank_el=rank,
                            score_el=max(0.0, min(1.0, 1.0 - rank / 100.0)),
                            binding_core_9mer=core,
                            core_start_idx=idx,
                            orientation=orient,
                            pfr_n=pfr_n,
                            pfr_c=pfr_c,
                        )
                    )
                return res_list

            items = list(by_allele.items())
            workers = min(self.runner.max_workers, len(items))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for batch in ex.map(_run_allele, items):
                        parsed_all.extend(batch)
            else:
                for it in items:
                    parsed_all.extend(_run_allele(it))

        index = {(p.peptide, p.canonical_allele): p for p in parsed_all}
        requested = {
            (
                c.peptide.strip().upper(),
                canonicalize_allele(c.allele, allow_2digit_expansion, exclude_dq_trans_only).canonical_allele,
            )
            for c in candidates
            if not detect_unsupported_ptm(c.peptide)
        }
        seen_out: set[tuple[str, str]] = set()
        for pred in parsed_all:
            key = (pred.peptide, pred.canonical_allele)
            if key not in requested or key in seen_out:
                continue
            seen_out.add(key)
            wt_seq = wt_lookup.get(key)
            if wt_seq and (wt_seq, pred.canonical_allele) in index:
                wt_p = index[(wt_seq, pred.canonical_allele)]
                pred = pred.model_copy(update={"wt_rank_el": wt_p.rank_el})
            outputs.append(pred)
        return outputs
