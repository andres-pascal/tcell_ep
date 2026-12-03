"""Isolated CPU adapters for external SOTA CD8+ and CD4+ benchmark predictors.

Runs inside WSL2 or native Linux under `$TCELL_BENCH_ROOT` (default `$HOME/tcell_tools/benchmarks`)
using the isolated conda environment `$TCELL_BENCH_ENV_BIN` (default `$HOME/miniconda3/envs/tcell_bench/bin`)
with strict thermal CPU limits (`nice -n 10`, capped OpenMP/BLAS/TF/PyTorch threads).

Every runner returns a `BenchmarkRunResult` containing:
- `scores`: dict[str, np.ndarray] aligned 1:1 to input DataFrame row order (higher = better!)
- `ranks`: dict[str, np.ndarray] (optional percentile ranks, lower = better)
- `elapsed_s`: wall-clock inference duration in seconds
- `peak_ram_mb`: estimated peak memory (MB) when measurable
- `n_valid`: count of non-NaN primary scores (honest coverage tracking)
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tcell_approach.adapters.base import SubprocessRunner
from tcell_approach.provenance import allele_to_backend_dialect, canonicalize_allele

_BENCH_RUNNER = SubprocessRunner()
BENCH_ROOT = _BENCH_RUNNER.resolve_path(os.environ.get("TCELL_BENCH_ROOT", "$HOME/tcell_tools/benchmarks"))
BENCH_ENV_BIN = _BENCH_RUNNER.resolve_path(os.environ.get("TCELL_BENCH_ENV_BIN", "$HOME/miniconda3/envs/tcell_bench/bin"))
BENCH_PYTHON = f"{BENCH_ENV_BIN}/python"
DTU_NETMHCIIPAN = _BENCH_RUNNER.resolve_path(os.environ.get("NETMHCIIPAN_BIN", "$HOME/tcell_tools/dtu/netMHCIIpan-4.3/netMHCIIpan"))

MIXMHCPRED_BIN = f"{BENCH_ROOT}/MixMHCpred/MixMHCpred"
PRIME_BIN = f"{BENCH_ROOT}/PRIME/PRIME"
MIXMHC2PRED_BIN = f"{BENCH_ROOT}/MixMHC2pred-2.1_unzipped/MixMHC2pred_unix"
BIGMHC_DIR = f"{BENCH_ROOT}/bigmhc"
IEDB_CALIS_SCRIPT = f"{BENCH_ROOT}/IEDB_Immunogenicity/predict_immunogenicity.py"
DEEPIMMUNO_DIR = f"{BENCH_ROOT}/DeepImmuno"
TLIMMUNO2_DIR = f"{BENCH_ROOT}/TLimmuno2"

IEDB_CALIS_ALLELES = {
    "HLA-A0101", "HLA-A0201", "HLA-A0202", "HLA-A0203", "HLA-A0206", "HLA-A0211",
    "HLA-A0301", "HLA-A1101", "HLA-A2301", "HLA-A2402", "HLA-A2601", "HLA-A2902",
    "HLA-A3001", "HLA-A3002", "HLA-A3101", "HLA-A3201", "HLA-A3301", "HLA-A6801",
    "HLA-A6802", "HLA-A6901", "HLA-B0702", "HLA-B0801", "HLA-B1501", "HLA-B1502",
    "HLA-B1801", "HLA-B2705", "HLA-B3501", "HLA-B3901", "HLA-B4001", "HLA-B4002",
    "HLA-B4402", "HLA-B4403", "HLA-B4501", "HLA-B4601", "HLA-B5101", "HLA-B5301",
    "HLA-B5401", "HLA-B5701", "HLA-B5801",
}

IEDB_CD4_7ALLELES = [
    "HLA-DRB1*03:01",
    "HLA-DRB1*07:01",
    "HLA-DRB1*15:01",
    "HLA-DRB3*01:01",
    "HLA-DRB3*02:02",
    "HLA-DRB4*01:01",
    "HLA-DRB5*01:01",
]


@dataclass
class BenchmarkRunResult:
    name: str
    scores: dict[str, np.ndarray]
    ranks: dict[str, np.ndarray] = field(default_factory=dict)
    elapsed_s: float = 0.0
    peak_ram_mb: float | None = None
    notes: str = ""

    @property
    def primary_col(self) -> str:
        return next(iter(self.scores.keys()))

    @property
    def n_valid(self) -> int:
        arr = self.scores[self.primary_col]
        return int(np.sum(np.isfinite(arr)))


def _default_runner(max_workers: int = 4) -> SubprocessRunner:
    return SubprocessRunner(
        mode="wsl2",
        wsl_distro="Ubuntu-24.04",
        nice_level=10,
        max_workers=max_workers,
    )


def _rank_to_higher_better(rank: float) -> float:
    """Smooth monotone transform mapping %Rank (lower=better) to higher=better score."""
    if not np.isfinite(rank):
        return float("nan")
    return -math.log10(max(1e-4, float(rank)))


def _run_wsl_python(
    code: str,
    cwd_wsl: str = "/tmp",
    extra_env: dict[str, str] | None = None,
    timeout: int = 900,
) -> tuple[str, str, float | None]:
    """Execute a Python snippet inside WSL2 `tcell_bench` with thermal caps and peak RSS capture."""
    env_parts = [
        f"PATH={BENCH_ENV_BIN}:/usr/local/bin:/usr/bin:/bin",
        "OMP_NUM_THREADS=2",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "TF_NUM_INTRAOP_THREADS=2",
        "TF_NUM_INTEROP_THREADS=1",
        "TF_CPP_MIN_LOG_LEVEL=2",
        "CUDA_VISIBLE_DEVICES=-1",
    ]
    if extra_env:
        for k, v in extra_env.items():
            env_parts.append(f"{k}={v}")

    wrapper = (
        "import resource, sys, traceback\n"
        f"import os; os.chdir({cwd_wsl!r})\n"
        "try:\n"
        + "\n".join("    " + ln for ln in code.splitlines())
        + "\nfinally:\n"
        "    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "    print(f'__PEAK_RAM_KB__={ru}', flush=True)\n"
    )
    cmd = [
        "wsl",
        "-d",
        "Ubuntu-24.04",
        "--",
        "nice",
        "-n",
        "10",
        "env",
        *env_parts,
        BENCH_PYTHON,
        "-",
    ]
    proc = subprocess.run(
        cmd,
        input=wrapper,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    peak_mb: float | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("__PEAK_RAM_KB__="):
            try:
                peak_mb = float(line.split("=", 1)[1].strip()) / 1024.0
            except ValueError:
                pass
    if proc.returncode != 0:
        raise RuntimeError(
            f"WSL benchmark Python failed (rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr[-2000:]}\nSTDOUT:\n{proc.stdout[-1000:]}"
        )
    return proc.stdout, proc.stderr, peak_mb


# ---------------------------------------------------------------------------
# CD8+ (MHC-I) External SOTA Predictors
# ---------------------------------------------------------------------------


def run_mixmhcpred3(df: pd.DataFrame, max_workers: int = 4) -> BenchmarkRunResult:
    """Run MixMHCpred 3.0 (Tadros et al., Genome Medicine 2025) on CPU."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=max_workers)
    n = len(df)
    sc_rank = np.full(n, np.nan, dtype=np.float64)
    sc_raw = np.full(n, np.nan, dtype=np.float64)
    rk_arr = np.full(n, np.nan, dtype=np.float64)

    by_allele: dict[str, set[str]] = defaultdict(set)
    row_keys: list[tuple[str, str] | None] = []
    for pep_raw, al_raw in zip(df["peptide"], df["canonical_allele"]):
        pep = str(pep_raw).strip().upper()
        if not (8 <= len(pep) <= 14):
            row_keys.append(None)
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        dialect = allele_to_backend_dialect(canon, "mixmhcpred")
        by_allele[dialect].add(pep)
        row_keys.append((pep, dialect))

    lookup: dict[tuple[str, str], tuple[float, float]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        def _worker(item: tuple[str, set[str]]) -> list[tuple[str, str, float, float]]:
            dialect, peps = item
            safe_d = re.sub(r"[^A-Za-z0-9_]", "_", dialect)
            in_f = Path(tmpdir) / f"mix3_{safe_d}.txt"
            out_f = Path(tmpdir) / f"mix3_{safe_d}_out.txt"
            in_f.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
            cmd = [
                "env",
                f"PATH={BENCH_ENV_BIN}:/usr/local/bin:/usr/bin:/bin",
                MIXMHCPRED_BIN,
                "-i",
                runner.to_wsl_path(in_f),
                "-o",
                runner.to_wsl_path(out_f),
                "-a",
                dialect,
            ]
            try:
                runner.run(cmd)
            except Exception:
                return []
            if not out_f.exists():
                return []
            res: list[tuple[str, str, float, float]] = []
            hidx: dict[str, int] | None = None
            for line in out_f.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if hidx is None and cols[0] == "Peptide":
                    hidx = {h.strip(): i for i, h in enumerate(cols)}
                    continue
                if hidx is None or len(cols) < 4:
                    continue
                pep = cols[hidx.get("Peptide", 0)].strip().upper()
                sc_i = hidx.get(f"Score_{dialect}", hidx.get("Score_bestAllele", 1))
                rk_i = hidx.get(f"%Rank_{dialect}", hidx.get("%Rank_bestAllele", 3))
                try:
                    res.append((pep, dialect, float(cols[sc_i]), float(cols[rk_i])))
                except (ValueError, IndexError):
                    continue
            return res

        items = list(by_allele.items())
        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(items)))) as ex:
            for batch in ex.map(_worker, items):
                for pep, d, raw_s, rk in batch:
                    lookup[(pep, d)] = (raw_s, rk)

    for i, key in enumerate(row_keys):
        if key and key in lookup:
            raw_s, rk = lookup[key]
            sc_raw[i] = raw_s
            rk_arr[i] = rk
            sc_rank[i] = _rank_to_higher_better(rk)

    return BenchmarkRunResult(
        name="mixmhcpred3",
        scores={"mixmhcpred3": sc_rank, "mixmhcpred3_raw": sc_raw},
        ranks={"mixmhcpred3": rk_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def run_prime21(df: pd.DataFrame, max_workers: int = 4) -> BenchmarkRunResult:
    """Run PRIME 2.1 (Gfeller et al., Cell Systems 2023) on CPU."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=max_workers)
    n = len(df)
    sc_rank = np.full(n, np.nan, dtype=np.float64)
    sc_raw = np.full(n, np.nan, dtype=np.float64)
    rk_arr = np.full(n, np.nan, dtype=np.float64)

    by_allele: dict[str, set[str]] = defaultdict(set)
    row_keys: list[tuple[str, str] | None] = []
    for pep_raw, al_raw in zip(df["peptide"], df["canonical_allele"]):
        pep = str(pep_raw).strip().upper()
        if not (8 <= len(pep) <= 14):
            row_keys.append(None)
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        dialect = allele_to_backend_dialect(canon, "prime")
        by_allele[dialect].add(pep)
        row_keys.append((pep, dialect))

    lookup: dict[tuple[str, str], tuple[float, float]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        def _worker(item: tuple[str, set[str]]) -> list[tuple[str, str, float, float]]:
            dialect, peps = item
            safe_d = re.sub(r"[^A-Za-z0-9_]", "_", dialect)
            in_f = Path(tmpdir) / f"prime_{safe_d}.txt"
            out_f = Path(tmpdir) / f"prime_{safe_d}_out.txt"
            in_f.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
            cmd = [
                "env",
                f"PATH={BENCH_ENV_BIN}:/usr/local/bin:/usr/bin:/bin",
                PRIME_BIN,
                "-i",
                runner.to_wsl_path(in_f),
                "-o",
                runner.to_wsl_path(out_f),
                "-a",
                dialect,
                "-mix",
                MIXMHCPRED_BIN,
            ]
            try:
                runner.run(cmd)
            except Exception:
                return []
            if not out_f.exists():
                return []
            res: list[tuple[str, str, float, float]] = []
            hidx: dict[str, int] | None = None
            for line in out_f.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if hidx is None and cols[0] == "Peptide":
                    hidx = {h.strip(): i for i, h in enumerate(cols)}
                    continue
                if hidx is None or len(cols) < 4:
                    continue
                pep = cols[hidx.get("Peptide", 0)].strip().upper()
                rk_i = hidx.get(f"%Rank_{dialect}", hidx.get("%Rank_bestAllele", 1))
                sc_i = hidx.get(f"Score_{dialect}", hidx.get("Score_bestAllele", 2))
                try:
                    res.append((pep, dialect, float(cols[sc_i]), float(cols[rk_i])))
                except (ValueError, IndexError):
                    continue
            return res

        items = list(by_allele.items())
        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(items)))) as ex:
            for batch in ex.map(_worker, items):
                for pep, d, raw_s, rk in batch:
                    lookup[(pep, d)] = (raw_s, rk)

    for i, key in enumerate(row_keys):
        if key and key in lookup:
            raw_s, rk = lookup[key]
            sc_raw[i] = raw_s
            rk_arr[i] = rk
            sc_rank[i] = _rank_to_higher_better(rk)

    return BenchmarkRunResult(
        name="prime21",
        scores={"prime21": sc_rank, "prime21_raw": sc_raw},
        ranks={"prime21": rk_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def run_bigmhc(df: pd.DataFrame, mode: str = "im", jobs: int = 4) -> BenchmarkRunResult:
    """Run BigMHC_EL or BigMHC_IM (Albert et al., Nature Machine Intelligence 2023) on CPU."""
    assert mode in {"el", "im"}
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=1)
    n = len(df)
    out_arr = np.full(n, np.nan, dtype=np.float64)
    col_key = f"bigmhc_{mode}"
    out_col = "BigMHC_EL" if mode == "el" else "BigMHC_IM"

    uniq_pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    row_keys: list[tuple[str, str] | None] = []
    for pep_raw, al_raw in zip(df["peptide"], df["canonical_allele"]):
        pep = str(pep_raw).strip().upper()
        if not (8 <= len(pep) <= 15):
            row_keys.append(None)
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        key = (canon, pep)
        row_keys.append(key)
        if key not in seen:
            seen.add(key)
            uniq_pairs.append(key)

    if not uniq_pairs:
        return BenchmarkRunResult(name=col_key, scores={col_key: out_arr}, elapsed_s=0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_csv = Path(tmpdir) / f"bigmhc_{mode}_in.csv"
        out_csv = Path(tmpdir) / f"bigmhc_{mode}_out.csv"
        pd.DataFrame(uniq_pairs, columns=["mhc", "pep"]).to_csv(in_csv, index=False)
        in_wsl = runner.to_wsl_path(in_csv)
        out_wsl = runner.to_wsl_path(out_csv)

        code = f"""
import subprocess, sys, pandas as pd
# Filter input rows to alleles present in BigMHC pseudoseqs so unsupported alleles don't abort batch
pseq = pd.read_csv("{BIGMHC_DIR}/data/pseudoseqs.csv", usecols=[0])
valid_mhc = set(pseq.iloc[:, 0].astype(str))
inp = pd.read_csv("{in_wsl}")
inp_ok = inp[inp["mhc"].isin(valid_mhc)].copy()
filt_in = "{in_wsl}.filtered.csv"
if len(inp_ok) > 0:
    inp_ok.to_csv(filt_in, index=False)
    res = subprocess.run([
        "{BENCH_PYTHON}", "{BIGMHC_DIR}/src/predict.py",
        "-i", filt_in, "-m", "{mode}", "-a", "0", "-p", "1", "-c", "1",
        "-d", "cpu", "-j", "{jobs}", "-v", "0", "-o", "{out_wsl}",
    ], check=True)
else:
    pd.DataFrame(columns=["mhc", "pep", "{out_col}"]).to_csv("{out_wsl}", index=False)
"""
        _, _, peak_mb = _run_wsl_python(code, cwd_wsl=BIGMHC_DIR)
        if out_csv.exists():
            pred_df = pd.read_csv(out_csv)
            if out_col in pred_df.columns:
                lookup = {
                    (str(m), str(p).upper()): float(v)
                    for m, p, v in zip(pred_df["mhc"], pred_df["pep"], pred_df[out_col])
                    if pd.notna(v)
                }
                for i, key in enumerate(row_keys):
                    if key and key in lookup:
                        out_arr[i] = lookup[key]

    return BenchmarkRunResult(
        name=col_key,
        scores={col_key: out_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_ram_mb=peak_mb,
    )


def run_mhcflurry23(df: pd.DataFrame) -> BenchmarkRunResult:
    """Run MHCflurry 2.3.0 (Presentation, BA, Processing) in isolated tcell_bench CPU env."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=1)
    n = len(df)
    pres = np.full(n, np.nan, dtype=np.float64)
    pres_rk = np.full(n, np.nan, dtype=np.float64)
    ba_score = np.full(n, np.nan, dtype=np.float64)
    ap_score = np.full(n, np.nan, dtype=np.float64)

    rows_in = []
    for idx, (pep_raw, al_raw) in enumerate(zip(df["peptide"], df["canonical_allele"])):
        pep = str(pep_raw).strip().upper()
        if not (8 <= len(pep) <= 15):
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        rows_in.append((idx, pep, canon))

    if not rows_in:
        return BenchmarkRunResult(name="mhcflurry23", scores={"mhcflurry_pres": pres}, elapsed_s=0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_csv = Path(tmpdir) / "mhcflurry_in.csv"
        out_csv = Path(tmpdir) / "mhcflurry_out.csv"
        pd.DataFrame(rows_in, columns=["row_id", "peptide", "allele"]).to_csv(in_csv, index=False)
        in_wsl = runner.to_wsl_path(in_csv)
        out_wsl = runner.to_wsl_path(out_csv)

        code = f"""
import pandas as pd, numpy as np
from mhcflurry import Class1PresentationPredictor
pred = Class1PresentationPredictor.load()
supported = set(pred.supported_alleles)
inp = pd.read_csv("{in_wsl}")
ok = inp[inp["allele"].isin(supported)].copy()
parts = []
for al, grp in ok.groupby("allele"):
    uniq_peps = grp["peptide"].drop_duplicates().tolist()
    res = pred.predict(peptides=uniq_peps, alleles=[str(al)], verbose=0)
    res_map = res[["peptide", "presentation_score", "presentation_percentile", "affinity", "processing_score"]].drop_duplicates("peptide")
    merged = grp.merge(res_map, on="peptide", how="left")
    parts.append(merged)
if parts:
    pd.concat(parts, ignore_index=True).to_csv("{out_wsl}", index=False)
else:
    pd.DataFrame(columns=["row_id", "peptide", "allele", "presentation_score", "presentation_percentile", "affinity", "processing_score"]).to_csv("{out_wsl}", index=False)
"""
        _, _, peak_mb = _run_wsl_python(code)
        if out_csv.exists():
            res_df = pd.read_csv(out_csv)
            for r in res_df.itertuples(index=False):
                i = int(r.row_id)
                if pd.notna(r.presentation_score):
                    pres[i] = float(r.presentation_score)
                if pd.notna(r.presentation_percentile):
                    pres_rk[i] = float(r.presentation_percentile)
                if pd.notna(r.affinity):
                    ba_score[i] = -math.log10(max(1.0, float(r.affinity)))
                if pd.notna(r.processing_score):
                    ap_score[i] = float(r.processing_score)

    return BenchmarkRunResult(
        name="mhcflurry23",
        scores={
            "mhcflurry_pres": pres,
            "mhcflurry_ba": ba_score,
            "mhcflurry_ap": ap_score,
        },
        ranks={"mhcflurry_pres": pres_rk},
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_ram_mb=peak_mb,
    )


def run_iedb_calis(df: pd.DataFrame, max_workers: int = 4) -> BenchmarkRunResult:
    """Run official IEDB Class I Immunogenicity 3.0 (Calis et al., PLoS Comput Biol 2013)."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=max_workers)
    n = len(df)
    out_arr = np.full(n, np.nan, dtype=np.float64)

    by_allele: dict[str, set[str]] = defaultdict(set)
    row_keys: list[tuple[str, str] | None] = []
    for pep_raw, al_raw in zip(df["peptide"], df["canonical_allele"]):
        pep = str(pep_raw).strip().upper()
        if not (8 <= len(pep) <= 15):
            row_keys.append(None)
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        calis_al = allele_to_backend_dialect(canon, "iedb_calis")
        grp_key = calis_al if calis_al in IEDB_CALIS_ALLELES else "__DEFAULT__"
        by_allele[grp_key].add(pep)
        row_keys.append((pep, grp_key))

    lookup: dict[tuple[str, str], float] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        def _worker(item: tuple[str, set[str]]) -> list[tuple[str, str, float]]:
            grp_key, peps = item
            safe_k = re.sub(r"[^A-Za-z0-9_]", "_", grp_key)
            in_f = Path(tmpdir) / f"calis_{safe_k}.txt"
            in_f.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
            cmd = [BENCH_PYTHON, IEDB_CALIS_SCRIPT]
            if grp_key != "__DEFAULT__":
                cmd.append(f"--allele={grp_key}")
            cmd.append(runner.to_wsl_path(in_f))
            try:
                proc = runner.run(cmd)
            except Exception:
                return []
            res: list[tuple[str, str, float]] = []
            for line in proc.stdout.splitlines():
                if "," not in line or line.startswith("peptide,"):
                    continue
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    try:
                        res.append((parts[0].strip().upper(), grp_key, float(parts[2])))
                    except ValueError:
                        continue
            return res

        items = list(by_allele.items())
        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(items)))) as ex:
            for batch in ex.map(_worker, items):
                for pep, gk, val in batch:
                    lookup[(pep, gk)] = val

    for i, key in enumerate(row_keys):
        if key and key in lookup:
            out_arr[i] = lookup[key]

    return BenchmarkRunResult(
        name="iedb_calis",
        scores={"iedb_calis": out_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def run_deepimmuno(df: pd.DataFrame) -> BenchmarkRunResult:
    """Run DeepImmuno-CNN (Li et al., Brief Bioinform 2021) on CPU (native 9–10mers)."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=1)
    n = len(df)
    out_arr = np.full(n, np.nan, dtype=np.float64)

    rows_in = []
    for idx, (pep_raw, al_raw) in enumerate(zip(df["peptide"], df["canonical_allele"])):
        pep = str(pep_raw).strip().upper()
        if len(pep) not in (9, 10):
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        di_hla = canon.replace(":", "")
        rows_in.append((idx, pep, di_hla))

    if not rows_in:
        return BenchmarkRunResult(name="deepimmuno", scores={"deepimmuno": out_arr}, elapsed_s=0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_csv = Path(tmpdir) / "di_in.csv"
        out_dir = Path(tmpdir) / "di_out"
        out_dir.mkdir(exist_ok=True)
        pd.DataFrame(rows_in, columns=["row_id", "peptide", "hla"]).to_csv(in_csv, index=False)
        in_wsl = runner.to_wsl_path(in_csv)
        out_wsl = runner.to_wsl_path(out_dir)

        code = f"""
import subprocess, pandas as pd
hla_tbl = pd.read_csv("{DEEPIMMUNO_DIR}/data/hla2paratopeTable_aligned.txt", sep="\\t")
valid_hla = set(hla_tbl["HLA"].astype(str))
inp = pd.read_csv("{in_wsl}")
ok = inp[inp["hla"].isin(valid_hla)].copy()
uniq = ok[["peptide", "hla"]].drop_duplicates()
if len(uniq) > 0:
    filt_csv = "{out_wsl}/di_filtered.csv"
    uniq.to_csv(filt_csv, index=False, header=False)
    subprocess.run([
        "{BENCH_PYTHON}", "{DEEPIMMUNO_DIR}/deepimmuno-cnn.py",
        "--mode", "multiple", "--intdir", filt_csv, "--outdir", "{out_wsl}"
    ], check=True)
"""
        _, _, peak_mb = _run_wsl_python(
            code,
            cwd_wsl=DEEPIMMUNO_DIR,
        )
        res_txt = out_dir / "deepimmuno-cnn-result.txt"
        if res_txt.exists():
            res_df = pd.read_csv(res_txt, sep="\t")
            lookup = {
                (str(p).strip().upper(), str(h).strip()): float(s)
                for p, h, s in zip(res_df["peptide"], res_df["HLA"], res_df["immunogenicity"])
                if pd.notna(s)
            }
            for idx, pep, di_hla in rows_in:
                if (pep, di_hla) in lookup:
                    out_arr[idx] = lookup[(pep, di_hla)]

    return BenchmarkRunResult(
        name="deepimmuno",
        scores={"deepimmuno": out_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_ram_mb=peak_mb,
        notes="Native 9-10mer coverage only per DeepImmuno-CNN specification",
    )


# ---------------------------------------------------------------------------
# CD4+ (MHC-II) External SOTA Predictors
# ---------------------------------------------------------------------------


def run_mixmhc2pred21(df: pd.DataFrame, max_workers: int = 4) -> BenchmarkRunResult:
    """Run MixMHC2pred v2.1 (Racle et al., Immunity 2023) on CPU."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=max_workers)
    n = len(df)
    sc_rank = np.full(n, np.nan, dtype=np.float64)
    rk_arr = np.full(n, np.nan, dtype=np.float64)

    by_allele: dict[str, set[str]] = defaultdict(set)
    row_keys: list[tuple[str, str] | None] = []
    for pep_raw, al_raw in zip(df["peptide"], df["canonical_allele"]):
        pep = str(pep_raw).strip().upper()
        if not (12 <= len(pep) <= 25):
            row_keys.append(None)
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        dialect = allele_to_backend_dialect(canon, "mixmhc2pred")
        by_allele[dialect].add(pep)
        row_keys.append((pep, dialect))

    lookup: dict[tuple[str, str], float] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        def _worker(item: tuple[str, set[str]]) -> list[tuple[str, str, float]]:
            dialect, peps = item
            safe_d = re.sub(r"[^A-Za-z0-9_]", "_", dialect)
            in_f = Path(tmpdir) / f"mix2_{safe_d}.txt"
            out_f = Path(tmpdir) / f"mix2_{safe_d}_out.txt"
            in_f.write_text("\n".join(sorted(peps)) + "\n", encoding="utf-8")
            cmd = [
                MIXMHC2PRED_BIN,
                "--input",
                runner.to_wsl_path(in_f),
                "--output",
                runner.to_wsl_path(out_f),
                "--alleles",
                dialect,
                "--no_context",
            ]
            try:
                runner.run(cmd)
            except Exception:
                return []
            if not out_f.exists():
                return []
            res: list[tuple[str, str, float]] = []
            hidx: dict[str, int] | None = None
            for line in out_f.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if hidx is None and cols[0] == "Peptide":
                    hidx = {h.strip(): i for i, h in enumerate(cols)}
                    continue
                if hidx is None or len(cols) < 3:
                    continue
                pep = cols[hidx.get("Peptide", 0)].strip().upper()
                rk_i = hidx.get(f"%Rank_{dialect}", hidx.get("%Rank_best", 2))
                try:
                    res.append((pep, dialect, float(cols[rk_i])))
                except (ValueError, IndexError):
                    continue
            return res

        items = list(by_allele.items())
        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(items)))) as ex:
            for batch in ex.map(_worker, items):
                for pep, d, rk in batch:
                    lookup[(pep, d)] = rk

    for i, key in enumerate(row_keys):
        if key and key in lookup:
            rk = lookup[key]
            rk_arr[i] = rk
            sc_rank[i] = _rank_to_higher_better(rk)

    return BenchmarkRunResult(
        name="mixmhc2pred21",
        scores={"mixmhc2pred21": sc_rank},
        ranks={"mixmhc2pred21": rk_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def run_iedb_cd4_7allele(df: pd.DataFrame, max_workers: int = 4) -> BenchmarkRunResult:
    """Run IEDB 7-allele CD4 immunogenicity method (Dhanda et al., 2018) locally via NetMHCIIpan-4.3k."""
    from tcell_approach.adapters.academic import NetMHCIIpanAdapter
    from tcell_approach.schemas import PeptideCandidate, TrackType

    t0 = time.perf_counter()
    runner = _default_runner(max_workers=max_workers)
    adapter = NetMHCIIpanAdapter(binary_path=DTU_NETMHCIIPAN, version="4.3k", runner=runner)

    uniq_peps = sorted({str(p).strip().upper() for p in df["peptide"] if len(str(p).strip()) >= 9})
    cands = [
        PeptideCandidate(peptide=pep, allele=al, track=TrackType.CD4, regime="viral")
        for pep in uniq_peps
        for al in IEDB_CD4_7ALLELES
    ]
    preds = adapter.predict(cands)
    by_pep: dict[str, list[float]] = defaultdict(list)
    for pr in preds:
        if pr.status == "OK" and pr.rank_el is not None:
            by_pep[pr.peptide].append(float(pr.rank_el))

    med_rank = {pep: float(np.median(vals)) for pep, vals in by_pep.items() if vals}
    n = len(df)
    sc_arr = np.full(n, np.nan, dtype=np.float64)
    rk_arr = np.full(n, np.nan, dtype=np.float64)
    for i, pep_raw in enumerate(df["peptide"]):
        pep = str(pep_raw).strip().upper()
        if pep in med_rank:
            rk_arr[i] = med_rank[pep]
            sc_arr[i] = _rank_to_higher_better(med_rank[pep])

    return BenchmarkRunResult(
        name="iedb_cd4_7allele",
        scores={"iedb_cd4_7allele": sc_arr},
        ranks={"iedb_cd4_7allele": rk_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def run_tlimmuno2(df: pd.DataFrame) -> BenchmarkRunResult:
    """Run TLimmuno2 transfer-learning CD4 immunogenicity model (Wang et al., Brief Bioinform 2023) on CPU."""
    t0 = time.perf_counter()
    runner = _default_runner(max_workers=1)
    n = len(df)
    prob_arr = np.full(n, np.nan, dtype=np.float64)

    rows_in = []
    for idx, (pep_raw, al_raw) in enumerate(zip(df["peptide"], df["canonical_allele"])):
        pep = str(pep_raw).strip().upper()
        if not (9 <= len(pep) <= 21):
            continue
        canon = canonicalize_allele(str(al_raw)).canonical_allele
        tl_hla = allele_to_backend_dialect(canon, "netmhciipan")
        rows_in.append((idx, pep, tl_hla))

    if not rows_in:
        return BenchmarkRunResult(name="tlimmuno2", scores={"tlimmuno2": prob_arr}, elapsed_s=0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        in_csv = Path(tmpdir) / "tl_in.csv"
        out_csv = Path(tmpdir) / "tl_out.csv"
        pd.DataFrame(rows_in, columns=["row_id", "pep", "HLA"]).to_csv(in_csv, index=False)
        in_wsl = runner.to_wsl_path(in_csv)
        out_wsl = runner.to_wsl_path(out_csv)

        code = f"""
import numpy as np, pandas as pd, tensorflow as tf
BA_model = tf.keras.models.load_model("./Python/model/BAmodel")
BA_feat = tf.keras.models.Model(inputs=BA_model.input, outputs=BA_model.layers[-2].output)
TL_model = tf.keras.models.load_model("./Python/model/TLimmuno2")
b62 = pd.read_csv("./Python/data/BLOSUM62.csv", comment="#")
alpha = list("ARNDCQEGHILKMFPSTWYVX")
b62 = b62[alpha].loc[alpha]
b62_map = {{aa: b62[aa].to_numpy(dtype=np.float32) for aa in alpha}}
pseq = pd.read_table("./Python/data/pseudosequence.2016.all.X.dat", header=None, names=("HLA", "sequence"))
pseq_map = dict(zip(pseq["HLA"].astype(str), pseq["sequence"].astype(str)))

def enc(seq, maxlen):
    s = seq[:maxlen] + "X" * max(0, maxlen - len(seq))
    return np.stack([b62_map.get(ch, b62_map["X"]) for ch in s], axis=0)

inp = pd.read_csv("{in_wsl}")
inp["sequence"] = inp["HLA"].map(pseq_map)
ok = inp[inp["sequence"].notna()].copy()
if len(ok) > 0:
    uniq = ok[["pep", "HLA", "sequence"]].drop_duplicates().reset_index(drop=True)
    P = np.stack([enc(s, 21) for s in uniq["pep"]], axis=0)
    M = np.stack([enc(s, 34) for s in uniq["sequence"]], axis=0)
    ba = BA_feat.predict([P, M], batch_size=256, verbose=0)
    preds = TL_model.predict([P, M, ba], batch_size=256, verbose=0).ravel()
    uniq["tlimmuno2"] = preds
    merged = ok.merge(uniq[["pep", "HLA", "tlimmuno2"]], on=["pep", "HLA"], how="left")
    merged[["row_id", "tlimmuno2"]].to_csv("{out_wsl}", index=False)
else:
    pd.DataFrame(columns=["row_id", "tlimmuno2"]).to_csv("{out_wsl}", index=False)
"""
        _, _, peak_mb = _run_wsl_python(
            code,
            cwd_wsl=TLIMMUNO2_DIR,
        )
        if out_csv.exists():
            res_df = pd.read_csv(out_csv)
            for r in res_df.itertuples(index=False):
                if pd.notna(r.tlimmuno2):
                    prob_arr[int(r.row_id)] = float(r.tlimmuno2)

    return BenchmarkRunResult(
        name="tlimmuno2",
        scores={"tlimmuno2": prob_arr},
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_ram_mb=peak_mb,
        notes="Native <=21-mer coverage per TLimmuno2 architecture",
    )
