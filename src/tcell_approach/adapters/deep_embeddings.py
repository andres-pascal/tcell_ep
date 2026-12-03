"""GPU-accelerated frozen BigMHC-EL positional MHC-attention embedding extractor & per-allele calibrator (`v6.0`).

ANTI-LEAKAGE GUARANTEE:
- Extracts ONLY frozen penultimate MHC-pseudosequence attention vectors (`att_00..att_29`) and raw logits
  from the 7 MS-EL pre-trained `BigMHC-EL` models (`bat512..bat32768`, ZERO T-cell training labels!).
- NEVER touches `BigMHC-IM` (`im/`) T-cell transfer weights.
- Computes per-allele null-peptidome z-scores (`bigmhc_el_logit_allele_z`) using an unlabeled random
  human SwissProt 9-mer background scored once per allele (ZERO label leakage!), eliminating BigMHC's
  cross-allele offset collapse while preserving its #1 Intra-HLA positional attention geometry.
- Computes MT-vs-WT groove attention perturbation features (`delta_bigmhc_el_logit`, `delta_att_l2`,
  `delta_att_cosine_dist`, `delta_att_max_abs`) when cancer `wt_peptide` pairs are available.
"""

from __future__ import annotations

import gzip
import math
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ATT_COLS: tuple[str, ...] = tuple(f"bigmhc_att_{k:02d}" for k in range(30))
SCALAR_EMBED_COLS: tuple[str, ...] = (
    "bigmhc_el_prob",
    "bigmhc_el_logit",
    "bigmhc_el_logit_std",
    "bigmhc_att_l2",
    "bigmhc_att_max",
    "bigmhc_att_min",
    "bigmhc_att_entropy",
)
ALL_EMBED_COLS: tuple[str, ...] = (*SCALAR_EMBED_COLS, *ATT_COLS)


def _win_to_wsl_path(p: Path) -> str:
    ap = p.resolve()
    if os.name == "nt" and ap.drive:
        return "/mnt/" + ap.drive[0].lower() + ap.as_posix()[2:]
    return ap.as_posix()


class BigMHCELGPUExtractor:
    """Persistent disk-cached native/WSL2 GPU+CPU extractor for frozen BigMHC-EL attention embeddings."""

    def __init__(
        self,
        cache_path: str | Path | None = None,
        allele_bg_cache_path: str | Path | None = None,
        wsl_distro: str | None = None,
        wsl_python: str | None = None,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        self.repo_root = repo_root
        self.wsl_script = repo_root / "data" / "scripts" / "wsl_extract_bigmhc_el_embeddings.py"
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else repo_root / "outputs" / "benchmark_v6" / "bigmhc_el_embed_cache" / "bigmhc_el_cache.parquet"
        )
        self.allele_bg_cache_path = (
            Path(allele_bg_cache_path)
            if allele_bg_cache_path is not None
            else repo_root / "outputs" / "benchmark_v6" / "bigmhc_el_embed_cache" / "bigmhc_el_allele_bg.json"
        )
        from tcell_approach.adapters.base import SubprocessRunner

        self.wsl_distro = wsl_distro or os.environ.get("TCELL_WSL_DISTRO", "Ubuntu-24.04")
        raw_py = wsl_python or os.environ.get(
            "TCELL_WSL_PYTHON",
            "$HOME/miniconda3/envs/deepseek/bin/python" if os.name == "nt" else sys.executable,
        )
        self.wsl_python = SubprocessRunner(wsl_distro=self.wsl_distro).resolve_path(raw_py)
        self.last_extraction_error_: str | None = None
        self._cache: dict[tuple[str, str], dict[str, float]] = {}
        self._allele_bg: dict[str, dict[str, float]] = {}
        self._load_caches()

    def _load_caches(self) -> None:
        if self.cache_path.exists():
            try:
                df = pd.read_parquet(self.cache_path)
                for row in df.to_dict(orient="records"):
                    key = (str(row["peptide"]).upper(), str(row["allele"]))
                    self._cache[key] = {c: float(row[c]) for c in ALL_EMBED_COLS if c in row}
            except Exception:
                self._cache = {}
        if self.allele_bg_cache_path.exists():
            try:
                import json

                self._allele_bg = json.loads(self.allele_bg_cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._allele_bg = {}

    def _save_cache(self) -> None:
        if not self._cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"peptide": k[0], "allele": k[1], **v} for k, v in sorted(self._cache.items())]
        tmp_path = self.cache_path.with_suffix(f".{os.getpid()}.tmp.parquet")
        pd.DataFrame(rows).to_parquet(tmp_path, index=False)
        tmp_path.replace(self.cache_path)

    def _save_allele_bg(self) -> None:
        import json

        self.allele_bg_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.allele_bg_cache_path.with_suffix(f".{os.getpid()}.tmp.json")
        tmp_path.write_text(json.dumps(self._allele_bg, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(self.allele_bg_cache_path)

    def _run_wsl_gpu_batch(self, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
        valid = sorted({(p.strip().upper(), a.strip()) for p, a in pairs if 8 <= len(p.strip()) <= 15 and a.strip()})
        if not valid:
            return {}
        out: dict[tuple[str, str], dict[str, float]] = {}
        self.last_extraction_error_ = None
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_tsv = td_p / "in_pairs.tsv"
            out_tsv = td_p / "out_embeds.tsv"
            pd.DataFrame(valid, columns=["peptide", "allele"]).to_csv(in_tsv, sep="\t", index=False)
            if os.name == "nt":
                w_script = _win_to_wsl_path(self.wsl_script)
                w_in = _win_to_wsl_path(in_tsv)
                w_out = _win_to_wsl_path(out_tsv)
                cmd = [
                    "wsl",
                    "-d",
                    self.wsl_distro,
                    "-e",
                    self.wsl_python,
                    w_script,
                    "--input",
                    w_in,
                    "--output",
                    w_out,
                    "--device",
                    "auto",
                ]
            else:
                cmd = [
                    self.wsl_python,
                    str(self.wsl_script),
                    "--input",
                    str(in_tsv),
                    "--output",
                    str(out_tsv),
                    "--device",
                    "auto",
                ]
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
            except Exception as exc:
                self.last_extraction_error_ = str(exc)
                warnings.warn(
                    f"BigMHC-EL subprocess failed ({exc}); uncached peptides will receive zeroed BigMHC features.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return out
            if cp.returncode == 0 and out_tsv.exists():
                df = pd.read_csv(out_tsv, sep="\t")
                for row in df.to_dict(orient="records"):
                    key = (str(row["peptide"]).upper(), str(row["allele"]))
                    out[key] = {c: float(row[c]) for c in ALL_EMBED_COLS if c in row}
            else:
                self.last_extraction_error_ = (cp.stderr or f"returncode={cp.returncode}").strip()[:300]
                warnings.warn(
                    f"BigMHC-EL extraction returned code {cp.returncode}: {self.last_extraction_error_}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return out

    def extract_batch(
        self,
        pairs: list[tuple[str, str]],
        use_gpu: bool = True,
    ) -> dict[tuple[str, str], dict[str, float]]:
        """Extract (or fetch from disk cache) frozen BigMHC-EL embeddings for (peptide, canonical_allele) pairs."""
        norm_pairs = [(p.strip().upper(), a.strip()) for p, a in pairs if p and a]
        missing = [k for k in set(norm_pairs) if k not in self._cache and 8 <= len(k[0]) <= 15]
        if missing and use_gpu:
            new_res = self._run_wsl_gpu_batch(missing)
            if new_res:
                self._cache.update(new_res)
                self._save_cache()
        return {k: self._cache[k] for k in norm_pairs if k in self._cache}

    def ensure_allele_background(
        self,
        alleles: list[str],
        n_bg_peptides: int = 400,
        seed: int = 202606,
    ) -> dict[str, dict[str, float]]:
        """Compute unlabeled human SwissProt background mean/std of bigmhc_el_logit per allele (ZERO leakage!)."""
        need = sorted({a.strip() for a in alleles if a and a.strip() not in self._allele_bg})
        if not need:
            return self._allele_bg

        # Sample deterministic unlabeled random 9-mers from local human SwissProt proteome
        fasta_gz = self.repo_root / "data" / "curated" / "proteomes_v4_cache" / "human_swissprot_up000005640.fasta.gz"
        rng = np.random.default_rng(seed)
        bg_peps: list[str] = []
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        if fasta_gz.exists():
            seqs: list[str] = []
            buf: list[str] = []
            with gzip.open(fasta_gz, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith(">"):
                        if buf:
                            s = "".join(buf)
                            if len(s) >= 20:
                                seqs.append(s)
                            buf = []
                    else:
                        buf.append(line.strip().upper())
            if buf:
                s = "".join(buf)
                if len(s) >= 20:
                    seqs.append(s)
            seen_p: set[str] = set()
            tries = 0
            while len(bg_peps) < n_bg_peptides and seqs and tries < n_bg_peptides * 20:
                tries += 1
                prot = seqs[int(rng.integers(0, len(seqs)))]
                pos = int(rng.integers(0, len(prot) - 9))
                sub = prot[pos : pos + 9]
                if sub not in seen_p and set(sub).issubset(valid_aa):
                    seen_p.add(sub)
                    bg_peps.append(sub)
        else:
            alphabet = list("ACDEFGHIKLMNPQRSTVWY")
            bg_peps = ["".join(rng.choice(alphabet, size=9)) for _ in range(n_bg_peptides)]

        pairs = [(p, al) for al in need for p in bg_peps]
        bg_res = self._run_wsl_gpu_batch(pairs)
        for al in need:
            lgs = [bg_res[(p, al)]["bigmhc_el_logit"] for p in bg_peps if (p, al) in bg_res]
            if len(lgs) >= 20:
                arr = np.asarray(lgs, dtype=np.float64)
                med = float(np.median(arr))
                iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
                p95 = float(np.percentile(arr, 95))
                self._allele_bg[al] = {
                    "logit_med": round(med, 5),
                    "logit_iqr": round(max(0.25, iqr), 5),
                    "logit_mean": round(float(np.mean(arr)), 5),
                    "logit_std": round(max(0.25, float(np.std(arr))), 5),
                    "logit_p95": round(p95, 5),
                }
        self._save_allele_bg()
        return self._allele_bg

    def build_feature_table(
        self,
        peptides: list[str],
        alleles: list[str],
        wt_peptides: list[str | None] | None = None,
        use_gpu: bool = True,
    ) -> pd.DataFrame:
        """Build full BigMHC-EL feature table: calibrated logit z-score + 30-dim attention + MT-vs-WT deltas."""
        n = len(peptides)
        wt_list = list(wt_peptides) if wt_peptides is not None else [None] * n
        all_pairs: list[tuple[str, str]] = []
        for p, a, wt in zip(peptides, alleles, wt_list):
            if p and a:
                all_pairs.append((p.strip().upper(), a.strip()))
            if wt and isinstance(wt, str) and wt.strip() and a:
                all_pairs.append((wt.strip().upper(), a.strip()))

        emb_map = self.extract_batch(all_pairs, use_gpu=use_gpu)
        if use_gpu and emb_map:
            self.ensure_allele_background(list(set(alleles)))

        rows: list[dict[str, float]] = []
        for p, a, wt in zip(peptides, alleles, wt_list):
            pu = str(p or "").strip().upper()
            al = str(a or "").strip()
            e = emb_map.get((pu, al))
            rec: dict[str, float] = {}
            if e is not None:
                rec["has_bigmhc_el_embed"] = 1.0
                for c in ALL_EMBED_COLS:
                    rec[c] = float(e.get(c, 0.0))
                bg = self._allele_bg.get(al)
                if bg:
                    z_raw = (rec["bigmhc_el_logit"] - float(bg["logit_med"])) / max(0.25, float(bg["logit_iqr"]))
                    rec["bigmhc_el_logit_allele_z"] = round(max(-6.0, min(10.0, z_raw)), 5)
                    rec["bigmhc_el_logit_vs_p95"] = round(rec["bigmhc_el_logit"] - float(bg["logit_p95"]), 5)
                else:
                    rec["bigmhc_el_logit_allele_z"] = 0.0
                    rec["bigmhc_el_logit_vs_p95"] = 0.0
            else:
                rec["has_bigmhc_el_embed"] = 0.0
                for c in ALL_EMBED_COLS:
                    rec[c] = 0.0
                rec["bigmhc_el_logit_allele_z"] = 0.0
                rec["bigmhc_el_logit_vs_p95"] = 0.0

            # MT-vs-WT groove attention perturbation (for cancer neoantigens!)
            wt_u = str(wt or "").strip().upper() if (wt and isinstance(wt, str)) else ""
            e_wt = emb_map.get((wt_u, al)) if (wt_u and wt_u != pu) else None
            if e is not None and e_wt is not None:
                v_mt = np.array([float(e[c]) for c in ATT_COLS], dtype=np.float64)
                v_wt = np.array([float(e_wt[c]) for c in ATT_COLS], dtype=np.float64)
                diff = v_mt - v_wt
                n_mt = float(np.linalg.norm(v_mt))
                n_wt = float(np.linalg.norm(v_wt))
                cos = float(np.dot(v_mt, v_wt) / (n_mt * n_wt)) if (n_mt > 1e-8 and n_wt > 1e-8) else 1.0
                rec["delta_bigmhc_el_logit"] = round(float(e["bigmhc_el_logit"]) - float(e_wt["bigmhc_el_logit"]), 5)
                rec["delta_bigmhc_att_l2"] = round(float(np.linalg.norm(diff)), 5)
                rec["delta_bigmhc_att_cosine_dist"] = round(max(0.0, min(2.0, 1.0 - cos)), 5)
                rec["delta_bigmhc_att_max_abs"] = round(float(np.max(np.abs(diff))), 5)
            else:
                rec["delta_bigmhc_el_logit"] = 0.0
                rec["delta_bigmhc_att_l2"] = 0.0
                rec["delta_bigmhc_att_cosine_dist"] = 0.0
                rec["delta_bigmhc_att_max_abs"] = 0.0
            rows.append(rec)
        return pd.DataFrame(rows)
