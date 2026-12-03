"""Disk-cached GPU Residue-Level ESM-2 35M Embedder for Peptides, Native Flank Windows, WT Pairs & MHC Grooves (`v7.0`).

Extracts frozen 480-dim per-residue evolutionary/structural representations via WSL2 CUDA (`RTX 2000 Ada`),
storing them compactly as `float16` arrays in a persistent `.npz` cache so repeated runs load in milliseconds.
Also computes exact MT-vs-WT evolutionary structural perturbation features (`esm2_mt_wt_l2`,
`esm2_mt_wt_cos_dist`, `esm2_mut_site_l2`, `esm2_tcr_face_shift_l2`) for cancer neoantigens!
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ESM2_DIM = 480


def _win_to_wsl(p: Path) -> str:
    ap = p.resolve()
    if os.name == "nt" and ap.drive:
        return "/mnt/" + ap.drive[0].lower() + ap.as_posix()[2:]
    return ap.as_posix()


class ESM2GPUResidueEmbedder:
    """Persistent disk-cached native/WSL2 GPU+CPU extractor for residue-level ESM-2 35M (`L x 480`, float16)."""

    def __init__(
        self,
        cache_path: str | Path | None = None,
        wsl_distro: str | None = None,
        wsl_python: str | None = None,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        self.repo_root = repo_root
        self.wsl_script = repo_root / "data" / "scripts" / "wsl_extract_esm2_residue_embeddings.py"
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else repo_root / "outputs" / "benchmark_v7" / "esm2_embed_cache" / "esm2_35m_residues.npz"
        )
        from tcell_approach.adapters.base import SubprocessRunner

        self.wsl_distro = wsl_distro or os.environ.get("TCELL_WSL_DISTRO", "Ubuntu-24.04")
        raw_py = wsl_python or os.environ.get(
            "TCELL_WSL_PYTHON",
            "$HOME/miniconda3/envs/deepseek/bin/python" if os.name == "nt" else sys.executable,
        )
        self.wsl_python = SubprocessRunner(wsl_distro=self.wsl_distro).resolve_path(raw_py)
        self._cache: dict[str, np.ndarray] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                with np.load(self.cache_path, allow_pickle=False) as zf:
                    self._cache = {k: zf[k].astype(np.float16, copy=False) for k in zf.files}
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        if not self._cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.cache_path, **self._cache)

    @staticmethod
    def make_key(seq: str, flank_n: str = "", flank_c: str = "") -> str:
        s = str(seq or "").strip().upper()
        fn = str(flank_n or "").strip().upper()[-6:]
        fc = str(flank_c or "").strip().upper()[:6]
        if fn or fc:
            return f"{fn}|{s}|{fc}"
        return s

    def extract_batch(
        self,
        requests: list[tuple[str, str, str]],  # list of (seq, flank_n, flank_c)
        use_gpu: bool = True,
    ) -> dict[str, np.ndarray]:
        """Extract or fetch `(L, 480)` float16 residue embeddings for each `(seq, flank_n, flank_c)` request."""
        missing_rows: list[dict[str, Any]] = []
        seen_miss: set[str] = set()
        req_keys: list[str] = []

        for seq, fn, fc in requests:
            s = str(seq or "").strip().upper()
            fn_u = str(fn or "").strip().upper()[-6:]
            fc_u = str(fc or "").strip().upper()[:6]
            key = self.make_key(s, fn_u, fc_u)
            req_keys.append(key)
            if key not in self._cache and key not in seen_miss and s:
                seen_miss.add(key)
                full_seq = f"{fn_u}{s}{fc_u}"
                missing_rows.append(
                    {
                        "key": key,
                        "seq": full_seq,
                        "slice_start": len(fn_u),
                        "slice_len": len(s),
                    }
                )

        if missing_rows and use_gpu:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                in_tsv = td_p / "esm_in.tsv"
                out_npz = td_p / "esm_out.npz"
                pd.DataFrame(missing_rows).to_csv(in_tsv, sep="\t", index=False)
                cmd = [
                    "wsl",
                    "-d",
                    self.wsl_distro,
                    "-e",
                    self.wsl_python,
                    _win_to_wsl(self.wsl_script),
                    "--input",
                    _win_to_wsl(in_tsv),
                    "--output",
                    _win_to_wsl(out_npz),
                    "--device",
                    "auto",
                ]
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
                if cp.returncode == 0 and out_npz.exists():
                    with np.load(out_npz, allow_pickle=False) as zf:
                        for k in zf.files:
                            self._cache[k] = zf[k].astype(np.float16, copy=False)
                    self._save_cache()

        return {k: self._cache[k] for k in set(req_keys) if k in self._cache}

    @staticmethod
    def compute_mt_wt_perturbation(
        h_mt: np.ndarray | None,
        h_wt: np.ndarray | None,
        mt_seq: str,
        wt_seq: str | None,
    ) -> dict[str, float]:
        """Compute evolutionary/structural ESM-2 perturbation scalars between mutant neoantigen and WT."""
        zero = {
            "esm2_has_wt_pair": 0.0,
            "esm2_mt_wt_l2": 0.0,
            "esm2_mt_wt_cos_dist": 0.0,
            "esm2_mut_site_l2": 0.0,
            "esm2_tcr_face_shift_l2": 0.0,
        }
        if h_mt is None or h_wt is None or not wt_seq:
            return zero
        m_u = str(mt_seq).strip().upper()
        w_u = str(wt_seq).strip().upper()
        if m_u == w_u or h_mt.shape != h_wt.shape or h_mt.ndim != 2 or h_mt.shape[0] < 4:
            return zero

        a = h_mt.astype(np.float32)
        b = h_wt.astype(np.float32)
        diff = a - b
        # Mean pooled cosine distance & L2
        ma = a.mean(axis=0)
        mb = b.mean(axis=0)
        na = float(np.linalg.norm(ma))
        nb = float(np.linalg.norm(mb))
        cos_d = max(0.0, min(2.0, 1.0 - float(np.dot(ma, mb) / (na * nb)))) if (na > 1e-8 and nb > 1e-8) else 0.0
        mean_l2 = float(np.linalg.norm(ma - mb))

        # Exact mutation-site shift & TCR-facing bulge shift (indices 3 .. L-2 for Class I)
        per_pos_l2 = np.linalg.norm(diff, axis=1)
        mut_idxs = [i for i, (ca, cb) in enumerate(zip(m_u, w_u)) if ca != cb and i < len(per_pos_l2)]
        mut_l2 = float(np.mean(per_pos_l2[mut_idxs])) if mut_idxs else float(np.max(per_pos_l2))
        tcr_slice = per_pos_l2[3 : max(4, len(per_pos_l2) - 1)]
        tcr_l2 = float(np.mean(tcr_slice)) if len(tcr_slice) else mean_l2

        return {
            "esm2_has_wt_pair": 1.0,
            "esm2_mt_wt_l2": round(mean_l2, 5),
            "esm2_mt_wt_cos_dist": round(cos_d, 5),
            "esm2_mut_site_l2": round(mut_l2, 5),
            "esm2_tcr_face_shift_l2": round(tcr_l2, 5),
        }
