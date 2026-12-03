"""Windows/CPU-safe Client & Tensor Packer for v7.0 GPU `PMHCTCRCrossAttentionNet` (`ESM-2 35M x 34-aa MHC Groove`).

Handles:
  1. Extracting/fetching cached residue-level `ESM-2 35M` embeddings `(L, 480)` for peptides (with optional
     native protein flanks), reconstructed WT pairs (computing exact `Delta_h_ESM2` structural perturbation!),
     and exact 34-aa IMGT/DTU MHC-I / MHC-II groove pseudosequences.
  2. Packing compact `.npz` inputs (`pep_esm`, `pep_roles`, `pep_mask`, `mhc_bank`, `mhc_idx`, `x_anchor`, `x_phys`)
     respecting CD8+ anchor/TCR-bulge/mutation roles and CD4+ 13-pos aligned register `[P-2..P11]` (incl. inverted DP!).
  3. Invoking WSL2 CUDA (`RTX 2000 Ada`) training & inference via `data/scripts/wsl_pmhc_crossattn_v7.py`.
  4. Applying rank-preserving Bayes prior-shift calibration (`apply_bayes_prior_shift`) + epistemic uncertainty.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tcell_approach.adapters.esm2_embeddings import ESM2_DIM, ESM2GPUResidueEmbedder
from tcell_approach.models.mechanistic import apply_bayes_prior_shift, resolve_target_prior_prevalence
from tcell_approach.provenance.mhc_pseudoseq import (
    build_cd4_aligned_13mer_window,
    build_cd8_structural_roles,
    get_mhc_groove_pseudosequence,
)

# Canonical anchor & biophysical feature lists for v7.0 neural ensembles (exact pred.features + GPU keys!)
V7_CD8_ANCHOR_COLS: list[str] = [
    "pres_log_score",
    "bigmhc_el_logit_allele_z",
    "log_t_half",
    "cd8_bulge_score",
    "koncz_score",
    "dai_escape_score",
]

V7_CD8_PHYS_COLS: list[str] = [
    "pres_log_score",
    "rank_el",
    "rank_ba",
    "p_presentation",
    "cd8_stability_score",
    "log_t_half",
    "t_half_allele_z_unclipped",
    "delta_el_ba",
    "proteasome_cleavage",
    "internal_cleavage_survival",
    "tap_transport",
    "erap1_trimming",
    "erap2_trimming_risk",
    "bulge_length",
    "tcr_aromatic_frac",
    "tcr_mean_bulk",
    "tcr_apex_bulk",
    "tcr_mean_aromaticity",
    "tcr_net_charge",
    "tcr_abs_charge_density",
    "tcr_proline_rigidity",
    "tcr_has_free_cys",
    "tcr_rel_hydro_delta",
    "bulge_entropic_factor",
    "cd8_bulge_score",
    "koncz_score",
    "foreignness",
    "dai_log10",
    "dai_ba_log10",
    "dai_escape_score",
    "is_anchor_mutation",
    "is_tcr_facing_mutation",
    "tcr_delta_phys",
    "self_tcr_similarity",
    "shannon_entropy",
    "bigmhc_el_logit",
    "bigmhc_el_logit_allele_z",
    "bigmhc_el_logit_std",
    "bigmhc_att_l2",
    "bigmhc_att_max",
    "bigmhc_att_entropy",
    "delta_bigmhc_el_logit",
    "delta_bigmhc_att_l2",
    "delta_bigmhc_att_cosine_dist",
    "esm2_has_wt_pair",
    "esm2_mt_wt_l2",
    "esm2_mt_wt_cos_dist",
    "esm2_mut_site_l2",
    "esm2_tcr_face_shift_l2",
]

V7_CD4_ANCHOR_COLS: list[str] = [
    "pres_joint_logit",
    "p_presentation_ba_only",
    "eta_post_mechanistic",
    "cd4_dm_stability_score",
    "cd4_register_pfr_score",
    "prom_24locus_ba_score",
]

V7_CD4_PHYS_COLS: list[str] = [
    "pres_joint_logit",
    "p_presentation",
    "p_presentation_el_only",
    "p_presentation_ba_only",
    "rank_el",
    "rank_ba",
    "ba_thermodynamic_stability",
    "ba_el_joint_stability",
    "ba_rescue_excess",
    "cd4_dm_stability_score",
    "p1_pocket_fit",
    "pocket_cooperativity_4p",
    "mj_pocket_energy",
    "nt_hbond_integrity",
    "core_rel",
    "register_entropy_norm",
    "register_margin_12",
    "pfr_n_len",
    "pfr_c_len",
    "c_pfr_net_charge",
    "n_pfr_net_charge",
    "pro_exopeptidase_protection",
    "cd4_tcr5_aromaticity",
    "cd4_tcr5_bulk",
    "cd4_tcr5_hydro",
    "cd4_tcr5_net_charge",
    "cd4_tcr_pi_propensity",
    "cd4_tcr_vs_anchor_hydro_delta",
    "cd4_register_pfr_score",
    "is_inverted_binding",
    "cd4_apl_3d_score",
    "gilt_disulfide_barrier",
    "free_cys_redox_risk",
    "eco_self_deletion",
    "eco_ttreg_risk",
    "eco_ptreg_commensal",
    "eco_het_memory_nonself",
    "eco_tonic_neighbor_density",
    "human_3mer_rarity",
    "treg_risk",
    "janus_human_degeneracy",
    "self_tcr_similarity",
    "prom_7allele_score",
    "prom_core_concordance",
    "prom_24locus_el_score",
    "prom_24locus_ba_score",
    "prom_24locus_joint_score",
    "prom_24locus_v7_ba_primary",
    "prom_dr_score",
    "prom_dp_score",
    "prom_dq_score",
    "prom_n_loci_bound",
    "prom_24locus_entropy",
    "prom_24locus_core_posterior",
    "dual_backbone_core_agree",
    "shannon_entropy",
    "esm2_has_wt_pair",
    "esm2_mt_wt_l2",
    "esm2_mt_wt_cos_dist",
]


def _win_to_wsl(p: Path) -> str:
    ap = p.resolve()
    return "/mnt/" + ap.drive[0].lower() + ap.as_posix()[2:]


def _extract_numeric_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    n = len(df)
    mat = np.zeros((n, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
            mat[:, j] = np.where(np.isfinite(vals), vals, 0.0)
    return mat


class V7CrossAttentionClient:
    """Packs pMHC-ESM2 tensors & dispatches training / inference to WSL2 RTX 2000 Ada."""

    def __init__(
        self,
        esm2_embedder: ESM2GPUResidueEmbedder | None = None,
        wsl_distro: str = "Ubuntu-24.04",
        wsl_python: str = "$HOME/miniconda3/envs/deepseek/bin/python",
    ) -> None:
        self.repo_root = Path(__file__).resolve().parents[3]
        self.wsl_script = self.repo_root / "data" / "scripts" / "wsl_pmhc_crossattn_v7.py"
        self.embedder = esm2_embedder or ESM2GPUResidueEmbedder()
        from tcell_approach.adapters.base import SubprocessRunner

        self.wsl_distro = wsl_distro
        self.wsl_python = SubprocessRunner(wsl_distro=self.wsl_distro).resolve_path(wsl_python)

    def pack_tensors(
        self,
        df: pd.DataFrame,
        track: str,
        anchor_cols: list[str],
        phys_cols: list[str],
        use_gpu_esm2: bool = True,
    ) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
        """Build `.npz`-ready arrays (`pep_esm`, `pep_roles`, `pep_mask`, `mhc_bank`, `mhc_idx`, `x_anchor`, `x_phys`).

        Also enriches a copy of `df` with exact `esm2_mt_wt_*` perturbation scalars when `wt_peptide` exists!
        """
        tr = track.lower()
        work = df.copy().reset_index(drop=True)
        n = len(work)

        # 1. Gather unique peptide, WT-peptide, and 34-aa MHC groove embedding requests
        reqs: list[tuple[str, str, str]] = []
        pep_keys: list[str] = []
        wt_keys: list[str | None] = []
        mhc_seqs: list[str] = []

        flank_n_col = work["flank_n"].fillna("").astype(str).tolist() if "flank_n" in work.columns else [""] * n
        flank_c_col = work["flank_c"].fillna("").astype(str).tolist() if "flank_c" in work.columns else [""] * n
        wt_col = work["wt_peptide"].fillna("").astype(str).tolist() if "wt_peptide" in work.columns else [""] * n
        peps = work["peptide"].fillna("").astype(str).str.strip().str.upper().tolist()
        alleles = (
            work["canonical_allele"].fillna("").astype(str).tolist()
            if "canonical_allele" in work.columns
            else work["allele"].fillna("").astype(str).tolist()
        )

        for pep, fn, fc, wt, al in zip(peps, flank_n_col, flank_c_col, wt_col, alleles):
            k_p = self.embedder.make_key(pep, fn, fc)
            pep_keys.append(k_p)
            reqs.append((pep, fn, fc))

            wt_u = wt.strip().upper()
            if wt_u and wt_u != pep and wt_u.isalpha():
                k_w = self.embedder.make_key(wt_u, fn, fc)
                wt_keys.append(k_w)
                reqs.append((wt_u, fn, fc))
            else:
                wt_keys.append(None)

            g_seq = get_mhc_groove_pseudosequence(al, track=tr)
            mhc_seqs.append(g_seq)
            reqs.append((g_seq, "", ""))

        emb_map = self.embedder.extract_batch(reqs, use_gpu=use_gpu_esm2)

        # 2. Build compact MHC groove bank (U_unique, 34, 480)
        uniq_mhc = sorted(set(mhc_seqs))
        mhc_to_idx = {s: i for i, s in enumerate(uniq_mhc)}
        mhc_bank = np.zeros((len(uniq_mhc), 34, ESM2_DIM), dtype=np.float16)
        for s, idx_u in mhc_to_idx.items():
            arr = emb_map.get(self.embedder.make_key(s, "", ""))
            if arr is not None and arr.ndim == 2:
                L_m = min(34, arr.shape[0])
                mhc_bank[idx_u, :L_m, :] = arr[:L_m, :ESM2_DIM]
        mhc_idx = np.asarray([mhc_to_idx[s] for s in mhc_seqs], dtype=np.int32)

        # 3. Build peptide tensors (N, 13, 480) + structural roles + MT-vs-WT ESM-2 scalars
        pep_esm = np.zeros((n, 13, ESM2_DIM), dtype=np.float16)
        pep_roles = np.zeros((n, 13), dtype=np.int64)
        pep_mask = np.zeros((n, 13), dtype=np.float32)

        core_starts = (
            pd.to_numeric(work["core_start_idx"], errors="coerce").fillna(0).astype(int).tolist()
            if "core_start_idx" in work.columns
            else [0] * n
        )
        inv_flags = (
            pd.to_numeric(work["is_inverted_binding"], errors="coerce").fillna(0).astype(float).tolist()
            if "is_inverted_binding" in work.columns
            else [0.0] * n
        )

        mt_wt_rows: list[dict[str, float]] = []
        for i in range(n):
            pep = peps[i]
            wt_u = wt_col[i].strip().upper()
            h_p = emb_map.get(pep_keys[i])
            h_w = emb_map.get(wt_keys[i]) if wt_keys[i] else None
            mt_wt_rows.append(self.embedder.compute_mt_wt_perturbation(h_p, h_w, pep, wt_u if wt_u else None))

            if tr == "cd8":
                roles, mask = build_cd8_structural_roles(pep, wt_peptide=wt_u if wt_u else None, max_len=13)
                pep_roles[i] = roles
                pep_mask[i] = mask
                if h_p is not None and h_p.ndim == 2:
                    L_c = min(13, h_p.shape[0])
                    pep_esm[i, :L_c, :] = h_p[:L_c, :ESM2_DIM]
            else:
                ori = -1 if inv_flags[i] > 0.5 else 1
                src_idxs, roles, mask = build_cd4_aligned_13mer_window(pep, core_start_idx=core_starts[i], orientation=ori)
                pep_roles[i] = roles
                pep_mask[i] = mask
                if h_p is not None and h_p.ndim == 2:
                    for slot, s_idx in enumerate(src_idxs):
                        if 0 <= s_idx < h_p.shape[0]:
                            pep_esm[i, slot, :] = h_p[s_idx, :ESM2_DIM]

        mt_wt_df = pd.DataFrame(mt_wt_rows)
        for col in mt_wt_df.columns:
            work[col] = mt_wt_df[col].to_numpy(dtype=np.float32)

        x_anchor = _extract_numeric_matrix(work, anchor_cols)
        x_phys = _extract_numeric_matrix(work, phys_cols)

        pack = {
            "pep_esm": pep_esm,
            "pep_roles": pep_roles,
            "pep_mask": pep_mask,
            "mhc_bank": mhc_bank,
            "mhc_idx": mhc_idx,
            "x_anchor": x_anchor,
            "x_phys": x_phys,
        }
        return pack, work

    def train_ensemble(
        self,
        df: pd.DataFrame,
        track: str,
        output_model_path: str | Path,
        y_bin: np.ndarray,
        y_target: np.ndarray,
        sample_weight: np.ndarray,
        stratum_id: np.ndarray,
        allele_id: np.ndarray,
        fold_id: np.ndarray,
        anchor_cols: list[str] | None = None,
        phys_cols: list[str] | None = None,
        x_nuisance: np.ndarray | None = None,
        arch_mode: str = "crossattn_full",
        epochs: int = 45,
        patience: int = 10,
        lr: float = 1.5e-3,
        weight_decay: float = 2e-2,
        dropout: float = 0.30,
        residual_cap: float = 1.75,
        batch_size: int = 160,
        w_pair: float = 0.55,
        w_allele_pair: float = 0.15,
        w_bb: float = 0.45,
        w_reg: float = 0.025,
        seed: int = 42,
        summary_json: str | Path | None = None,
        oof_npz: str | Path | None = None,
    ) -> dict[str, Any]:
        """Pack tensors, launch WSL2 RTX 2000 Ada training, and save model + `.meta.json` sidecar."""
        tr = track.lower()
        anc_c = list(anchor_cols or (V7_CD8_ANCHOR_COLS if tr == "cd8" else V7_CD4_ANCHOR_COLS))
        phy_c = list(phys_cols or (V7_CD8_PHYS_COLS if tr == "cd8" else V7_CD4_PHYS_COLS))

        pack, _ = self.pack_tensors(df, track=tr, anchor_cols=anc_c, phys_cols=phy_c, use_gpu_esm2=True)
        pack["y_bin"] = np.asarray(y_bin, dtype=np.float32)
        pack["y_target"] = np.asarray(y_target, dtype=np.float32)
        pack["sample_weight"] = np.asarray(sample_weight, dtype=np.float32)
        pack["stratum_id"] = np.asarray(stratum_id, dtype=np.int32)
        pack["allele_id"] = np.asarray(allele_id, dtype=np.int32)
        pack["fold_id"] = np.asarray(fold_id, dtype=np.int32)
        if x_nuisance is not None and x_nuisance.size > 0:
            pack["x_nuisance"] = np.asarray(x_nuisance, dtype=np.float32)

        out_pt = Path(output_model_path).resolve()
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        meta_path = out_pt.with_suffix(".meta.json")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_npz = td_p / "train_pack.npz"
            np.savez(in_npz, **pack)
            sum_p = Path(summary_json).resolve() if summary_json else (td_p / "summary.json")

            cmd = [
                "wsl", "-d", self.wsl_distro, "-e", self.wsl_python,
                _win_to_wsl(self.wsl_script), "train",
                "--input", _win_to_wsl(in_npz),
                "--output", _win_to_wsl(out_pt),
                "--summary-json", _win_to_wsl(sum_p),
                "--arch-mode", str(arch_mode),
                "--epochs", str(epochs),
                "--patience", str(patience),
                "--lr", str(lr),
                "--weight-decay", str(weight_decay),
                "--dropout", str(dropout),
                "--residual-cap", str(residual_cap),
                "--batch-size", str(batch_size),
                "--w-pair", str(w_pair),
                "--w-allele-pair", str(w_allele_pair),
                "--w-bb", str(w_bb),
                "--w-reg", str(w_reg),
                "--seed", str(seed),
            ]
            if oof_npz:
                oof_p = Path(oof_npz).resolve()
                oof_p.parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--oof-npz", _win_to_wsl(oof_p)])

            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
            if cp.returncode != 0:
                raise RuntimeError(
                    f"WSL2 v7 training failed (rc={cp.returncode}):\nSTDOUT: {cp.stdout[-1500:]}\nSTDERR: {cp.stderr[-1500:]}"
                )
            summary = json.loads(sum_p.read_text(encoding="utf-8"))

        meta = {
            "track": tr,
            "arch_mode": arch_mode,
            "anchor_cols": anc_c,
            "phys_cols": phy_c,
            "pi_dev": float(summary["pi_dev"]),
            "oof_wintra_auroc": float(summary["oof_wintra_auroc"]),
            "oof_pooled_auroc": float(summary["oof_pooled_auroc"]),
            "n_params_per_fold": int(summary["n_params_per_fold"]),
            "model_pt": out_pt.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return summary

    def predict_ensemble(
        self,
        df: pd.DataFrame,
        model_path: str | Path,
        track: str | None = None,
        regime: str = "viral",
        calibration_prior_mode: str = "auto",
        target_prevalence: float | None = None,
        return_attn: bool = False,
        use_gpu_esm2: bool = True,
    ) -> dict[str, Any]:
        """Run frozen 5-fold v7 GPU Cross-Attention inference + Bayes prior-shift calibration."""
        pt_path = Path(model_path).resolve()
        meta_path = pt_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing v7 model metadata sidecar: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tr = (track or meta["track"]).lower()
        anc_c = list(meta["anchor_cols"])
        phy_c = list(meta["phys_cols"])

        pack, enriched_df = self.pack_tensors(df, track=tr, anchor_cols=anc_c, phys_cols=phy_c, use_gpu_esm2=use_gpu_esm2)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_npz = td_p / "infer_pack.npz"
            out_npz = td_p / "infer_out.npz"
            np.savez(in_npz, **pack)
            cmd = [
                "wsl", "-d", self.wsl_distro, "-e", self.wsl_python,
                _win_to_wsl(self.wsl_script), "infer",
                "--model", _win_to_wsl(pt_path),
                "--input", _win_to_wsl(in_npz),
                "--output", _win_to_wsl(out_npz),
                "--device", "auto",
            ]
            if return_attn:
                cmd.append("--return-attn")
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
            if cp.returncode != 0 or not out_npz.exists():
                raise RuntimeError(
                    f"WSL2 v7 inference failed (rc={cp.returncode}):\nSTDOUT: {cp.stdout[-1500:]}\nSTDERR: {cp.stderr[-1500:]}"
                )
            with np.load(out_npz, allow_pickle=False) as zf:
                out_data = {k: zf[k].copy() for k in zf.files}

        pi_dev = float(meta.get("pi_dev", 0.50))
        pi_tgt = resolve_target_prior_prevalence(
            regime=regime,
            calibration_prior_mode=calibration_prior_mode,
            explicit_target_prevalence=target_prevalence,
            pi_dev=pi_dev,
        )
        prob_dev = out_data["prob_mean"].astype(np.float64)
        prob_cal = np.asarray(apply_bayes_prior_shift(prob_dev, pi_dev=pi_dev, pi_target=pi_tgt), dtype=np.float64)

        result: dict[str, Any] = {
            "prob_mean": prob_cal,
            "prob_dev": prob_dev,
            "prob_std": out_data["prob_std"].astype(np.float64),
            "raw_rank_z": out_data["raw_rank_z"].astype(np.float64),
            "raw_rank_z_std": out_data["raw_rank_z_std"].astype(np.float64),
            "anchor_mean": out_data["anchor_mean"].astype(np.float64),
            "delta_neural_mean": out_data["delta_neural_mean"].astype(np.float64),
            "pi_dev": pi_dev,
            "pi_target": float(pi_tgt),
            "enriched_df": enriched_df,
        }
        if "attn_weights" in out_data:
            result["attn_weights"] = out_data["attn_weights"]
        return result
