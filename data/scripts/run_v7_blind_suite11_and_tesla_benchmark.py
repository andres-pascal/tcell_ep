"""Single-Shot Blind Verification of v7.0 on Sealed Virgin Lockbox Suite 11 (11A-11D) + Clinical TESLA 3B + Retrospective Suite 10.

STRICT ANTI-FALLACY PROTOCOL:
1. Cryptographically verifies SHA-256 hashes of all 4 Suite 11 `.tsv.gz` files against
   `data/benchmark_h2h/lockbox_v7/lockbox_v7_suite11_manifest.json` BEFORE reading labels.
2. Uses ONLY frozen `v7.0` GPU Cross-Attention ensembles trained strictly on `DEV <= 2023`
   (`data/benchmark_h2h/models_v7/{cd8,cd4}_pmhc_crossattn_v7_le2023.pt`). ZERO post-hoc fitting or tuning!
3. Compares `v7.0 Fase I (BA-Primary)` & `v7.0 Full GPU Cross-Attention` head-to-head against frozen `v6.0`
   baselines archived BEFORE any v7.0 edits (`outputs/benchmark_v7/suite11_frozen_v6_baselines/`) and external SOTA.
4. Clearly segregates [VIRGIN SUITE 11], [CLINICAL TESLA 3B + TOP-20 PANDORA 3D ANM], and [RETROSPECTIVE SUITE 10].
"""

from __future__ import annotations
import os

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.adapters.base import SubprocessRunner  # noqa: E402
from tcell_approach.evaluation.hard_negatives import sample_symmetric_joint_hard_negatives  # noqa: E402
from tcell_approach.evaluation.head_to_head import delong_paired_test, expected_calibration_error  # noqa: E402
from tcell_approach.evaluation.metrics import continuous_donor_rk_metrics, weighted_intra_stratum_auroc  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.structure3d import AnisotropicNetworkModelCPU, PandoraCPUAdapter  # noqa: E402
from tcell_approach.tolerance import (  # noqa: E402
    SelfToleranceIndex,
    get_default_wt_reconstructor,
    load_real_or_default_self_peptidome,
)
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace  # noqa: E402

LOCKBOX_V7 = ROOT / "data" / "benchmark_h2h" / "lockbox_v7"
FROZEN_V6_DIR = ROOT / "outputs" / "benchmark_v7" / "suite11_frozen_v6_baselines"
LOCKBOX_V6 = ROOT / "data" / "benchmark_h2h" / "lockbox_v6"
MODELS_V7 = ROOT / "data" / "benchmark_h2h" / "models_v7"
OUT_V7 = ROOT / "outputs" / "benchmark_v7"
OUT_V7.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    m = np.isfinite(y) & np.isfinite(s)
    if int(np.sum(m)) < 4 or len(set(y[m].astype(int).tolist())) < 2:
        return None
    return round(float(roc_auc_score(y[m].astype(int), s[m])), 4)


def _rank_to_score(rk: np.ndarray) -> np.ndarray:
    arr = np.asarray(rk, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    m = np.isfinite(arr)
    out[m] = -np.log10(np.maximum(1e-4, arr[m]))
    return out


def _parse_regime(val: Any, default: RegimeType = RegimeType.VIRAL) -> RegimeType:
    s = str(val or "").strip().lower()
    if s in {"viral", "bacterial", "fungal", "parasitic", "cancer", "autoimmune"}:
        return RegimeType(s)
    return default


def _run_bigmhc_im_external(peptides: list[str], alleles: list[str]) -> np.ndarray:
    pairs = [(str(p).strip().upper(), str(a).strip()) for p, a in zip(peptides, alleles)]
    uniq = sorted({k for k in pairs if 8 <= len(k[0]) <= 15})
    out = np.full(len(pairs), np.nan, dtype=np.float64)
    if not uniq:
        return out
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_csv = td_p / "in.csv"
            out_csv = td_p / "out.csv"
            pd.DataFrame(uniq, columns=["pep", "mhc"]).to_csv(in_csv, index=False)
            w_in = "/mnt/" + in_csv.drive[0].lower() + in_csv.as_posix()[2:]
            w_out = "/mnt/" + out_csv.drive[0].lower() + out_csv.as_posix()[2:]
            cmd = [
                "wsl", "-d", "Ubuntu-24.04", "-e",
                os.environ.get("TCELL_WSL_PYTHON", "$HOME/miniconda3/envs/tcell_bench/bin/python"),
                os.environ.get("TCELL_BIGMHC_PREDICT", "$HOME/tcell_tools/benchmarks/bigmhc/src/predict.py"),
                "-i", w_in, "-o", w_out, "-m", "im", "-p", "0", "-a", "1", "-d", "cpu",
            ]
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            if cp.returncode == 0 and out_csv.exists():
                res_df = pd.read_csv(out_csv)
                sc_col = [c for c in res_df.columns if "BigMHC" in c or "im" in c.lower()][-1]
                mp = {(str(r["pep"]).upper(), str(r["mhc"])): float(r[sc_col]) for r in res_df.to_dict(orient="records")}
                for i, k in enumerate(pairs):
                    if k in mp:
                        out[i] = mp[k]
    except Exception:
        pass
    return out


def _eval_predictor_table(
    df: pd.DataFrame,
    scores_dict: dict[str, np.ndarray],
    group_cols: list[str],
    rank_el_col: str | None = "rank_el",
    rank_ba_col: str | None = "rank_ba",
    prob_keys: set[str] | None = None,
    ref_key: str | None = None,
    has_donor_rk: bool = False,
) -> dict[str, dict[str, Any]]:
    y = df["label"].to_numpy(dtype=int)
    prob_set = prob_keys or set()
    rk_el = df[rank_el_col].to_numpy(dtype=float) if (rank_el_col and rank_el_col in df.columns) else None
    rk_ba = df[rank_ba_col].to_numpy(dtype=float) if (rank_ba_col and rank_ba_col in df.columns) else None

    hn_base = None
    if rk_el is not None and "canonical_allele" in df.columns:
        hn_df_in = pd.DataFrame(
            {
                "peptide": df["peptide"].astype(str),
                "canonical_allele": df["canonical_allele"].astype(str),
                "label": y,
                "rank_el": rk_el,
                "rank_ba": rk_ba if rk_ba is not None else rk_el,
                "_orig_idx": np.arange(len(df)),
            }
        )
        hn_base = sample_symmetric_joint_hard_negatives(hn_df_in, caliper_log10_joint=0.35, seed=42)

    r_arr = pd.to_numeric(df["n_subjects_positive"], errors="coerce").to_numpy(dtype=float) if "n_subjects_positive" in df.columns else None
    k_arr = pd.to_numeric(df["n_subjects_tested"], errors="coerce").to_numpy(dtype=float) if "n_subjects_tested" in df.columns else None

    ref_s = scores_dict.get(ref_key) if ref_key else None
    results: dict[str, dict[str, Any]] = {}
    for name, s in scores_dict.items():
        s_arr = np.asarray(s, dtype=np.float64)
        pooled = _safe_auc(y, s_arr)
        df_ev = df.copy()
        df_ev["_sc"] = s_arr
        ist = weighted_intra_stratum_auroc(df_ev, score_col="_sc", group_cols=group_cols)
        sym_hn = None
        sym_n = 0
        if hn_base is not None and len(hn_base) >= 16:
            idx_hn = hn_base["_orig_idx"].to_numpy(dtype=int)
            sym_hn = _safe_auc(y[idx_hn], s_arr[idx_hn])
            sym_n = int(len(idx_hn))

        ece_raw = None
        if name in prob_set:
            m = np.isfinite(s_arr)
            if int(np.sum(m)) >= 10:
                ece_raw = round(float(expected_calibration_error(y[m], np.clip(s_arr[m], 0.0, 1.0))), 4)

        rk_rho = None
        rk_nll = None
        rk_n = 0
        if has_donor_rk and r_arr is not None and k_arr is not None:
            m5 = np.isfinite(r_arr) & np.isfinite(k_arr) & (k_arr >= 5.0) & np.isfinite(s_arr)
            if int(np.sum(m5)) >= 10:
                rm = continuous_donor_rk_metrics(r_arr[m5], k_arr[m5], s_arr[m5])
                rk_rho = rm["spearman_rho"]
                rk_nll = rm["binomial_nll_per_donor"] if name in prob_set else None
                rk_n = int(rm["n_valid"])

        delong_p = None
        if ref_s is not None and name != ref_key:
            m = np.isfinite(s_arr) & np.isfinite(ref_s)
            if int(np.sum(m)) >= 20 and len(set(y[m].tolist())) == 2:
                try:
                    dl = delong_paired_test(y[m], s_arr[m], ref_s[m])
                    delong_p = round(float(dl["p_value"]), 5)
                except Exception:
                    delong_p = None

        results[name] = {
            "pooled_auroc": pooled,
            "weighted_intra_auroc": ist["weighted_auroc"],
            "n_strata": ist["n_strata"],
            "sym_joint_hn_auroc": sym_hn,
            "sym_joint_hn_n": sym_n,
            "ece_raw": ece_raw,
            "donor_rk_spearman": rk_rho,
            "donor_rk_nll": rk_nll,
            "donor_rk_n": rk_n,
            "delong_p_vs_ref": delong_p,
        }
        print(
            f"    {name:<30} | wIntra={str(ist['weighted_auroc']):<6} ({ist['n_strata']:2d}) | Pooled={str(pooled):<6} "
            f"| SymHN={str(sym_hn):<6} | r/k rho={str(rk_rho):<6} | ECE={str(ece_raw):<6} | p_vs_ref={delong_p}",
            flush=True,
        )
    return results


def _score_cd8_cohort_v7(
    df: pd.DataFrame,
    adapters8: list[Any],
    self_index: SelfToleranceIndex,
    ext_gpu: BigMHCELGPUExtractor,
    regime_override: RegimeType | None = None,
    calibration_prior_mode: str = "assay_balanced",
    target_prevalence: float | None = None,
) -> dict[str, Any]:
    cands = []
    for r in df.to_dict(orient="records"):
        wt = r.get("wt_peptide")
        wt_s = str(wt).strip().upper() if (wt is not None and pd.notna(wt) and str(wt).strip()) else None
        reg = regime_override if regime_override is not None else _parse_regime(r.get("regime"), RegimeType.VIRAL)
        cands.append(
            PeptideCandidate(
                peptide=str(r["peptide"]).strip().upper(),
                allele=str(r["canonical_allele"]).strip(),
                track=TrackType.CD8,
                regime=reg,
                source_protein_id=str(r.get("source_protein_id") or "unknown"),
                wt_peptide=wt_s,
            )
        )
    pipe8_v7 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v7")
    preds = pipe8_v7.score_candidates(cands)

    # Extract frozen BigMHC-EL GPU features (+ auto-reconstructed WT for cancer!)
    recon = get_default_wt_reconstructor()
    wt_list: list[str | None] = []
    for c in cands:
        if c.wt_peptide:
            wt_list.append(c.wt_peptide)
        elif c.regime == RegimeType.CANCER and recon.is_loaded:
            h = recon.reconstruct_wt(c.peptide, max_hamming=2)
            wt_list.append(h.wt_peptide if (h.found and h.edit_distance in (1, 2)) else None)
        else:
            wt_list.append(None)

    emb_df = ext_gpu.build_feature_table(
        peptides=[c.peptide for c in cands],
        alleles=[p.canonical_allele for p in preds],
        wt_peptides=wt_list,
        use_gpu=True,
    )
    for p, erow in zip(preds, emb_df.to_dict(orient="records")):
        for k, v in erow.items():
            p.features[k] = float(v)

    s1_scores = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in preds], dtype=np.float64)
    n_wt_recon = int(sum(1 for p in preds if p.features.get("wt_reconstructed", 0.0) > 0.5))

    reg_s2 = regime_override if regime_override is not None else RegimeType.VIRAL
    ctx = HostContext(calibration_prior_mode=calibration_prior_mode, target_prevalence=target_prevalence)
    apply_stage2_bundle_inplace(
        preds, MODELS_V7 / "cd8_pmhc_crossattn_v7_le2023.pt", TrackType.CD8, reg_s2, ctx, candidates=cands
    )
    s2_scores = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in preds], dtype=np.float64)
    return {
        "v7_fase1": s1_scores,
        "v7_crossattn_gpu": s2_scores,
        "bigmhc_el_prob": emb_df["bigmhc_el_prob"].to_numpy(dtype=np.float64),
        "bigmhc_el_allele_z": emb_df["bigmhc_el_logit_allele_z"].to_numpy(dtype=np.float64),
        "n_wt_reconstructed": n_wt_recon,
        "preds": preds,
        "cands": cands,
        "wt_list": wt_list,
    }


def _score_cd4_cohort_v7(
    df: pd.DataFrame,
    adapters4: list[Any],
    self_index: SelfToleranceIndex,
    cd4_mode: str = "allele_restricted",
    regime_override: RegimeType | None = None,
    calibration_prior_mode: str = "assay_balanced",
) -> dict[str, Any]:
    cands = []
    for r in df.to_dict(orient="records"):
        reg = regime_override if regime_override is not None else _parse_regime(r.get("regime"), RegimeType.VIRAL)
        raw_al = str(r["canonical_allele"]).strip()
        if cd4_mode == "promiscuous_panel" and ("PROMISCUOUS" in raw_al.upper() or ":" not in raw_al):
            raw_al = "HLA-DRB1*01:01"
        cands.append(
            PeptideCandidate(
                peptide=str(r["peptide"]).strip().upper(),
                allele=raw_al,
                track=TrackType.CD4,
                regime=reg,
                source_protein_id=str(r.get("source_protein_id") or "unknown"),
            )
        )
    ctx = HostContext(cd4_mode=cd4_mode, calibration_prior_mode=calibration_prior_mode)
    pan24 = compute_batch_pan_locus_promiscuity_v6([c.peptide for c in cands], use_netmhciipan_wsl=True)
    pipe4_v7 = CD4TrackPipeline(
        adapters=adapters4,
        self_index=self_index,
        host_context=ctx,
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        engine_version="v7",
    )
    preds = pipe4_v7.score_candidates(cands, host_context=ctx, precomputed_promiscuity_v6=pan24)
    s1_scores = np.array(
        [float(p.p_teff if p.p_teff is not None else p.p_pop_response) if p.status == "OK" else np.nan for p in preds],
        dtype=np.float64,
    )
    pan24_v7 = np.array([float(p.features.get("prom_24locus_v7_ba_primary", np.nan)) for p in preds], dtype=np.float64)
    pan24_ba = np.array([float(p.features.get("prom_24locus_ba_score", np.nan)) for p in preds], dtype=np.float64)

    reg_s2 = regime_override if regime_override is not None else RegimeType.VIRAL
    apply_stage2_bundle_inplace(
        preds, MODELS_V7 / "cd4_pmhc_crossattn_v7_le2023.pt", TrackType.CD4, reg_s2, ctx, candidates=cands
    )
    s2_scores = np.array(
        [float(p.p_teff if p.p_teff is not None else p.p_pop_response) if p.status == "OK" else np.nan for p in preds],
        dtype=np.float64,
    )
    return {
        "v7_fase1": s1_scores,
        "v7_crossattn_gpu": s2_scores,
        "pan24_v7_ba_primary": pan24_v7,
        "pan24_ba": pan24_ba,
        "preds": preds,
    }


def _run_pandora_top20_tesla(
    df3b: pd.DataFrame,
    preds3b: list[Any],
    wt_list: list[str | None],
    scores_v7: np.ndarray,
) -> list[dict[str, Any]]:
    """Run real Tier-2 PANDORA 3D + Modeller + ANM (3N x 3N) on the Top-20 v7 TESLA clinical finalists."""
    pandora = PandoraCPUAdapter(
        binary_path=os.environ.get("PANDORA_BIN", "$HOME/miniconda3/envs/tcell_bio/bin/pandora-run"),
        runner=SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04"),
        loop_models=2,
        clip_c_domain=True,
    )
    if not pandora.is_available():
        print("    [PANDORA 3D] Not available; skipping Top-20 3D modeling.", flush=True)
        return []

    anm_model = AnisotropicNetworkModelCPU()
    struct_dir = OUT_V7 / "tesla_top20_pandora3d"
    struct_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(-np.nan_to_num(scores_v7, nan=-1e9))[:20]
    rows: list[dict[str, Any]] = []
    print(f"    [PANDORA 3D] Modeling Top-20 v7 TESLA clinical finalists + ANM 3N x 3N...", flush=True)
    for rk_i, idx in enumerate(order, start=1):
        pred = preds3b[int(idx)]
        wt_seq = wt_list[int(idx)]
        y_true = int(df3b["label"].iloc[int(idx)])
        pat = str(df3b["patient_id"].iloc[int(idx)]) if "patient_id" in df3b.columns else ""
        try:
            if wt_seq and wt_seq != pred.peptide:
                mres, _, c3d = pandora.model_pmhc_contrast(
                    candidate_peptide=pred.peptide,
                    reference_peptide=wt_seq,
                    canonical_allele=pred.canonical_allele,
                    track=TrackType.CD8,
                    output_dir=struct_dir,
                    reference_role="wt_neoantigen",
                )
            else:
                mres = pandora.model_pmhc(
                    peptide=pred.peptide,
                    canonical_allele=pred.canonical_allele,
                    track=TrackType.CD8,
                    output_dir=struct_dir,
                )
                c3d = None
            anm_z = None
            anm_peel = None
            if mres.status == "OK" and mres.pdb_path is not None:
                anm = anm_model.score_pmhc_anm_mechanics(mres.pdb_path, mhc_class="I")
                anm_z = round(float(anm["anm_z_catch_support"]), 4)
                anm_peel = round(float(anm["anm_anchor_peel_compliance"]), 4)
            rows.append(
                {
                    "rank": rk_i,
                    "patient_id": pat,
                    "peptide": pred.peptide,
                    "wt_peptide": wt_seq,
                    "allele": pred.canonical_allele,
                    "validated_immunogenic": y_true,
                    "v7_prob": round(float(scores_v7[int(idx)]), 4),
                    "esm2_mut_site_l2": round(float(pred.features.get("esm2_mut_site_l2", 0.0)), 3),
                    "v7_top_attn_pos": int(pred.features.get("v7_top_attn_pos", 0)),
                    "pandora_status": mres.status,
                    "tcr_sasa": round(float(mres.tcr_facing_sasa_total), 1) if mres.status == "OK" else None,
                    "anm_z_catch": anm_z,
                    "anm_peel": anm_peel,
                    "mt_wt_bulge_rmsd": round(float(c3d.tcr_backbone_bulge_rmsd), 3) if (c3d and c3d.status == "OK") else None,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "rank": rk_i,
                    "patient_id": pat,
                    "peptide": pred.peptide,
                    "allele": pred.canonical_allele,
                    "validated_immunogenic": y_true,
                    "v7_prob": round(float(scores_v7[int(idx)]), 4),
                    "pandora_status": f"ERR:{exc}",
                }
            )
    n_ok = sum(1 for r in rows if r.get("pandora_status") == "OK")
    n_pos_top20 = sum(int(r["validated_immunogenic"]) for r in rows)
    print(f"    [PANDORA 3D] Modeled {n_ok}/20 Top-20 finalists ({n_pos_top20}/20 true neoantigens)!", flush=True)
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 100)
    print("SINGLE-SHOT BLIND VERIFICATION: v7.0 ON SEALED VIRGIN SUITE 11 (11A-11D) + TESLA 3B + RETRO SUITE 10")
    print("=" * 100, flush=True)

    # 1. CRYPTOGRAPHIC SHA-256 AUDIT OF VIRGIN LOCKBOX SUITE 11
    manifest = json.loads((LOCKBOX_V7 / "lockbox_v7_suite11_manifest.json").read_text(encoding="utf-8"))
    sha_verified: dict[str, bool] = {}
    for cid, meta in manifest["cohorts"].items():
        fp = LOCKBOX_V7 / meta["file"]
        actual = _sha256(fp)
        expected = meta["sha256"]
        assert actual == expected, f"SHA-256 MISMATCH on {cid}: {actual} != {expected}"
        sha_verified[cid] = True
    print(f"[SHA-256 VERIFIED] All {len(sha_verified)} Virgin Suite 11 cohorts match sealed pre-code manifest!", flush=True)

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    all_results: dict[str, Any] = {
        "sha256_verified": sha_verified,
        "virgin_suite11": {},
        "clinical_tesla3b": {},
        "retrospective_suite10": {},
    }

    # =========================================================================
    # [VIRGIN] SUITE 11A: Direct Ex Vivo Foreign CD8+ (n=149, 6 two-class studies)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 11A: Direct Ex Vivo Foreign CD8+ (n=149, 6 two-class studies) ===", flush=True)
    df11a = pd.read_csv(LOCKBOX_V7 / "lockbox_11a_cd8_foreign_twoclass.tsv.gz", sep="\t")
    fb11a = pd.read_parquet(FROZEN_V6_DIR / "lockbox_11a_cd8_foreign_twoclass_frozen_v6_baseline.parquet")
    df11a["rank_el"] = fb11a["rank_el"].to_numpy()
    df11a["rank_ba"] = fb11a["rank_ba"].to_numpy()
    r11a = _score_cd8_cohort_v7(df11a, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
    bmhc_im_11a = _run_bigmhc_im_external(df11a["peptide"].tolist(), df11a["canonical_allele"].tolist())
    all_results["virgin_suite11"]["11A_cd8_foreign_twoclass"] = _eval_predictor_table(
        df11a,
        {
            "NetMHCpan-4.2_EL": _rank_to_score(fb11a["rank_el"].to_numpy()),
            "NetMHCpan-4.2_BA": _rank_to_score(fb11a["rank_ba"].to_numpy()),
            "BigMHC-EL_allele_z": fb11a["bigmhc_el_allele_z"].to_numpy(),
            "BigMHC-IM_SOTA": bmhc_im_11a,
            "v6_CD8_FaseI": fb11a["v6_fase1"].to_numpy(),
            "v6_CD8_Full_GPU_Hybrid": fb11a["v6_full_gpu"].to_numpy(),
            "v7_CD8_FaseI_BABalanced": r11a["v7_fase1"],
            "v7_CD8_Full_CrossAttn_GPU": r11a["v7_crossattn_gpu"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"BigMHC-IM_SOTA", "v6_CD8_FaseI", "v6_CD8_Full_GPU_Hybrid", "v7_CD8_FaseI_BABalanced", "v7_CD8_Full_CrossAttn_GPU"},
        ref_key="v6_CD8_Full_GPU_Hybrid",
        has_donor_rk=True,
    )

    # =========================================================================
    # [VIRGIN] SUITE 11B: 4-Digit Foreign CD4+ (n=156, 2 two-class studies, 12 DR/DQ/DP alleles)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 11B: 4-Digit Foreign CD4+ (n=156, 2 studies, 12 DR/DQ/DP alleles) ===", flush=True)
    df11b = pd.read_csv(LOCKBOX_V7 / "lockbox_11b_cd4_foreign_twoclass.tsv.gz", sep="\t")
    fb11b = pd.read_parquet(FROZEN_V6_DIR / "lockbox_11b_cd4_foreign_twoclass_frozen_v6_baseline.parquet")
    df11b["rank_el"] = fb11b["rank_el"].to_numpy()
    df11b["rank_ba"] = fb11b["rank_ba"].to_numpy()
    r11b = _score_cd4_cohort_v7(df11b, adapters4, self_index, cd4_mode="allele_restricted", calibration_prior_mode="assay_balanced")
    all_results["virgin_suite11"]["11B_cd4_foreign_twoclass"] = _eval_predictor_table(
        df11b,
        {
            "NetMHCIIpan-4.3_EL": _rank_to_score(fb11b["rank_el"].to_numpy()),
            "NetMHCIIpan-4.3_BA": _rank_to_score(fb11b["rank_ba"].to_numpy()),
            "v6_CD4_FaseI": fb11b["v6_fase1"].to_numpy(),
            "v6_CD4_Full_Hybrid": fb11b["v6_full_hybrid"].to_numpy(),
            "v7_CD4_FaseI_BAPrimary": r11b["v7_fase1"],
            "v7_CD4_Full_CrossAttn_GPU": r11b["v7_crossattn_gpu"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"v6_CD4_FaseI", "v6_CD4_Full_Hybrid", "v7_CD4_FaseI_BAPrimary", "v7_CD4_Full_CrossAttn_GPU"},
        ref_key="v6_CD4_Full_Hybrid",
        has_donor_rk=False,
    )

    # =========================================================================
    # [VIRGIN] SUITE 11C: Untyped PBMC Direct Ex Vivo Foreign CD4+ (n=569, 13 studies)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 11C: Direct Ex Vivo Untyped PBMC Foreign CD4+ (n=569, 13 studies) ===", flush=True)
    df11c = pd.read_csv(LOCKBOX_V7 / "lockbox_11c_cd4_promiscuous_foreign_twoclass.tsv.gz", sep="\t")
    fb11c = pd.read_parquet(FROZEN_V6_DIR / "lockbox_11c_cd4_promiscuous_foreign_twoclass_frozen_v6_baseline.parquet")
    df11c["rank_el"] = fb11c["rank_el"].to_numpy()
    df11c["rank_ba"] = fb11c["rank_ba"].to_numpy()
    r11c = _score_cd4_cohort_v7(df11c, adapters4, self_index, cd4_mode="promiscuous_panel", calibration_prior_mode="assay_balanced")
    res11c = _eval_predictor_table(
        df11c,
        {
            "v6_Pan24_EL": fb11c["pan24_el"].to_numpy(),
            "v6_Pan24_BA": fb11c["pan24_ba"].to_numpy(),
            "v6_Pan24_Joint": fb11c["pan24_joint"].to_numpy(),
            "v6_CD4_Prom_FaseI": fb11c["v6_fase1"].to_numpy(),
            "v6_CD4_Prom_Full_Hybrid": fb11c["v6_full_hybrid"].to_numpy(),
            "v7_Pan24_BAPrimary_70_30": r11c["pan24_v7_ba_primary"],
            "v7_CD4_Prom_Direct_Pan24BA": r11c["v7_crossattn_gpu"],
        },
        group_cols=["pubmed_id"],
        prob_keys={"v6_CD4_Prom_FaseI", "v6_CD4_Prom_Full_Hybrid", "v7_CD4_Prom_Direct_Pan24BA"},
        ref_key="v6_CD4_Prom_Full_Hybrid",
        has_donor_rk=True,
    )
    lens11c = df11c["peptide"].astype(str).str.len().to_numpy()
    lb11c = {
        "v6_Pan24_EL_len_spearman": round(float(spearmanr(lens11c, fb11c["pan24_el"].to_numpy())[0]), 4),
        "v6_Full_len_spearman": round(float(spearmanr(lens11c, fb11c["v6_full_hybrid"].to_numpy())[0]), 4),
        "v7_Direct_Pan24BA_len_spearman": round(float(spearmanr(lens11c, r11c["v7_crossattn_gpu"])[0]), 4),
    }
    print(f"    [11C Length-Bias Spearman(len, score)] {lb11c}", flush=True)
    all_results["virgin_suite11"]["11C_cd4_promiscuous_foreign"] = {"metrics": res11c, "length_bias": lb11c}

    # =========================================================================
    # [VIRGIN] SUITE 11D: Continuous Multi-Donor k>=5 Direct Ex Vivo CD8+ (n=200, 30 studies)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 11D: Continuous Multi-Donor k>=5 CD8+ (n=200, 30 studies) ===", flush=True)
    df11d = pd.read_csv(LOCKBOX_V7 / "lockbox_11d_multidonor_rk_cd8.tsv.gz", sep="\t")
    fb11d = pd.read_parquet(FROZEN_V6_DIR / "lockbox_11d_multidonor_rk_cd8_frozen_v6_baseline.parquet")
    df11d["rank_el"] = fb11d["rank_el"].to_numpy()
    df11d["rank_ba"] = fb11d["rank_ba"].to_numpy()
    r11d = _score_cd8_cohort_v7(df11d, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
    bmhc_im_11d = _run_bigmhc_im_external(df11d["peptide"].tolist(), df11d["canonical_allele"].tolist())
    all_results["virgin_suite11"]["11D_multidonor_rk_cd8"] = _eval_predictor_table(
        df11d,
        {
            "NetMHCpan-4.2_EL": _rank_to_score(fb11d["rank_el"].to_numpy()),
            "NetMHCpan-4.2_BA": _rank_to_score(fb11d["rank_ba"].to_numpy()),
            "BigMHC-EL_allele_z": fb11d["bigmhc_el_allele_z"].to_numpy(),
            "BigMHC-IM_SOTA": bmhc_im_11d,
            "v6_CD8_FaseI": fb11d["v6_fase1"].to_numpy(),
            "v6_CD8_Full_GPU_Hybrid": fb11d["v6_full_gpu"].to_numpy(),
            "v7_CD8_FaseI_BABalanced": r11d["v7_fase1"],
            "v7_CD8_Full_CrossAttn_GPU": r11d["v7_crossattn_gpu"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"BigMHC-IM_SOTA", "v6_CD8_FaseI", "v6_CD8_Full_GPU_Hybrid", "v7_CD8_FaseI_BABalanced", "v7_CD8_Full_CrossAttn_GPU"},
        ref_key="v6_CD8_Full_GPU_Hybrid",
        has_donor_rk=True,
    )

    # =========================================================================
    # [CLINICAL ONCOLOGY] TESLA 3B (n=520, 26 validated neoantigens + PANDORA 3D ANM Top-20!)
    # =========================================================================
    print("\n=== [CLINICAL ONCOLOGY] TESLA 3B (n=520, AUTO-WT + ESM-2 Delta_h + GPU CrossAttn + PANDORA 3D) ===", flush=True)
    df3b = pd.read_csv(ROOT / "data" / "benchmark_h2h" / "suite3b_tesla_patients.tsv.gz", sep="\t")
    raw3b = pd.read_parquet(ROOT / "outputs" / "benchmark_h2h" / "raw_scores" / "suite3b_tesla_patients.parquet")
    v3_3b = pd.read_parquet(ROOT / "outputs" / "benchmark_v3_lockbox" / "dev_suite3b_tesla_patients_v3.parquet")
    v6_res_p = ROOT / "outputs" / "benchmark_v6" / "v6_complete_verification_results.json"
    v6_tesla_ref = json.loads(v6_res_p.read_text(encoding="utf-8")).get("clinical_tesla3b", {}) if v6_res_p.exists() else {}

    r3b = _score_cd8_cohort_v7(
        df3b, adapters8, self_index, ext_gpu, regime_override=RegimeType.CANCER, calibration_prior_mode="regime_clinical", target_prevalence=0.06
    )
    y3b = df3b["label"].to_numpy(dtype=int)
    tesla_scores: dict[str, np.ndarray] = {
        "NetMHCpan-4.2_EL": _rank_to_score(raw3b["netmhcpan_rank_el"].to_numpy()) if "netmhcpan_rank_el" in raw3b.columns else _rank_to_score(np.array([p.features.get("rank_el", 50.0) for p in r3b["preds"]])),
        "BigMHC-EL_allele_z": r3b["bigmhc_el_allele_z"],
        "v5_CD8_v3_Stage2": v3_3b["tcell_stage2_v3"].to_numpy() if "tcell_stage2_v3" in v3_3b.columns else np.full(len(df3b), np.nan),
        "v7_CD8_FaseI_AutoWT": r3b["v7_fase1"],
        "v7_CD8_Full_CrossAttn_GPU": r3b["v7_crossattn_gpu"],
    }
    if "bigmhc_im" in raw3b.columns:
        tesla_scores["BigMHC-IM_SOTA"] = raw3b["bigmhc_im"].to_numpy(dtype=float)
    if "prime21" in raw3b.columns:
        tesla_scores["PRIME-2.1"] = raw3b["prime21"].to_numpy(dtype=float)

    tesla_res: dict[str, Any] = {
        "wt_reconstructed_count": r3b["n_wt_reconstructed"],
        "n_total": len(df3b),
        "v6_published_reference": v6_tesla_ref.get("models", {}),
        "models": {},
    }
    prob_3b = {"BigMHC-IM_SOTA", "v5_CD8_v3_Stage2", "v7_CD8_FaseI_AutoWT", "v7_CD8_Full_CrossAttn_GPU"}
    for name, s in tesla_scores.items():
        s_arr = np.asarray(s, dtype=np.float64)
        auc = _safe_auc(y3b, s_arr)
        df_t = df3b.copy()
        df_t["_sc"] = s_arr
        ist_p = weighted_intra_stratum_auroc(df_t, score_col="_sc", group_cols=["patient_id"])
        order = np.argsort(-np.nan_to_num(s_arr, nan=-1e9))
        ttif20 = int(np.sum(y3b[order[:20]]))
        ttif50 = int(np.sum(y3b[order[:50]]))
        ece = round(float(expected_calibration_error(y3b, np.clip(s_arr, 0.0, 1.0))), 4) if name in prob_3b else None
        tesla_res["models"][name] = {
            "pooled_auroc": auc,
            "weighted_intra_patient_auroc": ist_p["weighted_auroc"],
            "ttif_top20": ttif20,
            "ttif_top50": ttif50,
            "ece_raw": ece,
        }
        print(
            f"    {name:<30} | Pooled={str(auc):<6} | wIntraPat={str(ist_p['weighted_auroc']):<6} "
            f"| Top20={ttif20:2d}/20 | Top50={ttif50:2d}/50 | ECE={ece}",
            flush=True,
        )

    watch_peps = ["KSFKEIKLW", "KTDTGVHATL", "VRINTARPV", "HALRRHYHL"]
    rank_recovery: dict[str, dict[str, int]] = {}
    for model_lbl, s_vec in [
        ("v5_CD8_v3_Stage2", tesla_scores["v5_CD8_v3_Stage2"]),
        ("v7_CD8_FaseI_AutoWT", r3b["v7_fase1"]),
        ("v7_CD8_Full_CrossAttn_GPU", r3b["v7_crossattn_gpu"]),
    ]:
        ord_i = np.argsort(-np.nan_to_num(s_vec, nan=-1e9))
        rk_map = {int(idx): int(pos + 1) for pos, idx in enumerate(ord_i)}
        for wp in watch_peps:
            hits = df3b.index[df3b["peptide"] == wp].tolist()
            if hits:
                rank_recovery.setdefault(wp, {})[model_lbl] = rk_map[hits[0]]
    tesla_res["forensic_rank_recovery"] = rank_recovery
    print(f"    [TESLA WT Reconstructed] {r3b['n_wt_reconstructed']}/{len(df3b)} | Rank recovery: {rank_recovery}", flush=True)

    # Tier-2 PANDORA 3D + ANM on Top-20 v7 clinical finalists
    tesla_res["pandora_top20_finalists"] = _run_pandora_top20_tesla(df3b, r3b["preds"], r3b["wt_list"], r3b["v7_crossattn_gpu"])
    all_results["clinical_tesla3b"] = tesla_res

    # =========================================================================
    # [RETROSPECTIVE — NON-VIRGIN] BEFORE/AFTER ON SUITE 10 (10A-10E)
    # =========================================================================
    print("\n=== [RETROSPECTIVE — NON-VIRGIN] Suite 10 (10A-10E) Progression v6.0 -> v7.0 ===", flush=True)
    for tag10, fname10, trk10, mode10, reg10, gcols10 in [
        ("10A_cd8_foreign_twoclass", "lockbox_10a_cd8_foreign_twoclass.tsv.gz", "cd8", "allele_restricted", None, ["pubmed_id", "canonical_allele"]),
        ("10B_cd4_foreign_twoclass", "lockbox_10b_cd4_foreign_twoclass.tsv.gz", "cd4", "allele_restricted", None, ["pubmed_id", "canonical_allele"]),
        ("10C_cd4_promiscuous_foreign", "lockbox_10c_cd4_promiscuous_foreign_twoclass.tsv.gz", "cd4", "promiscuous_panel", None, ["pubmed_id"]),
        ("10D_cd4_autoimmune_self", "lockbox_10d_cd4_autoimmune_self.tsv.gz", "cd4", "promiscuous_panel", RegimeType.AUTOIMMUNE, ["pubmed_id"]),
        ("10E_multidonor_rk_cd8", "lockbox_10e_multidonor_rk_cd8.tsv.gz", "cd8", "allele_restricted", None, ["pubmed_id", "canonical_allele"]),
    ]:
        fp10 = LOCKBOX_V6 / fname10
        if not fp10.exists():
            continue
        df10 = pd.read_csv(fp10, sep="\t")
        if trk10 == "cd8":
            r10 = _score_cd8_cohort_v7(df10, adapters8, self_index, ext_gpu, regime_override=reg10, calibration_prior_mode="assay_balanced")
            sc_map = {"v7_FaseI": r10["v7_fase1"], "v7_Full_CrossAttn_GPU": r10["v7_crossattn_gpu"]}
        else:
            r10 = _score_cd4_cohort_v7(df10, adapters4, self_index, cd4_mode=mode10, regime_override=reg10, calibration_prior_mode="assay_balanced")
            sc_map = {"v7_FaseI": r10["v7_fase1"], "v7_Full_CrossAttn_GPU": r10["v7_crossattn_gpu"]}
        print(f"  -- [RETRO] {tag10} (n={len(df10)}) --", flush=True)
        all_results["retrospective_suite10"][tag10] = _eval_predictor_table(
            df10,
            sc_map,
            group_cols=gcols10,
            rank_el_col=None,
            rank_ba_col=None,
            prob_keys=set(sc_map.keys()),
            has_donor_rk=("n_subjects_tested" in df10.columns and df10["n_subjects_tested"].notna().sum() >= 10),
        )

    all_results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json = OUT_V7 / "v7_complete_verification_results.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[COMPLETE] Saved v7.0 blind verification results to {out_json} in {all_results['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
