"""Single-Shot Blind Verification of v6.0 on Sealed Lockbox Suite 10 (10A-10E) + Clinical TESLA 3B + Retrospective Diagnostics.

STRICT ANTI-FALLACY PROTOCOL:
1. Cryptographically verifies SHA-256 hashes of all 5 Suite 10 `.tsv.gz` files against
   `data/benchmark_h2h/lockbox_v6/lockbox_v6_suite10_manifest.json` BEFORE reading labels.
2. Uses ONLY frozen pre-existing `v6.0` models trained strictly on `DEV <= 2023`
   (`data/benchmark_h2h/models_v6/{cd8,cd4}_stage2_v6_le2023.joblib`). ZERO post-hoc fitting or tuning!
3. Compares `v6.0 Fase I` & `v6.0 Fase I+II` head-to-head against frozen `v5.0` baselines archived BEFORE
   any v6.0 edits (`outputs/benchmark_v6/suite10_frozen_baselines/`) and external SOTA backbones.
4. Clearly segregates [VIRGIN SUITE 10], [CLINICAL TESLA 3B], and [RETROSPECTIVE DIAGNOSTIC Suites 8-9].
"""

from __future__ import annotations
import os

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.evaluation.hard_negatives import sample_symmetric_joint_hard_negatives  # noqa: E402
from tcell_approach.evaluation.head_to_head import delong_paired_test, expected_calibration_error  # noqa: E402
from tcell_approach.evaluation.metrics import continuous_donor_rk_metrics, weighted_intra_stratum_auroc  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, get_default_wt_reconstructor, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace  # noqa: E402

LOCKBOX_V6 = ROOT / "data" / "benchmark_h2h" / "lockbox_v6"
FROZEN_V5_DIR = ROOT / "outputs" / "benchmark_v6" / "suite10_frozen_baselines"
MODELS_V6 = ROOT / "data" / "benchmark_h2h" / "models_v6"
OUT_DIR = ROOT / "outputs" / "benchmark_v6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    """Run external SOTA BigMHC-IM on WSL2 GPU (`deepseek` env? uses pure torch script if pandas absent) for comparison."""
    # Use BigMHC's existing tcell_bench env (has pandas + torch) cleanly via WSL2!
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
            f"    {name:<26} | wIntra={str(ist['weighted_auroc']):<6} ({ist['n_strata']:2d}) | Pooled={str(pooled):<6} "
            f"| SymHN={str(sym_hn):<6} | r/k rho={str(rk_rho):<6} | ECE={str(ece_raw):<6} | p_vs_ref={delong_p}",
            flush=True,
        )
    return results


def _score_cd8_cohort_v6(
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
    pipe8_v6 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6")
    preds = pipe8_v6.score_candidates(cands)

    # Extract frozen BigMHC-EL GPU embeddings (including auto-reconstructed WT pairs for cancer!)
    recon = get_default_wt_reconstructor()
    wt_list: list[str | None] = []
    for c, p in zip(cands, preds):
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
    bmhc_el_z = emb_df["bigmhc_el_logit_allele_z"].to_numpy(dtype=np.float64)
    bmhc_el_p = emb_df["bigmhc_el_prob"].to_numpy(dtype=np.float64)
    n_wt_recon = int(sum(1 for p in preds if p.features.get("wt_reconstructed", 0.0) > 0.5))

    # Apply frozen Stage-2 v6 Hybrid bundle in-place
    reg_for_s2 = regime_override if regime_override is not None else RegimeType.VIRAL
    ctx = HostContext(calibration_prior_mode=calibration_prior_mode, target_prevalence=target_prevalence)
    apply_stage2_bundle_inplace(preds, MODELS_V6 / "cd8_stage2_v6_le2023.joblib", TrackType.CD8, reg_for_s2, ctx)
    s2_scores = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in preds], dtype=np.float64)

    return {
        "v6_fase1": s1_scores,
        "v6_full_gpu": s2_scores,
        "bigmhc_el_prob": bmhc_el_p,
        "bigmhc_el_allele_z": bmhc_el_z,
        "n_wt_reconstructed": n_wt_recon,
        "preds": preds,
    }


def _score_cd4_cohort_v6(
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
    pipe4_v6 = CD4TrackPipeline(
        adapters=adapters4,
        self_index=self_index,
        host_context=ctx,
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        engine_version="v6",
    )
    preds = pipe4_v6.score_candidates(cands, host_context=ctx, precomputed_promiscuity_v6=pan24)
    s1_scores = np.array(
        [float(p.p_teff if p.p_teff is not None else p.p_pop_response) if p.status == "OK" else np.nan for p in preds],
        dtype=np.float64,
    )
    pan24_el = np.array([float(p.features.get("prom_24locus_el_score", np.nan)) for p in preds], dtype=np.float64)
    pan24_ba = np.array([float(p.features.get("prom_24locus_ba_score", np.nan)) for p in preds], dtype=np.float64)
    pan24_jt = np.array([float(p.features.get("prom_24locus_joint_score", np.nan)) for p in preds], dtype=np.float64)
    hard_vetos = np.array([float(p.features.get("hard_veto_multiplier", 1.0)) for p in preds], dtype=np.float64)

    reg_s2 = regime_override if regime_override is not None else RegimeType.VIRAL
    apply_stage2_bundle_inplace(preds, MODELS_V6 / "cd4_stage2_v6_le2023.joblib", TrackType.CD4, reg_s2, ctx)
    s2_scores = np.array(
        [float(p.p_teff if p.p_teff is not None else p.p_pop_response) if p.status == "OK" else np.nan for p in preds],
        dtype=np.float64,
    )
    return {
        "v6_fase1": s1_scores,
        "v6_full_hybrid": s2_scores,
        "pan24_el": pan24_el,
        "pan24_ba": pan24_ba,
        "pan24_joint": pan24_jt,
        "hard_vetos": hard_vetos,
        "preds": preds,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 98)
    print("SINGLE-SHOT BLIND VERIFICATION: v6.0 ON SEALED SUITE 10 (10A-10E) + CLINICAL TESLA 3B")
    print("=" * 98, flush=True)

    # 1. CRYPTOGRAPHIC SHA-256 INTEGRITY AUDIT OF SUITE 10
    manifest = json.loads((LOCKBOX_V6 / "lockbox_v6_suite10_manifest.json").read_text(encoding="utf-8"))
    sha_verified: dict[str, bool] = {}
    for cid, meta in manifest["cohorts"].items():
        fp = LOCKBOX_V6 / meta["file"]
        actual = _sha256(fp)
        expected = meta["sha256"]
        assert actual == expected, f"SHA-256 MISMATCH on {cid}: {actual} != {expected}"
        sha_verified[cid] = True
    print(f"[SHA-256 VERIFIED] All {len(sha_verified)} Suite 10 cohorts match sealed pre-code manifest!", flush=True)

    adapters8, v8 = build_configured_adapters(TrackType.CD8)
    adapters4, v4 = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    all_results: dict[str, Any] = {"sha256_verified": sha_verified, "virgin_suite10": {}, "clinical_tesla3b": {}, "retrospective_diagnostics": {}}

    # =========================================================================
    # SUITE 10A: Direct Ex Vivo Foreign CD8+ (Strictly 2-Class Studies, n=269)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 10A: Direct Ex Vivo Foreign CD8+ (n=269, 7 two-class studies) ===", flush=True)
    df10a = pd.read_csv(LOCKBOX_V6 / "lockbox_10a_cd8_foreign_twoclass.tsv.gz", sep="\t")
    fb10a = pd.read_parquet(FROZEN_V5_DIR / "lockbox_10a_cd8_foreign_twoclass_frozen_v5_baseline.parquet")
    df10a["rank_el"] = fb10a["rank_el"].to_numpy()
    df10a["rank_ba"] = fb10a["rank_ba"].to_numpy()
    r10a = _score_cd8_cohort_v6(df10a, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
    bmhc_im_10a = _run_bigmhc_im_external(df10a["peptide"].tolist(), df10a["canonical_allele"].tolist())
    all_results["virgin_suite10"]["10A_cd8_foreign_twoclass"] = _eval_predictor_table(
        df10a,
        {
            "NetMHCpan-4.2_EL": _rank_to_score(fb10a["rank_el"].to_numpy()),
            "NetMHCpan-4.2_BA": _rank_to_score(fb10a["rank_ba"].to_numpy()),
            "BigMHC-EL_prob": r10a["bigmhc_el_prob"],
            "BigMHC-EL_allele_z": r10a["bigmhc_el_allele_z"],
            "BigMHC-IM_SOTA": bmhc_im_10a,
            "v5_CD8_v3_Stage1": fb10a["v5_stage1"].to_numpy(),
            "v5_CD8_v3_Stage2": fb10a["v5_stage2"].to_numpy(),
            "v6_CD8_FaseI": r10a["v6_fase1"],
            "v6_CD8_Full_GPU_Hybrid": r10a["v6_full_gpu"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"BigMHC-EL_prob", "BigMHC-IM_SOTA", "v5_CD8_v3_Stage1", "v5_CD8_v3_Stage2", "v6_CD8_FaseI", "v6_CD8_Full_GPU_Hybrid"},
        ref_key="v5_CD8_v3_Stage2",
        has_donor_rk=True,
    )

    # =========================================================================
    # SUITE 10B: 4-Digit Foreign CD4+ (Strictly 2-Class Studies, n=37)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 10B: 4-Digit Foreign CD4+ (n=37, 2 two-class studies, DR/DQ/DP) ===", flush=True)
    df10b = pd.read_csv(LOCKBOX_V6 / "lockbox_10b_cd4_foreign_twoclass.tsv.gz", sep="\t")
    fb10b = pd.read_parquet(FROZEN_V5_DIR / "lockbox_10b_cd4_foreign_twoclass_frozen_v5_baseline.parquet")
    df10b["rank_el"] = fb10b["rank_el"].to_numpy()
    df10b["rank_ba"] = fb10b["rank_ba"].to_numpy()
    r10b = _score_cd4_cohort_v6(df10b, adapters4, self_index, cd4_mode="allele_restricted", calibration_prior_mode="assay_balanced")
    all_results["virgin_suite10"]["10B_cd4_foreign_twoclass"] = _eval_predictor_table(
        df10b,
        {
            "NetMHCIIpan-4.3_EL": _rank_to_score(fb10b["rank_el"].to_numpy()),
            "NetMHCIIpan-4.3_BA": _rank_to_score(fb10b["rank_ba"].to_numpy()),
            "v5_CD4_v41_Stage1": fb10b["v5_stage1"].to_numpy(),
            "v5_CD4_v41_Stage2": fb10b["v5_stage2"].to_numpy(),
            "v5_CD4_eta_post2_only": fb10b["v5_eta_post2"].to_numpy(),
            "v6_CD4_FaseI": r10b["v6_fase1"],
            "v6_CD4_Full_Hybrid": r10b["v6_full_hybrid"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"v5_CD4_v41_Stage1", "v5_CD4_v41_Stage2", "v6_CD4_FaseI", "v6_CD4_Full_Hybrid"},
        ref_key="v5_CD4_v41_Stage2",
        has_donor_rk=False,
    )

    # =========================================================================
    # SUITE 10C: Direct Ex Vivo Untyped PBMC Foreign CD4+ (n=282, 10 studies, ZERO Self!)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 10C: Direct Ex Vivo Untyped PBMC Foreign CD4+ (n=282, 10 two-class studies) ===", flush=True)
    df10c = pd.read_csv(LOCKBOX_V6 / "lockbox_10c_cd4_promiscuous_foreign_twoclass.tsv.gz", sep="\t")
    fb10c = pd.read_parquet(FROZEN_V5_DIR / "lockbox_10c_cd4_promiscuous_foreign_twoclass_frozen_v5_baseline.parquet")
    df10c["rank_el"] = fb10c["rank_el"].to_numpy()
    df10c["rank_ba"] = fb10c["rank_ba"].to_numpy()
    r10c = _score_cd4_cohort_v6(df10c, adapters4, self_index, cd4_mode="promiscuous_panel", calibration_prior_mode="assay_balanced")
    res10c = _eval_predictor_table(
        df10c,
        {
            "v5_Mix2_7DR_Prom": fb10c["prom_7allele_score"].to_numpy(),
            "v5_CD4_v41_Prom_S1": fb10c["v5_stage1"].to_numpy(),
            "v5_CD4_v41_Prom_S2": fb10c["v5_stage2"].to_numpy(),
            "v6_Pan24_DRDPDQ_EL": r10c["pan24_el"],
            "v6_Pan24_DRDPDQ_BA": r10c["pan24_ba"],
            "v6_Pan24_DRDPDQ_Joint": r10c["pan24_joint"],
            "v6_CD4_Prom_FaseI": r10c["v6_fase1"],
            "v6_CD4_Prom_Full_Hybrid": r10c["v6_full_hybrid"],
        },
        group_cols=["pubmed_id"],
        prob_keys={"v5_CD4_v41_Prom_S1", "v5_CD4_v41_Prom_S2", "v6_CD4_Prom_FaseI", "v6_CD4_Prom_Full_Hybrid"},
        ref_key="v5_CD4_v41_Prom_S2",
        has_donor_rk=True,
    )
    # Length bias audit on 10C (>=19 aa vs <19 aa)
    lens10c = df10c["peptide"].astype(str).str.len().to_numpy()
    lb10c = {
        "v5_7DR_len_spearman": round(float(spearmanr(lens10c, fb10c["prom_7allele_score"].to_numpy())[0]), 4),
        "v6_Pan24_len_spearman": round(float(spearmanr(lens10c, r10c["pan24_joint"])[0]), 4),
        "v6_Full_len_spearman": round(float(spearmanr(lens10c, r10c["v6_full_hybrid"])[0]), 4),
    }
    print(f"    [10C Length-Bias Spearman(len, score)] {lb10c}", flush=True)
    all_results["virgin_suite10"]["10C_cd4_promiscuous_foreign"] = {"metrics": res10c, "length_bias": lb10c}

    # =========================================================================
    # SUITE 10D: Dedicated Homo sapiens Autoimmune Self CD4+ (n=26, 2 studies)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 10D: Dedicated Autoimmune Self CD4+ (n=26, 2 two-class studies) ===", flush=True)
    df10d = pd.read_csv(LOCKBOX_V6 / "lockbox_10d_cd4_autoimmune_self.tsv.gz", sep="\t")
    fb10d = pd.read_parquet(FROZEN_V5_DIR / "lockbox_10d_cd4_autoimmune_self_frozen_v5_baseline.parquet")
    df10d["rank_el"] = fb10d["rank_el"].to_numpy()
    df10d["rank_ba"] = fb10d["rank_ba"].to_numpy()
    r10d = _score_cd4_cohort_v6(
        df10d, adapters4, self_index, cd4_mode="promiscuous_panel", regime_override=RegimeType.AUTOIMMUNE, calibration_prior_mode="assay_balanced"
    )
    res10d = _eval_predictor_table(
        df10d,
        {
            "NetMHCIIpan-4.3_EL": _rank_to_score(fb10d["rank_el"].to_numpy()),
            "NetMHCIIpan-4.3_BA": _rank_to_score(fb10d["rank_ba"].to_numpy()),
            "v5_CD4_v41_ForeignVeto": fb10d["v5_stage2"].to_numpy(),
            "v6_Pan24_DRDPDQ_Joint": r10d["pan24_joint"],
            "v6_CD4_Autoimmune_FaseI": r10d["v6_fase1"],
            "v6_CD4_Autoimmune_Full": r10d["v6_full_hybrid"],
        },
        group_cols=["pubmed_id"],
        prob_keys={"v5_CD4_v41_ForeignVeto", "v6_CD4_Autoimmune_FaseI", "v6_CD4_Autoimmune_Full"},
        ref_key="v5_CD4_v41_ForeignVeto",
        has_donor_rk=False,
    )
    veto_cmp = {
        "v5_mean_hard_veto": round(float(np.mean(fb10d["hard_veto"].to_numpy())), 4),
        "v6_autoimmune_mean_hard_veto": round(float(np.mean(r10d["hard_vetos"])), 4),
        "v5_mean_score_pos": round(float(np.mean(fb10d["v5_stage2"].to_numpy()[df10d["label"].to_numpy() == 1])), 4),
        "v6_autoimmune_mean_score_pos": round(float(np.mean(r10d["v6_full_hybrid"][df10d["label"].to_numpy() == 1])), 4),
    }
    print(f"    [10D Autoimmune Self-Veto Audit] {veto_cmp}", flush=True)
    all_results["virgin_suite10"]["10D_cd4_autoimmune_self"] = {"metrics": res10d, "veto_audit": veto_cmp}

    # =========================================================================
    # SUITE 10E: Continuous Multi-Donor k>=5 Direct Ex Vivo CD8+ (n=456, median k=10!)
    # =========================================================================
    print("\n=== [VIRGIN] SUITE 10E: Continuous Multi-Donor k>=5 CD8+ (n=456, 48 studies, median k=10) ===", flush=True)
    df10e = pd.read_csv(LOCKBOX_V6 / "lockbox_10e_multidonor_rk_cd8.tsv.gz", sep="\t")
    fb10e = pd.read_parquet(FROZEN_V5_DIR / "lockbox_10e_multidonor_rk_cd8_frozen_v5_baseline.parquet")
    df10e["rank_el"] = fb10e["rank_el"].to_numpy()
    df10e["rank_ba"] = fb10e["rank_ba"].to_numpy()
    r10e = _score_cd8_cohort_v6(df10e, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
    bmhc_im_10e = _run_bigmhc_im_external(df10e["peptide"].tolist(), df10e["canonical_allele"].tolist())
    all_results["virgin_suite10"]["10E_multidonor_rk_cd8"] = _eval_predictor_table(
        df10e,
        {
            "NetMHCpan-4.2_EL": _rank_to_score(fb10e["rank_el"].to_numpy()),
            "NetMHCpan-4.2_BA": _rank_to_score(fb10e["rank_ba"].to_numpy()),
            "BigMHC-EL_prob": r10e["bigmhc_el_prob"],
            "BigMHC-EL_allele_z": r10e["bigmhc_el_allele_z"],
            "BigMHC-IM_SOTA": bmhc_im_10e,
            "v5_CD8_v3_Stage1": fb10e["v5_stage1"].to_numpy(),
            "v5_CD8_v3_Stage2": fb10e["v5_stage2"].to_numpy(),
            "v6_CD8_FaseI": r10e["v6_fase1"],
            "v6_CD8_Full_GPU_Hybrid": r10e["v6_full_gpu"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"BigMHC-EL_prob", "BigMHC-IM_SOTA", "v5_CD8_v3_Stage1", "v5_CD8_v3_Stage2", "v6_CD8_FaseI", "v6_CD8_Full_GPU_Hybrid"},
        ref_key="v5_CD8_v3_Stage2",
        has_donor_rk=True,
    )

    # =========================================================================
    # CLINICAL ONCOLOGY: TESLA 3B (n=520, 4 patients, 26 validated neoantigens, AUTO-WT!)
    # =========================================================================
    print("\n=== [CLINICAL ONCOLOGY] TESLA 3B (n=520, 26 validated neoantigens, AUTO-WT + GPU BigMHC-EL) ===", flush=True)
    df3b = pd.read_csv(ROOT / "data" / "benchmark_h2h" / "suite3b_tesla_patients.tsv.gz", sep="\t")
    raw3b = pd.read_parquet(ROOT / "outputs" / "benchmark_h2h" / "raw_scores" / "suite3b_tesla_patients.parquet")
    v3_3b = pd.read_parquet(ROOT / "outputs" / "benchmark_v3_lockbox" / "dev_suite3b_tesla_patients_v3.parquet")
    r3b = _score_cd8_cohort_v6(
        df3b, adapters8, self_index, ext_gpu, regime_override=RegimeType.CANCER, calibration_prior_mode="regime_clinical", target_prevalence=0.06
    )
    y3b = df3b["label"].to_numpy(dtype=int)

    tesla_scores: dict[str, np.ndarray] = {
        "NetMHCpan-4.2_EL": _rank_to_score(raw3b["netmhcpan_rank_el"].to_numpy()) if "netmhcpan_rank_el" in raw3b.columns else _rank_to_score(np.array([p.features.get("rank_el", 50.0) for p in r3b["preds"]])),
        "BigMHC-EL_prob": r3b["bigmhc_el_prob"],
        "BigMHC-EL_allele_z": r3b["bigmhc_el_allele_z"],
        "v5_CD8_v3_Stage1": v3_3b["tcell_stage1_v3"].to_numpy() if "tcell_stage1_v3" in v3_3b.columns else np.full(len(df3b), np.nan),
        "v5_CD8_v3_Stage2": v3_3b["tcell_stage2_v3"].to_numpy() if "tcell_stage2_v3" in v3_3b.columns else np.full(len(df3b), np.nan),
        "v6_CD8_FaseI_AutoWT": r3b["v6_fase1"],
        "v6_CD8_Full_GPU_AutoWT": r3b["v6_full_gpu"],
    }
    if "bigmhc_im" in raw3b.columns:
        tesla_scores["BigMHC-IM_SOTA"] = raw3b["bigmhc_im"].to_numpy(dtype=float)
    if "prime21" in raw3b.columns:
        tesla_scores["PRIME-2.1"] = raw3b["prime21"].to_numpy(dtype=float)

    tesla_res: dict[str, Any] = {"wt_reconstructed_count": r3b["n_wt_reconstructed"], "n_total": len(df3b), "models": {}}
    prob_3b = {"BigMHC-EL_prob", "BigMHC-IM_SOTA", "v5_CD8_v3_Stage1", "v5_CD8_v3_Stage2", "v6_CD8_FaseI_AutoWT", "v6_CD8_Full_GPU_AutoWT"}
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
            f"    {name:<26} | Pooled={str(auc):<6} | wIntraPat={str(ist_p['weighted_auroc']):<6} "
            f"| Top20={ttif20:2d}/20 | Top50={ttif50:2d}/50 | ECE={ece}",
            flush=True,
        )

    # Track exact rank recovery of the 4 forensic TESLA positive failure cases!
    watch_peps = ["KSFKEIKLW", "KTDTGVHATL", "VRINTARPV", "HALRRHYHL"]
    rank_recovery: dict[str, dict[str, int]] = {}
    for model_lbl, s_vec in [
        ("v5_CD8_v3_Stage2", tesla_scores["v5_CD8_v3_Stage2"]),
        ("v6_CD8_FaseI_AutoWT", r3b["v6_fase1"]),
        ("v6_CD8_Full_GPU_AutoWT", r3b["v6_full_gpu"]),
    ]:
        ord_i = np.argsort(-np.nan_to_num(s_vec, nan=-1e9))
        rk_map = {int(idx): int(pos + 1) for pos, idx in enumerate(ord_i)}
        for wp in watch_peps:
            hits = df3b.index[df3b["peptide"] == wp].tolist()
            if hits:
                rank_recovery.setdefault(wp, {})[model_lbl] = rk_map[hits[0]]
    tesla_res["forensic_rank_recovery"] = rank_recovery
    print(f"    [TESLA WT Reconstructed] {r3b['n_wt_reconstructed']}/{len(df3b)} | Rank recovery: {rank_recovery}", flush=True)
    all_results["clinical_tesla3b"] = tesla_res

    # =========================================================================
    # RETROSPECTIVE BEFORE/AFTER DIAGNOSTICS (EXPLICITLY LABELED NON-VIRGIN!)
    # =========================================================================
    print("\n=== [RETROSPECTIVE DIAGNOSTIC — NON-VIRGIN] Suites 8C (Promiscuous), 8AB (CD4), 9A (Mixed CD8) ===", flush=True)
    # 1. Suite 8C (untouched v4.1 collapse: 0.4530 -> check if 24-locus Pan-Class II fixes it!)
    p8c = ROOT / "data" / "benchmark_h2h" / "lockbox_v4_1" / "lockbox_8c_cd4_promiscuous_virgin.tsv.gz"
    if p8c.exists():
        df8c = pd.read_csv(p8c, sep="\t")
        r8c = _score_cd4_cohort_v6(df8c, adapters4, self_index, cd4_mode="promiscuous_panel", calibration_prior_mode="assay_balanced")
        y8c = df8c["label"].to_numpy(dtype=int)
        is_self8c = df8c["source_organism"].astype(str).str.contains("Homo sapiens|human", case=False, na=False).to_numpy()
        d8c_out = {
            "n_total": len(df8c),
            "v6_Pan24_all_auroc": _safe_auc(y8c, r8c["pan24_joint"]),
            "v6_FaseI_all_auroc": _safe_auc(y8c, r8c["v6_fase1"]),
            "v6_Full_all_auroc": _safe_auc(y8c, r8c["v6_full_hybrid"]),
            "v6_Pan24_foreign_only_auroc": _safe_auc(y8c[~is_self8c], r8c["pan24_joint"][~is_self8c]),
            "v6_Full_foreign_only_auroc": _safe_auc(y8c[~is_self8c], r8c["v6_full_hybrid"][~is_self8c]),
        }
        print(f"    [RETRO 8C] {d8c_out}", flush=True)
        all_results["retrospective_diagnostics"]["retro_8c"] = d8c_out

    # 2. Suite 8A + 8B Experimental 4-digit CD4 (did balanced EL+BA cure the 13x chokehold?)
    p8a = ROOT / "data" / "benchmark_h2h" / "lockbox_v4_1" / "lockbox_8a_cd4_tier1_direct.tsv.gz"
    p8b = ROOT / "data" / "benchmark_h2h" / "lockbox_v4_1" / "lockbox_8b_cd4_experimental_4digit.tsv.gz"
    if p8a.exists() and p8b.exists():
        df8a = pd.read_csv(p8a, sep="\t")
        df8b = pd.read_csv(p8b, sep="\t")
        r8a = _score_cd4_cohort_v6(df8a, adapters4, self_index, cd4_mode="allele_restricted", calibration_prior_mode="assay_balanced")
        r8b = _score_cd4_cohort_v6(df8b, adapters4, self_index, cd4_mode="allele_restricted", calibration_prior_mode="assay_balanced")
        d8ab_out = {
            "8A_v6_FaseI_auroc": _safe_auc(df8a["label"].to_numpy(dtype=int), r8a["v6_fase1"]),
            "8A_v6_Full_auroc": _safe_auc(df8a["label"].to_numpy(dtype=int), r8a["v6_full_hybrid"]),
            "8B_exp_v6_FaseI_auroc": _safe_auc(df8b["label"].to_numpy(dtype=int), r8b["v6_fase1"]),
            "8B_exp_v6_Full_auroc": _safe_auc(df8b["label"].to_numpy(dtype=int), r8b["v6_full_hybrid"]),
        }
        print(f"    [RETRO 8A/8B] {d8ab_out}", flush=True)
        all_results["retrospective_diagnostics"]["retro_8ab"] = d8ab_out

    # 3. Suite 9A (mixed viral+cancer CD8+ where v3 had -0.070 Simpson's paradox!)
    p9a = ROOT / "data" / "benchmark_h2h" / "lockbox_v5" / "lockbox_9a_cd8_exvivo_memory_recall.tsv.gz"
    if p9a.exists():
        df9a = pd.read_csv(p9a, sep="\t")
        r9a = _score_cd8_cohort_v6(df9a, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
        y9a = df9a["label"].to_numpy(dtype=int)
        d9a_out = {
            "n_total": len(df9a),
            "v6_FaseI_auroc": _safe_auc(y9a, r9a["v6_fase1"]),
            "v6_Full_GPU_auroc": _safe_auc(y9a, r9a["v6_full_gpu"]),
            "BigMHC_EL_allele_z_auroc": _safe_auc(y9a, r9a["bigmhc_el_allele_z"]),
        }
        print(f"    [RETRO 9A] {d9a_out}", flush=True)
        all_results["retrospective_diagnostics"]["retro_9a"] = d9a_out

    all_results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json = OUT_DIR / "v6_complete_verification_results.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved complete blind verification results to {out_json} in {all_results['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
