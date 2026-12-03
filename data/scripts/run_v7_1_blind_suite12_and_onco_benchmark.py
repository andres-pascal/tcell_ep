"""Single-Shot Blind Verification of v7.1 Pruned (-78% noise) + Unified Engine on:
  1. [VIRGIN] SHA-256 Sealed Regime-Separated Lockbox Suite 12 (12A Foreign CD8+, 12C PBMC CD4+, 12D Cancer CD8+)
  2. [CLINICAL ONCOLOGY] TESLA 3B (n=520, 26 validated neoantigens) & Uncontaminated MANAFEST 3A (n=837, 167 pos)
  3. [RETROSPECTIVE — NON-VIRGIN] Suite 11 (11A-11D) before/after pruning progression

STRICT ANTI-FALLACY PROTOCOL:
- Verifies SHA-256 hashes of all Suite 12 files against `lockbox_v7_1_suite12_manifest.json` BEFORE reading labels.
- Uses ONLY frozen `v7.1` bundles trained strictly on `DEV <= 2023`. ZERO tuning on Suites 11-12, TESLA, or MANAFEST!
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from run_v7_blind_suite11_and_tesla_benchmark import (  # noqa: E402
    _eval_predictor_table,
    _parse_regime,
    _rank_to_score,
    _run_bigmhc_im_external,
    _safe_auc,
)
from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.evaluation.head_to_head import expected_calibration_error  # noqa: E402
from tcell_approach.evaluation.metrics import weighted_intra_stratum_auroc  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace  # noqa: E402

LOCKBOX_V71 = ROOT / "data" / "benchmark_h2h" / "lockbox_v7_1"
FROZEN_S12 = ROOT / "outputs" / "benchmark_v7_1" / "suite12_frozen_baselines"
LOCKBOX_V7 = ROOT / "data" / "benchmark_h2h" / "lockbox_v7"
FROZEN_S11 = ROOT / "outputs" / "benchmark_v7" / "suite11_frozen_v6_baselines"
MODELS_V71 = ROOT / "data" / "benchmark_h2h" / "models_v7_1"
OUT_V71 = ROOT / "outputs" / "benchmark_v7_1"
OUT_V71.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _score_cd8_v71(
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
    pipe = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v7.1")
    preds = pipe.score_candidates(cands)
    s1 = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in preds], dtype=np.float64)
    rk_el = np.array([float(p.features.get("rank_el", np.nan)) for p in preds], dtype=np.float64)
    rk_ba = np.array([float(p.features.get("rank_ba", np.nan)) for p in preds], dtype=np.float64)

    emb_df = ext_gpu.build_feature_table(
        peptides=[c.peptide for c in cands],
        alleles=[p.canonical_allele for p in preds],
        wt_peptides=[None] * len(cands),
        use_gpu=True,
    )
    for p, er in zip(preds, emb_df.to_dict(orient="records")):
        for k, v in er.items():
            p.features[k] = float(v)

    reg_s2 = regime_override if regime_override is not None else RegimeType.VIRAL
    ctx = HostContext(calibration_prior_mode=calibration_prior_mode, target_prevalence=target_prevalence)
    apply_stage2_bundle_inplace(
        preds, MODELS_V71 / "cd8_pruned_v7_1_le2023.joblib", TrackType.CD8, reg_s2, ctx, candidates=pipe.last_hydrated_candidates_
    )
    s2 = np.array([p.p_pop_response if p.status == "OK" else np.nan for p in preds], dtype=np.float64)
    return {
        "v71_fase1": s1,
        "v71_pruned12": s2,
        "rank_el": rk_el,
        "rank_ba": rk_ba,
        "bigmhc_el_allele_z": emb_df["bigmhc_el_logit_allele_z"].to_numpy(dtype=np.float64),
        "preds": preds,
    }


def _score_cd4_v71(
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
    pipe = CD4TrackPipeline(
        adapters=adapters4, self_index=self_index, host_context=ctx,
        compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v7.1",
    )
    preds = pipe.score_candidates(cands, host_context=ctx, precomputed_promiscuity_v6=pan24)
    s1_raw = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in preds], dtype=np.float64)

    # Copy for Stage-1 Platt calibrated bundle
    preds_s1cal = [p.model_copy(deep=True) for p in preds]
    reg_s2 = regime_override if regime_override is not None else RegimeType.VIRAL
    apply_stage2_bundle_inplace(preds_s1cal, MODELS_V71 / "cd4_stage1_platt_v7_1_le2023.joblib", TrackType.CD4, reg_s2, ctx)
    s1_cal = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in preds_s1cal], dtype=np.float64)

    # Pruned 13-feature core (automatically executes direct PBMC bypass with calibrated Pan24_Joint 50/50 in PBMC mode!)
    apply_stage2_bundle_inplace(preds, MODELS_V71 / "cd4_pruned_v7_1_le2023.joblib", TrackType.CD4, reg_s2, ctx)
    s2 = np.array([float(p.p_teff or p.p_pop_response) if p.status == "OK" else np.nan for p in preds], dtype=np.float64)
    return {"v71_fase1_raw": s1_raw, "v71_fase1_platt": s1_cal, "v71_pruned13": s2}


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 100)
    print("SINGLE-SHOT BLIND VERIFICATION: v7.1 PRUNED (-78%) ON VIRGIN SUITE 12 + TESLA 3B + MANAFEST 3A + RETRO SUITE 11")
    print("=" * 100, flush=True)

    manifest = json.loads((LOCKBOX_V71 / "lockbox_v7_1_suite12_manifest.json").read_text(encoding="utf-8"))
    sha_ok: dict[str, bool] = {}
    for cid, meta in manifest["cohorts"].items():
        fp = LOCKBOX_V71 / meta["file"]
        assert _sha256(fp) == meta["sha256"], f"SHA-256 MISMATCH on {cid}"
        sha_ok[cid] = True
    print(f"[SHA-256 VERIFIED] All {len(sha_ok)} Virgin Suite 12 cohorts match sealed pre-code manifest!", flush=True)

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    res: dict[str, Any] = {
        "sha256_verified": sha_ok,
        "virgin_suite12": {},
        "clinical_oncology": {},
        "retrospective_suite11": {},
    }

    # --- [VIRGIN] 12A: Foreign CD8+ (n=130) ---
    print("\n=== [VIRGIN] SUITE 12A: Foreign-Only 2-Class CD8+ (n=130) ===", flush=True)
    df12a = pd.read_csv(LOCKBOX_V71 / "lockbox_12a_cd8_foreign_twoclass.tsv.gz", sep="\t")
    fb12a = pd.read_parquet(FROZEN_S12 / "lockbox_12a_cd8_foreign_twoclass_frozen_baselines.parquet")
    df12a["rank_el"] = fb12a["rank_el"].to_numpy()
    df12a["rank_ba"] = fb12a["rank_ba"].to_numpy()
    r12a = _score_cd8_v71(df12a, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
    bm_12a = _run_bigmhc_im_external(df12a["peptide"].tolist(), df12a["canonical_allele"].tolist())
    res["virgin_suite12"]["12A_cd8_foreign"] = _eval_predictor_table(
        df12a,
        {
            "NetMHCpan-4.2_EL": _rank_to_score(fb12a["rank_el"].to_numpy()),
            "NetMHCpan-4.2_BA": _rank_to_score(fb12a["rank_ba"].to_numpy()),
            "BigMHC-IM_SOTA": bm_12a,
            "v6_CD8_Full_GPU": fb12a["v6_full_gpu"].to_numpy(),
            "v7_CD8_Full_CrossAttn": fb12a["v7_full_crossattn"].to_numpy(),
            "v7_1_CD8_FaseI_Pruned": r12a["v71_fase1"],
            "v7_1_CD8_Pruned12_Core": r12a["v71_pruned12"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"BigMHC-IM_SOTA", "v6_CD8_Full_GPU", "v7_CD8_Full_CrossAttn", "v7_1_CD8_FaseI_Pruned", "v7_1_CD8_Pruned12_Core"},
        ref_key="v6_CD8_Full_GPU",
        has_donor_rk=True,
    )

    # --- [VIRGIN] 12C: PBMC Foreign CD4+ (n=759, 20 studies!) ---
    print("\n=== [VIRGIN] SUITE 12C: Untyped PBMC Foreign-Only 2-Class CD4+ (n=759, 20 studies) ===", flush=True)
    df12c = pd.read_csv(LOCKBOX_V71 / "lockbox_12c_cd4_pbmc_foreign_twoclass.tsv.gz", sep="\t")
    fb12c = pd.read_parquet(FROZEN_S12 / "lockbox_12c_cd4_pbmc_foreign_twoclass_frozen_baselines.parquet")
    df12c["rank_el"] = fb12c["rank_el"].to_numpy()
    df12c["rank_ba"] = fb12c["rank_ba"].to_numpy()
    r12c = _score_cd4_v71(df12c, adapters4, self_index, cd4_mode="promiscuous_panel", calibration_prior_mode="assay_balanced")
    res["virgin_suite12"]["12C_cd4_pbmc_foreign"] = _eval_predictor_table(
        df12c,
        {
            "Pan24_EL": fb12c["pan24_el"].to_numpy(),
            "Pan24_BA": fb12c["pan24_ba"].to_numpy(),
            "Pan24_Joint_50_50": fb12c["pan24_joint"].to_numpy(),
            "v6_CD4_Prom_FaseI": fb12c["v6_fase1"].to_numpy(),
            "v6_CD4_Prom_Full_Buggy": fb12c["v6_full_hybrid"].to_numpy(),
            "v7_CD4_Prom_Direct_70BA": fb12c["v7_full_crossattn"].to_numpy(),
            "v7_1_CD4_Prom_Direct_50_50": r12c["v71_fase1_raw"],
            "v7_1_CD4_Prom_Calibrated": r12c["v71_pruned13"],
        },
        group_cols=["pubmed_id"],
        prob_keys={"v6_CD4_Prom_FaseI", "v6_CD4_Prom_Full_Buggy", "v7_CD4_Prom_Direct_70BA", "v7_1_CD4_Prom_Direct_50_50", "v7_1_CD4_Prom_Calibrated"},
        ref_key="v6_CD4_Prom_Full_Buggy",
        has_donor_rk=True,
    )

    # --- [VIRGIN] 12D: Uncontaminated Virgin Clinical Cancer Neoantigens CD8+ (n=179, 6 studies!) ---
    print("\n=== [VIRGIN] SUITE 12D: Virgin Cancer-Only 2-Class CD8+ Neoantigens (n=179, 6 studies, 13 alleles) ===", flush=True)
    df12d = pd.read_csv(LOCKBOX_V71 / "lockbox_12d_cd8_cancer_twoclass.tsv.gz", sep="\t")
    fb12d = pd.read_parquet(FROZEN_S12 / "lockbox_12d_cd8_cancer_twoclass_frozen_baselines.parquet")
    df12d["rank_el"] = fb12d["rank_el"].to_numpy()
    df12d["rank_ba"] = fb12d["rank_ba"].to_numpy()
    r12d = _score_cd8_v71(
        df12d, adapters8, self_index, ext_gpu,
        regime_override=RegimeType.CANCER, calibration_prior_mode="assay_balanced",
    )
    bm_12d = _run_bigmhc_im_external(df12d["peptide"].tolist(), df12d["canonical_allele"].tolist())
    res["virgin_suite12"]["12D_cd8_cancer_virgin"] = _eval_predictor_table(
        df12d,
        {
            "NetMHCpan-4.2_EL": _rank_to_score(fb12d["rank_el"].to_numpy()),
            "NetMHCpan-4.2_BA": _rank_to_score(fb12d["rank_ba"].to_numpy()),
            "BigMHC-EL_allele_z": fb12d["bigmhc_el_allele_z"].to_numpy(),
            "BigMHC-IM_SOTA": bm_12d,
            "v6_CD8_FaseI": fb12d["v6_fase1"].to_numpy(),
            "v6_CD8_Full_GPU": fb12d["v6_full_gpu"].to_numpy(),
            "v7_CD8_FaseI": fb12d["v7_fase1"].to_numpy(),
            "v7_CD8_Full_CrossAttn_OOD": fb12d["v7_full_crossattn"].to_numpy(),
            "v7_1_CD8_FaseI_Pruned": r12d["v71_fase1"],
            "v7_1_CD8_Pruned12_Core": r12d["v71_pruned12"],
        },
        group_cols=["pubmed_id", "canonical_allele"],
        prob_keys={"BigMHC-IM_SOTA", "v6_CD8_FaseI", "v6_CD8_Full_GPU", "v7_CD8_FaseI", "v7_CD8_Full_CrossAttn_OOD", "v7_1_CD8_FaseI_Pruned", "v7_1_CD8_Pruned12_Core"},
        ref_key="v7_CD8_Full_CrossAttn_OOD",
        has_donor_rk=True,
    )

    # --- [CLINICAL ONCOLOGY] TESLA 3B (n=520) ---
    print("\n=== [CLINICAL] TESLA 3B (n=520, 26 validated neoantigens): Did -78% Pruning Cure the v7.0 Drop? ===", flush=True)
    df3b = pd.read_csv(ROOT / "data" / "benchmark_h2h" / "suite3b_tesla_patients.tsv.gz", sep="\t")
    raw3b = pd.read_parquet(ROOT / "outputs" / "benchmark_h2h" / "raw_scores" / "suite3b_tesla_patients.parquet")
    r3b = _score_cd8_v71(
        df3b, adapters8, self_index, ext_gpu,
        regime_override=RegimeType.CANCER, calibration_prior_mode="regime_clinical", target_prevalence=0.06,
    )
    y3b = df3b["label"].to_numpy(dtype=int)
    t3b_out: dict[str, Any] = {}
    for name, s, is_p in [
        ("NetMHCpan-4.2_EL", _rank_to_score(r3b["rank_el"]), False),
        ("PRIME-2.1", raw3b["prime21"].to_numpy(dtype=float), False),
        ("BigMHC-IM_CONTAMINATED", raw3b["bigmhc_im"].to_numpy(dtype=float), True),
        ("v7_1_CD8_FaseI_Pruned", r3b["v71_fase1"], True),
        ("v7_1_CD8_Pruned12_Core", r3b["v71_pruned12"], True),
    ]:
        auc = _safe_auc(y3b, s)
        df_t = df3b.copy()
        df_t["_sc"] = s
        wp = weighted_intra_stratum_auroc(df_t, score_col="_sc", group_cols=["patient_id"])["weighted_auroc"]
        ord_i = np.argsort(-np.nan_to_num(s, nan=-1e9))
        t20, t50 = int(np.sum(y3b[ord_i[:20]])), int(np.sum(y3b[ord_i[:50]]))
        ece = round(float(expected_calibration_error(y3b, np.clip(s, 0.0, 1.0))), 4) if is_p else None
        t3b_out[name] = {"pooled_auroc": auc, "wIntraPat": wp, "top20": t20, "top50": t50, "ece_raw": ece}
        print(f"    {name:<26} | Pooled={auc} | wIntraPat={wp} | Top20={t20:2d}/20 | Top50={t50:2d}/50 | ECE={ece}", flush=True)
    res["clinical_oncology"]["tesla_3b"] = t3b_out

    # --- [CLINICAL ONCOLOGY — UNCONTAMINATED] Suite 3A MANAFEST (n=837, 167 pos, 43 HLAs) ---
    p3a = ROOT / "data" / "benchmark_h2h" / "suite3a_manafest_mt_wt.tsv.gz"
    raw3a_p = ROOT / "outputs" / "benchmark_h2h" / "raw_scores" / "suite3a_manafest.parquet"
    if p3a.exists() and raw3a_p.exists():
        print("\n=== [CLINICAL — UNCONTAMINATED] SUITE 3A MANAFEST (n=837, 167 pos, 43 HLAs) ===", flush=True)
        df3a = pd.read_csv(p3a, sep="\t")
        raw3a = pd.read_parquet(raw3a_p)
        r3a = _score_cd8_v71(
            df3a, adapters8, self_index, ext_gpu,
            regime_override=RegimeType.CANCER, calibration_prior_mode="assay_balanced",
        )
        m3a_scores: dict[str, np.ndarray] = {
            "NetMHCpan-4.2_EL": _rank_to_score(r3a["rank_el"]),
            "NetMHCpan-4.2_BA": _rank_to_score(r3a["rank_ba"]),
            "BigMHC-EL_allele_z": r3a["bigmhc_el_allele_z"],
            "v7_1_CD8_FaseI_Pruned": r3a["v71_fase1"],
            "v7_1_CD8_Pruned12_Core": r3a["v71_pruned12"],
        }
        if "bigmhc_im" in raw3a.columns:
            m3a_scores["BigMHC-IM_SOTA_Clean"] = raw3a["bigmhc_im"].to_numpy(dtype=float)
        if "prime21" in raw3a.columns:
            m3a_scores["PRIME-2.1"] = raw3a["prime21"].to_numpy(dtype=float)
        df3a["rank_el"] = r3a["rank_el"]
        df3a["rank_ba"] = r3a["rank_ba"]
        res["clinical_oncology"]["manafest_3a"] = _eval_predictor_table(
            df3a,
            m3a_scores,
            group_cols=["canonical_allele"],
            prob_keys={"BigMHC-IM_SOTA_Clean", "v7_1_CD8_FaseI_Pruned", "v7_1_CD8_Pruned12_Core"},
            ref_key="BigMHC-IM_SOTA_Clean" if "BigMHC-IM_SOTA_Clean" in m3a_scores else None,
            has_donor_rk=False,
        )

    # --- [RETROSPECTIVE — NON-VIRGIN] Suite 11 (11A-11D) Before/After Pruning ---
    print("\n=== [RETROSPECTIVE — NON-VIRGIN] Suite 11 (11A-11D) Before/After v7.1 Pruning ===", flush=True)
    for tag, fn, trk, mode, gcols in [
        ("11A_cd8_foreign", "lockbox_11a_cd8_foreign_twoclass.tsv.gz", "cd8", "allele_restricted", ["pubmed_id", "canonical_allele"]),
        ("11B_cd4_4digit", "lockbox_11b_cd4_foreign_twoclass.tsv.gz", "cd4", "allele_restricted", ["pubmed_id", "canonical_allele"]),
        ("11C_cd4_pbmc", "lockbox_11c_cd4_promiscuous_foreign_twoclass.tsv.gz", "cd4", "promiscuous_panel", ["pubmed_id"]),
        ("11D_cd8_multidonor", "lockbox_11d_multidonor_rk_cd8.tsv.gz", "cd8", "allele_restricted", ["pubmed_id", "canonical_allele"]),
    ]:
        df11 = pd.read_csv(LOCKBOX_V7 / fn, sep="\t")
        print(f"  -- [RETRO] {tag} (n={len(df11)}) --", flush=True)
        if trk == "cd8":
            r11 = _score_cd8_v71(df11, adapters8, self_index, ext_gpu, calibration_prior_mode="assay_balanced")
            sc = {"v7_1_FaseI": r11["v71_fase1"], "v7_1_Pruned12_Core": r11["v71_pruned12"]}
        else:
            r11 = _score_cd4_v71(df11, adapters4, self_index, cd4_mode=mode, calibration_prior_mode="assay_balanced")
            sc = {"v7_1_FaseI_Raw": r11["v71_fase1_raw"], "v7_1_FaseI_Platt": r11["v71_fase1_platt"], "v7_1_Pruned13_Core": r11["v71_pruned13"]}
        res["retrospective_suite11"][tag] = _eval_predictor_table(
            df11, sc, group_cols=gcols, rank_el_col=None, rank_ba_col=None, prob_keys=set(sc.keys()),
            has_donor_rk=("n_subjects_tested" in df11.columns and df11["n_subjects_tested"].notna().sum() >= 10),
        )

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p = OUT_V71 / "v7_1_complete_verification_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[COMPLETE] Saved v7.1 blind verification results to {out_p} in {res['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
