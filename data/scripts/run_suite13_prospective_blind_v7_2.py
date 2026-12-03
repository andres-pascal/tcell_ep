"""SINGLE-SHOT PROSPECTIVE BLIND VALIDATION (2024-2025): Frozen `v7.2-manuscript` vs. Full SOTA on Lockbox Suite 13.

STRICT TIER-1 PROSPECTIVE ANTI-FALLACY PROTOCOL:
1. Verifies SHA-256 hashes of all Suite 13 files against `lockbox_v7_2_suite13_manifest.json` BEFORE reading labels.
2. Uses ONLY already-frozen `v7.2-manuscript` bundles (`models_v7_2/*.joblib`) trained strictly on leak-purged DEV <= 2023.
3. ZERO edits to `src/`, ZERO hyperparameter tuning, ZERO post-hoc threshold changes.
4. Evaluates ALL 3 strictly 2024-2025 de-confounded virgin cohorts:
   - `13A` (`n=209`, 53+/156-, 7 matched strata, 7 HLAs, 2024 pan-viral CD8+, experimental MHC restriction)
   - `13C` (`n=1,111`, 111+/1,000-, 100% uniform 15-mers, 100% Direct Ex Vivo ELISpot, 2024 Mtb CD4+ PBMC)
   - `13D` (`n=66`, 35+/31-, 6 matched strata, 3 independent CEDAR 2024-2025 clinical cancer CD8+ studies, ELISpot/ELISA)
5. Computes 2,000-iteration stratified bootstrap 95% CIs, paired DeLong + bootstrap p-values, global BH-FDR q-values,
   AUPRC, Top-20/Top-50, 10-quantile ECE, Brier, Brier Skill Score (BSS), and conformal CI containment!
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from run_manuscript_master_audit_v7_2 import (  # noqa: E402
    _score_cd4_v72,
    _score_cd8_v72,
    bootstrap_metrics_and_paired,
)
from run_v7_blind_suite11_and_tesla_benchmark import _rank_to_score  # noqa: E402
from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.adapters.benchmark_tools import (  # noqa: E402
    run_bigmhc,
    run_iedb_calis,
    run_iedb_cd4_7allele,
    run_mhcflurry23,
    run_mixmhcpred3,
    run_prime21,
)
from tcell_approach.evaluation.head_to_head import benjamini_hochberg_fdr  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import (  # noqa: E402
    compute_batch_pan_dr_promiscuity,
    compute_batch_pan_locus_promiscuity_v6,
)
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace  # noqa: E402

LOCKBOX_S13 = ROOT / "data" / "benchmark_h2h" / "lockbox_v7_2_suite13"
MODELS_V6 = ROOT / "data" / "benchmark_h2h" / "models_v6"
MODELS_V72 = ROOT / "data" / "benchmark_h2h" / "models_v7_2"
OUT_S13 = ROOT / "outputs" / "benchmark_v7_2" / "suite13_prospective_blind"
OUT_S13.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_ext(fn, df: pd.DataFrame, label: str, **kwargs) -> np.ndarray | None:
    try:
        r = fn(df, **kwargs)
        arr = np.asarray(r.scores[r.primary_col], dtype=np.float64)
        n_ok = int(np.isfinite(arr).sum())
        print(f"    [EXT] {label:<20}: valid={n_ok}/{len(df)} ({r.elapsed_s:.1f}s)", flush=True)
        return arr
    except Exception as exc:
        print(f"    [WARN] {label} failed: {exc}", flush=True)
        return None


def _score_cd8_v6_baseline(
    df: pd.DataFrame,
    adapters8: list[Any],
    self_index: SelfToleranceIndex,
    ext_gpu: BigMHCELGPUExtractor,
    regime: RegimeType,
    cal_mode: str,
) -> np.ndarray:
    cands = [
        PeptideCandidate(
            peptide=str(r["peptide"]).strip().upper(),
            allele=str(r["canonical_allele"]).strip(),
            track=TrackType.CD8,
            regime=regime,
            source_protein_id=str(r.get("source_protein_id") or "unknown"),
        )
        for r in df.to_dict(orient="records")
    ]
    pipe6 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6")
    preds6 = pipe6.score_candidates(cands)
    emb6 = ext_gpu.build_feature_table(
        [c.peptide for c in cands],
        [p.canonical_allele for p in preds6],
        [c.wt_peptide for c in pipe6.last_hydrated_candidates_],
        use_gpu=True,
    )
    for p, er in zip(preds6, emb6.to_dict(orient="records")):
        for k, v in er.items():
            p.features[k] = float(v)
    apply_stage2_bundle_inplace(
        preds6,
        MODELS_V6 / "cd8_stage2_v6_le2023.joblib",
        TrackType.CD8,
        regime,
        HostContext(calibration_prior_mode=cal_mode),
        candidates=pipe6.last_hydrated_candidates_,
    )
    return np.array([p.p_pop_response if p.status == "OK" else np.nan for p in preds6], dtype=np.float64)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 100)
    print("SINGLE-SHOT PROSPECTIVE BLIND EVALUATION (2024-2025): FROZEN `v7.2-manuscript` ON LOCKBOX SUITE 13")
    print("=" * 100, flush=True)

    man_p = LOCKBOX_S13 / "lockbox_v7_2_suite13_manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    sha_ok: dict[str, bool] = {}
    for cid, meta in manifest["cohorts"].items():
        fp = LOCKBOX_S13 / meta["file"]
        assert _sha256(fp) == meta["sha256"], f"SHA-256 MISMATCH on {cid}!"
        sha_ok[cid] = True
    print(f"[SHA-256 VERIFIED] All {len(sha_ok)} prospective 2024-2025 Suite 13 cohorts match sealed manifest!", flush=True)

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    b8 = joblib.load(MODELS_V72 / "cd8_pruned_v7_2_manuscript_le2023.joblib")
    b4_s1 = joblib.load(MODELS_V72 / "cd4_stage1_platt_v7_2_manuscript_le2023.joblib")
    b4_s2 = joblib.load(MODELS_V72 / "cd4_pruned_v7_2_manuscript_le2023.joblib")

    res: dict[str, Any] = {
        "version": "v7.2-manuscript-prospective-suite13-blind",
        "sha256_verified": sha_ok,
        "manifest_summary": manifest["cohorts"],
        "cd4_4digit_public_census": manifest.get("cd4_4digit_2024_2026_public_census", {}),
        "results": {},
        "bh_fdr_summary": [],
    }

    # =========================================================================
    # 1. PROSPECTIVE 13A — 2024 Pan-Viral CD8+ (n=209, 53+/156-, 7 HLAs, 7 matched strata)
    # =========================================================================
    print("\n=== [VIRGIN PROSPECTIVE 2024] SUITE 13A: Pan-Viral CD8+ (n=209, 53+/156-, 7 HLAs, 7 matched strata) ===", flush=True)
    df13a = pd.read_csv(LOCKBOX_S13 / "lockbox_13a_cd8_foreign_2024.tsv.gz", sep="\t")
    r13a = _score_cd8_v72(df13a, adapters8, self_index, ext_gpu, b8, regime_override=RegimeType.VIRAL, calibration_prior_mode="assay_balanced")
    v6_13a = _score_cd8_v6_baseline(df13a, adapters8, self_index, ext_gpu, RegimeType.VIRAL, "assay_balanced")
    # Also legacy v3 Stage-1
    cands13a = [PeptideCandidate(peptide=r["peptide"], allele=r["canonical_allele"], track=TrackType.CD8, regime=RegimeType.VIRAL) for r in df13a.to_dict("records")]
    v3_13a = np.array([p.p_pop_response for p in CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v3").score_candidates(cands13a)], dtype=float)

    scores13a: dict[str, np.ndarray] = {
        "NetMHCpan-4.2_EL": _rank_to_score(r13a["rank_el"]),
        "NetMHCpan-4.2_BA": _rank_to_score(r13a["rank_ba"]),
        "BigMHC-EL_allele_z": r13a["bigmhc_el_allele_z"],
        "v3_CD8_FaseI": v3_13a,
        "v6_CD8_Full_GPU": v6_13a,
        "v7_2_CD8_FaseI": r13a["v72_fase1"],
        "v7_2_CD8_Pruned11_Clean": r13a["v72_pruned11"],
    }
    for ename, fn, kw in [
        ("PRIME-2.1", run_prime21, {}),
        ("MixMHCpred-3.0", run_mixmhcpred3, {}),
        ("MHCflurry-2.3", run_mhcflurry23, {}),
        ("BigMHC-IM_SOTA", run_bigmhc, {"mode": "im"}),
        ("IEDB_Calis", run_iedb_calis, {}),
    ]:
        arr = _safe_ext(fn, df13a, ename, **kw)
        if arr is not None:
            scores13a[ename] = arr

    res["results"]["13A_cd8_foreign_2024"] = bootstrap_metrics_and_paired(
        df13a,
        scores13a,
        group_cols=["pubmed_id", "canonical_allele", "assay_group"],
        prob_keys={"BigMHC-IM_SOTA", "v3_CD8_FaseI", "v6_CD8_Full_GPU", "v7_2_CD8_FaseI", "v7_2_CD8_Pruned11_Clean"},
        pairs_to_test=[
            ("v7_2_CD8_Pruned11_Clean", "NetMHCpan-4.2_EL"),
            ("v7_2_CD8_Pruned11_Clean", "NetMHCpan-4.2_BA"),
            ("v7_2_CD8_Pruned11_Clean", "BigMHC-EL_allele_z"),
            ("v7_2_CD8_Pruned11_Clean", "PRIME-2.1"),
            ("v7_2_CD8_Pruned11_Clean", "MixMHCpred-3.0"),
            ("v7_2_CD8_Pruned11_Clean", "MHCflurry-2.3"),
            ("v7_2_CD8_Pruned11_Clean", "BigMHC-IM_SOTA"),
            ("v7_2_CD8_Pruned11_Clean", "IEDB_Calis"),
            ("v7_2_CD8_Pruned11_Clean", "v3_CD8_FaseI"),
            ("v7_2_CD8_Pruned11_Clean", "v6_CD8_Full_GPU"),
            ("v7_2_CD8_FaseI", "NetMHCpan-4.2_EL"),
            ("v7_2_CD8_FaseI", "BigMHC-IM_SOTA"),
        ],
        n_boot=2000,
        extra_topk=True,
    )
    for k, m in res["results"]["13A_cd8_foreign_2024"]["models"].items():
        print(f"  {k:<25} | Pool={m['pooled_auroc']} {m['pooled_ci95']} | wIntra={m['wintra_auroc']} {m['wintra_ci95']} | AUPRC={m['auprc']} | T20={m['top20']} | qECE={m.get('ece_10quant')} | Brier={m.get('brier')}", flush=True)

    # =========================================================================
    # 2. PROSPECTIVE 13D — 2024-2025 CEDAR Clinical Oncology CD8+ (n=66, 35+/31-, 6 matched strata, 3 studies)
    # =========================================================================
    print("\n=== [VIRGIN PROSPECTIVE 2024-2025] SUITE 13D: CEDAR Clinical Cancer CD8+ (n=66, 35+/31-, 6 strata, 3 studies) ===", flush=True)
    df13d = pd.read_csv(LOCKBOX_S13 / "lockbox_13d_cd8_cancer_cedar_2024_2025.tsv.gz", sep="\t")
    r13d_clin = _score_cd8_v72(df13d, adapters8, self_index, ext_gpu, b8, regime_override=RegimeType.CANCER, calibration_prior_mode="regime_clinical")
    p13d_bal = [p.model_copy(deep=True) for p in r13d_clin["preds"]]
    for p in p13d_bal:
        p.p_pop_response = float(p.features.get("stage1_p_pop_response", p.p_pop_response))
    apply_stage2_bundle_inplace(
        p13d_bal, MODELS_V72 / "cd8_pruned_v7_2_manuscript_le2023.joblib",
        TrackType.CD8, RegimeType.CANCER, HostContext(calibration_prior_mode="assay_balanced"),
        candidates=r13d_clin["hydrated_cands"], preloaded_bundle=b8,
    )
    s13d_bal = np.array([p.p_pop_response for p in p13d_bal], dtype=float)
    v6_13d = _score_cd8_v6_baseline(df13d, adapters8, self_index, ext_gpu, RegimeType.CANCER, "regime_clinical")
    cands13d = [PeptideCandidate(peptide=r["peptide"], allele=r["canonical_allele"], track=TrackType.CD8, regime=RegimeType.CANCER) for r in df13d.to_dict("records")]
    v3_13d = np.array([p.p_pop_response for p in CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v3").score_candidates(cands13d)], dtype=float)
    ci_ok_13d = float(np.mean((r13d_clin["v72_pruned11_low"] <= r13d_clin["v72_pruned11"]) & (r13d_clin["v72_pruned11"] <= r13d_clin["v72_pruned11_high"])))

    scores13d: dict[str, np.ndarray] = {
        "NetMHCpan-4.2_EL": _rank_to_score(r13d_clin["rank_el"]),
        "NetMHCpan-4.2_BA": _rank_to_score(r13d_clin["rank_ba"]),
        "BigMHC-EL_allele_z": r13d_clin["bigmhc_el_allele_z"],
        "v3_CD8_FaseI": v3_13d,
        "v6_CD8_Full_GPU": v6_13d,
        "v7_2_CD8_FaseI": r13d_clin["v72_fase1"],
        "v7_2_CD8_Pruned11_Prior05": r13d_clin["v72_pruned11"],
        "v7_2_CD8_Pruned11_Bal": s13d_bal,
    }
    for ename, fn, kw in [
        ("PRIME-2.1", run_prime21, {}),
        ("MixMHCpred-3.0", run_mixmhcpred3, {}),
        ("MHCflurry-2.3", run_mhcflurry23, {}),
        ("BigMHC-IM_SOTA", run_bigmhc, {"mode": "im"}),
        ("IEDB_Calis", run_iedb_calis, {}),
    ]:
        arr = _safe_ext(fn, df13d, ename, **kw)
        if arr is not None:
            scores13d[ename] = arr

    res["results"]["13D_cd8_cancer_cedar_2024_2025"] = bootstrap_metrics_and_paired(
        df13d,
        scores13d,
        group_cols=["pubmed_id", "canonical_allele", "assay_group"],
        prob_keys={"BigMHC-IM_SOTA", "v3_CD8_FaseI", "v6_CD8_Full_GPU", "v7_2_CD8_FaseI", "v7_2_CD8_Pruned11_Prior05", "v7_2_CD8_Pruned11_Bal"},
        pairs_to_test=[
            ("v7_2_CD8_Pruned11_Prior05", "NetMHCpan-4.2_EL"),
            ("v7_2_CD8_Pruned11_Prior05", "NetMHCpan-4.2_BA"),
            ("v7_2_CD8_Pruned11_Prior05", "BigMHC-EL_allele_z"),
            ("v7_2_CD8_Pruned11_Prior05", "PRIME-2.1"),
            ("v7_2_CD8_Pruned11_Prior05", "MixMHCpred-3.0"),
            ("v7_2_CD8_Pruned11_Prior05", "MHCflurry-2.3"),
            ("v7_2_CD8_Pruned11_Prior05", "BigMHC-IM_SOTA"),
            ("v7_2_CD8_Pruned11_Prior05", "v3_CD8_FaseI"),
            ("v7_2_CD8_Pruned11_Prior05", "v6_CD8_Full_GPU"),
            ("v7_2_CD8_FaseI", "NetMHCpan-4.2_EL"),
            ("v7_2_CD8_FaseI", "BigMHC-IM_SOTA"),
        ],
        n_boot=2000,
        extra_topk=True,
    )
    res["results"]["13D_cd8_cancer_cedar_2024_2025"]["conformal_ci_containment_rate"] = round(ci_ok_13d, 4)
    for k, m in res["results"]["13D_cd8_cancer_cedar_2024_2025"]["models"].items():
        print(f"  {k:<25} | Pool={m['pooled_auroc']} {m['pooled_ci95']} | wIntra={m['wintra_auroc']} {m['wintra_ci95']} | AUPRC={m['auprc']} | T20={m['top20']} | qECE={m.get('ece_10quant')} | Brier={m.get('brier')}", flush=True)

    # =========================================================================
    # 3. PROSPECTIVE 13C — 2024 Mtb H37Rv 15-mer Direct Ex Vivo ELISpot CD4+ PBMC (n=1,111, 111+/1,000-)
    # =========================================================================
    print("\n=== [VIRGIN PROSPECTIVE 2024] SUITE 13C: Mtb Uniform 15-mer Direct Ex Vivo PBMC CD4+ (n=1,111, 111+/1,000-) ===", flush=True)
    df13c = pd.read_csv(LOCKBOX_S13 / "lockbox_13c_cd4_pbmc_15mer_2024.tsv.gz", sep="\t")
    netmhc2_adp = next((a for a in adapters4 if getattr(a, "name", "") == "netmhciipan"), None)
    pan24 = compute_batch_pan_locus_promiscuity_v6(
        df13c["peptide"].tolist(),
        use_netmhciipan_wsl=(netmhc2_adp is not None),
        netmhciipan_binary=getattr(netmhc2_adp, "binary_path", None) if netmhc2_adp is not None else None,
        runner=getattr(netmhc2_adp, "runner", None) if netmhc2_adp is not None else None,
    )
    pan24_el = np.array([pan24[p]["prom_24locus_el_score"] for p in df13c["peptide"].tolist()], dtype=float)
    pan24_ba = np.array([pan24[p]["prom_24locus_ba_score"] for p in df13c["peptide"].tolist()], dtype=float)
    pan24_jt = np.array([pan24[p]["prom_24locus_joint_score"] for p in df13c["peptide"].tolist()], dtype=float)
    pan7_mix = compute_batch_pan_dr_promiscuity(df13c["peptide"].tolist(), use_mixmhc2pred_wsl=True)
    mix2_7dr = np.array([pan7_mix[p]["prom_7allele_score"] for p in df13c["peptide"].tolist()], dtype=float)

    ctx_pb = HostContext(cd4_mode="promiscuous_panel", calibration_prior_mode="assay_balanced")
    cands13c = [
        PeptideCandidate(peptide=r["peptide"], allele="HLA-DRB1*01:01", track=TrackType.CD4, regime=RegimeType.BACTERIAL, source_protein_id=str(r.get("source_protein_id") or "unknown"))
        for r in df13c.to_dict("records")
    ]
    pipe4 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, host_context=ctx_pb, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v7.2")
    preds13c = pipe4.score_candidates(cands13c, host_context=ctx_pb, precomputed_promiscuity_v6=pan24)
    s13c_raw = np.array([float(p.p_teff or p.p_pop_response) for p in preds13c], dtype=float)

    preds13c_cal = [p.model_copy(deep=True) for p in preds13c]
    apply_stage2_bundle_inplace(preds13c_cal, MODELS_V72 / "cd4_pruned_v7_2_manuscript_le2023.joblib", TrackType.CD4, RegimeType.BACTERIAL, ctx_pb, preloaded_bundle=b4_s2)
    s13c_cal = np.array([float(p.p_teff or p.p_pop_response) for p in preds13c_cal], dtype=float)

    # Prior-shifted calibration at 0.10 clinical/panel prior
    preds13c_p10 = [p.model_copy(deep=True) for p in preds13c]
    apply_stage2_bundle_inplace(
        preds13c_p10, MODELS_V72 / "cd4_pruned_v7_2_manuscript_le2023.joblib",
        TrackType.CD4, RegimeType.BACTERIAL, HostContext(cd4_mode="promiscuous_panel", calibration_prior_mode="regime_clinical", target_prevalence=0.10),
        preloaded_bundle=b4_s2,
    )
    s13c_p10 = np.array([float(p.p_teff or p.p_pop_response) for p in preds13c_p10], dtype=float)

    # Legacy v6 buggy dummy-allele baseline (to test PBMC direct bypass prospectively!)
    pipe4_v6 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, host_context=ctx_pb, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v6")
    preds13c_v6 = pipe4_v6.score_candidates(cands13c, host_context=ctx_pb, precomputed_promiscuity_v6=pan24)
    b4_v6 = joblib.load(MODELS_V6 / "cd4_stage2_v6_le2023.joblib")
    # Run the OLD dummy-allele tree directly (what v6 did before the v7.1/v7.2 bypass!)
    X_v6 = pd.DataFrame([{c: float(p.features.get(c, 0.0)) for c in b4_v6["feature_cols"]} for p in preds13c_v6])
    s13c_v6_dummy = np.asarray(b4_v6["reranker"].predict_with_uncertainty(X_v6, override_assay_channel=True)["prob_mean"], dtype=float)

    scores13c: dict[str, np.ndarray] = {
        "MixMHC2pred_7DR": mix2_7dr,
        "Pan24_EL": pan24_el,
        "Pan24_BA": pan24_ba,
        "Pan24_Joint_50_50": pan24_jt,
        "v6_CD4_DummyAllele_Old": s13c_v6_dummy,
        "v7_2_CD4_PBMC_Raw": s13c_raw,
        "v7_2_CD4_PBMC_Cal": s13c_cal,
        "v7_2_CD4_PBMC_Prior10": s13c_p10,
    }
    iedb7 = _safe_ext(run_iedb_cd4_7allele, df13c, "IEDB_7Allele")
    if iedb7 is not None:
        scores13c["IEDB_7Allele"] = iedb7

    res["results"]["13C_cd4_pbmc_15mer_2024"] = bootstrap_metrics_and_paired(
        df13c,
        scores13c,
        group_cols=["pubmed_id", "assay_group"],
        prob_keys={"v6_CD4_DummyAllele_Old", "v7_2_CD4_PBMC_Raw", "v7_2_CD4_PBMC_Cal", "v7_2_CD4_PBMC_Prior10"},
        pairs_to_test=[
            ("v7_2_CD4_PBMC_Raw", "v6_CD4_DummyAllele_Old"),
            ("v7_2_CD4_PBMC_Cal", "v6_CD4_DummyAllele_Old"),
            ("v7_2_CD4_PBMC_Raw", "MixMHC2pred_7DR"),
            ("v7_2_CD4_PBMC_Raw", "IEDB_7Allele"),
            ("v7_2_CD4_PBMC_Raw", "Pan24_EL"),
            ("v7_2_CD4_PBMC_Raw", "Pan24_BA"),
            ("v7_2_CD4_PBMC_Raw", "Pan24_Joint_50_50"),
            ("Pan24_Joint_50_50", "MixMHC2pred_7DR"),
            ("Pan24_Joint_50_50", "IEDB_7Allele"),
        ],
        n_boot=2000,
        extra_topk=True,
    )
    for k, m in res["results"]["13C_cd4_pbmc_15mer_2024"]["models"].items():
        print(f"  {k:<25} | Pool={m['pooled_auroc']} {m['pooled_ci95']} | AUPRC={m['auprc']} | T20={m['top20']} | T50={m['top50']} | qECE={m.get('ece_10quant')} | Brier={m.get('brier')}", flush=True)

    # Save raw scores parquet for full manuscript reproducibility!
    pd.DataFrame({"peptide": df13a["peptide"], "allele": df13a["canonical_allele"], "label": df13a["label"], **scores13a}).to_parquet(OUT_S13 / "suite13a_raw_scores.parquet", index=False)
    pd.DataFrame({"peptide": df13d["peptide"], "allele": df13d["canonical_allele"], "label": df13d["label"], **scores13d}).to_parquet(OUT_S13 / "suite13d_raw_scores.parquet", index=False)
    pd.DataFrame({"peptide": df13c["peptide"], "label": df13c["label"], **scores13c}).to_parquet(OUT_S13 / "suite13c_raw_scores.parquet", index=False)

    # Global BH-FDR across all Suite 13 prospective comparisons
    all_p: list[tuple[str, dict[str, Any]]] = []
    for cid, cdict in res["results"].items():
        for row in cdict["paired"]:
            all_p.append((cid, row))
    q_pool = benjamini_hochberg_fdr([float(r["p_delong_pooled"]) for _, r in all_p])
    w_idx = [i for i, (_, r) in enumerate(all_p) if r.get("p_boot_wintra") is not None]
    q_w = dict(zip(w_idx, benjamini_hochberg_fdr([float(all_p[i][1]["p_boot_wintra"]) for i in w_idx])))
    for i, (cid, row) in enumerate(all_p):
        row["q_bh_pooled"] = round(float(q_pool[i]), 5)
        row["q_bh_wintra"] = round(float(q_w[i]), 5) if i in q_w else None
        res["bh_fdr_summary"].append({"cohort": cid, **row})

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p = OUT_S13 / "suite13_prospective_blind_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[COMPLETE] Saved Suite 13 prospective blind results to {out_p} in {res['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
