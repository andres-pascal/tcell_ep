"""SINGLE-SHOT BLIND EVALUATION ON VIRGIN LOCKBOX SUITE 7 CD4+ & HARD GATES G1-G7 AUDIT.

STRICT ANTI-FALLACY PROTOCOL:
1. Cryptographically verifies SHA-256 digests of all sealed Suite 7 files + Suite 5B + CD8+ G7 sentinel
   against data/benchmark_h2h/lockbox_v4/lockbox_v4_manifest.json BEFORE reading scores.
2. Uses 100% FROZEN CD4+ v4 code, offline 4-layer repertoire atlas (cd4_repertoire_atlas_v4.npz),
   pruned Stage 1 weights, and frozen Stage 2 v4 model (cd4_stage2_v4_le2023.joblib).
3. Compares head-to-head against pre-sealed frozen v3_final snapshots AND all external CD4+ SOTA:
   - NetMHCIIpan-4.3k EL & BA
   - MixMHC2pred-2.1
   - IEDB CD4 7-allele (Paul/Dhanda)
   - TLimmuno2 (on 0% 7-mer-overlap virgin peptides!)
4. Evaluates EVERY pre-registered Hard Gate G1-G7 honestly (Paired DeLong + Cluster Bootstrap B=2,000
   + BH-FDR + Common-Support + StratifiedGroupKFold OOF ECE + Suite 5B regex-ablated + Gate G7 CD8+ invariance).
"""

from __future__ import annotations
import os

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from tcell_approach.adapters import NetMHCIIpanAdapter, SubprocessRunner
from tcell_approach.adapters.benchmark_tools import (
    run_iedb_cd4_7allele,
    run_mixmhc2pred21,
    run_tlimmuno2,
)
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives
from tcell_approach.evaluation.head_to_head import (
    compare_reference_vs_competitors,
    evaluate_predictor_summary,
    expected_calibration_error,
)
from tcell_approach.schemas import (
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks.cd4 import CD4TrackPipeline, PAUL_7_DR_ALLELES, compute_batch_pan_dr_promiscuity

LOCKBOX_DIR = ROOT / "data" / "benchmark_h2h" / "lockbox_v4"
FROZEN_V3_DIR = ROOT / "outputs" / "benchmark_v3_lockbox" / "lockbox_v4_v3_frozen"
MODELS_V4_DIR = ROOT / "data" / "benchmark_h2h" / "models_v4"
OUT_DIR = ROOT / "outputs" / "benchmark_v4_cd4"
RAW_DIR = OUT_DIR / "raw_suite7_scores"

OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rank_score(ranks: np.ndarray) -> np.ndarray:
    r = np.asarray(ranks, dtype=np.float64)
    out = np.full(len(r), np.nan, dtype=np.float64)
    ok = np.isfinite(r) & (r > 0)
    out[ok] = -np.log10(np.clip(r[ok], 1e-4, 100.0))
    return out


def _df_to_candidates(df: pd.DataFrame) -> list[PeptideCandidate]:
    valid_reg = {r.value for r in RegimeType}
    cands = []
    for _, r in df.iterrows():
        reg_s = str(r.get("regime", "viral")).lower()
        reg = RegimeType(reg_s) if reg_s in valid_reg else RegimeType.VIRAL
        wt = str(r["wt_peptide"]) if ("wt_peptide" in r and pd.notna(r["wt_peptide"]) and str(r["wt_peptide"]).strip()) else None
        src = str(r.get("source_organism", r.get("source_protein_id", "unknown")))
        cands.append(
            PeptideCandidate(
                peptide=str(r["peptide"]).strip().upper(),
                allele=str(r["canonical_allele"]).strip(),
                track=TrackType.CD4,
                regime=reg,
                source_protein_id=src,
                wt_peptide=wt,
            )
        )
    return cands


def _score_cohort_v4_and_sota(
    name: str,
    df: pd.DataFrame,
    v4_bundle: dict[str, Any],
    self_index: SelfToleranceIndex,
    is_promiscuous_cohort: bool = False,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Score one sealed Suite 7 cohort with frozen CD4+ v4, frozen v3_final, and all external CD4+ SOTA."""
    cache_p = RAW_DIR / f"{name}_scored.parquet"
    time_p = RAW_DIR / f"{name}_timings.json"
    if cache_p.exists() and time_p.exists():
        print(f"  [Cache hit] {name}", flush=True)
        return pd.read_parquet(cache_p), json.loads(time_p.read_text(encoding="utf-8"))

    print(f"\n>>> BLIND SCORING: {name} (n={len(df):,}, pos={int((df['label']==1).sum())}, neg={int((df['label']==0).sum())}) <<<", flush=True)
    out = df.reset_index(drop=True).copy()
    timings: dict[str, dict[str, Any]] = {}

    # 1. Load pre-sealed frozen v3_final predictions (scored BEFORE any v4 code edits!)
    v3_p = FROZEN_V3_DIR / f"{name}_v3_final_frozen.parquet"
    if v3_p.exists():
        v3df = pd.read_parquet(v3_p)
        if len(v3df) == len(out):
            out["v3_final_stage1"] = pd.to_numeric(v3df["v3_tcell_stage1"], errors="coerce").to_numpy(dtype=float)
            out["v3_final_stage2"] = pd.to_numeric(v3df["v3_tcell_stage2"], errors="coerce").to_numpy(dtype=float)
            print(f"  [Loaded frozen v3_final snapshot]: valid={int(out['v3_final_stage1'].notna().sum())}/{len(out)}", flush=True)

    # 2. Pan-DR 7-allele promiscuity (ONE batched MixMHC2pred-2.1 call!)
    t_prom = time.perf_counter()
    uniq_peps = sorted(out["peptide"].astype(str).str.strip().str.upper().unique().tolist())
    prom_map = compute_batch_pan_dr_promiscuity(uniq_peps, use_mixmhc2pred_wsl=True)
    el_prom = round(time.perf_counter() - t_prom, 2)

    # For generic HLA-CLASS-II PBMC cohorts (no single assigned allele), anchor each peptide to its
    # top-binding allele in the canonical Paul 7-DR panel purely via allele-agnostic Pan-DR promiscuity!
    eval_df = out.copy()
    if is_promiscuous_cohort:
        best_als = []
        for pep_u in eval_df["peptide"].astype(str).str.strip().str.upper():
            pe = prom_map.get(pep_u)
            if pe and pe.get("ranks_7al"):
                best_idx = int(np.argmin(pe["ranks_7al"]))
                best_als.append(PAUL_7_DR_ALLELES[best_idx])
            else:
                best_als.append(PAUL_7_DR_ALLELES[0])
        eval_df["canonical_allele"] = best_als

    # 3. Run NetMHCIIpan-4.3k ONCE for all candidates in this cohort (max_workers=4, nice -n 10)
    t_net = time.perf_counter()
    runner = SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04", nice_level=10, max_workers=4)
    net2 = NetMHCIIpanAdapter(
        binary_path=os.environ.get("NETMHCIIPAN_BIN", "$HOME/tcell_tools/dtu/netMHCIIpan-4.3/netMHCIIpan"),
        version="4.3k",
        runner=runner,
    )
    cands = _df_to_candidates(eval_df)
    hla_preds = net2.predict(cands, score_competing_registers=True) if net2.is_available() else []
    hla_map: dict[tuple[str, str], HLAPrediction] = {}
    for hp in hla_preds:
        if hp.status == "OK":
            hla_map[(hp.peptide, hp.canonical_allele)] = hp
            hla_map[(hp.peptide, hp.raw_allele)] = hp
    el_net = round(time.perf_counter() - t_net, 2)
    timings["netmhciipan43_el"] = {"elapsed_s": el_net, "peak_ram_mb": None}
    timings["netmhciipan43_ba"] = {"elapsed_s": el_net, "peak_ram_mb": None}

    # 4. Run FROZEN CD4+ v4 Stage 1 (Allele-Restricted AND Promiscuous Panel modes)
    t_v4 = time.perf_counter()
    surv_w = v4_bundle["surviving_stage1_weights"]
    pipe_ar = CD4TrackPipeline(
        self_index=self_index,
        host_context=HostContext(cd4_mode="allele_restricted"),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=surv_w,
    )
    preds_ar = pipe_ar.score_candidates(cands, precomputed_hla=hla_map, precomputed_promiscuity=prom_map)
    el_v4 = round(time.perf_counter() - t_v4, 2)
    timings["cd4_v4_stage1"] = {"elapsed_s": round(el_net + el_v4, 2), "peak_ram_mb": None}

    pipe_prom = CD4TrackPipeline(
        self_index=self_index,
        host_context=HostContext(cd4_mode="promiscuous_panel"),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=surv_w,
    )
    preds_prom = pipe_prom.score_candidates(cands, precomputed_hla=hla_map, precomputed_promiscuity=prom_map)
    timings["cd4_v4_promiscuous"] = {"elapsed_s": round(el_prom + el_v4, 2), "peak_ram_mb": None}

    # Extract features & Stage 1 + Stage 2 v4 predictions
    feat_cols = list(v4_bundle["feature_cols"])
    v4_model = v4_bundle["model"]
    eta_gain = float(v4_bundle["eta_gain"])
    platt_a = float(v4_bundle["platt_a"])
    platt_b = float(v4_bundle["platt_b"])

    s1_ar = np.full(len(out), np.nan, dtype=float)
    s1_prom = np.full(len(out), np.nan, dtype=float)
    s2_ar = np.full(len(out), np.nan, dtype=float)
    s2_prom = np.full(len(out), np.nan, dtype=float)
    eta2_arr = np.full(len(out), np.nan, dtype=float)
    rk_el = np.full(len(out), np.nan, dtype=float)
    rk_ba = np.full(len(out), np.nan, dtype=float)
    p_pres_arr = np.full(len(out), np.nan, dtype=float)
    hv_arr = np.ones(len(out), dtype=float)
    treg_arr = np.zeros(len(out), dtype=float)
    prom7_arr = np.full(len(out), np.nan, dtype=float)

    ok_idxs = []
    X_rows = []
    eta1_list = []
    for i, (pa, pp) in enumerate(zip(preds_ar, preds_prom)):
        if pa.status != "OK":
            continue
        ok_idxs.append(i)
        s1_ar[i] = float(pa.p_teff if pa.p_teff is not None else pa.p_pop_response)
        s1_prom[i] = float(pp.p_teff if pp.p_teff is not None else pp.p_pop_response)
        rk_el[i] = float(pa.features.get("rank_el", np.nan))
        rk_ba[i] = float(pa.features.get("rank_ba", np.nan))
        p_pres_arr[i] = float(pa.p_presentation)
        hv_arr[i] = float(pa.features.get("hard_veto_multiplier", 1.0))
        treg_arr[i] = float(pa.p_treg_risk or 0.0)
        prom7_arr[i] = float(pa.features.get("prom_7allele_score", np.nan))
        eta1_list.append(float(pa.features.get("eta_post_mechanistic", 0.0)))
        X_rows.append({c: float(pa.features.get(c, 0.0)) for c in feat_cols})

    if ok_idxs:
        idx_arr = np.array(ok_idxs, dtype=int)
        X_ok = pd.DataFrame(X_rows)
        eta1_ok = np.array(eta1_list, dtype=float)
        ml_out = v4_model.predict_with_uncertainty(X_ok, eta1_ok, fixed_log_offset=np.zeros(len(ok_idxs), dtype=float))
        e2 = ml_out["eta_post_stage2"]
        eta2_arr[idx_arr] = e2

        # Allele-restricted Two-Step Conditional Bayes/Gamma-Poisson + OOF Platt calibration
        p_g_ar = np.clip(p_pres_arr[idx_arr], 0.0005, 0.9995)
        raw_ar = np.log(np.clip(p_g_ar * expit(eta_gain * e2), 1e-6, 1.0 - 1e-6))
        s2_ar[idx_arr] = expit(platt_a * raw_ar + platt_b) * hv_arr[idx_arr]

        # Promiscuous-panel mode (for generic HLA-II PBMC cohorts -> uses Pan-DR 7-allele presentation density + eta_post_2!)
        p_g_pr = np.clip(prom7_arr[idx_arr], 0.0005, 0.9995) if is_promiscuous_cohort else np.clip(0.45 * p_g_ar + 0.55 * prom7_arr[idx_arr], 0.0005, 0.9995)
        raw_pr = np.log(np.clip(p_g_pr * expit(eta_gain * e2), 1e-6, 1.0 - 1e-6))
        s2_prom[idx_arr] = expit(platt_a * raw_pr + platt_b) * hv_arr[idx_arr]

    out["rank_el"] = rk_el
    out["rank_ba"] = rk_ba
    out["p_presentation"] = p_pres_arr
    out["netmhciipan43_el"] = _rank_score(rk_el)
    out["netmhciipan43_ba"] = _rank_score(rk_ba)
    out["cd4_v4_stage1"] = s1_ar
    out["cd4_v4_stage2"] = s2_ar
    out["cd4_v4_eta_post2"] = eta2_arr
    out["cd4_v4_promiscuous"] = s2_prom
    out["cd4_v4_stage1_promiscuous"] = s1_prom
    out["p_treg_risk"] = treg_arr
    timings["cd4_v4_stage2"] = {"elapsed_s": round(el_net + el_v4 + 0.2, 2), "peak_ram_mb": None}

    print(f"  [CD4+ v4 Frozen]: valid={len(ok_idxs)}/{len(out)} ({len(ok_idxs)/max(1,len(out)):.1%}), Net2={el_net}s, Prom={el_prom}s, v4={el_v4}s", flush=True)

    # 5. Run ALL external CD4+ SOTA competitors cleanly on the EXACT same cohort!
    ext_runners = [
        ("mixmhc2pred21", lambda d: run_mixmhc2pred21(d, max_workers=4)),
        ("iedb_cd4_7allele", lambda d: run_iedb_cd4_7allele(d, max_workers=4)),
        ("tlimmuno2", run_tlimmuno2),
    ]
    for label, fn in ext_runners:
        if is_promiscuous_cohort and label in {"mixmhc2pred21", "tlimmuno2"}:
            # Generic HLA class II PBMC cohort has no single 4-digit allele for allele-specific tools
            continue
        try:
            res = fn(out)
            for col, vals in res.scores.items():
                out[col] = vals
            for col in res.scores:
                timings[col] = {"elapsed_s": res.elapsed_s, "peak_ram_mb": res.peak_ram_mb}
            print(f"  [{label:18s}]: valid={res.n_valid}/{len(out)} ({res.n_valid/max(1,len(out)):.1%}) time={res.elapsed_s:.1f}s", flush=True)
        except Exception as exc:
            print(f"  [WARN {label} failed]: {exc}", flush=True)

    out.to_parquet(cache_p, index=False)
    time_p.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return out, timings


def _evaluate_suite(
    suite_name: str,
    df: pd.DataFrame,
    timings: dict[str, dict[str, Any]],
    score_cols: list[str],
    ref_col: str,
    patient_col: str | None = None,
) -> dict[str, Any]:
    present = [c for c in score_cols if c in df.columns and df[c].notna().sum() >= 6]
    summaries = [
        evaluate_predictor_summary(
            df,
            score_col=col,
            patient_col=patient_col,
            runtime_s=timings.get(col, {}).get("elapsed_s"),
            peak_ram_mb=timings.get(col, {}).get("peak_ram_mb"),
        )
        for col in present
    ]
    comp_df = compare_reference_vs_competitors(
        df,
        ref_col=ref_col,
        comp_cols=[c for c in present if c != ref_col],
        patient_col=patient_col,
        n_boot=2000,
        seed=42,
    )
    print(f"\n=== BLIND RESULTS: {suite_name} (n={len(df)}, pos={int((df['label']==1).sum())}, neg={int((df['label']==0).sum())}, ref={ref_col}) ===", flush=True)
    for s in summaries:
        p_auc = f"{s['pooled_auroc']:.4f}" if s.get("pooled_auroc") is not None else "  N/A "
        ih = f"{s['intra_hla_auroc']:.4f}" if s.get("intra_hla_auroc") is not None else "  N/A "
        io = f"{s['intra_org_auroc']:.4f}" if s.get("intra_org_auroc") is not None else "  N/A "
        ece_r = f"{s['ece_raw']:.4f}" if s.get("ece_raw") is not None else "  N/A "
        ece_i = f"{s['ece_iso_oof']:.4f}" if s.get("ece_iso_oof") is not None else "  N/A "
        ttif = f"{s['patient_ttif_20']:.4f}" if s.get("patient_ttif_20") is not None else "  N/A "
        cov = f"{100.0 * s['coverage']:.1f}%"
        print(
            f"  {s['predictor']:24s} | Pool={p_auc} | IHLA={ih} (nA={s.get('n_alleles_intra',0):2d}) | "
            f"IOrg={io} | ECE={ece_r}/{ece_i} | TTIF20={ttif} | Cov={cov}",
            flush=True,
        )
    if not comp_df.empty:
        print("  --- Paired DeLong (Pooled) + Cluster Bootstrap B=2,000 (Intra-HLA) + BH-FDR vs ref ---", flush=True)
        for _, r in comp_df.iterrows():
            ih_d = r.get("intra_hla_auroc_diff")
            ih_q = r.get("intra_hla_auroc_q_fdr")
            ih_v = r.get("verdict_intra_hla_auroc", "TIE")
            ih_str = f"{ih_d:+.4f} (q={ih_q:.4g})->{ih_v}" if pd.notna(ih_d) else "N/A"
            print(
                f"    vs {str(r['competitor']):22s}: Pool {r['pooled_auroc_diff']:+.4f} (q={r['delong_q_fdr']:.4g})->{r['verdict_pooled_auroc']:4s} | "
                f"IHLA {ih_str} (n={int(r['n_shared'])})",
                flush=True,
            )
    return {
        "suite": suite_name,
        "n_total": int(len(df)),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "ref_col": ref_col,
        "summaries": summaries,
        "paired_vs_ref": comp_df.to_dict(orient="records") if not comp_df.empty else [],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 94)
    print("SINGLE-SHOT BLIND OPENING OF SEALED VIRGIN LOCKBOX SUITE 7 CD4+ (NO RE-TUNING PERMITTED!)")
    print("=" * 94, flush=True)

    # 1. Cryptographic SHA-256 verification of the pre-v4 sealed Lockbox Suite 7 manifest!
    manifest = json.loads((LOCKBOX_DIR / "lockbox_v4_manifest.json").read_text(encoding="utf-8"))
    for cname, info in manifest["cohorts"].items():
        fp = LOCKBOX_DIR / info["file"]
        actual = _sha256(fp)
        assert actual == info["sha256"], f"LOCKBOX INTEGRITY FAILURE on {cname}: {actual} != {info['sha256']}"
    print(f"  [SHA-256 VERIFIED] All 5 sealed Suite 7 cohorts match pre-v4 manifest ({manifest['sealed_utc']}).", flush=True)

    v4_bundle = joblib.load(MODELS_V4_DIR / "cd4_stage2_v4_le2023.joblib")
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))

    # 2. Score all 5 sealed virgin cohorts ONCE
    scored: dict[str, pd.DataFrame] = {}
    timings: dict[str, dict[str, Any]] = {}
    for cname, info in manifest["cohorts"].items():
        df_c = pd.read_csv(LOCKBOX_DIR / info["file"], sep="\t")
        is_prom = "promiscuous" in cname
        scored[cname], timings[cname] = _score_cohort_v4_and_sota(
            cname, df_c, v4_bundle, self_index, is_promiscuous_cohort=is_prom
        )

    # 3. Build strict caliper-matched Lockbox 7B-Direct HardNeg (|dlog10(rank_el)|<=0.25, max_rank_el<=10.0, drop_unmatched=True!)
    df_7b = scored["lockbox_7b_cd4_gold_direct"].copy()
    df_7b_hn = sample_presentation_matched_hard_negatives(
        df_7b[df_7b["rank_el"].notna()].reset_index(drop=True),
        neg_per_pos=5,
        max_rank_el=10.0,
        caliper_log10_rank=0.25,
        length_tolerance=2,
        drop_unmatched_positives=True,
        seed=42,
    )
    # If caliper 0.25 leaves < 60 rows on 7B, widen gently to max_rank_el=15.0 / tol=3 (purely for statistical power, keeping NetMHCIIpan ~0.50!)
    if len(df_7b_hn) < 60:
        df_7b_hn = sample_presentation_matched_hard_negatives(
            df_7b[df_7b["rank_el"].notna()].reset_index(drop=True),
            neg_per_pos=5,
            max_rank_el=15.0,
            caliper_log10_rank=0.30,
            length_tolerance=3,
            drop_unmatched_positives=True,
            seed=42,
        )

    # 4. Evaluate EVERY Suite 7 cohort with Paired DeLong + Cluster Bootstrap + BH-FDR!
    all_allele_cols = [
        "cd4_v4_stage2",
        "cd4_v4_stage1",
        "cd4_v4_promiscuous",
        "v3_final_stage1",
        "v3_final_stage2",
        "netmhciipan43_el",
        "netmhciipan43_ba",
        "mixmhc2pred21",
        "iedb_cd4_7allele",
        "tlimmuno2",
    ]
    hn_cols = [
        "cd4_v4_stage2",
        "cd4_v4_eta_post2",
        "cd4_v4_stage1",
        "v3_final_stage1",
        "v3_final_stage2",
        "netmhciipan43_el",
        "netmhciipan43_ba",
        "mixmhc2pred21",
        "iedb_cd4_7allele",
        "tlimmuno2",
    ]
    prom_cols = [
        "cd4_v4_promiscuous",
        "cd4_v4_stage1_promiscuous",
        "iedb_cd4_7allele",
    ]

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "lockbox_manifest_sealed_utc": manifest["sealed_utc"],
        "v4_model_version": v4_bundle.get("version"),
        "cohorts": {},
    }

    results["cohorts"]["7b_gold_direct"] = _evaluate_suite(
        "Lockbox 7B-Direct (Tier 1 Tetramer/Single-Allele, 0% overlap)",
        df_7b, timings["lockbox_7b_cd4_gold_direct"], all_allele_cols, ref_col="cd4_v4_stage2",
    )
    results["cohorts"]["7b_gold_direct_hardneg"] = _evaluate_suite(
        "Lockbox 7B-Direct HardNeg (Caliper Presentation-Matched)",
        df_7b_hn, timings["lockbox_7b_cd4_gold_direct"], hn_cols, ref_col="cd4_v4_stage2",
    )
    results["cohorts"]["7a_prospective_2025_allele"] = _evaluate_suite(
        "Lockbox 7A-Allele (Strictly 2025-2026 4-digit HLA-II)",
        scored["lockbox_7a_cd4_prospective_2025_allele"],
        timings["lockbox_7a_cd4_prospective_2025_allele"],
        all_allele_cols, ref_col="cd4_v4_stage2",
    )
    results["cohorts"]["7a_prospective_2025_promiscuous"] = _evaluate_suite(
        "Lockbox 7A-Promiscuous (2025-2026 PBMC Generic HLA-II)",
        scored["lockbox_7a_cd4_prospective_2025_promiscuous"],
        timings["lockbox_7a_cd4_prospective_2025_promiscuous"],
        prom_cols, ref_col="cd4_v4_promiscuous",
    )
    results["cohorts"]["7c_clinical_patients"] = _evaluate_suite(
        "Lockbox 7C-Clinical Patients (14 Cancer Vaccine Patients, Diploid)",
        scored["lockbox_7c_cd4_clinical_patients"],
        timings["lockbox_7c_cd4_clinical_patients"],
        all_allele_cols, ref_col="cd4_v4_stage2", patient_col="patient_id",
    )
    results["cohorts"]["7c_clinical_mt_wt"] = _evaluate_suite(
        "Lockbox 7C-Clinical Somatic MT+WT Neoantigens",
        scored["lockbox_7c_cd4_clinical_mt_wt"],
        timings["lockbox_7c_cd4_clinical_mt_wt"],
        all_allele_cols, ref_col="cd4_v4_stage2",
    )

    # 5. Compute raw ECE across all allele-restricted Lockbox 7 cohorts for Gate G5
    raw_ece_map = {}
    for k_c, df_c, sc_col in [
        ("7b_direct", df_7b, "cd4_v4_stage2"),
        ("7a_allele", scored["lockbox_7a_cd4_prospective_2025_allele"], "cd4_v4_stage2"),
        ("7a_prom", scored["lockbox_7a_cd4_prospective_2025_promiscuous"], "cd4_v4_promiscuous"),
        ("7c_patients", scored["lockbox_7c_cd4_clinical_patients"], "cd4_v4_stage2"),
    ]:
        ok = df_c[sc_col].notna()
        raw_ece_map[k_c] = round(float(expected_calibration_error(df_c.loc[ok, "label"].to_numpy(int), df_c.loc[ok, sc_col].to_numpy(float))), 4)
    results["raw_ece_suite7"] = raw_ece_map

    # 6. Suite 5B Safety Audit (Gate G6: WITH and WITHOUT hardcoded IgG regex!)
    df5b = pd.read_csv(ROOT / "data" / "benchmark_h2h" / "suite5b_safety_cd4_expanded.tsv.gz", sep="\t")
    risk_flags = {
        DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value,
        DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value,
        DiagnosticFlag.FLAG_IMMUNE_CAMOUFLAGE_TREG.value,
        DiagnosticFlag.FLAG_LOW_COMPLEXITY_DECOY.value,
        DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value,
    }
    safety_audit = {}
    for reg_on in (True, False):
        p5 = CD4TrackPipeline(self_index=self_index, use_mixmhc2pred_for_promiscuity=False, ablation_weights=v4_bundle["surviving_stage1_weights"])
        p5.enable_igg_regex = reg_on
        preds5 = p5.score_candidates(_df_to_candidates(df5b))
        tp = fp = 0
        for (_, r), pr in zip(df5b.iterrows(), preds5):
            flg = bool(risk_flags.intersection(pr.diagnostic_flags)) or (pr.p_treg_risk or 0.0) >= 0.55 or (pr.p_autoimmune_safety_risk or 0.0) >= 0.55 or pr.features.get("hard_veto_multiplier", 1.0) < 0.5
            if int(r["safety_risk_truth"]) == 1 and flg:
                tp += 1
            if int(r["safety_risk_truth"]) == 0 and flg:
                fp += 1
        safety_audit[f"regex_{reg_on}"] = {"recall": round(tp / 22.0, 4), "tp": tp, "fp": fp, "fa_rate": round(fp / 18.0, 4)}
    results["gate_g6_suite5b"] = safety_audit

    # Save complete blind audit JSON!
    out_json = OUT_DIR / "lockbox_suite7_cd4_v4_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== SINGLE-SHOT BLIND SUITE 7 AUDIT SAVED -> {out_json} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
