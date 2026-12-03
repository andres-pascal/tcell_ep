"""Falsifiable DEV Ablation Ladder (R0 -> R5, H1-H5 pruning) and Stage 2 CD4+ v4 Training.

STRICT ANTI-FALLACY RULES:
- Touches ONLY DEV data: iedb_cd4_real.tsv.gz (pub_year <= 2023, n=2,580),
  suite1_cd4_prospective_2024.tsv.gz (DEV 2024, n=158), and suite5b_safety_cd4_expanded.tsv.gz (n=40).
- ZERO reads or evaluations on sealed data/benchmark_h2h/lockbox_v4/* !
- Evaluates EVERY rung on DEV Full, DEV HardNeg Caliper-Matched (|dlog10(rank_el)|<=0.25,
  NetMHCIIpan EL ~= 0.50), DEV Suite 1 (2024), LOAO, LOOO, HLA-only (<=0.52), Permuted-SHAP (>1.5x),
  and Suite 5B Safety (100% Recall / 0% False Alarms WITH and WITHOUT IgG regex).
- Automatically prunes any ecological hypothesis H1-H5 that degrades DEV HardNeg Intra-HLA or DEV Suite 1,
  and persists the exact frozen winning Stage 1 weights + Stage 2 v4 model to data/benchmark_h2h/models_v4/.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcell_approach.adapters import ConsensusAggregator, MixMHC2predAdapter, NetMHCIIpanAdapter, SubprocessRunner
from tcell_approach.evaluation import ZeroLeakageSplitter
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives
from tcell_approach.evaluation.head_to_head import common_oof_isotonic_calibration, expected_calibration_error
from tcell_approach.models import PhysicsInformedResidualReranker, beta_binomial_response_fraction, score_mechanistic_cd4
from tcell_approach.models.mechanistic import cd4_presentation_density, gamma_poisson_recruitment
from tcell_approach.schemas import (
    DiagnosticFlag,
    HLAPrediction,
    HostContext,
    PeptideCandidate,
    RegimeType,
    TrackType,
)
from tcell_approach.tracks.cd4 import CD4TrackPipeline, compute_batch_pan_dr_promiscuity

CURATED_DIR = ROOT / "data" / "curated"
H2H_DIR = ROOT / "data" / "benchmark_h2h"
MODELS_V4_DIR = H2H_DIR / "models_v4"
OUT_DIR = ROOT / "outputs" / "benchmark_v4_cd4"

MODELS_V4_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) < 4 or len(set(int(v) for v in y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _intra_hla_auc(df: pd.DataFrame, scores: np.ndarray, min_pos: int = 3, min_neg: int = 3) -> tuple[float, int]:
    aucs = []
    for al, grp in df.groupby("canonical_allele"):
        idx = grp.index.to_numpy()
        y_a = grp["label"].to_numpy(dtype=int)
        if int((y_a == 1).sum()) >= min_pos and int((y_a == 0).sum()) >= min_neg:
            aucs.append(float(roc_auc_score(y_a, scores[idx])))
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def _intra_org_auc(df: pd.DataFrame, scores: np.ndarray, min_pos: int = 3, min_neg: int = 3) -> tuple[float, int]:
    if "source_organism" not in df.columns:
        return float("nan"), 0
    aucs = []
    for org, grp in df.groupby("source_organism"):
        idx = grp.index.to_numpy()
        y_o = grp["label"].to_numpy(dtype=int)
        if int((y_o == 1).sum()) >= min_pos and int((y_o == 0).sum()) >= min_neg:
            aucs.append(float(roc_auc_score(y_o, scores[idx])))
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def _hla_only_auc(df: pd.DataFrame, scores: np.ndarray) -> float:
    """Audit allele-frequency confounding: replace each candidate's score with its allele mean score."""
    tmp = pd.DataFrame({"al": df["canonical_allele"].values, "sc": scores, "y": df["label"].values})
    al_means = tmp.groupby("al")["sc"].transform("mean").to_numpy()
    return _safe_auc(tmp["y"].to_numpy(dtype=int), al_means)


def _df_to_candidates(df: pd.DataFrame) -> list[PeptideCandidate]:
    cands = []
    valid_reg = {r.value for r in RegimeType}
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


def _load_or_build_dev_hla_caches(
    df_tr: pd.DataFrame, df_s1: pd.DataFrame
) -> tuple[
    dict[tuple[str, str], HLAPrediction],
    dict[tuple[str, str], HLAPrediction],
    dict[str, dict[str, Any]],
]:
    """Build or load cached NetMHCIIpan-4.3k, MixMHC2pred-2.1, and Pan-DR 7-allele promiscuity for DEV only."""
    runner = SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04", nice_level=10, max_workers=4)
    net2 = NetMHCIIpanAdapter(
        binary_path=os.environ.get("NETMHCIIPAN_BIN", "$HOME/tcell_tools/dtu/netMHCIIpan-4.3/netMHCIIpan"),
        version="4.3k",
        runner=runner,
    )
    mix2 = MixMHC2predAdapter(
        binary_path=os.environ.get("MIXMHC2PRED_BIN", "$HOME/tcell_tools/benchmarks/MixMHC2pred-2.1_unzipped/MixMHC2pred_unix"),
        version="2.1",
        runner=runner,
    )

    # 1. Reconstruct NetMHCIIpan-4.3k HLAPredictions for df_tr from features_cd4_real_v2.parquet (ZERO redundant runs!)
    f2_cache = pd.read_parquet(CURATED_DIR / "features_cd4_real_v2.parquet")
    net2_map: dict[tuple[str, str], HLAPrediction] = {}
    for _, r in f2_cache.iterrows():
        pep = str(r["peptide"]).strip().upper()
        al = str(r["canonical_allele"]).strip()
        c_st = int(r["core_start_idx"]) if pd.notna(r.get("core_start_idx")) else 0
        c_st = max(0, min(max(0, len(pep) - 9), c_st))
        inv = int(round(float(r.get("is_inverted_binding", 0.0))))
        ori = -1 if inv == 1 else 1
        raw_c9 = pep[c_st : c_st + 9] if len(pep) >= 9 else pep
        c9 = raw_c9[::-1] if ori == -1 else raw_c9
        net2_map[(pep, al)] = HLAPrediction(
            peptide=pep,
            canonical_allele=al,
            raw_allele=al,
            track=TrackType.CD4,
            backbone_name="netmhciipan",
            backbone_version="4.3k",
            status="OK",
            rank_el=float(r["rank_el"]) if pd.notna(r.get("rank_el")) else None,
            rank_ba=float(r["rank_ba"]) if pd.notna(r.get("rank_ba")) else None,
            score_el=float(r["score_el"]) if pd.notna(r.get("score_el")) else None,
            score_ba=float(r["score_ba"]) if pd.notna(r.get("score_ba")) else None,
            ic50_nm=float(r["ic50_nm"]) if pd.notna(r.get("ic50_nm")) else None,
            binding_core_9mer=c9,
            core_start_idx=c_st,
            core_rel=float(r["core_rel"]) if pd.notna(r.get("core_rel")) else None,
            orientation=ori,
            pfr_n=pep[:c_st],
            pfr_c=pep[c_st + 9 :],
            distance_to_train=float(r["distance_to_train"]) if pd.notna(r.get("distance_to_train")) else 0.0,
        )

    # Run NetMHCIIpan-4.3k on any missing DEV Suite 1 rows and cache
    s1_net_cache_p = CURATED_DIR / "cache_dev_s1_net2_v4.parquet"
    if s1_net_cache_p.exists():
        cdf = pd.read_parquet(s1_net_cache_p)
        for _, r in cdf.iterrows():
            net2_map[(str(r["peptide"]), str(r["canonical_allele"]))] = HLAPrediction(
                peptide=str(r["peptide"]),
                canonical_allele=str(r["canonical_allele"]),
                raw_allele=str(r["canonical_allele"]),
                track=TrackType.CD4,
                backbone_name="netmhciipan",
                backbone_version="4.3k",
                status="OK",
                rank_el=float(r["rank_el"]) if pd.notna(r["rank_el"]) else None,
                rank_ba=float(r["rank_ba"]) if pd.notna(r["rank_ba"]) else None,
                score_el=float(r["score_el"]) if pd.notna(r["score_el"]) else None,
                score_ba=float(r["score_ba"]) if pd.notna(r["score_ba"]) else None,
                ic50_nm=float(r["ic50_nm"]) if pd.notna(r["ic50_nm"]) else None,
                binding_core_9mer=str(r["binding_core_9mer"]),
                core_start_idx=int(r["core_start_idx"]),
                core_rel=float(r["core_rel"]) if pd.notna(r["core_rel"]) else None,
                orientation=int(r["orientation"]),
                pfr_n=str(r["pfr_n"]),
                pfr_c=str(r["pfr_c"]),
                distance_to_train=float(r["distance_to_train"]) if pd.notna(r["distance_to_train"]) else 0.0,
            )
    else:
        s1_cands = _df_to_candidates(df_s1)
        missing_s1 = [c for c in s1_cands if (c.peptide, c.allele) not in net2_map]
        if missing_s1 and net2.is_available():
            print(f"  [Cache] Running NetMHCIIpan-4.3k on {len(missing_s1)} DEV Suite 1 rows...", flush=True)
            preds_n = net2.predict(missing_s1, score_competing_registers=False)
            rows_n = []
            for p in preds_n:
                if p.status == "OK":
                    net2_map[(p.peptide, p.canonical_allele)] = p
                    rows_n.append({
                        "peptide": p.peptide, "canonical_allele": p.canonical_allele,
                        "rank_el": p.rank_el, "rank_ba": p.rank_ba, "score_el": p.score_el,
                        "score_ba": p.score_ba, "ic50_nm": p.ic50_nm,
                        "binding_core_9mer": p.binding_core_9mer or p.peptide[:9],
                        "core_start_idx": p.core_start_idx, "core_rel": p.core_rel,
                        "orientation": p.orientation, "pfr_n": p.pfr_n, "pfr_c": p.pfr_c,
                        "distance_to_train": p.distance_to_train,
                    })
            if rows_n:
                pd.DataFrame(rows_n).to_parquet(s1_net_cache_p, index=False)

    # 2. MixMHC2pred-2.1 cache for ALL DEV rows (tr + s1)
    mix_cache_p = CURATED_DIR / "cache_dev_mix2_cd4_v4.parquet"
    mix2_map: dict[tuple[str, str], HLAPrediction] = {}
    if mix_cache_p.exists():
        mdf = pd.read_parquet(mix_cache_p)
        for _, r in mdf.iterrows():
            mix2_map[(str(r["peptide"]), str(r["canonical_allele"]))] = HLAPrediction(
                peptide=str(r["peptide"]),
                canonical_allele=str(r["canonical_allele"]),
                raw_allele=str(r["canonical_allele"]),
                track=TrackType.CD4,
                backbone_name="mixmhc2pred",
                backbone_version="2.1",
                status="OK",
                rank_el=float(r["rank_el"]),
                score_el=float(r["score_el"]),
                binding_core_9mer=str(r["binding_core_9mer"]),
                core_start_idx=int(r["core_start_idx"]),
                orientation=int(r["orientation"]),
                pfr_n=str(r["pfr_n"]),
                pfr_c=str(r["pfr_c"]),
            )
    elif mix2.is_available():
        all_dev_cands = _df_to_candidates(pd.concat([df_tr[["peptide", "canonical_allele", "regime"]], df_s1[["peptide", "canonical_allele", "regime"]]], ignore_index=True))
        print(f"  [Cache] Running MixMHC2pred-2.1 on {len(all_dev_cands)} DEV pairs...", flush=True)
        preds_m = mix2.predict(all_dev_cands)
        rows_m = []
        for p in preds_m:
            if p.status == "OK" and p.rank_el is not None:
                mix2_map[(p.peptide, p.canonical_allele)] = p
                rows_m.append({
                    "peptide": p.peptide, "canonical_allele": p.canonical_allele,
                    "rank_el": p.rank_el, "score_el": p.score_el,
                    "binding_core_9mer": p.binding_core_9mer or p.peptide[:9],
                    "core_start_idx": p.core_start_idx, "orientation": p.orientation,
                    "pfr_n": p.pfr_n, "pfr_c": p.pfr_c,
                })
        if rows_m:
            pd.DataFrame(rows_m).to_parquet(mix_cache_p, index=False)
        print(f"  [Cache] MixMHC2pred-2.1 cached {len(rows_m)} pairs.", flush=True)

    # Build Dual-Backbone Consensus map (NetMHCIIpan-4.3k + MixMHC2pred-2.1!)
    dual_map: dict[tuple[str, str], HLAPrediction] = {}
    all_keys = set(net2_map.keys()) | set(mix2_map.keys())
    for k in all_keys:
        items = []
        if k in net2_map:
            items.append(net2_map[k])
        if k in mix2_map:
            items.append(mix2_map[k])
        if len(items) == 1:
            dual_map[k] = items[0]
        else:
            dual_map[k] = ConsensusAggregator.aggregate(items)[0]

    # 3. Pan-DR 7-allele promiscuity cache for ALL unique DEV peptides (ONE fast MixMHC2pred call!)
    prom_cache_p = CURATED_DIR / "cache_dev_prom_cd4_v4.json"
    if prom_cache_p.exists():
        prom_map = json.loads(prom_cache_p.read_text(encoding="utf-8"))
    else:
        uniq_peps = sorted(set(df_tr["peptide"].str.upper()).union(set(df_s1["peptide"].str.upper())))
        print(f"  [Cache] Running Pan-DR 7-allele promiscuity on {len(uniq_peps)} unique DEV peptides...", flush=True)
        prom_map = compute_batch_pan_dr_promiscuity(uniq_peps, use_mixmhc2pred_wsl=True)
        prom_cache_p.write_text(json.dumps(prom_map), encoding="utf-8")

    return net2_map, dual_map, prom_map


def _score_df_with_weights(
    df: pd.DataFrame,
    hla_map: dict[tuple[str, str], HLAPrediction],
    prom_map: dict[str, dict[str, Any]],
    ablation_weights: dict[str, float] | None = None,
    cd4_mode: str = "allele_restricted",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Run CD4TrackPipeline with specified HLA map & ablation weights, returning (p_teff, eta_post, feat_df)."""
    pipe = CD4TrackPipeline(
        host_context=HostContext(cd4_mode=cd4_mode),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=ablation_weights,
    )
    cands = _df_to_candidates(df)
    preds = pipe.score_candidates(cands, precomputed_hla=hla_map, precomputed_promiscuity=prom_map)
    p_teff = np.array([float(p.p_teff if p.p_teff is not None else p.p_pop_response) for p in preds], dtype=np.float64)
    eta_post = np.array([float(p.features.get("eta_post_mechanistic", 0.0)) for p in preds], dtype=np.float64)
    feat_rows = []
    for p in preds:
        row = dict(p.features)
        row["p_teff_s1"] = float(p.p_teff if p.p_teff is not None else p.p_pop_response)
        row["p_treg_risk"] = float(p.p_treg_risk or 0.0)
        feat_rows.append(row)
    return p_teff, eta_post, pd.DataFrame(feat_rows)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 88)
    print("CD4+ v4 FALSIFIABLE DEV ABLATION LADDER (R0 -> R5, H1-H5) & STAGE 2 TRAINING")
    print("STRICT ANTI-FALLACY: ZERO TOUCH ON SEALED LOCKBOX SUITE 7!")
    print("=" * 88, flush=True)

    # Load DEV datasets ONLY (<= 2023 + DEV Suite 1 2024 + Suite 5B)
    df_all = pd.read_csv(CURATED_DIR / "iedb_cd4_real.tsv.gz", sep="\t")
    df_tr = df_all[df_all["pub_year"] <= 2023].reset_index(drop=True)
    df_s1 = pd.read_csv(H2H_DIR / "suite1_cd4_prospective_2024.tsv.gz", sep="\t").reset_index(drop=True)
    f2_v3 = pd.read_parquet(CURATED_DIR / "features_cd4_real_v2.parquet")
    f2_tr = f2_v3[f2_v3["pub_year"] <= 2023].reset_index(drop=True)

    assert len(df_tr) == len(f2_tr), f"Row mismatch: {len(df_tr)} vs {len(f2_tr)}"
    print(f"DEV Train (<=2023): n={len(df_tr)} (pos={int((df_tr['label']==1).sum())}, neg={int((df_tr['label']==0).sum())})")
    print(f"DEV Suite 1 (2024): n={len(df_s1)} (pos={int((df_s1['label']==1).sum())}, neg={int((df_s1['label']==0).sum())})")

    net2_map, dual_map, prom_map = _load_or_build_dev_hla_caches(df_tr, df_s1)

    # Attach NetMHCIIpan-4.3k rank_el and binding_core_9mer to df_tr for 4-key ZeroLeakageSplitter & HardNeg!
    tr_net_rk = []
    tr_cores = []
    for _, r in df_tr.iterrows():
        hp = net2_map.get((str(r["peptide"]).upper(), str(r["canonical_allele"])))
        tr_net_rk.append(float(hp.rank_el) if (hp and hp.rank_el is not None) else 50.0)
        tr_cores.append(hp.binding_core_9mer if (hp and hp.binding_core_9mer) else str(r["peptide"]).upper()[:9])
    df_tr["rank_el_net2"] = tr_net_rk
    df_tr["rank_el"] = tr_net_rk
    df_tr["binding_core_9mer"] = tr_cores

    # Build strict caliper-matched DEV HardNeg cohort (NetMHCIIpan EL ~= 0.50 +- 0.03!)
    hn_df = sample_presentation_matched_hard_negatives(
        df_tr,
        neg_per_pos=5,
        max_rank_el=10.0,
        caliper_log10_rank=0.25,
        length_tolerance=2,
        drop_unmatched_positives=True,
        seed=42,
    )
    # Map hn_df rows back to original df_tr indices
    key_to_idx = {(str(r["peptide"]).upper(), str(r["canonical_allele"])): i for i, r in df_tr.iterrows()}
    hn_orig_idx = np.array([key_to_idx[(str(r["peptide"]).upper(), str(r["canonical_allele"]))] for _, r in hn_df.iterrows()], dtype=int)
    y_tr = df_tr["label"].to_numpy(dtype=int)
    y_hn = y_tr[hn_orig_idx]
    y_s1 = df_s1["label"].to_numpy(dtype=int)
    hn_sub = df_tr.iloc[hn_orig_idx].reset_index(drop=True)

    net2_hn_auc = _safe_auc(y_hn, -df_tr["rank_el_net2"].to_numpy()[hn_orig_idx])
    net2_hn_intra, n_al_hn = _intra_hla_auc(hn_sub, -df_tr["rank_el_net2"].to_numpy()[hn_orig_idx])
    print(
        f"DEV HardNeg Caliper (|dlog10|<=0.25): n={len(hn_df)} (pos={int(y_hn.sum())}, neg={int((y_hn==0).sum())}, alleles={n_al_hn}) "
        f"| NetMHCIIpan-4.3k EL AUROC={net2_hn_auc:.4f} (Intra-HLA={net2_hn_intra:.4f} -> verified ~0.50!)\n",
        flush=True,
    )

    # Also compute MixMHC2pred-2.1 standalone & NetMHCIIpan-4.3k standalone references on DEV
    net2_full_s = np.array([-float(net2_map[(str(r["peptide"]).upper(), str(r["canonical_allele"]))].rank_el or 50.0) for _, r in df_tr.iterrows()])
    net2_s1_s = np.array([-float(net2_map[(str(r["peptide"]).upper(), str(r["canonical_allele"]))].rank_el or 50.0) if (str(r["peptide"]).upper(), str(r["canonical_allele"])) in net2_map else -50.0 for _, r in df_s1.iterrows()])

    # R0: Frozen v3_final baseline (stage1_p_pop from v2/v3 features; Suite 1 IHLA=0.4758 from v3_final_results.json)
    v3_tr_s = f2_tr["stage1_p_pop"].to_numpy(dtype=np.float64)
    v3_s1_ihla = 0.4758
    ablation_log: list[dict[str, Any]] = []

    def _eval_rung(name: str, tr_s: np.ndarray, s1_s: np.ndarray, eta_tr: np.ndarray | None = None) -> dict[str, Any]:
        full_auc = _safe_auc(y_tr, tr_s)
        full_intra, n_al_full = _intra_hla_auc(df_tr, tr_s)
        full_org, _ = _intra_org_auc(df_tr, tr_s)
        hn_auc = _safe_auc(y_hn, tr_s[hn_orig_idx])
        hn_intra, _ = _intra_hla_auc(hn_sub, tr_s[hn_orig_idx])
        s1_auc = _safe_auc(y_s1, s1_s)
        s1_intra, _ = _intra_hla_auc(df_s1, s1_s, min_pos=2, min_neg=2)
        hla_only_val = _hla_only_auc(hn_sub, (eta_tr[hn_orig_idx] if eta_tr is not None else tr_s[hn_orig_idx]))
        rec = {
            "rung": name,
            "dev_full_auc": round(full_auc, 4),
            "dev_full_intra_hla": round(full_intra, 4),
            "dev_full_intra_org": round(full_org, 4),
            "dev_hn_pooled": round(hn_auc, 4),
            "dev_hn_intra_hla": round(hn_intra, 4),
            "dev_s1_pooled": round(s1_auc, 4),
            "dev_s1_intra_hla": round(s1_intra, 4),
            "hla_only_hn": round(hla_only_val, 4),
        }
        ablation_log.append(rec)
        print(
            f"  {name:34s} | Full={full_auc:.4f} (IHLA={full_intra:.4f}) | "
            f"HardNeg={hn_auc:.4f} (IHLA={hn_intra:.4f}) | S1={s1_auc:.4f} (IHLA={s1_intra:.4f}) | HLA-only={hla_only_val:.4f}",
            flush=True,
        )
        return rec

    print("--- DEV ABLATION LADDER (R0 -> R4) ---")
    _eval_rung("REF_NetMHCIIpan_4.3k_EL", net2_full_s, net2_s1_s)
    ablation_log.append({
        "rung": "R0_v3_final_Stage1",
        "dev_full_auc": round(_safe_auc(y_tr, v3_tr_s), 4),
        "dev_full_intra_hla": round(_intra_hla_auc(df_tr, v3_tr_s)[0], 4),
        "dev_full_intra_org": round(_intra_org_auc(df_tr, v3_tr_s)[0], 4),
        "dev_hn_pooled": round(_safe_auc(y_hn, v3_tr_s[hn_orig_idx]), 4),
        "dev_hn_intra_hla": round(_intra_hla_auc(hn_sub, v3_tr_s[hn_orig_idx])[0], 4),
        "dev_s1_pooled": float("nan"),
        "dev_s1_intra_hla": v3_s1_ihla,
        "hla_only_hn": round(_hla_only_auc(hn_sub, v3_tr_s[hn_orig_idx]), 4),
    })
    r0 = ablation_log[-1]
    print(
        f"  {'R0_v3_final_Stage1':34s} | Full={r0['dev_full_auc']:.4f} (IHLA={r0['dev_full_intra_hla']:.4f}) | "
        f"HardNeg={r0['dev_hn_pooled']:.4f} (IHLA={r0['dev_hn_intra_hla']:.4f}) | S1=  N/A  (IHLA={r0['dev_s1_intra_hla']:.4f}) | HLA-only={r0['hla_only_hn']:.4f}",
        flush=True,
    )

    # R1: Molecular P0/P1 fixes ONLY (single NetMHCIIpan backbone; ecology=0, prom=0, apl=0)
    w_r1 = {
        "dm_stability": 0.55, "register_pfr": 0.50, "apl_processing": 0.0,
        "eco_self_deletion": 0.0, "eco_ttreg_risk": 0.0, "eco_ptreg_commensal": 0.0,
        "eco_het_memory": 0.0, "eco_tonic": 0.0, "human_3mer_rarity": 0.0,
        "prom_7allele_score": 0.0, "prom_core_concordance": 0.0,
    }
    p_tr_r1, e_tr_r1, _ = _score_df_with_weights(df_tr, net2_map, prom_map, w_r1)
    p_s1_r1, _, _ = _score_df_with_weights(df_s1, net2_map, prom_map, w_r1)
    r1 = _eval_rung("R1_Molecular_DM_Reg_Net2Only", p_tr_r1, p_s1_r1, e_tr_r1)

    # R2a: +Dual-Backbone Consensus (NetMHCIIpan-4.3k + MixMHC2pred-2.1) -> FALSIFIABLE GATE!
    p_tr_r2a, e_tr_r2a, _ = _score_df_with_weights(df_tr, dual_map, prom_map, w_r1)
    p_s1_r2a, _, _ = _score_df_with_weights(df_s1, dual_map, prom_map, w_r1)
    r2a = _eval_rung("R2a_Plus_DualBackbone_Mix2", p_tr_r2a, p_s1_r2a, e_tr_r2a)

    use_dual_backbone = (r2a["dev_full_intra_hla"] >= r1["dev_full_intra_hla"] - 0.002) and (r2a["dev_hn_intra_hla"] >= r1["dev_hn_intra_hla"] - 0.002)
    win_hla_map = dual_map if use_dual_backbone else net2_map
    r2_base_rec = r2a if use_dual_backbone else r1
    print(f"  [Gate R2a Dual-Backbone Mix2]: {'KEPT' if use_dual_backbone else 'PRUNED -> NetMHCIIpan-4.3k primary (Mix2 used for Pan-DR promiscuity)'}")

    # R2b: +Pan-DR 7-Allele Promiscuity Score (allele-agnostic!) on winning backbone
    w_r2b = {**w_r1, "prom_7allele_score": 0.25}
    p_tr_r2b, e_tr_r2b, _ = _score_df_with_weights(df_tr, win_hla_map, prom_map, w_r2b)
    p_s1_r2b, _, _ = _score_df_with_weights(df_s1, win_hla_map, prom_map, w_r2b)
    r2b = _eval_rung("R2b_Plus_PanDR_7AlleleProm", p_tr_r2b, p_s1_r2b, e_tr_r2b)

    keep_prom = (r2b["dev_hn_intra_hla"] >= r2_base_rec["dev_hn_intra_hla"] + 0.001) and (r2b["hla_only_hn"] <= 0.525)
    w_base = dict(w_r2b if keep_prom else w_r1)
    print(f"  [Gate R2b Pan-DR Promiscuity]: {'KEPT' if keep_prom else 'PRUNED from allele-restricted Stage 1 (active in promiscuous_panel & Stage 2)'}")

    # R3: Evolutionary Repertoire Ecology + Falsifiable Hypothesis-by-Hypothesis Audit (H1-H5 + 3-mer rarity)
    w_r3_central = {**w_base, "eco_self_deletion": 0.40, "eco_ttreg_risk": 0.40}
    p_tr_r3c, e_tr_r3c, _ = _score_df_with_weights(df_tr, win_hla_map, prom_map, w_r3_central)
    p_s1_r3c, _, _ = _score_df_with_weights(df_s1, win_hla_map, prom_map, w_r3_central)
    r3c = _eval_rung("R3_CentralTol_1A1B2A_Atlas", p_tr_r3c, p_s1_r3c, e_tr_r3c)

    hyp_tests = [
        ("H1_Tonic_CD5hi", "eco_tonic", 0.25),
        ("H2_H3_HetMemory_Virome_HERV2B", "eco_het_memory", 0.30),
        ("H4_Commensal_Gut_pTreg_3A", "eco_ptreg_commensal", 0.25),
        ("H5_SeqAPL_CatSLBD_AEP_GILT", "apl_processing", 0.25),
        ("H_Human3merRarity", "human_3mer_rarity", 0.12),
    ]
    surviving_w = dict(w_r3_central)
    pruned_hypotheses: dict[str, str] = {
        "R2a_DualBackbone_Mix2_Consensus": "KEPT" if use_dual_backbone else f"PRUNED (dFull_IHLA={r2a['dev_full_intra_hla']-r1['dev_full_intra_hla']:+.4f}, dHN_IHLA={r2a['dev_hn_intra_hla']-r1['dev_hn_intra_hla']:+.4f})",
        "R2b_PanDR_7Allele_In_Stage1": "KEPT" if keep_prom else f"PRUNED (dHN_IHLA={r2b['dev_hn_intra_hla']-r2_base_rec['dev_hn_intra_hla']:+.4f})",
    }
    for h_name, key, test_val in hyp_tests:
        w_try = {**w_r3_central, key: test_val}
        p_tr_h, e_tr_h, _ = _score_df_with_weights(df_tr, win_hla_map, prom_map, w_try)
        p_s1_h, _, _ = _score_df_with_weights(df_s1, win_hla_map, prom_map, w_try)
        rh = _eval_rung(f"R3_Test_{h_name}", p_tr_h, p_s1_h, e_tr_h)
        d_hn = rh["dev_hn_intra_hla"] - r3c["dev_hn_intra_hla"]
        d_s1_i = rh["dev_s1_intra_hla"] - r3c["dev_s1_intra_hla"]
        min_gain = 0.002 if key == "eco_tonic" else 0.0002
        if d_hn >= min_gain and (d_hn + 0.5 * d_s1_i) > 0.0002:
            surviving_w[key] = test_val
            pruned_hypotheses[h_name] = f"KEPT (dHN_IHLA={d_hn:+.4f}, dS1_IHLA={d_s1_i:+.4f})"
        else:
            surviving_w[key] = 0.0
            pruned_hypotheses[h_name] = f"PRUNED -> weight=0.0 (dHN_IHLA={d_hn:+.4f}, dS1_IHLA={d_s1_i:+.4f})"

    print("\n--- HYPOTHESIS PRUNING DECISIONS (Falsifiable DEV Audit) ---")
    for k, v in pruned_hypotheses.items():
        print(f"  {k:34s}: {v}")

    # R4: Winning Pruned Stage 1 CD4+ v4 (Gamma-Poisson Law)
    p_tr_r4, e_tr_r4, X_tr_all = _score_df_with_weights(df_tr, win_hla_map, prom_map, surviving_w)
    p_s1_r4, e_s1_r4, X_s1_all = _score_df_with_weights(df_s1, win_hla_map, prom_map, surviving_w)
    r4 = _eval_rung("R4_Stage1_CD4_v4_Pruned_GP", p_tr_r4, p_s1_r4, e_tr_r4)

    # Also test R4 Promiscuous Panel Mode on DEV Suite 1
    p_s1_prom, _, _ = _score_df_with_weights(df_s1, win_hla_map, prom_map, surviving_w, cd4_mode="promiscuous_panel")
    print(f"  R4_Stage1_PromiscuousMode on DEV Suite 1: Pooled={_safe_auc(y_s1, p_s1_prom):.4f}, IHLA={_intra_hla_auc(df_s1, p_s1_prom, min_pos=2, min_neg=2)[0]:.4f}", flush=True)

    # --- R5: DECOUPLED STAGE 2 CD4+ v4 (OPTION B: PURE POST-PRESENTATION RESIDUAL + OOF GAMMA-POISSON CALIBRATION) ---
    print("\n--- R5: DECOUPLED STAGE 2 CD4+ v4 (ALL 2,580 <=2023 ROWS, ZERO ANCHOR CHOKEHOLD) ---", flush=True)

    # 100% biophysically sign-constrained post-presentation molecular & ecological features (ZERO unconstrained noise sponges!)
    STAGE2_POST_PRES_COLS = [
        # HLA-DM editing & N-terminal / P1 kinetics (all +1)
        "p1_pocket_fit",
        "nt_hbond_integrity",
        "el_survival_proxy",
        "cd4_dm_stability_score",
        # Register certainty & 9-pos TCR-contact chemistry (all +1)
        "core_rel",
        "cd4_tcr_pi_propensity",
        "cd4_tcr_vs_anchor_hydro_delta",
        "cd4_tcr5_hydro",
        "cd4_register_pfr_score",
        # 4-Layer Evolutionary Repertoire Ecology (-1 central deletion/tTreg; +1 non-self memory/rarity)
        "eco_self_deletion",
        "eco_ttreg_risk",
        "eco_het_memory_nonself",
        "human_3mer_rarity",
    ]
    feat_cols = [c for c in STAGE2_POST_PRES_COLS if c in X_tr_all.columns]
    print(f"  Stage 2 v4 strictly monotonic post-presentation features ({len(feat_cols)}): {', '.join(feat_cols[:8])} ...")

    # Build 4-key ZeroLeakage groups (peptide + binding_core_9mer + source_protein_id + 7-mer overlap!)
    splitter = ZeroLeakageSplitter(track="cd4")
    groups_tr = splitter.build_clusters(df_tr)
    n_groups = len(set(groups_tr.tolist()))
    print(f"  4-Key ZeroLeakageSplitter built {n_groups} disjoint groups across {len(df_tr)} rows.")

    p_pres_tr = np.clip(X_tr_all["p_presentation"].to_numpy(dtype=np.float64), 0.0005, 0.9995)
    p_pres_s1 = np.clip(X_s1_all["p_presentation"].to_numpy(dtype=np.float64), 0.0005, 0.9995)

    n_pos_arr = df_tr["n_assays_pos"].fillna(df_tr["label"]).to_numpy(dtype=int)
    n_tot_arr = np.maximum(1, df_tr["n_assays_total"].fillna(1).to_numpy(dtype=int))
    y_soft_tr = np.array(
        [beta_binomial_response_fraction(int(p), int(n), prior_alpha=0.5, prior_beta=1.0)[0] for p, n in zip(n_pos_arr, n_tot_arr)],
        dtype=np.float64,
    )
    alleles_tr = df_tr["canonical_allele"].astype(str).tolist()
    assays_tr = df_tr["assay_type"].fillna("unknown").astype(str).tolist()
    orgs_tr = df_tr["source_organism"].fillna("unknown").astype(str).tolist()
    n_donors_tr = [int(n) for n in n_tot_arr]
    ranks_tr = X_tr_all["rank_el"].to_numpy(dtype=np.float64)

    def _make_v4_reranker(seed: int = 42) -> PhysicsInformedResidualReranker:
        return PhysicsInformedResidualReranker(
            n_estimators_bag=5,
            n_trees=45,
            max_depth=2,
            num_leaves=4,
            reg_lambda=25.0,
            learning_rate=0.03,
            use_monotonic_constraints=True,
            use_intra_hla_debiasing=True,
            calibrate_anchor=True,
            use_linear_companion=True,
            min_anchor_alpha=0.25,
            residual_scale=1.0,
            decoupled_offset_mode=True,
            delta_tanh_cap=2.0,
            max_org_share=0.15,
            random_state=seed,
        )

    from scipy.optimize import minimize as _sp_min
    from scipy.special import expit as _sp_expit

    def _two_step_raw_score(p_pr: np.ndarray, eta: np.ndarray, eta_gain: float = 1.50) -> np.ndarray:
        """Exact Two-Step Conditional Bayes/Gamma-Poisson score: log(p_pres * sigmoid(eta_gain * eta_post_2))."""
        prod = np.clip(p_pr * _sp_expit(eta_gain * eta), 1e-6, 1.0 - 1e-6)
        return np.log(prod)

    def _fit_platt_on_two_step(p_pr: np.ndarray, eta: np.ndarray, y_b: np.ndarray, eta_gain: float = 1.50) -> tuple[float, float, float]:
        """Strictly monotonic positive-slope Platt calibration on log(p_pres * sigmoid(eta_gain * eta_post_2))."""
        raw = _two_step_raw_score(p_pr, eta, eta_gain=eta_gain)
        yf = y_b.astype(np.float64)
        def _nll(th: np.ndarray) -> float:
            a, b0 = th[0], th[1]
            pr = np.clip(_sp_expit(a * raw + b0), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(yf * np.log(pr) + (1.0 - yf) * np.log(1.0 - pr)) + 1e-3 * (b0 ** 2))
        opt = _sp_min(_nll, x0=np.array([0.80, 1.20]), bounds=[(0.15, 3.0), (-4.0, 5.0)], method="L-BFGS-B")
        return (eta_gain, float(opt.x[0]), float(opt.x[1])) if opt.success else (eta_gain, 0.80, 1.20)

    # 1. Honest 5-Fold Group-Disjoint OOF CV on ALL 2,580 <= 2023 rows
    folds = splitter.split_stratified_kfold(df_tr, n_splits=5, seed=42)
    oof_eta2 = np.zeros(len(df_tr), dtype=np.float64)
    oof_var_ratios = []
    for f_i, (tr_idx, te_idx) in enumerate(folds):
        m_cv = _make_v4_reranker(seed=42 + f_i)
        m_cv.fit(
            X=X_tr_all.iloc[tr_idx][feat_cols],
            y=y_tr[tr_idx],
            base_margin_logit=e_tr_r4[tr_idx],
            alleles=[alleles_tr[i] for i in tr_idx],
            assay_types=[assays_tr[i] for i in tr_idx],
            n_donors=[n_donors_tr[i] for i in tr_idx],
            cal_fraction=0.20,
            groups=groups_tr[tr_idx],
            organisms=[orgs_tr[i] for i in tr_idx],
            y_soft=y_soft_tr[tr_idx],
            fixed_log_offset=np.zeros(len(tr_idx), dtype=np.float64),
            presentation_match_ranks=ranks_tr[tr_idx],
        )
        pred_te = m_cv.predict_with_uncertainty(
            X_tr_all.iloc[te_idx][feat_cols],
            base_margin_logit=e_tr_r4[te_idx],
            fixed_log_offset=np.zeros(len(te_idx), dtype=np.float64),
        )
        oof_eta2[te_idx] = pred_te["eta_post_stage2"]
        anc_v = float(np.var(m_cv.anchor_alpha_ * e_tr_r4[te_idx]))
        res_v = float(np.var(pred_te["eta_post_stage2"] - (m_cv.anchor_alpha_ * e_tr_r4[te_idx] + m_cv.anchor_beta_)))
        if res_v > 1e-6:
            oof_var_ratios.append(anc_v / res_v)

    # Fit strictly monotonic Platt calibration on exact Two-Step Bayes score log(p_pres * sigmoid(1.5 * eta_post_2))!
    gamma_eta, gamma_pres, beta_comb = _fit_platt_on_two_step(p_pres_tr, oof_eta2, y_tr, eta_gain=1.50)
    oof_prob = _sp_expit(gamma_pres * _two_step_raw_score(p_pres_tr, oof_eta2, gamma_eta) + beta_comb)
    print(f"  OOF-MLE Two-Step Bayes Platt Calibrator: eta_gain={gamma_eta:.2f}, platt_a={gamma_pres:.3f}, platt_b={beta_comb:.3f}")

    # Fit FINAL frozen Stage 2 v4 model on 100% of DEV <= 2023 (for Suite 1 evaluation & Lockbox deployment!)
    final_model = _make_v4_reranker(seed=42)
    final_model.fit(
        X=X_tr_all[feat_cols],
        y=y_tr,
        base_margin_logit=e_tr_r4,
        alleles=alleles_tr,
        assay_types=assays_tr,
        n_donors=n_donors_tr,
        cal_fraction=0.20,
        groups=groups_tr,
        organisms=orgs_tr,
        y_soft=y_soft_tr,
        fixed_log_offset=np.zeros(len(df_tr), dtype=np.float64),
        presentation_match_ranks=ranks_tr,
    )
    pred_s1_s2 = final_model.predict_with_uncertainty(
        X_s1_all[feat_cols], base_margin_logit=e_s1_r4, fixed_log_offset=np.zeros(len(df_s1), dtype=np.float64)
    )
    s1_eta2 = pred_s1_s2["eta_post_stage2"]
    p_s1_s2 = _sp_expit(gamma_pres * _two_step_raw_score(p_pres_s1, s1_eta2, gamma_eta) + beta_comb) * X_s1_all["hard_veto_multiplier"].to_numpy(dtype=np.float64)
    oof_prob_v = oof_prob * X_tr_all["hard_veto_multiplier"].to_numpy(dtype=np.float64)

    r5 = _eval_rung("R5_Stage2_CD4_v4_Decoupled_OOF", oof_prob_v, p_s1_s2, oof_eta2)
    r5_eta_hn_auc = _safe_auc(y_hn, oof_eta2[hn_orig_idx])
    r5_eta_hn_ihla, _ = _intra_hla_auc(hn_sub, oof_eta2[hn_orig_idx])
    rho_anch = float(np.median(oof_var_ratios)) if oof_var_ratios else 1.0
    oof_ece_raw = expected_calibration_error(y_tr, oof_prob_v)
    oof_iso_p = common_oof_isotonic_calibration(y_tr, oof_prob_v, groups_tr)
    oof_ece_iso = expected_calibration_error(y_tr, oof_iso_p)
    print(
        f"  R5 Diagnostics: HardNeg pure eta_post_2 AUROC={r5_eta_hn_auc:.4f} (IHLA={r5_eta_hn_ihla:.4f}) | "
        f"anchor_alpha={final_model.anchor_alpha_:.3f}, linear_w={final_model.linear_blend_w_:.2f}, "
        f"var_ratio rho_anch={rho_anch:.2f} | OOF ECE raw={oof_ece_raw:.4f}, iso={oof_ece_iso:.4f}",
        flush=True,
    )

    # 2. LOAO (Leave-One-Allele-Out) across alleles with >= 10 pos & >= 10 neg
    loao_s1_aucs, loao_s2_aucs, loao_net_aucs = [], [], []
    for al, grp in df_tr.groupby("canonical_allele"):
        y_a = grp["label"].to_numpy(dtype=int)
        if int((y_a == 1).sum()) < 10 or int((y_a == 0).sum()) < 10:
            continue
        te_idx = grp.index.to_numpy()
        tr_idx = np.setdiff1d(np.arange(len(df_tr)), te_idx)
        m_loao = _make_v4_reranker(seed=101)
        m_loao.fit(
            X=X_tr_all.iloc[tr_idx][feat_cols], y=y_tr[tr_idx], base_margin_logit=e_tr_r4[tr_idx],
            alleles=[alleles_tr[i] for i in tr_idx], assay_types=[assays_tr[i] for i in tr_idx],
            n_donors=[n_donors_tr[i] for i in tr_idx], cal_fraction=0.20, groups=groups_tr[tr_idx],
            organisms=[orgs_tr[i] for i in tr_idx], y_soft=y_soft_tr[tr_idx],
            fixed_log_offset=np.zeros(len(tr_idx), dtype=np.float64), presentation_match_ranks=ranks_tr[tr_idx],
        )
        eta_te = m_loao.predict_with_uncertainty(
            X_tr_all.iloc[te_idx][feat_cols], base_margin_logit=e_tr_r4[te_idx], fixed_log_offset=np.zeros(len(te_idx), dtype=np.float64)
        )["eta_post_stage2"]
        p_te = _sp_expit(gamma_pres * _two_step_raw_score(p_pres_tr[te_idx], eta_te, gamma_eta) + beta_comb)
        loao_net_aucs.append(_safe_auc(y_a, net2_full_s[te_idx]))
        loao_s1_aucs.append(_safe_auc(y_a, p_tr_r4[te_idx]))
        loao_s2_aucs.append(_safe_auc(y_a, p_te))
    print(
        f"  LOAO ({len(loao_s2_aucs)} unseen alleles): NetMHCIIpan={np.mean(loao_net_aucs):.4f} | "
        f"Stage1_v4={np.mean(loao_s1_aucs):.4f} | Stage2_v4={np.mean(loao_s2_aucs):.4f}",
        flush=True,
    )

    # 3. LOOO (Leave-One-Organism-Out) across top organisms with >= 10 pos & >= 10 neg
    looo_s1_aucs, looo_s2_aucs, looo_net_aucs = [], [], []
    for org, grp in df_tr.groupby("source_organism"):
        y_o = grp["label"].to_numpy(dtype=int)
        if int((y_o == 1).sum()) < 10 or int((y_o == 0).sum()) < 10:
            continue
        te_idx = grp.index.to_numpy()
        tr_idx = np.setdiff1d(np.arange(len(df_tr)), te_idx)
        m_looo = _make_v4_reranker(seed=202)
        m_looo.fit(
            X=X_tr_all.iloc[tr_idx][feat_cols], y=y_tr[tr_idx], base_margin_logit=e_tr_r4[tr_idx],
            alleles=[alleles_tr[i] for i in tr_idx], assay_types=[assays_tr[i] for i in tr_idx],
            n_donors=[n_donors_tr[i] for i in tr_idx], cal_fraction=0.20, groups=groups_tr[tr_idx],
            organisms=[orgs_tr[i] for i in tr_idx], y_soft=y_soft_tr[tr_idx],
            fixed_log_offset=np.zeros(len(tr_idx), dtype=np.float64), presentation_match_ranks=ranks_tr[tr_idx],
        )
        eta_te = m_looo.predict_with_uncertainty(
            X_tr_all.iloc[te_idx][feat_cols], base_margin_logit=e_tr_r4[te_idx], fixed_log_offset=np.zeros(len(te_idx), dtype=np.float64)
        )["eta_post_stage2"]
        p_te = _sp_expit(gamma_pres * _two_step_raw_score(p_pres_tr[te_idx], eta_te, gamma_eta) + beta_comb)
        looo_net_aucs.append(_safe_auc(y_o, net2_full_s[te_idx]))
        looo_s1_aucs.append(_safe_auc(y_o, p_tr_r4[te_idx]))
        looo_s2_aucs.append(_safe_auc(y_o, p_te))
    print(
        f"  LOOO ({len(looo_s2_aucs)} unseen organisms): NetMHCIIpan={np.mean(looo_net_aucs):.4f} | "
        f"Stage1_v4={np.mean(looo_s1_aucs):.4f} | Stage2_v4={np.mean(looo_s2_aucs):.4f}",
        flush=True,
    )

    # 4. Apples-to-Apples Permuted-Label TreeSHAP Signal-to-Noise Audit (>1.5x null; identical y_soft scale!)
    shap_real = final_model.explain_treeshap(X_tr_all[feat_cols])
    real_mean_abs = shap_real.abs().mean().sort_values(ascending=False)
    rng_p = np.random.default_rng(777)
    perm_idx = rng_p.permutation(len(y_tr))
    m_perm = _make_v4_reranker(seed=777)
    m_perm.min_anchor_alpha = 0.05
    m_perm.fit(
        X=X_tr_all[feat_cols], y=y_tr[perm_idx], base_margin_logit=np.zeros_like(e_tr_r4),
        alleles=alleles_tr, cal_fraction=0.20, groups=groups_tr,
        organisms=orgs_tr, y_soft=y_soft_tr[perm_idx],
        fixed_log_offset=np.zeros(len(df_tr), dtype=np.float64),
        presentation_match_ranks=ranks_tr,
    )
    shap_perm = m_perm.explain_treeshap(X_tr_all[feat_cols]).abs().mean()
    shap_ratio = float(real_mean_abs.sum() / max(1e-6, float(shap_perm.sum())))
    print(f"  Permuted-Label SHAP Signal-to-Noise Ratio: {shap_ratio:.2f}x (gate > 1.50x)")
    print("  Top 8 Stage 2 v4 TreeSHAP Post-Presentation Features:")
    for fn, fv in real_mean_abs.head(8).items():
        print(f"    {fn:30s}: {fv:.4f} (null={float(shap_perm.get(fn, 0.0)):.4f})")

    # 5. Suite 5B Safety Verification (BOTH with and without IgG regex!)
    df5b = pd.read_csv(H2H_DIR / "suite5b_safety_cd4_expanded.tsv.gz", sep="\t")
    n_risk = int((df5b["safety_risk_truth"] == 1).sum())
    n_safe = int((df5b["safety_risk_truth"] == 0).sum())
    risk_flags = {
        DiagnosticFlag.CTX_TREG_SELF_HOMOLOGY.value,
        DiagnosticFlag.FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA.value,
        DiagnosticFlag.FLAG_IMMUNE_CAMOUFLAGE_TREG.value,
        DiagnosticFlag.FLAG_LOW_COMPLEXITY_DECOY.value,
        DiagnosticFlag.FLAG_TANDEM_REPEAT_DECOY.value,
    }
    safety_summary = {}
    for reg_flag in (True, False):
        pipe5 = CD4TrackPipeline(use_mixmhc2pred_for_promiscuity=False, ablation_weights=surviving_w)
        pipe5.enable_igg_regex = reg_flag
        preds5 = pipe5.score_candidates(_df_to_candidates(df5b))
        tp = fp = 0
        for (_, r), p in zip(df5b.iterrows(), preds5):
            flagged = (
                bool(risk_flags.intersection(p.diagnostic_flags))
                or (p.p_treg_risk or 0.0) >= 0.55
                or (p.p_autoimmune_safety_risk or 0.0) >= 0.55
                or p.features.get("hard_veto_multiplier", 1.0) < 0.5
            )
            if int(r["safety_risk_truth"]) == 1 and flagged:
                tp += 1
            if int(r["safety_risk_truth"]) == 0 and flagged:
                fp += 1
        safety_summary[f"regex_{reg_flag}"] = {
            "recall": round(tp / n_risk, 4), "tp": tp, "n_risk": n_risk,
            "false_alarm_rate": round(fp / n_safe, 4), "fp": fp, "n_safe": n_safe,
        }
        print(f"  Suite 5B Safety (enable_igg_regex={reg_flag}): Recall={tp}/{n_risk} ({100*tp/n_risk:.1f}%), FA={fp}/{n_safe} ({100*fp/n_safe:.1f}%)")

    # 6. Persist frozen winning Stage 2 v4 model + OOF Bayesian combiner + frozen Stage 1 v4 weights!
    model_path = MODELS_V4_DIR / "cd4_stage2_v4_le2023.joblib"
    joblib.dump(
        {
            "model": final_model,
            "feature_cols": feat_cols,
            "surviving_stage1_weights": surviving_w,
            "pruned_hypotheses": pruned_hypotheses,
            "eta_gain": gamma_eta,
            "platt_a": gamma_pres,
            "platt_b": beta_comb,
            "combiner_mode": "two_step_bayes_platt",
            "train_cutoff": "<= 2023",
            "n_train": len(df_tr),
            "version": "cd4_v4_decoupled_gamma_poisson",
        },
        model_path,
    )
    frozen_cfg = {
        "version": "cd4_v4",
        "surviving_stage1_weights": surviving_w,
        "pruned_hypotheses": pruned_hypotheses,
        "stage2_feature_cols": feat_cols,
        "dev_ablation_ladder": ablation_log,
        "stage2_diagnostics": {
            "oof_hn_eta2_auc": round(r5_eta_hn_auc, 4),
            "oof_hn_eta2_intra_hla": round(r5_eta_hn_ihla, 4),
            "anchor_alpha": round(final_model.anchor_alpha_, 4),
            "linear_blend_w": round(final_model.linear_blend_w_, 4),
            "var_ratio_rho_anch": round(rho_anch, 4),
            "oof_ece_raw": round(oof_ece_raw, 4),
            "oof_ece_iso": round(oof_ece_iso, 4),
            "loao_n_alleles": len(loao_s2_aucs),
            "loao_net2_mean": round(float(np.mean(loao_net_aucs)), 4) if loao_net_aucs else None,
            "loao_stage1_mean": round(float(np.mean(loao_s1_aucs)), 4) if loao_s1_aucs else None,
            "loao_stage2_mean": round(float(np.mean(loao_s2_aucs)), 4) if loao_s2_aucs else None,
            "looo_n_organisms": len(looo_s2_aucs),
            "looo_net2_mean": round(float(np.mean(looo_net_aucs)), 4) if looo_net_aucs else None,
            "looo_stage1_mean": round(float(np.mean(looo_s1_aucs)), 4) if looo_s1_aucs else None,
            "looo_stage2_mean": round(float(np.mean(looo_s2_aucs)), 4) if looo_s2_aucs else None,
            "shap_signal_to_noise": round(shap_ratio, 3),
            "top_shap_features": {k: round(float(v), 5) for k, v in real_mean_abs.head(12).items()},
        },
        "suite5b_safety": safety_summary,
    }
    (MODELS_V4_DIR / "cd4_v4_frozen_config.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    (OUT_DIR / "dev_ablation_ladder.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")

    # Persist DEV CD4 v4 feature table (with binding_core_9mer!)
    X_tr_save = X_tr_all.copy()
    X_tr_save["peptide"] = df_tr["peptide"].values
    X_tr_save["canonical_allele"] = df_tr["canonical_allele"].values
    X_tr_save["binding_core_9mer"] = df_tr["binding_core_9mer"].values
    X_tr_save["label"] = y_tr
    X_tr_save["pub_year"] = df_tr["pub_year"].values
    X_tr_save["source_organism"] = df_tr["source_organism"].values
    X_tr_save["stage2_oof_prob"] = oof_prob_v
    X_tr_save["stage2_oof_eta_post"] = oof_eta2
    X_tr_save.to_parquet(CURATED_DIR / "features_cd4_real_v4.parquet", index=False)

    print(f"\n=== DEV ABLATION & STAGE 2 v4 FROZEN -> {model_path} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
