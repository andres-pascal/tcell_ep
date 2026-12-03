"""Falsifiable DEV-ONLY (<= 2023) Ablation Ladder & GPU Training for v7.0 PMHCTCRCrossAttentionNet (CD8+ & CD4+).

STRICT ANTI-FALLACY RULES:
- Touches ONLY DEV data with `pub_year <= 2023` (`iedb_real <= 2023` + `dev_v6` 2-class + `dev_v7` 2-class).
- ZERO training, tuning, or evaluation on Lockbox Suites 6-10, Virgin Lockbox Suite 11, or Clinical TESLA 3B!
- Trains 5-fold leak-free cluster-disjoint PyTorch GPU ensembles (`RTX 2000 Ada`) with:
    * Frozen `ESM-2 35M` per-residue peptide & 34-aa IMGT/DTU MHC-I / MHC-II groove embeddings
    * 4-Head Peptide -> MHC Groove Cross-Attention + Role-Stratified Pooling
    * Strictly Positive Monotonic `BA`-Primary Biophysical Anchor
    * Intra-`(Study, Allele)` Pairwise Logistic Margin + Donor-Weighted Beta-Binomial `(r,k)` Loss
    * Additive training-only assay nuisance offset (ZEROED at validation & inference!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcell_approach.adapters import (  # noqa: E402
    BigMHCELGPUExtractor,
    ConsensusAggregator,
    ESM2GPUResidueEmbedder,
    build_configured_adapters,
)
from tcell_approach.evaluation import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.evaluation.hard_negatives import sample_symmetric_joint_hard_negatives  # noqa: E402
from tcell_approach.evaluation.metrics import continuous_donor_rk_metrics, weighted_intra_stratum_auroc  # noqa: E402
from tcell_approach.models import (  # noqa: E402
    V7_CD4_ANCHOR_COLS,
    V7_CD4_PHYS_COLS,
    V7_CD8_ANCHOR_COLS,
    V7_CD8_PHYS_COLS,
    V7CrossAttentionClient,
    compute_intra_hla_debias_weights,
    compute_organism_cap_weights,
    compute_v6_beta_binomial_targets_and_weights,
)
from tcell_approach.models.residual_ml import _make_group_folds  # noqa: E402
from tcell_approach.schemas import HLAPrediction, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import (  # noqa: E402
    SelfToleranceIndex,
    get_default_wt_reconstructor,
    load_real_or_default_self_peptidome,
)
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402

CURATED_DIR = ROOT / "data" / "curated"
BENCH_DIR = ROOT / "data" / "benchmark_h2h"
DEV_V6_DIR = BENCH_DIR / "dev_v6"
DEV_V7_DIR = BENCH_DIR / "dev_v7"
MODELS_V7_DIR = BENCH_DIR / "models_v7"
OUT_V6_CACHE = ROOT / "outputs" / "benchmark_v6" / "dev_hla_cache"
OUT_V7_DIR = ROOT / "outputs" / "benchmark_v7"
CACHE_V7_DIR = OUT_V7_DIR / "dev_hla_cache"
MODELS_V7_DIR.mkdir(parents=True, exist_ok=True)
CACHE_V7_DIR.mkdir(parents=True, exist_ok=True)


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    m = np.isfinite(s) & np.isfinite(y)
    if int(np.sum(m)) < 4 or len(set(y[m].astype(int).tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y[m].astype(int), s[m]))


def _parse_regime(val: Any) -> RegimeType:
    s = str(val or "viral").strip().lower()
    if s in {"viral", "bacterial", "fungal", "parasitic", "cancer", "autoimmune"}:
        return RegimeType(s)
    return RegimeType.VIRAL


def _df_to_candidates(df: pd.DataFrame, track: TrackType) -> list[PeptideCandidate]:
    cands: list[PeptideCandidate] = []
    for row in df.to_dict(orient="records"):
        wt = row.get("wt_peptide")
        wt_s = str(wt).strip().upper() if (wt is not None and pd.notna(wt) and str(wt).strip()) else None
        src = str(row.get("source_protein_id") or "unknown").strip()
        cands.append(
            PeptideCandidate(
                peptide=str(row["peptide"]).strip().upper(),
                allele=str(row["canonical_allele"]).strip(),
                track=track,
                regime=_parse_regime(row.get("regime", "viral")),
                source_protein_id=src if src else "unknown",
                wt_peptide=wt_s,
            )
        )
    return cands


def _build_assay_channel_flags(df: pd.DataFrame) -> np.ndarray:
    is_exvivo = np.zeros(len(df), dtype=np.float32)
    is_mm = np.zeros(len(df), dtype=np.float32)
    for i, row in enumerate(df.to_dict(orient="records")):
        at = str(row.get("assay_type") or row.get("assay_group") or "").strip().lower()
        cc = str(row.get("culture_condition") or "").strip().lower()
        if "multimer" in at or "tetramer" in at:
            is_mm[i] = 1.0
        if "direct ex vivo" in cc or at in {"elispot", "ics", "aim_arte", "elisa", "cytokine"}:
            is_exvivo[i] = 1.0
    return np.column_stack([is_exvivo, is_mm])


def _load_or_build_cd8_hla_cache(df: pd.DataFrame, adapters8: list[Any]) -> dict[tuple[str, str], HLAPrediction]:
    hla_map: dict[tuple[str, str], HLAPrediction] = {}

    f2_path = CURATED_DIR / "features_cd8_real_v2.parquet"
    if f2_path.exists():
        f2 = pd.read_parquet(f2_path)
        for r in f2.to_dict(orient="records"):
            pep = str(r["peptide"]).strip().upper()
            al = str(r["canonical_allele"]).strip()
            has_stab = float(r.get("has_direct_stability", 0.0)) > 0.5
            hla_map[(pep, al)] = HLAPrediction(
                peptide=pep,
                canonical_allele=al,
                raw_allele=al,
                track=TrackType.CD8,
                backbone_name="netmhcpan+netmhcstabpan",
                backbone_version="4.2f+1.0c",
                status="OK",
                rank_el=float(r["rank_el"]) if pd.notna(r.get("rank_el")) else None,
                rank_ba=float(r["rank_ba"]) if pd.notna(r.get("rank_ba")) else None,
                score_el=float(r["score_el"]) if pd.notna(r.get("score_el")) else None,
                stability_t_half_h=float(r["t_half_h"]) if (has_stab and pd.notna(r.get("t_half_h"))) else None,
                rank_stab=float(r["rank_stab"]) if (has_stab and pd.notna(r.get("rank_stab"))) else None,
                stab_distance_to_train=float(r["stab_distance_to_train"]) if pd.notna(r.get("stab_distance_to_train")) else 0.0,
                distance_to_train=float(r["distance_to_train"]) if pd.notna(r.get("distance_to_train")) else 0.0,
                bulge_ip=int(r["bulge_ip"]) if pd.notna(r.get("bulge_ip")) else 0,
                gap_gl=int(r["gap_gl"]) if pd.notna(r.get("gap_gl")) else 0,
            )

    for cache_p in (OUT_V6_CACHE / "cd8_dev_v6_extra_hla.parquet", CACHE_V7_DIR / "cd8_dev_v7_extra_hla.parquet"):
        if cache_p.exists():
            cdf = pd.read_parquet(cache_p)
            for r in cdf.to_dict(orient="records"):
                pep = str(r["peptide"]).strip().upper()
                al = str(r["canonical_allele"]).strip()
                hla_map[(pep, al)] = HLAPrediction(
                    peptide=pep,
                    canonical_allele=al,
                    raw_allele=al,
                    track=TrackType.CD8,
                    backbone_name="netmhcpan+netmhcstabpan",
                    backbone_version="4.2f+1.0c",
                    status="OK",
                    rank_el=float(r["rank_el"]) if pd.notna(r.get("rank_el")) else None,
                    rank_ba=float(r["rank_ba"]) if pd.notna(r.get("rank_ba")) else None,
                    score_el=float(r["score_el"]) if pd.notna(r.get("score_el")) else None,
                    stability_t_half_h=float(r["stability_t_half_h"]) if pd.notna(r.get("stability_t_half_h")) else None,
                    rank_stab=float(r["rank_stab"]) if pd.notna(r.get("rank_stab")) else None,
                    stab_distance_to_train=float(r["stab_distance_to_train"]) if pd.notna(r.get("stab_distance_to_train")) else 0.0,
                    distance_to_train=float(r["distance_to_train"]) if pd.notna(r.get("distance_to_train")) else 0.0,
                )

    missing_cands: list[PeptideCandidate] = []
    seen_m: set[tuple[str, str]] = set()
    for r in df.to_dict(orient="records"):
        pep = str(r["peptide"]).strip().upper()
        al = str(r["canonical_allele"]).strip()
        if (pep, al) not in hla_map and (pep, al) not in seen_m:
            seen_m.add((pep, al))
            missing_cands.append(PeptideCandidate(peptide=pep, allele=al, track=TrackType.CD8, regime=_parse_regime(r.get("regime"))))

    if missing_cands:
        print(f"  [CD8 DEV v7 HLA] Scoring {len(missing_cands)} new pairs with real DTU adapters...", flush=True)
        raw_p: list[HLAPrediction] = []
        for ad in adapters8:
            if ad.is_available():
                raw_p.extend(ad.predict(missing_cands))
        new_rows = []
        for cons in ConsensusAggregator.aggregate(raw_p):
            if cons.status == "OK":
                hla_map[(cons.peptide, cons.canonical_allele)] = cons
                new_rows.append(
                    {
                        "peptide": cons.peptide,
                        "canonical_allele": cons.canonical_allele,
                        "rank_el": cons.rank_el,
                        "rank_ba": cons.rank_ba,
                        "score_el": cons.score_el,
                        "stability_t_half_h": cons.stability_t_half_h,
                        "rank_stab": cons.rank_stab,
                        "stab_distance_to_train": cons.stab_distance_to_train,
                        "distance_to_train": cons.distance_to_train,
                    }
                )
        if new_rows:
            v7_cache = CACHE_V7_DIR / "cd8_dev_v7_extra_hla.parquet"
            prev = pd.read_parquet(v7_cache) if v7_cache.exists() else pd.DataFrame()
            pd.concat([prev, pd.DataFrame(new_rows)], ignore_index=True).drop_duplicates(
                subset=["peptide", "canonical_allele"], keep="last"
            ).to_parquet(v7_cache, index=False)
    return hla_map


def _load_or_build_cd4_hla_cache(df: pd.DataFrame, adapters4: list[Any]) -> dict[tuple[str, str], HLAPrediction]:
    hla_map: dict[tuple[str, str], HLAPrediction] = {}

    f2_path = CURATED_DIR / "features_cd4_real_v2.parquet"
    if f2_path.exists():
        f2 = pd.read_parquet(f2_path)
        for r in f2.to_dict(orient="records"):
            pep = str(r["peptide"]).strip().upper()
            al = str(r["canonical_allele"]).strip()
            c_st = int(r["core_start_idx"]) if pd.notna(r.get("core_start_idx")) else 0
            c_st = max(0, min(max(0, len(pep) - 9), c_st))
            inv = int(round(float(r.get("is_inverted_binding", 0.0))))
            ori = -1 if inv == 1 else 1
            raw_c9 = pep[c_st : c_st + 9] if len(pep) >= 9 else pep
            c9 = raw_c9[::-1] if ori == -1 else raw_c9
            hla_map[(pep, al)] = HLAPrediction(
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

    for cache_p in (OUT_V6_CACHE / "cd4_dev_v6_extra_hla.parquet", CACHE_V7_DIR / "cd4_dev_v7_extra_hla.parquet"):
        if cache_p.exists():
            cdf = pd.read_parquet(cache_p)
            for r in cdf.to_dict(orient="records"):
                pep = str(r["peptide"]).strip().upper()
                al = str(r["canonical_allele"]).strip()
                c_st = int(r["core_start_idx"])
                ori = int(r["orientation"])
                hla_map[(pep, al)] = HLAPrediction(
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
                    binding_core_9mer=str(r["binding_core_9mer"]),
                    core_start_idx=c_st,
                    core_rel=float(r["core_rel"]) if pd.notna(r.get("core_rel")) else None,
                    orientation=ori,
                    pfr_n=pep[:c_st],
                    pfr_c=pep[c_st + 9 :],
                    distance_to_train=float(r["distance_to_train"]) if pd.notna(r.get("distance_to_train")) else 0.0,
                )

    missing_cands: list[PeptideCandidate] = []
    seen_m: set[tuple[str, str]] = set()
    for r in df.to_dict(orient="records"):
        pep = str(r["peptide"]).strip().upper()
        al = str(r["canonical_allele"]).strip()
        if (pep, al) not in hla_map and (pep, al) not in seen_m:
            seen_m.add((pep, al))
            missing_cands.append(PeptideCandidate(peptide=pep, allele=al, track=TrackType.CD4, regime=_parse_regime(r.get("regime"))))

    if missing_cands:
        print(f"  [CD4 DEV v7 HLA] Scoring {len(missing_cands)} new pairs with real NetMHCIIpan-4.3...", flush=True)
        raw_p: list[HLAPrediction] = []
        for ad in adapters4:
            if ad.is_available():
                raw_p.extend(ad.predict(missing_cands))
        new_rows = []
        for cons in ConsensusAggregator.aggregate(raw_p):
            if cons.status == "OK":
                hla_map[(cons.peptide, cons.canonical_allele)] = cons
                new_rows.append(
                    {
                        "peptide": cons.peptide,
                        "canonical_allele": cons.canonical_allele,
                        "rank_el": cons.rank_el,
                        "rank_ba": cons.rank_ba,
                        "score_el": cons.score_el,
                        "score_ba": cons.score_ba,
                        "ic50_nm": cons.ic50_nm,
                        "binding_core_9mer": cons.binding_core_9mer or cons.peptide[:9],
                        "core_start_idx": cons.core_start_idx,
                        "core_rel": cons.core_rel,
                        "orientation": cons.orientation,
                        "distance_to_train": cons.distance_to_train,
                    }
                )
        if new_rows:
            v7_cache = CACHE_V7_DIR / "cd4_dev_v7_extra_hla.parquet"
            prev = pd.read_parquet(v7_cache) if v7_cache.exists() else pd.DataFrame()
            pd.concat([prev, pd.DataFrame(new_rows)], ignore_index=True).drop_duplicates(
                subset=["peptide", "canonical_allele"], keep="last"
            ).to_parquet(v7_cache, index=False)
    return hla_map


def _load_or_build_cd4_pan24_cache(peptides: list[str]) -> dict[str, dict[str, Any]]:
    pan24: dict[str, dict[str, Any]] = {}
    for cp in (OUT_V6_CACHE / "cd4_dev_v6_pan24_cache.json", CACHE_V7_DIR / "cd4_dev_v7_pan24_cache.json"):
        if cp.exists():
            try:
                pan24.update(json.loads(cp.read_text(encoding="utf-8")))
            except Exception:
                pass
    need = sorted({p.strip().upper() for p in peptides if p and len(p.strip()) >= 9 and p.strip().upper() not in pan24})
    if need:
        print(f"  [CD4 Pan-24 v7] Computing 24-locus EL+BA promiscuity for {len(need)} new DEV v7 peptides...", flush=True)
        t_p = time.perf_counter()
        new_p = compute_batch_pan_locus_promiscuity_v6(need, use_netmhciipan_wsl=True)
        pan24.update(new_p)
        v7_p = CACHE_V7_DIR / "cd4_dev_v7_pan24_cache.json"
        v7_p.write_text(json.dumps(new_p), encoding="utf-8")
        print(f"  [CD4 Pan-24 v7] Done in {time.perf_counter() - t_p:.1f}s (total cached={len(pan24)}).", flush=True)
    return pan24


def _eval_oof_suite(
    name: str,
    y: np.ndarray,
    scores: np.ndarray,
    strata: list[str],
    peptides: list[str],
    alleles: list[str],
    rank_el: np.ndarray,
    rank_ba: np.ndarray,
    r_pos: np.ndarray,
    k_tot: np.ndarray,
) -> dict[str, Any]:
    pooled = _safe_auc(y, scores)
    df_tmp = pd.DataFrame(
        {
            "peptide": peptides,
            "canonical_allele": alleles,
            "label": y,
            "rank_el": rank_el,
            "rank_ba": rank_ba,
            "_score": scores,
            "_stratum": strata,
        }
    )
    intra = weighted_intra_stratum_auroc(df_tmp, score_col="_score", group_cols="_stratum")
    hn_df = sample_symmetric_joint_hard_negatives(df_tmp, caliper_log10_joint=0.35, seed=42)
    sym_hn = (
        _safe_auc(hn_df["label"].to_numpy(dtype=int), hn_df["_score"].to_numpy(dtype=float))
        if len(hn_df) >= 20
        else float("nan")
    )
    m5 = np.isfinite(r_pos) & np.isfinite(k_tot) & (k_tot >= 5.0)
    rk_m = (
        continuous_donor_rk_metrics(r_pos[m5], k_tot[m5], np.clip(scores[m5], 1e-4, 1.0 - 1e-4))
        if int(np.sum(m5)) >= 5
        else {"n_valid": 0, "spearman_rho": None}
    )
    out = {
        "model": name,
        "pooled_auroc": round(pooled, 4),
        "weighted_intra_stratum_auroc": round(float(intra["weighted_auroc"]), 4) if intra["weighted_auroc"] is not None else None,
        "n_informative_strata": int(intra["n_strata"]),
        "sym_joint_hardneg_auroc": round(sym_hn, 4) if np.isfinite(sym_hn) else None,
        "sym_joint_hardneg_n": int(len(hn_df)),
        "donor_rk_spearman_k5": round(float(rk_m["spearman_rho"]), 4) if rk_m["spearman_rho"] is not None else None,
        "donor_rk_n_k5": int(rk_m["n_valid"]),
    }
    print(
        f"  [{name:<34}] Pooled={out['pooled_auroc']:.4f} | wIntra={out['weighted_intra_stratum_auroc']} "
        f"({out['n_informative_strata']} strata) | SymHN={out['sym_joint_hardneg_auroc']} (n={out['sym_joint_hardneg_n']}) "
        f"| r/k rho(k>=5)={out['donor_rk_spearman_k5']} (n={out['donor_rk_n_k5']})",
        flush=True,
    )
    return out


def _build_training_targets_weights_and_folds(
    df: pd.DataFrame,
    y_bin: np.ndarray,
    alleles: list[str],
    organisms: list[str],
    strata: list[str],
    groups: np.ndarray,
    r_pos: np.ndarray,
    k_tot: np.ndarray,
    x_nuis: np.ndarray,
) -> dict[str, np.ndarray]:
    y_tgt, w_prec, _ = compute_v6_beta_binomial_targets_and_weights(
        y_bin,
        n_subjects_pos=r_pos,
        n_subjects_tested=k_tot,
        assay_is_direct_ex_vivo=x_nuis[:, 0],
        assay_is_multimer=x_nuis[:, 1],
    )
    w_org = compute_organism_cap_weights(y_bin, organisms, max_class_share=0.22)
    w_skew = np.ones(len(y_bin), dtype=np.float64)
    by_o: dict[str, list[int]] = {}
    for i_o, o_name in enumerate(organisms):
        by_o.setdefault(str(o_name), []).append(i_o)
    for _o, idxs_o in by_o.items():
        if len(idxs_o) >= 15:
            pr_o = float(np.mean(y_bin[idxs_o]))
            if pr_o >= 0.90 or pr_o <= 0.10:
                w_skew[idxs_o] = 0.35
    sw = compute_intra_hla_debias_weights(y_bin, alleles, base_weights=w_prec * w_org * w_skew)

    # Encode stratum_id and allele_id as compact integers
    uniq_s = {s: i for i, s in enumerate(sorted(set(strata)))}
    uniq_a = {a: i for i, a in enumerate(sorted(set(alleles)))}
    stratum_id = np.asarray([uniq_s[s] for s in strata], dtype=np.int32)
    allele_id = np.asarray([uniq_a[a] for a in alleles], dtype=np.int32)

    rng = np.random.default_rng(42)
    fold_lists = _make_group_folds(groups, y_bin, 5, rng)
    fold_id = np.full(len(y_bin), -1, dtype=np.int32)
    for fi, idxs in enumerate(fold_lists):
        fold_id[idxs] = fi

    return {
        "y_target": y_tgt.astype(np.float32),
        "sample_weight": sw.astype(np.float32),
        "stratum_id": stratum_id,
        "allele_id": allele_id,
        "fold_id": fold_id,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 98)
    print("v7.0 DEV-ONLY (<= 2023) GPU CROSS-ATTENTION ABLATION LADDER & ENSEMBLE TRAINING (CD8+ & CD4+)")
    print("STRICT ANTI-FALLACY: ZERO TOUCH ON LOCKBOX SUITES 6-11 OR CLINICAL TESLA 3B!")
    print("=" * 98, flush=True)

    adapters8, v8 = build_configured_adapters(TrackType.CD8)
    adapters4, v4 = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    embedder = ESM2GPUResidueEmbedder()
    client = V7CrossAttentionClient(esm2_embedder=embedder)
    print(f"Backbones CD8={v8} | CD4={v4}", flush=True)

    common_cols = [
        "peptide", "canonical_allele", "label", "regime", "source_protein_id",
        "source_organism", "pub_year", "assay_type", "culture_condition",
        "pubmed_id", "n_subjects_positive", "n_subjects_tested", "_priority",
    ]

    # =========================================================================
    # PART 1: CD8+ DEV <= 2023 (Merged base + dev_v6 + dev_v7 2-class donors!)
    # =========================================================================
    print("\n--- PART 1: CD8+ DEV <= 2023 (ESM-2 35M x 34-aa MHC-I Groove Cross-Attention) ---", flush=True)
    df8_base = pd.read_csv(CURATED_DIR / "iedb_cd8_real.tsv.gz", sep="\t")
    df8_base = df8_base[df8_base["pub_year"] <= 2023].copy()
    df8_base["n_subjects_positive"] = np.nan
    df8_base["n_subjects_tested"] = np.nan
    df8_base["pubmed_id"] = df8_base["source_organism"].astype(str)
    df8_base["culture_condition"] = ""
    df8_base["_priority"] = 0

    df8_v6 = pd.read_csv(DEV_V6_DIR / "dev_cd8_exvivo_donors_le2023.tsv.gz", sep="\t")
    df8_v6 = df8_v6[df8_v6["regime"].astype(str).str.lower() != "autoimmune"].copy()
    pm8 = df8_v6.groupby("pubmed_id")["label"].nunique()
    df8_v6 = df8_v6[df8_v6["pubmed_id"].isin(set(pm8[pm8 >= 2].index))].copy()
    df8_v6["assay_type"] = df8_v6["assay_group"].astype(str)
    df8_v6["_priority"] = 1

    df8_v7 = pd.read_csv(DEV_V7_DIR / "dev_cd8_twoclass_donors_le2023.tsv.gz", sep="\t")
    df8_v7 = df8_v7[df8_v7["regime"].astype(str).str.lower() != "autoimmune"].copy()
    df8_v7["assay_type"] = df8_v7["assay_group"].astype(str)
    df8_v7["_priority"] = 2

    for d_ in (df8_base, df8_v6, df8_v7):
        for c in common_cols:
            if c not in d_.columns:
                d_[c] = ""
    df8 = pd.concat([df8_base[common_cols], df8_v6[common_cols], df8_v7[common_cols]], ignore_index=True)
    df8["peptide"] = df8["peptide"].astype(str).str.strip().str.upper()
    df8["canonical_allele"] = df8["canonical_allele"].astype(str).str.strip()
    df8 = df8.sort_values("_priority", ascending=False).drop_duplicates(
        subset=["peptide", "canonical_allele"], keep="first"
    ).reset_index(drop=True)
    print(
        f"CD8 DEV v7 (<=2023): n={len(df8)} ({int((df8['label']==1).sum())}+ / {int((df8['label']==0).sum())}-), "
        f"donor-powered={int(df8['n_subjects_tested'].notna().sum())}",
        flush=True,
    )

    hla8_map = _load_or_build_cd8_hla_cache(df8, adapters8)
    cands8 = _df_to_candidates(df8, TrackType.CD8)

    pipe8_v6 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6")
    preds8_v6 = pipe8_v6.score_candidates(cands8, precomputed_hla=hla8_map)
    pipe8_v7 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v7")
    preds8_v7 = pipe8_v7.score_candidates(cands8, precomputed_hla=hla8_map)

    ok8 = [i for i, p in enumerate(preds8_v7) if p.status == "OK" and preds8_v6[i].status == "OK"]
    df8 = df8.iloc[ok8].reset_index(drop=True)
    preds8_v6 = [preds8_v6[i] for i in ok8]
    preds8_v7 = [preds8_v7[i] for i in ok8]

    # Auto-WT reconstruction for cancer rows + frozen BigMHC-EL GPU embeddings
    recon = get_default_wt_reconstructor()
    wt_hits_8 = (
        recon.reconstruct_batch(sorted({r["peptide"] for r in df8.to_dict(orient="records") if str(r["regime"]).lower() == "cancer"}))
        if recon.is_loaded
        else {}
    )
    wt_list_8 = [
        (wt_hits_8[p].wt_peptide if (str(reg).lower() == "cancer" and p in wt_hits_8 and wt_hits_8[p].found and wt_hits_8[p].edit_distance in (1, 2)) else "")
        for p, reg in zip(df8["peptide"], df8["regime"])
    ]
    fn_list_8 = [
        (wt_hits_8[p].flank_n if (str(reg).lower() == "cancer" and p in wt_hits_8 and wt_hits_8[p].found and wt_hits_8[p].flank_n) else "")
        for p, reg in zip(df8["peptide"], df8["regime"])
    ]
    fc_list_8 = [
        (wt_hits_8[p].flank_c if (str(reg).lower() == "cancer" and p in wt_hits_8 and wt_hits_8[p].found and wt_hits_8[p].flank_c) else "")
        for p, reg in zip(df8["peptide"], df8["regime"])
    ]

    ext_gpu = BigMHCELGPUExtractor()
    emb8_df = ext_gpu.build_feature_table(
        peptides=df8["peptide"].tolist(),
        alleles=df8["canonical_allele"].tolist(),
        wt_peptides=[w if w else None for w in wt_list_8],
        use_gpu=True,
    )
    feat8_df = pd.concat(
        [pd.DataFrame([dict(p.features) for p in preds8_v7]).reset_index(drop=True), emb8_df.reset_index(drop=True)],
        axis=1,
    )
    feat8_df["peptide"] = df8["peptide"].values
    feat8_df["canonical_allele"] = df8["canonical_allele"].values
    feat8_df["wt_peptide"] = wt_list_8
    feat8_df["flank_n"] = fn_list_8
    feat8_df["flank_c"] = fc_list_8

    y8 = df8["label"].to_numpy(dtype=int)
    alleles8 = df8["canonical_allele"].tolist()
    orgs8 = df8["source_organism"].astype(str).tolist()
    strata8 = [f"{df8['pubmed_id'].iloc[i]}|{alleles8[i]}" for i in range(len(df8))]
    r8 = df8["n_subjects_positive"].to_numpy(dtype=np.float64)
    k8 = df8["n_subjects_tested"].to_numpy(dtype=np.float64)
    rk_el8 = feat8_df["rank_el"].to_numpy(dtype=np.float64)
    rk_ba8 = feat8_df["rank_ba"].to_numpy(dtype=np.float64)
    peps8 = df8["peptide"].tolist()
    x_nuis8 = _build_assay_channel_flags(df8)
    groups8 = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3).build_clusters(df8)
    t8 = _build_training_targets_weights_and_folds(df8, y8, alleles8, orgs8, strata8, groups8, r8, k8, x_nuis8)

    cd8_ablation: list[dict[str, Any]] = []
    cd8_ablation.append(
        _eval_oof_suite("V7-C0_CD8_v6_FaseI", y8, np.array([p.p_pop_response for p in preds8_v6]), strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)
    )
    cd8_ablation.append(
        _eval_oof_suite("V7-C1_CD8_v7_FaseI_BABalanced", y8, np.array([p.p_pop_response for p in preds8_v7]), strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)
    )

    # Ablation ladder on RTX 2000 Ada GPU (3 architectures on IDENTICAL folds!)
    cd8_gpu_runs: dict[str, dict[str, Any]] = {}
    for tag, arch_m, out_pt in [
        ("V7-C2_CD8_Tabular_MLP_Anchor", "anchor_plus_mlp", OUT_V7_DIR / "ablation_cd8_mlp.pt"),
        ("V7-C3_CD8_ESM2_SelfAttn_NoMHC", "crossattn_no_mhc", OUT_V7_DIR / "ablation_cd8_nomhc.pt"),
        ("V7-C4_CD8_Full_CrossAttn_ESM2xMHC", "crossattn_full", MODELS_V7_DIR / "cd8_pmhc_crossattn_v7_le2023.pt"),
    ]:
        oof_p = OUT_V7_DIR / f"{tag}_oof.npz"
        summ = client.train_ensemble(
            df=feat8_df,
            track="cd8",
            output_model_path=out_pt,
            y_bin=y8,
            y_target=t8["y_target"],
            sample_weight=t8["sample_weight"],
            stratum_id=t8["stratum_id"],
            allele_id=t8["allele_id"],
            fold_id=t8["fold_id"],
            anchor_cols=V7_CD8_ANCHOR_COLS,
            phys_cols=V7_CD8_PHYS_COLS,
            x_nuisance=x_nuis8,
            arch_mode=arch_m,
            epochs=45,
            patience=12,
            lr=1.5e-3,
            weight_decay=5e-2,
            dropout=0.40,
            residual_cap=1.40,
            batch_size=160,
            w_pair=0.60,
            w_allele_pair=0.15,
            w_bb=0.45,
            w_reg=0.04,
            seed=42,
            oof_npz=oof_p,
        )
        with np.load(oof_p) as zf:
            oof_prob = zf["oof_prob"].astype(np.float64)
        ab_row = _eval_oof_suite(tag, y8, oof_prob, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8)
        ab_row["gpu_elapsed_s"] = summ["elapsed_s"]
        ab_row["n_params_per_fold"] = summ["n_params_per_fold"]
        cd8_ablation.append(ab_row)
        cd8_gpu_runs[tag] = summ

    # =========================================================================
    # PART 2: CD4+ DEV <= 2023 (Purged base + dev_v6 + dev_v7 717 2-class 4-digit!)
    # =========================================================================
    print("\n--- PART 2: CD4+ DEV <= 2023 (13-Pos Aligned ESM-2 x 34-aa MHC-II Groove Cross-Attention) ---", flush=True)
    df4_base = pd.read_csv(CURATED_DIR / "iedb_cd4_real.tsv.gz", sep="\t")
    df4_base = df4_base[df4_base["pub_year"] <= 2023].copy()
    df4_base = df4_base[df4_base["assay_type"].astype(str).str.lower() != "unknown"].copy()
    df4_base["n_subjects_positive"] = np.nan
    df4_base["n_subjects_tested"] = np.nan
    df4_base["pubmed_id"] = df4_base["source_organism"].astype(str)
    df4_base["culture_condition"] = ""
    df4_base["_priority"] = 0

    df4_v6 = pd.read_csv(DEV_V6_DIR / "dev_cd4_exvivo_donors_le2023.tsv.gz", sep="\t")
    df4_v6 = df4_v6[
        (df4_v6["regime"].astype(str).str.lower() != "autoimmune") & (~df4_v6["is_human_self"].astype(bool))
    ].copy()
    pm4 = df4_v6.groupby("pubmed_id")["label"].nunique()
    df4_v6 = df4_v6[df4_v6["pubmed_id"].isin(set(pm4[pm4 >= 2].index))].copy()
    df4_v6["assay_type"] = df4_v6["assay_group"].astype(str)
    df4_v6["_priority"] = 1

    df4_v7 = pd.read_csv(DEV_V7_DIR / "dev_cd4_twoclass_4digit_le2023.tsv.gz", sep="\t")
    df4_v7 = df4_v7[df4_v7["regime"].astype(str).str.lower() != "autoimmune"].copy()
    df4_v7["assay_type"] = df4_v7["assay_group"].astype(str)
    df4_v7["_priority"] = 2

    for d_ in (df4_base, df4_v6, df4_v7):
        for c in common_cols:
            if c not in d_.columns:
                d_[c] = ""
    df4 = pd.concat([df4_base[common_cols], df4_v6[common_cols], df4_v7[common_cols]], ignore_index=True)
    df4["peptide"] = df4["peptide"].astype(str).str.strip().str.upper()
    df4["canonical_allele"] = df4["canonical_allele"].astype(str).str.strip()
    df4 = df4.sort_values("_priority", ascending=False).drop_duplicates(
        subset=["peptide", "canonical_allele"], keep="first"
    ).reset_index(drop=True)
    print(
        f"CD4 DEV v7 (<=2023): n={len(df4)} ({int((df4['label']==1).sum())}+ / {int((df4['label']==0).sum())}-), "
        f"donor-powered={int(df4['n_subjects_tested'].notna().sum())}",
        flush=True,
    )

    hla4_map = _load_or_build_cd4_hla_cache(df4, adapters4)
    pan24_map = _load_or_build_cd4_pan24_cache(df4["peptide"].tolist())
    cands4 = _df_to_candidates(df4, TrackType.CD4)

    pipe4_v6 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v6")
    preds4_v6 = pipe4_v6.score_candidates(cands4, precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map)
    pipe4_v7 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v7")
    preds4_v7 = pipe4_v7.score_candidates(cands4, precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map)

    ok4 = [i for i, p in enumerate(preds4_v7) if p.status == "OK" and preds4_v6[i].status == "OK"]
    df4 = df4.iloc[ok4].reset_index(drop=True)
    preds4_v6 = [preds4_v6[i] for i in ok4]
    preds4_v7 = [preds4_v7[i] for i in ok4]

    feat4_df = pd.DataFrame([dict(p.features) for p in preds4_v7]).reset_index(drop=True)
    feat4_df["peptide"] = df4["peptide"].values
    feat4_df["canonical_allele"] = df4["canonical_allele"].values
    feat4_df["wt_peptide"] = ""
    feat4_df["flank_n"] = ""
    feat4_df["flank_c"] = ""

    y4 = df4["label"].to_numpy(dtype=int)
    alleles4 = df4["canonical_allele"].tolist()
    orgs4 = df4["source_organism"].astype(str).tolist()
    strata4 = [f"{df4['pubmed_id'].iloc[i]}|{alleles4[i]}" for i in range(len(df4))]
    r4 = df4["n_subjects_positive"].to_numpy(dtype=np.float64)
    k4 = df4["n_subjects_tested"].to_numpy(dtype=np.float64)
    rk_el4 = feat4_df["rank_el"].to_numpy(dtype=np.float64)
    rk_ba4 = feat4_df["rank_ba"].to_numpy(dtype=np.float64)
    peps4 = df4["peptide"].tolist()
    x_nuis4 = _build_assay_channel_flags(df4)
    groups4 = ZeroLeakageSplitter(track="cd4", nested_overlap_k=7).build_clusters(df4)
    t4 = _build_training_targets_weights_and_folds(df4, y4, alleles4, orgs4, strata4, groups4, r4, k4, x_nuis4)

    cd4_ablation: list[dict[str, Any]] = []
    cd4_ablation.append(
        _eval_oof_suite("V7-D0_CD4_v6_FaseI_70EL30BA", y4, np.array([float(p.p_teff or p.p_pop_response) for p in preds4_v6]), strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    )
    cd4_ablation.append(
        _eval_oof_suite("V7-D1_CD4_v7_FaseI_60BA40EL", y4, np.array([float(p.p_teff or p.p_pop_response) for p in preds4_v7]), strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
    )

    cd4_gpu_runs: dict[str, dict[str, Any]] = {}
    for tag, arch_m, out_pt in [
        ("V7-D2_CD4_Tabular_MLP_Anchor", "anchor_plus_mlp", OUT_V7_DIR / "ablation_cd4_mlp.pt"),
        ("V7-D3_CD4_ESM2_SelfAttn_NoMHC", "crossattn_no_mhc", OUT_V7_DIR / "ablation_cd4_nomhc.pt"),
        ("V7-D4_CD4_Full_CrossAttn_ESM2xMHC", "crossattn_full", MODELS_V7_DIR / "cd4_pmhc_crossattn_v7_le2023.pt"),
    ]:
        oof_p = OUT_V7_DIR / f"{tag}_oof.npz"
        summ = client.train_ensemble(
            df=feat4_df,
            track="cd4",
            output_model_path=out_pt,
            y_bin=y4,
            y_target=t4["y_target"],
            sample_weight=t4["sample_weight"],
            stratum_id=t4["stratum_id"],
            allele_id=t4["allele_id"],
            fold_id=t4["fold_id"],
            anchor_cols=V7_CD4_ANCHOR_COLS,
            phys_cols=V7_CD4_PHYS_COLS,
            x_nuisance=x_nuis4,
            arch_mode=arch_m,
            epochs=45,
            patience=12,
            lr=1.5e-3,
            weight_decay=5e-2,
            dropout=0.42,
            residual_cap=1.35,
            batch_size=160,
            w_pair=0.65,
            w_allele_pair=0.15,
            w_bb=0.45,
            w_reg=0.045,
            seed=42,
            oof_npz=oof_p,
        )
        with np.load(oof_p) as zf:
            oof_prob = zf["oof_prob"].astype(np.float64)
        ab_row = _eval_oof_suite(tag, y4, oof_prob, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4)
        ab_row["gpu_elapsed_s"] = summ["elapsed_s"]
        ab_row["n_params_per_fold"] = summ["n_params_per_fold"]
        cd4_ablation.append(ab_row)
        cd4_gpu_runs[tag] = summ

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cd8_dev_n": int(len(df8)),
        "cd4_dev_n": int(len(df4)),
        "cd8_ablation": cd8_ablation,
        "cd4_ablation": cd4_ablation,
        "cd8_gpu_runs": cd8_gpu_runs,
        "cd4_gpu_runs": cd4_gpu_runs,
    }
    (OUT_V7_DIR / "dev_v7_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Frozen v7.0 GPU Cross-Attention ensembles saved to {MODELS_V7_DIR} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
