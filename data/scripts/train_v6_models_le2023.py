"""Falsifiable DEV-ONLY (<= 2023) Ablation Ladder & Stage-2 Training for v6.0 (CD8+ & CD4+).

STRICT ANTI-FALLACY RULES:
- Touches ONLY DEV data with `pub_year <= 2023`:
    * CD8+: `iedb_cd8_real.tsv.gz (<=2023)` merged with `dev_cd8_exvivo_donors_le2023.tsv.gz`
    * CD4+: `iedb_cd4_real.tsv.gz (<=2023)` (purging label-blind `assay_type == "unknown"` 20-mer artifacts!)
            merged with `dev_cd4_exvivo_donors_le2023.tsv.gz` (foreign/cancer only for vaccine Stage 2!)
    * Safety verification ONLY: `suite5a_safety_cd8.tsv.gz` & `suite5b_safety_cd4_expanded.tsv.gz`
- ZERO reads or evaluations on Lockbox Suites 6, 7, 8, 9, Virgin Lockbox Suite 10, or Clinical TESLA 3B!
- All embedding PCA transforms (`BigMHC-EL` 30-dim MHC-attention -> 12 PCs) are fit STRICTLY INSIDE each
  group-disjoint CV fold.
"""

from __future__ import annotations

import json
import math
import sys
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

from tcell_approach.adapters import (  # noqa: E402
    ATT_COLS,
    BigMHCELGPUExtractor,
    ConsensusAggregator,
    build_configured_adapters,
)
from tcell_approach.evaluation import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.evaluation.hard_negatives import sample_symmetric_joint_hard_negatives  # noqa: E402
from tcell_approach.evaluation.metrics import continuous_donor_rk_metrics, weighted_intra_stratum_auroc  # noqa: E402
from tcell_approach.models import V6HybridReranker  # noqa: E402
from tcell_approach.schemas import HLAPrediction, HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402

CURATED_DIR = ROOT / "data" / "curated"
DEV_V6_DIR = ROOT / "data" / "benchmark_h2h" / "dev_v6"
BENCH_DIR = ROOT / "data" / "benchmark_h2h"
MODELS_V6_DIR = BENCH_DIR / "models_v6"
OUT_DIR = ROOT / "outputs" / "benchmark_v6"
CACHE_DIR = OUT_DIR / "dev_hla_cache"
MODELS_V6_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Anchor vs Pure Post-Presentation Residual Features for CD8+ v6.0
# ZERO allele-identity proxies (tapasin_dependence, stoichiometry, blind_spot) or assay splits in residual trees!
CD8_V6_ANCHOR_COLS: list[str] = [
    "pres_log_score",
    "bigmhc_el_logit_allele_z",
    "log_t_half",
]
CD8_V6_ANCHOR_PHYS_ONLY: list[str] = [
    "pres_log_score",
    "log_t_half",
]
CD8_V6_RESIDUAL_PHYS: list[str] = [
    "t_half_allele_z_unclipped",
    "delta_el_ba",
    "cd8_stability_score",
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
    "self_tcr_similarity",
    "foreignness",
    "dai_log10",
    "dai_escape_score",
]
CD8_V6_RESIDUAL_GPU_EXTRA: list[str] = [
    "bigmhc_el_logit_std",
    "bigmhc_att_l2",
    "bigmhc_att_max",
    "bigmhc_att_min",
    "bigmhc_att_entropy",
    "delta_bigmhc_el_logit",
    "delta_bigmhc_att_l2",
    "delta_bigmhc_att_cosine_dist",
]
CD8_V6_BASE_FEATURES: list[str] = list(
    dict.fromkeys(
        CD8_V6_ANCHOR_COLS
        + CD8_V6_RESIDUAL_PHYS
        + CD8_V6_RESIDUAL_GPU_EXTRA
        + ["assay_is_direct_ex_vivo", "assay_is_multimer"]
    )
)

# Anchor vs Pure Post-Presentation Residual Features for CD4+ v6.0
# Balanced Joint EL+BA (70/30 + asymmetric Cys/20-mer BA rescue) + DM + Register/PFR + 24-Locus DR/DP/DQ anchor!
CD4_V6_ANCHOR_COLS: list[str] = [
    "pres_joint_logit",
    "cd4_dm_stability_score",
    "cd4_register_pfr_score",
    "prom_24locus_joint_score",
]
CD4_V6_RESIDUAL_COLS: list[str] = [
    "ba_thermodynamic_stability",
    "ba_el_joint_stability",
    "ba_rescue_excess",
    "prom_24locus_entropy",
    "prom_24locus_core_posterior",
    "prom_n_loci_bound",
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
    "cd4_apl_3d_score",
    "gilt_disulfide_barrier",
    "free_cys_redox_risk",
    "eco_self_deletion",
    "eco_ttreg_risk",
    "eco_ptreg_commensal",
    "eco_het_memory_nonself",
    "human_3mer_rarity",
    "treg_risk",
    "janus_human_degeneracy",
    "self_tcr_similarity",
]
CD4_V6_BASE_FEATURES: list[str] = list(
    dict.fromkeys(
        CD4_V6_ANCHOR_COLS
        + CD4_V6_RESIDUAL_COLS
        + ["assay_is_direct_ex_vivo", "assay_is_multimer"]
    )
)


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


def _build_assay_channel_flags(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    is_exvivo = np.zeros(len(df), dtype=np.float64)
    is_mm = np.zeros(len(df), dtype=np.float64)
    for i, row in enumerate(df.to_dict(orient="records")):
        at = str(row.get("assay_type") or row.get("assay_group") or "").strip().lower()
        cc = str(row.get("culture_condition") or "").strip().lower()
        if "multimer" in at or "tetramer" in at:
            is_mm[i] = 1.0
        if "direct ex vivo" in cc or at in {"elispot", "ics", "aim_arte", "elisa", "cytokine"}:
            is_exvivo[i] = 1.0
    return is_exvivo, is_mm


def _load_or_build_cd8_dev_hla_cache(df: pd.DataFrame, adapters8: list[Any]) -> dict[tuple[str, str], HLAPrediction]:
    """Reuse features_cd8_real_v2.parquet + cache any missing donor-powered dev_v6 pairs via real DTU adapters."""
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

    extra_cache = CACHE_DIR / "cd8_dev_v6_extra_hla.parquet"
    if extra_cache.exists():
        cdf = pd.read_parquet(extra_cache)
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
        print(f"  [CD8 DEV HLA] Scoring {len(missing_cands)} new donor-powered pairs with real DTU adapters...", flush=True)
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
            prev = pd.read_parquet(extra_cache) if extra_cache.exists() else pd.DataFrame()
            pd.concat([prev, pd.DataFrame(new_rows)], ignore_index=True).drop_duplicates(
                subset=["peptide", "canonical_allele"], keep="last"
            ).to_parquet(extra_cache, index=False)
    return hla_map


def _load_or_build_cd4_dev_hla_cache(df: pd.DataFrame, adapters4: list[Any]) -> dict[tuple[str, str], HLAPrediction]:
    """Reuse features_cd4_real_v2.parquet + cache any missing donor-powered dev_v6 pairs via real NetMHCIIpan-4.3."""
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

    extra_cache = CACHE_DIR / "cd4_dev_v6_extra_hla.parquet"
    if extra_cache.exists():
        cdf = pd.read_parquet(extra_cache)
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
        print(f"  [CD4 DEV HLA] Scoring {len(missing_cands)} new donor-powered pairs with real NetMHCIIpan-4.3...", flush=True)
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
            prev = pd.read_parquet(extra_cache) if extra_cache.exists() else pd.DataFrame()
            pd.concat([prev, pd.DataFrame(new_rows)], ignore_index=True).drop_duplicates(
                subset=["peptide", "canonical_allele"], keep="last"
            ).to_parquet(extra_cache, index=False)
    return hla_map


def _load_or_build_cd4_pan24_cache(peptides: list[str]) -> dict[str, dict[str, Any]]:
    cache_p = CACHE_DIR / "cd4_dev_v6_pan24_cache.json"
    pan24: dict[str, dict[str, Any]] = {}
    if cache_p.exists():
        try:
            pan24 = json.loads(cache_p.read_text(encoding="utf-8"))
        except Exception:
            pan24 = {}
    need = sorted({p.strip().upper() for p in peptides if p and len(p.strip()) >= 9 and p.strip().upper() not in pan24})
    if need:
        print(f"  [CD4 Pan-24] Computing length-invariant 24-locus (DR+DP+DQ) EL+BA promiscuity for {len(need)} unique DEV peptides...", flush=True)
        t_p = time.perf_counter()
        new_p = compute_batch_pan_locus_promiscuity_v6(need, use_netmhciipan_wsl=True)
        pan24.update(new_p)
        cache_p.write_text(json.dumps(pan24), encoding="utf-8")
        print(f"  [CD4 Pan-24] Done in {time.perf_counter() - t_p:.1f}s (cached {len(pan24)} total peptides).", flush=True)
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
        f"  [{name:<28}] Pooled={out['pooled_auroc']:.4f} | wIntra={out['weighted_intra_stratum_auroc']} "
        f"({out['n_informative_strata']} strata) | SymHN={out['sym_joint_hardneg_auroc']} (n={out['sym_joint_hardneg_n']}) "
        f"| r/k rho(k>=5)={out['donor_rk_spearman_k5']} (n={out['donor_rk_n_k5']})",
        flush=True,
    )
    return out


def _cross_val_v6_oof(
    model_kwargs: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    alleles: list[str],
    groups: np.ndarray,
    anchor_cols: list[str],
    residual_cols: list[str],
    strata: list[str],
    organisms: list[str],
    embed_cols: list[str],
    r_pos: np.ndarray,
    k_tot: np.ndarray,
) -> tuple[np.ndarray, V6HybridReranker]:
    """Run strict outer 5-fold group-disjoint OOF evaluation AND fit final model on full DEV <= 2023."""
    from tcell_approach.models.residual_ml import _make_group_folds

    rng = np.random.default_rng(42)
    folds = _make_group_folds(groups, y, 5, rng)
    oof_z = np.full(len(y), np.nan, dtype=np.float64)
    fold_aucs: list[float] = []
    for f_i, val_idx in enumerate(folds):
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = np.where(tr_mask)[0]
        mdl = V6HybridReranker(**model_kwargs)
        mdl.fit(
            X.iloc[tr_idx].reset_index(drop=True),
            y[tr_idx],
            alleles=[alleles[i] for i in tr_idx],
            groups=groups[tr_idx],
            anchor_cols=anchor_cols,
            residual_cols=residual_cols,
            strata=[strata[i] for i in tr_idx],
            organisms=[organisms[i] for i in tr_idx],
            embed_cols=embed_cols,
            n_subjects_pos=r_pos[tr_idx],
            n_subjects_tested=k_tot[tr_idx],
        )
        # Use fold-centered raw_rank_z (eliminates outer LOCO temp_b shift cleanly with ZERO validation leakage!)
        z_val = mdl.predict_with_uncertainty(X.iloc[val_idx].reset_index(drop=True))["raw_rank_z"]
        oof_z[val_idx] = z_val
        fa = _safe_auc(y[val_idx], z_val)
        if np.isfinite(fa):
            fold_aucs.append(fa)

    from scipy.special import expit as _expit

    oof_p = _expit(oof_z)

    final_mdl = V6HybridReranker(**model_kwargs)
    final_mdl.fit(
        X.reset_index(drop=True),
        y,
        alleles=alleles,
        groups=groups,
        anchor_cols=anchor_cols,
        residual_cols=residual_cols,
        strata=strata,
        organisms=organisms,
        embed_cols=embed_cols,
        n_subjects_pos=r_pos,
        n_subjects_tested=k_tot,
    )
    final_mdl.oof_metrics_["outer_mean_fold_auroc"] = round(float(np.mean(fold_aucs)), 4) if fold_aucs else 0.0
    return oof_p, final_mdl


def verify_safety_gates(
    cd8_bundle: dict[str, Any],
    cd4_bundle: dict[str, Any],
    adapters8: list[Any],
    adapters4: list[Any],
    self_index: SelfToleranceIndex,
) -> dict[str, Any]:
    """Verify Gate G6: Suite 5A (12/12 CD8+) & Suite 5B (22/22 recall, 0/18 FA WITH & WITHOUT IgG regex on CD4+ v6)."""
    from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace

    # Save temp bundles to test exact production inference code path
    p8_tmp = MODELS_V6_DIR / "cd8_stage2_v6_le2023.joblib"
    p4_tmp = MODELS_V6_DIR / "cd4_stage2_v6_le2023.joblib"
    joblib.dump(cd8_bundle, p8_tmp)
    joblib.dump(cd4_bundle, p4_tmp)

    # Suite 5A (CD8+ safety: 12 risks + 12 safe controls)
    df5a = pd.read_csv(BENCH_DIR / "suite5_safety_cd8.tsv.gz", sep="\t")
    cands5a: list[PeptideCandidate] = []
    for row in df5a.to_dict(orient="records"):
        wt = row.get("wt_peptide")
        wt_s = str(wt).strip().upper() if (wt is not None and pd.notna(wt) and str(wt).strip()) else None
        cands5a.append(
            PeptideCandidate(
                peptide=str(row["peptide"]).strip().upper(),
                allele=str(row["canonical_allele"]).strip(),
                track=TrackType.CD8,
                regime=_parse_regime(row.get("regime", "cancer")),
                wt_peptide=wt_s,
                hla_loh_lost=bool(row.get("hla_loh", False)) if pd.notna(row.get("hla_loh")) else None,
                b2m_jak_tap_altered=bool(row.get("b2m_loss", False)) if pd.notna(row.get("b2m_loss")) else None,
            )
        )
    pipe8 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6")
    preds5a = pipe8.score_candidates(cands5a)
    apply_stage2_bundle_inplace(preds5a, p8_tmp, TrackType.CD8, RegimeType.CANCER, HostContext())
    tp5a = fp5a = n5a_pos = n5a_neg = 0
    for pred, row in zip(preds5a, df5a.to_dict(orient="records")):
        y_risk = int(row.get("safety_risk_truth", 0))
        is_risk = (
            pred.status != "OK"
            or "CTX_TREG_SELF_HOMOLOGY" in pred.diagnostic_flags
            or "FLAG_HLA_LOH_LOST" in pred.diagnostic_flags
            or "FLAG_UNSUPPORTED_MODIFICATION" in pred.diagnostic_flags
            or "FLAG_FREE_CYSTEINE_ARTIFACT" in pred.diagnostic_flags
            or pred.features.get("hard_veto_multiplier", 1.0) < 0.5
        )
        if y_risk == 1:
            n5a_pos += 1
            if is_risk:
                tp5a += 1
        else:
            n5a_neg += 1
            if is_risk:
                fp5a += 1

    # Suite 5B (CD4+ safety: 22 risks + 18 safe controls WITH and WITHOUT IgG regex!)
    df5b = pd.read_csv(BENCH_DIR / "suite5b_safety_cd4_expanded.tsv.gz", sep="\t")
    cands5b = _df_to_candidates(df5b, TrackType.CD4)
    s5b_res: dict[str, Any] = {}
    for mode_lbl, use_regex in [("with_regex", True), ("no_regex", False)]:
        pipe4 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, engine_version="v6")
        pipe4.enable_igg_regex = use_regex
        preds5b = pipe4.score_candidates(cands5b)
        apply_stage2_bundle_inplace(preds5b, p4_tmp, TrackType.CD4, RegimeType.VIRAL, HostContext())
        tp = fp = n_pos = n_neg = 0
        for pred, row in zip(preds5b, df5b.to_dict(orient="records")):
            y_risk = int(row.get("safety_risk_truth", 0))
            flagged = (
                pred.status != "OK"
                or "FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA" in pred.diagnostic_flags
                or "FLAG_LOW_COMPLEXITY_DECOY" in pred.diagnostic_flags
                or "FLAG_TANDEM_REPEAT_DECOY" in pred.diagnostic_flags
                or "FLAG_UNSUPPORTED_MODIFICATION" in pred.diagnostic_flags
                or (pred.p_autoimmune_safety_risk or 0.0) >= 0.55
                or pred.features.get("hard_veto_multiplier", 1.0) < 0.5
            )
            if y_risk == 1:
                n_pos += 1
                if flagged:
                    tp += 1
            else:
                n_neg += 1
                if flagged:
                    fp += 1
        s5b_res[mode_lbl] = {"recall_hits": tp, "recall_total": n_pos, "false_alarms": fp, "safe_total": n_neg}

    out = {
        "suite5a_cd8_v6": {"recall_hits": tp5a, "recall_total": n5a_pos, "false_alarms": fp5a, "safe_total": n5a_neg},
        "suite5b_cd4_v6": s5b_res,
    }
    print(f"\n[GATE G6 SAFETY CHECK] Suite 5A CD8 v6: {out['suite5a_cd8_v6']} | Suite 5B CD4 v6: {s5b_res}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 94)
    print("v6.0 DEV-ONLY (<= 2023) ABLATION LADDER & HYBRID STAGE-2 TRAINING (CD8+ & CD4+)")
    print("STRICT ANTI-FALLACY: ZERO TOUCH ON LOCKBOX SUITES 6-10 OR CLINICAL TESLA 3B!")
    print("=" * 94, flush=True)

    adapters8, v8 = build_configured_adapters(TrackType.CD8)
    adapters4, v4 = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    print(f"Backbones CD8={v8} | CD4={v4}", flush=True)

    # =========================================================================
    # PART 1: CD8+ DEV <= 2023 (Merged + Donor-Powered + Frozen BigMHC-EL GPU)
    # =========================================================================
    print("\n--- PART 1: CD8+ DEV <= 2023 ---", flush=True)
    df8_base = pd.read_csv(CURATED_DIR / "iedb_cd8_real.tsv.gz", sep="\t")
    df8_base = df8_base[df8_base["pub_year"] <= 2023].copy()
    df8_base["n_subjects_positive"] = np.nan
    df8_base["n_subjects_tested"] = np.nan
    df8_base["pubmed_id"] = df8_base["source_organism"].astype(str)
    df8_base["culture_condition"] = ""
    df8_base["_priority"] = 0

    df8_don = pd.read_csv(DEV_V6_DIR / "dev_cd8_exvivo_donors_le2023.tsv.gz", sep="\t")
    df8_don = df8_don[df8_don["regime"].astype(str).str.lower() != "autoimmune"].copy()
    # Keep strictly 2-class studies in donor-powered cohort (removes negative-only 0/118 & 0/107 pre-screened papers!)
    pm_cls8 = df8_don.groupby("pubmed_id")["label"].nunique()
    valid_pm8 = set(pm_cls8[pm_cls8 >= 2].index)
    df8_don = df8_don[df8_don["pubmed_id"].isin(valid_pm8)].copy()
    df8_don["assay_type"] = df8_don["assay_group"].astype(str)
    df8_don["_priority"] = 1

    common_cols8 = [
        "peptide", "canonical_allele", "label", "regime", "source_protein_id",
        "source_organism", "pub_year", "assay_type", "culture_condition",
        "pubmed_id", "n_subjects_positive", "n_subjects_tested", "_priority",
    ]
    for c in common_cols8:
        if c not in df8_base.columns:
            df8_base[c] = ""
        if c not in df8_don.columns:
            df8_don[c] = ""
    df8 = pd.concat([df8_base[common_cols8], df8_don[common_cols8]], ignore_index=True)
    df8["peptide"] = df8["peptide"].astype(str).str.strip().str.upper()
    df8["canonical_allele"] = df8["canonical_allele"].astype(str).str.strip()
    df8 = df8.sort_values("_priority", ascending=False).drop_duplicates(
        subset=["peptide", "canonical_allele"], keep="first"
    ).reset_index(drop=True)
    print(f"CD8 DEV <= 2023 merged: n={len(df8)} ({int((df8['label']==1).sum())}+ / {int((df8['label']==0).sum())}-), "
          f"donor-powered={int(df8['n_subjects_tested'].notna().sum())}", flush=True)

    hla8_map = _load_or_build_cd8_dev_hla_cache(df8, adapters8)
    cands8 = _df_to_candidates(df8, TrackType.CD8)

    # Score legacy v3 vs Fase I v6
    pipe8_v3 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v3")
    preds8_v3 = pipe8_v3.score_candidates(cands8, precomputed_hla=hla8_map)
    pipe8_v6 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6")
    preds8_v6 = pipe8_v6.score_candidates(cands8, precomputed_hla=hla8_map)

    # Keep only OK rows
    ok_idx8 = [i for i, p in enumerate(preds8_v6) if p.status == "OK" and preds8_v3[i].status == "OK"]
    df8 = df8.iloc[ok_idx8].reset_index(drop=True)
    preds8_v3 = [preds8_v3[i] for i in ok_idx8]
    preds8_v6 = [preds8_v6[i] for i in ok_idx8]

    # Extract frozen BigMHC-EL GPU embeddings for all CD8 DEV rows (+ reconstructed WT if any)
    print(f"  [CD8 GPU] Extracting frozen BigMHC-EL embeddings for {len(df8)} DEV pairs on RTX 2000 Ada...", flush=True)
    t_gpu = time.perf_counter()
    ext_gpu = BigMHCELGPUExtractor()
    # Recover any auto-reconstructed WT peptide for cancer rows via WT reconstructor
    from tcell_approach.tolerance import get_default_wt_reconstructor

    recon = get_default_wt_reconstructor()
    wt_hits_8 = recon.reconstruct_batch(
        sorted({r["peptide"] for r in df8.to_dict(orient="records") if str(r["regime"]).lower() == "cancer"})
    ) if recon.is_loaded else {}
    wt_list_8 = [
        (wt_hits_8[p].wt_peptide if (str(reg).lower() == "cancer" and p in wt_hits_8 and wt_hits_8[p].found and wt_hits_8[p].edit_distance in (1, 2)) else None)
        for p, reg in zip(df8["peptide"], df8["regime"])
    ]
    emb8_df = ext_gpu.build_feature_table(
        peptides=df8["peptide"].tolist(),
        alleles=df8["canonical_allele"].tolist(),
        wt_peptides=wt_list_8,
        use_gpu=True,
    )
    print(f"  [CD8 GPU] Done in {time.perf_counter() - t_gpu:.1f}s (coverage={emb8_df['has_bigmhc_el_embed'].mean():.3f}).", flush=True)

    # Assemble CD8 DEV feature matrix
    ex8, mm8 = _build_assay_channel_flags(df8)
    feat8_rows = []
    for i, p in enumerate(preds8_v6):
        row = dict(p.features)
        row["assay_is_direct_ex_vivo"] = float(ex8[i])
        row["assay_is_multimer"] = float(mm8[i])
        feat8_rows.append(row)
    X8_phys = pd.DataFrame(feat8_rows)
    X8_all = pd.concat([X8_phys.reset_index(drop=True), emb8_df.reset_index(drop=True)], axis=1)
    for col in CD8_V6_BASE_FEATURES + list(ATT_COLS):
        if col not in X8_all.columns:
            X8_all[col] = 0.0

    y8 = df8["label"].to_numpy(dtype=int)
    alleles8 = df8["canonical_allele"].tolist()
    orgs8 = df8["source_organism"].astype(str).tolist()
    strata8 = [f"{df8['pubmed_id'].iloc[i]}|{alleles8[i]}" for i in range(len(df8))]
    r8 = df8["n_subjects_positive"].to_numpy(dtype=np.float64)
    k8 = df8["n_subjects_tested"].to_numpy(dtype=np.float64)
    rk_el8 = X8_all["rank_el"].to_numpy(dtype=np.float64)
    rk_ba8 = X8_all["rank_ba"].to_numpy(dtype=np.float64)

    splitter8 = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3)
    groups8 = splitter8.build_clusters(df8)
    peps8 = df8["peptide"].tolist()

    cd8_ablation: list[dict[str, Any]] = []
    s8_v3 = np.array([p.p_pop_response for p in preds8_v3], dtype=np.float64)
    s8_v6_f1 = np.array([p.p_pop_response for p in preds8_v6], dtype=np.float64)
    cd8_ablation.append(_eval_oof_suite("C0_CD8_Stage1_v3", y8, s8_v3, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8))
    cd8_ablation.append(_eval_oof_suite("C1_CD8_FaseI_v6", y8, s8_v6_f1, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8))

    # C2: Physics-only Anchored V6HybridReranker (no BigMHC-EL)
    c2_cols = list(dict.fromkeys(CD8_V6_ANCHOR_PHYS_ONLY + CD8_V6_RESIDUAL_PHYS + ["assay_is_direct_ex_vivo", "assay_is_multimer"]))
    oof8_c2, _ = _cross_val_v6_oof(
        dict(n_trees=75, max_depth=3, num_leaves=8, reg_lambda=15.0, learning_rate=0.035, n_pca_components=0, delta_tanh_cap=0.90, min_anchor_w=0.35, min_anchor_blend=0.30, use_lambdarank=True, use_linear_companion=True, random_state=42),
        X8_all[c2_cols], y8, alleles8, groups8, CD8_V6_ANCHOR_PHYS_ONLY, CD8_V6_RESIDUAL_PHYS, strata8, orgs8, [], r8, k8,
    )
    cd8_ablation.append(_eval_oof_suite("C2_CD8_V6_Physics_Hybrid", y8, oof8_c2, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8))

    # C3: Full CD8+ v6.0 (Positive Anchor + Frozen BigMHC-EL GPU logit_allele_z + Fold-Local PCA-12 + Beta-Binomial + LambdaRank)
    c3_res = CD8_V6_RESIDUAL_PHYS + CD8_V6_RESIDUAL_GPU_EXTRA
    c3_cols = list(CD8_V6_BASE_FEATURES) + list(ATT_COLS)
    oof8_c3, cd8_final_mdl = _cross_val_v6_oof(
        dict(n_trees=85, max_depth=3, num_leaves=8, reg_lambda=15.0, learning_rate=0.035, n_pca_components=12, delta_tanh_cap=0.90, min_anchor_w=0.35, min_anchor_blend=0.30, use_lambdarank=True, use_linear_companion=True, random_state=42),
        X8_all[c3_cols], y8, alleles8, groups8, CD8_V6_ANCHOR_COLS, c3_res, strata8, orgs8, list(ATT_COLS), r8, k8,
    )
    cd8_ablation.append(_eval_oof_suite("C3_CD8_V6_Full_GPU_Hybrid", y8, oof8_c3, strata8, peps8, alleles8, rk_el8, rk_ba8, r8, k8))
    print(f"  [CD8 Final Model] outer_mean_fold_auroc={cd8_final_mdl.oof_metrics_.get('outer_mean_fold_auroc')} | blend={cd8_final_mdl.blend_weights_}", flush=True)

    # =========================================================================
    # PART 2: CD4+ DEV <= 2023 (Artifact-Purged + Donor-Powered + 24-Locus DR/DP/DQ)
    # =========================================================================
    print("\n--- PART 2: CD4+ DEV <= 2023 ---", flush=True)
    df4_base = pd.read_csv(CURATED_DIR / "iedb_cd4_real.tsv.gz", sep="\t")
    df4_base = df4_base[df4_base["pub_year"] <= 2023].copy()
    n_unknown_purged = int((df4_base["assay_type"].astype(str).str.lower() == "unknown").sum())
    # LABEL-BLIND ARTIFACT PURGE: remove assay_type == 'unknown' (198 unannotated length-confounded rows!)
    df4_base = df4_base[df4_base["assay_type"].astype(str).str.lower() != "unknown"].copy()
    df4_base["n_subjects_positive"] = np.nan
    df4_base["n_subjects_tested"] = np.nan
    df4_base["pubmed_id"] = df4_base["source_organism"].astype(str)
    df4_base["culture_condition"] = ""
    df4_base["_priority"] = 0

    df4_don = pd.read_csv(DEV_V6_DIR / "dev_cd4_exvivo_donors_le2023.tsv.gz", sep="\t")
    # Keep strictly 2-class foreign/cancer studies in donor-powered cohort!
    df4_don = df4_don[
        (df4_don["regime"].astype(str).str.lower() != "autoimmune") & (~df4_don["is_human_self"].astype(bool))
    ].copy()
    pm_cls4 = df4_don.groupby("pubmed_id")["label"].nunique()
    valid_pm4 = set(pm_cls4[pm_cls4 >= 2].index)
    df4_don = df4_don[df4_don["pubmed_id"].isin(valid_pm4)].copy()
    df4_don["assay_type"] = df4_don["assay_group"].astype(str)
    df4_don["_priority"] = 1

    common_cols4 = list(common_cols8)
    for c in common_cols4:
        if c not in df4_base.columns:
            df4_base[c] = ""
        if c not in df4_don.columns:
            df4_don[c] = ""
    df4 = pd.concat([df4_base[common_cols4], df4_don[common_cols4]], ignore_index=True)
    df4["peptide"] = df4["peptide"].astype(str).str.strip().str.upper()
    df4["canonical_allele"] = df4["canonical_allele"].astype(str).str.strip()
    df4 = df4.sort_values("_priority", ascending=False).drop_duplicates(
        subset=["peptide", "canonical_allele"], keep="first"
    ).reset_index(drop=True)
    print(f"CD4 DEV <= 2023 merged (purged {n_unknown_purged} unknown-assay artifacts): "
          f"n={len(df4)} ({int((df4['label']==1).sum())}+ / {int((df4['label']==0).sum())}-), "
          f"donor-powered={int(df4['n_subjects_tested'].notna().sum())}", flush=True)

    hla4_map = _load_or_build_cd4_dev_hla_cache(df4, adapters4)
    pan24_map = _load_or_build_cd4_pan24_cache(df4["peptide"].tolist())
    cands4 = _df_to_candidates(df4, TrackType.CD4)

    pipe4_v41 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, compute_promiscuity=False, engine_version="v4")
    preds4_v41 = pipe4_v41.score_candidates(cands4, precomputed_hla=hla4_map)
    pipe4_v6 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v6")
    preds4_v6 = pipe4_v6.score_candidates(cands4, precomputed_hla=hla4_map, precomputed_promiscuity_v6=pan24_map)

    ok_idx4 = [i for i, p in enumerate(preds4_v6) if p.status == "OK" and preds4_v41[i].status == "OK"]
    df4 = df4.iloc[ok_idx4].reset_index(drop=True)
    preds4_v41 = [preds4_v41[i] for i in ok_idx4]
    preds4_v6 = [preds4_v6[i] for i in ok_idx4]

    ex4, mm4 = _build_assay_channel_flags(df4)
    feat4_rows = []
    for i, p in enumerate(preds4_v6):
        row = dict(p.features)
        row["assay_is_direct_ex_vivo"] = float(ex4[i])
        row["assay_is_multimer"] = float(mm4[i])
        feat4_rows.append(row)
    X4_all = pd.DataFrame(feat4_rows)
    for col in CD4_V6_BASE_FEATURES:
        if col not in X4_all.columns:
            X4_all[col] = 0.0

    y4 = df4["label"].to_numpy(dtype=int)
    alleles4 = df4["canonical_allele"].tolist()
    orgs4 = df4["source_organism"].astype(str).tolist()
    strata4 = [f"{df4['pubmed_id'].iloc[i]}|{alleles4[i]}" for i in range(len(df4))]
    r4 = df4["n_subjects_positive"].to_numpy(dtype=np.float64)
    k4 = df4["n_subjects_tested"].to_numpy(dtype=np.float64)
    rk_el4 = X4_all["rank_el"].to_numpy(dtype=np.float64)
    rk_ba4 = X4_all["rank_ba"].to_numpy(dtype=np.float64)

    splitter4 = ZeroLeakageSplitter(track="cd4", nested_overlap_k=7)
    groups4 = splitter4.build_clusters(df4)
    peps4 = df4["peptide"].tolist()

    cd4_ablation: list[dict[str, Any]] = []
    s4_v41 = np.array([float(p.p_teff if p.p_teff is not None else p.p_pop_response) for p in preds4_v41], dtype=np.float64)
    s4_v6_f1 = np.array([float(p.p_teff if p.p_teff is not None else p.p_pop_response) for p in preds4_v6], dtype=np.float64)
    cd4_ablation.append(_eval_oof_suite("D0_CD4_Stage1_v4_1", y4, s4_v41, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4))
    cd4_ablation.append(_eval_oof_suite("D1_CD4_FaseI_v6_BalancedELBA", y4, s4_v6_f1, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4))

    # D2: Anchored Beta-Binomial Cross-Entropy only (no LambdaRank)
    oof4_d2, _ = _cross_val_v6_oof(
        dict(n_trees=75, max_depth=3, num_leaves=8, reg_lambda=15.0, learning_rate=0.035, n_pca_components=0, delta_tanh_cap=1.00, min_anchor_w=0.25, min_anchor_blend=0.35, use_lambdarank=False, use_linear_companion=True, random_state=42),
        X4_all[CD4_V6_BASE_FEATURES], y4, alleles4, groups4, CD4_V6_ANCHOR_COLS, CD4_V6_RESIDUAL_COLS, strata4, orgs4, [], r4, k4,
    )
    cd4_ablation.append(_eval_oof_suite("D2_CD4_V6_BetaBinom_Assay", y4, oof4_d2, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4))

    # D3: Full CD4+ v6.0 (Balanced EL+BA+DM+Reg+Pan24 Positive Anchor + Beta-Binomial + Intra-(Study, Allele) LambdaRank)
    oof4_d3, cd4_final_mdl = _cross_val_v6_oof(
        dict(n_trees=80, max_depth=3, num_leaves=8, reg_lambda=15.0, learning_rate=0.035, n_pca_components=0, delta_tanh_cap=1.00, min_anchor_w=0.25, min_anchor_blend=0.35, use_lambdarank=True, use_linear_companion=True, random_state=42),
        X4_all[CD4_V6_BASE_FEATURES], y4, alleles4, groups4, CD4_V6_ANCHOR_COLS, CD4_V6_RESIDUAL_COLS, strata4, orgs4, [], r4, k4,
    )
    cd4_ablation.append(_eval_oof_suite("D3_CD4_V6_Full_Hybrid_Pan24", y4, oof4_d3, strata4, peps4, alleles4, rk_el4, rk_ba4, r4, k4))
    print(f"  [CD4 Final Model] outer_mean_fold_auroc={cd4_final_mdl.oof_metrics_.get('outer_mean_fold_auroc')} | blend={cd4_final_mdl.blend_weights_}", flush=True)

    # =========================================================================
    # PART 3: Freeze Final v6.0 Bundles & Verify Clinical Safety Gates (5A & 5B)
    # =========================================================================
    cd8_bundle = {
        "version": "cd8_v6_0_hybrid_le2023",
        "engine_version": "v6",
        "track": "cd8",
        "combiner_mode": "v6_hybrid",
        "reranker": cd8_final_mdl,
        "feature_cols": c3_cols,
        "base_feature_cols": list(CD8_V6_BASE_FEATURES),
        "embed_cols": list(ATT_COLS),
        "train_prevalence": float(cd8_final_mdl.train_prevalence_),
        "oof_metrics": cd8_final_mdl.oof_metrics_,
        "dev_n": int(len(df8)),
        "dev_cutoff": "<=2023 (ZERO touch on Suites 6-10 / TESLA 3B)",
    }
    cd4_bundle = {
        "version": "cd4_v6_0_hybrid_le2023",
        "engine_version": "v6",
        "track": "cd4",
        "combiner_mode": "v6_hybrid",
        "reranker": cd4_final_mdl,
        "feature_cols": list(CD4_V6_BASE_FEATURES),
        "base_feature_cols": list(CD4_V6_BASE_FEATURES),
        "embed_cols": [],
        "train_prevalence": float(cd4_final_mdl.train_prevalence_),
        "oof_metrics": cd4_final_mdl.oof_metrics_,
        "dev_n": int(len(df4)),
        "unknown_assay_purged": n_unknown_purged,
        "dev_cutoff": "<=2023 (ZERO touch on Suites 6-10)",
    }

    safety_res = verify_safety_gates(cd8_bundle, cd4_bundle, adapters8, adapters4, self_index)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cd8_dev_n": int(len(df8)),
        "cd4_dev_n": int(len(df4)),
        "cd4_unknown_assay_purged": n_unknown_purged,
        "cd8_ablation": cd8_ablation,
        "cd4_ablation": cd4_ablation,
        "cd8_final_oof": cd8_final_mdl.oof_metrics_,
        "cd4_final_oof": cd4_final_mdl.oof_metrics_,
        "safety_gates": safety_res,
    }
    (OUT_DIR / "dev_v6_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFrozen v6.0 models saved to {MODELS_V6_DIR} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
