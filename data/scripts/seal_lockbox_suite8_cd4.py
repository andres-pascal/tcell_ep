"""Pre-v4.1 Phase 0 — Seal High-Power Virgin CD4+ Lockbox Suite 8 (SHA-256) BEFORE ANY CD4+ v4.1 code edits!

Strict anti-adaptive-overfitting & anti-contamination protocol:
  1. Universal 7-mer Exclusion Pool (ALL prior CD4+ sets + ENTIRE Suite 7 + TLimmuno2 IMM & BA):
       - `data/curated/iedb_cd4_real.tsv.gz`
       - `data/benchmark_h2h/suite1_cd4_prospective_2024.tsv.gz`
       - `data/benchmark_h2h/lockbox_v3/lockbox_6c_cd4_virgin.tsv.gz`
       - ALL 5 cohorts in `data/benchmark_h2h/lockbox_v4/` (Suite 7!)
       - `TLimmuno2`: `IMM_data_random2.csv`, `IEDB_MHCII_immuno.csv`, `BA_MHC_label.csv`
     ZERO shared 7-mer allowed in ANY Suite 8 cohort (verified by hard assertion).
  2. High-power independent virgin CD4+ cohorts (banning `MHC binding prediction` / `inferred by motif`):
       - `8A-Tier1-Direct`: Deep Tier 1 Gold Direct (MHC-II Tetramer/Multimer OR Single-Allele APC, both asc & desc),
         conflict-free, anti-Simpson capped.
       - `8B-Experimental-4Digit`: Broad confirmed 4-digit HLA-II functional assays (ELISPOT, ICS, ELISA,
         cytokine release, proliferation — explicitly sampling BOTH asc & desc for strong negative coverage so
         caliper-matched 8B-HardNeg has real statistical power!), 0% overlap with 8A + all prior.
       - `8C-Promiscuous-Virgin`: Virgin generic `HLA class II` PBMC assays (2024-2026 non-overlapping with 7A-Prom),
         testing Pan-DR promiscuous mode blindly.
  3. Silently snapshots the current FROZEN `CD4+ v4` model (`cd4_stage2_v4_le2023.joblib` + current v4 code)
     on all Suite 8 cohorts BEFORE any v4.1 edit (ZERO evaluation metrics computed or printed!).
"""

from __future__ import annotations
import os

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

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
LOCKBOX_V4_DIR = BENCH_DIR / "lockbox_v4"
LOCKBOX_V41_DIR = BENCH_DIR / "lockbox_v4_1"
FROZEN_V4_SNAP_DIR = REPO_ROOT / "outputs" / "benchmark_v4_1_cd4" / "lockbox_v4_1_v4_frozen"
MODELS_V4_DIR = BENCH_DIR / "models_v4"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "data" / "scripts"))

from curate_benchmark_h2h import _filter_cd4_far_band  # noqa: E402
from seal_lockbox_suite7_cd4 import (  # noqa: E402
    TL_DATA_DIR,
    _assert_zero_7mer_overlap,
    _dedup_clean_conflict_free,
    _fetch_iedb_cd4_urls,
    _sha256,
)
from tcell_approach.adapters import NetMHCIIpanAdapter, SubprocessRunner  # noqa: E402
from tcell_approach.schemas import HLAPrediction, HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline, PAUL_7_DR_ALLELES, compute_batch_pan_dr_promiscuity  # noqa: E402


def _build_universal_suite8_exclusion_pool() -> tuple[set[str], set[str]]:
    """Exclude ALL prior CD4+ peptides: DEV, Suite 1, Lockbox 6C, ENTIRE Lockbox Suite 7, and TLimmuno2 IMM+BA."""
    peps: set[str] = set()
    sources = [
        (CURATED_DIR / "iedb_cd4_real.tsv.gz", "peptide"),
        (BENCH_DIR / "suite1_cd4_prospective_2024.tsv.gz", "peptide"),
        (BENCH_DIR / "lockbox_v3" / "lockbox_6c_cd4_virgin.tsv.gz", "peptide"),
        (LOCKBOX_V4_DIR / "lockbox_7a_cd4_prospective_2025_allele.tsv.gz", "peptide"),
        (LOCKBOX_V4_DIR / "lockbox_7a_cd4_prospective_2025_promiscuous.tsv.gz", "peptide"),
        (LOCKBOX_V4_DIR / "lockbox_7b_cd4_gold_direct.tsv.gz", "peptide"),
        (LOCKBOX_V4_DIR / "lockbox_7c_cd4_clinical_patients.tsv.gz", "peptide"),
        (LOCKBOX_V4_DIR / "lockbox_7c_cd4_clinical_mt_wt.tsv.gz", "peptide"),
    ]
    for fp, col in sources:
        if fp.exists():
            peps |= set(pd.read_csv(fp, sep="\t")[col].astype(str).str.strip().str.upper())

    for fn, col in [
        ("IMM_data_random2.csv", "Description"),
        ("IEDB_MHCII_immuno.csv", "Description"),
        ("BA_MHC_label.csv", "peptide"),
    ]:
        p = TL_DATA_DIR / fn
        if p.exists():
            peps |= set(pd.read_csv(p, usecols=[col])[col].astype(str).str.strip().str.upper())

    k7 = {p[i : i + 7] for p in peps if len(p) >= 7 for i in range(len(p) - 6)}
    return peps, k7


def _df_to_candidates(df: pd.DataFrame) -> list[PeptideCandidate]:
    valid_reg = {r.value for r in RegimeType}
    cands = []
    for _, r in df.iterrows():
        reg_s = str(r.get("regime", "viral")).lower()
        reg = RegimeType(reg_s) if reg_s in valid_reg else RegimeType.VIRAL
        src = str(r.get("source_organism", r.get("source_protein_id", "unknown")))
        cands.append(
            PeptideCandidate(
                peptide=str(r["peptide"]).strip().upper(),
                allele=str(r["canonical_allele"]).strip(),
                track=TrackType.CD4,
                regime=reg,
                source_protein_id=src,
            )
        )
    return cands


def _snapshot_v4_frozen_blind(
    name: str,
    df: pd.DataFrame,
    v4_bundle: dict[str, Any],
    self_index: SelfToleranceIndex,
    is_promiscuous: bool = False,
) -> None:
    """Silently archive current FROZEN CD4+ v4 predictions AND raw NetMHCIIpan-4.3k HLA predictions (ZERO metrics!)."""
    if df.empty:
        return
    t0 = time.perf_counter()

    uniq_peps = sorted(df["peptide"].astype(str).str.strip().str.upper().unique().tolist())
    prom_map = compute_batch_pan_dr_promiscuity(uniq_peps, use_mixmhc2pred_wsl=True)
    (FROZEN_V4_SNAP_DIR / f"{name}_prom_cache.json").write_text(json.dumps(prom_map), encoding="utf-8")

    eval_df = df.copy()
    if is_promiscuous:
        best_als = []
        for pep_u in eval_df["peptide"].astype(str).str.strip().str.upper():
            pe = prom_map.get(pep_u)
            if pe and pe.get("ranks_7al"):
                best_als.append(PAUL_7_DR_ALLELES[int(np.argmin(pe["ranks_7al"]))])
            else:
                best_als.append(PAUL_7_DR_ALLELES[0])
        eval_df["canonical_allele"] = best_als

    cands = _df_to_candidates(eval_df)
    runner = SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04", nice_level=10, max_workers=4)
    net2 = NetMHCIIpanAdapter(
        binary_path=os.environ.get("NETMHCIIPAN_BIN", "$HOME/tcell_tools/dtu/netMHCIIpan-4.3/netMHCIIpan"),
        version="4.3k",
        runner=runner,
    )
    hla_preds = net2.predict(cands, score_competing_registers=True) if net2.is_available() else []
    hla_map: dict[tuple[str, str], HLAPrediction] = {}
    hla_cache_rows = []
    for hp in hla_preds:
        if hp.status == "OK":
            hla_map[(hp.peptide, hp.canonical_allele)] = hp
            hla_map[(hp.peptide, hp.raw_allele)] = hp
            hla_cache_rows.append(
                {
                    "peptide": hp.peptide,
                    "canonical_allele": hp.canonical_allele,
                    "rank_el": hp.rank_el,
                    "rank_ba": hp.rank_ba,
                    "score_el": hp.score_el,
                    "score_ba": hp.score_ba,
                    "ic50_nm": hp.ic50_nm,
                    "binding_core_9mer": hp.binding_core_9mer or hp.peptide[:9],
                    "core_start_idx": hp.core_start_idx,
                    "core_rel": hp.core_rel,
                    "orientation": hp.orientation,
                    "pfr_n": hp.pfr_n,
                    "pfr_c": hp.pfr_c,
                    "distance_to_train": hp.distance_to_train,
                    "competing_cores_json": json.dumps([cc.model_dump() for cc in hp.competing_cores]),
                }
            )
    pd.DataFrame(hla_cache_rows).to_parquet(FROZEN_V4_SNAP_DIR / f"{name}_net2_hla_cache.parquet", index=False)

    surv_w = v4_bundle["surviving_stage1_weights"]
    pipe_ar = CD4TrackPipeline(
        self_index=self_index,
        host_context=HostContext(cd4_mode="promiscuous_panel" if is_promiscuous else "allele_restricted"),
        compute_promiscuity=True,
        use_mixmhc2pred_for_promiscuity=False,
        ablation_weights=surv_w,
    )
    preds_ar = pipe_ar.score_candidates(cands, precomputed_hla=hla_map, precomputed_promiscuity=prom_map)

    feat_cols = list(v4_bundle["feature_cols"])
    v4_model = v4_bundle["model"]
    eta_gain = float(v4_bundle["eta_gain"])
    platt_a = float(v4_bundle["platt_a"])
    platt_b = float(v4_bundle["platt_b"])

    s1 = np.full(len(df), np.nan, dtype=float)
    s2 = np.full(len(df), np.nan, dtype=float)
    s2_prom = np.full(len(df), np.nan, dtype=float)
    eta2 = np.full(len(df), np.nan, dtype=float)
    p_pres = np.full(len(df), np.nan, dtype=float)
    prom7 = np.full(len(df), np.nan, dtype=float)
    hv = np.ones(len(df), dtype=float)
    ok_idx = []
    X_rows = []
    eta1_list = []
    for i, pa in enumerate(preds_ar):
        if pa.status != "OK":
            continue
        ok_idx.append(i)
        s1[i] = float(pa.p_teff if pa.p_teff is not None else pa.p_pop_response)
        p_pres[i] = float(pa.p_presentation)
        prom7[i] = float(pa.features.get("prom_7allele_score", np.nan))
        hv[i] = float(pa.features.get("hard_veto_multiplier", 1.0))
        eta1_list.append(float(pa.features.get("eta_post_mechanistic", 0.0)))
        X_rows.append({c: float(pa.features.get(c, 0.0)) for c in feat_cols})
    if ok_idx:
        idx_arr = np.array(ok_idx, dtype=int)
        ml_out = v4_model.predict_with_uncertainty(
            pd.DataFrame(X_rows), np.array(eta1_list, dtype=float), fixed_log_offset=np.zeros(len(ok_idx), dtype=float)
        )
        e2 = ml_out["eta_post_stage2"]
        eta2[idx_arr] = e2
        p_g_ar = np.clip(p_pres[idx_arr], 0.0005, 0.9995)
        raw_ar = np.log(np.clip(p_g_ar * expit(eta_gain * e2), 1e-6, 1.0 - 1e-6))
        s2[idx_arr] = expit(platt_a * raw_ar + platt_b) * hv[idx_arr]
        p_g_pr = np.clip(prom7[idx_arr], 0.0005, 0.9995) if is_promiscuous else np.clip(0.45 * p_g_ar + 0.55 * prom7[idx_arr], 0.0005, 0.9995)
        raw_pr = np.log(np.clip(p_g_pr * expit(eta_gain * e2), 1e-6, 1.0 - 1e-6))
        s2_prom[idx_arr] = expit(platt_a * raw_pr + platt_b) * hv[idx_arr]

    snap = pd.DataFrame(
        {
            "v4_p_presentation": p_pres,
            "v4_stage1": s1,
            "v4_stage2": s2,
            "v4_promiscuous": s2_prom,
            "v4_eta_post2": eta2,
            "v4_hard_veto": hv,
        }
    )
    out_p = FROZEN_V4_SNAP_DIR / f"{name}_v4_frozen.parquet"
    snap.to_parquet(out_p, index=False)
    print(
        f"  [Blind CD4+ v4 snapshot -> {out_p.name} ({len(ok_idx)}/{len(df)} scored in {time.perf_counter()-t0:.1f}s; ZERO metrics computed)]",
        flush=True,
    )


def main() -> None:
    LOCKBOX_V41_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_V4_SNAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PRE-v4.1 PHASE 0: Sealing High-Power Virgin CD4+ Lockbox Suite 8 (SHA-256) ===", flush=True)
    excl_peps, excl_k7 = _build_universal_suite8_exclusion_pool()
    print(f"  Universal Suite 8 exclusion pool: {len(excl_peps):,} unique peptides ({len(excl_k7):,} 7-mers)", flush=True)

    select_cols = (
        "linear_sequence,mhc_restriction,mhc_allele_evidence,qualitative_measure,assay_names,"
        "parent_source_antigen_name,parent_source_antigen_iri,source_organism_name,"
        "curated_source_antigen,disease_names,reference_dates,pubmed_id"
    )

    # --- 8A: Deep Tier 1 Gold Direct (Tetramers/Multimers + Single-Allele APC from BOTH asc & desc ends!) ---
    print("  Fetching Lockbox 8A-Tier1-Direct (Tier 1 tetramer/multimer + single-allele APC, asc + deep desc)...", flush=True)
    urls_8a: list[str] = []
    for filt, order_s, offs in [
        ("assay_names=ilike.*tetramer*", "tcell_id.desc", [0, 500, 1000, 1500]),
        ("assay_names=ilike.*multimer*", "tcell_id.asc", [0, 500, 1000, 1500, 2000, 3000]),
        ("assay_names=ilike.*multimer*", "tcell_id.desc", [3500, 4500, 5500, 7000]),
        ("mhc_allele_evidence=ilike.*Single*", "tcell_id.asc", [0, 500, 1000, 2000, 3000]),
        ("mhc_allele_evidence=ilike.*Single*", "tcell_id.desc", [3500, 4500, 6000, 8000]),
    ]:
        for qm in ("like.Positive*", "eq.Negative"):
            for off in offs:
                urls_8a.append(
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=like.*%3A*"
                    f"&{filt}&qualitative_measure={qm}&select={select_cols}"
                    f"&order={order_s}&limit=500&offset={off}"
                )
    raw_8a = _fetch_iedb_cd4_urls(urls_8a, require_4digit=True, min_year=1990)
    if not raw_8a.empty:
        raw_8a = raw_8a[raw_8a["restriction_tier"] == "tier1_gold_direct"].copy()
    df_8a = _dedup_clean_conflict_free(raw_8a, "LB8A_T1", max_neg_per_pmid=45, max_neg_per_org=60, max_pos_per_pmid=55, max_pos_per_org=70, seed=81)
    if not df_8a.empty:
        df_8a = _filter_cd4_far_band(df_8a, excl_peps)
        _assert_zero_7mer_overlap(df_8a, excl_k7, "8A-Tier1-Direct")
    print(
        f"  Lockbox 8A-Tier1-Direct: n={len(df_8a)} (pos={int((df_8a['label']==1).sum()) if len(df_8a) else 0}, "
        f"neg={int((df_8a['label']==0).sum()) if len(df_8a) else 0}, alleles={df_8a['canonical_allele'].nunique() if len(df_8a) else 0})",
        flush=True,
    )

    used_peps = excl_peps | (set(df_8a["peptide"]) if len(df_8a) else set())
    used_k7 = excl_k7 | {p[i : i + 7] for p in (df_8a["peptide"] if len(df_8a) else []) if len(p) >= 7 for i in range(len(p) - 6)}

    # --- 8B: Broad Confirmed 4-Digit Functional CD4+ (strong negative & positive balance across assays/years!) ---
    print("  Fetching Lockbox 8B-Experimental-4Digit (confirmed 4-digit functional assays, NO binding prediction)...", flush=True)
    urls_8b: list[str] = []
    for order_s, pos_offs, neg_offs in [
        ("tcell_id.desc", [0, 500, 1500, 3000, 5000, 8000, 12000], [0, 500, 1000, 1500, 2000, 3000, 4500, 6000, 8000, 10000, 12000]),
        ("tcell_id.asc", [0, 1000, 2500, 5000, 8000], [0, 500, 1000, 1500, 2000, 3000, 4500, 6000, 8000]),
    ]:
        for qm, offs in [("like.Positive*", pos_offs), ("eq.Negative", neg_offs)]:
            for off in offs:
                urls_8b.append(
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=like.*%3A*"
                    f"&qualitative_measure={qm}&select={select_cols}"
                    f"&order={order_s}&limit=500&offset={off}"
                )
    raw_8b = _fetch_iedb_cd4_urls(urls_8b, require_4digit=True, min_year=1990)
    if not raw_8b.empty:
        raw_8b = raw_8b[raw_8b["restriction_tier"] != "tier3_predicted_restriction"].copy()
    df_8b = _dedup_clean_conflict_free(raw_8b, "LB8B_FN", max_neg_per_pmid=45, max_neg_per_org=60, max_pos_per_pmid=55, max_pos_per_org=70, seed=82)
    if not df_8b.empty:
        df_8b = _filter_cd4_far_band(df_8b, used_peps)
        _assert_zero_7mer_overlap(df_8b, used_k7, "8B-Experimental-4Digit")
    print(
        f"  Lockbox 8B-Experimental-4Digit: n={len(df_8b)} (pos={int((df_8b['label']==1).sum()) if len(df_8b) else 0}, "
        f"neg={int((df_8b['label']==0).sum()) if len(df_8b) else 0}, alleles={df_8b['canonical_allele'].nunique() if len(df_8b) else 0})",
        flush=True,
    )

    used_peps |= (set(df_8b["peptide"]) if len(df_8b) else set())
    used_k7 |= {p[i : i + 7] for p in (df_8b["peptide"] if len(df_8b) else []) if len(p) >= 7 for i in range(len(p) - 6)}

    # --- 8C: Virgin Generic HLA Class II PBMC (2024 + deep 2025-2026 non-overlapping with 7A-Promiscuous!) ---
    print("  Fetching Lockbox 8C-Promiscuous-Virgin (2024-2026 generic HLA class II PBMC, 0% overlap with 7A)...", flush=True)
    urls_8c: list[str] = []
    for yr_filter, offs in [
        ("reference_dates=ov.%7B2024%7D", [0, 500, 1000, 1500, 2000]),
        ("reference_dates=ov.%7B2025,2026%7D", [3000, 3500, 4000, 4500]),
    ]:
        for qm in ("like.Positive*", "eq.Negative"):
            for off in offs:
                urls_8c.append(
                    f"https://query-api.iedb.org/tcell_search?"
                    f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                    f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=eq.HLA%20class%20II"
                    f"&{yr_filter}&qualitative_measure={qm}&select={select_cols}"
                    f"&order=tcell_id.desc&limit=500&offset={off}"
                )
    raw_8c = _fetch_iedb_cd4_urls(urls_8c, require_4digit=False, min_year=2024)
    df_8c = _dedup_clean_conflict_free(raw_8c, "LB8C_PBMC", max_neg_per_pmid=45, max_neg_per_org=55, max_pos_per_pmid=45, max_pos_per_org=55, seed=83)
    if not df_8c.empty:
        df_8c = _filter_cd4_far_band(df_8c, used_peps)
        _assert_zero_7mer_overlap(df_8c, used_k7, "8C-Promiscuous-Virgin")
    print(
        f"  Lockbox 8C-Promiscuous-Virgin: n={len(df_8c)} (pos={int((df_8c['label']==1).sum()) if len(df_8c) else 0}, "
        f"neg={int((df_8c['label']==0).sum()) if len(df_8c) else 0})",
        flush=True,
    )

    # Save sealed Suite 8 TSVs + SHA-256 manifest
    manifest: dict[str, Any] = {
        "lockbox_version": "3.0-cd4-v4.1-sealed-pre-code",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Sealed BEFORE any CD4+ v4.1 code edits; symmetric 0% 7-mer overlap with ALL prior CD4+ sets "
            "(DEV <=2023, Suite 1 2024, Lockbox 6C, ENTIRE Lockbox Suite 7, AND TLimmuno2 IMM+BA); "
            "evaluated ONCE blind after CD4+ v4.1 freeze."
        ),
        "universal_exclusion_peptides": len(excl_peps),
        "universal_exclusion_7mers": len(excl_k7),
        "cohorts": {},
    }
    cohorts = [
        ("lockbox_8a_cd4_tier1_direct", df_8a, False),
        ("lockbox_8b_cd4_experimental_4digit", df_8b, False),
        ("lockbox_8c_cd4_promiscuous_virgin", df_8c, True),
    ]
    for name, cdf, _ in cohorts:
        p = LOCKBOX_V41_DIR / f"{name}.tsv.gz"
        cdf.to_csv(p, sep="\t", index=False, compression="gzip")
        n_intra = 0
        if len(cdf):
            for _, g in cdf.groupby("canonical_allele"):
                if int((g["label"] == 1).sum()) >= 5 and int((g["label"] == 0).sum()) >= 5:
                    n_intra += 1
        manifest["cohorts"][name] = {
            "file": p.name,
            "sha256": _sha256(p),
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()) if len(cdf) else 0,
            "n_neg": int((cdf["label"] == 0).sum()) if len(cdf) else 0,
            "n_alleles": int(cdf["canonical_allele"].nunique()) if len(cdf) else 0,
            "n_alleles_intra_ge5": int(n_intra),
            "n_neg_clusters": int(cdf[cdf["label"] == 0]["cluster_id"].nunique()) if (len(cdf) and (cdf["label"] == 0).any()) else 0,
            "min_pub_year": int(cdf["pub_year"].min()) if len(cdf) else None,
            "max_pub_year": int(cdf["pub_year"].max()) if len(cdf) else None,
        }

    # Silently snapshot current FROZEN CD4+ v4 on Suite 8 (ZERO metrics printed or computed!)
    print("\n=== Silently Archiving Frozen CD4+ v4 Blind Baseline on Suite 8 ===", flush=True)
    v4_bundle = joblib.load(MODELS_V4_DIR / "cd4_stage2_v4_le2023.joblib")
    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome(None))
    for name, cdf, is_prom in cohorts:
        if len(cdf) >= 10:
            _snapshot_v4_frozen_blind(name, cdf, v4_bundle, self_index, is_promiscuous=is_prom)

    mpath = LOCKBOX_V41_DIR / "lockbox_v4_1_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== SEALED LOCKBOX SUITE 8 MANIFEST -> {mpath} ===", flush=True)


if __name__ == "__main__":
    main()
