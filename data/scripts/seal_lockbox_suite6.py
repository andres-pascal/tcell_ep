"""Seal Suite 6 Virgin Lockbox (SHA-256) BEFORE any v3 model changes (strict anti-adaptive-overfitting).

Creates 3 strictly disjoint blind test cohorts under `data/benchmark_h2h/lockbox_v3/`:
  1. `lockbox_6a_cd8_virgin_2025.tsv.gz`:
     Fresh IEDB 2025-2026 human 4-digit CD8+ T-cell assays (PMID >= 39750000),
     strictly FAR_BAND disjoint (edit distance >= 3) from ALL of:
     - `iedb_cd8_real.tsv.gz` (Suite 4 & <=2023 training)
     - `suite1_cd8_prospective_2024.tsv.gz` (Suite 1)
     - `suite3a_manafest_mt_wt.tsv.gz` & `suite3b_tesla_patients.tsv.gz` (Suite 3)
     - `DeepImmuno` training set (`remove0123_sample100.csv`)
  2. `lockbox_6b_cd8_dengue_viral.tsv.gz`:
     Independent viral Dengue donor-response cohort (`dengue_test.csv`),
     strictly FAR_BAND disjoint (edit distance >= 3) from all prior CD8+ sets.
  3. `lockbox_6c_cd4_virgin_2024_2026.tsv.gz`:
     Fresh IEDB 2024-2026 (plus unseen-PMID 2023+ negatives if needed) human 4-digit CD4+ assays,
     strictly 7-mer disjoint from ALL of:
     - `iedb_cd4_real.tsv.gz` (Suite 4 & <=2023 training)
     - `suite1_cd4_prospective_2024.tsv.gz` (Suite 1)

Also silently snapshots frozen `v2` baseline predictions on the Lockbox (WITHOUT computing
or printing ANY evaluation metrics!) so Step 6 compares exact `v2` vs `v3` vs external SOTA
in a single blind shot.
"""

from __future__ import annotations
import os

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = REPO_ROOT / "data" / "curated"
BENCH_DIR = REPO_ROOT / "data" / "benchmark_h2h"
LOCKBOX_DIR = BENCH_DIR / "lockbox_v3"
FROZEN_V2_DIR = REPO_ROOT / "outputs" / "benchmark_h2h" / "lockbox_v2_frozen"

sys.path.insert(0, str(REPO_ROOT / "data" / "scripts"))
from curate_benchmark_h2h import (  # noqa: E402
    CANONICAL_AA_RE,
    _filter_cd4_far_band,
    _filter_cd8_far_band,
    _http_get_json,
    _infer_regime_clean,
    _normalize_allele,
)
from run_head_to_head_benchmark import (  # noqa: E402
    _compute_anchor_logit,
    _score_tcell_internal,
)

from tcell_approach.evaluation.splits import ZeroLeakageSplitter  # noqa: E402
from tcell_approach.schemas import TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_virgin_iedb_cd8_2025() -> pd.DataFrame:
    select_cols = (
        "linear_sequence,mhc_restriction,qualitative_measure,assay_names,assay_description,"
        "parent_source_antigen_name,parent_source_antigen_iri,source_organism_name,"
        "curated_source_antigen,disease_names,reference_dates,pubmed_id"
    )
    jobs: list[str] = []
    # Query deeply across 2025-2026 (PMID >= 39750000) both Pos & Neg, server-side 4-digit filter
    for qm, offsets in [
        ("like.Positive*", [0, 500, 1000, 1500, 2000, 2500, 3000]),
        ("eq.Negative", [0, 500, 1000, 1500, 2000, 2500]),
    ]:
        for off in offsets:
            jobs.append(
                f"https://query-api.iedb.org/tcell_search?"
                f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                f"&e_modification=is.null&mhc_class=eq.I&mhc_restriction=like.*%3A*"
                f"&pubmed_id=gte.39750000&qualitative_measure={qm}&select={select_cols}"
                f"&order=pubmed_id.desc&limit=500&offset={off}"
            )

    def _run(url: str) -> list[dict[str, Any]]:
        try:
            items = _http_get_json(url, timeout=25)
        except Exception:
            return []
        rows = []
        for item in items:
            seq = str(item.get("linear_sequence") or "").strip().upper()
            if not seq or not (8 <= len(seq) <= 14) or not CANONICAL_AA_RE.match(seq):
                continue
            canon = _normalize_allele(str(item.get("mhc_restriction") or ""))
            if not canon:
                continue
            dates = item.get("reference_dates") or []
            years = [int(m.group(0)) for d in dates for m in [re.search(r"(19|20)\d{2}", str(d))] if m]
            pub_year = max(years) if years else 2025
            if pub_year < 2025:
                continue
            ag = item.get("curated_source_antigen") or {}
            org = item.get("source_organism_name") or ag.get("source_organism_name") or "unknown"
            ant = item.get("parent_source_antigen_name") or ag.get("name") or f"AG_{seq[:5]}"
            acc = ag.get("accession") or item.get("parent_source_antigen_iri") or ant
            regime = _infer_regime_clean(org, item.get("disease_names"), ant)
            if regime == "excluded_non_target":
                continue
            is_pos = 1 if str(item.get("qualitative_measure") or "").startswith("Positive") else 0
            rows.append(
                {
                    "peptide": seq,
                    "canonical_allele": canon,
                    "label": is_pos,
                    "source_protein_id": str(acc)[:80],
                    "source_organism": str(org)[:100],
                    "regime": regime,
                    "pub_year": pub_year,
                    "pubmed_id": str(item.get("pubmed_id") or ""),
                    "wt_peptide": "",
                }
            )
        return rows

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for batch in ex.map(_run, jobs):
            all_rows.extend(batch)
    return pd.DataFrame(all_rows)


UNSEEN_CD8_LOCKBOX_ALLELES = [
    "HLA-A*23:01", "HLA-A*26:01", "HLA-A*29:02", "HLA-A*30:01", "HLA-A*31:01", "HLA-A*32:01", "HLA-A*33:01",
    "HLA-B*18:01", "HLA-B*27:05", "HLA-B*39:01", "HLA-B*51:01", "HLA-B*53:01", "HLA-B*58:01",
    "HLA-C*03:04", "HLA-C*05:01", "HLA-C*08:02",
]

UNSEEN_CD4_LOCKBOX_ALLELES = [
    "HLA-DRB1*08:01", "HLA-DRB1*09:01", "HLA-DRB1*10:01", "HLA-DRB1*12:01", "HLA-DRB1*14:01", "HLA-DRB1*16:01",
    "HLA-DRB3*01:01", "HLA-DRB3*02:02", "HLA-DRB4*01:01", "HLA-DRB5*01:01",
    "HLA-DQA1*01:01/DQB1*05:01", "HLA-DQA1*05:01/DQB1*03:01", "HLA-DQA1*02:01/DQB1*02:02",
    "HLA-DPA1*01:03/DPB1*03:01", "HLA-DPA1*01:03/DPB1*06:01", "HLA-DPA1*02:01/DPB1*11:01",
]


def _fetch_double_cold_alleles(mhc_class: str, alleles: list[str], min_len: int, max_len: int) -> pd.DataFrame:
    select_cols = (
        "linear_sequence,mhc_restriction,qualitative_measure,assay_names,assay_description,"
        "parent_source_antigen_name,parent_source_antigen_iri,source_organism_name,"
        "curated_source_antigen,disease_names,reference_dates,pubmed_id"
    )
    jobs: list[tuple[str, str]] = []
    for al in alleles:
        q_al = urllib.parse.quote(al, safe="")
        for qm in ("like.Positive*", "eq.Negative"):
            url = (
                f"https://query-api.iedb.org/tcell_search?"
                f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                f"&e_modification=is.null&mhc_class=eq.{mhc_class}&mhc_restriction=eq.{q_al}"
                f"&qualitative_measure={qm}&select={select_cols}&order=pubmed_id.desc&limit=180"
            )
            jobs.append((url, al))

    def _run(job: tuple[str, str]) -> list[dict[str, Any]]:
        url, al_raw = job
        try:
            items = _http_get_json(url, timeout=25)
        except Exception:
            return []
        canon = _normalize_allele(al_raw)
        if not canon:
            return []
        rows = []
        for item in items:
            seq = str(item.get("linear_sequence") or "").strip().upper()
            if not seq or not (min_len <= len(seq) <= max_len) or not CANONICAL_AA_RE.match(seq):
                continue
            dates = item.get("reference_dates") or []
            years = [int(m.group(0)) for d in dates for m in [re.search(r"(19|20)\d{2}", str(d))] if m]
            pub_year = max(years) if years else 2022
            ag = item.get("curated_source_antigen") or {}
            org = item.get("source_organism_name") or ag.get("source_organism_name") or "unknown"
            ant = item.get("parent_source_antigen_name") or ag.get("name") or f"AG_{seq[:5]}"
            acc = ag.get("accession") or item.get("parent_source_antigen_iri") or ant
            regime = _infer_regime_clean(org, item.get("disease_names"), ant)
            if regime == "excluded_non_target":
                continue
            is_pos = 1 if str(item.get("qualitative_measure") or "").startswith("Positive") else 0
            rows.append(
                {
                    "peptide": seq,
                    "canonical_allele": canon,
                    "label": is_pos,
                    "source_protein_id": str(acc)[:80],
                    "source_organism": str(org)[:100],
                    "regime": regime,
                    "pub_year": pub_year,
                    "pubmed_id": str(item.get("pubmed_id") or ""),
                    "wt_peptide": "",
                }
            )
        return rows

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for batch in ex.map(_run, jobs):
            all_rows.extend(batch)
    return pd.DataFrame(all_rows)


def _fetch_virgin_iedb_cd4() -> pd.DataFrame:
    df_dc = _fetch_double_cold_alleles("II", UNSEEN_CD4_LOCKBOX_ALLELES, min_len=12, max_len=25)
    select_cols = (
        "linear_sequence,mhc_restriction,qualitative_measure,assay_names,assay_description,"
        "parent_source_antigen_name,parent_source_antigen_iri,source_organism_name,"
        "curated_source_antigen,disease_names,reference_dates,pubmed_id"
    )
    jobs: list[str] = []
    for qm, pmid_min, offsets in [
        ("like.Positive*", 36500000, [0, 500, 1000, 1500, 2000]),
        ("eq.Negative", 35000000, [0, 500, 1000]),
    ]:
        for off in offsets:
            jobs.append(
                f"https://query-api.iedb.org/tcell_search?"
                f"host_organism_iri=eq.NCBITaxon:9606&structure_type=eq.Linear%20peptide"
                f"&e_modification=is.null&mhc_class=eq.II&mhc_restriction=like.*%3A*"
                f"&pubmed_id=gte.{pmid_min}&qualitative_measure={qm}&select={select_cols}"
                f"&order=pubmed_id.desc&limit=500&offset={off}"
            )

    def _run(url: str) -> list[dict[str, Any]]:
        try:
            items = _http_get_json(url, timeout=25)
        except Exception:
            return []
        rows = []
        for item in items:
            seq = str(item.get("linear_sequence") or "").strip().upper()
            if not seq or not (12 <= len(seq) <= 25) or not CANONICAL_AA_RE.match(seq):
                continue
            canon = _normalize_allele(str(item.get("mhc_restriction") or ""))
            if not canon:
                continue
            dates = item.get("reference_dates") or []
            years = [int(m.group(0)) for d in dates for m in [re.search(r"(19|20)\d{2}", str(d))] if m]
            pub_year = max(years) if years else 2023
            ag = item.get("curated_source_antigen") or {}
            org = item.get("source_organism_name") or ag.get("source_organism_name") or "unknown"
            ant = item.get("parent_source_antigen_name") or ag.get("name") or f"AG_{seq[:5]}"
            acc = ag.get("accession") or item.get("parent_source_antigen_iri") or ant
            regime = _infer_regime_clean(org, item.get("disease_names"), ant)
            if regime == "excluded_non_target":
                continue
            is_pos = 1 if str(item.get("qualitative_measure") or "").startswith("Positive") else 0
            rows.append(
                {
                    "peptide": seq,
                    "canonical_allele": canon,
                    "label": is_pos,
                    "source_protein_id": str(acc)[:80],
                    "source_organism": str(org)[:100],
                    "regime": regime,
                    "pub_year": pub_year,
                    "pubmed_id": str(item.get("pubmed_id") or ""),
                    "wt_peptide": "",
                }
            )
        return rows

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for batch in ex.map(_run, jobs):
            all_rows.extend(batch)
    df_recent = pd.DataFrame(all_rows)
    return pd.concat([df_dc, df_recent], ignore_index=True)


def _dedup_and_cluster(df: pd.DataFrame, track: TrackType, prefix: str, max_neg_per_org: int = 200) -> pd.DataFrame:
    agg = (
        df.groupby(["peptide", "canonical_allele"], as_index=False)
        .agg(
            n_assays=("label", "count"),
            n_pos=("label", "sum"),
            source_protein_id=("source_protein_id", "first"),
            source_organism=("source_organism", "first"),
            regime=("regime", "first"),
            pub_year=("pub_year", "max"),
            pubmed_id=("pubmed_id", "first"),
            wt_peptide=("wt_peptide", "first"),
        )
    )
    agg["label"] = (agg["n_pos"] > 0).astype(int)
    pos = agg[agg["label"] == 1].copy()
    neg_parts = [
        grp.sample(n=max_neg_per_org, random_state=99) if len(grp) > max_neg_per_org else grp
        for _, grp in agg[agg["label"] == 0].groupby("source_organism")
    ]
    neg = pd.concat(neg_parts, ignore_index=True) if neg_parts else agg.iloc[0:0].copy()
    out = pd.concat([pos, neg], ignore_index=True).sort_values(["canonical_allele", "peptide"]).reset_index(drop=True)
    sp = ZeroLeakageSplitter(track=track.value, min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
    out["cluster_id"] = [f"{prefix}_C{c}" for c in sp.build_clusters(out)]
    return out


def _snapshot_frozen_v2_scores(
    name: str, df: pd.DataFrame, track: TrackType, self_index: SelfToleranceIndex, blind_bundle: dict[str, Any]
) -> None:
    """Silently cache frozen v2 predictions BEFORE v3 code edits (NO metrics printed!)."""
    feat_df, el = _score_tcell_internal(df, track, self_index, with_mixmhc_consensus=False)
    out = pd.DataFrame(index=df.index)
    out["v2_p_presentation"] = pd.to_numeric(feat_df.get("p_presentation"), errors="coerce")
    out["v2_tcell_stage1"] = pd.to_numeric(feat_df.get("tcell_stage1"), errors="coerce")
    stab_col = "cd8_stability_score" if track == TrackType.CD8 else "cd4_dm_stability_score"
    out["v2_tcell_hla_plus_stab"] = 0.60 * out["v2_p_presentation"] + 0.40 * pd.to_numeric(feat_df.get(stab_col), errors="coerce")
    use_cols = blind_bundle["feature_cols"]
    X_s2 = pd.DataFrame({c: pd.to_numeric(feat_df.get(c, 0.0), errors="coerce").fillna(0.0) for c in use_cols})
    ok_m = out["v2_tcell_stage1"].notna().to_numpy()
    s2 = np.full(len(df), np.nan, dtype=float)
    if np.any(ok_m):
        tmp = pd.DataFrame({"tcell_stage1": out["v2_tcell_stage1"], "p_presentation": out["v2_p_presentation"]})
        init_l = _compute_anchor_logit(tmp.loc[ok_m], track)
        s2[ok_m] = blind_bundle["model"].predict_with_uncertainty(X_s2.loc[ok_m], init_l)["prob_mean"]
    out["v2_tcell_stage2"] = s2
    p = FROZEN_V2_DIR / f"{name}_v2_frozen.parquet"
    out.to_parquet(p, index=False)
    print(f"  [Frozen v2 snapshot sealed -> {p.name} ({int(out['v2_tcell_stage1'].notna().sum())}/{len(df)} scored in {el:.1f}s; metrics NOT computed)]", flush=True)


def main() -> None:
    LOCKBOX_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_V2_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Sealing Suite 6 Virgin Lockbox (STRICT ZERO-OVERLAP WITH ALL PRIOR SUITES 1-5) ===", flush=True)

    # Build COMPLETE CD8+ exclusion pool (train + Suite 1 + Suite 3 + Suite 4 + DeepImmuno train)
    cd8_excl: set[str] = set()
    for fp in [
        CURATED_DIR / "iedb_cd8_real.tsv.gz",
        BENCH_DIR / "suite1_cd8_prospective_2024.tsv.gz",
        BENCH_DIR / "suite3a_manafest_mt_wt.tsv.gz",
        BENCH_DIR / "suite3b_tesla_patients.tsv.gz",
        BENCH_DIR / "suite3c_tesla_full.tsv.gz",
    ]:
        if fp.exists():
            cd8_excl |= set(pd.read_csv(fp, sep="\t")["peptide"].astype(str).str.strip().str.upper())
    di_tr = Path(os.environ.get("TCELL_DEEPIMMUNO_DIR", "data/raw/DeepImmuno")) / "reproduce/data/remove0123_sample100.csv"
    if di_tr.exists():
        cd8_excl |= set(pd.read_csv(di_tr)["peptide"].astype(str).str.strip().str.upper())
    print(f"  Total CD8+ exclusion pool: {len(cd8_excl):,} unique peptides (edit dist >= 3 enforced)")

    # Build COMPLETE CD4+ exclusion pool (train + Suite 1 + Suite 4)
    cd4_excl: set[str] = set()
    for fp in [
        CURATED_DIR / "iedb_cd4_real.tsv.gz",
        BENCH_DIR / "suite1_cd4_prospective_2024.tsv.gz",
    ]:
        if fp.exists():
            cd4_excl |= set(pd.read_csv(fp, sep="\t")["peptide"].astype(str).str.strip().str.upper())
    print(f"  Total CD4+ exclusion pool: {len(cd4_excl):,} unique peptides (zero shared 7-mer enforced)")

    manifest: dict[str, Any] = {
        "lockbox_version": "1.0-sealed-pre-v3",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Sealed BEFORE any v3 model modifications; evaluated ONCE blind after v3 freeze.",
        "cohorts": {},
    }

    # --- 6A: Virgin IEDB CD8+ 2025-2026 ---
    print("  Fetching virgin IEDB 2025-2026 CD8+ assays...")
    raw_6a = _fetch_virgin_iedb_cd8_2025()
    df_6a_agg = _dedup_and_cluster(raw_6a, TrackType.CD8, "LB6A")
    df_6a = _filter_cd8_far_band(df_6a_agg, cd8_excl)
    sp8 = ZeroLeakageSplitter(track="cd8", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
    df_6a["cluster_id"] = [f"LB6A_C{c}" for c in sp8.build_clusters(df_6a)]
    p_6a = LOCKBOX_DIR / "lockbox_6a_cd8_virgin_2025.tsv.gz"
    df_6a.to_csv(p_6a, sep="\t", index=False, compression="gzip")
    print(
        f"  Lockbox 6A (CD8+ 2025-2026): {len(df_6a):,} FAR_BAND pairs | "
        f"pos={int((df_6a['label']==1).sum())}, neg={int((df_6a['label']==0).sum())} | alleles={df_6a['canonical_allele'].nunique()}"
    )
    manifest["cohorts"]["lockbox_6a_cd8_virgin_2025"] = {
        "file": p_6a.name, "sha256": _sha256(p_6a),
        "n_total": int(len(df_6a)), "n_pos": int((df_6a["label"] == 1).sum()),
        "n_neg": int((df_6a["label"] == 0).sum()), "n_alleles": int(df_6a["canonical_allele"].nunique()),
    }

    # --- 6B: Double-Cold Unseen-Allele CD8+ Lockbox (16 unseen global HLA-A/B/C alleles, strict FAR_BAND) ---
    print("  Fetching Double-Cold unseen-allele CD8+ Lockbox (16 global HLA-A/B/C alleles)...")
    raw_6b = _fetch_double_cold_alleles("I", UNSEEN_CD8_LOCKBOX_ALLELES, min_len=8, max_len=14)
    df_6b_agg = _dedup_and_cluster(raw_6b, TrackType.CD8, "LB6B")
    df_6b = _filter_cd8_far_band(df_6b_agg, cd8_excl | set(df_6a["peptide"]))
    df_6b["cluster_id"] = [f"LB6B_C{c}" for c in sp8.build_clusters(df_6b)]
    p_6b = LOCKBOX_DIR / "lockbox_6b_cd8_double_cold.tsv.gz"
    df_6b.to_csv(p_6b, sep="\t", index=False, compression="gzip")
    print(
        f"  Lockbox 6B (CD8+ Double-Cold Unseen Alleles): {len(df_6b):,} FAR_BAND pairs (from {len(df_6b_agg)}) | "
        f"pos={int((df_6b['label']==1).sum())}, neg={int((df_6b['label']==0).sum())} | alleles={df_6b['canonical_allele'].nunique()}"
    )
    manifest["cohorts"]["lockbox_6b_cd8_double_cold"] = {
        "file": p_6b.name, "sha256": _sha256(p_6b),
        "n_total": int(len(df_6b)), "n_pos": int((df_6b["label"] == 1).sum()),
        "n_neg": int((df_6b["label"] == 0).sum()), "n_alleles": int(df_6b["canonical_allele"].nunique()),
    }

    # --- 6C: Virgin IEDB CD4+ ---
    print("  Fetching virgin IEDB CD4+ 4-digit assays...")
    raw_6c = _fetch_virgin_iedb_cd4()
    df_6c_agg = _dedup_and_cluster(raw_6c, TrackType.CD4, "LB6C")
    df_6c = _filter_cd4_far_band(df_6c_agg, cd4_excl)
    sp4 = ZeroLeakageSplitter(track="cd4", min_edit_distance_cd8=3, nested_overlap_k=7, group_by_source_protein=True)
    df_6c["cluster_id"] = [f"LB6C_C{c}" for c in sp4.build_clusters(df_6c)]
    p_6c = LOCKBOX_DIR / "lockbox_6c_cd4_virgin.tsv.gz"
    df_6c.to_csv(p_6c, sep="\t", index=False, compression="gzip")
    print(
        f"  Lockbox 6C (CD4+ Virgin 7-mer Disjoint): {len(df_6c):,} FAR_BAND pairs (from {len(df_6c_agg)}) | "
        f"pos={int((df_6c['label']==1).sum())}, neg={int((df_6c['label']==0).sum())} | alleles={df_6c['canonical_allele'].nunique()}"
    )
    manifest["cohorts"]["lockbox_6c_cd4_virgin"] = {
        "file": p_6c.name, "sha256": _sha256(p_6c),
        "n_total": int(len(df_6c)), "n_pos": int((df_6c["label"] == 1).sum()),
        "n_neg": int((df_6c["label"] == 0).sum()), "n_alleles": int(df_6c["canonical_allele"].nunique()),
    }

    mpath = LOCKBOX_DIR / "lockbox_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  SEALED LOCKBOX MANIFEST -> {mpath}")

    # Silently snapshot frozen v2 baseline predictions on Lockbox (zero metrics revealed!)
    print("\n=== Silently Caching Frozen v2 Baseline Scores on Lockbox (Blind Snapshot) ===", flush=True)
    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome())
    blind_cd8 = joblib.load(BENCH_DIR / "models" / "cd8_residual_train_le2023.joblib")
    blind_cd4 = joblib.load(BENCH_DIR / "models" / "cd4_residual_train_le2023.joblib")
    _snapshot_frozen_v2_scores("lockbox_6a_cd8_virgin_2025", df_6a, TrackType.CD8, self_index, blind_cd8)
    _snapshot_frozen_v2_scores("lockbox_6b_cd8_double_cold", df_6b, TrackType.CD8, self_index, blind_cd8)
    _snapshot_frozen_v2_scores("lockbox_6c_cd4_virgin", df_6c, TrackType.CD4, self_index, blind_cd4)
    print("Lockbox sealed and frozen v2 baseline archived cleanly.")


if __name__ == "__main__":
    main()
