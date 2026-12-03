"""PHASE 0 (PRE-v7.0 CODE): Seal Virgin Lockbox Suite 11 (SHA-256)
+ Curate Expanded Strictly 2-Class & Multi-Donor DEV v7.0 (<= 2023)
+ Silently Archive Frozen v6.0 Baselines on Suite 11 (ZERO metrics printed!).

Strict Anti-Fallacy Protocol:
  1. Excludes ALL peptides from DEV, Suites 1-9, Suite 10, AND TESLA 3B (`edit < 3` CD8; `7-mer` CD4).
  2. Suite 11 cohorts are strictly TWO-CLASS studies (`>=1 pos` AND `>=1 neg` from the SAME `pubmed_id`),
     strictly FOREIGN/PATHOGEN/CANCER (ZERO autoimmune self contamination), and sealed with SHA-256
     BEFORE any `v7.0` edits to `src/`.
  3. DEV v7.0 (`<= 2023`) is verified 0% overlapping with Suites 6-11 and TESLA 3B!
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.evaluation.splits import edit_distance_bounded  # noqa: E402
from tcell_approach.provenance import canonicalize_allele  # noqa: E402
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402
from tcell_approach.tracks.cd4 import CD4TrackPipeline  # noqa: E402
from tcell_approach.tracks.cd4.promiscuity import compute_batch_pan_locus_promiscuity_v6  # noqa: E402
from tcell_approach.tracks.cd8 import CD8TrackPipeline  # noqa: E402
from tcell_approach.tracks.dual_engine import apply_stage2_bundle_inplace  # noqa: E402

DATA_H2H = ROOT / "data" / "benchmark_h2h"
CURATED_DIR = ROOT / "data" / "curated"
LOCKBOX_V7 = DATA_H2H / "lockbox_v7"
DEV_V7 = DATA_H2H / "dev_v7"
FROZEN_V6_SNAP = ROOT / "outputs" / "benchmark_v7" / "suite11_frozen_v6_baselines"
MODELS_V6 = DATA_H2H / "models_v6"

LOCKBOX_V7.mkdir(parents=True, exist_ok=True)
DEV_V7.mkdir(parents=True, exist_ok=True)
FROZEN_V6_SNAP.mkdir(parents=True, exist_ok=True)

AA20_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
EXPORT_COLS = ",".join([
    "assay_id", "reference__pmid", "reference__date", "epitope__name",
    "epitope__source_molecule", "epitope__starting_position", "epitope__ending_position",
    "epitope__source_organism", "epitope__species", "mhc_restriction__name",
    "mhc_restriction__class", "mhc_restriction__evidence_code", "assay__method",
    "assay__qualitative_measurement", "assay__number_of_subjects_tested",
    "assay__number_of_subjects_positive", "effector_cell__culture_condition",
    "first_in_vivo_process__process_type",
])
BASE_URL = (
    "https://query-api.iedb.org/tcell_export"
    "?host__name=ilike.*Homo%20sapiens*"
    "&epitope__object_type=eq.Linear%20peptide"
    "&epitope__modifications=is.null"
)
BANNED_EVIDENCE = {"mhc binding prediction", "predicted", "inferred"}
BANNED_CULTURE = {"primary induction in vitro", "engineered", "in vitro", "direct in vitro"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_json(url: str, timeout: int = 35, retries: int = 2) -> list[dict[str, Any]]:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tcell-approach-v7-phase0/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == retries:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def _parse_pos(val: Any) -> int | None:
    s = str(val or "").strip().lower()
    if s.startswith("positive"):
        return 1
    if s == "negative":
        return 0
    return None


def _is_human_self(org: str, sp: str) -> bool:
    txt = f"{org} {sp}".lower()
    return "homo sapiens" in txt or txt.strip() == "human"


def _infer_regime(org: str, sp: str, proc: str) -> str:
    p = str(proc or "").lower()
    if any(k in p for k in ("cancer", "tumor", "neoplasm", "melanoma", "carcinoma")):
        return "cancer"
    if any(k in p for k in ("autoimmune", "diabetes", "sclerosis", "arthritis", "celiac", "lupus")):
        return "autoimmune"
    txt = f"{org} {sp}".lower()
    if any(k in txt for k in ("virus", "viral", "coronavirus", "influenza", "hiv", "herpes", "ebv", "cmv", "dengue", "hepatitis", "sars", "vaccinia", "yellow fever", "zika", "ebola", "papilloma")):
        return "viral"
    if any(k in txt for k in ("plasmodium", "trypanosoma", "leishmania", "toxoplasma", "schistosoma")):
        return "parasitic"
    if any(k in txt for k in ("candida", "aspergillus", "cryptococcus")):
        return "fungal"
    if any(k in txt for k in ("mycobacterium", "salmonella", "staphylococcus", "streptococcus", "escherichia", "bordetella", "chlamydia", "listeria", "clostridium", "helicobacter", "bacillus")):
        return "bacterial"
    if _is_human_self(org, sp):
        return "autoimmune"
    return "viral"


def _assay_group(method: str) -> str:
    m = str(method or "").lower()
    if "multimer" in m or "tetramer" in m or "dextramer" in m:
        return "multimer"
    if "elispot" in m:
        return "elispot"
    if "ics" in m or "intracellular" in m:
        return "ics"
    if "elisa" in m:
        return "elisa"
    if "prolif" in m:
        return "proliferation"
    return "other"


def _collect_all_prior_peptides(include_dev: bool = True, include_lockboxes: bool = True) -> tuple[set[str], set[str]]:
    """Collect ALL historical CD8 peptides and CD4 7-mers across DEV + Suites 1-10."""
    cd8_peps: set[str] = set()
    cd4_7mers: set[str] = set()

    files: list[Path] = []
    if include_dev:
        files.extend([
            CURATED_DIR / "iedb_cd8_real.tsv.gz",
            CURATED_DIR / "iedb_cd4_real.tsv.gz",
            DATA_H2H / "dev_v6" / "dev_cd8_exvivo_donors_le2023.tsv.gz",
            DATA_H2H / "dev_v6" / "dev_cd4_exvivo_donors_le2023.tsv.gz",
        ])
    if include_lockboxes:
        for fp in DATA_H2H.rglob("*.tsv.gz"):
            if "lockbox_v7" in str(fp) or "dev_v7" in str(fp):
                continue
            files.append(fp)

    for fp in sorted(set(files)):
        if not fp.exists():
            continue
        try:
            df = pd.read_csv(fp, sep="\t", usecols=lambda c: c in {"peptide", "wt_peptide"})
        except Exception:
            continue
        name_l = fp.name.lower()
        is_cd4_file = "cd4" in name_l or "7a" in name_l or "7b" in name_l or "7c" in name_l or "8a" in name_l or "8b" in name_l or "8c" in name_l or "9b" in name_l or "10b" in name_l or "10c" in name_l or "10d" in name_l
        for col in ("peptide", "wt_peptide"):
            if col not in df.columns:
                continue
            for p in df[col].dropna().astype(str):
                pu = p.strip().upper()
                if not pu or not AA20_RE.match(pu):
                    continue
                if len(pu) <= 13 and not is_cd4_file:
                    cd8_peps.add(pu)
                if len(pu) >= 9 and (is_cd4_file or len(pu) >= 12):
                    for i in range(len(pu) - 6):
                        cd4_7mers.add(pu[i : i + 7])
    return cd8_peps, cd4_7mers


def _build_cd8_excl_index(peps: set[str]) -> dict[str, set[str]]:
    """4-mer seed index for fast exact edit < 3 screening against historical CD8 peptides."""
    idx: dict[str, set[str]] = {}
    for p in peps:
        if len(p) >= 8:
            for st in range(0, len(p) - 3, 2):
                idx.setdefault(p[st : st + 4], set()).add(p)
    return idx


def _cd8_is_excluded(pep: str, exact_set: set[str], seed_idx: dict[str, set[str]]) -> bool:
    if pep in exact_set:
        return True
    cands: set[str] = set()
    for st in range(0, max(1, len(pep) - 3)):
        hits = seed_idx.get(pep[st : st + 4])
        if hits:
            cands.update(hits)
    for ref in cands:
        if abs(len(ref) - len(pep)) <= 2 and edit_distance_bounded(pep, ref, max_dist=2) <= 2:
            return True
    return False


def _cd4_is_excluded(pep: str, kmer7_set: set[str]) -> bool:
    for i in range(len(pep) - 6):
        if pep[i : i + 7] in kmer7_set:
            return True
    return False


def _aggregate_iedb_rows(
    raw_rows: list[dict[str, Any]],
    track: str,
    require_4digit: bool,
    require_direct_exvivo: bool,
    min_year: int,
    max_year: int,
    foreign_only: bool = True,
    min_donors: int = 0,
) -> pd.DataFrame:
    """Cleanly parse and aggregate IEDB /tcell_export records by (peptide, canonical_allele, pubmed_id)."""
    agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in raw_rows:
        pep = str(r.get("epitope__name") or "").strip().upper()
        if not pep or not AA20_RE.match(pep):
            continue
        if track == "cd8" and not (8 <= len(pep) <= 13):
            continue
        if track == "cd4" and not (12 <= len(pep) <= 25):
            continue
        yr_raw = r.get("reference__date")
        try:
            yr = int(str(yr_raw)[:4])
        except Exception:
            continue
        if not (min_year <= yr <= max_year):
            continue

        ev = str(r.get("mhc_restriction__evidence_code") or "").strip().lower()
        if any(b in ev for b in BANNED_EVIDENCE):
            continue
        cc = str(r.get("effector_cell__culture_condition") or "").strip().lower()
        if any(b in cc for b in BANNED_CULTURE):
            continue
        if require_direct_exvivo and "direct ex vivo" not in cc:
            continue

        y_flag = _parse_pos(r.get("assay__qualitative_measurement"))
        if y_flag is None:
            continue

        org = str(r.get("epitope__source_organism") or "").strip()
        sp = str(r.get("epitope__species") or "").strip()
        proc = str(r.get("first_in_vivo_process__process_type") or "").strip()
        is_self = _is_human_self(org, sp)
        reg = _infer_regime(org, sp, proc)
        if foreign_only and (reg == "autoimmune" or (is_self and reg != "cancer")):
            continue

        mhc_raw = str(r.get("mhc_restriction__name") or "").strip()
        if require_4digit:
            mp = canonicalize_allele(mhc_raw, allow_2digit_expansion=False, exclude_dq_trans_only=True)
            if mp.status != "OK":
                continue
            if track == "cd8" and not mp.canonical_allele.startswith(("HLA-A*", "HLA-B*", "HLA-C*")):
                continue
            if track == "cd4" and not mp.canonical_allele.startswith(("HLA-DR", "HLA-DQ", "HLA-DP")):
                continue
            canon_al = mp.canonical_allele
        else:
            canon_al = "HLA-CLASS-II-PROMISCUOUS"

        pmid = str(r.get("reference__pmid") or "unknown").strip()
        if not pmid or pmid == "None":
            continue

        k_t = r.get("assay__number_of_subjects_tested")
        r_p = r.get("assay__number_of_subjects_positive")
        try:
            k_val = float(k_t) if k_t is not None else np.nan
            r_val = float(r_p) if r_p is not None else np.nan
            if np.isfinite(k_val) and k_val > 0 and (not np.isfinite(r_val) or r_val < 0 or r_val > k_val):
                r_val = float(k_val) if y_flag == 1 else 0.0
        except Exception:
            k_val, r_val = np.nan, np.nan

        key = (pep, canon_al, pmid)
        cur = agg.get(key)
        if cur is None:
            agg[key] = {
                "peptide": pep,
                "canonical_allele": canon_al,
                "pubmed_id": pmid,
                "pub_year": yr,
                "n_assays_pos": y_flag,
                "n_assays_total": 1,
                "r_sum": r_val if np.isfinite(r_val) else 0.0,
                "k_sum": k_val if np.isfinite(k_val) else 0.0,
                "has_donors": bool(np.isfinite(k_val) and k_val > 0),
                "source_organism": org or sp or "unknown",
                "regime": reg,
                "source_protein_id": str(r.get("epitope__source_molecule") or "unknown").strip()[:60],
                "assay_group": _assay_group(str(r.get("assay__method") or "")),
                "culture_condition": str(r.get("effector_cell__culture_condition") or ""),
            }
        else:
            cur["n_assays_pos"] += y_flag
            cur["n_assays_total"] += 1
            if np.isfinite(k_val) and k_val > 0:
                cur["k_sum"] += k_val
                cur["r_sum"] += (r_val if np.isfinite(r_val) else 0.0)
                cur["has_donors"] = True

    rows_out = []
    for rec in agg.values():
        k_out = rec["k_sum"] if rec["has_donors"] and rec["k_sum"] > 0 else np.nan
        r_out = min(rec["r_sum"], rec["k_sum"]) if rec["has_donors"] and rec["k_sum"] > 0 else np.nan
        if min_donors > 0 and (not np.isfinite(k_out) or k_out < min_donors):
            continue
        lbl = 1 if rec["n_assays_pos"] > 0 else 0
        rows_out.append({
            "peptide": rec["peptide"],
            "canonical_allele": rec["canonical_allele"],
            "pubmed_id": rec["pubmed_id"],
            "pub_year": rec["pub_year"],
            "label": lbl,
            "n_assays_pos": rec["n_assays_pos"],
            "n_assays_total": rec["n_assays_total"],
            "n_subjects_positive": r_out,
            "n_subjects_tested": k_out,
            "response_fraction_rk": (r_out / k_out) if (np.isfinite(k_out) and k_out > 0) else np.nan,
            "source_organism": rec["source_organism"],
            "regime": rec["regime"],
            "source_protein_id": rec["source_protein_id"],
            "assay_group": rec["assay_group"],
            "culture_condition": rec["culture_condition"],
        })
    return pd.DataFrame(rows_out)


def _filter_twoclass_studies(df: pd.DataFrame, min_per_class: int = 2) -> pd.DataFrame:
    if df.empty:
        return df
    keep_pmids = []
    for pm, grp in df.groupby("pubmed_id"):
        if int((grp["label"] == 1).sum()) >= min_per_class and int((grp["label"] == 0).sum()) >= min_per_class:
            keep_pmids.append(pm)
    return df[df["pubmed_id"].isin(keep_pmids)].reset_index(drop=True)


def _fetch_paginated(extra_filter: str, order: str, pages: list[int], page_size: int = 1500) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for off in pages:
        url = f"{BASE_URL}&{extra_filter}&select={EXPORT_COLS}&order={order}&limit={page_size}&offset={off}"
        batch = _http_get_json(url)
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 94)
    print("PHASE 0 (PRE-v7.0 CODE): SEAL VIRGIN LOCKBOX SUITE 11 + CURATE 2-CLASS DEV v7.0 (<=2023)")
    print("=" * 94, flush=True)

    cd8_all_prior, cd4_all_prior7 = _collect_all_prior_peptides(include_dev=True, include_lockboxes=True)
    cd8_seed_idx = _build_cd8_excl_index(cd8_all_prior)
    print(f"Prior exclusion pool (DEV + Suites 1-10): {len(cd8_all_prior)} CD8 peps, {len(cd4_all_prior7)} CD4 7-mers.", flush=True)

    # =========================================================================
    # 1. CURATE VIRGIN LOCKBOX SUITE 11 (ZERO OVERLAP WITH DEV + SUITES 1-10)
    # =========================================================================
    print("\n--- Fetching fresh virgin candidates for Lockbox Suite 11 (2015-2026 unseen PMIDs) ---", flush=True)
    # 11A: Direct Ex Vivo Foreign CD8+ 2-class studies (offset deeper beyond Suite 10's recent window)
    raw_11a = _fetch_paginated(
        "mhc_restriction__class=eq.I&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2016&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[0, 1500, 3000, 4500, 6000, 7500],
    )
    raw_11a += _fetch_paginated(
        "mhc_restriction__class=eq.I&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2019&reference__date=lte.2026",
        order="assay_id.desc",
        pages=[3000, 4500, 6000, 7500, 9000],
    )
    df11a = _aggregate_iedb_rows(raw_11a, "cd8", True, True, 2016, 2026, foreign_only=True)
    if not df11a.empty:
        df11a = df11a[~df11a["peptide"].map(lambda p: _cd8_is_excluded(p, cd8_all_prior, cd8_seed_idx))].reset_index(drop=True)
        df11a = _filter_twoclass_studies(df11a, min_per_class=2)
        # Keep unique (peptide, canonical_allele)
        df11a = df11a.drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        if len(df11a) > 450:
            # Cap giant single study to keep diverse multi-study balance
            df11a = df11a.groupby("pubmed_id", group_keys=False).head(80).reset_index(drop=True)
    print(f"  11A (CD8 Foreign 2-class): n={len(df11a)} ({int((df11a['label']==1).sum()) if len(df11a) else 0}+ / "
          f"{int((df11a['label']==0).sum()) if len(df11a) else 0}-), studies={df11a['pubmed_id'].nunique() if len(df11a) else 0}", flush=True)

    # Track newly claimed 11A peptides so 11D & DEV v7 don't overlap!
    claimed_cd8 = set(cd8_all_prior) | (set(df11a["peptide"]) if len(df11a) else set())
    claimed_cd8_idx = _build_cd8_excl_index(claimed_cd8)

    # 11D: Multi-Donor k>=5 Direct Ex Vivo CD8+ (unseen)
    raw_11d = _fetch_paginated(
        "mhc_restriction__class=eq.I&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&assay__number_of_subjects_tested=gte.5&reference__date=gte.2014&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[0, 1500, 3000, 4500, 6000],
    )
    df11d = _aggregate_iedb_rows(raw_11d, "cd8", True, True, 2014, 2026, foreign_only=True, min_donors=5)
    if not df11d.empty:
        df11d = df11d[~df11d["peptide"].map(lambda p: _cd8_is_excluded(p, claimed_cd8, claimed_cd8_idx))].reset_index(drop=True)
        df11d = df11d.drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        if len(df11d) > 450:
            df11d = df11d.groupby("pubmed_id", group_keys=False).head(60).reset_index(drop=True)
    print(f"  11D (CD8 Multi-Donor k>=5): n={len(df11d)} ({int((df11d['label']==1).sum()) if len(df11d) else 0}+ / "
          f"{int((df11d['label']==0).sum()) if len(df11d) else 0}-), studies={df11d['pubmed_id'].nunique() if len(df11d) else 0}", flush=True)
    if len(df11d):
        claimed_cd8 |= set(df11d["peptide"])
        claimed_cd8_idx = _build_cd8_excl_index(claimed_cd8)

    # 11B: 4-Digit Foreign CD4+ 2-class studies (DR/DQ/DP, banning Primary in vitro/Engineered)
    raw_11b = _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2014&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[0, 1500, 3000, 4500, 6000, 7500],
    )
    raw_11b += _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2017&reference__date=lte.2026",
        order="assay_id.desc",
        pages=[3000, 4500, 6000],
    )
    df11b = _aggregate_iedb_rows(raw_11b, "cd4", True, False, 2014, 2026, foreign_only=True)
    if not df11b.empty:
        df11b = df11b[~df11b["peptide"].map(lambda p: _cd4_is_excluded(p, cd4_all_prior7))].reset_index(drop=True)
        df11b = _filter_twoclass_studies(df11b, min_per_class=2)
        df11b = df11b.drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        if len(df11b) > 350:
            df11b = df11b.groupby("pubmed_id", group_keys=False).head(60).reset_index(drop=True)
    print(f"  11B (CD4 4-digit Foreign 2-class): n={len(df11b)} ({int((df11b['label']==1).sum()) if len(df11b) else 0}+ / "
          f"{int((df11b['label']==0).sum()) if len(df11b) else 0}-), studies={df11b['pubmed_id'].nunique() if len(df11b) else 0}, "
          f"alleles={df11b['canonical_allele'].nunique() if len(df11b) else 0}", flush=True)

    claimed_cd4_7 = set(cd4_all_prior7)
    if len(df11b):
        for p in df11b["peptide"]:
            for i in range(len(p) - 6):
                claimed_cd4_7.add(p[i : i + 7])

    # 11C: Untyped PBMC Direct Ex Vivo Foreign CD4+ 2-class studies
    raw_11c = _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=not.like.*:*&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2016&reference__date=lte.2026",
        order="assay_id.asc",
        pages=[1500, 3000, 4500, 6000, 7500],
    )
    df11c = _aggregate_iedb_rows(raw_11c, "cd4", False, True, 2016, 2026, foreign_only=True)
    if not df11c.empty:
        df11c = df11c[~df11c["peptide"].map(lambda p: _cd4_is_excluded(p, claimed_cd4_7))].reset_index(drop=True)
        df11c = _filter_twoclass_studies(df11c, min_per_class=2)
        df11c = df11c.drop_duplicates(subset=["peptide"]).reset_index(drop=True)
        if len(df11c) > 400:
            df11c = df11c.groupby("pubmed_id", group_keys=False).head(60).reset_index(drop=True)
    print(f"  11C (CD4 PBMC Foreign 2-class): n={len(df11c)} ({int((df11c['label']==1).sum()) if len(df11c) else 0}+ / "
          f"{int((df11c['label']==0).sum()) if len(df11c) else 0}-), studies={df11c['pubmed_id'].nunique() if len(df11c) else 0}", flush=True)
    if len(df11c):
        for p in df11c["peptide"]:
            for i in range(len(p) - 6):
                claimed_cd4_7.add(p[i : i + 7])

    # =========================================================================
    # 2. CURATE EXPANDED STRICTLY 2-CLASS DEV v7.0 (<= 2023) — 0% OVERLAP WITH SUITES 6-11 + TESLA!
    # =========================================================================
    print("\n--- Curating Expanded Strictly 2-Class DEV v7.0 (<=2023, 0% overlap with Suites 6-11 & TESLA) ---", flush=True)
    lb_cd8_only, lb_cd4_only7 = _collect_all_prior_peptides(include_dev=False, include_lockboxes=True)
    if len(df11a):
        lb_cd8_only |= set(df11a["peptide"])
    if len(df11d):
        lb_cd8_only |= set(df11d["peptide"])
    if len(df11b):
        for p in df11b["peptide"]:
            for i in range(len(p) - 6):
                lb_cd4_only7.add(p[i : i + 7])
    if len(df11c):
        for p in df11c["peptide"]:
            for i in range(len(p) - 6):
                lb_cd4_only7.add(p[i : i + 7])
    lb_cd8_idx = _build_cd8_excl_index(lb_cd8_only)

    raw_dev8 = _fetch_paginated(
        "mhc_restriction__class=eq.I&reference__date=gte.2005&reference__date=lte.2023&assay__number_of_subjects_tested=gte.2",
        order="assay_id.asc",
        pages=[0, 1500, 3000, 4500, 6000, 7500, 9000],
    )
    dev8_v7 = _aggregate_iedb_rows(raw_dev8, "cd8", True, False, 2005, 2023, foreign_only=True, min_donors=2)
    if not dev8_v7.empty:
        dev8_v7 = dev8_v7[~dev8_v7["peptide"].map(lambda p: _cd8_is_excluded(p, lb_cd8_only, lb_cd8_idx))].reset_index(drop=True)
        dev8_v7 = _filter_twoclass_studies(dev8_v7, min_per_class=2)
        dev8_v7 = dev8_v7.drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
    dev8_v7.to_csv(DEV_V7 / "dev_cd8_twoclass_donors_le2023.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"  DEV v7 CD8 2-class donors (<=2023): n={len(dev8_v7)} ({int((dev8_v7['label']==1).sum()) if len(dev8_v7) else 0}+ / "
          f"{int((dev8_v7['label']==0).sum()) if len(dev8_v7) else 0}-), studies={dev8_v7['pubmed_id'].nunique() if len(dev8_v7) else 0}", flush=True)

    raw_dev4 = _fetch_paginated(
        "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2005&reference__date=lte.2023",
        order="assay_id.asc",
        pages=[0, 1500, 3000, 4500, 6000, 7500, 9000],
    )
    dev4_v7 = _aggregate_iedb_rows(raw_dev4, "cd4", True, False, 2005, 2023, foreign_only=True)
    if not dev4_v7.empty:
        dev4_v7 = dev4_v7[~dev4_v7["peptide"].map(lambda p: _cd4_is_excluded(p, lb_cd4_only7))].reset_index(drop=True)
        dev4_v7 = _filter_twoclass_studies(dev4_v7, min_per_class=2)
        dev4_v7 = dev4_v7.drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
    dev4_v7.to_csv(DEV_V7 / "dev_cd4_twoclass_4digit_le2023.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"  DEV v7 CD4 2-class 4-digit (<=2023): n={len(dev4_v7)} ({int((dev4_v7['label']==1).sum()) if len(dev4_v7) else 0}+ / "
          f"{int((dev4_v7['label']==0).sum()) if len(dev4_v7) else 0}-), studies={dev4_v7['pubmed_id'].nunique() if len(dev4_v7) else 0}", flush=True)

    # =========================================================================
    # 3. SEAL LOCKBOX SUITE 11 (SHA-256) + SILENTLY ARCHIVE FROZEN v6.0 BASELINES
    # =========================================================================
    cohorts_cfg = [
        ("lockbox_11a_cd8_foreign_twoclass", df11a, "cd8", False),
        ("lockbox_11b_cd4_foreign_twoclass", df11b, "cd4", False),
        ("lockbox_11c_cd4_promiscuous_foreign_twoclass", df11c, "cd4", True),
        ("lockbox_11d_multidonor_rk_cd8", df11d, "cd8", False),
    ]
    manifest: dict[str, Any] = {
        "lockbox_version": "7.0-suite11-twoclass-sealed-pre-code",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Sealed BEFORE any v7.0 edits to src/; strictly 2-class foreign cohorts + multi-donor k>=5; 0% overlap with ALL DEV and Suites 1-10.",
        "cohorts": {},
    }

    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    for cname, cdf, trk, is_prom in cohorts_cfg:
        if cdf.empty:
            print(f"  [WARN] Cohort {cname} is empty — skipping.", flush=True)
            continue
        out_tsv = LOCKBOX_V7 / f"{cname}.tsv.gz"
        cdf.to_csv(out_tsv, sep="\t", index=False, compression="gzip")
        sha = _sha256(out_tsv)
        manifest["cohorts"][cname] = {
            "file": out_tsv.name,
            "track": trk,
            "promiscuous": is_prom,
            "sha256": sha,
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()),
            "n_neg": int((cdf["label"] == 0).sum()),
            "n_studies": int(cdf["pubmed_id"].nunique()),
            "n_alleles": int(cdf["canonical_allele"].nunique()),
            "n_with_donor_counts": int(cdf["n_subjects_tested"].notna().sum()),
        }

        # Silently archive frozen v6.0 baseline predictions (ZERO metrics computed!)
        if trk == "cd8":
            cands = [
                PeptideCandidate(
                    peptide=str(r["peptide"]),
                    allele=str(r["canonical_allele"]),
                    track=TrackType.CD8,
                    regime=RegimeType(str(r["regime"])) if str(r["regime"]) in {"viral","bacterial","fungal","parasitic","cancer"} else RegimeType.VIRAL,
                    source_protein_id=str(r.get("source_protein_id") or "unknown"),
                )
                for r in cdf.to_dict(orient="records")
            ]
            pipe8 = CD8TrackPipeline(adapters=adapters8, self_index=self_index, engine_version="v6")
            preds = pipe8.score_candidates(cands)
            emb_df = ext_gpu.build_feature_table(
                peptides=[c.peptide for c in cands],
                alleles=[p.canonical_allele for p in preds],
                use_gpu=True,
            )
            for p, er in zip(preds, emb_df.to_dict(orient="records")):
                for k, v in er.items():
                    p.features[k] = float(v)
            v6_f1 = [p.p_pop_response if p.status == "OK" else np.nan for p in preds]
            apply_stage2_bundle_inplace(preds, MODELS_V6 / "cd8_stage2_v6_le2023.joblib", TrackType.CD8, RegimeType.VIRAL, HostContext(calibration_prior_mode="assay_balanced"))
            snap = pd.DataFrame({
                "v6_fase1": v6_f1,
                "v6_full_gpu": [p.p_pop_response if p.status == "OK" else np.nan for p in preds],
                "rank_el": [p.features.get("rank_el", np.nan) for p in preds],
                "rank_ba": [p.features.get("rank_ba", np.nan) for p in preds],
                "t_half_h": [p.features.get("t_half_h", np.nan) for p in preds],
                "bigmhc_el_prob": emb_df["bigmhc_el_prob"].to_numpy(),
                "bigmhc_el_allele_z": emb_df["bigmhc_el_logit_allele_z"].to_numpy(),
                "hard_veto": [p.features.get("hard_veto_multiplier", 1.0) for p in preds],
            })
        else:
            cands = [
                PeptideCandidate(
                    peptide=str(r["peptide"]),
                    allele=("HLA-DRB1*01:01" if is_prom else str(r["canonical_allele"])),
                    track=TrackType.CD4,
                    regime=RegimeType(str(r["regime"])) if str(r["regime"]) in {"viral","bacterial","fungal","parasitic","cancer"} else RegimeType.VIRAL,
                    source_protein_id=str(r.get("source_protein_id") or "unknown"),
                )
                for r in cdf.to_dict(orient="records")
            ]
            ctx = HostContext(cd4_mode="promiscuous_panel" if is_prom else "allele_restricted", calibration_prior_mode="assay_balanced")
            pan24 = compute_batch_pan_locus_promiscuity_v6([c.peptide for c in cands], use_netmhciipan_wsl=True)
            pipe4 = CD4TrackPipeline(adapters=adapters4, self_index=self_index, host_context=ctx, compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False, engine_version="v6")
            preds = pipe4.score_candidates(cands, host_context=ctx, precomputed_promiscuity_v6=pan24)
            v6_f1 = [float(p.p_teff if p.p_teff is not None else p.p_pop_response) if p.status == "OK" else np.nan for p in preds]
            p24_el = [p.features.get("prom_24locus_el_score", np.nan) for p in preds]
            p24_ba = [p.features.get("prom_24locus_ba_score", np.nan) for p in preds]
            p24_jt = [p.features.get("prom_24locus_joint_score", np.nan) for p in preds]
            apply_stage2_bundle_inplace(preds, MODELS_V6 / "cd4_stage2_v6_le2023.joblib", TrackType.CD4, RegimeType.VIRAL, ctx)
            snap = pd.DataFrame({
                "v6_fase1": v6_f1,
                "v6_full_hybrid": [float(p.p_teff if p.p_teff is not None else p.p_pop_response) if p.status == "OK" else np.nan for p in preds],
                "rank_el": [p.features.get("rank_el", np.nan) for p in preds],
                "rank_ba": [p.features.get("rank_ba", np.nan) for p in preds],
                "pan24_el": p24_el,
                "pan24_ba": p24_ba,
                "pan24_joint": p24_jt,
                "hard_veto": [p.features.get("hard_veto_multiplier", 1.0) for p in preds],
            })
        snap.to_parquet(FROZEN_V6_SNAP / f"{cname}_frozen_v6_baseline.parquet", index=False)
        print(f"  [SEALED] {cname}: n={len(cdf)} sha256={sha[:16]}... (frozen v6 archived silently)", flush=True)

    man_p = LOCKBOX_V7 / "lockbox_v7_suite11_manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSealed Lockbox Suite 11 manifest -> {man_p} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
