"""PHASE 0 (PRE-v6.0 CODE): Seal Virgin Gold-Standard Lockbox Suite 10 (SHA-256)
+ Curate Donor-Powered DEV v6.0 (<=2023) + Silently Freeze v5.0 Baselines on Suite 10.

Enforces ALL 5-Agent Panel Evaluation Hygiene Laws:
  1. Strictly Direct Ex Vivo on Lockbox Suite 10 (ZERO in vitro priming / Engineered / predicted MHC restriction).
  2. Strictly TWO-CLASS studies (positives AND negatives from the SAME pubmed_id) -> kills single-class Simpson confounding!
  3. Strict separation of FOREIGN/PATHOGEN vs HOMO SAPIENS AUTOIMMUNE SELF (never mix y=1 self with y=1 foreign!).
  4. Preserves exact donor counts (n_subjects_positive, n_subjects_tested) for continuous r/k Beta-Binomial evaluation (10E).
  5. Zero overlap with ALL prior training/dev pools (edit<3 for CD8+; 7-mer for CD4+) and prior Suites 1-9.
  6. Silently freezes v5.0 (CD8+ v3_final, CD4+ v4.1, NetMHCpan/IIpan EL+BA, MixMHC2pred, IEDB 7-allele) on Suite 10
     with ZERO metrics computed or printed!
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from tcell_approach.adapters import build_configured_adapters
from tcell_approach.evaluation import ZeroLeakageSplitter
from tcell_approach.provenance import canonicalize_allele
from tcell_approach.schemas import HostContext, PeptideCandidate, RegimeType, TrackType
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome
from tcell_approach.tracks.cd4 import CD4TrackPipeline, compute_batch_pan_dr_promiscuity
from tcell_approach.tracks.cd8 import CD8TrackPipeline

ROOT = Path(__file__).resolve().parents[2]
DATA_H2H = ROOT / "data" / "benchmark_h2h"
LOCKBOX_V6_DIR = DATA_H2H / "lockbox_v6"
DEV_V6_DIR = DATA_H2H / "dev_v6"
FROZEN_SNAP_DIR = ROOT / "outputs" / "benchmark_v6" / "suite10_frozen_baselines"
V3_MODELS_DIR = DATA_H2H / "models_v3"
V4_MODELS_DIR = DATA_H2H / "models_v4"

AA20_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
EXPORT_COLS = ",".join([
    "assay_id",
    "reference__pmid",
    "reference__date",
    "epitope__name",
    "epitope__source_molecule",
    "epitope__molecule_parent_iri",
    "epitope__starting_position",
    "epitope__ending_position",
    "epitope__source_organism",
    "epitope__species",
    "mhc_restriction__name",
    "mhc_restriction__class",
    "mhc_restriction__evidence_code",
    "assay__method",
    "assay__response_measured",
    "assay__qualitative_measurement",
    "assay__number_of_subjects_tested",
    "assay__number_of_subjects_positive",
    "assay__response_frequency_",
    "effector_cell__culture_condition",
    "first_in_vivo_process__process_type",
    "first_in_vivo_process__disease_stage",
])
BASE_URL = (
    "https://query-api.iedb.org/tcell_export"
    "?host__name=ilike.*Homo%20sapiens*"
    "&epitope__object_type=eq.Linear%20peptide"
    "&epitope__modifications=is.null"
)

BANNED_EVIDENCE = {"mhc binding prediction", "predicted", "inferred"}
BANNED_CULTURE_EXVIVO = {"primary induction in vitro", "engineered", "in vitro", "direct in vitro"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_json(url: str, timeout: int = 35, retries: int = 2) -> list[dict[str, Any]]:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tcell-approach-v6-phase0/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == retries:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def _parse_pos_flag(val: Any) -> int | None:
    s = str(val or "").strip().lower()
    if s.startswith("positive"):
        return 1
    if s == "negative":
        return 0
    return None


def _is_human_self(org: str, species: str) -> bool:
    txt = f"{org} {species}".lower()
    return "homo sapiens" in txt or "human" == txt.strip()


def _infer_regime(org: str, species: str, proc: str) -> str:
    p = str(proc or "").lower()
    if "cancer" in p or "tumor" in p or "neoplasm" in p:
        return "cancer"
    if _is_human_self(org, species):
        return "autoimmune"
    txt = f"{org} {species}".lower()
    if any(k in txt for k in ("mycobacterium", "bacteria", "staphylo", "strepto", "salmonella", "escherichia", "clostridium", "bordetella", "chlamydia", "borrelia", "brucella", "francisella", "helicobacter", "listeria", "pseudomonas", "shigella", "vibrio", "yersinia", "bacillus")):
        return "bacterial"
    if any(k in txt for k in ("plasmodium", "leishmania", "trypanosoma", "toxoplasma", "schistosoma", "onchocerca", "brugia", "ascaris", "taenia", "giardia")):
        return "parasitic"
    if any(k in txt for k in ("aspergillus", "candida", "cryptococcus", "histoplasma", "coccidioides", "fung")):
        return "fungal"
    return "viral"


def _parse_assay_group(method: str) -> str:
    m = str(method or "").lower()
    if "multimer" in m or "tetramer" in m or "dextramer" in m or "pentamer" in m:
        return "multimer"
    if "elispot" in m:
        return "elispot"
    if "ics" in m or "intracellular" in m:
        return "ics"
    if "aim" in m or "activation induced" in m or "cd154" in m or "cd137" in m or "ox40" in m:
        return "aim_arte"
    if "proliferat" in m or "cfse" in m or "3h-thymidine" in m:
        return "proliferation"
    if "elisa" in m:
        return "elisa"
    return "other"


def _fetch_rows(
    urls: list[str],
    track: str,
    min_len: int,
    max_len: int,
    require_4digit: bool = True,
    strict_direct_ex_vivo: bool = True,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for url in urls:
        data = _http_get_json(url)
        for rec in data:
            aid = rec.get("assay_id")
            if aid in seen_ids:
                continue
            seen_ids.add(aid)
            pep = str(rec.get("epitope__name") or "").strip().upper()
            if not (min_len <= len(pep) <= max_len) or not AA20_RE.match(pep):
                continue
            y = _parse_pos_flag(rec.get("assay__qualitative_measurement"))
            if y is None:
                continue
            cult = str(rec.get("effector_cell__culture_condition") or "").strip()
            if strict_direct_ex_vivo and cult.lower() != "direct ex vivo":
                continue
            if any(b in cult.lower() for b in ("primary induction", "engineered")):
                continue
            ev = str(rec.get("mhc_restriction__evidence_code") or "").strip().lower()
            if any(b in ev for b in BANNED_EVIDENCE):
                continue

            raw_al = str(rec.get("mhc_restriction__name") or "").strip()
            if require_4digit:
                m = canonicalize_allele(raw_al, allow_2digit_expansion=False, exclude_dq_trans_only=True)
                if m.status != "OK":
                    continue
                if track == "cd8" and m.locus not in {"HLA-A", "HLA-B", "HLA-C"}:
                    continue
                if track == "cd4" and m.locus not in {"HLA-DR", "HLA-DQ", "HLA-DP"}:
                    continue
                canon_al = m.canonical_allele
            else:
                canon_al = "HLA-CLASS-II-PROMISCUOUS"

            org = str(rec.get("epitope__source_organism") or "unknown").strip()
            sp = str(rec.get("epitope__species") or "").strip()
            proc = str(rec.get("first_in_vivo_process__process_type") or "").strip()
            pmid = str(rec.get("reference__pmid") or "").strip()
            if not pmid or pmid.lower() == "none":
                continue
            try:
                yr = int(str(rec.get("reference__date") or "0")[:4])
            except Exception:
                yr = 0

            def _to_int(v: Any) -> float:
                try:
                    if v is None or str(v).strip() == "":
                        return np.nan
                    return float(v)
                except Exception:
                    return np.nan

            n_test = _to_int(rec.get("assay__number_of_subjects_tested"))
            n_pos_s = _to_int(rec.get("assay__number_of_subjects_positive"))
            if np.isfinite(n_test) and np.isfinite(n_pos_s) and n_pos_s > n_test:
                n_pos_s = n_test

            rows.append({
                "assay_id": aid,
                "peptide": pep,
                "canonical_allele": canon_al,
                "raw_allele": raw_al,
                "label": y,
                "pubmed_id": pmid,
                "pub_year": yr,
                "source_organism": org,
                "species": sp,
                "is_human_self": _is_human_self(org, sp),
                "regime": _infer_regime(org, sp, proc),
                "source_protein_id": str(rec.get("epitope__molecule_parent_iri") or rec.get("epitope__source_molecule") or "unknown").split("/")[-1],
                "start_pos": _to_int(rec.get("epitope__starting_position")),
                "end_pos": _to_int(rec.get("epitope__ending_position")),
                "assay_group": _parse_assay_group(str(rec.get("assay__method") or "")),
                "culture_condition": cult or "unknown",
                "in_vivo_process": proc or "unknown",
                "disease_stage": str(rec.get("first_in_vivo_process__disease_stage") or "unknown"),
                "n_subjects_tested": n_test,
                "n_subjects_positive": n_pos_s,
            })
    return pd.DataFrame(rows)


def _aggregate_within_study(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated assays at (peptide, canonical_allele, pubmed_id) preserving exact donor counts."""
    if df.empty:
        return df
    out_rows = []
    for (pep, al, pmid), g in df.groupby(["peptide", "canonical_allele", "pubmed_id"], sort=False):
        n_tot = len(g)
        n_pos = int((g["label"] == 1).sum())
        pos_frac = n_pos / n_tot
        # Drop strongly discordant records (0 < pos_frac < 0.67) inside the same study
        if 0 < n_pos < n_tot and pos_frac < 0.67:
            continue
        lbl = 1 if n_pos > 0 else 0
        # Take max-donor assay when multiple assays exist for same (pep, allele, pmid)
        valid_d = g.dropna(subset=["n_subjects_tested"])
        if not valid_d.empty:
            best_d = valid_d.sort_values("n_subjects_tested", ascending=False).iloc[0]
            k_don = float(best_d["n_subjects_tested"])
            r_don = float(best_d["n_subjects_positive"]) if pd.notna(best_d["n_subjects_positive"]) else (k_don if lbl == 1 else 0.0)
        else:
            k_don = np.nan
            r_don = np.nan
        r0 = g.iloc[0]
        out_rows.append({
            "peptide": pep,
            "canonical_allele": al,
            "pubmed_id": pmid,
            "pub_year": int(g["pub_year"].max()),
            "label": lbl,
            "n_assays_pos": n_pos,
            "n_assays_total": n_tot,
            "n_subjects_positive": r_don,
            "n_subjects_tested": k_don,
            "response_fraction_rk": round(r_don / k_don, 4) if (np.isfinite(k_don) and k_don > 0 and np.isfinite(r_don)) else np.nan,
            "source_organism": str(r0["source_organism"]),
            "species": str(r0["species"]),
            "is_human_self": bool(r0["is_human_self"]),
            "regime": str(r0["regime"]),
            "source_protein_id": str(r0["source_protein_id"]),
            "start_pos": r0["start_pos"],
            "end_pos": r0["end_pos"],
            "assay_group": str(r0["assay_group"]),
            "culture_condition": str(r0["culture_condition"]),
            "in_vivo_process": str(r0["in_vivo_process"]),
            "disease_stage": str(r0["disease_stage"]),
        })
    return pd.DataFrame(out_rows)


def _keep_twoclass_studies(df: pd.DataFrame, min_pos: int = 3, min_neg: int = 3, max_per_class_pmid: int = 80, seed: int = 101) -> pd.DataFrame:
    """Retain STRICTLY two-class studies (>=min_pos AND >=min_neg within the same pubmed_id!)."""
    if df.empty:
        return df
    parts = []
    for pmid, g in df.groupby("pubmed_id", sort=False):
        gp = g[g["label"] == 1]
        gn = g[g["label"] == 0]
        if len(gp) < min_pos or len(gn) < min_neg:
            continue
        if len(gp) > max_per_class_pmid:
            gp = gp.sample(n=max_per_class_pmid, random_state=seed)
        if len(gn) > max_per_class_pmid:
            gn = gn.sample(n=max_per_class_pmid, random_state=seed)
        parts.append(pd.concat([gp, gn], ignore_index=True))
    if not parts:
        return df.iloc[0:0].copy()
    out = pd.concat(parts, ignore_index=True)
    # Deduplicate same (peptide, canonical_allele) across studies keeping highest-donor record
    out = out.sort_values(["n_subjects_tested", "pub_year"], ascending=[False, False], na_position="last")
    out = out.drop_duplicates(subset=["peptide", "canonical_allele"], keep="first").reset_index(drop=True)
    # Re-verify two-class integrity after cross-study dedup!
    keep_pmids = [
        pm for pm, g in out.groupby("pubmed_id")
        if int((g["label"] == 1).sum()) >= max(2, min_pos - 1) and int((g["label"] == 0).sum()) >= max(2, min_neg - 1)
    ]
    return out[out["pubmed_id"].isin(keep_pmids)].sort_values(["pubmed_id", "canonical_allele", "peptide"]).reset_index(drop=True)


def _build_prior_exclusion_pools() -> tuple[set[str], set[str], set[str]]:
    """Collect ALL peptides from prior training/dev pools, TLimmuno2, AND Suites 1-9 for strict leak-free separation."""
    curated = ROOT / "data" / "curated"
    tl_dir = ROOT / "data" / "benchmark_h2h" / "tlimmuno2_data"
    cd8_excl: set[str] = set()
    cd4_excl: set[str] = set()
    for p in [
        curated / "iedb_cd8_real.tsv.gz",
        DATA_H2H / "suite1_cd8_prospective_2024.tsv.gz",
        DATA_H2H / "suite3a_manafest_mt_wt.tsv.gz",
        DATA_H2H / "suite3b_tesla_patients.tsv.gz",
        DATA_H2H / "suite3c_tesla_full.tsv.gz",
        DATA_H2H / "lockbox_v3" / "lockbox_6a_cd8_virgin_2025.tsv.gz",
        DATA_H2H / "lockbox_v3" / "lockbox_6b_cd8_dengue_viral.tsv.gz",
        DATA_H2H / "lockbox_v3" / "lockbox_6b_cd8_double_cold.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9a_cd8_exvivo_memory_recall.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9c_cd8_chronic_cancer.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9d_cd8_latent_cmv_ebv.tsv.gz",
    ]:
        if p.exists():
            d = pd.read_csv(p, sep="\t")
            col = "peptide" if "peptide" in d.columns else d.columns[0]
            cd8_excl.update(d[col].dropna().astype(str).str.strip().str.upper().tolist())

    for p in [
        curated / "iedb_cd4_real.tsv.gz",
        DATA_H2H / "suite1_cd4_prospective_2024.tsv.gz",
        DATA_H2H / "lockbox_v3" / "lockbox_6c_cd4_virgin.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7a_cd4_prospective_2025_allele.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7a_cd4_prospective_2025_promiscuous.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7b_cd4_gold_direct.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7c_cd4_clinical_patients.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7c_cd4_clinical_mt_wt.tsv.gz",
        DATA_H2H / "lockbox_v4_1" / "lockbox_8a_cd4_tier1_direct.tsv.gz",
        DATA_H2H / "lockbox_v4_1" / "lockbox_8b_cd4_experimental_4digit.tsv.gz",
        DATA_H2H / "lockbox_v4_1" / "lockbox_8c_cd4_promiscuous_virgin.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9b_cd4_exvivo_memory_recall.tsv.gz",
    ]:
        if p.exists():
            d = pd.read_csv(p, sep="\t")
            col = "peptide" if "peptide" in d.columns else d.columns[0]
            cd4_excl.update(d[col].dropna().astype(str).str.strip().str.upper().tolist())

    for fn, col in [("IMM_data_random2.csv", "Description"), ("IEDB_MHCII_immuno.csv", "Description"), ("BA_MHC_label.csv", "peptide")]:
        tp = tl_dir / fn
        if tp.exists():
            cd4_excl.update(pd.read_csv(tp, usecols=[col])[col].dropna().astype(str).str.strip().str.upper().tolist())

    cd4_k7: set[str] = set()
    for pep in cd4_excl:
        for i in range(max(0, len(pep) - 6)):
            cd4_k7.add(pep[i : i + 7])
    return cd8_excl, cd4_excl, cd4_k7


def _filter_cd8_far(df: pd.DataFrame, excl: set[str]) -> pd.DataFrame:
    if df.empty or not excl:
        return df
    # Fast exact + 6-mer seed edit<3 filter
    by_seed: dict[str, list[str]] = {}
    for p in excl:
        if len(p) >= 6:
            by_seed.setdefault(p[:4], []).append(p)
            by_seed.setdefault(p[-4:], []).append(p)

    def _is_close(pep: str) -> bool:
        if pep in excl:
            return True
        cands = set(by_seed.get(pep[:4], [])) | set(by_seed.get(pep[-4:], []))
        lp = len(pep)
        for q in cands:
            if abs(len(q) - lp) > 2:
                continue
            if len(q) == lp:
                if sum(a != b for a, b in zip(pep, q)) < 3:
                    return True
            else:
                if pep in q or q in pep:
                    return True
        return False

    keep = [not _is_close(p) for p in df["peptide"]]
    return df[keep].reset_index(drop=True)


def _filter_cd4_zero_7mer(df: pd.DataFrame, excl_k7: set[str]) -> pd.DataFrame:
    if df.empty or not excl_k7:
        return df
    keep = []
    for pep in df["peptide"]:
        hit = any(pep[i : i + 7] in excl_k7 for i in range(max(0, len(pep) - 6)))
        keep.append(not hit)
    return df[keep].reset_index(drop=True)


def _freeze_v5_baseline_on_suite10(name: str, df: pd.DataFrame, track: str, promiscuous: bool, self_index: SelfToleranceIndex) -> None:
    """Silently compute and archive frozen v5.0 baseline predictions on Suite 10 (ZERO metrics printed!)."""
    if df.empty:
        return
    t0 = time.perf_counter()
    valid_reg = {r.value for r in RegimeType}
    tt = TrackType.CD8 if track == "cd8" else TrackType.CD4

    if track == "cd8":
        adapters, _ = build_configured_adapters(track=tt)
        pipe = CD8TrackPipeline(adapters=adapters, self_index=self_index)
        cands = [
            PeptideCandidate(
                peptide=str(r["peptide"]).strip().upper(),
                allele=str(r["canonical_allele"]).strip(),
                track=tt,
                regime=RegimeType(str(r["regime"])) if str(r["regime"]) in valid_reg else RegimeType.VIRAL,
                source_protein_id=str(r.get("source_protein_id", "unknown")),
            )
            for _, r in df.iterrows()
        ]
        preds = pipe.score_candidates(cands)
        b8 = joblib.load(V3_MODELS_DIR / "cd8_stage2_v3_le2023.joblib")
        reranker = b8["model"]
        fcols = list(b8["feature_cols"])
        s1 = np.full(len(df), np.nan)
        s2 = np.full(len(df), np.nan)
        p_pr = np.full(len(df), np.nan)
        rk_el = np.full(len(df), np.nan)
        rk_ba = np.full(len(df), np.nan)
        thalf = np.full(len(df), np.nan)
        hv = np.ones(len(df))
        ok_idx, X_rows = [], []
        for i, p in enumerate(preds):
            if p.status != "OK":
                continue
            ok_idx.append(i)
            s1[i] = float(p.p_pop_response)
            p_pr[i] = float(p.p_presentation)
            rk_el[i] = float(p.features.get("rank_el", np.nan))
            rk_ba[i] = float(p.features.get("rank_ba", np.nan))
            thalf[i] = float(p.features.get("t_half_h", np.nan))
            hv[i] = float(p.features.get("hard_veto_multiplier", 1.0))
            X_rows.append({c: float(p.features.get(c, 0.0)) for c in fcols})
        if ok_idx:
            ia = np.array(ok_idx, dtype=int)
            p_s1_c = np.clip(s1[ia], 0.005, 0.995)
            p_pr_c = np.clip(p_pr[ia], 0.005, 0.995)
            s2[ia] = reranker.predict_with_uncertainty(pd.DataFrame(X_rows), np.log(p_s1_c / (1.0 - p_s1_c)), presentation_gate=p_pr_c)["prob_mean"] * hv[ia]
        snap = pd.DataFrame({
            "v5_p_presentation": p_pr, "v5_stage1": s1, "v5_stage2": s2,
            "rank_el": rk_el, "rank_ba": rk_ba, "t_half_h": thalf, "hard_veto": hv,
        })
    else:
        b41 = joblib.load(V4_MODELS_DIR / "cd4_stage2_v4_1_le2023.joblib")
        adapters, _ = build_configured_adapters(track=tt)
        uniq_peps = sorted(df["peptide"].astype(str).str.strip().str.upper().unique().tolist())
        prom_map = compute_batch_pan_dr_promiscuity(uniq_peps, use_mixmhc2pred_wsl=True)
        # For promiscuous cohort, pick best 7-DR allele exactly as v4.1 did in Suite 8C
        from tcell_approach.tracks.cd4.promiscuity import PAUL_7_DR_ALLELES
        cands = []
        for _, r in df.iterrows():
            pep = str(r["peptide"]).strip().upper()
            al = str(r["canonical_allele"]).strip()
            if promiscuous or al == "HLA-CLASS-II-PROMISCUOUS":
                pm = prom_map.get(pep, {})
                best_al = str(pm.get("best_7allele_name") or PAUL_7_DR_ALLELES[0])
                al = best_al
            cands.append(
                PeptideCandidate(
                    peptide=pep,
                    allele=al,
                    track=tt,
                    regime=RegimeType(str(r["regime"])) if str(r["regime"]) in valid_reg else RegimeType.VIRAL,
                    source_protein_id=str(r.get("source_protein_id", "unknown")),
                )
            )
        hctx = HostContext(cd4_mode="promiscuous_panel" if promiscuous else "allele_restricted")
        pipe = CD4TrackPipeline(
            adapters=adapters, self_index=self_index, host_context=hctx,
            compute_promiscuity=True, use_mixmhc2pred_for_promiscuity=False,
            ablation_weights=b41["surviving_stage1_weights"], cd4_ba_rescue_weight=float(b41.get("cd4_ba_rescue_weight", 0.0)),
        )
        preds = pipe.score_candidates(cands, precomputed_promiscuity=prom_map)
        reranker = b41["model"]
        fcols = list(b41["feature_cols"])
        s1 = np.full(len(df), np.nan)
        s2 = np.full(len(df), np.nan)
        eta2_arr = np.full(len(df), np.nan)
        p_pr = np.full(len(df), np.nan)
        rk_el = np.full(len(df), np.nan)
        rk_ba = np.full(len(df), np.nan)
        prom7 = np.full(len(df), np.nan)
        hv = np.ones(len(df))
        ok_idx, X_rows, eta1_l = [], [], []
        for i, p in enumerate(preds):
            if p.status != "OK":
                continue
            ok_idx.append(i)
            s1[i] = float(p.p_teff if p.p_teff is not None else p.p_pop_response)
            p_pr[i] = float(p.p_presentation)
            rk_el[i] = float(p.features.get("rank_el", np.nan))
            rk_ba[i] = float(p.features.get("rank_ba", np.nan))
            prom7[i] = float(p.features.get("prom_7allele_score", np.nan))
            hv[i] = float(p.features.get("hard_veto_multiplier", 1.0))
            eta1_l.append(float(p.features.get("eta_post_mechanistic", 0.0)))
            X_rows.append({c: float(p.features.get(c, 0.0)) for c in fcols})
        if ok_idx:
            ia = np.array(ok_idx, dtype=int)
            e2 = reranker.predict_with_uncertainty(pd.DataFrame(X_rows), np.array(eta1_l, dtype=float), fixed_log_offset=np.zeros(len(ok_idx)))["eta_post_stage2"]
            eta2_arr[ia] = e2
            p_gate = np.clip(p_pr[ia], 0.0005, 0.9995)
            if promiscuous:
                p_gate = np.clip(0.45 * p_gate + 0.55 * np.nan_to_num(prom7[ia], nan=0.5), 0.0005, 0.9995)
            raw = np.log(np.clip(p_gate * expit(float(b41["eta_gain"]) * e2), 1e-6, 1.0 - 1e-6))
            s2[ia] = expit(float(b41["platt_a"]) * raw + float(b41["platt_b"])) * hv[ia]
        snap = pd.DataFrame({
            "v5_p_presentation": p_pr, "v5_stage1": s1, "v5_stage2": s2, "v5_eta_post2": eta2_arr,
            "rank_el": rk_el, "rank_ba": rk_ba, "prom_7allele_score": prom7, "hard_veto": hv,
        })

    out_p = FROZEN_SNAP_DIR / f"{name}_frozen_v5_baseline.parquet"
    snap.to_parquet(out_p, index=False)
    print(f"  [Frozen v5.0 baseline -> {out_p.name} ({int(snap['v5_stage1'].notna().sum())}/{len(df)} in {time.perf_counter()-t0:.1f}s; ZERO metrics computed)]", flush=True)


def main() -> None:
    LOCKBOX_V6_DIR.mkdir(parents=True, exist_ok=True)
    DEV_V6_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_SNAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 0: Sealing Virgin Gold-Standard Lockbox Suite 10 & Curating Donor-Powered DEV v6.0 ===", flush=True)
    cd8_excl, cd4_excl, cd4_k7 = _build_prior_exclusion_pools()
    print(f"  Existing exclusion pools -> CD8+: {len(cd8_excl):,} peps | CD4+: {len(cd4_excl):,} peps ({len(cd4_k7):,} 7-mers)", flush=True)

    # 1. Fetch fresh Direct Ex Vivo 4-digit CD8+ records (post-2020 + high-donor multi-donor screens!)
    print("  Fetching Direct Ex Vivo 4-digit CD8+ for Suite 10A (Two-Class Foreign) & 10E (Multi-Donor r/k)...", flush=True)
    urls_cd8 = []
    for yr_flt in ("reference__date=gte.2022", "assay__number_of_subjects_tested=gte.5"):
        for qm in ("like.Positive*", "eq.Negative"):
            for off in (0, 500, 1000, 1500, 2000):
                urls_cd8.append(
                    f"{BASE_URL}&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo"
                    f"&mhc_restriction__class=eq.I&mhc_restriction__name=like.*%3A*"
                    f"&{yr_flt}&assay__qualitative_measurement={qm}"
                    f"&select={EXPORT_COLS}&order=assay_id.desc&limit=500&offset={off}"
                )
    raw_10_cd8 = _fetch_rows(urls_cd8, track="cd8", min_len=8, max_len=12, require_4digit=True, strict_direct_ex_vivo=True)
    agg_10_cd8 = _aggregate_within_study(raw_10_cd8)
    agg_10_cd8_vir = _filter_cd8_far(agg_10_cd8, cd8_excl)

    # 10A: Foreign two-class studies (ZERO Homo sapiens autoimmune!)
    df_10a_pool = agg_10_cd8_vir[~agg_10_cd8_vir["is_human_self"] & (agg_10_cd8_vir["regime"] != "cancer")].copy()
    df_10a = _keep_twoclass_studies(df_10a_pool, min_pos=3, min_neg=3, max_per_class_pmid=80, seed=101)
    # 10E: High-power multi-donor (k >= 5) continuous r/k CD8+ (disjoint from 10A!)
    used_10_cd8 = set(df_10a["peptide"]) if len(df_10a) else set()
    df_10e_pool = agg_10_cd8_vir[
        (~agg_10_cd8_vir["peptide"].isin(used_10_cd8))
        & (agg_10_cd8_vir["n_subjects_tested"] >= 5)
        & agg_10_cd8_vir["response_fraction_rk"].notna()
        & (~agg_10_cd8_vir["is_human_self"])
    ].copy()
    df_10e = df_10e_pool.sort_values("n_subjects_tested", ascending=False).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
    print(f"  Suite 10A (CD8+ Foreign 2-Class): n={len(df_10a)} (pos={int((df_10a['label']==1).sum()) if len(df_10a) else 0}, neg={int((df_10a['label']==0).sum()) if len(df_10a) else 0}, studies={df_10a['pubmed_id'].nunique() if len(df_10a) else 0})", flush=True)
    print(f"  Suite 10E (CD8+ Multi-Donor k>=5 r/k): n={len(df_10e)} (pos={int((df_10e['label']==1).sum()) if len(df_10e) else 0}, neg={int((df_10e['label']==0).sum()) if len(df_10e) else 0}, med_k={float(df_10e['n_subjects_tested'].median()) if len(df_10e) else 0:.1f})", flush=True)

    # 2. Fetch Direct Ex Vivo CD4+ 4-digit (for 10B Foreign 2-Class & 10D Autoimmune Self) + Untyped Class II (for 10C Promiscuous Foreign!)
    print("  Fetching Direct Ex Vivo CD4+ (4-digit + untyped PBMC) for Suite 10B, 10C, 10D...", flush=True)
    urls_cd4_4d = []
    for order_s in ("assay_id.desc", "assay_id.asc"):
        for qm in ("like.Positive*", "eq.Negative"):
            for off in (0, 500, 1000, 1500, 2000, 3000):
                urls_cd4_4d.append(
                    f"{BASE_URL}&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo"
                    f"&mhc_restriction__class=eq.II&mhc_restriction__name=like.*%3A*"
                    f"&assay__qualitative_measurement={qm}"
                    f"&select={EXPORT_COLS}&order={order_s}&limit=500&offset={off}"
                )
    raw_10_cd4_4d = _fetch_rows(urls_cd4_4d, track="cd4", min_len=12, max_len=25, require_4digit=True, strict_direct_ex_vivo=True)
    agg_10_cd4_4d = _aggregate_within_study(raw_10_cd4_4d)
    agg_10_cd4_4d_vir = _filter_cd4_zero_7mer(agg_10_cd4_4d, cd4_k7)

    df_10b = _keep_twoclass_studies(
        agg_10_cd4_4d_vir[~agg_10_cd4_4d_vir["is_human_self"] & (agg_10_cd4_4d_vir["regime"] != "cancer")],
        min_pos=2, min_neg=2, max_per_class_pmid=60, seed=102,
    )
    # Also fetch untyped HLA class II Direct Ex Vivo for 10C (Promiscuous Foreign ONLY!) & 10D (Autoimmune Self!)
    urls_cd4_prom = []
    for order_s in ("assay_id.desc", "assay_id.asc"):
        for qm in ("like.Positive*", "eq.Negative"):
            for off in (0, 500, 1000, 2000, 3500):
                urls_cd4_prom.append(
                    f"{BASE_URL}&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo"
                    f"&mhc_restriction__class=eq.II&mhc_restriction__name=not.like.*%3A*"
                    f"&assay__qualitative_measurement={qm}"
                    f"&select={EXPORT_COLS}&order={order_s}&limit=500&offset={off}"
                )
    raw_10_cd4_prom = _fetch_rows(urls_cd4_prom, track="cd4", min_len=12, max_len=25, require_4digit=False, strict_direct_ex_vivo=True)
    agg_10_cd4_prom = _aggregate_within_study(raw_10_cd4_prom)
    # Exclude 10B 7-mers too so 10C is disjoint from 10B
    k7_10b = set(cd4_k7)
    if len(df_10b):
        for p in df_10b["peptide"]:
            for i in range(max(0, len(p) - 6)):
                k7_10b.add(p[i : i + 7])
    agg_10_cd4_prom_vir = _filter_cd4_zero_7mer(agg_10_cd4_prom, k7_10b)

    df_10c = _keep_twoclass_studies(
        agg_10_cd4_prom_vir[~agg_10_cd4_prom_vir["is_human_self"] & (agg_10_cd4_prom_vir["regime"] != "cancer")],
        min_pos=5, min_neg=5, max_per_class_pmid=60, seed=103,
    )
    # 10D: Dedicated Homo sapiens Autoimmune Self CD4+ (2-class studies, 4-digit + class II tagged!)
    k7_10bc = set(k7_10b)
    if len(df_10c):
        for p in df_10c["peptide"]:
            for i in range(max(0, len(p) - 6)):
                k7_10bc.add(p[i : i + 7])
    self_4d = agg_10_cd4_4d_vir[agg_10_cd4_4d_vir["is_human_self"]].copy()
    self_pr = _filter_cd4_zero_7mer(agg_10_cd4_prom[agg_10_cd4_prom["is_human_self"]].copy(), k7_10bc)
    df_10d = _keep_twoclass_studies(
        pd.concat([self_4d, self_pr], ignore_index=True),
        min_pos=3, min_neg=3, max_per_class_pmid=60, seed=104,
    )
    if len(df_10d):
        df_10d["regime"] = "autoimmune"

    print(f"  Suite 10B (CD4+ 4-Dig Foreign 2-Class): n={len(df_10b)} (pos={int((df_10b['label']==1).sum()) if len(df_10b) else 0}, neg={int((df_10b['label']==0).sum()) if len(df_10b) else 0}, studies={df_10b['pubmed_id'].nunique() if len(df_10b) else 0})", flush=True)
    print(f"  Suite 10C (CD4+ Promiscuous Foreign 2-Class): n={len(df_10c)} (pos={int((df_10c['label']==1).sum()) if len(df_10c) else 0}, neg={int((df_10c['label']==0).sum()) if len(df_10c) else 0}, studies={df_10c['pubmed_id'].nunique() if len(df_10c) else 0})", flush=True)
    print(f"  Suite 10D (CD4+ Autoimmune Self 2-Class): n={len(df_10d)} (pos={int((df_10d['label']==1).sum()) if len(df_10d) else 0}, neg={int((df_10d['label']==0).sum()) if len(df_10d) else 0}, studies={df_10d['pubmed_id'].nunique() if len(df_10d) else 0})", flush=True)

    # 3. Curate Donor-Powered DEV v6.0 (<=2023) with ZERO overlap against Suites 6-10!
    print("\n=== Curating Clean Donor-Powered DEV v6.0 (<=2023, zero overlap with Suites 6-10) ===", flush=True)
    # Build lockbox-only exclusion set (Suites 6, 7, 8, 9, 10)
    lb_cd8: set[str] = set()
    for p in [
        DATA_H2H / "lockbox_v3" / "lockbox_6a_cd8_virgin_2025.tsv.gz",
        DATA_H2H / "lockbox_v3" / "lockbox_6b_cd8_double_cold.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9a_cd8_exvivo_memory_recall.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9c_cd8_chronic_cancer.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9d_cd8_latent_cmv_ebv.tsv.gz",
    ]:
        if p.exists():
            lb_cd8.update(pd.read_csv(p, sep="\t")["peptide"].astype(str).str.strip().str.upper())
    for dfx in (df_10a, df_10e):
        if len(dfx):
            lb_cd8.update(dfx["peptide"])

    lb_cd4_k7: set[str] = set()
    for p in [
        DATA_H2H / "lockbox_v3" / "lockbox_6c_cd4_virgin.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7a_cd4_prospective_2025_allele.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7a_cd4_prospective_2025_promiscuous.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7b_cd4_gold_direct.tsv.gz",
        DATA_H2H / "lockbox_v4" / "lockbox_7c_cd4_clinical_patients.tsv.gz",
        DATA_H2H / "lockbox_v4_1" / "lockbox_8a_cd4_tier1_direct.tsv.gz",
        DATA_H2H / "lockbox_v4_1" / "lockbox_8b_cd4_experimental_4digit.tsv.gz",
        DATA_H2H / "lockbox_v4_1" / "lockbox_8c_cd4_promiscuous_virgin.tsv.gz",
        DATA_H2H / "lockbox_v5" / "lockbox_9b_cd4_exvivo_memory_recall.tsv.gz",
    ]:
        if p.exists():
            for pep in pd.read_csv(p, sep="\t")["peptide"].astype(str).str.strip().str.upper():
                for i in range(max(0, len(pep) - 6)):
                    lb_cd4_k7.add(pep[i : i + 7])
    for dfx in (df_10b, df_10c, df_10d):
        if len(dfx):
            for pep in dfx["peptide"]:
                for i in range(max(0, len(pep) - 6)):
                    lb_cd4_k7.add(pep[i : i + 7])

    # Fetch Direct Ex Vivo <=2023 donor-counted enrichment for CD8+ & CD4+
    urls_dev_cd8 = []
    for qm in ("like.Positive*", "eq.Negative"):
        for off in (0, 500, 1000, 1500, 2000):
            urls_dev_cd8.append(
                f"{BASE_URL}&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo"
                f"&mhc_restriction__class=eq.I&mhc_restriction__name=like.*%3A*"
                f"&reference__date=lte.2023&assay__number_of_subjects_tested=not.is.null"
                f"&assay__qualitative_measurement={qm}"
                f"&select={EXPORT_COLS}&order=assay_id.desc&limit=500&offset={off}"
            )
    dev_cd8_ex = _filter_cd8_far(_aggregate_within_study(_fetch_rows(urls_dev_cd8, "cd8", 8, 12, True, True)), lb_cd8)
    dev_cd8_ex.to_csv(DEV_V6_DIR / "dev_cd8_exvivo_donors_le2023.tsv.gz", sep="\t", index=False, compression="gzip")

    urls_dev_cd4 = []
    for qm in ("like.Positive*", "eq.Negative"):
        for off in (0, 500, 1000, 1500, 2000):
            urls_dev_cd4.append(
                f"{BASE_URL}&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo"
                f"&mhc_restriction__class=eq.II&mhc_restriction__name=like.*%3A*"
                f"&reference__date=lte.2023&assay__qualitative_measurement={qm}"
                f"&select={EXPORT_COLS}&order=assay_id.desc&limit=500&offset={off}"
            )
    dev_cd4_ex = _filter_cd4_zero_7mer(_aggregate_within_study(_fetch_rows(urls_dev_cd4, "cd4", 12, 25, True, True)), lb_cd4_k7)
    dev_cd4_ex.to_csv(DEV_V6_DIR / "dev_cd4_exvivo_donors_le2023.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"  DEV v6.0 Direct Ex Vivo <=2023 -> CD8+: n={len(dev_cd8_ex)} (donors={int(dev_cd8_ex['n_subjects_tested'].notna().sum()) if len(dev_cd8_ex) else 0}) | CD4+: n={len(dev_cd4_ex)} (donors={int(dev_cd4_ex['n_subjects_tested'].notna().sum()) if len(dev_cd4_ex) else 0})", flush=True)

    # 4. Save Suite 10 TSVs + SHA-256 Manifest + Silently Freeze v5.0 Baselines!
    manifest: dict[str, Any] = {
        "lockbox_version": "6.0-suite10-twoclass-sealed-pre-code",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Sealed BEFORE any v6.0 code edits; strictly Direct Ex Vivo via IEDB /tcell_export "
            "(ZERO Primary induction in vitro, ZERO Engineered, ZERO predicted MHC restriction); "
            "strictly TWO-CLASS studies (10A-10D) + continuous multi-donor k>=5 r/k (10E); "
            "strict separation of FOREIGN vs AUTOIMMUNE SELF; 0% overlap with ALL DEV and Suites 1-9."
        ),
        "cohorts": {},
    }
    cohorts = [
        ("lockbox_10a_cd8_foreign_twoclass", df_10a, "cd8", False),
        ("lockbox_10b_cd4_foreign_twoclass", df_10b, "cd4", False),
        ("lockbox_10c_cd4_promiscuous_foreign_twoclass", df_10c, "cd4", True),
        ("lockbox_10d_cd4_autoimmune_self", df_10d, "cd4", True),
        ("lockbox_10e_multidonor_rk_cd8", df_10e, "cd8", False),
    ]
    for name, cdf, trk, is_prom in cohorts:
        if len(cdf):
            sp = ZeroLeakageSplitter(track=trk)
            cdf["cluster_id"] = [f"{name.upper()}_C{c}" for c in sp.build_clusters(cdf)]
        p = LOCKBOX_V6_DIR / f"{name}.tsv.gz"
        cdf.to_csv(p, sep="\t", index=False, compression="gzip")
        manifest["cohorts"][name] = {
            "file": p.name,
            "track": trk,
            "promiscuous": is_prom,
            "sha256": _sha256(p),
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()) if len(cdf) else 0,
            "n_neg": int((cdf["label"] == 0).sum()) if len(cdf) else 0,
            "n_studies": int(cdf["pubmed_id"].nunique()) if len(cdf) else 0,
            "n_alleles": int(cdf["canonical_allele"].nunique()) if len(cdf) else 0,
            "n_with_donor_counts": int(cdf["n_subjects_tested"].notna().sum()) if len(cdf) else 0,
        }

    mpath = LOCKBOX_V6_DIR / "lockbox_v6_suite10_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== SEALED LOCKBOX SUITE 10 MANIFEST -> {mpath} ===", flush=True)

    print("\n=== Silently Archiving Frozen v5.0 Baselines on Suite 10 (ZERO metrics computed!) ===", flush=True)
    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome(None))
    for name, cdf, trk, is_prom in cohorts:
        if len(cdf) >= 10:
            # For 10D autoimmune, only run promiscuous if allele is promiscuous, else 4-digit
            prom_flag = is_prom and bool((cdf["canonical_allele"] == "HLA-CLASS-II-PROMISCUOUS").any())
            _freeze_v5_baseline_on_suite10(name, cdf, trk, prom_flag, self_index)
    print("=== PHASE 0 COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
