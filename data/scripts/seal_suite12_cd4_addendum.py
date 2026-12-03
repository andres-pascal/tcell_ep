"""Add Virgin 12B (4-digit Foreign CD4+) & 12C (PBMC Foreign CD4+) to Lockbox Suite 12 (PRE-v7.1 CODE!)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

from seal_lockbox_suite12_v7_1 import (  # noqa: E402
    LOCKBOX_V71,
    _aggregate_rows,
    _archive_frozen_baselines,
    _cd4_is_excluded,
    _collect_all_prior_peptides,
    _fetch_paginated,
    _keep_twoclass_studies,
    _sha256,
)
from tcell_approach.adapters import BigMHCELGPUExtractor, build_configured_adapters  # noqa: E402
from tcell_approach.schemas import TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    _, prior_cd4_7 = _collect_all_prior_peptides()
    print(f"CD4 7-mer exclusion pool: {len(prior_cd4_7):,}", flush=True)

    # Fresh 2023-2026 + deep unseen 2010-2023 pages for Class II 4-digit & untyped PBMC
    raw_12b = (
        _fetch_paginated(
            "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2022&reference__date=lte.2026",
            order="assay_id.desc",
            pages=[0, 1500, 3000, 4500, 6000],
        )
        + _fetch_paginated(
            "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2008&reference__date=lte.2015",
            order="assay_id.asc",
            pages=[0, 1500, 3000, 4500, 6000, 7500],
        )
        + _fetch_paginated(
            "mhc_restriction__class=eq.II&mhc_restriction__name=like.*:*&reference__date=gte.2016&reference__date=lte.2021",
            order="assay_id.desc",
            pages=[0, 1500, 3000, 4500],
        )
    )
    df12b_all = _aggregate_rows(raw_12b, "cd4", require_4digit=True, require_direct_exvivo=False, min_year=2008, max_year=2026, regime_filter="foreign_only")
    if not df12b_all.empty:
        df12b_all = df12b_all[~df12b_all["peptide"].map(lambda p: _cd4_is_excluded(p, prior_cd4_7))].copy()
        df12b = _keep_twoclass_studies(df12b_all, min_per_class=1).drop_duplicates(subset=["peptide", "canonical_allele"]).reset_index(drop=True)
        df12b = _keep_twoclass_studies(df12b, min_per_class=1)
        if len(df12b) > 350:
            df12b = df12b.groupby("pubmed_id", group_keys=False).head(100).reset_index(drop=True)
    else:
        df12b = pd.DataFrame()

    for p in df12b.get("peptide", []):
        pu = str(p)
        for i in range(len(pu) - 6):
            prior_cd4_7.add(pu[i : i + 7])

    raw_12c = (
        _fetch_paginated(
            "mhc_restriction__class=eq.II&mhc_restriction__name=not.like.*:*&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2008&reference__date=lte.2016",
            order="assay_id.asc",
            pages=[0, 1500, 3000, 4500, 6000, 7500],
        )
        + _fetch_paginated(
            "mhc_restriction__class=eq.II&mhc_restriction__name=not.like.*:*&effector_cell__culture_condition=eq.Direct%20Ex%20Vivo&reference__date=gte.2017&reference__date=lte.2022",
            order="assay_id.desc",
            pages=[0, 1500, 3000, 4500, 6000],
        )
    )
    df12c_all = _aggregate_rows(raw_12c, "cd4", require_4digit=False, require_direct_exvivo=True, min_year=2008, max_year=2026, regime_filter="foreign_only")
    if not df12c_all.empty:
        df12c_all = df12c_all[~df12c_all["peptide"].map(lambda p: _cd4_is_excluded(p, prior_cd4_7))].copy()
        df12c = _keep_twoclass_studies(df12c_all, min_per_class=2).drop_duplicates(subset=["peptide"]).reset_index(drop=True)
        df12c = _keep_twoclass_studies(df12c, min_per_class=2)
        if len(df12c) > 450:
            df12c = df12c.groupby("pubmed_id", group_keys=False).head(70).reset_index(drop=True)
    else:
        df12c = pd.DataFrame()

    man_p = LOCKBOX_V71 / "lockbox_v7_1_suite12_manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    adapters8, _ = build_configured_adapters(TrackType.CD8)
    adapters4, _ = build_configured_adapters(TrackType.CD4)
    self_index = SelfToleranceIndex(entries=load_real_or_default_self_peptidome(None))
    ext_gpu = BigMHCELGPUExtractor()

    for cname, cdf, is_prom in [
        ("lockbox_12b_cd4_foreign_twoclass", df12b, False),
        ("lockbox_12c_cd4_pbmc_foreign_twoclass", df12c, True),
    ]:
        if cdf.empty:
            print(f"  [WARN] {cname}: 0 virgin rows!", flush=True)
            continue
        fp = LOCKBOX_V71 / f"{cname}.tsv.gz"
        cdf.to_csv(fp, sep="\t", index=False, compression="gzip")
        sha = _sha256(fp)
        manifest["cohorts"][cname] = {
            "file": fp.name,
            "track": "cd4",
            "promiscuous": is_prom,
            "sha256": sha,
            "n_total": int(len(cdf)),
            "n_pos": int((cdf["label"] == 1).sum()),
            "n_neg": int((cdf["label"] == 0).sum()),
            "n_studies": int(cdf["pubmed_id"].nunique()),
            "n_alleles": int(cdf["canonical_allele"].nunique()),
            "regimes": sorted(set(cdf["regime"].astype(str).tolist())),
        }
        print(
            f"  [SEALED] {cname}: n={len(cdf)} ({int((cdf['label']==1).sum())}+ / {int((cdf['label']==0).sum())}-), "
            f"studies={cdf['pubmed_id'].nunique()}, alleles={cdf['canonical_allele'].nunique()}, sha256={sha[:12]}...",
            flush=True,
        )
        _archive_frozen_baselines(cname, cdf, "cd4", is_prom, adapters8, adapters4, self_index, ext_gpu)

    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Updated Suite 12 manifest in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
