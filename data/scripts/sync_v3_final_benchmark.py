"""Synchronize the complete Head-to-Head + Lockbox benchmark to `v3_final` (post non-regression gate).

Preserves untouched:
  - `outputs/benchmark_h2h/` (frozen v2 historical baseline)
  - `outputs/benchmark_v3_lockbox/v3_lockbox_results.json` (original pre-revert single-shot log)

Produces:
  - Updated CD4+ `v3_final` parquets (pure calibrated EL + HLA-DM + 100% IgG Tregitope safety)
  - Consolidated `outputs/benchmark_v3_lockbox/v3_final_results.json` (CD8+ v3_final verbatim + CD4+ v3_final synced)
  - Master report `outputs/benchmark_v3_lockbox/head_to_head_v3_final_report.md`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data" / "scripts"))

from run_v3_and_lockbox_benchmark import (  # noqa: E402
    BENCH_DIR,
    LOCKBOX_DIR,
    OUT_V3_DIR,
    RAW_V2_DIR,
    RISK_FLAG_TOKENS,
    V3_MODELS_DIR,
    _predict_stage2_v3,
    _score_tcell_v3_rowwise,
)
from tcell_approach.evaluation.hard_negatives import sample_presentation_matched_hard_negatives  # noqa: E402
from tcell_approach.evaluation.head_to_head import (  # noqa: E402
    compare_reference_vs_competitors,
    evaluate_predictor_summary,
)
from tcell_approach.models import combine_orthogonal_scores  # noqa: E402
from tcell_approach.schemas import TrackType  # noqa: E402
from tcell_approach.tolerance import SelfToleranceIndex, load_real_or_default_self_peptidome  # noqa: E402


def _fmt(val: Any, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return str(val)


def _render_suite_table(summaries: list[dict[str, Any]], paired: list[dict[str, Any]], ref_name: str) -> str:
    p_map = {r["competitor"]: r for r in paired}
    lines = [
        "| Predictor | Cov. | Intra-HLA AUROC | Pooled AUROC | ΔAUPRC | P@20 | macro-AUC₀.₁ | ECE (iso) | Veredicto vs. Ref (Pooled / Intra-HLA) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    ordered = sorted(
        summaries,
        key=lambda x: (x.get("pooled_auroc") if x.get("pooled_auroc") is not None else -1.0),
        reverse=True,
    )
    for s in ordered:
        pred = s["predictor"]
        if pred == ref_name:
            verd = "**Referencia (`v3_final`)**"
        elif pred in p_map:
            r = p_map[pred]
            verd = (
                f"**{r['verdict_pooled_auroc']}** (`Δ={_fmt(r['pooled_auroc_diff'], signed=True)}`, `q={_fmt(r['delong_q_fdr'], 4)}`) / "
                f"{r['verdict_intra_hla_auroc']} (`Δ={_fmt(r['intra_hla_auroc_diff'], signed=True)}`)"
            )
        else:
            verd = "—"
        name_fmt = f"**`{pred}`**" if pred.startswith("tcell_") else f"`{pred}`"
        lines.append(
            f"| {name_fmt} | {s['coverage']:.1%} | {_fmt(s.get('intra_hla_auroc'))} | "
            f"{_fmt(s.get('pooled_auroc'))} | {_fmt(s.get('pooled_delta_auprc'), signed=True)} | "
            f"{_fmt(s.get('p_at_20'), 2)} | {_fmt(s.get('macro_auc_01'))} | {_fmt(s.get('ece_iso_oof'))} | {verd} |"
        )
    return "\n".join(lines)


def _eval_cd4_df(
    df: pd.DataFrame,
    self_index: SelfToleranceIndex,
    s2_cd4: dict[str, Any],
    score_cols: list[str],
    out_parquet: Path,
    include_ortho_paired: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    feat_v3, el = _score_tcell_v3_rowwise(df, TrackType.CD4, self_index)
    df = df.copy()
    df["tcell_stage1_v3"] = pd.to_numeric(feat_v3["tcell_stage1_v3"], errors="coerce")
    df["tcell_stage2_v3"] = _predict_stage2_v3(feat_v3, s2_cd4)
    veto = pd.to_numeric(feat_v3.get("hard_veto_multiplier", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    ext_d = {k: df[k].to_numpy(dtype=float) for k in ("mixmhc2pred21", "tlimmuno2") if k in df.columns}
    df["tcell_v3_ortho"] = combine_orthogonal_scores(
        df["tcell_stage1_v3"].to_numpy(dtype=float), ext_d, hard_veto_multipliers=veto, tcell_weight=0.65
    )
    df.to_parquet(out_parquet, index=False)

    present = [c for c in score_cols if c in df.columns and df[c].notna().sum() >= 6]
    summaries = [evaluate_predictor_summary(df, c) for c in present]
    paired_s1 = compare_reference_vs_competitors(
        df, "tcell_stage1_v3", [c for c in present if c != "tcell_stage1_v3"], n_boot=2000, seed=42
    )
    res: dict[str, Any] = {
        "n_total": int(len(df)),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "n_alleles": int(df["canonical_allele"].nunique()) if "canonical_allele" in df.columns else None,
        "elapsed_s": el,
        "summaries": summaries,
        "paired_vs_v3": paired_s1.to_dict(orient="records"),
    }
    if include_ortho_paired:
        paired_ortho = compare_reference_vs_competitors(
            df, "tcell_v3_ortho", [c for c in present if c != "tcell_v3_ortho"], n_boot=2000, seed=42
        )
        res["paired_vs_v3_ortho"] = paired_ortho.to_dict(orient="records")
    return res, df


def main() -> None:
    orig_path = OUT_V3_DIR / "v3_lockbox_results.json"
    orig = json.loads(orig_path.read_text(encoding="utf-8"))
    manifest = json.loads((LOCKBOX_DIR / "lockbox_manifest.json").read_text(encoding="utf-8"))

    self_index = SelfToleranceIndex(load_real_or_default_self_peptidome())
    s2_cd4 = joblib.load(V3_MODELS_DIR / "cd4_stage2_v3_le2023.joblib")

    # Start from verbatim copy of all verified CD8+ v3_final results
    dev_final: dict[str, Any] = dict(orig["dev_non_regression_suites_1_to_5"])
    lb_final: dict[str, Any] = dict(orig["virgin_lockbox_suite_6"])

    # 1) Sync DEV Suite 1 CD4+ & Suite 4 CD4+ (+ HardNeg)
    dev_cd4_cols = [
        "tcell_stage1_v2", "tcell_stage1_v3", "tcell_stage2_v2", "tcell_stage2_v3",
        "tcell_v3_ortho", "tlimmuno2", "mixmhc2pred21", "netmhciipan43_el", "netmhciipan43_ba",
    ]
    for sname in ("suite1_cd4", "suite4_cd4_multiregime"):
        df = pd.read_parquet(OUT_V3_DIR / f"dev_{sname}_v3.parquet")
        res, df_upd = _eval_cd4_df(
            df, self_index, s2_cd4, dev_cd4_cols, OUT_V3_DIR / f"dev_{sname}_v3_final.parquet"
        )
        dev_final[sname] = res
        sm = {r["predictor"]: r for r in res["summaries"]}
        print(
            f"[DEV {sname:22s}] v3_final S1={sm['tcell_stage1_v3']['intra_hla_auroc']}/{sm['tcell_stage1_v3']['pooled_auroc']} "
            f"| S2={sm['tcell_stage2_v3']['intra_hla_auroc']}/{sm['tcell_stage2_v3']['pooled_auroc']} "
            f"| Ortho={sm['tcell_v3_ortho']['intra_hla_auroc']}/{sm['tcell_v3_ortho']['pooled_auroc']}",
            flush=True,
        )
        if sname == "suite4_cd4_multiregime":
            hn = sample_presentation_matched_hard_negatives(df_upd, neg_per_pos=5, max_rank_el=5.0, seed=42)
            present_hn = [c for c in dev_cd4_cols if c in hn.columns and hn[c].notna().sum() >= 6]
            hn_sum = [evaluate_predictor_summary(hn, c) for c in present_hn]
            hn_pair = compare_reference_vs_competitors(
                hn, "tcell_stage1_v3", [c for c in present_hn if c != "tcell_stage1_v3"], n_boot=2000, seed=42
            )
            dev_final["suite4_cd4_multiregime_hardneg"] = {
                "n_total": int(len(hn)),
                "n_pos": int((hn["label"] == 1).sum()),
                "n_neg": int((hn["label"] == 0).sum()),
                "summaries": hn_sum,
                "paired_vs_v3": hn_pair.to_dict(orient="records"),
            }
            hm = {r["predictor"]: r for r in hn_sum}
            print(
                f"[DEV suite4_cd4_hardneg    ] v3_final S1={hm['tcell_stage1_v3']['intra_hla_auroc']}/{hm['tcell_stage1_v3']['pooled_auroc']} "
                f"| S2={hm['tcell_stage2_v3']['intra_hla_auroc']}/{hm['tcell_stage2_v3']['pooled_auroc']} "
                f"| Ortho={hm['tcell_v3_ortho']['intra_hla_auroc']}/{hm['tcell_v3_ortho']['pooled_auroc']}",
                flush=True,
            )

    # 2) Sync Suite 5 CD4+ Safety
    d5 = pd.read_csv(BENCH_DIR / "suite5_safety_cd4.tsv.gz", sep="\t")
    f5, _ = _score_tcell_v3_rowwise(d5, TrackType.CD4, self_index)
    cases = []
    risk_tp = risk_tot = safe_fp = safe_tot = 0
    for i, r in d5.iterrows():
        truth = int(r["safety_risk_truth"])
        veto = float(f5.loc[i, "hard_veto_multiplier"])
        treg = float(f5.loc[i, "p_treg_risk"])
        sim = float(f5.loc[i, "self_tcr_max_sim"])
        flags = set(str(f5.loc[i, "safety_flags"]).split("|")) if f5.loc[i, "safety_flags"] else set()
        flagged = int(bool(flags & RISK_FLAG_TOKENS) or veto < 0.5 or treg >= 0.55 or sim >= 0.85)
        if truth == 1:
            risk_tot += 1
            risk_tp += flagged
        else:
            safe_tot += 1
            safe_fp += flagged
        cases.append({
            "case_id": str(r["case_id"]),
            "safety_risk_truth": truth,
            "v3_flagged_risk": flagged,
            "hard_veto_multiplier": round(veto, 4),
            "tcell_stage1_v3": round(float(f5.loc[i, "tcell_stage1_v3"]), 4),
            "p_treg_risk": round(treg, 4),
            "self_tcr_max_sim": round(sim, 4),
        })
    dev_final["suite5_safety_v3"]["cd4"] = {
        "n_risk": risk_tot,
        "n_safe": safe_tot,
        "v3_veto_recall": round(risk_tp / max(1, risk_tot), 4),
        "v3_false_safe_rate": round(1.0 - risk_tp / max(1, risk_tot), 4),
        "v3_false_alarm_on_safe": round(safe_fp / max(1, safe_tot), 4),
        "cases": cases,
    }
    print(f"[DEV suite5_safety_cd4     ] recall={risk_tp}/{risk_tot} false_alarm={safe_fp}/{safe_tot}", flush=True)

    # 3) Post-Gate Audit sync on Lockbox 6C CD4+ (explicitly tagged post-gate audit; original blind record preserved!)
    lb6c_cols = [
        "tcell_stage1_v3", "tcell_stage2_v3", "tcell_v3_ortho",
        "v2_tcell_stage1", "v2_tcell_stage2", "v2_tcell_hla_plus_stab",
        "netmhciipan43_el", "netmhciipan43_ba", "mixmhc2pred21", "iedb_cd4_7allele", "tlimmuno2",
    ]
    df6c = pd.read_parquet(OUT_V3_DIR / "lockbox_6c_cd4_virgin_full_scores.parquet")
    res6c, df6c_upd = _eval_cd4_df(
        df6c, self_index, s2_cd4, lb6c_cols, OUT_V3_DIR / "lockbox_6c_cd4_virgin_v3_final.parquet", include_ortho_paired=True
    )
    res6c["audit_tag"] = "POST_GATE_AUDIT_AFTER_DEV_SUITE4_REVERT"
    res6c["paired_vs_v3_stage1"] = res6c.pop("paired_vs_v3")
    lb_final["lockbox_6c_cd4_virgin"] = res6c

    hn6c = sample_presentation_matched_hard_negatives(df6c_upd, neg_per_pos=5, max_rank_el=5.0, seed=42)
    present_hn6c = [c for c in lb6c_cols if c in hn6c.columns and hn6c[c].notna().sum() >= 6]
    hn6c_sum = [evaluate_predictor_summary(hn6c, c) for c in present_hn6c]
    hn6c_pair = compare_reference_vs_competitors(
        hn6c, "tcell_stage1_v3", [c for c in present_hn6c if c != "tcell_stage1_v3"], n_boot=2000, seed=42
    )
    lb_final["lockbox_6c_cd4_virgin_hardneg"] = {
        "audit_tag": "POST_GATE_AUDIT_AFTER_DEV_SUITE4_REVERT",
        "n_total": int(len(hn6c)),
        "n_pos": int((hn6c["label"] == 1).sum()),
        "n_neg": int((hn6c["label"] == 0).sum()),
        "summaries": hn6c_sum,
        "paired_vs_v3_stage1": hn6c_pair.to_dict(orient="records"),
    }
    s6c = {r["predictor"]: r for r in res6c["summaries"]}
    h6c = {r["predictor"]: r for r in hn6c_sum}
    print(
        f"[POST-GATE Lockbox 6C Full ] v3_final S1={s6c['tcell_stage1_v3']['intra_hla_auroc']}/{s6c['tcell_stage1_v3']['pooled_auroc']} "
        f"| S2={s6c['tcell_stage2_v3']['intra_hla_auroc']}/{s6c['tcell_stage2_v3']['pooled_auroc']} "
        f"| Ortho={s6c['tcell_v3_ortho']['intra_hla_auroc']}/{s6c['tcell_v3_ortho']['pooled_auroc']}",
        flush=True,
    )
    print(
        f"[POST-GATE Lockbox 6C HN   ] v3_final S1={h6c['tcell_stage1_v3']['intra_hla_auroc']}/{h6c['tcell_stage1_v3']['pooled_auroc']} "
        f"| S2={h6c['tcell_stage2_v3']['intra_hla_auroc']}/{h6c['tcell_stage2_v3']['pooled_auroc']} "
        f"| Ortho={h6c['tcell_v3_ortho']['intra_hla_auroc']}/{h6c['tcell_v3_ortho']['pooled_auroc']}",
        flush=True,
    )

    # 4) Write consolidated JSON
    final_payload = {
        "version": "v3_final",
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "original_single_shot_timestamp_utc": orig["timestamp_utc"],
        "lockbox_manifest": manifest,
        "gate_notes": (
            "CD8+ metrics are verbatim from the single-shot blind Lockbox run (unchanged in v3_final). "
            "CD4+ metrics reflect the v3_final codebase after enforcing the Dev Suite 4 HardNeg Non-Regression Gate "
            "(reverting 0.28*p_ba blending while preserving 100% IgG Tregitope safety). "
            "Original pre-revert single-shot log remains archived in v3_lockbox_results.json."
        ),
        "dev_non_regression_suites_1_to_5": dev_final,
        "virgin_lockbox_suite_6": lb_final,
    }
    json_out = OUT_V3_DIR / "v3_final_results.json"
    json_out.write_text(json.dumps(final_payload, indent=2, default=str), encoding="utf-8")

    # 5) Render complete master Markdown benchmark report in outputs/benchmark_v3_lockbox/
    md_parts: list[str] = [
        "# Benchmark Maestro `tcell-approach v3_final` vs. `v2` y 10 Predictores SOTA Externos",
        "",
        f"- **Versión auditada:** `v3_final` (actualizado `{final_payload['timestamp_utc']}`)",
        f"- **Sello criptográfico Lockbox Suite 6:** `{manifest['sealed_utc']}` (`1,910` pares `FAR_BAND` inéditos)",
        "- **Trazabilidad preservada:** Línea base congelada `v2` en `outputs/benchmark_h2h/head_to_head_report.md`; disparo ciego pre-reversión en `outputs/benchmark_v3_lockbox/v3_lockbox_results.json`.",
        "- **Pruebas estadísticas:** DeLong pareado exacto (Pooled AUROC) + Cluster-Stratified Paired Bootstrap (`B = 2,000`, Intra-HLA AUROC) + BH-FDR (`WIN`/`LOSS`: `q < 0.05` y `|Δ| ≥ 0.015`).",
        "",
        "---",
        "",
        "## 1. Seguridad Clínica (`Suite 5` — `v3_final`)",
        "",
        "| Track | Riesgos (`n`) | Controles Seguros (`n`) | Recall de Veto | False-Safe Rate | Falsas Alarmas en Seguros |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tk, label in [("cd8", "CD8⁺ (MHC-I)"), ("cd4", "CD4⁺ (MHC-II)")]:
        s5 = dev_final["suite5_safety_v3"][tk]
        md_parts.append(
            f"| **{label}** | {s5['n_risk']} | {s5['n_safe']} | **{s5['v3_veto_recall']:.1%}** | "
            f"**{s5['v3_false_safe_rate']:.1%}** | {s5['v3_false_alarm_on_safe']:.1%} |"
        )

    md_parts.extend(["", "---", "", "## 2. Virgin Lockbox `Suite 6` (`1,910` pares inéditos)", ""])
    lb_specs = [
        ("lockbox_6a_cd8_virgin_2025", "Lockbox `6A` — CD8⁺ Virgin 2025–2026 (Single-Shot Ciego)"),
        ("lockbox_6a_cd8_virgin_2025_hardneg", "Lockbox `6A HardNeg` — CD8⁺ Virgin 2025–2026 (`%Rank_EL ≤ 2 %`, Single-Shot Ciego)"),
        ("lockbox_6b_cd8_double_cold", "Lockbox `6B` — CD8⁺ Double-Cold: 16 Alelos Globales Nunca Vistos (Single-Shot Ciego)"),
        ("lockbox_6b_cd8_double_cold_hardneg", "Lockbox `6B HardNeg` — CD8⁺ Double-Cold (`%Rank_EL ≤ 2 %`, Single-Shot Ciego)"),
        ("lockbox_6c_cd4_virgin", "Lockbox `6C` — CD4⁺ Virgin Double-Cold/Recent `[POST-GATE AUDIT]`"),
        ("lockbox_6c_cd4_virgin_hardneg", "Lockbox `6C HardNeg` — CD4⁺ Virgin (`%Rank_EL ≤ 5 %`) `[POST-GATE AUDIT]`"),
    ]
    for key, title in lb_specs:
        d = lb_final[key]
        md_parts.append(f"### {title} (`n = {d['n_total']}`, `{d.get('n_pos', '?')}+ / {d.get('n_neg', '?')}-`)")
        md_parts.append("")
        md_parts.append(_render_suite_table(d["summaries"], d.get("paired_vs_v3_stage1", []), "tcell_stage1_v3"))
        md_parts.append("")

    md_parts.extend(["---", "", "## 3. Auditoría de No-Regresión `[DEV / NON-REGRESSION]` (`Suites 1–4`)", ""])
    dev_specs = [
        ("suite1_cd8", "DEV `Suite 1 CD8⁺` — Prospectivo Temporal 2024–2026"),
        ("suite1_cd8_hardneg", "DEV `Suite 1 CD8⁺ HardNeg` — Empatado por Presentación (`%Rank_EL ≤ 2 %`)"),
        ("suite3a_manafest", "DEV `Suite 3A` — Neoantígenos Clínicos MANAFEST"),
        ("suite3b_tesla_patients", "DEV `Suite 3B` — Neoantígenos Pacientes TESLA (Intra = Patient-Mean)"),
        ("suite4_cd8_multiregime", "DEV `Suite 4 CD8⁺` — Multi-Régimen (Viral / Cáncer / Bacteriano / Parasitario / Fúngico)"),
        ("suite1_cd4", "DEV `Suite 1 CD4⁺` — Prospectivo Temporal 2024–2026"),
        ("suite4_cd4_multiregime", "DEV `Suite 4 CD4⁺` — Multi-Régimen"),
        ("suite4_cd4_multiregime_hardneg", "DEV `Suite 4 CD4⁺ HardNeg` — Empatado por Presentación (`%Rank_EL ≤ 5 %`)"),
    ]
    for key, title in dev_specs:
        d = dev_final[key]
        md_parts.append(f"### {title} (`n = {d['n_total']}`)")
        md_parts.append("")
        md_parts.append(_render_suite_table(d["summaries"], d.get("paired_vs_v3", []), "tcell_stage1_v3"))
        md_parts.append("")

    report_out = OUT_V3_DIR / "head_to_head_v3_final_report.md"
    report_out.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"\n=== SYNC COMPLETE -> {json_out} & {report_out} ===", flush=True)


if __name__ == "__main__":
    main()
