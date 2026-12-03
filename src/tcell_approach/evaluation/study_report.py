"""Human-readable Markdown & JSON study report generator for inspecting why candidates score high/low."""

from __future__ import annotations

from pathlib import Path

from tcell_approach.schemas import IntegrativePrediction, PortfolioResult, RunManifest, TrackType


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    return "—" if val is None else format(val, fmt)


def generate_study_markdown_report(
    predictions: list[IntegrativePrediction],
    manifest: RunManifest,
    portfolio: PortfolioResult | None = None,
    top_k: int = 15,
    output_path: str | Path | None = None,
) -> str:
    """Render an auditable scientific study report exposing per-axis mechanisms, memory fate, flags, and equity."""
    ok_preds = sorted([p for p in predictions if p.status == "OK"], key=lambda x: x.p_pop_response, reverse=True)
    flagged_non_ok = [p for p in predictions if p.status != "OK"]
    is_dual = manifest.track.value == "dual"
    has_memory = any(p.memory_fate is not None for p in ok_preds)

    lines: list[str] = [
        f"# Immunobioinformatics Study Report — Track `{manifest.track.value.upper()}` / Regime `{manifest.regime.value}`",
        "",
        f"- **Run ID:** `{manifest.run_id}`",
        f"- **Timestamp (UTC):** `{manifest.timestamp_utc}`",
        f"- **Package version:** `{manifest.package_version}` | **Engine:** `{manifest.engine_version}` | **IMGT/HLA:** `{manifest.imgt_hla_version}`",
        f"- **Candidates evaluated:** {len(predictions)} (valid: {len(ok_preds)}, excluded/unsupported: {len(flagged_non_ok)})",
        "",
        "## 1. Population Coverage & Equity (Regional sPC90 — HLAEquity)",
        "",
    ]

    if is_dual and portfolio is not None and portfolio.regional_spc90_co_licensed:
        lines.extend([
            "| Macro-region | sPC90 CD8⁺ (Class I) | sPC90 CD4⁺ (Class II) | sPC90 Co-Licensed (I ∧ II) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for reg, co_cov in portfolio.regional_spc90_co_licensed.items():
            c8 = (portfolio.regional_spc90_cd8 or {}).get(reg, 0.0)
            c4 = (portfolio.regional_spc90_cd4 or {}).get(reg, 0.0)
            lines.append(f"| `{reg}` | {c8:.1%} | {c4:.1%} | **{co_cov:.1%}** |")
    else:
        lines.extend([
            "| Macro-region | Estimated coverage (sPC90) |",
            "| :--- | :---: |",
        ])
        for reg, cov in manifest.regional_spc90.items():
            lines.append(f"| `{reg}` | {cov:.1%} |")

    lines.extend(["", f"## 2. Top {min(top_k, len(ok_preds))} Candidates (Calibrated Probability + Uncertainty Bounds)"])
    lines.append("")

    if manifest.track.value == "cd8":
        lines.append(
            "| Peptide | HLA Allele | Tier | P(Pres) | p_pop [Heuristic Band] | σ²_aleat | u_epist | Nearest Self (TCR sim / scRNA p99) | Key Flags |"
        )
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |")
        for p in ok_preds[:top_k]:
            self_info = (
                f"`{p.nearest_self_gene}` ({p.nearest_self_tcr_similarity:.2f} / p99={p.nearest_self_scrna_p99_critical:.0f})"
                if p.nearest_self_gene
                else "none"
            )
            short_flags = ", ".join(p.diagnostic_flags[:4])
            lines.append(
                f"| `{p.peptide}` | `{p.canonical_allele}` | `{p.allele_evidence_tier.value}` | "
                f"{p.p_presentation:.2f} | **{p.p_pop_response:.3f}** [{p.p_pop_low:.2f}–{p.p_pop_high:.2f}] | "
                f"{p.aleatoric_variance:.3f} | {p.epistemic_uncertainty:.2f} | {self_info} | `{short_flags}` |"
            )
    elif manifest.track.value == "cd4":
        lines.append(
            "| Peptide | HLA Allele | P(Pres) | p_pop (Teff) | P(Treg) | P(Tfh–B) | Janus Degeneracy | Key Flags |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for p in ok_preds[:top_k]:
            short_flags = ", ".join(p.diagnostic_flags[:4])
            lines.append(
                f"| `{p.peptide}` | `{p.canonical_allele}` | {p.p_presentation:.2f} | "
                f"**{p.p_teff or 0.0:.3f}** | {p.p_treg_risk or 0.0:.2f} | {p.p_tfh_b_help or 0.0:.2f} | "
                f"{p.janus_tcr_degeneracy} | `{short_flags}` |"
            )
    else:
        lines.append(
            "| Track | Protein | Peptide | HLA Allele | P(Pres) | p_pop | P(Treg) | P(Durable Mem) | CD4→CD8 Licensing | Dominant Fate |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for p in ok_preds[:top_k]:
            mf = p.memory_fate
            lines.append(
                f"| `{p.track.value.upper()}` | `{p.source_protein_id}` | `{p.peptide}` | `{p.canonical_allele}` | "
                f"{p.p_presentation:.2f} | **{p.p_pop_response:.3f}** | {_fmt_opt(p.p_treg_risk)} | "
                f"**{_fmt_opt(mf.p_pop_durable_memory if mf else None)}** | "
                f"{_fmt_opt(mf.cd4_help_licensing_score if mf else None)} | "
                f"`{mf.dominant_memory_fate if mf else 'n/a'}` |"
            )

    if has_memory:
        mem_ranked = sorted(
            [p for p in ok_preds if p.memory_fate is not None],
            key=lambda x: x.memory_fate.p_pop_durable_memory if x.memory_fate else 0.0,
            reverse=True,
        )
        lines.extend([
            "",
            "## 2B. Orthogonal Step-3 — Heuristic Post-Activation Memory Fate & cDC1 Co-Licensing",
            "",
            r"| Track | Peptide | Allele | P(Mem\|Act) | P(Mem Pop) | T_CM/T_SCM | T_RM (c20S Vis) | T_EM/Infl | T_FH Mem | T_PEX / T_EX | Memory Flags |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for p in mem_ranked[: min(top_k, len(mem_ranked))]:
            mf = p.memory_fate
            assert mf is not None
            trm_s = f"{_fmt_opt(mf.p_trm_potential)} ({mf.p_trm_constitutive_visibility:.2f})"
            tpex_tex = f"{_fmt_opt(mf.p_tpex_stem_potential)} / {_fmt_opt(mf.p_exhaustion_risk)}"
            mflags = ", ".join(mf.memory_diagnostic_flags[:3])
            lines.append(
                f"| `{p.track.value.upper()}` | `{p.peptide}` | `{p.canonical_allele}` | "
                f"{mf.p_memory_durable:.2f} | **{mf.p_pop_durable_memory:.2f}** | {mf.p_tcm_tscm:.2f} | "
                f"{trm_s} | {mf.p_tem_inflation:.2f} | {_fmt_opt(mf.p_tfh_memory)} | {tpex_tex} | `{mflags}` |"
            )

    if ok_preds:
        lines.extend(["", "## 3. Mechanistic Axis Decomposition (Top 3 Candidates)", ""])
        for p in ok_preds[:3]:
            axes_str = ", ".join(f"`{k}`: {v:+.3f}" for k, v in p.axis_contributions.items())
            extra_3d = ""
            if "pmhc_3d_tcr_sasa" in p.features:
                anm_txt = (
                    f", `ANM_Z_catch={p.features['pmhc_3d_anm_z_catch']:.3f}`"
                    if "pmhc_3d_anm_z_catch" in p.features
                    else ""
                )
                extra_3d = (
                    f" | **3D PANDORA/Modeller:** `TCR_SASA={p.features['pmhc_3d_tcr_sasa']:.1f} Å²`, "
                    f"`GNM_catch_bond_proxy={p.features['pmhc_3d_catch_bond_proxy']:.3f}`{anm_txt}"
                )
            lines.append(f"- **`{p.peptide}` ({p.canonical_allele})**: {axes_str}{extra_3d}")

    if portfolio is not None and portfolio.selected_candidates:
        n_sel8 = sum(1 for c in portfolio.selected_candidates if c.track == TrackType.CD8)
        n_sel4 = sum(1 for c in portfolio.selected_candidates if c.track == TrackType.CD4)
        lines.extend([
            "",
            f"## 4. Multi-Epitope Optimized Portfolio (Objective: `{portfolio.portfolio_objective}`)",
            "",
            f"- **Selected epitopes:** {len(portfolio.selected_candidates)} (CD8⁺: {n_sel8}, CD4⁺: {n_sel4})",
            f"- **Expected active epitopes per individual:** {portfolio.expected_active_count:.2f}",
            f"- **Exact probability P(≥ {portfolio.k_target} active):** **{portfolio.prob_at_least_k_active:.1%}**",
        ])
        if portfolio.expected_durable_memory_count is not None:
            lines.append(
                f"- **Expected durable-memory epitopes:** {portfolio.expected_durable_memory_count:.2f} "
                f"(P(≥ {portfolio.k_target} durable memory): **{(portfolio.prob_at_least_k_durable_memory or 0.0):.1%}**)"
            )
        if portfolio.co_licensed_cd8_fraction is not None and n_sel8 > 0:
            lines.append(f"- **CD4⁺-licensed CD8⁺ fraction in portfolio:** **{portfolio.co_licensed_cd8_fraction:.1%}**")
        lines.extend([
            f"- **Unique HLA alleles:** {', '.join(portfolio.unique_alleles)}",
            f"- **Unique source proteins:** {', '.join(portfolio.unique_proteins)}",
            f"- **Maximum Treg risk in portfolio:** {portfolio.max_treg_risk:.2f}",
        ])
        if portfolio.optimized_concatenation:
            lines.append(
                f"- **Anti-junctional T-string (junctional neoepitope cost = {portfolio.junctional_neoepitope_score:.3f}):** "
                f"`{portfolio.optimized_concatenation}`"
            )

    if flagged_non_ok:
        lines.extend(["", "## 5. Excluded or Unsupported Candidates (Zero Silent Drops)", ""])
        for p in flagged_non_ok[:20]:
            lines.append(f"- `{p.peptide}` (`{p.canonical_allele}`): status **`{p.status}`**")

    md = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
    return md
