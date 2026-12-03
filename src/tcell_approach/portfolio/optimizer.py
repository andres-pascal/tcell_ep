"""Multi-epitope portfolio optimizer maximizing P(>= k active epitopes) with HLA & protein diversity.

Directly addresses the stochastic repertoire ceiling: instead of naively picking the top-1 single
peptide, optimizes a resilient portfolio balancing HLA diversity (anti-HLA-LOH & regional sPC90
equity), source protein diversity (anti-immunodomination / escape), and zero Tregitopes.
"""

from __future__ import annotations

from tcell_approach.provenance import compute_dual_regional_spc90, compute_regional_spc90
from tcell_approach.schemas import DiagnosticFlag, IntegrativePrediction, PortfolioResult, TrackType
from tcell_approach.tolerance.tcr_masking import extract_cd4_tcr_face, tcr_facing_similarity
from tcell_approach.tracks.dual_engine import (
    compute_cd4_bystander_treg_suppression,
    compute_cd4_helper_potency,
)


def _extract_portfolio_tcr_face(pred: IntegrativePrediction) -> str:
    pep = pred.peptide.strip().upper()
    if pred.track == TrackType.CD4 and len(pep) >= 9:
        c_start = int(pred.features.get("core_start_idx", 0))
        c_start = max(0, min(len(pep) - 9, c_start))
        t5, _, _ = extract_cd4_tcr_face(pep[c_start : c_start + 9])
        return t5
    return pep[3 : max(4, len(pep) - 1)] if len(pep) >= 6 else pep


def poisson_binomial_at_least_k(probs: list[float], k: int) -> float:
    """Exact probability P(sum_i Bern(p_i) >= k) via O(n^2) dynamic programming on CPU."""
    if k <= 0:
        return 1.0
    if not probs or k > len(probs):
        return 0.0
    dp = [0.0] * (len(probs) + 1)
    dp[0] = 1.0
    for p in probs:
        p_c = min(1.0, max(0.0, p))
        for j in range(len(probs), 0, -1):
            dp[j] = dp[j] * (1.0 - p_c) + dp[j - 1] * p_c
        dp[0] *= 1.0 - p_c
    return round(float(sum(dp[k:])), 4)


def optimize_epitope_portfolio(
    predictions: list[IntegrativePrediction],
    portfolio_size: int = 10,
    k_target: int = 2,
    max_treg_risk: float = 0.45,
    exclude_abstain_ood: bool = False,
    veto_critical_self_cross_reactivity: bool = True,
    veto_autoimmune_tra_threshold: float = 0.65,
    allele_diversity_weight: float = 0.15,
    protein_diversity_weight: float = 0.12,
    equity_weight: float = 0.15,
    clonal_overlap_penalty: float = 0.18,
    hyperconserved_decoy_penalty: float = 0.10,
) -> PortfolioResult:
    """Greedily select a resilient multi-epitope portfolio maximizing marginal P(>=k) + diversity + equity.

    Evolutionary v4 upgrades:
    - Excludes vital-organ autoimmune TRA hazards (p_autoimmune_safety_risk >= threshold).
    - Discounts TCR-5 clonal overlap against already-selected epitopes to recruit orthogonal T-cell clones.
    - Gently penalizes hyperconserved pathogen decoys (e.g. Mtb Comas 2010) in vaccine portfolio triage.
    """
    pool = [
        p
        for p in predictions
        if p.status == "OK"
        and (p.p_treg_risk is None or p.p_treg_risk <= max_treg_risk)
        and (p.p_autoimmune_safety_risk is None or p.p_autoimmune_safety_risk < veto_autoimmune_tra_threshold)
        and (not exclude_abstain_ood or not p.abstain_ood)
        and not (
            veto_critical_self_cross_reactivity
            and (p.nearest_self_tcr_similarity or 0.0) >= 0.90
            and (p.nearest_self_scrna_p99_critical or 0.0) >= 10.0
        )
    ]

    selected: list[IntegrativePrediction] = []
    used_peptides: set[str] = set()
    used_alleles: set[str] = set()
    used_proteins: set[str] = set()
    selected_tcr_faces: list[str] = []

    while len(selected) < portfolio_size and pool:
        best_cand: IntegrativePrediction | None = None
        best_gain = -1e9
        cur_probs = [s.p_pop_response for s in selected]
        cur_prob_k = poisson_binomial_at_least_k(cur_probs, k_target)
        cur_eq = sum(compute_regional_spc90(list(used_alleles)).values()) / 5.0 if used_alleles else 0.0

        for cand in pool:
            if cand.peptide in used_peptides:
                continue
            new_prob_k = poisson_binomial_at_least_k(cur_probs + [cand.p_pop_response], k_target)
            prob_gain = (new_prob_k - cur_prob_k) + 0.35 * cand.p_pop_response
            allele_bonus = allele_diversity_weight if cand.canonical_allele not in used_alleles else 0.0
            prot_bonus = protein_diversity_weight if cand.source_protein_id not in used_proteins else 0.0
            new_eq = sum(compute_regional_spc90(list(used_alleles | {cand.canonical_allele})).values()) / 5.0
            eq_bonus = equity_weight * max(0.0, new_eq - cur_eq)
            treg_pen = 0.25 * (cand.p_treg_risk or 0.0)
            epist_pen = 0.25 * cand.epistemic_uncertainty + (0.15 if cand.abstain_ood else 0.0)

            overlap_pen = 0.0
            if clonal_overlap_penalty > 0.0 and selected_tcr_faces:
                c_face = _extract_portfolio_tcr_face(cand)
                max_sim = max(
                    (tcr_facing_similarity(c_face, sf) for sf in selected_tcr_faces if len(c_face) == len(sf)),
                    default=0.0,
                )
                if max_sim >= 0.78:
                    overlap_pen = clonal_overlap_penalty * ((max_sim - 0.78) / 0.22)

            decoy_pen = (
                hyperconserved_decoy_penalty
                if DiagnosticFlag.FLAG_HYPERCONSERVED_DECOY_RISK.value in cand.diagnostic_flags
                else 0.0
            )
            total_gain = prob_gain + allele_bonus + prot_bonus + eq_bonus - treg_pen - epist_pen - overlap_pen - decoy_pen
            if total_gain > best_gain:
                best_gain = total_gain
                best_cand = cand

        if best_cand is None:
            break
        selected.append(best_cand)
        used_peptides.add(best_cand.peptide)
        used_alleles.add(best_cand.canonical_allele)
        used_proteins.add(best_cand.source_protein_id)
        selected_tcr_faces.append(_extract_portfolio_tcr_face(best_cand))
        pool = [c for c in pool if c.peptide != best_cand.peptide]

    sel_probs = [s.p_pop_response for s in selected]
    return PortfolioResult(
        selected_candidates=selected,
        expected_active_count=round(sum(sel_probs), 4),
        prob_at_least_k_active=poisson_binomial_at_least_k(sel_probs, k_target),
        k_target=k_target,
        unique_alleles=sorted(used_alleles),
        unique_proteins=sorted(used_proteins),
        regional_spc90=compute_regional_spc90(sorted(used_alleles)),
        max_treg_risk=max((s.p_treg_risk or 0.0 for s in selected), default=0.0),
    )


def _pred_link_group(pred: IntegrativePrediction) -> str | None:
    if pred.memory_fate is not None and pred.memory_fate.linked_antigen_group_id:
        return pred.memory_fate.linked_antigen_group_id
    pid = str(pred.source_protein_id or "").strip()
    if pid and pid.lower() not in {"unknown", "none", "na", "nan", "null"}:
        return pid
    return None


def _objective_score(pred: IntegrativePrediction, objective: str) -> float:
    mf = pred.memory_fate
    if objective == "memory_durable" and mf is not None:
        return float(mf.p_pop_durable_memory)
    if objective == "trm_mucosal" and mf is not None:
        trm = mf.p_trm_potential if mf.p_trm_potential is not None else mf.p_trm_constitutive_visibility
        return float(pred.p_pop_response) * float(trm)
    if objective == "tumor_tpex" and mf is not None:
        tpex = mf.p_tpex_stem_potential if mf.p_tpex_stem_potential is not None else mf.p_memory_durable
        return float(pred.p_pop_response) * float(tpex)
    return float(pred.p_pop_response)


def _portfolio_group_licensing(selected_cd4: list[IntegrativePrediction]) -> dict[str, float]:
    by_g: dict[str, list[IntegrativePrediction]] = {}
    for p in selected_cd4:
        g = _pred_link_group(p)
        if g is not None:
            by_g.setdefault(g, []).append(p)
    lic: dict[str, float] = {}
    for g, items in by_g.items():
        prod_no = 1.0
        for it in items:
            prod_no *= max(0.0, 1.0 - 0.85 * compute_cd4_helper_potency(it))
        h_pool = 1.0 - prod_no
        t_supp = max((compute_cd4_bystander_treg_suppression(it) for it in items), default=0.0)
        lic[g] = min(1.0, max(0.0, h_pool * (1.0 - 0.65 * t_supp)))
    return lic


def optimize_dual_memory_portfolio(
    cd8_predictions: list[IntegrativePrediction],
    cd4_predictions: list[IntegrativePrediction],
    portfolio_size: int = 12,
    k_target: int = 2,
    portfolio_objective: str = "memory_durable",
    min_cd4_helpers: int = 2,
    min_cd8_ctls: int = 2,
    max_treg_risk: float = 0.45,
    exclude_abstain_ood: bool = False,
    veto_critical_self_cross_reactivity: bool = True,
    veto_autoimmune_tra_threshold: float = 0.65,
    allele_diversity_weight: float = 0.14,
    protein_diversity_weight: float = 0.10,
    equity_weight: float = 0.18,
    co_licensing_weight: float = 0.22,
    clonal_overlap_penalty: float = 0.18,
    hyperconserved_decoy_penalty: float = 0.10,
) -> PortfolioResult:
    """Dual-track (CD8+ + CD4+) portfolio optimizer with dynamic cDC1 co-licensing & co-licensed regional sPC90.

    Optimizes P(>=k) under the requested `portfolio_objective` (`acute`, `memory_durable`, `trm_mucosal`,
    or `tumor_tpex`), explicitly rewarding antigen-matched CD4+ <-> CD8+ co-licensing inside the selected
    vaccine construct and measuring macro-regional Class-I-AND-Class-II co-licensed sPC90 equity.
    """
    def _filter(preds: list[IntegrativePrediction]) -> list[IntegrativePrediction]:
        return [
            p
            for p in preds
            if p.status == "OK"
            and (p.p_treg_risk is None or p.p_treg_risk <= max_treg_risk)
            and (p.p_autoimmune_safety_risk is None or p.p_autoimmune_safety_risk < veto_autoimmune_tra_threshold)
            and (not exclude_abstain_ood or not p.abstain_ood)
            and not (
                veto_critical_self_cross_reactivity
                and (p.nearest_self_tcr_similarity or 0.0) >= 0.90
                and (p.nearest_self_scrna_p99_critical or 0.0) >= 10.0
            )
        ]

    pool = [*_filter(cd8_predictions), *_filter(cd4_predictions)]
    selected: list[IntegrativePrediction] = []
    used_peptides: set[str] = set()
    used_alleles_cd8: set[str] = set()
    used_alleles_cd4: set[str] = set()
    used_proteins: set[str] = set()
    selected_tcr_faces: list[str] = []

    def _dual_equity_scalar(a8: set[str], a4: set[str]) -> float:
        d = compute_dual_regional_spc90(list(a8), list(a4))
        if a8 and a4:
            return sum(d["co_licensed"].values()) / 5.0
        # Before both tracks are represented, value marginal Class-I or Class-II regional reach
        return 0.5 * (sum(d["cd8"].values()) / 5.0 + sum(d["cd4"].values()) / 5.0)

    while len(selected) < portfolio_size and pool:
        sel_cd8 = [s for s in selected if s.track == TrackType.CD8]
        sel_cd4 = [s for s in selected if s.track == TrackType.CD4]
        slots_left = portfolio_size - len(selected)
        need_cd4 = max(0, min_cd4_helpers - len(sel_cd4))
        need_cd8 = max(0, min_cd8_ctls - len(sel_cd8))

        avail_cd4 = [c for c in pool if c.track == TrackType.CD4 and c.peptide not in used_peptides]
        avail_cd8 = [c for c in pool if c.track == TrackType.CD8 and c.peptide not in used_peptides]

        # Protect minimum helper & CTL quotas when slots tighten
        if need_cd4 > 0 and avail_cd4 and slots_left <= need_cd4 + need_cd8 and need_cd4 >= need_cd8:
            step_pool = avail_cd4
        elif need_cd8 > 0 and avail_cd8 and slots_left <= need_cd4 + need_cd8:
            step_pool = avail_cd8
        else:
            step_pool = [c for c in pool if c.peptide not in used_peptides]

        if not step_pool:
            break

        cur_scores = [_objective_score(s, portfolio_objective) for s in selected]
        cur_prob_k = poisson_binomial_at_least_k(cur_scores, k_target)
        cur_eq = _dual_equity_scalar(used_alleles_cd8, used_alleles_cd4)
        cur_lic = _portfolio_group_licensing(sel_cd4)

        # Precompute groups that have unselected high-value CD8+ candidates (to incentivize picking matching CD4+ early)
        unselected_cd8_groups = {
            _pred_link_group(c)
            for c in avail_cd8
            if _pred_link_group(c) is not None and _objective_score(c, portfolio_objective) >= 0.15
        }
        selected_unhelped_cd8_groups = {
            _pred_link_group(s)
            for s in sel_cd8
            if _pred_link_group(s) is not None and cur_lic.get(_pred_link_group(s) or "", 0.0) < 0.40
        }

        best_cand: IntegrativePrediction | None = None
        best_gain = -1e9
        for cand in step_pool:
            sc = _objective_score(cand, portfolio_objective)
            new_prob_k = poisson_binomial_at_least_k(cur_scores + [sc], k_target)
            prob_gain = (new_prob_k - cur_prob_k) + 0.35 * sc

            cand_a8 = used_alleles_cd8 | ({cand.canonical_allele} if cand.track == TrackType.CD8 else set())
            cand_a4 = used_alleles_cd4 | ({cand.canonical_allele} if cand.track == TrackType.CD4 else set())
            is_new_allele = (
                cand.canonical_allele not in used_alleles_cd8
                if cand.track == TrackType.CD8
                else cand.canonical_allele not in used_alleles_cd4
            )
            allele_bonus = allele_diversity_weight if is_new_allele else 0.0
            prot_bonus = protein_diversity_weight if cand.source_protein_id not in used_proteins else 0.0
            new_eq = _dual_equity_scalar(cand_a8, cand_a4)
            eq_bonus = equity_weight * max(0.0, new_eq - cur_eq)

            # Dynamic cDC1 co-licensing bonus inside the vaccine portfolio!
            g = _pred_link_group(cand)
            co_lic_bonus = 0.0
            if g is not None:
                if cand.track == TrackType.CD8:
                    g_lic = cur_lic.get(g, 0.0)
                    if g_lic > 0.15:
                        co_lic_bonus = co_licensing_weight * g_lic
                else:
                    h_pot = compute_cd4_helper_potency(cand)
                    if g in selected_unhelped_cd8_groups:
                        # High priority: rescue already-selected unhelped CD8+ CTLs on this antigen!
                        co_lic_bonus = co_licensing_weight * 1.25 * h_pot
                    elif g in unselected_cd8_groups and cur_lic.get(g, 0.0) < 0.35:
                        co_lic_bonus = co_licensing_weight * 0.65 * h_pot

            treg_pen = 0.25 * (cand.p_treg_risk or 0.0)
            epist_pen = 0.22 * cand.epistemic_uncertainty + (0.15 if cand.abstain_ood else 0.0)

            overlap_pen = 0.0
            if clonal_overlap_penalty > 0.0 and selected_tcr_faces:
                c_face = _extract_portfolio_tcr_face(cand)
                max_sim = max(
                    (tcr_facing_similarity(c_face, sf) for sf in selected_tcr_faces if len(c_face) == len(sf)),
                    default=0.0,
                )
                if max_sim >= 0.78:
                    overlap_pen = clonal_overlap_penalty * ((max_sim - 0.78) / 0.22)

            decoy_pen = (
                hyperconserved_decoy_penalty
                if DiagnosticFlag.FLAG_HYPERCONSERVED_DECOY_RISK.value in cand.diagnostic_flags
                else 0.0
            )
            total_gain = (
                prob_gain
                + allele_bonus
                + prot_bonus
                + eq_bonus
                + co_lic_bonus
                - treg_pen
                - epist_pen
                - overlap_pen
                - decoy_pen
            )
            if total_gain > best_gain:
                best_gain = total_gain
                best_cand = cand

        if best_cand is None:
            break
        selected.append(best_cand)
        used_peptides.add(best_cand.peptide)
        if best_cand.track == TrackType.CD8:
            used_alleles_cd8.add(best_cand.canonical_allele)
        else:
            used_alleles_cd4.add(best_cand.canonical_allele)
        used_proteins.add(best_cand.source_protein_id)
        selected_tcr_faces.append(_extract_portfolio_tcr_face(best_cand))
        pool = [c for c in pool if c.peptide != best_cand.peptide]

    sel_cd8 = [s for s in selected if s.track == TrackType.CD8]
    sel_cd4 = [s for s in selected if s.track == TrackType.CD4]
    sel_probs = [s.p_pop_response for s in selected]
    has_mem = any(s.memory_fate is not None for s in selected)
    mem_probs = [
        (s.memory_fate.p_pop_durable_memory if s.memory_fate is not None else s.p_pop_response)
        for s in selected
    ]
    final_lic = _portfolio_group_licensing(sel_cd4)
    if sel_cd8:
        co_lic_cd8 = sum(
            1
            for s in sel_cd8
            if _pred_link_group(s) is not None and final_lic.get(_pred_link_group(s) or "", 0.0) >= 0.20
        )
        co_lic_frac = round(co_lic_cd8 / len(sel_cd8), 4)
    else:
        co_lic_frac = 0.0

    dual_spc90 = compute_dual_regional_spc90(sorted(used_alleles_cd8), sorted(used_alleles_cd4))
    all_alleles = sorted(used_alleles_cd8 | used_alleles_cd4)
    return PortfolioResult(
        selected_candidates=selected,
        expected_active_count=round(sum(sel_probs), 4),
        prob_at_least_k_active=poisson_binomial_at_least_k(sel_probs, k_target),
        k_target=k_target,
        unique_alleles=all_alleles,
        unique_proteins=sorted(used_proteins),
        regional_spc90=dual_spc90["co_licensed"] if (used_alleles_cd8 and used_alleles_cd4) else compute_regional_spc90(all_alleles),
        max_treg_risk=max((s.p_treg_risk or 0.0 for s in selected), default=0.0),
        portfolio_objective=portfolio_objective,
        expected_durable_memory_count=round(sum(mem_probs), 4) if has_mem else None,
        prob_at_least_k_durable_memory=poisson_binomial_at_least_k(mem_probs, k_target) if has_mem else None,
        co_licensed_cd8_fraction=co_lic_frac,
        regional_spc90_cd8=dual_spc90["cd8"],
        regional_spc90_cd4=dual_spc90["cd4"],
        regional_spc90_co_licensed=dual_spc90["co_licensed"],
    )
