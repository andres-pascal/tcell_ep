"""CD4+ Cancer Somatic Neoantigen Stratified MT-vs-WT DAI & Tumor Omics / CIITA-HLA-II Escape Gate (v4).

Fixes the complete omission of `wt_peptide`, `wt_rank_el`, `tpm`, `ccf`, `vaf`, and `hla_loh_lost`
in CD4TrackPipeline (Alspach/Schreiber Nature 2019; Ott/Keskin/Sahin Nature trials):
  - Classifies somatic mutations cleanly relative to the 9-mer MHC-II binding core:
      1. `core_anchor_mutation` (P1, P4, P6, P9): scored by MHC-II EL agretopicity log2(wt_rank_el / mt_rank_el)
      2. `core_tcr_mutation` (P2, P3, P5, P7, P8): scored by BLOSUM62/physicochemical TCR-face divergence
         (NEVER penalizes DAI ~ 0 when the WT also binds MHC-II!)
      3. `active_pfr_mutation` (P-2, P-1, P10, P11): moderate TCR-contact + processing escape bonus
      4. `distal_non_core_unmutated` (identical 9-mer core + active PFRs to WT self): penalized as unmutated self!
  - Integrates tumor expression (TPM), clonality (CCF/VAF), and Class II CIITA / HLA-II loss hard veto.
"""

from __future__ import annotations

import math

from tcell_approach.schemas import HLAPrediction, PeptideCandidate
from tcell_approach.tolerance.tcr_masking import extract_cd4_tcr_face, tcr_facing_similarity


def compute_cd4_cancer_dai_and_omics(
    cand: PeptideCandidate,
    hla_pred: HLAPrediction,
) -> dict[str, float | str | bool]:
    """Compute stratified MT-vs-WT CD4+ neoantigen escape score and tumor omics/CIITA gate."""
    pep = cand.peptide.strip().upper()
    wt = cand.wt_peptide.strip().upper() if cand.wt_peptide else ""
    core = (hla_pred.binding_core_9mer or pep[:9]).upper()
    orient = int(hla_pred.orientation)
    c_start = int(hla_pred.core_start_idx)

    has_wt = bool(wt and wt != pep)
    mut_class = "no_wt_context"
    dai_log2 = 0.0
    tcr_div = 0.0
    dai_escape_score = 0.55

    if has_wt:
        # Compute MHC-II EL agretopicity log2(wt_rank_el / mt_rank_el)
        if hla_pred.rank_el is not None and hla_pred.wt_rank_el is not None:
            dai_log2 = math.log2(max(0.05, float(hla_pred.wt_rank_el)) / max(0.05, float(hla_pred.rank_el)))
        elif hla_pred.rank_ba is not None and hla_pred.wt_rank_ba is not None:
            dai_log2 = math.log2(max(0.05, float(hla_pred.wt_rank_ba)) / max(0.05, float(hla_pred.rank_ba)))

        # Locate mutation positions relative to aligned 9-mer core when lengths match (standard SNV SLP)
        if len(wt) == len(pep):
            mut_idxs = [i for i in range(len(pep)) if pep[i] != wt[i]]
            core_end = c_start + 9
            wt_core = wt[c_start:core_end] if (0 <= c_start and core_end <= len(wt)) else wt[:9]
            mt_t5, mt_an, mt_ac = extract_cd4_tcr_face(core, hla_pred.pfr_n, hla_pred.pfr_c, orient)
            wt_pfr_n = wt[:c_start] if c_start > 0 else ""
            wt_pfr_c = wt[core_end:] if core_end < len(wt) else ""
            wt_t5, wt_an, wt_ac = extract_cd4_tcr_face(wt_core, wt_pfr_n, wt_pfr_c, orient)

            tcr_sim = tcr_facing_similarity(mt_t5, wt_t5)
            tcr_div = max(0.0, 1.0 - tcr_sim)

            anchor_pos = {c_start + k for k in (0, 3, 5, 8)}
            tcr_pos = {c_start + k for k in (1, 2, 4, 6, 7)}
            pfr_pos = {c_start - 2, c_start - 1, core_end, core_end + 1}

            in_tcr = any(i in tcr_pos for i in mut_idxs)
            in_anchor = any(i in anchor_pos for i in mut_idxs)
            in_pfr = any(i in pfr_pos for i in mut_idxs)

            if in_tcr and in_anchor:
                mut_class = "core_dual_anchor_tcr"
                dai_sig = 1.0 / (1.0 + math.exp(-0.70 * dai_log2))
                dai_escape_score = min(0.98, 0.55 * (0.45 + 0.55 * tcr_div) + 0.45 * dai_sig)
            elif in_tcr:
                mut_class = "core_tcr_mutation"
                # TCR-facing mutation breaks central tolerance even if WT binds equally well!
                dai_escape_score = min(0.96, 0.58 + 0.42 * min(1.0, tcr_div * 1.6))
            elif in_anchor:
                mut_class = "core_anchor_mutation"
                # Anchor mutation ONLY creates a neoepitope if MT is presented much better than WT (DAI > 0)!
                dai_escape_score = 1.0 / (1.0 + math.exp(-0.85 * (dai_log2 - 0.3)))
            elif in_pfr:
                mut_class = "active_pfr_mutation"
                pfr_changed = (mt_an != wt_an) or (mt_ac != wt_ac)
                dai_escape_score = 0.68 if pfr_changed else 0.48
            else:
                mut_class = "distal_non_core_unmutated"
                # Mutation lies outside core & active PFRs: presented complex is identical to unmutated WT self!
                dai_escape_score = 0.22
        else:
            # Indel / frameshift / fusion neoantigen -> genuinely foreign sequence!
            mut_class = "indel_or_frameshift"
            dai_escape_score = 0.88
            tcr_div = 0.85

    # Tumor Omics & Class II Escape (CIITA / HLA-II LOH / expression / clonality)
    hard_veto_cancer = 1.0
    if cand.hla_loh_lost is True:
        hard_veto_cancer *= 0.05
    if cand.b2m_jak_tap_altered is True:
        # IFN-gamma/JAK/STAT loss impairs CIITA & inducible MHC-II expression in tumor microenvironment
        hard_veto_cancer *= 0.25

    omics_parts: list[float] = []
    if cand.tpm is not None:
        if cand.tpm < 0.5:
            hard_veto_cancer *= 0.20
        omics_parts.append(min(1.0, math.log1p(max(0.0, cand.tpm)) / math.log1p(50.0)))
    if cand.ccf is not None:
        omics_parts.append(min(1.0, max(0.05, float(cand.ccf))))
    elif cand.vaf is not None:
        omics_parts.append(min(1.0, max(0.05, 2.0 * float(cand.vaf))))
    if cand.is_oncogene:
        omics_parts.append(0.92)
    omics_score = float(sum(omics_parts) / len(omics_parts)) if omics_parts else 0.55

    return {
        "cd4_has_wt_context": has_wt,
        "cd4_mut_class": mut_class,
        "cd4_dai_log2": round(max(-6.0, min(6.0, dai_log2)), 4),
        "cd4_wt_tcr_divergence": round(tcr_div, 4),
        "cd4_dai_escape_score": round(min(1.0, max(0.05, dai_escape_score)), 4),
        "cd4_omics_context_score": round(min(1.0, max(0.05, omics_score)), 4),
        "cd4_cancer_hard_veto": round(hard_veto_cancer, 4),
    }
