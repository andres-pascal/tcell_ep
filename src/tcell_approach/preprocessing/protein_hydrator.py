"""Full-Protein Context Hydrator & Within-Antigen Boltzmann Presentation Competition (`v6.0`).

Restores missing native N/C proteolytic flanking sequences (`flank_n`, `flank_c`), wild-type counterparts
(`wt_peptide`), protein-length / relative-position context, and within-antigen competitive Boltzmann share
from supplied antigen FASTA proteomes or the local Human SwissProt proteome.
"""

from __future__ import annotations

import math
from typing import Any

from tcell_approach.schemas import IntegrativePrediction, PeptideCandidate, RegimeType
from tcell_approach.tolerance.wt_reconstructor import get_default_wt_reconstructor


def hydrate_candidates_from_proteome(
    candidates: list[PeptideCandidate],
    protein_sequences: dict[str, str] | None = None,
    use_human_wt_reconstructor: bool = True,
    flank_len: int = 8,
) -> tuple[list[PeptideCandidate], list[dict[str, float]]]:
    """Hydrate missing flanks, source_position, wt_peptide, and protein-length context cleanly.

    Never mutates input `PeptideCandidate` objects; returns hydrated copies plus per-candidate context metadata.
    """
    seqs = {str(k).strip(): str(v).strip().upper() for k, v in (protein_sequences or {}).items() if v}
    recon = get_default_wt_reconstructor() if use_human_wt_reconstructor else None

    # Pre-batch WT reconstruction for cancer/autoimmune candidates without wt_peptide
    wt_hits: dict[str, Any] = {}
    if recon is not None and recon.is_loaded:
        need_recon = sorted(
            {
                c.peptide.strip().upper()
                for c in candidates
                if (c.regime in {RegimeType.CANCER, RegimeType.AUTOIMMUNE})
                and (not c.wt_peptide or not c.flank_n or not c.flank_c)
                and 8 <= len(c.peptide.strip()) <= 25
            }
        )
        if need_recon:
            wt_hits = recon.reconstruct_batch(need_recon)

    hydrated: list[PeptideCandidate] = []
    meta_list: list[dict[str, float]] = []

    for cand in candidates:
        pep = cand.peptide.strip().upper()
        updates: dict[str, Any] = {}
        prot_len = 0.0
        rel_pos = 0.5
        hydrated_from_fasta = 0.0
        hydrated_from_human = 0.0

        # 1. Exact lookup in supplied antigen FASTA proteome
        pid = str(cand.source_protein_id or "").strip()
        pseq = seqs.get(pid)
        if pseq is None and seqs:
            for k_id, s_val in seqs.items():
                if pep in s_val:
                    pseq = s_val
                    if not pid or pid == "unknown":
                        updates["source_protein_id"] = k_id
                    break
        if pseq is not None:
            idx = pseq.find(pep)
            if idx >= 0:
                prot_len = float(len(pseq))
                rel_pos = float(idx) / max(1.0, prot_len - len(pep))
                if not cand.flank_n:
                    updates["flank_n"] = pseq[max(0, idx - flank_len) : idx]
                if not cand.flank_c:
                    updates["flank_c"] = pseq[idx + len(pep) : idx + len(pep) + flank_len]
                if cand.source_position is None:
                    updates["source_position"] = idx + 1
                hydrated_from_fasta = 1.0

        # 2. Human SwissProt WT + native-flank reconstruction fallback
        if hydrated_from_fasta < 0.5 and pep in wt_hits:
            h = wt_hits[pep]
            if h.found:
                hydrated_from_human = 1.0
                if not cand.wt_peptide and h.edit_distance in (1, 2) and h.wt_peptide:
                    updates["wt_peptide"] = h.wt_peptide
                if not cand.flank_n and h.flank_n:
                    updates["flank_n"] = h.flank_n
                if not cand.flank_c and h.flank_c:
                    updates["flank_c"] = h.flank_c
                if (not pid or pid == "unknown") and h.gene_symbol:
                    updates["source_protein_id"] = h.gene_symbol

        hydrated.append(cand.model_copy(update=updates) if updates else cand)
        meta_list.append(
            {
                "ctx_hydrated_fasta": hydrated_from_fasta,
                "ctx_hydrated_human_proteome": hydrated_from_human,
                "ctx_protein_length_log": round(math.log1p(prot_len), 4) if prot_len > 0 else 0.0,
                "ctx_relative_protein_pos": round(min(1.0, max(0.0, rel_pos)), 4),
            }
        )
    return hydrated, meta_list


def compute_antigen_boltzmann_competition(
    predictions: list[IntegrativePrediction],
    beta: float = 2.0,
) -> list[float]:
    """Compute within-(source_protein_id, canonical_allele) competitive Boltzmann presentation share.

    Captures immunodominance competition: an epitope with strong p_presentation inside a protein containing
    no stronger competitors achieves share -> 1.0, whereas a subdominant epitope competing against 5 ultra-strong
    binders on the same antigen & MHC allele gets discounted cleanly. Never links 'unknown' proteins.
    """
    _UNLINKABLE = {"", "unknown", "none", "na", "nan", "null"}
    groups: dict[tuple[str, str], list[int]] = {}
    for i, pred in enumerate(predictions):
        pid = str(pred.source_protein_id or "").strip()
        if pid.lower() in _UNLINKABLE or pred.status != "OK":
            continue
        groups.setdefault((pid, pred.canonical_allele), []).append(i)

    shares = [1.0] * len(predictions)
    for _key, idxs in groups.items():
        if len(idxs) <= 1:
            continue
        logits = []
        for i in idxs:
            p = min(0.995, max(0.005, float(predictions[i].p_presentation)))
            logits.append(beta * math.log(p / (1.0 - p)))
        m_lg = max(logits)
        exps = [math.exp(max(-30.0, min(0.0, x - m_lg))) for x in logits]
        z_sum = sum(exps)
        for i, ev in zip(idxs, exps):
            # Normalized relative share scaled by sqrt(K) so dominant epitope stays near 1.0
            shares[i] = round(min(1.0, (ev / max(1e-12, z_sum)) * math.sqrt(len(idxs))), 4)
    return shares
