"""CD8+ kinetic stability (t_1/2), tapasin dependence, and soft abundance-compensated scoring.

Hardened rule: NO hard IC50 < 500 nM or < 34 nM cutoffs (rescues low-affinity/high-potency
agonists like MART-1 EAAGIGILTV when supported by abundance or kinetic stability).
"""

from __future__ import annotations

import math

from tcell_approach.provenance import get_allele_expression_stoichiometry
from tcell_approach.schemas import HLAPrediction

# Allele families with sparse/missing direct kinetic t_1/2 training data in NetMHCstabpan-1.0c
# (forensic audit on TESLA 3B showed strong binders on HLA-C & HLA-B*08 systematically assigned t_1/2 = 0.14-0.47h!)
_STABPAN_BLIND_SPOT_PREFIXES = ("HLA-C*", "HLA-B*08:", "HLA-B*14:", "HLA-B*38:", "HLA-B*39:")

# Curated tapasin-dependence continuum across HLA-I alleles (Bashirova et al., PNAS 2020)
# 1.0 = strictly tapasin-dependent (stringent kinetic editing), 0.0 = tapasin-independent
TAPASIN_DEPENDENCE: dict[str, float] = {
    "HLA-B*44:02": 0.96,
    "HLA-B*44:05": 0.12,
    "HLA-B*57:01": 0.88,
    "HLA-B*08:01": 0.78,
    "HLA-B*07:02": 0.56,
    "HLA-B*35:01": 0.34,
    "HLA-B*40:01": 0.72,
    "HLA-B*15:01": 0.62,
    "HLA-A*01:01": 0.82,
    "HLA-A*02:01": 0.45,
    "HLA-A*03:01": 0.52,
    "HLA-A*11:01": 0.48,
    "HLA-A*24:02": 0.58,
    "HLA-C*04:01": 0.40,
    "HLA-C*06:02": 0.42,
    "HLA-C*07:01": 0.36,
    "HLA-C*07:02": 0.35,
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def compute_cd8_stability_features(
    hla_pred: HLAPrediction,
    tpm: float | None = None,
    allele_bg_stats: dict[str, float] | None = None,
    v6_mode: bool = False,
) -> dict[str, float]:
    """Compute pMHC-I kinetic stability score without destructive hard IC50 cutoffs or HLA-C ranking penalty."""
    tapasin_dep = TAPASIN_DEPENDENCE.get(hla_pred.canonical_allele, 0.55)

    # Differential EL vs BA: strong EL relative to BA implies survival of intracellular PLC editing
    if hla_pred.rank_el is not None and hla_pred.rank_ba is not None:
        delta_el_ba = math.log10(max(0.05, hla_pred.rank_ba) / max(0.05, hla_pred.rank_el))
    else:
        delta_el_ba = 0.0

    # Kinetic half-life from real NetMHCstabpan-1.0c (fallback proxy only for unsupported >12mers or absent binary)
    if hla_pred.stability_t_half_h is not None:
        t_half = max(0.05, hla_pred.stability_t_half_h)
        is_direct_stab = 1.0
    else:
        rank = hla_pred.rank_el if hla_pred.rank_el is not None else 10.0
        t_half = max(0.1, 6.0 * math.exp(-0.70 * math.log1p(rank)) * math.exp(0.25 * delta_el_ba))
        is_direct_stab = 0.0

    # Smooth log-scale survival curve centered at TESLA midpoint (~1.4h) — avoids top-end saturation!
    thalf_prob = _sigmoid(1.15 * math.log((t_half + 0.05) / 1.4))
    rank_stab = hla_pred.rank_stab if hla_pred.rank_stab is not None else max(0.05, min(50.0, 2.5 / (t_half + 0.05)))
    rank_stab_prob = _sigmoid(-1.20 * math.log(max(0.05, rank_stab) / 2.0))
    stab_prob = 0.55 * thalf_prob + 0.45 * rank_stab_prob if is_direct_stab > 0.5 else thalf_prob

    # v6.0 BIOPHYSICS FIX: NetMHCstabpan blind-spot damping for HLA-C* / HLA-B*08 / high-distance alleles
    # when strong NetMHCpan-4.2 EL/BA presentation contradicts an implausibly tiny predicted t_1/2 (< 0.8h).
    is_blind_spot = (
        any(hla_pred.canonical_allele.startswith(pfx) for pfx in _STABPAN_BLIND_SPOT_PREFIXES)
        or float(hla_pred.stab_distance_to_train or 0.0) >= 0.25
    )
    if v6_mode and is_blind_spot and hla_pred.rank_el is not None and hla_pred.rank_el <= 1.0 and t_half < 1.0:
        p_el_support = _sigmoid(-1.10 * math.log(max(0.005, float(hla_pred.rank_el)) / 1.5))
        stab_prob = max(stab_prob, 0.35 * stab_prob + 0.65 * p_el_support)

    # Within-allele background z-score of log(t_half) (computed strictly on unlabeled background proteome!)
    log_thalf = math.log1p(t_half)
    if allele_bg_stats and "log_thalf_med" in allele_bg_stats and allele_bg_stats.get("log_thalf_iqr", 0.0) > 1e-4:
        raw_z = (log_thalf - allele_bg_stats["log_thalf_med"]) / allele_bg_stats["log_thalf_iqr"]
        t_half_allele_z = max(-4.0, min(4.0, raw_z))
        # v6.0 FIX: Unclipped smooth z-score preserving resolution among extreme high-stability neoantigens!
        t_half_allele_z_unclipped = (
            raw_z if abs(raw_z) <= 4.0 else math.copysign(4.0 + math.log1p(abs(raw_z) - 4.0), raw_z)
        )
    else:
        t_half_allele_z = 0.0
        t_half_allele_z_unclipped = 0.0

    # TESLA / Wells et al. (Cell 2020) differential kinetic stability for WT-paired cancer neoantigens
    if hla_pred.wt_stability_t_half_h is not None and hla_pred.wt_stability_t_half_h >= 0.0:
        delta_t_half_log2 = math.log2((t_half + 0.05) / (max(0.05, hla_pred.wt_stability_t_half_h) + 0.05))
    else:
        delta_t_half_log2 = 0.0

    # Abundance compensation: high transcript expression can partially rescue weaker affinity/stability
    if tpm is not None and tpm > 0:
        abund_boost = min(0.18, 0.045 * math.log1p(tpm))
    else:
        abund_boost = 0.0

    # Tapasin-dependent alleles enforce stricter kinetic selection on surface survival
    tapasin_mod = 1.0 - 0.12 * tapasin_dep * max(0.0, 1.0 - stab_prob)
    # Keep HLA-C surface density strictly as a separate diagnostic prior — NEVER penalize pooled ranking score!
    hla_c_factor = 0.78 if hla_pred.canonical_allele.startswith("HLA-C*") else 1.0
    effective_stab = min(1.0, max(0.0, stab_prob * tapasin_mod + abund_boost))

    out: dict[str, float] = {
        "t_half_h": round(t_half, 3),
        "log_t_half": round(log_thalf, 4),
        "rank_stab": round(float(rank_stab), 3),
        "t_half_allele_z": round(t_half_allele_z, 4),
        "delta_t_half_log2": round(delta_t_half_log2, 4),
        "has_direct_stability": is_direct_stab,
        "stab_distance_to_train": round(float(hla_pred.stab_distance_to_train or 0.0), 4),
        "tapasin_dependence": round(tapasin_dep, 3),
        "delta_el_ba": round(delta_el_ba, 4),
        "hla_c_expression_factor": hla_c_factor,
        "cd8_stability_score": round(effective_stab, 4),
    }
    if v6_mode:
        out["t_half_allele_z_unclipped"] = round(t_half_allele_z_unclipped, 4)
        out["is_stab_blind_spot"] = 1.0 if is_blind_spot else 0.0
        out["allele_expression_stoichiometry"] = round(
            float(get_allele_expression_stoichiometry(hla_pred.canonical_allele)["stoichiometry"]), 3
        )
    return out
