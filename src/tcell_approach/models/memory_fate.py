"""Orthogonal Step-3 Post-Activation T-Cell Memory Fate & Durability Biophysics (`v5.0`).

Hard Invariance Contract (Gate G7 / G6):
  - Strictly consumes `(PeptideCandidate, IntegrativePrediction, HostContext)` READ-ONLY.
  - NEVER modifies Step-1 `p_presentation`, Step-2 `p_pop_response` / `p_teff`, `hard_veto_multiplier`,
    `CD8TrackPipeline`, `CD4TrackPipeline`, or `HostContext.signal2_modifiers()`.
  - Explicitly factorizes sequence/pMHC-intrinsic boundary conditions from extrinsic host/regime context
    (enforcing Gate M4 abstention: `p_trm_potential=None` when `delivery_tissue_route==UNKNOWN`, and
    `p_exhaustion_risk=None, p_tpex_stem_potential=None` when `antigen_kinetics==UNKNOWN`).

Implements the 6 non-redundant biophysical memory equations:
  1. Regime-conditioned LN-transit kinetic signal integral (`M_acute` inverted-U vs `M_chronic_PEX` bandpass)
  2. Dual-proteasome i20S <-> c20S priming-to-tissue recall concordance (`Phi_recall_conc`, `Delta_prot`, `B_help_recall`)
  3. Polyclonal Neg-Bin contraction survival (>=2 clonal lineages, `P_poly_mem`) + inverted-U CD5^hi tonic factor
  4. Germinal-center HLA-DO^lo strict DM gate & inter-epitope proteolytic linker integrity (`M_GC-TB`)
  5. Track-asymmetric 3D structural escape barrier (`R_escape_3D`) & truncal tumor recall persistence (`R_tumor_persist`)
  6. Optional Tier-2 ANM 3N x 3N directional catch-bond mechanical impedance (`Z_catch^ANM` when 3D PDB exists)
"""

from __future__ import annotations

import math
from typing import Any

from tcell_approach.adapters.opensource import PepsickleAdapter
from tcell_approach.config import load_regime_config
from tcell_approach.schemas import (
    APCSignal2State,
    AntigenKinetics,
    DeliveryTissueRoute,
    DiagnosticFlag,
    HostContext,
    IntegrativePrediction,
    MemoryFatePrediction,
    PeptideCandidate,
    TrackType,
)

_PEPSICKLE = PepsickleAdapter()

# Published c20S vs i20S P1/P1' internal cleavage approximation when pepsickle package is absent
_I20S_P1 = {"L": 0.90, "F": 0.88, "Y": 0.88, "W": 0.85, "I": 0.82, "V": 0.80, "M": 0.82, "K": 0.84, "R": 0.84, "D": 0.18, "E": 0.20, "P": 0.12, "G": 0.32}
_C20S_P1 = {"L": 0.84, "F": 0.80, "Y": 0.78, "W": 0.72, "I": 0.74, "V": 0.76, "M": 0.76, "K": 0.75, "R": 0.74, "E": 0.76, "D": 0.68, "P": 0.14, "G": 0.34}


def _sigmoid(x: float) -> float:
    x_c = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


def compute_dual_proteasome_concordance(
    peptide: str,
    flank_c: str = "",
    constitutive_override: float | None = None,
    protein_half_life_class: str = "unknown",
    kinetic_phase: str = "unknown",
) -> dict[str, float]:
    """Equation 2: Dual-proteasome i20S (LN cDC priming) <-> c20S (resting parenchyma/cold-tumor T_RM recall).

    Computes C-terminal generation * internal-cleavage survival under BOTH immunoproteasome (i20S) and
    constitutive 20S proteasome (c20S), plus harmonic concordance `phi_recall_conc` and signed switch `delta_prot`.
    """
    pep = str(peptide or "").strip().upper()
    fc = str(flank_c or "").strip().upper()
    if len(pep) < 4:
        return {
            "s_i20s": 0.5,
            "s_c20s": 0.5,
            "phi_recall_conc": 0.5,
            "delta_prot": 0.0,
            "b_help_recall": 0.5,
        }

    c_i20s = float(_PEPSICKLE.score_cleavage(pep, fc, immunoproteasome=True))
    c_c20s = (
        float(min(1.0, max(0.0, constitutive_override)))
        if constitutive_override is not None
        else float(_PEPSICKLE.score_cleavage(pep, fc, immunoproteasome=False))
    )

    # Internal destructive cleavage survival across interior peptide bonds [2..L-3]
    surv_i = 1.0
    surv_c = 1.0
    for idx in range(2, max(2, len(pep) - 2)):
        aa = pep[idx]
        nxt = pep[idx + 1] if idx + 1 < len(pep) else "A"
        p_pro_block = 0.45 if nxt == "P" else 1.0
        p_int_i = _I20S_P1.get(aa, 0.48) * p_pro_block
        p_int_c = _C20S_P1.get(aa, 0.48) * p_pro_block
        # Penalize strong internal cleavage hotspots (>0.65)
        if p_int_i > 0.65:
            surv_i *= 1.0 - 0.35 * (p_int_i - 0.65)
        if p_int_c > 0.65:
            surv_c *= 1.0 - 0.35 * (p_int_c - 0.65)

    s_i20s = min(1.0, max(0.02, c_i20s * surv_i))
    s_c20s = min(1.0, max(0.02, c_c20s * surv_c))
    phi_conc = (2.0 * s_i20s * s_c20s) / (s_i20s + s_c20s + 1e-6)
    delta_prot = math.log2((s_i20s + 0.05) / (s_c20s + 0.05))

    # Cross-priming (CD4-licensed cDC1) x direct-recall balance
    p_cross = 0.90 if protein_half_life_class == "stable_mature" else (0.45 if protein_half_life_class == "unstable_drip" else 0.70)
    p_direct = 0.90 if protein_half_life_class == "unstable_drip" else (0.70 if protein_half_life_class == "stable_mature" else 0.72)
    phase_mod = {"IE": 1.00, "E": 0.92, "L": 0.60, "human_stage": 0.90, "invasive_stage": 0.90, "vector_stage": 0.15}.get(
        str(kinetic_phase or "unknown"), 0.80
    )
    b_help_recall = math.sqrt(max(1e-6, p_cross * p_direct)) * phase_mod

    return {
        "s_i20s": round(s_i20s, 4),
        "s_c20s": round(s_c20s, 4),
        "phi_recall_conc": round(min(1.0, max(0.0, phi_conc)), 4),
        "delta_prot": round(delta_prot, 4),
        "b_help_recall": round(min(1.0, max(0.0, b_help_recall)), 4),
    }


def compute_dc_transit_kinetic_integral(
    p_presentation: float,
    t_half_h: float,
    tpm: float | None = None,
    ccf: float | None = None,
    is_hla_c: bool = False,
    t_mig_h: float = 18.0,
    synapse_window_h: float = 48.0,
) -> dict[str, float]:
    """Equation 1: Migrating-cDC LN-transit kinetic signal integral (`M_acute` inverted-U vs `M_chronic_PEX` bandpass).

    Explicitly flips the high-end biophysical slope between acute resolving clearance (MPEC/T_CM) and
    chronic/tumor antigen persistence (where ultra-high t_1/2 * TPM accelerates terminal T_EX over T_PEX!).
    """
    th = max(0.15, min(72.0, float(t_half_h)))
    p_pr = min(0.999, max(0.001, float(p_presentation)))
    rho_tpm = (math.log1p(max(0.0, float(tpm))) / math.log1p(50.0)) if tpm is not None else 1.0
    rho_ccf = min(1.0, max(0.10, float(ccf))) if ccf is not None else 1.0
    f_hlac = 0.65 if is_hla_c else 1.0
    rho_ag = max(0.05, min(2.5, rho_tpm * rho_ccf * f_hlac))

    k_off = math.log(2.0) / th
    d_ln = rho_ag * p_pr * (1.0 / k_off) * math.exp(-k_off * t_mig_h) * (1.0 - math.exp(-k_off * synapse_window_h))
    u = math.log1p(max(0.0, d_ln))

    # Acute MPEC/T_CM asymmetric inverted-U: sharp lower priming cliff (sigma_L=0.95), gentle upper SLEC skew (sigma_R=2.2)
    mu_mpec = 1.65
    sig = 0.95 if u < mu_mpec else 2.20
    m_acute = math.exp(-0.5 * (((u - mu_mpec) / sig) ** 2))

    # Chronic T_PEX bandpass: suppresses both non-priming (u < 0.65) and chronic supra-threshold TOX/T_EX (u > 2.55)
    m_chronic_pex = _sigmoid(2.4 * (u - 0.65)) * _sigmoid(-1.6 * (u - 2.55))
    # Excess chronic signal drive toward terminal T_EX (monotonically increasing above u=1.8)
    chronic_overstim = _sigmoid(1.5 * (u - 1.90))

    return {
        "d_ln_integral": round(d_ln, 4),
        "u_signal_integral": round(u, 4),
        "m_acute_mpec": round(min(1.0, max(0.0, m_acute)), 4),
        "m_chronic_tpex": round(min(1.0, max(0.0, m_chronic_pex)), 4),
        "chronic_overstim_drive": round(min(1.0, max(0.0, chronic_overstim)), 4),
    }


def compute_polyclonal_contraction_survival(
    eco_self_deletion: float,
    treg_risk: float,
    tonic_neighbor_density: float,
    public_tcr_accessibility: float,
    p_activation: float,
    nu_burst: float = 1.0,
) -> dict[str, float]:
    """Equation 4: Negative-Binomial probability of >=2 clonal lineages surviving 90-95% contraction.

    v6.0 UPDATE: Neutralized `f_tonic_cd5_u = 1.0` after double falsification on Lockbox Suite 9 (0.387-0.455 AUROC).
    """
    f_tonic = 1.0
    n_eff = (
        6.0
        * max(0.05, 1.0 - float(eco_self_deletion))
        * max(0.05, 1.0 - float(treg_risk))
        * f_tonic
        * max(0.20, min(1.20, float(public_tcr_accessibility)))
    )
    # Expected surviving clonal lineages after ~90% contraction bottleneck
    lam_mem = max(0.01, n_eff * max(0.05, float(p_activation)) * 0.42)
    nu = max(0.35, float(nu_burst))
    p_zero = (1.0 + lam_mem / nu) ** (-nu)
    p_one = lam_mem * ((1.0 + lam_mem / nu) ** (-(nu + 1.0)))
    p_poly_ge2 = min(1.0, max(0.0, 1.0 - p_zero - p_one))
    return {
        "f_tonic_cd5_u": round(f_tonic, 4),
        "expected_memory_lineages": round(lam_mem, 4),
        "p_poly_mem_ge2": round(p_poly_ge2, 4),
    }


def compute_gc_tfh_memory_score(
    tb_cooperation: float,
    dm_stability: float,
    core_rel: float,
    treg_risk: float,
    bcr_occluded: bool,
    peptide: str,
    flank_n: str = "",
    flank_c: str = "",
    subcellular_loc: str = "unknown",
) -> dict[str, float]:
    """Equation 5: Germinal-center HLA-DO^lo strict DM-editing gate & inter-epitope proteolytic linker integrity."""
    from tcell_approach.tracks.cd4.apl_3d import _ROSE_BURIAL, _bond_protease_hazard

    # Flanking linker proteolytic scission risk (CatS/L/B/D + AEP on true N/C flanking windows, no chimeric splice!)
    is_ox_loc = str(subcellular_loc or "unknown").lower() in {"secreted", "surface", "endosomal", "unknown"}
    pep_u = str(peptide or "").strip().upper()
    fn_u = str(flank_n or "").strip().upper()
    fc_u = str(flank_c or "").strip().upper()
    windows = []
    if fn_u:
        windows.append(fn_u[-4:] + pep_u[:2])
    if fc_u:
        windows.append(pep_u[-2:] + fc_u[:4])
    haz_sum = 0.0
    for win in windows:
        for i in range(1, max(1, len(win) - 1)):
            h_cath, h_aep = _bond_protease_hazard(win, i, is_ox_loc)
            rsa = 1.0 - _ROSE_BURIAL.get(win[i], 0.5)
            haz_sum += (1.0 - (1.0 - h_cath) * (1.0 - h_aep)) * rsa
    i_link = math.exp(-0.22 * haz_sum) if windows else 0.85

    # Steep GC B-cell HLA-DO^lo DM-editing gate (weeks 2-12 light zone kinetic stripping)
    gamma_reg = max(0.25, min(1.0, float(core_rel)))
    s_dm_gc = _sigmoid(8.0 * (float(dm_stability) * math.sqrt(gamma_reg) - 0.52))

    # Surface/secreted BCR antigen capture factor
    loc = str(subcellular_loc or "unknown").lower()
    loc_f = 1.0 if loc in {"surface", "secreted"} else (0.35 if loc in {"cytosolic", "nuclear"} else 0.72)
    occ_f = 0.15 if bcr_occluded else 1.0

    m_gc_tb = float(tb_cooperation) * i_link * s_dm_gc * max(0.02, 1.0 - float(treg_risk)) * loc_f * occ_f
    return {
        "gc_linker_integrity": round(i_link, 4),
        "gc_hlado_low_dm_gate": round(s_dm_gc, 4),
        "m_gc_tb_memory": round(min(1.0, max(0.0, m_gc_tb)), 4),
    }


def compute_structural_escape_and_persistence(
    track: TrackType,
    n_cb_contacts: float | None,
    is_hyperconserved_decoy: bool,
    ccf: float | None,
    is_oncogene: bool,
    phi_recall_conc: float,
    hla_intact: bool,
) -> dict[str, float]:
    """Equation 6: Track-asymmetric 3D mutational escape barrier + truncal tumor recall persistence."""
    decoy_pen = 0.55 if is_hyperconserved_decoy else 1.0
    if n_cb_contacts is not None and n_cb_contacts > 0.0:
        if track == TrackType.CD8:
            # CD8+ processes unfolded cytosolic DRiPs -> higher burial = lower viral escape with no unfolding penalty
            r_esc = _sigmoid((float(n_cb_contacts) - 7.5) / 2.5) * decoy_pen
        else:
            # CD4+ requires endosomal APL unfolding -> optimal durability sits on constrained flank [8..12]
            r_esc = math.exp(-0.5 * (((float(n_cb_contacts) - 9.5) / 3.0) ** 2)) * decoy_pen
    else:
        r_esc = 0.58 * decoy_pen

    if ccf is not None:
        ccf_f = _sigmoid((float(ccf) - 0.70) / 0.10)
    else:
        ccf_f = 0.65
    drv_f = 1.0 if is_oncogene else 0.58
    r_tumor = ccf_f * drv_f * float(phi_recall_conc) * (1.0 if hla_intact else 0.08)

    return {
        "r_escape_3d": round(min(1.0, max(0.0, r_esc)), 4),
        "r_tumor_persist": round(min(1.0, max(0.0, r_tumor)), 4),
    }


class MemoryFateModel:
    """Orthogonal Step-3 post-activation memory fate & durability predictor."""

    def predict_memory_fate(
        self,
        candidate: PeptideCandidate,
        prediction: IntegrativePrediction,
        host_context: HostContext | None = None,
        cd4_help_licensing: float | None = None,
        linked_antigen_group_id: str | None = None,
        linked_cd4_epitopes: list[str] | None = None,
        bystander_treg_suppression: float = 0.0,
    ) -> MemoryFatePrediction:
        ctx = host_context or HostContext()
        mem_mods = ctx.memory_context_modifiers()
        regime_cfg = load_regime_config(candidate.regime.value)
        mem_cfg = regime_cfg.get("memory_fate", {})
        feats = prediction.features

        track = prediction.track
        p_act = float(prediction.p_teff if (track == TrackType.CD4 and prediction.p_teff is not None) else prediction.p_pop_response)
        p_pres = float(prediction.p_presentation)
        p_treg = float(prediction.p_treg_risk or 0.0)
        p_anergy = float(prediction.p_anergy_risk or 0.0)

        flags: list[str] = []
        abstained: list[str] = []
        epistemic = float(prediction.epistemic_uncertainty)

        # Resolve kinetics & abstention contract (Gate M4!)
        kinetics = ctx.antigen_kinetics
        kinetics_unknown = kinetics == AntigenKinetics.UNKNOWN
        if kinetics_unknown:
            flags.append(DiagnosticFlag.CTX_MEMORY_KINETICS_UNOBSERVED.value)
            abstained.extend(["p_exhaustion_risk", "p_tpex_stem_potential"])
            epistemic += 0.20
            eff_kinetics = AntigenKinetics(str(mem_cfg.get("default_kinetics", "acute_cleared")))
        else:
            eff_kinetics = kinetics

        route_unknown = ctx.delivery_tissue_route == DeliveryTissueRoute.UNKNOWN
        if route_unknown:
            flags.append(DiagnosticFlag.CTX_MEMORY_ROUTE_UNOBSERVED.value)
            abstained.append("p_trm_potential")
            epistemic += 0.15

        # 1. Dual-proteasome priming-to-tissue recall concordance (CD8+; CD4+ uses endosomal APL!)
        if track == TrackType.CD8:
            prot = compute_dual_proteasome_concordance(
                peptide=candidate.peptide,
                flank_c=candidate.flank_c,
                constitutive_override=candidate.constitutive_proteasome_score,
                protein_half_life_class=candidate.protein_half_life_class,
                kinetic_phase=candidate.kinetic_phase,
            )
            trm_const_vis = prot["phi_recall_conc"]
            if prot["delta_prot"] > 0.85:
                flags.append(DiagnosticFlag.FLAG_TRM_CONSTITUTIVE_PROTEASOME_BLIND.value)
            elif prot["delta_prot"] < -0.85:
                flags.append(DiagnosticFlag.FLAG_C20S_ONLY_DC_SHREDDED.value)
        else:
            # CD4+ tissue visibility depends on endosomal APL accessibility & DM stability
            apl_s = float(feats.get("cd4_apl_3d_score", 0.55))
            dm_s = float(feats.get("cd4_dm_stability_score", 0.55))
            trm_const_vis = round(min(1.0, max(0.05, math.sqrt(max(1e-6, apl_s * dm_s)))), 4)
            prot = {"s_i20s": apl_s, "s_c20s": dm_s, "phi_recall_conc": trm_const_vis, "delta_prot": 0.0, "b_help_recall": dm_s}

        # 2. LN-transit kinetic signal integral (Equation 1)
        if track == TrackType.CD8:
            t_half = float(feats.get("t_half_h", 2.0))
            is_hla_c = prediction.canonical_allele.startswith("HLA-C*")
        else:
            # Map CD4+ DM stability [0..1] to effective pMHC-II kinetic half-life [0.5h..24h]
            dm_s = float(feats.get("cd4_dm_stability_score", 0.55))
            t_half = 0.5 + 20.0 * (dm_s ** 2)
            is_hla_c = False
        kin = compute_dc_transit_kinetic_integral(
            p_presentation=p_pres,
            t_half_h=t_half,
            tpm=candidate.tpm,
            ccf=candidate.ccf,
            is_hla_c=is_hla_c,
        )

        # 3. Polyclonal contraction survival & inverted-U CD5^hi tonic factor (Equation 4)
        eco_del = float(feats.get("eco_self_deletion", 0.0))
        tonic_d = float(feats.get("eco_tonic_neighbor_density", 0.30))
        if track == TrackType.CD8:
            pub_acc = 0.55 * float(feats.get("bulge_entropic_factor", 0.80)) + 0.45 * float(feats.get("tcr_contact_propensity", 0.55))
        else:
            pub_acc = 0.50 + 0.50 * float(feats.get("cd4_tcr_pi_propensity", 0.45))
        poly = compute_polyclonal_contraction_survival(
            eco_self_deletion=eco_del,
            treg_risk=p_treg,
            tonic_neighbor_density=tonic_d,
            public_tcr_accessibility=pub_acc,
            p_activation=p_act,
        )

        # 4. Structural escape barrier & tumor truncal recall persistence (Equation 6)
        # Bug fix v7.1/v7.2: `apl_3d.py` exports `core_cb_contacts=7.5` alongside `has_antigen_3d=0.0` when no PDB
        # is provided; gate when `has_antigen_3d` is explicitly 0.0 so sequence-only peptides get neutral 0.58!
        has_3d = float(feats.get("has_antigen_3d", 1.0)) > 0.5
        n_cb = feats.get("core_cb_contacts", feats.get("apl_cb_contacts")) if has_3d else None
        hla_ok = (candidate.hla_loh_lost is not True) and (candidate.b2m_jak_tap_altered is not True)
        esc = compute_structural_escape_and_persistence(
            track=track,
            n_cb_contacts=float(n_cb) if n_cb is not None else None,
            is_hyperconserved_decoy=candidate.is_hyperconserved_pathogen_epitope,
            ccf=candidate.ccf,
            is_oncogene=candidate.is_oncogene,
            phi_recall_conc=trm_const_vis,
            hla_intact=hla_ok,
        )

        # 5. Linked CD4+ cDC1 help licensing (for CD8+) OR helper licensing potency (for CD4+)
        help_dep = float(mem_cfg.get("cd4_help_dependency", 0.75))
        if track == TrackType.CD8:
            if cd4_help_licensing is not None:
                help_score = min(1.0, max(0.0, float(cd4_help_licensing)))
            elif ctx.cd4_help_available is not None:
                help_score = min(1.0, max(0.0, float(ctx.cd4_help_available)))
            else:
                help_score = 0.50
                flags.append(DiagnosticFlag.CTX_CD4_HELP_UNOBSERVED.value)
                epistemic += 0.10
            if help_score < 0.25:
                flags.append(DiagnosticFlag.FLAG_CD8_UNHELPED_MEMORY_DEFECT.value)
            if bystander_treg_suppression >= 0.45:
                flags.append(DiagnosticFlag.FLAG_TREG_HELP_ANTAGONISM.value)
        else:
            dm_s = float(feats.get("cd4_dm_stability_score", 0.55))
            help_score = min(1.0, max(0.0, p_act * (1.0 - p_treg) * (1.0 - 0.70 * p_anergy) * (0.55 + 0.45 * dm_s)))

        # Optional Tier-2 3D ANM mechanical catch-bond support (neutral 0.55 when not modeled)
        z_catch_anm = float(feats.get("pmhc_3d_anm_z_catch", 0.55))

        # --- Compute Conditional Fate Partition Given Activation ---
        is_chronic = eff_kinetics in {AntigenKinetics.CHRONIC_PERSISTENT, AntigenKinetics.TUMOR_MICROENVIRONMENT}
        is_latent = eff_kinetics == AntigenKinetics.LATENT_REACTIVATING
        is_acute = eff_kinetics in {AntigenKinetics.ACUTE_CLEARED, AntigenKinetics.PRIME_BOOST_VACCINE}

        # (A) Terminal Exhaustion (T_EX) vs Progenitor-Exhausted (T_PEX) under persistent antigen
        exh_sens = float(mem_cfg.get("exhaustion_sensitivity", 0.65))
        tme_apc_pen = 0.25 if ctx.apc_signal2_state == APCSignal2State.TUMOR_CHECKPOINT_INHIBITED else 0.0
        help_deficit = (1.0 - help_score) if track == TrackType.CD8 else p_treg

        if is_chronic:
            tex_raw = (
                0.22
                + 0.34 * kin["chronic_overstim_drive"] * exh_sens
                + 0.26 * help_deficit * help_dep
                + tme_apc_pen
            ) * mem_mods["tex_drive"]
            p_tex = min(0.92, max(0.04, tex_raw))
            # Stem-like T_PEX preserved when kinetic integral sits in bandpass + CD4 IL-21 help intact + truncal antigen!
            tpex_raw = (
                (1.0 - p_tex)
                * (0.35 + 0.45 * kin["m_chronic_tpex"] + 0.20 * esc["r_tumor_persist"])
                * (0.45 + 0.55 * help_score)
                * mem_mods["ont_mpec_scale"]
            )
            p_tpex = min(0.85, max(0.02, tpex_raw))
            if p_tex >= 0.55:
                flags.append(DiagnosticFlag.FLAG_TERMINAL_EXHAUSTION_RISK.value)
        elif is_latent:
            p_tex = min(0.35, max(0.02, 0.12 * help_deficit * mem_mods["tex_drive"]))
            p_tpex = min(0.35, max(0.02, 0.18 * (0.5 + 0.5 * help_score)))
        else:
            p_tex = min(0.15, max(0.01, 0.04 * kin["chronic_overstim_drive"] * mem_mods["tex_drive"]))
            p_tpex = 0.02

        # (B) SLEC contraction attrition & Signal-1-only anergy loss
        slec_base = 0.36 if is_acute else (0.28 if is_latent else 0.20)
        help_slec_pen = 0.32 * help_dep * (1.0 - help_score) if track == TrackType.CD8 else 0.15 * p_treg
        slec_raw = (
            slec_base * mem_mods["slec_drive"] * mem_mods["ont_slec_push"]
            + help_slec_pen
            + 0.40 * p_anergy
            + 0.18 * (1.0 - poly["p_poly_mem_ge2"])
            + 0.15 * (1.0 - kin["m_acute_mpec"])
        )
        p_slec = min(0.90, max(0.05, slec_raw))

        # (C) Contraction survival into durable functional memory (exact simplex conservation: dur + tex + slec = 1!)
        # Combine intrinsic kinetic/polyclonal/help survival with conservation normalization
        mem_bio_score = (
            (0.40 * (kin["m_chronic_tpex"] if is_chronic else kin["m_acute_mpec"]))
            + 0.25 * poly["p_poly_mem_ge2"]
            + 0.20 * (help_score if track == TrackType.CD8 else float(feats.get("cd4_dm_stability_score", 0.55)))
            + 0.15 * (0.60 * esc["r_escape_3d"] + 0.40 * z_catch_anm)
        )
        mem_bio_score *= mem_mods["ont_mpec_scale"] * mem_mods["tcm_drive"] * mem_mods["boost_durability_scale"]
        mem_bio_score *= max(0.05, 1.0 - 0.80 * p_treg) * max(0.05, 1.0 - 0.85 * p_anergy)
        if candidate.expression_persistence_phase == "subclonal_or_silenced":
            mem_bio_score *= 0.45

        raw_dur = max(0.02, mem_bio_score)
        raw_tex = max(0.01, p_tex)
        raw_slec = max(0.04, p_slec)
        z_tot = raw_dur + raw_tex + raw_slec
        p_mem_dur = round(min(0.95, max(0.01, raw_dur / z_tot)), 4)
        p_tex_norm = round(min(0.95, max(0.005, raw_tex / z_tot)), 4)
        p_slec_norm = round(max(0.01, 1.0 - p_mem_dur - p_tex_norm), 4)

        # (D) Specialized durable memory fate sub-heads
        # 1. T_SCM / T_CM central memory
        tcm_kin_f = 1.0 if is_acute else (0.55 if is_latent else 0.30)
        p_tcm_tscm = round(
            min(
                p_mem_dur,
                max(
                    0.005,
                    p_mem_dur
                    * tcm_kin_f
                    * (0.45 + 0.55 * kin["m_acute_mpec"])
                    * (0.50 + 0.50 * help_score)
                    * mem_mods["tcm_drive"]
                    / max(0.85, mem_mods["slec_drive"]),
                ),
            ),
            4,
        )

        # 2. T_RM tissue-resident memory (requires constitutive 20S visibility AND mucosal/tissue niche!)
        trm_w = float(mem_cfg.get("constitutive_proteasome_trm_weight", 0.65))
        trm_vis_factor = (1.0 - trm_w) + trm_w * trm_const_vis
        trm_calc = min(
            0.95,
            max(
                0.005,
                p_mem_dur
                * trm_vis_factor
                * mem_mods["route_trm_niche"]
                * mem_mods["trm_drive"]
                * (0.55 + 0.45 * help_score),
            ),
        )
        p_trm_out: float | None = None if route_unknown else round(trm_calc, 4)

        # 3. T_EM / Latent Memory Inflation (peaks on latent_reactivating + IE/E + c20S stromal visibility + help!)
        is_ie_e = candidate.kinetic_phase in {"IE", "E"} or candidate.expression_persistence_phase == "latent_reactivating"
        c20s_s = float(prot["s_c20s"])
        infl_kin_f = 1.15 if is_latent else (0.35 if eff_kinetics == AntigenKinetics.PRIME_BOOST_VACCINE else 0.15)
        ie_boost = 1.35 if is_ie_e else 0.72
        p_tem_inf = round(
            min(
                0.95,
                max(
                    0.005,
                    p_mem_dur * infl_kin_f * ie_boost * (0.35 + 0.65 * c20s_s) * (0.45 + 0.55 * help_score) * mem_mods["boost_tem_scale"],
                ),
            ),
            4,
        )
        if is_latent and is_ie_e and c20s_s >= 0.65 and p_tem_inf >= 0.35:
            flags.append(DiagnosticFlag.FLAG_MEMORY_INFLATION_CANDIDATE.value)

        # 4. CD4+ Germinal-Center Memory T_FH (Equation 5: HLA-DO^lo DM gate + B-T linker integrity)
        p_tfh_mem: float | None = None
        gc_info = {"gc_linker_integrity": 0.0, "gc_hlado_low_dm_gate": 0.0, "m_gc_tb_memory": 0.0}
        if track == TrackType.CD4:
            bcr_occ = bool(feats.get("tb_bcr_footprint_occluded", 0.0) >= 0.5) or (
                DiagnosticFlag.FLAG_BCR_FOOTPRINT_OCCLUDED.value in prediction.diagnostic_flags
            )
            if bcr_occ:
                flags.append(DiagnosticFlag.FLAG_TFH_BCR_OCCLUDED_MEMORY_LOSS.value)
            gc_info = compute_gc_tfh_memory_score(
                tb_cooperation=float(feats.get("cd4_tb_cooperation_score", 0.55)),
                dm_stability=float(feats.get("cd4_dm_stability_score", 0.55)),
                core_rel=float(feats.get("core_rel", 0.75)),
                treg_risk=p_treg,
                bcr_occluded=bcr_occ,
                peptide=candidate.peptide,
                flank_n=candidate.flank_n,
                flank_c=candidate.flank_c,
                subcellular_loc=candidate.subcellular_loc,
            )
            tfh_kin_f = 1.05 if is_acute else 0.55
            p_tfh_mem = round(
                min(
                    0.95,
                    max(
                        0.002,
                        p_mem_dur
                        * gc_info["m_gc_tb_memory"]
                        * tfh_kin_f
                        * mem_mods["tfh_drive"]
                        * mem_mods["ont_tfh_scale"],
                    ),
                ),
                4,
            )

        # Respect Gate M4 abstention on exhaustion / T_PEX when kinetics is UNKNOWN
        p_tex_out: float | None = None if kinetics_unknown else p_tex_norm
        p_tpex_out: float | None = None if kinetics_unknown else round(min(p_mem_dur, p_tpex), 4)

        # Dominant fate summary
        fate_candidates: dict[str, float] = {
            "tcm_tscm": p_tcm_tscm,
            "tem_inflation": p_tem_inf,
            "slec_attrition": p_slec_norm,
        }
        if p_trm_out is not None:
            fate_candidates["trm"] = p_trm_out
        if p_tfh_mem is not None:
            fate_candidates["tfh_memory"] = p_tfh_mem
        if p_tex_out is not None:
            fate_candidates["terminal_tex"] = p_tex_out
        if p_tpex_out is not None and is_chronic:
            fate_candidates["tpex_stem"] = p_tpex_out
        if p_treg >= 0.55 or p_anergy >= 0.45:
            fate_candidates["anergy_treg"] = max(p_treg, p_anergy)
        dominant_fate = max(fate_candidates.items(), key=lambda kv: kv[1])[0]

        p_pop_dur = round(min(0.95, max(0.0005, p_act * p_mem_dur)), 4)

        return MemoryFatePrediction(
            p_memory_durable=p_mem_dur,
            p_pop_durable_memory=p_pop_dur,
            p_tcm_tscm=p_tcm_tscm,
            p_trm_potential=p_trm_out,
            p_trm_constitutive_visibility=trm_const_vis,
            p_tem_inflation=p_tem_inf,
            p_tfh_memory=p_tfh_mem,
            p_exhaustion_risk=p_tex_out,
            p_tpex_stem_potential=p_tpex_out,
            p_slec_attrition_risk=p_slec_norm,
            cd4_help_licensing_score=round(help_score, 4),
            linked_antigen_group_id=linked_antigen_group_id,
            linked_cd4_epitopes=list(linked_cd4_epitopes or []),
            bystander_treg_suppression=round(float(bystander_treg_suppression), 4),
            dominant_memory_fate=dominant_fate,
            memory_epistemic_uncertainty=round(min(0.85, epistemic), 4),
            memory_abstained_context_heads=sorted(set(abstained)),
            memory_axis_contributions={
                "u_signal_integral": kin["u_signal_integral"],
                "m_acute_mpec": kin["m_acute_mpec"],
                "m_chronic_tpex": kin["m_chronic_tpex"],
                "s_i20s": prot["s_i20s"],
                "s_c20s": prot["s_c20s"],
                "phi_recall_conc": prot["phi_recall_conc"],
                "delta_prot": prot["delta_prot"],
                "b_help_recall": prot["b_help_recall"],
                "f_tonic_cd5_u": poly["f_tonic_cd5_u"],
                "p_poly_mem_ge2": poly["p_poly_mem_ge2"],
                "r_escape_3d": esc["r_escape_3d"],
                "r_tumor_persist": esc["r_tumor_persist"],
                "gc_linker_integrity": gc_info["gc_linker_integrity"],
                "gc_hlado_low_dm_gate": gc_info["gc_hlado_low_dm_gate"],
                "m_gc_tb_memory": gc_info["m_gc_tb_memory"],
                "z_catch_anm": round(z_catch_anm, 4),
            },
            memory_diagnostic_flags=sorted(set(flags)),
        )
