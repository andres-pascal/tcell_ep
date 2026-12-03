"""Live CPU validation of Phase 4 Tier-2 3D Differential Structural Contrast (PANDORA 2.1 + Modeller 10.8 + GNM).

Tests BOTH tracks live on real immunological benchmarks:
1. CD8+ Clinical Off-Target Safety Mimicry (Linette et al. Blood 2013; Cameron et al. STM 2013):
   MAGE-A3 (EVDPIGHLY) vs Cardiac Titin s* (ESDPIVAQY) on HLA-A*01:01 -> expects high electrostatic mimicry + tight bulge RMSD!
2. CD8+ Cancer Somatic Neoantigen MT vs WT Contrast:
   KRAS G12D (KLVVVGADGV) vs WT (KLVVVGAGGV) on HLA-A*02:01 -> measures ΔTCR-SASA, bulge RMSD, ΔGNM rigidity & contacts!
3. CD4+ Live MHC-II 3D Modeling + Differential Contrast (verifying fixed MHC-II core_start_idx SASA & GNM!):
   Influenza HA (PKYVKQNTLKLAT, core_start_idx=2 -> YVKQNTLKL) vs mutant altered-TCR variant (PKYVKENALKLAT) on HLA-DRB1*01:01!
"""

from __future__ import annotations
import os

import json
import time
from pathlib import Path

from tcell_approach.adapters.base import SubprocessRunner
from tcell_approach.schemas import TrackType
from tcell_approach.structure3d import PandoraCPUAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "outputs" / "phase4_live_3d"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pandora = PandoraCPUAdapter(
        binary_path=os.environ.get("PANDORA_BIN", "$HOME/miniconda3/envs/tcell_bio/bin/pandora-run"),
        runner=SubprocessRunner(mode="auto", wsl_distro="Ubuntu-24.04", nice_level=10, max_workers=2),
        loop_models=2,
        clip_c_domain=True,
    )
    assert pandora.is_available(), "PANDORA 2.1 + Modeller 10.8 must be available in WSL2 tcell_bio!"

    report: dict[str, dict] = {}

    # 1. CD8+ Clinical Fatal Cross-Reactivity: MAGE-A3 vs Cardiac Titin (HLA-A*01:01)
    print("[1/3] Modeling CD8+ MAGE-A3 (EVDPIGHLY) vs Cardiac Titin (ESDPIVAQY) on HLA-A*01:01 ...", flush=True)
    t0 = time.perf_counter()
    m_mage, m_ttn, c_mage_ttn = pandora.model_pmhc_contrast(
        candidate_peptide="EVDPIGHLY",
        reference_peptide="ESDPIVAQY",
        canonical_allele="HLA-A*01:01",
        track=TrackType.CD8,
        output_dir=OUT_DIR / "cd8_mage_vs_ttn",
        reference_role="critical_organ_self",
        ref_scrna_p99=850.0,
    )
    dt1 = round(time.perf_counter() - t0, 1)
    print(f"    Done in {dt1}s | status={c_mage_ttn.status} | groove_RMSD={c_mage_ttn.groove_align_rmsd} A | bulge_RMSD={c_mage_ttn.tcr_backbone_bulge_rmsd} A | elec_cos={c_mage_ttn.tcr_electrostatic_cosine} | veto={c_mage_ttn.structural_mimicry_veto}", flush=True)
    report["cd8_mage_a3_vs_titin"] = {
        "elapsed_s": dt1,
        "cand_sasa_tcr": m_mage.tcr_facing_sasa_total,
        "ref_sasa_tcr": m_ttn.tcr_facing_sasa_total,
        "cand_gnm_proxy": m_mage.catch_bond_spring_proxy,
        "ref_gnm_proxy": m_ttn.catch_bond_spring_proxy,
        **c_mage_ttn.__dict__,
    }

    # 2. CD8+ Somatic Neoantigen MT vs WT: KRAS G12D (KLVVVGADGV) vs WT (KLVVVGAGGV) on HLA-A*02:01
    print("[2/3] Modeling CD8+ KRAS G12D (KLVVVGADGV) vs WT (KLVVVGAGGV) on HLA-A*02:01 ...", flush=True)
    t0 = time.perf_counter()
    m_mt, m_wt, c_kras = pandora.model_pmhc_contrast(
        candidate_peptide="KLVVVGADGV",
        reference_peptide="KLVVVGAGGV",
        canonical_allele="HLA-A*02:01",
        track=TrackType.CD8,
        output_dir=OUT_DIR / "cd8_kras_g12d_vs_wt",
        reference_role="wt_neoantigen",
        ref_scrna_p99=0.0,
    )
    dt2 = round(time.perf_counter() - t0, 1)
    print(f"    Done in {dt2}s | status={c_kras.status} | groove_RMSD={c_kras.groove_align_rmsd} A | bulge_RMSD={c_kras.tcr_backbone_bulge_rmsd} A | ΔTCR_SASA={c_kras.delta_tcr_sasa} | elec_cos={c_kras.tcr_electrostatic_cosine} | Δcontacts={c_kras.delta_pmhc_contacts_45a}", flush=True)
    report["cd8_kras_g12d_vs_wt"] = {
        "elapsed_s": dt2,
        "cand_sasa_tcr": m_mt.tcr_facing_sasa_total,
        "ref_sasa_tcr": m_wt.tcr_facing_sasa_total,
        "cand_gnm_proxy": m_mt.catch_bond_spring_proxy,
        "ref_gnm_proxy": m_wt.catch_bond_spring_proxy,
        **c_kras.__dict__,
    }

    # 3. CD4+ Live MHC-II Modeling & Differential Contrast: Influenza HA (PKYVKQNTLKLAT) vs charge-altered variant on HLA-DRB1*01:01
    print("[3/3] Modeling CD4+ MHC-II Influenza HA (PKYVKQNTLKLAT) vs variant (PKYVKENALKLAT) on HLA-DRB1*01:01 ...", flush=True)
    t0 = time.perf_counter()
    m_ha, m_ha_var, c_ha = pandora.model_pmhc_contrast(
        candidate_peptide="PKYVKQNTLKLAT",
        reference_peptide="PKYVKENALKLAT",
        canonical_allele="HLA-DRB1*01:01",
        track=TrackType.CD4,
        output_dir=OUT_DIR / "cd4_ha_drb1_0101",
        cand_core_start=2,  # YVKQNTLKL (P1=Y at 1-based pos 3)
        ref_core_start=2,
        reference_role="wt_neoantigen",
        ref_scrna_p99=0.0,
    )
    dt3 = round(time.perf_counter() - t0, 1)
    print(f"    Done in {dt3}s | status={c_ha.status} | cand_SASA_TCR={m_ha.tcr_facing_sasa_total} | cand_GNM={m_ha.catch_bond_spring_proxy} | bulge_RMSD={c_ha.tcr_backbone_bulge_rmsd} A | elec_cos={c_ha.tcr_electrostatic_cosine}", flush=True)
    report["cd4_ha_drb1_0101_contrast"] = {
        "elapsed_s": dt3,
        "cand_sasa_tcr": m_ha.tcr_facing_sasa_total,
        "ref_sasa_tcr": m_ha_var.tcr_facing_sasa_total,
        "cand_gnm_proxy": m_ha.catch_bond_spring_proxy,
        "ref_gnm_proxy": m_ha_var.catch_bond_spring_proxy,
        **c_ha.__dict__,
    }

    out_json = OUT_DIR / "phase4_live_3d_results.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nPhase 4 live 3D validation complete -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
