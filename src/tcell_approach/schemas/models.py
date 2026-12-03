"""Pydantic schemas enforcing scientific contracts across the dual-track pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TrackType(str, Enum):
    CD8 = "cd8"
    CD4 = "cd4"


class RunTrackMode(str, Enum):
    """CLI / engine execution mode: single track or coupled dual-track CD4+ <-> CD8+."""

    CD8 = "cd8"
    CD4 = "cd4"
    DUAL = "dual"


class RegimeType(str, Enum):
    VIRAL = "viral"
    BACTERIAL = "bacterial"
    FUNGAL = "fungal"
    PARASITIC = "parasitic"
    CANCER = "cancer"
    AUTOIMMUNE = "autoimmune"


class AntigenKinetics(str, Enum):
    """Macroscopic antigen clearance / persistence regime (required for non-fabricated memory fate)."""

    UNKNOWN = "unknown"
    ACUTE_CLEARED = "acute_cleared"
    PRIME_BOOST_VACCINE = "prime_boost_vaccine"
    LATENT_REACTIVATING = "latent_reactivating"
    CHRONIC_PERSISTENT = "chronic_persistent"
    TUMOR_MICROENVIRONMENT = "tumor_microenvironment"


class DeliveryTissueRoute(str, Enum):
    """Anatomical route of priming / infection governing T_RM lodgment niche."""

    UNKNOWN = "unknown"
    SYSTEMIC_IM = "systemic_im"
    MUCOSAL_RESPIRATORY = "mucosal_respiratory"
    MUCOSAL_GUT = "mucosal_gut"
    INTRATUMORAL = "intratumoral"


class CytokineMilieu(str, Enum):
    """Signal 3 cytokine / adjuvant microenvironment governing SLEC vs MPEC/T_CM/T_RM/T_FH/T_EX."""

    UNSPECIFIED = "unspecified"
    BALANCED_MEMORY = "balanced_memory"
    HYPER_INFLAMMATORY_IL12 = "hyper_inflammatory_il12"
    MUCOSAL_TGFB_IL15 = "mucosal_tgfb_il15"
    IMMUNOSUPPRESSIVE_TME = "immunosuppressive_tme"
    GC_TFH_ADJUVANTED = "gc_tfh_adjuvanted"


class HostOntogenyStage(str, Enum):
    """Developmental & ecological stage of the host CD4+ T-cell repertoire (birth -> adult -> aged)."""

    NEONATAL_EARLY = "neonatal_early"  # High thymic Treg/weaning bias, germline-near TCRs, low virome memory
    ADULT_EXPOSOME = "adult_exposome"  # Default neutral population prior: full self+microbiome+virome sculpting
    AGED_INVOLUTION = "aged_involution"  # Thymic involution: contracted naive N_pre, higher reliance on memory/promiscuity


class APCSignal2State(str, Enum):
    """Signal 2/3 microenvironmental context of the presenting APC (explicitly separated from sequence)."""

    MATURE_ADJUVANTED = "mature_adjuvanted"  # Default assay/vaccine prior: full CD80/86-CD28 & CD40L-CD40 licensing
    ACUTE_INFECTION_PAMP = "acute_infection_pamp"  # Strong PAMP/TLR licensing + inflammatory cytokines
    STEADY_STATE_TOLEROGENIC = "steady_state_tolerogenic"  # Signal 1 without Signal 2 -> NFAT-only anergy / pTreg
    TUMOR_CHECKPOINT_INHIBITED = "tumor_checkpoint_inhibited"  # PD-1/PD-L1 + LAG-3 pMHC-II suppression


class HostContext(BaseModel):
    """Explicit host ontogeny, APC Signal 2/3 state, CD4+ operating mode, prior-shift, and memory context."""

    ontogeny_stage: HostOntogenyStage = HostOntogenyStage.ADULT_EXPOSOME
    apc_signal2_state: APCSignal2State = APCSignal2State.MATURE_ADJUVANTED
    cd4_mode: str = "allele_restricted"  # allele_restricted | promiscuous_panel
    exclude_virus_family: str | None = None  # Leak-free exclusion of query's own viral family from virome layer
    calibration_prior_mode: str = "auto"  # auto | assay_balanced | regime_clinical
    target_prevalence: float | None = None  # Optional explicit Bayes prior-shift base rate (0.005..0.995)
    # Orthogonal Step-3 memory fate context (never alters Step-1/2 signal2_modifiers() -> Gate G7 delta=0.0!)
    antigen_kinetics: AntigenKinetics = AntigenKinetics.UNKNOWN
    delivery_tissue_route: DeliveryTissueRoute = DeliveryTissueRoute.UNKNOWN
    cytokine_milieu: CytokineMilieu = CytokineMilieu.UNSPECIFIED
    cd4_help_available: float | None = Field(default=None, ge=0.0, le=1.0)
    prime_boost_doses: int = Field(default=1, ge=1, le=10)

    def signal2_modifiers(self) -> dict[str, float]:
        """Biophysical scaling factors for Signal 2/3 licensing, anergy diversion, and ontogeny sculpting."""
        # Ontogeny sculpting of naive precursor pool, heterologous virome memory, and early Treg bias
        ont_map = {
            HostOntogenyStage.NEONATAL_EARLY: {
                "naive_precursor_scale": 1.10,
                "virome_memory_scale": 0.15,
                "treg_ontogeny_bias": 1.35,
            },
            HostOntogenyStage.ADULT_EXPOSOME: {
                "naive_precursor_scale": 1.00,
                "virome_memory_scale": 1.00,
                "treg_ontogeny_bias": 1.00,
            },
            HostOntogenyStage.AGED_INVOLUTION: {
                "naive_precursor_scale": 0.62,
                "virome_memory_scale": 1.25,
                "treg_ontogeny_bias": 1.05,
            },
        }[self.ontogeny_stage]

        # Signal 2 costimulation vs coinhibition / anergy diversion
        apc_map = {
            APCSignal2State.MATURE_ADJUVANTED: {
                "signal2_licensing": 1.00,
                "anergy_diversion": 0.00,
                "ptreg_microenv_scale": 1.00,
            },
            APCSignal2State.ACUTE_INFECTION_PAMP: {
                "signal2_licensing": 1.15,
                "anergy_diversion": 0.00,
                "ptreg_microenv_scale": 0.70,
            },
            APCSignal2State.STEADY_STATE_TOLEROGENIC: {
                "signal2_licensing": 0.28,
                "anergy_diversion": 0.65,
                "ptreg_microenv_scale": 1.50,
            },
            APCSignal2State.TUMOR_CHECKPOINT_INHIBITED: {
                "signal2_licensing": 0.55,
                "anergy_diversion": 0.35,
                "ptreg_microenv_scale": 1.25,
            },
        }[self.apc_signal2_state]
        return {**ont_map, **apc_map}

    def memory_context_modifiers(self) -> dict[str, float]:
        """Orthogonal Step-3 memory-fate scaling factors (strictly separated from Step-1/2 activation)."""
        # Ontogeny effect on contraction survival & T_CM/T_FH programming (Smith 2018; Goronzy 2019)
        ont_mem = {
            HostOntogenyStage.NEONATAL_EARLY: {"ont_mpec_scale": 0.68, "ont_slec_push": 1.35, "ont_tfh_scale": 0.72},
            HostOntogenyStage.ADULT_EXPOSOME: {"ont_mpec_scale": 1.00, "ont_slec_push": 1.00, "ont_tfh_scale": 1.00},
            HostOntogenyStage.AGED_INVOLUTION: {"ont_mpec_scale": 0.74, "ont_slec_push": 1.20, "ont_tfh_scale": 0.70},
        }[self.ontogeny_stage]

        # Signal 3 cytokine / adjuvant axis
        cyto = {
            CytokineMilieu.UNSPECIFIED: {"slec_drive": 1.00, "tcm_drive": 1.00, "trm_drive": 1.00, "tfh_drive": 1.00, "tex_drive": 1.00},
            CytokineMilieu.BALANCED_MEMORY: {"slec_drive": 0.75, "tcm_drive": 1.25, "trm_drive": 1.00, "tfh_drive": 1.10, "tex_drive": 0.85},
            CytokineMilieu.HYPER_INFLAMMATORY_IL12: {"slec_drive": 1.55, "tcm_drive": 0.72, "trm_drive": 0.90, "tfh_drive": 0.65, "tex_drive": 1.15},
            CytokineMilieu.MUCOSAL_TGFB_IL15: {"slec_drive": 0.80, "tcm_drive": 0.95, "trm_drive": 1.50, "tfh_drive": 0.90, "tex_drive": 0.95},
            CytokineMilieu.IMMUNOSUPPRESSIVE_TME: {"slec_drive": 0.90, "tcm_drive": 0.60, "trm_drive": 0.85, "tfh_drive": 0.70, "tex_drive": 1.45},
            CytokineMilieu.GC_TFH_ADJUVANTED: {"slec_drive": 0.70, "tcm_drive": 1.20, "trm_drive": 0.90, "tfh_drive": 1.45, "tex_drive": 0.85},
        }[self.cytokine_milieu]

        # Anatomical route effect on T_RM niche
        route_trm = {
            DeliveryTissueRoute.UNKNOWN: 0.55,
            DeliveryTissueRoute.SYSTEMIC_IM: 0.35,
            DeliveryTissueRoute.MUCOSAL_RESPIRATORY: 1.00,
            DeliveryTissueRoute.MUCOSAL_GUT: 0.95,
            DeliveryTissueRoute.INTRATUMORAL: 0.85,
        }[self.delivery_tissue_route]

        # Prime-boost spaced dosing bonus (saturating; overly dense boosts >4 nudge T_EM over T_CM)
        doses = max(1, int(self.prime_boost_doses))
        boost_dur = min(1.30, 1.0 + 0.14 * min(3, doses - 1))
        boost_tem = min(1.45, 1.0 + 0.15 * min(4, doses - 1))

        return {**ont_mem, **cyto, "route_trm_niche": route_trm, "boost_durability_scale": boost_dur, "boost_tem_scale": boost_tem}


class AlleleEvidenceTier(str, Enum):
    TIER_A_DIRECT_HIGH = "TIER_A_DIRECT_HIGH"
    TIER_B_DIRECT_LOW = "TIER_B_DIRECT_LOW"
    TIER_C_PAN_EXTRAPOLATED_NEAR = "TIER_C_PAN_EXTRAPOLATED_NEAR"
    TIER_D_PAN_EXTRAPOLATED_FAR = "TIER_D_PAN_EXTRAPOLATED_FAR"
    UNSUPPORTED_BY_BACKEND = "UNSUPPORTED_BY_BACKEND"


class DiagnosticFlag(str, Enum):
    """Explicit missing-context, safety, and biological limit flags."""

    CTX_MISSING_EXPRESSION = "CTX_MISSING_EXPRESSION"
    CTX_MISSING_TUMOR_GIE = "CTX_MISSING_TUMOR_GIE"
    CTX_PTM_INTERFERENCE_RISK = "CTX_PTM_INTERFERENCE_RISK"
    CTX_CROSS_PRIMING_BLIND = "CTX_CROSS_PRIMING_BLIND"
    CTX_COMPETITION_UNMODELED = "CTX_COMPETITION_UNMODELED"
    CTX_TREG_SELF_HOMOLOGY = "CTX_TREG_SELF_HOMOLOGY"
    CTX_DARK_PEPTIDOME_BLIND = "CTX_DARK_PEPTIDOME_BLIND"
    CTX_HOST_STATE_UNOBSERVED = "CTX_HOST_STATE_UNOBSERVED"
    FLAG_3D_MEP_UNVERIFIED = "3D_MEP_UNVERIFIED"
    FLAG_PTM_UNVERIFIED = "PTM_UNVERIFIED"
    FLAG_UNSUPPORTED_MODIFICATION = "UNSUPPORTED_MODIFICATION"
    FLAG_LOW_COMPLEXITY_DECOY = "LOW_COMPLEXITY_DECOY"
    FLAG_TANDEM_REPEAT_DECOY = "TANDEM_REPEAT_DECOY"
    FLAG_DQ_TRANS_EXCLUDED = "DQ_TRANS_EXCLUDED"
    FLAG_DP_INVERTED_BINDING = "DP_INVERTED_BINDING"
    FLAG_ALLELE_LOW_EVIDENCE_EQUITY = "ALLELE_LOW_EVIDENCE_EQUITY"
    FLAG_HLA_LOH_LOST = "HLA_LOH_LOST"
    FLAG_HYPERCONSERVED_DECOY_RISK = "HYPERCONSERVED_DECOY_RISK"
    FLAG_PREEXISTING_IMPRINTING_RISK = "PREEXISTING_IMPRINTING_RISK"
    FLAG_ENDEMIC_IGE_RISK = "ENDEMIC_IGE_RISK"
    FLAG_TH17_CROSS_IMMUNOPATHOLOGY_RISK = "TH17_CROSS_IMMUNOPATHOLOGY_RISK"
    FLAG_BCR_FOOTPRINT_OCCLUDED = "BCR_FOOTPRINT_OCCLUDED"
    FLAG_ABSTAIN_OOD = "ABSTAIN_OOD"
    FLAG_NONCANONICAL_LENGTH = "NONCANONICAL_LENGTH"
    FLAG_HLA_C_LOW_EXPRESSION = "HLA_C_LOW_EXPRESSION"
    FLAG_3D_STRUCTURAL_MIMICRY_VETO = "3D_STRUCTURAL_MIMICRY_VETO"
    FLAG_FREE_CYSTEINE_ARTIFACT = "FREE_CYSTEINE_ARTIFACT"
    FLAG_ANERGY_SIGNAL1_ONLY_RISK = "ANERGY_SIGNAL1_ONLY_RISK"
    FLAG_IMMUNE_CAMOUFLAGE_TREG = "IMMUNE_CAMOUFLAGE_TREG"
    FLAG_AUTOIMMUNE_VITAL_ORGAN_TRA = "AUTOIMMUNE_VITAL_ORGAN_TRA"
    FLAG_GILT_DISULFIDE_DEPENDENCE = "GILT_DISULFIDE_DEPENDENCE"
    # Step-3 Orthogonal Memory Fate & Cross-Track Cooperation Flags
    CTX_MEMORY_KINETICS_UNOBSERVED = "CTX_MEMORY_KINETICS_UNOBSERVED"
    CTX_MEMORY_ROUTE_UNOBSERVED = "CTX_MEMORY_ROUTE_UNOBSERVED"
    CTX_CD4_HELP_UNOBSERVED = "CTX_CD4_HELP_UNOBSERVED"
    FLAG_TRM_CONSTITUTIVE_PROTEASOME_BLIND = "TRM_CONSTITUTIVE_PROTEASOME_BLIND"
    FLAG_C20S_ONLY_DC_SHREDDED = "C20S_ONLY_DC_SHREDDED"
    FLAG_CD8_UNHELPED_MEMORY_DEFECT = "CD8_UNHELPED_MEMORY_DEFECT"
    FLAG_TREG_HELP_ANTAGONISM = "TREG_HELP_ANTAGONISM"
    FLAG_TERMINAL_EXHAUSTION_RISK = "TERMINAL_EXHAUSTION_RISK"
    FLAG_MEMORY_INFLATION_CANDIDATE = "MEMORY_INFLATION_CANDIDATE"
    FLAG_TFH_BCR_OCCLUDED_MEMORY_LOSS = "TFH_BCR_OCCLUDED_MEMORY_LOSS"


class CompetingCore(BaseModel):
    """Alternative MHC-II binding core register (canonical or C->N inverted)."""

    core_9mer: str
    start_idx: int
    orientation: int = 1  # +1 canonical N->C, -1 inverted C->N
    score: float


class PeptideCandidate(BaseModel):
    """Input peptide-HLA candidate enriched with optional biological context."""

    peptide: str
    allele: str
    track: TrackType
    regime: RegimeType
    source_protein_id: str = "unknown"
    source_position: int | None = None
    flank_n: str = ""
    flank_c: str = ""
    wt_peptide: str | None = None

    # Optional omics / tumor / pathogen context
    tpm: float | None = None
    vaf: float | None = None
    ccf: float | None = None
    hla_loh_lost: bool | None = None
    b2m_jak_tap_altered: bool | None = None
    is_oncogene: bool = False
    in_presentation_hotspot: bool = False
    protein_half_life_class: str = "unknown"  # unstable_drip | stable_mature | unknown
    subcellular_loc: str = "unknown"  # secreted | surface | endosomal | cytosolic | nuclear | unknown
    kinetic_phase: str = "unknown"  # IE | E | L | human_stage | vector_stage | invasive_stage | unknown
    is_multigene_variable_family: bool = False
    is_hyperconserved_pathogen_epitope: bool = False
    is_commensal_colonizer_surface: bool = False
    is_helminth_secreted: bool = False
    is_noncanonical_nuorf: bool = False
    is_intracellular_bacteria: bool | None = None

    # Optional 3D source antigen context (CPU PDB/AlphaFold DB)
    pdb_path: str | None = None
    pdb_chain: str = "A"
    bcell_epitope_residues: list[int] = Field(default_factory=list)
    bcell_scores_by_res: dict[int, float] = Field(default_factory=dict)

    # Optional experimental metadata (for training / evaluation)
    label: int | None = None
    assay_type: str | None = None  # elispot | multimer | ics | aim_arte | proliferation | unknown
    n_donors_tested: int | None = None
    n_donors_responded: int | None = None
    # Optional Step-3 memory fate & cross-track physical linkage metadata
    construct_id: str | None = None  # Shared vaccine mRNA/vector/construct ID for linked CD4-CD8 help
    constitutive_proteasome_score: float | None = None  # Optional precomputed c20S cleavage score [0,1]
    expression_persistence_phase: str = "unknown"  # transient_early | persistent_constitutive | latent_reactivating | subclonal_or_silenced | unknown
    tissue_expression_compartment: str = "unknown"  # lymphoid | respiratory_epithelium | gut_mucosa | solid_tumor | systemic_parenchyma | unknown
    memory_label: int | None = None  # 1=durable memory retained, 0=contracted/lost
    memory_phenotype_label: str | None = None  # tscm_tcm | tem | trm | tfh_mem | tpex | tex | slec
    timepoint_days: int | None = None


class HLAPrediction(BaseModel):
    """Standardized output across academic, open-source, and external TSV HLA backbones."""

    peptide: str
    canonical_allele: str
    raw_allele: str
    track: TrackType
    backbone_name: str
    backbone_version: str = "unknown"
    status: str = "OK"  # OK | UNSUPPORTED_BY_BACKEND | EXCLUDED_DQ_TRANS | UNSUPPORTED_MODIFICATION

    rank_el: float | None = None  # percentile rank (0.0 - 100.0; lower is stronger)
    rank_ba: float | None = None
    score_el: float | None = None  # [0, 1]
    score_ba: float | None = None
    ic50_nm: float | None = None

    # Alignment / core / flanking (especially critical for MHC-II and multi-length MHC-I)
    binding_core_9mer: str | None = None
    core_start_idx: int = 0
    core_rel: float | None = None
    orientation: int = 1  # +1 N->C, -1 C->N inverted
    pfr_n: str = ""
    pfr_c: str = ""
    competing_cores: list[CompetingCore] = Field(default_factory=list)
    # NetMHCpan-4.2 native bulge/gap alignment coordinates (8-14mer MHC-I)
    bulge_ip: int = 0
    bulge_il: int = 0
    gap_gp: int = 0
    gap_gl: int = 0

    # Optional auxiliary backbone outputs & provenance distances
    stability_t_half_h: float | None = None
    rank_stab: float | None = None
    distance_to_train: float | None = None
    stab_distance_to_train: float | None = None
    processing_score: float | None = None
    wt_rank_el: float | None = None
    wt_rank_ba: float | None = None
    wt_ic50_nm: float | None = None
    wt_stability_t_half_h: float | None = None
    backbone_agreement_std: float | None = None
    dual_backbone_core_agree: float | None = None


class AlleleMappingRecord(BaseModel):
    """Auditable canonicalization trace for every HLA allele."""

    raw_allele: str
    canonical_allele: str
    locus: str
    resolution_rule: str
    evidence_tier: AlleleEvidenceTier
    training_ligand_count: int
    pseudosequence_distance: float
    is_dq_trans_only: bool = False
    is_dp_inverted_permissive: bool = False
    status: str = "OK"


class MemoryFatePrediction(BaseModel):
    """Orthogonal Step-3 post-activation memory fate decomposition (attached without altering Step-1/2)."""

    # Conditional probability of surviving contraction into durable functional memory given activation
    p_memory_durable: float
    # Joint population probability: p_activation * p_memory_durable
    p_pop_durable_memory: float
    # Conditional fate simplex & specialized memory heads
    p_tcm_tscm: float
    p_trm_potential: float | None = None  # Abstained (None) when delivery_tissue_route == UNKNOWN (Gate M4!)
    p_trm_constitutive_visibility: float  # Epitope-intrinsic i20S<->c20S priming-to-tissue recall concordance
    p_tem_inflation: float
    p_tfh_memory: float | None = None  # CD4+ germinal-center helper memory (None for CD8+)
    p_exhaustion_risk: float | None = None  # Terminal T_EX risk (None when antigen_kinetics == UNKNOWN, Gate M4!)
    p_tpex_stem_potential: float | None = None  # Checkpoint-rescuable T_PEX stem pool (None when kinetics UNKNOWN)
    p_slec_attrition_risk: float
    # Cross-track CD4+ <-> CD8+ cDC1 licensing telemetry
    cd4_help_licensing_score: float | None = None
    linked_antigen_group_id: str | None = None
    linked_cd4_epitopes: list[str] = Field(default_factory=list)
    bystander_treg_suppression: float = 0.0
    # Biophysical memory diagnostics & abstention telemetry
    dominant_memory_fate: str = "tcm_tscm"
    memory_epistemic_uncertainty: float = 0.25
    memory_abstained_context_heads: list[str] = Field(default_factory=list)
    memory_axis_contributions: dict[str, float] = Field(default_factory=dict)
    memory_diagnostic_flags: list[str] = Field(default_factory=list)


class IntegrativePrediction(BaseModel):
    """Honest, decomposed dual-head output for scientific study and pipeline triage."""

    peptide: str
    canonical_allele: str
    track: TrackType
    regime: RegimeType
    source_protein_id: str = "unknown"
    status: str = "OK"

    # Head A: Calibrated presentation probability (deterministic biophysical component)
    p_presentation: float

    # Head B: Expected population response fraction (Beta-Binomial stochastic component)
    p_pop_response: float
    p_pop_low: float
    p_pop_high: float
    aleatoric_variance: float  # irreducible p*(1-p)
    epistemic_uncertainty: float
    abstain_ood: bool = False

    # Decoupled CD4+ functional outputs (None for CD8+)
    p_teff: float | None = None
    p_treg_risk: float | None = None
    p_tfh_b_help: float | None = None
    p_anergy_risk: float | None = None
    p_autoimmune_safety_risk: float | None = None

    # Auditable mechanism breakdown (log-odds / SHAP contributions per axis)
    axis_contributions: dict[str, float] = Field(default_factory=dict)

    # Self-tolerance & safety traceability
    nearest_self_peptide: str | None = None
    nearest_self_gene: str | None = None
    nearest_self_tcr_similarity: float | None = None
    nearest_self_scrna_p99_critical: float | None = None
    nearest_self_ms_confirmed: bool = False
    janus_tcr_degeneracy: int = 0
    secondary_register_self_risk: float = 0.0

    # Provenance, equity, and diagnostic flags
    allele_evidence_tier: AlleleEvidenceTier = AlleleEvidenceTier.TIER_C_PAN_EXTRAPOLATED_NEAR
    diagnostic_flags: list[str] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)
    # Optional orthogonal Step-3 memory fate object (None on legacy single-track Step-1/2 runs -> Gate G7 delta=0.0!)
    memory_fate: MemoryFatePrediction | None = None


class PortfolioResult(BaseModel):
    """Selected multi-epitope portfolio with coverage, co-licensing, and memory resilience guarantees."""

    selected_candidates: list[IntegrativePrediction]
    expected_active_count: float
    prob_at_least_k_active: float
    k_target: int
    unique_alleles: list[str]
    unique_proteins: list[str]
    regional_spc90: dict[str, float]
    max_treg_risk: float
    optimized_concatenation: str | None = None
    junctional_neoepitope_score: float | None = None
    # Optional dual-track & durable-memory portfolio telemetry
    portfolio_objective: str = "acute"
    expected_durable_memory_count: float | None = None
    prob_at_least_k_durable_memory: float | None = None
    co_licensed_cd8_fraction: float | None = None
    regional_spc90_cd8: dict[str, float] | None = None
    regional_spc90_cd4: dict[str, float] | None = None
    regional_spc90_co_licensed: dict[str, float] | None = None


class RunManifest(BaseModel):
    """Cryptographic provenance manifest saved alongside every reproducible run."""

    run_id: str
    timestamp_utc: str
    package_version: str
    engine_version: str = "auto"
    track: TrackType | RunTrackMode
    regime: RegimeType
    imgt_hla_version: str
    imgt_hla_sha256: str
    input_hashes: dict[str, str] = Field(default_factory=dict)
    backbone_versions: dict[str, str] = Field(default_factory=dict)
    allele_mappings: list[AlleleMappingRecord] = Field(default_factory=list)
    funnel_counts: dict[str, int] = Field(default_factory=dict)
    regional_spc90: dict[str, float] = Field(default_factory=dict)
    cpu_info: dict[str, Any] = Field(default_factory=dict)
    prng_seed: int = 42
