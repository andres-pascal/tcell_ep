"""Strict HLA canonicalization, zero-silent-drop policy, and HLAEquity telemetry.

Implements:
- Canonical 4-digit and alpha-beta heterodimer parsing (uses mhcgnomes if installed,
  with deterministic regex/IMGT fallback).
- Default exclusion of non-physiological trans-only HLA-DQ pairs (Nilsson et al., 2023).
- Flagging of HLA-DP alleles permissive for C->N inverted binding (Racle et al., 2023).
- Curated allele_evidence_tier (TIER_A..D) and macro-regional sPC90 population equity
  reporting inspired by HLAEquity (Conev et al., iScience 2024).
"""

from __future__ import annotations

import re

from tcell_approach.schemas import AlleleEvidenceTier, AlleleMappingRecord

try:
    import mhcgnomes  # type: ignore[import-not-found]

    _HAS_MHCGNOMES = True
except ImportError:
    _HAS_MHCGNOMES = False

# Curated training support counts & pseudosequence distance proxies across major Class I & II alleles
# Reflects empirical coverage disparities documented in HLAEquity (Conev et al., 2024) and NetMHCpan/IIpan
ALLELE_EVIDENCE_TABLE: dict[str, tuple[int, float]] = {
    # Class I (training_ligand_count, min_pseudosequence_dist)
    "HLA-A*02:01": (48000, 0.00),
    "HLA-A*01:01": (16500, 0.00),
    "HLA-A*03:01": (19000, 0.00),
    "HLA-A*11:01": (14000, 0.00),
    "HLA-A*24:02": (13500, 0.00),
    "HLA-A*26:01": (5200, 0.00),
    "HLA-A*68:01": (4800, 0.00),
    "HLA-A*02:06": (2600, 0.00),
    "HLA-A*29:02": (3400, 0.00),
    "HLA-A*31:01": (3100, 0.00),
    "HLA-A*32:01": (2800, 0.00),
    "HLA-A*33:01": (1900, 0.00),
    "HLA-A*68:02": (3600, 0.00),
    "HLA-A*23:01": (420, 0.08),   # Frequent in Sub-Saharan Africa, lower training support
    "HLA-A*30:01": (310, 0.09),   # Frequent in Sub-Saharan Africa
    "HLA-A*30:02": (380, 0.09),   # Frequent in Sub-Saharan Africa
    "HLA-A*33:03": (290, 0.10),   # Frequent in East/South Asia & Africa
    "HLA-A*74:01": (0, 0.24),     # Extrapolated far — African population equity gap
    "HLA-B*07:02": (21000, 0.00),
    "HLA-B*08:01": (12000, 0.00),
    "HLA-B*15:01": (9500, 0.00),
    "HLA-B*18:01": (5400, 0.00),
    "HLA-B*27:05": (8900, 0.00),
    "HLA-B*35:01": (11000, 0.00),
    "HLA-B*35:03": (2800, 0.00),
    "HLA-B*38:01": (2100, 0.00),
    "HLA-B*39:01": (2400, 0.00),
    "HLA-B*40:01": (10500, 0.00),
    "HLA-B*40:02": (4600, 0.00),
    "HLA-B*44:02": (9200, 0.00),
    "HLA-B*44:03": (7800, 0.00),
    "HLA-B*44:05": (3100, 0.00),
    "HLA-B*45:01": (1800, 0.00),
    "HLA-B*49:01": (2100, 0.00),
    "HLA-B*50:01": (1600, 0.00),
    "HLA-B*51:01": (6200, 0.00),
    "HLA-B*57:01": (6800, 0.00),
    "HLA-B*58:01": (3200, 0.00),
    "HLA-B*53:01": (450, 0.07),   # West African prevalence
    "HLA-B*15:03": (180, 0.12),   # Sub-Saharan African prevalence
    "HLA-B*42:01": (0, 0.22),     # Extrapolated far
    "HLA-C*03:03": (1800, 0.00),
    "HLA-C*03:04": (2200, 0.00),
    "HLA-C*04:01": (2100, 0.00),
    "HLA-C*05:01": (2400, 0.00),
    "HLA-C*06:02": (2400, 0.00),
    "HLA-C*07:01": (1900, 0.00),
    "HLA-C*07:02": (2300, 0.00),
    "HLA-C*08:02": (1500, 0.00),
    "HLA-C*12:03": (1700, 0.00),
    "HLA-C*14:02": (1200, 0.00),
    "HLA-C*15:02": (1300, 0.00),
    "HLA-C*16:01": (160, 0.11),
    "HLA-C*17:01": (0, 0.26),     # Extrapolated far
    # Class II
    "HLA-DRB1*01:01": (35000, 0.00),
    "HLA-DRB1*01:02": (3200, 0.00),
    "HLA-DRB1*03:01": (18000, 0.00),
    "HLA-DRB1*04:01": (24000, 0.00),
    "HLA-DRB1*04:04": (7400, 0.00),
    "HLA-DRB1*04:05": (6100, 0.00),
    "HLA-DRB1*07:01": (21000, 0.00),
    "HLA-DRB1*08:01": (5200, 0.00),
    "HLA-DRB1*09:01": (6800, 0.00),
    "HLA-DRB1*10:01": (3400, 0.00),
    "HLA-DRB1*11:01": (16000, 0.00),
    "HLA-DRB1*11:04": (4100, 0.00),
    "HLA-DRB1*12:01": (4500, 0.00),
    "HLA-DRB1*13:01": (9500, 0.00),
    "HLA-DRB1*13:02": (6900, 0.00),
    "HLA-DRB1*14:01": (3800, 0.00),
    "HLA-DRB1*15:01": (22000, 0.00),
    "HLA-DRB1*15:02": (3500, 0.00),
    "HLA-DRB1*16:01": (2900, 0.00),
    "HLA-DRB1*08:04": (0, 0.25),  # African / Latin American Indigenous
    "HLA-DRB1*14:02": (85, 0.16), # Indigenous Americas
    "HLA-DRB3*01:01": (12500, 0.00),  # DR52 cis-haplotype (DR3/11/12/13/14)
    "HLA-DRB3*02:02": (14000, 0.00),  # ~30-40% global carrier frequency
    "HLA-DRB3*03:01": (6200, 0.00),
    "HLA-DRB4*01:01": (9800, 0.00),   # DR53 cis-haplotype (DR4/7/9)
    "HLA-DRB4*01:03": (7500, 0.00),
    "HLA-DRB5*01:01": (15500, 0.00),  # DR51 cis-haplotype (DR15/16)
    "HLA-DRB5*02:02": (2400, 0.00),
    "HLA-DQA1*05:01-DQB1*02:01": (11000, 0.00),  # DQ2.5
    "HLA-DQA1*03:01-DQB1*03:02": (9000, 0.00),   # DQ8
    "HLA-DQA1*01:02-DQB1*06:02": (8500, 0.00),   # DQ6.2
    "HLA-DQA1*05:05-DQB1*03:01": (7200, 0.00),
    "HLA-DQA1*02:01-DQB1*02:02": (5500, 0.00),
    "HLA-DPA1*01:03-DPB1*04:01": (18000, 0.00),
    "HLA-DPA1*01:03-DPB1*04:02": (12000, 0.00),
    "HLA-DPA1*02:01-DPB1*01:01": (9500, 0.00),
    "HLA-DPA1*02:02-DPB1*02:02": (4200, 0.00),   # Up to 25.3% inverted C->N binding
    "HLA-DPA1*02:01-DPB1*05:01": (6100, 0.00),
}

# Known HLA-DP alpha chains permissive for C->N inverted binding (Racle et al., Immunity 2023)
DP_INVERTED_PERMISSIVE_ALPHA = {"DPA1*02:01", "DPA1*02:02", "DPA1*02:07"}

# Known physiologically non-forming / non-functional trans-only HLA-DQ pairs (Nilsson et al., 2023)
# DQA1*01 (group 1) does not stably pair in trans with DQB1*02/03/04 (group 2), and vice versa.
DQ_ALPHA_GROUP1 = {"01"}
DQ_BETA_GROUP1 = {"05", "06"}
DQ_ALPHA_GROUP2 = {"02", "03", "04", "05", "06"}
DQ_BETA_GROUP2 = {"02", "03", "04"}

# Representative AFND-derived allele frequencies across 5 macro-regions for equity auditing (sPC90)
REGIONAL_ALLELE_FREQS: dict[str, dict[str, float]] = {
    "Europe": {
        "HLA-A*02:01": 0.27, "HLA-A*01:01": 0.16, "HLA-A*03:01": 0.14, "HLA-A*24:02": 0.09,
        "HLA-A*11:01": 0.06, "HLA-B*07:02": 0.13, "HLA-B*08:01": 0.11, "HLA-B*44:02": 0.09,
        "HLA-B*35:01": 0.06, "HLA-C*07:01": 0.15, "HLA-C*07:02": 0.14, "HLA-C*04:01": 0.11,
        "HLA-DRB1*15:01": 0.14, "HLA-DRB1*03:01": 0.12, "HLA-DRB1*07:01": 0.13, "HLA-DRB1*04:01": 0.10,
        "HLA-DRB1*01:01": 0.09, "HLA-DRB1*11:01": 0.09, "HLA-DPA1*01:03-DPB1*04:01": 0.40,
        "HLA-DQA1*05:01-DQB1*02:01": 0.12,
    },
    "Sub_Saharan_Africa": {
        "HLA-A*02:01": 0.11, "HLA-A*23:01": 0.11, "HLA-A*30:01": 0.10, "HLA-A*30:02": 0.08,
        "HLA-A*68:01": 0.06, "HLA-A*74:01": 0.06, "HLA-B*53:01": 0.11, "HLA-B*15:03": 0.09,
        "HLA-B*58:01": 0.07, "HLA-B*42:01": 0.07, "HLA-B*07:02": 0.05, "HLA-C*04:01": 0.16,
        "HLA-C*07:01": 0.12, "HLA-C*17:01": 0.08, "HLA-DRB1*15:01": 0.07, "HLA-DRB1*11:01": 0.11,
        "HLA-DRB1*13:01": 0.09, "HLA-DRB1*03:01": 0.08, "HLA-DRB1*08:04": 0.06,
        "HLA-DPA1*02:01-DPB1*01:01": 0.24, "HLA-DQA1*05:01-DQB1*02:01": 0.08,
    },
    "East_South_Asia": {
        "HLA-A*11:01": 0.23, "HLA-A*24:02": 0.22, "HLA-A*02:01": 0.12, "HLA-A*33:03": 0.10,
        "HLA-A*01:01": 0.05, "HLA-B*40:01": 0.12, "HLA-B*15:01": 0.08, "HLA-B*58:01": 0.08,
        "HLA-B*35:01": 0.07, "HLA-C*07:02": 0.16, "HLA-C*04:01": 0.10, "HLA-C*06:02": 0.09,
        "HLA-DRB1*15:01": 0.12, "HLA-DRB1*07:01": 0.11, "HLA-DRB1*04:01": 0.05, "HLA-DRB1*11:01": 0.06,
        "HLA-DPA1*02:02-DPB1*05:01": 0.28, "HLA-DPA1*02:02-DPB1*02:02": 0.08,
        "HLA-DPA1*01:03-DPB1*04:01": 0.12, "HLA-DQA1*03:01-DQB1*03:02": 0.11,
    },
    "Latin_America_Indigenous": {
        "HLA-A*02:01": 0.24, "HLA-A*24:02": 0.18, "HLA-A*68:01": 0.10, "HLA-A*03:01": 0.06,
        "HLA-A*01:01": 0.05, "HLA-B*35:01": 0.15, "HLA-B*40:01": 0.09, "HLA-B*44:03": 0.06,
        "HLA-B*07:02": 0.06, "HLA-C*04:01": 0.19, "HLA-C*07:02": 0.17, "HLA-DRB1*04:01": 0.08,
        "HLA-DRB1*14:02": 0.13, "HLA-DRB1*08:04": 0.07, "HLA-DRB1*07:01": 0.08, "HLA-DRB1*15:01": 0.07,
        "HLA-DPA1*01:03-DPB1*04:02": 0.35, "HLA-DQA1*03:01-DQB1*03:02": 0.22,
    },
    "Oceania": {
        "HLA-A*24:02": 0.28, "HLA-A*11:01": 0.18, "HLA-A*02:01": 0.12, "HLA-B*40:01": 0.14,
        "HLA-B*15:01": 0.09, "HLA-B*56:01": 0.09, "HLA-C*04:01": 0.15, "HLA-C*07:02": 0.14,
        "HLA-DRB1*15:01": 0.13, "HLA-DRB1*11:01": 0.11, "HLA-DRB1*04:01": 0.07,
        "HLA-DPA1*01:03-DPB1*04:01": 0.25, "HLA-DQA1*05:05-DQB1*03:01": 0.18,
    },
}

_TWO_DIGIT_DEFAULTS = {
    "HLA-A*02": "HLA-A*02:01",
    "HLA-A*01": "HLA-A*01:01",
    "HLA-A*03": "HLA-A*03:01",
    "HLA-B*07": "HLA-B*07:02",
    "HLA-B*08": "HLA-B*08:01",
    "HLA-DRB1*04": "HLA-DRB1*04:01",
}

_G_P_GROUP_PATTERN = re.compile(r"([GP])$")
_SINGLE_ALLELE_RE = re.compile(
    r"^(?:HLA-)?(?P<gene>A|B|C|DRB[1345]|DQA1|DQB1|DPA1|DPB1)\*?(?P<f1>\d{2})(?::?(?P<f2>\d{2,3}))?(?::\d{2,3})*(?P<gp>[GP])?$",
    re.IGNORECASE,
)


def _classify_evidence_tier(canonical: str) -> tuple[AlleleEvidenceTier, int, float]:
    if canonical in ALLELE_EVIDENCE_TABLE:
        n_lig, dist = ALLELE_EVIDENCE_TABLE[canonical]
    else:
        # Unknown/rare allele extrapolated via pan-allele pseudosequence
        n_lig, dist = (0, 0.22)
    if n_lig >= 500:
        return AlleleEvidenceTier.TIER_A_DIRECT_HIGH, n_lig, dist
    if n_lig >= 1:
        return AlleleEvidenceTier.TIER_B_DIRECT_LOW, n_lig, dist
    if dist <= 0.15:
        return AlleleEvidenceTier.TIER_C_PAN_EXTRAPOLATED_NEAR, n_lig, dist
    return AlleleEvidenceTier.TIER_D_PAN_EXTRAPOLATED_FAR, n_lig, dist


def _is_dq_trans_incompatible(alpha_canon: str, beta_canon: str) -> bool:
    """Detect structurally non-forming trans-only DQ heterodimers (Nilsson et al., 2023)."""
    ma = _SINGLE_ALLELE_RE.match(alpha_canon)
    mb = _SINGLE_ALLELE_RE.match(beta_canon)
    if not ma or not mb:
        return False
    a_f1, b_f1 = ma.group("f1"), mb.group("f1")
    if a_f1 in DQ_ALPHA_GROUP1 and b_f1 in DQ_BETA_GROUP2:
        return True
    if a_f1 in DQ_ALPHA_GROUP2 and b_f1 in DQ_BETA_GROUP1:
        return True
    return False


def _parse_single_chain(raw: str, allow_2digit: bool = False) -> tuple[str, str, str]:
    cleaned = raw.strip().upper().replace("_", "-")
    if _HAS_MHCGNOMES:
        try:
            parsed = mhcgnomes.parse(cleaned, raise_on_error=False)
            if parsed is not None and hasattr(parsed, "to_string"):
                s = parsed.to_string()
                m = _SINGLE_ALLELE_RE.match(s)
                if m and m.group("f2"):
                    gene = m.group("gene").upper()
                    return f"HLA-{gene}*{m.group('f1')}:{m.group('f2')}", gene, "mhcgnomes_4digit"
        except Exception:
            pass

    m = _SINGLE_ALLELE_RE.match(cleaned)
    if not m:
        raise ValueError(f"Unparseable HLA allele: '{raw}'")
    gene = m.group("gene").upper()
    f1 = m.group("f1")
    f2 = m.group("f2")
    gp = m.group("gp")

    if not f2:
        key = f"HLA-{gene}*{f1}"
        if not allow_2digit:
            raise ValueError(
                f"Ambiguous 2-digit HLA allele '{raw}' rejected (set allow_2digit_expansion=True to override)."
            )
        expanded = _TWO_DIGIT_DEFAULTS.get(key, f"{key}:01")
        return expanded, gene, "2digit_expanded_with_warning"

    rule = f"group_{gp}_trimmed_to_4digit" if gp else "strict_4digit"
    return f"HLA-{gene}*{f1}:{f2}", gene, rule


def canonicalize_allele(
    raw_allele: str,
    allow_2digit_expansion: bool = False,
    exclude_dq_trans_only: bool = True,
) -> AlleleMappingRecord:
    """Canonicalize Class I or Class II (including DQ/DP heterodimers & invariant DRA*01:01/DRB) with full audit trace."""
    text = raw_allele.strip()
    # Strip invariant HLA-DRA*01:01 / HLA-DRA*01:02 alpha prefix from DR heterodimer notation (common in IEDB tetramers)
    dra_match = re.match(r"^(?:HLA-)?DRA\*?01:?0[12][-/_](?:HLA-)?(DRB[1345].*)$", text, re.IGNORECASE)
    if dra_match:
        text = f"HLA-{dra_match.group(1)}"
    # Handle heterodimers separated by '-', '/', or '_'
    # e.g., HLA-DQA1*05:01-DQB1*02:01, DQA10501-DQB10201, HLA-DPA1*02:02/DPB1*02:02
    pair_match = re.match(
        r"^(?:HLA-)?(?P<a>D[QP]A1\*?\d{2}:?\d{2,3}[GP]?)[-/_](?:HLA-)?(?P<b>D[QP]B1\*?\d{2}:?\d{2,3}[GP]?)$",
        text,
        re.IGNORECASE,
    )
    if pair_match:
        a_canon, a_gene, a_rule = _parse_single_chain(pair_match.group("a"), allow_2digit_expansion)
        b_canon, b_gene, b_rule = _parse_single_chain(pair_match.group("b"), allow_2digit_expansion)
        a_short = a_canon.replace("HLA-", "")
        b_short = b_canon.replace("HLA-", "")
        canonical = f"HLA-{a_short}-{b_short}"
        locus = "HLA-DQ" if a_gene.startswith("DQ") else "HLA-DP"
        is_dq_trans = locus == "HLA-DQ" and _is_dq_trans_incompatible(a_canon, b_canon)
        is_dp_inv = locus == "HLA-DP" and a_short in DP_INVERTED_PERMISSIVE_ALPHA
        tier, n_lig, dist = _classify_evidence_tier(canonical)
        status = "EXCLUDED_DQ_TRANS" if (is_dq_trans and exclude_dq_trans_only) else "OK"
        return AlleleMappingRecord(
            raw_allele=raw_allele,
            canonical_allele=canonical,
            locus=locus,
            resolution_rule=f"{a_rule}+{b_rule}",
            evidence_tier=tier,
            training_ligand_count=n_lig,
            pseudosequence_distance=dist,
            is_dq_trans_only=is_dq_trans,
            is_dp_inverted_permissive=is_dp_inv,
            status=status,
        )

    # Single chain (HLA-A/B/C or DRB1/3/4/5)
    try:
        canonical, gene, rule = _parse_single_chain(text, allow_2digit_expansion)
    except ValueError:
        return AlleleMappingRecord(
            raw_allele=raw_allele,
            canonical_allele=raw_allele,
            locus="UNKNOWN",
            resolution_rule="unparseable",
            evidence_tier=AlleleEvidenceTier.UNSUPPORTED_BY_BACKEND,
            training_ligand_count=0,
            pseudosequence_distance=1.0,
            status="UNSUPPORTED_BY_BACKEND",
        )

    if gene in {"DQA1", "DQB1", "DPA1", "DPB1"}:
        # Enforce explicit alpha-beta heterodimer pairing for DQ and DP!
        return AlleleMappingRecord(
            raw_allele=raw_allele,
            canonical_allele=canonical,
            locus=f"HLA-{gene[:2]}",
            resolution_rule="incomplete_heterodimer_rejected",
            evidence_tier=AlleleEvidenceTier.UNSUPPORTED_BY_BACKEND,
            training_ligand_count=0,
            pseudosequence_distance=1.0,
            status="UNSUPPORTED_BY_BACKEND",
        )

    locus = f"HLA-{gene}" if gene in {"A", "B", "C"} else "HLA-DR"
    tier, n_lig, dist = _classify_evidence_tier(canonical)
    return AlleleMappingRecord(
        raw_allele=raw_allele,
        canonical_allele=canonical,
        locus=locus,
        resolution_rule=rule,
        evidence_tier=tier,
        training_ligand_count=n_lig,
        pseudosequence_distance=dist,
        status="OK",
    )


def expand_dq_dp_haplotypes(
    alpha_alleles: list[str],
    beta_alleles: list[str],
    exclude_dq_trans_only: bool = True,
) -> list[AlleleMappingRecord]:
    """Generate cis/trans DQ or DP heterodimers explicitly, flagging non-physiological trans-only DQ."""
    records: list[AlleleMappingRecord] = []
    for a in alpha_alleles:
        for b in beta_alleles:
            pair = f"{a.strip()}-{b.strip()}"
            records.append(canonicalize_allele(pair, exclude_dq_trans_only=exclude_dq_trans_only))
    return records


def allele_to_backend_dialect(canonical_allele: str, backend: str) -> str:
    """Translate canonical allele string into backend-specific CLI syntax."""
    b = backend.strip().lower()
    if b in {"netmhcpan", "netmhcstabpan"}:
        # NetMHCpan expects HLA-A02:01 (no asterisk)
        return canonical_allele.replace("*", "")
    if b == "netmhciipan":
        # NetMHCIIpan expects DRB1_0101 or HLA-DQA10501-DQB10201
        if canonical_allele.startswith("HLA-DRB"):
            return canonical_allele.replace("HLA-", "").replace("*", "_").replace(":", "")
        return canonical_allele.replace("*", "").replace(":", "")
    if b in {"mixmhcpred", "prime"}:
        # MixMHCpred / PRIME expect A0201
        return canonical_allele.replace("HLA-", "").replace("*", "").replace(":", "")
    if b == "mixmhc2pred":
        # MixMHC2pred expects DRB1_01_01 or DQA1_05_01__DQB1_02_01
        core = canonical_allele.replace("HLA-", "").replace("*", "_").replace(":", "_")
        return core.replace("-", "__")
    if b == "iedb_calis":
        # IEDB Class I Immunogenicity expects HLA-A0201
        return canonical_allele.replace("*", "").replace(":", "")
    if b in {"mhcflurry", "bigmhc", "deepimmuno", "tlimmuno2"}:
        return canonical_allele
    return canonical_allele


def compute_regional_spc90(canonical_alleles: list[str]) -> dict[str, float]:
    """Compute approximate population coverage across 5 macro-regions (Hardy-Weinberg diploid).

    Explicitly disaggregated by macro-region so Eurocentric panels cannot claim 'global coverage'
    (HLAEquity, Conev et al., iScience 2024).
    """
    unique_set = set(canonical_alleles)
    coverage: dict[str, float] = {}
    for region, freqs in REGIONAL_ALLELE_FREQS.items():
        # Group by locus so coverage combines independently across loci: 1 - prod_L (1 - p_L)^2
        by_locus: dict[str, float] = {}
        for allele in unique_set:
            f = freqs.get(allele, 0.0)
            if f <= 0.0:
                continue
            if allele.startswith("HLA-A*"):
                loc = "A"
            elif allele.startswith("HLA-B*"):
                loc = "B"
            elif allele.startswith("HLA-C*"):
                loc = "C"
            elif allele.startswith("HLA-DR"):
                loc = "DR"
            elif allele.startswith("HLA-DQ"):
                loc = "DQ"
            elif allele.startswith("HLA-DP"):
                loc = "DP"
            else:
                loc = "OTHER"
            by_locus[loc] = min(1.0, by_locus.get(loc, 0.0) + f)
        prob_uncovered = 1.0
        for p_loc in by_locus.values():
            prob_uncovered *= (1.0 - p_loc) ** 2
        coverage[region] = round(1.0 - prob_uncovered, 4)
    return coverage


def compute_dual_regional_spc90(
    cd8_alleles: list[str],
    cd4_alleles: list[str],
) -> dict[str, dict[str, float]]:
    """Compute disaggregated Class I, Class II, and joint co-licensed (Class I AND Class II) regional sPC90.

    Prevents the 'OR-coverage fallacy' in dual-track vaccines: an individual only achieves cDC1
    CD4+->CD8+ co-licensing if they carry at least one covered MHC-I allele AND one covered MHC-II allele.
    Under approximate locus independence between Class I (A/B/C) and Class II (DR/DQ/DP):
        sPC90_co_licensed(region) = sPC90_CD8(region) * sPC90_CD4(region)
    """
    c1_alleles = [a for a in set(cd8_alleles) if a.startswith(("HLA-A*", "HLA-B*", "HLA-C*"))]
    c2_alleles = [a for a in set(cd4_alleles) if a.startswith(("HLA-DR", "HLA-DQ", "HLA-DP"))]
    cov_cd8 = compute_regional_spc90(c1_alleles)
    cov_cd4 = compute_regional_spc90(c2_alleles)
    co_lic = {
        reg: round(cov_cd8.get(reg, 0.0) * cov_cd4.get(reg, 0.0), 4)
        for reg in REGIONAL_ALLELE_FREQS
    }
    return {
        "cd8": cov_cd8,
        "cd4": cov_cd4,
        "co_licensed": co_lic,
    }


# Published HLA-C miR-148a (rs67384697) high vs low surface expression tiers (Kulkarni 2011; Apps 2013)
_HLA_C_HIGH_EXPR = {"HLA-C*01:02", "HLA-C*02:02", "HLA-C*05:01", "HLA-C*06:02", "HLA-C*08:01", "HLA-C*12:03", "HLA-C*14:02"}
_HLA_C_LOW_EXPR = {"HLA-C*03:04", "HLA-C*04:01", "HLA-C*07:01", "HLA-C*07:02"}
# Published DPB1 3'-UTR rs9277534-G high-expression alleles (Petersdorf NEJM 2015)
_DPB1_HIGH_EXPR = ("DPB1*01:01", "DPB1*03:01", "DPB1*05:01", "DPB1*09:01", "DPB1*10:01")


def get_allele_expression_stoichiometry(canonical_allele: str) -> dict[str, Any]:
    """Return physiologically grounded surface expression stoichiometry & eQTL tier (v6 immunogenetics)."""
    al = str(canonical_allele or "").strip()
    if al.startswith(("HLA-A*", "HLA-B*")):
        return {"stoichiometry": 1.0, "expr_tier": "high_classic_c1"}
    if al.startswith("HLA-C*"):
        if al in _HLA_C_HIGH_EXPR:
            return {"stoichiometry": 0.78, "expr_tier": "hla_c_mir148a_escape_high"}
        if al in _HLA_C_LOW_EXPR:
            return {"stoichiometry": 0.45, "expr_tier": "hla_c_mir148a_suppressed_low"}
        return {"stoichiometry": 0.60, "expr_tier": "hla_c_intermediate"}
    if al.startswith("HLA-DRB1*"):
        return {"stoichiometry": 1.0, "expr_tier": "drb1_primary"}
    if al.startswith("HLA-DRB5*"):
        return {"stoichiometry": 0.45, "expr_tier": "drb5_secondary"}
    if al.startswith("HLA-DRB3*"):
        return {"stoichiometry": 0.32, "expr_tier": "drb3_secondary"}
    if al.startswith("HLA-DRB4*"):
        if "01:03N" in al or "01:03:01:02N" in al:
            return {"stoichiometry": 0.0, "expr_tier": "drb4_null_allele"}
        return {"stoichiometry": 0.14, "expr_tier": "drb4_low_secondary"}
    if al.startswith("HLA-DP"):
        if any(tok in al for tok in _DPB1_HIGH_EXPR):
            return {"stoichiometry": 0.45, "expr_tier": "dp_rs9277534_G_high"}
        return {"stoichiometry": 0.30, "expr_tier": "dp_rs9277534_A_low"}
    if al.startswith("HLA-DQ"):
        return {"stoichiometry": 0.25, "expr_tier": "dq_locus"}
    return {"stoichiometry": 0.75, "expr_tier": "unknown"}


def check_erap2_sensitivity(peptide: str, flank_n: str = "") -> dict[str, Any]:
    """Flag CD8+ epitopes sensitive to the ~25% human ERAP2 rs2248374 null knockout (Andres 2010)."""
    pep = str(peptide or "").strip().upper()
    fn = str(flank_n or "").strip().upper()
    p1_basic = bool(pep) and pep[0] in {"R", "K"}
    flank_basic = any(aa in {"R", "K"} for aa in fn[-2:]) if fn else False
    return {
        "erap2_p1_destruction_risk": p1_basic,
        "erap2_n_flank_trim_dependence": flank_basic,
        "erap2_population_polymorphic": p1_basic or flank_basic,
    }
