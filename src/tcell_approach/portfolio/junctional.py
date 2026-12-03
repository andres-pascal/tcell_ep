"""Anti-junctional combinatorial optimizer for T-cell-only concatenated constructs (mRNA / viral vectors).

Guardrail: For conformational B-cell antibodies, use native protein domains/VLPs (NOT strings).
For T-cell-only multi-epitope cassettes, optimize epitope order + adaptive spacers on CPU to
minimize spurious MHC-I/II junctional neo-epitopes across splice boundaries (Livingston 2002).
"""

from __future__ import annotations

from tcell_approach.adapters import BuiltInFastPWMAdapter
from tcell_approach.schemas import PeptideCandidate, RegimeType, TrackType

DEFAULT_SPACERS_CD8 = ("", "AAY", "AAA", "GGS")
DEFAULT_SPACERS_CD4 = ("", "GPGPG", "GSG", "KK")


def _junction_neoepitope_cost(
    left_ep: str,
    spacer: str,
    right_ep: str,
    alleles: list[str],
    track: TrackType,
    adapter: BuiltInFastPWMAdapter,
) -> float:
    """Score spurious junctional peptides spanning the boundary between left_ep + spacer + right_ep."""
    k = 9 if track == TrackType.CD8 else 15
    # Extract minimal spanning window crossing both sides of the junction
    left_tail = left_ep[-(k - 1) :]
    right_head = right_ep[: (k - 1)]
    junction_seq = f"{left_tail}{spacer}{right_head}"
    left_boundary = len(left_tail)
    right_boundary = len(left_tail) + len(spacer)

    spanning: list[str] = []
    for i in range(0, max(0, len(junction_seq) - k + 1)):
        # Keep windows that actually cross at least one boundary
        end = i + k
        if (i < left_boundary and end > left_boundary) or (i < right_boundary and end > right_boundary):
            spanning.append(junction_seq[i:end])
    if not spanning:
        return 0.0

    cands = [
        PeptideCandidate(peptide=pep, allele=al, track=track, regime=RegimeType.VIRAL)
        for pep in set(spanning)
        for al in alleles
    ]
    preds = adapter.predict(cands)
    # High cost for any junctional peptide achieving strong binding (%Rank_EL < 2% CD8 or < 5% CD4)
    thresh = 2.0 if track == TrackType.CD8 else 5.0
    cost = 0.0
    for p in preds:
        if p.status == "OK" and p.rank_el is not None and p.rank_el < thresh:
            cost += (thresh - p.rank_el) / thresh
    return round(cost, 4)


def optimize_tcell_concatenation(
    epitopes: list[str],
    alleles: list[str],
    track: TrackType = TrackType.CD8,
    spacers: tuple[str, ...] | None = None,
) -> tuple[str, float, list[tuple[str, str]]]:
    """Greedy/local-search CPU optimization of epitope ordering + adaptive spacers to minimize junctional load."""
    if not epitopes:
        return "", 0.0, []
    if len(epitopes) == 1:
        return epitopes[0], 0.0, [(epitopes[0], "")]

    adapter = BuiltInFastPWMAdapter(track)
    sp_pool = spacers or (DEFAULT_SPACERS_CD8 if track == TrackType.CD8 else DEFAULT_SPACERS_CD4)

    # Precompute best spacer and cost for every ordered pair (u -> v)
    n = len(epitopes)
    best_edge: dict[tuple[int, int], tuple[float, str]] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            best_c = 1e9
            best_s = sp_pool[0]
            for sp in sp_pool:
                c = _junction_neoepitope_cost(epitopes[i], sp, epitopes[j], alleles, track, adapter)
                if c < best_c:
                    best_c = c
                    best_s = sp
            best_edge[(i, j)] = (best_c, best_s)

    # Nearest-neighbor path starting from each node, pick global minimum total junctional cost
    global_best_cost = 1e9
    global_best_order: list[int] = list(range(n))
    for start in range(n):
        order = [start]
        remaining = set(range(n)) - {start}
        tot = 0.0
        cur = start
        while remaining:
            nxt = min(remaining, key=lambda j: best_edge[(cur, j)][0])
            tot += best_edge[(cur, nxt)][0]
            order.append(nxt)
            remaining.remove(nxt)
            cur = nxt
        if tot < global_best_cost:
            global_best_cost = tot
            global_best_order = order

    pieces: list[str] = []
    annotated: list[tuple[str, str]] = []
    for idx, node in enumerate(global_best_order):
        ep = epitopes[node]
        if idx < len(global_best_order) - 1:
            _, sp = best_edge[(node, global_best_order[idx + 1])]
            pieces.append(ep)
            pieces.append(sp)
            annotated.append((ep, sp))
        else:
            pieces.append(ep)
            annotated.append((ep, ""))

    return "".join(pieces), round(global_best_cost, 4), annotated


def optimize_dual_track_concatenation(
    cd8_epitopes: list[str],
    cd4_epitopes: list[str],
    cd8_alleles: list[str],
    cd4_alleles: list[str],
    boundary_spacers: tuple[str, ...] = ("GPGPGAAY", "GGSGGS", "GPGPG", "AAY"),
) -> tuple[str, float, dict[str, object]]:
    """Optimize a segregated dual-track (CD8+ AAY domain + CD4+ GPGPG domain) anti-junctional cassette.

    Audits the inter-domain boundary against BOTH Class I (`cd8_alleles`) and Class II (`cd4_alleles`)
    to prevent spurious cross-class junctional neo-epitopes while preserving compartment-specific processing.
    """
    seq8, cost8, ann8 = optimize_tcell_concatenation(cd8_epitopes, cd8_alleles, track=TrackType.CD8)
    seq4, cost4, ann4 = optimize_tcell_concatenation(cd4_epitopes, cd4_alleles, track=TrackType.CD4)

    if not seq8:
        return seq4, cost4, {"orientation": "cd4_only", "boundary_spacer": "", "cd8_cost": 0.0, "cd4_cost": cost4, "boundary_cost": 0.0}
    if not seq4:
        return seq8, cost8, {"orientation": "cd8_only", "boundary_spacer": "", "cd8_cost": cost8, "cd4_cost": 0.0, "boundary_cost": 0.0}

    a8 = BuiltInFastPWMAdapter(TrackType.CD8)
    a4 = BuiltInFastPWMAdapter(TrackType.CD4)

    best_seq = ""
    best_b_cost = 1e9
    best_orient = "cd8_then_cd4"
    best_sp = boundary_spacers[0]
    for orient, left_s, right_s in (
        ("cd8_then_cd4", seq8, seq4),
        ("cd4_then_cd8", seq4, seq8),
    ):
        for sp in boundary_spacers:
            c_i = _junction_neoepitope_cost(left_s, sp, right_s, cd8_alleles, TrackType.CD8, a8) if cd8_alleles else 0.0
            c_ii = _junction_neoepitope_cost(left_s, sp, right_s, cd4_alleles, TrackType.CD4, a4) if cd4_alleles else 0.0
            bc = c_i + c_ii
            if bc < best_b_cost:
                best_b_cost = bc
                best_orient = orient
                best_sp = sp
                best_seq = f"{left_s}{sp}{right_s}"

    total_cost = round(cost8 + cost4 + best_b_cost, 4)
    return best_seq, total_cost, {
        "orientation": best_orient,
        "boundary_spacer": best_sp,
        "cd8_cost": cost8,
        "cd4_cost": cost4,
        "boundary_cost": round(best_b_cost, 4),
        "cd8_blocks": ann8,
        "cd4_blocks": ann4,
    }
