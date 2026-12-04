"""Decks shared between roads (FR-CR-3): twin decks meeting at a joint, ramps riding a deck.

Twin carriageways often cross on two structures side by side whose rule overhangs
would overlap in a narrow median. Decks of twin structures are disjoint: on the
sides facing each other each deck stops at the joint line half way across the gap
between the two pavements (or the barriers measured there), less an open joint
of ``JOINT_GAP_M``, and no rule parapet
is filled on a joint.

A ramp diverging from (or merging into) a road on that road's deck rides the
parent's deck (``roader.conflate.structures.absorb_diverging``). Here the parent
structure records the stretch of the ramp it carries, up to where the ramp's whole
section has cleared the parent's skewed deck end, so the ramp's own pavement,
barriers and earthwork start there.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from roader.conflate.structures import Share, StructureExtent
from roader.model.geometry import Knot, Piecewise
from roader.model.provenance import Source
from roader.model.schema import (
    Barrier,
    Crossing,
    Flag,
    Link,
    Road,
    SharedSpan,
    Structure,
)
from roader.rules import RuleBook
from roader.structures.infer import rule_deck_sides

TWIN_STEP_M = 1.0
TWIN_MIN_SAMPLES = 5
TWIN_MAX_DZ_M = 1.0  # deck tops this close in height at the joint
TWIN_PARALLEL = math.cos(math.radians(35.0))
TWIN_REACH_M = 40.0
JOINT_GAP_M = 0.02  # open longitudinal joint between twin decks; touching decks from two road grids cannot conform
TWIN_MAX_OVERLAP_M = 4.0  # fitted twin pavements overlap by a fit error at most; more is two roads converging
SPUI_MIN_OVERLAP_M2 = 1.0  # decks overlapping by more than this in plan at one level are one SPUI deck (D-168)
SPUI_MAX_DZ_M = 1.0
COVER_STEP_M = 0.25  # station step of a SPUI deck's widening over its riders (D-180)
COVER_END_M = 0.05  # a knot this far past the riders' outline returns the SPUI deck to its own overhang
COVER_THIN_M = 1e-3
EDGE_SLOPE_MARGIN = 0.1  # a widened edge rises at most this much less steeply than its station lines
RIDE_PROBE_M = 0.05
PAST_END_REACH_M = 500.0  # size of the half-planes cut off past a SPUI host road's ends
RIDE_SAMPLES = 8  # points across a rider's section
RIDE_ROW_TOL_M = 0.05  # a rider's skewed first row lies this close to the host deck edge (D-180)
MAX_RIDE_SKEW = math.tan(math.radians(60.0))
MOTORWAY_CLASSES = {"motorway", "motorway_link", "trunk", "trunk_link"}
TWIN_EDGE_KEEP_M = 1.0  # a trimmed deck edge stays this far outside its road's reference line
CLEAR_STEP_M = 0.5
CLEAR_TOL_M = 1e-3
RESTORE_MIN_M = 5.0  # a dropped run reaching less than this past the sideways exit is not restored (D-185)
RIDE_MAX_DZ_M = 1.0  # a deck this close to a road's level carries it where its section stands on it (D-213)
GROUND_LEVEL_DZ_M = 2.0  # a road on the ground this close in height beside a restored run is at its level (D-214)
GROUND_STEP_M = 1.0
FOOTPRINT_STEP_M = 1.0
BOX_STEP_M = 5.0
PROFILE_TOL_M = 0.002  # a per-station joint overhang is thinned to this, never above a sampled value
BOX_PAD_M = 30.0  # half width of a wide deck: plan boxes this far apart hold no twin


def _proj(road: Road, xy) -> tuple[np.ndarray, np.ndarray]:
    return road.alignment.project_many(xy)


def _proj1(road: Road, xy) -> tuple[float, float]:
    s, u = _proj(road, xy)
    return float(s[0]), float(u[0])


def _box(road: Road, st: Structure) -> tuple[float, float, float, float]:
    ss = np.append(np.arange(st.s_start, st.s_end, BOX_STEP_M), st.s_end)
    xy = np.array([road.alignment.evaluate(float(s))[:2] for s in ss])
    lo, hi = xy.min(axis=0) - BOX_PAD_M, xy.max(axis=0) + BOX_PAD_M
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _apart(p: tuple[float, float, float, float], q: tuple[float, float, float, float], reach: float) -> bool:
    return p[0] > q[2] + reach or q[0] > p[2] + reach or p[1] > q[3] + reach or q[1] > p[3] + reach


def _side_sign(side: str) -> float:
    return 1.0 if side == "left" else -1.0


def _width(road: Road, side: str):
    return road.cross_section.width_left if side == "left" else road.cross_section.width_right


def _barrier_reach(road: Road, st: Structure, side: str) -> float:
    """Outer face of the barriers standing on one side of the deck, 0 when there are none."""
    return max(
        (b.offset_m + b.base_width_m for b in road.cross_section.barriers if b.side == side and b.s0 < st.s_end and b.s1 > st.s_start),
        default=0.0,
    )


def _narrowest(road: Road, st: Structure, side: str) -> float:
    piece = _width(road, side)
    ss = np.append(np.arange(st.s_start, st.s_end, TWIN_STEP_M), st.s_end)
    return float(np.interp(ss, [k.s for k in piece.knots], [k.value for k in piece.knots]).min())


def _end_slope(st: Structure, near: float) -> float:
    if not st.supports:
        return 0.0
    return math.tan(min(st.supports, key=lambda sp: (abs(sp.station - near), sp.id)).skew_rad)


def _beside(a: Structure, b: Structure, ra: Road, rb: Road) -> list[tuple[float, float, float]]:
    """Stations of ``a`` with ``b``'s road alongside its deck: (s on a, s on b, u of a's line on b).

    The stations run past each end of ``a`` as far as its skewed end line reaches along the
    road across the deck, so the joint is set where that end's corners stand.
    """
    margin = max(abs(_end_slope(b, b.s_start)), abs(_end_slope(b, b.s_end))) * (max(k.value for k in rb.cross_section.width_left.knots) + b.deck.overhang_m) + 1.0
    half = max(max(k.value for k in _width(ra, side).knots) + max(a.deck.overhang(side), 0.0) for side in ("left", "right"))
    lo = max(a.s_start - abs(_end_slope(a, a.s_start)) * half, 0.0)
    hi = min(a.s_end + abs(_end_slope(a, a.s_end)) * half, ra.length)
    out = []
    ss = np.unique(np.concatenate([
        [lo], np.arange(a.s_start, lo - 1e-9, -TWIN_STEP_M)[::-1], np.arange(a.s_start, a.s_end + 1e-9, TWIN_STEP_M), [a.s_end], np.arange(a.s_end, hi + 1e-9, TWIN_STEP_M), [hi],
    ]))
    ev = [ra.alignment.evaluate(float(s)) for s in ss]
    if not ev:
        return out
    sbs, ubs = _proj(rb, [(e[0], e[1]) for e in ev])
    for s, (_x, _y, ha, _k), sb, ub in zip(ss, ev, sbs, ubs, strict=True):
        s, sb, ub = float(s), float(sb), float(ub)
        if not b.s_start - margin <= sb <= b.s_end + margin or abs(ub) > TWIN_REACH_M:
            continue
        hb = rb.alignment.evaluate(sb)[2]
        if abs(math.cos(ha - hb)) < TWIN_PARALLEL or abs(ra.profile.z(s) - rb.profile.z(sb)) > TWIN_MAX_DZ_M:
            continue
        out.append((s, sb, ub))
    return out


def _gaps(a: Structure, ra: Road, side_a: str, b: Structure, rb: Road, side_b: str, reach_a: float, reach_b: float, samples) -> list[float]:
    """Plan gap between the two facing edges (pavement, or a barrier standing beyond it) at each sample."""
    sign_a, sign_b = _side_sign(side_a), _side_sign(side_b)
    xy = [ra.alignment.offset_point(s, sign_a * max(_width(ra, side_a)(s), reach_a)) for s, _sb, _ub in samples]
    sbs, ubs = _proj(rb, xy)
    return [sign_b * float(ub) - max(_width(rb, side_b)(float(sb)), reach_b) for sb, ub in zip(sbs, ubs, strict=True)]


def _joint_overhangs(a: Structure, ra: Road, side_a: str, b: Structure, rb: Road, side_b: str, samples, gaps: list[float]):
    """(station, overhang) on each deck's facing side: the gap at each station, less the joint, split between them.

    Each side stays between its edge TWIN_EDGE_KEEP_M outside its reference line and its own
    overhang; where one side is held, the other takes the rest of the gap (D-134).
    """
    va, vb = [], []
    for (s, sb, _ub), gap in zip(samples, gaps, strict=True):
        lo_a, hi_a = TWIN_EDGE_KEEP_M - _width(ra, side_a)(s), a.deck.overhang_at(side_a, s)
        lo_b, hi_b = TWIN_EDGE_KEEP_M - _width(rb, side_b)(sb), b.deck.overhang_at(side_b, sb)
        room = gap - JOINT_GAP_M
        x = max(min(0.5 * room, hi_a), lo_a)
        y = max(min(room - x, hi_b), lo_b)
        x = max(min(room - y, hi_a), lo_a)
        va.append((s, x))
        vb.append((sb, y))
    out = []
    for st, road, side, values in ((a, ra, side_a, va), (b, rb, side_b, vb)):
        reach = _window(st, road, side)
        span = (st.s_start, st.s_end)
        out.append(_local(_window_min(values, reach, span), reach, span, lambda s, st=st, side=side: st.deck.overhang_at(side, s)))
    return out[0], out[1]


def _local(values: list[tuple[float, float]], reach: float, span: tuple[float, float], own) -> list[tuple[float, float]]:
    """The joint only where the twin stands (D-134): inside the deck, each run of samples holds its end values
    for ``reach`` beyond its outer samples, then returns to the deck's own overhang (``own``) over another
    ``reach``, so a station with no sample within reach is not cut."""
    pts = sorted(values)
    out: list[tuple[float, float]] = []
    for k, (s, v) in enumerate(pts):
        if (k == 0 or s - pts[k - 1][0] > 4.0 * reach) and s - 2.0 * reach > span[0]:
            out.extend([(s - 2.0 * reach, own(s - 2.0 * reach)), (s - reach, v)])
        out.append((s, v))
        if (k == len(pts) - 1 or pts[k + 1][0] - s > 4.0 * reach) and s + 2.0 * reach < span[1]:
            out.extend([(s + reach, v), (s + 2.0 * reach, own(s + 2.0 * reach))])
    return out


def _window(st: Structure, road: Road, side: str) -> float:
    """Reach along the road over which one station's joint must hold: the sample spacing, plus how far a
    skewed support line runs along the road across the facing half of the deck."""
    t = max((abs(math.tan(sp.skew_rad)) for sp in st.supports), default=0.0)
    half = max(k.value for k in _width(road, side).knots) + max(st.deck.overhang(side), 0.0)
    return 2.0 * TWIN_STEP_M + t * half


def _window_min(values: list[tuple[float, float]], reach: float, span: tuple[float, float] | None = None) -> list[tuple[float, float]]:
    """Each value the least within ``reach`` of its station, so the joint holds between samples, through
    a steep width taper and along a skewed deck end (D-134).

    ``span``: the deck's station range. A station inside it takes the least of the stations inside it
    only; stations past an end, where only that end's skewed corner stands, take every station in reach.
    """
    def inside(s: float) -> bool:
        return span is None or span[0] - 1e-9 <= s <= span[1] + 1e-9

    return [(s, min(v for q, v in values if abs(q - s) <= reach and (inside(q) or not inside(s)))) for s, _ in values]


def _profile(values: list[tuple[float, float]], prov) -> Piecewise:
    """Piecewise-linear overhang through (station, value), thinned to PROFILE_TOL_M without exceeding any value."""
    pts = sorted(values)
    xs, ys = [pts[0][0]], [pts[0][1]]
    for s, v in pts[1:]:
        if s - xs[-1] < 1e-6:
            ys[-1] = min(ys[-1], v)
        else:
            xs.append(s)
            ys.append(v)
    keep = [0]
    i = 0
    while i < len(xs) - 1:
        j = i + 1
        while j + 1 < len(xs):
            k = j + 1
            line = [ys[i] + (ys[k] - ys[i]) * (xs[m] - xs[i]) / (xs[k] - xs[i]) for m in range(i + 1, k)]
            if any(line[m - i - 1] > ys[m] + 1e-9 or ys[m] - line[m - i - 1] > PROFILE_TOL_M for m in range(i + 1, k)):
                break
            j = k
        keep.append(j)
        i = j
    if max(ys) - min(ys) <= PROFILE_TOL_M:
        return Piecewise([Knot(xs[0], min(ys), prov)])
    return Piecewise([Knot(xs[m], ys[m], prov) for m in keep])


def twin_joints(structures: list[Structure], roads: dict[str, Road], crossings: list[Crossing], links: list[Link] = ()) -> list[Flag]:
    """Make the decks of twin structures disjoint (FR-CR-3, AC-H3, FR-SV-7).

    Two structures on different roads are twins when the roads run alongside each
    other over the decks at about the same height and do not cross, and their
    facing deck edges (barriers and overhang) would meet or overlap. On the facing
    sides, rule parapets are dropped and the overhang at each station becomes half
    the gap between the facing edges there (D-134), so the decks meet at most on a
    joint line. Pavements overlapping by more than a fit error are converging roads
    (D-105), left as they are unless a merge or diverge links them: a ramp and its
    mainline take the same joint along the middle of their overlap.
    """
    crossing_pairs = {frozenset((c.upper_road, c.lower_road)) for c in crossings}
    linked = {frozenset((lk.from_road, lk.to_road)) for lk in links if lk.kind in ("merge", "diverge")}
    flags: list[Flag] = []
    ordered = sorted(structures, key=lambda st: st.id)
    boxes = {st.id: _box(roads[st.carried_road], st) for st in ordered}
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if a.carried_road == b.carried_road or frozenset((a.carried_road, b.carried_road)) in crossing_pairs:
                continue
            if _apart(boxes[a.id], boxes[b.id], TWIN_REACH_M):
                continue
            ra, rb = roads[a.carried_road], roads[b.carried_road]
            samples = _beside(a, b, ra, rb)
            if len(samples) < TWIN_MIN_SAMPLES:
                continue
            side_b = "left" if float(np.median([ub for _s, _sb, ub in samples])) > 0.0 else "right"
            ua = _proj(ra, [rb.alignment.offset_point(sb, 0.0) for _s, sb, _ub in samples])[1]
            side_a = "left" if float(np.median(ua)) > 0.0 else "right"
            pavement = min(_gaps(a, ra, side_a, b, rb, side_b, 0.0, 0.0, samples))
            used = (
                max(_barrier_reach(ra, a, side_a) - max(_width(ra, side_a)(s) for s, _sb, _ub in samples), 0.0)
                + a.deck.overhang(side_a)
                + max(_barrier_reach(rb, b, side_b) - max(_width(rb, side_b)(sb) for _s, sb, _ub in samples), 0.0)
                + b.deck.overhang(side_b)
            )
            if pavement >= used:
                continue  # the decks never meet
            if pavement < -TWIN_MAX_OVERLAP_M and frozenset((a.carried_road, b.carried_road)) not in linked:
                for st, other in ((a, b), (b, a)):
                    flags.append(
                        Flag("FR-CR-3:converging_decks", st.id, "FR-CR-3", f"pavements of {st.id} and {other.id} overlap by {-pavement:.2f} m over the decks: roads converging, not twin carriageways; decks left as they are")
                    )
                continue
            dropped = 0
            for road, st, side in ((ra, a, side_a), (rb, b, side_b)):
                keep = [
                    bar
                    for bar in road.cross_section.barriers
                    if not (bar.side == side and bar.kind == "parapet" and bar.prov.source == Source.RULE and bar.s0 < st.s_end and bar.s1 > st.s_start)
                ]
                dropped += len(road.cross_section.barriers) - len(keep)
                road.cross_section.barriers = keep
            gaps = _gaps(a, ra, side_a, b, rb, side_b, _barrier_reach(ra, a, side_a), _barrier_reach(rb, b, side_b), samples)
            gap = min(gaps)
            # Negative when the fitted pavements overlap: the decks stop short of their pavement edges.
            half = (gap - JOINT_GAP_M) / 2.0
            va, vb = _joint_overhangs(a, ra, side_a, b, rb, side_b, samples, gaps)
            for st, side, values in ((a, side_a, va), (b, side_b, vb)):
                previous = st.deck.overhang_left_at if side == "left" else st.deck.overhang_right_at
                if previous is not None:
                    # A deck twinned on this side before keeps that joint wherever it is tighter.
                    new = _profile(values, st.deck.prov)
                    lo, hi = min(s for s, _v in values), max(s for s, _v in values)
                    stations = sorted({s for s, _v in values} | {k.s for k in previous.knots})
                    values = [(s, min(previous(s), new(s)) if lo <= s <= hi else previous(s)) for s in stations]
                if min(v for _s, v in values) < 0.0:
                    # A deck edge crossing its pavement edge would cross that sweep line: once inside anywhere, it stays inside (D-134).
                    values = [(s, min(v, 0.0)) for s, v in values]
                profile = _profile(values, st.deck.prov)
                if side == "left":
                    st.deck.overhang_left_at = profile
                else:
                    st.deck.overhang_right_at = profile
                st.deck.prov.flags.append(f"FR-CR-3:twin_joint:{side}")
            for st, other in ((a, b), (b, a)):
                message = f"twin of {other.id}: facing pavements {pavement:.2f} m apart, edges {gap:.2f} m; joint overhang {half:.2f} m, {dropped} rule parapets dropped"
                flags.append(Flag("FR-CR-3:twin_joint", st.id, "FR-CR-3", message))
            if gap < JOINT_GAP_M:
                for st in (a, b):
                    flags.append(Flag("FR-CR-3:twin_overlap", st.id, "FR-CR-3", f"facing edges {gap:.2f} m apart in plan, under the {JOINT_GAP_M} m joint; each deck stops {-half:.2f} m inside its pavement edge"))
    return flags


def _clear_of_deck(
    st: Structure,
    parent: Road,
    child: Road,
    s_seam: float,
    toward: float,
    reach: tuple[float, float],
    zone: tuple[float, float] = (0.0, 0.0),
    run_end: float | None = None,
) -> float:
    """First station of ``child`` from its seam where its whole section is off the parent's deck:
    past its skewed end, or an open joint past one of its side edges (D-133).

    A side edge is where the solids sweep it: the wider of the pavement and the barriers
    standing on the deck (``zone``, left and right), plus the overhang. Within the road's own
    structure run dropped for riding the deck (up to ``run_end``) it is still elevated, so only
    passing the deck end clears it there.
    """
    probe = min(max(s_seam + toward * 20.0, 0.0), child.length)
    p0 = _proj1(parent, child.alignment.offset_point(s_seam, 0.0))[0]
    p1 = _proj1(parent, child.alignment.offset_point(probe, 0.0))[0]
    to_end = p1 >= p0
    end = st.s_end if to_end else st.s_start
    t = _end_slope(st, end)
    pxs = parent.cross_section

    def clear(s: float) -> bool:
        past_end = beside = True
        for u in (reach[0], 0.0, -reach[1]):
            ps, pu = _proj1(parent, child.alignment.offset_point(s, u))
            q = ps - t * pu
            if (q < end - CLEAR_TOL_M) if to_end else (q > end + CLEAR_TOL_M):
                past_end = False
            sc = min(max(ps, 0.0), parent.length)
            lo = -max(pxs.width_right(sc), zone[1]) - st.deck.overhang_at("right", sc) - JOINT_GAP_M
            hi = max(pxs.width_left(sc), zone[0]) + st.deck.overhang_at("left", sc) + JOINT_GAP_M
            if lo < pu < hi:
                beside = False
        if beside and run_end is not None and (s - run_end) * toward < 0.0:
            beside = False
        return past_end or beside

    limit = child.length if toward > 0 else 0.0
    lo = s_seam
    s = s_seam
    while not clear(s):
        lo = s
        s = s + toward * CLEAR_STEP_M
        if (s - limit) * toward >= 0.0:
            return limit
    hi = s
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if clear(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _inside_parent(parent: Road, child: Road, s_from: float, toward: float) -> float:
    """Last station of ``child`` from ``s_from`` before either pavement edge leaves the parent's pavement."""
    xs, pxs = child.cross_section, parent.cross_section

    def inside(s: float) -> bool:
        for u in (xs.width_left(s), -xs.width_right(s)):
            ps, pu = _proj1(parent, child.alignment.offset_point(s, u))
            if not (0.0 < ps < parent.length and -pxs.width_right(ps) - CLEAR_TOL_M <= pu <= pxs.width_left(ps) + CLEAR_TOL_M):
                return False
        return True

    limit = child.length if toward > 0 else 0.0
    if not inside(s_from):
        return s_from
    lo, s = s_from, s_from
    while inside(s):
        lo = s
        s = s + toward * CLEAR_STEP_M
        if (s - limit) * toward >= 0.0:
            return limit
    hi = s
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if inside(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _clip_barriers(barriers: list[Barrier], a: float, b: float) -> list[Barrier]:
    out = []
    for bar in barriers:
        if bar.s1 <= a or bar.s0 >= b:
            out.append(bar)
            continue
        if bar.s0 < a:
            out.append(_cut(bar, bar.s0, a))
        if bar.s1 > b:
            out.append(_cut(bar, b, bar.s1))
    return out


def _cut(bar: Barrier, s0: float, s1: float) -> Barrier:
    return dataclasses.replace(bar, s0=s0, s1=s1, prov=dataclasses.replace(bar.prov, flags=[*bar.prov.flags, "FR-CR-3:clipped_at_shared_deck"]))


def attach_shared(
    structures: list[Structure],
    shares: list[Share],
    roads: dict[str, Road],
    barriers: dict[str, list[Barrier]],
    crossings: list[Crossing],
    restored: list[tuple[StructureExtent, float | None]] | None = None,
    rules: RuleBook | None = None,
) -> list[Flag]:
    """Record on each parent structure the stretch of every road riding its deck (FR-CR-3).

    The stretch runs from the road's seam to where its section, barriers included,
    has cleared the parent's deck end along the skewed end line (D-025), and on
    while both its pavement edges stay on the parent's pavement. The road's
    barriers are cut back to outside it and crossings it carries there take the
    parent's structure. A stretch whose pavement leaves the parent's deck sideways
    is flagged: the parent deck does not cover it.

    A road whose own run was dropped for riding the deck rides it only until it has
    left the deck sideways; the rest of that run is appended to ``restored`` as its
    own structure, with the station of the open joint where it leaves (D-185). With
    ``rules``, a stretch beside a road on the ground at its level inside the deck's reach
    stays on the ground; a piece past it has no open joint (None, D-214).
    """
    flags: list[Flag] = []
    candidates: list[tuple[StructureExtent, float, Road]] = []
    for sh in shares:
        st = next((s for s in structures if s.carried_road == sh.parent_road and s.s_start - 1.0 <= sh.parent_s <= s.s_end + 1.0), None)
        if st is None:
            flags.append(Flag("FR-CR-3:no_parent_structure", sh.road_id, "FR-CR-3", f"seam on {sh.parent_road} at s={sh.parent_s:.1f} has no structure; road rides on nothing"))
            continue
        parent, child = roads[sh.parent_road], roads[sh.road_id]
        mid = sh.s_seam + sh.toward * 1.0
        reach = tuple(
            max([_width(child, side)(mid), *(b.offset_m + b.base_width_m for b in barriers.get(child.id, []) if b.side == side)]) for side in ("left", "right")
        )
        zone = _zone(st, parent, barriers)
        deck_end = _clear_of_deck(st, parent, child, sh.s_seam, sh.toward, reach, zone, sh.run_end)
        if sh.run is not None and sh.run_end is not None:
            # D-185: it rides only until it has left the deck sideways; the rest of its dropped run is its own again.
            side_end = _clear_of_deck(st, parent, child, sh.s_seam, sh.toward, reach, zone)
            if (sh.run_end - side_end) * sh.toward >= RESTORE_MIN_M:
                deck_end = side_end
                # D-213: off its parent's deck onto another at its level, it rides that one too; its own starts off them all.
                start = side_end
                while (other := _level_deck(structures, roads, child, start + sh.toward * CLEAR_STEP_M, reach, {st.id})) is not None:
                    o_parent = roads[other.carried_road]
                    o_end = _clear_of_deck(other, o_parent, child, start, sh.toward, reach, _zone(other, o_parent, barriers))
                    if (o_end - start) * sh.toward <= 0.0:
                        break
                    flags.extend(_ride(other, child, start, o_end, barriers, crossings))
                    start = o_end
                if (sh.run_end - start) * sh.toward >= RESTORE_MIN_M:
                    lo, hi = sorted((start, sh.run_end))
                    candidates.append((dataclasses.replace(sh.run, s_start=lo, s_end=hi), start, child))
                    flags.append(
                        Flag("FR-CR-3:left_deck_sideways", child.id, "FR-CR-3", f"leaves the deck of {st.id} sideways at s={side_end:.1f}; its own structure resumes over s={lo:.1f}-{hi:.1f}")
                    )
        end = _inside_parent(parent, child, deck_end, sh.toward)
        a, b = sorted((sh.s_seam, end))
        a, b = max(a, 0.0), min(b, child.length)
        st.shared.append(SharedSpan(child.id, a, b))
        st.shared.sort(key=lambda x: (x.road_id, x.s_start))
        barriers[child.id] = _clip_barriers(barriers.get(child.id, []), a, b)
        da, db = sorted((sh.s_seam, deck_end))
        for c in crossings:
            if c.upper_road == child.id and da <= c.upper_s <= db:
                c.structure_id = st.id
        outside = _outside_deck(st, parent, child, a, b)
        flags.append(Flag("FR-CR-3:shares_deck", st.id, "FR-CR-3", f"{child.id} ({child.name}) rides this deck and its road's pavement over s={a:.1f}-{b:.1f} from its seam at {sh.parent_road} s={sh.parent_s:.1f}"))
        if outside:
            flags.append(
                Flag("FR-CR-3:shared_deck_too_narrow", st.id, "FR-CR-3", f"{child.id} pavement leaves the deck sideways by up to {outside:.2f} m on its shared stretch s={a:.1f}-{b:.1f}")
            )
    if restored is None:
        return flags
    pending: dict[str, list[tuple[float, float]]] = {}
    for e, _joint, _child in candidates:
        pending.setdefault(e.road_id, []).append((e.s_start, e.s_end))
    for e, joint, child in candidates:
        if rules is None:
            restored.append((e, joint))
            continue
        pieces, ground = _off_ground(e, child, roads, structures, barriers, rules, pending)
        for a, b in pieces:
            restored.append((dataclasses.replace(e, s_start=a, s_end=b), joint if a <= joint <= b else None))
        for (a, b), who in ground:
            flags.append(
                Flag("FR-CR-3:beside_ground_road", child.id, "FR-CR-3", f"not restored over s={a:.1f}-{b:.1f}: {', '.join(who)} on the ground at its level inside its deck's reach (D-214)")
            )
    return flags


def _on_structure(rid: str, s: float, structures: list[Structure], pending: dict[str, list[tuple[float, float]]]) -> bool:
    """``rid`` at ``s`` stands on a deck: its own, one it rides, or a run about to be restored (D-214)."""
    for st in structures:
        if st.carried_road == rid and st.s_start <= s <= st.s_end:
            return True
        if any(sp.road_id == rid and sp.s_start <= s <= sp.s_end for sp in st.shared):
            return True
    return any(a <= s <= b for a, b in pending.get(rid, []))


def _off_ground(
    e: StructureExtent,
    child: Road,
    roads: dict[str, Road],
    structures: list[Structure],
    barriers: dict[str, list[Barrier]],
    rules: RuleBook,
    pending: dict[str, list[tuple[float, float]]],
) -> tuple[list[tuple[float, float]], list[tuple[tuple[float, float], list[str]]]]:
    """D-214: the pieces of a restored run with no road on the ground at its level (GROUND_LEVEL_DZ_M) standing
    inside the deck the rules would build on it, at least RESTORE_MIN_M long; and the stretches left on the ground
    with the roads beside them."""
    (face_r, ov_r), (face_l, ov_l) = rule_deck_sides(child, e, barriers.get(child.id, []), rules)
    xs = child.cross_section
    ss = np.append(np.arange(e.s_start, e.s_end, GROUND_STEP_M), e.s_end)
    pts, owner = [], []
    for i, s in enumerate(ss.tolist()):
        er = max(xs.width_right(s), face_r) + ov_r
        el = max(xs.width_left(s), face_l) + ov_l
        for u in np.linspace(-er, el, max(3, math.ceil((er + el) / GROUND_STEP_M) + 1)).tolist():
            pts.append(child.alignment.offset_point(s, u))
            owner.append(i)
    xy, owner = np.array(pts), np.array(owner)
    zc = np.array([child.profile.z(s) for s in ss.tolist()])[owner]
    hit = np.zeros(ss.size, dtype=bool)
    who: list[set[str]] = [set() for _ in ss]
    for rid, road in sorted(roads.items()):
        if rid == child.id:
            continue
        oxs = road.cross_section
        half = max(max(k.value for k in oxs.width_left.knots), max(k.value for k in oxs.width_right.knots))
        near = np.flatnonzero(road.alignment.near(xy, half))
        if near.size == 0:
            continue
        so, uo = road.alignment.project_many(xy[near])
        for k, a, b in zip(near.tolist(), so.tolist(), uo.tolist(), strict=True):
            if hit[owner[k]] and rid in who[owner[k]]:
                continue
            if not (0.0 < a < road.length and -oxs.width_right(a) <= b <= oxs.width_left(a)):
                continue
            if abs(zc[k] - road.surface_z(a, b)) > GROUND_LEVEL_DZ_M or _on_structure(rid, a, structures, pending):
                continue
            hit[owner[k]] = True
            who[owner[k]].add(rid)
    pieces, ground = [], []
    for run in np.split(np.arange(ss.size), np.flatnonzero(np.diff(hit.astype(np.int8)) != 0) + 1):
        a, b = float(ss[run[0]]), float(ss[run[-1]])
        if hit[run[0]]:
            ground.append(((a, b), sorted(set().union(*(who[i] for i in run)))))
        elif b - a >= RESTORE_MIN_M:
            pieces.append((a, b))
    return pieces, ground


def _zone(st: Structure, parent: Road, barriers: dict[str, list[Barrier]]) -> tuple[float, float]:
    """Outer faces of the barriers standing on the deck, left and right (0 where none)."""
    return tuple(
        max((b.offset_m + b.base_width_m for b in barriers.get(parent.id, []) if b.side == side and b.s0 < st.s_end and b.s1 > st.s_start), default=0.0)
        for side in ("left", "right")
    )


def _level_deck(structures: list[Structure], roads: dict[str, Road], child: Road, s: float, reach: tuple[float, float], skip: set[str]) -> Structure | None:
    """Another road's deck that ``child``'s section at ``s`` stands on, within RIDE_MAX_DZ_M of its level (D-213)."""
    s = min(max(s, 0.0), child.length)
    z = child.profile.z(s)
    for st in structures:
        if st.id in skip or st.carried_road == child.id or st.carried_road not in roads:
            continue
        parent = roads[st.carried_road]
        t0, t1 = _end_slope(st, st.s_start), _end_slope(st, st.s_end)
        for u in (reach[0], 0.0, -reach[1]):
            ps, pu = _proj1(parent, child.alignment.offset_point(s, u))
            if not st.s_start + t0 * pu <= ps <= st.s_end + t1 * pu:
                continue
            if not -parent.cross_section.width_right(ps) - st.deck.overhang_at("right", ps) <= pu <= parent.cross_section.width_left(ps) + st.deck.overhang_at("left", ps):
                continue
            if abs(z - parent.surface_z(ps, pu)) <= RIDE_MAX_DZ_M:
                return st
    return None


def _ride(st: Structure, child: Road, s0: float, s1: float, barriers: dict[str, list[Barrier]], crossings: list[Crossing]) -> list[Flag]:
    """``child`` rides ``st``'s deck over [s0, s1] as over its parent's: barriers cut, crossings on that deck (D-213)."""
    a, b = sorted((s0, s1))
    a, b = max(a, 0.0), min(b, child.length)
    st.shared.append(SharedSpan(child.id, a, b))
    st.shared.sort(key=lambda x: (x.road_id, x.s_start))
    barriers[child.id] = _clip_barriers(barriers.get(child.id, []), a, b)
    for c in crossings:
        if c.upper_road == child.id and a <= c.upper_s <= b:
            c.structure_id = st.id
    return [Flag("FR-CR-3:shares_deck", st.id, "FR-CR-3", f"{child.id} ({child.name}) rides this deck at its level over s={a:.1f}-{b:.1f}, off its parent's deck (D-213)")]


def _outside_deck(st: Structure, parent: Road, child: Road, a: float, b: float) -> float:
    """How far the child's pavement edges reach past the parent's deck edges over [a, b] (0 when inside)."""
    worst = 0.0
    t0, t1 = _end_slope(st, st.s_start), _end_slope(st, st.s_end)
    xs = child.cross_section
    xy = [
        child.alignment.offset_point(float(s), u)
        for s in np.arange(a, b + 1e-9, FOOTPRINT_STEP_M)
        for u in (xs.width_left(float(s)), -xs.width_right(float(s)))
    ]
    if not xy:
        return worst
    for ps, pu in zip(*(v.tolist() for v in _proj(parent, xy)), strict=True):
        if not st.s_start + t0 * pu <= ps <= st.s_end + t1 * pu:
            continue  # past the deck end: the road's own pavement there
        left = parent.cross_section.width_left(ps) + st.deck.overhang_at("left", ps)
        right = parent.cross_section.width_right(ps) + st.deck.overhang_at("right", ps)
        worst = max(worst, pu - left, -right - pu)
    return worst


def _plan(road: Road, st: Structure, step: float = 1.0, floor: float = -math.inf):
    """Deck plan as built (pavement plus the per-station overhang), without the skewed end rows.

    ``floor``: least overhang; 0 keeps the whole pavement where a twin joint trimmed the deck inside it.
    """
    import shapely

    xs = road.cross_section
    ss = np.append(np.arange(st.s_start, st.s_end, step), st.s_end)
    left = [road.alignment.offset_point(float(s), xs.width_left(float(s)) + max(st.deck.overhang_at("left", float(s)), floor)) for s in ss]
    right = [road.alignment.offset_point(float(s), -xs.width_right(float(s)) - max(st.deck.overhang_at("right", float(s)), floor)) for s in ss]
    poly = shapely.Polygon(left + right[::-1])
    return poly if poly.is_valid else shapely.make_valid(poly)


def spui_decks(structures: list[Structure], roads: dict[str, Road], crossings: list[Crossing]) -> list[Flag]:
    """D-168: decks still overlapping at one level, one of them carrying a street (a SPUI), become one
    deck: the street's, even when they cross different lower roads such as the two directions of a
    divided highway (D-179). It is lengthened and widened station by station (D-134) over the others,
    which ride it as shared spans; their own decks and abutments go.

    Twin joints run first, so overlapping freeway and ramp decks only (D-105, D-134) are left alone.
    """
    boxes = {st.id: _box(roads[st.carried_road], st) for st in structures if st.carried_road in roads}
    plans = {st.id: _plan(roads[st.carried_road], st) for st in structures if st.id in boxes}
    parent = {st.id: st.id for st in structures}

    def find(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    ordered = sorted((st for st in structures if st.id in boxes), key=lambda st: st.id)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if a.carried_road == b.carried_road or _apart(boxes[a.id], boxes[b.id], 0.0):
                continue
            inter = plans[a.id].intersection(plans[b.id])
            if inter.area < SPUI_MIN_OVERLAP_M2:
                continue
            p = inter.representative_point()
            ra, rb = roads[a.carried_road], roads[b.carried_road]
            za = ra.surface_z(*_proj1(ra, (p.x, p.y)))
            zb = rb.surface_z(*_proj1(rb, (p.x, p.y)))
            if abs(za - zb) <= SPUI_MAX_DZ_M:
                parent[find(a.id)] = find(b.id)
    clusters: dict[str, list[Structure]] = {}
    for st in ordered:
        clusters.setdefault(find(st.id), []).append(st)
    flags: list[Flag] = []
    for members in clusters.values():
        streets = [st for st in members if roads[st.carried_road].road_class not in MOTORWAY_CLASSES]
        if len(members) < 2 or not streets:
            continue
        host = max(streets, key=lambda st: (plans[st.id].area, st.id))
        riders = [st for st in members if st is not host]
        _cover(host, roads[host.carried_road], [(roads[r.carried_road], r) for r in riders])
        for r in riders:
            road = roads[r.carried_road]
            span = _ride_ends(host, roads[host.carried_road], road, r.s_start, r.s_end)
            host.shared.append(span)
            road.cross_section.barriers = _clip_barriers(road.cross_section.barriers, span.s_start, span.s_end)
            for c in crossings:
                if c.structure_id == r.id:
                    c.structure_id = host.id
            structures.remove(r)
        host.shared.sort(key=lambda x: (x.road_id, x.s_start))
        host.crossed_roads = sorted(set(host.crossed_roads).union(*(r.crossed_roads for r in riders)))
        flags.append(Flag("FR-CR-3:spui_deck", host.id, "FR-CR-3", f"one deck for the SPUI crossing: {', '.join(r.id for r in riders)} ride it; their abutments left out"))
    return flags


def _cover(host: Structure, road: Road, riders: list[tuple[Road, Structure]]) -> None:
    """Lengthen ``host`` and widen its overhang per station (D-134) over the riders' decks."""
    pts = []
    for rroad, r in riders:
        poly = _plan(rroad, r)
        for g in getattr(poly, "geoms", [poly]):
            pts.extend(g.exterior.coords)
    s, u = _proj(road, pts)
    s, u = np.asarray(s, dtype=float), np.asarray(u, dtype=float)
    reach = float(np.abs(u).max())  # a skewed end row covers its far corner only this much further along
    ta, tb = abs(_end_slope(host, host.s_start)), abs(_end_slope(host, host.s_end))
    lo = max(min(host.s_start, float(s.min()) - ta * reach), 0.0)
    hi = min(max(host.s_end, float(s.max()) + tb * reach), road.length)
    for sp in host.supports:
        if sp.kind == "abutment":
            sp.station = lo if abs(sp.station - host.s_start) <= abs(sp.station - host.s_end) else hi
    reach_at, corners = _outline_reach(road, riders)
    stations = np.unique(np.concatenate([np.arange(lo, hi, COVER_STEP_M), [hi], corners]))
    stations = stations[(stations >= lo) & (stations <= hi)]
    xs = road.cross_section
    for side, sign, width in (("left", 1.0, xs.width_left), ("right", -1.0, xs.width_right)):
        w = [width(float(a)) for a in stations]
        edge = [wi + max(host.deck.overhang_at(side, float(a)), reach_at(float(a), sign) - wi) for a, wi in zip(stations, w, strict=True)]
        edge = _sweepable_edge(stations, edge, [sign * _end_slope(host, float(a)) for a in stations])
        values = _thinned([(float(a), e - wi) for a, e, wi in zip(stations, edge, w, strict=True)])
        profile = Piecewise([Knot(a, v, host.deck.prov) for a, v in values])
        if side == "left":
            host.deck.overhang_left_at = profile
        else:
            host.deck.overhang_right_at = profile
    host.s_start, host.s_end = lo, hi


def _outline_reach(road: Road, riders: list[tuple[Road, Structure]]):
    """The riders' outlines on ``road``'s stations: ``reach(s, sign)``, the farthest ``sign * u`` on
    station ``s`` (-inf off them), and the stations of the outlines' corners plus one just past each
    end. A rider rides over its whole pavement, so a twin joint's trim (D-134) does not narrow it."""
    import shapely

    outlines, corners = [], []
    beyond = _past_ends(road)
    for rroad, r in riders:
        poly = _plan(rroad, r, floor=0.0)
        if not beyond.is_empty:
            poly = poly.difference(beyond)  # past an end the projection clamps onto the end row: no widening there
        for g in getattr(poly, "geoms", [poly]):
            if g.geom_type != "Polygon" or g.is_empty:
                continue
            s, u = (np.asarray(v, dtype=float) for v in _proj(road, list(g.exterior.coords)))
            su = shapely.Polygon(list(zip(s, u, strict=True)))
            outlines.append(su if su.is_valid else shapely.make_valid(su))
            corners.extend([*s.tolist(), float(s.min()) - COVER_END_M, float(s.max()) + COVER_END_M])
    union = shapely.union_all(outlines) if outlines else shapely.Polygon()
    umax = 1.0 if union.is_empty else max(abs(v) for v in union.bounds[1::2]) + 1.0

    def reach(s: float, sign: float) -> float:
        cut = union.intersection(shapely.LineString([(s, -umax), (s, umax)]))
        us = [c[1] for g in getattr(cut, "geoms", [cut]) if not g.is_empty for c in g.coords]
        return max((sign * v for v in us), default=-math.inf)

    return reach, np.asarray(corners, dtype=float)


def _past_ends(road: Road):
    """Plan half-planes beyond the road's two ends, square to it there."""
    import shapely

    out = []
    for s, out_dir in ((0.0, -1.0), (road.length, 1.0)):
        x, y, h, _k = road.alignment.evaluate(s)
        t = np.array([math.cos(h), math.sin(h)]) * out_dir
        n = np.array([-t[1], t[0]])
        p = np.array([x, y])
        far = PAST_END_REACH_M
        out.append(shapely.Polygon([p + n * far, p + n * far + t * far, p - n * far + t * far, p - n * far]))
    return shapely.union_all(out)


def _sweepable_edge(stations, edge: list[float], slope: list[float]) -> list[float]:
    """Raise a deck edge (|u| per station) until its skewed station lines cross it once (D-180).

    A line s = r + t u meets the edge once while ``slope`` (t times the side's sign) times the edge's
    rise per metre stays below 1; where the riders' outline asks for more, the edge is widened along
    the steepest line the grid holds, onto the rider, whose own grid meets it there (D-180)."""
    e = list(edge)
    for i in range(len(e) - 2, -1, -1):  # rising toward larger s
        k = slope[i + 1]
        if k > 0.0:
            e[i] = max(e[i], e[i + 1] - (1.0 - EDGE_SLOPE_MARGIN) / k * (stations[i + 1] - stations[i]))
    for i in range(1, len(e)):  # falling toward larger s
        k = slope[i - 1]
        if k < 0.0:
            e[i] = max(e[i], e[i - 1] + (1.0 - EDGE_SLOPE_MARGIN) / k * (stations[i] - stations[i - 1]))
    return e


def _thinned(values: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Knots on a straight run between their neighbours dropped (within ``COVER_THIN_M``)."""
    out = [values[0]]
    for i in range(1, len(values) - 1):
        (s0, v0), (s1, v1), (s2, v2) = out[-1], values[i], values[i + 1]
        if abs(v1 - (v0 + (v2 - v0) * (s1 - s0) / (s2 - s0))) > COVER_THIN_M:
            out.append(values[i])
    out.append(values[-1])
    return out


def _ride_ends(host: Structure, hroad: Road, rroad: Road, a: float, b: float) -> SharedSpan:
    """A SPUI rider's stretch on the widened host deck and its station-line skew at each end (D-180).

    Each end runs on from the rider's own deck end while its centre line stays on the host deck; there
    its first own row is drawn along the host deck edge (or the host's skewed end row) it meets."""
    xs = hroad.cross_section
    ta, tb = _end_slope(host, host.s_start), _end_slope(host, host.s_end)

    def edge(sign: float, s: float) -> float:
        side = "left" if sign > 0 else "right"
        return (xs.width_left if sign > 0 else xs.width_right)(s) + host.deck.overhang_at(side, s)

    def on_deck(s: float) -> bool:
        hs, hu = _proj1(hroad, rroad.alignment.offset_point(s, 0.0))
        return host.s_start + ta * hu <= hs <= host.s_end + tb * hu and abs(hu) <= edge(1.0 if hu >= 0.0 else -1.0, hs)

    def run_on(s: float, toward: float, limit: float) -> float:
        if not on_deck(s - toward * RIDE_PROBE_M):
            return s
        lo, hi = s, s
        while on_deck(hi):
            lo, hi = hi, hi + toward * RIDE_PROBE_M
            if (hi - limit) * toward >= 0.0:
                return limit
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if on_deck(mid) else (lo, mid)
        return lo

    def skew(s: float) -> float:
        if s <= 0.0 or s >= rroad.length:
            return 0.0
        hs, hu = _proj1(hroad, rroad.alignment.offset_point(s, 0.0))
        sign = 1.0 if hu >= 0.0 else -1.0
        _hx, _hy, hh, _k = hroad.alignment.evaluate(hs)
        ht, hn = np.array([math.cos(hh), math.sin(hh)]), np.array([-math.sin(hh), math.cos(hh)])
        if abs(hs - (host.s_end + tb * hu)) < RIDE_PROBE_M:
            line = tb * ht + hn
        elif abs(hs - (host.s_start + ta * hu)) < RIDE_PROBE_M:
            line = ta * ht + hn
        else:
            slope = (edge(sign, hs + RIDE_PROBE_M) - edge(sign, hs - RIDE_PROBE_M)) / (2.0 * RIDE_PROBE_M)
            line = ht + sign * slope * hn
        _x, _y, rh, _k = rroad.alignment.evaluate(s)
        rt, rn = np.array([math.cos(rh), math.sin(rh)]), np.array([-math.sin(rh), math.cos(rh)])
        across = float(line @ rn)
        if abs(across) < 1e-9:
            return 0.0
        return float(np.clip(float(line @ rt) / across, -MAX_RIDE_SKEW, MAX_RIDE_SKEW))

    def along_edge(s: float, t: float) -> bool:
        """Whether the rider's row at ``s`` skewed by ``t`` lies on the host deck's boundary across its whole section."""
        rxs = rroad.cross_section
        wl, wr = rxs.width_left(s), rxs.width_right(s)
        for k in range(RIDE_SAMPLES + 1):
            u = -wr + k * (wl + wr) / RIDE_SAMPLES
            sr = min(max(s + t * u, 0.0), rroad.length)
            hs, hu = _proj1(hroad, rroad.alignment.offset_point(sr, u))
            sign = 1.0 if hu >= 0.0 else -1.0
            e = edge(sign, hs)
            on_side = abs(abs(hu) - e) <= RIDE_ROW_TOL_M and host.s_start + ta * hu - RIDE_ROW_TOL_M <= hs <= host.s_end + tb * hu + RIDE_ROW_TOL_M
            on_end = min(abs(hs - host.s_end - tb * hu), abs(hs - host.s_start - ta * hu)) <= RIDE_ROW_TOL_M and abs(hu) <= e + RIDE_ROW_TOL_M
            if not (on_side or on_end):
                return False
        return True

    ends = []
    for own, toward, limit in ((a, -1.0, 0.0), (b, 1.0, rroad.length)):
        s = run_on(own, toward, limit)
        t = skew(s) if s != own else 0.0
        if s != own and 0.0 < s < rroad.length and not along_edge(s, t):
            s, t = own, 0.0  # the deck edge runs alongside the rider, not across it: no row can follow it
        ends.append((s, t))
    (s0, t0), (s1, t1) = ends
    return SharedSpan(rroad.id, s0, s1, t0, t1)
