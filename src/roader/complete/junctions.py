"""L6 junction areas from a planar partition of the road edge lines (FR-SG-3, AC-H4, D-046).

Where a ramp leaves or joins another road, or a road ends on another road's
pavement, independently swept roads overlap. Each such place becomes one
junction area that replaces the overlapping sweeps:

1. Participants: the roads meeting at a node, each with an anchor station (a road
   end, or the station a branch end projects to). Nodes come from diverge and
   merge links and from road ends that lie on another road's pavement at grade.
2. Each participant's station interval grows away from the node until its cross
   section line is at least ``GORE_GAP_M`` clear of every other participant's
   pavement, plus ``SEAM_MARGIN_M``. Interval ends inside a road are seams.
3. Outline: the union of the participants' pavement over their intervals (the
   planar partition of their edge lines), with every gore pocket between two
   neighbouring seams closed by a straight line across it.
4. Lifting: each seam stores a patch of its road's surface, and lifted sections
   of every participant sit inside the area; ``JunctionArea.surface_z`` blends
   them (D-046), so elevation and slope match each road at its seam.

Areas that overlap each other are merged into one area and regrown (D-069); a third
road whose pavement runs into an area at its level, alongside a participant, joins it
and the area regrows (D-136). An area may sit next to a
deck: a participant's interval stops at its own deck's end, where the seam is the
deck's skewed end row, and leaves out any span the road rides on another deck
(D-073, D-076); inside a deck's skew ramp a seam is tested clear on every row the
solids may skew there. No other structure's support may stand in the area, another
road's deck over it must clear it by ``LEVEL_DZ_M``, and the lifted surface must stay
within ``LEVEL_DZ_M`` of every participant it covers. Otherwise the node is flagged.

Shared pavement (D-070): two roads at the same level whose pavements still overlap
outside every junction area (adjacent ramps, twin carriageways, a ramp that never
separates from its mainline) each get one ``shared`` area over their overlapping
interval. The overlap is split midway between the two roads' edges (the midpoint
of each overlap chord across the narrower road), or given wholly to the narrower
road when it lies inside the other; each road keeps its own surface on its side,
and both outlines carry the same split vertices so their faces conform (D-021).
A shared interval ends where its row clears the other pavement by ``SHARED_GAP_M``:
there is no gore to close, so abutting pavements split only where they overlap (D-137).

Outline vertices closer than ``MIN_EDGE_M`` are merged (FR-SV-5).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import split as split_polygon

from roader.model.provenance import Provenance, Source
from roader.model.schema import (
    ELEMENT_FAILED,
    Flag,
    JunctionArea,
    JunctionSeam,
    Road,
    RoadModel,
    Structure,
    Support,
)
from roader.model.serialize import FLOAT_DIGITS, stable_id
from roader.solids.stations import RAMP_FACTOR, RAMP_MIN_M, support_block

GORE_GAP_M = 1.0  # a seam's cross-section line stays this clear of other participants' pavement
SEAM_MARGIN_M = 1.0  # added beyond the first clear station
SHORT_PIECE_M = 0.05  # a shared piece at a road end shorter than this gets no region (D-172)
SEARCH_STEP_M = 0.5
MAX_REACH_M = 200.0  # roads still overlapping this far from the node are a fitting problem, not a junction
LOCAL_REACH_M = MAX_REACH_M + 100.0  # footprint of another participant considered around its anchor
TOUCH_LATERAL_M = 1.0  # a road end this far outside another road's pavement edge still touches it
END_SNAP_M = 0.5  # anchors this close to a road end are that end
LEVEL_DZ_M = 1.0  # a road end within this of the other surface is at grade (else it passes over or under)
NODE_MERGE_M = 1.0
SECTION_SPACING_M = 5.0  # lifted interior sections along each participant
SECTION_CLEAR_M = 2.0  # no interior section this close to a seam
OUTLINE_STEP_M = 2.0
OUTLINE_CHORD_M = 0.01
# The solids ramp a deck end's skew to zero over RAMP_FACTOR * |tan skew| * umax (solids.stations).
# Seams there follow the skewed station line; clearance is tested on every row up to the end skew,
# over a ramp estimated with this generous toe allowance in umax (D-073).
FAN_TOE_M = 60.0
INTERSECTION_ANGLE = math.radians(45.0)
END_OVERLAP_M2 = 1.0  # two road ends at one node whose pavements overlap more than this meet in an area (D-152)
END_REACH_M = 30.0  # pavement considered either side of such an end
CROSSING_ANGLE = math.radians(20.0)  # centrelines crossing on one level wider than this meet in an area; narrower weave (D-135, D-151)
STEP_FLAG_M = 0.05  # participants disagreeing by more at the node are flagged (FR-AF-3)
DERIV_STEP_M = 1e-3  # one-sided rates at the seam itself, not across a knot just past it (D-130)
GORE_OUTSIDE_FRACTION = 0.99
# A gore closure joins two seam rows that cleared each other by about GORE_GAP_M; a longer
# chord would cut across the outside of a curve, not a gore.
GORE_CLOSURE_MAX_M = 6.0
_TRUST = {Source.MEASURED: 0, Source.INVENTORY: 1, Source.VECTOR: 2, Source.RULE: 3}
LIFT_RULE_ID = "junction.lift"
MAX_ROUNDS = 40  # merge rounds of overlapping areas
MIN_EDGE_M = 0.01  # outline vertices closer than this are one vertex (well clear of the 1 mm of FR-SV-5)
CONFORM_TOL_M = 2e-6  # a vertex this close to another outline's edge lies on it (D-021)
CONFORM_SNAP_M = 5e-3  # a vertex this close to another outline's edge is put into it (D-159); half MIN_EDGE_M
SHARED_MIN_M2 = 0.05  # overlaps smaller than this are rounding, not shared pavement
SHARED_STEP_M = 1.0  # overlap chords along the narrower road
SHARED_GAP_M = 0.25  # a shared region ends where its row clears the other pavement by this (no gore to close, D-137)
SHARED_REACH_M = 100.0  # the other road's footprint considered beyond the overlap
EDGE_TOL_M = 0.05  # a chord end this close to a road's edge lies on that edge
CONTAINED_FRACTION = 0.8  # chords wholly inside the narrower road: it keeps the overlap
SPLIT_EXTEND_M = 2.0
SKEW_SECTION_M = 1.0  # lifted sections of a road across its skewed seam row
ROW_MATCH_M = 0.01  # overlay may move a seam row end by millimetres; the row itself is written
MIN_CHORD_M = 0.05  # shorter chords near an overlap tip are left out of the split line (FR-SV-5)
SHARED_RULE_ID = "junction.shared_split"


@dataclass
class _Node:
    x: float
    y: float
    anchors: dict[str, float]  # road id -> anchor station


# ---------------------------------------------------------------- road geometry helpers


_SAMPLES: dict[int, tuple[object, np.ndarray, cKDTree]] = {}


def _project(road: Road, x: float, y: float) -> tuple[float, float]:
    """``Alignment.project`` seeded from a cached 1 m sample tree (same Newton steps, same result)."""
    al = road.alignment
    hit = _SAMPLES.get(id(al))
    if hit is None or hit[0] is not al:
        length = al.length
        count = max(2, math.ceil(length) + 1)
        st = np.array([length * i / (count - 1) for i in range(count)])
        hit = (al, st, cKDTree(np.array([al.evaluate(float(v))[:2] for v in st])))
        _SAMPLES[id(al)] = hit
    _al, st, tree = hit
    s = float(st[int(tree.query((x, y))[1])])
    length = al.length
    for _ in range(8):
        px, py, heading, k = al.evaluate(s)
        tx, ty = math.cos(heading), math.sin(heading)
        dx, dy = x - px, y - py
        along = dx * tx + dy * ty
        lateral = -dx * ty + dy * tx
        denom = 1.0 - k * lateral
        if abs(denom) < 1e-6:
            break
        ds = along / denom
        s = min(max(s + ds, 0.0), length)
        if abs(ds) < 1e-9:
            break
    px, py, heading, _k = al.evaluate(s)
    return s, -(x - px) * math.sin(heading) + (y - py) * math.cos(heading)


def _edge_stations(road: Road, a: float, b: float) -> list[float]:
    """Stations from a to b dense enough for a chord error under OUTLINE_CHORD_M, with width knots."""
    out = [a]
    s = a
    while s < b - 1e-9:
        k = abs(road.alignment.evaluate(s)[3])
        step = OUTLINE_STEP_M if k < 1e-9 else min(OUTLINE_STEP_M, math.sqrt(8.0 * OUTLINE_CHORD_M / k))
        s = min(b, s + step)
        out.append(s)
    xs = road.cross_section
    knots = {kn.s for pw in (xs.width_left, xs.width_right) for kn in pw.knots if a + 1e-3 < kn.s < b - 1e-3}
    return sorted(set(out) | knots)


def _row(road: Road, s: float) -> list[tuple[float, float]]:
    """Right edge, reference line, left edge at station s."""
    xs = road.cross_section
    return [
        road.alignment.offset_point(s, -xs.width_right(s)),
        road.alignment.offset_point(s, 0.0),
        road.alignment.offset_point(s, xs.width_left(s)),
    ]


def _footprint(road: Road, a: float, b: float) -> Polygon:
    st = _edge_stations(road, a, b)
    xs = road.cross_section
    right = [road.alignment.offset_point(s, -xs.width_right(s)) for s in st]
    left = [road.alignment.offset_point(s, xs.width_left(s)) for s in reversed(st)]
    ring = right + [road.alignment.offset_point(b, 0.0)] + left + [road.alignment.offset_point(a, 0.0)]
    return shapely.make_valid(Polygon(ring)) if not Polygon(ring).is_valid else Polygon(ring)


def _row_line(road: Road, s: float) -> LineString:
    r = _row(road, s)
    return LineString([r[0], r[2]])


# Per road: (a, b, kind, tan skew at a, tan skew at b) of stretches with no pavement sweep:
# its own decks ("deck") and spans it rides on another road's deck ("carried", D-076). Set by build_junctions.
_SPANS: dict[str, list[tuple[float, float, str, float, float]]] = {}
_FANS: dict[str, list[tuple[float, float, float, float]]] = {}  # (a, b, s_end, tan skew) skewed-station zones


class _Clamp(float):
    """An interval end stopped at a deck end: the seam lies on the deck's (possibly skewed) end row."""


def _set_spans(model: RoadModel) -> None:
    _SPANS.clear()
    _FANS.clear()
    for st in model.structures:
        sups = sorted(st.supports, key=lambda sp: (sp.station, sp.id))

        def tan_at(end: float, sups=sups) -> float:
            return math.tan(min(sups, key=lambda sp: abs(sp.station - end)).skew_rad) if sups else 0.0

        ta, tb = tan_at(st.s_start), tan_at(st.s_end)
        _SPANS.setdefault(st.carried_road, []).append((st.s_start, st.s_end, "deck", ta, tb))
        for sh in st.shared:
            _SPANS.setdefault(sh.road_id, []).append((sh.s_start, sh.s_end, "carried", 0.0, 0.0))
        road = next((r for r in model.roads if r.id == st.carried_road), None)
        if road is None:
            continue
        xs = road.cross_section
        half = max(k.value for pw in (xs.width_left, xs.width_right) for k in pw.knots) + st.deck.overhang_m
        umax = 1.25 * (half + FAN_TOE_M) + 1.0
        for end, t, sign in ((st.s_start, ta, -1.0), (st.s_end, tb, 1.0)):
            if t != 0.0:
                reach = RAMP_FACTOR * abs(t) * umax + RAMP_MIN_M
                lo, hi = (end - reach, end) if sign < 0 else (end, end + reach)
                _FANS.setdefault(st.carried_road, []).append((lo, hi, end, t))
    for v in _SPANS.values():
        v.sort()


def _span_at(rid: str, s: float) -> tuple[float, float, str, float, float] | None:
    for span in _SPANS.get(rid, []):
        if span[0] + 1e-6 < s < span[1] - 1e-6:
            return span
    return None


def _pieces(rid: str, a: float, b: float) -> list[tuple[float, float]]:
    """Parts of [a, b] with a pavement sweep (no deck, not riding another deck)."""
    out = [(a, b)]
    for sa, sb, _k, _ta, _tb in _SPANS.get(rid, []):
        nxt = []
        for p0, p1 in out:
            if sb <= p0 or sa >= p1:
                nxt.append((p0, p1))
                continue
            if sa > p0:
                nxt.append((p0, sa))
            if sb < p1:
                nxt.append((sb, p1))
        out = nxt
    return [(p0, p1) for p0, p1 in out if p1 - p0 > 1e-3]


def _end_skew(rid: str, s: float) -> float:
    """tan skew of the deck end at station s (0 if s is no deck end): the row there is skewed (D-073)."""
    for a, b, kind, ta, tb in _SPANS.get(rid, []):
        if kind == "deck":
            if abs(s - a) <= 1e-6:
                return ta
            if abs(s - b) <= 1e-6:
                return tb
    return 0.0


def road_half(road: Road, s: float) -> float:
    xs = road.cross_section
    return 0.5 * (xs.width_left(s) + xs.width_right(s))


def _skew_station(road: Road, width, s: float, t: float, sign: float, extra: float = 0.0) -> float:
    """Station where the skewed line through s meets the offset width(.) + extra (as the solids grid solves it)."""
    sv = s
    for _ in range(6):
        sv = min(max(s + t * sign * (width(sv) + extra), 0.0), road.length)
    return sv


def _seam_row_pts(road: Road, s: float) -> list[tuple[float, float]]:
    """Right edge, reference line, left edge of the row at s, skewed like a deck end row when s is one."""
    t = _end_skew(road.id, s)
    if t == 0.0:
        return _row(road, s)
    xs = road.cross_section

    def at(width, sign: float) -> tuple[float, float]:
        sv = _skew_station(road, width, s, t, sign)
        return road.alignment.offset_point(sv, sign * width(sv))

    return [at(xs.width_right, -1.0), road.alignment.offset_point(s, 0.0), at(xs.width_left, 1.0)]


def _skewed_footprint(road: Road, a: float, b: float) -> Polygon:
    """Pavement footprint over [a, b]; an end at a deck end follows the deck's skewed end row."""
    ta, tb = _end_skew(road.id, a), _end_skew(road.id, b)
    if ta == 0.0 and tb == 0.0:
        return _footprint(road, a, b)
    xs = road.cross_section

    def edge(u_of, sign: float) -> list[tuple[float, float]]:
        s0 = _skew_station(road, u_of, a, ta, sign)
        s1 = _skew_station(road, u_of, b, tb, sign)
        st = [s0] + [v for v in _edge_stations(road, a, b) if s0 < v < s1] + [s1]
        return [road.alignment.offset_point(v, sign * u_of(v)) for v in st]

    right = edge(xs.width_right, -1.0)
    left = edge(xs.width_left, 1.0)
    ring = right + [road.alignment.offset_point(b, 0.0)] + left[::-1] + [road.alignment.offset_point(a, 0.0)]
    poly = Polygon(ring)
    return poly if poly.is_valid else shapely.make_valid(poly)


def _rfp(road: Road, a: float, b: float) -> Polygon:
    """Footprint of the swept pavement over [a, b] (decks and carried spans left out)."""
    parts = [_skewed_footprint(road, p0, p1) for p0, p1 in _pieces(road.id, a, b)]
    if not parts:
        return Polygon()
    return parts[0] if len(parts) == 1 else shapely.union_all(parts)


def _row_shape(road: Road, s: float):
    """The cross-section line at s, widened to every row the solids may skew there (a deck's ramp, D-073)."""
    line = _row_line(road, s)
    for lo, hi, _end, t in _FANS.get(road.id, []):
        if lo <= s <= hi:
            xs = road.cross_section
            wr, wl = xs.width_right(s), xs.width_left(s)
            fan = [(s, -wr), (min(max(s - t * wr, 0.0), road.length), -wr), (s, 0.0), (min(max(s + t * wl, 0.0), road.length), wl), (s, wl)]
            pts = [road.alignment.offset_point(a, u) for a, u in fan]
            tris = [Polygon(pts[:3]), Polygon(pts[2:])]
            return shapely.union_all([line, *[g for g in tris if g.is_valid and g.area > 1e-9]])
    return line


def _clear(road: Road, s: float, others: list[Polygon], gap: float = GORE_GAP_M) -> bool:
    shape = _row_shape(road, s)
    return all(shape.distance(p) >= gap for p in others if not p.is_empty)


def _source(road: Road) -> tuple[Source, float, str | None]:
    if road.prov is not None:
        return road.prov.source, float(road.prov.confidence), road.prov.rule_id
    xs = road.cross_section
    provs = [e.prov for e in road.alignment.elements] + [e.prov for e in road.profile.elements]
    for pw in (xs.width_left, xs.width_right, xs.slope_left, xs.slope_right, xs.pavement_thickness):
        provs += [k.prov for k in pw.knots]
    worst = max(provs, key=lambda p: _TRUST[Source(p.source)])
    return Source(worst.source), min(float(p.confidence) for p in provs), worst.rule_id


# ---------------------------------------------------------------- nodes


def _snap_end(road: Road, s: float) -> float:
    if s <= END_SNAP_M:
        return 0.0
    if s >= road.length - END_SNAP_M:
        return road.length
    return s


def _touches(model: RoadModel) -> tuple[list[_Node], list[Flag]]:
    """Road ends on another road's pavement at grade, and diverge/merge links at grade."""
    roads = {r.id: r for r in model.roads}
    nodes: list[_Node] = []
    flags: list[Flag] = []
    for link in sorted(model.links, key=lambda lk: lk.id):
        if link.kind not in ("diverge", "merge") or link.from_road not in roads or link.to_road not in roads:
            continue
        if link.kind == "diverge":
            branch, end, trunk, s_t = roads[link.to_road], link.to_end, roads[link.from_road], link.from_s
        else:
            branch, end, trunk, s_t = roads[link.from_road], link.from_end, roads[link.to_road], link.to_s
        s_b = 0.0 if end == "start" else branch.length
        x, y = branch.alignment.offset_point(s_b, 0.0)
        u_t = _project(trunk, x, y)[1]
        if s_t is None:
            s_t = _project(trunk, x, y)[0]
        dz = branch.surface_z(s_b, 0.0) - trunk.surface_z(float(s_t), u_t)
        if abs(dz) > LEVEL_DZ_M:
            flags.append(Flag("FR-SG-3:not_level", link.id, "FR-SG-3",
                              f"{branch.id} meets {trunk.id} {dz:+.2f} m off its surface; no junction area"))
            continue
        nodes.append(_Node(x, y, {branch.id: s_b, trunk.id: _snap_end(trunk, float(s_t))}))
    # Coarse reference lines, to skip projecting onto roads that are nowhere near.
    coarse = {}
    for road in model.roads:
        n = max(2, math.ceil(road.length / 10.0) + 1)
        line = LineString([road.alignment.offset_point(road.length * i / (n - 1), 0.0) for i in range(n)])
        xs = road.cross_section
        reach = max(k.value for pw in (xs.width_left, xs.width_right) for k in pw.knots) + TOUCH_LATERAL_M + 10.0
        coarse[road.id] = (line, reach)
    for road in model.roads:
        for s_e in (0.0, road.length):
            x, y = road.alignment.offset_point(s_e, 0.0)
            z = road.surface_z(s_e, 0.0)
            anchors = {road.id: s_e}
            interior = False
            for other in model.roads:
                if other.id == road.id:
                    continue
                line, reach = coarse[other.id]
                if line.distance(Point(x, y)) > reach:
                    continue
                s, u = _project(other, x, y)
                px, py = other.alignment.offset_point(s, u)
                if math.hypot(px - x, py - y) > END_SNAP_M:
                    continue  # beyond the other road's end
                xs = other.cross_section
                if not -xs.width_right(s) - TOUCH_LATERAL_M <= u <= xs.width_left(s) + TOUCH_LATERAL_M:
                    continue
                if abs(other.surface_z(s, u) - z) > LEVEL_DZ_M:
                    continue
                s = _snap_end(other, s)
                anchors[other.id] = s
                interior = interior or 0.0 < s < other.length
            if interior or len(anchors) >= 3 or (len(anchors) == 2 and _ends_overlap(model, anchors)):
                nodes.append(_Node(x, y, anchors))
    nodes.extend(_at_grade_crossings(model, coarse))
    return nodes, flags


def _ends_overlap(model: RoadModel, anchors: dict[str, float]) -> bool:
    """Two road ends at one node whose pavements overlap past the node: a corner or a ragged joint (D-152)."""
    (ra, sa), (rb, sb) = sorted(anchors.items())
    a, b = model.road(ra), model.road(rb)

    def near(road: Road, s: float) -> Polygon:
        return _rfp(road, max(0.0, s - END_REACH_M), min(road.length, s + END_REACH_M))

    pa, pb = near(a, sa), near(b, sb)
    return not pa.is_empty and not pb.is_empty and pa.intersection(pb).area > END_OVERLAP_M2


def _at_grade_crossings(model: RoadModel, coarse) -> list[_Node]:
    """Centrelines crossing on one level wider than ``CROSSING_ANGLE``, away from both roads' ends, meet in an area (D-151)."""
    out = []
    roads = sorted(model.roads, key=lambda r: r.id)
    for i, a in enumerate(roads):
        for b in roads[i + 1 :]:
            la, lb = coarse[a.id][0], coarse[b.id][0]
            if not la.intersects(lb):
                continue
            inter = la.intersection(lb)
            for p in sorted((g for g in shapely.get_parts(inter) if g.geom_type == "Point"), key=lambda g: (g.x, g.y)):
                sa, ua = _project(a, p.x, p.y)
                sb, ub = _project(b, p.x, p.y)
                if min(sa, a.length - sa, sb, b.length - sb) <= END_SNAP_M:
                    continue  # a road end on the other: found as a touch
                if abs(math.sin(a.alignment.evaluate(sa)[2] - b.alignment.evaluate(sb)[2])) <= math.sin(CROSSING_ANGLE):
                    continue  # side by side: shared pavement (D-070, D-135)
                if abs(a.surface_z(sa, ua) - b.surface_z(sb, ub)) > LEVEL_DZ_M:
                    continue  # one passes over the other
                if _span_at(a.id, sa) is not None or _span_at(b.id, sb) is not None:
                    continue  # on a deck or riding another road: a structure, not a street corner
                x, y = a.alignment.offset_point(sa, 0.0)
                out.append(_Node(x, y, {a.id: sa, b.id: _project(b, x, y)[0]}))
    return out


# ---------------------------------------------------------------- intervals


def _local_footprint(road: Road, anchor: float) -> Polygon:
    return _rfp(road, max(0.0, anchor - LOCAL_REACH_M), min(road.length, anchor + LOCAL_REACH_M))


def _first_clear(road: Road, start: float, direction: float, others: list[Polygon], gap: float = GORE_GAP_M) -> float | None:
    """First station from start (moving in direction) whose cross-section line clears every other footprint.

    None when the road ends first; NaN when the roads still overlap MAX_REACH_M from the node.
    """
    s = start
    while 0.0 <= s <= road.length:
        if abs(s - start) > MAX_REACH_M:
            return math.nan
        span = _span_at(road.id, s)
        if span is not None:
            if span[2] == "carried":
                return None  # the road has no sweep beyond: like its end
            return _Clamp(span[1] if direction < 0 else span[0])
        if _clear(road, s, others, gap):
            return s
        s += direction * SEARCH_STEP_M
    return None


def _carried_edge(rid: str, s: float, direction: float) -> bool:
    """s is the end of a carried span and the span lies in ``direction``."""
    for a, b, kind, _ta, _tb in _SPANS.get(rid, []):
        if kind == "carried" and ((direction < 0 and abs(s - b) <= 1e-6) or (direction > 0 and abs(s - a) <= 1e-6)):
            return True
    return False


def _deck_edge(rid: str, s: float, direction: float) -> bool:
    """s is a deck end and the deck lies in ``direction``."""
    for a, b, kind, _ta, _tb in _SPANS.get(rid, []):
        if kind == "deck" and ((direction < 0 and abs(s - b) <= 1e-6) or (direction > 0 and abs(s - a) <= 1e-6)):
            return True
    return False


def _keep_off_decks(rid: str, lo: float, hi: float) -> tuple[float, float]:
    """Margins never carry an interval end onto a deck: it stops at the deck end (D-073)."""
    for a, b, kind, _ta, _tb in _SPANS.get(rid, []):
        if kind != "deck":
            continue
        if a < lo < b:
            lo = _Clamp(b)
        if a < hi < b:
            hi = _Clamp(a)
    return lo, hi


def _interval(road: Road, anchor: float, others: list[Polygon]) -> tuple[float, float] | None:
    """Station interval of one participant, or None if it never clears the others."""
    length = road.length
    span = _span_at(road.id, anchor) or next((sp for sp in _SPANS.get(road.id, []) if sp[2] == "carried" and sp[0] <= anchor <= sp[1]), None)
    if span is not None:
        # A branch end riding its parent's deck, or a node on a deck: the area starts at the nearer end
        # of the deck, where the road's own pavement does (D-073, D-076).
        if span[0] <= END_SNAP_M:
            anchor = span[1]
        elif span[1] >= length - END_SNAP_M:
            anchor = span[0]
        else:
            anchor = span[1] if anchor - span[0] >= span[1] - anchor else span[0]
        if span[2] == "deck":
            anchor = _Clamp(anchor)
    lo, hi = anchor, anchor
    on_deck_end = isinstance(anchor, _Clamp)
    if anchor > 0.0 and not _carried_edge(road.id, anchor, -1.0) and not (on_deck_end and _deck_edge(road.id, anchor, -1.0)):
        c = _first_clear(road, anchor, -1.0, others)
        if (c is None and anchor >= length) or (c is not None and math.isnan(c)):
            return None
        lo = 0.0 if c is None else c if isinstance(c, _Clamp) else max(0.0, c - SEAM_MARGIN_M)
    elif anchor > 0.0 and not on_deck_end:
        lo = 0.0
    if anchor < length and not _carried_edge(road.id, anchor, 1.0) and not (on_deck_end and _deck_edge(road.id, anchor, 1.0)):
        c = _first_clear(road, anchor, 1.0, others)
        if (c is None and anchor <= 0.0) or (c is not None and math.isnan(c)):
            return None
        hi = length if c is None else c if isinstance(c, _Clamp) else min(length, c + SEAM_MARGIN_M)
    elif anchor < length and not on_deck_end:
        hi = length
    lo, hi = _keep_off_decks(road.id, lo, hi)
    if lo < END_SNAP_M:
        lo = 0.0
    if hi > length - END_SNAP_M:
        hi = length
    if lo <= 0.0 and hi >= length:
        return None  # the whole road would be absorbed
    return lo, hi


def _grow(road: Road, lo: float, hi: float, others: list[Polygon], gap: float = GORE_GAP_M) -> tuple[float, float] | None:
    """Move interval ends whose cross-section line is not clear of ``others`` outward until it is."""
    length = road.length
    if lo > 0.0 and not isinstance(lo, _Clamp) and not _carried_edge(road.id, lo, -1.0) and not _clear(road, lo, others, gap):
        c = _first_clear(road, lo, -1.0, others, gap)
        if c is not None and math.isnan(c):
            return None
        lo = 0.0 if c is None else c if isinstance(c, _Clamp) else max(0.0, c - SEAM_MARGIN_M)
    if hi < length and not isinstance(hi, _Clamp) and not _carried_edge(road.id, hi, 1.0) and not _clear(road, hi, others, gap):
        c = _first_clear(road, hi, 1.0, others, gap)
        if c is not None and math.isnan(c):
            return None
        hi = length if c is None else c if isinstance(c, _Clamp) else min(length, c + SEAM_MARGIN_M)
    lo, hi = _keep_off_decks(road.id, lo, hi)
    if lo < END_SNAP_M:
        lo = 0.0
    if hi > length - END_SNAP_M:
        hi = length
    return lo, hi


# ---------------------------------------------------------------- build


def _failed(rids, what: str, exc: BaseException, effect: str = "left out, roads swept through it") -> list[Flag]:
    """FR-EX-1 flags, one per participant, for an area or region left out because building it raised (D-119, D-150)."""
    return [Flag(ELEMENT_FAILED, rid, "FR-SG-3", f"{what} {effect}; {type(exc).__name__}: {exc}") for rid in sorted(set(rids))]


def _safe_junction(model, roads, nodes, intervals, flags: list[Flag]) -> tuple[JunctionArea | None, str]:
    """``_junction`` under the no-crash contract: a raise drops the area and flags its participants (D-150)."""
    try:
        return _junction(model, roads, nodes, intervals)
    except Exception as exc:  # noqa: BLE001 - one area never aborts the unit (FR-EX-1, D-119)
        flags.extend(_failed(intervals, f"junction area of {sorted(intervals)}", exc))
        return None, f"building it raised {type(exc).__name__}"


def build_junctions(model: RoadModel) -> tuple[list[JunctionArea], list[Flag]]:
    """L6 junction and shared areas of the model (FR-SG-3, FR-SV-7). Deterministic; ids from content (D-011).

    Never raises (FR-EX-1, D-119, D-150): an area, split or shared region whose construction
    raises is left out and its roads flagged ``FR-EX-1:element_failed``, which holds the unit;
    anything else that raises leaves the unit with no areas, flagged the same way.
    """
    try:
        return _build_junctions(model)
    except Exception as exc:  # noqa: BLE001 - the areas never abort the unit (FR-EX-1, D-119)
        return [], _failed([r.id for r in model.roads], "every junction area", exc)


def _build_junctions(model: RoadModel) -> tuple[list[JunctionArea], list[Flag]]:
    roads = {r.id: r for r in model.roads}
    _SAMPLES.clear()
    _set_spans(model)
    nodes, flags = _touches(model)
    groups: list[tuple[list[_Node], dict[str, tuple[float, float]]]] = []
    stuck: list[_Node] = []
    for node in nodes:
        _reanchor(node, roads)
        fps = {rid: _local_footprint(roads[rid], s) for rid, s in node.anchors.items()}
        intervals: dict[str, tuple[float, float]] = {}
        ok = True
        for rid, s in sorted(node.anchors.items()):
            try:
                iv = _interval(roads[rid], s, [fp for other, fp in fps.items() if other != rid])
            except Exception as exc:  # noqa: BLE001 - one node never aborts the unit (FR-EX-1, D-150)
                flags.extend(_failed(node.anchors, f"junction area at ({node.x:.1f}, {node.y:.1f})", exc))
                iv = None
            if iv is None:
                ok = False
                break
            intervals[rid] = iv
        if not ok:
            stuck.append(node)
            continue
        groups.append(([node], intervals))
    full = {rid: _rfp(r, 0.0, r.length) for rid, r in roads.items()}
    # Nodes merged into one group were grown against their own roads only: regrow against all (D-153).
    groups = [(ns, (_regrow(roads, iv) or iv) if len(ns) > 1 else iv) for ns, iv in _merge(groups)]
    areas, group_of, settle_flags = _settle(model, roads, groups)
    flags.extend(settle_flags)
    areas = _split_overlaps(model, areas, roads, group_of, flags)
    zone_map: dict[str, list[tuple[str, tuple[float, float]]]] = {}
    for area in areas:
        for rid, iv in group_of[area.id][1].items():
            zone_map.setdefault(rid, []).append((area.id, iv))
    kept = []
    for area in areas:
        try:
            flags.extend(_step_flags(area, roads, group_of[area.id][0]))
        except Exception as exc:  # noqa: BLE001 - one area never aborts the unit (FR-EX-1, D-150)
            flags.extend(_failed(area.road_ids, f"junction area {area.id}", exc))
            continue
        kept.append(area)
    areas = kept
    shared, shared_flags, areas = _shared(model, roads, full, areas, zone_map)
    flags.extend(shared_flags)
    placed = [Polygon(a.outline, a.holes) for a in [*areas, *shared]]
    for node in stuck:
        if any(p.buffer(TOUCH_LATERAL_M).contains(Point(node.x, node.y)) for p in placed):
            continue
        flags.append(Flag("FR-SG-3:no_clear_seam", min(node.anchors), "FR-SG-3",
                          f"roads {sorted(node.anchors)} meeting at ({node.x:.1f}, {node.y:.1f}) do not separate within "
                          f"{MAX_REACH_M:.0f} m (or one lies wholly on the other); no junction area"))
    out = sorted([*areas, *shared], key=lambda a: a.id)
    try:
        flags.extend(_overlaps_left(model, roads, out))
    except Exception as exc:  # noqa: BLE001 - the overlap report never aborts the unit (FR-EX-1, D-150)
        flags.extend(_failed([r.id for r in model.roads], "the FR-SV-7 overlap check", exc, "did not run"))
    return out, flags


def _reanchor(node: _Node, roads: dict[str, Road]) -> None:
    """A branch end that rides its parent (D-076, D-095) meets it where its own pavement starts:
    the other roads are anchored at the projection of that point."""
    for rid, s in sorted(node.anchors.items()):
        for a, b, kind, _ta, _tb in _SPANS.get(rid, []):
            if kind != "carried" or not a - 1e-6 <= s <= b + 1e-6:
                continue
            road = roads[rid]
            end = b if a <= END_SNAP_M else a
            x, y = road.alignment.offset_point(end, 0.0)
            node.x, node.y = x, y
            for other in node.anchors:
                if other != rid:
                    node.anchors[other] = _snap_end(roads[other], _project(roads[other], x, y)[0])
            node.anchors[rid] = end
            return


def _merge(groups):
    """Merge node groups that share a road with overlapping intervals, or sit at the same point."""
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                (na, ia), (nb, ib) = groups[i], groups[j]
                close = any(math.hypot(a.x - b.x, a.y - b.y) <= NODE_MERGE_M for a in na for b in nb)
                shared = any(r in ib and ia[r][0] < ib[r][1] and ib[r][0] < ia[r][1] for r in ia)
                if close or shared:
                    groups[i] = (na + nb, _union_intervals(ia, ib))
                    del groups[j]
                    changed = True
                    break
            if changed:
                break
    return groups


def _union_intervals(ia: dict[str, tuple[float, float]], ib: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    merged = dict(ia)
    for r, (lo, hi) in ib.items():
        merged[r] = (min(lo, merged[r][0]), max(hi, merged[r][1])) if r in merged else (lo, hi)
    return merged


def _regrow(roads: dict[str, Road], intervals: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]] | None:
    """Grow every participant's interval until its ends clear all other participants (D-069)."""
    for _ in range(MAX_ROUNDS):
        fps = {
            r: _rfp(roads[r], max(0.0, lo - SHARED_REACH_M), min(roads[r].length, hi + SHARED_REACH_M))
            for r, (lo, hi) in intervals.items()
        }
        changed = False
        out = {}
        for r, (lo, hi) in sorted(intervals.items()):
            iv = _grow(roads[r], lo, hi, [fp for o, fp in fps.items() if o != r])
            if iv is None or (iv[0] <= 0.0 and iv[1] >= roads[r].length):
                return None
            changed = changed or iv != (lo, hi)
            out[r] = iv
        intervals = out
        if not changed:
            return intervals
    return None


def _settle(model: RoadModel, roads: dict[str, Road], groups):
    """Build the areas of the node groups, merging areas that overlap (D-069).

    Returns the areas, each area's (nodes, intervals) by area id, and flags.
    """
    dropped: list[Flag] = []
    nomerge: set[frozenset[str]] = set()
    nojoin: set[tuple[str, str]] = set()
    fulls: dict[str, Polygon] = {}
    for _round in range(MAX_ROUNDS):
        built: list[tuple[int, JunctionArea, Polygon]] = []
        problems: list[Flag] = []
        raised: list[Flag] = []
        for k, (group_nodes, intervals) in enumerate(groups):
            area, problem = _safe_junction(model, roads, group_nodes, intervals, raised)
            if area is None:
                problems.append(Flag("FR-SG-3:skipped", min(intervals), "FR-SG-3", f"junction of {sorted(intervals)} not built: {problem}"))
                continue
            built.append((k, area, Polygon(area.outline, area.holes)))
        action = _overlapping_pair(built, nomerge)
        if action is None:
            joined = _join_entering(model, roads, groups, built, nojoin, fulls, dropped)
            if joined:
                groups = _merge(groups)
                continue
            return [a for _k, a, _p in built], {a.id: groups[k] for k, a, _p in built}, dropped + problems + raised
        i, j = action[1], action[2]
        (na, ia), (nb, ib) = groups[i], groups[j]
        merged = _regrow(roads, _union_intervals(ia, ib))
        trial = None if merged is None else _safe_junction(model, roads, na + nb, merged, dropped)[0]
        if trial is None:
            ids = {k: a.id for k, a, _p in built}
            nomerge.add(frozenset((ids[i], ids[j])))
            continue
        else:
            groups[min(i, j)] = (na + nb, merged)
            del groups[max(i, j)]
        groups = _merge(groups)
    raise RuntimeError("junction areas did not settle")  # pragma: no cover - MAX_ROUNDS merges always settle


def _entering(roads: dict[str, Road], area: JunctionArea, poly: Polygon, intervals, fulls: dict[str, Polygon],
              skip: set[str]) -> tuple[str, tuple[float, float]] | None:
    """A road whose pavement outside the area runs into it at its level, alongside a participant (D-136).

    Also a participant's own pavement beyond its interval. Returns the road and the interval
    covering its pavement inside the area, or None.
    """
    for rid in sorted(roads):
        if rid in skip:
            continue
        road = roads[rid]
        if rid not in fulls:
            fulls[rid] = _rfp(road, 0.0, road.length)
        fp = fulls[rid]
        if fp.is_empty or not fp.intersects(poly):
            continue
        if rid in intervals:
            # A participant's own pavement beyond its interval running back into the area (D-136).
            fp = fp.difference(_rfp(road, *intervals[rid]).buffer(EDGE_TOL_M))
        for piece in shapely.get_parts(fp.intersection(poly)):
            if piece.geom_type != "Polygon" or piece.area < SHARED_MIN_M2:
                continue
            q = piece.representative_point()
            s, u = _project(road, q.x, q.y)
            if abs(road.surface_z(s, u) - area.lifted_z(q.x, q.y)) > LEVEL_DZ_M:
                continue
            h = road.alignment.evaluate(s)[2]
            alongside = False
            for other in intervals:
                if other == rid:
                    continue
                po = roads[other]
                so, uo = _project(po, q.x, q.y)
                xs = po.cross_section
                if -xs.width_right(so) - TOUCH_LATERAL_M <= uo <= xs.width_left(so) + TOUCH_LATERAL_M:
                    alongside = alongside or abs(math.sin(h - po.alignment.evaluate(so)[2])) < math.sin(INTERSECTION_ANGLE)
            if alongside:
                lo, hi = _stations_of(road, piece)
                if rid in intervals:
                    lo, hi = min(lo, intervals[rid][0]), max(hi, intervals[rid][1])
                return rid, (lo, hi)
    return None


def _join_entering(model, roads, groups, built, nojoin: set[tuple[str, str]], fulls, flags: list[Flag]) -> bool:
    """Grow the first area that a same-level road runs into by that road, if the grown area builds (D-136)."""
    for k, area, poly in built:
        nodes, intervals = groups[k]
        hit = _entering(roads, area, poly, intervals, fulls, {r for a, r in nojoin if a == area.id})
        if hit is None:
            continue
        rid, iv = hit
        merged = _regrow(roads, {**intervals, rid: iv})
        if merged is not None and _safe_junction(model, roads, nodes, merged, flags)[0] is not None:
            groups[k] = (nodes, merged)
            return True
        nojoin.add((area.id, rid))
    return False


def _overlapping_pair(built, nomerge=frozenset()) -> tuple[str, int, int] | None:
    for x in range(len(built)):
        for y in range(x + 1, len(built)):
            if frozenset((built[x][1].id, built[y][1].id)) in nomerge:
                continue  # their merge cannot be built: the overlap is split afterwards (D-090)
            if built[x][2].intersection(built[y][2]).area > 1e-6:
                return ("merge", built[x][0], built[y][0])
    return None


def _split_two(ai, aj, pi, pj, give_i, give_j, roads) -> tuple[list[JunctionArea], str]:
    gi = [g for g in give_i if not g.is_empty]
    gj = [g for g in give_j if not g.is_empty]
    new_i = _largest(pi.difference(shapely.union_all(gi))) if gi else pi
    new_j = _largest(pj.difference(shapely.union_all(gj))) if gj else pj
    if new_i is None or new_j is None:
        return [], "a piece is cut off"
    rows = {_round_xy(p) for a in (ai, aj) for sm in a.seams for p in _seam_row_pts(roads[sm.road_id], sm.s)}
    rings, index = [], []
    for k, poly in enumerate((orient(new_i, 1.0), orient(new_j, 1.0))):
        rings.append([tuple(map(float, q)) for q in poly.exterior.coords[:-1]])
        index.append((k, -1))
        for hole in poly.interiors:
            rings.append([tuple(map(float, q)) for q in hole.coords[:-1]])
            index.append((k, 0))
    rings = _unpoke(_conform(_snap_rings(rings, rows)), index, rows)
    fixed = []
    for k, a in enumerate((ai, aj)):
        outline = next(rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h == -1)
        holes = [rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h == 0 and len(set(rg)) >= 3]
        for sm in a.seams:
            problem = _check_rows(roads[sm.road_id], [(sm.s, sm.side)], outline)
            if problem:
                return [], problem
        if not Polygon(outline, holes).is_valid:
            return [], f"{a.id} outline is not valid after the split"
        fixed.append(dataclasses.replace(a, outline=outline, holes=holes,
                                         prov=dataclasses.replace(a.prov, flags=[*a.prov.flags, "FR-SG-3:shared_split"])))
    return fixed, ""


def _split_pair(ai, aj, pi, pj, pieces, fp_i, fp_j, roads) -> tuple[list[JunctionArea], str]:
    """Split two areas' overlap midway, else wholly to one of them (D-090)."""
    fixed, problem = [], "no overlap pieces"
    for mode in ("midway", "to_i", "to_j"):
        give_i, give_j = [], []
        for piece in pieces:
            if mode == "midway":
                ra = max(fp_i, key=lambda r, piece=piece: fp_i[r].intersection(piece).area)
                rb = max(fp_j, key=lambda r, piece=piece: fp_j[r].intersection(piece).area)
                qa, qb = _split_piece(roads[ra], roads[rb], piece)
            else:
                qa, qb = (piece, Polygon()) if mode == "to_i" else (Polygon(), piece)
            give_i.append(qb)
            give_j.append(qa)
        fixed, problem = _split_two(ai, aj, pi, pj, give_i, give_j, roads)
        if not problem:
            break
    return fixed, problem


def _abut_pair(model, roads, ai: JunctionArea, aj: JunctionArea, group_of, flags: list[Flag]) -> tuple[list[JunctionArea], str]:
    """Two areas whose intervals on a shared road overlap meet at one seam midway through the overlap (D-172).

    Each keeps its other intervals; both are rebuilt and must no longer overlap.
    """
    (ni, ivi), (nj, ivj) = group_of[ai.id], group_of[aj.id]
    ivi, ivj = dict(ivi), dict(ivj)
    cut = False
    for r in sorted(set(ivi) & set(ivj)):
        (lo_i, hi_i), (lo_j, hi_j) = ivi[r], ivj[r]
        lo, hi = max(lo_i, lo_j), min(hi_i, hi_j)
        if hi <= lo:
            continue
        if (lo_i, hi_i) == (lo, hi) or (lo_j, hi_j) == (lo, hi):
            return [], f"one interval on {r} lies within the other"
        m = 0.5 * (lo + hi)
        if lo_i < lo_j:
            ivi[r], ivj[r] = (lo_i, m), (m, hi_j)
        else:
            ivi[r], ivj[r] = (m, hi_i), (lo_j, m)
        cut = True
    if not cut:
        return [], "no shared road to meet on"
    new_i, problem = _safe_junction(model, roads, ni, ivi, flags)
    if new_i is None:
        return [], f"{ai.id} at the meeting seam: {problem}"
    new_j, problem = _safe_junction(model, roads, nj, ivj, flags)
    if new_j is None:
        return [], f"{aj.id} at the meeting seam: {problem}"
    if Polygon(new_i.outline, new_i.holes).intersection(Polygon(new_j.outline, new_j.holes)).area > 1e-6:
        return [], "they still overlap after meeting at one seam"
    group_of[new_i.id], group_of[new_j.id] = (ni, ivi), (nj, ivj)
    return [new_i, new_j], ""


def _split_overlaps(model, areas: list[JunctionArea], roads: dict[str, Road], group_of, flags: list[Flag]) -> list[JunctionArea]:
    """Areas whose merge cannot be built (twin carriageways at a median) split their overlap: midway,
    else wholly to whichever keeps every seam row whole (D-090); else, when they overlap along a road
    they both take, they meet at one seam on it (D-172). Pairs that cannot be split stay flagged."""
    out = list(areas)
    failed: set[frozenset[str]] = set()
    for _round in range(MAX_ROUNDS):
        polys = [Polygon(a.outline, a.holes) for a in out]
        pair = next(((i, j) for i in range(len(out)) for j in range(i + 1, len(out))
                     if frozenset((out[i].id, out[j].id)) not in failed and polys[i].intersection(polys[j]).area > 1e-6), None)
        if pair is None:
            return out
        i, j = pair
        ai, aj = out[i], out[j]
        fp_i = {r: _rfp(roads[r], *group_of[ai.id][1][r]) for r in ai.road_ids}
        fp_j = {r: _rfp(roads[r], *group_of[aj.id][1][r]) for r in aj.road_ids}
        pieces = [g for g in shapely.get_parts(polys[i].intersection(polys[j])) if g.geom_type == "Polygon" and g.area > 0.0]
        try:
            fixed, problem = _split_pair(ai, aj, polys[i], polys[j], pieces, fp_i, fp_j, roads)
        except Exception as exc:  # noqa: BLE001 - one split never aborts the unit (FR-EX-1, D-150)
            flags.extend(_failed([*ai.road_ids, *aj.road_ids], f"split of junction areas {ai.id} and {aj.id}", exc))
            fixed, problem = [], f"splitting raised {type(exc).__name__}"
        abutted = False
        if problem:
            try:
                fixed, again = _abut_pair(model, roads, ai, aj, group_of, flags)
            except Exception as exc:  # noqa: BLE001 - one split never aborts the unit (FR-EX-1, D-150)
                flags.extend(_failed([*ai.road_ids, *aj.road_ids], f"meeting of junction areas {ai.id} and {aj.id}", exc))
                fixed, again = [], f"meeting raised {type(exc).__name__}"
            abutted = not again
            if again:
                problem = f"{problem}; {again}"
        if problem and not abutted:
            failed.add(frozenset((ai.id, aj.id)))
            flags.append(Flag("FR-SG-3:overlap", aj.id, "FR-SG-3",
                              f"junction area {aj.id} overlaps {ai.id} and the overlap cannot be split ({problem})"))
            continue
        for k, a in zip((i, j), fixed, strict=True):
            if not abutted:
                group_of[a.id] = group_of[out[k].id]
            out[k] = a
        if abutted:
            flags.append(Flag("FR-SG-3:areas_meet", ai.id, "FR-SG-3", f"junction areas {ai.id} and {aj.id} meet at one seam on the road they share"))
            continue
        flags.append(Flag("FR-SG-3:shared_split", ai.id, "FR-SG-3", f"junction areas {ai.id} and {aj.id} split their overlap"))
    return out


# ---------------------------------------------------------------- structures and levels


def _support_outline(road: Road, st: Structure, sp: Support) -> Polygon:
    a, b = support_block(st, sp)
    t = math.tan(sp.skew_rad)
    xs = road.cross_section
    ur, ul = -xs.width_right(sp.station) - st.deck.overhang_at("right", sp.station), xs.width_left(sp.station) + st.deck.overhang_at("left", sp.station)
    corners = [(a + t * ur, ur), (b + t * ur, ur), (b + t * ul, ul), (a + t * ul, ul)]
    return Polygon([road.alignment.offset_point(min(max(s, 0.0), road.length), u) for s, u in corners])


def _overhangs(road: Road, st: Structure) -> list[Polygon]:
    """Plan strips of a deck beyond its road's pavement edges, with the skewed end rows (FR-ST-2)."""
    sups = sorted(st.supports, key=lambda sp: (sp.station, sp.id))
    if not sups:
        return []
    ta = math.tan(min(sups, key=lambda sp: abs(sp.station - st.s_start)).skew_rad)
    tb = math.tan(min(sups, key=lambda sp: abs(sp.station - st.s_end)).skew_rad)
    xs = road.cross_section
    out = []
    for side, sign, width in (("left", 1.0, xs.width_left), ("right", -1.0, xs.width_right)):
        if st.deck.overhang(side) <= 0.0:
            continue
        n = max(2, math.ceil((st.s_end - st.s_start) / OUTLINE_STEP_M) + 1)
        stations = [st.s_start + (st.s_end - st.s_start) * k / (n - 1) for k in range(n)]

        def at(s: float, extra: float, sign=sign, width=width) -> tuple[float, float]:
            # Same construction as the deck end rows (_seam_row_pts): station from the width at s.
            f = (s - st.s_start) / (st.s_end - st.s_start)
            t = ta * (1.0 - f) + tb * f
            sv = _skew_station(road, width, s, t, sign, extra)
            return road.alignment.offset_point(sv, sign * (width(sv) + extra))

        inner = [at(s, 0.0) for s in stations]
        outer = [at(s, max(st.deck.overhang_at(side, s), 0.0)) for s in reversed(stations)]
        poly = Polygon(inner + outer)
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        out.append(poly)
    return out


def _deck_outline(road: Road, st: Structure) -> Polygon:
    """Plan of a deck: its road's pavement between the skewed end rows plus the per-side overhangs (D-075)."""
    return shapely.union_all([_skewed_footprint(road, st.s_start, st.s_end), *_overhangs(road, st)])


def _structure_conflict(model: RoadModel, roads: dict[str, Road], intervals: dict[str, tuple[float, float]], area: JunctionArea) -> str:
    """Why an area cannot stand here: a participant's deck or skewed stations, a support, or another deck at its level."""
    poly = Polygon(area.outline, area.holes)
    for st in sorted(model.structures, key=lambda s: s.id):
        road = roads.get(st.carried_road)
        if road is None:
            continue
        if st.carried_road in intervals:
            lo, hi = intervals[st.carried_road]
            if lo < st.s_end - 1e-6 and hi > st.s_start + 1e-6:
                return f"interval on {st.carried_road} runs onto the deck of {st.id}"
        if st.carried_road in intervals or any(sh.road_id in intervals for sh in st.shared):
            continue  # the area meets this deck at its (skewed) end row
        for sp in st.supports:
            if _support_outline(road, st, sp).intersects(poly):
                return f"support {sp.id} stands in the area"
        deck = _deck_outline(road, st)
        if not deck.intersects(poly):
            continue
        for g in shapely.get_parts(deck.intersection(poly)):
            if g.is_empty or g.area <= 0.0:
                continue
            for x, y in [*g.exterior.coords[:-1][:: max(1, len(g.exterior.coords) // 20)], tuple(g.representative_point().coords[0])]:
                s, u = _project(road, x, y)
                if not st.s_start <= s <= st.s_end:
                    continue
                soffit = road.surface_z(s, u) - st.deck.depth_m
                if area.lifted_z(x, y) > soffit - LEVEL_DZ_M:
                    return f"deck of {st.id} is at the level of the area"
    return ""


def _level_problem(area: JunctionArea, roads: dict[str, Road], intervals: dict[str, tuple[float, float]]) -> str:
    """The lifted surface must stay at the level of every road it covers, never above or below it (FR-SG-3)."""
    for rid, (lo, hi) in sorted(intervals.items()):
        road = roads[rid]
        xs = road.cross_section
        n = max(1, math.ceil((hi - lo) / SECTION_SPACING_M))
        for j in range(n + 1):
            s = lo + (hi - lo) * j / n
            for u in (-0.9 * xs.width_right(s), 0.0, 0.9 * xs.width_left(s)):
                x, y = road.alignment.offset_point(s, u)
                if not area.contains(x, y):
                    continue
                dz = area.lifted_z(x, y) - road.surface_z(s, u)
                if abs(dz) > LEVEL_DZ_M:
                    return f"lifted surface is {dz:+.2f} m off {rid} at s={s:.1f}"
    return ""


# ---------------------------------------------------------------- one area


def _junction(model, roads, nodes, intervals) -> tuple[JunctionArea | None, str]:
    fps = [_rfp(roads[r], lo, hi) for r, (lo, hi) in sorted(intervals.items())]
    if any(fp.is_empty for fp in fps):
        return None, "a participant has no pavement sweep in its interval"
    union = shapely.union_all(fps)
    overhangs = [g for st in model.structures if st.carried_road in intervals for g in _overhangs(roads[st.carried_road], st)]
    if overhangs:
        union = union.difference(shapely.union_all(overhangs))  # a deck's overhang beside its end row stays the deck's
        parts = [g for g in shapely.get_parts(union) if g.area > 1e-6]
        union = parts[0] if len(parts) == 1 else union
    if union.geom_type != "Polygon":
        return None, "participant pavements do not form one polygon"
    union = orient(union, 1.0)

    seam_defs: list[tuple[str, float, int]] = []
    for rid, (lo, hi) in sorted(intervals.items()):
        if lo > 0.0 and not _carried_edge(rid, lo, -1.0):
            seam_defs.append((rid, float(lo), 1))
        if hi < roads[rid].length and not _carried_edge(rid, hi, 1.0):
            seam_defs.append((rid, float(hi), -1))

    ring = [tuple(map(float, p)) for p in union.exterior.coords[:-1]]
    marks: list[tuple[int, int, int]] = []  # (index of first end along the ring, index of second end, seam index)
    for k, (rid, s, _side) in enumerate(seam_defs):
        a, _c, b = _seam_row_pts(roads[rid], s)
        ia, ib = _nearest(ring, a, ROW_MATCH_M), _nearest(ring, b, ROW_MATCH_M)
        if ia is None or ib is None:
            return None, f"seam {rid}@{s:.2f} is not on the area boundary"
        n = len(ring)
        if (ib - ia) % n <= (ia - ib) % n:
            marks.append((ia, ib, k))
        else:
            marks.append((ib, ia, k))
    marks.sort()
    if not marks:
        return None, "no seams"
    n = len(ring)
    for a0, a1, k in marks:
        # Extra boundary vertices on a row (another pavement touching it) are fine if they lie on it.
        rid, s, _side = seam_defs[k]
        line = LineString(_seam_row_pts(roads[rid], s))
        if any(line.distance(Point(ring[(a0 + j) % n])) > ROW_MATCH_M for j in range(1, (a1 - a0) % n)):
            return None, "seam rows are not simple boundary edges"

    outline: list[tuple[float, float]] = []
    rows: set[tuple[float, float]] = set()
    for idx, (a0, a1, k) in enumerate(marks):
        rid, s, _side = seam_defs[k]
        row = _seam_row_pts(roads[rid], s)
        if _close(ring[a0], row[2]):
            row = row[::-1]
        outline.extend(row)
        rows.update(_round_xy(p) for p in row)
        b0 = marks[(idx + 1) % len(marks)][0]
        path = [ring[(a1 + j) % n] for j in range(1, (b0 - a1) % n)]
        start, end = row[-1], ring[b0]
        outline.extend(_gore_closed(path, start, end, union, overhangs))
    holes = [list(h.coords[:-1]) for h in union.interiors]
    outline, *holes = _snap_rings([outline, *holes], rows)
    # A gap between pavements thinner than MIN_EDGE_M snaps to a line: the area covers it (FR-EX-1).
    holes = [h for h in holes if len(h) >= 3]
    poly = Polygon(outline, holes)
    if not poly.is_valid or not poly.exterior.is_ccw or poly.area < union.area - max(1e-4, 1e-5 * union.area):
        return None, f"outline is not a valid polygon ({shapely.is_valid_reason(poly)}, area {poly.area:.1f} of {union.area:.1f})"

    seams = [dataclasses.replace(_patch(roads[rid], s, side), skew=_end_skew(rid, s)) for rid, s, side in seam_defs]
    sections = []
    rows = [(rid, LineString(_seam_row_pts(roads[rid], ss))) for rid, ss, _ in seam_defs]
    for rid, (lo, hi) in sorted(intervals.items()):
        road = roads[rid]
        # Sections only where the road has its own pavement (not riding a deck or its parent, D-095),
        # and none of another road close to a seam row, so the seam keeps that road's grade (AC-H4).
        for p0, p1 in _pieces(rid, lo, hi):
            n_sec = max(1, math.ceil((p1 - p0) / SECTION_SPACING_M))
            for j in range(n_sec + 1):
                s = p0 + (p1 - p0) * j / n_sec
                if any(r == rid and abs(s - ss) < SECTION_CLEAR_M for r, ss, _ in seam_defs):
                    continue
                x, y = road.alignment.offset_point(s, 0.0)
                if any(r != rid and line.distance(Point(x, y)) < SECTION_CLEAR_M + road_half(road, s) for r, line in rows):
                    continue
                sections.append(_patch(road, s, 0))

    for sm in seams:
        if sm.skew != 0.0:
            # Across a skewed row the surface is the road's own on both sides of the straight section (D-073).
            road = roads[sm.road_id]
            reach = abs(sm.skew) * max(-sm.u0, sm.u1)
            for k in range(1, math.ceil(reach / SKEW_SECTION_M) + 1):
                for st in (sm.s - k * SKEW_SECTION_M, sm.s + k * SKEW_SECTION_M):
                    if 0.0 <= st <= road.length:
                        sections.append(_patch(road, st, 0))

    srcs = [_source(roads[r]) for r in sorted(intervals)]
    worst = max(srcs, key=lambda item: _TRUST[item[0]])
    prov = Provenance(
        worst[0],
        min(c for _s, c, _r in srcs),
        rule_id=(worst[2] or LIFT_RULE_ID) if worst[0] == Source.RULE else None,
        flags=["FR-SG-3:lifted_from_roads"],
    )
    key = sorted((rid, round(lo, 1), round(hi, 1)) for rid, (lo, hi) in intervals.items())
    area = JunctionArea(
        id=stable_id("jn", key),
        road_ids=sorted(intervals),
        outline=[(float(x), float(y)) for x, y in outline],
        prov=prov,
        kind=_kind(roads, nodes),
        seams=seams,
        holes=[[(float(x), float(y)) for x, y in h] for h in holes],
        sections=sections,
    )
    problem = _structure_conflict(model, roads, intervals, area) or _level_problem(area, roads, intervals)
    if problem:
        return None, problem
    return area, ""


# ---------------------------------------------------------------- shared pavement (D-070)


@dataclass
class _Stretch:
    """Overlap pieces of two roads at the same level, with each road's interval covering them."""

    a: str
    b: str
    pieces: list[Polygon]
    iv: dict[str, tuple[float, float]]


def _stations_of(road: Road, geom: Polygon) -> tuple[float, float]:
    coords = list(geom.exterior.coords)
    step = max(1, len(coords) // 60)
    st = [_project(road, x, y)[0] for x, y in coords[::step]]
    return min(st), max(st)


def _shared(model: RoadModel, roads: dict[str, Road], full: dict[str, Polygon], areas: list[JunctionArea], zone_map):
    """Shared areas for same-level pavement overlaps outside every junction area (D-070).

    Returns the shared areas, flags and the junction areas, whose outlines take the
    vertices of shared regions that start at their seams (D-154).
    """
    by_id = {a.id: a for a in areas}
    flags: list[Flag] = []
    covered = shapely.union_all([Polygon(a.outline, a.holes) for a in areas]) if areas else Polygon()
    stretches: list[_Stretch] = []
    ids = sorted(roads)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if not full[a].intersects(full[b]):
                continue
            inter = full[a].intersection(full[b])
            if inter.area < SHARED_MIN_M2:
                continue
            if not covered.is_empty:
                inter = inter.difference(covered)
            parts = [g for g in shapely.get_parts(inter) if g.geom_type == "Polygon" and g.area >= SHARED_MIN_M2]
            for g in sorted(parts, key=lambda g: (round(g.centroid.x, 3), round(g.centroid.y, 3))):
                try:
                    st = _stretch(roads, full, a, b, g, flags)
                except Exception as exc:  # noqa: BLE001 - one overlap never aborts the unit (FR-EX-1, D-150)
                    flags.extend(_failed([a, b], f"shared pavement of {[a, b]}", exc))
                    st = None
                if st is not None:
                    stretches.append(st)
    out: list[JunctionArea] = []
    for group in _stretch_groups(stretches):
        names = sorted({r for st in group for r in (st.a, st.b)})
        try:
            islands: list[Flag] = []
            built, problem = _shared_group(model, roads, group, zone_map, covered, by_id, midway=True, islands=islands)
            if problem and "outline" in problem:
                # Near-touching split vertices: give each overlap wholly to the narrower road instead.
                islands = []
                built, fallback = _shared_group(model, roads, group, zone_map, covered, by_id, midway=False, islands=islands)
                if not fallback:
                    flags.append(Flag("FR-SG-3:shared_to_narrower", names[0], "FR-SG-3",
                                      f"shared pavement of {names} could not be split midway ({problem}); the narrower road keeps it"))
                problem = fallback
        except Exception as exc:  # noqa: BLE001 - one shared region never aborts the unit (FR-EX-1, D-150)
            flags.extend(_failed(names, f"shared pavement of {names}", exc))
            continue
        if problem:
            flags.append(Flag("FR-SG-3:shared_skipped", names[0], "FR-SG-3", f"shared pavement of {names} not split: {problem}"))
            continue
        flags.extend(islands)
        for a in built:
            if a.id in by_id:
                by_id[a.id] = a
            else:
                out.append(a)
        for st in group:
            area = sum(p.area for p in st.pieces)
            flags.append(Flag("FR-SG-3:shared_split", st.a, "FR-SG-3",
                              f"{st.a} and {st.b} share {area:.1f} m2 of pavement ({st.a} {st.iv[st.a][0]:.1f}-{st.iv[st.a][1]:.1f}, "
                              f"{st.b} {st.iv[st.b][0]:.1f}-{st.iv[st.b][1]:.1f}); split between them"))
            flags.extend(_shared_step(roads, st))
    return out, flags, [by_id[a.id] for a in areas]


def _stretch(roads, full, a: str, b: str, piece: Polygon, flags: list[Flag]) -> _Stretch | None:
    ra, rb = roads[a], roads[b]
    p = piece.representative_point()
    sa, ua = _project(ra, p.x, p.y)
    sb, ub = _project(rb, p.x, p.y)
    if abs(ra.surface_z(sa, ua) - rb.surface_z(sb, ub)) > LEVEL_DZ_M:
        return None  # one passes over the other
    if abs(math.sin(ra.alignment.evaluate(sa)[2] - rb.alignment.evaluate(sb)[2])) > math.sin(INTERSECTION_ANGLE):
        flags.append(Flag("FR-SG-3:crossing_overlap", a, "FR-SG-3",
                          f"{a} and {b} cross at the same level at ({p.x:.1f}, {p.y:.1f}) with no junction area"))
        return None
    span = {a: _stations_of(ra, piece), b: _stations_of(rb, piece)}
    iv = {}
    for r, o in ((a, b), (b, a)):
        lo_o, hi_o = span[o]
        other = full[o] if roads[o].length <= 2 * SHARED_REACH_M else _footprint(
            roads[o], max(0.0, lo_o - SHARED_REACH_M), min(roads[o].length, hi_o + SHARED_REACH_M))
        grown = _grow(roads[r], *span[r], [other], SHARED_GAP_M)
        if grown is None:
            flags.append(Flag("FR-SG-3:shared_skipped", r, "FR-SG-3",
                              f"{a} and {b} overlap at ({p.x:.1f}, {p.y:.1f}) and do not separate within {MAX_REACH_M:.0f} m"))
            return None
        iv[r] = grown
    return _Stretch(a, b, [piece], iv)


def _stretch_groups(stretches: list[_Stretch]) -> list[list[_Stretch]]:
    """Stretches that share a road with overlapping intervals are split together."""
    parent = list(range(len(stretches)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, si in enumerate(stretches):
        for j in range(i + 1, len(stretches)):
            sj = stretches[j]
            if any(r in sj.iv and si.iv[r][0] <= sj.iv[r][1] and sj.iv[r][0] <= si.iv[r][1] for r in si.iv):
                parent[find(j)] = find(i)
    groups: dict[int, list[_Stretch]] = {}
    for i, st in enumerate(stretches):
        groups.setdefault(find(i), []).append(st)
    return [groups[k] for k in sorted(groups)]


def _merged_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for lo, hi in sorted(ivs):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def _shared_group(model, roads, group: list[_Stretch], zone_map, covered, by_id, *, midway: bool,
                  islands: list[Flag] | None = None) -> tuple[list[JunctionArea], str]:
    """Regions of one group of shared stretches; intervals keep off decks and carried spans (D-073, D-095).

    A part of a road's region cut off from its largest part goes to the region it touches longest, flagged in ``islands`` (D-206).
    """
    names = sorted({r for st in group for r in (st.a, st.b)})
    per_road: dict[str, list[tuple[float, float]]] = {r: _merged_intervals([st.iv[r] for st in group if r in st.iv]) for r in names}
    keys_iv: list[tuple[str, tuple[float, float]]] = []
    touched: list[str] = []  # junction areas a stretch starts or ends at (D-154)
    for r, ivs in per_road.items():
        for lo, hi in ivs:
            for jid, (z0, z1) in sorted(zone_map.get(r, []), key=lambda item: (item[1][0], item[0])):
                if not (lo < z1 and z0 < hi):
                    continue
                # A junction area over one end of the stretch: the region starts at the area's seam row on r.
                if z0 <= lo < z1 < hi and z1 < roads[r].length:
                    lo = z1
                elif lo < z0 < hi <= z1 and z0 > 0.0:
                    hi = z0
                else:
                    return [], f"interval {lo:.1f}-{hi:.1f} on {r} meets a junction area"
                touched.append(jid)
            # A deck or a span the road rides on another road splits the interval; its ends there
            # are a skewed deck-end seam or no seam at all.
            for p0, p1 in _pieces(r, lo, hi):
                # A piece reaching the road's end has one seam at most, so a short one still gets its region (D-172).
                at_end = p0 <= 1e-6 or p1 >= roads[r].length - 1e-6
                if p1 - p0 > SEAM_MARGIN_M or (at_end and p1 - p0 > SHORT_PIECE_M):
                    keys_iv.append((r, (p0, p1)))
    # Pieces come from the very footprints the regions are cut from, so the split leaves no sliver.
    fps = {(r, iv): _skewed_footprint(roads[r], *iv) for r, iv in keys_iv}
    keys = sorted(fps)
    given: dict[tuple[str, tuple[float, float]], list[Polygon]] = {k: [] for k in keys}  # overlap given to others
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            if ka[0] == kb[0] or not fps[ka].intersects(fps[kb]):
                continue
            inter = fps[ka].intersection(fps[kb])
            if not covered.is_empty:
                inter = inter.difference(covered)
            ra, rb = roads[ka[0]], roads[kb[0]]
            for piece in shapely.get_parts(inter):
                if piece.geom_type != "Polygon" or piece.area <= 0.0:
                    continue
                q = piece.representative_point()
                if abs(ra.surface_z(*_project(ra, q.x, q.y)) - rb.surface_z(*_project(rb, q.x, q.y))) > LEVEL_DZ_M:
                    continue
                qa, qb = _split_piece(ra, rb, piece, midway)
                given[ka].append(qb)
                given[kb].append(qa)
    touched = sorted(set(touched))
    beside = shapely.union_all([Polygon(by_id[j].outline, by_id[j].holes) for j in touched]) if touched else Polygon()
    kept: dict[tuple[str, tuple[float, float]], Polygon] = {}
    rest: dict[tuple[str, tuple[float, float]], list[Polygon]] = {}
    for key in keys:
        r, (lo, hi) = key
        parts = [g for g in given[key] if not g.is_empty]
        if not beside.is_empty and fps[key].intersects(beside):
            parts.append(beside)  # a partner beside a stretch that starts at an area stops at its outline (D-154)
        region = fps[key].difference(shapely.union_all(parts)) if parts else fps[key]
        pieces = sorted((g for g in shapely.get_parts(region) if g.geom_type == "Polygon" and g.area > SHARED_MIN_M2),
                        key=lambda g: (-g.area, round(g.centroid.x, 3), round(g.centroid.y, 3)))
        if not pieces:
            return [], f"{r} {lo:.1f}-{hi:.1f} is cut into pieces"
        kept[key], rest[key] = pieces[0], pieces[1:]
    # D-206: a smaller part goes to the region it shares the longest boundary with.
    for key in keys:
        r, (lo, hi) = key
        for part in rest[key]:
            touch = sorted((-part.boundary.intersection(kept[k].buffer(CONFORM_SNAP_M)).length, k) for k in keys if k != key)
            if not touch or -touch[0][0] <= MIN_EDGE_M:
                return [], f"{r} {lo:.1f}-{hi:.1f} is cut into pieces"
            to = touch[0][1]
            merged = _largest(shapely.union_all([kept[to], part.buffer(CONFORM_TOL_M, join_style="mitre")]).difference(kept[key]))
            if merged is None or merged.geom_type != "Polygon":
                return [], f"{r} {lo:.1f}-{hi:.1f} is cut into pieces"
            kept[to] = merged
            if islands is not None:
                p = part.representative_point()
                islands.append(Flag("FR-SG-3:shared_island", r, "FR-SG-3",
                                    f"{part.area:.1f} m2 of {r}'s split at ({p.x:.1f}, {p.y:.1f}) lies past {to[0]}; given to its region (D-206)"))
    regions: list[tuple[str, float, float, Polygon]] = []
    for key in keys:
        r, (lo, hi) = key
        region = kept[key]
        if region.geom_type != "Polygon" or not region.is_valid:
            return [], f"{r} {lo:.1f}-{hi:.1f} gives no valid region"
        if not covered.is_empty and region.intersection(covered).area > 1e-4:
            return [], f"{r} {lo:.1f}-{hi:.1f} runs into a junction area"
        regions.append((r, lo, hi, orient(region, 1.0)))
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if regions[i][3].intersection(regions[j][3]).area > 1e-4:
                return [], f"split pieces of {regions[i][0]} and {regions[j][0]} overlap (three roads share pavement)"
    rows: set[tuple[float, float]] = set()
    for r, lo, hi, _poly in regions:
        for s in (lo, hi):
            if 0.0 < s < roads[r].length:
                rows.update(_round_xy(p) for p in _seam_row_pts(roads[r], s))

    for j in touched:
        for sm in by_id[j].seams:
            rows.update(_round_xy(p) for p in _seam_row_pts(roads[sm.road_id], sm.s))

    rings: list[list[tuple[float, float]]] = []
    index: list[tuple[int, int]] = []  # (region, hole index or -1) per ring
    polys = [poly for _r, _lo, _hi, poly in regions] + [orient(Polygon(by_id[j].outline, by_id[j].holes), 1.0) for j in touched]
    for k, poly in enumerate(polys):
        rings.append([tuple(map(float, p)) for p in poly.exterior.coords[:-1]])
        index.append((k, -1))
        for h, hole in enumerate(poly.interiors):
            rings.append([tuple(map(float, p)) for p in hole.coords[:-1]])
            index.append((k, h))
    rings = _unpoke(_conform(_snap_rings(rings, rows)), index, rows)
    out = []
    for k, j in enumerate(touched, start=len(regions)):
        # The area keeps its shape and seam rows; it only takes the regions' vertices on its outline (D-021).
        jn = by_id[j]
        outline = next(rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h == -1)
        holes = [rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h >= 0 and len(set(rg)) >= 3]
        poly = Polygon(outline, holes)
        if not poly.is_valid or abs(poly.area - Polygon(jn.outline, jn.holes).area) > 1e-3:
            return [], f"outline of {j} changes where a shared stretch starts at it"
        for sm in jn.seams:
            problem = _check_rows(roads[sm.road_id], [(sm.s, sm.side)], outline)
            if problem:
                return [], f"{problem} of {j}"
        out.append(dataclasses.replace(jn, outline=[(float(x), float(y)) for x, y in outline],
                                       holes=[[(float(x), float(y)) for x, y in h] for h in holes]))
    built: list[tuple[JunctionArea, Polygon]] = []
    for k, (r, lo, hi, _poly) in enumerate(regions):
        outline = next(rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h == -1)
        holes = [rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h >= 0 and len(set(rg)) >= 3]
        area, problem = _shared_area(roads[r], lo, hi, outline, holes, sorted(set(names) - {r}))
        if area is None:
            return [], problem
        if touched:
            # Beside a junction area the region obeys the area's rules: no support in it, no deck at its level (D-069, D-154).
            problem = _structure_conflict(model, roads, {r: (lo, hi)}, area)
            if problem:
                return [], f"region of {r} {lo:.1f}-{hi:.1f}: {problem}"
        built.append((area, fps[(r, (lo, hi))]))
    return out + _list_covered(built), ""


def _list_covered(regions: list[tuple[JunctionArea, Polygon]]) -> list[JunctionArea]:
    """Each shared region lists every road whose pavement it covers and carries their lifted sections (D-175).

    ``regions``: each region with the footprint of its own road's interval. A partner road is listed when
    the region covers more than SHARED_MIN_M2 of the footprint of exactly one of the partner's regions; the
    region takes that region's sections, so both take one blended surface, and the partner, having no seam
    here, is inside only over those sections' interval (``solids.junctions.zones``).
    """
    out = []
    for area, _fp in regions:
        poly = Polygon(area.outline, area.holes)
        ids, sections = list(area.road_ids), list(area.sections)
        for rid in sorted({a.road_ids[0] for a, _f in regions} - {area.road_ids[0]}):
            hits = [a for a, fp in regions if a.road_ids[0] == rid and poly.intersection(fp).area > SHARED_MIN_M2]
            theirs = [sm for sm in hits[0].sections if sm.road_id == rid] if len(hits) == 1 else []
            if len(theirs) < 2:
                continue
            ids.append(rid)
            sections += theirs
        out.append(dataclasses.replace(area, road_ids=ids, sections=sections) if len(ids) > 1 else area)
    return out


def _largest(geom) -> Polygon | None:
    parts = [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > SHARED_MIN_M2]
    if len(parts) != 1:
        return None
    return parts[0]


def _split_piece(ra: Road, rb: Road, piece: Polygon, midway: bool = True) -> tuple[Polygon, Polygon]:
    """(part kept by ra, part kept by rb) of their overlap: midway between their edges, or all to the narrower road if inside the other."""
    p = piece.representative_point()

    def width(road: Road) -> float:
        s = _project(road, p.x, p.y)[0]
        return road.cross_section.width_left(s) + road.cross_section.width_right(s)

    swap = (width(rb), rb.id) < (width(ra), ra.id)
    narrow, wide = (rb, ra) if swap else (ra, rb)
    keep_narrow, keep_wide = _split_by_chords(narrow, wide, piece) if midway else (piece, Polygon())
    return (keep_wide, keep_narrow) if swap else (keep_narrow, keep_wide)


def _split_by_chords(narrow: Road, wide: Road, piece: Polygon) -> tuple[Polygon, Polygon]:
    xs = narrow.cross_section
    lo, hi = _stations_of(narrow, piece)
    lo, hi = max(0.0, lo - SHARED_STEP_M), min(narrow.length, hi + SHARED_STEP_M)
    n = max(1, math.ceil((hi - lo) / SHARED_STEP_M))
    reach = 2.0 * (xs.width_left(lo) + xs.width_right(lo)) + 50.0
    mids: list[tuple[float, float, tuple[float, float]]] = []
    toward: list[float] = []  # +1 when the narrow road's side of the midline lies at larger offsets
    n_chords = n_inside = 0
    for j in range(n + 1):
        s = lo + (hi - lo) * j / n
        wr, wl = xs.width_right(s), xs.width_left(s)
        line = LineString([narrow.alignment.offset_point(s, -wr - reach), narrow.alignment.offset_point(s, wl + reach)])
        cut = line.intersection(piece)
        segs = [g for g in shapely.get_parts(cut) if g.geom_type == "LineString" and g.length >= MIN_CHORD_M]
        if not segs:
            continue
        seg = max(segs, key=lambda g: g.length)
        (x0, y0), (x1, y1) = seg.coords[0], seg.coords[-1]
        u0 = _project(narrow, x0, y0)[1]
        u1 = _project(narrow, x1, y1)[1]
        if u1 < u0:
            u0, u1 = u1, u0
            x0, y0, x1, y1 = x1, y1, x0, y0
        own0 = abs(u0 + wr) <= EDGE_TOL_M or abs(u0 - wl) <= EDGE_TOL_M
        own1 = abs(u1 + wr) <= EDGE_TOL_M or abs(u1 - wl) <= EDGE_TOL_M
        n_chords += 1
        n_inside += own0 and own1
        um = 0.5 * (u0 + u1)
        mids.append((s, um, (0.5 * (x0 + x1), 0.5 * (y0 + y1))))
        if own0 != own1:
            # The chord end on the wide road's edge lies deep inside the narrow road: that half is the narrow road's.
            toward.append(1.0 if own0 else -1.0)
    if n_chords == 0 or n_inside >= CONTAINED_FRACTION * n_chords or len(mids) < 2:
        return piece, Polygon()
    side = 1.0 if sum(toward) >= 0.0 else -1.0
    pts = [m[2] for m in mids]
    (ax, ay), (bx, by) = pts[0], pts[1]
    (cx, cy), (dx, dy) = pts[-2], pts[-1]
    la, lb = math.hypot(ax - bx, ay - by) or 1.0, math.hypot(dx - cx, dy - cy) or 1.0
    ext = SPLIT_EXTEND_M + 2.0 * SHARED_STEP_M
    head = (ax + (ax - bx) / la * ext, ay + (ay - by) / la * ext)
    tail = (dx + (dx - cx) / lb * ext, dy + (dy - cy) / lb * ext)
    blade = LineString([head, *pts, tail])
    if not blade.is_simple:
        return piece, Polygon()
    parts = [g for g in shapely.get_parts(split_polygon(piece, blade)) if g.area > 0.0]
    if len(parts) < 2:
        return piece, Polygon()
    ss = np.array([m[0] for m in mids])
    us = np.array([m[1] for m in mids])
    keep_n, keep_w = [], []
    for g in parts:
        q = g.representative_point()
        s, u = _project(narrow, q.x, q.y)
        um = float(np.interp(s, ss, us))
        (keep_n if (u - um) * side > 0.0 else keep_w).append(g)
    if not keep_n or not keep_w:
        return piece, Polygon()
    return shapely.union_all(keep_n), shapely.union_all(keep_w)


def _check_rows(road: Road, seam_defs, outline) -> str:
    for s, _side in seam_defs:
        row = [_round_xy(p) for p in _seam_row_pts(road, s)]
        idx = [outline.index(p) if p in outline else None for p in row]
        if None in idx:
            return f"seam {road.id}@{s:.2f} is not on the split outline"
        n = len(outline)
        a, b, c = idx  # type: ignore[misc]
        if not ((b - a) % n == 1 and (c - b) % n == 1) and not ((a - b) % n == 1 and (b - c) % n == 1):
            return f"seam row {road.id}@{s:.2f} is not a boundary edge of the split outline"
    return ""


def _region_seams(road: Road, lo: float, hi: float) -> list[tuple[float, int]]:
    return [(s, side) for s, side in ((lo, 1), (hi, -1)) if 0.0 < s < road.length and not _carried_edge(road.id, s, -float(side))]


def _shared_area(road: Road, lo: float, hi: float, outline, holes, partners: list[str]) -> tuple[JunctionArea | None, str]:
    seam_defs = _region_seams(road, lo, hi)
    problem = _check_rows(road, seam_defs, outline)
    if problem:
        return None, problem
    poly = Polygon(outline, holes)
    if not poly.is_valid or not poly.exterior.is_ccw:
        return None, f"split outline of {road.id} is not a valid polygon"
    seams = [dataclasses.replace(_patch(road, s, side), skew=_end_skew(road.id, s)) for s, side in seam_defs]
    n_sec = max(1, math.ceil((hi - lo) / SECTION_SPACING_M))
    sections = []
    for j in range(n_sec + 1):
        s = lo + (hi - lo) * j / n_sec
        if any(abs(s - ss) < SECTION_CLEAR_M for ss, _ in seam_defs):
            continue
        sections.append(_patch(road, s, 0))
    src, conf, rule = _source(road)
    prov = Provenance(src, conf, rule_id=(rule or SHARED_RULE_ID) if src == Source.RULE else None,
                      flags=["FR-SG-3:shared_split", "FR-SG-3:lifted_from_roads", *(f"FR-SG-3:shared_with:{p}" for p in partners)])
    area = JunctionArea(
        id=stable_id("jn", "shared", road.id, round(lo, 1), round(hi, 1)),
        road_ids=[road.id],
        outline=[(float(x), float(y)) for x, y in outline],
        prov=prov,
        kind="shared",
        seams=seams,
        holes=[[(float(x), float(y)) for x, y in h] for h in holes],
        sections=sections,
    )
    return area, ""


def _shared_step(roads: dict[str, Road], st: _Stretch) -> list[Flag]:
    """FR-AF-3: the two surfaces meet at the split; report where they disagree."""
    ra, rb = roads[st.a], roads[st.b]
    worst = 0.0
    for piece in st.pieces:
        for x, y in piece.exterior.coords[:: max(1, len(piece.exterior.coords) // 30)]:
            sa, ua = _project(ra, x, y)
            sb, ub = _project(rb, x, y)
            dz = ra.surface_z(sa, ua) - rb.surface_z(sb, ub)
            worst = dz if abs(dz) > abs(worst) else worst
    if abs(worst) <= STEP_FLAG_M:
        return []
    return [Flag("FR-AF-3:shared_step", st.a, "FR-AF-3", f"{st.a} is up to {worst:+.3f} m off {st.b} where their shared pavement is split")]


def _overlaps_left(model: RoadModel, roads: dict[str, Road], areas: list[JunctionArea]) -> list[Flag]:
    """FR-SV-7: same-level pavement overlaps that no area resolves (each road's swept part only)."""
    zones: dict[str, list[tuple[float, float]]] = {}
    for area in areas:
        for rid in area.road_ids:
            lo = [sm.s for sm in area.seams if sm.road_id == rid and sm.side > 0]
            hi = [sm.s for sm in area.seams if sm.road_id == rid and sm.side < 0]
            ends = [sm.s for sm in area.sections if sm.road_id == rid] if area.kind == "shared" else []
            zones.setdefault(rid, []).append((min(lo) if lo else min(ends, default=0.0), max(hi) if hi else max(ends, default=roads[rid].length)))
    swept: dict[str, list[Polygon]] = {}
    for rid, road in roads.items():
        pieces = [(0.0, road.length)]
        for za, zb in sorted(zones.get(rid, [])):
            nxt = []
            for a, b in pieces:
                if zb <= a or za >= b:
                    nxt.append((a, b))
                    continue
                if za > a:
                    nxt.append((a, za))
                if zb < b:
                    nxt.append((zb, b))
            pieces = nxt
        swept[rid] = [_footprint(road, pa, pb) for a, b in pieces for pa, pb in _pieces(rid, a, b) if pb - pa > 0.05]
    polys = [(f"road {rid}", rid, p) for rid in sorted(swept) for p in swept[rid]]
    polys += [(f"area {a.id}", a.id, Polygon(a.outline, a.holes)) for a in areas]
    out = []
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            (na, ida, pa), (nb, idb, pb) = polys[i], polys[j]
            if ida == idb or not pa.intersects(pb):
                continue
            inter = pa.intersection(pb)
            if inter.area < SHARED_MIN_M2:
                continue
            q = inter.representative_point()
            za = _top_at(roads, areas, ida, q.x, q.y)
            zb = _top_at(roads, areas, idb, q.x, q.y)
            if abs(za - zb) > LEVEL_DZ_M:
                continue
            out.append(Flag("FR-SV-7:pavement_overlap", min(ida, idb), "FR-SV-7",
                            f"{na} and {nb} overlap by {inter.area:.1f} m2 at ({q.x:.1f}, {q.y:.1f}) at the same level"))
    return out


def _top_at(roads: dict[str, Road], areas: list[JunctionArea], eid: str, x: float, y: float) -> float:
    if eid in roads:
        s, u = _project(roads[eid], x, y)
        return roads[eid].surface_z(s, u)
    return next(a for a in areas if a.id == eid).lifted_z(x, y)


# ---------------------------------------------------------------- outline hygiene


def _round_xy(p) -> tuple[float, float]:
    return (round(float(p[0]), FLOAT_DIGITS), round(float(p[1]), FLOAT_DIGITS))


def _snap_rings(rings: list[list[tuple[float, float]]], protected: set[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Round to the model's precision and merge vertices closer than MIN_EDGE_M (protected ones win); drop repeats and spikes."""
    rings = [[_round_xy(p) for p in r] for r in rings]
    cell = MIN_EDGE_M
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    rep: dict[tuple[float, float], tuple[float, float]] = {}
    for p in sorted({p for r in rings for p in r}, key=lambda q: (q not in protected, q)):
        kx, ky = math.floor(p[0] / cell), math.floor(p[1] / cell)
        hit = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in grid.get((kx + dx, ky + dy), []):
                    if math.hypot(p[0] - q[0], p[1] - q[1]) < MIN_EDGE_M:
                        hit = q
                        break
                if hit:
                    break
            if hit:
                break
        if hit is None:
            grid.setdefault((kx, ky), []).append(p)
            rep[p] = p
        else:
            rep[p] = hit
    out = []
    for r in rings:
        nr: list[tuple[float, float]] = []
        for p in r:
            q = rep[p]
            if not nr or nr[-1] != q:
                nr.append(q)
        while len(nr) > 1 and nr[0] == nr[-1]:
            nr.pop()
        changed = True
        while changed and len(nr) >= 3:
            changed = False
            m = len(nr)
            for i in range(m):
                if nr[i - 1] == nr[(i + 1) % m]:  # spike a-b-a
                    for k in sorted({i, (i + 1) % m}, reverse=True):
                        del nr[k]
                    changed = True
                    break
                if nr[i] not in protected and _needle(nr[i - 1], nr[i], nr[(i + 1) % m]):
                    del nr[i]
                    changed = True
                    break
        out.append(nr)
    return out


def _unpoke(rings, index, protected) -> list[list[tuple[float, float]]]:
    """Drop outline vertices that the snap left strictly inside another region's outline (split tips, FR-SV-7)."""
    for _ in range(10):
        polys = {}
        for k in {k for k, _h in index}:
            shell = [rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h == -1]
            holes = [rg for rg, (kk, h) in zip(rings, index, strict=True) if kk == k and h != -1 and len(rg) >= 3]
            if shell and len(shell[0]) >= 3:
                polys[k] = Polygon(shell[0], holes)
        changed = False
        for n, (rg, (k, _h)) in enumerate(zip(rings, index, strict=True)):
            keep = []
            for p in rg:
                pt = Point(p)
                inside = p not in protected and any(
                    kk != k and poly.contains(pt) and poly.boundary.distance(pt) > CONFORM_TOL_M for kk, poly in polys.items()
                )
                changed = changed or inside
                if not inside:
                    keep.append(p)
            rings[n] = keep
        if not changed:
            break
    return rings


def _needle(a, b, c) -> bool:
    """b is the tip of a zero-width spike: off the line ac by under MIN_EDGE_M and beyond its ends."""
    dx, dy = c[0] - a[0], c[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 < 1e-18:
        return True
    t = ((b[0] - a[0]) * dx + (b[1] - a[1]) * dy) / length2
    height = abs(dx * (b[1] - a[1]) - dy * (b[0] - a[0])) / math.sqrt(length2)
    return height < MIN_EDGE_M and not 0.0 <= t <= 1.0


def _conform(rings: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Put every vertex within CONFORM_SNAP_M of another ring's edge into that edge, so touching outlines share vertices (D-021).

    Two outlines tracing one edge with their own vertices lie chords apart, a few millimetres at most;
    each takes the other's vertices there, so both run through the same points (D-159).
    """
    pts = sorted({p for r in rings for p in r})
    if not pts:
        return rings
    arr = np.array(pts)
    tree = shapely.STRtree(shapely.points(arr))
    out = []
    for r in rings:
        own = set(r)
        nr: list[tuple[float, float]] = []
        for i, p in enumerate(r):
            q = r[(i + 1) % len(r)]
            nr.append(p)
            seg = LineString([p, q])
            near = tree.query(seg.buffer(CONFORM_SNAP_M))
            on = []
            for k in near:
                v = pts[int(k)]
                if v in own:
                    continue
                if seg.distance(Point(v)) <= CONFORM_SNAP_M and 0.0 < seg.project(Point(v)) < seg.length:
                    on.append((seg.project(Point(v)), v))
            nr.extend(v for _t, v in sorted(on))
        out.append(nr)
    return out


def _nearest(ring, p, tol: float = 1e-6) -> int | None:
    best, bi = math.inf, None
    for i, q in enumerate(ring):
        d = math.hypot(q[0] - p[0], q[1] - p[1])
        if d < best:
            best, bi = d, i
    return bi if best <= tol else None


def _close(a, b, tol: float = 1e-6) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol


def _gore_closed(path, start, end, union: Polygon, keep_out=()) -> list[tuple[float, float]]:
    """The boundary between two seams, or nothing (a straight closure) if it bounds a gore pocket outside the union."""
    if not path or math.hypot(end[0] - start[0], end[1] - start[1]) > GORE_CLOSURE_MAX_M:
        return list(path)
    pocket = Polygon([start, *path, end])
    if not pocket.is_valid:
        pocket = shapely.make_valid(pocket)
    if any(pocket.intersection(g).area > 1e-6 for g in keep_out):
        return list(path)  # never close a gore over a deck's overhang
    if pocket.area > 1e-6 and pocket.difference(union).area >= GORE_OUTSIDE_FRACTION * pocket.area:
        return []
    return list(path)


def _patch(road: Road, s: float, side: int) -> JunctionSeam:
    """Road surface at s lifted into a seam patch; derivatives taken at s on the junction side (D-046, D-130)."""
    xs = road.cross_section
    toward = 1.0 if side >= 0 else -1.0
    h = DERIV_STEP_M
    s2 = min(max(s + toward * h, 0.0), road.length)
    if abs(s2 - s) < 1e-6:
        s2 = s - toward * h
    ds = s2 - s
    x, y, heading, _k = road.alignment.evaluate(s)
    k = road.alignment.evaluate(min(max(s + toward * 1e-3, 0.0), road.length))[3]
    return JunctionSeam(
        road_id=road.id,
        s=s,
        u0=-xs.width_right(s),
        u1=xs.width_left(s),
        side=side,
        x=x,
        y=y,
        heading=heading,
        curvature=k,
        z=road.profile.z(s),
        grade=road.profile.grade(s),
        grade_rate=(road.profile.grade(s2) - road.profile.grade(s)) / ds,
        slope_left=xs.slope_left(s),
        slope_right=xs.slope_right(s),
        slope_left_rate=(xs.slope_left(s2) - xs.slope_left(s)) / ds,
        slope_right_rate=(xs.slope_right(s2) - xs.slope_right(s)) / ds,
        thickness=xs.pavement_thickness(s),
    )


def _kind(roads: dict[str, Road], nodes: list[_Node]) -> str:
    kinds = set()
    for node in nodes:
        headings = []
        n_in = n_out = 0
        for rid, s in node.anchors.items():
            road = roads[rid]
            headings.append(road.alignment.evaluate(s)[2])
            if s <= 0.0:
                n_out += 1
            elif s >= road.length:
                n_in += 1
            else:
                n_in += 1
                n_out += 1
        # Angle between the direction lines, ignoring which way each road is drawn.
        wide = any(abs(math.sin(a - b)) > math.sin(INTERSECTION_ANGLE) for i, a in enumerate(headings) for b in headings[i + 1 :])
        if wide:
            kinds.add("intersection")
        elif n_in == 1 and n_out >= 2:
            kinds.add("diverge")
        elif n_out == 1 and n_in >= 2:
            kinds.add("merge")
        else:
            kinds.add("gore")
    return kinds.pop() if len(kinds) == 1 else ("intersection" if "intersection" in kinds else "gore")


def _step_flags(area: JunctionArea, roads: dict[str, Road], nodes: list[_Node]) -> list[Flag]:
    """FR-AF-3: participants whose surfaces disagree at their meeting point; the area blends them."""
    out = []
    for node in nodes:
        zs = []
        for rid in sorted(node.anchors):
            road = roads[rid]
            s, u = _project(road, node.x, node.y)
            zs.append((road.surface_z(s, u), rid))
        lo, hi = min(zs), max(zs)
        if hi[0] - lo[0] > STEP_FLAG_M:
            out.append(Flag("FR-AF-3:junction_step", area.id, "FR-AF-3",
                            f"{hi[1]} is {hi[0] - lo[0]:.3f} m above {lo[1]} at ({node.x:.1f}, {node.y:.1f}); the junction surface blends them"))
    return out
