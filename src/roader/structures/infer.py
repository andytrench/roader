"""Structure inference (FR-ST-2 .. FR-ST-6, FR-XS-5).

No inventory matching yet (FR-ST-1 lands with the NBI reader), so every
structure proceeds on data plus rules:

- Ends: measured (``roader.conflate.structures``).
- Supports: abutments at the measured ends; piers where returns under the deck
  show them (FR-ST-3 first priority), then in the gaps between the crossed roads'
  pavements less the lateral clearance rule, never over a travel lane (layout rule).
- Supports align with the skew of what they cross (FR-ST-4).
- Family from the longest span (``structure.slab_max_span``), depth from the
  family's depth-to-span rule, slab thickness and columns by rule (FR-ST-2, FR-ST-5).
- Review queue above ``structure.review_span`` (FR-ST-6).
- Deck overhang per side, beyond the wider of the pavement edge and the outer face
  of the parapets on the deck, as the solids sweep it, so the swept edge is the
  outline of the deck-level returns (FR-XS-5, D-140, D-204).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely

from roader.conflate.structures import StructureExtent, continue_ends
from roader.evidence import Evidence
from roader.fit.road import RoadFit
from roader.model.provenance import Provenance, Source
from roader.model.schema import (
    Barrier,
    Crossing,
    DeckSpec,
    Flag,
    Link,
    Road,
    Structure,
    Support,
)
from roader.model.serialize import stable_id
from roader.rules import RuleBook, era_of
from roader.structures.held_skew import capped
from roader.validate.accuracy import _pw

OVERHANG_BAND_M = 3.0
DECK_LEVEL_BELOW_M = 0.3
DECK_LEVEL_ABOVE_M = 1.6
GROUND_INSIDE_M = 3.0
# FR-ST-5 / FR-RD-4: a deck face seen by the scanner beats the depth rule.
FASCIA_BAND_M = 0.4
FASCIA_TOP_M = 0.3
FASCIA_BOTTOM_M = 4.0
FASCIA_MIN_POINTS = 50
FASCIA_COVERAGE = 0.3
PIER_END_CLEAR_M = 5.0  # no pier closer than this to an abutment
OPEN_END_M = 1.0  # a deck end this close to an end of its road that no link continues is cut by the unit boundary
MIN_PIER_GAP_M = 8.0
# FR-ST-4: supports follow the crossing up to this skew; sharper crossings (stack ramps nearly
# parallel to the roads below) take longer spans in practice, and their skew ramps cannot meet.
MAX_SUPPORT_SKEW_RAD = math.radians(60.0)
METHOD_CONFIDENCE = {"class17": 0.9, "sheet_break": 0.7, "class17_only": 0.5}
# FR-ST-3 observed piers: returns under the deck, off every lower pavement, clear of the ground.
PIER_MIN_RETURNS = 3
PIER_MIN_HEIGHT_M = 1.0  # vertical spread of one pier's returns
PIER_MIN_REACH_M = 3.0  # a column reaches deeper below the deck surface than any girder
PIER_TOP_MIN_DROP_M = 1.0  # shallower returns are the deck itself
PIER_GROUND_CLEAR_M = 1.0
PIER_JOIN_M = 1.0  # returns this close along the support line belong to one pier
PIER_MAX_LENGTH_M = 3.0  # longer runs are a wall, a fascia or a hedge
PIER_EDGE_PAD_M = 0.5  # oblique returns just outside the deck edge
PIER_SNAP_M = 2.0  # an observed pier moves at most this far to clear the lower pavements
BESIDE_BELOW_M = 2.0  # a road this far below the deck passes under it; nearer, it rides beside it (D-194)
BESIDE_STEP_M = 1.0
ALONG_MAX_DEG = 35.0  # a road this close in direction to the deck over a span runs along beneath it (D-197)
LOWER_PAD_M = 0.5
# D-197 straddle bents: a road at least this far below the deck, within 35 degrees of it over a span, runs beneath it.
STRADDLE_BELOW_M = 2.0
STRADDLE_ALONG = math.cos(math.radians(35.0))
STRADDLE_STEP_M = 0.05
STRADDLE_EDGE_M = 0.05  # a column's corners stay this far inside the pavement edge under the deck
PIER_OBSERVED_END_CLEAR_M = 10.0  # nearer groups are the spill slope rising above the lower road
SKEW_REACH_M = 15.0  # skewed sweep stations sample a pavement edge up to |tan(skew)| * width beyond a span
PARAPET_EDGE_GAP_M = 0.02  # keeps the parapet face and the pavement edge distinct sweep lines
PARAPET_EDGE_M = 0.05  # an unmeasured deck edge stands this far past its parapet's outer face (D-204)


@dataclass
class ObservedPier:
    station: float  # on the carried road, where the support line crosses its reference line
    n_returns: int
    top_drop_m: float  # shallowest return below the deck surface
    height_m: float


def observed_piers(
    s: np.ndarray,
    u: np.ndarray,
    drop: np.ndarray,
    on_lower: np.ndarray,
    ground_drop: float | np.ndarray,
    extent: tuple[float, float],
    t: float,
) -> list[ObservedPier]:
    """FR-ST-3, first priority: piers seen directly in the returns under a deck.

    ``s``, ``u``: returns in the carried road's frame; ``drop``: deck surface minus
    return height; ``on_lower``: the return lies over a lower road's pavement (a
    vehicle or a sign, never a pier); ``ground_drop``: deck surface minus ground.
    Returns are moved along the support line (s - t u, D-025) and grouped; a group
    is a pier when it is short along the line, holds ``PIER_MIN_RETURNS``, spans
    ``PIER_MIN_HEIGHT_M`` vertically and reaches ``PIER_MIN_REACH_M`` below the deck.
    """
    ground = np.broadcast_to(np.asarray(ground_drop, dtype=float), np.shape(drop))
    keep = ~np.asarray(on_lower, dtype=bool) & (drop >= PIER_TOP_MIN_DROP_M) & (drop <= ground - PIER_GROUND_CLEAR_M)
    sc = s[keep] - t * u[keep]
    d = drop[keep]
    inside = (sc >= extent[0] + PIER_OBSERVED_END_CLEAR_M) & (sc <= extent[1] - PIER_OBSERVED_END_CLEAR_M)
    sc, d = sc[inside], d[inside]
    order = np.argsort(sc, kind="stable")
    sc, d = sc[order], d[order]
    found: list[ObservedPier] = []
    if sc.size == 0:
        return found
    breaks = np.flatnonzero(np.diff(sc) > PIER_JOIN_M) + 1
    for g_s, g_d in zip(np.split(sc, breaks), np.split(d, breaks), strict=True):
        if g_s.size < PIER_MIN_RETURNS or g_s[-1] - g_s[0] > PIER_MAX_LENGTH_M:
            continue
        height = float(g_d.max() - g_d.min())
        if height < PIER_MIN_HEIGHT_M or g_d.max() < PIER_MIN_REACH_M:
            continue
        found.append(ObservedPier(float(np.median(g_s)), int(g_s.size), float(g_d.min()), height))
    kept: list[ObservedPier] = []
    for p in found:
        if kept and p.station - kept[-1].station < MIN_PIER_GAP_M:
            if p.n_returns > kept[-1].n_returns:
                kept[-1] = p
            continue
        kept.append(p)
    return kept


def support_skew(crossing_skews: list[float]) -> tuple[float, list[str]]:
    """FR-ST-4: supports take the mean skew of the crossings under the deck, capped at MAX_SUPPORT_SKEW_RAD."""
    skew = float(np.mean(crossing_skews)) if crossing_skews else 0.0
    if abs(skew) <= MAX_SUPPORT_SKEW_RAD:
        return skew, []
    return math.copysign(MAX_SUPPORT_SKEW_RAD, skew), [f"FR-ST-4:skew_capped_from_{math.degrees(skew):.1f}deg"]


def clearance_limited_depth(depth: float, below: list[tuple[float, float]], floor: float) -> tuple[float, str | None]:
    """FR-ST-5: a rule depth never takes the soffit into the vertical clearance of a road the deck spans.

    ``below``: (deck height above the road, its minimum vertical clearance) per crossing;
    one with less than ``floor`` of room is not passed under (a merge, a misread level).
    """
    room = [(dz - need, dz) for dz, need in below if dz - need >= floor]
    if not room:
        return depth, None
    lim, dz = min(room)
    if depth <= lim:
        return depth, None
    return lim, f"FR-ST-5:depth_limited_by_clearance:{dz:.2f}m_below"


def _profile_z(profile, s: np.ndarray) -> np.ndarray:
    """``Profile.z`` for many stations, the end grades continued beyond either end."""
    s = np.asarray(s, dtype=np.float64)
    els = profile.elements
    ends = np.array([e.s0 + e.length for e in els])
    k = np.minimum(np.searchsorted(ends, s, side="left"), len(els) - 1)
    s0, length = np.array([e.s0 for e in els])[k], np.array([e.length for e in els])[k]
    z0, g0, g1 = (np.array([getattr(e, n) for e in els])[k] for n in ("z0", "g0", "g1"))
    t = s - s0
    inside = np.clip(t, 0.0, length)
    return z0 + g0 * inside + 0.5 * (g1 - g0) * inside * inside / length + (g0 + (g1 - g0) * inside / length) * (t - inside)


def _surface(road, s: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``Road.surface_z`` for many points."""
    xs = road.cross_section
    slope = np.where(u >= 0.0, _pw(xs.slope_left, s), _pw(xs.slope_right, s))
    return _profile_z(road.profile, s) + slope * u


def _near(upper: RoadFit, xy: np.ndarray, s0: float, s1: float, max_dist: float) -> np.ndarray:
    """Indices of points in the plan box of the carried line over [s0, s1] widened by ``max_dist``.

    Every point ``line.project`` would place on [s0, s1] within ``max_dist`` is in the
    box, so projecting only these gives the same result without touching the whole unit.
    """
    line = upper.line
    k = np.flatnonzero((line.s >= s0) & (line.s <= s1))
    if k.size == 0:
        k = np.array([int(np.searchsorted(line.s, s0))])
    k = np.arange(max(int(k[0]) - 1, 0), min(int(k[-1]) + 2, len(line.xy)))
    reach = max_dist + float(line.seg_len.max())
    lo, hi = line.xy[k].min(axis=0) - reach, line.xy[k].max(axis=0) + reach
    return np.flatnonzero((xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1]))


def _pier_returns(
    upper: RoadFit, ev: Evidence, extent: StructureExtent, overhang: float, lowers: list[tuple[RoadFit, float]], t: float
) -> list[ObservedPier]:
    """Returns under one deck in the shape ``observed_piers`` takes. ``lowers``: (fit, surface z) of crossed roads."""
    if not lowers:
        return []
    road = upper.road
    xs = road.cross_section
    pad = abs(t) * (max(k.value for k in xs.width_left.knots) + overhang) + 2.0
    near = _near(upper, ev.xyz[:, :2], extent.s_start - pad, extent.s_end + pad, 40.0)
    s, u, ok = upper.line.project(ev.xyz[near, :2], max_dist=40.0)
    keep = np.flatnonzero(ok & (s >= extent.s_start - pad) & (s <= extent.s_end + pad))
    s, u, idx = s[keep], u[keep], near[keep]
    if idx.size == 0:
        return []
    z = ev.xyz[idx, 2]
    wl = _pw(xs.width_left, s) + overhang + PIER_EDGE_PAD_M
    wr = _pw(xs.width_right, s) + overhang + PIER_EDGE_PAD_M
    sc = s - t * u
    under = (u <= wl) & (u >= -wr) & (sc >= extent.s_start) & (sc <= extent.s_end)
    s, u, z = s[under], u[under], z[under]
    if s.size == 0:
        return []
    top = _surface(road, s, u)
    on_lower = np.zeros(s.size, dtype=bool)
    xy = ev.xyz[idx[under], :2]
    for fit, _z in lowers:
        sl, ul, okl = fit.line.project(xy, max_dist=30.0)
        lxs = fit.road.cross_section
        lw = _pw(lxs.width_left, sl) + LOWER_PAD_M
        rw = _pw(lxs.width_right, sl) + LOWER_PAD_M
        on_lower |= okl & (ul <= lw) & (ul >= -rw)
    ground = top - min(zl for _f, zl in lowers)
    return observed_piers(s, u, top - z, on_lower, ground, (extent.s_start, extent.s_end), t)


@dataclass
class StructureResult:
    structure: Structure
    crossings: list[Crossing]
    flags: list[Flag]
    spans: list[float]


def abutment_thickness(rules: RuleBook, era: str) -> float:
    """Along-road thickness of an abutment block at a deck end (FR-ST-3): a column width plus a cap overhang each side."""
    return rules.fill("column.width", era=era)[0] + 2.0 * rules.fill("cap.overhang", era=era)[0]


def _footprint_on(
    upper: RoadFit, lower: RoadFit, c: Crossing, clearance: float, *, t: float = 0.0, across: tuple[float, float] = (0.0, 0.0)
) -> tuple[float, float]:
    """Stations on the carried road covered by the lower road's pavement plus lateral clearance.

    With ``across`` (offsets on the carried road), the stations are support-line
    stations ``s - t u`` (D-025) of every point where a lower pavement edge meets
    an offset line between them: a support at a station outside the interval stands
    off the pavement along its whole length, not only on the carried centerline.
    """
    road = lower.road
    xs = road.cross_section
    s_lo = np.arange(max(0.0, c.lower_s - 80.0), min(road.length, c.lower_s + 80.0), 1.0)
    stations = []
    lines = [shapely.LineString(upper.line.xy)]
    if across[1] > across[0]:
        s_up = np.arange(0.0, upper.road.length, 1.0)
        for v in np.linspace(across[0], across[1], max(3, math.ceil(across[1] - across[0]) + 1)):
            lines.append(shapely.LineString(upper.line.offset_point(s_up, np.full(s_up.size, v))))
    for sign, piece in ((1.0, xs.width_left), (-1.0, xs.width_right)):
        u = sign * (_pw(piece, s_lo) + clearance)
        edge = lower.line.offset_point(s_lo, u)
        if len(edge) < 2:
            continue
        hits = []
        for line in lines:
            inter = shapely.LineString(edge).intersection(line)
            hits.extend((g.x, g.y) for g in getattr(inter, "geoms", [inter]) if isinstance(g, shapely.Point))
        if hits:
            s, v, _ok = upper.line.project(np.array(hits))
            stations.extend((s - t * v).tolist())
    if len(stations) < 2:
        half = (xs.width_left(c.lower_s) + xs.width_right(c.lower_s) + 2 * clearance) / 2.0 / max(math.cos(c.skew_rad), 0.2)
        return c.upper_s - half, c.upper_s + half
    return min(stations), max(stations)


def straddle_columns(
    road: Road,
    lowers: list[tuple[Road, float]],
    s: float,
    t: float,
    col_w: float,
    per_col: float,
    span: float = 35.0,
    overhang: float = 0.0,
    samples: dict[str, tuple[np.ndarray, float]] | None = None,
    edges: tuple[float, float] | None = None,
) -> list[float] | None:
    """D-197: column offsets of a pier at ``s`` whose support line (``s + t u``, D-025) meets the pavement of
    a road running along beneath the deck (within 35 degrees of it at the pier and half a ``span`` either
    way, at least STRADDLE_BELOW_M below). ``lowers``: (road, least lateral support clearance) of the other roads.

    Columns stand only on stretches of the line under the pavement that clear every lower pavement by its
    clearance, spread evenly at most ``per_col`` apart. The line is read across the deck (pavement plus
    ``overhang``); columns stand under the pavement. ``samples``: plan points of each lower road with its
    half width and clearance as padding (``_lowers_near``), to skip roads far from the line.
    ``edges``: the deck's right and left edge offsets, when a twin joint has cut it inside the pavement.
    None: no road runs along beneath, an ordinary bent; []: no stretch takes a column, the pier is not placed.
    """
    xs = road.cross_section
    wr, wl = xs.width_right(s), xs.width_left(s)
    us = np.append(np.arange(-wr - overhang, wl + overhang, STRADDLE_STEP_M), wl + overhang)
    ss = np.clip(s + t * us, 0.0, road.length)
    xy = np.array([road.alignment.offset_point(float(a), float(b)) for a, b in zip(ss, us, strict=True)])
    deck_z = road.profile.z(s)
    heading = road.alignment.evaluate(s)[2]
    reach = max(wl, wr) + overhang
    blocked = np.zeros(us.size, dtype=bool)
    along = False
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    for other, clear in lowers:
        if samples is not None:
            pts, pad = samples[other.id]
            if not np.any(np.all((pts >= lo - pad) & (pts <= hi + pad), axis=1)):
                continue
        so, uo = other.alignment.project_many(xy)
        oxs = other.cross_section
        hit = (so > 0.0) & (so < other.length)
        hit[hit] &= np.array([-oxs.width_right(float(a)) - clear <= b <= oxs.width_left(float(a)) + clear for a, b in zip(so[hit], uo[hit], strict=True)], dtype=bool)
        hit[hit] &= np.array([other.profile.z(float(a)) <= deck_z - STRADDLE_BELOW_M for a in so[hit]], dtype=bool)
        if not hit.any():
            continue
        blocked |= hit
        if along:
            continue
        sm = float(np.median(so[hit]))
        half = max(oxs.width_left(sm), oxs.width_right(sm))
        ok = True
        for q in (sm - 0.5 * span, sm, sm + 0.5 * span):
            q = min(max(q, 0.0), other.length)
            x, y, h, _k = other.alignment.evaluate(q)
            sd, ud = road.alignment.project(x, y)
            if abs(math.cos(h - road.alignment.evaluate(min(max(sd, 0.0), road.length))[2])) < STRADDLE_ALONG or abs(ud) > reach + half:
                ok = False
                break
        along = ok and abs(math.cos(other.alignment.evaluate(sm)[2] - heading)) >= STRADDLE_ALONG
    if not along:
        return None
    radius = 0.5 * col_w / math.cos(math.pi / 8.0)
    out: list[float] = []
    under = (us >= -wr) & (us <= wl)
    if edges is not None:
        under &= (us >= edges[0]) & (us <= edges[1])
    free = np.flatnonzero(~blocked & under)
    if free.size == 0:
        return out
    for run in np.split(free, np.flatnonzero(np.diff(free) > 1) + 1):
        a, b = float(us[run[0]]), float(us[run[-1]])
        lo = a + radius + (STRADDLE_EDGE_M if run[0] == 0 or not under[run[0] - 1] else 0.0)
        hi = b - radius - (STRADDLE_EDGE_M if run[-1] == us.size - 1 or not under[run[-1] + 1] else 0.0)
        if hi < lo:
            continue
        n = math.ceil((hi - lo) / per_col) + 1 if hi - lo > 2.0 * radius + STRADDLE_EDGE_M else 1  # columns never touch
        out.extend([0.5 * (lo + hi)] if n == 1 else [lo + (hi - lo) * k / (n - 1) for k in range(n)])
    return sorted(out)


def _lowers_near(road: Road, fits: dict[str, RoadFit], extent, rules: RuleBook) -> tuple[list[tuple[Road, float]], dict[str, tuple[np.ndarray, float]]]:
    """Other roads whose plan box comes within reach of the deck, with their least lateral support clearance,
    and their line points padded by half width and clearance for ``straddle_columns`` (D-197)."""
    ss = np.append(np.arange(extent.s_start, extent.s_end, 10.0), extent.s_end)
    xy = np.array([road.alignment.offset_point(float(s), 0.0) for s in ss])
    reach = 40.0
    lo, hi = xy.min(axis=0) - reach, xy.max(axis=0) + reach
    out = []
    for rid, f in sorted(fits.items()):
        if rid == road.id:
            continue
        pts = f.line.xy
        if np.any(np.all((pts >= lo) & (pts <= hi), axis=1)):
            out.append((f.road, rules.fill("clearance.lateral.support", road_class=f.road.road_class)[0]))
    samples = {}
    for other, clear in out:
        xs = other.cross_section
        half = max(max(k.value for k in xs.width_left.knots), max(k.value for k in xs.width_right.knots))
        samples[other.id] = (fits[other.id].line.xy, half + clear + float(fits[other.id].line.seg_len.max()))
    return out, samples


def beside_footprints(
    upper: RoadFit, others: list[RoadFit], s0: float, s1: float, clearance: float, t: float, across: tuple[float, float], *, along_m: float
) -> list[tuple[float, float]]:
    """D-194: support-line stations (``s - t u``, D-025) of the deck over [s0, s1] that stand on another road's
    pavement plus ``clearance``, for each road crossing under the deck within ``across`` at least
    ``BESIDE_BELOW_M`` below it, whether or not a crossing names it.

    A road running along beneath the deck, within ``ALONG_MAX_DEG`` of it over ``along_m`` (a span),
    is left out: piers there are straddle bents (D-197)."""
    reach = max(-across[0], across[1])
    edge = np.vstack([upper.line.offset_point(np.linspace(s0, s1, max(2, math.ceil((s1 - s0) / BESIDE_STEP_M) + 1)), u) for u in across])
    lo, hi = edge.min(axis=0), edge.max(axis=0)
    out = []
    for f in others:
        road, line = f.road, f.line
        xs = road.cross_section
        widest = max(max(k.value for k in xs.width_left.knots), max(k.value for k in xs.width_right.knots)) + clearance
        s = np.arange(0.0, road.length + 1e-9, BESIDE_STEP_M)
        c = line.point(s)
        s = s[np.all((c >= lo - widest - BESIDE_STEP_M) & (c <= hi + widest + BESIDE_STEP_M), axis=1)]
        if s.size == 0:
            continue
        n = 2 * math.ceil(widest / BESIDE_STEP_M) + 1
        frac = np.linspace(-1.0, 1.0, n)
        wl, wr = _pw(xs.width_left, s) + clearance, _pw(xs.width_right, s) + clearance
        u = np.where(frac[None, :] < 0.0, frac[None, :] * wr[:, None], frac[None, :] * wl[:, None])
        S = np.repeat(s, n)
        ps, pv, ok = upper.line.project(line.offset_point(S, u.ravel()), max_dist=reach + BESIDE_STEP_M)
        sup = ps - t * pv
        under = ok & (pv >= across[0]) & (pv <= across[1]) & (sup >= s0) & (sup <= s1)
        under &= _profile_z(upper.road.profile, ps) - _profile_z(road.profile, S) >= BESIDE_BELOW_M
        if not under.any():
            continue
        rows = under.reshape(-1, n).any(axis=1)
        dh = np.abs(np.remainder(line.heading(s[rows]) - upper.line.heading(upper.line.project(line.point(s[rows]))[0]) + 0.5 * np.pi, np.pi) - 0.5 * np.pi)
        if np.count_nonzero(dh <= math.radians(ALONG_MAX_DEG)) * BESIDE_STEP_M >= along_m:
            continue
        out.append((float(sup[under].min()), float(sup[under].max())))
    return out


def _overhang(upper: RoadFit, ev: Evidence, s0: float, s1: float) -> dict[str, tuple[float, float]]:
    """Per side measured: (median outer extent of deck-level returns beyond the pavement edge, median pavement width)."""
    road = upper.road
    near = _near(upper, ev.xyz[:, :2], s0, s1, 30.0)
    s, u, ok = upper.line.project(ev.xyz[near, :2], max_dist=30.0)
    keep = np.flatnonzero(ok & (s >= s0) & (s <= s1))
    out: dict[str, tuple[float, float]] = {}
    if keep.size < 50:
        return out
    s, u, z = s[keep], u[keep], ev.xyz[near[keep], 2]
    pz = _profile_z(road.profile, s)
    level = (z >= pz - 1.0 - DECK_LEVEL_BELOW_M) & (z <= pz + 1.0 + DECK_LEVEL_ABOVE_M)
    surf = _surface(road, s, u)
    for side, sign, piece in (("left", 1.0, road.cross_section.width_left), ("right", -1.0, road.cross_section.width_right)):
        w = _pw(piece, s)
        d = sign * u - w
        m = level & (d > 0.0) & (d <= OVERHANG_BAND_M) & (z >= surf - DECK_LEVEL_BELOW_M) & (z <= surf + DECK_LEVEL_ABOVE_M)
        if m.sum() < 20:
            continue
        bins = np.floor(s[m] / 5.0).astype(np.int64)
        per = [float(np.percentile(d[m][bins == b], 98.0)) for b in np.unique(bins) if (bins == b).sum() >= 4]
        if per:
            out[side] = (float(np.median(per)), float(np.median(w[m])))
    return out


def _ground(drop: tuple[np.ndarray, np.ndarray, np.ndarray], road, s: float) -> float | None:
    st, dl, dr = drop
    m = np.abs(st - s) <= 3.0
    vals = np.concatenate([dl[m], dr[m]])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    return road.profile.z(s) + float(np.median(vals))


def measured_depth(
    upper: RoadFit, ev: Evidence, s0: float, s1: float, overhang: tuple[float, float], zone: tuple[float, float] = (0.0, 0.0)
) -> tuple[float | None, int, float]:
    """Deck depth from fascia returns: points in a thin band at the deck edge, below the deck surface.

    ``overhang`` and ``zone`` (right, left): the deck edge stands the overhang beyond the
    wider of the pavement edge and the parapets' outer face, as swept (D-140, D-204).
    Returns (depth or None, number of fascia returns, fraction of the span they cover).
    Depth is the 95th percentile drop below the surface; None unless the returns cover
    at least FASCIA_COVERAGE of the span in 2 m bins with FASCIA_MIN_POINTS in all.
    """
    road = upper.road
    near = _near(upper, ev.xyz[:, :2], s0 + 2.0, s1 - 2.0, 30.0)
    s, u, ok = upper.line.project(ev.xyz[near, :2], max_dist=30.0)
    keep = np.flatnonzero(ok & (s >= s0 + 2.0) & (s <= s1 - 2.0))
    if keep.size == 0:
        return None, 0, 0.0
    s, u, z = s[keep], u[keep], ev.xyz[near[keep], 2]
    drops, stations = [], []
    for sign, piece, ov, face in ((1.0, road.cross_section.width_left, overhang[1], zone[1]), (-1.0, road.cross_section.width_right, overhang[0], zone[0])):
        edge = np.maximum(_pw(piece, s), face) + ov
        band = np.abs(sign * u - edge) <= FASCIA_BAND_M
        dz = _profile_z(road.profile, s[band]) - z[band]
        keep = (dz >= FASCIA_TOP_M) & (dz <= FASCIA_BOTTOM_M)
        drops.append(dz[keep])
        stations.append(s[band][keep])
    d = np.concatenate(drops)
    st = np.concatenate(stations)
    if d.size == 0:
        return None, 0, 0.0
    bins = np.unique(np.floor(st / 2.0))
    coverage = float(len(bins) * 2.0 / max(s1 - s0 - 4.0, 1.0))
    if d.size < FASCIA_MIN_POINTS or coverage < FASCIA_COVERAGE:
        return None, int(d.size), coverage
    return float(np.percentile(d, 95.0)), int(d.size), coverage


def clear_of_lanes(station: float, pavements: list[tuple[float, float]], need: float, snap: float = PIER_SNAP_M) -> float | None:
    """Nearest station within ``snap`` of an observed pier where a support ``need`` long stands off every lower pavement.

    Observed returns locate a pier to a metre or so; its rule-sized columns must
    still stand in the median or beyond the shoulder, never on a lower travel lane
    (FR-ST-3). None when no such place is near: the returns are not trusted as a pier.
    """
    half = 0.5 * need

    def free(s: float) -> bool:
        return all(not (a - half < s < b + half) for a, b in pavements)

    if free(station):
        return station
    # A median takes the pier at its middle; beyond the outer shoulders, just off the edge.
    for options in (
        [0.5 * (b0 + a1) for (_a0, b0), (a1, _b1) in itertools.pairwise(sorted(pavements))],
        [a - half for a, _b in pavements] + [b + half for _a, b in pavements],
    ):
        near = [s for s in options if abs(s - station) <= snap and free(s)]
        if near:
            return min(near, key=lambda s: (abs(s - station), s))
    return None


def _merged(zones: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of station intervals: crossed roads whose clear zones overlap (a ramp merging beside a mainline) leave no gap."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(zones):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _even_piers(
    extent: StructureExtent,
    piers: list[float],
    zones: list[tuple[float, float]],
    need: float,
    rules: RuleBook,
    era: str,
    pavements: list[tuple[float, float]] = (),
) -> tuple[list[float], set[float], set[float]]:
    """FR-ST-3, last priority: split spans longer than ``structure.even_span`` high into equal spans.

    A pier that would land in a crossed road's clear zone moves to the nearer
    zone edge (never into a travel lane); one that then crowds a neighbour is
    dropped. Where the zones of a stack's roads merge and a span is still too
    long, its piers stand inside the zone in a gore, median or shoulder off every
    lower pavement. Returns all piers, sorted, the set added here, and those in a zone.
    """
    rule = rules.get("structure.even_span")
    typical, _ = rules.fill("structure.even_span", era=era)
    stations = [extent.s_start, *sorted(piers), extent.s_end]
    added: list[float] = []
    for a, b in itertools.pairwise(stations):
        if b - a <= rule.high:
            continue
        n = math.ceil((b - a) / typical)
        for k in range(1, n):
            s = a + k * (b - a) / n
            for z0, z1 in zones:
                if z0 - 0.5 * need < s < z1 + 0.5 * need:
                    s = z0 - 0.5 * need if s - z0 < z1 - s else z1 + 0.5 * need
            if not a + PIER_END_CLEAR_M <= s <= b - PIER_END_CLEAR_M:
                continue
            if any(z0 - 0.5 * need < s < z1 + 0.5 * need for z0, z1 in zones):
                continue
            if added and s - added[-1] < MIN_PIER_GAP_M:
                continue
            added.append(s)
    stations = sorted([extent.s_start, *piers, *added, extent.s_end])
    in_zone: list[float] = []
    for a, b in itertools.pairwise(stations):
        if b - a <= rule.high:
            continue
        n = math.ceil((b - a) / typical)
        for k in range(1, n):
            s = clear_of_lanes(a + k * (b - a) / n, pavements, need, snap=0.5 * typical)
            if s is None or not a + PIER_END_CLEAR_M <= s <= b - PIER_END_CLEAR_M:
                continue
            if any(abs(s - q) < MIN_PIER_GAP_M for q in [*stations, *in_zone]):
                continue
            in_zone.append(s)
    added += in_zone
    return sorted([*piers, *added]), set(added), set(in_zone)


def parapet_fill(road, structure: Structure, existing: list[Barrier], rules: RuleBook) -> list[Barrier]:
    """Rule parapets on deck sides where none was observed (FR-ST-5, FR-RD-4: observed parts win).

    A side whose observed parapets cover less than half the deck gets one parapet
    over the whole deck; observed pieces there are taken out of ``existing`` and
    their offset, height and widths carried along the deck, so two parapets never
    stand in one place.
    """
    return _planned_parapets(road, structure.s_start, structure.s_end, structure.year_built, existing, rules)


def _planned_parapets(road, s_start: float, s_end: float, year: int | None, existing: list[Barrier], rules: RuleBook) -> list[Barrier]:
    era = era_of(year)
    out = []
    for side in ("left", "right"):
        seen = [b for b in existing if b.side == side and b.kind == "parapet" and b.s1 > s_start and b.s0 < s_end]
        covered = sum(max(0.0, min(b.s1, s_end) - max(b.s0, s_start)) for b in seen)
        if covered >= 0.5 * (s_end - s_start):
            continue
        height, prov = rules.fill("parapet.height", era=era)
        base, _ = rules.fill("parapet.base_width", era=era)
        top, _ = rules.fill("parapet.top_width", era=era)
        piece = road.cross_section.width_left if side == "left" else road.cross_section.width_right
        offset = float(piece(0.5 * (s_start + s_end)))
        # Outside any curb or walkway measured on this side of the deck.
        for b in existing:
            if b.side == side and b.kind == "curb" and b.s1 >= s_start and b.s0 <= s_end:
                offset = max(offset, b.offset_m + b.base_width_m)
        if seen:
            longest = max(seen, key=lambda b: (b.s1 - b.s0, b.id))
            offset, height, base, top = max(offset, longest.offset_m), longest.height_m, longest.base_width_m, longest.top_width_m
            prov = dataclasses.replace(prov, flags=[*prov.flags, f"FR-ST-5:parapet_extended_from:{longest.id}"])
            for b in seen:
                existing.remove(b)
                for a, c in ((b.s0, s_start), (s_end, b.s1)):
                    if c - a > 1.0:  # the observed parapet runs on past the deck
                        existing.append(dataclasses.replace(b, id=stable_id("br", b.id, round(a, 1)), s0=a, s1=c))
        out.append(
            Barrier(
                stable_id("br", road.id, side, round(s_start, 0), "rule"),
                side,
                s_start,
                s_end,
                offset,
                height,
                base,
                top,
                "parapet",
                prov,
            )
        )
    return out


def parapet_floor(road, side: str, s0: float, s1: float) -> float:
    """Least offset of a parapet over [s0, s1]: its inner face never cuts into the pavement it bounds."""
    piece = road.cross_section.width_left if side == "left" else road.cross_section.width_right
    a, c = s0 - SKEW_REACH_M, s1 + SKEW_REACH_M
    stations = [a, c] + [k.s for k in piece.knots if a < k.s < c]
    return max(piece(s) for s in stations) + PARAPET_EDGE_GAP_M


def _max_width(piece, extent: StructureExtent) -> float:
    return max(piece(s) for s in [extent.s_start, extent.s_end, *(k.s for k in piece.knots if extent.s_start < k.s < extent.s_end)])


def _parapet_zone(road, extent: StructureExtent, deck_barriers: list[Barrier], barriers: list[Barrier], rules: RuleBook, year: int | None) -> tuple[float, float]:
    """Outer face (right, left) of the barriers the deck will carry, those ``parapet_fill`` adds included, 0 where none (D-140)."""
    faces = {"right": 0.0, "left": 0.0}
    for b in [*deck_barriers, *_planned_parapets(road, extent.s_start, extent.s_end, year, list(barriers), rules)]:
        offset = max(b.offset_m, parapet_floor(road, b.side, extent.s_start, extent.s_end)) if b.kind == "parapet" else b.offset_m
        faces[b.side] = max(faces[b.side], offset + b.base_width_m)
    return faces["right"], faces["left"]


def rule_deck_sides(road, extent: StructureExtent, barriers: list[Barrier], rules: RuleBook) -> tuple[tuple[float, float], tuple[float, float]]:
    """(parapet outer face, overhang) right and left of the deck the rules would build over ``extent``, no
    returns measured: its edge stands the overhang past the wider of the pavement and the parapet face, and
    its pier caps span between its edges (D-140, D-204, D-214)."""
    deck_barriers = [b for b in barriers if b.s1 >= extent.s_start and b.s0 <= extent.s_end]
    zone = _parapet_zone(road, extent, deck_barriers, barriers, rules, None)
    (ov_r, ov_l), _flags = _side_overhangs({}, zone, rules, era_of(None))
    return (zone[0], ov_r), (zone[1], ov_l)


def _side_overhangs(
    measured: dict[str, tuple[float, float]], zone: tuple[float, float], rules: RuleBook, era: str
) -> tuple[tuple[float, float], list[str]]:
    """Overhang (right, left) beyond the wider of the pavement edge and the parapets' outer face (FR-XS-5, D-204).

    A measured side keeps the outline of its deck-level returns, never inside PARAPET_EDGE_M
    past a parapet's face; an unmeasured side with a parapet ends there, one without takes
    the rule overhang.
    """
    out, flags = [], []
    for side, face in (("right", zone[0]), ("left", zone[1])):
        if side in measured:
            extent, width = measured[side]
            out.append(max(width + extent - max(width, face), PARAPET_EDGE_M if face > 0.0 else 0.0))
            flags.append(f"FR-XS-5:overhang_measured:{side}")
            ok, _rule = rules.evaluate("deck.overhang", extent, era=era)
            if not ok:
                flags.append(f"FR-RL-3:deck.overhang_out_of_range:{side}")
        elif face > 0.0:
            out.append(PARAPET_EDGE_M)
            flags.append(f"FR-XS-5:overhang_from_parapet_base:{side}")
        else:
            out.append(rules.fill("deck.overhang", era=era)[0])
            flags.append(f"FR-XS-5:overhang_by_rule:{side}")
    return (out[0], out[1]), flags


def infer_structure(
    extent: StructureExtent,
    upper: RoadFit,
    crossings: list[Crossing],
    fits: dict[str, RoadFit],
    ev: Evidence,
    rules: RuleBook,
    drop: tuple[np.ndarray, np.ndarray, np.ndarray],
    barriers: list[Barrier],
    hold: Callable[[float], float] | None = None,
) -> StructureResult:
    """``hold``: |tan skew| the sweep holds at a station (D-171); supports, piers and clear zones are laid out at it."""
    flags: list[Flag] = []
    road = upper.road
    year = None
    era = era_of(year)
    sid = stable_id("st", road.id, round(extent.s_start, 0))
    on = sorted([c for c in crossings if c.upper_road == road.id and extent.s_start - 1.0 <= c.upper_s <= extent.s_end + 1.0], key=lambda c: c.upper_s)
    skew, skew_flags_all = support_skew([c.skew_rad for c in on])  # one support line for the deck (D-171)
    lateral, _lp = rules.fill("clearance.lateral.support", road_class=fits[on[0].lower_road].road.road_class if on else "*")
    col_w, col_prov = rules.fill("column.width", era=era)

    # FR-XS-5, D-204: overhang per side from deck-level returns, beyond the parapets the deck carries.
    deck_barriers = [b for b in barriers if b.s1 >= extent.s_start and b.s0 <= extent.s_end]
    zone = _parapet_zone(road, extent, deck_barriers, barriers, rules, year)
    (ov_r, ov_l), overhang_flags = _side_overhangs(_overhang(upper, ev, extent.s_start, extent.s_end), zone, rules, era)
    overhang = max(ov_r, ov_l)

    # FR-ST-3: observed piers first; then the layout rule, only between the crossed
    # roads' clear zones and only in gaps no observed pier stands in; then even spacing.
    t = math.tan(skew)
    mid = 0.5 * (extent.s_start + extent.s_end)
    xs = road.cross_section
    # Laid out across the deck the solids sweep (D-140).
    edge_r = max(_max_width(xs.width_right, extent), zone[0]) + ov_r
    edge_l = max(_max_width(xs.width_left, extent), zone[1]) + ov_l
    reach = max(edge_l - _max_width(xs.width_left, extent), edge_r - _max_width(xs.width_right, extent))
    seen = _pier_returns(upper, ev, extent, reach, [(fits[c.lower_road], fits[c.lower_road].road.profile.z(c.lower_s)) for c in on], capped(t, hold, mid))
    need = col_w / max(math.cos(skew), 0.2) + 0.5
    across = (-edge_r, edge_l)
    # D-194: every other road under or beside the deck keeps its piers off its pavement and clear zone too.
    crossed = {c.lower_road for c in on}
    others = [f for rid, f in sorted(fits.items()) if rid != road.id and rid not in crossed]
    span, _ = rules.fill("structure.even_span", era=era)
    beside = beside_footprints(upper, others, extent.s_start, extent.s_end, 0.0, capped(t, hold, mid), across, along_m=span)
    pavements = _merged([*(_footprint_on(upper, fits[c.lower_road], c, 0.0, t=capped(t, hold, c.upper_s), across=across) for c in on), *beside])
    observed: dict[float, tuple[ObservedPier, float]] = {}
    for p in seen:
        at = clear_of_lanes(p.station, pavements, need)
        if at is None:
            flags.append(Flag("FR-ST-3:observed_over_lane", sid, "FR-ST-3", f"{p.n_returns} pier-like returns at s={p.station:.1f} stand on a lower pavement with no clear place within {PIER_SNAP_M} m; not used"))
            continue
        observed[at] = (p, at - p.station)
    beside_zones = beside_footprints(upper, others, extent.s_start, extent.s_end, lateral, capped(t, hold, mid), across, along_m=span)
    if beside_zones:
        flags.append(Flag("FR-ST-3:clear_of_roads_beside", sid, "FR-ST-3", f"piers kept off {len(beside_zones)} road(s) crossing under the deck with no crossing named"))
    zones = _merged([*(_footprint_on(upper, fits[c.lower_road], c, lateral, t=capped(t, hold, c.upper_s), across=across) for c in on), *beside_zones])
    piers = sorted(observed)
    inner = (extent.s_start + PIER_END_CLEAR_M, extent.s_end - PIER_END_CLEAR_M)
    for (a0, a1), (b0, b1) in itertools.pairwise(zones):
        gap0, gap1 = a1, b0
        mid = 0.5 * (gap0 + gap1)
        if gap1 - gap0 >= need and inner[0] <= mid <= inner[1] and not any(gap0 - need <= p <= gap1 + need for p in observed):
            piers.append(mid)
    piers, even, in_zone = _even_piers(extent, sorted(piers), zones, need, rules, era, pavements)
    # D-197: over a road running along beneath the deck a pier is a straddle bent, its columns beside that road.
    per_col, _ = rules.fill("bent.width_per_column", era=era)
    span, _ = rules.fill("structure.even_span", era=era)
    lowers, samples = _lowers_near(road, fits, extent, rules)
    straddle: dict[float, list[float]] = {}
    unplaced = []
    for p in list(piers):
        offs = straddle_columns(road, lowers, p, capped(t, hold, p), col_w, per_col, span, overhang, samples)
        if offs is None:
            continue
        if offs:
            straddle[p] = offs
        else:
            piers.remove(p)
            unplaced.append(p)
    if straddle or unplaced:
        msg = f"{len(straddle)} piers stand as straddle bents over a road running beneath the deck"
        if unplaced:
            msg += f"; {len(unplaced)} with no clear stretch not placed (s={', '.join(f'{p:.1f}' for p in unplaced)})"
        flags.append(Flag("FR-ST-3:straddle_bent", sid, "FR-ST-3", msg))
    stations = [extent.s_start, *piers, extent.s_end]
    spans = list(np.diff(stations))
    max_span = float(max(spans)) if spans else extent.length

    slab_max, slab_prov = rules.fill("structure.slab_max_span", era=era)
    family = "slab" if max_span < slab_max else "multi_girder"
    ratio, ratio_prov = rules.fill(f"superstructure.depth_ratio.{family}", era=era)
    depth = ratio * max_span
    slab_t, _ = rules.fill("deck.slab_thickness", era=era)
    review_span, _ = rules.fill("structure.review_span", era=era)
    review = max_span >= review_span
    deck_flags = [f"FR-ST-5:depth_ratio:{ratio_prov.rule_id}", f"FR-ST-2:family_by_span:{slab_prov.rule_id}", *overhang_flags]
    m_depth, n_fascia, coverage = measured_depth(upper, ev, extent.s_start, extent.s_end, (ov_r, ov_l), zone)
    if m_depth is not None:
        depth = m_depth
        deck_prov = Provenance(Source.MEASURED, 0.6, n_points=n_fascia, observed_fraction=min(coverage, 1.0), flags=[*deck_flags, "FR-ST-5:depth_measured_from_fascia"])
        ok, rule = rules.evaluate(f"superstructure.depth_ratio.{family}", depth / max_span, era=era)
        if not ok:
            deck_prov.flags.append(f"FR-RL-3:out_of_range:{rule.id}")
    else:
        deck_flags.append(f"FR-ST-5:fascia_returns:{n_fascia}:coverage:{coverage:.2f}")
        below = [(c.dz_m, rules.fill("clearance.vertical.rural", road_class=fits[c.lower_road].road.road_class)[0]) for c in on]
        depth, limited = clearance_limited_depth(depth, below, slab_t)
        if limited:
            deck_flags.append(limited)
        deck_prov = Provenance(Source.RULE, ratio_prov.confidence, rule_id=ratio_prov.rule_id, flags=deck_flags + ratio_prov.flags)
    deck = DeckSpec(depth, slab_t, overhang, deck_prov, overhang_left_m=ov_l if ov_l != overhang else None, overhang_right_m=ov_r if ov_r != overhang else None)

    cap_d, cap_prov = rules.fill("cap.depth", era=era)
    cap_over, _ = rules.fill("cap.overhang", era=era)
    foot, foot_prov = rules.fill("footing.depth", era=era)
    deck_width = float(
        road.cross_section.width_left((extent.s_start + extent.s_end) / 2) + road.cross_section.width_right((extent.s_start + extent.s_end) / 2) + ov_l + ov_r
    )
    supports = []
    for n, s in enumerate(stations):
        kind = "abutment" if n in (0, len(stations) - 1) else "pier"
        probe = s + (GROUND_INSIDE_M if n == 0 else -GROUND_INSIDE_M if kind == "abutment" else 0.0)
        ground = _ground(drop, road, probe)
        if ground is None:
            lows = [fits[c.lower_road].road.profile.z(c.lower_s) for c in on]
            ground = float(min(lows)) if lows else road.profile.z(s) - depth - 5.0
            flags.append(Flag("FR-OC-3:ground_by_neighbour", sid, "FR-OC-3", f"no ground returns beside the deck at s={s:.1f}; footing from the lower road"))
        label = f"a{1 if n == 0 else 2}" if kind == "abutment" else f"p{n}"
        layout = "FR-ST-3:in_clear_zone" if s in in_zone else "FR-ST-3:even_spacing" if s in even else "FR-ST-3:layout_rule"
        prov = Provenance(Source.RULE, cap_prov.confidence, rule_id=foot_prov.rule_id if kind == "abutment" else col_prov.rule_id, flags=[layout if kind == "pier" else "FR-ST-3:measured_end", *skew_flags_all])
        if kind == "pier" and s in observed:
            # Located from returns; columns, cap and footing are still sized by rule (FR-ST-5).
            p, moved = observed[s]
            prov = Provenance(
                Source.MEASURED, 0.4, rule_id=col_prov.rule_id, n_points=p.n_returns,
                flags=[f"FR-ST-3:observed:{p.n_returns}_returns:top_{p.top_drop_m:.2f}m_below_deck:height_{p.height_m:.2f}m"],
            )
            if moved:
                prov.flags.append(f"FR-ST-3:observed_moved_{moved:+.2f}m_off_lower_pavement")
        if kind == "pier" and s in straddle:
            prov.flags.append("FR-ST-3:straddle_bent")
        sk = math.atan(capped(t, hold, s))  # the deck's support line, no steeper than the sweep holds here (D-171)
        supports.append(
            Support(
                id=stable_id("sp", sid, label),
                station=float(s),
                kind=kind,
                skew_rad=sk,
                n_columns=0 if kind == "abutment" else len(straddle[s]) if s in straddle else max(1, math.ceil(deck_width / per_col)),
                column_width_m=0.0 if kind == "abutment" else col_w,
                cap_depth_m=cap_d,
                # Measured along the road; on a skew the cap's width across its own line is this times cos(skew) (D-025).
                cap_width_m=abutment_thickness(rules, era) if kind == "abutment" else (col_w + 2.0 * cap_over) / max(math.cos(sk), 0.2),
                footing_z=float(ground - foot),
                prov=prov,
                column_offsets_m=straddle.get(s) if kind == "pier" else None,
            )
        )
    st_prov = Provenance(Source.MEASURED, METHOD_CONFIDENCE.get(extent.method, 0.5), flags=[f"FR-VC-4:{extent.method}"])
    if extent.one_sided:
        st_prov.flags.append("FR-VC-4:one_sided")
    if extent.clipped:
        st_prov.flags.append("FR-VC-4:clipped_at_road_end")
        flags.append(Flag("FR-VC-4:clipped", sid, "FR-VC-4", f"structure ends clamped to its road ({extent.s_start:.1f}-{extent.s_end:.1f}); the deck may continue past the modelled road"))
    if extent.chained:
        st_prov.flags.append("FR-CR-3:chained " + "; ".join(f"{a:.1f}-{b:.1f} {m}" for a, b, m in extent.chained))
    if extent.geom and extent.class17:
        st_prov.flags.append(f"FR-VC-4:sheet_break {extent.geom[0]:.1f}-{extent.geom[1]:.1f}; class17 {extent.class17[0]:.1f}-{extent.class17[1]:.1f}")
    if review:
        flags.append(Flag("FR-ST-6:review", sid, "FR-ST-6", f"max span {max_span:.0f} m at or above the review threshold"))
    capped_from = sorted({f.split('_from_')[1] for f in skew_flags_all})
    if capped_from:
        flags.append(Flag("FR-ST-4:skew_capped", sid, "FR-ST-4", f"crossing skew {', '.join(capped_from)} capped at {math.degrees(MAX_SUPPORT_SKEW_RAD):.0f} deg for the supports over it"))
    structure = Structure(
        id=sid,
        kind="bridge",
        carried_road=road.id,
        s_start=float(extent.s_start),
        s_end=float(extent.s_end),
        family=family,
        year_built=year,
        crossed_roads=list(dict.fromkeys(c.lower_road for c in on)),
        deck=deck,
        supports=supports,
        prov=st_prov,
        review=review,
    )
    for c in on:
        c.structure_id = sid
    return StructureResult(structure, on, flags, [float(x) for x in spans])


def joined_ends(roads: dict[str, Road], links: list[Link]) -> set[tuple[str, str]]:
    """(road id, "start" | "end") of the road ends a link continues (D-167)."""
    joined: set[tuple[str, str]] = set()
    for lk in links:
        for rid, end, s in ((lk.from_road, lk.from_end, lk.from_s), (lk.to_road, lk.to_end, lk.to_s)):
            road = roads.get(rid)
            if road is None:
                continue
            at = 0.0 if end == "start" else road.length
            if s is None or abs(s - at) <= OPEN_END_M:
                joined.add((rid, end))
    return joined


def open_ends(structures: list[Structure], roads: dict[str, Road], links: list[Link]) -> list[Flag]:
    """FR-ST-3/D-167: a deck ending within OPEN_END_M of an end of its road that no link continues
    is cut by the unit boundary; the bridge runs on outside the unit, so that end has no abutment."""
    joined = joined_ends(roads, links)
    flags: list[Flag] = continued_joints(structures, roads, links)
    for st in structures:
        road = roads.get(st.carried_road)
        if road is None:
            continue
        open_at = []
        if st.s_start <= OPEN_END_M and (road.id, "start") not in joined:
            open_at.append(st.s_start)
        if st.s_end >= road.length - OPEN_END_M and (road.id, "end") not in joined:
            open_at.append(st.s_end)
        if not open_at:
            continue
        drop = [sp for sp in st.supports if sp.kind == "abutment" and any(abs(sp.station - s) <= OPEN_END_M for s in open_at)]
        if not drop:
            continue
        st.supports = [sp for sp in st.supports if sp not in drop]
        ends = ", ".join(f"s={s:.1f}" for s in open_at)
        flags.append(Flag("FR-ST-3:open_end", st.id, "FR-ST-3", f"deck cut by the unit boundary at {ends} of {road.id}; abutment {', '.join(sp.id for sp in drop)} left out"))
    return flags


def open_joint(st: Structure, s: float) -> list[Flag]:
    """D-185: a run restored where its road leaves a parent deck sideways starts at an open joint
    there, elevated beside that deck; it has no abutment at ``s`` (as at an open end, D-167)."""
    drop = [sp for sp in st.supports if sp.kind == "abutment" and abs(sp.station - s) <= OPEN_END_M]
    if not drop:
        return []
    st.supports = [sp for sp in st.supports if sp not in drop]
    return [Flag("FR-CR-3:open_joint", st.id, "FR-CR-3", f"open joint off the parent deck at s={s:.1f}; abutment {', '.join(sp.id for sp in drop)} left out")]


def continued_joints(structures: list[Structure], roads: dict[str, Road], links: list[Link]) -> list[Flag]:
    """D-177: two decks meeting at a continue link, one of them stopped at its road end (D-174), are one
    bridge carried on across the joint; neither has an abutment there (as at an open end, D-167)."""
    lengths = {rid: r.length for rid, r in roads.items()}
    joints = continue_ends(links, roads)

    def at_end(road_id: str, end: str) -> list[Structure]:
        s_end = 0.0 if end == "start" else lengths[road_id]
        return [st for st in structures if st.carried_road == road_id and abs((st.s_start if end == "start" else st.s_end) - s_end) <= OPEN_END_M]

    flags: list[Flag] = []
    done: set[frozenset] = set()
    for (rid, end), (oid, oend, _s) in sorted(joints.items()):
        pair = frozenset(((rid, end), (oid, oend)))
        if pair in done:
            continue
        done.add(pair)
        here, there = at_end(rid, end), at_end(oid, oend)
        if not here or not there or not any("FR-VC-4:clipped_at_road_end" in st.prov.flags for st in here + there):
            continue
        for st, e in [(st, end) for st in here] + [(st, oend) for st in there]:
            s = st.s_start if e == "start" else st.s_end
            drop = [sp for sp in st.supports if sp.kind == "abutment" and abs(sp.station - s) <= OPEN_END_M]
            if not drop:
                continue
            st.supports = [sp for sp in st.supports if sp not in drop]
            other = oid if st.carried_road == rid else rid
            flags.append(Flag(
                "FR-VC-4:continued", st.id, "FR-VC-4",
                f"deck carried on across the continue joint at s={s:.1f} of {st.carried_road} onto {other}; abutment {', '.join(sp.id for sp in drop)} left out",
            ))
    return flags


def refit_straddles(structures: list[Structure], fits: dict[str, RoadFit], rules: RuleBook) -> list[Flag]:
    """D-197 on the final deck: twin joints, SPUI decks and taper bounds (D-104, D-134) move deck edges and
    widths after the piers are laid out, so straddle bent columns are laid out again inside the deck as built.
    A pier left with no stretch is not placed."""
    flags: list[Flag] = []
    for st in structures:
        piers = [sp for sp in st.supports if sp.kind == "pier" and sp.column_offsets_m]
        if not piers:
            continue
        road = fits[st.carried_road].road
        era = era_of(st.year_built)
        per_col, _ = rules.fill("bent.width_per_column", era=era)
        span, _ = rules.fill("structure.even_span", era=era)
        lowers, samples = _lowers_near(road, fits, st, rules)
        xs = road.cross_section
        dropped = []
        for sp in piers:
            s, t = sp.station, math.tan(sp.skew_rad)
            wr, wl = xs.width_right(s), xs.width_left(s)
            right = min(st.deck.overhang_at("right", q) for q in (s, s - t * wr))
            left = min(st.deck.overhang_at("left", q) for q in (s, s + t * wl))
            reach = max(st.deck.overhang_at("right", s), st.deck.overhang_at("left", s), 0.0)
            offs = straddle_columns(road, lowers, s, t, sp.column_width_m, per_col, span, reach, samples, edges=(-wr - right, wl + left))
            if offs is None:
                sp.column_offsets_m = None  # nothing beneath any more: an ordinary bent across the deck as built
            elif offs:
                sp.column_offsets_m, sp.n_columns = offs, len(offs)
            else:
                dropped.append(sp)
        if dropped:
            st.supports = [sp for sp in st.supports if sp not in dropped]
            flags.append(Flag("FR-ST-3:straddle_bent", st.id, "FR-ST-3", f"{len(dropped)} straddle bents with no clear stretch under the deck as built not placed ({', '.join(sp.id for sp in dropped)})"))
    return flags
