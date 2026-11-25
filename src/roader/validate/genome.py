"""Road genome census: measurable geometric features ("genes") of a built RoadModel.

``genes(model)`` reads the model only (no solids, no points) and returns one
``GeneRecord`` per measured instance: the gene, the model element ids it was read
from, its value and a plan location in the unit frame. ``GENES`` defines each gene,
its unit, the model fields it reads and a bound with its source (spec section, a
DECISIONS row, a rule-library row, or "assumption"). See docs/GENOME.md.

This is read-only analysis: nothing here changes the model or the pipeline.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import asdict, dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from roader.model.schema import Road, RoadModel, Structure, Support
from roader.solids.stations import RAMP_FACTOR

STEP_M = 1.0  # plan sampling of every reference line
LOWER_DZ_M = 2.0  # a road this far below a deck end is a road the deck passes over
NEAR_M = 60.0  # half window of a crossed pavement around the nearest station
PARALLEL_MAX_M = 40.0  # D-100 / D-075 twin search reach
PARALLEL_ANGLE = math.radians(35.0)
PARALLEL_STEP_M = 5.0
PARALLEL_MIN_M = 50.0  # alongside for at least this length
LEVEL_GAP_M = 2.0  # surfaces this far apart in height are separate levels
LEVEL_REACH_M = 10.0  # a pavement this close in plan to a crossing point counts toward its levels
RADIUS_CAP_M = 100000.0  # curve.radius rule high: "straight"
_RATIO_FLAG = re.compile(r"^L4:measured_(\w+):ratio=([0-9.]+)$")


@dataclass(frozen=True)
class Gene:
    name: str
    unit: str
    definition: str
    reads: str  # model fields the census reads
    low: float | None
    high: float | None
    bound_source: str


@dataclass(frozen=True)
class GeneRecord:
    gene: str
    elements: tuple[str, ...]
    value: float
    x: float
    y: float
    note: str = ""

    def to_dict(self) -> dict:
        out = asdict(self)
        out["elements"] = list(self.elements)
        out["value"] = round(float(self.value), 6)
        out["x"], out["y"] = round(float(self.x), 3), round(float(self.y), 3)
        return out


def _g(name, unit, definition, reads, low, high, source) -> Gene:
    return Gene(name, unit, definition, reads, low, high, source)


GENES: dict[str, Gene] = {
    g.name: g
    for g in (
        _g("crossing_skew_deg", "deg", "Angle between the two alignments at a crossing, 0 = perpendicular.",
           "Crossing.skew_rad", 0.0, 60.0, "D-106 caps support skew at 60 deg (FR-ST-4); crossings may exceed it, their supports do not"),
        _g("levels_at_point", "count", "Distinct pavement levels (more than 2 m apart in height) with pavement within 10 m in plan of a crossing point.",
           "Crossing.x/y; Road.alignment, cross_section widths, surface_z", 1, 5, "Spec section 9 class: four- or five-level stack"),
        _g("crossing_dz_m", "m", "Upper minus lower pavement surface at a crossing.",
           "Crossing.dz_m", 5.0, 40.0, "assumption: low = 4.27 m urban Interstate clearance (spec section 8, confirmed) + about 0.7 m superstructure; high = five levels of about 8 m"),
        _g("vertical_clearance_m", "m", "Lower pavement surface to the upper deck soffit at a crossing.",
           "Crossing.clearance_m, else Crossing.dz_m - DeckSpec.depth_m", 4.267, None, "Spec section 8 (confirmed): 14 ft urban Interstate; 16 ft rural (clearance.vertical.*); AC-P1"),
        _g("deck_length_m", "m", "Structure length along the carried road, s_end - s_start.",
           "Structure.s_start/s_end", 6.1, 2000.0, "assumption: NBI bridge length over 20 ft; high: long urban viaduct class (spec section 9), FR-ST-6 review beyond"),
        _g("deck_min_radius_m", "m", "Smallest horizontal radius of the carried road's alignment over the deck (100 km = straight).",
           "Road.alignment curvature over [s_start, s_end]", 40.0, RADIUS_CAP_M, "curve.radius rule, motorway_link low 40 m (placeholder; covers cloverleaf loops)"),
        _g("deck_taper_rate", "m/m", "Largest |d width / ds| of either pavement edge over the deck.",
           "CrossSection.width_left/right over the deck", 0.0, 1.0 / 15.0, "D-104: design taper rate about 1:15; L3 'widths change only through tapers'"),
        _g("deck_cross_slope", "m/m", "Largest |cross slope| (banking) of the carried pavement over the deck.",
           "CrossSection.slope_left/right over the deck", 0.0, 0.08, "Spec section 8: banking up to about 6-8% (superelevation.rate high 0.08, placeholder)"),
        _g("twin_separation_m", "m", "Median centre-line spacing of an unlinked pair of one-way mainlines running alongside (within 40 m and 35 deg).",
           "Road.kind, oneway, alignment; Link", 8.0, PARALLEL_MAX_M, "D-100 / D-075 twin search reach 40 m; low: assumption, two one-lane carriageways at a barrier"),
        _g("twin_dz_m", "m", "Largest centre-line height difference of a twin mainline pair over their alongside stretch.",
           "Road.profile of the pair", 0.0, 10.0, "assumption (spec section 9 class: twin carriageways at different elevations, FR-XS-4); D-100 joins twins only under 1 m"),
        _g("parallel_oneway_gap_m", "m", "Least pavement-edge gap of an unlinked pair of one-way roads alongside (negative: the pavements overlap).",
           "Road.alignment, CrossSection widths; Link", 0.0, None, "FR-SV-7 analytic profile: interiors never overlap (overlaps go to D-070 / D-165 splits)"),
        _g("deck_end_to_road_end_m", "m", "Distance along the carried road from a deck end to the nearer road end (note: open = no link continues that end).",
           "Structure.s_start/s_end, Road.length, Link", 0.0, None, "D-167: under 1 m with no link the unit boundary cut the deck; D-118 squares the skew off inside RAMP_FACTOR |tan skew| umax"),
        _g("deck_end_to_crossed_pavement_m", "m", "Plan distance from a deck end line (at its support skew) to the pavement of a road at least 2 m below it (negative: penetration).",
           "Structure ends, Support.skew_rad, DeckSpec overhangs; lower Road pavement", 0.6, None, "D-166: least lateral support clearance (clearance.lateral.support low 0.6 m, placeholder); FR-ST-3"),
        _g("abutment_to_crossed_pavement_m", "m", "Plan distance from an abutment block (deck end into the span by its thickness) to a lower road's pavement (negative: penetration).",
           "Support (abutment) thickness_m / cap_width_m, skew; lower Road pavement", 0.6, None, "D-170 (clearance.lateral.support low 0.6 m, placeholder); FR-ST-3 supports never in a travel lane"),
        _g("side_slope_ratio", "h/v", "Side-slope ratio: rendered fills, and measured cut / wall / gentle-fill ratios kept in the flags (D-041).",
           "SideSlope.kind, ratio, prov.flags L4:measured_*", 2.0, 6.0, "Spec section 8 earthwork 1:2 to 1:6 (slope.fill_h_per_v, placeholder); D-156"),
        _g("toe_distance_m", "m", "Largest lateral run from pavement edge to embankment toe over a side slope: ratio x edge height above terrain.",
           "SideSlope, Road.surface_z at the edge, TerrainPatch", 0.0, 36.0, "assumption: 1:6 at the 6 m slope.max_height typical (placeholder); D-067 drops fills whose toe passes 0.7 R inside a curve"),
        _g("relief_under_structure_m", "m", "Terrain height range (max - min of grid nodes) inside the deck footprint.",
           "TerrainPatch, deck plan outline", 0.0, 15.0, "assumption (mountain class unassigned, spec section 9); slope.max_height high 15 m"),
        _g("pier_ground_gap_m", "m", "Pier cap underside (deck top - deck depth - cap depth) minus terrain at the pier.",
           "Support (pier) station, cap_depth_m; DeckSpec.depth_m; TerrainPatch", 1.0, None, "D-169: under 1 m a pier is a wall pier on the ground"),
        _g("junction_spacing_m", "m", "Gap along a road between consecutive junction-area intervals on it (negative: the intervals overlap).",
           "JunctionArea.seams/sections road_id, s", 0.0, None, "FR-SG-3: a planar partition cannot overlap itself; D-172 seam midway when they do"),
        _g("deck_end_to_junction_m", "m", "Plan distance from a deck end line to the nearest junction-area outline (0: touching or inside).",
           "Structure ends; JunctionArea.outline", 0.0, None, "D-069 / D-073: an area may stand next to a deck, its seam on the skewed end row"),
        _g("ramp_min_radius_m", "m", "Smallest horizontal radius on a ramp or connector.",
           "Road.kind/road_class, AlignElement.k0/k1", 40.0, RADIUS_CAP_M, "curve.radius rule, motorway_link low 40 m (placeholder)"),
        _g("ramp_max_grade", "m/m", "Largest |grade| on a ramp or connector.",
           "Road.profile.grade", 0.0, 0.08, "grade rule, motorway_link high 0.08 (placeholder)"),
        _g("mainline_max_grade", "m/m", "Largest |grade| on a mainline carriageway.",
           "Road.profile.grade", 0.0, 0.06, "Spec section 8: freeway grades mostly under 6% (grade rule, motorway)"),
        _g("self_crossings", "count", "Times a road's reference line crosses itself in plan.",
           "Road.alignment", 0, 0, "D-162: a chained road is split so no centre line crosses itself (a single OSM way is kept as is)"),
        _g("support_skew_excess", "tan", "|tan skew| of a support minus the D-118 road-end bound the sweep holds at its station (positive: more skew than the sweep can draw).",
           "Support.skew_rad, station; Road.length; reach from widths, overhangs and fill toes", None, 0.0, "D-171: supports carry the skew the sweep can hold (D-118 term only; the D-161 toe limit is not modelled)"),
    )
}


# ---------------------------------------------------------------- geometry helpers


class _Line:
    """Plan samples of one reference line every STEP_M with a nearest-segment projector."""

    def __init__(self, road: Road):
        self.road = road
        length = road.length
        n = max(2, math.ceil(length / STEP_M) + 1)
        self.s = np.linspace(0.0, length, n)
        ev = np.array([road.alignment.evaluate(float(s)) for s in self.s])
        self.xy, self.h, self.k = ev[:, :2], ev[:, 2], ev[:, 3]
        self.tree = cKDTree(self.xy)
        xs = road.cross_section
        self.wl = np.array([xs.width_left(float(s)) for s in self.s])
        self.wr = np.array([xs.width_right(float(s)) for s in self.s])
        self.z = np.array([road.profile.z(float(s)) for s in self.s])
        self.line = LineString(self.xy)

    def project(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(station, offset u positive left, inside the station range) per point."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        _d, i = self.tree.query(xy)
        best_s = np.empty(len(xy))
        best_u = np.empty(len(xy))
        best_d = np.full(len(xy), np.inf)
        inside = np.zeros(len(xy), dtype=bool)
        last = len(self.s) - 1
        for j in (-1, 0):
            a = np.clip(i + j, 0, last - 1)
            p, q = self.xy[a], self.xy[a + 1]
            e = q - p
            ln = np.hypot(e[:, 0], e[:, 1])
            t = np.einsum("ij,ij->i", xy - p, e) / np.maximum(ln * ln, 1e-12)
            tc = np.clip(t, 0.0, 1.0)
            foot = p + tc[:, None] * e
            d = np.hypot(*(xy - foot).T)
            cross = (e[:, 0] * (xy[:, 1] - p[:, 1]) - e[:, 1] * (xy[:, 0] - p[:, 0])) / np.maximum(ln, 1e-12)
            ok = d < best_d
            best_d = np.where(ok, d, best_d)
            best_s = np.where(ok, self.s[a] + tc * (self.s[a + 1] - self.s[a]), best_s)
            best_u = np.where(ok, cross, best_u)
            inside = np.where(ok, ((t >= 0.0) | (a > 0)) & ((t <= 1.0) | (a < last - 1)), inside)
        return best_s, best_u, inside

    def at(self, s: float) -> tuple[float, float, float]:
        x, y, h, _k = self.road.alignment.evaluate(s)
        return x, y, h

    def pavement(self, s0: float, s1: float, extra_l: float = 0.0, extra_r: float = 0.0) -> Polygon | None:
        m = (self.s >= s0) & (self.s <= s1)
        if m.sum() < 2:
            return None
        xy, h = self.xy[m], self.h[m]
        n = np.stack([-np.sin(h), np.cos(h)], axis=1)
        left = xy + (self.wl[m] + extra_l)[:, None] * n
        right = xy - (self.wr[m] + extra_r)[:, None] * n
        poly = Polygon(np.vstack([left, right[::-1]]))
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        return poly


class _Terrain:
    def __init__(self, model: RoadModel):
        t = model.terrain
        self.ok = t is not None and t.nx > 1 and t.ny > 1
        if not self.ok:
            return
        self.t = t
        self.z = np.array([np.nan if v is None else v for v in t.z], dtype=float).reshape(t.ny, t.nx)

    def sample(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not self.ok:
            return np.full(len(xy), np.nan)
        t = self.t
        fx = (xy[:, 0] - t.origin_x) / t.cell_m
        fy = (xy[:, 1] - t.origin_y) / t.cell_m
        out = np.full(len(xy), np.nan)
        m = (fx >= 0) & (fy >= 0) & (fx <= t.nx - 1) & (fy <= t.ny - 1)
        fx, fy = np.clip(fx, 0, t.nx - 1.000001), np.clip(fy, 0, t.ny - 1.000001)
        ix, iy = fx.astype(int), fy.astype(int)
        ax, ay = fx - ix, fy - iy
        corners = [(iy, ix, (1 - ax) * (1 - ay)), (iy, ix + 1, ax * (1 - ay)), (iy + 1, ix, (1 - ax) * ay), (iy + 1, ix + 1, ax * ay)]
        num = np.zeros(len(xy))
        den = np.zeros(len(xy))
        for jy, jx, w in corners:
            v = self.z[jy, jx]
            good = np.isfinite(v)
            num += np.where(good, v * w, 0.0)
            den += np.where(good, w, 0.0)
        val = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
        out[m] = val[m]
        return out

    def nodes_in(self, poly: Polygon) -> np.ndarray:
        if not self.ok:
            return np.array([])
        t = self.t
        x0, y0, x1, y1 = poly.bounds
        i0, i1 = max(0, math.floor((x0 - t.origin_x) / t.cell_m)), min(t.nx - 1, math.ceil((x1 - t.origin_x) / t.cell_m))
        j0, j1 = max(0, math.floor((y0 - t.origin_y) / t.cell_m)), min(t.ny - 1, math.ceil((y1 - t.origin_y) / t.cell_m))
        if i1 < i0 or j1 < j0:
            return np.array([])
        gx, gy = np.meshgrid(t.origin_x + t.cell_m * np.arange(i0, i1 + 1), t.origin_y + t.cell_m * np.arange(j0, j1 + 1))
        inside = shapely.contains_xy(poly, gx, gy)
        z = self.z[j0 : j1 + 1, i0 : i1 + 1][inside]
        return z[np.isfinite(z)]


def _deck_ends(st: Structure) -> list[tuple[str, float, Support | None]]:
    """(label, station, abutment at that end or None) for both deck ends."""
    out = []
    for label, s, other in (("start", st.s_start, st.s_end), ("end", st.s_end, st.s_start)):
        mine = [sp for sp in st.supports if sp.kind == "abutment" and abs(sp.station - s) <= abs(sp.station - other)]
        out.append((label, s, min(mine, key=lambda sp: (abs(sp.station - s), sp.id), default=None)))
    return out


def _end_skew(st: Structure, s: float) -> float:
    near = min(st.supports, key=lambda sp: abs(sp.station - s), default=None)
    return 0.0 if near is None else math.tan(near.skew_rad)


def _row(line: _Line, s: float, t: float, u_lo: float, u_hi: float, n: int = 9) -> np.ndarray:
    road = line.road
    pts = []
    for u in np.linspace(u_lo, u_hi, n):
        ss = min(max(s + t * u, 0.0), road.length)
        pts.append(road.alignment.offset_point(ss, float(u)))
    return np.array(pts)


def _signed_distance(geom, pav) -> float:
    if pav is None or pav.is_empty:
        return math.inf
    if not geom.intersects(pav):
        return float(geom.distance(pav))
    inter = geom.intersection(pav)
    coords = []
    for part in getattr(inter, "geoms", [inter]):
        if part.is_empty:
            continue
        coords.extend(part.exterior.coords if isinstance(part, Polygon) else part.coords)
    boundary = pav.boundary
    return -max((boundary.distance(Point(c)) for c in coords), default=0.0)


# ---------------------------------------------------------------- the census


class _Census:
    def __init__(self, model: RoadModel):
        self.model = model
        self.lines = {r.id: _Line(r) for r in model.roads if r.length > 0.0}
        self.terrain = _Terrain(model)
        self.linked = {frozenset((lk.from_road, lk.to_road)) for lk in model.links}
        self.out: list[GeneRecord] = []

    def add(self, gene: str, elements, value: float, x: float, y: float, note: str = "") -> None:
        assert gene in GENES, gene
        self.out.append(GeneRecord(gene, tuple(elements), float(value), float(x), float(y), note))

    def run(self) -> list[GeneRecord]:
        self.crossings()
        self.structures()
        self.parallel()
        self.earthwork()
        self.junction_spacing()
        self.roads()
        return sorted(self.out, key=lambda r: (r.gene, r.elements, r.note, r.value))

    # crossings: skew, dz, clearance, levels
    def crossings(self) -> None:
        structures = {st.id: st for st in self.model.structures}
        for c in self.model.crossings:
            el = (c.id, c.upper_road, c.lower_road)
            self.add("crossing_skew_deg", el, math.degrees(abs(c.skew_rad)), c.x, c.y)
            self.add("crossing_dz_m", el, c.dz_m, c.x, c.y)
            clear = c.clearance_m
            if clear is None and c.structure_id in structures:
                clear = c.dz_m - structures[c.structure_id].deck.depth_m
            if clear is not None:
                self.add("vertical_clearance_m", el, clear, c.x, c.y)
            zs = []
            for rid, line in self.lines.items():
                s, u, inside = line.project(np.array([[c.x, c.y]]))
                if not inside[0]:
                    continue
                k = int(np.clip(np.searchsorted(line.s, s[0]), 0, len(line.s) - 1))
                if -line.wr[k] - LEVEL_REACH_M <= u[0] <= line.wl[k] + LEVEL_REACH_M:
                    zs.append(self.model.road(rid).surface_z(float(s[0]), float(np.clip(u[0], -line.wr[k], line.wl[k]))))
            zs.sort()
            levels = 1 + sum(1 for a, b in itertools.pairwise(zs) if b - a > LEVEL_GAP_M) if zs else 0
            self.add("levels_at_point", el, levels, c.x, c.y)

    # structures: deck shape, ends, abutments, relief, piers, support skew
    def structures(self) -> None:
        reach = {rid: self._reach(rid) for rid in self.lines}
        for st in self.model.structures:
            line = self.lines.get(st.carried_road)
            if line is None:
                continue
            road = line.road
            a, b = st.s_start, st.s_end
            mid = 0.5 * (a + b)
            mx, my, _h = line.at(mid)
            el = (st.id, road.id)
            self.add("deck_length_m", el, b - a, mx, my)
            m = (line.s >= a) & (line.s <= b)
            if not m.any():
                m = np.abs(line.s - mid) == np.abs(line.s - mid).min()
            kmax = float(np.abs(line.k[m]).max())
            self.add("deck_min_radius_m", el, min(RADIUS_CAP_M, 1.0 / kmax) if kmax > 1e-12 else RADIUS_CAP_M, mx, my)
            ss = np.append(np.arange(a, b, STEP_M), b)
            xs = road.cross_section
            rate = 0.0
            for w in (xs.width_left, xs.width_right):
                vals = np.array([w(float(s)) for s in ss])
                if len(ss) > 1:
                    rate = max(rate, float(np.max(np.abs(np.diff(vals) / np.maximum(np.diff(ss), 1e-9)))))
            self.add("deck_taper_rate", el, rate, mx, my)
            slope = max(max(abs(xs.slope_left(float(s))), abs(xs.slope_right(float(s)))) for s in ss)
            self.add("deck_cross_slope", el, slope, mx, my)
            deck = line.pavement(a, b, st.deck.overhang("left"), st.deck.overhang("right"))
            if deck is not None and self.terrain.ok:
                z = self.terrain.nodes_in(deck)
                if z.size:
                    self.add("relief_under_structure_m", el, float(z.max() - z.min()), mx, my)
            self.deck_ends(st, line)
            umax = 1.25 * reach[road.id] + 1.0
            for sp in st.supports:
                x, y, _h = line.at(sp.station)
                bound = max(min(sp.station, road.length - sp.station), 0.0) / (RAMP_FACTOR * umax)
                t = abs(math.tan(sp.skew_rad))
                self.add("support_skew_excess", (st.id, sp.id), t - bound, x, y, f"{sp.kind} tan={t:.3f} held={bound:.3f}")
                if sp.kind == "pier" and self.terrain.ok:
                    g = self.terrain.sample(np.array([[x, y]]))[0]
                    if np.isfinite(g):
                        gap = road.profile.z(sp.station) - st.deck.depth_m - sp.cap_depth_m - g
                        self.add("pier_ground_gap_m", (st.id, sp.id), gap, x, y)

    def _reach(self, rid: str) -> float:
        line = self.lines[rid]
        reach = float(max(line.wl.max(), line.wr.max()))
        for st in self.model.structures:
            if st.carried_road == rid:
                m = (line.s >= st.s_start) & (line.s <= st.s_end)
                if m.any():
                    reach = max(reach, float((line.wl[m] + st.deck.overhang("left")).max()), float((line.wr[m] + st.deck.overhang("right")).max()))
        for ss in self.model.side_slopes:
            if ss.road_id == rid and ss.kind == "fill" and ss.ratio > 0.0:
                toe = self._toe(ss)
                if toe is not None:
                    width = line.wl if ss.side == "left" else line.wr
                    m = (line.s >= ss.s0) & (line.s <= ss.s1)
                    reach = max(reach, float(width[m].max()) + toe[0] if m.any() else reach)
        return reach

    def deck_ends(self, st: Structure, line: _Line) -> None:
        road = line.road
        xs = road.cross_section
        ends_linked = self._linked_ends(road.id)
        junctions = [(ja, Polygon(ja.outline)) for ja in self.model.junctions if len(ja.outline) >= 3]
        for label, s, abut in _deck_ends(st):
            t = _end_skew(st, s)
            el_l = xs.width_left(s) + st.deck.overhang("left")
            el_r = xs.width_right(s) + st.deck.overhang("right")
            row = _row(line, s, t, -el_r, el_l)
            seg = LineString(row)
            cx, cy = road.alignment.offset_point(s, 0.0)
            to_end, which = (s, "start") if s <= road.length - s else (road.length - s, "end")
            state = "continued" if which in ends_linked else "open"
            self.add("deck_end_to_road_end_m", (st.id, road.id), max(to_end, 0.0), cx, cy, f"{label} road {which} {state} tan={t:.3f}")
            block = None
            if abut is not None:
                thick = abut.thickness_m if abut.thickness_m is not None else abut.cap_width_m
                inner = s + thick if label == "start" else s - thick
                block = Polygon(np.vstack([row, _row(line, inner, t, -el_r, el_l)[::-1]]))
                if not block.is_valid:
                    block = shapely.make_valid(block)
            z_deck = road.profile.z(s)
            for rid, other in self.lines.items():
                if rid == road.id or other.line.distance(seg) > NEAR_M:
                    continue
                so, _uo, _in = other.project(np.array([[cx, cy]]))
                lower = self.model.road(rid)
                if z_deck - lower.surface_z(float(so[0]), 0.0) < LOWER_DZ_M:
                    continue
                pav = other.pavement(float(so[0]) - NEAR_M, float(so[0]) + NEAR_M)
                d = _signed_distance(seg, pav)
                if math.isfinite(d):
                    self.add("deck_end_to_crossed_pavement_m", (st.id, rid), d, cx, cy, f"{label} tan={t:.3f}")
                if block is not None:
                    d = _signed_distance(block, pav)
                    if math.isfinite(d):
                        self.add("abutment_to_crossed_pavement_m", (st.id, rid, abut.id), d, cx, cy, f"{label} tan={t:.3f}")
            if junctions:
                ja, d = min(((ja, float(poly.distance(seg))) for ja, poly in junctions), key=lambda p: (p[1], p[0].id))
                own = "own road" if road.id in ja.road_ids else "other roads"
                self.add("deck_end_to_junction_m", (st.id, ja.id), d, cx, cy, f"{label} {ja.kind} {own}")

    def _linked_ends(self, rid: str) -> set[str]:
        out = set()
        length = self.model.road(rid).length
        for lk in self.model.links:
            for road, end, seam in ((lk.from_road, lk.from_end, lk.from_s), (lk.to_road, lk.to_end, lk.to_s)):
                if road != rid:
                    continue
                if seam is None or min(seam, length - seam) <= 1.0:
                    out.add(end if seam is None else ("start" if seam <= length - seam else "end"))
        return out

    # unlinked one-way pairs alongside: twins and parallel ramps
    def parallel(self) -> None:
        ids = sorted(rid for rid, ln in self.lines.items() if ln.road.oneway)
        for i, ra in enumerate(ids):
            for rb in ids[i + 1 :]:
                if frozenset((ra, rb)) in self.linked:
                    continue
                la, lb = self.lines[ra], self.lines[rb]
                if la.line.distance(lb.line) > PARALLEL_MAX_M:
                    continue
                self._pair(la, lb)

    def _pair(self, la: _Line, lb: _Line) -> None:
        step = max(1, round(PARALLEL_STEP_M / STEP_M))
        idx = np.arange(0, len(la.s), step)
        sb, ub, inside = lb.project(la.xy[idx])
        kb = np.clip(np.searchsorted(lb.s, sb), 0, len(lb.s) - 1)
        diff = np.abs(np.remainder(la.h[idx] - lb.h[kb] + 0.5 * np.pi, np.pi) - 0.5 * np.pi)
        ok = inside & (sb > 0.5) & (sb < lb.s[-1] - 0.5) & (np.abs(ub) <= PARALLEL_MAX_M) & (diff <= PARALLEL_ANGLE) & (np.abs(ub) > 0.5)
        if ok.sum() * PARALLEL_STEP_M < PARALLEL_MIN_M:
            return
        ka, kb, ub = idx[ok], kb[ok], ub[ok]
        same = np.cos(la.h[ka] - lb.h[kb]) > 0.0
        # A lies left of B where ub > 0: B faces it with its left edge; A with its right edge when they run the same way.
        b_face = np.where(ub > 0.0, lb.wl[kb], lb.wr[kb])
        a_face = np.where((ub > 0.0) == same, la.wr[ka], la.wl[ka])
        gap = np.abs(ub) - a_face - b_face
        dz = np.abs(la.z[ka] - lb.z[kb])
        el = (la.road.id, lb.road.id)
        twin = la.road.kind == "mainline" and lb.road.kind == "mainline"
        kind = "twin" if twin else f"{la.road.kind}/{lb.road.kind}"
        j = int(np.argmin(gap))
        self.add("parallel_oneway_gap_m", el, float(gap[j]), *la.xy[ka[j]], f"{kind} alongside {ok.sum() * PARALLEL_STEP_M:.0f} m")
        if twin:
            j_med = int(np.argsort(np.abs(ub))[len(ub) // 2])
            self.add("twin_separation_m", el, float(np.median(np.abs(ub))), *la.xy[ka[j_med]])
            j = int(np.argmax(dz))
            self.add("twin_dz_m", el, float(dz[j]), *la.xy[ka[j]])

    # earthwork
    def _toe(self, ss) -> tuple[float, float, float] | None:
        """(largest toe run, x, y) over a side slope with a positive ratio, or None without terrain."""
        if not self.terrain.ok:
            return None
        line = self.lines.get(ss.road_id)
        ratio = self._ratio(ss)[0]
        if line is None or ratio is None or ratio <= 0.0:
            return None
        m = (line.s >= ss.s0) & (line.s <= ss.s1)
        if not m.any():
            return None
        road = line.road
        sign = 1.0 if ss.side == "left" else -1.0
        width = line.wl[m] if sign > 0 else line.wr[m]
        s, h = line.s[m], line.h[m]
        n = np.stack([-np.sin(h), np.cos(h)], axis=1)
        edge = line.xy[m] + (sign * width)[:, None] * n
        z = np.array([road.surface_z(float(a), float(sign * w)) for a, w in zip(s, width, strict=True)])
        g = self.terrain.sample(edge)
        run = ratio * (z - g)
        if not np.isfinite(run).any():
            return None
        j = int(np.nanargmax(run))
        return max(float(run[j]), 0.0), float(edge[j, 0]), float(edge[j, 1])

    @staticmethod
    def _ratio(ss) -> tuple[float | None, str]:
        if ss.kind != "none" and ss.ratio > 0.0:
            return ss.ratio, ss.kind
        for f in ss.prov.flags:
            m = _RATIO_FLAG.match(f)
            if m:
                return float(m.group(2)), m.group(1)
        return None, ss.kind

    def earthwork(self) -> None:
        for ss in self.model.side_slopes:
            line = self.lines.get(ss.road_id)
            ratio, kind = self._ratio(ss)
            if line is None or ratio is None:
                continue
            x, y, _h = line.at(0.5 * (ss.s0 + ss.s1))
            self.add("side_slope_ratio", (ss.id, ss.road_id), ratio, x, y, f"{kind} {ss.side} rendered={ss.kind != 'none'}")
            toe = self._toe(ss)
            if toe is not None:
                self.add("toe_distance_m", (ss.id, ss.road_id), toe[0], toe[1], toe[2], f"{kind} {ss.side}")

    # junction areas along a road
    def junction_spacing(self) -> None:
        per_road: dict[str, list[tuple[float, float, str]]] = {}
        for ja in self.model.junctions:
            spans: dict[str, list[float]] = {}
            for p in [*ja.seams, *ja.sections]:
                spans.setdefault(p.road_id, []).append(p.s)
            for rid, ss in spans.items():
                per_road.setdefault(rid, []).append((min(ss), max(ss), ja.id))
        for rid, items in sorted(per_road.items()):
            line = self.lines.get(rid)
            if line is None:
                continue
            items.sort()
            for (a0, a1, aid), (b0, _b1, bid) in itertools.pairwise(items):
                x, y, _h = line.at(0.5 * (a1 + b0))
                self.add("junction_spacing_m", (rid, aid, bid), b0 - a1, x, y)

    # whole roads: radius, grade, self-crossings
    def roads(self) -> None:
        for rid, line in self.lines.items():
            road = line.road
            ramp = road.kind in ("ramp", "connector") or road.road_class.endswith("_link")
            if ramp:
                best = max(road.alignment.elements, key=lambda e: max(abs(e.k0), abs(e.k1)))
                k = max(abs(best.k0), abs(best.k1))
                x, y, _h = line.at(best.s0 + 0.5 * best.length)
                self.add("ramp_min_radius_m", (rid,), min(RADIUS_CAP_M, 1.0 / k) if k > 1e-12 else RADIUS_CAP_M, x, y)
            if ramp or road.kind == "mainline":
                grades = np.abs([road.profile.grade(float(s)) for s in line.s])
                j = int(np.argmax(grades))
                self.add("ramp_max_grade" if ramp else "mainline_max_grade", (rid,), float(grades[j]), *line.xy[j], road.road_class)
            x, y = line.xy[len(line.s) // 2]
            self.add("self_crossings", (rid,), _self_crossings(line.line), x, y, f"{len(road.vector_refs)} ways")


def _self_crossings(line: LineString) -> int:
    if line.is_simple:
        return 0
    pieces = shapely.unary_union(line)
    ends: dict[tuple[float, float], int] = {}
    for part in getattr(pieces, "geoms", [pieces]):
        for c in (part.coords[0], part.coords[-1]):
            key = (round(c[0], 6), round(c[1], 6))
            ends[key] = ends.get(key, 0) + 1
    return sum(1 for n in ends.values() if n >= 4)


def genes(model: RoadModel) -> list[GeneRecord]:
    """Every gene instance in ``model``, sorted by gene and element ids (deterministic)."""
    return _Census(model).run()
