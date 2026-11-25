"""Road genome census (docs/GENOME.md): measurable features of a built RoadModel.

Each test builds a small synthetic truth model from ``tests.pipeline.scenes`` (or edits
one) and checks the genes it reads against values known from the construction. Test
names cite the requirement each gene bears on.
"""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from roader.model.geometry import (
    AlignElement,
    Alignment,
    Knot,
    Piecewise,
    Profile,
    VerticalElement,
)
from roader.model.provenance import Provenance, Source
from roader.model.schema import (
    JunctionArea,
    JunctionSeam,
    Link,
    SideSlope,
    TerrainPatch,
)
from roader.solids.stations import RAMP_FACTOR
from roader.validate.genome import GENES, GeneRecord, genes
from tests.pipeline import scenes as S

PROV = Provenance(Source.MEASURED, 1.0)


def _by(records: list[GeneRecord], gene: str) -> list[GeneRecord]:
    return [r for r in records if r.gene == gene]


def _road(model, fid: str):
    return next(r for r in model.roads if r.vector_refs[0].feature_id == fid)


def _flat_terrain(model, z: float, pad: float = 300.0, cell: float = 2.0, slope_x: float = 0.0) -> TerrainPatch:
    nx = ny = int(2 * pad / cell) + 1
    zs = [z + slope_x * (-pad + cell * i) for _j in range(ny) for i in range(nx)]
    return TerrainPatch(-pad, -pad, cell, nx, ny, zs, PROV)


def test_catalogue_complete():
    """Every gene names its unit, definition, model reader and bound source (FR-RL-2 style)."""
    assert 15 <= len(GENES) <= 30
    for name, gene in GENES.items():
        assert gene.name == name
        assert gene.unit and gene.definition and gene.reads and gene.bound_source


def test_records_known_and_serializable():
    """Records are plain data, deterministic, and only name catalogued genes (AC-H5)."""
    model = S.simple_overpass().model
    a, b = genes(model), genes(model)
    assert a == b
    assert {r.gene for r in a} <= set(GENES)
    json.dumps([r.to_dict() for r in a])


def test_crossing_skew_FR_CR_1():
    model = S.simple_overpass(skew=0.5).model
    skews = _by(genes(model), "crossing_skew_deg")
    assert len(skews) == 2
    for r in skews:
        assert r.value == pytest.approx(math.degrees(0.5), abs=0.01)
        assert len(r.elements) == 3


def test_crossing_dz_and_clearance_FR_CR_1_AC_P1():
    model = S.simple_overpass().model
    recs = genes(model)
    for c in model.crossings:
        dz = next(r for r in _by(recs, "crossing_dz_m") if r.elements[0] == c.id)
        assert dz.value == pytest.approx(c.dz_m)
        cl = next(r for r in _by(recs, "vertical_clearance_m") if r.elements[0] == c.id)
        assert cl.value == pytest.approx(c.clearance_m)


def test_levels_at_point_stack_FR_RS_2():
    model = S.stack(levels=3).model
    levels = _by(genes(model), "levels_at_point")
    assert max(r.value for r in levels) == 3
    assert min(r.value for r in levels) >= 2


def test_deck_length_and_straight_radius_FR_VC_4():
    model = S.simple_overpass().model
    recs = genes(model)
    for st in model.structures:
        r = next(r for r in _by(recs, "deck_length_m") if r.elements[0] == st.id)
        assert r.value == pytest.approx(st.s_end - st.s_start)
        rad = next(r for r in _by(recs, "deck_min_radius_m") if r.elements[0] == st.id)
        assert rad.value == pytest.approx(GENES["deck_min_radius_m"].high)


def test_deck_taper_rate_FR_XS_1_AC_P2():
    model = S.simple_overpass().model
    st = model.structures[0]
    road = model.road(st.carried_road)
    mid = 0.5 * (st.s_start + st.s_end)
    road.cross_section.width_left = Piecewise([Knot(mid - 10.0, 5.0, PROV), Knot(mid + 10.0, 7.0, PROV)])
    r = next(r for r in _by(genes(model), "deck_taper_rate") if r.elements[0] == st.id)
    assert r.value == pytest.approx(0.1, abs=1e-3)


def test_deck_cross_slope_FR_XS_2():
    model = S.simple_overpass().model
    st = model.structures[0]
    r = next(r for r in _by(genes(model), "deck_cross_slope") if r.elements[0] == st.id)
    assert r.value == pytest.approx(0.02)


def test_twin_separation_and_gap_FR_XS_4_D_165():
    model = S.simple_overpass().model
    recs = genes(model)
    eb, wb = _road(model, "eb"), _road(model, "wb")
    sep = _by(recs, "twin_separation_m")
    assert len(sep) == 1 and set(sep[0].elements) == {eb.id, wb.id}
    assert sep[0].value == pytest.approx(2 * S.MEDIAN_HALF, abs=0.05)
    gap = _by(recs, "parallel_oneway_gap_m")
    assert len(gap) == 1
    assert gap[0].value == pytest.approx(2 * S.MEDIAN_HALF - 2 * S.FREEWAY_HALF, abs=0.05)
    assert _by(recs, "twin_dz_m")[0].value == pytest.approx(0.0, abs=1e-6)


def test_twin_dz_FR_XS_4():
    model = S.twin_different_elevations(dz=2.0).model
    eb, wb = _road(model, "eb"), _road(model, "wb")
    worst = 0.0
    for k in range(0, 501, 5):
        s = float(k)
        x, y = eb.alignment.evaluate(s)[:2]
        sw = wb.alignment.project(x, y)[0]
        if 0.0 < sw < wb.length:
            worst = max(worst, abs(eb.profile.z(s) - wb.profile.z(sw)))
    r = _by(genes(model), "twin_dz_m")[0]
    assert r.value == pytest.approx(worst, abs=0.05)
    assert r.value > 2.0


def test_linked_pair_is_not_parallel_D_104():
    """A linked parent and child share a taper boundary (D-104), so they are not an unlinked pair."""
    model = S.simple_overpass().model
    eb, wb = _road(model, "eb"), _road(model, "wb")
    model.links.append(Link("lk", eb.id, "end", wb.id, "start", "continue"))
    recs = genes(model)
    assert not _by(recs, "parallel_oneway_gap_m") and not _by(recs, "twin_separation_m")


def test_deck_end_to_road_end_D_167():
    model = S.simple_overpass().model
    st = model.structures[0]
    road = model.road(st.carried_road)
    st.s_end = road.length - 0.5
    ends = [r for r in _by(genes(model), "deck_end_to_road_end_m") if r.elements[0] == st.id]
    assert min(r.value for r in ends) == pytest.approx(0.5)
    end = min(ends, key=lambda r: r.value)
    assert "open" in end.note


def test_deck_end_and_abutment_to_crossed_pavement_D_166_D_170():
    model = S.simple_overpass().model
    st = model.structures[0]
    recs = genes(model)
    deck = [r for r in _by(recs, "deck_end_to_crossed_pavement_m") if r.elements[0] == st.id]
    abut = [r for r in _by(recs, "abutment_to_crossed_pavement_m") if r.elements[0] == st.id]
    assert len(deck) == 2 and len(abut) == 2
    assert all(r.value > 0.0 for r in deck)
    for d in deck:
        a = next(r for r in abut if r.note.split()[0] == d.note.split()[0])
        assert a.value <= d.value + 1e-6  # the block reaches from the deck end into the span
    # Move the deck start onto the first freeway carriageway it crosses: the end now stands in that pavement.
    road = model.road(st.carried_road)
    first = min((model.road(rid) for rid in st.crossed_roads), key=lambda r: road.alignment.project(*r.alignment.evaluate(r.length / 2)[:2])[0])
    s_on = road.alignment.project(*first.alignment.evaluate(first.length / 2)[:2])[0]
    st.s_start = s_on - 2.0
    deck = [r for r in _by(genes(model), "deck_end_to_crossed_pavement_m") if r.elements[0] == st.id]
    assert min(r.value for r in deck) < -1.0


def test_side_slope_ratio_and_toe_D_156_D_041():
    model = S.simple_overpass().model
    eb = _road(model, "eb")
    model.terrain = _flat_terrain(model, S.GRADE_Z - 1.0)
    gentle = Provenance(Source.MEASURED, 0.8, flags=["L4:measured_fill_gentler_than_rule:ratio=9.00"])
    model.side_slopes = [
        SideSlope("ss_a", eb.id, "right", 0.0, 100.0, "fill", 3.0, PROV),
        SideSlope("ss_b", eb.id, "left", 0.0, 100.0, "none", 0.0, gentle),
    ]
    recs = genes(model)
    ratios = {r.elements[0]: r for r in _by(recs, "side_slope_ratio")}
    assert ratios["ss_a"].value == pytest.approx(3.0) and "fill" in ratios["ss_a"].note
    assert ratios["ss_b"].value == pytest.approx(9.0) and "gentler" in ratios["ss_b"].note
    toes = {r.elements[0]: r for r in _by(recs, "toe_distance_m")}
    # Right edge: 100 + 0.02 * -5.5 = 99.89 over terrain at 99: 0.89 m high.
    assert toes["ss_a"].value == pytest.approx(3.0 * 0.89, abs=0.02)


def test_relief_under_structure_FR_OC_3():
    model = S.simple_overpass(skew=0.0).model
    model.terrain = _flat_terrain(model, S.TERRAIN_Z, slope_x=0.05)
    st = model.structures[0]
    road = model.road(st.carried_road)
    r = next(r for r in _by(genes(model), "relief_under_structure_m") if r.elements[0] == st.id)
    # Street runs north: the deck spans x in [-(half + overhang), +(half + overhang)].
    half = S.STREET_HALF + st.deck.overhang("left")
    assert road.alignment.evaluate(0.0)[2] == pytest.approx(math.pi / 2)
    assert r.value == pytest.approx(0.05 * 2 * half, abs=0.05 * 2 * 2.0 + 1e-6)


def test_pier_ground_gap_D_169():
    model = S.simple_overpass(skew=0.0).model
    model.terrain = _flat_terrain(model, S.TERRAIN_Z)
    st = model.structures[0]
    road = model.road(st.carried_road)
    mid = 0.5 * (st.s_start + st.s_end)
    pier = dataclasses.replace(st.supports[0], id="sp_pier", station=mid, kind="pier", cap_depth_m=1.0)
    st.supports.append(pier)
    r = next(r for r in _by(genes(model), "pier_ground_gap_m") if r.elements[1] == "sp_pier")
    assert r.value == pytest.approx(road.profile.z(mid) - st.deck.depth_m - 1.0 - S.TERRAIN_Z, abs=1e-6)


def _area(aid: str, road_id: str, s0: float, s1: float) -> JunctionArea:
    secs = [JunctionSeam(road_id, s, -3.0, 3.0, z=100.0) for s in (s0, 0.5 * (s0 + s1), s1)]
    return JunctionArea(aid, [road_id], [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], PROV, kind="merge", sections=secs)


def test_junction_spacing_D_172():
    model = S.simple_overpass().model
    eb = _road(model, "eb")
    model.junctions = [_area("ja_1", eb.id, 10.0, 30.0), _area("ja_2", eb.id, 25.0, 50.0), _area("ja_3", eb.id, 80.0, 90.0)]
    gaps = sorted(r.value for r in _by(genes(model), "junction_spacing_m"))
    assert gaps == pytest.approx([-5.0, 30.0])


def test_deck_end_to_junction_D_073():
    model = S.simple_overpass().model
    st = model.structures[0]
    road = model.road(st.carried_road)
    x, y = road.alignment.offset_point(st.s_end + 4.0, 0.0)
    ring = [(x - 1.0, y - 1.0), (x + 1.0, y - 1.0), (x + 1.0, y + 1.0), (x - 1.0, y + 1.0)]
    model.junctions = [JunctionArea("ja_x", [road.id], ring, PROV)]
    rs = [r for r in _by(genes(model), "deck_end_to_junction_m") if r.elements[0] == st.id]
    assert min(r.value for r in rs) == pytest.approx(3.0, abs=0.3)


def test_ramp_radius_and_grade_FR_AF_1_FR_AF_2():
    model = S.cloverleaf(radius=60.0).model
    recs = genes(model)
    loops = [r for r in _by(recs, "ramp_min_radius_m") if model.road(r.elements[0]).vector_refs[0].feature_id.startswith("loop")]
    assert len(loops) == 4
    assert all(r.value == pytest.approx(60.0, rel=1e-6) for r in loops)
    grades = _by(recs, "ramp_max_grade")
    assert grades and all(0.0 <= r.value <= S.MAX_GRADE + 1e-6 for r in grades)
    assert _by(recs, "mainline_max_grade")


def test_self_crossing_chain_D_162():
    model = S.simple_overpass().model
    road = _road(model, "eb")
    els = [
        AlignElement("line", 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, PROV),
        AlignElement("arc", 100.0, 1.5 * math.pi * 30.0, 100.0, 0.0, 0.0, 1 / 30.0, 1 / 30.0, PROV),
    ]
    x, y, h, _k = els[1].end_state()
    els.append(AlignElement("line", els[1].s0 + els[1].length, 100.0, x, y, h, 0.0, 0.0, PROV))
    road.alignment = Alignment(els)
    road.profile = Profile([VerticalElement(0.0, road.alignment.length, 100.0, 0.0, 0.0, PROV)])
    model.structures, model.crossings = [], []
    rs = {r.elements[0]: r for r in _by(genes(model), "self_crossings")}
    assert rs[road.id].value == 1
    assert rs[_road(model, "wb").id].value == 0


def test_support_skew_excess_D_171_D_118():
    model = S.simple_overpass().model
    st = model.structures[0]
    road = model.road(st.carried_road)
    st.supports[0] = dataclasses.replace(st.supports[0], skew_rad=1.0)
    recs = {r.elements[1]: r for r in _by(genes(model), "support_skew_excess") if r.elements[0] == st.id}
    sp = st.supports[0]
    r = recs[sp.id]
    assert r.value < 0.0  # far from the road ends the sweep holds the full skew
    # The held bound grows with the distance to the road end; move the support near the end and the excess rises.
    near = dataclasses.replace(sp, station=2.0)
    st.supports[0] = near
    st.s_start = 2.0
    r2 = {x.elements[1]: x for x in _by(genes(model), "support_skew_excess")}[sp.id]
    assert r2.value > r.value
    assert r2.value > 0.0
    reach = road.cross_section.width_left(2.0) + st.deck.overhang("left")
    # umax is the road's widest reach, so the held bound is at most the one from the local reach.
    assert r2.value >= math.tan(1.0) - 2.0 / (RAMP_FACTOR * (1.25 * reach + 1.0)) - 1e-6
