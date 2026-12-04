"""Milestone 2 structures: twin decks, a ramp diverging on a deck, observed piers, class 17 ends.

FR-CR-3 (decks shared or joined), FR-ST-3 (observed piers first), FR-VC-4 / D-031 (deck ends),
AC-H1 and AC-H3 on the rendered result.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from roader.conflate.structures import StructureExtent, absorb_diverging, find_extents
from roader.model.provenance import Source
from roader.solids import generate
from roader.structures.infer import observed_piers
from roader.structures.shared import attach_shared, twin_joints
from roader.validate.gates import check_solids, check_voids
from tests.pipeline.twin_scene import (
    CENTRE_GAP,
    HALF,
    OVERHANG,
    RAMP_HALF,
    RAMP_TURN,
    RAMP_U0,
    twin_model,
)


def _plan(mesh) -> shapely.Geometry:
    tris = [shapely.Polygon(mesh.vertices[f][:, :2]) for f in mesh.faces]
    return shapely.union_all([t for t in tris if t.area > 1e-9])


def _deck(meshes, st):
    return next(m for m in meshes if m.id == f"{st.id}:deck")


# ---------------------------------------------------------------- twin decks


@pytest.fixture(scope="module")
def twins():
    model = twin_model()
    roads = {r.id: r for r in model.roads}
    flags = twin_joints(model.structures, roads, model.crossings)
    return model, flags, generate(model)


def test_fr_cr_3_twin_decks_meet_at_a_joint_on_the_facing_sides(twins):
    model, flags, _meshes = twins
    gap = CENTRE_GAP - 2.0 * HALF
    for st in model.structures:
        assert st.deck.overhang("left") <= 0.5 * gap + 1e-6  # each twin faces the other on its left
        assert st.deck.overhang("right") == pytest.approx(OVERHANG)
    assert sorted(f.element_id for f in flags if f.code == "FR-CR-3:twin_joint") == sorted(st.id for st in model.structures)


def test_fr_cr_3_no_rule_parapet_on_a_twin_joint(twins):
    model, _flags, _meshes = twins
    for st in model.structures:
        road = model.road(st.carried_road)
        sides = sorted(b.side for b in road.cross_section.barriers if b.kind == "parapet" and b.s1 > st.s_start and b.s0 < st.s_end)
        assert sides == ["right"]


def test_fr_cr_3_twin_decks_are_disjoint_in_plan(twins):
    model, _flags, meshes = twins
    a, b = (_plan(_deck(meshes, st)) for st in model.structures)
    assert a.intersection(b).area < 1e-6


@pytest.fixture
def overlapping_twins(monkeypatch):
    """Fitted pavements 2 m into each other across the median (Woburn I-93 after D-084)."""
    import tests.pipeline.twin_scene as scene

    monkeypatch.setattr(scene, "CENTRE_GAP", 2.0 * HALF - 2.0)
    model = scene.twin_model()
    roads = {r.id: r for r in model.roads}
    flags = twin_joints(model.structures, roads, model.crossings)
    return model, flags, generate(model)


def test_fr_cr_3_overlapping_twin_pavements_still_give_disjoint_decks(overlapping_twins):
    model, flags, meshes = overlapping_twins
    for st in model.structures:
        assert st.deck.overhang("left") == pytest.approx(-(2.0 + 0.02) / 2.0, abs=0.05)
    a, b = (_plan(_deck(meshes, st)) for st in model.structures)
    assert a.intersection(b).area < 1e-6
    assert sorted(f.element_id for f in flags if f.code == "FR-CR-3:twin_overlap") == sorted(st.id for st in model.structures)
    # The overlapping approach pavements themselves stay a fit problem; the structures are clean.
    parts = {st.id for st in model.structures} | {sp.id for st in model.structures for sp in st.supports}
    result = check_solids([m for m in meshes if m.element_id in parts])
    assert not result.violations, [v.message for v in result.violations][:3]
    result = check_voids(model, meshes)
    assert result.passed, [v.message for v in result.violations]


def test_fr_cr_3_roads_overlapping_by_more_than_a_fit_error_are_not_trimmed_as_twins(monkeypatch):
    """Dallas stack: viaducts converging at a merge overlap by up to 16 m; trimming would cut a
    deck past its own centerline. Beyond TWIN_MAX_OVERLAP_M they are converging roads, not twins."""
    import tests.pipeline.twin_scene as scene
    from roader.structures.shared import TWIN_MAX_OVERLAP_M

    monkeypatch.setattr(scene, "CENTRE_GAP", 2.0 * HALF - (TWIN_MAX_OVERLAP_M + 2.0))
    model = scene.twin_model()
    flags = twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings)
    for st in model.structures:
        assert st.deck.overhang("left") == pytest.approx(OVERHANG)
        assert any(b.side == "left" for b in model.road(st.carried_road).cross_section.barriers)
    assert sorted(f.element_id for f in flags if f.code == "FR-CR-3:converging_decks") == sorted(st.id for st in model.structures)
    assert not [f for f in flags if f.code == "FR-CR-3:twin_joint"]


def _joint_check(model):
    meshes = generate(model)
    a, b = (_plan(_deck(meshes, st)) for st in model.structures)
    assert a.intersection(b).area < 1e-6
    assert a.distance(b) < 0.05  # the decks meet at the joint
    parts = {st.id for st in model.structures} | {sp.id for st in model.structures for sp in st.supports}
    result = check_solids([m for m in meshes if m.element_id in parts])
    assert not [v for v in result.violations if v.req != "val3dity"], [v.message for v in result.violations][:3]
    result = check_voids(model, meshes)
    assert result.passed, [v.message for v in result.violations]


def test_fr_cr_3_twin_joint_follows_the_gap_station_by_station():
    """New Orleans: one deck-wide minimum gap left the twin decks apart where the roads part.
    The facing overhang is set at each station from that station's gap (FR-CR-3, D-134)."""
    model = twin_model(converge=0.01)
    twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings)
    for st in model.structures:
        values = [st.deck.overhang_at("left", s) for s in np.linspace(st.s_start, st.s_end, 9)]
        assert max(values) - min(values) > 0.2  # the gap opens by about 0.56 m along the deck
        assert max(values) <= 0.0 or min(values) >= 0.0  # the edge never crosses its pavement edge line (Bellevue, New Orleans)
        assert st.deck.overhang_at("right", st.s_start) == pytest.approx(OVERHANG)
    _joint_check(model)


def test_fr_cr_3_twin_joint_holds_at_a_skewed_deck_end_past_its_last_station():
    """Wright Co Fenning Avenue: the twin decks are staggered and the gap narrows past one
    deck's end. Its skewed end reaches 5 m along the road beyond s_end on the joint side, where
    no station was sampled, and that corner and its abutment stood in the other deck (FR-CR-3,
    FR-SV-7, D-134)."""
    import dataclasses

    model = twin_model(converge=-0.05)
    east = model.structures[1]
    shift = -8.0  # the ends move; the median pier stays
    model.structures[1] = dataclasses.replace(
        east, s_start=east.s_start + shift, s_end=east.s_end + shift,
        supports=[dataclasses.replace(sp, station=sp.station + shift) if sp.kind == "abutment" else sp for sp in east.supports],
    )
    road = model.road(east.carried_road)
    road.cross_section.barriers = [dataclasses.replace(b, s0=b.s0 + shift, s1=b.s1 + shift) for b in road.cross_section.barriers]
    twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings)
    _joint_check(model)


def test_fr_cr_3_a_deck_twinned_twice_on_one_side_keeps_the_tighter_joint():
    """New Orleans st_11e833634214 twins three decks; a later pair must not undo an earlier joint (D-134)."""
    from roader.model.geometry import Knot, Piecewise

    model = twin_model(converge=0.01)
    west = model.structures[0]
    earlier = Piecewise([Knot(west.s_start, -1.0, west.deck.prov)])
    west.deck.overhang_left_at = earlier
    twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings)
    for s in np.linspace(west.s_start - 5.0, west.s_end + 5.0, 21):
        assert west.deck.overhang_at("left", s) <= -1.0 + 1e-9


def test_fr_cr_3_twin_joint_holds_only_where_the_twin_stands_beside_a_long_deck(monkeypatch):
    """New Orleans I-10 southbound: a 2 km viaduct twinned with a ramp deck over its first 140 m kept
    that joint's 5.4 m cut along the rest of the deck, which left 0.45 m of deck, its piers' columns
    outside their caps and the road dropped from the solids (FR-EX-1). A station with no twin sample
    within the joint's reach keeps the deck's own edge (FR-CR-3, D-134)."""
    import dataclasses

    import tests.pipeline.twin_scene as scene

    monkeypatch.setattr(scene, "CENTRE_GAP", 2.0 * HALF - 2.0)
    model = scene.twin_model()
    west = model.structures[0]
    road = model.road(west.carried_road)
    a, b = 5.0, road.length - 5.0
    model.structures[0] = west = dataclasses.replace(
        west, s_start=a, s_end=b,
        supports=[dataclasses.replace(sp, station=a if sp.station < west.s_start + 1.0 else b) if sp.kind == "abutment" else sp for sp in west.supports],
    )
    road.cross_section.barriers = [dataclasses.replace(br, s0=a, s1=b) for br in road.cross_section.barriers]
    east = model.structures[1]
    twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings)
    beside = [s for s in np.arange(a, b, 1.0) if east.s_start <= model.road(east.carried_road).alignment.project(*road.alignment.offset_point(float(s), 0.0))[0] <= east.s_end]
    assert min(west.deck.overhang_at("left", float(s)) for s in beside) == pytest.approx(-1.01, abs=0.05)
    far = [s for s in np.arange(a, b, 5.0) if min(abs(s - q) for q in beside) > 20.0]
    assert len(far) > 50
    assert all(west.deck.overhang_at("left", float(s)) == pytest.approx(0.0, abs=1e-9) for s in far)
    failures = []
    meshes = generate(model, failures=failures)
    assert not failures, [f.message for f in failures]
    assert f"{west.id}:deck" in {m.id for m in meshes}


def test_fr_cr_3_linked_decks_converging_past_a_fit_error_meet_at_a_joint(monkeypatch):
    """Bellevue: ramp and mainline decks at a merge or diverge overlap by 4.5-14.8 m; left as
    they were (D-105) the decks passed through each other. Linked roads take a joint along the
    middle of the overlap, station by station, each edge kept outside its reference line (D-134)."""
    import tests.pipeline.twin_scene as scene
    from roader.structures.shared import TWIN_EDGE_KEEP_M, TWIN_MAX_OVERLAP_M

    monkeypatch.setattr(scene, "CENTRE_GAP", 2.0 * HALF - (TWIN_MAX_OVERLAP_M + 2.0))
    model = scene.twin_model(converge=0.01, linked=True)
    flags = twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings, model.links)
    assert not [f for f in flags if f.code == "FR-CR-3:converging_decks"]
    assert sorted(f.element_id for f in flags if f.code == "FR-CR-3:twin_joint") == sorted(st.id for st in model.structures)
    for st in model.structures:
        road = model.road(st.carried_road)
        for s in np.linspace(st.s_start, st.s_end, 9):
            assert road.cross_section.width_left(s) + st.deck.overhang_at("left", s) >= TWIN_EDGE_KEEP_M - 1e-9
    _joint_check(model)


def _clipped(model, linked: bool):
    """West's deck moved to start at its road's start, as a road clipped at the unit boundary."""
    from roader.model.schema import Link

    west = model.structures[0]
    shift = west.s_start
    west.s_start, west.s_end = 0.0, west.s_end - shift
    for sp in west.supports:
        sp.station -= shift
    if linked:
        model.links.append(Link("lk_in", "rd_other", "end", west.carried_road, "start", "continue"))
    return west


def test_fr_st_3_deck_cut_at_the_unit_boundary_has_no_abutment_there():
    """Bellevue sp_736f1a21f008: link 454826562's deck starts where the unit clips the road, and its
    abutment stood on I-405 NB's pavement 6.5 m below. The deck runs on outside the unit (D-167)."""
    from roader.structures import open_ends

    model = twin_model()
    west = _clipped(model, linked=False)
    flags = open_ends(model.structures, {r.id: r for r in model.roads}, model.links)
    assert [sp.station for sp in west.supports if sp.kind == "abutment"] == [pytest.approx(west.s_end)]
    assert [f.element_id for f in flags if f.code == "FR-ST-3:open_end"] == [west.id]


def test_fr_st_3_deck_at_a_continued_road_end_keeps_its_abutment():
    from roader.structures import open_ends

    model = twin_model()
    west = _clipped(model, linked=True)
    assert open_ends(model.structures, {r.id: r for r in model.roads}, model.links) == []
    assert sum(sp.kind == "abutment" for sp in west.supports) == 2


def test_fr_oc_3_ground_under_a_skewed_deck_end_is_lowered():
    """New Orleans st_9e3cc02b2e39: its end row skewed -0.84 reached 2.9 m past the end station, beyond
    the ground lowered under the deck, and the deck stood in the terrain (FR-OC-3, AC-H1)."""
    from roader.complete.terrain import deck_nodes

    model = twin_model()
    st = model.structures[0]
    road = model.road(st.carried_road)
    t = math.tan(st.supports[-1].skew_rad)
    u = np.array([-6.5, 0.0, 6.5])
    beyond = st.s_end + np.maximum(t * u, 0.0) - 0.1  # just inside the skewed end row at each offset
    assert deck_nodes(road, st, beyond, u, pad=1.0, margin=0.0).all()
    assert not deck_nodes(road, st, st.s_end + np.abs(t * u) + 0.5, u, pad=1.0, margin=0.0).any()
    t0 = math.tan(st.supports[0].skew_rad)
    before = st.s_start + np.minimum(t0 * u, 0.0) + 0.1
    assert deck_nodes(road, st, before, u, pad=1.0, margin=0.0).all()


def test_fr_st_3_wall_pier_is_one_block_from_footing_to_soffit():
    """D-169: a pier without columns is a wall pier on the ground (Seattle stub columns)."""
    model = twin_model()
    pier = next(sp for sp in model.structures[0].supports if sp.kind == "pier")
    pier.n_columns = 0
    meshes = generate(model)
    mine = [m for m in meshes if m.element_id == pier.id]
    assert [m.part for m in mine] == ["pier_wall"]
    wall = mine[0]
    assert wall.closed
    assert wall.vertices[:, 2].min() == pytest.approx(pier.footing_z, abs=1e-6)
    result = check_solids([m for m in meshes if m.element_id in {model.structures[0].id, pier.id}])
    assert not [v for v in result.violations if v.req != "val3dity"], [v.message for v in result.violations][:3]


def test_fr_oc_3_pier_with_ground_within_a_metre_of_its_cap_becomes_a_wall_pier():
    """D-169: ground within WALL_PIER_M of the cap bottom: no columns, flagged; ground 3 m below: columns kept."""
    import dataclasses

    from roader.complete.terrain import WALL_PIER_M, cap_bottom, mark_wall_piers

    for drop, wall in ((0.5, True), (3.0, False)):
        model = twin_model()
        st = model.structures[0]
        pier = next(sp for sp in st.supports if sp.kind == "pier")
        pier.prov = dataclasses.replace(pier.prov, flags=[])  # the scene shares one provenance object
        cb = cap_bottom(model.road(st.carried_road), st, pier)
        mark_wall_piers(model, lambda xy, cb=cb, drop=drop: np.full(len(xy), cb - drop))
        assert (pier.n_columns == 0) is wall
        assert ("FR-ST-3:wall_pier" in pier.prov.flags) is wall
    assert WALL_PIER_M == 1.0


def test_fr_oc_3_ground_under_a_wall_pier_stays_below_its_lowest_soffit():
    """Seattle: ground held under the centre line's soffit rose into a cross-sloped deck at its edge (D-169)."""
    from roader.complete.terrain import LOWER_MARGIN_M, cap_lines, wall_ground_limit

    model = twin_model()
    st = model.structures[0]
    road = model.road(st.carried_road)
    pier = next(sp for sp in st.supports if sp.kind == "pier")
    limit = wall_ground_limit(road, st, pier)
    ss, uu = cap_lines(road, st, pier)
    lowest = min(road.surface_z(float(a), float(b)) for a, b in zip(ss, uu, strict=True)) - st.deck.depth_m
    assert limit == pytest.approx(lowest - LOWER_MARGIN_M)
    assert limit < road.profile.z(pier.station) - st.deck.depth_m - LOWER_MARGIN_M


def test_fr_cr_3_spui_decks_overlapping_a_street_deck_become_one_deck(monkeypatch):
    """D-168 (Henderson): a street deck and a ramp deck over the same freeway overlap at one level;
    the street's deck carries both, the ramp rides it, and only the street's abutments remain."""
    import tests.pipeline.twin_scene as scene
    from roader.structures.shared import spui_decks

    monkeypatch.setattr(scene, "CENTRE_GAP", 6.0)
    model = scene.twin_model(converge=0.05)
    street, ramp_st = model.structures
    model.road(street.carried_road).road_class = "primary"
    roads = {r.id: r for r in model.roads}
    twin_joints(model.structures, roads, model.crossings)
    ramp_road = model.road(ramp_st.carried_road)
    flags = spui_decks(model.structures, roads, model.crossings)
    assert [st.id for st in model.structures] == [street.id]
    assert [sh.road_id for sh in street.shared] == [ramp_road.id]
    assert all(c.structure_id == street.id for c in model.crossings if c.upper_road == ramp_road.id)
    assert sum(sp.kind == "abutment" for sp in street.supports) == 2
    assert [f.element_id for f in flags if f.code == "FR-CR-3:spui_deck"] == [street.id]
    meshes = generate(model)
    deck = _plan(_deck(meshes, street)).buffer(0.05)
    span = street.shared[0]
    for k, s in enumerate(np.linspace(span.s_start, span.s_end, 7)):
        t = span.t_start if k == 0 else span.t_end if k == 6 else 0.0  # the span's end rows meet the deck edge skewed (D-180)
        for u in (ramp_road.cross_section.width_left(s), -ramp_road.cross_section.width_right(s)):
            assert deck.contains(shapely.Point(ramp_road.alignment.offset_point(float(s + t * u), u)))
    parts = {street.id} | {sp.id for sp in street.supports}
    result = check_solids([m for m in meshes if m.element_id in parts])
    assert not [v for v in result.violations if v.req != "val3dity"], [v.message for v in result.violations][:3]
    assert check_voids(model, meshes).passed


def test_d179_spui_decks_over_the_two_directions_below_become_one_deck(monkeypatch):
    """D-179 (Henderson Valle Verde): the street's deck over I-215 WB and a ramp deck over I-215 EB
    met in the median at one level; their abutments stood in each other and in both decks (AC-H1)."""
    import tests.pipeline.twin_scene as scene
    from roader.structures.shared import spui_decks

    monkeypatch.setattr(scene, "CENTRE_GAP", 6.0)
    model = scene.twin_model(converge=0.05)
    street, ramp_st = model.structures
    eb, wb = (r for r in model.roads if r.kind == "mainline" and r.id not in (street.carried_road, ramp_st.carried_road))
    street.crossed_roads, ramp_st.crossed_roads = [wb.id], [eb.id]
    model.road(street.carried_road).road_class = "primary"
    roads = {r.id: r for r in model.roads}
    twin_joints(model.structures, roads, model.crossings)
    flags = spui_decks(model.structures, roads, model.crossings)
    assert [st.id for st in model.structures] == [street.id]
    assert [sh.road_id for sh in street.shared] == [ramp_st.carried_road]
    assert sorted(street.crossed_roads) == sorted([eb.id, wb.id])
    assert sum(sp.kind == "abutment" for sp in street.supports) == 2
    assert [f.element_id for f in flags if f.code == "FR-CR-3:spui_deck"] == [street.id]


def _spui_ramp_model(turn: float):
    """The twin scene's west deck (skewed 0.4 rad) as a street, and a ramp starting on it 4 m left of its
    centre line, turning ``turn`` away, on its own 30 m deck at the street's level (a SPUI ramp, D-168)."""
    import tests.pipeline.twin_scene as scene
    from roader.model.geometry import Profile, VerticalElement
    from roader.model.schema import DeckSpec, Structure, Support

    model = scene.twin_model()
    street = model.structures[0]
    west = model.road(street.carried_road)
    west.road_class = "primary"
    east_id = model.structures[1].carried_road
    model.roads = [r for r in model.roads if r.id != east_id]
    model.crossings = [c for c in model.crossings if c.upper_road != east_id]
    s0 = 0.5 * (street.s_start + street.s_end)
    x0, y0 = west.alignment.offset_point(s0, 4.0)
    z0 = west.profile.z(s0)
    ramp = scene._road("spui_ramp", x0, y0, scene.HEADING + turn, 120.0, Profile([VerticalElement(0.0, 120.0, z0, 0.0, 0.0, scene.TRUTH)]), 3.5, "ramp", "motorway_link")
    sid = "st_spui_ramp"
    supports = [Support(f"sp_{sid}_{k}", s, "abutment", 0.0, 0, 0.0, 1.2, 1.5, 98.5, scene.RULE) for k, s in (("a1", 0.0), ("a2", 30.0))]
    ramp_st = Structure(sid, "bridge", ramp.id, 0.0, 30.0, "multi_girder", None, [], DeckSpec(scene.DEPTH, 0.22, scene.OVERHANG, scene.RULE), supports, scene.TRUTH)
    model.roads.append(ramp)
    model.structures = [street, ramp_st]
    return model, street, ramp


@pytest.mark.parametrize("turn", [0.35, 0.6])
def test_d180_a_spui_riders_pavement_meets_the_host_deck_edge(turn):
    """D-180 (Henderson Valle Verde): the host deck's widening reached 0.5-1.5 m past a ramp's deck
    end onto the ramp's pavement (AC-H1). The host widens to the ramp's outline only, and the ramp's
    own grid meets the host deck edge with a row skewed to it: no overlap and no gap."""
    from roader.structures.shared import spui_decks
    from roader.validate.profile import check_pair

    model, street, ramp = _spui_ramp_model(turn)
    roads = {r.id: r for r in model.roads}
    spui_decks(model.structures, roads, model.crossings)
    (host,) = model.structures
    assert host is street
    span = host.shared[0]
    ramp = roads[span.road_id]
    meshes = generate(model)
    deck = next(m for m in meshes if m.id == f"{host.id}:deck")
    pavements = [m for m in meshes if m.element_id == ramp.id and ":pavement" in m.id]
    assert pavements
    overlaps = [v for p in pavements for v in check_pair(deck, p)]
    assert not overlaps, [v.message for v in overlaps][:3]
    covered = shapely.union_all([_plan(m) for m in [deck, *pavements]]).buffer(0.02)
    xs = ramp.cross_section
    for s_end in (span.s_start, span.s_end):
        if not 0.5 < s_end < ramp.length - 0.5:
            continue
        for s in np.linspace(s_end - 3.0, s_end + 3.0, 25):
            for k in range(9):
                u = -xs.width_right(s) + k * (xs.width_left(s) + xs.width_right(s)) / 8.0
                p = shapely.Point(ramp.alignment.offset_point(float(s), u))
                assert covered.contains(p), (round(float(s), 2), round(u, 2))


def test_d180_a_rider_past_the_host_roads_end_does_not_widen_its_end_row():
    """Henderson North Valle Verde (D-181 snapped the SPUI joint): a rider deck running on past the
    host road's end projected onto the host's end row, widening it by 13 m in 3 mm; the deck edge
    crossed the pavement edge inside the end cell and the road was dropped (FR-EX-1)."""
    import tests.pipeline.twin_scene as scene
    from roader.model.geometry import Profile, VerticalElement
    from roader.model.schema import DeckSpec, Structure, Support
    from roader.structures.shared import _cover

    flat = Profile([VerticalElement(0.0, 200.0, 105.0, 0.0, 0.0, scene.TRUTH)])
    host_road = scene._road("host", 0.0, 0.0, 0.0, 50.0, flat, 6.0, "crossing_street", "primary")
    x0, y0 = host_road.alignment.offset_point(45.0, 0.0)
    rider_road = scene._road("rider", x0, y0, 0.6, 60.0, flat, 3.5, "ramp", "motorway_link")

    def deck(road, a, b, sid):
        sups = [Support(f"sp_{sid}_{k}", s, "abutment", 0.0, 0, 0.0, 1.2, 1.5, 98.5, scene.RULE) for k, s in (("a1", a), ("a2", b))]
        return Structure(sid, "bridge", road.id, a, b, "multi_girder", None, [], DeckSpec(scene.DEPTH, 0.22, scene.OVERHANG, scene.RULE), sups, scene.TRUTH)

    host, rider = deck(host_road, 10.0, 50.0, "st_host"), deck(rider_road, 0.0, 40.0, "st_rider")
    x1, y1 = host_road.alignment.offset_point(50.0, 0.0)
    beyond_road = scene._road("beyond", x1 + 10.0, y1, 0.0, 40.0, flat, 3.5, "ramp", "motorway_link")
    beyond = deck(beyond_road, 0.0, 30.0, "st_beyond")  # wholly past the host road's end
    _cover(host, host_road, [(rider_road, rider), (beyond_road, beyond)])
    for side in ("left", "right"):
        before, at_end = host.deck.overhang_at(side, 49.0), host.deck.overhang_at(side, 50.0)
        assert at_end <= before + 1.5, (side, before, at_end)  # the rider's outline widens 0.7 m in this metre; past the end it must not


def test_fr_cr_3_converging_motorway_decks_are_not_a_spui(monkeypatch):
    import tests.pipeline.twin_scene as scene
    from roader.structures.shared import spui_decks

    monkeypatch.setattr(scene, "CENTRE_GAP", 6.0)
    model = scene.twin_model(converge=0.05)
    roads = {r.id: r for r in model.roads}
    twin_joints(model.structures, roads, model.crossings)
    assert spui_decks(model.structures, roads, model.crossings) == []
    assert len(model.structures) == 2


def test_fr_cr_3_deck_overhang_per_station_round_trips():
    """D-134: DeckSpec carries a per-station overhang per side; the scalar stays the fallback."""
    from roader.model.geometry import Knot, Piecewise
    from roader.model.serialize import dumps, loads

    model = twin_model()
    st = model.structures[0]
    st.deck.overhang_left_at = Piecewise([Knot(st.s_start, -0.5, st.deck.prov), Knot(st.s_end, 0.5, st.deck.prov)])
    assert st.deck.overhang_at("left", 0.5 * (st.s_start + st.s_end)) == pytest.approx(0.0)
    assert st.deck.overhang_at("right", st.s_start) == st.deck.overhang("right")
    back = loads(dumps(model))
    assert back.structures[0].deck.overhang_at("left", st.s_end) == pytest.approx(0.5)
    assert dumps(back) == dumps(model)


def test_ac_h3_rays_under_a_twin_deck_reach_its_own_soffit(twins):
    model, _flags, meshes = twins
    result = check_voids(model, meshes)
    assert result.passed, [v.message for v in result.violations]


def test_ac_h1_twin_decks_valid(twins):
    _model, _flags, meshes = twins
    result = check_solids([m for m in meshes if m.closed])
    native = [v for v in result.violations if v.req != "val3dity"]
    assert not native, [v.message for v in native][:5]


def test_fr_cr_3_decks_far_apart_are_not_twins():
    model = twin_model()
    for st in model.structures:
        st.deck.overhang_m = 0.3  # 0.6 m of overhang in a 1 m gap and no parapets: the decks never meet
        model.road(st.carried_road).cross_section.barriers = []
    assert twin_joints(model.structures, {r.id: r for r in model.roads}, model.crossings) == []
    assert all(st.deck.overhang_left_m is None for st in model.structures)


# ---------------------------------------------------------------- a ramp diverging on a deck


@pytest.fixture(scope="module")
def diverge():
    model = twin_model(ramp=True)
    roads = {r.id: r for r in model.roads}
    west = model.structures[0]
    ramp = model.roads[-1]
    extents = [
        StructureExtent(west.carried_road, west.s_start, west.s_end, "class17", None, (west.s_start, west.s_end)),
        StructureExtent(ramp.id, 0.0, 17.0, "class17_only", None, (0.0, 17.0)),
    ]
    kept, shares, flags = absorb_diverging(extents, model.links, roads)
    barriers = {r.id: list(r.cross_section.barriers) for r in model.roads}
    flags += attach_shared(model.structures, shares, roads, barriers, model.crossings)
    for r in model.roads:
        r.cross_section.barriers = barriers[r.id]
    return model, kept, shares, flags


def test_fr_cr_3_ramp_diverging_on_a_deck_has_no_structure_of_its_own(diverge):
    model, kept, shares, _flags = diverge
    ramp = model.roads[-1]
    assert [e.road_id for e in kept] == [model.structures[0].carried_road]
    assert len(shares) == 1 and shares[0].road_id == ramp.id


def test_fr_cr_3_shared_span_runs_to_where_the_ramp_clears_the_deck_end(diverge):
    model, _kept, _shares, flags = diverge
    west, ramp = model.structures[0], model.roads[-1]
    (span,) = west.shared
    assert span.road_id == ramp.id and span.s_start == 0.0
    upper = model.road(west.carried_road)
    t = math.tan(west.supports[-1].skew_rad)
    for u in (RAMP_HALF, -RAMP_HALF):
        x, y = ramp.alignment.offset_point(span.s_end, u)
        s, v = upper.alignment.project(x, y)
        assert s - t * v >= west.s_end - 1e-3  # past the skewed deck end
    assert any(f.code == "FR-CR-3:shares_deck" and f.element_id == west.id for f in flags)
    assert all(b.s0 >= span.s_end - 1e-9 for b in ramp.cross_section.barriers)


def _inside_parent(upper, ramp, s: float) -> bool:
    for u in (RAMP_HALF, -RAMP_HALF):
        ps, pu = upper.alignment.project(*ramp.alignment.offset_point(s, u))
        if not -upper.cross_section.width_right(ps) - 1e-3 <= pu <= upper.cross_section.width_left(ps) + 1e-3:
            return False
    return True


def test_fr_cr_3_shared_span_runs_on_while_the_ramp_is_inside_the_parent_pavement(diverge):
    model, _kept, _shares, _flags = diverge
    west, ramp = model.structures[0], model.roads[-1]
    (span,) = west.shared
    upper = model.road(west.carried_road)
    # RAMP_U0 - RAMP_HALF reaches the parent's edge -HALF after (HALF + RAMP_U0 - RAMP_HALF) / |RAMP_TURN| m
    leaves = (HALF + RAMP_U0 - RAMP_HALF) / abs(RAMP_TURN)
    assert span.s_end == pytest.approx(leaves, abs=0.6)
    assert all(_inside_parent(upper, ramp, s) for s in np.arange(span.s_start, span.s_end - 0.6, 1.0))
    assert not _inside_parent(upper, ramp, span.s_end + 0.6)


def test_fr_cr_3_ramp_renders_nothing_on_the_shared_deck(diverge):
    model, _kept, _shares, _flags = diverge
    west, ramp = model.structures[0], model.roads[-1]
    meshes = generate(model)
    deck = _plan(_deck(meshes, west)).buffer(-0.01)
    mine = [m for m in meshes if m.element_id == ramp.id or m.element_id in {b.id for b in ramp.cross_section.barriers}]
    assert mine and not [m for m in mine if m.part in ("deck", "abutment")]
    for m in mine:
        assert _plan(m).intersection(deck).area < 1e-6, m.id
    result = check_solids([m for m in meshes if m.element_id in {west.id, *(sp.id for sp in west.supports)}])
    assert not [v for v in result.violations if v.req != "val3dity"]


def test_fr_cr_3_shared_span_ends_where_the_ramp_leaves_the_deck_sideways(monkeypatch):
    """Bellevue link 103757285: a ramp turning off the side of its parent's deck never passes the
    deck's end line, so its shared stretch ran its whole length (D-133)."""
    import tests.pipeline.twin_scene as scene

    monkeypatch.setattr(scene, "RAMP_SEAM_BEFORE_END", 45.0)
    monkeypatch.setattr(scene, "RAMP_TURN", -0.3)
    model = scene.twin_model(ramp=True)
    roads = {r.id: r for r in model.roads}
    west, ramp = model.structures[0], model.roads[-1]
    extents = [
        StructureExtent(west.carried_road, west.s_start, west.s_end, "class17", None, (west.s_start, west.s_end)),
        StructureExtent(ramp.id, 0.0, 17.0, "class17_only", None, (0.0, 17.0)),
    ]
    _kept, shares, _flags = absorb_diverging(extents, model.links, roads)
    barriers = {r.id: list(r.cross_section.barriers) for r in model.roads}
    attach_shared(model.structures, shares, roads, barriers, model.crossings)
    (span,) = west.shared
    upper = model.road(west.carried_road)
    from roader.structures.shared import JOINT_GAP_M

    edge = -(HALF + 0.45 + OVERHANG + JOINT_GAP_M)  # the deck edge as swept: parapet zone plus overhang, then an open joint
    reach = RAMP_HALF + 0.45  # pavement plus parapet base

    def off_side(s: float) -> bool:
        return all(upper.alignment.project(*ramp.alignment.offset_point(s, u))[1] <= edge + 1e-3 for u in (reach, 0.0, -reach))

    assert off_side(span.s_end)
    assert not off_side(span.s_end - 0.6)
    t = math.tan(west.supports[-1].skew_rad)
    s, v = upper.alignment.project(*ramp.alignment.offset_point(span.s_end, reach))
    assert s - t * v < west.s_end - 5.0  # well short of the deck's end line


def _leaving_inside_its_run(monkeypatch, run_end: float):
    import tests.pipeline.twin_scene as scene

    monkeypatch.setattr(scene, "RAMP_SEAM_BEFORE_END", 45.0)
    monkeypatch.setattr(scene, "RAMP_TURN", -0.3)
    model = scene.twin_model(ramp=True)
    roads = {r.id: r for r in model.roads}
    west = model.structures[0]
    ramp = model.roads[-1]
    extents = [
        StructureExtent(west.carried_road, west.s_start, west.s_end, "class17", None, (west.s_start, west.s_end)),
        StructureExtent(ramp.id, 0.0, run_end, "class17_only", None, (0.0, run_end)),
    ]
    kept, shares, _flags = absorb_diverging(extents, model.links, roads)
    assert [e.road_id for e in kept] == [west.carried_road]
    barriers = {r.id: list(r.cross_section.barriers) for r in model.roads}
    restored: list[StructureExtent] = []
    flags = attach_shared(model.structures, shares, roads, barriers, model.crossings, restored)
    return model, west, ramp, restored, flags


def test_d185_ramp_leaving_the_deck_sideways_inside_its_dropped_run_gets_the_rest_back(monkeypatch):
    """Bellevue links 30615043, 557619991 on link 454826562's deck; New Orleans rd_33265bac1124: a ramp
    whose own run was dropped for riding the deck (D-076) rides it only until it has left the deck
    sideways; the rest of that run is its own structure again, so it never stands on nothing (D-185)."""
    model, west, ramp, restored, flags = _leaving_inside_its_run(monkeypatch, 35.0)
    (span,) = west.shared
    upper = model.road(west.carried_road)
    t = math.tan(west.supports[-1].skew_rad)
    s, v = upper.alignment.project(*ramp.alignment.offset_point(span.s_end, RAMP_HALF + 0.45))
    assert s - t * v < west.s_end - 5.0  # it left by the side, well short of the deck's end line
    assert span.s_end < 35.0 - 5.0
    ((run, joint),) = restored
    assert run.road_id == ramp.id and run.method == "class17_only"
    assert run.s_start == pytest.approx(span.s_end) and run.s_end == pytest.approx(35.0)
    assert joint == pytest.approx(span.s_end)
    assert any(f.code == "FR-CR-3:left_deck_sideways" and f.element_id == ramp.id for f in flags)


def test_d185_barriers_measured_on_a_restored_run_are_its_parapets():
    """Bellevue links 103757285, 557619991: barriers measured on a run dropped for riding a deck were
    guardrails standing inside the pavement edge; restored as a deck (D-185) they crossed its edge
    line (FR-EX-1). On the deck they are parapets, as when measured on one (FR-RD-4)."""
    import dataclasses

    from roader.pipeline import _restored_barriers

    model = twin_model()
    st = model.structures[0]
    road = model.road(st.carried_road)
    (b,) = [b for b in road.cross_section.barriers if b.side == "right"][:1]
    mid = 0.5 * (st.s_start + st.s_end)
    on = dataclasses.replace(b, id="on", kind="jersey", s0=mid - 5.0, s1=mid + 5.0)
    off = dataclasses.replace(b, id="off", kind="guardrail", s0=st.s_end + 20.0, s1=st.s_end + 40.0)
    _restored_barriers([on, off], st)
    assert on.kind == "parapet" and "FR-CR-3:parapet_on_restored_deck" in on.prov.flags
    assert off.kind == "guardrail"


def _line_fit(road):
    from types import SimpleNamespace

    from roader.conflate.polyline import Polyline

    return SimpleNamespace(road=road, line=Polyline.from_alignment(road.alignment))


def test_d194_a_road_crossing_under_the_deck_blocks_its_piers_though_no_crossing_names_it():
    """A road passing under the deck with no crossing record keeps the piers off its pavement and
    clear zone; one running along beneath the deck over a span is left to straddle bents (D-194, D-197, FR-ST-3)."""
    import dataclasses

    from roader.structures.infer import beside_footprints
    from tests.pipeline import scenes as S

    scene = S.viaduct_over_frontage(inset=-1.0)
    eb, fr = scene.road("eb"), scene.road("fr")
    (st,) = [s for s in scene.model.structures if s.carried_road == eb.id]
    across = (-(S.FREEWAY_HALF + S.OVERHANG), S.FREEWAY_HALF + S.OVERHANG)
    deck = _line_fit(eb)

    def zones(road, clearance=0.0):
        return beside_footprints(deck, [_line_fit(road)], st.s_start, st.s_end, clearance, 0.0, across, along_m=30.0)

    assert zones(fr) == []  # 80 m along beneath the deck: D-197's
    stub = S.viaduct_over_frontage(inset=-1.0, length=20.0).road("fr")
    x0 = eb.alignment.project(-10.0, -S.MEDIAN_HALF)[0]
    (iv,) = zones(stub)
    assert iv == pytest.approx((x0, x0 + 20.0), abs=1.0)
    h = math.radians(60.0)
    under = S._road("ang", "ramp", "motorway_link", S._straight(-30.0 * math.cos(h), -9.0 - 30.0 * math.sin(h), h, 60.0), S._flat(60.0), S._section(S.RAMP_HALF, S.RAMP_HALF, 1), oneway=True, lanes=1)
    (ang,) = zones(under)
    xc = eb.alignment.project(0.0, -9.0)[0]
    assert ang[0] < xc < ang[1] and ang[1] - ang[0] < 30.0
    (wide,) = zones(under, clearance=3.0)
    assert wide[0] < ang[0] - 2.0 and wide[1] > ang[1] + 2.0
    level = dataclasses.replace(stub, profile=S._flat(stub.length, eb.profile.z(iv[0]) - 1.0))
    assert zones(level) == []  # level with the deck: not under it


def test_d185_restored_run_has_no_abutment_at_the_open_joint_off_the_parent_deck():
    """The ramp is elevated where it leaves the parent's deck: an open joint, as at an open end (D-167)."""
    from roader.structures.infer import open_joint

    model = twin_model()
    st = model.structures[0]
    a1, a2 = (sp for sp in st.supports if sp.kind == "abutment")
    flags = open_joint(st, st.s_start)
    assert a1 not in st.supports and a2 in st.supports
    assert [f.code for f in flags] == ["FR-CR-3:open_joint"]
    assert open_joint(st, 0.5 * (st.s_start + st.s_end)) == []


def test_d213_restored_run_starts_off_every_deck_at_its_level_and_rides_a_neighbouring_one(monkeypatch):
    """Bellevue links 557619991, 30615043: restored where they left link 454826562's deck while still
    on link 428073561's at the same level, their own decks overlapped that one (D-213, AC-H1)."""
    import tests.pipeline.twin_scene as scene

    monkeypatch.setattr(scene, "RAMP_SEAM_BEFORE_END", 45.0)
    monkeypatch.setattr(scene, "RAMP_TURN", 0.3)  # off the west deck's inner side, onto the east deck
    model = scene.twin_model(ramp=True)
    roads = {r.id: r for r in model.roads}
    west, east = model.structures
    ramp = model.roads[-1]
    extents = [StructureExtent(st.carried_road, st.s_start, st.s_end, "class17", None, (st.s_start, st.s_end)) for st in (west, east)]
    extents.append(StructureExtent(ramp.id, 0.0, 56.0, "class17_only", None, (0.0, 56.0)))  # within SHARED_OVERRUN_M of the west deck end
    _kept, shares, _flags = absorb_diverging(extents, model.links, roads)
    barriers = {r.id: list(r.cross_section.barriers) for r in model.roads}
    restored: list = []
    attach_shared(model.structures, shares, roads, barriers, model.crossings, restored)
    (on_west,) = west.shared
    (on_east,) = east.shared
    assert on_east.road_id == ramp.id and on_east.s_start == pytest.approx(on_west.s_end)
    upper = model.road(east.carried_road)
    t = math.tan(east.supports[0].skew_rad)
    for u in (RAMP_HALF + 0.45, -RAMP_HALF - 0.45):
        s, v = upper.alignment.project(*ramp.alignment.offset_point(on_east.s_end, u))
        assert s - t * v <= east.s_start + 1e-3  # past the east deck's skewed end
    ((run, joint),) = restored
    assert joint == pytest.approx(on_east.s_end) and run.s_start == pytest.approx(on_east.s_end) and run.s_end == pytest.approx(56.0)


def _restored_beside(monkeypatch, gap: float, dz: float = 0.0, from_s: float = 35.0, length: float = 60.0):
    """The D-185 run of the twin scene's ramp (to s=56), with a road on the ground beside its right
    pavement edge ``gap`` m off, ``dz`` m below the ramp, over ramp stations ``from_s`` to ``from_s + length``."""
    import tests.pipeline.twin_scene as scene
    from roader.rules import RuleBook

    monkeypatch.setattr(scene, "RAMP_SEAM_BEFORE_END", 45.0)
    monkeypatch.setattr(scene, "RAMP_TURN", -0.3)
    model = scene.twin_model(ramp=True)
    west = model.structures[0]
    ramp = model.roads[-1]
    half = 3.0
    x0, y0 = ramp.alignment.offset_point(from_s, -(RAMP_HALF + gap + half))
    heading = ramp.alignment.evaluate(from_s)[2]
    z = ramp.profile.z(from_s) - dz
    g = ramp.profile.grade(from_s)
    profile = scene.Profile([scene.VerticalElement(0.0, length, z, g, g, scene.TRUTH)])
    ground = scene._road("ground", x0, y0, heading, length, profile, half, "ramp", "motorway_link")
    model.roads.append(ground)
    roads = {r.id: r for r in model.roads}
    extents = [
        StructureExtent(west.carried_road, west.s_start, west.s_end, "class17", None, (west.s_start, west.s_end)),
        StructureExtent(ramp.id, 0.0, 56.0, "class17_only", None, (0.0, 56.0)),
    ]
    _kept, shares, _flags = absorb_diverging(extents, model.links, roads)
    barriers = {r.id: list(r.cross_section.barriers) for r in model.roads}
    restored: list = []
    flags = attach_shared(model.structures, shares, roads, barriers, model.crossings, restored, RuleBook.load())
    return west, ramp, ground, restored, flags


def test_d214_restored_run_stays_on_the_ground_beside_a_ground_road_inside_its_deck_reach(monkeypatch):
    """A ramp restored as its own deck (D-185) beside a ramp on the ground at its level, 0.1-3.5 m apart:
    the restored overhang, parapet and pier cap stood in the other's pavement (AC-H1, FR-CR-3). Where a road
    on the ground at its level is closer than the deck's reach, the run is not restored (D-214)."""
    *_, alone, _f = _restored_beside(monkeypatch, gap=40.0)
    ((whole, joint),) = alone
    assert whole.s_end == pytest.approx(56.0) and whole.s_start < 30.0

    # The deck's reach past the pavement: the parapet base (0.45 m) and the 0.05 m the rules put an unmeasured edge past it.
    _w, ramp, ground, restored, flags = _restored_beside(monkeypatch, gap=0.3)
    ((run, at),) = restored
    assert at == pytest.approx(joint) and run.s_start == pytest.approx(whole.s_start)
    assert run.s_end == pytest.approx(35.0, abs=1.0)  # on the ground from where the other road begins beside it
    assert any(f.code == "FR-CR-3:beside_ground_road" and f.element_id == ramp.id and ground.id in f.message for f in flags)

    for far in ({"gap": 1.0}, {"gap": 0.3, "dz": 3.0}):  # beyond the deck's reach; below its level
        *_, kept, _f = _restored_beside(monkeypatch, **far)
        ((run, _at),) = kept
        assert run.s_end == pytest.approx(56.0), far

    # Beside it over s=35-45 only: the rest on both sides is restored, the far piece with no open joint.
    *_, split, _f = _restored_beside(monkeypatch, gap=0.3, length=10.0)
    (near, a1), (far, a2) = sorted(split, key=lambda x: x[0].s_start)
    assert a1 == pytest.approx(joint) and near.s_start == pytest.approx(whole.s_start) and near.s_end == pytest.approx(35.0, abs=1.0)
    assert a2 is None and far.s_start == pytest.approx(45.0, abs=1.0) and far.s_end == pytest.approx(56.0)


def test_d185_ramp_leaving_sideways_at_its_run_end_restores_nothing(monkeypatch):
    *_, restored, _flags = _leaving_inside_its_run(monkeypatch, 17.0)
    assert restored == []


def test_fr_cr_3_ramp_leaving_its_own_deck_beyond_the_parent_is_kept():
    model = twin_model(ramp=True)
    roads = {r.id: r for r in model.roads}
    west = model.structures[0]
    ramp = model.roads[-1]
    extents = [
        StructureExtent(west.carried_road, west.s_start, west.s_end, "class17", None, None),
        StructureExtent(ramp.id, 0.0, 60.0, "class17_only", None, None),  # its own deck runs on 45 m past the parent's end
    ]
    kept, shares, flags = absorb_diverging(extents, model.links, roads)
    assert len(kept) == 2 and not shares
    assert any(f.code == "FR-CR-3:diverges_on_deck" for f in flags)


# ---------------------------------------------------------------- observed piers (FR-ST-3 first priority)


def _pier_scene(t: float, rng) -> SimpleNamespace:
    """Returns below a deck at stations 100..180: a median column at 140 seen on the deck edge,
    trucks on the lower lanes, a shrub at the ground, a stray return pair, and the deck top itself."""
    s, u, drop, on_lower = [], [], [], []

    def add(ss, uu, dd, lower=False):
        s.extend(ss); u.extend(uu); drop.extend(dd); on_lower.extend([lower] * len(ss))

    k = 7
    uu = rng.uniform(-8.6, -8.2, k)
    add(140.0 + t * uu + rng.normal(0, 0.15, k), uu, rng.uniform(1.8, 4.4, k))  # column
    uu = rng.uniform(-8, 8, 60)
    add(120.0 + t * uu + rng.uniform(0, 4, 60), uu, rng.uniform(3.5, 4.5, 60), lower=True)  # truck
    uu = rng.uniform(-8.6, -8.0, 8)
    add(160.0 + t * uu + rng.normal(0, 0.3, 8), uu, rng.uniform(6.3, 6.7, 8))  # shrub 0.4 m tall
    add([150.0, 150.2], [-8.4, -8.3], [2.5, 2.6])  # two stray returns
    return SimpleNamespace(s=np.array(s), u=np.array(u), drop=np.array(drop), on_lower=np.array(on_lower), ground_drop=7.0)


@pytest.mark.parametrize("skew", [0.0, 0.5])
def test_fr_st_3_observed_pier_from_returns_under_the_deck(skew):
    t = math.tan(skew)
    sc = _pier_scene(t, np.random.default_rng(3))
    piers = observed_piers(sc.s, sc.u, sc.drop, sc.on_lower, sc.ground_drop, (100.0, 180.0), t)
    assert [round(p.station) for p in piers] == [140]
    assert piers[0].n_returns == 7 and piers[0].top_drop_m < 2.0


def test_fr_st_3_no_pier_from_returns_near_the_abutments():
    sc = _pier_scene(0.0, np.random.default_rng(3))
    assert observed_piers(sc.s, sc.u, sc.drop, sc.on_lower, sc.ground_drop, (137.0, 200.0), 0.0) == []


def test_fr_st_3_returns_8_m_from_an_abutment_are_the_spill_slope_not_a_pier():
    sc = _pier_scene(0.0, np.random.default_rng(3))
    assert observed_piers(sc.s, sc.u, sc.drop, sc.on_lower, sc.ground_drop, (132.0, 200.0), 0.0) == []


# ---------------------------------------------------------------- D-031: class 17 ends win


def _deck_road(length: float = 300.0):
    from roader.model.geometry import Profile, VerticalElement
    from roader.model.provenance import Provenance
    from tests.pipeline.twin_scene import _road

    flat = Profile([VerticalElement(0.0, length, 110.0, 0.0, 0.0, Provenance(Source.MEASURED, 1.0))])
    return _road("deck", 0.0, 0.0, 0.0, length, flat, 6.0, "mainline", "motorway")


def _deck_fit(road, deck: tuple[float, float], left_drop: tuple[float, float], right_drop: tuple[float, float] | None):
    """Surface returns along a flat road; class 17 on it over ``deck``; ground 6 m down beside each
    edge over the drop runs, flush elsewhere; no returns beside the right edge when it is None."""
    rng = np.random.default_rng(5)
    s = np.arange(0.0, road.length, 0.25)
    pts_s, pts_u, pts_z, cls = [], [], [], []
    for u in np.arange(-6.0, 6.0, 0.5):
        pts_s.append(s); pts_u.append(np.full(s.size, u)); pts_z.append(np.full(s.size, 110.0) + rng.normal(0, 0.01, s.size))
        cls.append(np.where((s >= deck[0]) & (s <= deck[1]), 17, 2))
    for sign, run in ((1.0, left_drop), (-1.0, right_drop)):
        if run is None:
            continue
        for d in np.arange(1.6, 4.0, 0.4):
            z = np.where((s >= run[0]) & (s <= run[1]), 104.0, 110.0)
            pts_s.append(s); pts_u.append(np.full(s.size, sign * (6.0 + d))); pts_z.append(z); cls.append(np.full(s.size, 2))
    s, u, z, c = (np.concatenate(v) for v in (pts_s, pts_u, pts_z, cls))
    fit = SimpleNamespace(road=road, points=SimpleNamespace(s=s, u=u, z=z, index=np.arange(s.size)))
    return fit, SimpleNamespace(classification=c.astype(np.uint8))


def test_d031_class17_ends_win_over_a_sheet_break_more_than_5_m_off():
    road = _deck_road()
    fit, ev = _deck_fit(road, (100.0, 180.0), (92.0, 188.0), (92.0, 188.0))  # wingwalls: 8 m long each end
    (e,) = find_extents(fit, ev)
    assert e.method == "class17"
    assert e.s_start == pytest.approx(100.0, abs=0.5) and e.s_end == pytest.approx(180.0, abs=0.5)
    assert e.geom[0] == pytest.approx(92.0, abs=1.5)


def test_d031_class17_ends_win_when_the_side_drop_is_one_sided():
    road = _deck_road()
    fit, ev = _deck_fit(road, (100.0, 180.0), (108.0, 172.0), None)
    (e,) = find_extents(fit, ev)
    assert e.method == "class17" and e.one_sided
    assert e.s_start == pytest.approx(100.0, abs=0.5) and e.s_end == pytest.approx(180.0, abs=0.5)


# ---------------------------------------------------------------- one parapet per deck side


def test_fr_st_5_partly_observed_parapet_is_extended_not_doubled():
    import dataclasses

    from roader.rules import RuleBook
    from roader.structures.infer import parapet_fill

    model = twin_model()
    st = model.structures[0]
    road = model.road(st.carried_road)
    seen = dataclasses.replace(road.cross_section.barriers[0], id="br_seen", s0=st.s_start + 20.0, s1=st.s_start + 30.0, offset_m=HALF + 0.1, height_m=0.8, prov=dataclasses.replace(road.cross_section.barriers[0].prov, source=Source.MEASURED))
    existing = [seen]
    filled = parapet_fill(road, st, existing, RuleBook.load())
    left = [b for b in existing + filled if b.side == seen.side]
    assert len(left) == 1
    (b,) = left
    assert (b.s0, b.s1) == (st.s_start, st.s_end) and b.offset_m == pytest.approx(HALF + 0.1) and b.height_m == 0.8
    assert any(f.startswith("FR-ST-5:parapet_extended_from:br_seen") for f in b.prov.flags)


def test_fr_st_3_layout_gap_is_between_merged_clear_zones():
    """A ramp beside a mainline under the deck (Washington Street): its clear zone lies inside the
    mainline's, so the only gap is past the mainline's zone, not past the ramp's (FR-ST-3 layout rule)."""
    from roader.structures.infer import _merged

    assert _merged([(589.5, 611.1), (591.9, 602.5), (612.6, 634.5)]) == [(589.5, 611.1), (612.6, 634.5)]


# ---------------------------------------------------------------- FR-SG-2 on skewed decks


def test_fr_sg_2_skewed_deck_with_a_superelevation_transition_stays_within_chord_tolerance():
    """On a skewed deck a station line runs along s as it crosses the road, so a cross-slope
    rate bends it: z'' = 2 tan(skew) dslope/ds. Its chord across the deck must stay within 1 cm,
    or rays stopping 1 cm under the soffit hit the deck (AC-H3, D-019)."""
    from roader.model.geometry import Knot, Piecewise
    from roader.model.provenance import Provenance

    model = twin_model()
    model.structures = model.structures[:1]
    st = model.structures[0]
    road = model.road(st.carried_road)
    model.crossings = [c for c in model.crossings if c.upper_road == road.id]
    p = Provenance(Source.MEASURED, 1.0)
    mid = 0.5 * (st.s_start + st.s_end)
    road.cross_section.slope_left = Piecewise([Knot(mid - 12.0, 0.08, p), Knot(mid + 12.0, -0.02, p)])
    meshes = generate(model)
    deck = _deck(meshes, st)
    worst = 0.0
    for f in deck.faces:
        tri = deck.vertices[f]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if n[2] > -1e-9:
            continue  # soffit faces only
        for w in ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):
            q = np.dot(w, tri)
            s, u = road.alignment.project(float(q[0]), float(q[1]))
            worst = max(worst, road.surface_z(s, u) - st.deck.depth_m - float(q[2]))
    assert worst <= 0.01
    assert check_voids(model, meshes).passed


def test_fr_st_3_observed_pier_moves_into_the_median_not_onto_a_lane():
    from roader.structures.infer import clear_of_lanes

    lanes = [(508.0, 530.5), (532.6, 554.0)]  # a 2.1 m median between two lower carriageways
    assert clear_of_lanes(531.98, lanes, 1.5) == pytest.approx(531.55)  # median centre
    assert clear_of_lanes(506.0, lanes, 1.5) == 506.0  # beyond the shoulder already
    assert clear_of_lanes(507.6, lanes, 1.5) == pytest.approx(507.25)  # just off the outer edge
    assert clear_of_lanes(520.0, lanes, 1.5) is None  # mid-lane: not a pier
    assert clear_of_lanes(531.5, [(508.0, 531.0), (532.0, 554.0)], 1.5) is None  # median narrower than the column


def _fit_of(road):
    from roader.conflate.polyline import Polyline

    xy = np.array([road.alignment.offset_point(float(s), 0.0) for s in np.arange(0.0, road.length + 0.25, 0.5)])
    return SimpleNamespace(road=road, line=Polyline(xy))


def test_fr_st_3_lower_pavement_measured_along_the_whole_support_line():
    """A lower road almost parallel to the support line (Woburn I-95 under the skewed I-93 decks):
    a pier line just off its edge at the carried centerline runs onto it at the deck edges."""
    from roader.model.geometry import Profile, VerticalElement
    from roader.model.provenance import Provenance
    from roader.structures.infer import _footprint_on
    from tests.pipeline.twin_scene import _road

    flat = Profile([VerticalElement(0.0, 200.0, 110.0, 0.0, 0.0, Provenance(Source.MEASURED, 1.0))])
    upper = _road("deck", 0.0, 0.0, 0.0, 200.0, flat, 13.0, "mainline", "motorway")
    t = math.tan(0.55)
    heading = math.atan2(1.0, t) + 0.05  # 0.05 rad off the support line
    x0, y0 = 100.0 - 80.0 * math.cos(heading), -80.0 * math.sin(heading)
    lower = _road("under", x0, y0, heading, 160.0, flat, 5.0, "mainline", "motorway")
    c = SimpleNamespace(lower_s=80.0, upper_s=100.0, skew_rad=0.55)
    across = (-13.5, 13.5)
    a0, b0 = _footprint_on(_fit_of(upper), _fit_of(lower), c, 0.0)
    a, b = _footprint_on(_fit_of(upper), _fit_of(lower), c, 0.0, t=t, across=across)
    assert a < a0 - 0.3 and b > b0 + 0.3
    for q in (a - 0.05, b + 0.05):  # a support line just outside the interval clears the pavement everywhere
        for u in np.linspace(*across, 28):
            _s, u_l = lower.alignment.project(*upper.alignment.offset_point(q + t * u, float(u)))
            assert abs(u_l) > 5.0 - 1e-6


def test_deck_prefilter_keeps_every_point_the_projection_would_keep():
    from roader.structures.infer import _near

    model = twin_model()
    fit = _fit_of(model.road(model.structures[0].carried_road))
    xy = np.random.default_rng(7).uniform(-400.0, 400.0, (20000, 2))
    s, _u, ok = fit.line.project(xy, max_dist=30.0)
    want = set(np.flatnonzero(ok & (s >= 40.0) & (s <= 90.0)).tolist())
    assert want and want <= set(_near(fit, xy, 40.0, 90.0, 30.0).tolist())


def test_vectorized_surface_matches_the_road_surface():
    from roader.structures.infer import _surface

    road = twin_model().roads[0]
    s = np.linspace(-20.0, road.length + 20.0, 401)
    u = np.linspace(-8.0, 8.0, 401)
    want = [road.surface_z(float(a), float(b)) for a, b in zip(s, u, strict=True)]
    assert np.allclose(_surface(road, s, u), want, atol=1e-9)


def test_fr_cr_3_ramp_without_a_run_of_its_own_still_shares_the_deck():
    """A loop leaving 9 m before the deck end has too short a deck-class run for a structure;
    its first metres still ride the parent's deck (Woburn NE loop off I-93 northbound)."""
    model = twin_model(ramp=True)
    roads = {r.id: r for r in model.roads}
    west = model.structures[0]
    extents = [StructureExtent(west.carried_road, west.s_start, west.s_end, "class17", None, None)]
    kept, shares, _flags = absorb_diverging(extents, model.links, roads)
    assert len(kept) == 1 and [s.road_id for s in shares] == [model.roads[-1].id]


def test_fr_st_4_support_skew_follows_the_crossing_up_to_the_cap():
    from roader.structures.infer import MAX_SUPPORT_SKEW_RAD, support_skew

    assert support_skew([0.4, 0.6]) == (pytest.approx(0.5), [])
    skew, flags = support_skew([-math.radians(78.7)])  # Dallas ramp nearly parallel to the road below
    assert skew == pytest.approx(-MAX_SUPPORT_SKEW_RAD) and flags == ["FR-ST-4:skew_capped_from_-78.7deg"]
    assert support_skew([]) == (0.0, [])


def test_fr_sg_2_skew_field_is_sweepable_and_only_rounds_supports_toward_square():
    import itertools

    from roader.solids.stations import SkewKnot, _sweepable, skew_at

    rate = 0.01
    # Deck 2-60 m on a 100 m road, abutment at the road start; piers at 30 m (+1.0) and 40 m (-1.0); one mild pier.
    knots = [SkewKnot(2.0, 0.5, False), SkewKnot(30.0, 1.0, False), SkewKnot(40.0, -1.0, False), SkewKnot(50.0, 0.05, False), SkewKnot(60.0, 0.5, False), SkewKnot(90.0, 0.0, True)]
    half = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    out = _sweepable(knots, half, rate, 100.0)
    assert skew_at(out, 0.0) == 0.0 and skew_at(out, 100.0) == 0.0  # a station line at a road end stays on the road
    for a, b in itertools.pairwise(out):
        assert abs(b.t - a.t) <= rate * (b.s - a.s) + 1e-12
    for k, h in zip(knots, half, strict=True):
        v = skew_at(out, k.s)
        assert v * k.t >= 0.0 and abs(v) <= abs(k.t) + 1e-12  # never past square, never steeper
        if h:
            assert skew_at(out, k.s - h) == skew_at(out, k.s + h) == v  # a cap is one support line
    feasible = [SkewKnot(10.0, 0.0, True), SkewKnot(40.0, 0.2, False), SkewKnot(60.0, 0.2, False), SkewKnot(90.0, 0.0, True)]
    assert [(k.s, k.t) for k in _sweepable(feasible, [0.0] * 4, rate, 100.0)][1:-1] == [(k.s, k.t) for k in feasible]


def test_fr_st_3_long_span_over_merged_clear_zones_takes_piers_in_gores_off_the_pavements():
    from roader.rules import RuleBook
    from roader.structures.infer import _even_piers

    rules = RuleBook.load()
    # A 300 m stack deck whose crossed roads' clear zones merge into one 20-280 m zone;
    # their pavements leave gores at 100-120 and 180-200 m.
    extent = StructureExtent("rd", 0.0, 300.0, "class17", None, None)
    zones = [(20.0, 280.0)]
    pavements = [(25.0, 100.0), (120.0, 180.0), (200.0, 275.0)]
    piers, even, in_zone = _even_piers(extent, [], zones, 2.0, rules, "*", pavements)
    spans = np.diff([0.0, *piers, 300.0])
    assert in_zone and in_zone <= set(piers) and even >= in_zone
    assert all(not (a - 1.0 < p < b + 1.0) for p in piers for a, b in pavements)  # never on a lower pavement
    assert spans.max() < 120.0
    # Clear zones with room between them: no pier goes inside one.
    _piers2, _even2, in_zone2 = _even_piers(extent, [], [(20.0, 100.0), (180.0, 280.0)], 2.0, rules, "*", [(25.0, 95.0), (185.0, 275.0)])
    assert not in_zone2


def test_fr_st_5_rule_depth_leaves_the_vertical_clearance_over_every_road_spanned():
    from roader.structures.infer import clearance_limited_depth

    # A long stack span gives a 11.8 m rule depth; roads pass 8.4 and 16.9 m below the deck.
    depth, flag = clearance_limited_depth(11.8, [(8.4, 4.877), (16.9, 4.877), (0.0, 4.877)], 0.2)
    assert depth == pytest.approx(8.4 - 4.877) and flag == "FR-ST-5:depth_limited_by_clearance:8.40m_below"
    assert clearance_limited_depth(1.5, [(8.4, 4.877)], 0.2) == (1.5, None)  # already clear
    assert clearance_limited_depth(2.0, [(3.0, 4.877), (0.02, 4.3)], 0.2) == (2.0, None)  # no room under it: not a road it spans


def test_fr_oc_3_cap_bottom_is_the_lowest_soffit_under_any_skew_the_solids_may_draw():
    from roader.complete.terrain import cap_bottom, cap_lines

    xs = SimpleNamespace(width_left=lambda s: 5.0, width_right=lambda s: 5.0)
    road = SimpleNamespace(cross_section=xs, surface_z=lambda s, u: 100.0 + 0.05 * s + 0.06 * u)
    deck = SimpleNamespace(depth_m=2.0, overhang_m=1.0)
    st = SimpleNamespace(deck=deck)
    sp = SimpleNamespace(station=50.0, skew_rad=math.radians(60.0), cap_depth_m=1.2, cap_width_m=3.0)
    t = math.tan(sp.skew_rad)
    # Lowest corner: the right deck edge (u = -6 m), where the skewed line reaches back to s = 50 - 6 t.
    assert cap_bottom(road, st, sp) == pytest.approx(100.0 + 0.05 * (50.0 - 6.0 * t) - 0.36 - 3.2)
    ss, uu = cap_lines(road, st, sp)
    assert uu.min() == pytest.approx(-6.0) and uu.max() == pytest.approx(6.0)
    assert ss.min() == pytest.approx(50.0 - 6.0 * t) and ss.max() == pytest.approx(50.0 + 6.0 * t)
    assert np.all((ss - 50.0) * uu >= -1e-9) and np.all(np.abs(ss - 50.0) <= t * np.abs(uu) + 1e-9)  # between square and t
    assert np.any(np.isclose(ss, 50.0) & np.isclose(uu, 6.0))  # square is among the skews drawn


# ---------------------------------------------------------------- straddle bents (D-197)


def _viaduct_over_a_street_along(street_half: float = 5.0):
    """The catalogue viaduct with a street running along under the eastbound deck, its pavement
    under the deck's right 4.5 m (North Claiborne Avenue under the I-10 viaduct, New Orleans)."""
    from tests.pipeline import scenes

    sc = scenes.viaduct(n_streets=1)
    roads = list(sc.model.roads)
    eb = next(r for r in roads if r.name.endswith("eastbound") or "eb" in r.vector_refs[0].feature_id)
    along = scenes.street("along", "Claiborne", 120.0, 0.0, scenes._flat(120.0), centre=(0.0, -scenes.MEDIAN_HALF - 6.0), half=street_half)
    return sc.model, eb, along, roads


def test_d197_a_pier_over_a_road_along_beneath_stands_its_columns_beside_that_road():
    from roader.structures.infer import straddle_columns

    _model, eb, along, roads = _viaduct_over_a_street_along()
    s = eb.alignment.project(40.0, -9.0)[0]
    lowers = [(r, 1.2) for r in [*roads, along] if r is not eb]
    offsets = straddle_columns(eb, lowers, s, 0.0, 1.2, 6.0)
    assert offsets, "a stretch of the support line clear of the street takes columns"
    radius = 0.5 * 1.2 / math.cos(math.pi / 8.0)
    for u in offsets:
        assert -5.5 + radius < u < 5.5 - radius  # under the deck
        for v in (u - radius, u + radius):
            x, y = eb.alignment.offset_point(s, v)
            _sa, ua = along.alignment.project(x, y)
            assert abs(ua) >= 5.0 + 1.2 - 1e-6  # the column face clears the street's pavement by the lateral clearance
    # Where nothing runs along beneath, the pier is an ordinary bent.
    assert straddle_columns(eb, [(r, 1.2) for r in roads if r is not eb], s, 0.0, 1.2, 6.0) is None
    # A street under the whole deck width leaves no stretch: the pier is not placed.
    _m, eb2, wide, roads2 = _viaduct_over_a_street_along(street_half=9.0)
    assert straddle_columns(eb2, [(r, 1.2) for r in [*roads2, wide] if r is not eb2], s, 0.0, 1.2, 6.0) == []


def test_d197_straddle_bent_columns_render_where_the_model_puts_them():
    import dataclasses

    model, eb, _along, _roads = _viaduct_over_a_street_along()
    st = next(x for x in model.structures if x.carried_road == eb.id)
    s = eb.alignment.project(40.0, -9.0)[0]
    pier = dataclasses.replace(
        st.supports[0], id="sp_straddle", station=s, kind="pier", n_columns=1, column_width_m=1.2, cap_depth_m=1.2, cap_width_m=1.5,
        column_offsets_m=[3.0],
    )
    st.supports = sorted([*st.supports, pier], key=lambda sp: sp.station)
    meshes = generate(model)
    cols = [m for m in meshes if m.id.startswith("sp_straddle:pier_column")]
    assert len(cols) == 1
    centre = cols[0].vertices[:, :2].mean(axis=0)
    _s, u = eb.alignment.project(float(centre[0]), float(centre[1]))
    assert u == pytest.approx(3.0, abs=0.05)


def test_d197_straddle_columns_are_laid_out_again_inside_a_deck_cut_by_a_twin_joint():
    """New Orleans r2: straddle bents laid out under the pavement stood outside I-10 SB's deck once a
    twin joint cut it 3.2 m inside its pavement edge, and the road was dropped (FR-EX-1, D-134, D-197)."""
    import dataclasses

    from roader.model.geometry import Knot, Piecewise
    from roader.rules import RuleBook
    from roader.structures import refit_straddles
    from roader.structures.infer import straddle_columns

    model, eb, along, roads = _viaduct_over_a_street_along()
    model.roads.append(along)
    st = next(x for x in model.structures if x.carried_road == eb.id)
    s = eb.alignment.project(40.0, -9.0)[0]
    lowers = [(r, 1.2) for r in [*roads, along] if r is not eb]
    offsets = straddle_columns(eb, lowers, s, 0.0, 1.2, 2.0)
    assert max(offsets) > 2.5  # a column under the deck's left 3 m
    pier = dataclasses.replace(
        st.supports[0], id="sp_straddle", station=s, kind="pier", n_columns=len(offsets), column_width_m=1.2, cap_depth_m=1.2, cap_width_m=1.5,
        column_offsets_m=offsets,
    )
    st.supports = sorted([*st.supports, pier], key=lambda sp: sp.station)
    own = st.deck.overhang_at("left", s)
    st.deck.overhang_left_at = Piecewise([Knot(q, v, st.deck.prov) for q, v in ((s - 20.0, own), (s - 10.0, -3.0), (s + 10.0, -3.0), (s + 20.0, own))])  # a twin joint's cut
    eb.cross_section.barriers = [b for b in eb.cross_section.barriers if b.side == "right"]  # none along the joint
    fits = {
        r.id: SimpleNamespace(road=r, line=SimpleNamespace(xy=np.array([r.alignment.offset_point(q, 0.0) for q in np.arange(0.0, r.length, 2.0)]), seg_len=np.array([2.0])))
        for r in model.roads
    }
    refit_straddles(model.structures, fits, RuleBook.load())
    radius = 0.5 * 1.2 / math.cos(math.pi / 8.0)
    assert pier.column_offsets_m and max(pier.column_offsets_m) <= 5.5 - 3.0 - radius
    assert all(b - a > 2.0 * radius for a, b in zip(pier.column_offsets_m, pier.column_offsets_m[1:], strict=False))
    failures = []
    meshes = generate(model, failures=failures)
    assert not failures, [f.message for f in failures]
    assert any(m.id.startswith("sp_straddle:pier_column") for m in meshes)
