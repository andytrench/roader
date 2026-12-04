"""A deck edge crossing its pavement edge between overhang knots gets a grid row there (FR-EX-1, FR-SG-2, FR-CR-3, D-134, D-141, D-168).

Henderson North Valle Verde Drive: its SPUI deck (D-168) starts on a twin joint whose edge
stands 0.57 m inside the pavement (D-141); one 1 m knot later the SPUI cover has widened the
overhang to 15 m. The deck edge crossed the pavement edge inside one grid cell, the grid
raised "u-line wl crosses another" and the solids dropped the road and its two junctions.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from roader.complete import seat_supports
from roader.conflate.polyline import Polyline
from roader.model.geometry import Knot, Piecewise
from roader.model.schema import TerrainPatch
from roader.rules import RuleBook
from roader.solids.bodies import PlanVertices, road_bodies
from roader.solids.stations import deck_edge
from tests.pipeline import scenes as S


@pytest.fixture(scope="module")
def scene_model():
    return S.simple_overpass().model


@pytest.mark.parametrize(("side", "cut", "step"), [("left", None, 1.0), ("right", None, 1.0), ("left", -0.3, 0.05), ("right", -0.3, 0.05)])
def test_fr_ex_1_a_deck_edge_crossing_its_pavement_edge_between_knots_is_swept(scene_model, side, cut, step):
    """The last two cases: D-180 widens over a rider within 5 cm, so the edge crosses the pavement edge
    a millimetre past the knot; the crossing row must win the 1 cm merge with the knot's row."""
    model = copy.deepcopy(scene_model)
    st = next(s for s in model.structures if model_road(model, s.carried_road).kind == "crossing_street")
    road = model_road(model, st.carried_road)
    width = road.cross_section.width_left if side == "left" else road.cross_section.width_right
    a = st.s_start + 2.0
    cut = -(width(a) - 0.8) if cut is None else cut  # twin joint: the edge inside the pavement
    knots = [Knot(st.s_start, cut, st.deck.prov), Knot(a, cut, st.deck.prov), Knot(a + step, 15.0, st.deck.prov), Knot(st.s_end, 15.0, st.deck.prov)]
    if side == "left":
        st.deck.overhang_left_at = Piecewise(knots)
    else:
        st.deck.overhang_right_at = Piecewise(knots)
    road.cross_section.barriers = [b for b in road.cross_section.barriers if b.side != side]  # a twin joint drops that side's rule parapet
    bodies = road_bodies(model, road, None, 0.01, PlanVertices())
    assert any(b.mesh_id == f"{st.id}:deck" for b in bodies)


def test_fr_oc_3_a_pier_under_a_deck_widened_over_a_rider_is_seated_under_all_of_it(scene_model):
    """Bellevue st_30b938ab10df: the deck widens over a diverging ramp to a 127 m right edge; the wall
    piers there span it, but their footings were seated on the ground within the carried road's own
    width only, so a pier bottom crossed the terrain and the solids dropped it (FR-EX-1)."""
    model = copy.deepcopy(scene_model)
    st = next(s for s in model.structures if model_road(model, s.carried_road).kind == "crossing_street")
    road = model_road(model, st.carried_road)
    mid = 0.5 * (st.s_start + st.s_end)
    st.supports.append(dataclasses.replace(st.supports[0], id="sp_pier", kind="pier", station=mid, cap_width_m=2.0, prov=copy.deepcopy(st.supports[0].prov)))
    st.deck.overhang_right_at = Piecewise([Knot(st.s_start, 30.0, st.deck.prov), Knot(st.s_end, 30.0, st.deck.prov)])
    line = Polyline.from_alignment(road.alignment)
    xy = line.offset_point(np.array([st.s_start, st.s_end, mid, mid]), np.array([40.0, 40.0, -45.0, -45.0]))
    cell = 2.0
    x0, y0 = xy[:, 0].min() - 10.0, xy[:, 1].min() - 10.0
    nx, ny = int((xy[:, 0].max() + 10.0 - x0) / cell) + 1, int((xy[:, 1].max() + 10.0 - y0) / cell) + 1
    ground, low = 90.0, 85.0
    z = np.full((ny, nx), ground)
    for x, y in line.offset_point(np.full(11, mid), np.linspace(-28.0, -18.0, 11)):
        i, j = round((y - y0) / cell), round((x - x0) / cell)
        z[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2] = low
    model.terrain = TerrainPatch(x0, y0, cell, nx, ny, z.ravel().tolist(), st.deck.prov)
    rules = RuleBook.load()
    seat_supports(model, rules)
    foot, _ = rules.fill("footing.depth")
    pier = next(sp for sp in st.supports if sp.id == "sp_pier")
    assert deck_edge(road, st, "right", mid) > 28.0
    assert pier.footing_z <= low - foot


def model_road(model, road_id):
    return next(r for r in model.roads if r.id == road_id)
