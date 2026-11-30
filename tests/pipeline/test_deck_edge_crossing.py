"""A deck edge crossing its pavement edge between overhang knots gets a grid row there (FR-EX-1, FR-SG-2, FR-CR-3, D-134, D-141, D-168).

Henderson North Valle Verde Drive: its SPUI deck (D-168) starts on a twin joint whose edge
stands 0.57 m inside the pavement (D-141); one 1 m knot later the SPUI cover has widened the
overhang to 15 m. The deck edge crossed the pavement edge inside one grid cell, the grid
raised "u-line wl crosses another" and the solids dropped the road and its two junctions.
"""

from __future__ import annotations

import copy

import pytest

from roader.model.geometry import Knot, Piecewise
from roader.solids.bodies import PlanVertices, road_bodies
from tests.pipeline import scenes as S


@pytest.fixture(scope="module")
def scene_model():
    return S.simple_overpass().model


@pytest.mark.parametrize("side", ["left", "right"])
def test_fr_ex_1_a_deck_edge_crossing_its_pavement_edge_between_knots_is_swept(scene_model, side):
    model = copy.deepcopy(scene_model)
    st = next(s for s in model.structures if model_road(model, s.carried_road).kind == "crossing_street")
    road = model_road(model, st.carried_road)
    width = road.cross_section.width_left if side == "left" else road.cross_section.width_right
    a = st.s_start
    cut = -(width(a) - 0.8)  # twin joint: edge 0.8 m off the centre line, inside the pavement
    knots = [Knot(a, cut, st.deck.prov), Knot(a + 1.0, 15.0, st.deck.prov), Knot(st.s_end, 15.0, st.deck.prov)]
    if side == "left":
        st.deck.overhang_left_at = Piecewise(knots)
    else:
        st.deck.overhang_right_at = Piecewise(knots)
    road.cross_section.barriers = [b for b in road.cross_section.barriers if b.side != side]  # a twin joint drops that side's rule parapet
    bodies = road_bodies(model, road, None, 0.01, PlanVertices())
    assert any(b.mesh_id == f"{st.id}:deck" for b in bodies)


def model_road(model, road_id):
    return next(r for r in model.roads if r.id == road_id)
