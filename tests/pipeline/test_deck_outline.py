"""The deck the solids sweep is the outline of its deck-level returns, per side (FR-XS-5, AC-A3, D-140, D-204).

The overhang is measured per side from the wider of the pavement edge and the outer face
of the parapets on the deck, which is where the solids sweep it from, and the pipeline
no longer widens it for parapets. At Chandler a ramp deck's returns ended at its parapet,
2.8 m past the pavement, yet the deck was swept 3.4 m beyond the parapet's outer face,
under the flyover beside it (AC-H1); twin flyovers took the mean of a side contaminated
by the twin's deck and their true outer sides.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from roader.conflate.polyline import Polyline
from roader.conflate.structures import StructureExtent
from roader.model.geometry import Profile, VerticalElement
from roader.model.provenance import Provenance, Source
from roader.model.schema import Barrier, Crossing
from roader.pipeline import _clip_parapets, _parapets_outside_pavement
from roader.rules import RuleBook
from roader.solids.stations import deck_edge
from roader.structures.infer import infer_structure, parapet_fill
from roader.validate.accuracy import horizontal_accuracy
from tests.pipeline.twin_scene import _road, twin_model

HALF = 4.0
LEFT_REACH = 2.8  # returns past the left pavement edge, out to the parapet's outer face
RIGHT_REACH = 0.8
Z = 110.0


def _fit_of(road):
    xy = np.array([road.alignment.offset_point(float(s), 0.0) for s in np.arange(0.0, road.length + 0.25, 0.5)])
    return SimpleNamespace(road=road, line=Polyline(xy))


@pytest.fixture(scope="module")
def deck():
    m = Provenance(Source.MEASURED, 1.0)
    upper = _road("upper", 0.0, 0.0, 0.0, 400.0, Profile([VerticalElement(0.0, 400.0, Z, 0.0, 0.0, m)]), HALF, "ramp", "motorway_link")
    lower = _road("lower", 200.0, -150.0, math.pi / 2.0, 300.0, Profile([VerticalElement(0.0, 300.0, 100.0, 0.0, 0.0, m)]), 6.0, "crossing_street", "secondary")
    parapet = Barrier("br_seen", "left", 150.0, 250.0, HALF + LEFT_REACH - 0.55, 1.0, 0.55, 0.25, "parapet", m)
    s, u = np.meshgrid(np.arange(150.0, 250.0, 0.3), np.arange(-HALF - RIGHT_REACH, HALF + LEFT_REACH, 0.15))
    xy = np.column_stack([s.ravel(), u.ravel()])
    ev = SimpleNamespace(xyz=np.column_stack([xy, np.array([upper.surface_z(a, b) for a, b in xy])]))
    fits = {upper.id: _fit_of(upper), lower.id: _fit_of(lower)}
    c = Crossing("cx_1", upper.id, 200.0, lower.id, 150.0, 200.0, 0.0, 10.0, 0.0, m)
    rules = RuleBook.load()
    barriers = [parapet]
    st = infer_structure(StructureExtent(upper.id, 150.0, 250.0, "class17", None, None), fits[upper.id], [c], fits, ev, rules, (np.zeros(0),) * 3, barriers).structure
    barriers.extend(parapet_fill(upper, st, barriers, rules))
    _clip_parapets(barriers, [st])
    _parapets_outside_pavement(upper, barriers)
    road = dataclasses.replace(upper, cross_section=dataclasses.replace(upper.cross_section, barriers=barriers))
    return road, st


def test_fr_xs_5_swept_deck_edges_are_the_measured_outline_per_side(deck):
    road, st = deck
    assert deck_edge(road, st, "left", 200.0) == pytest.approx(HALF + LEFT_REACH, abs=0.2)
    assert deck_edge(road, st, "right", 200.0) == pytest.approx(HALF + RIGHT_REACH, abs=0.2)


def test_ac_a3_deck_edge_points_are_compared_with_the_swept_outline():
    """Edge points on the deck as swept, beyond a parapet standing outside the pavement, have no residual."""
    model = twin_model()
    st = model.structures[0]
    road = model.road(st.carried_road)
    assert any(b.offset_m + b.base_width_m > road.cross_section.width_left(0.5 * (st.s_start + st.s_end)) for b in road.cross_section.barriers if b.side == "left")
    edges = []
    for s in np.linspace(st.s_start + 5.0, st.s_end - 5.0, 9):
        x, y = road.alignment.offset_point(float(s), deck_edge(road, st, "left", float(s)))
        edges.append({"x": x, "y": y, "side": "left", "structure_id": st.id})
    result = horizontal_accuracy(model, edges)
    assert result.metrics["rms_m"] < 0.01
