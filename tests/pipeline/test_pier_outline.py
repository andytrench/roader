"""Piers are laid out across the deck the solids sweep (FR-ST-3, FR-ST-4, D-099, D-140, D-171).

The solids sweep a deck edge the overhang beyond the pavement edge or the outer face of
the parapets on the deck, whichever is farther out (D-140), and the pipeline widens the
overhang until every parapet stands on the deck. Pier clear zones were found across the
pavement plus the overhang alone, so a parapet standing beyond a wide shoulder left the
swept pier cap reaching past where the lower pavement had been checked. At Chandler the
Loop 202 ramp deck over South Price Road was swept 10.6 m left of a 4.5 m pavement, and
its pier cap, at a support skew held below the crossing's (D-171), stood on South Price
Road under the flyover beside it (AC-H3, FR-AS-1).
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
from roader.pipeline import _clip_parapets, _fit_overhang, _parapets_outside_pavement
from roader.rules import RuleBook
from roader.solids.stations import deck_edge
from roader.structures.infer import infer_structure, parapet_fill
from tests.pipeline.twin_scene import _road

SKEW = 0.6
HALF_UP = 4.5  # carried pavement half width
SHOULDER = 3.0  # measured parapet this far beyond the pavement edge
HALF_LOW = 6.0
HELD_TAN = 0.0


def _fit_of(road):
    xy = np.array([road.alignment.offset_point(float(s), 0.0) for s in np.arange(0.0, road.length + 0.25, 0.5)])
    return SimpleNamespace(road=road, line=Polyline(xy))


@pytest.fixture(scope="module")
def laid_out():
    m = Provenance(Source.MEASURED, 1.0)
    up = Profile([VerticalElement(0.0, 400.0, 110.0, 0.0, 0.0, m)])
    low = Profile([VerticalElement(0.0, 300.0, 100.0, 0.0, 0.0, m)])
    upper = _road("upper", 0.0, 0.0, 0.0, 400.0, up, HALF_UP, "ramp", "motorway_link")
    heading = math.pi / 2.0 + SKEW
    x0, y0 = 200.0 - 150.0 * math.cos(heading), -150.0 * math.sin(heading)
    lower = _road("lower", x0, y0, heading, 300.0, low, HALF_LOW, "crossing_street", "secondary")
    parapet = Barrier("br_seen", "right", 136.0, 264.0, HALF_UP + SHOULDER, 1.0, 0.55, 0.25, "parapet", m)
    fits = {upper.id: _fit_of(upper), lower.id: _fit_of(lower)}
    c = Crossing("cx_1", upper.id, 200.0, lower.id, 150.0, 200.0, 0.0, 10.0, math.remainder(-heading - math.pi / 2.0, math.pi), m)
    extent = StructureExtent(upper.id, 136.0, 264.0, "class17", None, None)
    ev = SimpleNamespace(xyz=np.zeros((0, 3)))
    drop = (np.zeros(0), np.zeros(0), np.zeros(0))
    rules = RuleBook.load()
    barriers = [parapet]
    # Support skew held below the crossing's, as the sweep holds it near a road end (D-171).
    st = infer_structure(extent, fits[upper.id], [c], fits, ev, rules, drop, barriers, hold=lambda s: HELD_TAN).structure
    # The pipeline's barrier steps after inference (roader.pipeline.layout).
    barriers.extend(parapet_fill(upper, st, barriers, rules))
    _fit_overhang(upper, st, barriers)
    _clip_parapets(barriers, [st])
    _parapets_outside_pavement(upper, barriers)
    _fit_overhang(upper, st, barriers)
    road = dataclasses.replace(upper, cross_section=dataclasses.replace(upper.cross_section, barriers=barriers))
    return road, lower, st, rules


def test_fr_st_3_piers_clear_the_lower_pavement_across_the_swept_deck(laid_out):
    road, lower, st, rules = laid_out
    piers = [sp for sp in st.supports if sp.kind == "pier"]
    assert piers and all(abs(math.tan(sp.skew_rad)) == pytest.approx(HELD_TAN) for sp in piers)
    assert deck_edge(road, st, "right", 200.0) > HALF_UP + SHOULDER  # the parapet widened the swept deck
    # Off its clear zone (pavement plus least lateral clearance), unless the layout put it in one.
    least = rules.get("clearance.lateral.support", road_class=lower.road_class).low
    for sp in piers:
        clear = HALF_LOW if "FR-ST-3:in_clear_zone" in sp.prov.flags else HALF_LOW + least
        t = math.tan(sp.skew_rad)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            for u in np.linspace(0.0, sign * deck_edge(road, st, side, sp.station), 12):
                _s, u_low = lower.alignment.project(*road.alignment.offset_point(sp.station + t * u, float(u)))
                assert abs(u_low) >= clear - 0.05, (sp.id, round(float(u), 2), round(u_low, 2))
