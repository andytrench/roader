"""A deck end pushed past a continue-linked road end carries on onto the continuing road (FR-ST-3, FR-VC-4, FR-CR-3, D-166, D-170, D-174, D-177).

Henderson: OpenStreetMap splits Arroyo Grande Boulevard into North and South at its bridge
over I-215, the joint just inside I-215 westbound's lateral clearance. D-170 pushed the
North deck's start past its road start; D-174 stopped it there and the squared abutment
stood on I-215's pavement edge (AC-H1). The deck now carries on onto South Arroyo Grande
Boulevard until its abutment block clears the crossed pavement; the joint has no abutment.
"""

from __future__ import annotations

import math
import os

import pytest

from roader.model.geometry import Profile, VerticalElement
from roader.solids.stations import STATION_MERGE_M
from roader.structures.infer import OPEN_END_M
from tests.pipeline import scenes as S

SKEW = 0.17
LENGTH = 400.0
JOINT_Y = 2.0  # in the median, inside the second twin's clearance footprint (pavement edge at MEDIAN_HALF - FREEWAY_HALF)


def _slice(profile: Profile, a: float, b: float) -> Profile:
    els = []
    for e in profile.elements:
        t0, t1 = max(a, e.s0) - e.s0, min(b, e.s0 + e.length) - e.s0
        if t1 - t0 <= 1e-9:
            continue

        def grade(t: float, e=e) -> float:
            return e.g0 + (e.g1 - e.g0) * t / e.length

        els.append(VerticalElement(e.s0 + t0 - a, t1 - t0, e.z(t0), grade(t0), grade(t1), S.TRUTH))
    return Profile(els)


def split_overpass() -> S.Scene:
    """``simple_overpass`` with its street split into two named roads at a joint in the median."""
    eb, wb = S.twins(LENGTH, 0.0, "I 99", ("eb", "wb"), (S._flat(LENGTH), S._flat(LENGTH)))
    heading = math.pi / 2.0 + SKEW
    full = S.crest_profile(LENGTH, LENGTH / 2.0, 8.5, LENGTH / 2.0 - 50.0, 160.0, 60.0)
    s_joint = LENGTH / 2.0 + JOINT_Y / math.cos(SKEW)
    d = (math.cos(heading), math.sin(heading))
    south_c = (-(LENGTH / 2.0 - s_joint / 2.0) * d[0], -(LENGTH / 2.0 - s_joint / 2.0) * d[1])
    north_c = ((s_joint / 2.0) * d[0], (s_joint / 2.0) * d[1])
    south = S.street("st_s", "South Main Street", s_joint, heading, _slice(full, 0.0, s_joint), centre=south_c)
    north = S.street("st_n", "North Main Street", LENGTH - s_joint, heading, _slice(full, s_joint, LENGTH), centre=north_c)
    return S.finish("split_overpass", [eb, wb, south, north], params={"skew": SKEW, "joint_y": JOINT_Y})


@pytest.fixture(scope="module")
def outcome():
    return S.run_scene(split_overpass(), val3dity_exe=os.environ.get("VAL3DITY"))


def _halves(model):
    roads = {r.name: r for r in model.roads}
    return roads["South Main Street"], roads["North Main Street"]


def _deck_at(model, road, s):
    return next(st for st in model.structures if st.carried_road == road.id and st.s_start - OPEN_END_M <= s <= st.s_end + OPEN_END_M)


def test_d177_the_deck_carries_on_across_the_joint_without_an_abutment(outcome):
    assert outcome.error is None, outcome.error
    model = outcome.model
    south, north = _halves(model)
    assert any(lk.kind == "continue" and {lk.from_road, lk.to_road} == {south.id, north.id} for lk in model.links)
    s_deck, n_deck = _deck_at(model, south, south.length), _deck_at(model, north, 0.0)
    assert abs(s_deck.s_end - south.length) <= STATION_MERGE_M and abs(n_deck.s_start) <= STATION_MERGE_M
    assert not any(sp.kind == "abutment" and sp.station >= south.length - OPEN_END_M for sp in s_deck.supports)
    assert not any(sp.kind == "abutment" and sp.station <= OPEN_END_M for sp in n_deck.supports)
    continued = {f.element_id for f in model.flags if f.code == "FR-VC-4:continued"}
    assert {s_deck.id, n_deck.id} <= continued


def test_d177_no_abutment_stands_on_the_crossed_roads(outcome):
    """AC-H1, FR-ST-3: the squared joint abutment stood on the second twin's pavement and embankment."""
    model = outcome.model
    freeway = {r.id for r in model.roads if r.kind == "mainline"}
    bad = [v.element_id for v in outcome.gates["AC-H1"].violations if "abutment" in v.element_id or any(f in v.element_id for f in freeway)]
    assert not bad, bad
    assert "FR-EX-1" not in outcome.gates or outcome.gates["FR-EX-1"].passed
