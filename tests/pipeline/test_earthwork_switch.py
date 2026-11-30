"""A fill that switches sides at one station keeps the terrain manifold (FR-SV-2, FR-OC-3, L4, D-176)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import roader.complete.earthwork as E
from roader.model.synthetic import overpass_model
from roader.rules import RuleBook
from roader.solids import generate
from roader.validate.solid import check_solid


def _switching_slopes(monkeypatch, road):
    """Measured kinds: fill on the right for 200 m up to mid-road, on the left for 200 m after it, none
    elsewhere, so the terrain joins around both fills."""
    mid = 0.5 * road.length

    def stations(_fit, side, _skip):
        st = np.arange(0.5 * E.STEP_M, road.length, E.STEP_M)
        fill = ((st > mid - 200.0) & (st < mid)) if side == "right" else ((st > mid) & (st < mid + 200.0))
        kinds = ["fill" if f else "none" for f in fill]
        ratios = np.where(fill, 4.0, 0.0)
        return st, kinds, ratios, np.full(len(st), 50, dtype=np.int64)

    monkeypatch.setattr(E, "_station_slopes", stations)
    return E.side_slopes(SimpleNamespace(road=road), [], RuleBook.load())


def test_d176_the_ending_fill_is_carried_one_step_past_the_switch(monkeypatch):
    model = overpass_model()
    road = model.roads[0]
    slopes = _switching_slopes(monkeypatch, road)
    fills = {ss.side: ss for ss in slopes if ss.kind == "fill"}
    mid = 0.5 * road.length
    assert fills["right"].s1 == mid + E.STEP_M
    assert fills["left"].s0 == mid
    assert E.CARRY_FLAG in fills["right"].prov.flags
    after = [ss for ss in slopes if ss.side == "right" and ss.kind == "none" and ss.s0 >= mid]
    assert [ss.s0 for ss in after] == [mid + E.STEP_M]


def test_d176_terrain_beside_a_side_switch_is_manifold(monkeypatch):
    """Wright Co I-94 WB: the right fill ended at s=430 where the left fill began; the two
    footprints touched at one centre-line vertex and the terrain met there in a bow-tie."""
    model = overpass_model()
    road = next(r for r in model.roads if not any(st.carried_road == r.id for st in model.structures))
    slopes = _switching_slopes(monkeypatch, road)
    # The road alone: its twin's fills would cover the terrain beside the switch.
    model.roads, model.structures, model.crossings, model.links = [road], [], [], []
    model.side_slopes = slopes
    terrain = [m for m in generate(model) if m.part == "terrain"]
    assert terrain
    problems = [v.message for m in terrain for v in check_solid(m) if v.req == "FR-SV-2"]
    assert not problems, problems
