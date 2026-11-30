"""A relaid deck never spans past its road (FR-EX-1, FR-VC-4, FR-ST-3, FR-ST-4, D-166, D-167, D-170, D-171).

Henderson I-215: the D-171 relay re-read the crossed footprint at the held skew with the
deck overhang (D-170) and moved a deck end already clamped to its road's start to s=-0.06,
then -0.15. Nothing clamped it again, so the solids raised "span outside road" and dropped
the road and every junction on it (FR-EX-1). Relaid ends are clamped to the road like the
first layout's (FR-VC-4:clipped); an end cut there by the unit boundary is open (D-167).
"""

from __future__ import annotations

import pytest

from roader.solids.stations import STATION_MERGE_M

REACH_M = 5.0


@pytest.fixture(scope="module")
def relaid(points, vectors, truth):
    import roader.pipeline as P

    real_caps, real_footprint = P._skew_caps, P._crossed_footprint
    state = {"relaid": False, "carried": set()}

    def caps_once(structures, hold):
        if state["relaid"]:
            return real_caps(structures, hold)
        state["relaid"] = True
        state["carried"] = {st.carried_road for st in structures}
        return True

    def footprint(by_id, c, t, rules, overhang=(0.0, 0.0)):
        a, b = real_footprint(by_id, c, t, rules, overhang)
        if state["relaid"]:
            a = min(a, -REACH_M)  # the relaid footprint reaches past the road start
        return a, b

    mp = pytest.MonkeyPatch()
    mp.setattr(P, "_skew_caps", caps_once)
    mp.setattr(P, "_crossed_footprint", footprint)
    try:
        result = P.run_pipeline(points, vectors, truth.frame, truth.unit)
    finally:
        mp.undo()
    assert state["relaid"] and state["carried"]
    return result


def test_d171_relaid_spans_stay_on_their_road(relaid):
    model = relaid.model
    roads = {r.id: r for r in model.roads}
    assert model.structures
    for st in model.structures:
        length = roads[st.carried_road].length
        assert -STATION_MERGE_M <= st.s_start < st.s_end <= length + STATION_MERGE_M, (st.id, st.s_start, st.s_end, length)


def test_d171_a_relaid_end_clamped_at_the_road_is_flagged_clipped(relaid):
    model = relaid.model
    clipped = {f.element_id for f in model.flags if f.code == "FR-VC-4:clipped"}
    at_start = [st for st in model.structures if abs(st.s_start) <= STATION_MERGE_M]
    assert at_start
    assert all(st.id in clipped for st in at_start)


def test_d167_a_relaid_end_on_an_unlinked_road_start_has_no_abutment(relaid):
    from roader.structures.infer import OPEN_END_M

    model = relaid.model
    linked = {(lk.from_road, lk.from_end) for lk in model.links} | {(lk.to_road, lk.to_end) for lk in model.links}
    opened = {f.element_id for f in model.flags if f.code == "FR-ST-3:open_end"}
    checked = [st for st in model.structures if abs(st.s_start) <= STATION_MERGE_M and (st.carried_road, "start") not in linked]
    assert checked
    for st in checked:
        assert st.id in opened
        assert not any(sp.kind == "abutment" and sp.station <= OPEN_END_M for sp in st.supports)


def test_fr_ex_1_the_solids_keep_the_relaid_road(relaid):
    from roader.solids.bodies import PlanVertices, road_bodies
    from roader.solids.terrain import TerrainSampler

    model = relaid.model
    sampler = TerrainSampler(model.terrain)
    for road in model.roads:
        if not any(st.carried_road == road.id for st in model.structures):
            continue
        errors = []
        for tier in (0, 1, 2):
            try:
                road_bodies(model, road, sampler, 0.01, PlanVertices(), tier=tier)
                break
            except Exception as exc:  # noqa: BLE001 - the retry chain of D-161; only a span error fails here
                errors.append(str(exc))
        assert not any("span outside road" in e for e in errors), errors
