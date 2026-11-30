"""A deck spans every road it crosses: data ends inside a crossed pavement are moved clear (FR-VC-4, FR-ST-3, AC-H3, D-166)."""

from __future__ import annotations

import math

import pytest

from roader.conflate.structures import StructureExtent, cover_crossed_roads
from roader.model.provenance import Provenance, Source
from roader.model.schema import Crossing

OBS = Provenance(Source.MEASURED, 0.9)


def _crossing(s: float, skew: float = 0.0, cid: str = "cx_a") -> Crossing:
    return Crossing(cid, "up", s, "low", 50.0, 0.0, 0.0, 6.0, skew, OBS)


def test_d166_an_end_inside_the_crossed_footprint_moves_clear_and_is_flagged():
    """Columbus I-71: class 17 and the side drop both missed the deck's first 19 m, so the
    abutment stood on East Dublin Granville Road (AC-H1, AC-H3)."""
    e = StructureExtent("up", 606.0, 642.0, "class17", (605.9, 637.9), (606.0, 642.2), one_sided=True)
    seen = []

    def footprint(c, t):
        seen.append((c.id, t))
        return c.upper_s - 9.0, c.upper_s + 9.0

    out, flags = cover_crossed_roads([e], [_crossing(607.0), _crossing(624.5, cid="cx_b")], footprint)
    (got,) = out
    assert (got.s_start, got.s_end) == (598.0, 642.0)
    assert got.method == "class17" and got.class17 == (606.0, 642.2)  # the evidence is kept for AC-A5 and review
    assert [f.code for f in flags] == ["FR-VC-4:span_extended"]
    assert "start 606.0 -> 598.0" in flags[0].message
    assert sorted(seen) == [("cx_a", 0.0), ("cx_b", 0.0)]


def test_d166_ends_already_clear_and_other_roads_are_left_alone():
    e = StructureExtent("up", 590.0, 650.0, "class17", None, (590.0, 650.0))
    rule = StructureExtent("up", 690.0, 715.0, "rule", None, None)
    other = StructureExtent("other", 600.0, 610.0, "sheet_break", (600.0, 610.0), None)
    out, flags = cover_crossed_roads([e, rule, other], [_crossing(607.0), _crossing(702.0, cid="cx_r")], lambda c, t: (c.upper_s - 9.0, c.upper_s + 9.0))
    assert out == [e, rule, other] and flags == []


def test_d171_a_rule_span_is_covered_too():
    """A rule span's footprint is read square on the centerline; a skewed abutment line overruns it (D-171)."""
    rule = StructureExtent("up", 700.0, 705.0, "rule", None, None)
    out, flags = cover_crossed_roads([rule], [_crossing(702.0, cid="cx_r")], lambda c, t: (c.upper_s - 9.0, c.upper_s + 9.0))
    assert (out[0].s_start, out[0].s_end, out[0].method) == (693.0, 711.0, "rule")
    assert [f.code for f in flags] == ["FR-VC-4:span_extended"]


def test_d171_the_footprint_is_read_at_the_skew_held_at_the_nearest_end():
    e = StructureExtent("up", 600.0, 640.0, "class17", None, (600.0, 640.0))
    seen = []
    hold = {"up": lambda s: 0.2 if s < 620.0 else 5.0}
    cover_crossed_roads([e], [_crossing(605.0, 0.9), _crossing(635.0, 0.9, "cx_b")], lambda c, t: (seen.append((c.id, t)), (c.upper_s, c.upper_s))[1], hold)
    assert seen == [("cx_a", pytest.approx(0.2)), ("cx_b", pytest.approx(math.tan(0.9)))]


def test_fr_ex_1_a_moved_end_stops_at_its_road_end_and_is_clipped():
    """Henderson I-215: a relaid footprint (D-170, D-171) moved a deck end to s=-0.15 and the
    solids dropped the road (FR-EX-1). With the road lengths, ends stop at the road (FR-VC-4)."""
    e = StructureExtent("up", 0.0, 36.0, "sheet_break", (0.0, 36.0), None)
    late = StructureExtent("up", 300.0, 335.0, "sheet_break", (300.0, 335.0), None)
    out, flags = cover_crossed_roads([e, late], [_crossing(6.0), _crossing(330.0, cid="cx_b")], lambda c, t: (c.upper_s - 9.0, c.upper_s + 9.0), lengths={"up": 336.0})
    assert [(x.s_start, x.s_end, x.clipped) for x in out] == [(0.0, 36.0, True), (300.0, 336.0, True)]
    assert [f.code for f in flags] == ["FR-VC-4:span_extended"]
    assert "end 335.0 -> 336.0" in flags[0].message and "stopped at the road end" in flags[0].message


FOOT = lambda c, t: (c.upper_s - 9.0, c.upper_s + 9.0)
LENGTHS = {"up": 336.0, "down": 400.0}


def test_d177_the_part_cut_off_at_a_continue_joint_carries_on_onto_the_next_road():
    """Henderson: the North Arroyo Grande deck was stopped at its road start (D-174); the
    bridge carries on onto South Arroyo Grande Boulevard (FR-VC-4, FR-ST-3)."""
    e = StructureExtent("up", 0.0, 36.0, "sheet_break", (0.0, 36.0), None)
    joined_end = {("up", "start"): ("down", "end", 400.0)}
    out, _ = cover_crossed_roads([e], [_crossing(6.0)], FOOT, lengths=LENGTHS, continues=joined_end, min_continued=1.5)
    assert [(x.road_id, x.s_start, x.s_end, x.method) for x in out] == [("up", 0.0, 36.0, "sheet_break"), ("down", 397.0, 400.0, "rule")]
    joined_start = {("up", "start"): ("down", "start", 0.0)}
    out, _ = cover_crossed_roads([e], [_crossing(6.0)], FOOT, lengths=LENGTHS, continues=joined_start, min_continued=1.5)
    assert (out[1].road_id, out[1].s_start, out[1].s_end) == ("down", 0.0, 3.0)


def test_d177_a_carried_on_deck_holds_its_abutment():
    """The continued deck is at least an abutment thick, so its block stays on it (FR-ST-3)."""
    e = StructureExtent("up", 0.0, 36.0, "sheet_break", (0.0, 36.0), None)
    out, _ = cover_crossed_roads([e], [_crossing(8.0)], FOOT, lengths=LENGTHS, continues={("up", "start"): ("down", "end", 400.0)}, min_continued=1.5)
    assert (out[1].s_start, out[1].s_end) == (398.5, 400.0)


def test_d177_a_deck_already_at_the_joint_is_widened_once_not_duplicated():
    e = StructureExtent("up", 0.0, 36.0, "sheet_break", (0.0, 36.0), None)
    there = StructureExtent("down", 350.0, 399.5, "class17", None, (350.0, 399.5))
    joint = {("up", "start"): ("down", "end", 400.0)}
    out, _ = cover_crossed_roads([e, there], [_crossing(6.0)], FOOT, lengths=LENGTHS, continues=joint, min_continued=1.5)
    again, _ = cover_crossed_roads(out, [_crossing(6.0)], FOOT, lengths=LENGTHS, continues=joint, min_continued=1.5)
    for res in (out, again):
        assert [(x.road_id, x.s_start, x.s_end, x.method) for x in res] == [("up", 0.0, 36.0, "sheet_break"), ("down", 350.0, 400.0, "class17")]


def test_d177_only_road_ends_that_meet_are_continue_joints():
    from roader.conflate.structures import continue_ends
    from roader.model.schema import Link
    from tests.pipeline import scenes as S

    flat = S._flat(100.0)
    a = S.street("a", "A Street", 100.0, 0.0, flat, centre=(-50.0, 0.0))
    b = S.street("b", "B Street", 100.0, 0.0, flat, centre=(50.0, 0.0))
    far = S.street("c", "C Street", 100.0, 0.0, flat, centre=(52.0, 0.0))
    roads = {r.id: r for r in (a, b, far)}
    links = [Link("lk_ab", a.id, "end", b.id, "start", "continue"), Link("lk_ac", a.id, "end", far.id, "start", "continue", 100.0, 0.0)]
    got = continue_ends(links, roads)
    assert got == {(a.id, "end"): (b.id, "start", 0.0), (b.id, "start"): (a.id, "end", 100.0)}
    assert continue_ends([Link("lk_d", a.id, "end", b.id, "start", "diverge")], roads) == {}


def test_d166_the_footprint_uses_the_supports_skew():
    """Supports follow the mean skew of the crossings under the deck (FR-ST-4), so the footprint is read along those lines."""
    e = StructureExtent("up", 600.0, 640.0, "class17", None, (600.0, 640.0))
    seen = []
    cover_crossed_roads([e], [_crossing(610.0, 0.4), _crossing(630.0, 0.6, "cx_b")], lambda c, t: (seen.append(t), (c.upper_s, c.upper_s))[1])
    assert seen == [pytest.approx(math.tan(0.5))] * 2


def test_d166_pipeline_moves_a_short_data_end_off_the_lower_road(points, vectors, truth, monkeypatch):
    """FR-VC-4, AC-H3: a data end on the lower road (evidence missed one end) becomes a span clear of it."""
    import roader.pipeline as P

    real = P.find_extents
    cut = {}

    def short(fit, ev, skews=None):
        out = real(fit, ev, skews)
        for e in out:
            for s, _k in skews or []:
                if e.s_start < s < e.s_end:
                    cut[fit.road.id] = s
                    e.s_start = s - 1.0  # the deck "starts" on the lower road's centre line
        return out

    monkeypatch.setattr(P, "find_extents", short)
    result = P.run_pipeline(points, vectors, truth.frame, truth.unit)
    model = result.model
    assert cut
    (st,) = [st for st in model.structures if st.carried_road in cut]
    assert any(f.code == "FR-VC-4:span_extended" for f in model.flags)
    _abutments_clear_of_lower_pavements(result, st)


def _abutments_clear_of_lower_pavements(result, st):
    """Each abutment block (FR-ST-3) lies outside every crossed pavement, read along its support lines."""
    from roader.solids.stations import support_block
    from roader.structures.infer import _footprint_on

    fits = {f.road.id: f for f in result.fits}
    upper = fits[st.carried_road]
    xs = upper.road.cross_section
    for c in (c for c in result.model.crossings if c.upper_road == st.carried_road):
        for sp in (sp for sp in st.supports if sp.kind == "abutment"):
            across = (-xs.width_right(sp.station), xs.width_left(sp.station))
            lo, hi = _footprint_on(upper, fits[c.lower_road], c, 0.0, t=math.tan(sp.skew_rad), across=across)
            a, b = support_block(st, sp)
            assert b <= lo or a >= hi, (sp.id, (a, b), (lo, hi))


def test_d170_the_abutment_block_not_only_the_deck_end_clears_the_crossed_pavement(points, vectors, truth, monkeypatch):
    """Columbus I-71 northbound after D-166: the deck end stood 0.7 m clear of East Dublin
    Granville Road, but the 1.5 m abutment behind it reached 0.8 m into the pavement
    (AC-H1, AC-H3). The footprint is padded by the abutment's thickness (FR-ST-3, D-170)."""
    import roader.pipeline as P

    real = P.find_extents
    cut = {}

    def short(fit, ev, skews=None):
        out = real(fit, ev, skews)
        for e in out:
            under = [s for s, _k in skews or [] if e.s_start < s < e.s_end]
            if under:
                cut[fit.road.id] = min(under)
                e.s_start = min(under) - 1.0  # the deck "starts" on the first crossed road's centre line
        return out

    monkeypatch.setattr(P, "find_extents", short)
    result = P.run_pipeline(points, vectors, truth.frame, truth.unit)
    (st,) = [st for st in result.model.structures if st.carried_road in cut]
    _abutments_clear_of_lower_pavements(result, st)
