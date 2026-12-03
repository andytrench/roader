"""A deck cut short by the edge of the data runs on to the road end (FR-VC-4, FR-ST-3, D-167, D-199).

New Orleans: the I-10 viaduct decks were measured to stop 9.5 m and 28 m short of road ends that
no link continues, at the unit boundary, with the road 8.5 to 9.5 m above the ground there. Their
abutments and fills landed on North Claiborne Avenue and Columbus Street (AC-H1, AC-H3).
"""

from __future__ import annotations

import numpy as np
import pytest

from roader.conflate.structures import StructureExtent, run_to_unit_edge

LENGTH = 400.0
DEPTH = 2.0


def _drop(height: float, start: float = 0.0, end: float = LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground ``height`` below the road surface on both sides, unseen outside [start, end]."""
    st = np.arange(0.0, LENGTH + 1e-9, 1.0)
    d = np.where((st >= start) & (st <= end), -height, np.nan)
    return st, d.copy(), d.copy()


def _extent(s0: float, s1: float, method: str = "class17") -> StructureExtent:
    return StructureExtent("rd_up", s0, s1, method, (s0, s1), (s0, s1))


def test_d199_a_deck_measured_short_of_an_open_road_end_runs_on_to_it():
    run = run_to_unit_edge(_extent(9.5, 372.0), LENGTH, DEPTH, _drop(8.5), {"start", "end"})
    assert run is not None
    assert run.s_start == 0.0 and run.s_end == LENGTH
    assert run.clipped  # the end at the road is cut by the unit boundary and is open (D-167)
    assert run.method == "class17"


def test_d199_only_ends_no_link_continues_run_on():
    run = run_to_unit_edge(_extent(9.5, 372.0), LENGTH, DEPTH, _drop(8.5), {"end"})
    assert run is not None
    assert run.s_start == pytest.approx(9.5) and run.s_end == LENGTH
    assert run_to_unit_edge(_extent(9.5, 372.0), LENGTH, DEPTH, _drop(8.5), set()) is None


def test_d199_an_end_more_than_50_m_short_keeps_its_abutment():
    assert run_to_unit_edge(_extent(50.5, 349.5), LENGTH, DEPTH, _drop(8.5), {"start", "end"}) is None
    assert run_to_unit_edge(_extent(50.0, 300.0), LENGTH, DEPTH, _drop(8.5), {"start", "end"}).s_start == 0.0


def test_d199_the_road_must_stay_deck_depth_plus_2_m_above_the_ground():
    assert run_to_unit_edge(_extent(20.0, 300.0), LENGTH, DEPTH, _drop(DEPTH + 1.9), {"start"}) is None
    assert run_to_unit_edge(_extent(20.0, 300.0), LENGTH, DEPTH, _drop(DEPTH + 2.1), {"start"}) is not None
    # The road coming down to the ground before its end is an approach, not a deck cut short.
    st, dl, dr = _drop(8.5)
    dl[:6] = dr[:6] = -1.0
    assert run_to_unit_edge(_extent(20.0, 300.0), LENGTH, DEPTH, (st, dl, dr), {"start"}) is None


def test_d199_ground_unseen_over_part_of_the_stretch_is_not_shown_to_stay_clear():
    assert run_to_unit_edge(_extent(20.0, 300.0), LENGTH, DEPTH, _drop(8.5, start=12.0), {"start"}) is None


def test_d199_a_rule_end_is_not_measured_and_does_not_run_on():
    assert run_to_unit_edge(_extent(20.0, 300.0, method="rule"), LENGTH, DEPTH, _drop(8.5), {"start"}) is None
    chained = StructureExtent("rd_up", 20.0, 300.0, "rule", None, None, chained=[(20.0, 120.0, "class17"), (200.0, 300.0, "rule")])
    assert run_to_unit_edge(chained, LENGTH, DEPTH, _drop(8.5), {"start", "end"}).s_start == 0.0
    assert run_to_unit_edge(chained, LENGTH, DEPTH, _drop(8.5), {"end"}) is None


def test_d199_a_twin_deck_beside_the_road_is_not_the_ground():
    """New Orleans I-10 SB: the band left of the deck reads the NB deck beside it, level with the road;
    the ground is the deepest side seen (as for the elevated test, FR-VC-4)."""
    st, dl, dr = _drop(7.0)
    dl[:] = 0.1
    run = run_to_unit_edge(_extent(9.5, 372.0), LENGTH, DEPTH, (st, dl, dr), {"start"})
    assert run is not None and run.s_start == 0.0
    dr[:] = np.nan  # only the twin seen: the ground is unseen
    assert run_to_unit_edge(_extent(9.5, 372.0), LENGTH, DEPTH, (st, dl, dr), {"start"}) is None
