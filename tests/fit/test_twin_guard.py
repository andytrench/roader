"""A registered line that follows the road alongside is bridged even within 6 m (FR-VC-3, FR-CR-3, D-053, D-203).

At Chandler the twin HOV flyovers are mapped 6-7 m apart. One registered 4.2 m toward
its twin, nearer the twin's input line than its own, inside D-053's 6 m, so its deck
overlapped the twin's by 4.9 m and the two were taken as converging roads (AC-H1).
"""

from __future__ import annotations

import numpy as np

from roader.conflate.polyline import Polyline
from roader.conflate.register import Neighbour
from roader.fit.road import _guard

LENGTH = 400.0
APART = 6.6  # input lines of the twins
HALF = 1.65  # least half-width of a one-lane ramp


def _line(y: np.ndarray | float, x: np.ndarray | None = None) -> Polyline:
    x = np.arange(0.0, LENGTH + 0.5, 0.5) if x is None else x
    return Polyline(np.column_stack([x, np.broadcast_to(y, x.shape)]), step=0.5)


def _wander(peak: float) -> Polyline:
    """Registered line on its own input line (y = 0), bulging ``peak`` toward the twin over x = 150..250."""
    x = np.arange(0.0, LENGTH + 0.5, 0.5)
    return _line(peak * np.clip(1.0 - np.abs(x - 200.0) / 50.0, 0.0, None), x)


def test_d203_line_nearer_the_twin_input_line_is_bridged():
    own, twin = _line(0.0), Neighbour(_line(APART), HALF)
    reg = _wander(4.2)
    assert _guard(reg, own) is reg  # within D-053's 6 m
    guarded = _guard(reg, own, [twin], HALF)
    assert guarded is not reg
    _s, u, _ok = own.project(guarded.xy)
    assert np.max(np.abs(u)) < 0.5 * APART  # nowhere nearer the twin input line than its own


def test_d203_line_still_nearer_its_own_input_line_is_kept():
    own, twin = _line(0.0), Neighbour(_line(APART), HALF)
    reg = _wander(2.5)
    assert _guard(reg, own, [twin], HALF) is reg


def test_d203_input_lines_closer_than_both_half_widths_are_not_apart():
    """At a gore the two pavements share the space between the input lines: no guard."""
    own, parent = _line(0.0), Neighbour(_line(3.0), HALF)
    reg = _wander(2.0)
    assert _guard(reg, own, [parent], HALF) is reg


def test_d203_twins_share_a_road_class():
    """Wright County: I-94 westbound's center at a ramp diverge sits on pavement it shares with the ramp,
    nearer the ramp's input line 10 m away; bridging it parted I-94 from the shared pavement (AC-H1)."""
    own = _line(0.0)
    reg = _wander(5.5)
    ramp = Neighbour(_line(10.3), HALF, "motorway_link")
    assert _guard(reg, own, [ramp], 2 * HALF, "motorway") is reg
    twin = Neighbour(_line(10.3), HALF, "motorway")
    assert _guard(reg, own, [twin], 2 * HALF, "motorway") is not reg


def test_d203_a_crossing_road_is_not_alongside():
    own = _line(0.0)
    x = np.full(801, 200.0)
    crossing = Neighbour(Polyline(np.column_stack([x, np.linspace(-200.0, 200.0, 801)]), step=0.5), HALF)
    reg = _wander(4.2)
    assert _guard(reg, own, [crossing], HALF) is reg
