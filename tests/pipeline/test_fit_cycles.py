"""Road ends joined by a continue link meet exactly in the fit, even when the junctions form a cycle (FR-AF-3, D-051, D-181).

A street end on a ramp end is a junction with the ramp as parent, and the ramp's end on the street's
is one with the street as parent (an at-grade terminal, D-124): each road is the other's parent. Both
then fall on one fit level, neither parent is fitted when its child is, and neither end was pinned.
At Henderson's Valle Verde SPUI this left continue joints 1.1 to 3.4 m apart (overlapping pavements,
AC-H1) and a one-way branch start off its two-way parent's pavement, unlinked.
"""

from __future__ import annotations

import math

import pytest

from roader.model.geometry import Profile
from tests.pipeline import scenes as S
from tests.pipeline import test_continued_deck as T


def street_then_ramp() -> S.Scene:
    """The split overpass with its north half a one-way ramp continuing the street."""
    scene = T.split_overpass()
    roads = []
    for r in scene.model.roads:
        if r.name == "North Main Street":
            xs = S._section(S.STREET_HALF, S.STREET_HALF, 1)
            r = S._road("st_n", "ramp", "motorway_link", r.alignment, Profile(list(r.profile.elements)), xs, oneway=True, lanes=1)
        roads.append(r)
    return S.finish("street_then_ramp", roads)


class _Line:
    """A seed's input line standing in for a fitted alignment (``project`` / ``evaluate`` / ``length``)."""

    def __init__(self, line):
        self.line, self.length = line, line.length

    def project(self, x, y):
        import numpy as np

        s, u, _ok = self.line.project(np.array([[x, y]]))
        return float(np.nan_to_num(s[0])), float(np.nan_to_num(u[0]))

    def evaluate(self, s):
        x, y = self.line.point([min(max(s, 0.0), self.length)])[0]
        return float(x), float(y), float(self.line.heading([min(max(s, 0.0), self.length)])[0]), 0.0


def test_fr_af_3_every_junction_child_is_pinned_even_in_a_cycle(monkeypatch):
    """A street and a ramp continuing it are each other's parent; both ends must still be pinned (D-051, D-181)."""
    from types import SimpleNamespace

    import numpy as np

    import roader.fit.links as L
    from roader.conflate.graph import select_roads
    from roader.rules import RuleBook

    scene = street_then_ramp()
    edges = S.scene_vectors(scene)
    seeds = select_roads(edges, None)
    calls: dict[str, tuple] = {}

    def fake_fit(seed, ev, rules, *, strip_factor=1.0, anchors=(None, None), neighbours=()):
        """The input line, 1 m to the side: a fitted line registers on its own lanes, off the shared node."""
        calls[seed.id] = tuple(anchors)
        st = np.linspace(0.0, seed.line.length, 50)
        line = seed.line.shifted(st, np.full(len(st), 1.0))
        return SimpleNamespace(road=SimpleNamespace(id=seed.id, alignment=_Line(line), oneway=seed.oneway, length=line.length), flags=[], line=line)

    monkeypatch.setattr(L, "fit_road", fake_fit)
    monkeypatch.setattr(L, "split_twin_medians", lambda *a, **k: [])
    monkeypatch.setattr(L, "linked_pairs", lambda *a, **k: set())
    ev = SimpleNamespace(xyz=np.zeros((0, 3)), transient=np.zeros(0, dtype=bool))
    _fits, js = L.fit_network(seeds, ev, RuleBook.load(), workers=1)
    by = {s.id: s for s in seeds}
    cycle = [j for j in js if any(k.child == j.parent and k.parent == j.child for k in js)]
    assert cycle, [(j.child, j.end, j.parent) for j in js]
    for j in js:
        pin = calls[j.child][0 if j.end == "start" else 1]
        assert pin is not None, (by[j.child].id, j.end, j.parent)


@pytest.fixture(scope="module")
def result():
    from roader.io import from_synthetic
    from roader.pipeline import holdout_for, run_pipeline

    scene = street_then_ramp()
    sp = S.scene_points(scene, spacing=0.6, seed=7)
    pts = from_synthetic(sp)
    return run_pipeline(pts, S.scene_vectors(scene), scene.model.frame, scene.model.unit, holdout=holdout_for(pts, S.pavement_xyz(sp)))


def test_d181_continue_linked_ends_meet_at_one_point_and_tangent(result):
    model = result.model
    roads = {r.id: r for r in model.roads}
    joints = [lk for lk in model.links if lk.kind == "continue"]
    assert joints, [(lk.kind, lk.from_road, lk.to_road) for lk in model.links]
    for lk in joints:
        a, b = roads[lk.from_road], roads[lk.to_road]
        xa, ya, ha, _ = a.alignment.evaluate(0.0 if lk.from_end == "start" else a.length)
        xb, yb, hb, _ = b.alignment.evaluate(0.0 if lk.to_end == "start" else b.length)
        assert math.hypot(xa - xb, ya - yb) <= 1e-3, (lk.id, math.hypot(xa - xb, ya - yb))
        assert abs(math.sin(ha - hb)) <= 1e-3, (lk.id, ha, hb)
