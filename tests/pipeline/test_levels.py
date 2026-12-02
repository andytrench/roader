"""Roads at different levels in plan contact: links and tracking keep each road on its own level (FR-AF-3, FR-VC-2, FR-CR-1, AC-H4)."""

from __future__ import annotations

import functools

import pytest

from roader.model.schema import ELEMENT_FAILED
from tests.pipeline import scenes as S


@functools.cache
def _dead_end():
    return S.run_scene(S.viaduct(dead_end=True))


def test_fr_af_3_street_ending_under_a_deck_is_not_linked_to_the_road_on_it():
    """A street ending at grade under the viaduct lies within the topology distance of the deck road's line (D-143)."""
    out = _dead_end()
    assert out.error is None, out.error
    model = out.model
    dead = next(r for r in model.roads if r.name == "Dead End Street")
    assert not [lk for lk in model.links if dead.id in (lk.from_road, lk.to_road)]
    flag = next(f for f in model.flags if f.code == "FR-AF-3:other_level")
    assert flag.element_id == dead.id and "I-99 westbound" in flag.message
    assert out.gates["AC-H4"].passed, [v.message for v in out.gates["AC-H4"].violations]
    assert not [f for f in model.flags if f.code == ELEMENT_FAILED]


@functools.cache
def _under_viaduct():
    """A short street crossing under both decks at 25 degrees: its longest visible surface is the deck above it."""
    return S.run_scene(S.viaduct(n_streets=1, skew=1.13, street_length=70.0))


def test_fr_vc_2_street_under_a_viaduct_is_not_fitted_onto_its_deck():
    """No at-grade crossing with a limited-access road: the street is refit below the deck it took (D-144, FR-CR-1)."""
    out = _under_viaduct()
    assert out.error is None, out.error
    model = out.model
    street = next(r for r in model.roads if r.name == "1st Street")
    assert any(f.code == "FR-VC-2:off_deck" and f.element_id == street.id for f in model.flags)
    for c in model.crossings:
        assert model.road(c.lower_road).id == street.id and c.dz_m > 7.0, (c.id, c.dz_m)
    for gate in ("AC-H2", "AC-H3", "AC-H4"):
        assert out.gates[gate].passed, (gate, [v.message for v in out.gates[gate].violations][:3])


@functools.cache
def _ramp_under_street_bridge():
    return S.run_scene(S.ramp_under_street_bridge())


def test_d186_ramp_under_a_street_bridge_is_not_fitted_onto_its_deck():
    """Bellevue link 132147575 under Northeast 10th Street: two roads crossing under 2 m apart with no
    junction get the D-144 refit; the lower road is refit below the deck it took (D-186, FR-VC-4).
    D-144 alone refit the street, whose own deck it is."""
    out = _ramp_under_street_bridge()
    assert out.error is None, out.error
    model = out.model
    rp = next(r for r in model.roads if r.road_class == "motorway_link")
    st = next(r for r in model.roads if r.name == "Route 1")
    assert any(f.code == "FR-VC-2:off_deck" and f.element_id == rp.id for f in model.flags)
    assert not any(f.code == "FR-VC-2:off_deck" and f.element_id == st.id for f in model.flags)
    (c,) = [c for c in model.crossings if {c.upper_road, c.lower_road} == {rp.id, st.id}]
    assert c.upper_road == st.id and c.dz_m > 5.0, (c.id, c.dz_m)
    for gate in ("AC-H1", "AC-H2", "AC-H3"):
        assert out.gates[gate].passed, (gate, [v.message for v in out.gates[gate].violations][:3])


def test_d186_a_refit_that_leaves_the_roads_at_one_level_is_not_kept(monkeypatch):
    """Bellevue link 132147575: refit under Northeast 10th Street's bridge, it still met the deck 0.03 m
    apart and lost its own climb, so its decks merged into one 589 m deck (AC-H1). A refit that neither
    meets at grade nor clears keeps the first fit, flagged (D-186, FR-VC-2)."""
    import roader.pipeline as P

    monkeypatch.setattr(P, "_refit_below", lambda old, *a, **k: old)  # a refit that changes nothing
    out = S.run_scene(S.ramp_under_street_bridge(), gates=False)
    assert out.error is None, out.error
    model = out.model
    rp = next(r for r in model.roads if r.road_class == "motorway_link")
    assert not any(f.code == "FR-VC-2:off_deck" for f in model.flags)
    assert any(f.code == "FR-VC-2:off_deck_not_kept" and f.element_id == rp.id for f in model.flags)


def test_d186_map_levels_name_the_deck_before_deck_runs():
    """Bellevue: link 132147575 runs on a long class-17 stretch through Northeast 10th Street's bridge
    (layer=1, bridge=yes); the map's levels say whose deck it is, and the link is the lower road (D-186, FR-CR-2)."""
    from roader.pipeline import deck_owner

    bridge, plain = {"bridge": "yes", "layer": "1"}, {"highway": "motorway_link"}
    assert deck_owner(bridge, plain, run_upper=40.0, run_lower=260.0) == "upper"
    assert deck_owner(plain, bridge, run_upper=260.0, run_lower=40.0) == "lower"
    assert deck_owner(plain, plain, run_upper=40.0, run_lower=260.0) == "lower"
    assert deck_owner(plain, plain, run_upper=60.0, run_lower=60.0) == "upper"


@functools.cache
def _crest_under_deck():
    """A street cresting under the eastbound deck (its cross street's crown), with the D-018 holdout."""
    return S.run_scene(S.viaduct(n_streets=1, skew=0.0, crest=0.3))


@pytest.mark.xfail(strict=True, reason="D-147 pending: a holdout block beside the deck leaves the gap carried from one side, 0.28 m low")
def test_fr_oc_1_holdout_never_starves_a_gap_under_a_deck():
    """Withholding the block beside a deck left the gap carried from one side, 0.28 m low (New Orleans, D-147)."""
    out = _crest_under_deck()
    assert out.error is None, out.error
    model, truth = out.model, out.scene.model
    road = next(r for r in model.roads if r.name == "1st Street")
    t = next(r for r in truth.roads if r.name == "1st Street")
    assert not [iv for iv in road.support if iv.kind == "unsupported" and "withheld" in iv.reason and iv.s1 > 60.0 and iv.s0 < 125.0]
    x0 = t.alignment.offset_point(0.0, 0.0)[0]
    for y in (-15.0, -12.0, -9.0, -6.0, -3.0):
        s, _u = road.alignment.project(x0, y)
        ts, _tu = t.alignment.project(x0, y)
        assert abs(road.profile.z(s) - t.profile.z(ts)) < 0.1, (y, road.profile.z(s), t.profile.z(ts))
