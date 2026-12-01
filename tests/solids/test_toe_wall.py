"""A pulled-in embankment toe over ground just under the slope plane (FR-SG-2, FR-SV-5, AC-H1, D-156)."""

from __future__ import annotations

from roader import solids
from roader.model.schema import ELEMENT_FAILED
from roader.model.synthetic import TERRAIN_Z
from roader.solids import generate
from roader.solids.bodies import _fill_top
from roader.solids.terrain import TerrainSampler

from . import meshcheck as mc
from .test_dropped_roads import _gentle_fill_beside_a_skewed_deck

GAP_M = 4e-4


def test_fr_sv_5_a_pulled_toe_over_ground_a_fraction_of_a_millimetre_down_leaves_no_sliver_wall(monkeypatch):
    """Wright County I-94 EB: after D-181 snapped the shared ramp's start, the ground beside the fill
    lay 0.4 mm under the slope plane where D-156 pulled the toe in, so the fill ended on a 0.4 mm wall
    (edges under 1 mm, faces collapsing on the export grid; AC-H1 and FR-AS-1 held the unit)."""
    model, over_id = _gentle_fill_beside_a_skewed_deck()
    over = next(r for r in model.roads if r.id == over_id)
    ratio = next(ss.ratio for ss in model.side_slopes if ss.road_id == over_id and ss.side == "right")
    plane = _fill_top(over, -1.0, ratio)
    deck_start = next(st.s_start for st in model.structures if st.carried_road == over_id)

    class JustUnder(TerrainSampler):
        """The low ground beside the right fill before the deck raised to GAP_M under the slope plane."""

        def __call__(self, x: float, y: float) -> float:
            z = super().__call__(x, y)
            s, u = over.alignment.project(x, y)[:2]
            if 0.0 <= s <= deck_start - 10.0 and u < -12.0 and z < TERRAIN_Z - 4.0:
                return max(z, plane(s, u) - GAP_M)
            return z

    monkeypatch.setattr(solids, "TerrainSampler", JustUnder)
    failures = []
    meshes = generate(model, failures=failures)
    assert not [f for f in failures if f.code == ELEMENT_FAILED], [f.message for f in failures]
    assert any(f.code == "FR-SG-2:toe_limited" for f in failures)
    fills = [m for m in meshes if m.closed and m.id.startswith("ss_")]
    assert fills
    for mesh in fills:
        assert not mc.solid_problems(mesh), (mesh.id, mc.solid_problems(mesh))
