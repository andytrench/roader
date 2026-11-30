"""Terrain re-triangulation around footprints that cross or leave the patch (FR-SG-6, D-072)."""

from __future__ import annotations

import numpy as np

from roader.model.provenance import Provenance, Source
from roader.model.schema import TerrainPatch
from roader.solids.terrain import TerrainSampler, terrain_meshes


def _sampler() -> TerrainSampler:
    nx = ny = 21
    z = [10.0 + 0.1 * i + 0.05 * j for j in range(ny) for i in range(nx)]
    return TerrainSampler(TerrainPatch(0.0, 0.0, 1.0, nx, ny, z, Provenance(Source.MEASURED, 1.0)))


def _ring(sampler, loops):
    seen, ring = set(), []
    for loop in loops:
        for x, y in loop:
            if (x, y) not in seen:
                seen.add((x, y))
                ring.append((x, y, sampler(x, y)))
    return ring


def _boundary_z_ok(meshes, sampler):
    for m in meshes:
        v = m.vertices
        assert np.all(np.isfinite(v))
        # Every terrain vertex lies on the (planar) ground surface.
        assert np.allclose(v[:, 2], [sampler(x, y) for x, y in v[:, :2]], atol=1e-9)


def test_fr_sg_6_crossing_footprints_do_not_stop_the_terrain():
    """Two ground solids whose footprints cross: the crossing points become terrain vertices on the ground."""
    s = _sampler()
    a = [(5.3, 5.3), (11.7, 5.3), (11.7, 9.7), (5.3, 9.7)]
    b = [(9.2, 7.4), (15.6, 7.4), (15.6, 13.1), (9.2, 13.1)]
    meshes = terrain_meshes(s, [a, b], _ring(s, [a, b]), "terrain", "measured", 0.01)
    assert meshes
    _boundary_z_ok(meshes, s)
    xy = np.vstack([m.vertices[:, :2] for m in meshes])
    for p in ((11.7, 7.4), (9.2, 9.7)):
        assert np.min(np.hypot(*(xy - p).T)) < 1e-6


def test_fr_sg_6_footprint_leaving_the_patch():
    s = _sampler()
    a = [(15.3, 4.3), (25.0, 4.3), (25.0, 8.6), (15.3, 8.6)]
    meshes = terrain_meshes(s, [a], _ring(s, [a]), "terrain", "measured", 0.01)
    assert meshes
    assert all(np.all(m.vertices[:, 0] <= 20.0 + 1e-9) for m in meshes)


def test_fr_sg_6_ground_line_crossing_a_body_top_keeps_the_wall_closed():
    """Terrain above a support's top at one corner and below it at the next: no crossing strip, the shell closes."""
    from roader.model.provenance import Source as Src
    from roader.solids.assemble import Body, assemble
    from roader.solids.grid import Cell, PlanVertices

    from . import meshcheck as mc

    nx = ny = 11
    z = [9.5 + 0.1 * i for j in range(ny) for i in range(nx)]  # rises 0.1 m per metre in x
    s = TerrainSampler(TerrainPatch(0.0, 0.0, 1.0, nx, ny, z, Provenance(Source.MEASURED, 1.0)))
    pv = PlanVertices()
    loop = [pv.add(2.5, 2.5), pv.add(7.5, 2.5), pv.add(7.5, 7.5), pv.add(2.5, 7.5)]
    cell = Cell(loop, [(loop[0], loop[1], loop[2]), (loop[0], loop[2], loop[3])])
    body = Body("sp:abutment", "sp", "L5", "abutment", "structural_concrete", Src.RULE, [cell],
                lambda _p: 8.0, lambda _p: 10.0, ground=True)
    result = assemble([body], pv, s)
    (raw,) = result.raw
    mesh = result.meshes[0]
    assert mc.solid_problems(mesh) == [], mc.solid_problems(mesh)
    assert raw is not None


def test_d093_crossing_levels_on_a_shared_wall_keep_both_shells_closed():
    """Two bodies on either side of one wall whose tops cross along it: each closes its own wall."""
    from roader.model.provenance import Source as Src
    from roader.solids.assemble import Body, assemble
    from roader.solids.grid import Cell, PlanVertices

    from . import meshcheck as mc

    pv = PlanVertices()
    a0, a1, p, q, b1 = pv.add(0.0, 0.0), pv.add(0.0, 4.0), pv.add(2.0, 0.0), pv.add(2.0, 4.0), pv.add(4.0, 0.0)
    b2 = pv.add(4.0, 4.0)
    left = Cell([a0, p, q, a1], [(a0, p, q), (a0, q, a1)])
    right = Cell([p, b1, b2, q], [(p, b1, b2), (p, b2, q)])
    top_a = {a0: 1.0, a1: 2.0, p: 1.0, q: 2.0}
    top_b = {p: 2.0, q: 1.0, b1: 2.0, b2: 1.0}
    bodies = [
        Body("a", "a", "L3", "pavement", "x", Src.RULE, [left], lambda _p: 0.0, lambda v: top_a[v], ground=False),
        Body("b", "b", "L3", "pavement", "x", Src.RULE, [right], lambda _p: 0.5, lambda v: top_b[v], ground=False),
    ]
    result = assemble(bodies, pv, None)
    assert len(result.meshes) == 2
    for mesh in result.meshes:
        assert mc.solid_problems(mesh) == [], (mesh.id, mc.solid_problems(mesh))


def test_fr_sv_7_terrain_under_a_pavement_beside_a_long_footprint_edge_follows_the_ground():
    """Wright Co: a fill's 35 m end row has no vertex between its ends, so the terrain along it is
    straight, up to 1.9 m above the ground; the triangles from it spanned under Broadway Street's
    pavement 0.45 m away and passed through it (FR-SV-7, FR-SG-6). A pavement resting off the
    ground near a footprint constrains the terrain: under it the terrain is the sampled ground."""
    from roader.validate._geom import vertical_hits

    nx = ny = 41
    z = [13.0 if (x <= 12 and y >= 28) else 10.0 for y in range(ny) for x in range(nx)]
    s = TerrainSampler(TerrainPatch(0.0, 0.0, 2.0, nx, ny, z, Provenance(Source.MEASURED, 1.0)))
    fill = [(20.6, 60.4), (51.4, 10.6), (71.0, 10.6), (71.0, 60.4)]
    pavement = [(4.4, 16.2), (33.3, 16.2), (33.3, 39.2), (4.4, 39.2)]  # its corner 0.35 m from the fill's long edge
    ring = _ring(s, [fill])
    gx, gy = np.meshgrid(np.linspace(4.5, 33.2, 60), np.linspace(16.3, 39.1, 60))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    ground = np.array([s(x, y) for x, y in xy])

    def worst(meshes) -> float:
        tri = np.concatenate([m.vertices[m.faces] for m in meshes])
        pi, _ti, zh = vertical_hits(tri, xy)
        return float(np.max(zh - ground[pi]))

    assert worst(terrain_meshes(s, [fill], ring, "t", "measured", 0.01)) > 0.1  # the defect without the cover
    meshes = terrain_meshes(s, [fill], ring, "t", "measured", 0.01, covers=[pavement])
    assert worst(meshes) < 1e-6
    _boundary_z_ok_off(meshes, s, fill)


def _boundary_z_ok_off(meshes, sampler, footprint):
    """Terrain vertices off the footprint outline lie on the sampled ground."""
    from shapely.geometry import Point, Polygon

    edge = Polygon(footprint).exterior
    for m in meshes:
        for x, y, zz in m.vertices:
            if edge.distance(Point(x, y)) > 1e-6:
                assert abs(zz - sampler(x, y)) < 1e-9


def test_fr_sv_5_a_cover_outline_grazing_a_footprint_corner_leaves_no_sliver():
    """Lorain: a pavement outline running within a millimetre of a footprint vertex split the
    terrain into a zero-area face and two T-junctions. A cover split that would leave an edge or
    a triangle height under a millimetre is not used (FR-SV-5, FR-SV-7)."""
    from roader.validate.solid import check_solid

    nx = ny = 41
    z = [10.0 + 0.01 * x + 0.02 * y for y in range(ny) for x in range(nx)]
    s = TerrainSampler(TerrainPatch(0.0, 0.0, 2.0, nx, ny, z, Provenance(Source.MEASURED, 1.0)))
    rng = np.random.default_rng(1)
    cases = []
    for k in range(177):
        a, y0, dy, t = rng.uniform(0, 0.4), 30.0 + rng.uniform(0, 1), rng.uniform(-1e-6, 1e-6), rng.uniform(-1e-5, 1e-5)
        if k in (71, 176):  # covers that graze a fill corner
            cases.append((a, y0, dy, t))
    for a, y0, dy, t in cases:
        fill = [(20.3, y0), (60.7, y0 + a * 40.4), (60.7, y0 + 20), (20.3, y0 + 20)]
        cover = [(10.1, y0 - 9.9 * a + dy), (70.9, y0 + 50.6 * a + dy + t), (70.9, y0 + 50.6 * a - 6), (10.1, y0 - 9.9 * a - 6)]
        meshes = terrain_meshes(s, [fill], _ring(s, [fill]), "t", "measured", 0.01, covers=[cover])
        assert not [v.message for m in meshes for v in check_solid(m)]
