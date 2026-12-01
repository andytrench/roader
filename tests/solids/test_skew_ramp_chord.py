"""A deck's soffit stays within the chord tolerance where its support skew ramps (FR-SG-2, AC-H3, D-019).

Between supports of different skew the station lines fan out: at offset u their spacing
along the road is (1 + |dt/ds| |u|) times the centre line's, so a crest curve sags the
deck edges below the model by more than the step allowed for the centre line. On the
D-171 street bridge, with its second pier 1.4 m farther along, rays stopping 1 cm under
the soffit hit the deck by 0.5 to 1 mm (AC-H3).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from roader.solids import generate
from roader.validate.gates import check_voids
from tests.pipeline import scenes as S


@pytest.fixture(scope="module")
def ramped():
    outcome = S.run_scene(S.simple_overpass(skew=0.92, length=170.0), gates=False)
    assert outcome.error is None, outcome.error
    model = outcome.model
    (st,) = model.structures
    last = max((sp for sp in st.supports if sp.kind == "pier"), key=lambda sp: sp.station)
    moved = dataclasses.replace(last, station=last.station + 1.4, skew_rad=math.atan(0.63))
    st.supports = [moved if sp is last else sp for sp in st.supports]
    return model, st


def test_fr_sg_2_soffit_within_chord_tolerance_on_a_skew_ramp(ramped):
    model, st = ramped
    t = sorted(abs(math.tan(sp.skew_rad)) for sp in st.supports if sp.kind == "pier")
    assert t[-1] - t[0] > 0.5  # the skew ramps between the piers
    road = model.road(st.carried_road)
    meshes = generate(model)
    deck = next(m for m in meshes if m.id == f"{st.id}:deck")
    worst = 0.0
    for f in deck.faces:
        tri = deck.vertices[f]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if n[2] > -1e-9:
            continue  # soffit faces only
        for w in ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):
            q = np.dot(w, tri)
            s, u = road.alignment.project(float(q[0]), float(q[1]))
            worst = max(worst, road.surface_z(s, u) - st.deck.depth_m - float(q[2]))
    assert worst <= 0.01
    assert check_voids(model, meshes).passed
