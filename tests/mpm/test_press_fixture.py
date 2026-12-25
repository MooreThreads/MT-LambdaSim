# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""F0 input contract: real USD owners, eccentric mounting, closed walls and particle initial state."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import pytest
from pxr import Gf, Usd, UsdGeom

from lambdasim import Scene

FIXTURES = Path(__file__).with_name("fixtures")


def test_press_rigid_mounts_and_block_source():
    case = json.loads((FIXTURES / "press.json").read_text())
    asset = FIXTURES / case["asset"]
    scene = Scene()
    scene.add_rigid(asset, name="press")
    description = scene.compile_rigid().description
    bodies = {body.path: body for body in description.bodies}
    geoms = {geom.path: geom for geom in description.geoms}
    assert set(bodies) == {case["moving_body"]}
    assert set(geoms) == {case["static_mesh"], case["moving_mesh"]}
    base, platen = geoms[case["static_mesh"]], geoms[case["moving_mesh"]]
    assert base.body_path is None
    assert platen.body_path == case["moving_body"]
    assert platen.local_pose[0] == pytest.approx((0.012, 0, 0))
    assert bodies[platen.body_path].center_of_mass == pytest.approx((0.008, 0, 0))

    for geom in (base, platen):
        vertices = [Gf.Vec3d(*geom.mesh_vertices[i : i + 3]) for i in range(0, len(geom.mesh_vertices), 3)]
        faces = list(zip(*[iter(geom.mesh_faces)] * 3, strict=True))
        assert len(vertices) == 8 and len(faces) == 12
        edges = Counter(edge for a, b, c in faces for edge in ((a, b), (b, c), (c, a)))
        assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
        assert sum(Gf.Dot(vertices[a], Gf.Cross(vertices[b], vertices[c])) for a, b, c in faces) > 0

    stage = Usd.Stage.Open(str(asset))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    x = UsdGeom.Points.Get(stage, case["particle_source"]).GetPointsAttr().Get()
    dx = case["initial_state"]["spacing_m"]
    expected = [(i * dx, j * dx, (k + 0.5) * dx) for k, j, i in product(range(3), range(-1, 2), range(-1, 2))]
    assert len(x) == len(expected) == 27
    for actual, target in zip(x, expected, strict=True):
        assert tuple(actual) == pytest.approx(target, abs=1e-9)
    assert case["initial_state"]["reference_volume_m3"] == pytest.approx(dx**3, abs=1e-16)
