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

from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from lambdasim import MujocoEktroSolver, Scene


def mesh_asset(path, scale):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/fixture").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mesh = UsdGeom.Mesh.Define(stage, "/fixture/" + path.stem)
    mesh.CreatePointsAttr([(0, 0, 0), (scale, 0, 0), (0, scale, 0), (0, 0, scale)])
    mesh.CreateFaceVertexCountsAttr([3] * 4)
    mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.GetRootLayer().Save()
    return path


def test_mixed_mesh_exports_use_active_variant_names_and_world_vertices(tmp_path):
    files = [mesh_asset(tmp_path / f"shape{i}.usda", s) for i, s in enumerate((0.1, 0.2))]
    scene = Scene(num_envs=2)
    scene.add_solver(MujocoEktroSolver())
    part = scene.add_rigid(variants=files, name="part", static=True, initial_transform=(1, 2, 3, 0, 0, 0, 1))
    scene.add_box("table", half_extents=(1, 1, 0.05), static=True)
    try:
        scene.finalize(device="cpu")
        for row in range(2):
            path = part.export_collision_mesh(tmp_path / f"env{row}.obj", env_id=row)
            lines = Path(path).read_text().splitlines()
            assert [s for s in lines if s.startswith("o ")] == [f"o /fixture/shape{row}"]
            points = np.array([s.split()[1:] for s in lines if s.startswith("v ")], dtype=float)
            np.testing.assert_allclose(points.min(axis=0), [1, 2, 3], atol=1e-6)
            np.testing.assert_allclose(points.max(axis=0), np.array([1, 2, 3]) + (row + 1) * 0.1, atol=1e-6)
            assert sum(s.startswith("f ") for s in lines) == 4
        with pytest.raises(ValueError):
            part.export_collision_mesh(tmp_path / "bad.obj", env_id=2)
    finally:
        scene.close()
