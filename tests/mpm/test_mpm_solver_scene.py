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

"""End-to-end Scene tests for MPMLiteSolver (multi-env, subset read, partial reset)."""

from __future__ import annotations

import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import (
    MPMLiteConfig,
    MPMLiteSolver,
    MujocoEktroSolver,
    Scene,
    SolidParticleSource,
)


@pytest.mark.parametrize("device", get_devices())
def test_mpm_lite_solver_scene_multi_env_step_read_and_partial_reset(device: str) -> None:
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    # Build a small 2-env elastic block falling under gravity (no rigid boundary needed for basic E2E)
    xs = np.linspace(0.02, 0.04, 3, dtype=np.float32)
    grid_pts = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1).reshape(-1, 3)
    # Give env 0 and env 1 different initial velocities so we can verify isolation & subset ordering
    vels = np.zeros((2, grid_pts.shape[0], 3), dtype=np.float32)
    vels[0, :, 2] = -0.5
    vels[1, :, 2] = 0.2

    source = SolidParticleSource(
        positions=grid_pts,
        velocities=vels,
        rest_volumes=1e-6,
        masses=1e-3,
        material_slots=0,
    )
    # Elastic material: E=1e5 Pa, nu=0.3, rho=1000 kg/m^3 -> mu=38461.5, lam=57692.3, c_p=sqrt((lam+2mu)/rho)=11.6
    mat = SolidMaterialSpec(
        model_kind=1,
        mu=38461.5,
        lam=57692.3,
        wave_speed_bound=12.0,
    )
    config = MPMLiteConfig(
        grid_resolution=(12, 12, 12),
        grid_spacing=0.005,
        grid_origin=(0.0, 0.0, 0.0),
        materials=(mat,),
        max_substep_dt=2.5e-5,
        max_substeps=16,
        enable_reset=True,
    )

    scene = Scene(num_envs=2, gravity=(0.0, 0.0, -9.81))
    scene.add_solver(MujocoEktroSolver())
    scene.add_box(name="floor_ref", half_extents=(0.05, 0.05, 0.005), pos=(0.0, 0.0, -0.05), static=True)
    solid = scene.add_solver(MPMLiteSolver(config=config))
    block = scene.add_particles(name="block", source=source, solver=solid)
    scene.finalize(device=device)
    try:
        init_pos = block.get_positions().numpy().reshape(2, -1, 3).copy()
        assert init_pos.shape == (2, 27, 3)
        np.testing.assert_allclose(init_pos[0], grid_pts, atol=1e-6)
        np.testing.assert_allclose(init_pos[1], grid_pts, atol=1e-6)

        for _ in range(5):
            scene.step(dt=5e-5)

        after_pos = block.get_positions().numpy().reshape(2, -1, 3).copy()
        # Env 0 had downward initial velocity -> lower mean z than Env 1
        assert float(after_pos[0, :, 2].mean()) < float(after_pos[1, :, 2].mean())

        # Reordered subset read (1, 0) must return env 1 first, then env 0, read-only
        reordered = block.read("positions", env_ids=(1, 0))
        assert reordered.derived is True
        assert reordered.read_only is True
        reordered_np = reordered.numpy().reshape(2, -1, 3)
        np.testing.assert_allclose(reordered_np[0], after_pos[1], atol=1e-6)
        np.testing.assert_allclose(reordered_np[1], after_pos[0], atol=1e-6)

        # Partial reset of env 0 restores env 0 while leaving env 1 untouched
        scene.reset(env_ids=(0,))
        after_reset = block.get_positions().numpy().reshape(2, -1, 3).copy()
        np.testing.assert_allclose(after_reset[0], init_pos[0], atol=1e-6)
        np.testing.assert_allclose(after_reset[1], after_pos[1], atol=1e-6)
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_mpm_lite_solver_scene_coupled_moving_press(device: str) -> None:
    """End-to-end Scene test: MuJoCo moving platen drives MPMLiteSolver via bind_boundary."""
    import json
    from pathlib import Path

    import ektro as ek
    from pxr import Usd, UsdGeom
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    fixtures = Path(__file__).parent / "fixtures"
    case = json.loads((fixtures / "press.json").read_text())
    grid_cfg = case["grid"]
    mat_cfg = case["material"]
    init_cfg = case["initial_state"]
    bc_cfg = case["boundary"]
    h = float(case["coupling_interval_s"])

    stage = Usd.Stage.Open(str(fixtures / case["asset"]))
    pts = np.asarray(UsdGeom.Points(stage.GetPrimAtPath(case["particle_source"])).GetPointsAttr().Get(), dtype=np.float32)
    v0 = float(init_cfg["reference_volume_m3"])
    rho = float(init_cfg["density_kg_m3"])
    source = SolidParticleSource(
        positions=pts,
        rest_volumes=v0,
        masses=rho * v0,
        material_slots=int(init_cfg["material_slot"]),
    )
    mat = SolidMaterialSpec(
        model_kind=int(mat_cfg["model_kind"]),
        mu=float(mat_cfg["mu_pa"]),
        lam=float(mat_cfg["lambda_pa"]),
        wave_speed_bound=float(mat_cfg["wave_speed_bound_m_s"]),
    )
    config = MPMLiteConfig(
        grid_resolution=tuple(int(v) for v in grid_cfg["cells"]),
        grid_spacing=float(grid_cfg["spacing_m"]),
        grid_origin=tuple(float(v) for v in grid_cfg["origin_m"]),
        materials=(mat,),
        max_substep_dt=float(case["max_substep_dt_s"]),
        max_substeps=16,
        max_blocks_per_group=int(grid_cfg["max_blocks_per_group"]),
        enable_reset=True,
        boundary_mode=1 if bc_cfg["mode"] == "sticky" else 0,
        boundary_friction=float(bc_cfg["friction"]),
        boundary_thickness=float(bc_cfg["thickness_m"]),
        sdf_voxel_size=float(bc_cfg["sdf_voxel_m"]),
        sdf_padding=0.004,
    )

    scene = Scene(num_envs=2, gravity=tuple(float(v) for v in case["gravity_m_s2"]))
    scene.add_solver(MujocoEktroSolver())
    press = scene.add_rigid(fixtures / case["asset"], name="press")
    solid = scene.add_solver(MPMLiteSolver(config=config))
    solid.bind_boundary(press)
    block = scene.add_particles(name="block", source=source, solver=solid)
    scene.finalize(device=device)
    try:
        motion = case["prescribed_motion"]
        twist = [*motion["world_body_origin_velocity_m_s"], *motion["world_angular_velocity_rad_s"]]
        qvel_init = ek.array([twist, [0.0] * 6], dtype=ek.float32, device=device)
        scene.reset(initial={"press": {"qvel": qvel_init}})

        init_pos = block.get_positions().numpy().reshape(2, -1, 3).copy()
        for _ in range(80):
            scene.step(dt=h)

        after_pos = block.get_positions().numpy().reshape(2, -1, 3).copy()
        assert np.all(np.isfinite(after_pos))
        # Env 0 platen is driven downward + rotating -> block compressed significantly lower than Env 1
        assert float(after_pos[0, :, 2].mean()) < float(after_pos[1, :, 2].mean()) - 1e-4

        # Partial reset of env 0 restores env 0 while leaving env 1 untouched
        scene.reset(env_ids=(0,))
        after_reset = block.get_positions().numpy().reshape(2, -1, 3).copy()
        np.testing.assert_allclose(after_reset[0], init_pos[0], atol=1e-6)
        np.testing.assert_allclose(after_reset[1], after_pos[1], atol=1e-6)
    finally:
        scene.close()
