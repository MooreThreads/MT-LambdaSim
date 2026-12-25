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

"""End-to-end Scene tests for multi-env DFSPHSolver (explicit and Weiler 2018 implicit viscosity)."""

from __future__ import annotations

import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import (
    DFSPHConfig,
    DFSPHSolver,
    FluidParticleSource,
    MujocoEktroSolver,
    Scene,
)


@pytest.mark.parametrize("device", get_devices())
@pytest.mark.parametrize("viscosity_model", ["explicit", "weiler2018"])
def test_dfsph_solver_scene_multi_env_explicit_and_implicit(device: str, viscosity_model: str) -> None:
    # 3x3x3 fluid block per env, spacing = 0.01 m (particle_radius = 0.005 m)
    xs = np.linspace(-0.01, 0.01, 3, dtype=np.float32)
    grid_pts = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1).reshape(-1, 3)
    grid_pts[:, 2] += 0.1
    vels = np.zeros((2, grid_pts.shape[0], 3), dtype=np.float32)
    vels[0, :, 2] = -0.3
    vels[1, :, 2] = 0.2

    source = FluidParticleSource(positions=grid_pts, velocities=vels)
    config = DFSPHConfig(
        rest_density=1000.0,
        particle_radius=0.005,
        viscosity=0.05,
        viscosity_model=viscosity_model,
        substeps=2,
        max_neighbors=64,
        world_min=(-0.5, -0.5, -0.5),
        world_max=(0.5, 0.5, 0.5),
    )

    scene = Scene(num_envs=2, gravity=(0.0, 0.0, -9.81))
    scene.add_solver(MujocoEktroSolver())
    scene.add_box(name="floor_ref", half_extents=(0.2, 0.2, 0.01), pos=(0.0, 0.0, -0.2), static=True)
    sph = scene.add_solver(DFSPHSolver(config=config))
    water = scene.add_particles(name="water", source=source, solver=sph)
    scene.finalize(device=device)
    try:
        init_pos = water.get_positions().numpy().reshape(2, -1, 3).copy()
        assert init_pos.shape == (2, 27, 3)

        for _ in range(3):
            scene.step(dt=1.0 / 240.0)

        after_pos = water.get_positions().numpy().reshape(2, -1, 3).copy()
        assert np.all(np.isfinite(after_pos))
        assert float(after_pos[0, :, 2].mean()) < float(after_pos[1, :, 2].mean())

        if viscosity_model == "weiler2018":
            from alphacore_ektro.fluid_dynamics.sph import dfsph as ace_dfsph

            visc_bufs = ace_dfsph.viscosity_report_buffers(sph._sim)
            assert visc_bufs is not None
            assert np.all(visc_bufs.accepted.to_numpy() == 1)

        # Reordered subset read (1, 0)
        reordered = water.read("positions", env_ids=(1, 0))
        assert reordered.derived is True
        assert reordered.read_only is True
        reordered_np = reordered.numpy().reshape(2, -1, 3)
        np.testing.assert_allclose(reordered_np[0], after_pos[1], atol=1e-6)
        np.testing.assert_allclose(reordered_np[1], after_pos[0], atol=1e-6)

        # Partial reset of env 0 restores env 0 while leaving env 1 untouched
        scene.reset(env_ids=(0,))
        after_reset = water.get_positions().numpy().reshape(2, -1, 3).copy()
        np.testing.assert_allclose(after_reset[0], init_pos[0], atol=1e-6)
        np.testing.assert_allclose(after_reset[1], after_pos[1], atol=1e-6)
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_dfsph_solver_scene_coupled_moving_press(device: str) -> None:
    """End-to-end Scene test: MuJoCo moving platen drives DFSPHSolver via bind_boundary + substep interpolation."""
    import json
    from pathlib import Path

    import ektro as ek
    from pxr import Usd, UsdGeom

    fixtures = Path(__file__).parent.parent / "mpm" / "fixtures"
    case = json.loads((fixtures / "press.json").read_text())
    stage = Usd.Stage.Open(str(fixtures / case["asset"]))
    pts = np.asarray(UsdGeom.Points(stage.GetPrimAtPath(case["particle_source"])).GetPointsAttr().Get(), dtype=np.float32)

    source = FluidParticleSource(positions=pts)
    config = DFSPHConfig(
        rest_density=1000.0,
        particle_radius=0.001,
        viscosity=0.01,
        viscosity_model="explicit",
        substeps=2,
        max_neighbors=64,
        world_min=(-0.05, -0.05, -0.05),
        world_max=(0.05, 0.05, 0.05),
    )

    scene = Scene(num_envs=2, gravity=tuple(float(v) for v in case["gravity_m_s2"]))
    scene.add_solver(MujocoEktroSolver())
    press = scene.add_rigid(fixtures / case["asset"], name="press")
    sph = scene.add_solver(DFSPHSolver(config=config))
    sph.bind_boundary(press)
    water = scene.add_particles(name="water", source=source, solver=sph)
    scene.finalize(device=device)
    try:
        motion = case["prescribed_motion"]
        twist = [*motion["world_body_origin_velocity_m_s"], *motion["world_angular_velocity_rad_s"]]
        qvel_init = ek.array([twist, [0.0] * 6], dtype=ek.float32, device=device)
        scene.reset(initial={"press": {"qvel": qvel_init}})

        init_pos = water.get_positions().numpy().reshape(2, -1, 3).copy()
        for _ in range(10):
            scene.step(dt=1.0 / 2000.0)

        after_pos = water.get_positions().numpy().reshape(2, -1, 3).copy()
        assert np.all(np.isfinite(after_pos))
        # Env 0 platen is driven downward + rotating -> distinct fluid motion from Env 1
        assert float(np.abs(after_pos[0] - after_pos[1]).max()) > 1e-3

        # Partial reset of env 0 restores env 0 while leaving env 1 untouched
        scene.reset(env_ids=(0,))
        after_reset = water.get_positions().numpy().reshape(2, -1, 3).copy()
        np.testing.assert_allclose(after_reset[0], init_pos[0], atol=1e-6)
        np.testing.assert_allclose(after_reset[1], after_pos[1], atol=1e-6)
    finally:
        scene.close()


def test_open_bottom_config():
    assert DFSPHConfig().open_bottom is False
    with pytest.raises(TypeError, match="open_bottom"):
        DFSPHConfig(open_bottom="false")
    with pytest.raises(ValueError, match="spatial_reorder_interval"):
        DFSPHConfig(open_bottom=True, spatial_reorder_interval=2)


@pytest.mark.parametrize("device", get_devices())
@pytest.mark.parametrize("num_envs", [1, 2])
def test_open_bottom_tracks_entity_counts_and_selected_resets(device, num_envs):
    scene = Scene(num_envs=num_envs, gravity=(0.0, 0.0, -9.81))
    config = DFSPHConfig(
        particle_radius=0.002,
        world_min=(-0.1, -0.1, 0.0),
        world_max=(0.1, 0.1, 0.2),
        open_bottom=True,
        substeps=4,
        adaptive_execution="device" if device == "cpu" else "graph",
    )
    solver = scene.add_solver(DFSPHSolver(config=config))
    a = FluidParticleSource(positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]])
    b = FluidParticleSource(positions=[[0.05, 0.0, 0.0], [0.08, 0.0, 0.0]], active=[1, 0])
    water = scene.add_particles(name="water", source=a, solver=solver)
    drops = scene.add_particles(name="drops", source=b, solver=solver)

    def counts(entity):
        return entity.read("count").numpy().reshape(-1).tolist()

    try:
        scene.finalize(device=device)
        initial = water.get_positions().numpy().copy()
        assert counts(water) == [2] * num_envs
        assert counts(drops) == [1] * num_envs
        for _ in range(2):
            scene.step(dt=1.0 / 240.0, env_ids=(0,))
        assert counts(water) == [1] + [2] * (num_envs - 1)
        assert counts(drops) == [0] + [1] * (num_envs - 1)
        assert water.read("active").numpy().reshape(num_envs, -1)[0].tolist() == [0, 1]
        assert drops.read("active").numpy().reshape(num_envs, -1)[0].tolist() == [0, 0]
        xyz = water.get_positions().numpy().reshape(num_envs, 2, 3)
        assert xyz[0, 0, 2] < -4 * config.particle_radius
        assert 0 < xyz[0, 1, 2] < 0.1
        if num_envs > 1:
            assert xyz[1].tolist() == initial.reshape(num_envs, 2, 3)[1].tolist()
        scene.step(dt=1.0 / 240.0)
        scene.reset(env_ids=(0,))
        assert counts(water) == [2] + [1] * (num_envs - 1)
        assert counts(drops) == [1] + [0] * (num_envs - 1)
        scene.reset()
        assert counts(water) == [2] * num_envs
        assert counts(drops) == [1] * num_envs
        assert water.get_positions().numpy().tolist() == initial.tolist()
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_open_bottom_empty_rows_survive_graph_replay_and_reset(device):
    scene = Scene(num_envs=2, gravity=(0.0, 0.0, -9.81))
    config = DFSPHConfig(
        particle_radius=0.002,
        world_min=(-0.1, -0.1, 0.0),
        world_max=(0.1, 0.1, 0.2),
        open_bottom=True,
        substeps=4,
        adaptive_execution="device" if device == "cpu" else "graph",
    )
    solver = scene.add_solver(DFSPHSolver(config=config))
    source = FluidParticleSource(positions=[[0.0, 0.0, 0.00001]])
    water = scene.add_particles(name="water", source=source, solver=solver)
    try:
        scene.finalize(device=device)
        for _ in range(3):
            scene.step(dt=1.0 / 240.0)
        assert water.read("count").numpy().reshape(-1).tolist() == [0, 0]
        assert water.read("active").numpy().reshape(-1).tolist() == [0, 0]
        scene.reset(env_ids=(1,))
        assert water.read("count").numpy().reshape(-1).tolist() == [0, 1]
        scene.step(dt=1.0 / 240.0)
        assert water.read("count").numpy().reshape(-1).tolist() == [0, 0]
    finally:
        scene.close()
