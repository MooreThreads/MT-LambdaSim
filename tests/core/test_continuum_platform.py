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

"""Unit tests for the shared v0.7 continuum platform contracts (Step 2)."""

from __future__ import annotations

import math

import ektro as ek
import numpy as np
import pytest

from lambdasim import (
    AssetFilter,
    BaseSolver,
    ParticleEntity,
    RigidBoundaryMeshBinding,
    Scene,
    SimData,
)
from lambdasim.solvers.couplers.rigid_continuum import _write_interpolated_boundary_motion


class _FakeEvent:
    def __init__(self) -> None:
        self.wait_count = 0

    def wait(self) -> None:
        self.wait_count += 1


class _DummyParticleSolver(BaseSolver):
    name = "dummy_particle"
    entity_kinds = frozenset({"particle"})

    def __init__(self, *, fail_on_step: bool = False) -> None:
        self.fail_on_step = fail_on_step
        self.steps = 0
        self.resets = 0

    def step(self, ctx) -> None:
        self.steps += 1
        if self.fail_on_step:
            raise RuntimeError("injected downstream particle failure")

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        self.resets += 1


def test_simdata_consumer_leases_wait_all_events_for_same_consumer_name() -> None:
    sim_data = SimData(device="cpu", num_envs=2)
    e1 = _FakeEvent()
    e2 = _FakeEvent()
    sim_data.record_consumer_done("particle_surface", e1)
    sim_data.record_consumer_done("particle_surface", e2)
    sim_data.wait_consumers()
    assert e1.wait_count == 1
    assert e2.wait_count == 1


def test_simdata_group_storage_strict_rejects_wrong_owner() -> None:
    sim_data = SimData(device="cpu", num_envs=2)
    arr = ek.zeros((2, 3), dtype=ek.float32, device="cpu")
    sim_data.bind_group("/cup", "physics", "body_q", arr, (0, 1, 2), owner="mujoco")
    assert sim_data.group_storage("physics", "body_q", owner="mujoco", strict=True) is arr
    with pytest.raises(KeyError):
        sim_data.group_storage("physics", "body_q", owner="other", strict=True)


def test_simdata_packed_span_subset_read_and_read_only() -> None:
    sim_data = SimData(device="cpu", num_envs=3)
    # 3 envs with capacities 2, 1, 3 -> total 6 slots
    data = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.1, 0.0, 0.0],
            [2.2, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    sim_data.register_field(
        "/water",
        "positions",
        data,
        mode="packed_span",
        owner="dfsph",
        offsets=(0, 2, 3),
        counts=(2, 1, 3),
    )
    full_view = sim_data.view("/water", "positions")
    assert full_view.derived is False
    assert full_view.read_only is True
    with pytest.raises(PermissionError):
        full_view.assign(data)

    subset = sim_data.view("/water", "positions", env_ids=(2, 0))
    assert subset.derived is True
    assert subset.read_only is True
    assert subset.binding.offsets == (0, 3)
    assert subset.binding.counts == (3, 2)
    expected = np.concatenate([data[3:6], data[0:2]], axis=0)
    np.testing.assert_allclose(subset.numpy(), expected)
    with pytest.raises(PermissionError):
        subset.assign(expected)


def test_scene_add_particles_bind_boundary_and_failure_sealing() -> None:
    scene = Scene(num_envs=2)
    upstream = _DummyParticleSolver(fail_on_step=False)
    upstream.name = "upstream_rigid"
    downstream = _DummyParticleSolver(fail_on_step=True)
    scene.add_solver(upstream)
    scene.add_solver(downstream)

    downstream.bind_boundary("cup", filter=AssetFilter(root="/Vessel/fluid_collision"))
    assert len(downstream.boundary_declarations) == 1

    water = scene.add_particles(name="water", source={"kind": "dummy"}, solver=downstream)
    assert isinstance(water, ParticleEntity)
    assert water.solver is downstream

    scene.finalize(device="cpu")
    rev_before = scene.sim_data.revision

    with pytest.raises(RuntimeError, match="injected downstream particle failure"):
        scene.step(dt=1.0 / 60.0)
    assert scene.sim_data.revision == rev_before

    # Sealed: subsequent step and partial reset are rejected until full reset
    with pytest.raises(RuntimeError, match="sealed"):
        scene.step(dt=1.0 / 60.0)
    with pytest.raises(RuntimeError, match="sealed"):
        scene.reset(env_ids=(0,))

    downstream.fail_on_step = False
    scene.reset()
    scene.step(dt=1.0 / 60.0)
    assert scene.sim_data.revision == rev_before + 2
    scene.close()


def test_rigid_boundary_mesh_binding_validation() -> None:
    binding = RigidBoundaryMeshBinding(
        entity_path="cup",
        variant_index=0,
        source_prim_path="/Vessel/fluid_collision",
        positions=None,
        triangles=None,
        mesh_cache_key="mesh-sha256-abc",
        body=None,
    )
    assert binding.is_static is True

    with pytest.raises(ValueError, match="unit quaternion"):
        RigidBoundaryMeshBinding(
            entity_path="cup",
            variant_index=0,
            source_prim_path="/Vessel/fluid_collision",
            positions=None,
            triangles=None,
            mesh_cache_key="mesh-sha256-abc",
            body="cup_body",
            body_from_mesh_quat=(0.0, 0.0, 0.0, 2.0),
        )


def test_interpolated_boundary_motion_kernel() -> None:
    device = "cpu"
    # 2 envs, 1 body, 1 slot
    # Env 0: translates from (0,0,0) to (1,0,0), rotates 0 -> 90 deg about Z (with negated end quat to test shortest arc)
    # Env 1: paused (execution_mask=0), must remain untouched
    s45 = math.sin(math.pi / 4.0)
    c45 = math.cos(math.pi / 4.0)
    q_start = np.zeros((2, 1, 7), dtype=np.float32)
    q_start[0, 0] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    q_end = np.zeros((2, 1, 7), dtype=np.float32)
    # Negated hemisphere quaternion for +90 deg about Z: -(0, 0, sin(pi/4), cos(pi/4))
    q_end[0, 0] = [1.0, 0.0, 0.0, 0.0, 0.0, -s45, -c45]

    qd_start = np.zeros((2, 1, 6), dtype=np.float32)
    qd_start[0, 0] = [1.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    qd_end = np.zeros((2, 1, 6), dtype=np.float32)
    qd_end[0, 0] = [3.0, 0.0, 0.0, 0.0, 0.0, 2.0]

    out_pos = ek.array([[9.0, 9.0, 9.0], [7.0, 7.0, 7.0]], dtype=ek.vec3, device=device)
    out_rot = ek.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=ek.vec4, device=device)
    out_vel = ek.zeros(2, dtype=ek.vec3, device=device)
    out_ang = ek.zeros(2, dtype=ek.vec3, device=device)

    ek.launch(
        _write_interpolated_boundary_motion,
        dim=(2, 1),
        args=[
            ek.array(q_start, dtype=ek.float32, device=device),
            ek.array(q_end, dtype=ek.float32, device=device),
            ek.array(qd_start, dtype=ek.float32, device=device),
            ek.array(qd_end, dtype=ek.float32, device=device),
            ek.array([0, 1], dtype=ek.int32, device=device),
            ek.array([0, 0], dtype=ek.int32, device=device),
            ek.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=ek.vec3, device=device),
            ek.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=ek.vec4, device=device),
            ek.array([0, 0], dtype=ek.int32, device=device),
            ek.array([1, 0], dtype=ek.int32, device=device),
            1,
            0.5,
            out_pos,
            out_rot,
            out_vel,
            out_ang,
        ],
        device=device,
    )

    pos = out_pos.numpy()
    vel = out_vel.numpy()
    ang = out_ang.numpy()
    # At alpha=0.5: origin=(0.5,0,0), angle=+45 deg about Z, local offset=(0.1,0,0) -> rotated=(0.1*cos45, 0.1*sin45, 0)
    expected_offset = np.array([0.1 * c45, 0.1 * s45, 0.0], dtype=np.float32)
    np.testing.assert_allclose(pos[0], np.array([0.5, 0.0, 0.0]) + expected_offset, atol=1e-5)
    # Velocity at origin=(2,0,0), omega=(0,0,2) -> v(P) = (2,0,0) + (0,0,2) x offset
    expected_vel = np.array([2.0, 0.0, 0.0]) + np.cross(np.array([0.0, 0.0, 2.0]), expected_offset)
    np.testing.assert_allclose(vel[0], expected_vel, atol=1e-5)
    np.testing.assert_allclose(ang[0], np.array([0.0, 0.0, 2.0]), atol=1e-5)
    # Env 1 paused: untouched
    np.testing.assert_allclose(pos[1], np.array([7.0, 7.0, 7.0]), atol=1e-6)


def test_minimal_continuum_api_box_sampling_and_auto_grid() -> None:
    from lambdasim import (
        BoxSampling,
        DFSPHConfig,
        DFSPHSolver,
        MPMLiteConfig,
        MPMLiteSolver,
        MujocoEktroSolver,
        elastic_material,
    )

    # Minimal MPM scene: no manual meshgrid, no manual Lamé constants, no manual grid_origin/resolution
    mpm_scene = Scene(num_envs=2)
    mpm_scene.add_solver(MujocoEktroSolver())
    mpm_scene.add_box(name="floor", half_extents=(0.2, 0.2, 0.01), pos=(0.0, 0.0, -0.05), static=True)
    solid = mpm_scene.add_solver(
        MPMLiteSolver(
            config=MPMLiteConfig(
                grid_spacing=0.005,
                materials=(elastic_material(youngs_modulus=1e5, poissons_ratio=0.3, density=1000.0),),
            )
        )
    )
    block = mpm_scene.add_particles(
        name="block",
        source=BoxSampling(lower=(0.0, 0.0, 0.02), upper=(0.01, 0.01, 0.03), spacing=0.005),
        solver=solid,
    )
    mpm_scene.finalize(device="cpu")
    try:
        mpm_scene.step(dt=5e-5)
        assert block.get_positions().numpy().shape == (2 * 27, 3)
    finally:
        mpm_scene.close()

    # Minimal SPH scene: BoxSampling directly into DFSPHSolver
    sph_scene = Scene(num_envs=2)
    sph_scene.add_solver(MujocoEktroSolver())
    sph_scene.add_box(name="floor", half_extents=(0.2, 0.2, 0.01), pos=(0.0, 0.0, -0.05), static=True)
    sph = sph_scene.add_solver(DFSPHSolver(config=DFSPHConfig(particle_radius=0.005)))
    water = sph_scene.add_particles(
        name="water",
        source=BoxSampling(lower=(-0.01, -0.01, 0.05), upper=(0.01, 0.01, 0.07), spacing=0.01),
        solver=sph,
    )
    sph_scene.finalize(device="cpu")
    try:
        sph_scene.step(dt=1.0 / 240.0)
        assert water.get_positions().numpy().shape == (2 * 27, 3)
    finally:
        sph_scene.close()


def test_particle_entity_extract_surface_mpm_and_sph() -> None:
    from ektro.tests.devices import get_devices

    from lambdasim import (
        BoxSampling,
        DFSPHConfig,
        DFSPHSolver,
        MPMLiteConfig,
        MPMLiteSolver,
        MujocoEktroSolver,
        elastic_material,
    )
    from lambdasim.geometry import ParticleSurface, SurfaceMesh, SurfaceMeshBatch

    # 1. Single-env MPM on CPU (auto-resolves rest_volume, returns SurfaceMesh + caches per revision)
    mpm_scene = Scene(num_envs=1)
    mpm_scene.add_solver(MujocoEktroSolver())
    mpm_scene.add_box(name="floor", half_extents=(0.2, 0.2, 0.01), pos=(0.0, 0.0, -0.05), static=True)
    solid = mpm_scene.add_solver(
        MPMLiteSolver(
            config=MPMLiteConfig(
                grid_spacing=0.005,
                materials=(elastic_material(youngs_modulus=1e5, poissons_ratio=0.3),),
            )
        )
    )
    block = mpm_scene.add_particles(
        name="block",
        source=BoxSampling(lower=(0.0, 0.0, 0.02), upper=(0.01, 0.01, 0.03), spacing=0.005),
        solver=solid,
    )
    mpm_scene.finalize(device="cpu")
    try:
        surf = ParticleSurface(bounds=((-0.04, -0.04, -0.02), (0.06, 0.06, 0.08)), voxel_size=0.005, support_radius=0.015)
        mesh1 = block.extract_surface(surf)
        mesh2 = block.extract_surface(surf)
        assert isinstance(mesh1, SurfaceMesh)
        assert mesh1 is mesh2  # Cached for same (generation, revision)
        assert mesh1.vertices.size > 0 and mesh1.indices.size > 0
        mpm_scene.step(dt=5e-5)
        mesh3 = block.extract_surface(surf)
        assert mesh3 is not mesh1  # Invalidated on new revision
    finally:
        mpm_scene.close()

    # 2. Multi-env DFSPH on GPU (auto-resolves scalar volume, returns SurfaceMeshBatch)
    gpu_devices = [d for d in get_devices() if d.startswith(("vulkan:", "musa:"))]
    if gpu_devices:
        dev = gpu_devices[0]
        sph_scene = Scene(num_envs=2)
        sph_scene.add_solver(MujocoEktroSolver())
        sph_scene.add_box(name="floor", half_extents=(0.2, 0.2, 0.01), pos=(0.0, 0.0, -0.05), static=True)
        sph = sph_scene.add_solver(DFSPHSolver(config=DFSPHConfig(particle_radius=0.005)))
        water = sph_scene.add_particles(
            name="water",
            source=BoxSampling(lower=(-0.01, -0.01, 0.05), upper=(0.01, 0.01, 0.07), spacing=0.01),
            solver=sph,
        )
        sph_scene.finalize(device=dev)
        try:
            surf = ParticleSurface(bounds=((-0.06, -0.06, 0.0), (0.06, 0.06, 0.12)), voxel_size=0.006, support_radius=0.02)
            sph_scene.step(dt=1.0 / 240.0)
            batch = water.extract_surface(surf)
            assert isinstance(batch, SurfaceMeshBatch)
            vr = batch.vertex_ranges.to_numpy()
            tr = batch.triangle_ranges.to_numpy()
            assert vr.shape == (2, 2) and tr.shape == (2, 2)
            assert int(vr[0, 1] - vr[0, 0]) > 0 and int(tr[0, 1] - tr[0, 0]) > 0
            assert int(vr[1, 1] - vr[1, 0]) > 0 and int(tr[1, 1] - tr[1, 0]) > 0
            # Single non-zero env subset must resolve its sliced binding counts without IndexError
            env1_mesh = water.extract_surface(surf, env_ids=(1,))
            assert isinstance(env1_mesh, SurfaceMesh)
            assert env1_mesh.vertices.size > 0 and env1_mesh.indices.size > 0
        finally:
            sph_scene.close()
