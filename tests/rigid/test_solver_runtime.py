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

"""Runtime semantics for SolverMuJoCo: selected step/reset, mocap, graph reuse, and writeback."""

from dataclasses import replace

import ektro as ek
import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import MujocoBuildConfig, MujocoEktroSolver, Scene, SolverMuJoCo
from lambdasim.assets.rigid.description import Actuator


@pytest.mark.parametrize("device", get_devices())
def test_layout_quaternion_and_write_survive_invalidation(device):
    scene = Scene(num_envs=4)
    a = scene.add_sphere("a", pos=(-0.2, 0, 0.5), radius=0.04)
    b = scene.add_sphere("b", pos=(0.2, 0, 0.5), radius=0.04)
    solver = scene.add_solver(SolverMuJoCo())
    scene.finalize(device=device)
    try:
        assert scene.sim_data.binding(a.name, "qpos").shape_tail == (7,)
        stale = a.get_qpos()
        untouched = b.get_qpos().numpy().copy()
        scene.invalidate()
        with pytest.raises(RuntimeError, match="stale"):
            stale.numpy()
        # Derived entity views refresh automatically when the scene advances and scatter on assign.
        held_pose_view = b.get_link_poses()
        held_qpos_view = a.get_qpos(env_ids=(3, 0))
        pose = np.array([[-0.2, 0, 0.5, 0, 0, 0, 1], [-0.3, 0, 0.55, 0, 0, 0.6, 0.8]], dtype=np.float32)
        source = ek.array(pose, dtype=ek.float32, device=device)
        held_qpos_view.assign(source)
        scene.forward()
        np.testing.assert_allclose(held_qpos_view.numpy(), pose)
        np.testing.assert_allclose(a.get_link_poses(env_ids=(3, 0)).numpy()[:, 0], pose, atol=1e-6)
        np.testing.assert_array_equal(b.get_qpos().numpy(), untouched)
        np.testing.assert_allclose(solver.ektro_data.qpos.numpy()[0, :7], pose[1, [0, 1, 2, 6, 3, 4, 5]])
        z_before = held_pose_view.numpy()[0, 0, 2]
        scene.step(dt=0.02)
        assert held_pose_view.numpy()[0, 0, 2] < z_before
    finally:
        scene.close()


def _position_drive(desc):
    joint = replace(
        desc.joints[0], joint_type="hinge", axis=(0.0, 0.0, 1.0), initial_position=(0.25,), velocity_limit=1.0
    )
    drive = Actuator("/motor", joint.path, "position", stiffness=10.0, damping=1.0, target_position=(0.8,))
    initial_state = replace(desc.initial_state, joint_positions=((joint.path, (0.25,)),))
    return replace(desc, joints=(joint,), actuators=(drive,), initial_state=initial_state)


@pytest.mark.parametrize("device", get_devices())
def test_reset_restores_authored_targets_and_selected_step_freezes_siblings(device):
    scene = Scene(num_envs=2)
    entity = scene.add_box("driven", half_extents=(0.04, 0.02, 0.03), pos=(0, 0, 0.5))
    use_graph = ek.graph_capabilities(device).capture_replay
    solver = scene.add_solver(SolverMuJoCo(configure_dynamics=_position_drive, use_graph=use_graph))
    scene.finalize(device=device)
    try:
        assert len(entity.actuated_joint_paths) == 1
        assert len(entity.get_dof_limits(actuated_only=True)) == 1
        graph = solver.runtime.step_graph

        scene.reset()
        np.testing.assert_allclose(entity.read("joint_target_pos").numpy(), 0.8)
        entity.set_joint_targets(np.array([[1.1], [1.5]], dtype=np.float32))
        qpos_before = entity.get_qpos().numpy().copy()
        time_before = solver.ektro_data.time.numpy().copy()

        # Selected-world step advances ENV 1 only while keeping ENV 0 frozen and reusing step_graph.
        scene.step(dt=0.01, env_ids=(1,))
        if use_graph:
            assert solver.runtime.step_graph is graph
        np.testing.assert_array_equal(solver.ektro_data.time.numpy()[0], time_before[0])
        np.testing.assert_allclose(solver.ektro_data.time.numpy()[1], time_before[1] + 0.01, atol=1e-6)
        np.testing.assert_array_equal(entity.get_qpos().numpy()[0], qpos_before[0])
        assert not np.allclose(entity.get_qpos().numpy()[1], qpos_before[1])
        np.testing.assert_allclose(solver.runtime.applied_position_targets.numpy()[0, 0], 0.25)

        scene.step(dt=0.01)
        if use_graph:
            assert solver.runtime.step_graph is graph
        previous = solver.runtime.applied_position_targets.numpy()[1].copy()
        ctrl = solver.ektro_data.ctrl.numpy()[1].copy()
        scene.reset(env_ids=(0,))
        np.testing.assert_allclose(entity.read("joint_target_pos").numpy()[:, 0], [0.8, 1.5])
        np.testing.assert_allclose(solver.runtime.requested_actuator_ctrl.numpy()[:, 0], [0.8, 1.5])
        np.testing.assert_allclose(solver.ektro_data.ctrl.numpy()[:, 0], [0.8, ctrl[0]])
        np.testing.assert_allclose(solver.runtime.applied_position_targets.numpy()[:, 0], [0.25, previous[0]])
        np.testing.assert_allclose(entity.get_qpos(env_ids=(0,)).numpy(), 0.25)
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_entity_mocap_target_drives_native_world(device):
    scene = Scene(num_envs=2)
    entity = scene.add_sphere("driven", radius=0.04, pos=(0, 0, 0.5))
    config = MujocoBuildConfig(mocap_body_paths=(entity.name,))
    solver = scene.add_solver(SolverMuJoCo(build_config=config))
    scene.finalize(device=device)
    try:
        initial = entity.read("body_target_pose_xyzw").numpy().copy()
        target = initial[[1]].copy()
        target[0, 0, 0] = 0.1
        entity.write("body_target_pose_xyzw", target, env_ids=(1,))
        scene.step(dt=0.005)
        np.testing.assert_allclose(solver.ektro_data.mocap_pos.numpy()[:, 0, 0], [0, 0.1])
        scene.reset(env_ids=(0,))
        np.testing.assert_allclose(entity.read("body_target_pose_xyzw").numpy()[1:], target)
        scene.reset(env_ids=(1,))
        np.testing.assert_allclose(entity.read("body_target_pose_xyzw").numpy(), initial)
        np.testing.assert_allclose(solver.ektro_data.mocap_pos.numpy()[:, 0, 0], [0, 0])
    finally:
        scene.close()


@pytest.mark.parametrize(
    "device", [d for d in get_devices() if ek.graph_capabilities(d).capture_replay]
)
def test_in_place_reset_reuses_captured_step_graph(device):
    scene = Scene(num_envs=2)
    scene.add_table(pos=(0, 0, 0.5), height=0.5)
    a = scene.add_sphere("a", radius=0.04, pos=(0, 0, 0.6))
    solver = scene.add_solver(SolverMuJoCo(build_config=MujocoBuildConfig(nconmax=24, njmax=64), use_graph=True))
    scene.finalize(device=device)
    try:
        graph = solver.runtime.step_graph
        assert graph is not None
        for index in range(32):
            scene.reset(env_ids=(index % 2,) if index % 3 else None)
            scene.step(dt=0.005)
            assert solver.runtime.step_graph is graph
        assert np.isfinite(a.get_qpos().numpy()).all()
    finally:
        scene.close()


def test_lazy_frozen_buffers_broadcast_initial_and_defer_forward():
    scene = Scene(num_envs=4)
    scene.add_table(pos=(0, 0, 0.5), height=0.5)
    a = scene.add_sphere("a", radius=0.04, pos=(-0.15, 0, 0.6))
    b = scene.add_sphere("b", radius=0.04, pos=(0.15, 0, 0.6))
    solver = scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=20, njmax=60)))
    scene.finalize(device="cpu")
    try:
        assert solver.runtime.frozen_time is None
        assert solver.runtime.initial_qpos.shape[0] == 1
        assert solver.runtime.initial_qvel.shape[0] == 1

        scene.step(dt=0.01)
        assert solver.runtime.frozen_time is None

        # Batch free-joint poses with defer_forward=True, then run a single forward().
        pose_a = np.tile(np.array([-0.25, 0.0, 0.7, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
        pose_b = np.tile(np.array([0.25, 0.0, 0.7, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
        a.set_root_pose(pose_a, defer_forward=True)
        b.set_root_pose(pose_b, defer_forward=True)
        scene.forward()
        np.testing.assert_allclose(a.get_link_poses().numpy()[:, 0, :3], pose_a[:, :3], atol=1e-5)
        np.testing.assert_allclose(b.get_link_poses().numpy()[:, 0, :3], pose_b[:, :3], atol=1e-5)

        # Partial step lazily allocates frozen buffers and freezes unselected rows.
        before_row3 = a.get_qpos(env_ids=[3]).numpy().copy()
        scene.step(dt=0.01, env_ids=[0, 1])
        assert solver.runtime.frozen_time is not None
        np.testing.assert_array_equal(a.get_qpos(env_ids=[3]).numpy(), before_row3)

        # Partial reset restores from [1, D] broadcast initial snapshot.
        scene.reset(env_ids=[0])
        np.testing.assert_allclose(a.get_qpos(env_ids=[0]).numpy()[0, :3], [-0.15, 0.0, 0.6], atol=1e-5)
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_step_kinematics_writeback_graph_com_pos_and_ready_revision(device):
    scene = Scene(num_envs=2)
    box = scene.add_box("spin_box", half_extents=(0.05, 0.05, 0.05), pos=(0.2, 0.0, 0.6))
    use_graph = ek.graph_capabilities(device).capture_replay
    solver = scene.add_solver(
        MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=8, njmax=32), use_graph=use_graph)
    )
    scene.finalize(device=device)
    try:
        if use_graph:
            assert solver.runtime.kinematics_writeback_graph is not None
        # Give the free body both linear and angular velocity so subtree_com matters.
        init_vel = np.array([[0.3, -0.2, 0.1, 1.5, -2.0, 3.0], [0.0, 0.4, -0.1, -1.0, 2.5, -1.5]], dtype=np.float32)
        scene.sim_data.write("spin_box", "qvel", init_vel)
        rev_before_step = scene.sim_data.revision
        scene.step(dt=0.01)
        assert scene.sim_data.revision > rev_before_step

        # Compare body_qd against a fresh forward computation at the post-step qpos/qvel.
        body_qd_after_step = box.read("body_qd").numpy().copy()
        scene.forward()
        body_qd_after_forward = box.read("body_qd").numpy().copy()
        np.testing.assert_allclose(body_qd_after_step, body_qd_after_forward, atol=1e-5)

        rev_before_reset = scene.sim_data.revision
        scene.reset()
        assert scene.sim_data.revision > rev_before_reset
    finally:
        scene.close()


def test_step_caches_substep_dt_and_skips_velocity_limit_kernel_when_unbounded(monkeypatch):
    from lambdasim.solvers.mujoco import solver as solver_mod

    def add_unbounded_drive(desc):
        joint = replace(desc.joints[0], joint_type="hinge", axis=(0.0, 0.0, 1.0), velocity_limit=None)
        drive = Actuator("/motor", joint.path, "position", stiffness=10.0, damping=1.0, target_position=(0.5,))
        return replace(desc, joints=(joint,), actuators=(drive,))

    scene = Scene(num_envs=2)
    scene.add_box("box", half_extents=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.5))
    solver = scene.add_solver(
        MujocoEktroSolver(
            build_config=MujocoBuildConfig(nconmax=8, njmax=32),
            configure_dynamics=add_unbounded_drive,
        )
    )
    scene.finalize(device="cpu")
    try:
        assert solver.runtime.has_velocity_limits is False
        fill_calls = []
        orig_fill = solver_mod.ek.fill

        def tracked_fill(array, value, *args, **kwargs):
            if array is solver.runtime.ektro_model.opt.timestep:
                fill_calls.append(value)
            return orig_fill(array, value, *args, **kwargs)

        limit_launches = []
        orig_launch = solver_mod.ek.launch

        def tracked_launch(kernel, *args, **kwargs):
            if kernel is solver_mod._limit_actuator_control_kernel:
                limit_launches.append(1)
            return orig_launch(kernel, *args, **kwargs)

        monkeypatch.setattr(solver_mod.ek, "fill", tracked_fill)
        monkeypatch.setattr(solver_mod.ek, "launch", tracked_launch)

        scene.step(dt=0.01)
        scene.step(dt=0.01)
        scene.step(dt=0.02)
        scene.step(dt=0.02)

        assert fill_calls == [0.01, 0.02]
        assert limit_launches == []
        np.testing.assert_allclose(solver.ektro_data.ctrl.numpy(), 0.5, atol=1e-6)
    finally:
        scene.close()
