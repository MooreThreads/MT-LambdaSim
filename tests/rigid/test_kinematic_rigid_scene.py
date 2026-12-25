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

"""Tests for pure-kinematic rigid scenes (kinematic=True), RigidEntity.set_qpos, and revision sync."""

from __future__ import annotations

import math

import ektro as ek
from ektro.tests.devices import get_devices
import pytest

import lambdasim as ls
from lambdasim.kinematics import IKSolver

FR3_USD = "assets/robots/fr3/fr3_franka_hand.usda"
FR3_HOME = (0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.04, 0.04)
FR3_ALT = (0.5, -0.2, 0.3, -1.8, -0.2, 1.4, 0.2, 0.02, 0.02)


@pytest.mark.parametrize("device", get_devices())
def test_kinematic_rigid_scene_lifecycle_and_revision(device: str) -> None:
    scene = ls.Scene(num_envs=4)
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    assert robot.kinematic is True

    ready = scene.finalize(device=device)
    try:
        assert ready.plan.solvers == ()
        assert len(robot.link_paths) == 14
        assert len(robot.joint_paths) == 9
        assert len(robot.actuated_joint_paths) == 9

        # SimData group storage must expose body_q identically to dynamics scenes for renderers.
        body_q_storage = scene.sim_data.group_storage("physics", "body_q")
        assert tuple(body_q_storage.shape) == (4, 14, 7)
        assert str(body_q_storage.device) == device

        rev0 = scene.sim_data.revision
        # defer_forward=True writes qpos without running forward; calling scene.forward() bumps revision.
        robot.set_qpos([FR3_HOME] * 4, defer_forward=True)
        poses_before = robot.get_link_poses().refresh().to_list()
        scene.forward()
        rev1 = scene.sim_data.revision
        assert rev1 > rev0
        poses_after = robot.get_link_poses().refresh().to_list()
        assert poses_after != poses_before

        # Single-env 1D set_qpos updates only env 2 and refreshes body_q + revision immediately.
        rev_before_env2 = scene.sim_data.revision
        robot.set_qpos(FR3_ALT, env_ids=(2,))
        assert scene.sim_data.revision > rev_before_env2
        q_all = robot.get_qpos().refresh().to_list()
        assert all(math.isclose(a, b, abs_tol=1.0e-5) for a, b in zip(q_all[2], FR3_ALT))
        assert all(math.isclose(a, b, abs_tol=1.0e-5) for a, b in zip(q_all[0], FR3_HOME))
        poses_after_env2 = robot.get_link_poses().refresh().to_list()
        assert poses_after_env2[2] != poses_after[2]
        assert poses_after_env2[0] == poses_after[0]

        # Partial reset restores only env 2 to initial_qpos without disturbing env 0.
        scene.reset(env_ids=(2,))
        q_post_reset = robot.get_qpos().refresh().to_list()
        assert all(math.isclose(a, 0.0, abs_tol=1.0e-5) for a in q_post_reset[2])
        assert all(math.isclose(a, b, abs_tol=1.0e-5) for a, b in zip(q_post_reset[0], FR3_HOME))

        # Scene.step(dt=...) triggers pre_step callbacks and advances revision without dynamics drift.
        seen_times: list[float] = []

        def on_pre_step(ctx: ls.StepContext) -> None:
            seen_times.append(ctx.time)

        scene.subscribe_pre_step(on_pre_step)
        rev_pre_step = scene.sim_data.revision
        scene.step(dt=1.0 / 60.0)
        assert len(seen_times) == 1
        assert math.isclose(seen_times[0], 1.0 / 60.0, abs_tol=1.0e-7)
        assert scene.sim_data.revision > rev_pre_step
        assert all(math.isclose(a, b, abs_tol=1.0e-5) for a, b in zip(robot.get_qpos().refresh().to_list()[0], FR3_HOME))
    finally:
        scene.close()


def test_kinematic_scene_error_contracts() -> None:
    # static=True and kinematic=True are mutually exclusive.
    scene_mut = ls.Scene()
    with pytest.raises(ValueError, match="mutually exclusive"):
        scene_mut.add_rigid(FR3_USD, name="fr3", static=True, kinematic=True)

    # kinematic=False without a rigid solver still fails with RuntimeError.
    scene_no_solver = ls.Scene()
    scene_no_solver.add_rigid(FR3_USD, name="fr3", kinematic=False)
    with pytest.raises(RuntimeError, match="no matching solver"):
        scene_no_solver.finalize(device="cpu")

    # Mixing kinematic=True with MujocoEktroSolver fails explicitly with NotImplementedError.
    scene_mixed = ls.Scene()
    scene_mixed.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene_mixed.add_solver(ls.MujocoEktroSolver())
    with pytest.raises(NotImplementedError, match="kinematic=True"):
        scene_mixed.finalize(device="cpu")


def test_kinematic_rigid_viewport_sync_updates_transforms() -> None:
    pytest.importorskip("PySide6")
    pytest.importorskip("lambda_engine.editor")
    from lambda_engine.editor.sim_viewport_sync import SceneSimViewportSync
    from lambda_engine.editor.viewport_adapter import SceneViewportAdapter

    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene.finalize(device="cpu")
    ik = IKSolver(
        robot,
        ee_links="fr3_hand_tcp",
        active_joints=("fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4", "fr3_joint5", "fr3_joint6", "fr3_joint7"),
    )
    try:
        snapshot = SceneViewportAdapter.build_snapshot(scene)
        sync = SceneSimViewportSync(scene, env_index=0)

        robot.set_qpos((FR3_HOME,))
        frame_a = sync.sync(snapshot)
        assert frame_a is not None
        assert frame_a.sim_revision == scene.sim_data.revision
        overrides_a = dict(snapshot.transform_state._runtime_matrices)
        assert len(overrides_a) > 0

        ee0 = ik.compute_ee_poses()[0, 0]
        rows = ee0.to_list()
        rows[0][3] += 0.08
        rows[1][3] += 0.06
        res = ik.solve(ek.mat44(rows))
        assert res.success.to_list() == [1]
        robot.set_qpos(res.joint_positions)

        frame_b = sync.sync(snapshot)
        assert frame_b is not None
        assert frame_b.sim_revision > frame_a.sim_revision
        overrides_b = dict(snapshot.transform_state._runtime_matrices)
        assert overrides_b != overrides_a
    finally:
        ik.close()
        scene.close()
