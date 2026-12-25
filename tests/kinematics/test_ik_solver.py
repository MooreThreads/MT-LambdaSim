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

"""Cross-device unit and integration tests for pure-Ektro IKSolver (Requirement 1)."""

from __future__ import annotations

import itertools
import math

import ektro as ek
from ektro.tests.devices import get_devices
import pytest

import lambdasim as ls
from lambdasim.kinematics import IKSolver

FR3_USD = "assets/robots/fr3/fr3_franka_hand.usda"
GO2_USD = "assets/robots/go2/usd/go2.usd"
FR3_ARM = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)
FR3_HOME = (0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.04, 0.04)


def _offset_mat44(
    base: ek.mat44,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    rot_z: float = 0.0,
) -> ek.mat44:
    rows = base.to_list()
    rows[0][3] += dx
    rows[1][3] += dy
    rows[2][3] += dz
    mat = ek.mat44(rows)
    if rot_z != 0.0:
        q = ek.math.quat_from_axis_angle(ek.vec3(0.0, 0.0, 1.0), rot_z)
        delta = ek.math.transform_to_matrix(ek.transform(ek.vec3(0.0), q))
        pos = (float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]))
        rot_only = ek.mat44(
            [
                [float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2]), 0.0],
                [float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2]), 0.0],
                [float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2]), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        rotated = delta @ rot_only
        out = rotated.to_list()
        out[0][3], out[1][3], out[2][3] = pos
        return ek.mat44(out)
    return mat


@pytest.mark.parametrize("device", get_devices())
def test_single_ee_6dof_solve_and_actuated_alignment(device: str) -> None:
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene.finalize(device=device)
    robot.set_qpos((FR3_HOME,))
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM)
    try:
        start = ik.compute_ee_poses()[0, 0]
        target = _offset_mat44(start, dx=0.06, dy=0.09, dz=-0.05, rot_z=0.25)

        # Solve from ek.mat44
        res = ik.solve(target)
        assert res.success.to_list() == [1]
        assert res.position_error.to_list()[0] < 1.0e-3
        assert res.rotation_error.to_list()[0] < 1.0e-2
        assert res.best_index == 0
        assert str(res.joint_positions.device) == device

        # Verify joint limits respected
        q_row = res.joint_positions.to_list()[0]
        for dof in ik.active_dof_indices:
            lo, hi = ik.model.dof_limits[dof]
            assert lo - 1.0e-5 <= q_row[dof] <= hi + 1.0e-5

        # Verify actuated_positions matches joint_positions bit-for-bit on actuated columns
        assert res.actuated_positions is not None
        act_cols = ik.model.device_data.actuated_q_col.to_list()
        act_row = res.actuated_positions.to_list()[0]
        assert len(act_row) == len(robot.actuated_joint_paths)
        for u, col in enumerate(act_cols):
            assert act_row[u] == q_row[col]

        # Solve from flat 16-tuple (Gizmo wire format) and ek.transform
        flat16 = tuple(itertools.chain.from_iterable(target.to_list()))
        res_flat = ik.solve(flat16)
        assert res_flat.success.to_list() == [1]
        assert res_flat.position_error.to_list()[0] < 1.0e-3

        rot3 = ek.mat33([[target[r, c] for c in range(3)] for r in range(3)])
        xform = ek.transform(
            ek.vec3(target[0, 3], target[1, 3], target[2, 3]),
            ek.math.normalize(ek.math.quat_from_matrix(rot3)),
        )
        res_xform = ik.solve(xform)
        assert res_xform.success.to_list() == [1]
        assert res_xform.position_error.to_list()[0] < 1.0e-3
    finally:
        ik.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_multi_env_parallel_ik(device: str) -> None:
    num_envs = 16
    scene = ls.Scene(num_envs=num_envs)
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene.finalize(device=device)
    robot.set_qpos([FR3_HOME for _ in range(num_envs)])
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM)
    try:
        base_ee = ik.compute_ee_poses()[0, 0]
        targets = [
            _offset_mat44(
                base_ee,
                dx=0.05 * math.cos(2.0 * math.pi * i / num_envs),
                dy=0.08 * math.sin(2.0 * math.pi * i / num_envs),
                dz=-0.03 + 0.004 * i,
            )
            for i in range(num_envs)
        ]
        res = ik.solve(targets)
        assert tuple(res.joint_positions.shape) == (num_envs, 9)
        assert res.success.to_list() == [1] * num_envs
        assert all(err < 1.0e-3 for err in res.position_error.to_list())
        assert all(err < 1.0e-2 for err in res.rotation_error.to_list())
        robot.set_qpos(res.joint_positions)
        reached = ik.compute_ee_poses().to_list()
        for i in range(num_envs):
            dx = reached[i][0][0][3] - targets[i][0, 3]
            dy = reached[i][0][1][3] - targets[i][1, 3]
            dz = reached[i][0][2][3] - targets[i][2, 3]
            assert math.sqrt(dx * dx + dy * dy + dz * dz) < 1.0e-3
    finally:
        ik.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_direction_up_and_batch_best_index(device: str) -> None:
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene.finalize(device=device)
    robot.set_qpos((FR3_HOME,))
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM)
    try:
        ee = ik.compute_ee_poses()[0, 0]
        p0 = ek.vec3(ee[0, 3], ee[1, 3], ee[2, 3])
        d0 = ek.vec3(ee[0, 2], ee[1, 2], ee[2, 2])
        u0 = ek.vec3(ee[0, 1], ee[1, 1], ee[2, 1])

        single = ik.solve_direction_up(
            p0 + ek.vec3(0.04, 0.05, -0.02),
            d0,
            u0,
        )
        assert single.success.to_list() == [1]
        assert single.position_error.to_list()[0] < 1.0e-3

        # Candidate 0 unreachable, candidate 1 & 2 reachable with candidate 2 exact at seed
        candidates = (
            (p0 + ek.vec3(5.0, 5.0, 5.0), d0, u0),
            (p0 + ek.vec3(0.05, 0.05, -0.03), d0, u0),
            (p0, d0, u0),
        )
        batch_res = ik.solve_direction_up_batch(candidates)
        assert batch_res.success.to_list() == [0, 1, 1]
        assert batch_res.best_index == 2

        # All unreachable -> best_index is None
        bad = ik.solve_direction_up_batch(((p0 + ek.vec3(9.0, 0.0, 0.0), d0, u0),))
        assert bad.success.to_list() == [0]
        assert bad.best_index is None
    finally:
        ik.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_use_joint_limits_true_vs_false(device: str) -> None:
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    joint1 = "/World/Embodies/fr3_franka_hand/Joints/fr3_joint1"
    # Tightly clamp joint1 near zero while keeping other arm joints normal.
    robot.set_joint_properties(joints=(joint1,), limit_lower=-0.05, limit_upper=0.05)
    scene.finalize(device=device)
    robot.set_qpos((FR3_HOME,))

    # Build a target reachable when joint1 = 0.6 rad (well outside [-0.05, 0.05]).
    q_far = list(FR3_HOME)
    q_far[0] = 0.6
    ik_limited = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM, use_joint_limits=True)
    ik_free = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM, use_joint_limits=False)
    try:
        far_q_dev = ek.array([q_far], dtype=ek.float32, device=device)
        far_target = ik_free.compute_ee_poses(qpos=far_q_dev)[0, 0]

        res_limited = ik_limited.solve(far_target)
        res_free = ik_free.solve(far_target)

        q_lim = res_limited.joint_positions.to_list()[0]
        q_unlim = res_free.joint_positions.to_list()[0]
        assert -0.05 - 1.0e-5 <= q_lim[0] <= 0.05 + 1.0e-5
        assert res_free.success.to_list() == [1]
        assert abs(q_unlim[0]) > 0.1
    finally:
        ik_limited.close()
        ik_free.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_floating_base_and_multi_ee_ik_on_go2(device: str) -> None:
    scene = ls.Scene()
    go2 = scene.add_rigid(GO2_USD, name="go2", kinematic=True)
    scene.finalize(device=device)
    # Place floating base at non-identity pose (position + yaw) and bend legs inside limits.
    yaw_q = ek.math.quat_from_axis_angle(ek.vec3(0.0, 0.0, 1.0), 0.7)
    init_q = list(go2.get_qpos().refresh().to_list()[0])
    init_q[0:3] = [1.2, -0.5, 0.42]
    init_q[3:7] = [float(yaw_q[0]), float(yaw_q[1]), float(yaw_q[2]), float(yaw_q[3])]
    # Set thigh/calf into mid-range standing angles.
    for idx, jp in enumerate(go2.joint_paths):
        if "thigh" in jp:
            init_q[6 + idx] = 0.8
        elif "calf" in jp:
            init_q[6 + idx] = -1.5
    go2.set_qpos((init_q,))

    front_joints = (
        "FL_hip_joint",
        "FL_thigh_joint",
        "FL_calf_joint",
        "FR_hip_joint",
        "FR_thigh_joint",
        "FR_calf_joint",
    )
    ik = IKSolver(
        go2,
        ee_links=("FL_foot", "FR_foot"),
        active_joints=front_joints,
        rotation_weight=0.0,
    )
    try:
        ee_poses = ik.compute_ee_poses().to_list()[0]
        fl_target = _offset_mat44(ek.mat44(ee_poses[0]), dx=0.03, dy=0.02, dz=0.03)
        fr_target = _offset_mat44(ek.mat44(ee_poses[1]), dx=-0.02, dy=-0.02, dz=0.02)
        res = ik.solve((fl_target, fr_target))
        assert res.success.to_list() == [1]
        assert res.position_error.to_list()[0] < 1.0e-3
        # Floating base pose must remain completely unchanged.
        solved_q = res.joint_positions.to_list()[0]
        for k in range(7):
            assert math.isclose(solved_q[k], init_q[k], abs_tol=1.0e-6)
    finally:
        ik.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_multi_entity_scene_isolates_robots(device: str) -> None:
    scene = ls.Scene()
    fr3 = scene.add_rigid(FR3_USD, name="fr3", kinematic=True, pos=(0.0, -0.6, 0.0))
    go2 = scene.add_rigid(GO2_USD, name="go2", kinematic=True, pos=(0.0, 0.8, 0.4))
    scene.finalize(device=device)
    fr3.set_qpos((FR3_HOME,))
    go2_before = go2.get_qpos().refresh().to_list()[0]
    ik_fr3 = IKSolver(fr3, ee_links="fr3_hand_tcp", active_joints=FR3_ARM)
    ik_go2 = IKSolver(go2, ee_links="FL_foot", active_joints=("FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"), rotation_weight=0.0)
    try:
        pose_fr3 = ik_fr3.compute_ee_poses()[0, 0]
        pose_go2 = ik_go2.compute_ee_poses()[0, 0]
        assert float(pose_fr3[1, 3]) < 0.0
        assert float(pose_go2[1, 3]) > 0.0
        res_fr3 = ik_fr3.solve(_offset_mat44(pose_fr3, dz=-0.05))
        assert res_fr3.success.to_list() == [1]
        fr3.set_qpos(res_fr3.joint_positions)
        # Moving fr3 must not alter go2's qpos.
        assert all(
            math.isclose(a, b, abs_tol=1.0e-6)
            for a, b in zip(go2.get_qpos().refresh().to_list()[0], go2_before)
        )
    finally:
        ik_fr3.close()
        ik_go2.close()
        scene.close()


def test_fail_fast_validation_and_lifecycle_invalidation() -> None:
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    with pytest.raises(RuntimeError, match="finalized"):
        IKSolver(robot, ee_links="fr3_hand_tcp")
    scene.finalize(device="cpu")
    robot.set_qpos((FR3_HOME,))

    with pytest.raises(ValueError, match="fixed"):
        IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=("fr3_hand_tcp_joint",))
    with pytest.raises(ValueError, match="empty"):
        IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=())
    with pytest.raises(ValueError, match="duplicate"):
        IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=("fr3_joint1", "fr3_joint1"))

    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM)
    # Scaled matrix must be rejected.
    scaled = ek.mat44([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="unit length"):
        ik.solve(scaled)
    # NaN vector / parallel direction-up must be rejected.
    with pytest.raises(ValueError, match="parallel"):
        ik.solve_direction_up(ek.vec3(0.4, 0.0, 0.5), ek.vec3(0.0, 0.0, 1.0), ek.vec3(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="non-zero"):
        ik.solve_direction_up(ek.vec3(0.4, 0.0, 0.5), ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 1.0, 0.0))

    # Scene invalidation expires IKSolver immediately.
    scene.invalidate()
    with pytest.raises(RuntimeError, match="invalidated"):
        ik.compute_ee_poses()
    ik.close()
    with pytest.raises(RuntimeError, match="closed"):
        ik.compute_ee_poses()
    scene.close()
