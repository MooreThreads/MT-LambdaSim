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

"""Check ToolPath, pure-Ektro PoseTrajectory, and rate-limited JointTrajectory."""

from __future__ import annotations

import math
from math import nan

import ektro as ek
from ektro.tests.devices import get_devices
import pytest
from scipy.spatial.transform import Rotation

import lambdasim as ls
from lambdasim.kinematics import IKSolver, PoseTrajectory, ToolPath, Waypoint

FR3_USD = "assets/robots/fr3/fr3_franka_hand.usda"
FR3_ARM_FULL = (
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint1",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint2",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint3",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint4",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint5",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint6",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint7",
)
FR3_HOME = (0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.04, 0.04)


@pytest.mark.parametrize("law,w", [("linear", 0.25), ("cubic", 0.15625), ("quintic", 0.103515625)])
def test_tool_reference_and_easing(law, w):
    fixed = Rotation.from_euler("y", 45, degrees=True)
    path = ToolPath(
        (Waypoint(-2, (1, 2, 3), 0.03, (0, 0, 0)), Waypoint(2, (3, 2, 3), 0.01, (22, 270, -22))),
        reference=(0.02, 0, 0.10),
        wrist_rotation=fixed,
        easing=law,
        euler_axes="YXY",
        degrees=True,
    )
    pose, aperture = path.sample(-1)
    tool = Rotation.from_euler("YXY", (22 * w, 270 * w, -22 * w), degrees=True)
    assert aperture == pytest.approx(0.03 - w * 0.02)
    assert tuple(pose.position + tool.apply((0.02, 0, 0.10))) == pytest.approx((1 + 2 * w, 2, 3))
    assert (pose.rotation.inv() * tool * fixed).magnitude() < 1e-12
    assert path.sample(-3)[0].position == pytest.approx((0.98, 2, 2.9))
    assert path.sample(3)[1] == pytest.approx(0.01)


def test_matrix_and_rotation_follow_short_arc_across_pi():
    p = (0, 0, 0)
    path = ToolPath(
        (
            Waypoint(0, p, 0, Rotation.from_euler("z", 170, degrees=True).as_matrix()),
            Waypoint(1, p, 0, Rotation.from_euler("z", -170, degrees=True)),
        )
    )
    assert path.sample(0.5)[0].rotation.apply((1, 0, 0)) == pytest.approx((-1, 0, 0), abs=1e-12)
    with pytest.raises(ValueError, match="finite"):
        path.sample(nan)


def test_held_orientation_and_invalid_knots():
    point = Waypoint(0, (0, 0, 0), 0)
    with pytest.raises(ValueError, match="increasing"):
        ToolPath((point, point))
    path = ToolPath((point, Waypoint(2, (0, 0, 1), 0.1), Waypoint(3, (1, 0, 1), 0.05)))
    pose, ap = path.sample(2)
    assert pose.position == pytest.approx((0, 0, 1)) and ap == pytest.approx(0.1)
    assert pose.rotation.magnitude() == pytest.approx(0.0)


def test_pose_trajectory_easing_clamping_and_shortest_arc() -> None:
    x0 = ek.math.transform_compose(ek.vec3(0.0, 0.0, 0.0), ek.quat(0.0, 0.0, 0.0, 1.0), ek.vec3(1.0, 1.0, 1.0))
    # Antipodal quaternion sign (-w) representing a small +20 deg Z rotation.
    half = math.radians(10.0)
    q_antipodal = ek.quat(0.0, 0.0, -math.sin(half), -math.cos(half))
    x1 = ek.math.transform_compose(ek.vec3(1.0, 2.0, 3.0), q_antipodal, ek.vec3(1.0, 1.0, 1.0))

    for easing, quarter_expected in (("linear", 0.25), ("cubic", 0.15625), ("quintic", 0.103515625)):
        traj = PoseTrajectory(times=(1.0, 3.0), xforms=(x0, x1), easing=easing)
        assert traj.start_time == 1.0
        assert traj.end_time == 3.0
        assert traj.duration == 2.0
        before = traj.sample(-10.0)
        after = traj.sample(99.0)
        assert math.isclose(float(before[0, 3]), 0.0, abs_tol=1.0e-6)
        assert math.isclose(float(after[0, 3]), 1.0, abs_tol=1.0e-6)
        quarter = traj.sample(1.5)
        assert math.isclose(float(quarter[0, 3]), quarter_expected, abs_tol=1.0e-5)
        mid = traj.sample(2.0)
        assert math.isclose(float(mid[0, 3]), 0.5, abs_tol=1.0e-5)
        # Midpoint of 20 deg rotation along shortest arc must be +10 deg, not -170 deg.
        assert math.isclose(float(mid[0, 0]), math.cos(math.radians(10.0)), abs_tol=1.0e-4)
        assert math.isclose(float(mid[1, 0]), math.sin(math.radians(10.0)), abs_tol=1.0e-4)


def test_pose_trajectory_rejects_invalid_inputs() -> None:
    eye = ek.math.identity(ek.mat44)
    with pytest.raises(ValueError, match="strictly increasing"):
        PoseTrajectory(times=(1.0, 1.0), xforms=(eye, eye))
    with pytest.raises(ValueError, match="at least two"):
        PoseTrajectory(times=(0.0,), xforms=(eye,))
    scaled = ek.mat44([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="unit length"):
        PoseTrajectory(times=(0.0, 1.0), xforms=(eye, scaled))


@pytest.mark.parametrize("device", get_devices())
def test_plan_trajectory_respects_velocity_limits_and_waypoints(device: str) -> None:
    v_limit = 0.8
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    robot.set_joint_properties(joints=FR3_ARM_FULL, velocity_limit=v_limit)
    scene.finalize(device=device)
    robot.set_qpos((FR3_HOME,))
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM_FULL)
    try:
        ee_start = ik.compute_ee_poses()[0, 0]
        ee_mid = ek.math.transform_compose(
            ek.vec3(0.45, 0.00, 0.55),
            ek.quat(1.0, 0.0, 0.0, 0.0),
            ek.vec3(1.0, 1.0, 1.0),
        )
        ee_goal = ek.math.transform_compose(
            ek.vec3(0.45, 0.22, 0.42),
            ek.quat(1.0, 0.0, 0.0, 0.0),
            ek.vec3(1.0, 1.0, 1.0),
        )
        traj = ik.plan_trajectory(waypoints=(ee_start, ee_mid, ee_goal), easing="cubic")
        assert traj.all_succeeded is True
        assert traj.device == device
        assert traj.batch_size == 1
        assert traj.duration > 0.0

        # Tighter velocity_scale=0.5 must double the planned duration.
        traj_slow = ik.plan_trajectory(waypoints=(ee_start, ee_mid, ee_goal), velocity_scale=0.5, easing="cubic")
        assert traj_slow.all_succeeded is True
        assert traj_slow.duration > traj.duration * 1.8

        # Dense numerical derivative check: |dq/dt| <= v_limit * (1 + 1e-3) across all active DOFs.
        sample_steps = 200
        dt = traj.duration / sample_steps
        prev_q = traj.sample_qpos(0.0).to_list()[0]
        max_rate = 0.0
        for step in range(1, sample_steps + 1):
            t = step * dt
            cur_q = traj.sample_qpos(t).to_list()[0]
            for dof in ik.active_dof_indices:
                rate = abs(cur_q[dof] - prev_q[dof]) / dt
                if rate > max_rate:
                    max_rate = rate
            prev_q = cur_q
        assert max_rate <= v_limit * (1.0 + 1.0e-3), f"max_rate={max_rate} exceeded limit {v_limit}"

        # Verify sample_targets matches sample_qpos on actuated columns bit-for-bit.
        t_check = 0.5 * traj.duration
        q_mid = traj.sample_qpos(t_check).to_list()[0]
        act_mid = traj.sample_targets(t_check).to_list()[0]
        act_cols = ik.model.device_data.actuated_q_col.to_list()
        for u, col in enumerate(act_cols):
            assert act_mid[u] == q_mid[col]

        # Verify waypoint ee_mid and ee_goal are hit within 2e-3 m along the planned knots.
        knot_q = traj.knot_qpos.to_list()[0]
        knot_q_dev = ek.array(knot_q, dtype=ek.float32, device=device)
        knot_ee = ik.compute_ee_poses(qpos=knot_q_dev).to_list()

        def min_pos_err(target: ek.mat44) -> float:
            tx, ty, tz = float(target[0, 3]), float(target[1, 3]), float(target[2, 3])
            return min(
                math.sqrt(
                    (row[0][0][3] - tx) ** 2 + (row[0][1][3] - ty) ** 2 + (row[0][2][3] - tz) ** 2
                )
                for row in knot_ee
            )

        assert min_pos_err(ee_mid) < 2.0e-3
        assert min_pos_err(ee_goal) < 2.0e-3

        # Unreachable waypoint marks all_succeeded False without crashing.
        ee_unreachable = ek.math.transform_compose(
            ek.vec3(5.0, 5.0, 5.0),
            ek.quat(1.0, 0.0, 0.0, 0.0),
            ek.vec3(1.0, 1.0, 1.0),
        )
        bad_traj = ik.plan_trajectory(waypoints=(ee_start, ee_unreachable))
        assert bad_traj.all_succeeded is False
        assert bad_traj.success.to_list() == [0]
    finally:
        ik.close()
        scene.close()


def test_plan_trajectory_fails_fast_without_velocity_limit() -> None:
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene.finalize(device="cpu")
    robot.set_qpos((FR3_HOME,))
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=FR3_ARM_FULL)
    try:
        ee0 = ik.compute_ee_poses()[0, 0]
        with pytest.raises(ValueError, match="velocity_limit"):
            ik.plan_trajectory(waypoints=(ee0, ee0))
        # Explicit velocity_limits override works even when USD has no velocity_limit.
        traj = ik.plan_trajectory(waypoints=(ee0, ee0), velocity_limits=1.0)
        assert traj.all_succeeded is True
    finally:
        ik.close()
        scene.close()
