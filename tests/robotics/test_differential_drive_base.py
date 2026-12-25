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

"""Unit and integration tests for DifferentialDriveBase and RigidEntity target/velocity APIs."""

from __future__ import annotations

import math

import ektro as ek
from ektro.tests.devices import get_devices
import pytest

import lambdasim as ls
from lambdasim.assets.registry import Asset
from lambdasim.robotics import DifferentialDriveBase, MobileBaseError

G1D_URDF = "assets/robots/g1_d/g1_d_with_dex1_1.urdf"
G1D_MOBILE_URDF = "assets/robots/g1_d/g1_d_mobile_with_dex1_1.urdf"
G1D_BASE_LINK = "/G1_D_with_DEX1_1/AGV_link"

_EXPECTED_G1D_SEPARATION = 0.4062
_EXPECTED_G1D_RADIUS = 0.085


def _load_urdf_asset(path: str) -> Asset:
    domain = ek.urdf.load_geo_domain(path, device="cpu")
    return Asset.from_geo_domain(domain, source_uri=path, source_format="urdf")


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def test_differential_drive_derives_g1d_geometry_and_wheel_rates() -> None:
    asset = _load_urdf_asset(G1D_URDF)
    scene = ls.Scene(num_envs=2)
    robot = scene.add_rigid(asset, name="g1_d", kinematic=True)
    scene.finalize(device="cpu")
    base = DifferentialDriveBase(
        robot,
        left_wheel_joint="Left_Wheel_Joint",
        right_wheel_joint="Right_Wheel_Joint",
        local_forward_axis=ek.vec3(1.0, 0.0, 0.0),
        local_up_axis=ek.vec3(0.0, 0.0, 1.0),
        left_joint_sign=-1.0,
        right_joint_sign=1.0,
    )
    try:
        spec = base.spec
        assert spec.base_link_path == G1D_BASE_LINK
        assert math.isclose(spec.wheel_separation, _EXPECTED_G1D_SEPARATION, abs_tol=1.0e-5)
        assert math.isclose(spec.wheel_radius, _EXPECTED_G1D_RADIUS, abs_tol=1.0e-5)
        assert spec.root_qpos_start is None
        assert spec.left_actuated_col is not None
        assert spec.right_actuated_col is not None

        # Verify analytical differential-drive wheel rates.
        v_cmds = (0.3, -0.2)
        w_cmds = (0.5, -0.4)
        rates = base.wheel_velocities(v_cmds, w_cmds).to_list()
        for row_idx, (v_val, w_val) in enumerate(zip(v_cmds, w_cmds, strict=True)):
            expected_left = -1.0 * (v_val - 0.5 * w_val * spec.wheel_separation) / spec.wheel_radius
            expected_right = 1.0 * (v_val + 0.5 * w_val * spec.wheel_separation) / spec.wheel_radius
            assert math.isclose(rates[row_idx][0], expected_left, abs_tol=1.0e-6)
            assert math.isclose(rates[row_idx][1], expected_right, abs_tol=1.0e-6)
    finally:
        base.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_differential_drive_kinematic_motion_and_partial_env_isolation(device: str) -> None:
    asset = _load_urdf_asset(G1D_MOBILE_URDF)
    scene = ls.Scene(num_envs=4)
    robot = scene.add_rigid(asset, name="g1_d", kinematic=True)
    scene.finalize(device=device)
    base = DifferentialDriveBase(
        robot,
        left_wheel_joint="Left_Wheel_Joint",
        right_wheel_joint="Right_Wheel_Joint",
        local_forward_axis=ek.vec3(1.0, 0.0, 0.0),
        local_up_axis=ek.vec3(0.0, 0.0, 1.0),
        left_joint_sign=-1.0,
        right_joint_sign=1.0,
        wheel_radius=_EXPECTED_G1D_RADIUS,
    )
    try:
        assert base.device == device

        # 1. Straight 1.0 m across all 4 environments.
        initial_poses = base.get_planar_poses().to_list()
        dt = 0.02
        for _ in range(100):
            base.apply_command(0.5, 0.0, mode="kinematic", dt=dt)
        after_straight = base.get_planar_poses().to_list()
        for env_id in range(4):
            assert math.isclose(after_straight[env_id][0] - initial_poses[env_id][0], 1.0, abs_tol=1.0e-4)
            assert math.isclose(after_straight[env_id][1] - initial_poses[env_id][1], 0.0, abs_tol=1.0e-4)
            assert math.isclose(_wrap_angle(after_straight[env_id][2] - initial_poses[env_id][2]), 0.0, abs_tol=1.0e-4)

        # 2. In-place +90 deg turn on all environments.
        omega_turn = 0.5 * math.pi
        for _ in range(50):
            base.apply_command(0.0, omega_turn, mode="kinematic", dt=dt)
        after_turn = base.get_planar_poses().to_list()
        for env_id in range(4):
            assert math.isclose(after_turn[env_id][0], after_straight[env_id][0], abs_tol=1.0e-4)
            assert math.isclose(after_turn[env_id][1], after_straight[env_id][1], abs_tol=1.0e-4)
            assert math.isclose(_wrap_angle(after_turn[env_id][2] - 0.5 * math.pi), 0.0, abs_tol=1.0e-4)

        # 3. Arc motion ONLY on env_ids=(1, 3): env 0 & 2 must remain bit-exact frozen,
        #    and all non-wheel arm joint coordinates in env 1 & 3 must stay bit-exact unchanged.
        qpos_before = robot.get_qpos().refresh().to_list()
        body_q_before = robot.get_link_poses().refresh().to_list()
        arc_v = 0.4
        arc_w = 0.5
        arc_steps = 50
        total_t = arc_steps * dt
        for _ in range(arc_steps):
            base.apply_command(
                ek.array([arc_v, arc_v], dtype=ek.float32, device=device),
                ek.array([arc_w, arc_w], dtype=ek.float32, device=device),
                mode="kinematic",
                dt=dt,
                env_ids=(1, 3),
            )
        qpos_after = robot.get_qpos().refresh().to_list()
        body_q_after = robot.get_link_poses().refresh().to_list()
        after_arc = base.get_planar_poses().to_list()

        # Frozen sibling environments.
        assert qpos_after[0] == qpos_before[0]
        assert qpos_after[2] == qpos_before[2]
        assert body_q_after[0] == body_q_before[0]
        assert body_q_after[2] == body_q_before[2]

        # Exact unicycle arc integration check for env 1 & 3 (starting from yaw = +pi/2).
        yaw0 = after_turn[1][2]
        yaw1 = _wrap_angle(yaw0 + arc_w * total_t)
        expected_dx = (arc_v / arc_w) * (math.sin(yaw1) - math.sin(yaw0))
        expected_dy = -(arc_v / arc_w) * (math.cos(yaw1) - math.cos(yaw0))
        protected_cols = set(range(base.spec.root_qpos_start, base.spec.root_qpos_start + 7))
        protected_cols.add(base.spec.left_qpos_col)
        protected_cols.add(base.spec.right_qpos_col)
        for env_id in (1, 3):
            assert math.isclose(after_arc[env_id][0] - after_turn[env_id][0], expected_dx, abs_tol=1.0e-4)
            assert math.isclose(after_arc[env_id][1] - after_turn[env_id][1], expected_dy, abs_tol=1.0e-4)
            assert math.isclose(_wrap_angle(after_arc[env_id][2] - yaw1), 0.0, abs_tol=1.0e-4)
            for col in range(len(qpos_before[env_id])):
                if col not in protected_cols:
                    assert qpos_after[env_id][col] == qpos_before[env_id][col]
    finally:
        base.close()
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_differential_drive_pose_target_and_wheel_velocity_modes(device: str) -> None:
    asset = _load_urdf_asset(G1D_MOBILE_URDF)
    scene = ls.Scene(num_envs=2)
    robot = scene.add_rigid(asset, name="g1_d")
    scene.add_plane(name="ground", pos=(0.0, 0.0, -0.15))
    scene.add_solver(
        ls.SolverMuJoCo(
            physics_options=ls.MujocoPhysicsOptions(
                integrator="implicitfast",
                cone="elliptic",
                impratio=10.0,
            ),
            build_config=ls.MujocoBuildConfig(
                nconmax=1024,
                njmax=2048,
                mocap_body_paths=(G1D_BASE_LINK,),
            ),
            substep_count=8,
        ),
    )
    scene.finalize(device=device)
    base = DifferentialDriveBase(
        robot,
        left_wheel_joint="Left_Wheel_Joint",
        right_wheel_joint="Right_Wheel_Joint",
        local_forward_axis=ek.vec3(1.0, 0.0, 0.0),
        local_up_axis=ek.vec3(0.0, 0.0, 1.0),
        left_joint_sign=-1.0,
        right_joint_sign=1.0,
        wheel_radius=_EXPECTED_G1D_RADIUS,
    )
    try:
        assert robot.body_target_paths == (G1D_BASE_LINK,)
        assert base.spec.body_target_col == 0

        initial_targets = robot.get_body_targets().refresh().to_list()
        initial_poses = base.get_planar_poses().to_list()
        dt = 1.0 / 60.0

        # Advance both environments in pose_target mode.
        for _ in range(15):
            base.apply_command(0.3, 0.0, mode="pose_target", dt=dt)
            scene.step(dt=dt)

        moved_targets = robot.get_body_targets().refresh().to_list()
        moved_poses = base.get_planar_poses().to_list()
        link_vels = robot.get_link_velocities().refresh().to_list()
        assert len(link_vels) == 2
        assert len(link_vels[0]) == len(robot.link_paths)
        assert len(link_vels[0][0]) == 6

        for env_id in range(2):
            assert moved_targets[env_id][0][0] > initial_targets[env_id][0][0] + 0.06
            assert moved_poses[env_id][0] > initial_poses[env_id][0] + 0.04

        # Partial reset restores env 0 body_target_pose_xyzw while preserving env 1.
        scene.reset(env_ids=(0,))
        post_reset_targets = robot.get_body_targets().refresh().to_list()
        assert math.isclose(post_reset_targets[0][0][0], initial_targets[0][0][0], abs_tol=1.0e-5)
        assert math.isclose(post_reset_targets[1][0][0], moved_targets[1][0][0], abs_tol=1.0e-5)

        # wheel_velocity mode updates ONLY left and right wheel columns in joint_target_vel.
        jvel_before = robot.read("joint_target_vel").refresh().to_list()
        base.apply_command(0.25, 0.4, mode="wheel_velocity")
        jvel_after = robot.read("joint_target_vel").refresh().to_list()
        expected_rates = base.wheel_velocities(0.25, 0.4, env_count=2).to_list()
        left_col = base.spec.left_actuated_col
        right_col = base.spec.right_actuated_col
        assert left_col is not None and right_col is not None
        for env_id in range(2):
            assert math.isclose(jvel_after[env_id][left_col], expected_rates[env_id][0], abs_tol=1.0e-5)
            assert math.isclose(jvel_after[env_id][right_col], expected_rates[env_id][1], abs_tol=1.0e-5)
            for col in range(len(jvel_before[env_id])):
                if col not in (left_col, right_col):
                    assert jvel_after[env_id][col] == jvel_before[env_id][col]
    finally:
        base.close()
        scene.close()


def test_differential_drive_error_contracts() -> None:
    asset = _load_urdf_asset(G1D_MOBILE_URDF)

    # Dynamic robot without mocap_body_paths cannot use pose_target or kinematic modes.
    scene = ls.Scene(num_envs=2)
    robot = scene.add_rigid(asset, name="g1_d")
    scene.add_solver(ls.SolverMuJoCo())
    scene.finalize(device="cpu")
    try:
        # Missing wheel collision geoms on G1D_MOBILE_URDF fails fast when wheel_radius=None.
        with pytest.raises(MobileBaseError, match="wheel_radius"):
            DifferentialDriveBase(
                robot,
                left_wheel_joint="Left_Wheel_Joint",
                right_wheel_joint="Right_Wheel_Joint",
            )

        # Invalid joint sign fails fast.
        with pytest.raises(MobileBaseError, match="left_joint_sign"):
            DifferentialDriveBase(
                robot,
                left_wheel_joint="Left_Wheel_Joint",
                right_wheel_joint="Right_Wheel_Joint",
                left_joint_sign=2.0,
                wheel_radius=_EXPECTED_G1D_RADIUS,
            )

        base = DifferentialDriveBase(
            robot,
            left_wheel_joint="Left_Wheel_Joint",
            right_wheel_joint="Right_Wheel_Joint",
            wheel_radius=_EXPECTED_G1D_RADIUS,
        )
        try:
            with pytest.raises(MobileBaseError, match="kinematic=True"):
                base.apply_command(0.1, 0.0, mode="kinematic", dt=0.02)
            with pytest.raises(MobileBaseError, match="body_target_paths"):
                base.apply_command(0.1, 0.0, mode="pose_target", dt=0.02)
            with pytest.raises(ValueError, match="duplicates"):
                base.apply_command(0.1, 0.0, mode="wheel_velocity", env_ids=(0, 0))
            with pytest.raises(MobileBaseError, match="unsupported drive mode"):
                base.apply_command(0.1, 0.0, mode="invalid")  # type: ignore[arg-type]
        finally:
            base.close()

        with pytest.raises(RuntimeError, match="closed"):
            base.get_planar_poses()
    finally:
        scene.close()
