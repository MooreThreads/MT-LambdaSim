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

"""Unit, multi-env isolation, closed-loop, and AST gate tests for PathFollowController."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import ektro as ek
from ektro.tests.devices import get_devices
import pytest

import lambdasim as ls
from lambdasim.assets.registry import Asset
from lambdasim.navigation import (
    PHASE_FINISHED,
    NavigationMesh,
    PathFollowController,
    PathFollowError,
    WaypointPath2D,
)
from lambdasim.robotics import DifferentialDriveBase

G1D_MOBILE_URDF = "assets/robots/g1_d/g1_d_mobile_with_dex1_1.urdf"
G1D_BASE_LINK = "/G1_D_with_DEX1_1/AGV_link"
_G1D_RADIUS = 0.11134977


def _load_g1d_mobile_asset() -> Asset:
    domain = ek.urdf.load_geo_domain(G1D_MOBILE_URDF, device="cpu")
    return Asset.from_geo_domain(domain, source_uri=G1D_MOBILE_URDF, source_format="urdf")


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _integrate_unicycle_host(
    pose: tuple[float, float, float],
    v: float,
    w: float,
    dt: float,
) -> tuple[float, float, float]:
    x, y, yaw = pose
    dtheta = w * dt
    next_yaw = _wrap_angle(yaw + dtheta)
    if abs(dtheta) < 1.0e-6:
        mid_yaw = yaw + 0.5 * dtheta
        return (x + v * dt * math.cos(mid_yaw), y + v * dt * math.sin(mid_yaw), next_yaw)
    radius = v / w
    return (
        x + radius * (math.sin(next_yaw) - math.sin(yaw)),
        y - radius * (math.cos(next_yaw) - math.cos(yaw)),
        next_yaw,
    )


@pytest.mark.parametrize("device", get_devices())
def test_path_follower_open_closed_laps_final_yaw_and_heterogeneous_batch(device: str) -> None:
    open_with_yaw = WaypointPath2D(
        points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
        closed=False,
        final_yaw=-0.5 * math.pi,
    )
    open_no_yaw = WaypointPath2D(
        points=((0.0, 0.0), (0.0, 0.8)),
        closed=False,
        final_yaw=None,
    )
    closed_triangle = WaypointPath2D(
        points=((0.0, 0.0), (0.6, 0.0), (0.3, 0.5)),
        closed=True,
        final_yaw=0.0,
    )
    short_open = WaypointPath2D(
        points=((0.0, 0.0), (0.5, 0.5)),
        closed=False,
        final_yaw=math.pi * 0.75,
    )

    tol_pos = 0.02
    tol_yaw = 0.02
    ctrl = PathFollowController(
        (open_with_yaw, open_no_yaw, closed_triangle, short_open),
        drive_speed=0.8,
        turn_rate=2.0,
        waypoint_tolerance=tol_pos,
        heading_tolerance=tol_yaw,
        laps=2,
        num_envs=4,
        device=device,
    )
    try:
        poses = [(0.0, 0.0, 0.0)] * 4
        dt = 0.02
        lap_return_hits = 0
        was_at_wp0 = False

        for _ in range(800):
            pose_arr = ek.array(poses, dtype=ek.float32, device=device)
            out = ctrl.step(pose_arr, dt)
            vs = out.linear_velocity.to_list()
            ws = out.angular_velocity.to_list()
            wps = out.target_waypoint_index.to_list()
            fin = out.finished.to_list()

            # Track closed-loop lap transitions on env 2 (targeting waypoint 0 twice for laps=2).
            if int(wps[2]) == 0 and not was_at_wp0:
                lap_return_hits += 1
                was_at_wp0 = True
            elif int(wps[2]) != 0:
                was_at_wp0 = False

            for env_id in range(4):
                poses[env_id] = _integrate_unicycle_host(poses[env_id], float(vs[env_id]), float(ws[env_id]), dt)
            if all(int(flag) == 1 for flag in fin):
                break

        assert ctrl.finished.to_list() == [1, 1, 1, 1]
        assert lap_return_hits == 2

        # Check terminal positions and final_yaw alignment within configured tolerances.
        assert math.hypot(poses[0][0] - 1.0, poses[0][1] - 1.0) <= tol_pos + 1.0e-4
        assert abs(_wrap_angle(poses[0][2] - (-0.5 * math.pi))) <= tol_yaw + 1.0e-4

        assert math.hypot(poses[1][0] - 0.0, poses[1][1] - 0.8) <= tol_pos + 1.0e-4

        assert math.hypot(poses[2][0] - 0.0, poses[2][1] - 0.0) <= tol_pos + 1.0e-4
        assert abs(_wrap_angle(poses[2][2] - 0.0)) <= tol_yaw + 1.0e-4

        assert math.hypot(poses[3][0] - 0.5, poses[3][1] - 0.5) <= tol_pos + 1.0e-4
        assert abs(_wrap_angle(poses[3][2] - (math.pi * 0.75))) <= tol_yaw + 1.0e-4
    finally:
        ctrl.close()


@pytest.mark.parametrize("device", get_devices())
def test_path_follower_partial_env_ids_reset_and_set_paths_isolation(device: str) -> None:
    path_a = WaypointPath2D(points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)))
    path_b = WaypointPath2D(points=((0.0, 0.0), (0.0, 1.0)), final_yaw=0.0)
    ctrl = PathFollowController(
        path_a,
        drive_speed=0.5,
        turn_rate=1.5,
        waypoint_tolerance=0.05,
        heading_tolerance=0.05,
        num_envs=4,
        device=device,
    )
    try:
        # Advance all 4 envs to waypoint 2 (at x=1.0, yaw=0.0).
        at_wp1 = ek.array([(1.0, 0.0, 0.0)] * 4, dtype=ek.float32, device=device)
        out0 = ctrl.step(at_wp1, 0.02)
        assert out0.target_waypoint_index.to_list() == [2, 2, 2, 2]

        # Finish env 0 and env 3 only via subset step.
        at_goal = ek.array([(2.0, 0.0, 0.0), (2.0, 0.0, 0.0)], dtype=ek.float32, device=device)
        out_sub = ctrl.step(at_goal, 0.02, env_ids=(0, 3))
        assert out_sub.phase.to_list() == [PHASE_FINISHED, PHASE_FINISHED]
        assert ctrl.finished.to_list() == [1, 0, 0, 1]

        # Reset ONLY env 1 and replace path ONLY on env 2; envs 0 and 3 remain finished bit-for-bit.
        ctrl.reset(env_ids=(1,))
        ctrl.set_paths(path_b, env_ids=(2,))
        assert ctrl.finished.to_list() == [1, 0, 0, 1]

        # Query env 1 and env 2 at origin: env 1 targets path_a[1]=(1,0), env 2 targets path_b[1]=(0,1).
        origin_pair = ek.array([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], dtype=ek.float32, device=device)
        out_12 = ctrl.step(origin_pair, 0.02, env_ids=(1, 2))
        assert out_12.target_waypoint_index.to_list() == [1, 1]
        # Env 1 is aligned with +X (drives forward); env 2 must turn toward +Y (angular > 0).
        assert out_12.linear_velocity.to_list()[0] > 0.0
        assert out_12.angular_velocity.to_list()[1] > 0.0
        # Envs 0 and 3 remain untouched and finished.
        assert ctrl.finished.to_list() == [1, 0, 0, 1]
    finally:
        ctrl.close()


@pytest.mark.parametrize("device", get_devices())
def test_closed_loop_navmesh_kinematic_and_pose_target_navigation(device: str) -> None:
    asset = _load_g1d_mobile_asset()

    # 1. Kinematic 4-env closed loop with NavigationMesh obstacle avoidance + Scene.subscribe_pre_step.
    scene_kin = ls.Scene(num_envs=4)
    floor = scene_kin.add_plane(name="floor", width=6.0, length=6.0, res_x=12, res_y=12, physics=False)
    pillar = scene_kin.add_box(name="pillar", pos=(1.0, 0.0, 0.5), half_extents=(0.35, 0.35, 0.6), physics=False)
    robot_kin = scene_kin.add_rigid(asset, name="g1_d", kinematic=True)
    scene_kin.finalize(device=device)

    nav = NavigationMesh.from_entity(floor, obstacle_entities=(pillar,), aabb_padding=0.15, device=device)
    route = nav.find_path_by_points(ek.vec3(0.0, 0.0, 0.0), ek.vec3(2.0, 0.0, 0.0), boundary_clearance=0.05)
    assert route.found is True
    wp_path = route.to_waypoint_path(final_yaw=0.5 * math.pi)

    base_kin = DifferentialDriveBase(
        robot_kin,
        left_wheel_joint="Left_Wheel_Joint",
        right_wheel_joint="Right_Wheel_Joint",
        left_joint_sign=-1.0,
        right_joint_sign=1.0,
        wheel_radius=_G1D_RADIUS,
    )
    follower_kin = PathFollowController(
        wp_path,
        drive_speed=0.8,
        turn_rate=2.0,
        waypoint_tolerance=0.03,
        heading_tolerance=0.03,
        num_envs=4,
        device=device,
    )
    try:
        def on_pre_step(ctx: ls.StepContext) -> None:
            poses = base_kin.get_planar_poses(env_ids=ctx.env_ids)
            cmd = follower_kin.step(poses, ctx.dt, env_ids=ctx.env_ids)
            base_kin.apply_command(
                cmd.linear_velocity,
                cmd.angular_velocity,
                mode="kinematic",
                dt=ctx.dt,
                env_ids=ctx.env_ids,
            )

        scene_kin.subscribe_pre_step(on_pre_step)
        for _ in range(320):
            scene_kin.step(dt=1.0 / 30.0)
            if all(int(flag) == 1 for flag in follower_kin.finished.to_list()):
                break

        assert follower_kin.finished.to_list() == [1, 1, 1, 1]
        final_poses = base_kin.get_planar_poses().to_list()
        for env_id in range(4):
            assert math.hypot(final_poses[env_id][0] - 2.0, final_poses[env_id][1] - 0.0) <= 0.04
            assert abs(_wrap_angle(final_poses[env_id][2] - 0.5 * math.pi)) <= 0.04
    finally:
        follower_kin.close()
        base_kin.close()
        scene_kin.close()

    # 2. Dynamic pose_target closed loop on real SolverMuJoCo + G1_D.
    scene_dyn = ls.Scene(num_envs=1)
    robot_dyn = scene_dyn.add_rigid(asset, name="g1_d")
    scene_dyn.add_plane(name="ground", pos=(0.0, 0.0, -0.15))
    scene_dyn.add_solver(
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
    scene_dyn.finalize(device=device)
    base_dyn = DifferentialDriveBase(
        robot_dyn,
        left_wheel_joint="Left_Wheel_Joint",
        right_wheel_joint="Right_Wheel_Joint",
        left_joint_sign=-1.0,
        right_joint_sign=1.0,
        wheel_radius=_G1D_RADIUS,
    )
    short_dyn_path = WaypointPath2D(points=((0.0, 0.0), (0.15, 0.0)), final_yaw=0.25)
    follower_dyn = PathFollowController(
        short_dyn_path,
        drive_speed=0.10,
        turn_rate=0.6,
        waypoint_tolerance=0.01,
        heading_tolerance=0.02,
        num_envs=1,
        device=device,
    )
    try:
        dt = 1.0 / 30.0
        for _ in range(120):
            poses = base_dyn.get_planar_poses()
            cmd = follower_dyn.step(poses, dt)
            base_dyn.apply_command(
                cmd.linear_velocity,
                cmd.angular_velocity,
                mode="pose_target",
                dt=dt,
            )
            scene_dyn.step(dt=dt)
            if follower_dyn.finished.to_list() == [1]:
                break

        assert follower_dyn.finished.to_list() == [1]
        dyn_pose = base_dyn.get_planar_poses().to_list()[0]
        assert math.hypot(dyn_pose[0] - 0.15, dyn_pose[1]) <= 0.015
        assert abs(_wrap_angle(dyn_pose[2] - 0.25)) <= 0.025
    finally:
        follower_dyn.close()
        base_dyn.close()
        scene_dyn.close()


def test_path_follower_error_contracts_and_zero_numpy_isolation() -> None:
    with pytest.raises(PathFollowError, match="at least 2"):
        WaypointPath2D(points=((0.0, 0.0),))
    with pytest.raises(PathFollowError, match="at least 3"):
        WaypointPath2D(points=((0.0, 0.0), (1.0, 0.0)), closed=True)
    with pytest.raises(PathFollowError, match="duplicate"):
        WaypointPath2D(points=((0.0, 0.0), (0.0, 0.0), (1.0, 0.0)))

    valid = WaypointPath2D(points=((0.0, 0.0), (1.0, 0.0)))
    with pytest.raises(PathFollowError, match="drive_speed"):
        PathFollowController(valid, drive_speed=0.0)
    with pytest.raises(PathFollowError, match="heading_tolerance"):
        PathFollowController(valid, heading_tolerance=math.pi)

    ctrl = PathFollowController(valid, num_envs=2, device="cpu")
    try:
        poses = ek.array([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], dtype=ek.float32, device="cpu")
        with pytest.raises(PathFollowError, match="duplicates"):
            ctrl.step(poses, 0.02, env_ids=(0, 0))
        with pytest.raises(PathFollowError, match="dt"):
            ctrl.step(poses, 0.0)
    finally:
        ctrl.close()

    with pytest.raises(RuntimeError, match="closed"):
        ctrl.reset()

    # AST gate: robotics and navigation packages must have zero numpy, legacy, or UI imports.
    repo_root = Path(__file__).resolve().parents[2]
    for subpkg in ("src/lambdasim/robotics", "src/lambdasim/navigation"):
        for py_path in sorted((repo_root / subpkg).rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    assert name != "numpy" and not name.startswith("numpy."), f"numpy in {py_path}"
                    assert not name.startswith(("lambda_engine", "PySide", "PyQt")), f"UI import in {py_path}"
                    assert not name.startswith("lambdasim.ui"), f"UI import in {py_path}: {name}"
