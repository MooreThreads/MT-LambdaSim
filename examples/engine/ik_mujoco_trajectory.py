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

"""按关节速度限位离线规划 Franka FR3 轨迹，并交给 MuJoCo 积分跟踪。
Plan a joint-rate-limited Franka FR3 trajectory and track it via MuJoCo dynamics integration.
"""

from __future__ import annotations

import argparse
from functools import partial

import ektro as ek
import lambda_engine as lev07
import lambdasim as ls
from lambdasim.kinematics import IKSolver, JointTrajectory

# 内置 Franka FR3 资产路径与 7 轴机械臂完整关节路径。
# Built-in Franka FR3 USD path and seven arm USD joint paths.
FR3_USD = "robots/fr3/fr3_franka_hand.usda"
ARM_JOINTS = (
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint1",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint2",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint3",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint4",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint5",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint6",
    "/World/Embodies/fr3_franka_hand/Joints/fr3_joint7",
)


def on_pre_step(
    robot: ls.RigidEntity,
    joint_traj: JointTrajectory,
    ctx: ls.StepContext,
) -> None:
    """在每步 upload_control 前采样限速关节轨迹并喂给 MuJoCo。
    Sample the rate-limited JointTrajectory before upload_control and write MuJoCo joint targets.
    """
    robot.set_joint_targets(joint_traj.sample_targets(ctx.time), env_ids=ctx.env_ids)


def main() -> int:
    """启动 Franka FR3 限速轨迹规划 + MuJoCo 仿真窗口。
    Launch the Franka FR3 rate-limited trajectory tracking demo with MuJoCo.
    """
    parser = argparse.ArgumentParser(description="Franka FR3 rate-limited IK trajectory with MuJoCo.")
    parser.add_argument("--device", default="musa:0", help="Compute device (cpu, musa:0 or vulkan:0).")
    args = parser.parse_args()

    # 声明动态刚体，配置重力补偿、非奇异初始位形、角速度上限 [rad/s] 与位置伺服参数。
    # Declare a dynamic rigid robot with gravcomp, non-singular initial pose, speed limits, and PD gains.
    scene = ls.Scene()
    robot = scene.add_rigid(ls.resolve_asset_path(FR3_USD), name="fr3")
    robot.set_body_properties(gravcomp=1.0)
    robot.set_joint_properties(joints=ARM_JOINTS, velocity_limit=1.2)
    robot.set_joint_properties(joints=ARM_JOINTS[1], initial_position=-0.4)
    robot.set_joint_properties(joints=ARM_JOINTS[3], initial_position=-2.0)
    robot.set_joint_properties(joints=ARM_JOINTS[5], initial_position=1.6)
    robot.set_joint_properties(joints=ARM_JOINTS[6], initial_position=0.785)
    robot.set_actuator_properties(
        joints=ARM_JOINTS,
        mode="position",
        stiffness=1000.0,
        damping=100.0,
        effort_limit=87.0,
    )
    scene.add_light(ls.DomeLight(intensity=1.0), name="dome")
    scene.add_solver(ls.MujocoEktroSolver())
    scene.finalize(device=args.device)

    # 显式创建 IK Solver（与 MuJoCo 共享同一份 RigidEntityDesc），按 velocity_limit 规划空间路点轨迹。
    # Create IKSolver sharing RigidEntityDesc with MuJoCo and plan a rate-limited JointTrajectory.
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=ARM_JOINTS)
    ee_start = ik.compute_ee_poses()[0, 0]
    ee_mid = ek.math.transform_compose(
        ek.vec3(0.45, 0.00, 0.55),
        ek.quat(1.0, 0.0, 0.0, 0.0),
        ek.vec3(1.0, 1.0, 1.0),
    )
    ee_goal = ek.math.transform_compose(
        ek.vec3(0.45, 0.25, 0.40),
        ek.quat(1.0, 0.0, 0.0, 0.0),
        ek.vec3(1.0, 1.0, 1.0),
    )
    joint_traj = ik.plan_trajectory(waypoints=(ee_start, ee_mid, ee_goal))
    # 规划存在不可达路点时立即报错，不把无效轨迹送入仿真。
    # Fail fast when any waypoint is unreachable instead of feeding an invalid trajectory.
    if not joint_traj.all_succeeded:
        raise RuntimeError("IK trajectory planning failed for one or more waypoints")

    # 绑定步前回调并启动编辑器（点击 TimeView Play 即按物理时间积分跟踪轨迹）。
    # Bind pre_step and launch the editor (press Play in TimeView to simulate tracking).
    scene.subscribe_pre_step(partial(on_pre_step, robot, joint_traj))
    app = lev07.create_application(scene)
    app.main_window.setWindowTitle("Franka FR3 · Rate-Limited IK Trajectory (MuJoCo)")
    code = app.exec()
    ik.close()
    scene.close()
    return code


# 仅作为脚本直接运行时启动示例。
# Run the example only when executed directly as a script.
if __name__ == "__main__":
    raise SystemExit(main())
