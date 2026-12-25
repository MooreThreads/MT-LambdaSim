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

"""拖动末端 Gizmo 求解 Franka FR3 6-DoF IK（纯运动学，零物理求解器）。
Drag the TCP Gizmo to solve Franka FR3 6-DoF IK (pure kinematic, no dynamics solver).
"""

from __future__ import annotations

import argparse
from functools import partial
import itertools

import lambda_engine as lev07
import lambdasim as ls
from lambdasim.kinematics import IKSolver

# 内置 Franka FR3 资产路径、7 轴机械臂关节名与非奇异初始姿态。
# Built-in Franka FR3 USD path, seven arm joint names, and non-singular initial qpos.
FR3_USD = "robots/fr3/fr3_franka_hand.usda"
ARM_JOINTS = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)
HOME_QPOS = ((0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.04, 0.04),)


def on_gizmo_changed(
    robot: ls.RigidEntity,
    ik: IKSolver,
    viewport: object,
    world_xform: tuple[float, ...],
) -> None:
    """响应 Gizmo 拖拽，求解稳态 IK 并刷新视口。
    Solve steady-state IK on Gizmo drag and refresh the interactive viewport.
    """
    result = ik.solve(world_xform)
    robot.set_qpos(result.joint_positions)
    viewport.sync_simulation()


def main() -> int:
    """启动 Franka FR3 IK + Gizmo 示例窗口。
    Launch the Franka FR3 interactive IK Gizmo demo window.
    """
    parser = argparse.ArgumentParser(description="Franka FR3 interactive IK Gizmo demo.")
    parser.add_argument("--device", default="cpu", help="Compute device (cpu, musa:0 or vulkan:0).")
    args = parser.parse_args()

    # 声明纯运动学刚体（kinematic=True，零假 Solver），走统一 RigidEntityDesc 与 SimData。
    # Declare a pure-kinematic rigid robot using the canonical RigidEntityDesc and SimData.
    scene = ls.Scene()
    robot = scene.add_rigid(ls.resolve_asset_path(FR3_USD), name="fr3", kinematic=True)
    scene.add_light(ls.DomeLight(intensity=1.0), name="dome")
    scene.finalize(device=args.device)
    robot.set_qpos(HOME_QPOS)

    # 显式创建 IK Solver，绑定末端连杆 fr3_hand_tcp 与活跃关节。
    # Explicitly create IKSolver bound to fr3_hand_tcp and the seven arm joints.
    ik = IKSolver(robot, ee_links="fr3_hand_tcp", active_joints=ARM_JOINTS)

    # 启动 v07 编辑器并在末端挂载 RT Gizmo。
    # Launch the editor and attach an RT Gizmo at the current TCP pose.
    app = lev07.create_application(scene)
    viewport = lev07.ViewportManager.get_instance().get_viewport("viewport").viewport
    tcp_world = ik.compute_ee_poses()[0, 0].to_list()
    viewport.add_gizmo(
        "fr3_tcp_ik",
        world_xform=tuple(itertools.chain.from_iterable(tcp_world)),
        mode="rt",
        space="local",
        size_world=0.10,
        on_change=partial(on_gizmo_changed, robot, ik, viewport),
    )
    app.main_window.setWindowTitle("Franka FR3 · New IK Gizmo")
    code = app.exec()
    ik.close()
    scene.close()
    return code


# 仅作为脚本直接运行时启动示例。
# Run the example only when executed directly as a script.
if __name__ == "__main__":
    raise SystemExit(main())
