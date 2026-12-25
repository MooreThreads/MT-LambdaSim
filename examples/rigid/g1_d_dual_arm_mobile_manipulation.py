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

"""使用 LambdaSim v0.7 与 LambdaEngine v0.7 演示 G1-D 移动双臂抓箱、搬运与放箱到传送带。
Demonstrate G1-D mobile dual-arm bin grasping, transport, and placement on a conveyor in v0.7.

Run from the repository root with --device musa:0 or --device cpu.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from operator import attrgetter
import os
import sys

import ektro as ek
import lambda_engine as lev07
import lambdasim as ls
from lambdasim.core.types import StepContext
from lambdasim.kinematics import IKSolver
from lambdasim.navigation import PathFollowController, WaypointPath2D
from lambdasim.robotics import DifferentialDriveBase, GripperSlot

# 机器人、料箱、传送带资产路径与固定仿真步长（24 FPS）。
# Robot, bin, and conveyor asset paths with fixed 24 FPS simulation timestep.
G1_D_URDF = "robots/g1_d/g1_d_mobile_with_dex1_1.urdf"
BOX_USD = "demo/factory/lx_with_factory_parts.usda"
CONVEYOR_ASSET = "demo/factory/chuansong_dai.usd"
SIM_DT = 1.0 / 24.0


def _find_node_id(entity: ls.Entity, node_path: str) -> int:
    """按绝对节点路径查询实体 GeoDomain 中的 XformNode 索引。
    Look up the XformNode index in an entity's GeoDomain by absolute node path.
    """
    node_paths = tuple(map(attrgetter("path"), entity.geo_domain.xform_nodes))
    return node_paths.index(node_path)


def _material_matches_binding(
    binding: tuple[ek.GeoDomain, int],
    asset: ls.MaterialAsset,
) -> bool:
    """判断场景材质资产是否绑定到指定的 (GeoDomain, material_id)。
    Check whether a scene MaterialAsset is bound to the target (GeoDomain, material_id).
    """
    return binding in asset.bindings


def _find_material_by_view(
    scene: ls.Scene,
    entity: ls.Entity,
    view_path: str,
) -> ls.MaterialAsset:
    """按实体内视图路径查找其共享材质资产。
    Locate the shared MaterialAsset bound to a view path inside an entity.
    """
    domain = entity.geo_domain
    view_paths = tuple(
        map(attrgetter("path"), map(domain.get_view, range(domain.num_geo_views()))),
    )
    view_id = view_paths.index(view_path)
    material_id = domain.get_view(view_id).material_id
    # 视图未绑定材质时直接报错，避免静默跳过外观配置。
    # Fail immediately if the view has no material binding.
    if material_id is None:
        raise RuntimeError(f"View {view_path!r} has no bound material")
    return next(
        filter(
            partial(_material_matches_binding, (domain, int(material_id))),
            scene.material_assets,
        ),
    )


def _set_pbr_material(
    material: ls.MaterialAsset,
    *,
    metallic: float,
    roughness: float,
    diffuse_color: tuple[float, float, float],
) -> None:
    """统一设置材质的金属度、粗糙度与基色参数。
    Configure metallic, roughness, and diffuseColor on one MaterialAsset.
    """
    material.set_parameter("metallic", type_name="float", value=metallic)
    material.set_parameter("roughness", type_name="float", value=roughness)
    material.set_parameter("diffuseColor", type_name="color3f", value=diffuse_color)


class MobileManipulationTask:
    """编排 G1-D 双臂抓取、抬起、180 度转向行驶、下降与放箱全流程。
    Orchestrate G1-D dual-arm grasping, lifting, 180-degree transport, lowering, and release.
    """

    def __init__(
        self,
        scene: ls.Scene,
        robot: ls.RigidEntity,
        box: ls.RigidEntity,
        slots: ls.components.GripperSlotComponent,
    ) -> None:
        self.scene = scene
        self.robot = robot
        self.box = box
        self.device = str(scene.sim_data.device)
        self.box_link_index = box.link_paths.index("/root/obj/box/Box")

        # 绑定差速底盘控制器（pose_target 模式同步更新底盘位姿目标与双轮角速度）。
        # Bind the differential-drive base (pose_target updates both base pose target and wheel rates).
        self.base = DifferentialDriveBase(
            robot,
            left_wheel_joint="Left_Wheel_Joint",
            right_wheel_joint="Right_Wheel_Joint",
            wheel_radius=0.085,
            local_forward_axis=ek.vec3(1.0, 0.0, 0.0),
            local_up_axis=ek.vec3(0.0, 0.0, 1.0),
            left_joint_sign=-1.0,
            right_joint_sign=1.0,
        )

        # TCP 向夹掌收回 1 cm，使夹指沿接近方向深入 1 cm 稳固贴合箱沿。
        # Retract TCP 1 cm toward the palm so fingers insert 1 cm deeper along the grasp approach.
        tcp_local = ek.mat44(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.09],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        self.lift_col = robot.actuated_joint_paths.index("/G1_D_with_DEX1_1/joints/LZ_mt_Joint")
        self.finger_col = robot.actuated_joint_paths.index(
            "/G1_D_with_DEX1_1/joints/left_dex1_1_joint1_1",
        )
        arm_joints = robot.actuated_joint_paths[self.lift_col + 2 : self.finger_col]
        self.ik = IKSolver(
            robot,
            ee_links=("left_dex1_1_base_link", "right_dex1_1_base_link"),
            active_joints=arm_joints,
            ee_local_xforms=(tcp_local, tcp_local),
            max_iters=256,
            position_tol=0.003,
            rotation_tol=0.04,
            max_step_norm=0.25,
            max_position_error=0.03,
        )

        # 读取夹指开合限位与升降柱目标行程，并缓存初始关节状态。
        # Read finger limits and lift stroke, then cache the initial joint state.
        self.opened = float(self.ik.model.actuated_dof_limits[self.finger_col][0])
        self.closed = float(self.ik.model.actuated_dof_limits[self.finger_col][1])
        lift_upper = float(self.ik.model.actuated_dof_limits[self.lift_col][1])
        self.root_qpos_dim = int(robot.get_qpos().refresh().shape[1]) - len(
            robot.actuated_joint_paths,
        )
        self.initial_qpos = ek.clone(robot.get_qpos().refresh())
        ek.fill(
            self.initial_qpos[:, self.root_qpos_dim + self.finger_col : self.root_qpos_dim + self.finger_col + 4],
            self.opened,
        )
        self.ik_qpos = ek.clone(self.initial_qpos)
        self.joint_targets = ek.clone(self.initial_qpos[:, self.root_qpos_dim :])
        self.lift_initial = float(self.joint_targets[0, self.lift_col])
        self.lift_target = min(lift_upper, self.lift_initial + 0.05)

        # 基于料箱当前世界位姿批量采样双臂抓取槽候选并调用批量 IK 筛选最优解。
        # Sample dual-arm grasp pose groups at the bin world pose and pick the best batch IK match.
        box_pose = self._box_pose()
        box_world = ek.math.transform_to_matrix(
            ek.transform(ek.vec3(*box_pose[:3]), ek.quat(*box_pose[3:])),
        )
        pose_groups = slots.sample_pose_groups(
            count=50,
            seed=7,
            parent_world_xform=box_world,
        )
        batch_result = self.ik.solve_batch(pose_groups, qpos=self.initial_qpos)
        # 无可达双臂抓取候选时立即失败，不进入无效接近阶段。
        # Fail fast when no dual-arm grasp candidate is reachable for the bin pose.
        if batch_result.best_index is None:
            raise RuntimeError("No reachable dual-arm grasp for this box pose")
        best_index = int(batch_result.best_index)
        self.target_pair = pose_groups[best_index]
        print("Best grasp candidate:", best_index, flush=True)

        self.state = "approach"
        self.elapsed = 0.0
        self.closure = 0.0
        self.last_step_index = 0
        self.path_controller: PathFollowController | None = None
        self.robot.set_joint_targets(self.joint_targets)

    def _box_pose(self) -> list[float]:
        """读取料箱主刚体在世界系下的 7 维位姿 [x, y, z, qx, qy, qz, qw]。
        Read the bin rigid body's 7D world pose [x, y, z, qx, qy, qz, qw].
        """
        return self.box.get_link_poses().refresh().to_list()[0][self.box_link_index]

    def _box_speed(self) -> float:
        """读取料箱主刚体的世界系线速度标量 [m/s]。
        Read the bin rigid body's world linear speed magnitude [m/s].
        """
        velocity = self.box.get_link_velocities().refresh().to_list()[0][self.box_link_index]
        return float(ek.math.length(ek.vec3(*velocity[:3])))

    def _enter(self, state: str, current_time: float) -> None:
        """切换任务阶段并打印带时间戳的阶段日志。
        Transition to the next task stage and log the elapsed simulation timestamp.
        """
        self.state = state
        self.elapsed = 0.0
        print(f"{current_time:.2f}s: {state}", flush=True)

    def _set_lift_height(self, value: float) -> None:
        """同步写入两级升降柱关节目标位置 [m]。
        Write the target extension [m] to both lift column joints.
        """
        ek.fill(self.joint_targets[:, self.lift_col : self.lift_col + 2], value)

    def _set_finger_target(self, value: float) -> None:
        """同步写入左右手全部 4 个夹指关节目标位置 [rad]。
        Write the target angle [rad] to all four finger joints on both hands.
        """
        ek.fill(self.joint_targets[:, self.finger_col : self.finger_col + 4], value)

    def _approach(self, dt: float, current_time: float) -> None:
        """基于实测底盘位姿做限速单步 IK 逼近，收敛后转入合爪阶段。
        Advance rate-limited single-iteration IK using measured base pose until convergence.
        """
        measured_qpos = self.robot.get_qpos().refresh()
        ek.copy(self.ik_qpos[:, : self.root_qpos_dim], measured_qpos[:, : self.root_qpos_dim])
        step = self.ik.solve(
            self.target_pair,
            qpos=self.ik_qpos,
            max_iters=1,
            max_step_norm=0.6 * dt,
        )
        ek.copy(self.ik_qpos, step.joint_positions)
        ek.copy(self.joint_targets, step.actuated_positions)
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 当双臂位姿误差同时满足容差后进入合爪阶段。
        # Transition to gripper closing once dual-arm IK reports convergence.
        if bool(step.success.to_list()[0]):
            self._enter("close", current_time)

    def _close(self, dt: float, current_time: float) -> None:
        """平滑闭合双手夹指并等待物理接触稳定。
        Smoothly close both grippers and let physical contacts settle.
        """
        self.closure = min(1.0, self.closure + dt / 2.5)
        self._set_finger_target(ek.math.lerp(self.opened, self.closed, self.closure))
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 闭合完成并稳态保持后转入抬箱阶段。
        # Enter lifting once fingers have closed and contacts settled.
        if self.elapsed >= 3.5:
            self._enter("lift", current_time)

    def _lift(self, dt: float, current_time: float) -> None:
        """缓慢抬升升降柱，实测料箱离桌后规划 180 度掉头并后退 0.2 m 的路径。
        Raise the lift column, verify bin clearance, then create the 0.2 m transport path.
        """
        current_lift = float(self.joint_targets[0, self.lift_col])
        next_lift = min(self.lift_target, current_lift + 0.025 * dt)
        self._set_lift_height(next_lift)
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 升降柱尚未到位或稳态等待未结束时继续保持抬升。
        # Keep lifting until target extension and settle time are reached.
        if next_lift < self.lift_target - 1.0e-6 or self.elapsed < 3.5:
            return
        # 通过真实刚体高度验证抓取有效，不用指令位置冒充结果。
        # Verify real bin lift height rather than inferring success from joint targets.
        if self._box_pose()[2] < 0.56:
            raise RuntimeError("The bin did not lift clear of the table")
        x, y, yaw = self.base.get_planar_poses().to_list()[0]
        goal = (x - 0.2 * float(ek.math.cos(yaw)), y - 0.2 * float(ek.math.sin(yaw)))
        # 释放旧路径控制器并新建当前位姿到传送带工位的路径跟踪器。
        # Close any previous controller and construct a fresh route to the conveyor station.
        if self.path_controller is not None:
            self.path_controller.close()
        self.path_controller = PathFollowController(
            WaypointPath2D(points=((x, y), goal)),
            drive_speed=0.05,
            turn_rate=0.3,
            waypoint_tolerance=0.003,
            heading_tolerance=0.02,
            num_envs=1,
            device=self.device,
        )
        self._enter("transport", current_time)

    def _transport(self, dt: float, current_time: float) -> None:
        """闭环跟踪底盘路径并在搬运全程监控料箱高度。
        Track the transport path in closed loop while monitoring held bin clearance.
        """
        # 行驶过程中料箱滑落低于阈值时立刻报错。
        # Fail immediately if the held bin slips below the safety height during transport.
        if self._box_pose()[2] < 0.54:
            raise RuntimeError("The bin slipped during transport")
        assert self.path_controller is not None
        poses = self.base.get_planar_poses()
        output = self.path_controller.step(poses, dt)
        self.base.apply_command(
            output.linear_velocity,
            output.angular_velocity,
            mode="pose_target",
            dt=dt,
        )
        # 到达目标工位后转入驻停阶段。
        # Enter braking once the path controller reports completion.
        if bool(output.finished.to_list()[0]):
            self._enter("brake", current_time)

    def _brake(self, dt: float, current_time: float) -> None:
        """零速驻停等待底盘与负载晃动衰减。
        Hold zero base velocity to damp chassis and payload sway before lowering.
        """
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 驻停满 1 秒后开始下降料箱。
        # Begin lowering after 1.0 s of braking.
        if self.elapsed >= 1.0:
            self._enter("lower", current_time)

    def _lower(self, dt: float, current_time: float) -> None:
        """将升降柱平稳降回初始高度，使料箱落到传送带接收面。
        Lower the lift column back to its initial height onto the conveyor receiving surface.
        """
        current_lift = float(self.joint_targets[0, self.lift_col])
        next_lift = max(self.lift_initial, current_lift - 0.025 * dt)
        self._set_lift_height(next_lift)
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 升降柱回位并保持稳定后转入松爪阶段。
        # Transition to gripper release once lowered and settled.
        if next_lift <= self.lift_initial + 1.0e-6 and self.elapsed >= 3.5:
            self._enter("release", current_time)

    def _release(self, dt: float, current_time: float) -> None:
        """平滑张开双手夹指释放料箱。
        Smoothly open both grippers to release the bin.
        """
        self.closure = max(0.0, self.closure - dt / 2.5)
        self._set_finger_target(ek.math.lerp(self.opened, self.closed, self.closure))
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 夹指完全张开后进入放置稳定性检验阶段。
        # Enter placement settling verification once the fingers are fully open.
        if self.closure == 0.0:
            self._enter("settle", current_time)

    def _settle(self, dt: float, current_time: float) -> None:
        """等待释放后的接触稳定并校验料箱落点与残余速度。
        Wait for post-release contact settling and verify final bin position and speed.
        """
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)
        # 等待 2 秒让料箱和内部零件充分静止。
        # Wait 2.0 s for the bin and internal parts to settle.
        if self.elapsed < 2.0:
            return
        x, y, z = self._box_pose()[:3]
        speed = self._box_speed()
        # 校验料箱是否稳妥落在 X=-0.7、Z=0.5 传送带接收面上。
        # Verify the bin rests stably on the conveyor receiving surface at X=-0.7, Z=0.5.
        if abs(x + 0.7) > 0.20 or abs(y) > 0.20 or abs(z - 0.5) > 0.025 or speed > 0.03:
            raise RuntimeError(f"Bin placement failed: xyz={(x, y, z)}, speed={speed}")
        self._enter("done", current_time)

    def _done(self, dt: float, current_time: float) -> None:
        """任务完成后保持底盘静止。
        Hold zero base velocity after task completion.
        """
        del current_time
        self.base.apply_command(0.0, 0.0, mode="pose_target", dt=dt)

    def reset(self) -> None:
        """在时间轴回零重放时重置任务状态机与关节目标缓存。
        Reset task state and joint target buffers when the timeline rewinds.
        """
        ek.copy(self.ik_qpos, self.initial_qpos)
        ek.copy(self.joint_targets, self.initial_qpos[:, self.root_qpos_dim :])
        self.state = "approach"
        self.elapsed = 0.0
        self.closure = 0.0
        # 释放上一轮路径控制器避免状态残留。
        # Release any prior path controller so replay starts cleanly.
        if self.path_controller is not None:
            self.path_controller.close()
            self.path_controller = None

    def on_pre_step(self, ctx: StepContext) -> None:
        """作为 Scene.subscribe_pre_step 回调，在每步物理上传控制前推进状态机。
        Scene pre-step callback advancing the task state machine before control upload.
        """
        # 检测到时间轴回零（step_index 回退）时同步重置任务状态。
        # Reset task state when step_index rewinds after Scene.reset().
        if ctx.step_index <= self.last_step_index:
            self.reset()
        self.last_step_index = ctx.step_index
        self.elapsed += ctx.dt
        # 每个活跃阶段设置 45 秒超时保护，避免静默卡死。
        # Enforce a 45 s per-stage timeout so failures surface explicitly.
        if self.state != "done" and self.elapsed > 45.0:
            raise RuntimeError(f"Task stage timed out: {self.state}")
        getattr(self, "_" + self.state)(ctx.dt, ctx.time)
        self.robot.set_joint_targets(self.joint_targets)

    def close(self) -> None:
        """释放路径控制器、差速底盘和 IK 求解器的设备缓存。
        Release device scratch buffers owned by PathFollowController, base, and IKSolver.
        """
        # 若路径控制器已创建则先关闭。
        # Close the path controller if one was created during transport.
        if self.path_controller is not None:
            self.path_controller.close()
            self.path_controller = None
        self.base.close()
        self.ik.close()


def _configure_robot_materials(scene: ls.Scene, robot: ls.RigidEntity) -> None:
    """按参考外观调整 G1-D 躯干、手掌、指节与底盘的共享 PBR 材质。
    Adjust G1-D torso, palm, finger, and chassis shared PBR materials.
    """
    _set_pbr_material(
        _find_material_by_view(
            scene, robot, "/G1_D_with_DEX1_1/left_wrist_yaw_link/visual/_0/mesh",
        ),
        metallic=1.0, roughness=0.5, diffuse_color=(0.39, 0.39, 0.39),
    )
    _set_pbr_material(
        _find_material_by_view(
            scene, robot, "/G1_D_with_DEX1_1/right_dex1_1_base_link/visual/_0/mesh",
        ),
        metallic=0.2, roughness=0.6, diffuse_color=(0.02, 0.02, 0.02),
    )
    _set_pbr_material(
        _find_material_by_view(
            scene, robot, "/G1_D_with_DEX1_1/right_dex1_1_link1_2/visual/_0/mesh",
        ),
        metallic=0.9, roughness=0.5, diffuse_color=(0.56, 0.56, 0.56),
    )
    _set_pbr_material(
        _find_material_by_view(
            scene, robot, "/G1_D_with_DEX1_1/right_dex1_1_link1_3/visual/_0/mesh",
        ),
        metallic=0.0, roughness=0.5, diffuse_color=(0.01, 0.01, 0.01),
    )
    _set_pbr_material(
        _find_material_by_view(
            scene, robot, "/G1_D_with_DEX1_1/AGV_link/visual/_0/mesh",
        ),
        metallic=0.9, roughness=0.5, diffuse_color=(0.2707479, 0.2707479, 0.2707479),
    )


def _attach_robot_cameras(robot: ls.RigidEntity) -> None:
    """将头部与双腕 CameraSensorComponent 挂载到机器人对应连杆节点。
    Attach head and dual-wrist CameraSensorComponent instances onto robot link nodes.
    """
    head_rotation = ek.vec3(42.4, 0.0, -90.0)
    head_mount = ek.math.transform_from_euler(ek.vec3(0.0442, 0.0296, 0.4900), head_rotation)
    head_pos = ek.math.transform_point(head_mount, ek.vec3(0.0, 0.0, -0.05))
    robot.add_component(
        ls.components.CameraSensorComponent(
            name="HeadCamera",
            local_position=head_pos,
            local_rotation=head_rotation,
            fov_y=81.305,
            near=0.1,
            far=10.0,
            width=640,
            height=480,
        ),
        xform_node_id=_find_node_id(robot, "/G1_D_with_DEX1_1/head_link"),
    )
    robot.add_component(
        ls.components.CameraSensorComponent(
            name="LeftWristCamera",
            local_position=ek.vec3(0.003, 0.0627, 0.0555),
            local_rotation=ek.vec3(60.0, 0.0, 0.0),
            fov_y=74.713,
            near=0.03,
            far=10.0,
            width=640,
            height=480,
        ),
        xform_node_id=_find_node_id(robot, "/G1_D_with_DEX1_1/left_dex1_1_base_link"),
    )
    robot.add_component(
        ls.components.CameraSensorComponent(
            name="RightWristCamera",
            local_position=ek.vec3(-0.003, 0.0627, 0.0555),
            local_rotation=ek.vec3(60.0, 0.0, 0.0),
            fov_y=74.713,
            near=0.03,
            far=10.0,
            width=640,
            height=480,
        ),
        xform_node_id=_find_node_id(robot, "/G1_D_with_DEX1_1/right_dex1_1_base_link"),
    )


def _attach_box_gripper_slots(box: ls.RigidEntity) -> ls.components.GripperSlotComponent:
    """在料箱 /root/obj/box/Box 节点挂载包含双侧抓手槽的 GripperSlotComponent。
    Attach one GripperSlotComponent with two rim grasp slots on the bin /root/obj/box/Box node.
    """
    slot_left = GripperSlot(
        center=ek.vec3(0.13769099116325378, 0.0, 0.130167156457901),
        forward=ek.vec3(0.0, 0.0, -1.0),
        span_axis=ek.vec3(-1.0, 0.0, 0.0),
        up_range=0.15,
        slot_input_angle=60.0,
        LR=0,
        GroupName="group_a",
    )
    slot_right = GripperSlot(
        center=ek.vec3(-0.14723655581474304, 0.0, 0.12868328392505646),
        forward=ek.vec3(0.0, 0.0, -1.0),
        span_axis=ek.vec3(-1.0, 0.0, 0.0),
        up_range=0.15,
        slot_input_angle=60.0,
        LR=1,
        GroupName="group_a",
    )
    slots = ls.components.GripperSlotComponent([slot_left, slot_right])
    box.add_component(slots, xform_node_id=_find_node_id(box, "/root/obj/box/Box"))
    return slots


def build_scene(device: str) -> tuple[ls.Scene, MobileManipulationTask]:
    """构建完整 v0.7 G1-D 移动操作场景、物理参数、求解器与任务状态机。
    Build the complete v0.7 G1-D mobile manipulation scene, physics overrides, solver, and task.
    """
    scene = ls.Scene(num_envs=1)

    # 头顶一盏 3x3 m 矩形面积光向下照明。
    # Illuminate the scene with one downward-facing 3x3 m overhead rectangular area light.
    scene.add_light(
        ls.RectLight(
            center=(0.0, 0.0, 3.0),
            size=(3.0, 3.0),
            dir=(0.0, 0.0, -1.0),
            intensity=10.0,
            castShadow=True,
        ),
        name="overhead",
    )

    # 直载 G1-D URDF 资产、设置外观材质并挂载头部与双腕相机传感器。
    # Load the G1-D URDF directly, configure shared materials, and attach head/wrist cameras.
    robot = scene.add_rigid(ls.resolve_asset_path(G1_D_URDF), name="g1_d")
    robot.visualization = ls.VisualizationSetting(color=(0.65, 0.70, 0.80), mode="surface")
    _configure_robot_materials(scene, robot)
    _attach_robot_cameras(robot)

    # 加载满载工业零件的料箱，绕 Z 轴旋转 90 度置于拾取桌面并挂载双侧 GripperSlotComponent。
    # Load the parts-filled bin rotated +90 deg about Z on the pickup table with GripperSlotComponent.
    half_sqrt2 = math.sqrt(0.5)
    box = scene.add_rigid(
        ls.resolve_asset_path(BOX_USD),
        name="box",
        pos=(0.5, 0.0, 0.5),
        quat=(0.0, 0.0, half_sqrt2, half_sqrt2),
    )
    box.visualization = ls.VisualizationSetting(color=(0.45, 0.72, 0.90), mode="surface")
    slots = _attach_box_gripper_slots(box)

    # 拾取桌面与地面（驱动轮最低点位于 Z=-0.1112771 m）。
    # Pickup tabletop and ground plane (drive wheel bottoms touch Z=-0.1112771 m).
    scene.add_box(
        name="tabletop",
        pos=(0.5, 0.0, 0.48),
        half_extents=(0.25, 0.20, 0.02),
        static=True,
    )
    scene.add_plane(
        name="ground",
        pos=(0.0, 0.0, -0.1112771),
        width=6.0,
        length=6.0,
        friction=(0.8, 0.005, 0.0001),
        color=(0.38, 0.40, 0.43),
    )

    # 加载仓库内传送带视觉资产，转 Z-up 使顶面对齐 Z=0.5 m，并复制金属材质赋给传送带。
    # Load the repo conveyor visual asset in Z-up aligned to Z=0.5 m and assign a copied Steel material.
    conveyor = scene.add_visual(
        ls.resolve_asset_path(CONVEYOR_ASSET),
        name="conveyor",
        pos=(-0.7, -1.30, 0.5 - 0.495877624),
        quat=(half_sqrt2, 0.0, 0.0, half_sqrt2),
    )
    steel_material = _find_material_by_view(
        scene, box, "/root/obj/box/Cargo/ref3_6_smooth_stepped_bushing_01/Mesh",
    )
    conveyor_material = scene.duplicate_material(steel_material, name="ConveyorSteel")
    conveyor_material.set_parameter("roughness", type_name="float", value=0.3)
    tuple(
        map(
            partial(scene.assign_material, conveyor_material, conveyor),
            range(conveyor.geo_domain.num_geo_views()),
        ),
    )

    # 显式静态接收碰撞面（隐藏显示、保留物理碰撞支撑放置后的料箱）。
    # Explicit static receiving surface (hidden visually while supporting the placed bin physically).
    scene.add_box(
        name="conveyor_surface",
        pos=(-0.7, -1.30, 0.49),
        half_extents=(0.315, 2.21, 0.01),
        static=True,
        color=(0.18, 0.20, 0.23),
        friction=(0.8, 0.005, 0.0001),
        visible=False,
    )

    # 配置双手夹指高摩擦、夹指驱动刚度与料箱本体质量/摩擦。
    # Configure high finger friction, finger actuator stiffness, and bin mass/friction.
    robot_prefix = "/G1_D_with_DEX1_1"
    robot.set_contact_properties(
        links=(
            f"{robot_prefix}/left_dex1_1_link1_1", f"{robot_prefix}/left_dex1_1_link1_2",
            f"{robot_prefix}/left_dex1_1_link1_3", f"{robot_prefix}/left_dex1_1_link2_1",
            f"{robot_prefix}/left_dex1_1_link2_2", f"{robot_prefix}/left_dex1_1_link2_3",
            f"{robot_prefix}/right_dex1_1_link1_1", f"{robot_prefix}/right_dex1_1_link1_2",
            f"{robot_prefix}/right_dex1_1_link1_3", f"{robot_prefix}/right_dex1_1_link2_1",
            f"{robot_prefix}/right_dex1_1_link2_2", f"{robot_prefix}/right_dex1_1_link2_3",
        ),
        sliding_friction=10.0,
        torsional_friction=10.005,
        rolling_friction=0.0001,
    )
    robot.set_actuator_properties(
        joints=(
            f"{robot_prefix}/joints/left_dex1_1_joint1_1",
            f"{robot_prefix}/joints/left_dex1_1_joint2_1",
            f"{robot_prefix}/joints/right_dex1_1_joint1_1",
            f"{robot_prefix}/joints/right_dex1_1_joint2_1",
        ),
        stiffness=1000.0,
    )
    box.set_body_properties(links="/root/obj/box/Box", mass=0.3)
    box.set_contact_properties(
        links="/root/obj/box/Box",
        sliding_friction=10.0,
        torsional_friction=10.005,
    )

    # 配置 MuJoCo 求解器（elliptic 摩擦锥 + 16 子步 + AGV_link 位姿目标驱动）。
    # Configure SolverMuJoCo with elliptic cone, 16 substeps, and AGV_link pose-target control.
    scene.add_solver(
        ls.SolverMuJoCo(
            physics_options=ls.MujocoPhysicsOptions(
                integrator="implicitfast",
                cone="elliptic",
                impratio=10.0,
                disableflags=0,
            ),
            build_config=ls.MujocoBuildConfig(
                nconmax=1024,
                njmax=2048,
                mocap_body_paths=("/G1_D_with_DEX1_1/AGV_link",),
            ),
            substep_count=16,
            use_graph=False,
        ),
    )
    scene.finalize(device=device)

    task = MobileManipulationTask(scene, robot, box, slots)
    scene.subscribe_pre_step(task.on_pre_step)
    return scene, task


def parse_args() -> argparse.Namespace:
    """解析命令行参数。Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="G1-D dual-arm mobile manipulation in LambdaSim v0.7 + LambdaEngine v0.7.",
    )
    parser.add_argument("--device", default="musa:0", help="Compute device (musa:0, vulkan:0 or cpu).")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Initialize the editor offscreen, process events briefly, and exit.",
    )
    return parser.parse_args()


def main() -> int:
    """构建场景、挂载 Lambda Render 并启动 LambdaEngine v0.7 编辑器。
    Build the scene, attach Lambda Render, and launch the LambdaEngine v0.7 editor.
    """
    args = parse_args()
    # 无头冒烟验证自动使用 Qt offscreen 平台。
    # Automatically use Qt offscreen platform during smoke-test runs.
    if args.smoke_test and "QT_QPA_PLATFORM" not in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    scene, task = build_scene(args.device)
    render_device = "vulkan:0" if args.device == "cpu" else args.device
    delegate = lev07.LambdaRenderViewportDelegate(
        device=render_device,
        spp=1,
        enable_denoising=True,
        enable_taa=True,
        domelight=False,
    )
    application = lev07.create_application(
        scene,
        argv=[sys.argv[0]],
        render_delegate=delegate,
        activate_render_delegate=False,
    )

    # 设置初始观察相机与 24 FPS / 1..1800 帧时间轴。
    # Configure the default viewport camera and 24 FPS / frames 1..1800 timeline.
    managed = lev07.ViewportManager.get_instance().get_viewport("viewport")
    managed.viewport.camera.position = (3.0, -4.0, 2.5)
    managed.viewport.camera.target = (-0.2, 0.0, 0.65)
    managed.viewport.camera.up = (0.0, 0.0, 1.0)
    managed.viewport.camera_controller.sync_from_camera()

    window = application.main_window
    timeline = window.editor_layout.time_view_controller
    timeline.set_fps(24)
    timeline.set_time_range(1, 1800)
    timeline.set_frame_range(1, 1800)
    window.setWindowTitle("G1-D Mobile Manipulation - LambdaSim v0.7")
    window.statusBar().showMessage(
        "Play: grasp -> lift -> turn 180 deg -> drive 0.2 m -> place on conveyor",
    )
    window.resize(1440, 900)

    # 冒烟测试 200 ms 后自动退出事件循环。
    # Quit automatically after 200 ms during offscreen smoke verification.
    if args.smoke_test:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(200, application.qt_app.quit)
    try:
        return application.exec()
    finally:
        task.close()
        scene.close()


# 仅作为脚本直接运行时启动编辑器。
# Launch the editor only when executed directly as a script.
if __name__ == "__main__":
    raise SystemExit(main())
