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

"""Pure-Ektro differential-drive kinematics and planar pose integration kernels."""

from __future__ import annotations

import ektro as ek

_PI = 3.141592653589793
_TWO_PI = 6.283185307179586
_ARC_EPSILON = 1.0e-6


@ek.func
def _wrap_angle(
    angle: ek.float32,
) -> ek.float32:
    two_pi = ek.float32(_TWO_PI)
    pi = ek.float32(_PI)
    wrapped = angle - two_pi * ek.math.floor((angle + pi) / two_pi)
    if wrapped >= pi:
        wrapped = wrapped - two_pi
    return wrapped


@ek.func
def _extract_planar_from_pose7(
    px: ek.float32,
    py: ek.float32,
    qx: ek.float32,
    qy: ek.float32,
    qz: ek.float32,
    qw: ek.float32,
    fwd_x: ek.float32,
    fwd_y: ek.float32,
    fwd_z: ek.float32,
) -> ek.vec3:
    quat = ek.math.normalize(ek.quat(qx, qy, qz, qw))
    world_fwd = ek.math.quat_rotate(quat, ek.vec3(fwd_x, fwd_y, fwd_z))
    yaw = ek.math.atan2(world_fwd[1], world_fwd[0])
    return ek.vec3(px, py, yaw)


@ek.func
def _integrate_unicycle_step(
    x: ek.float32,
    y: ek.float32,
    yaw: ek.float32,
    linear_vel: ek.float32,
    angular_vel: ek.float32,
    dt: ek.float32,
) -> ek.vec3:
    dtheta = angular_vel * dt
    next_yaw = _wrap_angle(yaw + dtheta)
    if ek.math.abs(dtheta) < ek.float32(_ARC_EPSILON):
        mid_yaw = yaw + ek.float32(0.5) * dtheta
        next_x = x + linear_vel * dt * ek.math.cos(mid_yaw)
        next_y = y + linear_vel * dt * ek.math.sin(mid_yaw)
        return ek.vec3(next_x, next_y, next_yaw)
    radius = linear_vel / angular_vel
    next_x = x + radius * (ek.math.sin(next_yaw) - ek.math.sin(yaw))
    next_y = y - radius * (ek.math.cos(next_yaw) - ek.math.cos(yaw))
    return ek.vec3(next_x, next_y, next_yaw)


@ek.func
def _diff_drive_wheel_rates(
    linear_vel: ek.float32,
    angular_vel: ek.float32,
    wheel_radius: ek.float32,
    wheel_separation: ek.float32,
    left_sign: ek.float32,
    right_sign: ek.float32,
) -> ek.vec2:
    half_turn = ek.float32(0.5) * angular_vel * wheel_separation
    left_omega = left_sign * (linear_vel - half_turn) / wheel_radius
    right_omega = right_sign * (linear_vel + half_turn) / wheel_radius
    return ek.vec2(left_omega, right_omega)


@ek.kernel
def extract_base_planar_poses_kernel(
    body_q: ek.array3d[ek.float32],
    base_link_index: ek.int32,
    fwd_x: ek.float32,
    fwd_y: ek.float32,
    fwd_z: ek.float32,
    out_planar_poses: ek.array2d[ek.float32],
) -> None:
    """Extract world planar poses (x, y, yaw) from batched entity body poses."""
    i = ek.tid()
    planar = _extract_planar_from_pose7(
        body_q[i, base_link_index, 0],
        body_q[i, base_link_index, 1],
        body_q[i, base_link_index, 3],
        body_q[i, base_link_index, 4],
        body_q[i, base_link_index, 5],
        body_q[i, base_link_index, 6],
        fwd_x,
        fwd_y,
        fwd_z,
    )
    out_planar_poses[i, 0] = planar[0]
    out_planar_poses[i, 1] = planar[1]
    out_planar_poses[i, 2] = planar[2]


@ek.kernel
def diff_drive_wheel_vel_kernel(
    linear_vel: ek.array[ek.float32],
    angular_vel: ek.array[ek.float32],
    params: DiffDriveParams,
    out_wheel_vel: ek.array2d[ek.float32],
) -> None:
    """Compute signed left and right wheel angular velocities [rad/s] for each batch row."""
    i = ek.tid()
    rates = _diff_drive_wheel_rates(
        linear_vel[i],
        angular_vel[i],
        params.wheel_radius,
        params.wheel_separation,
        params.left_sign,
        params.right_sign,
    )
    out_wheel_vel[i, 0] = rates[0]
    out_wheel_vel[i, 1] = rates[1]


@ek.kernel
def diff_drive_write_wheel_vel_kernel(
    linear_vel: ek.array[ek.float32],
    angular_vel: ek.array[ek.float32],
    params: DiffDriveParams,
    left_col: ek.int32,
    right_col: ek.int32,
    joint_target_vel: ek.array2d[ek.float32],
) -> None:
    """Write left and right wheel angular velocities [rad/s] into joint_target_vel in place."""
    i = ek.tid()
    rates = _diff_drive_wheel_rates(
        linear_vel[i],
        angular_vel[i],
        params.wheel_radius,
        params.wheel_separation,
        params.left_sign,
        params.right_sign,
    )
    joint_target_vel[i, left_col] = rates[0]
    joint_target_vel[i, right_col] = rates[1]


@ek.kernel
def diff_drive_step_pose_target_kernel(
    linear_vel: ek.array[ek.float32],
    angular_vel: ek.array[ek.float32],
    dt: ek.float32,
    params: DiffDriveParams,
    body_target_col: ek.int32,
    write_wheels: ek.int32,
    left_act_col: ek.int32,
    right_act_col: ek.int32,
    body_targets: ek.array3d[ek.float32],
    joint_target_vel: ek.array2d[ek.float32],
) -> None:
    """Integrate pose targets on the ground plane and optionally write wheel velocity targets."""
    i = ek.tid()
    pz = body_targets[i, body_target_col, 2]
    planar = _extract_planar_from_pose7(
        body_targets[i, body_target_col, 0],
        body_targets[i, body_target_col, 1],
        body_targets[i, body_target_col, 3],
        body_targets[i, body_target_col, 4],
        body_targets[i, body_target_col, 5],
        body_targets[i, body_target_col, 6],
        params.fwd_x,
        params.fwd_y,
        params.fwd_z,
    )
    v = linear_vel[i]
    w = angular_vel[i]
    next_planar = _integrate_unicycle_step(planar[0], planar[1], planar[2], v, w, dt)
    half_yaw = ek.float32(0.5) * (next_planar[2] - params.forward_yaw_offset)

    body_targets[i, body_target_col, 0] = next_planar[0]
    body_targets[i, body_target_col, 1] = next_planar[1]
    body_targets[i, body_target_col, 2] = pz
    body_targets[i, body_target_col, 3] = ek.float32(0.0)
    body_targets[i, body_target_col, 4] = ek.float32(0.0)
    body_targets[i, body_target_col, 5] = ek.math.sin(half_yaw)
    body_targets[i, body_target_col, 6] = ek.math.cos(half_yaw)

    if write_wheels != 0:
        rates = _diff_drive_wheel_rates(
            v,
            w,
            params.wheel_radius,
            params.wheel_separation,
            params.left_sign,
            params.right_sign,
        )
        joint_target_vel[i, left_act_col] = rates[0]
        joint_target_vel[i, right_act_col] = rates[1]


@ek.kernel
def diff_drive_step_kinematic_kernel(
    linear_vel: ek.array[ek.float32],
    angular_vel: ek.array[ek.float32],
    dt: ek.float32,
    params: DiffDriveParams,
    root_qpos_start: ek.int32,
    left_qpos_col: ek.int32,
    right_qpos_col: ek.int32,
    qpos: ek.array2d[ek.float32],
) -> None:
    """Integrate free-root planar pose and wheel joint angles in place inside qpos."""
    i = ek.tid()
    pz = qpos[i, root_qpos_start + 2]
    planar = _extract_planar_from_pose7(
        qpos[i, root_qpos_start + 0],
        qpos[i, root_qpos_start + 1],
        qpos[i, root_qpos_start + 3],
        qpos[i, root_qpos_start + 4],
        qpos[i, root_qpos_start + 5],
        qpos[i, root_qpos_start + 6],
        params.fwd_x,
        params.fwd_y,
        params.fwd_z,
    )
    v = linear_vel[i]
    w = angular_vel[i]
    next_planar = _integrate_unicycle_step(planar[0], planar[1], planar[2], v, w, dt)
    half_yaw = ek.float32(0.5) * (next_planar[2] - params.forward_yaw_offset)

    qpos[i, root_qpos_start + 0] = next_planar[0]
    qpos[i, root_qpos_start + 1] = next_planar[1]
    qpos[i, root_qpos_start + 2] = pz
    qpos[i, root_qpos_start + 3] = ek.float32(0.0)
    qpos[i, root_qpos_start + 4] = ek.float32(0.0)
    qpos[i, root_qpos_start + 5] = ek.math.sin(half_yaw)
    qpos[i, root_qpos_start + 6] = ek.math.cos(half_yaw)

    rates = _diff_drive_wheel_rates(
        v,
        w,
        params.wheel_radius,
        params.wheel_separation,
        params.left_sign,
        params.right_sign,
    )
    qpos[i, left_qpos_col] = qpos[i, left_qpos_col] + rates[0] * dt
    qpos[i, right_qpos_col] = qpos[i, right_qpos_col] + rates[1] * dt


@ek.cls
class DiffDriveParams:
    """Device scalar parameters shared by differential-drive kernels."""

    wheel_radius: ek.float32
    wheel_separation: ek.float32
    left_sign: ek.float32
    right_sign: ek.float32
    fwd_x: ek.float32
    fwd_y: ek.float32
    fwd_z: ek.float32
    forward_yaw_offset: ek.float32


__all__ = [
    "DiffDriveParams",
    "diff_drive_step_kinematic_kernel",
    "diff_drive_step_pose_target_kernel",
    "diff_drive_wheel_vel_kernel",
    "diff_drive_write_wheel_vel_kernel",
    "extract_base_planar_poses_kernel",
]
