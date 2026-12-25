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

"""GPU kernels translating native controls and poses."""

from __future__ import annotations

import ektro as ek

_MJ_JOINT_FREE = 0
_MJ_JOINT_HINGE = 1
_MJ_JOINT_SLIDE = 2
_MJ_JOINT_BALL = 3
_MJ_JOINT_FIXED = -1

_CONTROL_DIRECT = 0
_CONTROL_JOINT_TARGET_POS = 1
_CONTROL_JOINT_TARGET_VEL = 2


@ek.kernel
def _interpolate_mocap_target_kernel(
    previous: ek.array3d[ek.float32],
    target: ek.array3d[ek.float32],
    mocap_indices: ek.array[ek.int32],
    fraction: float,
    mocap_pos: ek.array2d[ek.vec3],
    mocap_quat: ek.array2d[ek.quat],
    rows: ek.array[ek.int32],
):
    """Interpolate external root targets without overwriting dynamic qpos."""
    row, target_i = ek.tid()
    env_i = rows[row]
    mocap_i = mocap_indices[target_i]
    start = ek.vec3(
        previous[env_i, target_i, 0],
        previous[env_i, target_i, 1],
        previous[env_i, target_i, 2],
    )
    end = ek.vec3(
        target[env_i, target_i, 0],
        target[env_i, target_i, 1],
        target[env_i, target_i, 2],
    )
    start_q = ek.quat(
        previous[env_i, target_i, 3],
        previous[env_i, target_i, 4],
        previous[env_i, target_i, 5],
        previous[env_i, target_i, 6],
    )
    end_q = ek.quat(
        target[env_i, target_i, 3],
        target[env_i, target_i, 4],
        target[env_i, target_i, 5],
        target[env_i, target_i, 6],
    )
    rotation = ek.math.quat_slerp(start_q, end_q, fraction)
    mocap_pos[env_i, mocap_i] = start + (end - start) * fraction
    mocap_quat[env_i, mocap_i] = ek.quat(rotation[3], rotation[0], rotation[1], rotation[2])


@ek.kernel
def _upload_actuator_control_kernel(
    control_source: ek.array[ek.int32],
    q_target_indices: ek.array[ek.int32],
    qd_target_indices: ek.array[ek.int32],
    direct_ctrl: ek.array2d[ek.float32],
    joint_target_pos: ek.array2d[ek.float32],
    joint_target_vel: ek.array2d[ek.float32],
    ektro_ctrl: ek.array2d[ek.float32],
    native_ctrl: ek.array2d[ek.float32],
    rows: ek.array[ek.int32],
):
    """Resolve public force/target controls into Ektro actuator controls."""
    row, actuator_i = ek.tid()
    env_i = rows[row]
    source = control_source[actuator_i]
    value = direct_ctrl[env_i, actuator_i]
    if source == _CONTROL_JOINT_TARGET_POS:
        value = joint_target_pos[env_i, q_target_indices[actuator_i]]
    elif source == _CONTROL_JOINT_TARGET_VEL:
        value = joint_target_vel[env_i, qd_target_indices[actuator_i]]
    ektro_ctrl[env_i, actuator_i] = value
    native_ctrl[env_i, actuator_i] = value


@ek.kernel
def _reset_position_targets_kernel(
    control_source: ek.array[ek.int32],
    qpos_addresses: ek.array[ek.int32],
    qpos: ek.array2d[ek.float32],
    applied_position_targets: ek.array2d[ek.float32],
    rows: ek.array[ek.int32],
):
    """Seed position-target history from restored physical joint coordinates."""
    row, actuator_i = ek.tid()
    env_i = rows[row]
    if control_source[actuator_i] == _CONTROL_JOINT_TARGET_POS:
        applied_position_targets[env_i, actuator_i] = qpos[env_i, qpos_addresses[actuator_i]]


@ek.kernel
def _mark_reset_rows(mask: ek.array[bool], rows: ek.array[ek.int32]):
    mask[rows[ek.tid()]] = True


@ek.kernel
def _restore_rows2(source: ek.array2d[ek.float32], target: ek.array2d[ek.float32], rows: ek.array[ek.int32]):
    row, col = ek.tid()
    env = rows[row]
    target[env, col] = source[env % source.shape[0], col]


@ek.kernel
def _restore_rows3(source: ek.array3d[ek.float32], target: ek.array3d[ek.float32], rows: ek.array[ek.int32]):
    row, col, component = ek.tid()
    env = rows[row]
    target[env, col, component] = source[env % source.shape[0], col, component]


@ek.kernel
def _limit_actuator_control_kernel(
    active_mask: ek.array[bool],
    control_source: ek.array[ek.int32],
    velocity_limits: ek.array[ek.float32],
    requested_ctrl: ek.array2d[ek.float32],
    applied_position_targets: ek.array2d[ek.float32],
    timestep: ek.array[ek.float32],
    ctrl: ek.array2d[ek.float32],
):
    """Apply target speed limits once per physical substep for active worlds."""
    env_i, actuator_i = ek.tid()
    if not active_mask[env_i]:
        return
    source = control_source[actuator_i]
    vmax = velocity_limits[actuator_i]
    value = requested_ctrl[env_i, actuator_i]
    if source == _CONTROL_JOINT_TARGET_POS:
        if ek.math.isfinite(vmax):
            h = timestep[env_i % timestep.shape[0]]
            previous = applied_position_targets[env_i, actuator_i]
            value = previous + ek.math.clamp(value - previous, -vmax * h, vmax * h)
        applied_position_targets[env_i, actuator_i] = value
    elif source == _CONTROL_JOINT_TARGET_VEL:
        value = ek.math.clamp(value, -vmax, vmax)
    ctrl[env_i, actuator_i] = value


@ek.kernel
def _restore_inactive_state_kernel(
    active_mask: ek.array[bool],
    frozen_time: ek.array[ek.float32],
    frozen_qpos: ek.array2d[ek.float32],
    frozen_qvel: ek.array2d[ek.float32],
    frozen_qacc_warmstart: ek.array2d[ek.float32],
    frozen_qacc: ek.array2d[ek.float32],
    nq: int,
    nv: int,
    time: ek.array[ek.float32],
    qpos: ek.array2d[ek.float32],
    qvel: ek.array2d[ek.float32],
    qacc_warmstart: ek.array2d[ek.float32],
    qacc: ek.array2d[ek.float32],
):
    """Restore generalized state, solver warmstart, and clock on worlds masked out of the step."""
    wid = ek.tid()
    if active_mask[wid]:
        return
    time[wid] = frozen_time[wid]
    for i in range(nq):
        qpos[wid, i] = frozen_qpos[wid, i]
    for i in range(nv):
        qvel[wid, i] = frozen_qvel[wid, i]
        qacc_warmstart[wid, i] = frozen_qacc_warmstart[wid, i]
        qacc[wid, i] = frozen_qacc[wid, i]


@ek.kernel
def _restore_inactive_act_kernel(
    active_mask: ek.array[bool],
    frozen_act: ek.array2d[ek.float32],
    frozen_act_dot: ek.array2d[ek.float32],
    na: int,
    act: ek.array2d[ek.float32],
    act_dot: ek.array2d[ek.float32],
):
    """Restore actuator activation state on worlds masked out of the step."""
    wid = ek.tid()
    if active_mask[wid]:
        return
    for i in range(na):
        act[wid, i] = frozen_act[wid, i]
        act_dot[wid, i] = frozen_act_dot[wid, i]


@ek.kernel
def _write_body_state_kernel(
    body_mapping: ek.array[ek.int32],
    xpos: ek.array2d[ek.vec3],
    xquat: ek.array2d[ek.quat],
    cvel: ek.array2d[ek.spatial_vector],
    subtree_com: ek.array2d[ek.vec3],
    rootid: ek.array[ek.int32],
    body_q: ek.array3d[ek.float32],
    body_qd: ek.array3d[ek.float32],
):
    """Copy Ektro body transforms/velocities to LambdaSim body arrays."""
    env_i, mj_body = ek.tid()
    body_i = body_mapping[mj_body]
    if body_i < 0:
        return
    position = xpos[env_i, mj_body]
    quaternion_wxyz = xquat[env_i, mj_body]
    velocity = cvel[env_i, mj_body]
    angular = ek.math.spatial_top(velocity)
    linear = ek.math.spatial_bottom(velocity) + ek.math.cross(angular, position - subtree_com[env_i, rootid[mj_body]])
    body_q[env_i, body_i, 0] = position[0]
    body_q[env_i, body_i, 1] = position[1]
    body_q[env_i, body_i, 2] = position[2]
    body_q[env_i, body_i, 3] = quaternion_wxyz[1]
    body_q[env_i, body_i, 4] = quaternion_wxyz[2]
    body_q[env_i, body_i, 5] = quaternion_wxyz[3]
    body_q[env_i, body_i, 6] = quaternion_wxyz[0]
    for axis in range(3):
        body_qd[env_i, body_i, axis] = linear[axis]
        body_qd[env_i, body_i, axis + 3] = angular[axis]


@ek.kernel
def scatter_free_pose(
    values: ek.array2d[ek.float32],
    target: ek.array2d[ek.float32],
    rows: ek.array[ek.int32],
    address: int,
):
    """Write public XYZ and XYZW free-joint poses into native WXYZ qpos columns."""
    i = ek.tid()
    row = rows[i]
    for c in range(3):
        target[row, address + c] = values[i, c]
    target[row, address + 3] = values[i, 6]
    for c in range(3):
        target[row, address + 4 + c] = values[i, 3 + c]
