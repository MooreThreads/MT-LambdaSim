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

"""Pure-Ektro kernels for read-only AABB obstacle marking and batched path following."""

from __future__ import annotations

import ektro as ek

_PI = 3.141592653589793
_TWO_PI = 6.283185307179586
_PHASE_TURN = 0
_PHASE_DRIVE = 1
_PHASE_ALIGN_FINAL = 2
_PHASE_FINISHED = 3
_REALIGN_MIN_RAD = 0.15


@ek.func
def _wrap_angle_nav(
    angle: ek.float32,
) -> ek.float32:
    two_pi = ek.float32(_TWO_PI)
    pi = ek.float32(_PI)
    wrapped = angle - two_pi * ek.math.floor((angle + pi) / two_pi)
    if wrapped >= pi:
        wrapped = wrapped - two_pi
    return wrapped


@ek.kernel
def mark_point_obstacles_from_aabbs_kernel(
    positions: ek.array[ek.vec3],
    world_xform: ek.mat44,
    aabb_min: ek.array[ek.vec3],
    aabb_max: ek.array[ek.vec3],
    aabb_count: ek.int32,
    out_flags: ek.array[ek.int32],
) -> None:
    """Mark vertices falling inside any inflated world 3D AABB without mutating source geometry."""
    tid = ek.tid()
    world_p = ek.math.transform_point(world_xform, positions[tid])
    blocked = ek.int32(0)
    for box_idx in range(aabb_count):
        lo = aabb_min[box_idx]
        hi = aabb_max[box_idx]
        inside = (
            world_p[0] >= lo[0]
            and world_p[0] <= hi[0]
            and world_p[1] >= lo[1]
            and world_p[1] <= hi[1]
            and world_p[2] >= lo[2]
            and world_p[2] <= hi[2]
        )
        if inside:
            blocked = ek.int32(1)
            break
    out_flags[tid] = blocked


@ek.kernel
def path_follow_step_kernel(
    env_indices: ek.array[ek.int32],
    poses_xy_yaw: ek.array2d[ek.float32],
    dt: ek.float32,
    drive_speed: ek.float32,
    turn_rate: ek.float32,
    waypoint_tolerance: ek.float32,
    heading_tolerance: ek.float32,
    laps: ek.int32,
    route_data: PathRouteBatchData,
    state: PathFollowStateData,
    out_linear_vel: ek.array[ek.float32],
    out_angular_vel: ek.array[ek.float32],
    out_phase: ek.array[ek.int32],
    out_target_wp: ek.array[ek.int32],
    out_dist_err: ek.array[ek.float32],
    out_heading_err: ek.array[ek.float32],
    out_finished: ek.array[ek.int32],
) -> None:
    """Advance selected environments through the stop-and-turn path-following state machine."""
    i = ek.tid()
    env_id = env_indices[i]
    x = poses_xy_yaw[i, 0]
    y = poses_xy_yaw[i, 1]
    yaw = poses_xy_yaw[i, 2]

    start_off = route_data.offsets[env_id]
    route_len = route_data.offsets[env_id + 1] - start_off
    closed = route_data.closed[env_id]
    has_final_yaw = route_data.has_final_yaw[env_id]
    final_yaw = route_data.final_yaw[env_id]

    wp_idx = state.waypoint_index[env_id]
    cur_phase = state.phase[env_id]
    done_laps = state.completed_laps[env_id]

    if cur_phase == _PHASE_FINISHED:
        out_linear_vel[i] = ek.float32(0.0)
        out_angular_vel[i] = ek.float32(0.0)
        out_phase[i] = ek.int32(_PHASE_FINISHED)
        out_target_wp[i] = wp_idx
        out_dist_err[i] = ek.float32(0.0)
        out_heading_err[i] = ek.float32(0.0)
        out_finished[i] = ek.int32(1)
        return

    if cur_phase == _PHASE_ALIGN_FINAL:
        final_err = _wrap_angle_nav(final_yaw - yaw)
        if ek.math.abs(final_err) <= heading_tolerance:
            state.phase[env_id] = ek.int32(_PHASE_FINISHED)
            out_linear_vel[i] = ek.float32(0.0)
            out_angular_vel[i] = ek.float32(0.0)
            out_phase[i] = ek.int32(_PHASE_FINISHED)
            out_target_wp[i] = wp_idx
            out_dist_err[i] = ek.float32(0.0)
            out_heading_err[i] = final_err
            out_finished[i] = ek.int32(1)
            return
        w_align = ek.math.clamp(final_err / dt, -turn_rate, turn_rate)
        out_linear_vel[i] = ek.float32(0.0)
        out_angular_vel[i] = w_align
        out_phase[i] = ek.int32(_PHASE_ALIGN_FINAL)
        out_target_wp[i] = wp_idx
        out_dist_err[i] = ek.float32(0.0)
        out_heading_err[i] = final_err
        out_finished[i] = ek.int32(0)
        return

    target = route_data.points_xy[start_off + wp_idx]
    dx = target[0] - x
    dy = target[1] - y
    dist = ek.math.sqrt(dx * dx + dy * dy)

    reached_end = ek.int32(0)
    if dist <= waypoint_tolerance and closed == 0 and wp_idx == route_len - 1:
        reached_end = ek.int32(1)
    if dist <= waypoint_tolerance and closed != 0 and wp_idx == 0:
        done_laps = done_laps + 1
        state.completed_laps[env_id] = done_laps
        if done_laps >= laps:
            reached_end = ek.int32(1)

    if reached_end != 0:
        next_phase = ek.int32(_PHASE_FINISHED)
        finished_flag = ek.int32(1)
        if has_final_yaw != 0:
            next_phase = ek.int32(_PHASE_ALIGN_FINAL)
            finished_flag = ek.int32(0)
        state.phase[env_id] = next_phase
        out_linear_vel[i] = ek.float32(0.0)
        out_angular_vel[i] = ek.float32(0.0)
        out_phase[i] = next_phase
        out_target_wp[i] = wp_idx
        out_dist_err[i] = dist
        out_heading_err[i] = ek.float32(0.0)
        out_finished[i] = finished_flag
        return

    if dist <= waypoint_tolerance:
        wp_idx = (wp_idx + 1) % route_len
        state.waypoint_index[env_id] = wp_idx
        cur_phase = ek.int32(_PHASE_TURN)
        state.phase[env_id] = cur_phase
        target = route_data.points_xy[start_off + wp_idx]
        dx = target[0] - x
        dy = target[1] - y
        dist = ek.math.sqrt(dx * dx + dy * dy)

    goal_yaw = ek.math.atan2(dy, dx)
    h_err = _wrap_angle_nav(goal_yaw - yaw)

    if cur_phase == _PHASE_TURN:
        if ek.math.abs(h_err) > heading_tolerance:
            w_turn = ek.math.clamp(h_err / dt, -turn_rate, turn_rate)
            out_linear_vel[i] = ek.float32(0.0)
            out_angular_vel[i] = w_turn
            out_phase[i] = ek.int32(_PHASE_TURN)
            out_target_wp[i] = wp_idx
            out_dist_err[i] = dist
            out_heading_err[i] = h_err
            out_finished[i] = ek.int32(0)
            return
        cur_phase = ek.int32(_PHASE_DRIVE)
        state.phase[env_id] = cur_phase

    realign_tol = ek.math.max(ek.float32(2.0) * heading_tolerance, ek.float32(_REALIGN_MIN_RAD))
    if ek.math.abs(h_err) > realign_tol:
        state.phase[env_id] = ek.int32(_PHASE_TURN)
        w_realign = ek.math.clamp(h_err / dt, -turn_rate, turn_rate)
        out_linear_vel[i] = ek.float32(0.0)
        out_angular_vel[i] = w_realign
        out_phase[i] = ek.int32(_PHASE_TURN)
        out_target_wp[i] = wp_idx
        out_dist_err[i] = dist
        out_heading_err[i] = h_err
        out_finished[i] = ek.int32(0)
        return

    v_drive = ek.math.min(drive_speed, dist / dt)
    out_linear_vel[i] = v_drive
    out_angular_vel[i] = ek.float32(0.0)
    out_phase[i] = ek.int32(_PHASE_DRIVE)
    out_target_wp[i] = wp_idx
    out_dist_err[i] = dist
    out_heading_err[i] = h_err
    out_finished[i] = ek.int32(0)


@ek.cls
class PathRouteBatchData:
    """CSR-packed device route buffers for batched world-frame path following."""

    points_xy: ek.array[ek.vec2]
    offsets: ek.array[ek.int32]
    closed: ek.array[ek.int32]
    has_final_yaw: ek.array[ek.int32]
    final_yaw: ek.array[ek.float32]


@ek.cls
class PathFollowStateData:
    """Per-environment device state arrays owned by PathFollowController."""

    waypoint_index: ek.array[ek.int32]
    phase: ek.array[ek.int32]
    completed_laps: ek.array[ek.int32]


__all__ = [
    "PathFollowStateData",
    "PathRouteBatchData",
    "mark_point_obstacles_from_aabbs_kernel",
    "path_follow_step_kernel",
]
