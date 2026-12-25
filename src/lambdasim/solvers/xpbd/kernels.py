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

"""Device kernels used only by the v0.7 packed XPBD boundary."""

from __future__ import annotations

import ektro as ek


@ek.kernel
def transform_vec3(
    source: ek.array[ek.vec3],
    transform: ek.mat44,
    homogeneous_w: float,
    destination: ek.array[ek.vec3],
):
    item = ek.tid()
    point = source[item]
    destination[item] = ek.vec3(
        transform[0, 0] * point[0]
        + transform[0, 1] * point[1]
        + transform[0, 2] * point[2]
        + transform[0, 3] * homogeneous_w,
        transform[1, 0] * point[0]
        + transform[1, 1] * point[1]
        + transform[1, 2] * point[2]
        + transform[1, 3] * homogeneous_w,
        transform[2, 0] * point[0]
        + transform[2, 1] * point[1]
        + transform[2, 2] * point[2]
        + transform[2, 3] * homogeneous_w,
    )


@ek.kernel
def scale_constraint_stiffness(
    source: ek.array[ek.float32],
    constraint_types: ek.array[ek.int32],
    distance_scale: float,
    bend_scale: float,
    destination: ek.array[ek.float32],
):
    item = ek.tid()
    constraint_type = constraint_types[item]
    if constraint_type == 1:
        destination[item] = source[item] * distance_scale
        return
    if constraint_type == 2:
        destination[item] = source[item] * bend_scale
        return
    destination[item] = source[item]


@ek.kernel
def gather_collider_endpoints(
    body_q: ek.array3d[ek.float32],
    body_columns: ek.array[ek.int32],
    local_positions: ek.array[ek.vec3],
    static_positions: ek.array[ek.vec3],
    synthetic_poses: ek.array3d[ek.float32],
    status: ek.array[ek.int32],
    positions: ek.array[ek.vec3],
):
    item = ek.tid()
    point_count = local_positions.shape[0]
    env = item // point_count
    point = item - env * point_count
    body = body_columns[point]
    if body == -1:
        positions[item] = static_positions[point]
        status[item] = 0
        return
    synthetic = -2 - body
    pose_x = ek.float32(0.0)
    pose_y = ek.float32(0.0)
    pose_z = ek.float32(0.0)
    pose_qx = ek.float32(0.0)
    pose_qy = ek.float32(0.0)
    pose_qz = ek.float32(0.0)
    pose_qw = ek.float32(1.0)
    if body <= -2:
        pose_x = synthetic_poses[env, synthetic, 0]
        pose_y = synthetic_poses[env, synthetic, 1]
        pose_z = synthetic_poses[env, synthetic, 2]
        pose_qx = synthetic_poses[env, synthetic, 3]
        pose_qy = synthetic_poses[env, synthetic, 4]
        pose_qz = synthetic_poses[env, synthetic, 5]
        pose_qw = synthetic_poses[env, synthetic, 6]
    else:
        pose_x = body_q[env, body, 0]
        pose_y = body_q[env, body, 1]
        pose_z = body_q[env, body, 2]
        pose_qx = body_q[env, body, 3]
        pose_qy = body_q[env, body, 4]
        pose_qz = body_q[env, body, 5]
        pose_qw = body_q[env, body, 6]

    valid = True
    if not ek.math.isfinite(pose_x) or not ek.math.isfinite(pose_y) or not ek.math.isfinite(pose_z):
        valid = False
    if (
        not ek.math.isfinite(pose_qx)
        or not ek.math.isfinite(pose_qy)
        or not ek.math.isfinite(pose_qz)
        or not ek.math.isfinite(pose_qw)
    ):
        valid = False
    x = pose_qx
    y = pose_qy
    z = pose_qz
    w = pose_qw
    norm2 = x * x + y * y + z * z + w * w
    if not valid or norm2 <= 1.0e-24:
        status[item] = 1
        positions[item] = ek.vec3(0.0)
        return

    rotation = ek.math.quat_to_matrix(ek.math.normalize(ek.quat(x, y, z, w)))
    local = local_positions[point]
    positions[item] = (
        ek.vec3(
            pose_x,
            pose_y,
            pose_z,
        )
        + rotation @ local
    )
    status[item] = 0


@ek.kernel
def rotate_attachment_offsets(
    active: ek.array[ek.int32],
    collider_point: ek.array[ek.int32],
    offset: ek.array[ek.vec3],
    next_offset: ek.array[ek.vec3],
    body_columns: ek.array[ek.int32],
    previous_body_q: ek.array3d[ek.float32],
    body_q: ek.array3d[ek.float32],
    synthetic_poses: ek.array3d[ek.float32],
    point_env: ek.array[ek.int32],
) -> None:
    """Rotate each active world-space attachment offset with its collider body."""

    row = ek.int32(ek.tid())
    if active[row] == 0:
        return
    env = point_env[row]
    # ColliderPoint is stored in each environment's local collider index
    # space. body_columns is the same per-environment template, so applying
    # the packed env_collider_start here would read beyond the template for
    # every environment after env 0.
    body = body_columns[collider_point[row]]
    if body < 0:
        if body == -1:
            next_offset[row] = offset[row]
            return
        synthetic = -2 - body
        current_qx = synthetic_poses[env, synthetic, 3]
        current_qy = synthetic_poses[env, synthetic, 4]
        current_qz = synthetic_poses[env, synthetic, 5]
        current_qw = synthetic_poses[env, synthetic, 6]
        cnorm = ek.math.sqrt(
            current_qx * current_qx
            + current_qy * current_qy
            + current_qz * current_qz
            + current_qw * current_qw
        )
        if cnorm <= 1.0e-12:
            next_offset[row] = offset[row]
            return
        current = ek.quat(
            current_qx / cnorm,
            current_qy / cnorm,
            current_qz / cnorm,
            current_qw / cnorm,
        )
        inverse_current = ek.quat(
            -current_qx / cnorm,
            -current_qy / cnorm,
            -current_qz / cnorm,
            current_qw / cnorm,
        )
        local_offset = ek.math.quat_rotate(inverse_current, offset[row])
        next_offset[row] = ek.math.quat_rotate(current, local_offset)
        return

    px = previous_body_q[env, body, 3]
    py = previous_body_q[env, body, 4]
    pz = previous_body_q[env, body, 5]
    pw = previous_body_q[env, body, 6]
    pnorm = ek.math.sqrt(px * px + py * py + pz * pz + pw * pw)
    if pnorm <= 1.0e-12:
        next_offset[row] = offset[row]
        return
    cx = body_q[env, body, 3]
    cy = body_q[env, body, 4]
    cz = body_q[env, body, 5]
    cw = body_q[env, body, 6]
    cnorm = ek.math.sqrt(cx * cx + cy * cy + cz * cz + cw * cw)
    if cnorm <= 1.0e-12:
        next_offset[row] = offset[row]
        return
    inverse_previous = ek.quat(-px / pnorm, -py / pnorm, -pz / pnorm, pw / pnorm)
    current = ek.quat(cx / cnorm, cy / cnorm, cz / cnorm, cw / cnorm)
    local_offset = ek.math.quat_rotate(inverse_previous, offset[row])
    next_offset[row] = ek.math.quat_rotate(current, local_offset)


__all__ = [
    "gather_collider_endpoints",
    "rotate_attachment_offsets",
    "scale_constraint_stiffness",
    "transform_vec3",
]
