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

"""Device kernels used only by the v0.7 IPC adapter."""

from __future__ import annotations

import ektro as ek


@ek.kernel
def rebase_int32(
    source: ek.array[ek.int32],
    base: int,
    destination: ek.array[ek.int32],
):
    item = ek.tid()
    destination[item] = source[item] - base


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
def gather_collision_proxy_targets(
    body_q: ek.array3d[ek.float32],
    body_columns: ek.array[ek.int32],
    body_from_proxy: ek.array[ek.mat44],
    active: ek.array[ek.int32],
    target_indices: ek.array[ek.int32],
    target_q: ek.array2d[ek.vec3],
    status: ek.array[ek.int32],
):
    item = ek.tid()
    target_index = target_indices[item]
    if active[item] == 0:
        return
    body = body_columns[item]
    valid = True
    for column in range(7):
        if not ek.math.isfinite(body_q[0, body, column]):
            valid = False
    x = body_q[0, body, 3]
    y = body_q[0, body, 4]
    z = body_q[0, body, 5]
    w = body_q[0, body, 6]
    norm2 = x * x + y * y + z * z + w * w
    if not valid or norm2 <= 1.0e-24:
        status[target_index] = 1
        return
    rotation = ek.math.quat_to_matrix(ek.math.normalize(ek.quat(x, y, z, w)))
    local = body_from_proxy[item]
    local_rotation = ek.mat33(
        local[0, 0],
        local[0, 1],
        local[0, 2],
        local[1, 0],
        local[1, 1],
        local[1, 2],
        local[2, 0],
        local[2, 1],
        local[2, 2],
    )
    linear = rotation @ local_rotation
    translation = ek.vec3(body_q[0, body, 0], body_q[0, body, 1], body_q[0, body, 2]) + rotation @ ek.vec3(
        local[0, 3], local[1, 3], local[2, 3]
    )
    target_q[target_index, 0] = translation
    target_q[target_index, 1] = ek.vec3(linear[0, 0], linear[0, 1], linear[0, 2])
    target_q[target_index, 2] = ek.vec3(linear[1, 0], linear[1, 1], linear[1, 2])
    target_q[target_index, 3] = ek.vec3(linear[2, 0], linear[2, 1], linear[2, 2])
    status[target_index] = 0


__all__ = [
    "gather_collision_proxy_targets",
    "rebase_int32",
    "transform_vec3",
]
