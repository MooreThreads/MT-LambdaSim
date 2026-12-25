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

"""Qt OpenGL 的 vertex Position staging 与静态包围盒归约。"""

from __future__ import annotations

import ektro as ek


@ek.kernel
def _gather_vertex_positions_kernel(
    point_positions: ek.array[ek.vec3],
    vertex_point_indices: ek.array[ek.int32],
    vertex_positions: ek.array[ek.vec3],
) -> None:
    """按 vertex-to-point 映射复制静态 vertex Position。"""

    vertex_id = ek.tid()
    point_id = vertex_point_indices[vertex_id]
    vertex_positions[vertex_id] = point_positions[point_id]


@ek.kernel
def _origin_bounds_chunks_kernel(
    positions: ek.array[ek.vec3],
    partial_bounds: ek.array[ek.vec3],
    point_count: ek.int32,
):
    chunk = ek.tid()
    begin = chunk * 256
    end = ek.math.min(begin + 256, point_count)
    minimum = positions[begin]
    maximum = minimum
    index = begin + 1
    while index < end:
        point = positions[index]
        minimum = ek.vec3(ek.math.min(minimum[0], point[0]), ek.math.min(minimum[1], point[1]), ek.math.min(minimum[2], point[2]))
        maximum = ek.vec3(ek.math.max(maximum[0], point[0]), ek.math.max(maximum[1], point[1]), ek.math.max(maximum[2], point[2]))
        index += 1
    partial_bounds[2 * chunk] = minimum
    partial_bounds[2 * chunk + 1] = maximum


@ek.kernel
def _origin_bounds_finalize_kernel(
    partial_bounds: ek.array[ek.vec3],
    final_bounds: ek.array[ek.float32],
    chunk_count: ek.int32,
):
    minimum = partial_bounds[0]
    maximum = partial_bounds[1]
    chunk = 1
    while chunk < chunk_count:
        point_min = partial_bounds[2 * chunk]
        point_max = partial_bounds[2 * chunk + 1]
        minimum = ek.vec3(ek.math.min(minimum[0], point_min[0]), ek.math.min(minimum[1], point_min[1]), ek.math.min(minimum[2], point_min[2]))
        maximum = ek.vec3(ek.math.max(maximum[0], point_max[0]), ek.math.max(maximum[1], point_max[1]), ek.math.max(maximum[2], point_max[2]))
        chunk += 1
    final_bounds[0] = minimum[0]
    final_bounds[1] = minimum[1]
    final_bounds[2] = minimum[2]
    final_bounds[3] = maximum[0]
    final_bounds[4] = maximum[1]
    final_bounds[5] = maximum[2]


def stage_origin_bounds(
    positions: ek.EkArray,
) -> ek.AABB | None:
    """Reduce on the array's device and read back only six final scalars."""
    if positions.dtype is not ek.vec3 or positions.ndim != 1 or not positions.is_contiguous:
        raise ValueError("origin bounds require a contiguous 1D vec3 array")
    point_count = positions.shape[0]
    if not point_count:
        return None
    chunk_count = (point_count + 255) // 256
    partial = ek.empty((2 * chunk_count,), dtype=ek.vec3, device=positions.device)
    result = ek.empty((6,), dtype=ek.float32, device=positions.device)
    ek.launch(_origin_bounds_chunks_kernel, args=[positions, partial, point_count], dim=chunk_count, device=positions.device)
    ek.launch(_origin_bounds_finalize_kernel, args=[partial, result, chunk_count], dim=1, device=positions.device)
    values = result.to_tuples()
    return ek.AABB(ek.vec3(*values[:3]), ek.vec3(*values[3:]))


def stage_vertex_positions(
    point_positions: object,
    vertex_point_indices: object,
    *,
    out: object | None = None,
) -> object:
    """执行一次 point-to-vertex Position staging。

    传入 ``out`` 时原地重写该缓冲；调用方复用它可避免每帧重新分配。
    """

    point_device = str(getattr(point_positions, "device", ""))
    vertex_device = str(getattr(vertex_point_indices, "device", ""))
    if point_device != vertex_device:
        raise ValueError(
            "point_positions 和 vertex_point_indices 必须位于同一 device",
        )
    if point_device != "cpu":
        raise ValueError(
            "Qt textured resource staging 只支持 CPU Ektro array",
        )

    point_shape = getattr(point_positions, "shape", None)
    vertex_shape = getattr(vertex_point_indices, "shape", None)
    if point_shape is None or len(point_shape) != 1:
        raise ValueError("point_positions 必须是一维 Ektro array")
    if vertex_shape is None or len(vertex_shape) != 1:
        raise ValueError(
            "vertex_point_indices 必须是一维 Ektro array",
        )
    if not getattr(point_positions, "is_contiguous", False):
        raise ValueError("point_positions 必须是 contiguous Ektro array")
    if not getattr(vertex_point_indices, "is_contiguous", False):
        raise ValueError(
            "vertex_point_indices 必须是 contiguous Ektro array",
        )
    if getattr(point_positions, "dtype", None) is not ek.vec3:
        raise TypeError("point_positions 必须是 ek.vec3 array")
    if getattr(vertex_point_indices, "dtype", None) is not ek.int32:
        raise TypeError(
            "vertex_point_indices 必须是 ek.int32 array",
        )

    vertex_count = int(vertex_shape[0])
    if out is None:
        # empty 而非 zeros：gather kernel 会写满每个元素。
        vertex_positions = ek.empty(
            (vertex_count,),
            dtype=ek.vec3,
            device=point_device,
        )
    else:
        if getattr(out, "dtype", None) is not ek.vec3:
            raise TypeError("out 必须是 ek.vec3 array")
        if getattr(out, "device", None) != point_device:
            raise ValueError("out 必须与 point_positions 位于同一 device")
        if not getattr(out, "is_contiguous", False):
            raise ValueError("out 必须是 contiguous Ektro array")
        if getattr(out, "shape", None) != (vertex_count,):
            raise ValueError(
                "out 必须与 vertex 数量一致: "
                f"out={getattr(out, 'shape', None)}, vertices={vertex_count}",
            )
        vertex_positions = out
    ek.launch(
        _gather_vertex_positions_kernel,
        args=[point_positions, vertex_point_indices, vertex_positions],
        dim=vertex_count,
        device=point_device,
    )
    return vertex_positions
