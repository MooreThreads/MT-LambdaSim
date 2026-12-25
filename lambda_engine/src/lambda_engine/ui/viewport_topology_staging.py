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

"""Generate ordered draw data directly from primitive/corner buffers."""
import ctypes
from array import array

import ektro as ek


@ek.func
def _edge_count(count: ek.int32, closed: ek.uint8) -> ek.int32:
    if count < 2:
        return 0
    if closed != ek.uint8(0):
        return count
    return count - 1


@ek.kernel
def _draw_topology_kernel(
    vertex_offsets: ek.array[ek.int32],
    primitive_type: ek.array[ek.uint8],
    closed: ek.array[ek.uint8],
    vertex_points: ek.array[ek.int32],
    triangle_offsets: ek.array[ek.uint64],
    edge_offsets: ek.array[ek.uint64],
    edges: ek.array[ek.vec2i],
    error: ek.array[ek.int32],
    primitive_count: ek.int32,
    build_edges: bool,
):
    error[0] = -1
    triangle_count = ek.uint64(0)
    edge_scalar_count = ek.uint64(0)
    output = 0
    triangle_offsets[0] = triangle_count
    edge_offsets[0] = edge_scalar_count
    for primitive in range(primitive_count):
        triangle_offsets[primitive + 1] = triangle_count
        edge_offsets[primitive + 1] = edge_scalar_count
        if primitive_type[primitive] != ek.uint8(0):
            continue
        begin = vertex_offsets[primitive]
        count = vertex_offsets[primitive + 1] - begin
        if closed[primitive] != ek.uint8(0):
            triangle_count += ek.cast(ek.uint64, 3 * ek.math.max(count - 2, 0))
        for local in range(_edge_count(count, closed[primitive])):
            a = vertex_points[begin + local]
            b = vertex_points[begin + (local + 1) % count]
            if a == b:
                error[0] = primitive
                error[1] = local
                error[2] = a
                return
            if build_edges:
                edges[output] = ek.vec2i(a, b)
            output += 1
        edge_scalar_count = ek.cast(ek.uint64, output) * ek.uint64(2)
        triangle_offsets[primitive + 1] = triangle_count
        edge_offsets[primitive + 1] = edge_scalar_count


def _canonical_topology_array(values, dtype, device):
    if not isinstance(values, ek.EkArray) or values.dtype is not dtype:
        values = ek.array(values, dtype=dtype, device=device)
    values = values.contiguous()
    if values.ndim != 1:
        values = values.view(dtype, shape=(values.size,))
    return values


def stage_draw_topology(topology, *, build_edges=True):
    """Topology triangulation is validated by the caller's original triangle API."""
    count = topology.primitive_count
    vertex_offsets = _canonical_topology_array(topology.primitive_vertex_offsets, ek.int32, topology.device)
    vertex_points = _canonical_topology_array(topology.vertex_point_indices, ek.int32, topology.device)
    primitive_type = _canonical_topology_array(topology.primitive_type, ek.uint8, topology.device)
    primitive_closed = _canonical_topology_array(topology.primitive_closed, ek.uint8, topology.device)
    triangles = ek.empty((count + 1,), dtype=ek.uint64, device=topology.device)
    offsets = ek.empty((count + 1,), dtype=ek.uint64, device=topology.device)
    length = vertex_points.shape[0] if build_edges else 0
    edges = ek.empty((length,), dtype=ek.vec2i, device=topology.device)
    error = ek.empty((3,), dtype=ek.int32, device=topology.device)
    ek.launch(
        _draw_topology_kernel,
        args=[vertex_offsets, primitive_type, primitive_closed, vertex_points,
              triangles, offsets, edges, error, count, build_edges],
        dim=1, device=topology.device,
    )
    if topology.device != "cpu":
        triangles = ek.clone(triangles, device="cpu")
        offsets = ek.clone(offsets, device="cpu")
        error = ek.clone(error, device="cpu")
    primitive = int(error[0])
    if primitive >= 0:
        raise ValueError(
            f"primitive {primitive} local edge {int(error[1])} is degenerate: "
            f"point {int(error[2])} == point {int(error[2])}",
        )
    triangle_offsets = array("Q", ctypes.string_at(triangles.ptr, triangles.nbytes))
    edge_offsets = array("Q", ctypes.string_at(offsets.ptr, offsets.nbytes))
    edge_count = int(edge_offsets[-1]) // 2 if build_edges else 0
    return triangle_offsets, edge_offsets, edges[:edge_count]


def stage_draw_offsets(topology):
    triangles, edges, _ = stage_draw_topology(topology, build_edges=False)
    return triangles, edges


def stage_edge_indices(topology, edge_offsets):
    _, generated_offsets, edges = stage_draw_topology(topology)
    if generated_offsets != edge_offsets:
        raise ValueError("edge offsets must describe the same topology")
    return edges
