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

"""Extract indexed isosurfaces from dense Ektro fields."""

import math
import struct
from dataclasses import dataclass
from typing import Literal

import ektro as ek

__all__ = ["MarchingCubes", "SurfaceMesh", "SurfaceMeshBatch"]

_F32_MAX = float.fromhex("0x1.fffffep127")
_I32_MAX = (1 << 31) - 1
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
_EDGE_LOOKUP = {frozenset(pair): index for index, pair in enumerate(_EDGES)}
_EDGE_FACES = tuple(frozenset(i for i, face in enumerate(_FACES) if a in face and b in face) for a, b in _EDGES)
_EDGE_MID = tuple(tuple(x + y for x, y in zip(_CORNERS[a], _CORNERS[b])) for a, b in _EDGES)
_EDGE_SLOTS = tuple(
    (*min(_CORNERS[a], _CORNERS[b]), next(i for i in range(3) if _CORNERS[a][i] != _CORNERS[b][i])) for a, b in _EDGES
)


def _triangulate_loop(loop: list[int]) -> tuple[int, ...]:
    # Prefer interior diagonals. Use midpoint length as a deterministic tie-breaker.
    n = len(loop)

    def diagonal(i: int, j: int) -> tuple[int, int]:
        if j == i + 1 or (i == 0 and j == n - 1):
            return 0, 0
        a, b = loop[i], loop[j]
        return int(bool(_EDGE_FACES[a] & _EDGE_FACES[b])), sum((x - y) ** 2 for x, y in zip(_EDGE_MID[a], _EDGE_MID[b]))

    def split(i: int, j: int, k: int) -> tuple[int, int, tuple[int, ...]]:
        left, right = best[i, k], best[k, j]
        da, db = diagonal(i, k), diagonal(k, j)
        return (
            left[0] + right[0] + da[0] + db[0],
            left[1] + right[1] + da[1] + db[1],
            left[2] + right[2] + (loop[i], loop[k], loop[j]),
        )

    best = {(i, i + 1): (0, 0, ()) for i in range(n - 1)}
    for width in range(2, n):
        for i in range(n - width):
            j = i + width
            best[i, j] = min(split(i, j, k) for k in range(i + 1, j))
    return best[0, n - 1][2]


def _build_cases() -> tuple[tuple[int, ...], tuple[int, ...]]:
    offsets, edges = [0], []
    for case in range(256):
        high = tuple(bool(case & (1 << i)) for i in range(8))
        links = {}
        for face in _FACES:
            crossings = [
                (_EDGE_LOOKUP[frozenset((a, b))], high[b])
                for a, b in zip(face, face[1:] + face[:1])
                if high[a] != high[b]
            ]
            # The face is oriented outwards. Connect around each high corner.
            for i, (edge, entering_high) in enumerate(crossings):
                if entering_high:
                    links[edge] = crossings[(i + 1) % len(crossings)][0]
        while links:
            start = min(links)
            loop = [start]
            edge = links.pop(start)
            while edge != start:
                loop.append(edge)
                edge = links.pop(edge)
            edges.extend(_triangulate_loop(loop))
        offsets.append(len(edges))
    return tuple(offsets), tuple(edges)


_CASE_OFFSETS, _CASE_EDGES = _build_cases()


@ek.func
def _finite_vec(value: ek.vec3) -> bool:
    return ek.math.isfinite(value[0]) and ek.math.isfinite(value[1]) and ek.math.isfinite(value[2])


@ek.func
def _node_position(
    node: ek.int32,
    resolution: ek.vec3i,
    origin: ek.vec3,
    spacing: ek.vec3,
) -> ek.vec3:
    nx = resolution[0]
    ny = resolution[1]
    return origin + spacing * ek.vec3(ek.float32(node % nx), ek.float32(node // nx % ny), ek.float32(node // (nx * ny)))


@ek.func
def _edge_node(
    node: ek.int32,
    axis: ek.int32,
    resolution: ek.vec3i,
) -> ek.int32:
    stride = 1
    if axis == 1:
        stride = resolution[0]
    elif axis == 2:
        stride = resolution[0] * resolution[1]
    return node + stride


@ek.kernel
def _classify_edges(
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
    has_gradients: ek.int32,
    resolution: ek.vec3i,
    level: ek.float32,
    flags: ek.array[ek.int32],
    error: ek.array[ek.int32],
):
    edge = ek.tid()
    node = edge // 3
    axis = edge % 3
    flags[edge] = 0
    if axis == 0:
        valid = ek.math.isfinite(values[node])
        if has_gradients != 0:
            valid = valid and _finite_vec(gradients[node])
        if not valid:
            ek.intrinsic.atomic_max(error, 0, 1)
    nx = resolution[0]
    ny = resolution[1]
    ijk = ek.vec3i(node % nx, node // nx % ny, node // (nx * ny))
    if ijk[axis] + 1 < resolution[axis]:
        other = _edge_node(node, axis, resolution)
        if (values[node] >= level) != (values[other] >= level):
            flags[edge] = 1


@ek.kernel
def _classify_cells(
    values: ek.array[ek.float32],
    resolution: ek.vec3i,
    level: ek.float32,
    corners: ek.array[ek.vec3i],
    case_offsets: ek.array[ek.int32],
    case_code: ek.array[ek.int32],
    face_start: ek.array[ek.int32],
    raw_face_count: ek.array[ek.int32],
):
    cell = ek.tid()
    nx = resolution[0]
    ny = resolution[1]
    cx = nx - 1
    cy = ny - 1
    x = cell % cx
    y = cell // cx % cy
    z = cell // (cx * cy)
    code = 0
    for i in range(8):
        delta = corners[i]
        node = x + delta[0] + nx * (y + delta[1] + ny * (z + delta[2]))
        if values[node] >= level:
            code = code | (1 << i)
    case_code[cell] = code
    size = (case_offsets[code + 1] - case_offsets[code]) // 3
    if size > 0:
        face_start[cell] = ek.intrinsic.atomic_add(raw_face_count, 0, size)


@ek.func
def _edge_sample(
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
    has_gradients: ek.int32,
    edge: ek.int32,
    node_base: ek.int32,
    resolution: ek.vec3i,
    origin: ek.vec3,
    spacing: ek.vec3,
    level: ek.float32,
    sign: ek.float32,
    output: ek.int32,
    vertices: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
):
    a = edge // 3
    axis = edge % 3
    b = _edge_node(a, axis, resolution)
    va = ek.float64(values[node_base + a])
    vb = ek.float64(values[node_base + b])
    t = ek.float32((ek.float64(level) - va) / (vb - va))
    position = _node_position(a, resolution, origin, spacing)
    position[axis] = position[axis] + t * spacing[axis]
    vertices[output] = position
    if has_gradients == 0:
        return
    g = (1.0 - t) * gradients[node_base + a] + t * gradients[node_base + b]
    scale = ek.math.max(ek.math.abs(g[0]), ek.math.max(ek.math.abs(g[1]), ek.math.abs(g[2])))
    if scale <= 1.0e-20:
        n = ek.vec3(0.0, 0.0, 0.0)
        n[axis] = -sign
        if vb > va:
            n[axis] = sign
        normals[output] = n
        return
    g = g / scale
    normals[output] = sign * g / ek.math.length(g)


@ek.kernel
def _emit_vertices(
    active_edges: ek.array[ek.int32],
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
    has_gradients: ek.int32,
    resolution: ek.vec3i,
    origin: ek.vec3,
    spacing: ek.vec3,
    level: ek.float32,
    sign: ek.float32,
    edge_vertex_id: ek.array[ek.int32],
    vertices: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
):
    v = ek.tid()
    edge = active_edges[v]
    _edge_sample(
        values, gradients, has_gradients, edge, 0, resolution, origin, spacing, level, sign, v, vertices, normals
    )
    edge_vertex_id[edge] = v


@ek.kernel
def _emit_faces(
    case_code: ek.array[ek.int32],
    case_offsets: ek.array[ek.int32],
    case_edges: ek.array[ek.int32],
    edge_slots: ek.array[ek.vec4i],
    face_start: ek.array[ek.int32],
    edge_vertex_id: ek.array[ek.int32],
    resolution: ek.vec3i,
    reverse: ek.int32,
    raw_indices: ek.array[ek.vec3i],
):
    cell = ek.tid()
    code = case_code[cell]
    first = case_offsets[code]
    size = (case_offsets[code + 1] - first) // 3
    if size == 0:
        return
    nx = resolution[0]
    ny = resolution[1]
    cx = nx - 1
    cy = ny - 1
    x = cell % cx
    y = cell // cx % cy
    z = cell // (cx * cy)
    for face in range(size):
        ids = ek.vec3i(0, 0, 0)
        for corner in range(3):
            delta = edge_slots[case_edges[first + 3 * face + corner]]
            node = x + delta[0] + nx * (y + delta[1] + ny * (z + delta[2]))
            ids[corner] = edge_vertex_id[3 * node + delta[3]]
        if reverse != 0:
            ids = ek.vec3i(ids[0], ids[2], ids[1])
        raw_indices[face_start[cell] + face] = ids


@ek.kernel
def _mark_faces(
    vertices: ek.array[ek.vec3],
    raw_indices: ek.array[ek.vec3i],
    flags: ek.array[ek.int32],
    error: ek.array[ek.int32],
):
    face = ek.tid()
    ids = raw_indices[face]
    normal = ek.math.cross(vertices[ids[1]] - vertices[ids[0]], vertices[ids[2]] - vertices[ids[0]])
    area2 = ek.math.dot(normal, normal)
    flags[face] = 0
    if not ek.math.isfinite(area2):
        ek.intrinsic.atomic_max(error, 0, 1)
    elif area2 > 1.0e-24:
        flags[face] = 1


@ek.func
def _find_row(offsets: ek.array[ek.int32], rows: ek.int32, slot: ek.int32) -> ek.int32:
    lo = 0
    hi = rows
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if offsets[mid] <= slot:
            lo = mid
        else:
            hi = mid
    return lo


@ek.kernel
def _reset_rows(mask: ek.array[ek.int32], has_mask: ek.int32, row_status: ek.array[ek.int32]):
    row = ek.tid()
    row_status[row] = 0
    if has_mask == 0:
        return
    if mask[row] == 0:
        row_status[row] = 1
    elif mask[row] != 1:
        row_status[row] = 2


@ek.kernel
def _validate_samples(
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
    has_grad: ek.int32,
    nodes: ek.int32,
    rows: ek.array[ek.int32],
):
    node = ek.tid()
    row = node // nodes
    if rows[row] != 0:
        return
    valid = ek.math.isfinite(values[node])
    if has_grad != 0:
        valid = valid and _finite_vec(gradients[node])
    if not valid:
        ek.intrinsic.atomic_max(rows, row, 2)


@ek.kernel
def _classify_batch_edges(
    values: ek.array[ek.float32],
    resolution: ek.vec3i,
    nodes: ek.int32,
    level: ek.float32,
    rows: ek.array[ek.int32],
    masks: ek.array[ek.uint32],
    counts: ek.array[ek.uint32],
):
    i = ek.tid()
    row = i // nodes
    node = i - row * nodes
    mask = ek.uint32(0)
    if rows[row] == 0:
        nx = resolution[0]
        ny = resolution[1]
        xy = nx * ny
        high = values[i] >= level
        if node % nx + 1 < nx and high != (values[i + 1] >= level):
            mask |= ek.uint32(1)
        if node // nx % ny + 1 < ny and high != (values[i + nx] >= level):
            mask |= ek.uint32(2)
        if node + xy < nodes and high != (values[i + xy] >= level):
            mask |= ek.uint32(4)
    masks[i] = mask
    counts[i] = ek.uint32(ek.intrinsic.popcount(mask))


@ek.kernel
def _classify_batch_cells(
    values: ek.array[ek.float32],
    resolution: ek.vec3i,
    nodes: ek.int32,
    cells: ek.int32,
    level: ek.float32,
    corners: ek.array[ek.vec3i],
    cases: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    codes: ek.array[ek.int32],
    sizes: ek.array[ek.uint32],
):
    slot = ek.tid()
    row = slot // cells
    codes[slot] = 0
    sizes[slot] = ek.uint32(0)
    if rows[row] != 0:
        return
    cell = slot % cells
    nx = resolution[0]
    ny = resolution[1]
    cx = nx - 1
    cy = ny - 1
    x = cell % cx
    y = cell // cx % cy
    z = cell // (cx * cy)
    code = 0
    for i in range(8):
        d = corners[i]
        node = row * nodes + x + d[0] + nx * (y + d[1] + ny * (z + d[2]))
        if values[node] >= level:
            code = code | (1 << i)
    codes[slot] = code
    sizes[slot] = ek.uint32((cases[code + 1] - cases[code]) // 3)


@ek.func
def _mc_prefix_at(
    local: ek.array[ek.uint32],
    bases: ek.array[ek.uint32],
    index: ek.int32,
) -> ek.uint32:
    value = local[index]
    if bases.shape[0] != 0:
        value += bases[index >> 5]
    return value


@ek.kernel
def _scan_mc_blocks(
    counts: ek.array[ek.uint32],
    local: ek.array[ek.uint32],
    totals: ek.array[ek.uint32],
    length: ek.int32,
):
    block = ek.tid()
    begin = block * 32
    end = begin + ek.math.min(32, length - begin)
    total = ek.uint32(0)
    for i in range(begin, end):
        local[i] = total
        total += counts[i]
    totals[block] = total


@ek.kernel
def _requirements(
    edge_counts: ek.array[ek.uint32],
    edge_prefix: ek.array[ek.uint32],
    edge_bases: ek.array[ek.uint32],
    cell_sizes: ek.array[ek.uint32],
    cell_prefix: ek.array[ek.uint32],
    cell_bases: ek.array[ek.uint32],
    nodes: ek.int32,
    cells: ek.int32,
    rows: ek.int32,
    vcap: ek.int32,
    tcap: ek.int32,
    vertex_offsets: ek.array[ek.int32],
    raw_offsets: ek.array[ek.int32],
    status: ek.array[ek.int32],
):
    row = ek.tid()
    v = row * nodes
    t = row * cells
    if row < rows:
        vertex_offsets[row] = ek.int32(_mc_prefix_at(edge_prefix, edge_bases, v))
        raw_offsets[row] = ek.int32(_mc_prefix_at(cell_prefix, cell_bases, t))
        return
    need_v = ek.int32(_mc_prefix_at(edge_prefix, edge_bases, v - 1) + edge_counts[v - 1])
    need_t = ek.int32(_mc_prefix_at(cell_prefix, cell_bases, t - 1) + cell_sizes[t - 1])
    vertex_offsets[row] = need_v
    raw_offsets[row] = need_t
    status[0] = 0
    if need_v > vcap or need_t > tcap:
        status[0] = 1
    status[1] = need_v
    status[2] = need_t
    status[3] = 0


@ek.kernel
def _emit_batch_vertices(
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
    has_grad: ek.int32,
    resolution: ek.vec3i,
    nodes: ek.int32,
    origin: ek.vec3,
    spacing: ek.vec3,
    level: ek.float32,
    sign: ek.float32,
    masks: ek.array[ek.uint32],
    prefix: ek.array[ek.uint32],
    bases: ek.array[ek.uint32],
    status: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    vertices: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
):
    i = ek.tid()
    mask = masks[i]
    if status[0] != 0 or mask == ek.uint32(0):
        return
    row = i // nodes
    node_base = row * nodes
    edge = 3 * (i - node_base)
    v = ek.int32(_mc_prefix_at(prefix, bases, i))
    for axis in range(3):
        if mask & (ek.uint32(1) << ek.uint32(axis)) == ek.uint32(0):
            continue
        _edge_sample(
            values,
            gradients,
            has_grad,
            edge + axis,
            node_base,
            resolution,
            origin,
            spacing,
            level,
            sign,
            v,
            vertices,
            normals,
        )
        valid = _finite_vec(vertices[v])
        if has_grad != 0:
            valid = valid and _finite_vec(normals[v])
        if not valid:
            ek.intrinsic.atomic_max(rows, row, 3)
        v += 1


@ek.kernel
def _emit_batch_faces(
    codes: ek.array[ek.int32],
    sizes: ek.array[ek.uint32],
    prefix: ek.array[ek.uint32],
    bases: ek.array[ek.uint32],
    edge_masks: ek.array[ek.uint32],
    edge_prefix: ek.array[ek.uint32],
    edge_bases: ek.array[ek.uint32],
    cases: ek.array[ek.int32],
    edges: ek.array[ek.int32],
    slots: ek.array[ek.vec4i],
    resolution: ek.vec3i,
    nodes: ek.int32,
    cells: ek.int32,
    reverse: ek.int32,
    status: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    raw: ek.array[ek.vec3i],
):
    i = ek.tid()
    row = i // cells
    size = ek.int32(sizes[i])
    if status[0] != 0 or rows[row] != 0 or size == 0:
        return
    cell = i % cells
    nx = resolution[0]
    ny = resolution[1]
    cx = nx - 1
    cy = ny - 1
    x = cell % cx
    y = cell // cx % cy
    z = cell // (cx * cy)
    first = cases[codes[i]]
    start = ek.int32(_mc_prefix_at(prefix, bases, i))
    for j in range(size):
        ids = ek.vec3i(0, 0, 0)
        for k in range(3):
            d = slots[edges[first + 3 * j + k]]
            node = row * nodes + x + d[0] + nx * (y + d[1] + ny * (z + d[2]))
            lower_axes = (ek.uint32(1) << ek.uint32(d[3])) - ek.uint32(1)
            v = ek.int32(_mc_prefix_at(edge_prefix, edge_bases, node))
            ids[k] = v + ek.intrinsic.popcount(edge_masks[node] & lower_axes)
        if reverse != 0:
            ids = ek.vec3i(ids[0], ids[2], ids[1])
        raw[start + j] = ids


@ek.kernel
def _mark_batch_faces(
    raw: ek.array[ek.vec3i],
    vertices: ek.array[ek.vec3],
    offsets: ek.array[ek.int32],
    row_count: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    flags: ek.array[ek.uint32],
):
    i = ek.tid()
    flags[i] = ek.uint32(0)
    if status[0] != 0 or i >= status[2]:
        return
    row = _find_row(offsets, row_count, i)
    if rows[row] != 0:
        return
    ids = raw[i]
    area = ek.math.cross(vertices[ids[1]] - vertices[ids[0]], vertices[ids[2]] - vertices[ids[0]])
    area2 = ek.math.dot(area, area)
    if not ek.math.isfinite(area2):
        ek.intrinsic.atomic_max(rows, row, 3)
    elif area2 > 1.0e-24:
        flags[i] = ek.uint32(1)


@ek.kernel
def _pack_batch_faces(
    raw: ek.array[ek.vec3i],
    flags: ek.array[ek.uint32],
    prefix: ek.array[ek.uint32],
    bases: ek.array[ek.uint32],
    out: ek.array[ek.vec3i],
):
    i = ek.tid()
    if flags[i] != ek.uint32(0):
        out[ek.int32(_mc_prefix_at(prefix, bases, i))] = raw[i]


@ek.kernel
def _kept_offsets(
    raw_offsets: ek.array[ek.int32],
    flags: ek.array[ek.uint32],
    prefix: ek.array[ek.uint32],
    bases: ek.array[ek.uint32],
    row_count: ek.int32,
    length: ek.int32,
    status: ek.array[ek.int32],
    kept: ek.array[ek.int32],
):
    row = ek.tid()
    if status[0] != 0:
        kept[row] = 0
        return
    raw = raw_offsets[row]
    if raw == length:
        kept[row] = ek.int32(_mc_prefix_at(prefix, bases, length - 1) + flags[length - 1])
    else:
        kept[row] = ek.int32(_mc_prefix_at(prefix, bases, raw))
    if row == row_count:
        status[3] = kept[row]


@ek.kernel
def _publish_ranges(
    vertex_offsets: ek.array[ek.int32],
    kept: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    vertex_ranges: ek.array[ek.vec2i],
    triangle_ranges: ek.array[ek.vec2i],
):
    row = ek.tid()
    vertex_ranges[row] = ek.vec2i(0, 0)
    triangle_ranges[row] = ek.vec2i(0, 0)
    if status[0] == 0 and rows[row] == 0 and kept[row] < kept[row + 1]:
        vertex_ranges[row] = ek.vec2i(vertex_offsets[row], vertex_offsets[row + 1])
        triangle_ranges[row] = ek.vec2i(kept[row], kept[row + 1])


@dataclass(frozen=True, slots=True)
class SurfaceMeshBatch:
    """Borrow indexed mesh pools and one publication record per input environment."""

    vertices: ek.EkArray
    """World-space position pool [m]."""
    indices: ek.EkArray
    """Triangle pool referencing absolute vertex IDs."""
    normals: ek.EkArray | None
    """Unit normal pool, or None when gradients were not provided."""
    vertex_ranges: ek.EkArray
    """Half-open vertex ranges for each environment; empty ranges are (0, 0)."""
    triangle_ranges: ek.EkArray
    """Half-open triangle ranges for each environment; empty ranges are (0, 0)."""
    env_status: ek.EkArray
    """Per-row state: 0 healthy, 1 disabled, 2 invalid input, 3 numerical failure."""
    status: ek.EkArray
    """Batch overflow, required vertex count, required candidate face count, and packed face count."""

    def check(self) -> None:
        """Read the device reports and raise the first failure, ignoring disabled rows."""
        overflow, vertices, faces, _ = self.status.to_list()
        if overflow:
            raise BufferError(
                f"surface batch requires {vertices} vertices and {faces} candidate triangles; "
                f"capacity={self.vertices.size} vertices and {self.indices.size} triangles"
            )
        for row, code in enumerate(self.env_status.to_list()):
            if code == 2:
                raise ValueError(f"surface batch row {row} has invalid input")
            if code == 3:
                raise FloatingPointError(f"surface batch row {row} has a numerical failure")


@dataclass(frozen=True, slots=True)
class _BatchLayout:
    shape: ek.vec3i
    nodes: int
    cells: int
    rows: int


@dataclass(frozen=True, slots=True)
class SurfaceMesh:
    """Borrow valid device spans from the extractor."""

    vertices: ek.EkArray
    """World-space vertex positions [m]."""
    indices: ek.EkArray
    """Outward-wound triangles, each with three vertex IDs."""
    normals: ek.EkArray | None
    """Unit vertex normals, or None if not requested."""


def _finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real scalar")
    if not -_F32_MAX <= value <= _F32_MAX:
        raise ValueError(f"{name} must be finite and representable in float32")
    return struct.unpack("=f", struct.pack("=f", value))[0]


def _require_buffer(
    buffer: ek.EkArray,
    name: str,
    dtype: object,
    shape: tuple[int, ...] | None = None,
    device: str | None = None,
) -> None:
    if not isinstance(buffer, ek.EkArray) or buffer.dtype is not dtype:
        raise TypeError(f"{name} must be an Ektro array of dtype {getattr(dtype, '__name__', dtype)}")
    if buffer.ndim != 1 or not buffer.is_contiguous or (shape is not None and buffer.shape != shape):
        raise ValueError(f"{name} must be a contiguous 1-D array with the required shape")
    if device is not None and buffer.device != device:
        raise ValueError(f"{name} must be on {device}")


def _field_layout(field: ek.Field) -> tuple[tuple[int, int, int], ek.vec3, ek.vec3]:
    if not isinstance(field, ek.Field) or field.dtype is not ek.float32:
        raise TypeError("field must be an Ektro float32 Field")
    if getattr(getattr(field, "distribution", None), "is_distributed", False):
        raise ValueError("field must reside on one device")
    shape = tuple(int(n) for n in field.resolution)
    if min(shape) < 2 or max(3 * math.prod(shape), 5 * math.prod(n - 1 for n in shape)) > _I32_MAX:
        raise ValueError("field resolution is outside the supported index range")
    _require_buffer(field.values, "field.values", ek.float32, (math.prod(shape),))
    rows = tuple(tuple(float(field.xform[i, j]) for j in range(4)) for i in range(4))
    if rows[3] != (0.0, 0.0, 0.0, 1.0) or any(not math.isfinite(x) for row in rows for x in row):
        raise ValueError("field transform must be finite and affine")
    if any(rows[i][i] <= 0.0 or any(rows[i][j] != 0.0 for j in range(3) if j != i) for i in range(3)):
        raise ValueError("field transform must use positively oriented, axis-aligned samples")
    spacing = tuple(_finite_float(2.0 * rows[i][i] / n, "sample spacing") for i, n in enumerate(shape))
    origin = tuple(_finite_float(rows[i][3] - rows[i][i] + 0.5 * spacing[i], "sample origin") for i in range(3))
    for i in range(3):
        extent = _finite_float((shape[i] - 1) * spacing[i], "sample extent")
        end = _finite_float(origin[i] + extent, "last sample")
        second = _finite_float(origin[i] + spacing[i], "second sample")
        before_end = _finite_float(end - spacing[i], "penultimate sample")
        if spacing[i] <= 0.0 or second <= origin[i] or before_end >= end:
            raise ValueError("field samples must have positive representable spacing")
    return shape, ek.vec3(*origin), ek.vec3(*spacing)


_MUSA_MC_SCAN_MIN = 1 << 20


@dataclass(frozen=True, slots=True)
class _MCPrefix:
    local: ek.EkArray
    bases: ek.EkArray


class _BatchMC:
    def __init__(self, values: ek.EkArray, has_grad: bool, capacity: int | None, row_status: ek.EkArray | None):
        if values.ndim != 4 or values.dtype is not ek.float32 or not values.is_contiguous:
            raise ValueError("batch field must be contiguous float32[ENV, z, y, x]")
        self.device = values.device
        if not self.device.startswith(("vulkan:", "musa:")):
            raise NotImplementedError("batched surface extraction requires Vulkan or MUSA")
        b, nz, ny, nx = values.shape
        if b < 1 or min(nx, ny, nz) < 2:
            raise ValueError("batch needs at least one row and two field samples along each axis")
        g, c = nx * ny * nz, (nx - 1) * (ny - 1) * (nz - 1)
        if max(3 * b * g, 5 * b * c, b + 1) > _I32_MAX:
            raise ValueError("batch grid exceeds int32 indexing")
        self.shape, self.has_grad = values.shape, has_grad
        self.layout = _BatchLayout(ek.vec3i(nx, ny, nz), g, c, b)
        self.cap = 0
        self.status = self.allocate(4, ek.int32)
        self._upstream_rows = row_status
        self.rows = row_status if row_status is not None else self.allocate(b, ek.int32)
        self.vertex_offsets, self.raw_offsets, self.kept_offsets = (self.allocate(b + 1, ek.int32) for _ in range(3))
        self.vertex_ranges, self.triangle_ranges = (self.allocate(b, ek.vec2i) for _ in range(2))
        self.edge_masks, self.edge_counts = (self.allocate(b * g, ek.uint32) for _ in range(2))
        self.cell_sizes = self.allocate(b * c, ek.uint32)
        self.codes = self.allocate(b * c, ek.int32)
        self.corners = ek.array(_CORNERS, dtype=ek.vec3i, device=self.device)
        self.cases = ek.array(_CASE_OFFSETS, dtype=ek.int32, device=self.device)
        self.edges = ek.array(_CASE_EDGES, dtype=ek.int32, device=self.device)
        self.slots = ek.array(_EDGE_SLOTS, dtype=ek.vec4i, device=self.device)
        self.dummy = self.allocate(0, ek.vec3)
        self.scan = ek.ExclusiveScanUInt32Workspace(device=self.device)
        self._empty_bases = self.allocate(0, ek.uint32)
        self._block_totals = self._empty_bases
        self.edge_prefix = self._make_prefix(self.edge_counts.size)
        self.cell_prefix = self._make_prefix(self.cell_sizes.size)
        if capacity is not None:
            self._reserve(capacity)

    def allocate(self, size, dtype):
        return ek.empty((size,), dtype=dtype, device=self.device)

    def launch(self, kernel, size, *args):
        ek.launch(kernel, dim=size, device=self.device, args=args)

    def _make_prefix(self, length: int) -> _MCPrefix:
        local = self.allocate(length, ek.uint32)
        if not self.device.startswith("musa:") or length < _MUSA_MC_SCAN_MIN:
            self.scan.reserve(length)
            return _MCPrefix(local, self._empty_bases)
        blocks = (length + 31) // 32
        if self._block_totals.size < blocks:
            self._block_totals = self.allocate(blocks, ek.uint32)
        self.scan.reserve(blocks)
        return _MCPrefix(local, self.allocate(blocks, ek.uint32))

    def _scan_counts(self, counts: ek.EkArray, prefix: _MCPrefix) -> None:
        blocks = prefix.bases.size
        if not blocks:
            self.scan.scan(counts, prefix.local)
            return
        totals = self._block_totals[:blocks]
        self.launch(_scan_mc_blocks, blocks, counts, prefix.local, totals, counts.size)
        self.scan.scan(totals, prefix.bases)

    def _reserve(self, capacity):
        self.cap = min(capacity, 5 * self.layout.rows * self.layout.cells)
        self.vcap = min(3 * self.edge_counts.size, 3 * self.cap)
        self.raw = self.allocate(self.cap, ek.vec3i)
        self.flags = self.allocate(self.cap, ek.uint32)
        self.prefix = self._make_prefix(self.cap)
        self.mesh = SurfaceMeshBatch(
            self.allocate(self.vcap, ek.vec3),
            self.allocate(self.cap, ek.vec3i),
            self.allocate(self.vcap, ek.vec3) if self.has_grad else None,
            self.vertex_ranges,
            self.triangle_ranges,
            self.rows,
            self.status,
        )

    def submit(self, values, gradients, origin, spacing, level, inside, env_active, row_status):
        if (
            values.shape != self.shape
            or values.device != self.device
            or values.dtype is not ek.float32
            or not values.is_contiguous
            or (gradients is not None) != self.has_grad
            or row_status is not self._upstream_rows
        ):
            raise ValueError("batch field layout or gradient mode changed; use a new MarchingCubes instance")
        layout = self.layout
        b, g, c, r = layout.rows, layout.nodes, layout.cells, layout.shape
        grad = self.dummy
        if self.has_grad:
            if (
                not isinstance(gradients, ek.EkArray)
                or gradients.dtype is not ek.vec3
                or gradients.shape != self.shape
                or gradients.device != self.device
                or not gradients.is_contiguous
            ):
                raise ValueError("gradients must be matching contiguous vec3 samples on the field device")
            grad = gradients.view(ek.vec3, shape=(b * g,))
        scalar = values.view(ek.float32, shape=(b * g,))
        if row_status is None:
            if env_active is not None:
                _require_buffer(env_active, "env_active", ek.int32, (b,), self.device)
            self.launch(
                _reset_rows,
                b,
                env_active if env_active is not None else self.rows,
                int(env_active is not None),
                self.rows,
            )
            self.launch(_validate_samples, b * g, scalar, grad, int(self.has_grad), g, self.rows)
        self.launch(
            _classify_batch_edges,
            self.edge_counts.size,
            scalar,
            r,
            g,
            level,
            self.rows,
            self.edge_masks,
            self.edge_counts,
        )
        self.launch(
            _classify_batch_cells,
            self.cell_sizes.size,
            scalar,
            r,
            g,
            c,
            level,
            self.corners,
            self.cases,
            self.rows,
            self.codes,
            self.cell_sizes,
        )
        edge_prefix, cell_prefix = self.edge_prefix, self.cell_prefix
        self._scan_counts(self.edge_counts, edge_prefix)
        self._scan_counts(self.cell_sizes, cell_prefix)
        counts = (
            self.edge_counts,
            edge_prefix.local,
            edge_prefix.bases,
            self.cell_sizes,
            cell_prefix.local,
            cell_prefix.bases,
            g,
            c,
            b,
        )
        output = (self.vertex_offsets, self.raw_offsets, self.status)
        if self.cap == 0:
            self.launch(_requirements, b + 1, *counts, 0, 0, *output)
            raw = self.status.to_list()[2]
            self._reserve(max(1, raw + (raw + 3) // 4))
        self.launch(_requirements, b + 1, *counts, self.vcap, self.cap, *output)
        reverse = int(inside == "low")
        self.launch(
            _emit_batch_vertices,
            self.edge_masks.size,
            scalar,
            grad,
            int(self.has_grad),
            r,
            g,
            origin,
            spacing,
            level,
            1.0 if reverse else -1.0,
            self.edge_masks,
            edge_prefix.local,
            edge_prefix.bases,
            self.status,
            self.rows,
            self.mesh.vertices,
            self.mesh.normals if self.has_grad else self.dummy,
        )
        self.launch(
            _emit_batch_faces,
            self.cell_sizes.size,
            self.codes,
            self.cell_sizes,
            cell_prefix.local,
            cell_prefix.bases,
            self.edge_masks,
            edge_prefix.local,
            edge_prefix.bases,
            self.cases,
            self.edges,
            self.slots,
            r,
            g,
            c,
            reverse,
            self.status,
            self.rows,
            self.raw,
        )
        self.launch(
            _mark_batch_faces,
            self.cap,
            self.raw,
            self.mesh.vertices,
            self.raw_offsets,
            b,
            self.rows,
            self.status,
            self.flags,
        )
        self._scan_counts(self.flags, self.prefix)
        self.launch(
            _pack_batch_faces, self.cap, self.raw, self.flags, self.prefix.local, self.prefix.bases, self.mesh.indices
        )
        self.launch(
            _kept_offsets,
            b + 1,
            self.raw_offsets,
            self.flags,
            self.prefix.local,
            self.prefix.bases,
            b,
            self.cap,
            self.status,
            self.kept_offsets,
        )

    def publish(self):
        self.launch(
            _publish_ranges,
            self.layout.rows,
            self.vertex_offsets,
            self.kept_offsets,
            self.rows,
            self.status,
            self.vertex_ranges,
            self.triangle_ranges,
        )
        return self.mesh


class MarchingCubes:
    """Extract indexed triangles and reuse device buffers across calls."""

    def __init__(
        self,
        *,
        triangle_capacity: int | None = None,
    ) -> None:
        """Set an optional hard limit on candidate triangles before filtering."""
        if triangle_capacity is not None and (
            type(triangle_capacity) is not int or not 0 < triangle_capacity <= _I32_MAX
        ):
            raise ValueError("triangle_capacity must be a positive int32 count")
        self._triangle_capacity = triangle_capacity
        self._device = None
        self._shape = None
        self._vertices = self._normals = None
        self._raw_indices = self._indices = self._face_flags = None
        self._batch = None

    def _bind(
        self,
        device: str,
        shape: tuple[int, int, int],
    ) -> None:
        if self._device is None:
            self._corners = ek.array(_CORNERS, dtype=ek.vec3i, device=device)
            self._edge_slots = ek.array(_EDGE_SLOTS, dtype=ek.vec4i, device=device)
            self._case_offsets = ek.array(_CASE_OFFSETS, dtype=ek.int32, device=device)
            self._case_edges = ek.array(_CASE_EDGES, dtype=ek.int32, device=device)
            self._vertex_count, self._raw_face_count, self._face_count, self._error = (
                ek.empty((1,), dtype=ek.int32, device=device) for _ in range(4)
            )
            self._device = device
        if self._shape == shape:
            return
        edges, cells = 3 * math.prod(shape), math.prod(n - 1 for n in shape)
        self._edge_ids, self._edge_flags, self._active_edges, self._edge_vertex_id = (
            ek.empty((edges,), dtype=ek.int32, device=device) for _ in range(4)
        )
        ek.arange(self._edge_ids)
        self._case_code = ek.empty((cells,), dtype=ek.int32, device=device)
        self._face_start = ek.empty((cells,), dtype=ek.int32, device=device)
        self._shape = shape

    def _reserve(
        self,
        vertices: int,
        faces: int,
        has_gradients: bool,
    ) -> None:
        device = self._device
        if self._vertices is None or self._vertices.size < vertices:
            self._vertices = ek.empty((vertices,), dtype=ek.vec3, device=device)
        if has_gradients and (self._normals is None or self._normals.size < vertices):
            self._normals = ek.empty((vertices,), dtype=ek.vec3, device=device)
        if self._indices is None or self._indices.size < faces:
            self._raw_indices = ek.empty((faces,), dtype=ek.vec3i, device=device)
            self._indices = ek.empty((faces,), dtype=ek.vec3i, device=device)
            self._face_flags = ek.empty((faces,), dtype=ek.int32, device=device)

    def _extract_device_batch(self, values, gradients, origin, spacing, level, inside, env_active, row_status=None):
        if self._batch is None:
            self._batch = _BatchMC(values, gradients is not None, self._triangle_capacity, row_status)
        self._batch.submit(values, gradients, origin, spacing, level, inside, env_active, row_status)
        return self._batch

    def extract(
        self,
        field: ek.Field | ek.EkArray,
        *,
        level: float,
        inside: Literal["high", "low"] = "high",
        gradients: ek.EkArray | None = None,
        origin: tuple[float, float, float] | None = None,
        spacing: tuple[float, float, float] | None = None,
        env_active: ek.EkArray | None = None,
    ) -> "SurfaceMesh | SurfaceMeshBatch":
        """Extract a level set at the field's sample locations.

        Args:
            field: Dense float32 field or a batch shaped [ENV, z, y, x].
            level: Isovalue in the field's units.
            inside: High-valued or low-valued side of the surface.
            gradients: Optional world-space gradient of each scalar sample.
            origin: First sample position for a batch [m].
            spacing: Per-axis sample spacing for a batch [m].
            env_active: Optional int32 batch row mask.

        Returns:
            Read-only mesh spans valid until the next extraction.
        """
        level = _finite_float(level, "level")
        if inside not in ("high", "low"):
            raise ValueError("inside must be 'high' or 'low'")
        if isinstance(field, ek.EkArray):
            if origin is None or spacing is None or len(origin) != 3 or len(spacing) != 3:
                raise ValueError("batch field requires 3-D origin and spacing")
            o = tuple(_finite_float(x, "origin") for x in origin)
            d = tuple(_finite_float(x, "spacing") for x in spacing)
            if field.ndim != 4 or min(d) <= 0:
                raise ValueError("batch field must have shape [ENV, z, y, x] and positive spacing")
            for n, x, h in zip(reversed(field.shape[1:]), o, d):
                _finite_float((n - 1) * h, "sample extent")
                end = _finite_float(x + (n - 1) * h, "last sample")
                if _finite_float(x + h, "second sample") <= x or _finite_float(end - h, "sample") >= end:
                    raise ValueError("field samples must have positive representable spacing")
            batch = self._extract_device_batch(field, gradients, ek.vec3(*o), ek.vec3(*d), level, inside, env_active)
            return batch.publish()
        if origin is not None or spacing is not None or env_active is not None:
            raise ValueError("origin, spacing, and env_active apply only to batched array input")
        shape, origin, spacing = _field_layout(field)
        values, resolution = field.values, ek.vec3i(*shape)
        device = values.device
        if self._device is not None and device != self._device:
            raise ValueError("use a new MarchingCubes instance to change device")
        if gradients is not None:
            _require_buffer(gradients, "gradients", ek.vec3, values.shape, device)
        self._bind(device, shape)
        has_gradients = gradients is not None
        self._reserve(0, 0, has_gradients)
        # The gradient array is never accessed without has_gradients.
        gradient_arg = gradients if has_gradients else self._vertices
        self._error.memset_zero()
        self._raw_face_count.memset_zero()
        ek.launch(
            _classify_edges,
            dim=3 * values.size,
            device=device,
            args=[values, gradient_arg, int(has_gradients), resolution, level, self._edge_flags, self._error],
        )
        ek.compact_if(self._edge_flags, self._edge_ids, self._active_edges, self._vertex_count)
        ek.launch(
            _classify_cells,
            dim=self._case_code.size,
            device=device,
            args=[
                values,
                resolution,
                level,
                self._corners,
                self._case_offsets,
                self._case_code,
                self._face_start,
                self._raw_face_count,
            ],
        )
        v, raw = int(self._vertex_count.to_list()[0]), int(self._raw_face_count.to_list()[0])
        if self._error.to_list()[0]:
            raise ValueError("field values and gradients must be finite")
        if self._triangle_capacity is not None and raw > self._triangle_capacity:
            raise BufferError(f"surface requires {raw} candidate triangles; capacity={self._triangle_capacity}")
        if raw == 0:
            return SurfaceMesh(self._vertices[:0], self._indices[:0], self._normals[:0] if has_gradients else None)
        self._reserve(v, raw, has_gradients)
        ek.launch(
            _emit_vertices,
            dim=v,
            device=device,
            args=[
                self._active_edges,
                values,
                gradient_arg,
                int(has_gradients),
                resolution,
                origin,
                spacing,
                level,
                1.0 if inside == "low" else -1.0,
                self._edge_vertex_id,
                self._vertices,
                self._normals if has_gradients else self._vertices,
            ],
        )
        ek.launch(
            _emit_faces,
            dim=self._case_code.size,
            device=device,
            args=[
                self._case_code,
                self._case_offsets,
                self._case_edges,
                self._edge_slots,
                self._face_start,
                self._edge_vertex_id,
                resolution,
                int(inside == "low"),
                self._raw_indices,
            ],
        )
        ek.launch(
            _mark_faces, dim=raw, device=device, args=[self._vertices, self._raw_indices, self._face_flags, self._error]
        )
        ek.compact_if(self._face_flags, self._raw_indices, self._indices, self._face_count, count=raw)
        faces = int(self._face_count.to_list()[0])
        if self._error.to_list()[0]:
            raise FloatingPointError("surface face area is not finite")
        if not faces:
            v = 0
        return SurfaceMesh(self._vertices[:v], self._indices[:faces], self._normals[:v] if has_gradients else None)
