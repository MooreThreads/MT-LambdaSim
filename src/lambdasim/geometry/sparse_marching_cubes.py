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

"""Extract indexed isosurfaces from single-resolution dynamic Ektro BlockFields."""

from dataclasses import dataclass
from typing import Literal

import ektro as ek

from .marching_cubes import (
    _CASE_EDGES,
    _CASE_OFFSETS,
    _EDGE_SLOTS,
    _MUSA_MC_SCAN_MIN,
    SurfaceMesh,
    SurfaceMeshBatch,
    _finite_vec,
    _kept_offsets,
    _mark_batch_faces,
    _mc_prefix_at,
    _pack_batch_faces,
    _publish_ranges,
    _scan_mc_blocks,
)

__all__ = ["SparseMarchingCubes"]

_BLOCK_DIM = 8
_BLOCK_SLOTS = _BLOCK_DIM * _BLOCK_DIM * _BLOCK_DIM


@ek.func
def _popcount3(mask: ek.uint32) -> ek.int32:
    c = 0
    if (mask & ek.uint32(1)) != ek.uint32(0):
        c += 1
    if (mask & ek.uint32(2)) != ek.uint32(0):
        c += 1
    if (mask & ek.uint32(4)) != ek.uint32(0):
        c += 1
    return c


@ek.func
def _sparse_node_pos(
    block_coord: ek.vec3i,
    slot: ek.int32,
    origin: ek.vec3,
    voxel_size: ek.vec3,
) -> ek.vec3:
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    gx = block_coord[0] * _BLOCK_DIM + lx
    gy = block_coord[1] * _BLOCK_DIM + ly
    gz = block_coord[2] * _BLOCK_DIM + lz
    return origin + voxel_size * ek.vec3(ek.float32(gx), ek.float32(gy), ek.float32(gz))


@ek.func
def _sparse_neighbor_lookup(
    neighbor_block: ek.array[ek.int32, 2],
    b: ek.int32,
    lx: ek.int32,
    ly: ek.int32,
    lz: ek.int32,
) -> ek.vec2i:
    """Return (target_block, target_slot) for local coords in [0, 8]^3; target_block = -1 if absent."""
    bx = lx >> 3
    by = ly >> 3
    bz = lz >> 3
    nb_dir = (bx + 1) + 3 * (by + 1) + 9 * (bz + 1)
    nb_b = neighbor_block[b, nb_dir]
    nb_slot = (lx & 7) + _BLOCK_DIM * ((ly & 7) + _BLOCK_DIM * (lz & 7))
    return ek.vec2i(nb_b, nb_slot)


@ek.func
def _sparse_emit_edge_vertex(
    values: ek.array[ek.float32, 2],
    gradients: ek.array[ek.vec3, 2],
    has_gradients: ek.int32,
    b: ek.int32,
    slot: ek.int32,
    axis: ek.int32,
    block_coord: ek.array[ek.vec3i],
    neighbor_block: ek.array[ek.int32, 2],
    origin: ek.vec3,
    voxel_size: ek.vec3,
    level: ek.float32,
    sign: ek.float32,
    v: ek.int32,
    vertices: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
) -> None:
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    nlx = lx
    nly = ly
    nlz = lz
    if axis == 0:
        nlx = lx + 1
    elif axis == 1:
        nly = ly + 1
    else:
        nlz = lz + 1
    nb = _sparse_neighbor_lookup(neighbor_block, b, nlx, nly, nlz)
    nb_b = nb[0]
    nb_slot = nb[1]

    va = values[b, slot]
    vb = values[nb_b, nb_slot]
    va_d = ek.float64(va)
    vb_d = ek.float64(vb)
    t = ek.float32(0.5)
    denom = vb_d - va_d
    if ek.math.abs(denom) > 1.0e-20:
        t = ek.math.clamp(ek.float32((ek.float64(level) - va_d) / denom), 0.0, 1.0)
    pa = _sparse_node_pos(block_coord[b], slot, origin, voxel_size)
    pb = _sparse_node_pos(block_coord[nb_b], nb_slot, origin, voxel_size)
    vertices[v] = pa + (pb - pa) * t

    if has_gradients != 0:
        g = gradients[b, slot] * (1.0 - t) + gradients[nb_b, nb_slot] * t
        g = g * sign
        scale = ek.math.max(ek.math.abs(g[0]), ek.math.max(ek.math.abs(g[1]), ek.math.abs(g[2])))
        if scale > 1.0e-20:
            g = g / scale
            normals[v] = g / ek.math.length(g)
        else:
            d = pb - pa
            if vb < va:
                d = -d
            d = d * sign
            dlen = ek.math.length(d)
            if dlen > 1.0e-20:
                normals[v] = d / dlen
            else:
                normals[v] = ek.vec3(0.0, 0.0, 1.0)


@ek.kernel
def _sparse_emit_block_order(
    block_group: ek.array[ek.int32],
    active_count: ek.array[ek.int32],
    keys: ek.array[ek.uint64],
    block_order: ek.array[ek.int32],
    inv_block_order: ek.array[ek.int32],
):
    b = ek.tid()
    inv_block_order[b] = -1
    if b < active_count[0]:
        keys[b] = (ek.uint64(block_group[b]) << ek.uint64(32)) | ek.uint64(b)
        block_order[b] = b
    else:
        keys[b] = ek.uint64(18446744073709551615)
        block_order[b] = -1


@ek.kernel
def _sparse_invert_block_order(
    block_order: ek.array[ek.int32],
    active_count: ek.array[ek.int32],
    inv_block_order: ek.array[ek.int32],
):
    i = ek.tid()
    if i < active_count[0]:
        b = block_order[i]
        if b >= 0:
            inv_block_order[b] = i


@ek.kernel
def _sparse_find_group_starts(
    keys: ek.array[ek.uint64],
    active_count: ek.array[ek.int32],
    group_starts: ek.array[ek.int32],
):
    row = ek.tid()
    target = ek.uint64(row) << ek.uint64(32)
    lo = 0
    hi = active_count[0]
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    group_starts[row] = lo


@ek.kernel
def _sparse_classify_edges_mask(
    values: ek.array[ek.float32, 2],
    gradients: ek.array[ek.vec3, 2],
    has_gradients: ek.int32,
    neighbor_block: ek.array[ek.int32, 2],
    block_group: ek.array[ek.int32],
    block_order: ek.array[ek.int32],
    use_order: ek.int32,
    active_count: ek.array[ek.int32],
    level: ek.float32,
    rows: ek.array[ek.int32],
    masks: ek.array[ek.uint32],
    counts: ek.array[ek.uint32],
):
    i = ek.tid()
    b_sorted = i // _BLOCK_SLOTS
    if b_sorted >= active_count[0]:
        masks[i] = ek.uint32(0)
        counts[i] = ek.uint32(0)
        return
    b = b_sorted
    if use_order != 0:
        b = block_order[b_sorted]
    row = 0
    if use_order != 0:
        row = block_group[b]
    if rows[row] != 0:
        masks[i] = ek.uint32(0)
        counts[i] = ek.uint32(0)
        return
    slot = i % _BLOCK_SLOTS
    a = values[b, slot]
    valid = ek.math.isfinite(a)
    if has_gradients != 0:
        valid = valid and _finite_vec(gradients[b, slot])
    if not valid:
        ek.intrinsic.atomic_max(rows, row, 3)
        masks[i] = ek.uint32(0)
        counts[i] = ek.uint32(0)
        return
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    high = a >= level
    mask = ek.uint32(0)
    nb0 = _sparse_neighbor_lookup(neighbor_block, b, lx + 1, ly, lz)
    if nb0[0] >= 0 and high != (values[nb0[0], nb0[1]] >= level):
        mask |= ek.uint32(1)
    nb1 = _sparse_neighbor_lookup(neighbor_block, b, lx, ly + 1, lz)
    if nb1[0] >= 0 and high != (values[nb1[0], nb1[1]] >= level):
        mask |= ek.uint32(2)
    nb2 = _sparse_neighbor_lookup(neighbor_block, b, lx, ly, lz + 1)
    if nb2[0] >= 0 and high != (values[nb2[0], nb2[1]] >= level):
        mask |= ek.uint32(4)
    masks[i] = mask
    counts[i] = ek.uint32(_popcount3(mask))


@ek.kernel
def _sparse_classify_cells_mask(
    values: ek.array[ek.float32, 2],
    neighbor_block: ek.array[ek.int32, 2],
    block_group: ek.array[ek.int32],
    block_order: ek.array[ek.int32],
    use_order: ek.int32,
    active_count: ek.array[ek.int32],
    level: ek.float32,
    invert: ek.int32,
    offsets: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    case_codes: ek.array[ek.int32],
    sizes: ek.array[ek.uint32],
):
    i = ek.tid()
    b_sorted = i // _BLOCK_SLOTS
    if b_sorted >= active_count[0]:
        case_codes[i] = 0
        sizes[i] = ek.uint32(0)
        return
    b = b_sorted
    if use_order != 0:
        b = block_order[b_sorted]
    row = 0
    if use_order != 0:
        row = block_group[b]
    if rows[row] != 0:
        case_codes[i] = 0
        sizes[i] = ek.uint32(0)
        return
    slot = i % _BLOCK_SLOTS
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    code = ek.int32(0)
    for c_idx in range(8):
        dx = 0
        if c_idx == 1 or c_idx == 2 or c_idx == 5 or c_idx == 6:
            dx = 1
        dy = 0
        if c_idx == 2 or c_idx == 3 or c_idx == 6 or c_idx == 7:
            dy = 1
        dz = 0
        if c_idx >= 4:
            dz = 1
        nb = _sparse_neighbor_lookup(neighbor_block, b, lx + dx, ly + dy, lz + dz)
        nb_b = nb[0]
        if nb_b < 0:
            case_codes[i] = 0
            sizes[i] = ek.uint32(0)
            return
        val = values[nb_b, nb[1]]
        high = val >= level
        if invert != 0:
            high = not high
        if high:
            code = code | (1 << c_idx)
    case_codes[i] = code
    sizes[i] = ek.uint32((offsets[code + 1] - offsets[code]) // 3)


@ek.kernel
def _sparse_requirements(
    edge_counts: ek.array[ek.uint32],
    edge_prefix: ek.array[ek.uint32],
    edge_bases: ek.array[ek.uint32],
    cell_sizes: ek.array[ek.uint32],
    cell_prefix: ek.array[ek.uint32],
    cell_bases: ek.array[ek.uint32],
    group_starts: ek.array[ek.int32],
    use_group_starts: ek.int32,
    any_overflow: ek.array[ek.int32],
    upstream_error: ek.array[ek.int32],
    total_slots: ek.int32,
    row_count: ek.int32,
    vcap: ek.int32,
    tcap: ek.int32,
    vertex_offsets: ek.array[ek.int32],
    raw_offsets: ek.array[ek.int32],
    status: ek.array[ek.int32],
):
    row = ek.tid()
    last = total_slots - 1
    need_v = ek.int32(0)
    need_t = ek.int32(0)
    if total_slots > 0:
        need_v = ek.int32(_mc_prefix_at(edge_prefix, edge_bases, last) + edge_counts[last])
        need_t = ek.int32(_mc_prefix_at(cell_prefix, cell_bases, last) + cell_sizes[last])
    if row < row_count:
        if use_group_starts == 0:
            vertex_offsets[row] = 0
            raw_offsets[row] = 0
        else:
            slot = group_starts[row] * _BLOCK_SLOTS
            if slot >= total_slots:
                vertex_offsets[row] = need_v
                raw_offsets[row] = need_t
            else:
                vertex_offsets[row] = ek.int32(_mc_prefix_at(edge_prefix, edge_bases, slot))
                raw_offsets[row] = ek.int32(_mc_prefix_at(cell_prefix, cell_bases, slot))
        return
    vertex_offsets[row] = need_v
    raw_offsets[row] = need_t
    overflow = 0
    if any_overflow[0] != 0 or upstream_error[0] != 0 or need_v > vcap or need_t > tcap:
        overflow = 1
    status[0] = overflow
    status[1] = need_v
    status[2] = need_t
    status[3] = 0


@ek.kernel
def _sparse_emit_vertices_mask(
    values: ek.array[ek.float32, 2],
    gradients: ek.array[ek.vec3, 2],
    has_gradients: ek.int32,
    block_coord: ek.array[ek.vec3i],
    neighbor_block: ek.array[ek.int32, 2],
    block_group: ek.array[ek.int32],
    block_order: ek.array[ek.int32],
    use_order: ek.int32,
    origin: ek.vec3,
    voxel_size: ek.vec3,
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
    b_sorted = i // _BLOCK_SLOTS
    b = b_sorted
    if use_order != 0:
        b = block_order[b_sorted]
    row = 0
    if use_order != 0:
        row = block_group[b]
    if rows[row] != 0:
        return
    slot = i % _BLOCK_SLOTS
    v = ek.int32(_mc_prefix_at(prefix, bases, i))
    for axis in range(3):
        if mask & (ek.uint32(1) << ek.uint32(axis)) == ek.uint32(0):
            continue
        _sparse_emit_edge_vertex(
            values,
            gradients,
            has_gradients,
            b,
            slot,
            axis,
            block_coord,
            neighbor_block,
            origin,
            voxel_size,
            level,
            sign,
            v,
            vertices,
            normals,
        )
        valid = _finite_vec(vertices[v])
        if has_gradients != 0:
            valid = valid and _finite_vec(normals[v])
        if not valid:
            ek.intrinsic.atomic_max(rows, row, 3)
        v += 1


@ek.kernel
def _sparse_emit_faces_mask(
    codes: ek.array[ek.int32],
    sizes: ek.array[ek.uint32],
    prefix: ek.array[ek.uint32],
    bases: ek.array[ek.uint32],
    edge_masks: ek.array[ek.uint32],
    edge_prefix: ek.array[ek.uint32],
    edge_bases: ek.array[ek.uint32],
    case_offsets: ek.array[ek.int32],
    case_edges: ek.array[ek.int32],
    edge_slots: ek.array[ek.vec4i],
    neighbor_block: ek.array[ek.int32, 2],
    block_group: ek.array[ek.int32],
    block_order: ek.array[ek.int32],
    inv_block_order: ek.array[ek.int32],
    use_order: ek.int32,
    invert: ek.int32,
    status: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    raw: ek.array[ek.vec3i],
):
    i = ek.tid()
    size = ek.int32(sizes[i])
    if status[0] != 0 or size == 0:
        return
    b_sorted = i // _BLOCK_SLOTS
    b = b_sorted
    if use_order != 0:
        b = block_order[b_sorted]
    row = 0
    if use_order != 0:
        row = block_group[b]
    if rows[row] != 0:
        return
    slot = i % _BLOCK_SLOTS
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    first = case_offsets[codes[i]]
    start = ek.int32(_mc_prefix_at(prefix, bases, i))
    for f in range(size):
        ids = ek.vec3i(0, 0, 0)
        for k in range(3):
            d = edge_slots[case_edges[first + 3 * f + k]]
            nb = _sparse_neighbor_lookup(neighbor_block, b, lx + d[0], ly + d[1], lz + d[2])
            nb_b = nb[0]
            if use_order != 0:
                nb_b = inv_block_order[nb_b]
            nb_node = nb_b * _BLOCK_SLOTS + nb[1]
            lower_axes = (ek.uint32(1) << ek.uint32(d[3])) - ek.uint32(1)
            v = ek.int32(_mc_prefix_at(edge_prefix, edge_bases, nb_node))
            ids[k] = v + _popcount3(edge_masks[nb_node] & lower_axes)
        if invert != 0:
            ids = ek.vec3i(ids[0], ids[2], ids[1])
        raw[start + f] = ids


@dataclass(frozen=True, slots=True)
class _SparsePrefix:
    local: ek.EkArray
    bases: ek.EkArray


class _SparseBatchMC:
    def __init__(self, pool_capacity: int, rows: int, has_grad: bool, capacity: int | None, device: str, row_status):
        self.device = device
        self.pool_capacity = pool_capacity
        self.rows_count = rows
        self.has_grad = has_grad
        self.is_gpu = not device.startswith("cpu")
        self.cap = 0
        self.vcap = 0
        self.status = ek.zeros((4,), dtype=ek.int32, device=device)
        self._zero_err = ek.zeros((1,), dtype=ek.int32, device=device)
        self._upstream_rows = row_status
        self.rows = row_status if row_status is not None else ek.zeros((rows,), dtype=ek.int32, device=device)
        self.vertex_offsets = ek.zeros((rows + 1,), dtype=ek.int32, device=device)
        self.raw_offsets = ek.zeros((rows + 1,), dtype=ek.int32, device=device)
        self.kept_offsets = ek.zeros((rows + 1,), dtype=ek.int32, device=device)
        self.vertex_ranges = ek.zeros((rows,), dtype=ek.vec2i, device=device)
        self.triangle_ranges = ek.zeros((rows,), dtype=ek.vec2i, device=device)
        self.edge_slots = ek.array([ek.vec4i(*s) for s in _EDGE_SLOTS], dtype=ek.vec4i, device=device)
        self.case_offsets = ek.array(_CASE_OFFSETS, dtype=ek.int32, device=device)
        self.case_edges = ek.array(_CASE_EDGES, dtype=ek.int32, device=device)
        self.dummy = ek.empty((0,), dtype=ek.vec3, device=device)
        self._empty_bases = ek.empty((0,), dtype=ek.uint32, device=device)
        self._block_totals = self._empty_bases
        self.scan = ek.ExclusiveScanUInt32Workspace(device=device) if self.is_gpu else None

        slots = pool_capacity * _BLOCK_SLOTS
        self.slots = slots
        self.edge_masks = ek.empty((slots,), dtype=ek.uint32, device=device)
        self.edge_counts = ek.empty((slots,), dtype=ek.uint32, device=device)
        self.cell_sizes = ek.empty((slots,), dtype=ek.uint32, device=device)
        self.case_codes = ek.empty((slots,), dtype=ek.int32, device=device)
        self.edge_prefix = self._make_prefix(slots)
        self.cell_prefix = self._make_prefix(slots)

        if rows > 1:
            self.block_keys = ek.empty((pool_capacity,), dtype=ek.uint64, device=device)
            self.block_order = ek.empty((pool_capacity,), dtype=ek.int32, device=device)
            self.inv_block_order = ek.empty((pool_capacity,), dtype=ek.int32, device=device)
            self.group_starts = ek.zeros((rows + 1,), dtype=ek.int32, device=device)
            self.block_sort = ek.SortByKeyWorkspace(pool_capacity, ek.uint64, device=device) if self.is_gpu else None
        else:
            self.block_keys = ek.empty((0,), dtype=ek.uint64, device=device)
            self.block_order = ek.empty((0,), dtype=ek.int32, device=device)
            self.inv_block_order = ek.empty((0,), dtype=ek.int32, device=device)
            self.group_starts = ek.zeros((2,), dtype=ek.int32, device=device)
            self.block_sort = None

        if capacity is not None:
            self._reserve(capacity)

    def _allocate(self, size: int, dtype: object) -> ek.EkArray:
        return ek.empty((size,), dtype=dtype, device=self.device)

    def _launch(self, kernel, size: int, *args) -> None:
        if size > 0:
            ek.launch(kernel, dim=size, device=self.device, args=args)

    def _make_prefix(self, length: int) -> _SparsePrefix:
        local = self._allocate(length, ek.uint32)
        if not self.device.startswith("musa:") or length < _MUSA_MC_SCAN_MIN:
            if self.scan is not None:
                self.scan.reserve(length)
            return _SparsePrefix(local, self._empty_bases)
        blocks = (length + 31) // 32
        if self._block_totals.size < blocks:
            self._block_totals = self._allocate(blocks, ek.uint32)
        self.scan.reserve(blocks)
        return _SparsePrefix(local, self._allocate(blocks, ek.uint32))

    def _scan_counts(self, counts: ek.EkArray, prefix: _SparsePrefix, length: int) -> None:
        if length <= 0:
            return
        if not self.is_gpu:
            vals = counts[:length].to_list()
            out = [0] * length
            acc = 0
            for idx, v in enumerate(vals):
                out[idx] = acc
                acc += int(v)
            ek.copy(prefix.local, ek.array(out, dtype=ek.uint32, device=self.device), count=length)
            return
        blocks = prefix.bases.size
        if not blocks:
            self.scan.scan(counts, prefix.local, count=length)
            return
        totals = self._block_totals[:blocks]
        self._launch(_scan_mc_blocks, blocks, counts, prefix.local, totals, length)
        self.scan.scan(totals, prefix.bases, count=blocks)

    def _reserve(self, capacity: int) -> None:
        self.cap = min(capacity, 5 * self.slots)
        self.vcap = min(3 * self.slots, 3 * self.cap)
        self.raw = self._allocate(self.cap, ek.vec3i)
        self.flags = self._allocate(self.cap, ek.uint32)
        self.prefix = self._make_prefix(self.cap)
        self.mesh = SurfaceMeshBatch(
            self._allocate(self.vcap, ek.vec3),
            self._allocate(self.cap, ek.vec3i),
            self._allocate(self.vcap, ek.vec3) if self.has_grad else None,
            self.vertex_ranges,
            self.triangle_ranges,
            self.rows,
            self.status,
        )

    def submit(
        self,
        field: ek.BlockField,
        gradients: ek.BlockField | None,
        level: float,
        inside: str,
        upstream_error: ek.EkArray | None = None,
    ) -> None:
        topo = field.topology
        view = topo.view()
        if not topo.is_dynamic or topo.capacity != self.pool_capacity:
            raise ValueError("sparse block topology changed; use a new SparseMarchingCubes instance")
        if (gradients is not None) != self.has_grad:
            raise ValueError("sparse batch gradient mode changed; use a new SparseMarchingCubes instance")
        grad_arr = gradients.values if self.has_grad else self.dummy
        err_arr = upstream_error if upstream_error is not None else self._zero_err
        use_order = 1 if self.rows_count > 1 else 0
        if use_order:
            self._launch(
                _sparse_emit_block_order,
                self.pool_capacity,
                view.block_group,
                view.active_count,
                self.block_keys,
                self.block_order,
                self.inv_block_order,
            )
            if self.is_gpu:
                ek.sort_by_key_native(
                    self.block_keys, self.block_order, count=self.pool_capacity, workspace=self.block_sort
                )
            else:
                ek.sort_by_key(self.block_keys, self.block_order, count=self.pool_capacity)
            self._launch(
                _sparse_invert_block_order,
                self.pool_capacity,
                self.block_order,
                view.active_count,
                self.inv_block_order,
            )
            self._launch(
                _sparse_find_group_starts, self.rows_count + 1, self.block_keys, view.active_count, self.group_starts
            )

        reverse = int(inside == "low")
        self._launch(
            _sparse_classify_edges_mask,
            self.slots,
            field.values,
            grad_arr,
            int(self.has_grad),
            view.neighbor_block,
            view.block_group,
            self.block_order,
            use_order,
            view.active_count,
            float(level),
            self.rows,
            self.edge_masks,
            self.edge_counts,
        )
        self._launch(
            _sparse_classify_cells_mask,
            self.slots,
            field.values,
            view.neighbor_block,
            view.block_group,
            self.block_order,
            use_order,
            view.active_count,
            float(level),
            reverse,
            self.case_offsets,
            self.rows,
            self.case_codes,
            self.cell_sizes,
        )
        self._scan_counts(self.edge_counts, self.edge_prefix, self.slots)
        self._scan_counts(self.cell_sizes, self.cell_prefix, self.slots)
        req_args = (
            self.edge_counts,
            self.edge_prefix.local,
            self.edge_prefix.bases,
            self.cell_sizes,
            self.cell_prefix.local,
            self.cell_prefix.bases,
            self.group_starts,
            use_order,
            view.any_overflow,
            err_arr,
            self.slots,
            self.rows_count,
        )
        if self.cap == 0:
            self._launch(
                _sparse_requirements,
                self.rows_count + 1,
                *req_args,
                0,
                0,
                self.vertex_offsets,
                self.raw_offsets,
                self.status,
            )
            raw = self.status.to_list()[2]
            self._reserve(max(1, raw + (raw + 3) // 4))
        self._launch(
            _sparse_requirements,
            self.rows_count + 1,
            *req_args,
            self.vcap,
            self.cap,
            self.vertex_offsets,
            self.raw_offsets,
            self.status,
        )
        self._launch(
            _sparse_emit_vertices_mask,
            self.slots,
            field.values,
            grad_arr,
            int(self.has_grad),
            view.block_coord,
            view.neighbor_block,
            view.block_group,
            self.block_order,
            use_order,
            view.origin,
            view.voxel_size,
            float(level),
            1.0 if reverse else -1.0,
            self.edge_masks,
            self.edge_prefix.local,
            self.edge_prefix.bases,
            self.status,
            self.rows,
            self.mesh.vertices,
            self.mesh.normals if self.has_grad else self.dummy,
        )
        self._launch(
            _sparse_emit_faces_mask,
            self.slots,
            self.case_codes,
            self.cell_sizes,
            self.cell_prefix.local,
            self.cell_prefix.bases,
            self.edge_masks,
            self.edge_prefix.local,
            self.edge_prefix.bases,
            self.case_offsets,
            self.case_edges,
            self.edge_slots,
            view.neighbor_block,
            view.block_group,
            self.block_order,
            self.inv_block_order,
            use_order,
            reverse,
            self.status,
            self.rows,
            self.raw,
        )
        self._launch(
            _mark_batch_faces,
            self.cap,
            self.raw,
            self.mesh.vertices,
            self.raw_offsets,
            self.rows_count,
            self.rows,
            self.status,
            self.flags,
        )
        self._scan_counts(self.flags, self.prefix, self.cap)
        self._launch(
            _pack_batch_faces,
            self.cap,
            self.raw,
            self.flags,
            self.prefix.local,
            self.prefix.bases,
            self.mesh.indices,
        )
        self._launch(
            _kept_offsets,
            self.rows_count + 1,
            self.raw_offsets,
            self.flags,
            self.prefix.local,
            self.prefix.bases,
            self.rows_count,
            self.cap,
            self.status,
            self.kept_offsets,
        )

    def publish(self) -> SurfaceMeshBatch:
        self._launch(
            _publish_ranges,
            self.rows_count,
            self.vertex_offsets,
            self.kept_offsets,
            self.rows,
            self.status,
            self.vertex_ranges,
            self.triangle_ranges,
        )
        return self.mesh


class SparseMarchingCubes:
    """Indexed Marching Cubes over single-resolution 8x8x8 dynamic ek.BlockField."""

    def __init__(self, *, triangle_capacity: int | None = None) -> None:
        """Initialize the sparse Marching Cubes extractor with an optional fixed triangle capacity."""
        if triangle_capacity is not None and (type(triangle_capacity) is not int or triangle_capacity <= 0):
            raise ValueError("triangle_capacity must be a positive integer or None")
        self._fixed_triangle_capacity = triangle_capacity
        self._device: str | None = None
        self._batch: _SparseBatchMC | None = None
        self._single: _SparseBatchMC | None = None
        self._single_rows: ek.EkArray | None = None
        self._empty_v = self._empty_i = self._empty_n = None

    def _ensure_device(self, device: str) -> None:
        if self._device is not None:
            if self._device != device:
                raise ValueError("use a new SparseMarchingCubes instance to change device")
            return
        self._device = device
        self._single_rows = ek.zeros((1,), dtype=ek.int32, device=device)
        self._empty_v = ek.empty((0,), dtype=ek.vec3, device=device)
        self._empty_i = ek.empty((0,), dtype=ek.vec3i, device=device)
        self._empty_n = ek.empty((0,), dtype=ek.vec3, device=device)

    def _extract_device_batch(
        self,
        field: ek.BlockField,
        gradients: ek.BlockField | None,
        level: float,
        inside: Literal["high", "low"],
        rows_count: int,
        row_status: ek.EkArray | None = None,
        upstream_error: ek.EkArray | None = None,
    ) -> _SparseBatchMC:
        topo = field.topology
        device = topo.device
        self._ensure_device(device)
        has_grad = gradients is not None
        if self._batch is None:
            self._batch = _SparseBatchMC(
                topo.capacity,
                rows_count,
                has_grad,
                self._fixed_triangle_capacity,
                device,
                row_status,
            )
        elif (
            self._batch.pool_capacity != topo.capacity
            or self._batch.rows_count != rows_count
            or self._batch.has_grad != has_grad
            or self._batch._upstream_rows is not row_status
        ):
            raise ValueError("sparse batch layout changed; use a new SparseMarchingCubes instance")
        self._batch.submit(field, gradients, level, inside, upstream_error=upstream_error)
        return self._batch

    def extract(
        self,
        field: ek.BlockField,
        *,
        level: float,
        inside: Literal["high", "low"] = "high",
        gradients: ek.BlockField | None = None,
        active_blocks: int | None = None,
        upstream_error: ek.EkArray | None = None,
        preserve_topology: bool = False,
    ) -> SurfaceMesh:
        """Extract an indexed mesh, optionally retaining thin MC faces that seal volume boundaries."""
        del active_blocks
        if inside not in ("high", "low"):
            raise ValueError("inside must be 'high' or 'low'")
        topo = field.topology
        if not topo.is_dynamic:
            raise ValueError("SparseMarchingCubes requires a dynamic BlockTopology")
        bsize = tuple(int(v) for v in topo.block_size)
        if bsize != (_BLOCK_DIM, _BLOCK_DIM, _BLOCK_DIM):
            raise ValueError(f"SparseMarchingCubes requires block_size=(8, 8, 8), got {bsize}")
        device = topo.device
        self._ensure_device(device)
        has_grad = gradients is not None
        if self._single is None:
            self._single = _SparseBatchMC(
                topo.capacity,
                1,
                has_grad,
                self._fixed_triangle_capacity,
                device,
                self._single_rows,
            )
        self._single_rows.memset_zero()
        self._single.submit(field, gradients, float(level), inside, upstream_error=upstream_error)
        overflow, v_count, t_raw, t_count = self._single.status.to_list()
        row_code = self._single_rows.to_list()[0]
        if row_code == 3:
            raise FloatingPointError("sparse field contains non-finite values or gradients")
        if overflow:
            if upstream_error is not None and upstream_error.to_list()[0]:
                raise ValueError("invalid surface particle position, activity, or volume")
            if topo.view().any_overflow.to_list()[0]:
                raise BufferError(f"sparse block pool capacity ({topo.capacity}) exceeded; increase max_blocks")
            if self._fixed_triangle_capacity is not None and t_raw > self._fixed_triangle_capacity:
                raise BufferError(
                    f"triangle capacity exceeded: required={t_raw}, capacity={self._fixed_triangle_capacity}"
                )
            # Dynamic resize when triangle_capacity was auto-sized below peak
            self._single._reserve(max(1, t_raw + (t_raw + 3) // 4))
            self._single_rows.memset_zero()
            self._single.submit(field, gradients, float(level), inside, upstream_error=upstream_error)
            overflow, v_count, t_raw, t_count = self._single.status.to_list()
            if overflow:
                raise BufferError(f"surface requires {v_count} vertices and {t_raw} triangles")
        # Removing even subpixel slivers can open a volume boundary. Both spans share vertex IDs.
        indices = self._single.raw if preserve_topology else self._single.mesh.indices
        t_count = t_raw if preserve_topology else t_count
        if v_count == 0 or t_count == 0:
            return SurfaceMesh(
                vertices=self._empty_v,
                indices=self._empty_i,
                normals=self._empty_n if has_grad else None,
            )
        mesh = self._single.mesh
        return SurfaceMesh(
            vertices=mesh.vertices[:v_count],
            indices=indices[:t_count],
            normals=mesh.normals[:v_count] if has_grad else None,
        )
