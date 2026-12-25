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

"""Reconstruct a surface directly from a snapshot of particles."""

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import ektro as ek

from .marching_cubes import (
    _I32_MAX,
    MarchingCubes,
    SurfaceMesh,
    SurfaceMeshBatch,
    _field_layout,
    _find_row,
    _finite_float,
    _finite_vec,
    _node_position,
    _require_buffer,
    _reset_rows,
)
from .sparse_marching_cubes import (
    _BLOCK_DIM,
    _BLOCK_SLOTS,
    SparseMarchingCubes,
    _sparse_node_pos,
)

__all__ = ["ParticleSurface"]

_MAX_HASH_CELLS = 8_000_000


@ek.cls
@dataclass(slots=True)
class _Particles:
    positions: ek.array[ek.vec3]
    volumes: ek.array[ek.float32]
    active: ek.array[ek.int32]
    volume_scalar: ek.float32
    has_volumes: ek.int32
    has_mask: ek.int32


@ek.cls
@dataclass(slots=True)
class _Grid:
    ids: ek.array[ek.int32]
    starts: ek.array[ek.int32]
    ends: ek.array[ek.int32]
    lower: ek.vec3
    shape: ek.vec3i
    cell_size: ek.float32
    support: ek.float32


@ek.cls
@dataclass(slots=True)
class _Sampling:
    origin: ek.vec3
    shape: ek.vec3i
    spacing: ek.vec3
    coefficient: ek.float32
    cubic: ek.int32


@ek.func
def _volume(
    volumes: ek.array[ek.float32],
    has_volumes: ek.int32,
    scalar: ek.float32,
    i: ek.int32,
) -> ek.float32:
    if has_volumes != 0:
        return volumes[i]
    return scalar


@ek.func
def _active(mask: ek.array[ek.int32], has_mask: ek.int32, i: ek.int32) -> bool:
    if has_mask != 0:
        return mask[i] == 1
    return True


@ek.func
def _query_cell(query: ek.vec3, lower: ek.vec3, support: ek.float32) -> ek.vec3i:
    pos = (query - lower) / support
    return ek.vec3i(ek.int32(ek.math.floor(pos[0])), ek.int32(ek.math.floor(pos[1])), ek.int32(ek.math.floor(pos[2])))


@ek.func
def _candidate_cell(
    shape: ek.vec3i,
    base: ek.vec3i,
    stencil: ek.int32,
) -> ek.int32:
    x = base[0] + stencil % 3 - 1
    y = base[1] + stencil // 3 % 3 - 1
    z = base[2] + stencil // 9 - 1
    if x < 0 or y < 0 or z < 0 or x >= shape[0] or y >= shape[1] or z >= shape[2]:
        return -1
    return x + shape[0] * (y + shape[1] * z)


@ek.func
def _kernel_weight(r2: ek.float32, cubic: ek.int32) -> ek.float32:
    if cubic == 0:
        q = 1.0 - r2
        return q * q * q
    s = ek.math.sqrt(r2)
    if s <= 0.5:
        return 1.0 - 6.0 * s * s + 6.0 * s * s * s
    q = 1.0 - s
    return 2.0 * q * q * q


@ek.func
def _kernel_gradient(
    r: ek.vec3,
    r2: ek.float32,
    cubic: ek.int32,
) -> ek.vec3:
    if cubic == 0:
        q = 1.0 - r2
        return r * (-6.0 * q * q)
    s = ek.math.sqrt(r2)
    if s <= 0.5:
        return r * (6.0 * (3.0 * s - 2.0))
    q = 1.0 - s
    return r * (-6.0 * q * q / s)


@ek.kernel
def _validate_particles(
    p: _Particles,
    minimum: ek.vec3,
    maximum: ek.vec3,
    error: ek.array[ek.int32],
):
    i = ek.tid()
    x = p.positions[i]
    valid = _finite_vec(x)
    if p.has_mask != 0:
        flag = p.active[i]
        valid = valid and (flag == 0 or flag == 1)
    if _active(p.active, p.has_mask, i):
        value = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
        valid = valid and ek.math.isfinite(value) and value > 0.0
        for axis in range(3):
            valid = valid and minimum[axis] <= x[axis] and x[axis] <= maximum[axis]
    if not valid:
        ek.intrinsic.atomic_max(error, 0, 1)


@ek.kernel
def _validate_and_mask_particles(
    p: _Particles,
    minimum: ek.vec3,
    maximum: ek.vec3,
    ignore_oob: ek.int32,
    out_active: ek.array[ek.int32],
    out_query_pos: ek.array[ek.vec3],
    error: ek.array[ek.int32],
):
    i = ek.tid()
    x = p.positions[i]
    valid = _finite_vec(x)
    if p.has_mask != 0:
        flag = p.active[i]
        valid = valid and (flag == 0 or flag == 1)
    is_active = _active(p.active, p.has_mask, i)
    in_bounds = True
    if is_active:
        value = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
        valid = valid and ek.math.isfinite(value) and value > 0.0
        for axis in range(3):
            if x[axis] < minimum[axis] or x[axis] > maximum[axis]:
                in_bounds = False
        if not in_bounds and ignore_oob == 0:
            valid = False
    if not valid:
        ek.intrinsic.atomic_max(error, 0, 1)
        out_active[i] = 0
        out_query_pos[i] = minimum
        return
    if is_active and in_bounds:
        out_active[i] = 1
        out_query_pos[i] = x
    else:
        out_active[i] = 0
        out_query_pos[i] = minimum


@ek.kernel
def _filter_sparse_particles(
    p: _Particles,
    grid: _Grid,
    min_neighbors: ek.int32,
    fade_neighbors: ek.int32,
    filtered_active: ek.array[ek.int32],
    sparse_scale: ek.array[ek.float32],
    filtered_volumes: ek.array[ek.float32],
):
    i = ek.tid()
    if not _active(p.active, p.has_mask, i):
        filtered_active[i] = 0
        sparse_scale[i] = 0.0
        filtered_volumes[i] = 0.0
        return
    x = p.positions[i]
    base = _query_cell(x, grid.lower, grid.cell_size)
    limit = min_neighbors + fade_neighbors
    count = 0
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for slot in range(grid.starts[cell], grid.ends[cell]):
            j = grid.ids[slot]
            if j == i or not _active(p.active, p.has_mask, j):
                continue
            r = (x - p.positions[j]) / grid.support
            if ek.math.dot(r, r) < 1.0:
                count += 1
                if count >= limit:
                    filtered_active[i] = 1
                    sparse_scale[i] = 1.0
                    filtered_volumes[i] = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
                    return
    if fade_neighbors <= 0:
        if count >= min_neighbors:
            filtered_active[i] = 1
            sparse_scale[i] = 1.0
            filtered_volumes[i] = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
        else:
            filtered_active[i] = 0
            sparse_scale[i] = 0.0
            filtered_volumes[i] = 0.0
        return
    if count <= min_neighbors:
        filtered_active[i] = 0
        sparse_scale[i] = 0.0
        filtered_volumes[i] = 0.0
        return
    t = ek.float32(count - min_neighbors) / ek.float32(fade_neighbors)
    scale = t * t * (3.0 - 2.0 * t)
    filtered_active[i] = 1
    sparse_scale[i] = scale
    filtered_volumes[i] = _volume(p.volumes, p.has_volumes, p.volume_scalar, i) * scale


@ek.kernel
def _apply_sparse_scale(values: ek.array[ek.float32], scale: ek.array[ek.float32]):
    i = ek.tid()
    values[i] = values[i] * scale[i]


@ek.kernel
def _particle_statistics_and_filter(
    p: _Particles,
    grid: _Grid,
    coefficient: ek.float32,
    min_neighbors: ek.int32,
    fade_neighbors: ek.int32,
    filtered_active: ek.array[ek.int32],
    veff: ek.array[ek.float32],
    weights: ek.array[ek.float32],
    error: ek.array[ek.int32],
):
    i = ek.tid()
    veff[i] = 0.0
    weights[i] = 0.0
    if not _active(p.active, p.has_mask, i):
        filtered_active[i] = 0
        return
    x = p.positions[i]
    density = 0.0
    neighbors = 0.0
    nb_count = 0
    base = _query_cell(x, grid.lower, grid.cell_size)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for slot in range(grid.starts[cell], grid.ends[cell]):
            j = grid.ids[slot]
            r = (x - p.positions[j]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0 or not _active(p.active, p.has_mask, j):
                continue
            density += _volume(p.volumes, p.has_volumes, p.volume_scalar, j) * coefficient * _kernel_weight(r2, 1)
            if i != j:
                neighbors += 1.0 - r2
                nb_count += 1
    scale = ek.float32(1.0)
    if fade_neighbors <= 0:
        if nb_count < min_neighbors:
            filtered_active[i] = 0
            return
    else:
        if nb_count <= min_neighbors:
            filtered_active[i] = 0
            return
        if nb_count < min_neighbors + fade_neighbors:
            t = ek.float32(nb_count - min_neighbors) / ek.float32(fade_neighbors)
            scale = t * t * (3.0 - 2.0 * t)
    if not ek.math.isfinite(density) or density <= 0.0:
        ek.intrinsic.atomic_max(error, 0, 1)
        filtered_active[i] = 0
        return
    effective = _volume(p.volumes, p.has_volumes, p.volume_scalar, i) / density
    if not ek.math.isfinite(effective) or effective <= 0.0:
        ek.intrinsic.atomic_max(error, 0, 1)
        filtered_active[i] = 0
        return
    filtered_active[i] = 1
    veff[i] = effective * scale
    weights[i] = neighbors


@ek.kernel
def _particle_statistics(
    p: _Particles,
    grid: _Grid,
    coefficient: ek.float32,
    veff: ek.array[ek.float32],
    weights: ek.array[ek.float32],
    error: ek.array[ek.int32],
):
    i = ek.tid()
    veff[i] = 0.0
    weights[i] = 0.0
    if not _active(p.active, p.has_mask, i):
        return
    x = p.positions[i]
    density = 0.0
    neighbors = 0.0
    base = _query_cell(x, grid.lower, grid.cell_size)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for slot in range(grid.starts[cell], grid.ends[cell]):
            j = grid.ids[slot]
            r = (x - p.positions[j]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0 or not _active(p.active, p.has_mask, j):
                continue
            density += _volume(p.volumes, p.has_volumes, p.volume_scalar, j) * coefficient * _kernel_weight(r2, 1)
            if i != j:
                neighbors += 1.0 - r2
    if not ek.math.isfinite(density) or density <= 0.0:
        ek.intrinsic.atomic_max(error, 0, 1)
        return
    effective = _volume(p.volumes, p.has_volumes, p.volume_scalar, i) / density
    if not ek.math.isfinite(effective) or effective <= 0.0:
        ek.intrinsic.atomic_max(error, 0, 1)
        return
    veff[i] = effective
    weights[i] = neighbors


@ek.kernel
def _sample_field(
    p: _Particles,
    grid: _Grid,
    sampling: _Sampling,
    veff: ek.array[ek.float32],
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
    error: ek.array[ek.int32],
):
    node = ek.tid()
    x = _node_position(node, sampling.shape, sampling.origin, sampling.spacing)
    value = 0.0
    gradient = ek.vec3(0.0, 0.0, 0.0)
    base = _query_cell(x, grid.lower, grid.cell_size)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for slot in range(grid.starts[cell], grid.ends[cell]):
            i = grid.ids[slot]
            r = (x - p.positions[i]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0 or not _active(p.active, p.has_mask, i):
                continue
            v = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
            if sampling.cubic != 0:
                v = veff[i]
            scaled_volume = v * sampling.coefficient
            value += scaled_volume * _kernel_weight(r2, sampling.cubic)
            gradient += _kernel_gradient(r, r2, sampling.cubic) * scaled_volume / grid.support
    values[node] = value
    gradients[node] = gradient
    if not ek.math.isfinite(value) or not _finite_vec(gradient):
        ek.intrinsic.atomic_max(error, 0, 1)


@ek.kernel
def _activate_particle_blocks(
    p: _Particles,
    hash_keys: ek.array[ek.uint64],
    hash_slots: ek.array[ek.int32],
    active_count: ek.array[ek.int32],
    group_active_count: ek.array[ek.int32],
    overflow: ek.array[ek.int32],
    any_overflow: ek.array[ek.int32],
    block_group: ek.array[ek.int32],
    block_coord: ek.array[ek.vec3i],
    block_hash_pos: ek.array[ek.int32],
    hash_mask: ek.int32,
    capacity: ek.int32,
    max_blocks_per_group: ek.int32,
    origin: ek.vec3,
    voxel_size: ek.vec3,
    pad: ek.float32,
):
    i = ek.tid()
    if not _active(p.active, p.has_mask, i):
        return
    x = p.positions[i]
    bsx = voxel_size[0] * ek.float32(_BLOCK_DIM)
    bsy = voxel_size[1] * ek.float32(_BLOCK_DIM)
    bsz = voxel_size[2] * ek.float32(_BLOCK_DIM)
    bx0 = ek.int32(ek.math.floor((x[0] - pad - origin[0]) / bsx))
    by0 = ek.int32(ek.math.floor((x[1] - pad - origin[1]) / bsy))
    bz0 = ek.int32(ek.math.floor((x[2] - pad - origin[2]) / bsz))
    bx1 = ek.int32(ek.math.floor((x[0] + pad - origin[0]) / bsx))
    by1 = ek.int32(ek.math.floor((x[1] + pad - origin[1]) / bsy))
    bz1 = ek.int32(ek.math.floor((x[2] + pad - origin[2]) / bsz))
    for bz in range(bz0, bz1 + 1):
        for by in range(by0, by1 + 1):
            for bx in range(bx0, bx1 + 1):
                ek.dynamic_activate_block(
                    hash_keys,
                    hash_slots,
                    active_count,
                    group_active_count,
                    overflow,
                    any_overflow,
                    block_group,
                    block_coord,
                    block_hash_pos,
                    hash_mask,
                    capacity,
                    max_blocks_per_group,
                    ek.int32(0),
                    bx,
                    by,
                    bz,
                )


@ek.kernel
def _sample_sparse_field(
    p: _Particles,
    grid: _Grid,
    block_coord: ek.array[ek.vec3i],
    origin: ek.vec3,
    voxel_size: ek.vec3,
    coefficient: ek.float32,
    cubic: ek.int32,
    veff: ek.array[ek.float32],
    active_blocks: ek.int32,
    values: ek.array[ek.float32, 2],
    gradients: ek.array[ek.vec3, 2],
    error: ek.array[ek.int32],
):
    tid = ek.tid()
    b = tid // _BLOCK_SLOTS
    slot = tid % _BLOCK_SLOTS
    if b >= active_blocks:
        return
    x = _sparse_node_pos(block_coord[b], slot, origin, voxel_size)
    value = 0.0
    gradient = ek.vec3(0.0, 0.0, 0.0)
    base = _query_cell(x, grid.lower, grid.cell_size)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for s in range(grid.starts[cell], grid.ends[cell]):
            i = grid.ids[s]
            r = (x - p.positions[i]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0 or not _active(p.active, p.has_mask, i):
                continue
            v = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
            if cubic != 0:
                v = veff[i]
            scaled_volume = v * coefficient
            value += scaled_volume * _kernel_weight(r2, cubic)
            gradient += _kernel_gradient(r, r2, cubic) * scaled_volume / grid.support
    values[b, slot] = value
    gradients[b, slot] = gradient
    if not ek.math.isfinite(value) or not _finite_vec(gradient):
        ek.intrinsic.atomic_max(error, 0, 1)


@ek.kernel
def _smooth_sparse_field_3d(
    src: ek.array[ek.float32, 2],
    dst: ek.array[ek.float32, 2],
    neighbor_block: ek.array[ek.int32, 2],
    active_blocks: ek.int32,
):
    tid = ek.tid()
    b = tid // _BLOCK_SLOTS
    if b >= active_blocks:
        return
    # Local stencil coordinates must reach -1 on the low face of a block.
    slot = ek.int32(tid % _BLOCK_SLOTS)
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    acc = 0.5 * src[b, slot]
    # 6 face neighbors with weight 1/12 each
    for axis in range(3):
        for side in range(2):
            delta = 1
            if side == 0:
                delta = -1
            nx = lx
            ny = ly
            nz = lz
            if axis == 0:
                nx = lx + delta
            elif axis == 1:
                ny = ly + delta
            else:
                nz = lz + delta
            bx = 0
            if nx < 0:
                bx = -1
            elif nx >= _BLOCK_DIM:
                bx = 1
            by = 0
            if ny < 0:
                by = -1
            elif ny >= _BLOCK_DIM:
                by = 1
            bz = 0
            if nz < 0:
                bz = -1
            elif nz >= _BLOCK_DIM:
                bz = 1
            nb_dir = (bx + 1) + 3 * (by + 1) + 9 * (bz + 1)
            nb_b = neighbor_block[b, nb_dir]
            if nb_b >= 0:
                nb_slot = (nx & 7) + _BLOCK_DIM * ((ny & 7) + _BLOCK_DIM * (nz & 7))
                acc += (1.0 / 12.0) * src[nb_b, nb_slot]
    dst[b, slot] = acc


@ek.kernel
def _sample_sparse_field_dev(
    p: _Particles,
    grid: _Grid,
    block_coord: ek.array[ek.vec3i],
    origin: ek.vec3,
    voxel_size: ek.vec3,
    coefficient: ek.float32,
    cubic: ek.int32,
    veff: ek.array[ek.float32],
    active_count: ek.array[ek.int32],
    values: ek.array[ek.float32, 2],
    gradients: ek.array[ek.vec3, 2],
    error: ek.array[ek.int32],
):
    tid = ek.tid()
    b = tid // _BLOCK_SLOTS
    if b >= active_count[0]:
        return
    slot = tid % _BLOCK_SLOTS
    x = _sparse_node_pos(block_coord[b], slot, origin, voxel_size)
    value = 0.0
    gradient = ek.vec3(0.0, 0.0, 0.0)
    base = _query_cell(x, grid.lower, grid.cell_size)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for s in range(grid.starts[cell], grid.ends[cell]):
            i = grid.ids[s]
            r = (x - p.positions[i]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0 or not _active(p.active, p.has_mask, i):
                continue
            v = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
            if cubic != 0:
                v = veff[i]
            scaled_volume = v * coefficient
            value += scaled_volume * _kernel_weight(r2, cubic)
            gradient += _kernel_gradient(r, r2, cubic) * scaled_volume / grid.support
    values[b, slot] = value
    gradients[b, slot] = gradient
    if not ek.math.isfinite(value) or not _finite_vec(gradient):
        ek.intrinsic.atomic_max(error, 0, 1)


@ek.kernel
def _smooth_sparse_field_3d_dev(
    src: ek.array[ek.float32, 2],
    dst: ek.array[ek.float32, 2],
    neighbor_block: ek.array[ek.int32, 2],
    active_count: ek.array[ek.int32],
):
    tid = ek.tid()
    b = tid // _BLOCK_SLOTS
    if b >= active_count[0]:
        return
    # Local stencil coordinates must reach -1 on the low face of a block.
    slot = ek.int32(tid % _BLOCK_SLOTS)
    lx = slot & 7
    ly = (slot >> 3) & 7
    lz = slot >> 6
    acc = 0.5 * src[b, slot]
    for axis in range(3):
        for side in range(2):
            delta = 1
            if side == 0:
                delta = -1
            nx = lx
            ny = ly
            nz = lz
            if axis == 0:
                nx = lx + delta
            elif axis == 1:
                ny = ly + delta
            else:
                nz = lz + delta
            bx = 0
            if nx < 0:
                bx = -1
            elif nx >= _BLOCK_DIM:
                bx = 1
            by = 0
            if ny < 0:
                by = -1
            elif ny >= _BLOCK_DIM:
                by = 1
            bz = 0
            if nz < 0:
                bz = -1
            elif nz >= _BLOCK_DIM:
                bz = 1
            nb_dir = (bx + 1) + 3 * (by + 1) + 9 * (bz + 1)
            nb_b = neighbor_block[b, nb_dir]
            if nb_b >= 0:
                nb_slot = (nx & 7) + _BLOCK_DIM * ((ny & 7) + _BLOCK_DIM * (nz & 7))
                acc += (1.0 / 12.0) * src[nb_b, nb_slot]
    dst[b, slot] = acc


@ek.kernel
def _emit_incidence(
    triangles: ek.array[ek.vec3i],
    keys: ek.array[ek.uint64],
    faces: ek.array[ek.int32],
):
    t = ek.tid()
    tri = triangles[t]
    for corner in range(3):
        src = ek.uint64(tri[corner]) << ek.uint64(32)
        for other in range(2):
            slot = 6 * t + 2 * corner + other
            keys[slot] = src | ek.uint64(tri[(corner + other + 1) % 3])
            faces[slot] = t


@ek.kernel
def _row_offsets(
    keys: ek.array[ek.uint64],
    incidence_count: ek.int32,
    offsets: ek.array[ek.int32],
):
    vertex = ek.tid()
    key = ek.uint64(vertex) << ek.uint64(32)
    left = 0
    right = incidence_count
    while left < right:
        mid = left + (right - left) // 2
        if keys[mid] < key:
            left = mid + 1
        else:
            right = mid
    offsets[vertex] = left


@ek.kernel
def _vertex_weights(
    p: _Particles,
    grid: _Grid,
    coefficient: ek.float32,
    veff: ek.array[ek.float32],
    neighbor_weight: ek.array[ek.float32],
    vertices: ek.array[ek.vec3],
    weights: ek.array[ek.float32],
    error: ek.array[ek.int32],
):
    v = ek.tid()
    x = vertices[v]
    numerator = 0.0
    denominator = 0.0
    base = _query_cell(x, grid.lower, grid.cell_size)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0 or grid.starts[cell] < 0:
            continue
        for slot in range(grid.starts[cell], grid.ends[cell]):
            j = grid.ids[slot]
            r = (x - p.positions[j]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0 or not _active(p.active, p.has_mask, j):
                continue
            a = veff[j] * coefficient * _kernel_weight(r2, 1)
            numerator += a * neighbor_weight[j]
            denominator += a
    weights[v] = 0.0
    if not ek.math.isfinite(numerator) or not ek.math.isfinite(denominator):
        ek.intrinsic.atomic_max(error, 0, 1)
    elif denominator > 0.0:
        t = ek.math.clamp((numerator / denominator) / 13.0, 0.0, 1.0)
        weights[v] = t * t * t * (t * (6.0 * t - 15.0) + 10.0)


@ek.kernel
def _jacobi_positions(
    keys: ek.array[ek.uint64],
    offsets: ek.array[ek.int32],
    weights: ek.array[ek.float32],
    src: ek.array[ek.vec3],
    dst: ek.array[ek.vec3],
    error: ek.array[ek.int32],
):
    v = ek.tid()
    total = ek.vec3(0.0, 0.0, 0.0)
    previous = -1
    count = 0
    for slot in range(offsets[v], offsets[v + 1]):
        other = ek.int32(keys[slot] & ek.uint64(4294967295))
        if other != previous:
            total += src[other]
            previous = other
            count += 1
    value = src[v]
    if count > 0 and weights[v] > 0.0:
        weight = weights[v]
        value = (1.0 - weight) * value + (total / ek.float32(count)) * weight
    if not _finite_vec(value):
        ek.intrinsic.atomic_max(error, 0, 1)
    dst[v] = value


@ek.kernel
def _face_normals(
    vertices: ek.array[ek.vec3],
    indices: ek.array[ek.vec3i],
    areas: ek.array[ek.vec3],
    error: ek.array[ek.int32],
):
    t = ek.tid()
    tri = indices[t]
    a = vertices[tri[0]]
    normal = ek.math.cross(vertices[tri[1]] - a, vertices[tri[2]] - a)
    area2 = ek.math.dot(normal, normal)
    if not ek.math.isfinite(area2) or area2 <= 1.0e-24:
        ek.intrinsic.atomic_max(error, 0, 1)
    areas[t] = normal


@ek.kernel
def _vertex_normals(
    faces: ek.array[ek.int32],
    offsets: ek.array[ek.int32],
    areas: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    error: ek.array[ek.int32],
):
    v = ek.tid()
    total = ek.vec3(0.0, 0.0, 0.0)
    # Two records per incident face, so the common factor cancels in normalization.
    for slot in range(offsets[v], offsets[v + 1]):
        total += areas[faces[slot]]
    length = ek.math.length(total)
    if not ek.math.isfinite(length):
        ek.intrinsic.atomic_max(error, 0, 1)
    elif length > 1.0e-20:
        normals[v] = total / length


@ek.kernel
def _jacobi_normals(
    keys: ek.array[ek.uint64],
    offsets: ek.array[ek.int32],
    src: ek.array[ek.vec3],
    dst: ek.array[ek.vec3],
    error: ek.array[ek.int32],
):
    v = ek.tid()
    total = ek.vec3(0.0, 0.0, 0.0)
    previous = -1
    for slot in range(offsets[v], offsets[v + 1]):
        other = ek.int32(keys[slot] & ek.uint64(4294967295))
        if other != previous:
            total += src[other]
            previous = other
    length = ek.math.length(total)
    dst[v] = src[v]
    if not ek.math.isfinite(length):
        ek.intrinsic.atomic_max(error, 0, 1)
    elif length > 1.0e-20:
        dst[v] = total / length


@ek.cls
@dataclass(slots=True)
class _Bins:
    starts: ek.array[ek.uint32]
    counts: ek.array[ek.uint32]
    ids: ek.array[ek.int32]
    lower: ek.vec3
    shape: ek.vec3i
    cell_size: ek.float32
    support: ek.float32
    stride: ek.int32


@ek.func
def _slot_row(slot: ek.int32, width: ek.int32, slot_rows: ek.array[ek.int32]) -> ek.int32:
    if width < 0:
        return slot_rows[slot]
    return slot // width


@ek.kernel
def _build_slot_rows(offsets: ek.array[ek.int32], rows: ek.int32, output: ek.array[ek.int32]):
    i = ek.tid()
    output[i] = _find_row(offsets, rows, i)


@ek.kernel
def _bin_sparse_particles(
    p: _Particles,
    grid: _Bins,
    width: ek.int32,
    slot_rows: ek.array[ek.int32],
    minimum: ek.vec3,
    maximum: ek.vec3,
    ignore_oob: ek.int32,
    rows: ek.array[ek.int32],
    ids: ek.array[ek.int32],
):
    i = ek.tid()
    row = _slot_row(i, width, slot_rows)
    ids[i] = -1
    if rows[row] != 0:
        return
    if p.has_mask != 0:
        flag = p.active[i]
        if flag != 0 and flag != 1:
            ek.intrinsic.atomic_max(rows, row, 2)
            return
    if not _active(p.active, p.has_mask, i):
        return
    x = p.positions[i]
    v = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
    if not (_finite_vec(x) and ek.math.isfinite(v) and v > 0.0):
        ek.intrinsic.atomic_max(rows, row, 2)
        return
    in_bounds = True
    for axis in range(3):
        if x[axis] < minimum[axis] or x[axis] > maximum[axis]:
            in_bounds = False
    if not in_bounds:
        if ignore_oob == 0:
            ek.intrinsic.atomic_max(rows, row, 2)
        return
    cell = _candidate_cell(grid.shape, _query_cell(x, grid.lower, grid.cell_size), 13)
    if cell < 0:
        if ignore_oob == 0:
            ek.intrinsic.atomic_max(rows, row, 2)
        return
    index = row * grid.stride + cell
    ids[i] = index
    ek.intrinsic.atomic_add(grid.counts, index, ek.uint32(1))


@ek.kernel
def _sparse_batch_statistics_and_filter(
    grid: _Bins,
    masks: ek.array[ek.uint32],
    last_bin: ek.int32,
    positions: ek.array[ek.vec3],
    volumes: ek.array[ek.float32],
    has_volumes: ek.int32,
    volume_scalar: ek.float32,
    coefficient: ek.float32,
    cubic: ek.int32,
    min_neighbors: ek.int32,
    fade_neighbors: ek.int32,
    rows: ek.array[ek.int32],
    filtered_active: ek.array[ek.int32],
    strength: ek.array[ek.float32],
    weights: ek.array[ek.float32],
    has_weights: ek.int32,
):
    i = ek.tid()
    if i >= ek.int32(grid.starts[last_bin] + grid.counts[last_bin]):
        filtered_active[i] = 0
        strength[i] = 0.0
        if has_weights != 0:
            weights[i] = 0.0
        return
    center = grid.ids[i]
    row = center // grid.stride
    if rows[row] != 0:
        filtered_active[i] = 0
        strength[i] = 0.0
        if has_weights != 0:
            weights[i] = 0.0
        return
    x = positions[i]
    density = 0.0
    neighbors = 0.0
    nb_count = 0
    nx = grid.shape[0]
    ny = grid.shape[1]
    bits = masks[center]
    while bits != ek.uint32(0):
        stencil = ek.intrinsic.clz32(bits) - 5
        bits ^= ek.uint32(1) << ek.uint32(26 - stencil)
        bid = center + (stencil % 3 - 1) + nx * (stencil // 3 % 3 - 1 + ny * (stencil // 9 - 1))
        first = ek.int32(grid.starts[bid])
        last = first + ek.int32(grid.counts[bid])
        for slot in range(first, last):
            r = (x - positions[slot]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0:
                continue
            if cubic != 0:
                density += _volume(volumes, has_volumes, volume_scalar, slot) * coefficient * _kernel_weight(r2, 1)
            if i != slot:
                nb_count += 1
                if has_weights != 0:
                    neighbors += 1.0 - r2
    scale = ek.float32(1.0)
    use_filter = min_neighbors > 0 or fade_neighbors > 0
    if use_filter:
        if fade_neighbors <= 0:
            if nb_count < min_neighbors:
                filtered_active[i] = 0
                strength[i] = 0.0
                if has_weights != 0:
                    weights[i] = 0.0
                return
        else:
            if nb_count <= min_neighbors:
                filtered_active[i] = 0
                strength[i] = 0.0
                if has_weights != 0:
                    weights[i] = 0.0
                return
            if nb_count < min_neighbors + fade_neighbors:
                t = ek.float32(nb_count - min_neighbors) / ek.float32(fade_neighbors)
                scale = t * t * (3.0 - 2.0 * t)
    vol = _volume(volumes, has_volumes, volume_scalar, i)
    if cubic != 0:
        if not ek.math.isfinite(density) or density <= 0.0:
            ek.intrinsic.atomic_max(rows, row, 3)
            filtered_active[i] = 0
            strength[i] = 0.0
            return
        effective = vol / density
        if not ek.math.isfinite(effective) or effective <= 0.0:
            ek.intrinsic.atomic_max(rows, row, 3)
            filtered_active[i] = 0
            strength[i] = 0.0
            return
        strength[i] = effective * scale * coefficient
        if has_weights != 0:
            weights[i] = neighbors
    else:
        strength[i] = vol * scale * coefficient
    filtered_active[i] = 1


@ek.kernel
def _activate_sparse_batch_blocks(
    grid: _Bins,
    last_bin: ek.int32,
    positions: ek.array[ek.vec3],
    filtered_active: ek.array[ek.int32],
    rows: ek.array[ek.int32],
    hash_keys: ek.array[ek.uint64],
    hash_slots: ek.array[ek.int32],
    active_count: ek.array[ek.int32],
    group_active_count: ek.array[ek.int32],
    overflow: ek.array[ek.int32],
    any_overflow: ek.array[ek.int32],
    block_group: ek.array[ek.int32],
    block_coord: ek.array[ek.vec3i],
    block_hash_pos: ek.array[ek.int32],
    hash_mask: ek.int32,
    capacity: ek.int32,
    max_blocks_per_group: ek.int32,
    origin: ek.vec3,
    voxel_size: ek.vec3,
    pad: ek.float32,
):
    i = ek.tid()
    if i >= ek.int32(grid.starts[last_bin] + grid.counts[last_bin]):
        return
    if filtered_active[i] == 0:
        return
    row = grid.ids[i] // grid.stride
    if rows[row] != 0:
        return
    x = positions[i]
    bsx = voxel_size[0] * ek.float32(_BLOCK_DIM)
    bsy = voxel_size[1] * ek.float32(_BLOCK_DIM)
    bsz = voxel_size[2] * ek.float32(_BLOCK_DIM)
    bx0 = ek.int32(ek.math.floor((x[0] - pad - origin[0]) / bsx))
    by0 = ek.int32(ek.math.floor((x[1] - pad - origin[1]) / bsy))
    bz0 = ek.int32(ek.math.floor((x[2] - pad - origin[2]) / bsz))
    bx1 = ek.int32(ek.math.floor((x[0] + pad - origin[0]) / bsx))
    by1 = ek.int32(ek.math.floor((x[1] + pad - origin[1]) / bsy))
    bz1 = ek.int32(ek.math.floor((x[2] + pad - origin[2]) / bsz))
    for bz in range(bz0, bz1 + 1):
        for by in range(by0, by1 + 1):
            for bx in range(bx0, bx1 + 1):
                ek.dynamic_activate_block(
                    hash_keys,
                    hash_slots,
                    active_count,
                    group_active_count,
                    overflow,
                    any_overflow,
                    block_group,
                    block_coord,
                    block_hash_pos,
                    hash_mask,
                    capacity,
                    max_blocks_per_group,
                    row,
                    bx,
                    by,
                    bz,
                )


@ek.kernel
def _sample_sparse_field_batch(
    sorted_positions: ek.array[ek.vec3],
    grid: _Bins,
    masks: ek.array[ek.uint32],
    block_group: ek.array[ek.int32],
    block_coord: ek.array[ek.vec3i],
    active_count: ek.array[ek.int32],
    origin: ek.vec3,
    voxel_size: ek.vec3,
    inverse_support: ek.float32,
    cubic: ek.int32,
    rows: ek.array[ek.int32],
    strength: ek.array[ek.float32],
    values: ek.array[ek.float32, 2],
    gradients: ek.array[ek.vec3, 2],
):
    tid = ek.tid()
    b = tid // _BLOCK_SLOTS
    if b >= active_count[0]:
        return
    row = block_group[b]
    if rows[row] != 0:
        return
    slot = tid % _BLOCK_SLOTS
    x = _sparse_node_pos(block_coord[b], slot, origin, voxel_size)
    base = _query_cell(x, grid.lower, grid.cell_size)
    value = 0.0
    gradient = ek.vec3(0.0, 0.0, 0.0)
    row_base = row * grid.stride
    center = _candidate_cell(grid.shape, base, 13)
    bits = ek.uint32(134217727)
    if center >= 0:
        bits = masks[row_base + center]
    while bits != ek.uint32(0):
        stencil = ek.intrinsic.clz32(bits) - 5
        bits ^= ek.uint32(1) << ek.uint32(26 - stencil)
        cell = center + (stencil % 3 - 1) + grid.shape[0] * (stencil // 3 % 3 - 1 + grid.shape[1] * (stencil // 9 - 1))
        if center < 0:
            cell = _candidate_cell(grid.shape, base, stencil)
            if cell < 0:
                continue
        bid = row_base + cell
        first = ek.int32(grid.starts[bid])
        last = first + ek.int32(grid.counts[bid])
        for slot_i in range(first, last):
            r = (x - sorted_positions[slot_i]) * inverse_support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0:
                continue
            a = strength[slot_i]
            if cubic != 0:
                s = ek.math.sqrt(r2)
                w = 0.0
                slope = 0.0
                if s <= 0.5:
                    w = 1.0 - 6.0 * s * s + 6.0 * s * s * s
                    slope = 6.0 * (3.0 * s - 2.0)
                else:
                    q = 1.0 - s
                    w = 2.0 * q * q * q
                    slope = -6.0 * q * q / s
                value += a * w
                gradient += r * (a * slope)
            else:
                value += a * _kernel_weight(r2, 0)
                gradient += _kernel_gradient(r, r2, 0) * a
    gradients[b, slot] = gradient * inverse_support
    values[b, slot] = value
    if not ek.math.isfinite(value) or not _finite_vec(gradients[b, slot]):
        ek.intrinsic.atomic_max(rows, row, 3)


@ek.kernel
def _clear_bins(counts: ek.array[ek.uint32], cursor: ek.array[ek.uint32]):
    i = ek.tid()
    counts[i] = ek.uint32(0)
    cursor[i] = ek.uint32(0)


@ek.kernel
def _bin_particles(
    p: _Particles,
    grid: _Bins,
    width: ek.int32,
    slot_rows: ek.array[ek.int32],
    minimum: ek.vec3,
    maximum: ek.vec3,
    rows: ek.array[ek.int32],
    ids: ek.array[ek.int32],
):
    i = ek.tid()
    row = _slot_row(i, width, slot_rows)
    ids[i] = -1
    if rows[row] != 0:
        return
    if p.has_mask != 0:
        flag = p.active[i]
        if flag != 0 and flag != 1:
            ek.intrinsic.atomic_max(rows, row, 2)
    if not _active(p.active, p.has_mask, i):
        return
    x = p.positions[i]
    v = _volume(p.volumes, p.has_volumes, p.volume_scalar, i)
    valid = _finite_vec(x) and ek.math.isfinite(v) and v > 0.0
    for axis in range(3):
        valid = valid and minimum[axis] <= x[axis] and x[axis] <= maximum[axis]
    if not valid:
        ek.intrinsic.atomic_max(rows, row, 2)
        return
    cell = _candidate_cell(grid.shape, _query_cell(x, grid.lower, grid.cell_size), 13)
    if cell < 0:
        ek.intrinsic.atomic_max(rows, row, 2)
        return
    index = row * grid.stride + cell
    ids[i] = index
    ek.intrinsic.atomic_add(grid.counts, index, ek.uint32(1))


@ek.kernel
def _scatter_particles(
    bin_ids: ek.array[ek.int32],
    starts: ek.array[ek.uint32],
    cursor: ek.array[ek.uint32],
    sorted_ids: ek.array[ek.int32],
):
    i = ek.tid()
    bin_id = bin_ids[i]
    if bin_id < 0:
        return
    slot = starts[bin_id] + ek.intrinsic.atomic_add(cursor, bin_id, ek.uint32(1))
    sorted_ids[slot] = i


@ek.kernel
def _scatter_cubic_particles(
    p: _Particles,
    bin_ids: ek.array[ek.int32],
    starts: ek.array[ek.uint32],
    cursor: ek.array[ek.uint32],
    sorted_bins: ek.array[ek.int32],
    sorted_positions: ek.array[ek.vec3],
    sorted_volumes: ek.array[ek.float32],
):
    i = ek.tid()
    bin_id = bin_ids[i]
    if bin_id < 0:
        return
    slot = ek.int32(starts[bin_id] + ek.intrinsic.atomic_add(cursor, bin_id, ek.uint32(1)))
    sorted_bins[slot] = bin_id
    sorted_positions[slot] = p.positions[i]
    if p.has_volumes != 0:
        sorted_volumes[slot] = p.volumes[i]


@ek.kernel
def _statistics(
    grid: _Bins,
    masks: ek.array[ek.uint32],
    last_bin: ek.int32,
    positions: ek.array[ek.vec3],
    volumes: ek.array[ek.float32],
    has_volumes: ek.int32,
    volume_scalar: ek.float32,
    coefficient: ek.float32,
    rows: ek.array[ek.int32],
    strength: ek.array[ek.float32],
    weights: ek.array[ek.float32],
    has_weights: ek.int32,
):
    i = ek.tid()
    if i >= ek.int32(grid.starts[last_bin] + grid.counts[last_bin]):
        return
    center = grid.ids[i]
    row = center // grid.stride
    if rows[row] != 0:
        return
    x = positions[i]
    density = 0.0
    neighbors = 0.0
    nx = grid.shape[0]
    ny = grid.shape[1]
    bits = masks[center]
    while bits != ek.uint32(0):
        stencil = ek.intrinsic.clz32(bits) - 5
        bits ^= ek.uint32(1) << ek.uint32(26 - stencil)
        bid = center + (stencil % 3 - 1) + nx * (stencil // 3 % 3 - 1 + ny * (stencil // 9 - 1))
        first = ek.int32(grid.starts[bid])
        last = first + ek.int32(grid.counts[bid])
        for slot in range(first, last):
            r = (x - positions[slot]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0:
                continue
            density += _volume(volumes, has_volumes, volume_scalar, slot) * coefficient * _kernel_weight(r2, 1)
            if has_weights != 0 and i != slot:
                neighbors += 1.0 - r2
    if not ek.math.isfinite(density) or density <= 0.0:
        ek.intrinsic.atomic_max(rows, row, 3)
        return
    effective = _volume(volumes, has_volumes, volume_scalar, i) / density
    if not ek.math.isfinite(effective) or effective <= 0.0:
        ek.intrinsic.atomic_max(rows, row, 3)
        return
    strength[i] = effective * coefficient
    if has_weights != 0:
        weights[i] = neighbors


@ek.kernel
def _mark_sample_bins(
    counts: ek.array[ek.uint32],
    shape: ek.vec3i,
    stride: ek.int32,
    masks: ek.array[ek.uint32],
):
    i = ek.tid()
    local = i % stride
    row_base = i - local
    nx = shape[0]
    ny = shape[1]
    base = ek.vec3i(local % nx, local // nx % ny, local // (nx * ny))
    bits = ek.uint32(0)
    for stencil in range(27):
        cell = _candidate_cell(shape, base, stencil)
        if cell >= 0 and counts[row_base + cell] != ek.uint32(0):
            bits |= ek.uint32(1) << ek.uint32(26 - stencil)
    masks[i] = bits


@ek.kernel
def _sample_cubic(
    sorted_positions: ek.array[ek.vec3],
    grid: _Bins,
    masks: ek.array[ek.uint32],
    sampling: _Sampling,
    inverse_support: ek.float32,
    nodes: ek.int32,
    rows: ek.array[ek.int32],
    strength: ek.array[ek.float32],
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
):
    i = ek.tid()
    row = i // nodes
    if rows[row] != 0:
        return
    x = _node_position(i % nodes, sampling.shape, sampling.origin, sampling.spacing)
    base = _query_cell(x, grid.lower, grid.cell_size)
    value = 0.0
    gradient = ek.vec3(0.0, 0.0, 0.0)
    row_base = row * grid.stride
    center = _candidate_cell(grid.shape, base, 13)
    bits = ek.uint32(134217727)
    if center >= 0:
        bits = masks[row_base + center]
    while bits != ek.uint32(0):
        # Traverse stencil order so omitting empty bins does not reorder contributions.
        stencil = ek.intrinsic.clz32(bits) - 5
        bits ^= ek.uint32(1) << ek.uint32(26 - stencil)
        cell = center + (stencil % 3 - 1) + grid.shape[0] * (stencil // 3 % 3 - 1 + grid.shape[1] * (stencil // 9 - 1))
        if center < 0:
            cell = _candidate_cell(grid.shape, base, stencil)
            if cell < 0:
                continue
        bid = row_base + cell
        first = ek.int32(grid.starts[bid])
        last = first + ek.int32(grid.counts[bid])
        for slot in range(first, last):
            r = (x - sorted_positions[slot]) * inverse_support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0:
                continue
            s = ek.math.sqrt(r2)
            w = 0.0
            slope = 0.0
            if s <= 0.5:
                w = 1.0 - 6.0 * s * s + 6.0 * s * s * s
                slope = 6.0 * (3.0 * s - 2.0)
            else:
                q = 1.0 - s
                w = 2.0 * q * q * q
                slope = -6.0 * q * q / s
            a = strength[slot]
            value += a * w
            gradient += r * (a * slope)
    gradient = gradient * inverse_support
    values[i] = value
    gradients[i] = gradient
    if not ek.math.isfinite(value) or not _finite_vec(gradient):
        ek.intrinsic.atomic_max(rows, row, 3)


@ek.kernel
def _sample_poly6(
    p: _Particles,
    grid: _Bins,
    sampling: _Sampling,
    nodes: ek.int32,
    rows: ek.array[ek.int32],
    values: ek.array[ek.float32],
    gradients: ek.array[ek.vec3],
):
    i = ek.tid()
    row = i // nodes
    if rows[row] != 0:
        return
    x = _node_position(i % nodes, sampling.shape, sampling.origin, sampling.spacing)
    base = _query_cell(x, grid.lower, grid.cell_size)
    value = 0.0
    gradient = ek.vec3(0.0, 0.0, 0.0)
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0:
            continue
        bid = row * grid.stride + cell
        first = ek.int32(grid.starts[bid])
        last = first + ek.int32(grid.counts[bid])
        for slot in range(first, last):
            j = grid.ids[slot]
            r = (x - p.positions[j]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0:
                continue
            scaled = _volume(p.volumes, p.has_volumes, p.volume_scalar, j) * sampling.coefficient
            value += scaled * _kernel_weight(r2, 0)
            gradient += _kernel_gradient(r, r2, 0) * scaled / grid.support
    values[i] = value
    gradients[i] = gradient
    if not ek.math.isfinite(value) or not _finite_vec(gradient):
        ek.intrinsic.atomic_max(rows, row, 3)


@ek.kernel
def _emit_neighbors(
    triangles: ek.array[ek.vec3i],
    status: ek.array[ek.int32],
    keys: ek.array[ek.uint64],
    sort_values: ek.array[ek.int32],
):
    t = ek.tid()
    for i in range(6):
        keys[6 * t + i] = ek.uint64(18446744073709551615)
        sort_values[6 * t + i] = 0
    if status[0] != 0 or t >= status[3]:
        return
    ids = triangles[t]
    for i in range(3):
        for j in range(2):
            keys[6 * t + 2 * i + j] = (ek.uint64(ids[i]) << ek.uint64(32)) | ek.uint64(ids[(i + j + 1) % 3])


@ek.kernel
def _neighbor_rows(keys: ek.array[ek.uint64], length: ek.int32, offsets: ek.array[ek.int32]):
    v = ek.tid()
    key = ek.uint64(v) << ek.uint64(32)
    lo = 0
    hi = length
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    offsets[v] = lo


@ek.kernel
def _weights(
    sorted_positions: ek.array[ek.vec3],
    grid: _Bins,
    strength: ek.array[ek.float32],
    neighbor_weight: ek.array[ek.float32],
    vertex_offsets: ek.array[ek.int32],
    b: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    vertices: ek.array[ek.vec3],
    weights: ek.array[ek.float32],
):
    v = ek.tid()
    if status[0] != 0 or v >= status[1]:
        return
    row = _find_row(vertex_offsets, b, v)
    if rows[row] != 0:
        return
    x = vertices[v]
    base = _query_cell(x, grid.lower, grid.cell_size)
    numerator = 0.0
    denominator = 0.0
    for stencil in range(27):
        cell = _candidate_cell(grid.shape, base, stencil)
        if cell < 0:
            continue
        bid = row * grid.stride + cell
        first = ek.int32(grid.starts[bid])
        last = first + ek.int32(grid.counts[bid])
        for slot in range(first, last):
            r = (x - sorted_positions[slot]) / grid.support
            r2 = ek.math.dot(r, r)
            if r2 >= 1.0:
                continue
            a = strength[slot] * _kernel_weight(r2, 1)
            numerator += a * neighbor_weight[slot]
            denominator += a
    weights[v] = 0.0
    if not ek.math.isfinite(numerator) or not ek.math.isfinite(denominator):
        ek.intrinsic.atomic_max(rows, row, 3)
    elif denominator > 0.0:
        t = ek.math.clamp((numerator / denominator) / 13.0, 0.0, 1.0)
        weights[v] = t * t * t * (t * (6.0 * t - 15.0) + 10.0)


@ek.kernel
def _smooth_positions(
    keys: ek.array[ek.uint64],
    neighbors: ek.array[ek.int32],
    weights: ek.array[ek.float32],
    vertex_offsets: ek.array[ek.int32],
    b: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    src: ek.array[ek.vec3],
    dst: ek.array[ek.vec3],
):
    v = ek.tid()
    if status[0] != 0 or v >= status[1]:
        return
    row = _find_row(vertex_offsets, b, v)
    if rows[row] != 0:
        return
    total = ek.vec3(0.0, 0.0, 0.0)
    previous = -1
    count = 0
    for slot in range(neighbors[v], neighbors[v + 1]):
        other = ek.int32(keys[slot] & ek.uint64(4294967295))
        if other != previous:
            total += src[other]
            previous = other
            count += 1
    value = src[v]
    if count > 0 and weights[v] > 0.0:
        w = weights[v]
        value = (1.0 - w) * value + (total / ek.float32(count)) * w
    dst[v] = value
    if not _finite_vec(value):
        ek.intrinsic.atomic_max(rows, row, 3)


@ek.kernel
def _accumulate_normals(
    vertices: ek.array[ek.vec3],
    indices: ek.array[ek.vec3i],
    face_offsets: ek.array[ek.int32],
    b: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    sums: ek.array[ek.float32],
):
    t = ek.tid()
    if status[0] != 0 or t >= status[3]:
        return
    row = _find_row(face_offsets, b, t)
    if rows[row] != 0:
        return
    tri = indices[t]
    a = vertices[tri[0]]
    area = ek.math.cross(vertices[tri[1]] - a, vertices[tri[2]] - a)
    area2 = ek.math.dot(area, area)
    if not ek.math.isfinite(area2) or area2 <= 1.0e-24:
        ek.intrinsic.atomic_max(rows, row, 3)
        return
    for i in range(3):
        for j in range(3):
            ek.intrinsic.atomic_add(sums, 3 * tri[i] + j, area[j])


@ek.kernel
def _normalize_normals(
    sums: ek.array[ek.float32],
    vertex_offsets: ek.array[ek.int32],
    b: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    normals: ek.array[ek.vec3],
):
    v = ek.tid()
    if status[0] != 0 or v >= status[1]:
        return
    row = _find_row(vertex_offsets, b, v)
    if rows[row] != 0:
        return
    total = ek.vec3(sums[3 * v], sums[3 * v + 1], sums[3 * v + 2])
    length = ek.math.length(total)
    if not ek.math.isfinite(length):
        ek.intrinsic.atomic_max(rows, row, 3)
    elif length > 1.0e-20:
        normals[v] = total / length


@ek.kernel
def _smooth_normals(
    keys: ek.array[ek.uint64],
    neighbors: ek.array[ek.int32],
    vertex_offsets: ek.array[ek.int32],
    b: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
    src: ek.array[ek.vec3],
    dst: ek.array[ek.vec3],
):
    v = ek.tid()
    if status[0] != 0 or v >= status[1]:
        return
    row = _find_row(vertex_offsets, b, v)
    if rows[row] != 0:
        return
    total = ek.vec3(0.0, 0.0, 0.0)
    previous = -1
    for slot in range(neighbors[v], neighbors[v + 1]):
        other = ek.int32(keys[slot] & ek.uint64(4294967295))
        if other != previous:
            total += src[other]
            previous = other
    length = ek.math.length(total)
    dst[v] = src[v]
    if not ek.math.isfinite(length):
        ek.intrinsic.atomic_max(rows, row, 3)
    elif length > 1.0e-20:
        dst[v] = total / length


@ek.kernel
def _copy_batch_vec(
    src: ek.array[ek.vec3],
    dst: ek.array[ek.vec3],
    vertex_offsets: ek.array[ek.int32],
    b: ek.int32,
    rows: ek.array[ek.int32],
    status: ek.array[ek.int32],
):
    v = ek.tid()
    if status[0] != 0 or v >= status[1]:
        return
    if rows[_find_row(vertex_offsets, b, v)] == 0:
        dst[v] = src[v]


class _BatchParticles:
    def __init__(self, surface, positions, offsets):
        if positions.dtype is not ek.vec3 or not positions.is_contiguous or positions.ndim not in (1, 2):
            raise ValueError("batch positions must be contiguous vec3[ENV, slots] or packed vec3[slots]")
        self.device, self.shape = positions.device, positions.shape
        if not self.device.startswith(("vulkan:", "musa:")):
            raise NotImplementedError("batched surface extraction requires Vulkan or MUSA")
        self.slots = positions.size
        self.offsets = offsets
        self.slot_rows = self._allocate(0, ek.int32)
        if positions.ndim == 2:
            if offsets is not None:
                raise ValueError("particle_offsets apply only to packed positions")
            self.b, self.width = positions.shape
        else:
            _require_buffer(offsets, "particle_offsets", ek.int32, device=self.device)
            spans = offsets.to_list()
            if len(spans) < 2 or spans[0] != 0 or spans[-1] != self.slots or any(a > b for a, b in pairwise(spans)):
                raise ValueError("particle_offsets must start at zero, be monotonic, and end at the slot count")
            self.b, self.width = len(spans) - 1, -1
        nx, ny, nz = surface._shape
        self.g = nx * ny * nz
        h = surface._h
        dims = surface._bin_dims
        bins = math.prod(dims)
        if self.b < 1 or max(3 * self.b * self.g, self.b * bins, self.slots) > _I32_MAX:
            raise ValueError("batch particle or grid layout exceeds int32 indexing")
        if self.width < 0:
            self.slot_rows = self._allocate(self.slots, ek.int32)
            self._launch(_build_slot_rows, self.slots, offsets, self.b, self.slot_rows)
        self.rows = self._allocate(self.b, ek.int32)
        self.bin_ids, sorted_ids = (self._allocate(self.slots, ek.int32) for _ in range(2))
        counts, starts, self.cursor = (self._allocate(self.b * bins, ek.uint32) for _ in range(3))
        self.bins = _Bins(
            starts,
            counts,
            sorted_ids,
            ek.vec3(*surface._grid_lower),
            ek.vec3i(*dims),
            surface._bin_size,
            h,
            bins,
        )
        self.scan = ek.ExclusiveScanUInt32Workspace(counts.size, device=self.device)
        self.empty = self._allocate(0, ek.float32)
        self.sample_kernel = _sample_cubic if surface._weighted else _sample_poly6
        self.inverse_support = _finite_float(1.0 / h, "inverse support radius") if surface._weighted else 0.0
        self.strength = self._allocate(self.slots, ek.float32) if surface._weighted else None
        self.sorted_positions = self._allocate(self.slots, ek.vec3) if surface._weighted else None
        self.sorted_volumes = self._allocate(self.slots, ek.float32) if surface._weighted else None
        self.sample_masks = self._allocate(counts.size, ek.uint32) if surface._weighted else None
        self.ni = self._allocate(self.slots, ek.float32) if surface._position_iterations else self.empty
        self.values = self._allocate(self.b * self.g, ek.float32)
        self.grad = self._allocate(self.b * self.g, ek.vec3)
        self.values4 = self.values.view(ek.float32, shape=(self.b, nz, ny, nx))
        self.grad4 = self.grad.view(ek.vec3, shape=self.values4.shape)
        field = ek.Field(
            name="particle_surface_batch",
            values=self.values[: self.g],
            resolution=ek.vec3i(nx, ny, nz),
            xform=surface._xform,
            voxel_size=ek.vec3(*surface._spacing),
            dtype=ek.float32,
        )
        _, self.origin, self.spacing = _field_layout(field)
        self.sampling = _Sampling(
            self.origin, field.resolution, self.spacing, surface._coefficient, int(surface._weighted)
        )
        self.normal_sums = None

    def _allocate(self, size, dtype):
        return ek.empty((size,), dtype=dtype, device=self.device)

    def _launch(self, kernel, size, *args):
        if size:
            ek.launch(kernel, dim=size, device=self.device, args=args)

    def _postprocess(self, s, mc):
        mesh, b = mc.mesh, self.b
        v, t = mc.vcap, mc.cap
        needs_neighbors = s._position_iterations or s._normal_iterations
        if self.normal_sums is None:
            if max(3 * v, 6 * t if needs_neighbors else 0) > _I32_MAX:
                raise ValueError("batch normal or incidence workspace exceeds int32 indexing")
            self.normal_sums = self._allocate(3 * v, ek.float32)
            if needs_neighbors:
                self.keys = self._allocate(6 * t, ek.uint64)
                self.sort_values = self._allocate(6 * t, ek.int32)
                self.neighbor_offsets = self._allocate(v + 1, ek.int32)
                self.sort = ek.SortByKeyWorkspace(6 * t, ek.uint64, device=self.device)
            if s._position_iterations:
                self.weights = self._allocate(v, ek.float32)
                self.position_scratch = self._allocate(v, ek.vec3)
            if s._normal_iterations:
                self.normal_scratch = self._allocate(v, ek.vec3)
        info = (mc.vertex_offsets, b, mc.rows, mc.status)
        if needs_neighbors:
            self._launch(_emit_neighbors, t, mesh.indices, mc.status, self.keys, self.sort_values)
            ek.sort_by_key_native(self.keys, self.sort_values, count=6 * t, workspace=self.sort)
            self._launch(_neighbor_rows, v + 1, self.keys, 6 * t, self.neighbor_offsets)
        if s._position_iterations:
            self._launch(
                _weights,
                v,
                self.sorted_positions,
                self.bins,
                self.strength,
                self.ni,
                *info,
                mesh.vertices,
                self.weights,
            )
            source, dest = mesh.vertices, self.position_scratch
            for _ in range(s._position_iterations):
                self._launch(_smooth_positions, v, self.keys, self.neighbor_offsets, self.weights, *info, source, dest)
                source, dest = dest, source
            if source is not mesh.vertices:
                self._launch(_copy_batch_vec, v, source, mesh.vertices, *info)
        ek.fill(self.normal_sums, 0.0)
        self._launch(
            _accumulate_normals,
            t,
            mesh.vertices,
            mesh.indices,
            mc.kept_offsets,
            b,
            mc.rows,
            mc.status,
            self.normal_sums,
        )
        self._launch(_normalize_normals, v, self.normal_sums, *info, mesh.normals)
        if s._normal_iterations:
            source, dest = mesh.normals, self.normal_scratch
            for _ in range(s._normal_iterations):
                self._launch(_smooth_normals, v, self.keys, self.neighbor_offsets, *info, source, dest)
                source, dest = dest, source
            if source is not mesh.normals:
                self._launch(_copy_batch_vec, v, source, mesh.normals, *info)

    def _flatten_optional(self, array, dtype, name, fallback):
        if array is None:
            return fallback
        if not isinstance(array, ek.EkArray) or array.dtype is not dtype:
            raise TypeError(f"{name} has an invalid dtype")
        if array.shape != self.shape or array.device != self.device or not array.is_contiguous:
            raise ValueError(f"{name} must match the batch shape and device")
        return array.view(dtype, shape=(self.slots,))

    def extract(self, s, positions, volumes, active, env_active, offsets):
        if (
            positions.shape != self.shape
            or positions.device != self.device
            or positions.dtype is not ek.vec3
            or not positions.is_contiguous
            or offsets is not self.offsets
        ):
            raise ValueError("particle batch layout changed; use a new ParticleSurface instance")
        if env_active is not None:
            _require_buffer(env_active, "env_active", ek.int32, (self.b,), self.device)
        has_volumes = isinstance(volumes, ek.EkArray)
        volume = 0.0 if has_volumes else _finite_float(volumes, "volumes")
        if not has_volumes and volume <= 0.0:
            raise ValueError("volumes must be positive")
        p = _Particles(
            positions.view(ek.vec3, shape=(self.slots,)),
            self._flatten_optional(volumes if has_volumes else None, ek.float32, "volumes", self.empty),
            self._flatten_optional(active, ek.int32, "active", self.slot_rows),
            volume,
            int(has_volumes),
            int(active is not None),
        )
        self._launch(
            _reset_rows,
            self.b,
            env_active if env_active is not None else self.rows,
            int(env_active is not None),
            self.rows,
        )
        self._launch(_clear_bins, self.bins.counts.size, self.bins.counts, self.cursor)
        self._launch(
            _bin_particles,
            self.slots,
            p,
            self.bins,
            self.width,
            self.slot_rows,
            s._minimum,
            s._maximum,
            self.rows,
            self.bin_ids,
        )
        self.scan.scan(self.bins.counts, self.bins.starts)
        if self.strength is not None:
            self._launch(
                _scatter_cubic_particles,
                self.slots,
                p,
                self.bin_ids,
                self.bins.starts,
                self.cursor,
                self.bins.ids,
                self.sorted_positions,
                self.sorted_volumes,
            )
            self._launch(
                _mark_sample_bins,
                self.bins.counts.size,
                self.bins.counts,
                self.bins.shape,
                self.bins.stride,
                self.sample_masks,
            )
            self._launch(
                _statistics,
                self.slots,
                self.bins,
                self.sample_masks,
                self.bins.counts.size - 1,
                self.sorted_positions,
                self.sorted_volumes,
                p.has_volumes,
                p.volume_scalar,
                s._coefficient,
                self.rows,
                self.strength,
                self.ni,
                int(bool(s._position_iterations)),
            )
            self._launch(
                self.sample_kernel,
                self.values.size,
                self.sorted_positions,
                self.bins,
                self.sample_masks,
                self.sampling,
                self.inverse_support,
                self.g,
                self.rows,
                self.strength,
                self.values,
                self.grad,
            )
        else:
            self._launch(_scatter_particles, self.slots, self.bin_ids, self.bins.starts, self.cursor, self.bins.ids)
            self._launch(
                self.sample_kernel,
                self.values.size,
                p,
                self.bins,
                self.sampling,
                self.g,
                self.rows,
                self.values,
                self.grad,
            )
        mc = s._mc._extract_device_batch(
            self.values4, self.grad4, self.origin, self.spacing, s._level, "high", None, self.rows
        )
        if s._weighted:
            self._postprocess(s, mc)
        return mc.publish()


class _SparseBatchParticles:
    def __init__(self, surface, positions, offsets):
        if positions.dtype is not ek.vec3 or not positions.is_contiguous or positions.ndim not in (1, 2):
            raise ValueError("batch positions must be contiguous vec3[ENV, slots] or packed vec3[slots]")
        self.device, self.shape = positions.device, positions.shape
        if not self.device.startswith(("vulkan:", "musa:")):
            raise NotImplementedError("batched surface extraction requires Vulkan or MUSA")
        self.slots = positions.size
        self.offsets = offsets
        self.slot_rows = self._allocate(0, ek.int32)
        if positions.ndim == 2:
            if offsets is not None:
                raise ValueError("particle_offsets apply only to packed positions")
            self.b, self.width = positions.shape
        else:
            _require_buffer(offsets, "particle_offsets", ek.int32, device=self.device)
            spans = offsets.to_list()
            if len(spans) < 2 or spans[0] != 0 or spans[-1] != self.slots or any(a > b for a, b in pairwise(spans)):
                raise ValueError("particle_offsets must start at zero, be monotonic, and end at the slot count")
            self.b, self.width = len(spans) - 1, -1
        h = surface._h
        dims = surface._bin_dims
        bins = math.prod(dims)
        if self.b < 1 or max(self.b * bins, self.slots) > _I32_MAX:
            raise ValueError("batch particle or hash grid layout exceeds int32 indexing")
        if self.width < 0:
            self.slot_rows = self._allocate(self.slots, ek.int32)
            self._launch(_build_slot_rows, self.slots, offsets, self.b, self.slot_rows)
        self.rows = self._allocate(self.b, ek.int32)
        self.bin_ids, sorted_ids = (self._allocate(self.slots, ek.int32) for _ in range(2))
        counts, starts, self.cursor = (self._allocate(self.b * bins, ek.uint32) for _ in range(3))
        self.bins = _Bins(
            starts,
            counts,
            sorted_ids,
            ek.vec3(*surface._grid_lower),
            ek.vec3i(*dims),
            surface._bin_size,
            h,
            bins,
        )
        self.scan = ek.ExclusiveScanUInt32Workspace(counts.size, device=self.device)
        self.empty = self._allocate(0, ek.float32)
        self.inverse_support = _finite_float(1.0 / h, "inverse support radius")
        self.strength = self._allocate(self.slots, ek.float32)
        self.filtered_active = self._allocate(self.slots, ek.int32)
        self.sorted_positions = self._allocate(self.slots, ek.vec3)
        self.sorted_volumes = self._allocate(self.slots, ek.float32)
        self.sample_masks = self._allocate(counts.size, ek.uint32)
        self.ni = self._allocate(self.slots, ek.float32) if surface._position_iterations else self.empty
        self.topo = ek.BlockTopology.dynamic_pool(
            capacity=surface._max_blocks,
            max_groups=self.b,
            max_blocks_per_group=surface._max_blocks,
            block_size=(_BLOCK_DIM, _BLOCK_DIM, _BLOCK_DIM),
            origin=ek.vec3(*surface._sparse_origin),
            voxel_size=ek.vec3(surface._sparse_voxel_size, surface._sparse_voxel_size, surface._sparse_voxel_size),
            device=self.device,
        )
        self.phi = ek.BlockField("phi", self.topo, ek.float32, layout=ek.memory_layout.AoS)
        self.grad = ek.BlockField("grad", self.topo, ek.vec3, layout=ek.memory_layout.AoS)
        self.phi_tmp = (
            ek.BlockField("phi_tmp", self.topo, ek.float32, layout=ek.memory_layout.AoS)
            if surface._field_smoothing_iterations > 0
            else None
        )
        self.normal_sums = None
        self._graph = None
        self._graph_key = None
        self._graph_mesh = None

    def _allocate(self, size, dtype):
        return ek.empty((size,), dtype=dtype, device=self.device)

    def _launch(self, kernel, size, *args):
        if size:
            ek.launch(kernel, dim=size, device=self.device, args=args)

    def _flatten_optional(self, array, dtype, name, fallback):
        if array is None:
            return fallback
        if not isinstance(array, ek.EkArray) or array.dtype is not dtype:
            raise TypeError(f"{name} has an invalid dtype")
        if array.shape != self.shape or array.device != self.device or not array.is_contiguous:
            raise ValueError(f"{name} must match the batch shape and device")
        return array.view(dtype, shape=(self.slots,))

    def _postprocess(self, s, mc):
        mesh, b = mc.mesh, self.b
        v, t = mc.vcap, mc.cap
        needs_neighbors = s._position_iterations or s._normal_iterations
        if self.normal_sums is None:
            if max(3 * v, 6 * t if needs_neighbors else 0) > _I32_MAX:
                raise ValueError("batch normal or incidence workspace exceeds int32 indexing")
            self.normal_sums = self._allocate(3 * v, ek.float32)
            if needs_neighbors:
                self.keys = self._allocate(6 * t, ek.uint64)
                self.sort_values = self._allocate(6 * t, ek.int32)
                self.neighbor_offsets = self._allocate(v + 1, ek.int32)
                self.sort = ek.SortByKeyWorkspace(6 * t, ek.uint64, device=self.device)
            if s._position_iterations:
                self.weights = self._allocate(v, ek.float32)
                self.position_scratch = self._allocate(v, ek.vec3)
            if s._normal_iterations:
                self.normal_scratch = self._allocate(v, ek.vec3)
        info = (mc.vertex_offsets, b, mc.rows, mc.status)
        if needs_neighbors:
            self._launch(_emit_neighbors, t, mesh.indices, mc.status, self.keys, self.sort_values)
            ek.sort_by_key_native(self.keys, self.sort_values, count=6 * t, workspace=self.sort)
            self._launch(_neighbor_rows, v + 1, self.keys, 6 * t, self.neighbor_offsets)
        if s._position_iterations:
            self._launch(
                _weights,
                v,
                self.sorted_positions,
                self.bins,
                self.strength,
                self.ni,
                *info,
                mesh.vertices,
                self.weights,
            )
            source, dest = mesh.vertices, self.position_scratch
            for _ in range(s._position_iterations):
                self._launch(_smooth_positions, v, self.keys, self.neighbor_offsets, self.weights, *info, source, dest)
                source, dest = dest, source
            if source is not mesh.vertices:
                self._launch(_copy_batch_vec, v, source, mesh.vertices, *info)
        ek.fill(self.normal_sums, 0.0)
        self._launch(
            _accumulate_normals,
            t,
            mesh.vertices,
            mesh.indices,
            mc.kept_offsets,
            b,
            mc.rows,
            mc.status,
            self.normal_sums,
        )
        self._launch(_normalize_normals, v, self.normal_sums, *info, mesh.normals)
        if s._normal_iterations:
            source, dest = mesh.normals, self.normal_scratch
            for _ in range(s._normal_iterations):
                self._launch(_smooth_normals, v, self.keys, self.neighbor_offsets, *info, source, dest)
                source, dest = dest, source
            if source is not mesh.normals:
                self._launch(_copy_batch_vec, v, source, mesh.normals, *info)

    def extract(self, s, positions, volumes, active, env_active, offsets):
        if (
            positions.shape != self.shape
            or positions.device != self.device
            or positions.dtype is not ek.vec3
            or not positions.is_contiguous
            or offsets is not self.offsets
        ):
            raise ValueError("particle batch layout changed; use a new ParticleSurface instance")
        if env_active is not None:
            _require_buffer(env_active, "env_active", ek.int32, (self.b,), self.device)
        has_volumes = isinstance(volumes, ek.EkArray)
        volume = 0.0 if has_volumes else _finite_float(volumes, "volumes")
        if not has_volumes and volume <= 0.0:
            raise ValueError("volumes must be positive")

        def _run():
            p = _Particles(
                positions.view(ek.vec3, shape=(self.slots,)),
                self._flatten_optional(volumes if has_volumes else None, ek.float32, "volumes", self.empty),
                self._flatten_optional(active, ek.int32, "active", self.slot_rows),
                volume,
                int(has_volumes),
                int(active is not None),
            )
            self._launch(
                _reset_rows,
                self.b,
                env_active if env_active is not None else self.rows,
                int(env_active is not None),
                self.rows,
            )
            self._launch(_clear_bins, self.bins.counts.size, self.bins.counts, self.cursor)
            self._launch(
                _bin_sparse_particles,
                self.slots,
                p,
                self.bins,
                self.width,
                self.slot_rows,
                s._minimum,
                s._maximum,
                int(s._ignore_out_of_bounds),
                self.rows,
                self.bin_ids,
            )
            self.scan.scan(self.bins.counts, self.bins.starts)
            self._launch(
                _scatter_cubic_particles,
                self.slots,
                p,
                self.bin_ids,
                self.bins.starts,
                self.cursor,
                self.bins.ids,
                self.sorted_positions,
                self.sorted_volumes,
            )
            self._launch(
                _mark_sample_bins,
                self.bins.counts.size,
                self.bins.counts,
                self.bins.shape,
                self.bins.stride,
                self.sample_masks,
            )
            self._launch(
                _sparse_batch_statistics_and_filter,
                self.slots,
                self.bins,
                self.sample_masks,
                self.bins.counts.size - 1,
                self.sorted_positions,
                self.sorted_volumes,
                p.has_volumes,
                p.volume_scalar,
                s._coefficient,
                int(s._weighted),
                s._min_neighbors,
                s._sparse_fade_neighbors,
                self.rows,
                self.filtered_active,
                self.strength,
                self.ni,
                int(bool(s._position_iterations)),
            )
            clear_fields = [self.phi, self.grad]
            if self.phi_tmp is not None:
                clear_fields.append(self.phi_tmp)
            ek.clear_active_block_fields(self.topo, clear_fields)
            self.topo.reset_active()
            view = self.topo.view()
            pad = s._h + (1 + s._field_smoothing_iterations) * s._sparse_voxel_size
            self._launch(
                _activate_sparse_batch_blocks,
                self.slots,
                self.bins,
                self.bins.counts.size - 1,
                self.sorted_positions,
                self.filtered_active,
                self.rows,
                view.hash_keys,
                view.hash_slots,
                view.active_count,
                view.group_active_count,
                view.overflow,
                view.any_overflow,
                view.block_group,
                view.block_coord,
                view.block_hash_pos,
                view.hash_mask,
                view.capacity,
                view.max_blocks_per_group,
                view.origin,
                view.voxel_size,
                float(pad),
            )
            self.topo.build_active_neighbors()
            pool_slots = s._max_blocks * _BLOCK_SLOTS
            self._launch(
                _sample_sparse_field_batch,
                pool_slots,
                self.sorted_positions,
                self.bins,
                self.sample_masks,
                view.block_group,
                view.block_coord,
                view.active_count,
                view.origin,
                view.voxel_size,
                self.inverse_support,
                int(s._weighted),
                self.rows,
                self.strength,
                self.phi.values,
                self.grad.values,
            )
            phi_field = self.phi
            if s._field_smoothing_iterations > 0:
                src_f, dst_f = self.phi, self.phi_tmp
                for _ in range(s._field_smoothing_iterations):
                    self._launch(
                        _smooth_sparse_field_3d_dev,
                        pool_slots,
                        src_f.values,
                        dst_f.values,
                        view.neighbor_block,
                        view.active_count,
                    )
                    src_f, dst_f = dst_f, src_f
                phi_field = src_f
            mc = s._sparse_mc._extract_device_batch(
                phi_field,
                self.grad,
                s._level,
                "high",
                self.b,
                self.rows,
            )
            if s._weighted:
                self._postprocess(s, mc)
            return mc.publish()

        can_graph = (
            s._use_graph
            and self.device.startswith(("vulkan:", "musa:"))
            and ek.graph_capabilities(self.device).capture_replay
            and (s._sparse_mc._fixed_triangle_capacity is not None or self._graph_mesh is not None)
        )
        if can_graph:
            gkey = (
                positions.ptr,
                volumes.ptr if has_volumes else 0,
                active.ptr if active is not None else 0,
                env_active.ptr if env_active is not None else 0,
                volume,
            )
            if self._graph is None or self._graph_key != gkey:
                mesh = _run()
                with ek.ScopedCapture(device=self.device) as cap:
                    mesh = _run()
                self._graph = cap.graph
                self._graph_key = gkey
                self._graph_mesh = mesh
                return mesh
            ek.capture_launch(self._graph)
            return self._graph_mesh
        mesh = _run()
        self._graph_mesh = mesh
        return mesh


class ParticleSurface:
    """Turn a particle snapshot into a reusable, indexed surface mesh."""

    def __init__(
        self,
        *,
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        voxel_size: float,
        support_radius: float,
        method: Literal["poly6", "weighted_cubic"] = "weighted_cubic",
        iso_threshold: float = 0.5,
        smoothing_iterations: int = 0,
        normal_smoothing_iterations: int = 0,
        triangle_capacity: int | None = None,
        min_neighbors: int = 0,
        sparse_fade_neighbors: int = 0,
        ignore_out_of_bounds: bool = False,
        sparse: bool = False,
        max_blocks: int = 16384,
        field_smoothing_iterations: int = 0,
        use_graph: bool = True,
    ) -> None:
        """Configure a fixed reconstruction region.

        Args:
            bounds: Lower and upper corners of the sample lattice [m].
            voxel_size: Maximum sample spacing [m].
            support_radius: Full kernel support radius [m].
            method: Normalized cubic by default, or Poly6 without smoothing.
            iso_threshold: Positive level of the dimensionless scalar field.
            smoothing_iterations: Number of weighted position smoothing passes.
            normal_smoothing_iterations: Number of normal smoothing passes.
            triangle_capacity: Optional maximum candidate triangle count.
        """
        if method not in ("poly6", "weighted_cubic"):
            raise ValueError("method must be 'poly6' or 'weighted_cubic'")
        for value in (smoothing_iterations, normal_smoothing_iterations):
            if type(value) is not int or value < 0:
                raise ValueError("smoothing iterations must be nonnegative integers")
        if method == "poly6" and (smoothing_iterations or normal_smoothing_iterations):
            raise ValueError("smoothing requires weighted_cubic")
        if type(min_neighbors) is not int or min_neighbors < 0:
            raise ValueError("min_neighbors must be a nonnegative integer")
        if type(sparse_fade_neighbors) is not int or sparse_fade_neighbors < 0:
            raise ValueError("sparse_fade_neighbors must be a nonnegative integer")
        if not isinstance(ignore_out_of_bounds, bool):
            raise TypeError("ignore_out_of_bounds must be a bool")
        if not isinstance(sparse, bool):
            raise TypeError("sparse must be a bool")
        if type(max_blocks) is not int or max_blocks <= 0:
            raise ValueError("max_blocks must be a positive integer")
        if type(field_smoothing_iterations) is not int or field_smoothing_iterations < 0:
            raise ValueError("field_smoothing_iterations must be a nonnegative integer")
        dx = _finite_float(voxel_size, "voxel_size")
        h = _finite_float(support_radius, "support_radius")
        level = _finite_float(iso_threshold, "iso_threshold")
        if min(dx, h, level) <= 0.0:
            raise ValueError("voxel_size, support_radius, and iso_threshold must be positive")
        if len(bounds) != 2 or any(len(corner) != 3 for corner in bounds):
            raise ValueError("bounds must contain two 3-D corners")
        lower, upper = bounds
        for coordinate in (*lower, *upper):
            _finite_float(coordinate, "bounds")
        extents = tuple(hi - lo for lo, hi in zip(lower, upper))
        if min(extents) <= 2.0 * float(support_radius):
            raise ValueError("bounds must leave room for the support-radius halo")
        # Compute counts in the caller's precision before converting device metadata to float32.
        self._shape = tuple(math.ceil(length / float(voxel_size)) + 1 for length in extents)
        self._grid_lower = tuple(_finite_float(x - h, "hash grid lower") for x in lower)
        self._grid_upper = tuple(_finite_float(x + h, "hash grid upper") for x in upper)
        # Bins index candidates only. A bin >= h still needs exactly the
        # same 27-cell stencil and distance filter. Keep sparse workspaces
        # bounded without changing voxel spacing or smoothing support.
        self._bin_size = h
        lengths = tuple(hi - lo for lo, hi in zip(self._grid_lower, self._grid_upper))
        dims = tuple(math.ceil(length / h) for length in lengths)
        self._bin_dims = dims
        if math.prod(dims) > _MAX_HASH_CELLS:
            if not sparse:
                raise ValueError("reconstruction exceeds the hash grid cell limit")
            # At max_shift even the longest axis occupies a single bin.
            max_shift = (max(dims) - 1).bit_length()
            for shift in range(1, max_shift + 1):
                factor = 1 << shift
                candidate = tuple((n + factor - 1) // factor for n in dims)
                if math.prod(candidate) <= _MAX_HASH_CELLS:
                    self._bin_dims = candidate
                    self._bin_size = math.ldexp(h, shift)
                    break
        if not sparse and (math.prod(n - 1 for n in self._shape) > 8_000_000 or 3 * math.prod(self._shape) > _I32_MAX):
            raise ValueError("reconstruction exceeds the grid cell or int32 index limit")
        self._sparse = sparse
        self._max_blocks = max_blocks
        self._field_smoothing_iterations = field_smoothing_iterations
        self._use_graph = bool(use_graph)
        self._prep_graph = None
        self._prep_graph_key = None
        self._sparse_origin = tuple(float(x) for x in lower)
        self._sparse_voxel_size = float(dx)
        self._minimum = ek.vec3(*(x + h for x in lower))
        self._maximum = ek.vec3(*(x - h for x in upper))
        self._spacing = tuple(length / (n - 1) for length, n in zip(extents, self._shape))
        center = tuple((lo + hi) * 0.5 for lo, hi in zip(lower, upper))
        a, b, c = (_finite_float(n * d * 0.5, "field extent") for n, d in zip(self._shape, self._spacing))
        self._xform = ek.mat44([[a, 0, 0, center[0]], [0, b, 0, center[1]], [0, 0, c, center[2]], [0, 0, 0, 1]])
        self._h, self._level = h, level
        self._weighted = method == "weighted_cubic"
        factor = 8.0 if self._weighted else 315.0 / 64.0
        self._coefficient = _finite_float(factor / (math.pi * h**3), "kernel coefficient")
        if self._coefficient == 0.0:
            raise ValueError("kernel coefficient underflows float32")
        self._position_iterations = smoothing_iterations
        self._normal_iterations = normal_smoothing_iterations
        self._min_neighbors = min_neighbors
        self._sparse_fade_neighbors = sparse_fade_neighbors
        self._ignore_out_of_bounds = ignore_out_of_bounds
        self._mc = MarchingCubes(triangle_capacity=triangle_capacity)
        self._sparse_mc = SparseMarchingCubes(triangle_capacity=triangle_capacity) if sparse else None
        self._topo = None
        self._sparse_phi = None
        self._sparse_phi_tmp = None
        self._sparse_grad = None
        self._device = None
        self._grid = None
        self._query_positions = None
        self._active_after_bounds = None
        self._filtered_active = None
        self._sparse_scale = None
        self._filtered_volumes = None
        self._incidence = None
        self._offsets = None
        self._areas = None
        self._weights = self._position_temp = self._normal_temp = None
        self._sort = None
        self._batch = None

    def _bind(self, device: str, count: int) -> None:
        if self._device is None:
            if self._sparse:
                self._topo = ek.BlockTopology.dynamic_pool(
                    capacity=self._max_blocks,
                    block_size=(_BLOCK_DIM, _BLOCK_DIM, _BLOCK_DIM),
                    origin=ek.vec3(*self._sparse_origin),
                    voxel_size=ek.vec3(self._sparse_voxel_size, self._sparse_voxel_size, self._sparse_voxel_size),
                    device=device,
                )
                self._sparse_phi = ek.BlockField("phi", self._topo, ek.float32, layout=ek.memory_layout.AoS)
                self._sparse_grad = ek.BlockField("grad", self._topo, ek.vec3, layout=ek.memory_layout.AoS)
                if self._field_smoothing_iterations > 0:
                    self._sparse_phi_tmp = ek.BlockField("phi_tmp", self._topo, ek.float32, layout=ek.memory_layout.AoS)
            else:
                values = ek.empty((math.prod(self._shape),), dtype=ek.float32, device=device)
                self._field = ek.Field(
                    name="particle_surface",
                    values=values,
                    resolution=ek.vec3i(*self._shape),
                    xform=self._xform,
                    voxel_size=ek.vec3(*self._spacing),
                    dtype=ek.float32,
                )
                _, origin, spacing = _field_layout(self._field)
                self._sampling = _Sampling(
                    origin,
                    self._field.resolution,
                    spacing,
                    self._coefficient,
                    int(self._weighted),
                )
                self._gradients = ek.empty(values.shape, dtype=ek.vec3, device=device)
            self._error = ek.zeros((1,), dtype=ek.int32, device=device)
            self._missing_mask = ek.empty((0,), dtype=ek.int32, device=device)
            self._missing_volumes = ek.empty((0,), dtype=ek.float32, device=device)
            self._device = device
        if self._grid is not None and self._grid.max_particles >= count:
            return
        capacity = max(1, count)
        self._grid = ek.HashGrid(
            lower=self._grid_lower,
            upper=self._grid_upper,
            cell_size=self._bin_size,
            max_particles=capacity,
            device=device,
        )
        self._grid_view = _Grid(
            self._grid.sorted_particle_id,
            self._grid.cell_start,
            self._grid.cell_end,
            self._grid.lower,
            ek.vec3i(*self._grid.resolution),
            self._bin_size,
            self._h,
        )
        self._veff = ek.empty((capacity,), dtype=ek.float32, device=device) if self._weighted else self._missing_volumes
        self._neighbor_weight = ek.empty((capacity,), dtype=ek.float32, device=device) if self._weighted else None
        use_sparse = self._min_neighbors > 0 or self._sparse_fade_neighbors > 0
        if self._ignore_out_of_bounds or use_sparse:
            self._query_positions = ek.empty((capacity,), dtype=ek.vec3, device=device)
            self._active_after_bounds = ek.empty((capacity,), dtype=ek.int32, device=device)
            if use_sparse:
                self._filtered_active = ek.empty((capacity,), dtype=ek.int32, device=device)
                self._sparse_scale = ek.empty((capacity,), dtype=ek.float32, device=device)
                self._filtered_volumes = ek.empty((capacity,), dtype=ek.float32, device=device)

    def _smooth(self, mesh: SurfaceMesh, particles: _Particles) -> None:
        v, t = mesh.vertices.size, mesh.indices.size
        if t == 0:
            return
        e = 6 * t
        if e > _I32_MAX:
            raise ValueError("surface incidence exceeds int32 indexing")
        device = self._device
        if self._incidence is None or self._incidence.size < e:
            self._incidence = ek.empty((e,), dtype=ek.uint64, device=device)
            self._incident_faces = ek.empty((e,), dtype=ek.int32, device=device)
            self._areas = ek.empty((t,), dtype=ek.vec3, device=device)
            if not device.startswith("cpu"):
                self._sort = ek.SortByKeyWorkspace(e, ek.uint64, device=device)
        if self._offsets is None or self._offsets.size < v + 1:
            self._offsets = ek.empty((v + 1,), dtype=ek.int32, device=device)
            if self._position_iterations:
                self._weights = ek.empty((v,), dtype=ek.float32, device=device)
                self._position_temp = ek.empty((v,), dtype=ek.vec3, device=device)
            if self._normal_iterations:
                self._normal_temp = ek.empty((v,), dtype=ek.vec3, device=device)
        ek.launch(_emit_incidence, dim=t, device=device, args=[mesh.indices, self._incidence, self._incident_faces])
        ek.sort_by_key_native(self._incidence, self._incident_faces, count=e, workspace=self._sort)
        ek.launch(_row_offsets, dim=v + 1, device=device, args=[self._incidence, e, self._offsets])
        if self._position_iterations:
            ek.launch(
                _vertex_weights,
                dim=v,
                device=device,
                args=[
                    particles,
                    self._grid_view,
                    self._coefficient,
                    self._veff,
                    self._neighbor_weight,
                    mesh.vertices,
                    self._weights,
                    self._error,
                ],
            )
            src, dst = mesh.vertices, self._position_temp
            for _ in range(self._position_iterations):
                ek.launch(
                    _jacobi_positions,
                    dim=v,
                    device=device,
                    args=[self._incidence, self._offsets, self._weights, src, dst, self._error],
                )
                src, dst = dst, src
            if src is not mesh.vertices:
                ek.copy(mesh.vertices, src, count=v)
        ek.launch(_face_normals, dim=t, device=device, args=[mesh.vertices, mesh.indices, self._areas, self._error])
        ek.launch(
            _vertex_normals,
            dim=v,
            device=device,
            args=[self._incident_faces, self._offsets, self._areas, mesh.normals, self._error],
        )
        src, dst = mesh.normals, self._normal_temp
        for _ in range(self._normal_iterations):
            ek.launch(
                _jacobi_normals, dim=v, device=device, args=[self._incidence, self._offsets, src, dst, self._error]
            )
            src, dst = dst, src
        if src is not mesh.normals:
            ek.copy(mesh.normals, src, count=v)
        if self._error.to_list()[0]:
            raise FloatingPointError("surface smoothing produced invalid geometry or normals")

    def extract(
        self,
        positions: ek.EkArray,
        volumes: float | ek.EkArray,
        *,
        active: ek.EkArray | None = None,
        env_active: ek.EkArray | None = None,
        particle_offsets: ek.EkArray | None = None,
        preserve_topology: bool = False,
    ) -> "SurfaceMesh | SurfaceMeshBatch":
        """Extract a surface or a batch of surfaces without modifying the particles.

        Args:
            positions: Contiguous world positions [m], as vec3[N] or vec3[ENV, N].
            volumes: Positive common volume [m^3], or one float32 volume per slot.
            active: Optional int32 mask (0 or 1), with one entry per slot.
            env_active: Optional int32 (0 or 1) mask for the batch rows.
            particle_offsets: Fixed row offsets for packed, one-dimensional batch positions.
            preserve_topology: Keep every indexed MC face for single sparse volume boundaries;
                requires field-gradient normals and no post-extraction smoothing.

        Returns:
            Device mesh spans or batch pools valid until the next extraction.
        """
        if preserve_topology and (
            not self._sparse
            or self._position_iterations
            or self._normal_iterations
            or positions.ndim != 1
            or particle_offsets is not None
        ):
            raise ValueError("preserve_topology requires a single sparse surface without mesh smoothing")
        if isinstance(positions, ek.EkArray) and (positions.ndim == 2 or particle_offsets is not None):
            if self._batch is None:
                cls = _SparseBatchParticles if self._sparse else _BatchParticles
                self._batch = cls(self, positions, particle_offsets)
            return self._batch.extract(self, positions, volumes, active, env_active, particle_offsets)
        if env_active is not None or particle_offsets is not None:
            raise ValueError("env_active and particle_offsets require valid batch input")
        _require_buffer(positions, "positions", ek.vec3)
        count, device = positions.size, positions.device
        if count > _I32_MAX:
            raise ValueError("particle count exceeds int32 indexing")
        if self._device is not None and self._device != device:
            raise ValueError("use a new ParticleSurface instance to change device")
        has_volumes = isinstance(volumes, ek.EkArray)
        volume_scalar = 0.0
        if has_volumes:
            _require_buffer(volumes, "volumes", ek.float32, (count,), device)
        else:
            volume_scalar = _finite_float(volumes, "volumes")
            if volume_scalar <= 0.0:
                raise ValueError("volumes must be positive")
        if active is not None:
            _require_buffer(active, "active", ek.int32, (count,), device)
        self._bind(device, count)
        particles = _Particles(
            positions,
            volumes if has_volumes else self._missing_volumes,
            active if active is not None else self._missing_mask,
            volume_scalar,
            int(has_volumes),
            int(active is not None),
        )
        use_sparse = self._min_neighbors > 0 or self._sparse_fade_neighbors > 0
        use_filter = self._ignore_out_of_bounds or use_sparse
        grid_positions = self._query_positions if (use_filter and count) else positions

        def _run_prep_and_activate() -> None:
            self._error.memset_zero()
            p_cur = particles
            if count:
                if use_filter:
                    ek.launch(
                        _validate_and_mask_particles,
                        dim=count,
                        device=device,
                        args=[
                            p_cur,
                            self._minimum,
                            self._maximum,
                            int(self._ignore_out_of_bounds),
                            self._active_after_bounds,
                            self._query_positions,
                            self._error,
                        ],
                    )
                else:
                    ek.launch(
                        _validate_particles,
                        dim=count,
                        device=device,
                        args=[p_cur, self._minimum, self._maximum, self._error],
                    )
            self._grid.update(grid_positions, count=count)
            if use_filter:
                p_cur = _Particles(
                    grid_positions,
                    p_cur.volumes,
                    self._active_after_bounds,
                    p_cur.volume_scalar,
                    p_cur.has_volumes,
                    1,
                )
                if count and use_sparse:
                    if self._weighted:
                        ek.launch(
                            _particle_statistics_and_filter,
                            dim=count,
                            device=device,
                            args=[
                                p_cur,
                                self._grid_view,
                                self._coefficient,
                                self._min_neighbors,
                                self._sparse_fade_neighbors,
                                self._filtered_active,
                                self._veff,
                                self._neighbor_weight,
                                self._error,
                            ],
                        )
                        p_cur = _Particles(
                            grid_positions,
                            p_cur.volumes,
                            self._filtered_active,
                            p_cur.volume_scalar,
                            p_cur.has_volumes,
                            1,
                        )
                    else:
                        ek.launch(
                            _filter_sparse_particles,
                            dim=count,
                            device=device,
                            args=[
                                p_cur,
                                self._grid_view,
                                self._min_neighbors,
                                self._sparse_fade_neighbors,
                                self._filtered_active,
                                self._sparse_scale,
                                self._filtered_volumes,
                            ],
                        )
                        p_cur = _Particles(
                            grid_positions,
                            self._filtered_volumes,
                            self._filtered_active,
                            p_cur.volume_scalar,
                            1,
                            1,
                        )
            if count and self._weighted and not use_sparse:
                ek.launch(
                    _particle_statistics,
                    dim=count,
                    device=device,
                    args=[p_cur, self._grid_view, self._coefficient, self._veff, self._neighbor_weight, self._error],
                )
            if self._sparse:
                clear_fields = [self._sparse_phi, self._sparse_grad]
                if self._sparse_phi_tmp is not None:
                    clear_fields.append(self._sparse_phi_tmp)
                ek.clear_active_block_fields(self._topo, clear_fields)
                self._topo.reset_active()
                view = self._topo.view()
                if count:
                    pad = self._h + (1 + self._field_smoothing_iterations) * self._sparse_voxel_size
                    ek.launch(
                        _activate_particle_blocks,
                        dim=count,
                        device=device,
                        args=[
                            p_cur,
                            view.hash_keys,
                            view.hash_slots,
                            view.active_count,
                            view.group_active_count,
                            view.overflow,
                            view.any_overflow,
                            view.block_group,
                            view.block_coord,
                            view.block_hash_pos,
                            view.hash_mask,
                            view.capacity,
                            view.max_blocks_per_group,
                            view.origin,
                            view.voxel_size,
                            float(pad),
                        ],
                    )
                self._topo.build_active_neighbors()

        can_graph = (
            self._use_graph
            and count > 0
            and not device.startswith("cpu")
            and ek.graph_capabilities(device).capture_replay
        )
        if can_graph:
            gkey = (
                positions.ptr,
                volumes.ptr if has_volumes else 0,
                active.ptr if active is not None else 0,
                count,
                volume_scalar,
            )
            if self._prep_graph is None or self._prep_graph_key != gkey:
                _run_prep_and_activate()
                with ek.ScopedCapture(device=device) as cap:
                    _run_prep_and_activate()
                self._prep_graph = cap.graph
                self._prep_graph_key = gkey
            else:
                ek.capture_launch(self._prep_graph)
        else:
            _run_prep_and_activate()

        if self._sparse:
            if use_filter:
                particles = _Particles(
                    grid_positions,
                    particles.volumes if (self._weighted or not use_sparse) else self._filtered_volumes,
                    self._filtered_active if use_sparse else self._active_after_bounds,
                    particles.volume_scalar,
                    particles.has_volumes if (self._weighted or not use_sparse) else 1,
                    1,
                )
            view = self._topo.view()
            is_cpu = device.startswith("cpu")
            if is_cpu:
                if count and self._error.to_list()[0]:
                    raise ValueError("invalid surface particle position, activity, or volume")
                if view.any_overflow.to_list()[0]:
                    raise BufferError(f"sparse block pool capacity ({self._max_blocks}) exceeded; increase max_blocks")
                active_blocks = int(view.active_count.to_list()[0])
                if active_blocks == 0:
                    return SurfaceMesh(
                        vertices=ek.empty((0,), dtype=ek.vec3, device=device),
                        indices=ek.empty((0,), dtype=ek.vec3i, device=device),
                        normals=ek.empty((0,), dtype=ek.vec3, device=device),
                    )
                ek.launch(
                    _sample_sparse_field,
                    dim=active_blocks * _BLOCK_SLOTS,
                    device=device,
                    args=[
                        particles,
                        self._grid_view,
                        view.block_coord,
                        view.origin,
                        view.voxel_size,
                        self._coefficient,
                        int(self._weighted),
                        self._veff,
                        active_blocks,
                        self._sparse_phi.values,
                        self._sparse_grad.values,
                        self._error,
                    ],
                )
                phi_field = self._sparse_phi
                if self._field_smoothing_iterations > 0:
                    src_f, dst_f = self._sparse_phi, self._sparse_phi_tmp
                    for _ in range(self._field_smoothing_iterations):
                        ek.launch(
                            _smooth_sparse_field_3d,
                            dim=active_blocks * _BLOCK_SLOTS,
                            device=device,
                            args=[src_f.values, dst_f.values, view.neighbor_block, active_blocks],
                        )
                        src_f, dst_f = dst_f, src_f
                    phi_field = src_f
                if self._error.to_list()[0]:
                    raise FloatingPointError("sparse particle field produced invalid values")
                mesh = self._sparse_mc.extract(
                    phi_field,
                    level=self._level,
                    inside="high",
                    gradients=self._sparse_grad,
                    active_blocks=active_blocks,
                    preserve_topology=preserve_topology,
                )
            else:
                # GPU single-env: pipeline block sampling, field smoothing, and MC with zero intermediate D2H stalls.
                pool_slots = self._max_blocks * _BLOCK_SLOTS
                ek.launch(
                    _sample_sparse_field_dev,
                    dim=pool_slots,
                    device=device,
                    args=[
                        particles,
                        self._grid_view,
                        view.block_coord,
                        view.origin,
                        view.voxel_size,
                        self._coefficient,
                        int(self._weighted),
                        self._veff,
                        view.active_count,
                        self._sparse_phi.values,
                        self._sparse_grad.values,
                        self._error,
                    ],
                )
                phi_field = self._sparse_phi
                if self._field_smoothing_iterations > 0:
                    src_f, dst_f = self._sparse_phi, self._sparse_phi_tmp
                    for _ in range(self._field_smoothing_iterations):
                        ek.launch(
                            _smooth_sparse_field_3d_dev,
                            dim=pool_slots,
                            device=device,
                            args=[src_f.values, dst_f.values, view.neighbor_block, view.active_count],
                        )
                        src_f, dst_f = dst_f, src_f
                    phi_field = src_f
                mesh = self._sparse_mc.extract(
                    phi_field,
                    level=self._level,
                    inside="high",
                    gradients=self._sparse_grad,
                    upstream_error=self._error,
                    preserve_topology=preserve_topology,
                )
                if self._error.to_list()[0]:
                    raise ValueError("invalid surface particle position, activity, or volume")
            if self._weighted and mesh.indices.size > 0 and not preserve_topology:
                self._smooth(mesh, particles)
            return mesh
        if count and self._error.to_list()[0]:
            raise ValueError("invalid surface particle position, activity, or volume")
        if use_filter:
            particles = _Particles(
                grid_positions,
                particles.volumes if (self._weighted or not use_sparse) else self._filtered_volumes,
                self._filtered_active if use_sparse else self._active_after_bounds,
                particles.volume_scalar,
                particles.has_volumes if (self._weighted or not use_sparse) else 1,
                1,
            )
        ek.launch(
            _sample_field,
            dim=self._field.values.size,
            device=device,
            args=[
                particles,
                self._grid_view,
                self._sampling,
                self._veff,
                self._field.values,
                self._gradients,
                self._error,
            ],
        )
        if self._error.to_list()[0]:
            raise FloatingPointError("particle field produced invalid values")
        mesh = self._mc.extract(self._field, level=self._level, inside="high", gradients=self._gradients)
        if self._weighted:
            self._smooth(mesh, particles)
        return mesh
