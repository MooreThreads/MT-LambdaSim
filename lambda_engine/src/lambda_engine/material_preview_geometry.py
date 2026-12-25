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

"""Fixed preview sphere, initialized entirely by Ektro kernels."""
from __future__ import annotations

import ektro as ek

_MESH_PRIMITIVE_TYPE = ek.Topology.MESH


@ek.func
def _initialize_sphere_points(
    positions: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    uv: ek.array[ek.vec2],
    p: ek.int32,
) -> None:
    r = p // 21
    c = p % 21
    theta = 3.141592653589793 * ek.float32(r) / 20.0
    phi = 6.283185307179586 * ek.float32(c) / 20.0
    if c == 20:
        phi = 0.0
    position = ek.vec3(
        ek.math.sin(theta) * ek.math.cos(phi),
        ek.math.cos(theta),
        ek.math.sin(theta) * ek.math.sin(phi),
    )
    if r == 0:
        position = ek.vec3(0.0, 1.0, 0.0)
    elif r == 20:
        position = ek.vec3(0.0, -1.0, 0.0)
    positions[p] = position
    normals[p] = position
    uv[p] = ek.vec2(ek.float32(c) / 20.0, 1.0 - ek.float32(r) / 20.0)


@ek.func
def _initialize_sphere_triangles(
    vertex_point_indices: ek.array[ek.int32],
    t: ek.int32,
) -> None:
    a = 0
    b = 0
    d = 0
    if t < 20:
        c = t
        a = c + 1
        b = 21 + c + 1
        d = 21 + c
    elif t >= 740:
        c = t - 740
        a = 19 * 21 + c
        b = 19 * 21 + c + 1
        d = 20 * 21 + c
    else:
        k = t - 20
        r = 1 + k // 40
        c = (k // 2) % 20
        p00 = r * 21 + c
        p01 = r * 21 + c + 1
        p10 = (r + 1) * 21 + c
        p11 = (r + 1) * 21 + c + 1
        if k % 2 == 0:
            a = p00
            b = p01
            d = p10
        else:
            a = p01
            b = p11
            d = p10
    vertex_point_indices[3 * t] = a
    vertex_point_indices[3 * t + 1] = b
    vertex_point_indices[3 * t + 2] = d


@ek.func
def _initialize_sphere_topology(
    primitive_vertex_offsets: ek.array[ek.int32],
    primitive_type: ek.array[ek.uint8],
    primitive_closed: ek.array[ek.uint8],
    i: ek.int32,
) -> None:
    primitive_vertex_offsets[i] = 3 * i
    if i < 760:
        primitive_type[i] = ek.uint8(_MESH_PRIMITIVE_TYPE)
        primitive_closed[i] = ek.uint8(1)


@ek.kernel
def _initialize_preview_sphere(
    positions: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    uv: ek.array[ek.vec2],
    indices: ek.array[ek.int32],
    offsets: ek.array[ek.int32],
    types: ek.array[ek.uint8],
    closed: ek.array[ek.uint8],
) -> None:
    tid = ek.tid()
    if tid < 441:
        _initialize_sphere_points(positions, normals, uv, tid)
    if tid < 760:
        _initialize_sphere_triangles(indices, tid)
    _initialize_sphere_topology(offsets, types, closed, tid)


def _build_preview_sphere(
    *,
    device: str,
) -> ek.Geometry:
    positions = ek.empty((441,), dtype=ek.vec3, device=device)
    normals = ek.empty((441,), dtype=ek.vec3, device=device)
    uv = ek.empty((441,), dtype=ek.vec2, device=device)
    indices = ek.empty((2280,), dtype=ek.int32, device=device)
    offsets = ek.empty((761,), dtype=ek.int32, device=device)
    types = ek.empty((760,), dtype=ek.uint8, device=device)
    closed = ek.empty((760,), dtype=ek.uint8, device=device)
    ek.launch(
        _initialize_preview_sphere,
        args=[positions, normals, uv, indices, offsets, types, closed],
        dim=761, device=device,
    )
    geometry = ek.Geometry(device=device)
    geometry.header.points = 441
    geometry.header.vertices = 2280
    geometry.header.primitives = 760
    geometry.point_attribs = {"P": positions, "N": normals, "uv": uv}
    geometry.intrinsic_attribs = {
        "vertex_point_indices": indices,
        "primitive_vertex_offsets": offsets,
        "primitive_type": types,
        "primitive_closed": closed,
    }
    return geometry
