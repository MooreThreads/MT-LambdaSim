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

"""Procedural geometry generators and polygon topology conversions.

Two families live here:

* scene-facing generators return a complete ``ek.GeoDomain`` with positions,
  normals, UVs, and optional default ``UsdPreviewSurface`` material
  (``create_grid``, ``create_plane``, ``create_box``, ``create_sphere``,
  ``create_cylinder``);
* solver-facing generators and conversions return a local-space triangle
  surface (``ProceduralSurface``) or native ``ek.vec3i`` triangle array
  (``create_cube_surface``, ``create_cylinder_surface``,
  ``create_sphere_surface``, ``triangulate_polygons``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
import re
from typing import Literal

import ektro as ek

__all__ = [
    "ProceduralSurface",
    "create_box",
    "create_cube_surface",
    "create_cylinder",
    "create_cylinder_surface",
    "create_grid",
    "create_plane",
    "create_sphere",
    "create_sphere_surface",
    "triangulate_polygons",
]

_MESH_PRIMITIVE_TYPE = ek.Topology.MESH
_INT32_MAX = 2**31 - 1
_USD_PATH_RE = re.compile(r"^/[A-Za-z_][A-Za-z0-9_]*(?:/[A-Za-z_][A-Za-z0-9_]*)*$")
_CUBE_SURFACE_TRIANGLES = (
    (0, 2, 1),
    (1, 2, 3),
    (4, 5, 6),
    (5, 7, 6),
    (0, 1, 4),
    (1, 5, 4),
    (2, 6, 3),
    (3, 6, 7),
    (0, 4, 2),
    (2, 4, 6),
    (1, 3, 5),
    (3, 7, 5),
)


@ek.func
def _grid_point_uv(
    point_id: int,
    nx: int,
    ny: int,
) -> ek.vec2:
    return ek.vec2(
        ek.float32(point_id % nx) / ek.float32(nx - 1),
        ek.float32(point_id // nx) / ek.float32(ny - 1),
    )


@ek.kernel
def _initialize_grid_points(
    positions: ek.array[ek.vec3],
    origin_positions: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    node_ids: ek.array[ek.int32],
    center: ek.vec3,
    size: ek.vec3,
    nx: int,
    ny: int,
) -> None:
    p = ek.tid()
    uv = _grid_point_uv(p, nx, ny)
    position = center + ek.vec3((uv[0] - 0.5) * size[0], (uv[1] - 0.5) * size[1], 0.0)
    positions[p] = position
    origin_positions[p] = position
    normals[p] = ek.vec3(0.0, 0.0, 1.0)
    node_ids[p] = 0


@ek.kernel
def _initialize_grid_cells(
    indices: ek.array[ek.int32],
    uv: ek.array[ek.vec2],
    nx: int,
    ny: int,
    mode: int,
) -> None:
    cell = ek.tid()
    x = cell % (nx - 1)
    y = cell // (nx - 1)
    a = y * nx + x
    b = a + 1
    d = a + nx
    c = d + 1
    if mode == 0:
        corners = ek.vec4i(a, b, c, d)
        for k in range(4):
            indices[4 * cell + k] = corners[k]
            uv[4 * cell + k] = _grid_point_uv(corners[k], nx, ny)
        return
    first = ek.vec3i(a, b, c)
    second = ek.vec3i(a, c, d)
    if mode == 2 and (x + y) % 2 == 1:
        first = ek.vec3i(a, b, d)
        second = ek.vec3i(b, c, d)
    for k in range(3):
        indices[6 * cell + k] = first[k]
        uv[6 * cell + k] = _grid_point_uv(first[k], nx, ny)
        indices[6 * cell + 3 + k] = second[k]
        uv[6 * cell + 3 + k] = _grid_point_uv(second[k], nx, ny)


@ek.kernel
def _initialize_box_faces(
    positions: ek.array[ek.vec3],
    origin_positions: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    node_ids: ek.array[ek.int32],
    indices: ek.array[ek.int32],
    uv: ek.array[ek.vec2],
    half_extents: ek.vec3,
) -> None:
    face = ek.tid()
    axis = face // 2
    sign = -1.0 if (face % 2) == 0 else 1.0
    if axis == 0:
        normal = ek.vec3(sign, 0.0, 0.0)
        u_dir = ek.vec3(0.0, sign, 0.0)
        v_dir = ek.vec3(0.0, 0.0, 1.0)
        face_center = ek.vec3(sign * half_extents[0], 0.0, 0.0)
        u_ext = half_extents[1]
        v_ext = half_extents[2]
    elif axis == 1:
        normal = ek.vec3(0.0, sign, 0.0)
        u_dir = ek.vec3(-sign, 0.0, 0.0)
        v_dir = ek.vec3(0.0, 0.0, 1.0)
        face_center = ek.vec3(0.0, sign * half_extents[1], 0.0)
        u_ext = half_extents[0]
        v_ext = half_extents[2]
    else:
        normal = ek.vec3(0.0, 0.0, sign)
        u_dir = ek.vec3(sign, 0.0, 0.0)
        v_dir = ek.vec3(0.0, 1.0, 0.0)
        face_center = ek.vec3(0.0, 0.0, sign * half_extents[2])
        u_ext = half_extents[0]
        v_ext = half_extents[1]

    base_p = 4 * face
    p0 = face_center - u_dir * u_ext - v_dir * v_ext
    p1 = face_center + u_dir * u_ext - v_dir * v_ext
    p2 = face_center + u_dir * u_ext + v_dir * v_ext
    p3 = face_center - u_dir * u_ext + v_dir * v_ext
    positions[base_p + 0] = p0
    positions[base_p + 1] = p1
    positions[base_p + 2] = p2
    positions[base_p + 3] = p3
    for k in range(4):
        origin_positions[base_p + k] = positions[base_p + k]
        normals[base_p + k] = normal
        node_ids[base_p + k] = 0

    base_v = 6 * face
    indices[base_v + 0] = base_p + 0
    indices[base_v + 1] = base_p + 1
    indices[base_v + 2] = base_p + 2
    indices[base_v + 3] = base_p + 0
    indices[base_v + 4] = base_p + 2
    indices[base_v + 5] = base_p + 3
    uv[base_v + 0] = ek.vec2(0.0, 0.0)
    uv[base_v + 1] = ek.vec2(1.0, 0.0)
    uv[base_v + 2] = ek.vec2(1.0, 1.0)
    uv[base_v + 3] = ek.vec2(0.0, 0.0)
    uv[base_v + 4] = ek.vec2(1.0, 1.0)
    uv[base_v + 5] = ek.vec2(0.0, 1.0)


@ek.kernel
def _initialize_cube_surface_points(
    positions: ek.array[ek.vec3],
    half_extents: ek.vec3,
) -> None:
    p = ek.tid()
    sx = 1.0 if (p & 1) != 0 else -1.0
    sy = 1.0 if ((p >> 1) & 1) != 0 else -1.0
    sz = 1.0 if ((p >> 2) & 1) != 0 else -1.0
    positions[p] = ek.vec3(sx * half_extents[0], sy * half_extents[1], sz * half_extents[2])


@ek.kernel
def _initialize_sphere_points(
    positions: ek.array[ek.vec3],
    origin_positions: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    node_ids: ek.array[ek.int32],
    radius: ek.float32,
    segments: int,
    rings: int,
    point_count: int,
) -> None:
    p = ek.tid()
    if p == 0:
        normal = ek.vec3(0.0, 0.0, 1.0)
    elif p == point_count - 1:
        normal = ek.vec3(0.0, 0.0, -1.0)
    else:
        idx = p - 1
        ring = idx // segments + 1
        seg = idx % segments
        theta = ek.float32(3.14159265358979323846) * ek.float32(ring) / ek.float32(rings)
        phi = ek.float32(6.28318530717958647692) * ek.float32(seg) / ek.float32(segments)
        sin_t = ek.math.sin(theta)
        normal = ek.vec3(sin_t * ek.math.cos(phi), sin_t * ek.math.sin(phi), ek.math.cos(theta))
    position = normal * radius
    positions[p] = position
    origin_positions[p] = position
    normals[p] = normal
    node_ids[p] = 0


@ek.kernel
def _initialize_sphere_triangles(
    triangles: ek.array[ek.vec3i],
    segments: int,
    rings: int,
    south_index: int,
) -> None:
    t = ek.tid()
    if t < segments:
        i = t
        j = (i + 1) % segments
        triangles[t] = ek.vec3i(0, 1 + i, 1 + j)
        return
    middle_count = 2 * segments * (rings - 2)
    if t < segments + middle_count:
        local = t - segments
        quad = local // 2
        half = local % 2
        ring = quad // segments
        i = quad % segments
        j = (i + 1) % segments
        start = 1 + ring * segments
        next_start = start + segments
        if half == 0:
            triangles[t] = ek.vec3i(start + i, next_start + i, start + j)
        else:
            triangles[t] = ek.vec3i(start + j, next_start + i, next_start + j)
        return
    i = t - (segments + middle_count)
    j = (i + 1) % segments
    last_band = 1 + (rings - 2) * segments
    triangles[t] = ek.vec3i(south_index, last_band + j, last_band + i)


@ek.kernel
def _initialize_sphere_vertex_uv(
    triangles: ek.array[ek.vec3i],
    indices: ek.array[ek.int32],
    uv: ek.array[ek.vec2],
    segments: int,
    rings: int,
    south_index: int,
) -> None:
    t = ek.tid()
    tri = triangles[t]
    middle_count = 2 * segments * (rings - 2)
    if t < segments:
        seg = t
    elif t < segments + middle_count:
        seg = ((t - segments) // 2) % segments
    else:
        seg = t - (segments + middle_count)
    is_seam = seg == segments - 1
    base_v = 3 * t
    for k in range(3):
        pid = tri[k]
        indices[base_v + k] = pid
        if pid == 0:
            u = (ek.float32(seg) + 0.5) / ek.float32(segments)
            v = ek.float32(1.0)
        elif pid == south_index:
            u = (ek.float32(seg) + 0.5) / ek.float32(segments)
            v = ek.float32(0.0)
        else:
            idx = pid - 1
            ring = idx // segments + 1
            p_seg = idx % segments
            u = ek.float32(1.0) if (is_seam and p_seg == 0) else ek.float32(p_seg) / ek.float32(segments)
            v = ek.float32(1.0) - ek.float32(ring) / ek.float32(rings)
        uv[base_v + k] = ek.vec2(u, v)


@ek.kernel
def _initialize_cylinder_surface_points(
    positions: ek.array[ek.vec3],
    radius: ek.float32,
    half_height: ek.float32,
    u_axis: ek.vec3,
    v_axis: ek.vec3,
    w_axis: ek.vec3,
    segments: int,
) -> None:
    p = ek.tid()
    if p == 2 * segments:
        positions[p] = w_axis * (-half_height)
        return
    if p == 2 * segments + 1:
        positions[p] = w_axis * half_height
        return
    sign = -1.0 if p < segments else 1.0
    i = p % segments
    angle = ek.float32(6.28318530717958647692) * ek.float32(i) / ek.float32(segments)
    radial = u_axis * (radius * ek.math.cos(angle)) + v_axis * (radius * ek.math.sin(angle))
    positions[p] = w_axis * (sign * half_height) + radial


@ek.kernel
def _initialize_cylinder_surface_triangles(
    triangles: ek.array[ek.vec3i],
    segments: int,
) -> None:
    i = ek.tid()
    j = (i + 1) % segments
    bottom_center = 2 * segments
    top_center = 2 * segments + 1
    base = 4 * i
    triangles[base + 0] = ek.vec3i(i, j, segments + i)
    triangles[base + 1] = ek.vec3i(j, segments + j, segments + i)
    triangles[base + 2] = ek.vec3i(bottom_center, j, i)
    triangles[base + 3] = ek.vec3i(top_center, segments + i, segments + j)


@ek.kernel
def _initialize_cylinder_mesh_points(
    positions: ek.array[ek.vec3],
    origin_positions: ek.array[ek.vec3],
    normals: ek.array[ek.vec3],
    node_ids: ek.array[ek.int32],
    radius: ek.float32,
    half_height: ek.float32,
    u_axis: ek.vec3,
    v_axis: ek.vec3,
    w_axis: ek.vec3,
    segments: int,
) -> None:
    p = ek.tid()
    if p == 4 * segments:
        position = w_axis * (-half_height)
        normal = -w_axis
    elif p == 4 * segments + 1:
        position = w_axis * half_height
        normal = w_axis
    else:
        ring = p // segments
        i = p % segments
        angle = ek.float32(6.28318530717958647692) * ek.float32(i) / ek.float32(segments)
        radial_dir = u_axis * ek.math.cos(angle) + v_axis * ek.math.sin(angle)
        sign = -1.0 if (ring == 0 or ring == 2) else 1.0
        position = w_axis * (sign * half_height) + radial_dir * radius
        if ring < 2:
            normal = radial_dir
        elif ring == 2:
            normal = -w_axis
        else:
            normal = w_axis
    positions[p] = position
    origin_positions[p] = position
    normals[p] = normal
    node_ids[p] = 0


@ek.kernel
def _initialize_cylinder_mesh_triangles(
    indices: ek.array[ek.int32],
    uv: ek.array[ek.vec2],
    segments: int,
) -> None:
    i = ek.tid()
    j = (i + 1) % segments
    u0 = ek.float32(i) / ek.float32(segments)
    u1 = ek.float32(i + 1) / ek.float32(segments)
    angle0 = ek.float32(6.28318530717958647692) * u0
    angle1 = ek.float32(6.28318530717958647692) * u1
    cap0 = ek.vec2(0.5 + 0.5 * ek.math.cos(angle0), 0.5 + 0.5 * ek.math.sin(angle0))
    cap1 = ek.vec2(0.5 + 0.5 * ek.math.cos(angle1), 0.5 + 0.5 * ek.math.sin(angle1))
    cap_c = ek.vec2(0.5, 0.5)

    base = 12 * i
    indices[base + 0] = i
    indices[base + 1] = j
    indices[base + 2] = segments + i
    uv[base + 0] = ek.vec2(u0, 0.0)
    uv[base + 1] = ek.vec2(u1, 0.0)
    uv[base + 2] = ek.vec2(u0, 1.0)

    indices[base + 3] = j
    indices[base + 4] = segments + j
    indices[base + 5] = segments + i
    uv[base + 3] = ek.vec2(u1, 0.0)
    uv[base + 4] = ek.vec2(u1, 1.0)
    uv[base + 5] = ek.vec2(u0, 1.0)

    bot_ring = 2 * segments
    top_ring = 3 * segments
    bot_center = 4 * segments
    top_center = 4 * segments + 1

    indices[base + 6] = bot_center
    indices[base + 7] = bot_ring + j
    indices[base + 8] = bot_ring + i
    uv[base + 6] = cap_c
    uv[base + 7] = cap1
    uv[base + 8] = cap0

    indices[base + 9] = top_center
    indices[base + 10] = top_ring + i
    indices[base + 11] = top_ring + j
    uv[base + 9] = cap_c
    uv[base + 10] = cap0
    uv[base + 11] = cap1


@ek.kernel
def _initialize_uniform_primitives(
    offsets: ek.array[ek.int32],
    types: ek.array[ek.uint8],
    closed: ek.array[ek.uint8],
    primitive_count: int,
    corners_per_face: int,
) -> None:
    p = ek.tid()
    offsets[p] = p * corners_per_face
    if p < primitive_count:
        types[p] = ek.uint8(_MESH_PRIMITIVE_TYPE)
        closed[p] = ek.uint8(1)


@ek.kernel
def _fan_triangulate_polygons(
    cell_point_offsets: ek.array[ek.int32],
    cell_point_indices: ek.array[ek.int32],
    tri_offsets: ek.array[ek.int32],
    triangles: ek.array[ek.vec3i],
) -> None:
    cell = ek.tid()
    start = cell_point_offsets[cell]
    stop = cell_point_offsets[cell + 1]
    out_base = tri_offsets[cell]
    first = cell_point_indices[start]
    tri_count = stop - start - 2
    for k in range(tri_count):
        triangles[out_base + k] = ek.vec3i(
            first,
            cell_point_indices[start + 1 + k],
            cell_point_indices[start + 2 + k],
        )


@dataclass(frozen=True, slots=True)
class ProceduralSurface:
    """Local-space triangle surface generated for a solver-private consumer."""

    positions: ek.EkArray
    """Local vertex positions as ``ek.vec3[V]`` in meters."""
    triangles: ek.EkArray
    """Outward-oriented triangle vertex indices as ``ek.vec3i[T]``."""
    geometry_type: str
    """Logical surface kind such as ``Cube``, ``Cylinder``, ``Sphere``, or ``Mesh``."""

    def __post_init__(self) -> None:
        if (
            not isinstance(self.positions, ek.EkArray)
            or self.positions.dtype != ek.vec3
            or self.positions.ndim != 1
        ):
            raise TypeError("ProceduralSurface.positions must be ek.vec3[V]")
        if (
            not isinstance(self.triangles, ek.EkArray)
            or self.triangles.dtype != ek.vec3i
            or self.triangles.ndim != 1
        ):
            raise TypeError("ProceduralSurface.triangles must be ek.vec3i[T]")
        if self.positions.device != self.triangles.device:
            raise ValueError("ProceduralSurface arrays must live on one device")
        if not isinstance(self.geometry_type, str) or not self.geometry_type:
            raise ValueError("ProceduralSurface.geometry_type must be a non-empty string")


def _validate_positive_float(
    name: str,
    value: object,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number")
    result = float(value)
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _validate_min_int(
    name: str,
    value: object,
    minimum: int,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a Python int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _validate_device(
    device: object,
) -> str:
    if not isinstance(device, str) or not device.strip():
        raise TypeError("device must be a non-empty string")
    return device


def _validate_path(
    path: object,
) -> str:
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not _USD_PATH_RE.fullmatch(path):
        raise ValueError(f"path must be a valid non-root absolute path, got {path!r}")
    return path


def _validate_half_extents(
    half_extents: Sequence[float],
) -> tuple[float, float, float]:
    if isinstance(half_extents, (str, bytes, bytearray)):
        raise TypeError("half_extents must contain three positive numbers")
    try:
        items = tuple(half_extents)
    except TypeError as exc:
        raise TypeError("half_extents must be a 3-element sequence of numbers") from exc
    if len(items) != 3:
        raise ValueError("half_extents must contain exactly three values")
    return (
        _validate_positive_float("half_extents[0]", items[0]),
        _validate_positive_float("half_extents[1]", items[1]),
        _validate_positive_float("half_extents[2]", items[2]),
    )


def _validate_color(
    color: Sequence[float],
) -> tuple[float, float, float]:
    if isinstance(color, (str, bytes, bytearray)):
        raise TypeError("color must contain three RGB values")
    try:
        items = tuple(color)
    except TypeError as exc:
        raise TypeError("color must be a 3-element RGB sequence") from exc
    if len(items) != 3:
        raise ValueError("color must contain exactly three RGB values")
    rgb: list[float] = []
    for index, channel in enumerate(items):
        if isinstance(channel, bool) or not isinstance(channel, (int, float)):
            raise TypeError(f"color[{index}] must be a number")
        val = float(channel)
        if not isfinite(val) or val < 0.0:
            raise ValueError(f"color[{index}] must be finite and non-negative")
        rgb.append(val)
    return (rgb[0], rgb[1], rgb[2])


def _axis_frame(
    axis: object,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    if not isinstance(axis, str):
        raise TypeError("axis must be a string: 'X', 'Y', or 'Z'")
    if axis == "X":
        return (ek.vec3(0.0, 1.0, 0.0), ek.vec3(0.0, 0.0, 1.0), ek.vec3(1.0, 0.0, 0.0))
    if axis == "Y":
        return (ek.vec3(0.0, 0.0, 1.0), ek.vec3(1.0, 0.0, 0.0), ek.vec3(0.0, 1.0, 0.0))
    if axis == "Z":
        return (ek.vec3(1.0, 0.0, 0.0), ek.vec3(0.0, 1.0, 0.0), ek.vec3(0.0, 0.0, 1.0))
    raise ValueError(f"axis must be 'X', 'Y', or 'Z', got {axis!r}")


def _attach_default_material(
    domain: ek.GeoDomain,
    view_id: int,
    *,
    color: Sequence[float] | None,
    roughness: float = 0.7,
) -> int | None:
    if color is None:
        return None
    rgb = _validate_color(color)
    material = ek.MaterialDescription(
        kind="surface_shader",
        model_id="UsdPreviewSurface",
    )
    material.set_parameter("diffuseColor", type_name="color3f", value=rgb)
    material.set_parameter("roughness", type_name="float", value=float(roughness))
    material.set_parameter("metallic", type_name="float", value=0.0)
    material_id = domain.add_material(material)
    domain.set_view_material(view_id, material_id)
    return material_id


def _build_procedural_domain(
    *,
    source_format: str,
    path: str,
    view_name: str,
    positions: ek.EkArray,
    origin_positions: ek.EkArray,
    normals: ek.EkArray,
    node_ids: ek.EkArray,
    indices: ek.EkArray,
    uv: ek.EkArray,
    primitive_count: int,
    corners_per_face: int,
    color: Sequence[float] | None,
    device: str,
) -> ek.GeoDomain:
    point_count = int(positions.shape[0])
    vertex_count = int(indices.shape[0])
    offsets = ek.empty((primitive_count + 1,), dtype=ek.int32, device=device)
    types = ek.empty((primitive_count,), dtype=ek.uint8, device=device)
    closed = ek.empty((primitive_count,), dtype=ek.uint8, device=device)
    ek.launch(
        _initialize_uniform_primitives,
        args=[offsets, types, closed, primitive_count, corners_per_face],
        dim=primitive_count + 1,
        device=device,
    )

    geometry = ek.Geometry(device=device)
    geometry.header.points = point_count
    geometry.header.primitives = primitive_count
    geometry.header.vertices = vertex_count
    geometry.point_attribs = {
        "P": positions,
        "__ektro_origin_P": origin_positions,
        "N": normals,
        "PointXformNodeId": node_ids,
    }
    geometry.vertex_attribs = {"uv": uv}
    geometry.intrinsic_attribs = {
        "vertex_point_indices": indices,
        "primitive_vertex_offsets": offsets,
        "primitive_type": types,
        "primitive_closed": closed,
    }

    domain = ek.GeoDomain(source_format=source_format)
    geometry_id = domain.add_geometry(geometry)
    node_name = path.rsplit("/", 1)[-1]
    node_id = domain.add_xform_node(path=path, name=node_name)
    view_id = domain.add_view(
        geometry_id,
        path=path,
        name=view_name,
        xform_node_id=node_id,
        point_range=(0, point_count),
        primitive_range=(0, primitive_count),
        vertex_range=(0, vertex_count),
    )
    _attach_default_material(domain, view_id, color=color)
    return domain


def create_grid(
    center: ek.vec3,
    size: ek.vec3,
    res_x: int,
    res_y: int,
    edge_graph_type: Literal["grid", "triangle", "cross"] = "grid",
    *,
    path: str = "/Grid",
    color: Sequence[float] | None = None,
    device: str = "cpu",
) -> ek.GeoDomain:
    """Create an XY grid GeoDomain facing ``+Z``.

    Args:
        center: Grid center baked into point positions [m].
        size: Full width and length as ``ek.vec3(width, length, 0.0)`` [m].
        res_x: Number of shared grid points along X (at least 2).
        res_y: Number of shared grid points along Y (at least 2).
        edge_graph_type: Cell topology mode: ``grid`` (quads), ``triangle``, or ``cross``.
        path: Non-root absolute node path for the generated domain.
        color: Optional linear RGB diffuse color bound via ``UsdPreviewSurface``.
        device: Target compute device name.

    Returns:
        A complete ``ek.GeoDomain`` carrying positions, ``+Z`` normals, UVs, and optional material.
    """
    for name, value in (("center", center), ("size", size)):
        if not isinstance(value, ek.vec3):
            raise TypeError(f"{name} must be an ek.vec3")
        if not all(isfinite(float(v)) for v in value):
            raise ValueError(f"{name} must contain finite coordinates")
    if float(size[0]) <= 0.0 or float(size[1]) <= 0.0 or float(size[2]) != 0.0:
        raise ValueError("size must have positive X/Y and zero Z")
    nx = _validate_min_int("res_x", res_x, 2)
    ny = _validate_min_int("res_y", res_y, 2)
    if not isinstance(edge_graph_type, str):
        raise TypeError("edge_graph_type must be a string")
    if edge_graph_type not in ("grid", "triangle", "cross"):
        raise ValueError("edge_graph_type must be 'grid', 'triangle', or 'cross'")
    resolved_path = _validate_path(path)
    resolved_device = _validate_device(device)
    if color is not None:
        _validate_color(color)

    point_count = nx * ny
    cell_count = (nx - 1) * (ny - 1)
    mode = {"grid": 0, "triangle": 1, "cross": 2}[edge_graph_type]
    corners_per_face = 4 if mode == 0 else 3
    primitive_count = cell_count if mode == 0 else 2 * cell_count
    vertex_count = primitive_count * corners_per_face
    if point_count > _INT32_MAX or vertex_count > _INT32_MAX:
        raise OverflowError("grid point count and topology offsets must fit int32")

    positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    origin_positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    normals = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    node_ids = ek.empty((point_count,), dtype=ek.int32, device=resolved_device)
    indices = ek.empty((vertex_count,), dtype=ek.int32, device=resolved_device)
    uv = ek.empty((vertex_count,), dtype=ek.vec2, device=resolved_device)

    ek.launch(
        _initialize_grid_points,
        args=[positions, origin_positions, normals, node_ids, center, size, nx, ny],
        dim=point_count,
        device=resolved_device,
    )
    ek.launch(
        _initialize_grid_cells,
        args=[indices, uv, nx, ny, mode],
        dim=cell_count,
        device=resolved_device,
    )
    return _build_procedural_domain(
        source_format="procedural:grid",
        path=resolved_path,
        view_name="Mesh",
        positions=positions,
        origin_positions=origin_positions,
        normals=normals,
        node_ids=node_ids,
        indices=indices,
        uv=uv,
        primitive_count=primitive_count,
        corners_per_face=corners_per_face,
        color=color,
        device=resolved_device,
    )


def create_plane(
    *,
    width: float = 10.0,
    length: float = 10.0,
    res_x: int = 2,
    res_y: int = 2,
    path: str = "/Plane",
    color: Sequence[float] | None = None,
    device: str = "cpu",
) -> ek.GeoDomain:
    """Create a triangulated XY plane GeoDomain centered at the local origin facing ``+Z``.

    Args:
        width: Full extent along local X [m].
        length: Full extent along local Y [m].
        res_x: Number of shared points along X (at least 2).
        res_y: Number of shared points along Y (at least 2).
        path: Non-root absolute node path for the generated domain.
        color: Optional linear RGB diffuse color bound via ``UsdPreviewSurface``.
        device: Target compute device name.

    Returns:
        A complete ``ek.GeoDomain`` with triangulated plane geometry.
    """
    valid_width = _validate_positive_float("width", width)
    valid_length = _validate_positive_float("length", length)
    domain = create_grid(
        ek.vec3(0.0, 0.0, 0.0),
        ek.vec3(valid_width, valid_length, 0.0),
        res_x,
        res_y,
        "triangle",
        path=path,
        color=color,
        device=device,
    )
    domain.source_format = "procedural:plane"
    return domain


def create_box(
    half_extents: Sequence[float] = (0.5, 0.5, 0.5),
    *,
    path: str = "/Box",
    color: Sequence[float] | None = None,
    device: str = "cpu",
) -> ek.GeoDomain:
    """Create a local-origin box GeoDomain with hard face normals and per-face UVs.

    Args:
        half_extents: Positive half-extents ``(hx, hy, hz)`` [m].
        path: Non-root absolute node path for the generated domain.
        color: Optional linear RGB diffuse color bound via ``UsdPreviewSurface``.
        device: Target compute device name.

    Returns:
        A complete ``ek.GeoDomain`` with 24 vertices, 12 triangles, face normals, and UVs.
    """
    hx, hy, hz = _validate_half_extents(half_extents)
    resolved_path = _validate_path(path)
    resolved_device = _validate_device(device)
    if color is not None:
        _validate_color(color)

    positions = ek.empty((24,), dtype=ek.vec3, device=resolved_device)
    origin_positions = ek.empty((24,), dtype=ek.vec3, device=resolved_device)
    normals = ek.empty((24,), dtype=ek.vec3, device=resolved_device)
    node_ids = ek.empty((24,), dtype=ek.int32, device=resolved_device)
    indices = ek.empty((36,), dtype=ek.int32, device=resolved_device)
    uv = ek.empty((36,), dtype=ek.vec2, device=resolved_device)
    ek.launch(
        _initialize_box_faces,
        args=[positions, origin_positions, normals, node_ids, indices, uv, ek.vec3(hx, hy, hz)],
        dim=6,
        device=resolved_device,
    )
    return _build_procedural_domain(
        source_format="procedural:box",
        path=resolved_path,
        view_name="BoxVisual",
        positions=positions,
        origin_positions=origin_positions,
        normals=normals,
        node_ids=node_ids,
        indices=indices,
        uv=uv,
        primitive_count=12,
        corners_per_face=3,
        color=color,
        device=resolved_device,
    )


def create_sphere(
    *,
    radius: float = 0.5,
    segments: int = 32,
    rings: int = 16,
    path: str = "/Sphere",
    color: Sequence[float] | None = None,
    device: str = "cpu",
) -> ek.GeoDomain:
    """Create a local-origin UV sphere GeoDomain with smooth outward normals and seam-safe UVs.

    Args:
        radius: Positive sphere radius [m].
        segments: Longitude divisions (at least 3).
        rings: Latitude divisions (at least 2).
        path: Non-root absolute node path for the generated domain.
        color: Optional linear RGB diffuse color bound via ``UsdPreviewSurface``.
        device: Target compute device name.

    Returns:
        A complete ``ek.GeoDomain`` with shared watertight vertices and unit normals.
    """
    valid_radius = _validate_positive_float("radius", radius)
    valid_segments = _validate_min_int("segments", segments, 3)
    valid_rings = _validate_min_int("rings", rings, 2)
    resolved_path = _validate_path(path)
    resolved_device = _validate_device(device)
    if color is not None:
        _validate_color(color)

    point_count = 2 + (valid_rings - 1) * valid_segments
    triangle_count = 2 * valid_segments * (valid_rings - 1)
    vertex_count = 3 * triangle_count
    if point_count > _INT32_MAX or vertex_count > _INT32_MAX:
        raise OverflowError("sphere point count and topology offsets must fit int32")

    positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    origin_positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    normals = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    node_ids = ek.empty((point_count,), dtype=ek.int32, device=resolved_device)
    triangles = ek.empty((triangle_count,), dtype=ek.vec3i, device=resolved_device)
    indices = ek.empty((vertex_count,), dtype=ek.int32, device=resolved_device)
    uv = ek.empty((vertex_count,), dtype=ek.vec2, device=resolved_device)
    south_index = point_count - 1

    ek.launch(
        _initialize_sphere_points,
        args=[
            positions,
            origin_positions,
            normals,
            node_ids,
            ek.float32(valid_radius),
            valid_segments,
            valid_rings,
            point_count,
        ],
        dim=point_count,
        device=resolved_device,
    )
    ek.launch(
        _initialize_sphere_triangles,
        args=[triangles, valid_segments, valid_rings, south_index],
        dim=triangle_count,
        device=resolved_device,
    )
    ek.launch(
        _initialize_sphere_vertex_uv,
        args=[triangles, indices, uv, valid_segments, valid_rings, south_index],
        dim=triangle_count,
        device=resolved_device,
    )
    return _build_procedural_domain(
        source_format="procedural:sphere",
        path=resolved_path,
        view_name="SphereVisual",
        positions=positions,
        origin_positions=origin_positions,
        normals=normals,
        node_ids=node_ids,
        indices=indices,
        uv=uv,
        primitive_count=triangle_count,
        corners_per_face=3,
        color=color,
        device=resolved_device,
    )


def create_cylinder(
    *,
    radius: float = 0.5,
    height: float = 1.0,
    axis: Literal["X", "Y", "Z"] = "Z",
    segments: int = 32,
    path: str = "/Cylinder",
    color: Sequence[float] | None = None,
    device: str = "cpu",
) -> ek.GeoDomain:
    """Create a closed local-origin cylinder GeoDomain with split side/cap normals and UVs.

    Args:
        radius: Positive cylinder radius [m].
        height: Positive total height [m].
        axis: Principal axis direction (``'X'``, ``'Y'``, or ``'Z'``).
        segments: Circumferential divisions (at least 3).
        path: Non-root absolute node path for the generated domain.
        color: Optional linear RGB diffuse color bound via ``UsdPreviewSurface``.
        device: Target compute device name.

    Returns:
        A complete ``ek.GeoDomain`` with split hard-edge cap normals and per-corner UVs.
    """
    valid_radius = _validate_positive_float("radius", radius)
    valid_height = _validate_positive_float("height", height)
    u_axis, v_axis, w_axis = _axis_frame(axis)
    valid_segments = _validate_min_int("segments", segments, 3)
    resolved_path = _validate_path(path)
    resolved_device = _validate_device(device)
    if color is not None:
        _validate_color(color)

    point_count = 4 * valid_segments + 2
    triangle_count = 4 * valid_segments
    vertex_count = 12 * valid_segments
    if point_count > _INT32_MAX or vertex_count > _INT32_MAX:
        raise OverflowError("cylinder point count and topology offsets must fit int32")

    positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    origin_positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    normals = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    node_ids = ek.empty((point_count,), dtype=ek.int32, device=resolved_device)
    indices = ek.empty((vertex_count,), dtype=ek.int32, device=resolved_device)
    uv = ek.empty((vertex_count,), dtype=ek.vec2, device=resolved_device)
    half_height = 0.5 * valid_height

    ek.launch(
        _initialize_cylinder_mesh_points,
        args=[
            positions,
            origin_positions,
            normals,
            node_ids,
            ek.float32(valid_radius),
            ek.float32(half_height),
            u_axis,
            v_axis,
            w_axis,
            valid_segments,
        ],
        dim=point_count,
        device=resolved_device,
    )
    ek.launch(
        _initialize_cylinder_mesh_triangles,
        args=[indices, uv, valid_segments],
        dim=valid_segments,
        device=resolved_device,
    )
    return _build_procedural_domain(
        source_format="procedural:cylinder",
        path=resolved_path,
        view_name="CylinderVisual",
        positions=positions,
        origin_positions=origin_positions,
        normals=normals,
        node_ids=node_ids,
        indices=indices,
        uv=uv,
        primitive_count=triangle_count,
        corners_per_face=3,
        color=color,
        device=resolved_device,
    )


def create_cube_surface(
    half_extents: Sequence[float],
    *,
    device: str = "cpu",
) -> ProceduralSurface:
    """Create a local 8-vertex, 12-triangle box surface for solver consumers."""
    hx, hy, hz = _validate_half_extents(half_extents)
    resolved_device = _validate_device(device)
    positions = ek.empty((8,), dtype=ek.vec3, device=resolved_device)
    ek.launch(
        _initialize_cube_surface_points,
        args=[positions, ek.vec3(hx, hy, hz)],
        dim=8,
        device=resolved_device,
    )
    triangles = ek.array(_CUBE_SURFACE_TRIANGLES, dtype=ek.vec3i, device=resolved_device)
    return ProceduralSurface(positions=positions, triangles=triangles, geometry_type="Cube")


def create_cylinder_surface(
    *,
    radius: float,
    height: float,
    axis: Literal["X", "Y", "Z"] = "Z",
    segments: int = 32,
    device: str = "cpu",
) -> ProceduralSurface:
    """Create a local closed cylinder triangle surface for solver consumers."""
    valid_radius = _validate_positive_float("radius", radius)
    valid_height = _validate_positive_float("height", height)
    u_axis, v_axis, w_axis = _axis_frame(axis)
    valid_segments = _validate_min_int("segments", segments, 3)
    resolved_device = _validate_device(device)

    point_count = 2 * valid_segments + 2
    triangle_count = 4 * valid_segments
    if point_count > _INT32_MAX or triangle_count > _INT32_MAX:
        raise OverflowError("cylinder surface counts must fit int32")

    positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    triangles = ek.empty((triangle_count,), dtype=ek.vec3i, device=resolved_device)
    ek.launch(
        _initialize_cylinder_surface_points,
        args=[
            positions,
            ek.float32(valid_radius),
            ek.float32(0.5 * valid_height),
            u_axis,
            v_axis,
            w_axis,
            valid_segments,
        ],
        dim=point_count,
        device=resolved_device,
    )
    ek.launch(
        _initialize_cylinder_surface_triangles,
        args=[triangles, valid_segments],
        dim=valid_segments,
        device=resolved_device,
    )
    return ProceduralSurface(positions=positions, triangles=triangles, geometry_type="Cylinder")


def create_sphere_surface(
    *,
    radius: float,
    segments: int = 32,
    rings: int = 16,
    device: str = "cpu",
) -> ProceduralSurface:
    """Create a local UV sphere triangle surface for solver consumers."""
    valid_radius = _validate_positive_float("radius", radius)
    valid_segments = _validate_min_int("segments", segments, 3)
    valid_rings = _validate_min_int("rings", rings, 2)
    resolved_device = _validate_device(device)

    point_count = 2 + (valid_rings - 1) * valid_segments
    triangle_count = 2 * valid_segments * (valid_rings - 1)
    if point_count > _INT32_MAX or triangle_count > _INT32_MAX:
        raise OverflowError("sphere surface counts must fit int32")

    positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    origin_positions = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    normals = ek.empty((point_count,), dtype=ek.vec3, device=resolved_device)
    node_ids = ek.empty((point_count,), dtype=ek.int32, device=resolved_device)
    triangles = ek.empty((triangle_count,), dtype=ek.vec3i, device=resolved_device)
    south_index = point_count - 1

    ek.launch(
        _initialize_sphere_points,
        args=[
            positions,
            origin_positions,
            normals,
            node_ids,
            ek.float32(valid_radius),
            valid_segments,
            valid_rings,
            point_count,
        ],
        dim=point_count,
        device=resolved_device,
    )
    ek.launch(
        _initialize_sphere_triangles,
        args=[triangles, valid_segments, valid_rings, south_index],
        dim=triangle_count,
        device=resolved_device,
    )
    return ProceduralSurface(positions=positions, triangles=triangles, geometry_type="Sphere")


def triangulate_polygons(
    cell_point_offsets: ek.EkArray,
    cell_point_indices: ek.EkArray,
    *,
    point_count: int | None = None,
    device: str,
) -> ek.EkArray:
    """Fan-triangulate polygon faces into native ``ek.vec3i`` triangles on ``device``.

    Args:
        cell_point_offsets: Contiguous ``ek.int32`` prefix offsets of length ``cell_count + 1``.
        cell_point_indices: Contiguous ``ek.int32`` flattened per-cell point indices.
        point_count: Optional upper bound validating every referenced point index.
        device: Output device name.

    Returns:
        A contiguous ``ek.vec3i[triangle_count]`` array allocated on ``device``.
    """
    if not isinstance(cell_point_offsets, ek.EkArray):
        raise TypeError("cell_point_offsets must be an Ektro array")
    if not isinstance(cell_point_indices, ek.EkArray):
        raise TypeError("cell_point_indices must be an Ektro array")
    for name, array in (
        ("cell_point_offsets", cell_point_offsets),
        ("cell_point_indices", cell_point_indices),
    ):
        if array.dtype != ek.int32 or array.ndim != 1 or not array.is_contiguous:
            raise TypeError(f"{name} must be a contiguous 1D ek.int32 array")
    if point_count is not None:
        if type(point_count) is not int:
            raise TypeError("point_count must be a Python int or None")
        if point_count < 0:
            raise ValueError("point_count must be non-negative")
    resolved_device = _validate_device(device)

    offsets = [int(v) for v in cell_point_offsets.to_list()]
    if not offsets or offsets[0] != 0:
        raise ValueError("cell_point_offsets must be non-empty and start at 0")
    indices = [int(v) for v in cell_point_indices.to_list()]
    if offsets[-1] > len(indices):
        raise ValueError("cell_point_offsets exceeds cell_point_indices length")

    cell_count = len(offsets) - 1
    if cell_count == 0:
        return ek.empty((0,), dtype=ek.vec3i, device=resolved_device)

    tri_offsets: list[int] = []
    running = 0
    for cell in range(cell_count):
        start = offsets[cell]
        stop = offsets[cell + 1]
        arity = stop - start
        if arity < 3:
            raise ValueError(f"cell {cell} has {arity} vertices; polygons must have at least 3")
        tri_offsets.append(running)
        running += arity - 2

    if running > _INT32_MAX:
        raise OverflowError("triangulated face count must fit int32")

    used_indices = indices[: offsets[-1]]
    if any(idx < 0 for idx in used_indices):
        raise ValueError("cell_point_indices must not contain negative point indices")
    if point_count is not None and any(idx >= point_count for idx in used_indices):
        raise ValueError(f"cell_point_indices contains an index >= point_count ({point_count})")

    offsets_dev = ek.array(offsets, dtype=ek.int32, device=resolved_device)
    indices_dev = ek.array(used_indices, dtype=ek.int32, device=resolved_device)
    tri_offsets_dev = ek.array(tri_offsets, dtype=ek.int32, device=resolved_device)
    triangles = ek.empty((running,), dtype=ek.vec3i, device=resolved_device)
    ek.launch(
        _fan_triangulate_polygons,
        args=[offsets_dev, indices_dev, tri_offsets_dev, triangles],
        dim=cell_count,
        device=resolved_device,
    )
    return triangles
