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

"""Provide packed device kernels for affine high-render-mesh deformation."""

from __future__ import annotations

import ektro as ek


@ek.func
def _point_from_array(
    positions: ek.array3d[ek.float32],
    env_i: int,
    point_i: int,
) -> ek.vec3:
    return ek.vec3(
        positions[env_i, point_i, 0],
        positions[env_i, point_i, 1],
        positions[env_i, point_i, 2],
    )


@ek.kernel
def compute_triangle_deformation(
    low_positions: ek.array3d[ek.float32],
    low_triangle_vertices: ek.array2d[ek.int32],
    rest_basis_inverse: ek.array3d[ek.float32],
    triangle_deformation: ek.array3d[ek.float32],
) -> None:
    """Compute one affine map per ENV and low triangle."""

    env_i, triangle_i = ek.tid()
    point_i0 = low_triangle_vertices[triangle_i, 0]
    point_i1 = low_triangle_vertices[triangle_i, 1]
    point_i2 = low_triangle_vertices[triangle_i, 2]
    point0 = _point_from_array(low_positions, env_i, point_i0)
    point1 = _point_from_array(low_positions, env_i, point_i1)
    point2 = _point_from_array(low_positions, env_i, point_i2)
    edge_a = point1 - point0
    edge_b = point2 - point0
    normal = ek.math.cross(edge_a, edge_b)
    normal_length = ek.math.length(normal)
    if normal_length <= 1.0e-12:
        triangle_deformation[env_i, triangle_i, 0] = 1.0
        triangle_deformation[env_i, triangle_i, 1] = 0.0
        triangle_deformation[env_i, triangle_i, 2] = 0.0
        triangle_deformation[env_i, triangle_i, 3] = 0.0
        triangle_deformation[env_i, triangle_i, 4] = 1.0
        triangle_deformation[env_i, triangle_i, 5] = 0.0
        triangle_deformation[env_i, triangle_i, 6] = 0.0
        triangle_deformation[env_i, triangle_i, 7] = 0.0
        triangle_deformation[env_i, triangle_i, 8] = 1.0
        return

    normal = normal / normal_length
    inv00 = rest_basis_inverse[triangle_i, 0, 0]
    inv01 = rest_basis_inverse[triangle_i, 0, 1]
    inv02 = rest_basis_inverse[triangle_i, 0, 2]
    inv10 = rest_basis_inverse[triangle_i, 1, 0]
    inv11 = rest_basis_inverse[triangle_i, 1, 1]
    inv12 = rest_basis_inverse[triangle_i, 1, 2]
    inv20 = rest_basis_inverse[triangle_i, 2, 0]
    inv21 = rest_basis_inverse[triangle_i, 2, 1]
    inv22 = rest_basis_inverse[triangle_i, 2, 2]
    triangle_deformation[env_i, triangle_i, 0] = edge_a[0] * inv00 + edge_b[0] * inv10 + normal[0] * inv20
    triangle_deformation[env_i, triangle_i, 1] = edge_a[0] * inv01 + edge_b[0] * inv11 + normal[0] * inv21
    triangle_deformation[env_i, triangle_i, 2] = edge_a[0] * inv02 + edge_b[0] * inv12 + normal[0] * inv22
    triangle_deformation[env_i, triangle_i, 3] = edge_a[1] * inv00 + edge_b[1] * inv10 + normal[1] * inv20
    triangle_deformation[env_i, triangle_i, 4] = edge_a[1] * inv01 + edge_b[1] * inv11 + normal[1] * inv21
    triangle_deformation[env_i, triangle_i, 5] = edge_a[1] * inv02 + edge_b[1] * inv12 + normal[1] * inv22
    triangle_deformation[env_i, triangle_i, 6] = edge_a[2] * inv00 + edge_b[2] * inv10 + normal[2] * inv20
    triangle_deformation[env_i, triangle_i, 7] = edge_a[2] * inv01 + edge_b[2] * inv11 + normal[2] * inv21
    triangle_deformation[env_i, triangle_i, 8] = edge_a[2] * inv02 + edge_b[2] * inv12 + normal[2] * inv22


@ek.kernel
def evaluate_affine_positions(
    low_positions: ek.array3d[ek.float32],
    bind_triangle_vertices: ek.array2d[ek.int32],
    bind_weights: ek.array2d[ek.float32],
    bind_triangle_ids: ek.array[ek.int32],
    local_offsets: ek.array2d[ek.float32],
    triangle_deformation: ek.array3d[ek.float32],
    deform_positions: ek.array3d[ek.float32],
) -> None:
    """Recover every high vertex from its low triangle and affine offset."""

    env_i, vertex_i = ek.tid()
    vertex_i0 = bind_triangle_vertices[vertex_i, 0]
    vertex_i1 = bind_triangle_vertices[vertex_i, 1]
    vertex_i2 = bind_triangle_vertices[vertex_i, 2]
    base = (
        _point_from_array(low_positions, env_i, vertex_i0) * bind_weights[vertex_i, 0]
        + _point_from_array(low_positions, env_i, vertex_i1) * bind_weights[vertex_i, 1]
        + _point_from_array(low_positions, env_i, vertex_i2) * bind_weights[vertex_i, 2]
    )
    triangle_i = bind_triangle_ids[vertex_i]
    position = base + ek.vec3(
        triangle_deformation[env_i, triangle_i, 0] * local_offsets[vertex_i, 0]
        + triangle_deformation[env_i, triangle_i, 1] * local_offsets[vertex_i, 1]
        + triangle_deformation[env_i, triangle_i, 2] * local_offsets[vertex_i, 2],
        triangle_deformation[env_i, triangle_i, 3] * local_offsets[vertex_i, 0]
        + triangle_deformation[env_i, triangle_i, 4] * local_offsets[vertex_i, 1]
        + triangle_deformation[env_i, triangle_i, 5] * local_offsets[vertex_i, 2],
        triangle_deformation[env_i, triangle_i, 6] * local_offsets[vertex_i, 0]
        + triangle_deformation[env_i, triangle_i, 7] * local_offsets[vertex_i, 1]
        + triangle_deformation[env_i, triangle_i, 8] * local_offsets[vertex_i, 2],
    )
    deform_positions[env_i, vertex_i, 0] = position[0]
    deform_positions[env_i, vertex_i, 1] = position[1]
    deform_positions[env_i, vertex_i, 2] = position[2]


@ek.kernel
def clear_high_normals(
    normal_accumulation: ek.array2d[ek.vec3],
) -> None:
    """Clear the packed high-vertex normal accumulation buffer."""

    env_i, vertex_i = ek.tid()
    normal_accumulation[env_i, vertex_i] = ek.vec3(0.0, 0.0, 0.0)


@ek.kernel
def accumulate_high_triangle_normals(
    deform_positions: ek.array3d[ek.float32],
    high_triangle_vertices: ek.array2d[ek.int32],
    normal_accumulation: ek.array2d[ek.vec3],
) -> None:
    """Accumulate area-weighted high-triangle normals onto their vertices."""

    env_i, triangle_i = ek.tid()
    vertex_i0 = high_triangle_vertices[triangle_i, 0]
    vertex_i1 = high_triangle_vertices[triangle_i, 1]
    vertex_i2 = high_triangle_vertices[triangle_i, 2]
    point0 = _point_from_array(deform_positions, env_i, vertex_i0)
    point1 = _point_from_array(deform_positions, env_i, vertex_i1)
    point2 = _point_from_array(deform_positions, env_i, vertex_i2)
    face_normal = ek.math.cross(point1 - point0, point2 - point0)
    normal_row = normal_accumulation[env_i]
    ek.intrinsic.atomic_add(normal_row, vertex_i0, face_normal)
    ek.intrinsic.atomic_add(normal_row, vertex_i1, face_normal)
    ek.intrinsic.atomic_add(normal_row, vertex_i2, face_normal)


@ek.kernel
def normalize_high_normals(
    normal_accumulation: ek.array2d[ek.vec3],
    rest_high_normals: ek.array2d[ek.float32],
    deform_normals: ek.array3d[ek.float32],
) -> None:
    """Normalize accumulated high normals with a rest-normal fallback."""

    env_i, vertex_i = ek.tid()
    normal = normal_accumulation[env_i, vertex_i]
    normal_length = ek.math.length(normal)
    if normal_length > 1.0e-12:
        normal = normal / normal_length
    else:
        normal = ek.vec3(
            rest_high_normals[vertex_i, 0],
            rest_high_normals[vertex_i, 1],
            rest_high_normals[vertex_i, 2],
        )
        rest_length = ek.math.length(normal)
        if rest_length > 1.0e-12:
            normal = normal / rest_length
        else:
            normal = ek.vec3(0.0, 0.0, 1.0)
    deform_normals[env_i, vertex_i, 0] = normal[0]
    deform_normals[env_i, vertex_i, 1] = normal[1]
    deform_normals[env_i, vertex_i, 2] = normal[2]


__all__ = [
    "accumulate_high_triangle_normals",
    "clear_high_normals",
    "compute_triangle_deformation",
    "evaluate_affine_positions",
    "normalize_high_normals",
]
