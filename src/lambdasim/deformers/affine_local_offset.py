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

"""Compile and execute affine-local-offset softbody render deformation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import ektro as ek

from lambdasim.assets.deformable.binding import (
    SoftRenderBinding,
    read_soft_render_binding,
    replace_binding_rest_data,
)
from lambdasim.deformers.kernels import (
    accumulate_high_triangle_normals,
    clear_high_normals,
    compute_triangle_deformation,
    evaluate_affine_positions,
    normalize_high_normals,
)

if TYPE_CHECKING:
    from lambdasim.core.simdata import SimData
    from lambdasim.entities.deformable import SoftEntity


@dataclass(slots=True)
class AffineLocalOffsetRuntime:
    """Own the high-model output fields and reusable deformer scratch."""

    desc: SoftRenderBinding
    """Compiled soft render binding description."""
    deform_positions: ek.EkArray
    """Output high-vertex position buffer."""
    deform_normals: ek.EkArray
    """Output high-vertex normal buffer."""
    triangle_deformation: ek.EkArray
    """Per-triangle deformation scratch buffer."""
    normal_accumulation: ek.EkArray
    """Scratch buffer accumulating transformed normals."""
    device: str
    """Device on which scratch and output buffers reside."""

    def evaluate(self, *, low_positions: ek.EkArray) -> None:
        """Publish high-model positions and normals for the current low state."""

        if not isinstance(low_positions, ek.EkArray):
            raise TypeError(f"{self.desc.entity_path}: low_positions must be an Ektro array")
        if tuple(low_positions.shape) == (self.desc.low_point_count, 3):
            low_positions = low_positions.view(
                ek.float32,
                shape=(1, self.desc.low_point_count, 3),
            )
        expected_low_shape = (int(self.deform_positions.shape[0]), self.desc.low_point_count, 3)
        if low_positions.dtype is not ek.float32 or tuple(low_positions.shape) != expected_low_shape:
            raise TypeError(
                f"{self.desc.entity_path}: low_positions must be float32{expected_low_shape}; "
                f"got {low_positions.dtype}{tuple(low_positions.shape)}"
            )
        if str(low_positions.device) != self.device:
            raise ValueError(
                f"{self.desc.entity_path}: low_positions must live on {self.device}, got {low_positions.device}"
            )

        ek.launch(
            compute_triangle_deformation,
            dim=(int(low_positions.shape[0]), self.desc.low_triangle_count),
            args=[
                low_positions,
                self.desc.low_triangle_vertices,
                self.desc.rest_basis_inverse,
                self.triangle_deformation,
            ],
            device=self.device,
        )
        ek.launch(
            evaluate_affine_positions,
            dim=(int(low_positions.shape[0]), self.desc.high_point_count),
            args=[
                low_positions,
                self.desc.bind_triangle_vertices,
                self.desc.bind_weights,
                self.desc.bind_triangle_ids,
                self.desc.local_offsets,
                self.triangle_deformation,
                self.deform_positions,
            ],
            device=self.device,
        )
        ek.launch(
            clear_high_normals,
            dim=(int(low_positions.shape[0]), self.desc.high_point_count),
            args=[self.normal_accumulation],
            device=self.device,
        )
        ek.launch(
            accumulate_high_triangle_normals,
            dim=(int(low_positions.shape[0]), self.desc.high_triangle_count),
            args=[
                self.deform_positions,
                self.desc.high_triangle_vertices,
                self.normal_accumulation,
            ],
            device=self.device,
        )
        ek.launch(
            normalize_high_normals,
            dim=(int(low_positions.shape[0]), self.desc.high_point_count),
            args=[
                self.normal_accumulation,
                self.desc.rest_high_normals,
                self.deform_normals,
            ],
            device=self.device,
        )

    def close(self) -> None:
        """Release references owned by this runtime."""

        self.deform_positions = None  # type: ignore[assignment]
        self.deform_normals = None  # type: ignore[assignment]
        self.triangle_deformation = None  # type: ignore[assignment]
        self.normal_accumulation = None  # type: ignore[assignment]


def compile_affine_local_offset(
    entity: SoftEntity,
    *,
    sim_data: SimData,
    low_positions: ek.EkArray,
) -> AffineLocalOffsetRuntime | None:
    """Compile one embedded high-model binding for a SoftEntity."""

    if entity.render_binding_path is None:
        return None
    if not entity.render_mesh_paths:
        raise ValueError(f"{entity.path}: bound soft entity requires at least one RenderMesh")
    asset = entity.asset_for(0)
    if asset is None:
        raise ValueError(f"{entity.path}: soft entity has no Asset")

    binding = read_soft_render_binding(
        asset,
        entity_path=entity.path,
        simulation_mesh_path=entity.simulation_mesh_path,
        render_mesh_paths=entity.render_mesh_paths,
        device=sim_data.device,
    )
    if binding is None:
        raise ValueError(f"{entity.path}: render_binding_path is set but no binding record was found")
    if binding.path != entity.render_binding_path:
        raise ValueError(
            f"{entity.path}: binding path changed from {entity.render_binding_path!r} to {binding.path!r}"
        )
    _validate_env_bindings(entity, sim_data=sim_data, reference=binding)

    mount = _mount_matrix(entity._spec.initial_transform, num_envs=sim_data.num_envs)
    rest_low = _transform_view_points(asset, entity.simulation_mesh_path, mount=mount, device=sim_data.device)
    rest_high = _combine_high_points(asset, entity, mount=mount, device=sim_data.device)
    local_offsets = _recompute_local_offsets(binding, rest_low=rest_low, rest_high=rest_high, device=sim_data.device)
    rest_basis_inverse = _recompute_rest_basis(
        binding,
        rest_low=rest_low,
        device=sim_data.device,
    )

    if not isinstance(low_positions, ek.EkArray):
        raise TypeError(f"{entity.path}: low positions must be an Ektro array")
    if tuple(low_positions.shape) == (binding.low_point_count, 3):
        low_positions = low_positions.view(
            ek.float32,
            shape=(1, binding.low_point_count, 3),
        )
    if low_positions.dtype is not ek.float32 or tuple(low_positions.shape) != (
        sim_data.num_envs,
        binding.low_point_count,
        3,
    ):
        raise ValueError(
            f"{entity.path}: low positions must be float32"
            f"({sim_data.num_envs}, {binding.low_point_count}, 3); "
            f"got {low_positions.dtype}{tuple(low_positions.shape)}"
        )
    if str(low_positions.device) != sim_data.device:
        raise ValueError(f"{entity.path}: low positions must live on {sim_data.device}")

    deform_positions = ek.empty(
        (sim_data.num_envs, binding.high_point_count, 3),
        dtype=ek.float32,
        device=sim_data.device,
    )
    rest_high_scalars = rest_high.view(
        ek.float32,
        shape=(binding.high_point_count, 3),
    )
    for env_id in range(sim_data.num_envs):
        ek.copy(deform_positions[env_id], rest_high_scalars)
    deform_normals = ek.zeros(
        (sim_data.num_envs, binding.high_point_count, 3),
        dtype=ek.float32,
        device=sim_data.device,
    )
    triangle_deformation = ek.zeros(
        (sim_data.num_envs, binding.low_triangle_count, 9),
        dtype=ek.float32,
        device=sim_data.device,
    )
    normal_accumulation = ek.zeros(
        (sim_data.num_envs, binding.high_point_count),
        dtype=ek.vec3,
        device=sim_data.device,
    )
    rest_high_normals = ek.zeros((binding.high_point_count, 3), dtype=ek.float32, device=sim_data.device)
    ek.launch(
        clear_high_normals,
        dim=(sim_data.num_envs, binding.high_point_count),
        args=[normal_accumulation],
        device=sim_data.device,
    )
    ek.launch(
        accumulate_high_triangle_normals,
        dim=(sim_data.num_envs, binding.high_triangle_count),
        args=[deform_positions, binding.high_triangle_vertices, normal_accumulation],
        device=sim_data.device,
    )
    ek.launch(
        normalize_high_normals,
        dim=(sim_data.num_envs, binding.high_point_count),
        args=[normal_accumulation, rest_high_normals, deform_normals],
        device=sim_data.device,
    )
    for env_id in range(sim_data.num_envs):
        ek.copy(deform_normals[env_id], rest_high_normals)

    binding = replace_binding_rest_data(
        binding,
        local_offsets=local_offsets,
        rest_basis_inverse=rest_basis_inverse,
        rest_high_normals=rest_high_normals,
    )
    runtime = AffineLocalOffsetRuntime(
        desc=binding,
        deform_positions=deform_positions,
        deform_normals=deform_normals,
        triangle_deformation=triangle_deformation,
        normal_accumulation=normal_accumulation,
        device=sim_data.device,
    )
    runtime.evaluate(low_positions=low_positions)
    return runtime


def _validate_env_bindings(
    entity: SoftEntity,
    *,
    sim_data: SimData,
    reference: SoftRenderBinding,
) -> None:
    for env_id in range(1, sim_data.num_envs):
        asset = entity.asset_for(env_id)
        if asset is None:
            raise ValueError(f"{entity.path}: ENV {env_id} has no Asset")
        candidate = read_soft_render_binding(
            asset,
            entity_path=entity.path,
            simulation_mesh_path=entity.simulation_mesh_path,
            render_mesh_paths=entity.render_mesh_paths,
            device="cpu",
        )
        if candidate is None:
            raise ValueError(f"{entity.path}: ENV {env_id} has no render binding")
        if (
            candidate.path,
            candidate.render_mesh_paths,
            candidate.high_mesh_vertex_offsets,
            candidate.low_point_count,
            candidate.low_triangle_count,
            candidate.high_triangle_count,
        ) != (
            reference.path,
            reference.render_mesh_paths,
            reference.high_mesh_vertex_offsets,
            reference.low_point_count,
            reference.low_triangle_count,
            reference.high_triangle_count,
        ):
            raise ValueError(f"{entity.path}: ENV {env_id} has incompatible binding or render topology")


def _axis_matrix(up_axis: str) -> ek.mat44:
    matrix = ek.math.identity(ek.mat44)
    if str(up_axis).upper() == "Z":
        return matrix
    if str(up_axis).upper() == "Y":
        matrix[1, 1] = 0.0
        matrix[1, 2] = -1.0
        matrix[2, 1] = 1.0
        matrix[2, 2] = 0.0
        return matrix
    raise NotImplementedError(f"unsupported source up axis {up_axis!r}")


def _mount_matrix(value: object, *, num_envs: int) -> ek.mat44:
    matrix = ek.math.identity(ek.mat44)
    if value is None:
        return matrix
    if (
        isinstance(value, Sequence)
        and len(value) == num_envs
        and all(
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes, bytearray))
            and len(item) == 3
            for item in value
        )
    ):
        return matrix
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError("initial_transform must be pose7 or (position, quaternion_xyzw)")
    if len(value) == 7 and all(isinstance(item, (int, float)) for item in value):
        position, quaternion = value[:3], value[3:]
    elif (
        len(value) == 2
        and isinstance(value[0], Sequence)
        and isinstance(value[1], Sequence)
        and len(value[0]) == 3
        and len(value[1]) == 4
    ):
        position, quaternion = value
    else:
        raise ValueError("bound soft entity initial_transform must be one common pose7")
    position = tuple(float(item) for item in position)
    quaternion = tuple(float(item) for item in quaternion)
    if not all(math.isfinite(item) for item in (*position, *quaternion)):
        raise ValueError("initial_transform must contain finite values")
    rotation = ek.math.quat_to_matrix(ek.math.normalize(ek.quat(*quaternion)))
    for row in range(3):
        for column in range(3):
            matrix[row, column] = rotation[row, column]
    matrix[0, 3] = position[0]
    matrix[1, 3] = position[1]
    matrix[2, 3] = position[2]
    return matrix


def _view_matrix(asset, view_path: str) -> ek.mat44:
    domain = asset.geo_domain
    if domain is None:
        raise ValueError(f"{asset.source_uri}: requires a GeoDomain")
    matches = [
        view_id
        for view_id in range(domain.num_geo_views())
        if domain.get_view(view_id).path == view_path
    ]
    if len(matches) != 1:
        raise ValueError(f"{asset.source_uri}: expected one Mesh view at {view_path!r}")
    handle = domain.get_view_handle(matches[0])
    node_id = handle.desc.xform_node_id
    world = ek.math.identity(ek.mat44) if node_id is None else handle._domain.get_world_transform(node_id)
    stage = domain.metadata.get("usd_stage", {})
    return _axis_matrix(str(stage.get("up_axis", "Z"))) @ world


def _view_points(asset, view_path: str, *, device: str) -> ek.EkArray:
    domain = asset.geo_domain
    if domain is None:
        raise ValueError(f"{asset.source_uri}: requires a GeoDomain")
    matches = [
        view_id
        for view_id in range(domain.num_geo_views())
        if domain.get_view(view_id).path == view_path
    ]
    if len(matches) != 1:
        raise ValueError(f"{asset.source_uri}: expected one Mesh view at {view_path!r}")
    handle = domain.get_view_handle(matches[0])
    name = "__ektro_origin_P" if handle.has_point_attrib("__ektro_origin_P") else "P"
    return ek.clone(handle.point_attrib(name), device=device)


def _transform_points(points: ek.EkArray, matrix: ek.mat44, *, device: str) -> ek.EkArray:
    """Apply a host-stage transform without introducing a new production kernel."""

    source = points.to_list()
    result = []
    for point in source:
        value = matrix @ ek.vec4(float(point[0]), float(point[1]), float(point[2]), 1.0)
        result.append((float(value[0]), float(value[1]), float(value[2])))
    return ek.array(result, dtype=ek.vec3, device=device)


def _transform_view_points(asset, view_path: str, *, mount: ek.mat44, device: str) -> ek.EkArray:
    points = _view_points(asset, view_path, device="cpu")
    return _transform_points(points, mount @ _view_matrix(asset, view_path), device=device)


def _combine_high_points(
    asset,
    entity: SoftEntity,
    *,
    mount: ek.mat44,
    device: str,
) -> ek.EkArray:
    groups = []
    for path in entity.render_mesh_paths:
        points = _transform_points(
            _view_points(asset, path, device="cpu"),
            mount @ _view_matrix(asset, path),
            device="cpu",
        )
        groups.extend(tuple(points.to_list()))
    return ek.array(groups, dtype=ek.vec3, device=device)


def _recompute_local_offsets(
    binding: SoftRenderBinding,
    *,
    rest_low: ek.EkArray,
    rest_high: ek.EkArray,
    device: str,
) -> ek.EkArray:
    low = rest_low.to_list()
    high = rest_high.to_list()
    triangle_rows = binding.bind_triangle_vertices.to_list()
    weight_rows = binding.bind_weights.to_list()
    offsets = []
    for vertex_id, high_point in enumerate(high):
        triangle = triangle_rows[vertex_id]
        weights = weight_rows[vertex_id]
        base = tuple(
            sum(float(weights[corner]) * float(low[int(triangle[corner])][axis]) for corner in range(3))
            for axis in range(3)
        )
        offsets.append(tuple(float(high_point[axis]) - base[axis] for axis in range(3)))
    return ek.array(offsets, dtype=ek.float32, device=device)


def _recompute_rest_basis(
    binding: SoftRenderBinding,
    *,
    rest_low: ek.EkArray,
    device: str,
) -> ek.EkArray:
    low = rest_low.to_list()
    result: list[tuple[float, ...]] = []
    for triangle_id, triangle in enumerate(binding.low_triangle_vertices.to_list()):
        point0 = tuple(float(value) for value in low[int(triangle[0])])
        point1 = tuple(float(value) for value in low[int(triangle[1])])
        point2 = tuple(float(value) for value in low[int(triangle[2])])
        edge_a = tuple(point1[axis] - point0[axis] for axis in range(3))
        edge_b = tuple(point2[axis] - point0[axis] for axis in range(3))
        normal = _cross(edge_a, edge_b)
        length = math.sqrt(sum(value * value for value in normal))
        if length <= 1.0e-12:
            raise ValueError(f"{binding.entity_path}: low triangle {triangle_id} is degenerate in rest pose")
        normal = tuple(value / length for value in normal)
        basis = ek.mat33(
            (edge_a[0], edge_b[0], normal[0]),
            (edge_a[1], edge_b[1], normal[1]),
            (edge_a[2], edge_b[2], normal[2]),
        )
        inverse = ek.math.inverse(basis)
        result.append(tuple(float(inverse[row, column]) for row in range(3) for column in range(3)))
    return ek.array(result, dtype=ek.float32, device=device).view(
        ek.float32,
        shape=(len(result), 3, 3),
    )


def _cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


__all__ = ["AffineLocalOffsetRuntime", "compile_affine_local_offset"]
