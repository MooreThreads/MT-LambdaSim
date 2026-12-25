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

"""Compile v0.7 SimMesh, constraints and rigid colliders for packed XPBD."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import ektro as ek

from lambdasim.assets.registry import Asset
from lambdasim.assets.rigid.description import CollisionGeom, RigidEntityDesc
from lambdasim.assets.rigid.selection import RigidSelection, select_rigid_description
from lambdasim.entities.deformable import SoftEntity
from lambdasim.solvers.xpbd.description import (
    XPBDClothSpec,
    XPBDColliderBinding,
    XPBDConstraintTemplateSignature,
    XPBDSceneDesc,
    XPBDTopologyKey,
    XPBDTopologyTemplate,
)
from lambdasim.solvers.xpbd.kernels import scale_constraint_stiffness, transform_vec3
from lambdasim.solvers.xpbd.options import XPBDConfig

if TYPE_CHECKING:
    from lambdasim.scene.scene import Scene


@dataclass(frozen=True, slots=True)
class _Surface:
    positions: tuple[tuple[float, float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]
    margins: tuple[float, ...]
    gaps: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _ColliderVariantSignature:
    point_count: int
    primitive_count: int
    vertex_count: int
    vertex_indices: tuple[int, ...]
    primitive_types: tuple[int, ...]
    positions: tuple[float, ...]
    max_eta: tuple[float, ...]
    body_columns: tuple[int, ...]


def _asset_for_env(scene: Scene, entity: SoftEntity, env_id: int) -> Asset:
    del scene
    asset = entity.asset_for(env_id)
    if asset is None:
        raise ValueError(f"{entity.path}: soft entity has no Asset")
    return asset


def _exact_mesh_view(asset: Any, path: str, *, label: str) -> ek.GeoViewHandle:
    domain = asset.geo_domain
    if domain is None:
        raise ValueError(f"{label}: requires a GeoDomain")
    selected = []
    for view_id in range(domain.num_geo_views()):
        view = domain.get_view(view_id)
        if view.path == path:
            selected.append(view_id)
    if len(selected) != 1:
        raise ValueError(f"{label}: expected exactly one view at {path!r}, found {len(selected)}")
    view_id = selected[0]
    view = domain.get_view(view_id)
    if view.attributes.get("usd_geometry_type") != "Mesh":
        raise ValueError(f"{label}: {path!r} is not a Mesh")
    return domain.get_view_handle(view_id)


def _single_constraint_view(asset: Any, *, label: str) -> ek.GeoViewHandle:
    domain = asset.geo_domain
    if domain is None:
        raise ValueError(f"{label}: constraint asset requires a GeoDomain")
    selected = [
        view_id
        for view_id in range(domain.num_geo_views())
        if domain.get_view(view_id).attributes.get("usd_geometry_type") == "BasisCurves"
    ]
    if len(selected) != 1:
        raise ValueError(f"{label}: expected exactly one BasisCurves view, found {len(selected)}")
    return domain.get_view_handle(selected[0])


def _world_matrix(handle: ek.GeoViewHandle) -> ek.mat44:
    node_id = handle.desc.xform_node_id
    if node_id is None:
        return ek.math.identity(ek.mat44)
    return handle._domain.get_world_transform(node_id)


def _axis_matrix(up_axis: str) -> ek.mat44:
    axis = str(up_axis).upper()
    matrix = ek.math.identity(ek.mat44)
    if axis == "Z":
        return matrix
    if axis == "Y":
        matrix[1, 1] = 0.0
        matrix[1, 2] = -1.0
        matrix[2, 1] = 1.0
        matrix[2, 2] = 0.0
        return matrix
    raise NotImplementedError(f"unsupported source up axis {up_axis!r}")


def _pose_matrix(position: Sequence[float], quaternion: Sequence[float]) -> ek.mat44:
    if len(position) != 3 or len(quaternion) != 4:
        raise ValueError("initial_transform requires position[3] and quaternion_xyzw[4]")
    cos_terms = tuple(float(value) for value in position)
    quat_terms = tuple(float(value) for value in quaternion)
    if not all(math.isfinite(value) for value in (*cos_terms, *quat_terms)):
        raise ValueError("initial_transform must contain finite values")
    norm2 = sum(value * value for value in quat_terms)
    if norm2 <= 1.0e-24:
        raise ValueError("initial_transform quaternion must be non-zero")
    rotation = ek.math.quat_to_matrix(ek.math.normalize(ek.quat(*quat_terms)))
    matrix = ek.math.identity(ek.mat44)
    for row in range(3):
        for column in range(3):
            matrix[row, column] = rotation[row, column]
    matrix[0, 3] = cos_terms[0]
    matrix[1, 3] = cos_terms[1]
    matrix[2, 3] = cos_terms[2]
    return matrix


def _split_initial_transform(value: Any, *, num_envs: int) -> tuple[ek.mat44, tuple[tuple[float, float, float], ...]]:
    if value is None:
        return ek.math.identity(ek.mat44), ((0.0, 0.0, 0.0),) * num_envs
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError("initial_transform must be pose7 or per-ENV translations")
    if len(value) == 7 and all(isinstance(item, (int, float)) for item in value):
        return _pose_matrix(value[:3], value[3:]), ((0.0, 0.0, 0.0),) * num_envs
    if len(value) == 2 and all(isinstance(item, Sequence) and not isinstance(item, (str, bytes)) for item in value):
        position, quaternion = value
        if len(position) == 3 and len(quaternion) == 4:
            return _pose_matrix(position, quaternion), ((0.0, 0.0, 0.0),) * num_envs
    if len(value) == num_envs and all(
        isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 3 for item in value
    ):
        origins = tuple(tuple(float(component) for component in item) for item in value)
        if not all(math.isfinite(component) for origin in origins for component in origin):
            raise ValueError("per-ENV initial translations must be finite")
        return ek.math.identity(ek.mat44), origins
    raise ValueError(
        "initial_transform supports pose7, (position, quaternion_xyzw), or one three-component translation per ENV"
    )


def _transform_points(source: ek.EkArray, matrix: ek.mat44, *, device: str, homogeneous_w: float):
    if source.dtype is not ek.vec3:
        raise TypeError("source points must use dtype ek.vec3")
    values = ek.clone(source, device=device)
    transformed = ek.empty(values.shape, dtype=ek.vec3, device=device)
    ek.launch(
        transform_vec3,
        dim=int(values.shape[0]),
        args=[values, matrix, homogeneous_w, transformed],
        device=device,
    )
    return transformed


def _point_attribute(handle: ek.GeoViewHandle, names: tuple[str, ...], *, device: str) -> ek.EkArray:
    for name in names:
        if handle.has_point_attrib(name):
            return ek.clone(handle.point_attrib(name), device=device)
    raise ValueError(f"{handle.desc.path}: missing point attribute; expected one of {names}")


def _point_name(handle: ek.GeoViewHandle) -> str:
    return "__ektro_origin_P" if handle.has_point_attrib("__ektro_origin_P") else "P"


def _topology_arrays(handle: ek.GeoViewHandle, *, device: str):
    indices = ek.clone(handle.intrinsic_attrib("vertex_point_indices"), device=device)
    offsets = ek.clone(handle.intrinsic_attrib("primitive_vertex_offsets"), device=device)
    primitive_type = ek.clone(handle.intrinsic_attrib("primitive_type"), device=device)
    if indices.dtype is not ek.int32:
        indices = indices.astype(ek.int32)
    if offsets.dtype is not ek.int32:
        offsets = offsets.astype(ek.int32)
    return indices, offsets, primitive_type


def _build_topology(
    handle: ek.GeoViewHandle,
    *,
    initial_points: ek.EkArray,
    velocities: ek.EkArray,
    device: str,
) -> ek.Geometry:
    indices, offsets, primitive_type = _topology_arrays(handle, device=device)
    arities = [int(offsets[index + 1]) - int(offsets[index]) for index in range(int(handle.num_primitives()))]
    if not arities or any(arity != 3 for arity in arities):
        raise NotImplementedError(f"{handle.desc.path}: packed XPBD requires triangle SimMesh topology")

    geometry = ek.Geometry(device=device)
    geometry.header.points = int(handle.num_points())
    geometry.header.primitives = int(handle.num_primitives())
    geometry.header.vertices = int(handle.num_vertices())
    geometry.point_attribs = {
        "P": initial_points,
        "v": velocities,
        "mass": _point_attribute(handle, ("mass",), device=device),
        "pscale": _point_attribute(handle, ("pscale",), device=device),
    }
    for name in ("dragnormal", "dragtangent"):
        if handle.has_point_attrib(name):
            geometry.point_attribs[name] = ek.clone(handle.point_attrib(name), device=device)
    if handle.has_primitive_attrib("maxEta"):
        geometry.primitive_attribs["maxEta"] = ek.clone(
            handle.primitive_attrib("maxEta"),
            device=device,
        )
    else:
        geometry.primitive_attribs["maxEta"] = ek.zeros(
            (int(handle.num_primitives()),),
            dtype=ek.float32,
            device=device,
        )
    geometry.intrinsic_attribs = {
        "vertex_point_indices": indices,
        "primitive_vertex_offsets": offsets,
        "primitive_type": primitive_type,
    }
    if handle.has_intrinsic_attrib("primitive_closed"):
        geometry.intrinsic_attribs["primitive_closed"] = ek.clone(
            handle.intrinsic_attrib("primitive_closed"),
            device=device,
        )
    return geometry


def _bind_constraint_points(
    constraint_points: tuple[tuple[float, float, float], ...],
    cloth_points: tuple[tuple[float, float, float], ...],
    *,
    tolerance: float = 1.0e-6,
) -> tuple[int, ...]:
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, point in enumerate(cloth_points):
        key = tuple(round(value / tolerance) for value in point)
        buckets.setdefault(key, []).append(index)
    offsets = tuple((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1))
    result = []
    cache: dict[tuple[float, float, float], int] = {}
    for point in constraint_points:
        cached = cache.get(point)
        if cached is not None:
            result.append(cached)
            continue
        center = tuple(round(value / tolerance) for value in point)
        matches = []
        for dx, dy, dz in offsets:
            key = (center[0] + dx, center[1] + dy, center[2] + dz)
            for candidate in buckets.get(key, ()):
                other = cloth_points[candidate]
                distance2 = sum((point[index] - other[index]) ** 2 for index in range(3))
                if distance2 <= tolerance * tolerance:
                    matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"constraint point {point!r} matched {len(matches)} cloth points")
        cache[point] = matches[0]
        result.append(matches[0])
    return tuple(result)


def _constraint_attribute(handle: ek.GeoViewHandle, name: str, *, device: str) -> ek.EkArray:
    if not handle.has_primitive_attrib(name):
        raise ValueError(f"{handle.desc.path}: missing constraint primitive attribute {name!r}")
    return ek.clone(handle.primitive_attrib(name), device=device)


def _scale_constraint_stiffness(
    source: ek.EkArray,
    constraint_types: ek.EkArray,
    *,
    distance_scale: float,
    bend_scale: float,
    device: str,
) -> ek.EkArray:
    if distance_scale == 1.0 and bend_scale == 1.0:
        return ek.clone(source, device=device)
    scaled = ek.empty(source.shape, dtype=ek.float32, device=device)
    ek.launch(
        scale_constraint_stiffness,
        dim=int(source.shape[0]),
        args=[source, constraint_types, distance_scale, bend_scale, scaled],
        device=device,
    )
    return scaled


def _build_constraints(
    constraint_handle: ek.GeoViewHandle,
    *,
    mapping_points: ek.EkArray,
    geometry_points: ek.EkArray,
    axis_matrix: ek.mat44,
    distance_stiffness_scale: float,
    bend_stiffness_scale: float,
    device: str,
) -> tuple[ek.Geometry, tuple[int, ...]]:
    constraint_world = _world_matrix(constraint_handle)
    transformed_constraint = _transform_points(
        _point_attribute(constraint_handle, (_point_name(constraint_handle),), device=device),
        axis_matrix @ constraint_world,
        device=device,
        homogeneous_w=1.0,
    )
    point_map = _bind_constraint_points(
        tuple(tuple(float(value) for value in point) for point in transformed_constraint.to_list()),
        tuple(tuple(float(value) for value in point) for point in mapping_points.to_list()),
    )
    source_indices, source_offsets, source_primitive_type = _topology_arrays(
        constraint_handle,
        device=device,
    )
    remapped_indices = [point_map[int(index)] for index in source_indices.to_list()]
    types = _constraint_attribute(constraint_handle, "axSolidConstraintType", device=device)
    if any(int(value) not in {1, 2} for value in types.to_list()):
        raise NotImplementedError("v0.7 XPBD supports distance and bending constraints")
    stiffness = _scale_constraint_stiffness(
        _constraint_attribute(constraint_handle, "stiffness", device=device),
        types,
        distance_scale=distance_stiffness_scale,
        bend_scale=bend_stiffness_scale,
        device=device,
    )
    compress_stiffness = (
        _scale_constraint_stiffness(
            _constraint_attribute(constraint_handle, "compressstiffness", device=device),
            types,
            distance_scale=distance_stiffness_scale,
            bend_scale=bend_stiffness_scale,
            device=device,
        )
        if constraint_handle.has_primitive_attrib("compressstiffness")
        else ek.clone(stiffness, device=device)
    )
    geometry = ek.Geometry(device=device)
    geometry.header.points = int(geometry_points.shape[0])
    geometry.header.primitives = int(constraint_handle.num_primitives())
    geometry.header.vertices = len(remapped_indices)
    geometry.point_attribs = {"P": geometry_points}
    geometry.primitive_attribs = {
        "axSolidConstraintType": types,
        "restlength": _constraint_attribute(constraint_handle, "restlength", device=device),
        "stiffness": stiffness,
        "compressstiffness": compress_stiffness,
        "dampingratio": _constraint_attribute(constraint_handle, "dampingratio", device=device),
        "color": _constraint_attribute(constraint_handle, "color", device=device),
    }
    geometry.intrinsic_attribs = {
        "vertex_point_indices": ek.array(remapped_indices, dtype=ek.int32, device=device),
        "primitive_vertex_offsets": source_offsets,
        "primitive_type": source_primitive_type,
    }
    if constraint_handle.has_intrinsic_attrib("primitive_closed"):
        geometry.intrinsic_attribs["primitive_closed"] = ek.clone(
            constraint_handle.intrinsic_attrib("primitive_closed"),
            device=device,
        )
    return geometry, tuple(remapped_indices)


def _digest(values: Sequence[int]) -> bytes:
    return hashlib.sha256(repr(tuple(int(value) for value in values)).encode("ascii")).digest()


def _array_digest(values: ek.EkArray) -> bytes:
    """Return a stable digest for an Ektro array's dtype, shape, and payload."""

    array = values.to_numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(repr(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.digest()


def _require_finite(values: ek.EkArray, *, label: str) -> None:
    array = values.to_numpy()
    if array.size == 0:
        return
    minimum = float(array.min())
    maximum = float(array.max())
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        raise ValueError(f"{label} must contain only finite values")


def _color_offsets(colors: Sequence[int], *, primitive_count: int) -> tuple[int, ...]:
    if len(colors) != primitive_count:
        raise ValueError("constraint color count does not match primitive count")
    if any(value < 0 for value in colors):
        raise ValueError("constraint colors must be non-negative")
    if any(colors[index] < colors[index - 1] for index in range(1, len(colors))):
        raise ValueError("constraint colors must be sorted")
    starts = [0]
    for index in range(1, len(colors)):
        if colors[index] != colors[index - 1]:
            starts.append(index)
    starts.append(primitive_count)
    return tuple(starts)


def constraint_template_signature(
    *,
    scene: Scene,
    entity: SoftEntity,
    constraint_source: Any,
    env_id: int,
    distance_stiffness_scale: float = 1.0,
    bend_stiffness_scale: float = 1.0,
    device: str = "cpu",
) -> XPBDConstraintTemplateSignature:
    """Compile one constraint source into a path-independent semantic signature."""

    if not 0 <= int(env_id) < scene.num_envs:
        raise ValueError(f"env_id {env_id} lies outside [0, {scene.num_envs})")
    if float(distance_stiffness_scale) < 0.0:
        raise ValueError("distance_stiffness_scale must be nonnegative")
    if float(bend_stiffness_scale) < 0.0:
        raise ValueError("bend_stiffness_scale must be nonnegative")

    mesh_asset = _asset_for_env(scene, entity, int(env_id))
    domain = mesh_asset.geo_domain
    if domain is None:
        raise ValueError(f"{entity.path}[{env_id}]: requires a GeoDomain")
    stage = domain.metadata.get("usd_stage", {})
    if not math.isclose(
        float(stage.get("meters_per_unit", 1.0)),
        1.0,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise NotImplementedError(
            f"{entity.path}[{env_id}]: XPBD requires meters_per_unit=1"
        )
    axis = _axis_matrix(str(stage.get("up_axis", "Z")))
    mesh = _exact_mesh_view(
        mesh_asset,
        entity.simulation_mesh_path,
        label=f"{entity.path}[{env_id}]",
    )
    rest_source = _point_attribute(mesh, (_point_name(mesh),), device=device)
    rest_points = _transform_points(
        rest_source,
        axis @ _world_matrix(mesh),
        device=device,
        homogeneous_w=1.0,
    )
    initial_source = _point_attribute(mesh, ("P",), device=device)
    initial_points = _transform_points(
        initial_source,
        axis @ _world_matrix(mesh),
        device=device,
        homogeneous_w=1.0,
    )
    mass = _point_attribute(mesh, ("mass",), device=device)
    pscale = _point_attribute(mesh, ("pscale",), device=device)
    triangle_indices, _, _ = _topology_arrays(mesh, device=device)

    constraint_asset = scene._load_one_source(
        constraint_source,
        load_cameras=False,
    )
    constraint_handle = _single_constraint_view(
        constraint_asset,
        label=f"{entity.path}[{env_id}]:constraints",
    )
    constraint, remapped_indices = _build_constraints(
        constraint_handle,
        mapping_points=rest_points,
        geometry_points=initial_points,
        axis_matrix=axis,
        distance_stiffness_scale=float(distance_stiffness_scale),
        bend_stiffness_scale=float(bend_stiffness_scale),
        device=device,
    )
    offsets = constraint.intrinsic_attribs["primitive_vertex_offsets"]
    primitive_type = constraint.intrinsic_attribs["primitive_type"]
    for name, values in (
        ("constraint restlength", constraint.primitive_attribs["restlength"]),
        ("constraint stiffness", constraint.primitive_attribs["stiffness"]),
        (
            "constraint compression stiffness",
            constraint.primitive_attribs["compressstiffness"],
        ),
        ("constraint damping", constraint.primitive_attribs["dampingratio"]),
    ):
        _require_finite(values, label=f"{entity.path}[{env_id}] {name}")

    return XPBDConstraintTemplateSignature(
        mesh_points_key=_array_digest(rest_points),
        triangle_indices_key=_array_digest(triangle_indices),
        mass_key=_array_digest(mass),
        pscale_key=_array_digest(pscale),
        constraint_count=int(constraint.num_primitives()),
        constraint_indices_key=_digest(remapped_indices),
        constraint_offsets_key=_array_digest(offsets),
        constraint_primitive_type_key=_array_digest(primitive_type),
        constraint_types_key=_array_digest(
            constraint.primitive_attribs["axSolidConstraintType"]
        ),
        constraint_restlength_key=_array_digest(
            constraint.primitive_attribs["restlength"]
        ),
        constraint_stiffness_key=_array_digest(
            constraint.primitive_attribs["stiffness"]
        ),
        constraint_compress_stiffness_key=_array_digest(
            constraint.primitive_attribs["compressstiffness"]
        ),
        constraint_damping_key=_array_digest(
            constraint.primitive_attribs["dampingratio"]
        ),
        constraint_color_key=_array_digest(
            constraint.primitive_attribs["color"]
        ),
    )


def _topology_key(
    topology: ek.Geometry,
    constraint: ek.Geometry,
    remapped_indices: tuple[int, ...],
) -> XPBDTopologyKey:
    triangles = topology.vertex_point_indices().to_list()
    types = constraint.primitive_attribs["axSolidConstraintType"].to_list()
    colors = constraint.primitive_attribs["color"].to_list()
    return XPBDTopologyKey(
        point_count=int(topology.num_points()),
        triangle_indices_key=_digest(triangles),
        constraint_count=int(constraint.num_primitives()),
        constraint_indices_key=_digest(remapped_indices),
        constraint_types_key=_digest(types),
        constraint_color_offsets=_color_offsets(
            colors,
            primitive_count=int(constraint.num_primitives()),
        ),
        collider_topology_key=b"",
    )


def _validate_variant_topologies(
    scene: Scene,
    entity: SoftEntity,
    *,
    expected: tuple[int, tuple[int, ...], tuple[Any, ...], tuple[float, ...], tuple[float, ...]],
) -> None:
    for env_id in range(scene.num_envs):
        asset = _asset_for_env(scene, entity, env_id)
        domain = asset.geo_domain
        if domain is None:
            raise ValueError(f"{entity.path}: ENV {env_id} requires a GeoDomain")
        stage = domain.metadata.get("usd_stage", {})
        handle = _exact_mesh_view(asset, entity.simulation_mesh_path, label=f"{entity.path}[{env_id}]")
        indices, _, _ = _topology_arrays(handle, device="cpu")
        actual = (
            int(handle.num_points()),
            tuple(int(value) for value in indices.to_list()),
            tuple(tuple(float(value) for value in point) for point in handle.point_attrib("P").to_list()),
            tuple(float(value) for value in handle.point_attrib("mass").to_list()),
            tuple(float(value) for value in handle.point_attrib("pscale").to_list()),
        )
        if actual != expected:
            raise ValueError(f"{entity.path}: ENV {env_id} has incompatible SimMesh topology or physical attributes")
        if (
            str(stage.get("up_axis", "Z")).upper()
            != str(
                _asset_for_env(scene, entity, 0).geo_domain.metadata.get("usd_stage", {}).get("up_axis", "Z")
            ).upper()
        ):
            raise ValueError(f"{entity.path}: ENV {env_id} has an incompatible up axis")


def _surface_from_geom(geom: CollisionGeom) -> _Surface:
    kind = geom.geom_type.lower()
    if kind == "mesh":
        positions = tuple(
            (geom.mesh_vertices[index], geom.mesh_vertices[index + 1], geom.mesh_vertices[index + 2])
            for index in range(0, len(geom.mesh_vertices), 3)
        )
        triangles = tuple(
            (geom.mesh_faces[index], geom.mesh_faces[index + 1], geom.mesh_faces[index + 2])
            for index in range(0, len(geom.mesh_faces), 3)
        )
    elif kind in {"box", "cube"}:
        hx, hy, hz = geom.size
        positions = tuple((sx * hx, sy * hy, sz * hz) for sz in (-1.0, 1.0) for sy in (-1.0, 1.0) for sx in (-1.0, 1.0))
        triangles = (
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
    elif kind == "sphere":
        segments, rings = 32, 16
        radius = geom.size[0]
        positions = [(0.0, 0.0, radius)]
        for ring in range(1, rings):
            theta = math.pi * ring / rings
            ring_radius = radius * math.sin(theta)
            z = radius * math.cos(theta)
            positions.extend(
                (
                    ring_radius * math.cos(2.0 * math.pi * index / segments),
                    ring_radius * math.sin(2.0 * math.pi * index / segments),
                    z,
                )
                for index in range(segments)
            )
        south = len(positions)
        positions.append((0.0, 0.0, -radius))
        triangles = []
        for index in range(segments):
            following = (index + 1) % segments
            triangles.append((0, 1 + index, 1 + following))
        for ring in range(rings - 2):
            start = 1 + ring * segments
            following_ring = start + segments
            for index in range(segments):
                following = (index + 1) % segments
                triangles.extend(
                    (
                        (start + index, following_ring + index, start + following),
                        (start + following, following_ring + index, following_ring + following),
                    )
                )
        last = 1 + (rings - 2) * segments
        for index in range(segments):
            following = (index + 1) % segments
            triangles.append((south, last + following, last + index))
        positions = tuple(positions)
        triangles = tuple(triangles)
    elif kind == "cylinder":
        segments = 32
        radius, half_height = geom.size
        positions = [
            (
                radius * math.cos(2.0 * math.pi * index / segments),
                radius * math.sin(2.0 * math.pi * index / segments),
                z,
            )
            for z in (-half_height, half_height)
            for index in range(segments)
        ]
        bottom = len(positions)
        positions.append((0.0, 0.0, -half_height))
        top = len(positions)
        positions.append((0.0, 0.0, half_height))
        triangles = []
        for index in range(segments):
            following = (index + 1) % segments
            triangles.extend(
                (
                    (index, following, segments + index),
                    (following, segments + following, segments + index),
                    (bottom, following, index),
                    (top, segments + index, segments + following),
                )
            )
        positions = tuple(positions)
        triangles = tuple(triangles)
    else:
        raise NotImplementedError(f"{geom.path}: unsupported collider type {geom.geom_type!r}")
    if not positions or not triangles:
        raise ValueError(f"{geom.path}: collider requires vertices and triangles")
    margin = max(0.0, float(geom.margin))
    gap = max(0.0, float(geom.gap))
    return _Surface(
        positions=positions,
        triangles=triangles,
        margins=(margin,) * len(positions),
        gaps=(gap,) * len(positions),
    )


def _transform_surface(surface: _Surface, pose: tuple[tuple[float, float, float], tuple[float, float, float, float]]):
    matrix = _pose_matrix(pose[0], pose[1])
    source = ek.array(surface.positions, dtype=ek.vec3, device="cpu")
    output = ek.empty(source.shape, dtype=ek.vec3, device="cpu")
    ek.launch(
        transform_vec3,
        dim=int(source.shape[0]),
        args=[source, matrix, 1.0, output],
        device="cpu",
    )
    return _Surface(
        positions=tuple(tuple(float(value) for value in point) for point in output.to_list()),
        triangles=surface.triangles,
        margins=surface.margins,
        gaps=surface.gaps,
    )


def _merge_surfaces(surfaces: Sequence[_Surface]) -> _Surface:
    positions = []
    triangles = []
    margins = []
    gaps = []
    for surface in surfaces:
        offset = len(positions)
        positions.extend(surface.positions)
        margins.extend(surface.margins)
        gaps.extend(surface.gaps)
        triangles.extend((left + offset, middle + offset, right + offset) for left, middle, right in surface.triangles)
    return _Surface(tuple(positions), tuple(triangles), tuple(margins), tuple(gaps))


def _select_proxy_geometries(
    config: XPBDConfig,
    description: RigidEntityDesc,
    selection: RigidSelection,
) -> tuple[tuple[str, CollisionGeom], ...]:
    bodies = {body.path: body for body in description.bodies}
    geoms = {geom.path: geom for geom in description.geoms}
    selected_geom_paths = set(selection.geom_paths)
    selected: list[tuple[str, CollisionGeom]] = []
    for proxy_name, proxy in config.rigid_colliders.items():
        if proxy.body_paths:
            for body_path in proxy.body_paths:
                if body_path not in bodies:
                    raise ValueError(f"{proxy_name}: body {body_path!r} is not in the rigid description")
                body_paths = tuple(
                    path
                    for path in selection.geom_paths
                    if geoms[path].body_path == body_path and geoms[path].collision_enabled
                )
                if not body_paths:
                    raise ValueError(f"{proxy_name}: body {body_path!r} has no selected enabled collision geometry")
                selected.extend((proxy_name, geoms[path]) for path in body_paths)
            continue

        if proxy.world_geom_paths:
            requested = proxy.world_geom_paths
            source_name = "world_geom_paths"
        else:
            requested = proxy.geometry_paths
            source_name = "geometry_paths"
        for geom_path in requested:
            if geom_path not in geoms:
                raise ValueError(f"{proxy_name}: {source_name} path {geom_path!r} is not in the rigid description")
            if geom_path not in selected_geom_paths:
                raise ValueError(
                    f"{proxy_name}: {source_name} path {geom_path!r} is not selected by src_paths/src_tags"
                )
            geom = geoms[geom_path]
            if not geom.collision_enabled:
                raise ValueError(f"{proxy_name}: {source_name} path {geom_path!r} has collision disabled")
            if proxy.world_geom_paths and geom.body_path is not None:
                raise ValueError(
                    f"{proxy_name}: world_geom_paths entry {geom_path!r} belongs to body {geom.body_path!r}"
                )
            selected.append((proxy_name, geom))
    return tuple(selected)


def xpbd_colliders_have_dynamic_geometry(
    config: XPBDConfig,
    description: RigidEntityDesc,
    selection: RigidSelection,
) -> bool:
    """Return whether any selected cloth proxy geometry belongs to a rigid body."""

    return any(geom.body_path is not None for _, geom in _select_proxy_geometries(config, description, selection))


def _compile_colliders(
    config: XPBDConfig,
    description: RigidEntityDesc | None,
    selection: RigidSelection | None,
    *,
    num_envs: int,
    device: str,
) -> tuple[ek.Geometry | None, XPBDColliderBinding | None]:
    if not config.rigid_colliders and not config.synthetic_colliders:
        return None, None
    if config.rigid_colliders and (description is None or selection is None):
        raise ValueError("rigid colliders require a compiled rigid description")
    body_columns = {path: index for index, path in enumerate(selection.body_paths)} if selection is not None else {}
    surfaces = []
    columns = []
    local_positions = []
    static_positions = []
    used_body_paths = []
    selected = (
        _select_proxy_geometries(config, description, selection)
        if config.rigid_colliders and description is not None and selection is not None
        else ()
    )
    seen_geom_paths: set[str] = set()
    for proxy_name, geom in selected:
        if geom.path in seen_geom_paths:
            raise ValueError(f"{proxy_name}: collision geometry {geom.path!r} is used by more than one proxy")
        seen_geom_paths.add(geom.path)
        surface = _transform_surface(_surface_from_geom(geom), geom.local_pose)
        surfaces.append(surface)
        if geom.body_path is None:
            columns.extend([-1] * len(surface.positions))
            local_positions.extend(((0.0, 0.0, 0.0),) * len(surface.positions))
            static_positions.extend(surface.positions)
            continue
        if geom.body_path not in body_columns:
            raise ValueError(f"{proxy_name}: body {geom.body_path!r} is not selected")
        columns.extend([body_columns[geom.body_path]] * len(surface.positions))
        local_positions.extend(surface.positions)
        static_positions.extend(((0.0, 0.0, 0.0),) * len(surface.positions))
        used_body_paths.append(geom.body_path)
    synthetic_pose_rows = []
    for synthetic_index, (proxy_name, proxy) in enumerate(config.synthetic_colliders.items()):
        if len(proxy.poses) != num_envs:
            raise ValueError(
                f"{proxy_name}: synthetic collider requires {num_envs} poses, got {len(proxy.poses)}"
            )
        synthetic_pose_rows.append(proxy.poses)
        geom = CollisionGeom(
            path=f"/__synthetic__/{proxy_name}/Collision",
            body_path=None,
            geom_type="box",
            size=proxy.half_extents,
            local_pose=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            collision_enabled=True,
            collision_group=0,
        )
        surface = _surface_from_geom(geom)
        surfaces.append(surface)
        columns.extend([-2 - synthetic_index] * len(surface.positions))
        local_positions.extend(surface.positions)
        static_positions.extend(((0.0, 0.0, 0.0),) * len(surface.positions))
    if not surfaces:
        raise ValueError("rigid colliders produced no enabled collision geometry")
    merged = _merge_surfaces(surfaces)
    indices = [component for triangle in merged.triangles for component in triangle]
    geometry = ek.Geometry(device=device)
    geometry.header.points = len(merged.positions)
    geometry.header.primitives = len(merged.triangles)
    geometry.header.vertices = len(indices)
    geometry.point_attribs = {
        "P": ek.array(merged.positions, dtype=ek.vec3, device=device),
        "pscale": ek.array(merged.margins, dtype=ek.float32, device=device),
    }
    max_eta = tuple(
        max(merged.margins[index] + merged.gaps[index] for index in triangle)
        for triangle in merged.triangles
    )
    geometry.primitive_attribs = {
        "maxEta": ek.array(max_eta, dtype=ek.float32, device=device),
    }
    geometry.intrinsic_attribs = {
        "vertex_point_indices": ek.array(indices, dtype=ek.int32, device=device),
        "primitive_vertex_offsets": ek.array(
            range(0, len(indices) + 1, 3),
            dtype=ek.int32,
            device=device,
        ),
        "primitive_type": ek.full(
            (len(merged.triangles),),
            int(ek.Topology.MESH),
            dtype=ek.uint8,
            device=device,
        ),
    }
    binding = XPBDColliderBinding(
        body_columns=ek.array(columns, dtype=ek.int32, device=device),
        local_positions=ek.array(local_positions, dtype=ek.vec3, device=device),
        static_positions=ek.array(static_positions, dtype=ek.vec3, device=device),
        body_paths=tuple(dict.fromkeys(used_body_paths)),
        body_paths_by_column=tuple(selection.body_paths) if selection is not None else (),
        synthetic_poses=(
            ek.array(tuple(zip(*synthetic_pose_rows, strict=True)), dtype=ek.float32, device=device)
            if synthetic_pose_rows
            else None
        ),
    )
    return geometry, binding


def _collider_variant_signature(
    config: XPBDConfig,
    description: RigidEntityDesc,
    selection: RigidSelection,
    *,
    num_envs: int,
) -> _ColliderVariantSignature:
    geometry, binding = _compile_colliders(
        config,
        description,
        selection,
        num_envs=num_envs,
        device="cpu",
    )
    if geometry is None or binding is None:
        raise ValueError("XPBD rigid collider configuration produced no geometry")
    return _ColliderVariantSignature(
        point_count=int(geometry.header.points),
        primitive_count=int(geometry.header.primitives),
        vertex_count=int(geometry.header.vertices),
        vertex_indices=tuple(int(value) for value in geometry.vertex_point_indices().to_list()),
        primitive_types=tuple(
            int(value) for value in geometry.intrinsic_attribs["primitive_type"].to_list()
        ),
        positions=tuple(
            float(component)
            for value in geometry.point_attribs["P"].to_list()
            for component in value
        ),
        max_eta=tuple(float(value) for value in geometry.primitive_attribs["maxEta"].to_list()),
        body_columns=tuple(int(value) for value in binding.body_columns.to_list()),
    )


def _signature_differences(
    expected: _ColliderVariantSignature,
    actual: _ColliderVariantSignature,
) -> tuple[str, ...]:
    differing = [
        name
        for name in (
            "point_count",
            "primitive_count",
            "vertex_count",
            "vertex_indices",
            "primitive_types",
            "body_columns",
        )
        if getattr(expected, name) != getattr(actual, name)
    ]
    for name in ("positions", "max_eta"):
        left = getattr(expected, name)
        right = getattr(actual, name)
        if len(left) != len(right) or any(
            not math.isclose(a, b, rel_tol=0.0, abs_tol=1.0e-7)
            for a, b in zip(left, right, strict=False)
        ):
            differing.append(name)
    return tuple(differing)


def validate_xpbd_collider_variants(
    *,
    config: XPBDConfig,
    compiled_rigid_by_env: Sequence[Any],
) -> None:
    """Require every rigid ENV variant to compile to the same XPBD collider template."""

    if not compiled_rigid_by_env:
        return
    expected = None
    signatures_by_description: dict[int, _ColliderVariantSignature] = {}
    for env_id, compiled in enumerate(compiled_rigid_by_env):
        description_id = id(compiled.description)
        signature = signatures_by_description.get(description_id)
        if signature is None:
            selection = select_rigid_description(
                compiled.description,
                src_paths=config.src_paths,
                src_tags=config.src_tags,
            )
            signature = _collider_variant_signature(
                config,
                compiled.description,
                selection,
                num_envs=len(compiled_rigid_by_env),
            )
            signatures_by_description[description_id] = signature
        if expected is None:
            expected = signature
            continue
        differing = _signature_differences(expected, signature)
        if differing:
            raise ValueError(
                f"XPBD collider variant for ENV {env_id} differs from ENV 0 in {list(differing)}; "
                "all ENVs must use the same exact collider topology and local geometry"
            )


def compile_xpbd_scene(
    *,
    config: XPBDConfig,
    scene: Scene,
    device: str,
    rigid_description: RigidEntityDesc | None,
    rigid_selection: RigidSelection | None,
    body_solver: str | None,
) -> XPBDSceneDesc:
    """Compile one homogeneous packed XPBD scene from v0.7 declarations."""

    if not isinstance(config, XPBDConfig):
        raise TypeError("config must be XPBDConfig")
    if bool(rigid_description) != bool(rigid_selection):
        raise ValueError("rigid_description and rigid_selection must be provided together")
    if len(config.cloths) != 1:
        raise NotImplementedError("v0.7 packed XPBD supports one logical cloth topology")
    entity_path = next(iter(config.cloths))
    entity = scene.get_entity(entity_path)
    if not isinstance(entity, SoftEntity):
        raise TypeError(f"{entity_path}: XPBD cloth requires SoftEntity")
    cloth = config.cloths[entity_path]
    asset = _asset_for_env(scene, entity, 0)
    domain = asset.geo_domain
    if domain is None:
        raise ValueError(f"{entity_path}: geometry requires a GeoDomain")
    stage = domain.metadata.get("usd_stage", {})
    meters = float(stage.get("meters_per_unit", 1.0))
    if not math.isclose(meters, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
        raise NotImplementedError(f"{entity_path}: XPBD requires meters_per_unit=1")
    up_axis = str(stage.get("up_axis", "Z"))
    axis = _axis_matrix(up_axis)
    mesh = _exact_mesh_view(asset, entity.simulation_mesh_path, label=entity_path)
    rest_source = _point_attribute(mesh, (_point_name(mesh),), device=device)
    rest_base = _transform_points(
        rest_source,
        axis @ _world_matrix(mesh),
        device=device,
        homogeneous_w=1.0,
    )
    initial_source = _point_attribute(mesh, ("P",), device=device)
    initial_base = _transform_points(
        initial_source,
        axis @ _world_matrix(mesh),
        device=device,
        homogeneous_w=1.0,
    )
    velocity_source = (
        _point_attribute(mesh, ("v",), device=device)
        if mesh.has_point_attrib("v")
        else ek.zeros(initial_base.shape, dtype=ek.vec3, device=device)
    )
    velocity_base = _transform_points(
        velocity_source,
        axis @ _world_matrix(mesh),
        device=device,
        homogeneous_w=0.0,
    )
    common, origins = _split_initial_transform(
        entity._spec.initial_transform,
        num_envs=scene.num_envs,
    )
    initial_points = _transform_points(
        initial_base,
        common,
        device=device,
        homogeneous_w=1.0,
    )
    velocities = _transform_points(
        velocity_base,
        common,
        device=device,
        homogeneous_w=0.0,
    )
    topology = _build_topology(
        mesh,
        initial_points=initial_points,
        velocities=velocities,
        device=device,
    )
    constraint_handle = _single_constraint_view(
        entity.constraint_asset,
        label=f"{entity_path}:constraints",
    )
    constraint, remapped_indices = _build_constraints(
        constraint_handle,
        mapping_points=rest_base,
        geometry_points=initial_points,
        axis_matrix=axis,
        distance_stiffness_scale=cloth.distance_stiffness_scale,
        bend_stiffness_scale=cloth.bend_stiffness_scale,
        device=device,
    )
    topology_handle = _topology_arrays(mesh, device="cpu")
    expected_topology = (
        int(mesh.num_points()),
        tuple(int(value) for value in topology_handle[0].to_list()),
        tuple(tuple(float(value) for value in point) for point in mesh.point_attrib("P").to_list()),
        tuple(float(value) for value in mesh.point_attrib("mass").to_list()),
        tuple(float(value) for value in mesh.point_attrib("pscale").to_list()),
    )
    _validate_variant_topologies(scene, entity, expected=expected_topology)
    collider, collider_binding = _compile_colliders(
        config,
        rigid_description,
        rigid_selection,
        num_envs=scene.num_envs,
        device=device,
    )
    has_dynamic_collider = collider_binding is not None and any(
        int(value) >= 0 for value in collider_binding.body_columns.to_list()
    )
    if has_dynamic_collider and body_solver is None:
        raise ValueError("dynamic XPBD colliders require a prior rigid body_q producer")
    key = _topology_key(topology, constraint, remapped_indices)
    if collider is not None:
        key = XPBDTopologyKey(
            point_count=key.point_count,
            triangle_indices_key=key.triangle_indices_key,
            constraint_count=key.constraint_count,
            constraint_indices_key=key.constraint_indices_key,
            constraint_types_key=key.constraint_types_key,
            constraint_color_offsets=key.constraint_color_offsets,
            collider_topology_key=_digest(collider.vertex_point_indices().to_list()),
        )
    template = XPBDTopologyTemplate(
        topology_geometry=topology,
        constraint_geometry=constraint,
        key=key,
        point_count=int(mesh.num_points()),
        triangle_count=int(mesh.num_primitives()),
        constraint_count=int(constraint_handle.num_primitives()),
    )
    return XPBDSceneDesc(
        device=device,
        gravity=tuple(float(value) for value in scene.gravity),
        topology_template=template,
        env_origins=ek.array(origins, dtype=ek.vec3, device=device),
        cloths=(
            XPBDClothSpec(
                entity_path=entity_path,
                simulation_mesh_path=entity.simulation_mesh_path,
                contact_material=cloth.contact_material,
                collision_group=cloth.collision_group,
                point_range=(0, int(mesh.num_points())),
            ),
        ),
        collider_geometry=collider,
        collider_binding=collider_binding,
        body_solver=body_solver,
        pair_capacity=config.pair_capacity,
        contact_capacity=config.contact_capacity,
        solver_options=config,
    )


__all__ = [
    "compile_xpbd_scene",
    "constraint_template_signature",
    "validate_xpbd_collider_variants",
    "xpbd_colliders_have_dynamic_geometry",
]
