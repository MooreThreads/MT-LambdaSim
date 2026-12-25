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

"""Compile v0.7 cloth and ridged collision inputs for AlphaCore IPC."""

from __future__ import annotations

import math
from dataclasses import dataclass

import ektro as ek
from alphacore_ektro.solid_dynamics.ipc import AffineBodyMassProperties

from lambdasim.assets.rigid.description import (
    CollisionGeom,
    RigidBody,
    RigidEntityDesc,
)
from lambdasim.assets.rigid.selection import RigidSelection
from lambdasim.core.selection import AssetFilter
from lambdasim.entities.deformable import SoftEntity
from lambdasim.solvers.ipc.description import (
    IPCClothSpec,
    IPCCollisionBodyIndex,
    IPCCollisionProxySpec,
    IPCSceneDesc,
)
from lambdasim.solvers.ipc.kernels import rebase_int32, transform_vec3
from lambdasim.solvers.ipc.options import IPCCollisionProxy, IPCConfig


@dataclass(frozen=True, slots=True)
class _CollisionSurfaceData:
    positions: tuple[tuple[float, float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]
    authored_triangles: bool


def _cube_surface(extents: tuple[float, ...]) -> _CollisionSurfaceData:
    hx, hy, hz = extents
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
    return _CollisionSurfaceData(positions, triangles, False)


def _cylinder_surface(radius: float, height: float, *, segments: int = 32) -> _CollisionSurfaceData:
    half = 0.5 * height
    positions = [
        (radius * math.cos(2.0 * math.pi * index / segments), radius * math.sin(2.0 * math.pi * index / segments), z)
        for z in (-half, half)
        for index in range(segments)
    ]
    bottom = len(positions)
    positions.append((0.0, 0.0, -half))
    top = len(positions)
    positions.append((0.0, 0.0, half))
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
    return _CollisionSurfaceData(tuple(positions), tuple(triangles), False)


def _sphere_surface(radius: float, *, segments: int = 32, rings: int = 16) -> _CollisionSurfaceData:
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
    return _CollisionSurfaceData(tuple(positions), tuple(triangles), False)


def _identity_matrix() -> ek.mat44:
    return ek.math.identity(ek.mat44)


def _axis_matrix(up_axis: str) -> ek.mat44:
    """Convert an authored stage axis to the LambdaSim right-handed Z-up frame."""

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


def _pose_matrix(pose) -> ek.mat44:
    position, quaternion = pose
    rotation = ek.math.quat_to_matrix(ek.math.normalize(ek.quat(*quaternion)))
    matrix = ek.math.identity(ek.mat44)
    for row in range(3):
        for column in range(3):
            matrix[row, column] = rotation[row, column]
    matrix[0, 3] = position[0]
    matrix[1, 3] = position[1]
    matrix[2, 3] = position[2]
    return matrix


def _initial_transform_matrix(value) -> ek.mat44:
    """Decode the single-position soft mount consumed by IPC."""

    if value is None:
        return _identity_matrix()
    if not isinstance(value, (list, tuple)):
        raise TypeError("initial_transform must be pose7 or (position, quaternion_xyzw)")
    if len(value) == 7 and all(isinstance(item, (int, float)) for item in value):
        return _pose_matrix((value[:3], value[3:]))
    if (
        len(value) == 2
        and isinstance(value[0], (list, tuple))
        and isinstance(value[1], (list, tuple))
        and len(value[0]) == 3
        and len(value[1]) == 4
    ):
        return _pose_matrix(value)
    raise ValueError("IPC initial_transform must be pose7 or (position, quaternion_xyzw)")


def _world_matrix(handle: ek.GeoViewHandle) -> ek.mat44:
    node_id = handle.desc.xform_node_id
    if node_id is None:
        return _identity_matrix()
    return handle._domain.get_world_transform(node_id)


def _filtered_view(
    domain,
    asset_filter: AssetFilter | None,
    *,
    label: str,
    geometry_type: str,
) -> ek.GeoViewHandle:
    selected = []
    for view_id, view in enumerate(domain.views):
        if asset_filter is not None and not asset_filter.matches(view.path):
            continue
        if view.attributes.get("usd_geometry_type") == geometry_type:
            selected.append(view_id)
    if len(selected) != 1:
        raise ValueError(f"{label}: expected exactly one {geometry_type} view, found {len(selected)}")
    return ek.GeoViewHandle(domain, selected[0])


def _point_name(handle: ek.GeoViewHandle) -> str:
    if handle.has_point_attrib("__ektro_origin_P"):
        return "__ektro_origin_P"
    return "P"


def _transform_points(
    source: ek.EkArray,
    matrix: ek.mat44,
    *,
    device: str,
    homogeneous_w: float,
) -> ek.EkArray:
    if source.dtype is not ek.vec3 or len(source.shape) != 1:
        raise TypeError("source points must be vec3[V]")
    source = ek.clone(source, device=device)
    result = ek.empty(source.shape, dtype=ek.vec3, device=device)
    ek.launch(
        transform_vec3,
        dim=int(source.shape[0]),
        args=[source, matrix, homogeneous_w, result],
        device=device,
    )
    return result


def _view_topology(handle: ek.GeoViewHandle, *, device: str) -> ek.Topology:
    indices = ek.clone(handle.intrinsic_attrib("vertex_point_indices"), device=device)
    offsets = ek.clone(handle.intrinsic_attrib("primitive_vertex_offsets"), device=device)
    if indices.dtype is not ek.int32:
        indices = indices.astype(ek.int32)
    if offsets.dtype is not ek.int32:
        offsets = offsets.astype(ek.int32)
    rebased_indices = ek.empty(indices.shape, dtype=ek.int32, device=device)
    rebased_offsets = ek.empty(offsets.shape, dtype=ek.int32, device=device)
    point_start = 0 if handle.desc.point_range is None else handle.desc.point_range[0]
    ek.launch(
        rebase_int32,
        dim=int(indices.shape[0]),
        args=[indices, point_start, rebased_indices],
        device=device,
    )
    ek.launch(
        rebase_int32,
        dim=int(offsets.shape[0]),
        args=[offsets, int(offsets[0]), rebased_offsets],
        device=device,
    )
    closed = (
        ek.clone(handle.intrinsic_attrib("primitive_closed"), device=device)
        if handle.has_intrinsic_attrib("primitive_closed")
        else None
    )
    return ek.Topology(
        rebased_indices,
        rebased_offsets,
        ek.clone(handle.intrinsic_attrib("primitive_type"), device=device),
        closed,
        point_count=handle.num_points(),
    )


def _point_attribute(handle: ek.GeoViewHandle, names: tuple[str, ...], *, device: str) -> ek.EkArray:
    for name in names:
        if handle.has_point_attrib(name):
            return ek.clone(handle.point_attrib(name), device=device)
    raise ValueError(f"{handle.desc.path}: missing point attribute; expected one of {names}")


def _bind_constraint_points(
    constraint_points: tuple[tuple[float, float, float], ...],
    physical_points: tuple[tuple[float, float, float], ...],
    *,
    tolerance: float,
) -> tuple[int, ...]:
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("constraint tolerance must be positive and finite")
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, point in enumerate(physical_points):
        key = tuple(round(value / tolerance) for value in point)
        buckets.setdefault(key, []).append(index)
    offsets = tuple((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1))
    result: list[int] = []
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
                other = physical_points[candidate]
                distance2 = sum((point[i] - other[i]) ** 2 for i in range(3))
                if distance2 <= tolerance * tolerance:
                    matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"constraint point {point!r} matched {len(matches)} cloth points")
        cache[point] = matches[0]
        result.append(matches[0])
    return tuple(result)


def _compile_ipc_cloth(
    entity: SoftEntity,
    config,
    *,
    device: str,
) -> IPCClothSpec:
    domain = entity._spec.asset.geo_domain
    if domain is None:
        raise ValueError(f"{entity.path}: cloth requires a GeoDomain")
    stage = domain.metadata.get("usd_stage", {})
    meters = float(stage.get("meters_per_unit", 1.0))
    if not math.isclose(meters, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
        raise NotImplementedError(f"{entity.path}: cloth requires meters_per_unit=1")
    axis = _axis_matrix(str(stage.get("up_axis", "Z")))
    view = _filtered_view(domain, entity.source_filter, label=entity.path, geometry_type="Mesh")
    if view.desc.attributes.get("usd_geometry_type", "Mesh") != "Mesh":
        raise ValueError(f"{entity.path}: cloth requires a Mesh view")
    world = _world_matrix(view)
    mount = _initial_transform_matrix(entity._spec.initial_transform)
    rest_source = _point_attribute(view, (_point_name(view),), device=device)
    initial_source = _point_attribute(view, ("P",), device=device)
    transform = mount @ axis @ world
    rest = _transform_points(rest_source, transform, device=device, homogeneous_w=1.0)
    initial = _transform_points(initial_source, transform, device=device, homogeneous_w=1.0)
    velocities = ek.zeros(initial.shape, dtype=ek.vec3, device=device)
    if view.has_point_attrib("v"):
        velocities = _transform_points(
            view.point_attrib("v"),
            transform,
            device=device,
            homogeneous_w=0.0,
        )
    triangles_source = _view_topology(view, device=device).triangle_point_indices()
    triangles = triangles_source.view(ek.int32, shape=(int(triangles_source.shape[0]), 3))
    masses = _point_attribute(view, ("mass",), device=device)
    thickness_name = config.contact_thickness_from or "contact_thickness"
    thickness = _point_attribute(view, (thickness_name,), device=device)
    _validate_float_vector(masses, initial.shape, name="mass", positive=True)
    _validate_float_vector(thickness, initial.shape, name="contact_thickness", positive=False)

    constraint_asset = entity.constraint_asset
    constraint_domain = constraint_asset.geo_domain
    if constraint_domain is None:
        raise ValueError(f"{entity.path}: constraint asset requires a GeoDomain")
    constraint_view = _filtered_view(
        constraint_domain,
        None,
        label=f"{entity.path}:constraints",
        geometry_type="BasisCurves",
    )
    if constraint_view.desc.attributes.get("usd_schema_attribs", {}).get("type", {}).get("value") != "linear":
        raise NotImplementedError("only linear constraint curves are supported")
    constraint_world = _world_matrix(constraint_view)
    constraint_stage = constraint_domain.metadata.get("usd_stage", {})
    constraint_axis = _axis_matrix(str(constraint_stage.get("up_axis", "Z")))
    constraint_points_array = _transform_points(
        _point_attribute(constraint_view, (_point_name(constraint_view),), device=device),
        mount @ constraint_axis @ constraint_world,
        device=device,
        homogeneous_w=1.0,
    )
    constraint_points = tuple(tuple(float(value) for value in point) for point in constraint_points_array.to_list())
    cloth_points = tuple(tuple(float(value) for value in point) for point in rest.to_list())
    point_map = _bind_constraint_points(constraint_points, cloth_points, tolerance=1.0e-6)
    constraint_topology = _view_topology(constraint_view, device=device)
    source_types = ek.clone(
        constraint_view.primitive_attrib("axSolidConstraintType"),
        device=device,
    )
    source_stiffness = ek.clone(constraint_view.primitive_attrib("stiffness"), device=device)
    source_rest = ek.clone(constraint_view.primitive_attrib("restlength"), device=device)
    offsets = constraint_topology.primitive_vertex_offsets.to_list()
    indices = constraint_topology.vertex_point_indices.to_list()
    types = source_types.to_list()
    stiffness_values = source_stiffness.to_list()
    rest_values = source_rest.to_list()
    edges: list[tuple[int, int]] = []
    stiffness: list[float] = []
    rest_lengths: list[float] = []
    for primitive, kind in enumerate(types):
        if kind != 1:
            continue
        begin, end = offsets[primitive], offsets[primitive + 1]
        if end - begin != 2:
            raise ValueError("distance constraints require exactly two points")
        left = point_map[indices[begin]]
        right = point_map[indices[begin + 1]]
        edges.append((left, right))
        stiffness.append(float(stiffness_values[primitive]))
        rest_lengths.append(float(rest_values[primitive]))
    if not edges:
        raise ValueError(f"{entity.path}: no distance constraints found")
    pin_targets = None
    if config.pin_indices:
        if any(index >= int(initial.shape[0]) for index in config.pin_indices):
            raise ValueError(f"{entity.path}: pin index is outside cloth vertices")
        pin_targets = ek.array([initial[index] for index in config.pin_indices], dtype=ek.vec3, device=device)
    return IPCClothSpec(
        entity_path=entity.path,
        rest_positions=rest,
        initial_positions=initial,
        initial_velocities=velocities,
        triangles=triangles,
        masses=masses,
        contact_thickness=thickness,
        edges=ek.array(edges, dtype=ek.vec2i, device=device).view(ek.int32, shape=(len(edges), 2)),
        stiffness=ek.array(stiffness, dtype=ek.float32, device=device),
        rest_lengths=ek.array(rest_lengths, dtype=ek.float32, device=device),
        pin_indices=config.pin_indices,
        pin_initial_targets=pin_targets,
        contact_material=config.contact_material,
        collision_group=config.collision_group,
    )


def _validate_float_vector(
    values: ek.EkArray,
    shape: tuple[int, ...],
    *,
    name: str,
    positive: bool,
) -> None:
    if values.dtype is not ek.float32 or tuple(values.shape) != tuple(shape):
        raise TypeError(f"{name} must be float32{tuple(shape)}")
    host = values.to_list()
    invalid = (
        (lambda value: not math.isfinite(value) or value <= 0.0)
        if positive
        else (lambda value: not math.isfinite(value) or value < 0.0)
    )
    if any(invalid(float(value)) for value in host):
        qualifier = "positive and finite" if positive else "finite and non-negative"
        raise ValueError(f"{name} must be {qualifier}")


def _mesh_collider_surface(geom: CollisionGeom) -> _CollisionSurfaceData:
    vertices = tuple(
        (geom.mesh_vertices[index], geom.mesh_vertices[index + 1], geom.mesh_vertices[index + 2])
        for index in range(0, len(geom.mesh_vertices), 3)
    )
    faces = tuple(
        (geom.mesh_faces[index], geom.mesh_faces[index + 1], geom.mesh_faces[index + 2])
        for index in range(0, len(geom.mesh_faces), 3)
    )
    if not vertices or not faces:
        raise ValueError(f"{geom.path}: collision mesh requires vertices and triangles")
    return _CollisionSurfaceData(vertices, faces, True)


def _implicit_collider_surface(geom: CollisionGeom) -> _CollisionSurfaceData:
    kind = geom.geom_type.lower()
    if kind == "cube" or kind == "box":
        if len(geom.size) != 3:
            raise ValueError(f"{geom.path}: Cube collider requires three half extents")
        return _cube_surface(geom.size)
    elif kind == "cylinder":
        if len(geom.size) != 2:
            raise ValueError(f"{geom.path}: Cylinder collider requires radius and half height")
        return _cylinder_surface(geom.size[0], 2.0 * geom.size[1])
    elif kind == "sphere":
        if len(geom.size) != 1:
            raise ValueError(f"{geom.path}: Sphere collider requires radius")
        return _sphere_surface(geom.size[0])
    else:
        raise NotImplementedError(f"{geom.path}: unsupported collider type {geom.geom_type!r}")


def _transform_surface(surface: _CollisionSurfaceData, matrix: ek.mat44) -> _CollisionSurfaceData:
    positions = ek.array(surface.positions, dtype=ek.vec3, device="cpu")
    transformed = ek.empty(positions.shape, dtype=ek.vec3, device="cpu")
    ek.launch(
        transform_vec3,
        dim=int(positions.shape[0]),
        args=[positions, matrix, 1.0, transformed],
        device="cpu",
    )
    return _CollisionSurfaceData(
        tuple(tuple(float(value) for value in point) for point in transformed.to_list()),
        surface.triangles,
        surface.authored_triangles,
    )


def _merge_surfaces(surfaces: tuple[_CollisionSurfaceData, ...]) -> _CollisionSurfaceData:
    positions = []
    triangles = []
    for surface in surfaces:
        offset = len(positions)
        positions.extend(surface.positions)
        triangles.extend((a + offset, b + offset, c + offset) for a, b, c in surface.triangles)
    return _CollisionSurfaceData(tuple(positions), tuple(triangles), True)


def _surface_volume(surface: _CollisionSurfaceData) -> float:
    volume = 0.0
    for i0, i1, i2 in surface.triangles:
        a, b, c = surface.positions[i0], surface.positions[i1], surface.positions[i2]
        volume += (
            a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("dynamic collision proxy requires a closed outward triangle surface")
    return volume


def _rigid_to_mass_properties(
    body: RigidBody,
    *,
    device: str,
) -> AffineBodyMassProperties:
    if body.mass is None or body.center_of_mass is None or body.inertia is None:
        raise ValueError(f"{body.path}: dynamic collision proxy requires mass, COM and inertia")
    center = ek.vec3(*body.center_of_mass)
    inertia = ek.mat33(body.inertia)
    second = 0.5 * float(ek.math.trace(inertia)) * ek.math.identity(ek.mat33) - inertia
    second = second + body.mass * ek.math.outer(center, center)
    return AffineBodyMassProperties(
        mass=ek.array([body.mass], dtype=ek.float32, device=device),
        first_moment=ek.array([body.mass * center], dtype=ek.vec3, device=device),
        second_moment=ek.array([second], dtype=ek.mat33, device=device),
    )


def _compile_collision_proxy(
    proxy_name: str,
    config: IPCCollisionProxy,
    rigid_description: RigidEntityDesc,
    rigid_selection: RigidSelection,
    *,
    body_solver: str | None,
    device: str,
) -> tuple[IPCCollisionProxySpec, tuple[IPCCollisionBodyIndex, ...]]:
    bodies = {body.path: body for body in rigid_description.bodies}
    geoms = {geom.path: geom for geom in rigid_description.geoms}
    surfaces: list[_CollisionSurfaceData] = []
    body_ids: list[int] = []
    volumes: list[float] = []
    body_indices = []
    mass_blocks = []
    if config.body_paths:
        if body_solver is None:
            raise ValueError(f"{proxy_name}: dynamic collision proxy requires a rigid solver")
        for proxy_body_index, body_path in enumerate(config.body_paths):
            if body_path not in rigid_selection.body_paths or body_path not in bodies:
                raise ValueError(f"{proxy_name}: body {body_path!r} is not selected")
            body_geoms = tuple(
                geoms[path]
                for path in rigid_selection.geom_paths
                if geoms[path].body_path == body_path and geoms[path].collision_enabled
            )
            if not body_geoms:
                raise ValueError(f"{proxy_name}: body {body_path!r} has no collision geometry")
            body_surfaces = []
            for geom in body_geoms:
                surface = (
                    _mesh_collider_surface(geom)
                    if geom.geom_type.lower() == "mesh"
                    else _implicit_collider_surface(geom)
                )
                body_surfaces.append(_transform_surface(surface, _pose_matrix(geom.local_pose)))
            body_surface = _merge_surfaces(tuple(body_surfaces))
            surfaces.append(body_surface)
            volumes.append(_surface_volume(body_surface))
            body_ids.extend([proxy_body_index] * len(body_surface.positions))
            body_indices.append(
                IPCCollisionBodyIndex(
                    proxy_index=-1,
                    proxy_body_index=proxy_body_index,
                    body_path=body_path,
                    body_solver=body_solver,
                    body_from_proxy=_identity_matrix(),
                )
            )
            mass_blocks.append(_rigid_to_mass_properties(bodies[body_path], device=device))
        merged = _merge_surfaces(tuple(surfaces))
        points = ek.array(merged.positions, dtype=ek.vec3, device=device)
        triangles_vec = ek.array(merged.triangles, dtype=ek.vec3i, device=device)
        triangles = triangles_vec.view(ek.int32, shape=(len(merged.triangles), 3))
        body_ids_array = ek.array(body_ids, dtype=ek.int32, device=device)
        thickness = ek.zeros((len(merged.positions),), dtype=ek.float32, device=device)
        # ``AffineBodyMassProperties`` is homogeneous, so concatenate dyadic authorities.
        mass_values = []
        first_values = []
        second_values = []
        for value in mass_blocks:
            mass_values.append(float(value.mass[0]))
            first_values.append(value.first_moment[0])
            second_values.append(value.second_moment[0])
        mass_properties = AffineBodyMassProperties(
            mass=ek.array(mass_values, dtype=ek.float32, device=device),
            first_moment=ek.array(first_values, dtype=ek.vec3, device=device),
            second_moment=ek.array(second_values, dtype=ek.mat33, device=device),
        )
        return (
            IPCCollisionProxySpec(
                name=proxy_name,
                motion_type="dynamic",
                body_paths=config.body_paths,
                surface_local_positions=points,
                surface_triangles=triangles,
                surface_body_ids=body_ids_array,
                surface_contact_thickness=thickness,
                mass_properties=mass_properties,
                volume=ek.array(volumes, dtype=ek.float32, device=device),
                shape_stiffness=ek.array(
                    [config.shape_stiffness] * len(volumes),
                    dtype=ek.float32,
                    device=device,
                ),
                translation_strength=config.translation_strength,
                rotation_strength=config.rotation_strength,
                fixed_initial_q=None,
                contact_material=config.contact_material,
                collision_group=config.collision_group,
            ),
            tuple(body_indices),
        )

    if not set(config.world_geom_paths) <= set(rigid_selection.world_geom_paths):
        missing = sorted(set(config.world_geom_paths) - set(rigid_selection.world_geom_paths))
        raise ValueError(f"{proxy_name}: world colliders are not selected: {missing}")
    initial_q = []
    for proxy_body_index, geom_path in enumerate(config.world_geom_paths):
        geom = geoms[geom_path]
        if not geom.collision_enabled:
            continue
        surface = _mesh_collider_surface(geom) if geom.geom_type.lower() == "mesh" else _implicit_collider_surface(geom)
        world_surface = _transform_surface(surface, _pose_matrix(geom.local_pose))
        surfaces.append(world_surface)
        body_ids.extend([len(initial_q)] * len(world_surface.positions))
        initial_q.append(
            (
                ek.vec3(0.0),
                ek.vec3(1.0, 0.0, 0.0),
                ek.vec3(0.0, 1.0, 0.0),
                ek.vec3(0.0, 0.0, 1.0),
            )
        )
    if not surfaces:
        raise ValueError(f"{proxy_name}: no enabled world collision geometry")
    merged = _merge_surfaces(tuple(surfaces))
    triangles_vec = ek.array(merged.triangles, dtype=ek.vec3i, device=device)
    return (
        IPCCollisionProxySpec(
            name=proxy_name,
            motion_type="fixed",
            body_paths=(),
            surface_local_positions=ek.array(merged.positions, dtype=ek.vec3, device=device),
            surface_triangles=triangles_vec.view(ek.int32, shape=(len(merged.triangles), 3)),
            surface_body_ids=ek.array(body_ids, dtype=ek.int32, device=device),
            surface_contact_thickness=ek.zeros((len(merged.positions),), dtype=ek.float32, device=device),
            mass_properties=None,
            volume=None,
            shape_stiffness=None,
            translation_strength=config.translation_strength,
            rotation_strength=config.rotation_strength,
            fixed_initial_q=ek.array(initial_q, dtype=ek.vec3, device=device),
            contact_material=config.contact_material,
            collision_group=config.collision_group,
        ),
        (),
    )


def compile_ipc_scene(
    *,
    config: IPCConfig,
    scene,
    device: str,
    rigid_description: RigidEntityDesc | None,
    rigid_selection: RigidSelection | None,
    body_solver: str | None = None,
) -> IPCSceneDesc:
    """Compile one cloth-only IPC scene from v0.7 scene declarations."""

    if not isinstance(config, IPCConfig):
        raise TypeError("config must be IPCConfig")
    if bool(rigid_description) != bool(rigid_selection):
        raise ValueError("rigid_description and rigid_selection must be provided together")
    if config.collision_proxies and rigid_description is None:
        raise ValueError("collision proxies require a rigid description")
    gravity = tuple(float(value) for value in scene.gravity)
    if rigid_description is not None and gravity != tuple(rigid_description.scene.gravity):
        raise ValueError("Scene gravity does not match compiled rigid description")
    cloths = []
    for entity_path, cloth_config in config.cloths.items():
        entity = scene.get_entity(entity_path)
        if not isinstance(entity, SoftEntity):
            raise TypeError(f"{entity_path}: IPC cloth requires SoftEntity")
        cloths.append(
            _compile_ipc_cloth(
                entity,
                cloth_config,
                device=device,
            )
        )
    proxies = []
    collision_bodies = []
    if config.collision_proxies:
        assert rigid_description is not None and rigid_selection is not None
        for proxy_name, proxy_config in config.collision_proxies.items():
            proxy, bodies = _compile_collision_proxy(
                proxy_name,
                proxy_config,
                rigid_description,
                rigid_selection,
                body_solver=body_solver,
                device=device,
            )
            proxy_index = len(proxies)
            proxies.append(proxy)
            collision_bodies.extend(
                IPCCollisionBodyIndex(
                    proxy_index=proxy_index,
                    proxy_body_index=item.proxy_body_index,
                    body_path=item.body_path,
                    body_solver=item.body_solver,
                    body_from_proxy=item.body_from_proxy,
                )
                for item in bodies
            )
        proxy_body_paths = {body.body_path for body in collision_bodies}
        if len(proxy_body_paths) != len(collision_bodies):
            raise ValueError("a rigid body cannot drive more than one collision proxy")
        world_geom_paths = [
            path for proxy_config in config.collision_proxies.values() for path in proxy_config.world_geom_paths
        ]
        if len(world_geom_paths) != len(set(world_geom_paths)):
            raise ValueError("a world geom cannot belong to more than one collision proxy")
    return IPCSceneDesc(
        device=device,
        gravity=gravity,
        rigid_description=rigid_description,
        rigid_selection=rigid_selection,
        rigid_body_paths=() if rigid_selection is None else rigid_selection.body_paths,
        cloths=tuple(cloths),
        collision_proxies=tuple(proxies),
        collision_bodies=tuple(collision_bodies),
        contact=config.contact,
        substep_count=config.substep_count,
        native_options=config.native_options,
    )


__all__ = ["compile_ipc_scene"]
