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

"""Interpret GeoDomain raw records into a reusable rigid entity description."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

import ektro as ek
import numpy as np

from lambdasim.assets.rigid.description import (
    Actuator,
    Articulation,
    CollisionGeom,
    Matrix3,
    Pose,
    RigidBody,
    RigidEntityDesc,
    RigidInitialState,
    RigidJoint,
    RigidSceneConfig,
    default_gravity,
)
from lambdasim.assets.rigid.reader import (
    GeoDomainRecords,
    _derive_drives,
    _normalize_joint_records,
    as_float,
    as_quaternion,
    as_vector,
    closest_ancestor,
    matrix_pose,
    node_index_by_path,
    pose_value,
    record_value,
    world_matrix,
)
from lambdasim.core.selection import AssetFilter
from lambdasim.geometry import inertia as moments
from lambdasim.geometry.inertia import transform_inertia
from lambdasim.geometry.mesh import build_collision_mesh

_IDENTITY_POSE: Pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _path(record: Mapping[str, Any], *, label: str) -> str:
    value = record.get("path")
    if not isinstance(value, str) or not value.startswith("/") or value == "/":
        raise ValueError(f"{label}: path must be an absolute USD canonical path")
    return value


def _quat(value: tuple[float, float, float, float]) -> ek.quat:
    return ek.quat(*value)


def _matrix_from_pose(pose: Pose) -> ek.mat44:
    position, quaternion = pose
    rotation = ek.math.quat_to_matrix(_quat(quaternion))
    result = ek.math.identity(ek.mat44)
    for row in range(3):
        for col in range(3):
            result[row, col] = rotation[row, col]
    result[0, 3], result[1, 3], result[2, 3] = position
    return result


def _pose_from_matrix(matrix: ek.mat44, *, label: str, meters_per_unit: float) -> Pose:
    pose = matrix_pose(matrix, label=label)
    return (
        tuple(value * meters_per_unit for value in pose[0]),
        pose[1],
    )


def _scale_pose(pose: Pose, meters_per_unit: float) -> Pose:
    return (
        tuple(value * meters_per_unit for value in pose[0]),
        pose[1],
    )


def _transform_from_pose(pose: Pose) -> ek.transform:
    return ek.transform(ek.vec3(*pose[0]), _quat(pose[1]))


def _pose_from_transform(value: ek.transform, *, label: str) -> Pose:
    return (
        tuple(float(value.p[index]) for index in range(3)),
        tuple(float(value.q[index]) for index in range(4)),
    )


def _compose_pose(left: Pose, right: Pose, *, label: str) -> Pose:
    return _pose_from_transform(
        _transform_from_pose(left) * _transform_from_pose(right),
        label=label,
    )


def _relative_pose(parent: Pose, child: Pose, *, label: str) -> Pose:
    return _pose_from_transform(
        ek.math.transform_inverse(_transform_from_pose(parent)) * _transform_from_pose(child),
        label=label,
    )


def _transform_inertia_to_frame(
    body: RigidBody,
    target_pose: Pose,
    *,
    label: str,
) -> tuple[float, tuple[float, float, float], Matrix3] | None:
    if body.mass is None or body.center_of_mass is None or body.inertia is None:
        return None
    relative = ek.math.transform_inverse(_transform_from_pose(target_pose)) * _transform_from_pose(body.pose)
    com = ek.math.transform_point(relative, ek.vec3(*body.center_of_mass))
    # Keep the old Builder.collapse_fixed_joints() convention: the fixed-chain
    # origin offset is passed to transform_inertia(), then the transformed
    # matrix is accumulated into the retained body's existing inertia.
    transformed = transform_inertia(
        body.mass,
        ek.mat33([list(row) for row in body.inertia]),
        relative.p,
        relative.q,
    )
    return (
        float(body.mass),
        tuple(float(com[index]) for index in range(3)),
        _matrix_to_tuple(transformed),
    )


def _aggregate_bodies_in_frame(
    bodies: tuple[RigidBody, ...],
    target_pose: Pose,
    *,
    label: str,
) -> tuple[float | None, tuple[float, float, float] | None, Matrix3 | None]:
    parts = [
        transformed
        for body in bodies
        if (transformed := _transform_inertia_to_frame(body, target_pose, label=label)) is not None
    ]
    if not parts:
        return None, None, None
    total_mass = sum(part[0] for part in parts)
    if total_mass <= 0.0:
        return None, None, None
    first = tuple(sum(part[0] * part[1][index] for part in parts) for index in range(3))
    center = tuple(value / total_mass for value in first)
    origin_inertia: Matrix3 = _diag_matrix((0.0, 0.0, 0.0))
    for mass, com, inertia in parts:
        origin_inertia = _matrix_add(origin_inertia, inertia)

    # adding each fixed descendant's transformed matrix.  Do not recenter this
    # sum around the weighted COM here; MuJoCo-Warp uses this exact result.
    return total_mass, center, origin_inertia


def _collapse_fixed_joints(
    body_map: Mapping[str, RigidBody],
    joints: tuple[RigidJoint, ...],
    geoms: tuple[CollisionGeom, ...],
    articulations: tuple[Articulation, ...],
    *,
    collapsible_bodies: frozenset[str] | None = None,
) -> tuple[
    dict[str, RigidBody],
    tuple[RigidJoint, ...],
    tuple[CollisionGeom, ...],
    tuple[Articulation, ...],
    tuple[tuple[str, str | None], ...],
    tuple[tuple[str, str | None, Pose], ...],
    frozenset[str],
]:
    """Collapse fixed-link chains into the nearest retained body or world."""
    incoming: dict[str, RigidJoint] = {}
    for joint in joints:
        if joint.child_body_path in incoming:
            raise ValueError(f"body {joint.child_body_path}: multiple parent joints")
        incoming[joint.child_body_path] = joint

    retained_for: dict[str, str | None] = {}

    def retained_path(path: str) -> str | None:
        if path in retained_for:
            return retained_for[path]
        if collapsible_bodies is not None and path not in collapsible_bodies:
            retained_for[path] = path
            return path
        joint = incoming.get(path)
        body = body_map[path]
        if joint is not None and joint.joint_type == "fixed":
            target = None if joint.parent_body_path is None else retained_path(joint.parent_body_path)
        elif body.parent_path is None and not body.dynamic:
            target = None
        else:
            target = path
        retained_for[path] = target
        return target

    for path in body_map:
        retained_path(path)

    for path, target in retained_for.items():
        if path != target and body_map[path].starts_asleep:
            raise ValueError(f"{path}: cannot collapse a body with physics:startsAsleep=true")

    retained_paths = tuple(path for path in body_map if retained_for[path] == path)
    descendants: dict[str, list[str]] = {path: [] for path in retained_paths}
    for path, target in retained_for.items():
        if target is not None:
            descendants[target].append(path)

    collapsed_bodies: dict[str, RigidBody] = {}
    for path in retained_paths:
        body = body_map[path]
        members = tuple(body_map[item] for item in descendants[path])
        mass, center, inertia = _aggregate_bodies_in_frame(
            members,
            body.pose,
            label=f"{path} collapsed fixed links",
        )
        parent_path = None
        if body.parent_path is not None:
            parent_path = retained_for[body.parent_path]
        tags: list[str] = []
        for member in members:
            for tag in member.tags:
                if tag not in tags:
                    tags.append(tag)
        collapsed_bodies[path] = replace(
            body,
            parent_path=parent_path,
            mass=mass,
            center_of_mass=center,
            inertia=inertia,
            principal_axes=None,
            tags=tuple(tags),
        )

    collapsed_geoms: list[CollisionGeom] = []
    for geom in geoms:
        source_body = geom.body_path
        target_body = None if source_body is None else retained_for[source_body]
        if source_body is None:
            local_pose = geom.local_pose
        else:
            world_pose = _compose_pose(
                body_map[source_body].pose,
                geom.local_pose,
                label=f"{geom.path} world pose",
            )
            local_pose = (
                world_pose
                if target_body is None
                else _relative_pose(
                    body_map[target_body].pose,
                    world_pose,
                    label=f"{geom.path} collapsed local pose",
                )
            )
        collapsed_geoms.append(replace(geom, body_path=target_body, local_pose=local_pose))

    removed_fixed_joint_paths: set[str] = set()
    retained_joint_paths: set[str] = set()
    collapsed_joints: list[RigidJoint] = []
    for joint in joints:
        if joint.joint_type == "fixed" and (collapsible_bodies is None or joint.child_body_path in collapsible_bodies):
            removed_fixed_joint_paths.add(joint.path)
            continue
        retained_joint_paths.add(joint.path)
        parent_path = None if joint.parent_body_path is None else retained_for[joint.parent_body_path]
        child_path = retained_for[joint.child_body_path]
        if child_path is None:
            raise ValueError(f"{joint.path}: non-fixed joint child was collapsed into world")
        parent_pose = joint.parent_pose
        if joint.parent_body_path is not None:
            parent_pose_world = _compose_pose(
                body_map[joint.parent_body_path].pose,
                joint.parent_pose,
                label=f"{joint.path} parent frame",
            )
            parent_pose = (
                parent_pose_world
                if parent_path is None
                else _relative_pose(
                    body_map[parent_path].pose,
                    parent_pose_world,
                    label=f"{joint.path} collapsed parent frame",
                )
            )
        collapsed_joints.append(
            replace(
                joint,
                parent_body_path=parent_path,
                child_body_path=child_path,
                parent_pose=parent_pose,
            )
        )

    remapped_articulations: list[Articulation] = []
    for articulation in articulations:
        body_paths: list[str] = []
        for path in articulation.body_paths:
            target = retained_for.get(path)
            if target is not None and target not in body_paths:
                body_paths.append(target)
        if not body_paths:
            # A purely static articulation has no remaining dynamic ownership.
            continue
        root = retained_for.get(articulation.root_body_path)
        if root is None:
            candidate_roots = tuple(path for path in body_paths if collapsed_bodies[path].parent_path not in body_paths)
            if len(candidate_roots) != 1:
                raise ValueError(
                    f"{articulation.path}: collapsing root "
                    f"{articulation.root_body_path!r} produced "
                    f"{len(candidate_roots)} articulation roots"
                )
            root = candidate_roots[0]
        joint_paths = tuple(path for path in articulation.joint_paths if path in retained_joint_paths)
        remapped_articulations.append(
            replace(
                articulation,
                root_body_path=root,
                body_paths=tuple(body_paths),
                joint_paths=joint_paths,
            )
        )

    body_path_aliases = tuple((path, target) for path, target in retained_for.items() if target != path)
    body_alias_relative_poses = tuple(
        (
            path,
            target,
            body_map[path].pose
            if target is None
            else _relative_pose(body_map[target].pose, body_map[path].pose, label=f"{path} collapsed alias pose"),
        )
        for path, target in body_path_aliases
    )
    return (
        collapsed_bodies,
        tuple(collapsed_joints),
        tuple(collapsed_geoms),
        tuple(remapped_articulations),
        body_path_aliases,
        body_alias_relative_poses,
        frozenset(removed_fixed_joint_paths),
    )


def _matrix3(values: Any, *, label: str) -> Matrix3:
    if hasattr(values, "to_list"):
        values = values.to_list()
    if (
        isinstance(values, (list, tuple))
        and len(values) == 3
        and all(isinstance(item, (list, tuple)) for item in values)
    ):
        rows = tuple(as_vector(row, 3, label=label) for row in values)
        return rows  # type: ignore[return-value]
    flat = as_vector(values, 9, label=label)
    return (flat[0:3], flat[3:6], flat[6:9])


def _diag_matrix(values: tuple[float, float, float]) -> Matrix3:
    return (
        (values[0], 0.0, 0.0),
        (0.0, values[1], 0.0),
        (0.0, 0.0, values[2]),
    )


def _matrix_to_tuple(value: ek.mat33) -> Matrix3:
    return tuple(tuple(float(value[row, col]) for col in range(3)) for row in range(3))  # type: ignore[return-value]


def _matrix_add(left: Matrix3, right: Matrix3) -> Matrix3:
    return tuple(tuple(left[row][col] + right[row][col] for col in range(3)) for row in range(3))


def _matrix_scale(value: Matrix3, factor: float) -> Matrix3:
    return tuple(tuple(item * factor for item in row) for row in value)  # type: ignore[return-value]


def _matrix_sub(left: Matrix3, right: Matrix3) -> Matrix3:
    return tuple(tuple(left[row][col] - right[row][col] for col in range(3)) for row in range(3))


def _parallel_axis(mass: float, offset: tuple[float, float, float]) -> Matrix3:
    length_sq = sum(value * value for value in offset)
    return tuple(
        tuple(mass * ((length_sq if row == col else 0.0) - offset[row] * offset[col]) for col in range(3))
        for row in range(3)
    )  # type: ignore[return-value]


def _rotate_vector(
    quaternion: tuple[float, float, float, float],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    value = ek.math.quat_rotate(_quat(quaternion), ek.vec3(*vector))
    return tuple(float(value[index]) for index in range(3))


def _pose_position_plus(pose: Pose, local: tuple[float, float, float]) -> tuple[float, float, float]:
    rotated = _rotate_vector(pose[1], local)
    return tuple(pose[0][index] + rotated[index] for index in range(3))


def _scene_config(
    records: tuple[GeoDomainRecords, ...],
    *,
    gravity: tuple[float, float, float] | None,
) -> RigidSceneConfig:
    # World gravity comes solely from Scene.gravity (defaulting to Z-up -9.81 m/s^2), never
    # from individual USD PhysicsScene prims which can vary or conflict across imported assets.
    resolved_gravity = default_gravity("Z") if gravity is None else tuple(as_vector(gravity, 3, label="gravity"))
    physical_records = tuple(source for source in records if source.bodies or source.joints or source.colliders)
    if not physical_records:
        return RigidSceneConfig(
            gravity=resolved_gravity,
            up_axis="Z",
            meters_per_unit=1.0,
            timestep=1.0 / 60.0,
        )
    up_axis = None
    meters = None
    timestep = None
    for source in physical_records:
        current_axis = source.stage.get("up_axis", source.stage.get("upAxis"))
        current_meters = source.stage.get("meters_per_unit", source.stage.get("metersPerUnit"))
        if current_axis is None or current_meters is None:
            raise ValueError(f"{source.object_name}: stage up_axis and meters_per_unit are required")
        current_axis = str(current_axis).upper()
        current_meters = as_float(current_meters, label=f"{source.object_name} meters_per_unit")
        current_timestep = source.stage.get("timestep")
        scene_steps = tuple(
            record_value(r, "lambda_sim:scene:timestep", authored_only=True)
            for r in source.physics.get("physics_scenes", ())
        )
        scene_steps = tuple(value for value in scene_steps if value is not None)
        if scene_steps:
            current_timestep = as_float(scene_steps[0], label=f"{source.object_name} timestep")
            if current_timestep <= 0.0 or any(abs(value - current_timestep) > 1e-9 for value in scene_steps):
                raise ValueError(f"{source.object_name}: invalid or inconsistent PhysicsScene timestep")
        if current_timestep is None and source.stage.get(
            "time_codes_per_second", source.stage.get("timeCodesPerSecond")
        ):
            current_timestep = 1.0 / as_float(
                source.stage.get("time_codes_per_second", source.stage.get("timeCodesPerSecond")),
                label=f"{source.object_name} time_codes_per_second",
            )
        if up_axis is None:
            up_axis, meters = current_axis, current_meters
        elif current_axis != up_axis or abs(current_meters - meters) > 1.0e-9:
            raise ValueError("source objects have inconsistent stage units")
        if current_timestep is not None:
            value = as_float(current_timestep, label=f"{source.object_name} timestep")
            if timestep is None:
                timestep = value
            elif abs(timestep - value) > 1.0e-9:
                raise ValueError("source objects have inconsistent stage timestep")
    return RigidSceneConfig(
        gravity=resolved_gravity,
        up_axis=up_axis,
        meters_per_unit=meters,
        timestep=1.0 / 60.0 if timestep is None else timestep,
    )


def _pose_for_record(source: GeoDomainRecords, record: Mapping[str, Any], *, label: str, meters: float) -> Pose:
    explicit = pose_value(record, label=label)
    if explicit is not None:
        return _scale_pose(explicit, meters)
    node_map = node_index_by_path(source.domain)
    node_id = record_value(record, "xform_node_id", "node_id", default=None)
    if node_id is None:
        path = record.get("path")
        node_id = node_map.get(path)
    if node_id is None:
        raise ValueError(f"{label}: xform_node_id or explicit pose is required")
    if isinstance(node_id, bool) or not isinstance(node_id, int):
        raise TypeError(f"{label}: xform_node_id must be an integer")
    return _pose_from_matrix(
        world_matrix(source, node_id, label=label),
        label=label,
        meters_per_unit=meters,
    )


def _body_dynamic(record: Mapping[str, Any], *, label: str) -> bool:
    value = record_value(record, "dynamic", "physics:rigidBodyEnabled", "rigidBodyEnabled", default=None)
    if value is not None:
        if not isinstance(value, (bool, int)):
            raise ValueError(f"{label}: rigid body enabled flag must be boolean")
        return bool(value)
    schemas = record.get("applied_schemas", ())
    if isinstance(schemas, (list, tuple, set, frozenset)) and "PhysicsRigidBodyAPI" in schemas:
        return True
    raise ValueError(f"{label}: dynamic/static body state is not authored")


def _tags(record: Mapping[str, Any], *, label: str) -> tuple[str, ...]:
    value = record_value(record, "tags", "lambdasim:tags", default=())
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"{label}: tags must be a sequence")
    return tuple(str(item) for item in value)


def _joint_parent_paths(
    sources: tuple[GeoDomainRecords, ...],
    body_paths: set[str],
) -> dict[str, str | None]:
    """Collect the authored rigid-body hierarchy from joint body0/body1 links."""
    parent_by_child: dict[str, str | None] = {}
    for source in sources:
        for record in source.joints:
            joint_path = _path(record, label=f"{source.object_name} joint")
            parent = record_value(
                record,
                "body0",
                "body0_path",
                "parent_body_path",
                "parent",
                default=None,
            )
            child = record_value(
                record,
                "body1",
                "body1_path",
                "child_body_path",
                "child",
                default=None,
            )
            if parent == "":
                parent = None
            if not isinstance(child, str) or child not in body_paths:
                raise ValueError(f"{joint_path}: child body is missing or unknown")
            if parent is not None and (not isinstance(parent, str) or parent not in body_paths):
                raise ValueError(f"{joint_path}: parent body is missing or unknown")
            if child in parent_by_child and parent_by_child[child] != parent:
                raise ValueError(f"{child}: multiple parent joints are not allowed")
            parent_by_child[child] = parent
    return parent_by_child


def _body_parent(
    path: str,
    record: Mapping[str, Any],
    joint_parent_by_child: Mapping[str, str | None],
) -> str | None:
    explicit = record_value(record, "parent_path", "parent_body_path", default=None)
    if explicit is not None and not isinstance(explicit, str):
        raise ValueError(f"{path}: parent_path must be a string or None")
    if path not in joint_parent_by_child:
        return explicit
    joint_parent = joint_parent_by_child[path]
    if explicit is not None and explicit != joint_parent:
        raise ValueError(f"{path}: authored parent_path conflicts with joint body0")
    return joint_parent


def _collider_type(record: Mapping[str, Any], *, label: str) -> tuple[str, tuple[float, ...]]:
    raw_type = record_value(record, "geom_type", "type_name", "type", default=None)
    if raw_type is None:
        raise ValueError(f"{label}: collider type is missing")
    name = str(raw_type).lower()
    if name in {"plane", "mjcgeom_plane"}:
        raw_size = record_value(record, "size", default=(10.0, 10.0, 1.0))
        if isinstance(raw_size, (list, tuple)):
            values = as_vector(raw_size, 3, label=f"{label} size")
            return "plane", (values[0], values[1], max(values[2], 1.0))
        extent = as_float(raw_size, label=f"{label} size")
        return "plane", (extent, extent, 1.0)
    if name in {"cube", "box", "mjcgeom_box"}:
        raw_size = record_value(record, "size", "dimensions", default=None)
        if isinstance(raw_size, (list, tuple)):
            dimensions = as_vector(raw_size, 3, label=f"{label} size")
            return "box", tuple(value / 2.0 for value in dimensions)
        size = as_float(raw_size, label=f"{label} size")
        return "box", (size / 2.0, size / 2.0, size / 2.0)
    if name in {"sphere", "mjcgeom_sphere"}:
        radius = as_float(record_value(record, "radius", "size", default=None), label=f"{label} radius")
        return "sphere", (radius,)
    if name in {"cylinder", "mjcgeom_cylinder"}:
        radius = as_float(record_value(record, "radius", default=None), label=f"{label} radius")
        height = as_float(record_value(record, "height", "length", default=None), label=f"{label} height")
        return "cylinder", (radius, height / 2.0)
    if name in {"capsule", "mjcgeom_capsule"}:
        radius = as_float(record_value(record, "radius", default=None), label=f"{label} radius")
        height = as_float(record_value(record, "height", "length", default=None), label=f"{label} height")
        return "capsule", (radius, max(0.0, height / 2.0 - radius))
    if name in {"cone", "mjcgeom_cone"}:
        radius = as_float(record_value(record, "radius", default=None), label=f"{label} radius")
        height = as_float(record_value(record, "height", "length", default=None), label=f"{label} height")
        return "cone", (radius, height / 2.0)
    if name in {"mesh", "convexmesh", "convex_mesh"}:
        attrs = record.get("attributes", {}) if isinstance(record.get("attributes", {}), Mapping) else {}
        str(record_value(record, "physics:approximation", default=attrs.get("physics:approximation", "mesh"))).lower()
        # USD PhysicsMeshCollisionAPI without an explicit approximation is a
        # triangle mesh; keep it as mesh so the existing collision-mesh path
        # receives points/indices from the raw GeoDomain record.
        return ("mesh", ())
    raise NotImplementedError(f"{label}: unsupported collider type {raw_type!r}")


def _geom_scale(geom_type: str, size: tuple[float, ...]) -> ek.vec3:
    if geom_type == "box":
        return ek.vec3(*size)
    if geom_type in {"sphere"}:
        return ek.vec3(size[0], size[0], size[0])
    return ek.vec3(size[0], size[1], size[1])


def _geometry_inertia(geom: CollisionGeom, density: float) -> tuple[float, tuple[float, float, float], Matrix3]:
    if geom.geom_type == "mesh":
        if not geom.mesh_vertices or not geom.mesh_faces:
            raise ValueError(f"{geom.path}: mesh vertices/faces are required for mass derivation")
        if len(geom.mesh_vertices) % 3:
            raise ValueError(f"{geom.path}: mesh vertices must contain xyz triples")
        vertices = np.asarray(geom.mesh_vertices, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(geom.mesh_faces, dtype=np.int32)
        mass, com, inertia, _ = moments.compute_inertia_mesh(density, vertices, faces, is_solid=True)
    elif geom.geom_type == "box":
        mass, com, inertia = moments.compute_inertia_box(density, *geom.size)
    elif geom.geom_type in ("sphere", "cylinder", "capsule", "cone"):
        compute = getattr(moments, "compute_inertia_" + geom.geom_type)
        size = geom.size
        mass, com, inertia = compute(density, *size)
    else:
        raise ValueError(f"{geom.path}: unsupported dynamic shape {geom.geom_type}")
    return float(mass), tuple(float(com[index]) for index in range(3)), _matrix_to_tuple(inertia)


def _aggregate_inertia(
    geoms: tuple[CollisionGeom, ...],
    density: float,
) -> tuple[float, tuple[float, float, float], Matrix3]:
    total_mass = 0.0
    first = (0.0, 0.0, 0.0)
    origin_inertia: Matrix3 = _diag_matrix((0.0, 0.0, 0.0))
    for geom in geoms:
        mass, com, inertia = _geometry_inertia(geom, density)
        if mass <= 0.0:
            continue
        local_com = _pose_position_plus(geom.local_pose, com)
        rotated = transform_inertia(
            mass,
            ek.mat33([list(row) for row in inertia]),
            ek.vec3(*local_com),
            _quat(geom.local_pose[1]),
        )
        total_mass += mass
        first = tuple(first[index] + mass * local_com[index] for index in range(3))
        origin_inertia = _matrix_add(origin_inertia, _matrix_to_tuple(rotated))
    if total_mass <= 0.0:
        raise ValueError("collider density produced non-positive mass")
    center = tuple(value / total_mass for value in first)
    return total_mass, center, _matrix_sub(origin_inertia, _parallel_axis(total_mass, center))


def _parse_body_inertia(
    record: Mapping[str, Any],
    *,
    label: str,
    meters: float,
) -> tuple[float | None, tuple[float, float, float] | None, Matrix3 | None, tuple[float, float, float, float] | None]:
    mass_raw = record_value(record, "mass", "physics:mass", default=None, authored_only=True)
    com_raw = record_value(
        record, "center_of_mass", "centerOfMass", "physics:centerOfMass", default=None, authored_only=True
    )
    inertia_raw = record_value(
        record,
        "inertia",
        "diagonal_inertia",
        "diagonalInertia",
        "physics:diagonalInertia",
        default=None,
        authored_only=True,
    )
    principal_raw = record_value(
        record, "principal_axes", "principalAxes", "physics:principalAxes", default=None, authored_only=True
    )
    mass = None if mass_raw is None else as_float(mass_raw, label=f"{label} mass")
    com = (
        None
        if com_raw is None
        else tuple(value * meters for value in as_vector(com_raw, 3, label=f"{label} centerOfMass"))
    )
    inertia = None
    if inertia_raw is not None:
        if hasattr(inertia_raw, "to_list"):
            inertia_raw = inertia_raw.to_list()
        if isinstance(inertia_raw, (list, tuple)) and len(inertia_raw) == 3:
            values = tuple(as_float(value, label=f"{label} inertia") * meters * meters for value in inertia_raw)
            inertia = _diag_matrix(values)
        else:
            inertia = _matrix_scale(_matrix3(inertia_raw, label=f"{label} inertia"), meters * meters)
    principal = None
    if principal_raw is not None:
        # USD/Ektro exposes Gf.Quat* as (real, imaginary), while the
        # backend-neutral dynamics records use xyzw.
        principal_values = as_vector(principal_raw, 4, label=f"{label} principalAxes")
        principal = as_quaternion(
            (principal_values[1], principal_values[2], principal_values[3], principal_values[0]),
            label=f"{label} principalAxes",
        )
    if principal is not None and inertia is not None:
        rotated = transform_inertia(
            1.0,
            ek.mat33([list(row) for row in inertia]),
            ek.vec3(0.0, 0.0, 0.0),
            _quat(principal),
        )
        inertia = _matrix_to_tuple(rotated)
    return mass, com, inertia, principal


def _scale_primitive_size(
    geom_type: str,
    size: tuple[float, ...],
    scales: tuple[float, float, float],
    *,
    label: str,
) -> tuple[float, ...]:
    """Bake a collider node's axis scale into an implicit primitive size.

    DCC/Isaac USD exports often keep the real size in ``xformOp:scale``; mesh
    colliders already bake that scale into their vertices.
    """

    if geom_type == "box":
        return tuple(value * scale for value, scale in zip(size, scales))
    if geom_type == "plane":
        return (size[0] * scales[0], size[1] * scales[1], size[2])
    largest = max(scales)
    if geom_type == "sphere":
        if largest - min(scales) > 1.0e-6 * largest:
            raise ValueError(f"{label}: sphere collider requires uniform scale, got {scales}")
        return (size[0] * scales[0],)
    if geom_type in {"cylinder", "capsule", "cone"}:
        if abs(scales[0] - scales[1]) > 1.0e-6 * largest:
            raise ValueError(f"{label}: {geom_type} collider requires uniform X/Y scale, got {scales}")
        return (size[0] * scales[0], size[1] * scales[2])
    raise NotImplementedError(f"{label}: unsupported implicit primitive {geom_type!r}")


def _matrix_axis_scales(matrix: ek.mat44, *, label: str) -> tuple[float, float, float]:
    """Extract positive linear axis scales without introducing a numpy dependency."""

    scales = tuple(math.sqrt(sum(float(matrix[row, column]) ** 2 for row in range(3))) for column in range(3))
    if any(not math.isfinite(value) or value <= 0.0 for value in scales):
        raise ValueError(f"{label}: xform contains an invalid scale")
    return scales


def _build_collider(
    source: GeoDomainRecords,
    record: Mapping[str, Any],
    body_paths: set[str],
    meters: float,
) -> CollisionGeom:
    path = _path(record, label=f"{source.object_name} collider")
    geom_type, size = _collider_type(record, label=path)
    size = tuple(value * meters for value in size)
    body_path = record_value(record, "body_path", "body", "rigid_body_path", default=None)
    if body_path is None:
        body_path = closest_ancestor(path, body_paths)
    if body_path is None:
        body_path = closest_ancestor(path, body_paths)
    if body_path is not None and body_path not in body_paths:
        raise ValueError(f"{path}: collider body_path {body_path!r} is not a rigid body")
    node_map = node_index_by_path(source.domain)
    body_world = None
    collider_world = None
    explicit_pose = pose_value(record, label=path)
    if explicit_pose is not None:
        local_pose = _scale_pose(explicit_pose, meters)
    else:
        node_id = record_value(record, "xform_node_id", "node_id", default=node_map.get(path))
        if node_id is None:
            # Mesh prims frequently sit below the authored Xform node.  Resolve
            # the nearest ancestor in the raw GeoDomain path table.
            ancestor = path
            while "/" in ancestor:
                ancestor = ancestor.rsplit("/", 1)[0]
                if ancestor in node_map:
                    node_id = node_map[ancestor]
                    break
        if node_id is None:
            raise ValueError(f"{path}: xform_node_id or local pose is required")
        collider_world = world_matrix(source, node_id, label=path)
        if body_path is None:
            local_pose = _pose_from_matrix(collider_world, label=path, meters_per_unit=meters)
        else:
            body_record_path = body_path
            body_node = node_map.get(body_record_path)
            if body_node is None:
                raise ValueError(f"{path}: body xform for {body_record_path} is missing")
            body_world = world_matrix(source, body_node, label=body_record_path)
            body_pose = _pose_from_matrix(body_world, label=body_record_path, meters_per_unit=meters)
            collider_pose = _pose_from_matrix(collider_world, label=path, meters_per_unit=meters)
            local_pose = _relative_pose(body_pose, collider_pose, label=f"{path} local pose")
    friction = record_value(record, "friction", "physics:friction", default=())
    friction_tuple = (
        ()
        if friction is None
        else tuple(as_vector(friction, len(friction), label=f"{path} friction"))
        if isinstance(friction, (list, tuple))
        else (as_float(friction, label=f"{path} friction"),)
    )
    condim = record_value(record, "condim", "physics:condim", default=None)
    mesh_vertices, mesh_faces = ((), ())
    if geom_type == "mesh":
        mesh_scales = (1.0, 1.0, 1.0)
        if collider_world is not None:
            mesh_scales = _matrix_axis_scales(collider_world, label=f"{path} xform")
        elif body_world is not None:
            mesh_scales = _matrix_axis_scales(body_world, label=f"{path} body xform")
        mesh_vertices, mesh_faces = build_collision_mesh(
            record,
            label=path,
            meters=meters,
            scales=mesh_scales,
        )
    if geom_type != "mesh" and collider_world is not None:
        size = _scale_primitive_size(
            geom_type,
            size,
            _matrix_axis_scales(collider_world, label=f"{path} xform"),
            label=path,
        )
    return CollisionGeom(
        path=path,
        body_path=body_path,
        geom_type=geom_type,
        size=size,
        local_pose=local_pose,
        collision_enabled=bool(record_value(record, "collision_enabled", "physics:collisionEnabled", default=True)),
        collision_group=int(record_value(record, "collision_group", "group", default=0)),
        margin=as_float(record_value(record, "margin", default=0.0), label=f"{path} margin"),
        gap=as_float(record_value(record, "gap", default=0.0), label=f"{path} gap"),
        friction=friction_tuple,
        restitution=as_float(record_value(record, "restitution", default=0.0), label=f"{path} restitution"),
        condim=None if condim is None else int(condim),
        mesh_path=record_value(record, "mesh_path", default=None),
        mesh_vertices=mesh_vertices,
        mesh_faces=mesh_faces,
    )


def _body_pose_from_record(source: GeoDomainRecords, record: Mapping[str, Any], meters: float, label: str) -> Pose:
    return _pose_for_record(source, record, label=label, meters=meters)


def _build_joint(
    source: GeoDomainRecords,
    record: Mapping[str, Any],
    body_map: Mapping[str, RigidBody],
    meters: float,
    *,
    label: str,
) -> RigidJoint:
    path = _path(record, label=label)
    parent = record_value(record, "body0", "body0_path", "parent_body_path", "parent", default=None)
    child = record_value(record, "body1", "body1_path", "child_body_path", "child", default=None)
    if parent == "":
        parent = None
    if not isinstance(child, str) or child not in body_map:
        raise ValueError(f"{path}: body1/child body is missing or unknown")
    if parent is not None and (not isinstance(parent, str) or parent not in body_map):
        raise ValueError(f"{path}: body0/parent body is missing or unknown")
    type_name = str(record_value(record, "joint_type", "type_name", "type", default="")).lower()
    type_map = {
        "physicsfixedjoint": "fixed",
        "fixed": "fixed",
        "physicsrevolutejoint": "hinge",
        "revolute": "hinge",
        "hinge": "hinge",
        "physicsprismaticjoint": "slide",
        "prismatic": "slide",
        "slide": "slide",
        "free": "free",
        "ball": "ball",
    }
    if type_name not in type_map:
        raise NotImplementedError(f"{path}: unsupported joint type {type_name!r}")
    joint_type = type_map[type_name]
    axis_raw = record_value(
        record, "axis", "physics:axis", default=(0.0, 0.0, 0.0) if joint_type in {"fixed", "free"} else None
    )
    if axis_raw is None:
        raise ValueError(f"{path}: joint axis is missing")
    if isinstance(axis_raw, str):
        axis = {
            "X": (1.0, 0.0, 0.0),
            "Y": (0.0, 1.0, 0.0),
            "Z": (0.0, 0.0, 1.0),
        }.get(axis_raw.upper())
        if axis is None:
            raise ValueError(f"{path}: unsupported joint axis {axis_raw!r}")
    else:
        axis = as_vector(axis_raw, 3, label=f"{path} axis")
    norm = math.sqrt(sum(value * value for value in axis))
    if joint_type not in {"fixed", "free"} and norm <= 0.0:
        raise ValueError(f"{path}: joint axis must not be zero")
    if norm > 0.0:
        axis = tuple(value / norm for value in axis)

    node_map = node_index_by_path(source.domain)

    def body_scales(body_path: str | None) -> tuple[float, float, float]:
        if body_path is None:
            return (1.0, 1.0, 1.0)
        node_id = node_map.get(body_path)
        if node_id is None:
            return (1.0, 1.0, 1.0)
        return _matrix_axis_scales(
            world_matrix(source, node_id, label=body_path),
            label=f"{path} body xform",
        )

    def frame_pose(index: int, body_path: str | None) -> Pose:
        explicit = pose_value(record, label=f"{path} frame {index}")
        if explicit is not None:
            return _scale_pose(explicit, meters)
        position = record_value(record, f"localPos{index}", f"physics:localPos{index}", default=None)
        quaternion = record_value(record, f"localRot{index}", f"physics:localRot{index}", default=None)
        if position is None and quaternion is None:
            return _IDENTITY_POSE
        if position is None or quaternion is None:
            raise ValueError(f"{path}: local frame {index} requires both position and rotation")
        # Ektro's PhysicsJoint index records expose USD quaternions as wxyz;
        # RigidJoint uses the backend-neutral xyzw convention.
        quaternion = as_vector(quaternion, 4, label=f"{path} localRot{index}")
        quaternion = (quaternion[1], quaternion[2], quaternion[3], quaternion[0])
        scales = body_scales(body_path)
        return (
            tuple(
                value * meters * scale
                for value, scale in zip(as_vector(position, 3, label=f"{path} localPos{index}"), scales)
            ),
            as_quaternion(quaternion, label=f"{path} localRot{index}"),
        )

    parent_pose = frame_pose(0, parent)
    child_pose = frame_pose(1, child)
    positions = record_value(record, "initial_position", "initial_q", default=())
    velocities = record_value(record, "initial_velocity", "initial_qd", default=())
    if positions is None:
        positions = ()
    if velocities is None:
        velocities = ()
    position_tuple = (
        tuple(as_vector(positions, len(positions), label=f"{path} initial position"))
        if isinstance(positions, (list, tuple))
        else (as_float(positions, label=f"{path} initial position"),)
    )
    velocity_tuple = (
        tuple(as_vector(velocities, len(velocities), label=f"{path} initial velocity"))
        if isinstance(velocities, (list, tuple))
        else (as_float(velocities, label=f"{path} initial velocity"),)
    )

    def optional_values(name: str) -> tuple[float, ...]:
        raw = record_value(record, name, f"physics:{name}", default=())
        if raw is None:
            return ()
        if isinstance(raw, (list, tuple)):
            return tuple(as_vector(raw, len(raw), label=f"{path} {name}"))
        return (as_float(raw, label=f"{path} {name}"),)

    velocity_limit = record_value(record, "velocity_limit", default=None)
    if velocity_limit is not None:
        if (
            type(velocity_limit) not in (int, float)
            or not math.isfinite(velocity_limit)
            or not 0.0 <= velocity_limit <= 3.4028234663852886e38
        ):
            raise ValueError(f"{path}: velocity_limit must be a finite non-negative float32 scalar")
        if joint_type not in {"hinge", "slide"}:
            raise NotImplementedError(f"{path}: velocity_limit requires a hinge or slide joint")
        velocity_limit = float(velocity_limit)
    def optional_limit_pair() -> tuple[tuple[float, ...], tuple[float, ...]]:
        raw_low = record_value(record, "lowerLimit", "physics:lowerLimit", default=None, authored_only=True)
        raw_high = record_value(record, "upperLimit", "physics:upperLimit", default=None, authored_only=True)
        if raw_low is None and raw_high is None:
            return (), ()
        low_seq = tuple(raw_low) if isinstance(raw_low, (list, tuple)) else (() if raw_low is None else (raw_low,))
        high_seq = tuple(raw_high) if isinstance(raw_high, (list, tuple)) else (() if raw_high is None else (raw_high,))
        if (
            len(low_seq) == len(high_seq)
            and len(low_seq) > 0
            and all(
                isinstance(lo, (int, float))
                and isinstance(hi, (int, float))
                and math.isinf(lo)
                and lo < 0.0
                and math.isinf(hi)
                and hi > 0.0
                for lo, hi in zip(low_seq, high_seq)
            )
        ):
            return (), ()
        lower_vals = tuple(as_float(v, label=f"{path} lowerLimit") for v in low_seq)
        upper_vals = tuple(as_float(v, label=f"{path} upperLimit") for v in high_seq)
        return lower_vals, upper_vals

    lower, upper = optional_limit_pair()
    if (lower or upper) and (len(lower) != len(upper) or any(left > right for left, right in zip(lower, upper))):
        raise ValueError(f"{path}: joint limits must contain matching lower/upper values")
    raw_friction_solimp = record_value(record, "mjc:solimpfriction", default=None)
    friction_solimp = ()
    if raw_friction_solimp is not None:
        if joint_type not in {"hinge", "slide"}:
            raise ValueError(f"{path}: mjc:solimpfriction requires a hinge or slide joint")
        friction_solimp = as_vector(raw_friction_solimp, 5, label=f"{path} mjc:solimpfriction")
    return RigidJoint(
        path=path,
        authored=True,
        parent_body_path=parent,
        child_body_path=child,
        joint_type=joint_type,
        parent_pose=parent_pose,
        child_pose=child_pose,
        axis=axis,
        limit_lower=lower,
        limit_upper=upper,
        friction=optional_values("friction"),
        passive_damping=optional_values("damping"),
        armature=optional_values("armature"),
        initial_position=position_tuple,
        initial_velocity=velocity_tuple,
        enabled=bool(record_value(record, "enabled", "physics:jointEnabled", default=True)),
        velocity_limit=velocity_limit,
        friction_solimp=friction_solimp,
    )


def _parent_first_bodies(body_map: Mapping[str, RigidBody]) -> tuple[RigidBody, ...]:
    """Return bodies in deterministic parent-first topology order."""
    for body in body_map.values():
        if body.parent_path is not None and body.parent_path not in body_map:
            raise ValueError(f"{body.path}: parent body {body.parent_path!r} is unknown")

    result: list[RigidBody] = []
    pending = set(body_map)
    emitted: set[str] = set()
    while pending:
        ready = sorted(
            path for path in pending if body_map[path].parent_path is None or body_map[path].parent_path in emitted
        )
        if not ready:
            cycle = ", ".join(sorted(pending))
            raise ValueError(f"rigid body hierarchy contains a cycle: {cycle}")
        for path in ready:
            result.append(body_map[path])
            emitted.add(path)
        pending.difference_update(ready)
    return tuple(result)


def _generated_free_joint(body: RigidBody) -> RigidJoint:
    position, quaternion = body.pose
    return RigidJoint(
        path=f"{body.path}.__free_base",
        authored=False,
        parent_body_path=None,
        child_body_path=body.path,
        joint_type="free",
        parent_pose=_IDENTITY_POSE,
        child_pose=_IDENTITY_POSE,
        axis=(0.0, 0.0, 0.0),
        initial_position=position + quaternion,
        initial_velocity=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )


def _normalize_joint_limits(source: GeoDomainRecords, joint: RigidJoint) -> RigidJoint:
    """Normalize hinge limits to the degree convention stored in RigidJoint."""

    if joint.joint_type != "hinge" or getattr(source.domain, "source_format", None) != "urdf":
        return joint
    return replace(
        joint,
        limit_lower=tuple(float(ek.math.degrees(value)) for value in joint.limit_lower),
        limit_upper=tuple(float(ek.math.degrees(value)) for value in joint.limit_upper),
    )


def _build_articulations(
    sources: tuple[GeoDomainRecords, ...],
    body_map: Mapping[str, RigidBody],
    joints: tuple[RigidJoint, ...],
) -> tuple[Articulation, ...]:
    results: list[Articulation] = []
    explicit_roots: set[str] = set()
    for source in sources:
        for record in source.articulations:
            path = _path(record, label=f"{source.object_name} articulation")
            root = record_value(record, "root_body_path", "root", default=None)
            if not isinstance(root, str) or root not in body_map:
                raise ValueError(f"{path}: root_body_path is missing or unknown")
            body_paths = record_value(record, "body_paths", "bodies", default=None)
            joint_paths = record_value(record, "joint_paths", "joints", default=None)
            if body_paths is None or joint_paths is None:
                raise ValueError(f"{path}: body_paths and joint_paths are required")
            body_tuple = tuple(str(item) for item in body_paths)
            joint_tuple = tuple(str(item) for item in joint_paths)
            if root not in body_tuple:
                raise ValueError(f"{path}: root body is not in body_paths")
            results.append(Articulation(path, root, body_tuple, joint_tuple, _tags(record, label=path)))
            explicit_roots.add(root)

    children: dict[str | None, list[RigidJoint]] = defaultdict(list)
    for joint in joints:
        children[joint.parent_body_path].append(joint)
    for source in sources:
        for record in source.bodies:
            if not bool(record_value(record, "articulation_root", "is_articulation_root", default=False)):
                continue
            root = _path(record, label=f"{source.object_name} articulation root")
            if root in explicit_roots:
                continue
            body_paths: list[str] = []
            joint_paths: list[str] = []
            pending = [root]
            while pending:
                current = pending.pop(0)
                if current in body_paths:
                    continue
                if current not in body_map:
                    raise ValueError(f"{root}: articulation body {current!r} is unknown")
                body_paths.append(current)
                for joint in children.get(current, ()):
                    joint_paths.append(joint.path)
                    pending.append(joint.child_body_path)
            for joint in joints:
                if joint.child_body_path in body_paths and joint.path not in joint_paths:
                    joint_paths.append(joint.path)
            results.append(
                Articulation(
                    path=str(record_value(record, "articulation_path", "articulation_root_path", default=root)),
                    root_body_path=root,
                    body_paths=tuple(body_paths),
                    joint_paths=tuple(joint_paths),
                    tags=_tags(record, label=root),
                )
            )
    return tuple(sorted(results, key=lambda item: item.root_body_path))


def _select_rigid_inputs(
    scene: Any,
    sources: tuple[GeoDomainRecords, ...],
    *,
    selections: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...],
) -> tuple[
    tuple[GeoDomainRecords, ...],
    tuple[RigidBody, ...],
    tuple[CollisionGeom, ...],
    frozenset[tuple[str, str]],
]:
    """Select source identities and close topology before interpreting physics."""
    mounts = {source.object_name: source.object_name for source in sources}
    prefixes = {source.object_name: "" for source in sources}
    bodies, joints, geoms, articulations = {}, {}, {}, {}
    for source in sources:
        owner = mounts[source.object_name]
        for records, index in (
            (source.bodies, bodies),
            (source.joints, joints),
            (source.colliders, geoms),
            (source.articulations, articulations),
        ):
            keys = tuple((owner, _path(record, label=source.object_name)) for record in records)
            if len(set(keys)) != len(keys) or index.keys() & set(keys):
                raise ValueError(f"duplicate source path in owner: {owner}")
            index.update(zip(keys, records))
    extra_bodies = scene.extra_bodies if scene is not None else ()
    extra_geoms = scene.extra_geoms if scene is not None else ()
    for body in extra_bodies:
        if not isinstance(body, RigidBody):
            raise TypeError("context.extra_bodies must contain RigidBody records")
        bodies[("", body.path)] = {"path": body.path, "parent_path": body.parent_path, "tags": body.tags}
    for geom in extra_geoms:
        if not isinstance(geom, CollisionGeom):
            raise TypeError("context.extra_geoms must contain CollisionGeom records")
        geoms[("", geom.path)] = {"path": geom.path, "body_path": geom.body_path}

    joint_ends = {
        key: (
            record_value(record, "body0", "body0_path", "parent_body_path", "parent", default=None) or None,
            record_value(record, "body1", "body1_path", "child_body_path", "child", default=None),
        )
        for key, record in joints.items()
    }
    parents = {}
    joint_parents_by_owner = defaultdict(dict)
    for (owner, _), (parent, child) in joint_ends.items():
        key = (owner, child)
        if key in parents and parents[key] != parent:
            raise ValueError(f"{key}: multiple parent joints are not allowed")
        parents[key] = parent
        joint_parents_by_owner[owner][child] = parent
    body_paths_by_owner = defaultdict(set)
    for key, record in bodies.items():
        parents[key] = _body_parent(key[1], record, joint_parents_by_owner[key[0]])
        body_paths_by_owner[key[0]].add(key[1])
    geom_bodies = {
        key: record_value(record, "body_path", "body", "rigid_body_path", default=None)
        or closest_ancestor(key[1], body_paths_by_owner[key[0]])
        for key, record in geoms.items()
    }

    # Authored articulation roots can be represented on a body rather than a
    # separate record. Derive membership from joint links, without mass/poses.
    for key, record in bodies.items():
        if not record_value(record, "articulation_root", "is_articulation_root", default=False):
            continue
        root = key[1]
        if any(
            owner == key[0] and record_value(item, "root_body_path", "root") == root
            for (owner, _), item in articulations.items()
        ):
            continue
        members = {root}
        while True:
            expanded = members | {
                child for (owner, _), (parent, child) in joint_ends.items() if owner == key[0] and parent in members
            }
            if expanded == members:
                break
            members = expanded
        path = str(record_value(record, "articulation_path", "articulation_root_path", default=root))
        articulations[(key[0], path)] = {
            "path": path,
            "root_body_path": root,
            "body_paths": tuple(members),
            "joint_paths": tuple(
                path for (owner, path), (_, child) in joint_ends.items() if owner == key[0] and child in members
            ),
            "tags": _tags(record, label=root),
        }

    selected_bodies, selected_joints, selected_geoms, selected_arts = set(), set(), set(), set()
    all_keys = bodies.keys() | joints.keys() | geoms.keys() | articulations.keys()
    for paths, tags in selections:
        if not paths and not tags:
            raise ValueError("src_paths and src_tags cannot both be empty")
        if any(not isinstance(path, str) or not path.startswith("/") for path in paths):
            raise ValueError("src_paths entries must be canonical paths")
        if any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError("src_tags entries must be non-empty strings")
        owners_for_path = {}
        for path in paths:
            canonical_owners = {owner for owner in prefixes if path == owner or path.startswith(owner + "/")}
            if any(
                path == "/root/obj" + local or path.startswith("/root/obj" + local + "/")
                for owner, local in all_keys
                if owner == ""
            ):
                canonical_owners.add("")
            raw_owners = {
                owner
                for owner, local in all_keys
                if local == path
                or local.startswith(path + "/")
                or ((owner, local) in articulations and path.startswith(local + "/"))
            }
            owners = canonical_owners or raw_owners
            if len(owners) > 1:
                raise ValueError(f"ambiguous source path: {path}; use a Scene canonical path")
            if not owners:
                raise ValueError(f"src_paths did not select any source: {path}")
            owners_for_path[path] = owners
        picked = []
        for index in (bodies, joints, geoms, articulations):
            found = set()
            for key, record in index.items():
                owner, local = key
                candidates = (local, prefixes.get(owner, "/root/obj") + local)
                path_match = any(
                    owner in owners_for_path[path]
                    and any(
                        candidate == path
                        or candidate.startswith(path + "/")
                        or (index is articulations and path.startswith(candidate + "/"))
                        for candidate in candidates
                    )
                    for path in paths
                )
                tag_match = bool(set(tags) & set(_tags(record, label=local)))
                # Joint/collider selection follows paths; tags describe bodies
                # and articulations, matching the existing MuJoCo selection.
                matched = (
                    (path_match and not tags)
                    if index is joints or index is geoms
                    else ((not paths or path_match) and (not tags or tag_match))
                )
                found.update((key,) if matched else ())
            picked.append(found)
        body_keys, joint_keys, geom_keys, art_keys = picked
        if not body_keys and not joint_keys and not geom_keys and not art_keys:
            raise ValueError("src_paths/src_tags did not select any rigid body, articulation, or collider")
        selected_bodies.update(body_keys)
        selected_joints.update(joint_keys)
        selected_geoms.update(geom_keys)
        selected_arts.update(art_keys)

    # Monotone closure over source keys: cycles terminate here and are rejected
    # by the existing topology validator during complete construction.
    while True:
        before = (len(selected_bodies), len(selected_joints), len(selected_geoms), len(selected_arts))
        selected_arts.update(
            key
            for key, record in articulations.items()
            if any(
                (key[0], path) in selected_bodies for path in record_value(record, "body_paths", "bodies", default=())
            )
        )
        for key in tuple(selected_arts):
            record = articulations[key]
            selected_bodies.update((key[0], path) for path in record_value(record, "body_paths", "bodies", default=()))
            selected_joints.update((key[0], path) for path in record_value(record, "joint_paths", "joints", default=()))
        selected_bodies.update(
            (owner, geom_bodies[(owner, path)])
            for owner, path in selected_geoms
            if geom_bodies[(owner, path)] is not None
        )
        selected_bodies.update(
            (owner, parents[(owner, path)])
            for owner, path in tuple(selected_bodies)
            if (owner, path) in parents and parents[(owner, path)] is not None
        )
        selected_joints.update(key for key, (_, child) in joint_ends.items() if (key[0], child) in selected_bodies)
        for key in tuple(selected_joints):
            parent, child = joint_ends[key]
            selected_bodies.add((key[0], child))
            if parent is not None:
                selected_bodies.add((key[0], parent))
        selected_geoms.update(key for key, body in geom_bodies.items() if (key[0], body) in selected_bodies)
        after = (len(selected_bodies), len(selected_joints), len(selected_geoms), len(selected_arts))
        if before == after:
            break
    if selected_bodies - bodies.keys() or selected_joints - joints.keys():
        raise ValueError("selected topology references an unknown body or joint")
    selected_sources = []
    for source in sources:
        owner = mounts[source.object_name]
        body_records = tuple(record for record in source.bodies if (owner, record["path"]) in selected_bodies)
        joint_records = tuple(record for record in source.joints if (owner, record["path"]) in selected_joints)
        geom_records = tuple(record for record in source.colliders if (owner, record["path"]) in selected_geoms)
        if not body_records and not joint_records and not geom_records:
            continue
        selected_sources.append(
            replace(
                source,
                bodies=body_records,
                joints=joint_records,
                colliders=geom_records,
                drives=tuple(
                    record
                    for record in source.drives
                    if (owner, record_value(record, "joint_path", "joint")) in selected_joints
                ),
                articulations=tuple(
                    record for record in source.articulations if (owner, record["path"]) in selected_arts
                ),
            )
        )
    return (
        tuple(selected_sources),
        tuple(body for body in extra_bodies if ("", body.path) in selected_bodies),
        tuple(geom for geom in extra_geoms if ("", geom.path) in selected_geoms),
        frozenset(selected_bodies | selected_joints | selected_geoms | selected_arts),
    )


def select_rigid_records(source: GeoDomainRecords, rule: AssetFilter) -> GeoDomainRecords:
    """Resolve an entity's source filter and retain required kinematic dependencies.

    Paths are local to this USD mount. Resolve before joining assets so two copies
    of an asset can use different filters without modifying the raw GeoDomain.
    """
    candidates = (
        record["path"]
        for records in (source.bodies, source.joints, source.colliders, source.articulations)
        for record in records
    )
    paths = rule.resolve(candidates)
    if not paths:
        raise ValueError(f"{source.object_name}: no physics records match {rule!r}")
    (selected,), _, _, _ = _select_rigid_inputs(None, (source,), selections=((paths, ()),))
    return selected


def _build_collision_geom_from_source(
    source: GeoDomainRecords,
    local_path: str,
) -> CollisionGeom:
    """Interpret one collider without performing any rigid-body mass work."""
    records = tuple(record for record in source.colliders if record.get("path") == local_path)
    if not records:
        raise KeyError(f"no source collider record: {local_path}")
    if len(records) != 1:
        raise ValueError(f"duplicate source collider path: {local_path}")
    meters = as_float(source.stage["meters_per_unit"], label=f"{source.object_name} meters_per_unit")
    if meters <= 0.0:
        raise ValueError("meters_per_unit must be positive")
    return _build_collider(source, records[0], {record["path"] for record in source.bodies}, meters)


def build_rigid_entity_from_records(
    scene: Any,
    sources: tuple[GeoDomainRecords, ...],
    *,
    gravity: tuple[float, float, float] | None = None,
    collapse_fixed_joints: bool | Iterable[str] = False,
    locked_joints: Mapping[str, Iterable[str]] | Iterable[str] | None = None,
    default_density: float = 1000.0,
) -> RigidEntityDesc:
    """Build a rigid description from an explicit, already selected source set."""
    return _build_rigid_entity_from_records(
        scene,
        sources,
        extra_bodies=scene.extra_bodies,
        extra_geoms=scene.extra_geoms,
        gravity=gravity,
        collapse_fixed_joints=collapse_fixed_joints,
        locked_joints=locked_joints,
        default_density=default_density,
    )


def _build_rigid_entity_from_records(
    scene: Any,
    sources: tuple[GeoDomainRecords, ...],
    *,
    extra_bodies: tuple[RigidBody, ...],
    extra_geoms: tuple[CollisionGeom, ...],
    gravity: tuple[float, float, float] | None,
    collapse_fixed_joints: bool | Iterable[str],
    locked_joints: Mapping[str, Iterable[str]] | Iterable[str] | None,
    default_density: float,
) -> RigidEntityDesc:
    """Build only the supplied closed input set; never rescan Scene physics."""
    collapse_all = False
    collapse_sources: set[str] = set()
    if isinstance(collapse_fixed_joints, bool):
        collapse_all = collapse_fixed_joints
    elif isinstance(collapse_fixed_joints, (str, bytes, bytearray)):
        raise TypeError("collapse_fixed_joints must be a boolean or iterable of entity names")
    else:
        collapse_sources = {str(item) for item in collapse_fixed_joints}
    locked_all: set[str] = set()
    locked_by_source: dict[str, set[str]] = {}
    if locked_joints is not None:
        if isinstance(locked_joints, Mapping):
            for key, items in locked_joints.items():
                locked_by_source[str(key)] = {str(v) for v in items}
        elif isinstance(locked_joints, (str, bytes, bytearray)):
            raise TypeError("locked_joints must be a mapping or iterable of joint names")
        else:
            locked_all = {str(v) for v in locked_joints}
    if isinstance(default_density, bool) or not isinstance(default_density, (int, float)):
        raise TypeError("default_density must be a finite positive number")
    default_density = float(default_density)
    if not math.isfinite(default_density) or default_density <= 0.0:
        raise ValueError("default_density must be a finite positive number")
    config = _scene_config(sources, gravity=gravity)
    normalized_sources = []
    for source in sources:
        if source.domain.source_format == "urdf":
            normalized_sources.append(source)
            continue
        joints = _normalize_joint_records(source.joints, meters_per_unit=config.meters_per_unit)
        drives = source.drives or _derive_drives(joints, meters_per_unit=config.meters_per_unit)
        normalized_sources.append(replace(source, joints=joints, drives=drives))
    sources = tuple(normalized_sources)
    body_records: list[tuple[GeoDomainRecords, Mapping[str, Any]]] = []
    body_map: dict[str, RigidBody] = {}
    source_for_body: dict[str, GeoDomainRecords] = {}
    for source in sources:
        for record in source.bodies:
            path = _path(record, label=f"{source.object_name} rigid body")
            # TODO: Namespace body/joint/geom paths by mount object_name when mounting multiple
            # copies of the same USD asset in one environment so prim paths do not collide.
            if path in source_for_body:
                raise ValueError(f"duplicate rigid body path: {path}")
            body_records.append((source, record))
            source_for_body[path] = source
    for body in extra_bodies:
        if not isinstance(body, RigidBody):
            raise TypeError("context.extra_bodies must contain RigidBody records")
        if body.path in body_map or any(str(record[1].get("path")) == body.path for record in body_records):
            raise ValueError(f"duplicate rigid body path: {body.path}")
        if body.parent_path is not None:
            raise ValueError(f"programmatic Ektro body {body.path} cannot declare parent_path")
        body_map[body.path] = body
    body_paths = {str(record[1]["path"]) for record in body_records} | {body.path for body in extra_bodies}
    joint_parent_by_child = _joint_parent_paths(sources, body_paths)
    for source, record in body_records:
        path = str(record["path"])
        label = f"{source.object_name}:{path}"
        pose = _body_pose_from_record(source, record, config.meters_per_unit, label)
        mass, com, inertia, principal_axes = _parse_body_inertia(record, label=label, meters=config.meters_per_unit)
        dynamic = _body_dynamic(record, label=label)
        parent_path = _body_parent(path, record, joint_parent_by_child)
        if parent_path is not None and parent_path not in body_paths:
            raise ValueError(f"{path}: parent body {parent_path!r} is unknown")
        starts_asleep = record_value(record, "physics:startsAsleep", default=False)
        if type(starts_asleep) is not bool:
            raise ValueError(f"{label}: physics:startsAsleep must be a bool")
        gravcomp = record_value(record, "gravcomp", default=None)
        extension_gravcomp = record_value(record, "lambda_sim:mujoco:gravcomp", default=None)
        if extension_gravcomp is not None:
            if type(extension_gravcomp) is not float or not 0.0 <= extension_gravcomp <= 1.0:
                raise ValueError(f"{label}: lambda_sim:mujoco:gravcomp must be a float in [0, 1]")
            if gravcomp is not None and gravcomp != extension_gravcomp:
                raise ValueError(f"{label}: conflicting gravcomp and lambda_sim:mujoco:gravcomp")
            gravcomp = extension_gravcomp
        body_map[path] = RigidBody(
            path=path,
            parent_path=parent_path,
            pose=pose,
            mass=mass,
            center_of_mass=com,
            inertia=inertia,
            gravcomp=as_float(0.0 if gravcomp is None else gravcomp, label=f"{label} gravcomp"),
            armature=as_float(record_value(record, "armature", default=0.0), label=f"{label} armature"),
            dynamic=dynamic,
            tags=_tags(record, label=label),
            principal_axes=principal_axes,
            starts_asleep=starts_asleep,
        )

    geom_records: list[tuple[GeoDomainRecords, Mapping[str, Any]]] = []
    geoms: list[CollisionGeom] = []
    for source in sources:
        for record in source.colliders:
            geom_records.append((source, record))
            geom = _build_collider(source, record, body_paths, config.meters_per_unit)
            if any(item.path == geom.path for item in geoms):
                raise ValueError(f"duplicate collider path: {geom.path}")
            geoms.append(geom)
    for geom in extra_geoms:
        if not isinstance(geom, CollisionGeom):
            raise TypeError("context.extra_geoms must contain CollisionGeom records")
        if any(item.path == geom.path for item in geoms):
            raise ValueError(f"duplicate collider path: {geom.path}")
        if geom.body_path is not None and geom.body_path not in body_paths:
            raise ValueError(f"{geom.path}: collider body_path {geom.body_path!r} is unknown")
        geoms.append(geom)
    # Geometry order is finalized after body topology is available.

    joints: list[RigidJoint] = []
    locked_joint_paths: set[str] = set()
    for source in sources:
        source_locked = locked_all | locked_by_source.get(source.object_name, set())
        for record in source.joints:
            joint = _build_joint(
                source,
                record,
                body_map,
                config.meters_per_unit,
                label=f"{source.object_name} joint",
            )
            joint = _normalize_joint_limits(source, joint)
            if source_locked and (joint.path in source_locked or joint.path.rsplit("/", 1)[-1] in source_locked):
                locked_joint_paths.add(joint.path)
                joint = replace(
                    joint,
                    joint_type="fixed",
                    limit_lower=(),
                    limit_upper=(),
                    friction=(),
                    passive_damping=(),
                    armature=(),
                    initial_position=(),
                    initial_velocity=(),
                    velocity_limit=None,
                )
            joints.append(joint)
    parent_joint_for_body: dict[str, RigidJoint] = {}
    for joint in joints:
        if joint.child_body_path in parent_joint_for_body:
            raise ValueError(f"body {joint.child_body_path} has multiple parent joints")
        parent_joint_for_body[joint.child_body_path] = joint
    bodies = _parent_first_bodies(body_map)
    body_order = {body.path: index for index, body in enumerate(bodies)}
    for body in bodies:
        has_attached_geometry = any(geom.body_path == body.path for geom in geoms)
        has_fixed_child = any(joint.parent_body_path == body.path and joint.joint_type == "fixed" for joint in joints)
        if (
            body.dynamic
            and body.parent_path is None
            and body.path not in parent_joint_for_body
            and (has_attached_geometry or not has_fixed_child)
        ):
            joints.append(_generated_free_joint(body))
    joints.sort(key=lambda item: (body_order[item.child_body_path], item.path))
    geoms.sort(
        key=lambda item: (
            body_order[item.body_path] if item.body_path is not None else -1,
            item.path,
        )
    )

    geoms_by_body: dict[str, list[CollisionGeom]] = defaultdict(list)
    for geom in geoms:
        if geom.body_path is not None:
            geoms_by_body[geom.body_path].append(geom)
    for path, body in list(body_map.items()):
        mass, com, inertia, principal_axes = body.mass, body.center_of_mass, body.inertia, body.principal_axes
        parent_joint = parent_joint_for_body.get(path)
        if (
            body.dynamic
            and (mass is None or com is None or inertia is None)
            and parent_joint is not None
            and parent_joint.joint_type == "fixed"
        ):
            body_map[path] = replace(body, dynamic=False)
            continue
        if body.dynamic and (mass is None or com is None or inertia is None):
            has_attached_geometry = bool(geoms_by_body.get(path))
            has_fixed_child = any(joint.parent_body_path == path and joint.joint_type == "fixed" for joint in joints)
            if not has_attached_geometry and has_fixed_child:
                body_map[path] = replace(body, dynamic=False)
                continue
            source = source_for_body.get(path)
            if source is None:
                raise ValueError(f"{path}: programmatic dynamic body is missing mass/inertia")
            record = next(item for item in source.bodies if item.get("path") == path)
            density_raw = record_value(record, "density", "physics:density", default=None, authored_only=True)
            if density_raw is None:
                for geom_record_source, geom_record in geom_records:
                    if (
                        record_value(geom_record, "body_path", "body", default=None)
                        or closest_ancestor(str(geom_record.get("path", "")), set(body_map))
                    ) == path:
                        density_raw = record_value(
                            geom_record,
                            "density",
                            "physics:density",
                            default=None,
                            authored_only=True,
                        )
                        if density_raw is not None:
                            break
            if density_raw is None:
                density = default_density
            else:
                density = as_float(density_raw, label=f"{path} density")
                if density <= 0.0:
                    raise ValueError(f"{path}: authored density must be positive for a dynamic body")
            attached_geoms = tuple(geoms_by_body.get(path, ()))
            try:
                derived_mass, derived_com, derived_inertia = _aggregate_inertia(attached_geoms, density)
            except ValueError as exc:
                # A visual-only/static USD mesh can be non-solid.  It must not
                # become a dynamic body merely because it has a rigid-body
                # record; require an authored mass instead of inventing one.
                if not attached_geoms:
                    body_map[path] = replace(body, dynamic=False)
                    continue
                raise ValueError(f"{path}: invalid dynamic collision geometry: {exc}") from exc
            target_mass = mass if mass is not None else derived_mass
            if derived_mass <= 1.0e-12 or not math.isfinite(derived_mass):
                # Non-solid authored collision meshes are static geometry unless
                # the USD explicitly supplies mass/inertia.
                if mass is None:
                    body_map[path] = replace(body, dynamic=False)
                    continue
                raise ValueError(f"{path}: authored mass cannot be applied to zero-volume collision geometry")
            scale = target_mass / derived_mass
            if com is None:
                com = derived_com
            if inertia is None:
                derived_origin = _matrix_add(derived_inertia, _parallel_axis(derived_mass, derived_com))
                target_origin = _matrix_scale(derived_origin, scale)
                inertia = _matrix_sub(target_origin, _parallel_axis(target_mass, com))
            mass = target_mass
            body_map[path] = RigidBody(
                path=body.path,
                parent_path=body.parent_path,
                pose=body.pose,
                mass=mass,
                center_of_mass=com,
                inertia=inertia,
                gravcomp=body.gravcomp,
                armature=body.armature,
                dynamic=body.dynamic,
                tags=body.tags,
                principal_axes=principal_axes,
                starts_asleep=body.starts_asleep,
            )
        if body.dynamic and (mass is None or mass <= 0.0 or com is None or inertia is None):
            raise ValueError(f"{path}: dynamic body requires positive mass, COM and inertia")

    articulations = _build_articulations(sources, body_map, tuple(joints))
    body_path_aliases: tuple[tuple[str, str | None], ...] = ()
    body_alias_relative_poses: tuple[tuple[str, str | None, Pose], ...] = ()
    removed_fixed_joint_paths: frozenset[str] = frozenset()
    if collapse_all or collapse_sources:
        collapsible_bodies = (
            None
            if collapse_all
            else frozenset(
                path for path, src in source_for_body.items() if src.object_name in collapse_sources
            )
        )
        (
            body_map,
            collapsed_joints,
            collapsed_geoms,
            articulations,
            body_path_aliases,
            body_alias_relative_poses,
            removed_fixed_joint_paths,
        ) = _collapse_fixed_joints(
            body_map,
            tuple(joints),
            tuple(geoms),
            articulations,
            collapsible_bodies=collapsible_bodies,
        )
        joints = list(collapsed_joints)
        geoms = list(collapsed_geoms)

    bodies = _parent_first_bodies(body_map)
    actuators: list[Actuator] = []
    joint_paths = {joint.path for joint in joints}
    skipped_drive_joints = locked_joint_paths | removed_fixed_joint_paths
    for source in sources:
        for record in source.drives:
            path = _path(record, label=f"{source.object_name} actuator")
            joint_path = record_value(record, "joint_path", "joint", default=None)
            if isinstance(joint_path, str) and joint_path in skipped_drive_joints:
                continue
            if not isinstance(joint_path, str) or joint_path not in joint_paths:
                raise ValueError(f"{path}: actuator joint_path is missing or unknown")
            mode = str(record_value(record, "mode", "type", default=""))
            if not mode:
                raise ValueError(f"{path}: actuator mode is missing")
            # UsdPhysics.DriveAPI type=force describes how a servo exerts its
            # effort; a drive with stiffness is a position servo, not a motor.
            if mode == "force" and float(record_value(record, "stiffness", default=0) or 0) > 0:
                mode = "position"
            elif mode == "force" and float(record_value(record, "damping", default=0) or 0) > 0:
                mode = "velocity"

            def values(name: str, *, record=record, path=path) -> tuple[float, ...]:
                raw = record_value(record, name, f"drive:{name}", default=())
                if raw is None:
                    return ()
                if isinstance(raw, (list, tuple)):
                    return tuple(as_vector(raw, len(raw), label=f"{path} {name}"))
                return (as_float(raw, label=f"{path} {name}"),)

            def range_value(name: str, *, record=record, path=path) -> tuple[float, float] | None:
                raw = record_value(record, name, f"drive:{name}", default=None)
                return None if raw is None else tuple(as_vector(raw, 2, label=f"{path} {name}"))

            actuators.append(
                Actuator(
                    path=path,
                    joint_path=joint_path,
                    mode=mode,
                    stiffness=as_float(
                        record_value(record, "stiffness", "drive:stiffness", default=0.0), label=f"{path} stiffness"
                    ),
                    damping=as_float(
                        record_value(record, "damping", "drive:damping", default=0.0), label=f"{path} damping"
                    ),
                    target_position=values("target_position"),
                    target_velocity=values("target_velocity"),
                    effort_limit=values("effort_limit"),
                    control_range=range_value("control_range"),
                    force_range=range_value("force_range"),
                )
            )
    actuators.sort(key=lambda item: (item.joint_path, item.path))

    initial_positions = tuple((joint.path, joint.initial_position) for joint in joints if joint.initial_position)
    initial_velocities = tuple((joint.path, joint.initial_velocity) for joint in joints if joint.initial_velocity)
    return RigidEntityDesc(
        scene=config,
        articulations=articulations,
        bodies=bodies,
        joints=tuple(joints),
        geoms=tuple(geoms),
        actuators=tuple(actuators),
        initial_state=RigidInitialState(
            joint_positions=initial_positions,
            joint_velocities=initial_velocities,
        ),
        body_path_aliases=body_path_aliases,
        body_alias_relative_poses=body_alias_relative_poses,
        body_canonical_paths=_body_canonical_paths(scene, bodies, source_for_body),
    )


def _body_canonical_paths(
    scene: Any,
    bodies: tuple[RigidBody, ...],
    source_for_body: Mapping[str, GeoDomainRecords],
) -> tuple[tuple[str, str | None], ...]:
    """Map USD body paths to Scene canonical paths.

    ``RigidBody.path`` stays the USD prim path (selection, aliasing, render
    binding); downstream solvers are configured with Scene canonical paths.
    Programmatic Ektro primitives have no Scene identity and map to ``None``.
    """

    if not source_for_body:
        return tuple((body.path, None) for body in bodies)

    # Scene.object_list.  Its source name is already the logical entity path.
    return tuple(
        (body.path, f"{source.object_name}{body.path}")
        if (source := source_for_body.get(body.path)) is not None
        else (body.path, None)
        for body in bodies
    )
