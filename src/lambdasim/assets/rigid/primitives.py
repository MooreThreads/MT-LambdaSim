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

"""Compile procedural shapes and imported rigid geometry into scene descriptions."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from lambdasim.assets.registry import Asset
from lambdasim.assets.rigid.description import CollisionGeom, RigidBody, RigidEntityDesc
from lambdasim.assets.rigid.interpreter import build_rigid_entity_from_records, select_rigid_records
from lambdasim.assets.rigid.overrides import EntityRigidMembership, apply_rigid_property_overrides
from lambdasim.assets.rigid.reader import read_geo_domain_records
from lambdasim.core.selection import AssetFilter
from lambdasim.geometry.inertia import compute_inertia_box, compute_inertia_cylinder, compute_inertia_sphere


@dataclass(frozen=True, slots=True)
class PrimitiveSpec:
    """A procedural rigid declaration consumed during rigid compilation."""

    path: str
    """Logical identifier used to name the body and its collider."""
    kind: str
    """Shape type: ``box``, ``sphere``, ``plane``, or ``cylinder``."""
    position: tuple[float, float, float]
    """Center in local or world coordinates [m]."""
    quaternion_xyzw: tuple[float, float, float, float]
    """Orientation in ``(x, y, z, w)`` order."""
    size: tuple[float, ...]
    """Box half-extents, sphere radius, plane extents, or cylinder ``(radius, half_height)`` [m]."""
    static: bool = False
    """Attach the collider to the world rather than creating a movable body."""
    mass: float | None = None
    """Explicit mass [kg]; use density and shape volume when omitted."""
    density: float = 1000.0
    """Density used to derive mass [kg/m^3]."""
    friction: tuple[float, ...] = ()
    """Sliding, torsional and rolling friction; an empty tuple uses solver defaults."""

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("primitive path must be a non-empty string")
        if self.kind not in {"box", "sphere", "plane", "cylinder"}:
            raise ValueError(f"unsupported primitive kind: {self.kind!r}")
        expected_size_len = {"sphere": 1, "cylinder": 2, "box": 3, "plane": 3}[self.kind]
        if len(self.size) != expected_size_len:
            raise ValueError(f"{self.kind} primitive requires {expected_size_len} size values")
        if self.kind == "plane" and not self.static:
            raise ValueError("plane primitive must be static")
        if len(self.position) != 3 or len(self.quaternion_xyzw) != 4:
            raise ValueError("primitive pose has invalid shape")
        if not all(math.isfinite(float(v)) for v in (*self.position, *self.quaternion_xyzw, *self.size)):
            raise ValueError("primitive values must be finite")
        if any(float(v) <= 0.0 for v in self.size):
            raise ValueError("primitive size must be positive")
        if not self.static and (self.mass is not None and float(self.mass) <= 0.0):
            raise ValueError("dynamic primitive mass must be positive")
        if self.density <= 0.0:
            raise ValueError("primitive density must be positive")


@dataclass(frozen=True, slots=True)
class RigidCompileContext:
    """Procedural bodies and colliders to merge with the imported records."""

    extra_bodies: tuple[RigidBody, ...] = ()
    """Rigid bodies created from procedural declarations."""
    extra_geoms: tuple[CollisionGeom, ...] = ()
    """Colliders created from procedural declarations."""


@dataclass(frozen=True, slots=True)
class CompiledEntity:
    """Immutable result of one asset selection/interpretation pass."""

    entity_path: str
    """Logical path to the compiled asset mount."""
    asset: Asset | None
    """Source asset, or ``None`` for a composition of several sources."""
    selected_paths: tuple[str, ...]
    """Paths retained by the source selection."""
    description: RigidEntityDesc | Any
    """Interpretation consumed by the solver compiler."""


class RigidImporter:
    """Interpret selected ``GeoDomain`` records and procedural primitives into ``RigidEntityDesc``."""

    def __init__(self, compiler=None) -> None:
        """Initialize the rigid importer with an optional custom single-asset compiler.

        Args:
            compiler: Optional callable ``(asset, selection, selected_paths) -> RigidEntityDesc``
                used by ``compile()`` when an asset does not carry a pre-built description.
        """
        self.compiler = compiler
        self._selected_sources = {}

    def compile(
        self,
        *,
        entity_path: str,
        asset: Asset,
        asset_filter: AssetFilter | None = None,
        source_paths: Iterable[str] = (),
    ) -> CompiledEntity:
        """Compile the selected paths of a single asset."""
        if not isinstance(entity_path, str) or not entity_path.strip():
            raise ValueError("entity_path must be a non-empty string")
        if not isinstance(asset, Asset):
            raise TypeError("asset must be an Asset")
        available = tuple(source_paths)
        selected = (asset_filter or AssetFilter()).resolve(available)
        description = asset.metadata.get("rigid_entity_desc")
        if description is None:
            if self.compiler is None:
                raise NotImplementedError("RigidImporter requires an explicit GeoDomain compiler")
            description = self.compiler(asset=asset, asset_filter=asset_filter, selected_paths=selected)
        return CompiledEntity(entity_path, asset, selected, description)

    def compile_from_domains(
        self,
        *,
        entity_path: str,
        asset: Asset,
        domains: tuple[tuple[str, Any], ...],
        asset_filter: AssetFilter | None = None,
        gravity: tuple[float, float, float] | None = None,
        collapse_fixed_joints: bool = False,
        default_density: float = 1000.0,
    ) -> CompiledEntity:
        """Build a rigid description from selected records in the supplied GeoDomains."""

        if not isinstance(asset, Asset):
            raise TypeError("asset must be an Asset")
        records = tuple(r for name, domain in domains if (r := read_geo_domain_records(name, domain)) is not None)
        if asset_filter is not None:
            records = tuple(select_rigid_records(record, asset_filter) for record in records)
        desc = build_rigid_entity_from_records(
            RigidCompileContext(),
            records,
            gravity=gravity,
            collapse_fixed_joints=collapse_fixed_joints,
            default_density=default_density,
        )
        selected = tuple(record.object_name for record in records)
        return CompiledEntity(entity_path, asset, selected, desc)

    def compile_scene(
        self,
        scene: Any,
        *,
        env_id: int = 0,
    ) -> CompiledEntity:
        """Compose the selected environment's rigid geometry and procedural colliders."""
        domains: list[tuple[str, Any]] = []
        mounts = {spec.name: spec for spec in scene.rigid_mounts(env_id)}
        for spec in mounts.values():
            if spec.asset is None:
                continue
            domain = spec.asset.geo_domain
            meta = spec.asset.metadata
            if domain is None and "primitive" not in meta and "table_parts" not in meta:
                raise ValueError(f"{spec.name}: rigid entity requires a GeoDomain or primitive specification")
            if (
                domain is not None
                and "primitive" not in meta
                and "table_parts" not in meta
                and getattr(domain, "metadata", None) is not None
            ):
                domains.append((spec.name, domain))
        pieces = []
        proc_bodies: dict[str, set[str]] = {}
        proc_geoms: dict[str, set[str]] = {}
        for spec in mounts.values():
            meta = spec.asset.metadata if spec.asset else {}
            if "primitive" in meta:
                prim = meta["primitive"]
                pieces.append(prim)
                if not prim.static:
                    proc_bodies.setdefault(spec.name, set()).add(prim.path)
                proc_geoms.setdefault(spec.name, set()).add(f"{prim.path}/Collision")
            table_parts = meta.get("table_parts", ())
            if table_parts:
                pieces.extend(table_parts)
                geom_set = proc_geoms.setdefault(spec.name, set())
                for part in table_parts:
                    geom_set.add(f"{part.path}/Collision")
        extras_bodies, extras_geoms = _primitive_records(pieces)
        # table specifications are expanded into the same primitive record list

        records = []
        usd_bodies: dict[str, set[str]] = {}
        usd_geoms: dict[str, set[str]] = {}
        usd_joints: dict[str, set[str]] = {}
        for mount, domain in domains:
            spec = mounts[mount]
            key = spec.asset.key, spec.filter, mount
            if key not in self._selected_sources:
                record = read_geo_domain_records(mount, domain)
                self._selected_sources[key] = (
                    select_rigid_records(record, spec.filter) if record and spec.filter else record
                )
            selected_record = self._selected_sources[key]
            if selected_record is not None:
                records.append(selected_record)
                usd_bodies[mount] = {body["path"] for body in selected_record.bodies}
                usd_geoms[mount] = {collider["path"] for collider in selected_record.colliders}
                usd_joints[mount] = {joint["path"] for joint in selected_record.joints}
        static_body_paths = {
            body["path"] for record in records if mounts[record.object_name].static for body in record.bodies
        }
        rigid_entities = {entity.name: entity for entity in scene.entities if entity.kind == "rigid"}
        collapse_mounts = tuple(
            name for name, entity in rigid_entities.items() if getattr(entity, "_collapse_fixed_joints", False)
        )
        locked_by_mount = {
            name: entity._locked_joints
            for name, entity in rigid_entities.items()
            if getattr(entity, "_locked_joints", ())
        }
        desc = build_rigid_entity_from_records(
            RigidCompileContext(tuple(extras_bodies), tuple(extras_geoms)),
            tuple(records),
            gravity=scene.gravity,
            collapse_fixed_joints=collapse_mounts if collapse_mounts else False,
            locked_joints=locked_by_mount or None,
        )
        if static_body_paths:
            static_paths = set(static_body_paths)
            desc = replace(
                desc,
                bodies=tuple(
                    replace(body, dynamic=False) if body.path in static_paths else body for body in desc.bodies
                ),
                # Static USD assets must not retain authored slide/hinge joints;
                # a static body with no joint remains fixed in MuJoCo.
                joints=tuple(joint for joint in desc.joints if joint.child_body_path not in static_paths),
            )
        overrides_by_entity = {
            entity.name: overrides
            for entity in scene.entities
            if entity.kind == "rigid" and (overrides := entity._overrides_for_env(env_id))
        }
        desc = _apply_initial_transforms(desc, mounts, usd_bodies, proc_bodies, usd_geoms, proc_geoms)
        if overrides_by_entity:
            desc_body_paths = {body.path for body in desc.bodies}
            desc_geom_paths = {geom.path for geom in desc.geoms}
            desc_joint_paths = {joint.path for joint in desc.joints}
            membership_by_entity: dict[str, EntityRigidMembership] = {}
            for name in mounts:
                owned_bodies = (usd_bodies.get(name, set()) | proc_bodies.get(name, set())) & desc_body_paths
                owned_geoms = (
                    usd_geoms.get(name, set())
                    | proc_geoms.get(name, set())
                    | {geom.path for geom in desc.geoms if geom.body_path in owned_bodies}
                ) & desc_geom_paths
                owned_joints = (
                    usd_joints.get(name, set())
                    | {joint.path for joint in desc.joints if joint.child_body_path in owned_bodies}
                ) & desc_joint_paths
                membership_by_entity[name] = EntityRigidMembership(
                    bodies=frozenset(owned_bodies),
                    geoms=frozenset(owned_geoms),
                    joints=frozenset(owned_joints),
                )
            desc = apply_rigid_property_overrides(desc, overrides_by_entity, membership_by_entity)
        return CompiledEntity("/World", None, tuple(item.name for item in scene.entities), desc)


def _compose_pose_xyzw(
    mount: tuple[float, float, float, float, float, float, float],
    pose: tuple[tuple[float, float, float], tuple[float, float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Left-multiply a ``(position, quaternion_xyzw)`` pose by a 7-tuple mount transform."""
    m_pos = np.asarray(mount[:3], dtype=np.float64)
    m_rot = Rotation.from_quat(np.asarray(mount[3:], dtype=np.float64))
    p_pos = np.asarray(pose[0], dtype=np.float64)
    p_rot = Rotation.from_quat(np.asarray(pose[1], dtype=np.float64))
    world_pos = m_pos + m_rot.apply(p_pos)
    world_quat = (m_rot * p_rot).as_quat()
    return (
        (float(world_pos[0]), float(world_pos[1]), float(world_pos[2])),
        (float(world_quat[0]), float(world_quat[1]), float(world_quat[2]), float(world_quat[3])),
    )


def _apply_initial_transforms(
    desc: RigidEntityDesc,
    mounts: dict[str, Any],
    usd_bodies: dict[str, set[str]],
    proc_bodies: dict[str, set[str]],
    usd_geoms: dict[str, set[str]],
    proc_geoms: dict[str, set[str]],
) -> RigidEntityDesc:
    """Apply entity-level ``initial_transform`` declarations to compiled bodies, joints, and world geoms."""
    transforms_by_entity = {
        name: spec.initial_transform for name, spec in mounts.items() if spec.initial_transform is not None
    }
    if not transforms_by_entity:
        return desc

    body_mount: dict[str, tuple[float, float, float, float, float, float, float]] = {}
    geom_mount: dict[str, tuple[float, float, float, float, float, float, float]] = {}
    for name, transform in transforms_by_entity.items():
        for body_path in usd_bodies.get(name, set()) | proc_bodies.get(name, set()):
            body_mount[body_path] = transform
        for geom_path in usd_geoms.get(name, set()) | proc_geoms.get(name, set()):
            geom_mount[geom_path] = transform

    new_bodies = tuple(
        replace(body, pose=_compose_pose_xyzw(body_mount[body.path], body.pose)) if body.path in body_mount else body
        for body in desc.bodies
    )

    updated_free_initial: dict[str, tuple[float, ...]] = {}
    new_joints = []
    for joint in desc.joints:
        mount = body_mount.get(joint.child_body_path)
        if mount is not None and joint.parent_body_path is None:
            new_parent_pose = _compose_pose_xyzw(mount, joint.parent_pose)
            new_init_pos = joint.initial_position
            if joint.joint_type == "free" and len(joint.initial_position) == 7:
                composed = _compose_pose_xyzw(
                    mount,
                    (
                        (
                            float(joint.initial_position[0]),
                            float(joint.initial_position[1]),
                            float(joint.initial_position[2]),
                        ),
                        (
                            float(joint.initial_position[3]),
                            float(joint.initial_position[4]),
                            float(joint.initial_position[5]),
                            float(joint.initial_position[6]),
                        ),
                    ),
                )
                new_init_pos = (*composed[0], *composed[1])
                updated_free_initial[joint.path] = new_init_pos
            new_joints.append(replace(joint, parent_pose=new_parent_pose, initial_position=new_init_pos))
        else:
            new_joints.append(joint)

    new_geoms = tuple(
        replace(geom, local_pose=_compose_pose_xyzw(geom_mount[geom.path], geom.local_pose))
        if geom.body_path is None and geom.path in geom_mount
        else geom
        for geom in desc.geoms
    )

    new_initial_state = desc.initial_state
    if updated_free_initial and desc.initial_state.joint_positions:
        new_joint_positions = tuple(
            (path, updated_free_initial.get(path, vals)) for path, vals in desc.initial_state.joint_positions
        )
        new_initial_state = replace(desc.initial_state, joint_positions=new_joint_positions)

    new_alias_poses = tuple(
        (alias_path, target_path, _compose_pose_xyzw(body_mount[alias_path], rel_pose))
        if target_path is None and alias_path in body_mount
        else (alias_path, target_path, rel_pose)
        for alias_path, target_path, rel_pose in desc.body_alias_relative_poses
    )

    return replace(
        desc,
        bodies=new_bodies,
        joints=tuple(new_joints),
        geoms=new_geoms,
        initial_state=new_initial_state,
        body_alias_relative_poses=new_alias_poses,
    )


def _primitive_records(specs: Iterable[PrimitiveSpec]) -> tuple[list[Any], list[Any]]:
    """Convert procedural declarations to immutable rigid description records."""
    bodies: list[Any] = []
    geoms: list[Any] = []
    for spec in specs:
        pose = (spec.position, spec.quaternion_xyzw)
        if spec.kind == "box":
            extents = tuple(float(v) for v in spec.size)
            geom_path = f"{spec.path}/Collision"
            if spec.static:
                geoms.append(
                    CollisionGeom(
                        path=geom_path,
                        body_path=None,
                        geom_type="box",
                        size=extents,
                        local_pose=pose,
                        collision_enabled=True,
                        collision_group=0,
                        margin=0.0,
                        gap=0.0,
                        friction=spec.friction,
                        condim=3,
                    )
                )
            else:
                volume = 8.0 * extents[0] * extents[1] * extents[2]
                density = float(spec.density if spec.mass is None else spec.mass / volume)
                mass, com, inertia = compute_inertia_box(density, *extents)
                bodies.append(
                    RigidBody(
                        spec.path,
                        None,
                        pose,
                        float(mass),
                        tuple(float(com[i]) for i in range(3)),
                        tuple(tuple(float(inertia[r, c]) for c in range(3)) for r in range(3)),
                        0.0,
                        0.0,
                        True,
                    )
                )
                geoms.append(
                    CollisionGeom(
                        path=geom_path,
                        body_path=spec.path,
                        geom_type="box",
                        size=extents,
                        local_pose=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                        collision_enabled=True,
                        collision_group=0,
                        margin=0.0,
                        gap=0.0,
                        friction=spec.friction,
                        condim=3,
                    )
                )
        elif spec.kind == "plane":
            extents = tuple(float(v) for v in spec.size)
            geoms.append(
                CollisionGeom(
                    path=f"{spec.path}/Collision",
                    body_path=None,
                    geom_type="plane",
                    size=extents,
                    local_pose=pose,
                    collision_enabled=True,
                    collision_group=0,
                    margin=0.0,
                    gap=0.0,
                    friction=spec.friction,
                    condim=3,
                )
            )
        elif spec.kind == "cylinder":
            radius = float(spec.size[0])
            half_height = float(spec.size[1])
            geom_path = f"{spec.path}/Collision"
            if spec.static:
                geoms.append(
                    CollisionGeom(
                        path=geom_path,
                        body_path=None,
                        geom_type="cylinder",
                        size=(radius, half_height),
                        local_pose=pose,
                        collision_enabled=True,
                        collision_group=0,
                        margin=0.0,
                        gap=0.0,
                        friction=spec.friction,
                        condim=3,
                    )
                )
            else:
                volume = math.pi * radius * radius * (2.0 * half_height)
                density = float(spec.density if spec.mass is None else spec.mass / volume)
                mass, com, inertia = compute_inertia_cylinder(density, radius, half_height)
                bodies.append(
                    RigidBody(
                        spec.path,
                        None,
                        pose,
                        float(mass),
                        tuple(float(com[i]) for i in range(3)),
                        tuple(tuple(float(inertia[r, c]) for c in range(3)) for r in range(3)),
                        0.0,
                        0.0,
                        True,
                    )
                )
                geoms.append(
                    CollisionGeom(
                        path=geom_path,
                        body_path=spec.path,
                        geom_type="cylinder",
                        size=(radius, half_height),
                        local_pose=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                        collision_enabled=True,
                        collision_group=0,
                        margin=0.0,
                        gap=0.0,
                        friction=spec.friction,
                        condim=3,
                    )
                )
        else:
            radius = float(spec.size[0])
            if spec.static:
                geoms.append(
                    CollisionGeom(
                        path=f"{spec.path}/Collision",
                        body_path=None,
                        geom_type="sphere",
                        size=(radius,),
                        local_pose=pose,
                        collision_enabled=True,
                        collision_group=0,
                        margin=0.0,
                        gap=0.0,
                        friction=spec.friction,
                        condim=3,
                    )
                )
            else:
                density = float(spec.density if spec.mass is None else spec.mass / ((4.0 / 3.0) * math.pi * radius**3))
                mass, com, inertia = compute_inertia_sphere(density, radius)
                bodies.append(
                    RigidBody(
                        spec.path,
                        None,
                        pose,
                        float(mass),
                        tuple(float(com[i]) for i in range(3)),
                        tuple(tuple(float(inertia[r, c]) for c in range(3)) for r in range(3)),
                        0.0,
                        0.0,
                        True,
                    )
                )
                geoms.append(
                    CollisionGeom(
                        path=f"{spec.path}/Collision",
                        body_path=spec.path,
                        geom_type="sphere",
                        size=(radius,),
                        local_pose=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                        collision_enabled=True,
                        collision_group=0,
                        margin=0.0,
                        gap=0.0,
                        friction=spec.friction,
                        condim=3,
                    )
                )
    return bodies, geoms
