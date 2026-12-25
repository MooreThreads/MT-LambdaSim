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

"""Read raw USD or URDF facts already present in GeoDomain.

This module deliberately does not open ``GeoDomain.source_path``.  Missing physics
attributes are returned as missing values and are rejected by the builder when the
value is required for a selected dynamic model.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import ektro as ek

_PRIMITIVE_TYPES = frozenset({"Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Mesh"})
_JOINT_TYPES = frozenset({"PhysicsFixedJoint", "PhysicsRevoluteJoint", "PhysicsPrismaticJoint"})
_URDF_ACTUATED_JOINT_TYPES = frozenset({"PhysicsRevoluteJoint", "PhysicsPrismaticJoint"})
_DRIVE_AXES = {
    "angular": "drive:angular:physics:",
    "linear": "drive:linear:physics:",
}
_DRIVE_FIELDS = {
    "type": "mode",
    "stiffness": "stiffness",
    "damping": "damping",
    "maxForce": "effort_limit",
    "targetPosition": "target_position",
    "targetVelocity": "target_velocity",
}


@dataclass(frozen=True, slots=True)
class GeoDomainRecords:
    """Index source records and retain the domain needed to resolve transforms."""

    object_name: str
    """Name of the asset mount used for diagnostics."""
    domain: Any
    """Source domain with geometry buffers and transforms."""
    stage: Mapping[str, Any]
    """Source units and axis metadata."""
    physics: Mapping[str, Any]
    """Uninterpreted physics metadata."""
    bodies: tuple[Mapping[str, Any], ...]
    """Indexed rigid body prim records."""
    joints: tuple[Mapping[str, Any], ...]
    """Indexed joint prim records."""
    colliders: tuple[Mapping[str, Any], ...]
    """Indexed collision prim records."""
    drives: tuple[Mapping[str, Any], ...]
    """Indexed drive properties."""
    articulations: tuple[Mapping[str, Any], ...]
    """Indexed articulation roots and membership."""


def _read_urdf_lambda_sim_properties(geo_domain: ek.GeoDomain) -> None:
    """Bind typed extension properties without a physics-key allowlist."""
    document = geo_domain.metadata.get("urdf_source")
    if document is None:
        raise ValueError("URDF extensions require source nodes in GeoDomain.metadata['urdf_source']")
    nodes = document["nodes"]
    robotics = geo_domain.metadata["robotics"]
    owners = {("robot", document["root_id"]): geo_domain.attributes}
    owners.update({("link", record["name"]): record for record in robotics["rigid_bodies"]})
    owners.update({("joint", record["name"]): record for record in robotics["joints"]})
    pending = []
    seen = set()
    namespace = "{urn:lambdasim:urdf:1}"
    for node_id, node in nodes.items():
        tag = node["tag"]
        if not isinstance(tag, str) or not tag.startswith("{urn:lambdasim:urdf:"):
            continue
        label = f"{geo_domain.source_path}: {node_id} {tag}"
        if tag != namespace + "property":
            raise ValueError(f"{label}: cannot map extension structure/version to GeoDomain")
        attributes = node["attributes"]
        if set(attributes) != {"key", "type", "value"} or node["children"]:
            raise ValueError(f"{label}: property requires key/type/value and no child structure")
        key, value_type, lexical = (attributes[name]["value"] for name in ("key", "type", "value"))
        label = f"{label} key={key!r}"
        if not isinstance(key, str) or not re.fullmatch(r"lambda_sim:(?:[a-z][a-z0-9_]*:)+[a-z][a-z0-9_]*", key):
            raise ValueError(f"{label}: invalid namespaced property key")
        parent = nodes[node["parent_id"]]
        owner_kind = parent["tag"]
        owner_name = document["root_id"] if owner_kind == "robot" else parent["attributes"].get("name", {}).get("value")
        target = owners.get((owner_kind, owner_name))
        if target is None:
            raise ValueError(f"{label}: cannot map owner {owner_kind} {owner_name!r} to GeoDomain")
        identity = (id(target), key)
        if identity in seen or key in target:
            raise ValueError(f"{label}: duplicate property on {owner_kind} {owner_name!r}")
        if not isinstance(lexical, str):
            raise TypeError(f"{label}: property value must be XML text")
        value = lexical
        if value_type == "float":
            if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", lexical.strip()):
                raise ValueError(f"{label}: expected a finite decimal float")
            value = float(lexical)
            if not math.isfinite(value):
                raise ValueError(f"{label}: float must be finite")
        elif value_type == "int":
            if not re.fullmatch(r"[+-]?[0-9]+", lexical.strip()):
                raise ValueError(f"{label}: expected a decimal int")
            value = int(lexical)
        elif value_type == "bool":
            if lexical not in {"true", "false"}:
                raise ValueError(f"{label}: bool must be true or false")
            value = lexical == "true"
        elif value_type != "string":
            raise ValueError(f"{label}: cannot map type {value_type!r} to a GeoDomain scalar")
        seen.add(identity)
        pending.append((target, key, value))
    for target, key, value in pending:
        target[key] = value


def read_collider_paths(
    name: str,
    domain: Any,
) -> frozenset[str]:
    """Return active runtime collider prim paths without expanding full USD visual prim records."""
    source_format = getattr(domain, "source_format", None)
    if isinstance(source_format, str) and source_format.startswith("procedural:"):
        return frozenset()
    metadata = getattr(domain, "metadata", None)
    if not isinstance(metadata, Mapping):
        return frozenset()
    if source_format == "urdf":
        records = read_geo_domain_records(name, domain)
        return (
            frozenset()
            if records is None
            else frozenset(p for r in records.colliders if isinstance(p := r.get("path"), str) and p)
        )
    physics = metadata.get("usd_physics")
    if not isinstance(physics, Mapping):
        return frozenset()
    has_explicit_colliders = any(
        physics.get(key) is not None for key in ("colliders", "collision_geoms", "shapes")
    )
    has_indexed_paths = (
        isinstance(physics.get("collider_prim_paths"), (list, tuple))
        and isinstance(physics.get("inactive_prim_paths"), (list, tuple))
    )
    if not has_explicit_colliders and not has_indexed_paths:
        records = read_geo_domain_records(name, domain)
        return (
            frozenset()
            if records is None
            else frozenset(p for r in records.colliders if isinstance(p := r.get("path"), str) and p)
        )
    inactive_roots = frozenset(
        p for p in physics.get("inactive_prim_paths", ()) if isinstance(p, str) and p
    )
    if has_explicit_colliders:
        raw_paths: list[str] = []
        for key in ("colliders", "collision_geoms", "shapes"):
            items = physics.get(key)
            if isinstance(items, (list, tuple)):
                raw_paths = [
                    p
                    for item in items
                    if isinstance(item, Mapping) and isinstance(p := item.get("path"), str) and p
                ]
                break
    else:
        raw_paths = [p for p in physics["collider_prim_paths"] if isinstance(p, str) and p]
    active_paths = tuple(dict.fromkeys(p for p in raw_paths if not _is_inactive_path(p, inactive_roots)))
    if not active_paths:
        return frozenset()
    if source_format == "usd" and hasattr(domain, "is_in_prototype_batch"):
        in_proto = domain.is_in_prototype_batch(active_paths)
        return frozenset(p for p, flag in zip(active_paths, in_proto) if not flag)
    return frozenset(active_paths)


def read_geo_domain_records(name: str, domain) -> GeoDomainRecords | None:
    """Index rigid source records from a GeoDomain under the supplied mount name."""
    source_format = getattr(domain, "source_format", None)
    if isinstance(source_format, str) and source_format.startswith("procedural:"):
        # The procedural compiler supplies these physics records from the shape declarations.
        return None
    metadata = getattr(domain, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise TypeError(f"source object {name!r} GeoDomain.metadata must be a mapping")
    if getattr(domain, "source_format", None) == "urdf":
        return _read_urdf_records(name, domain, metadata)
    stage = metadata.get("usd_stage", {})
    physics = metadata.get("usd_physics", {})
    if not isinstance(stage, Mapping):
        raise TypeError(f"{name}: GeoDomain.metadata['usd_stage'] must be a mapping")
    if not isinstance(physics, Mapping):
        raise TypeError(f"{name}: GeoDomain.metadata['usd_physics'] must be a mapping")

    raw_prims = physics.get("prims", {})
    has_indexed_paths = (
        isinstance(physics.get("inactive_prim_paths"), (list, tuple))
        and isinstance(physics.get("collider_prim_paths"), (list, tuple))
        and isinstance(physics.get("physics_scene_paths"), (list, tuple))
    )
    if has_indexed_paths:
        inactive_roots = frozenset(
            p for p in physics["inactive_prim_paths"] if isinstance(p, str) and p
        )
        needed_paths: list[str] = []
        for keys in (
            ("rigid_bodies", "bodies", "links"),
            ("joints",),
            ("colliders", "collision_geoms", "shapes"),
            ("drives", "actuators", "joint_drives"),
        ):
            for key in keys:
                items = physics.get(key)
                if items is not None:
                    if isinstance(items, (list, tuple)):
                        for item in items:
                            if isinstance(item, Mapping) and isinstance(p := item.get("path"), str):
                                needed_paths.append(p)
                    break
        needed_paths.extend(p for p in physics["collider_prim_paths"] if isinstance(p, str))
        needed_paths.extend(p for p in physics["physics_scene_paths"] if isinstance(p, str))
        prims = (
            _targeted_prim_records(
                raw_prims,
                needed_paths,
                object_name=str(name),
                inactive_roots=inactive_roots,
            )
            if isinstance(raw_prims, Mapping)
            else {}
        )
    else:
        inactive_roots = _inactive_prim_roots(raw_prims) if isinstance(raw_prims, Mapping) else frozenset()
        prims = _prim_records(physics, object_name=str(name), inactive_roots=inactive_roots)
    bodies = _indexed_records(physics, prims, "rigid_bodies", "bodies", "links")
    if not bodies and not has_indexed_paths:
        bodies = tuple(
            record for record in prims.values() if "PhysicsRigidBodyAPI" in record.get("applied_schemas", ())
        )
    joints = _indexed_records(physics, prims, "joints")
    if not joints and not has_indexed_paths:
        joints = tuple(record for record in prims.values() if record.get("type_name") in _JOINT_TYPES)
    colliders = _indexed_records(physics, prims, "colliders", "collision_geoms", "shapes")
    if not colliders:
        if has_indexed_paths:
            colliders = tuple(
                prims[p]
                for p in dict.fromkeys(physics["collider_prim_paths"])
                if p in prims
            )
        else:
            colliders = tuple(
                record
                for record in prims.values()
                if record.get("type_name") in _PRIMITIVE_TYPES
                and "PhysicsCollisionAPI" in record.get("applied_schemas", ())
            )
    drives = _indexed_records(physics, prims, "drives", "actuators", "joint_drives")
    if has_indexed_paths:
        scenes = tuple(
            prims[p]
            for p in dict.fromkeys(physics["physics_scene_paths"])
            if p in prims
        )
    else:
        scenes = tuple(record for record in prims.values() if record.get("type_name") == "PhysicsScene")
    normalized_physics = dict(physics)

    def records_for(key: str, *aliases: str) -> tuple[Mapping[str, Any], ...]:
        value: Any = normalized_physics.get(key)
        if value is None:
            for alias in aliases:
                value = normalized_physics.get(alias)
                if value is not None:
                    break
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{name}: usd_physics.{key} must be a list")
        result: list[Mapping[str, Any]] = []
        for index, item in enumerate(value):
            if not isinstance(item, Mapping):
                raise TypeError(f"{name}: usd_physics.{key}[{index}] must be a mapping")
            result.append(item)
        return tuple(result)

    runtime = _filter_runtime_records(
        domain,
        {
            "bodies": bodies,
            "joints": joints,
            "colliders": colliders,
            "physics_scenes": scenes,
            "drives": drives,
            "articulations": records_for("articulations", "articulation_roots"),
        },
        inactive_roots=inactive_roots,
    )
    bodies = _mark_articulation_roots(runtime["bodies"])
    # ektro-data stores raw collision mesh arrays on GeoDomain metadata
    # records; preserve them in the normalized records for the existing

    normalized_physics.update(
        physics_scenes=runtime["physics_scenes"],
        rigid_bodies=bodies,
        joints=runtime["joints"],
        colliders=runtime["colliders"],
        drives=runtime["drives"],
        articulations=runtime["articulations"],
    )

    return GeoDomainRecords(
        object_name=str(name),
        domain=domain,
        stage=stage,
        physics=normalized_physics,
        bodies=runtime["bodies"],
        joints=runtime["joints"],
        colliders=runtime["colliders"],
        drives=runtime["drives"],
        articulations=runtime["articulations"],
    )


def _inactive_prim_roots(raw_prims: Mapping[str, Any]) -> frozenset[str]:
    """Return USD prim paths explicitly deactivated via ``metadata.active == False``."""
    roots: set[str] = set()
    for path, record in raw_prims.items():
        if not isinstance(path, str) or not isinstance(record, Mapping):
            continue
        meta = record.get("metadata")
        if isinstance(meta, Mapping) and meta.get("active") is False:
            roots.add(path)
    return frozenset(roots)


def _is_inactive_path(path: Any, inactive_roots: frozenset[str]) -> bool:
    """Return True if ``path`` or any of its USD ancestor prim paths is deactivated."""
    if not inactive_roots or not isinstance(path, str):
        return False
    cur = path
    while cur:
        if cur in inactive_roots:
            return True
        cur = cur.rsplit("/", 1)[0] if "/" in cur[1:] else ""
    return False


def _filter_runtime_records(
    domain: ek.GeoDomain,
    records_by_kind: Mapping[str, tuple[Mapping[str, Any], ...]],
    *,
    inactive_roots: frozenset[str] = frozenset(),
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """Exclude definition and inactive USD records using one validated, call-local identity query."""
    result = dict(records_by_kind)
    if domain.source_format != "usd":
        return result

    prim_kinds = ("bodies", "joints", "colliders", "physics_scenes")
    if inactive_roots:
        for kind in prim_kinds:
            result[kind] = tuple(
                record for record in result[kind] if not _is_inactive_path(record.get("path"), inactive_roots)
            )
    paths = dict.fromkeys(record.get("path") for kind in prim_kinds for record in result[kind])
    owners: dict[str, tuple[str, ...]] = {}
    for kind, fields in (
        ("drives", ("joint_path", "joint")),
        ("articulations", ("root_body_path", "root")),
    ):
        kept_records: list[Mapping[str, Any]] = []
        kept_owners: list[str] = []
        for record in result[kind]:
            if _is_inactive_path(record.get("path"), inactive_roots):
                continue
            owner = record_value(record, *fields, default=None)
            if not isinstance(owner, str) or not owner.startswith("/"):
                raise ValueError(f"usd_physics.{kind}: {fields[0]} is missing or not an absolute prim path")
            if _is_inactive_path(owner, inactive_roots):
                continue
            kept_records.append(record)
            kept_owners.append(owner)
        result[kind] = tuple(kept_records)
        owners[kind] = tuple(kept_owners)
        paths.update(dict.fromkeys(kept_owners))

    active_articulations = result["articulations"]
    articulation_members: list[tuple[str, ...]] = []
    for record in active_articulations:
        members: list[str] = []
        for field, alias in (("body_paths", "bodies"), ("joint_paths", "joints")):
            value = record_value(record, field, alias, default=None)
            if value is None:
                continue  # The builder retains its required-field error.
            if not isinstance(value, (list, tuple)) or any(not isinstance(path, str) for path in value):
                raise ValueError(f"{record.get('path')}: {field} must be a list of prim paths")
            members.extend(value)
        articulation_members.append(tuple(members))
        paths.update(dict.fromkeys(members))

    membership = dict(zip(paths, domain.is_in_prototype_batch(tuple(paths))))
    for kind in prim_kinds:
        result[kind] = tuple(record for record in result[kind] if not membership[record.get("path")])
    for kind, owner_paths in owners.items():
        result[kind] = tuple(record for record, owner in zip(result[kind], owner_paths) if not membership[owner])

    for record, owner, members in zip(
        active_articulations,
        owners["articulations"],
        articulation_members,
    ):
        if membership[owner]:
            continue
        if any(membership[path] for path in members):
            raise ValueError(f"{record.get('path')}: runtime articulation references a prototype definition")
    return result


def _read_urdf_records(
    name: str,
    domain: Any,
    metadata: Mapping[str, Any],
) -> GeoDomainRecords:
    """Adapt Ektro's authored URDF robotics metadata for the common builder."""
    robotics = metadata.get("robotics")
    if not isinstance(robotics, Mapping):
        raise TypeError(f"{name}: URDF GeoDomain.metadata['robotics'] must be a mapping")
    physical_owners = {
        "lambda_sim:drive:mode": "joint",
        "lambda_sim:drive:stiffness": "joint",
        "lambda_sim:drive:damping": "joint",
        "lambda_sim:state:position": "joint",
        "lambda_sim:state:velocity": "joint",
        "lambda_sim:mujoco:gravcomp": "link",
    }
    scoped = [("robot", domain.attributes)]
    scoped.extend(("link", record) for record in robotics["rigid_bodies"])
    scoped.extend(("joint", record) for record in robotics["joints"])
    for owner_kind, record in scoped:
        invalid = next((key for key, kind in physical_owners.items() if key in record and kind != owner_kind), None)
        if invalid is not None:
            raise ValueError(f"{record.get('path', name)}: {invalid} cannot be interpreted on {owner_kind}")
    bodies = _urdf_body_records(robotics, object_name=str(name))
    joints = _urdf_joint_records(robotics, object_name=str(name))
    drives = _urdf_drive_records(joints)
    articulations = _urdf_articulation_records(bodies, joints)
    colliders = _urdf_collider_records(domain, bodies, object_name=str(name))
    stage = {
        "up_axis": "Z",
        "meters_per_unit": 1.0,
        **metadata.get("usd_stage", {}),
    }
    physics = {
        "source_format": "urdf",
        "physics_scenes": tuple(
            r for r in metadata.get("usd_physics", {}).get("prims", {}).values() if r.get("type_name") == "PhysicsScene"
        ),
        "rigid_bodies": bodies,
        "joints": joints,
        "colliders": colliders,
        "drives": drives,
        "articulations": articulations,
    }
    return GeoDomainRecords(
        object_name=str(name),
        domain=domain,
        stage=stage,
        physics=physics,
        bodies=bodies,
        joints=joints,
        colliders=colliders,
        drives=drives,
        articulations=articulations,
    )


def _urdf_records(
    robotics: Mapping[str, Any],
    key: str,
    *,
    object_name: str,
) -> tuple[Mapping[str, Any], ...]:
    value = robotics.get(key)
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{object_name}: URDF robotics.{key} must be a list")
    result: list[Mapping[str, Any]] = []
    for index, record in enumerate(value):
        if not isinstance(record, Mapping):
            raise TypeError(f"{object_name}: URDF robotics.{key}[{index}] must be a mapping")
        result.append(record)
    return tuple(result)


def _absolute_path(record: Mapping[str, Any], *, label: str) -> str:
    path = record.get("path")
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError(f"{label}: URDF path must be an absolute prim path")
    return path


def _urdf_body_records(
    robotics: Mapping[str, Any],
    *,
    object_name: str,
) -> tuple[Mapping[str, Any], ...]:
    result: list[Mapping[str, Any]] = []
    for source in _urdf_records(robotics, "rigid_bodies", object_name=object_name):
        path = _absolute_path(source, label=f"{object_name} rigid body")
        record = dict(source)
        record["dynamic"] = True
        key = "lambda_sim:mujoco:gravcomp"
        if key in source:
            value = source[key]
            if type(value) is not float or not 0.0 <= value <= 1.0:
                raise ValueError(f"{path}: {key} must be a float in [0, 1]")
            if "gravcomp" in source and source["gravcomp"] != value:
                raise ValueError(f"{path}: conflicting gravcomp and {key}")
            record["gravcomp"] = value
        inertial = source.get("inertial")
        if inertial is not None:
            if not isinstance(inertial, Mapping):
                raise ValueError(f"{path}: URDF inertial must be a mapping")
            mass = inertial.get("mass")
            if mass is not None:
                record["mass"] = mass
            center = inertial.get("origin_pos")
            if center is not None:
                record["center_of_mass"] = center
            matrix = inertial.get("inertia")
            if isinstance(matrix, Mapping):
                names = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
                missing = tuple(name for name in names if name not in matrix)
                if missing:
                    raise ValueError(f"{path}: URDF inertia is missing {', '.join(missing)}")
                ixx, ixy, ixz, iyy, iyz, izz = (matrix[name] for name in names)
                record["inertia"] = (
                    ixx,
                    ixy,
                    ixz,
                    ixy,
                    iyy,
                    iyz,
                    ixz,
                    iyz,
                    izz,
                )
            principal = inertial.get("origin_rot")
            if principal is not None:
                record["principal_axes"] = principal
        result.append(record)
    return tuple(result)


def _urdf_joint_records(
    robotics: Mapping[str, Any],
    *,
    object_name: str,
) -> tuple[Mapping[str, Any], ...]:
    result: list[Mapping[str, Any]] = []
    for source in _urdf_records(robotics, "joints", object_name=object_name):
        path = _absolute_path(source, label=f"{object_name} joint")
        type_name = source.get("type_name")
        if type_name not in _JOINT_TYPES:
            raise NotImplementedError(f"{path}: unsupported URDF joint type {type_name!r}")
        record = dict(source)
        record["axis"] = (0.0, 0.0, 0.0) if type_name == "PhysicsFixedJoint" else source.get("axis_vector")
        record["localPos0"] = source.get("local_pos0")
        record["localRot0"] = source.get("local_rot0")
        record["localPos1"] = source.get("local_pos1")
        record["localRot1"] = source.get("local_rot1")
        lower = source.get("lower_limit")
        upper = source.get("upper_limit")
        if (lower is None) != (upper is None):
            raise ValueError(f"{path}: URDF joint limits require both lower and upper values")
        if lower is not None:
            record["lowerLimit"] = (lower,)
            record["upperLimit"] = (upper,)
        state_keys = ("lambda_sim:state:position", "lambda_sim:state:velocity")
        state_present = tuple(key in source for key in state_keys)
        has_drive = any(
            key in source for key in ("lambda_sim:drive:mode", "lambda_sim:drive:stiffness", "lambda_sim:drive:damping")
        )
        if type_name == "PhysicsFixedJoint" and (any(state_present) or has_drive):
            raise ValueError(f"{path}: fixed joint cannot interpret drive/state properties")
        velocity_limit = source.get("velocity_limit")
        if velocity_limit is not None:
            if (
                type(velocity_limit) not in (int, float)
                or not math.isfinite(velocity_limit)
                or not 0.0 <= velocity_limit <= 3.4028234663852886e38
            ):
                raise ValueError(f"{path}: velocity_limit must be a finite non-negative float32 scalar")
            if type_name not in _URDF_ACTUATED_JOINT_TYPES:
                raise NotImplementedError(f"{path}: velocity_limit requires a revolute or prismatic joint")
        if any(state_present) and not all(state_present):
            raise ValueError(f"{path}: initial state requires both position and velocity")
        if all(state_present):
            position, velocity = (source[key] for key in state_keys)
            if (
                type(position) is not float
                or type(velocity) is not float
                or not all(math.isfinite(v) for v in (position, velocity))
            ):
                raise ValueError(f"{path}: initial position/velocity must be finite floats")
            if lower is not None and not lower <= position <= upper:
                raise ValueError(f"{path}: initial position is outside joint limits")
            record["initial_position"] = (position,)
            record["initial_velocity"] = (velocity,)
        result.append(record)
    return tuple(result)


def _urdf_drive_records(
    joints: tuple[Mapping[str, Any], ...],
) -> tuple[Mapping[str, Any], ...]:
    """Generate the deterministic URDF default actuator topology."""

    result: list[Mapping[str, Any]] = []
    for joint in joints:
        type_name = str(joint.get("type_name", ""))
        if type_name not in _URDF_ACTUATED_JOINT_TYPES:
            continue
        joint_path = _absolute_path(joint, label="URDF joint")
        lower = joint.get("lower_limit")
        upper = joint.get("upper_limit")
        target = joint.get("initial_position", (0.0,))[0]
        drive: dict[str, Any] = {
            "path": f"{joint_path}.__position",
            "joint_path": joint_path,
            "mode": "position",
            "target_position": target,
        }
        extension_fields = {
            "lambda_sim:drive:mode": "mode",
            "lambda_sim:drive:stiffness": "stiffness",
            "lambda_sim:drive:damping": "damping",
        }
        present = set(joint).intersection(extension_fields)
        if present and present != set(extension_fields):
            raise ValueError(f"{joint_path}: drive requires mode, stiffness and damping")
        if present:
            if joint["lambda_sim:drive:mode"] not in {"position", "velocity"}:
                raise ValueError(f"{joint_path}: unsupported lambda_sim:drive:mode; expected position or velocity")
            gains = (joint["lambda_sim:drive:stiffness"], joint["lambda_sim:drive:damping"])
            if any(type(value) is not float or not math.isfinite(value) or value < 0.0 for value in gains):
                raise ValueError(f"{joint_path}: drive stiffness/damping must be finite non-negative floats")
            drive.update((field, joint[key]) for key, field in extension_fields.items())
        if drive["mode"] == "velocity":
            if drive["stiffness"] != 0.0:
                raise ValueError(f"{joint_path}: velocity drive requires zero stiffness")
            drive.pop("target_position")
            drive["target_velocity"] = joint.get("initial_velocity", (0.0,))[0]
            velocity_limit = joint.get("velocity_limit")
            if velocity_limit is not None and velocity_limit > 0.0:
                drive["control_range"] = (-velocity_limit, velocity_limit)
        elif lower is not None and upper is not None:
            lower_value = as_float(lower, label=f"{joint_path} lower_limit")
            upper_value = as_float(upper, label=f"{joint_path} upper_limit")
            if lower_value > upper_value:
                raise ValueError(f"{joint_path}: lower_limit exceeds upper_limit")
            if not lower_value <= target <= upper_value:
                target = 0.5 * (lower_value + upper_value)
                drive["target_position"] = target
            drive["control_range"] = (lower_value, upper_value)
        effort = joint.get("effort_limit")
        if effort is not None:
            drive["effort_limit"] = as_float(effort, label=f"{joint_path} effort_limit")
        for name in ("target_position", "target_velocity"):
            value = joint.get("lambda_sim:drive:" + name)
            if value is not None:
                drive[name] = as_float(value, label=f"{joint_path} {name}")
        result.append(drive)
    return tuple(result)


def _urdf_articulation_records(
    bodies: tuple[Mapping[str, Any], ...],
    joints: tuple[Mapping[str, Any], ...],
) -> tuple[Mapping[str, Any], ...]:
    body_paths = tuple(_absolute_path(body, label="URDF rigid body") for body in bodies)
    body_path_set = set(body_paths)
    children = {str(joint.get("body1")) for joint in joints}
    roots = tuple(path for path in body_paths if path not in children)
    if len(roots) != 1:
        raise ValueError(f"URDF joint graph must have exactly one root body, got {len(roots)}")
    for joint in joints:
        parent = joint.get("body0")
        child = joint.get("body1")
        if parent not in body_path_set or child not in body_path_set:
            raise ValueError(f"{joint.get('path')}: URDF joint references an unknown body")
    root = roots[0]
    return (
        {
            "path": root,
            "root_body_path": root,
            "body_paths": body_paths,
            "joint_paths": tuple(_absolute_path(joint, label="URDF joint") for joint in joints),
        },
    )


def _urdf_collider_records(
    domain: Any,
    bodies: tuple[Mapping[str, Any], ...],
    *,
    object_name: str,
) -> tuple[Mapping[str, Any], ...]:
    body_path_by_name = {
        str(body.get("name")): _absolute_path(body, label=f"{object_name} rigid body")
        for body in bodies
        if body.get("name") is not None
    }
    result: list[Mapping[str, Any]] = []
    for view in getattr(domain, "views", ()):
        attributes = getattr(view, "attributes", None)
        if not isinstance(attributes, Mapping):
            attributes = {}
        role = str(getattr(view, "role", "") or attributes.get("urdf_role", ""))
        if role != "collision":
            continue
        path = str(getattr(view, "path", ""))
        if not path.startswith("/"):
            raise ValueError(f"{object_name}: URDF collision path must be absolute: {path!r}")
        link_name = attributes.get("urdf_link")
        body_path = body_path_by_name.get(str(link_name))
        if body_path is None:
            raise ValueError(f"{path}: URDF collision references unknown link {link_name!r}")
        node_id = getattr(view, "xform_node_id", None)
        if node_id is None:
            raise ValueError(f"{path}: URDF collision xform_node_id is missing")
        kind = str(attributes.get("urdf_geometry_kind", ""))
        record: dict[str, Any] = {
            "path": path,
            "body_path": body_path,
            "geom_type": kind,
            "xform_node_id": int(node_id),
        }
        for name in ("physics:friction", "physics:collisionEnabled", "collision_group", "margin", "gap"):
            if name in attributes:
                record[name] = attributes[name]
        if kind == "box":
            record["size"] = attributes.get("urdf_box_size")
        elif kind == "cylinder":
            record["radius"] = attributes.get("urdf_cylinder_radius")
            record["height"] = attributes.get("urdf_cylinder_length")
        elif kind == "mesh":
            record.update(_urdf_mesh_record(domain, view, label=path))
        else:
            raise NotImplementedError(f"{path}: unsupported URDF collision kind {kind!r}")
        result.append(record)
    return tuple(result)


def _urdf_mesh_record(domain: Any, view: Any, *, label: str) -> Mapping[str, Any]:
    geometry = domain.get_geometry(int(view.geometry_id))
    points = geometry.point_attribs.get("__ektro_origin_P")
    if points is None:
        points = geometry.point_attribs.get("P")
    vertices = geometry.intrinsic_attribs.get("vertex_point_indices")
    offsets = geometry.intrinsic_attribs.get("primitive_vertex_offsets")
    primitive_types = geometry.intrinsic_attribs.get("primitive_type")
    if points is None or vertices is None or offsets is None or primitive_types is None:
        raise ValueError(f"{label}: URDF collision mesh arrays are incomplete")

    point_start, point_end = (0, points.shape[0]) if view.point_range is None else view.point_range
    vertex_start, vertex_end = (0, vertices.shape[0]) if view.vertex_range is None else view.vertex_range
    primitive_start, primitive_end = (
        (0, primitive_types.shape[0]) if view.primitive_range is None else view.primitive_range
    )
    return {
        "points": points[point_start:point_end],
        "face_vertex_offsets": offsets[primitive_start : primitive_end + 1],
        "face_vertex_indices": vertices[vertex_start:vertex_end],
        "primitive_types": primitive_types[primitive_start:primitive_end],
        "point_start": point_start,
        "vertex_start": vertex_start,
    }


def _mark_articulation_roots(
    records: tuple[Mapping[str, Any], ...],
) -> tuple[Mapping[str, Any], ...]:
    result: list[Mapping[str, Any]] = []
    for record in records:
        schemas = record.get("applied_schemas", ())
        if "PhysicsArticulationRootAPI" not in schemas:
            result.append(record)
            continue
        if record_value(record, "articulation_root", "is_articulation_root", default=False):
            result.append(record)
            continue
        marked = dict(record)
        marked["is_articulation_root"] = True
        marked["articulation_path"] = marked.get("path")
        result.append(marked)
    return tuple(result)


def _normalize_joint_records(
    records: tuple[Mapping[str, Any], ...],
    *,
    meters_per_unit: float = 1.0,
) -> tuple[Mapping[str, Any], ...]:
    result: list[Mapping[str, Any]] = []
    for record in records:
        normalized = dict(record)
        if str(record.get("type_name", "")).lower() == "physicsfixedjoint" and record.get("axis") == "":
            normalized.pop("axis", None)
        for source, target in (
            ("lambda_sim:joint:velocity_limit", "velocity_limit"),
            ("lambda_sim:state:position", "initial_position"),
            ("lambda_sim:state:velocity", "initial_velocity"),
        ):
            value = record_value(record, source, authored_only=True)
            if value is not None:
                normalized[target] = value
        if record.get("type_name") == "PhysicsPrismaticJoint":
            low_raw = record_value(record, "lowerLimit", "physics:lowerLimit", authored_only=True)
            high_raw = record_value(record, "upperLimit", "physics:upperLimit", authored_only=True)
            if not (
                isinstance(low_raw, (int, float))
                and isinstance(high_raw, (int, float))
                and math.isinf(low_raw)
                and low_raw < 0.0
                and math.isinf(high_raw)
                and high_raw > 0.0
            ):
                if low_raw is not None:
                    normalized["lowerLimit"] = as_float(low_raw, label=f"{record['path']} lowerLimit") * meters_per_unit
                if high_raw is not None:
                    normalized["upperLimit"] = (
                        as_float(high_raw, label=f"{record['path']} upperLimit") * meters_per_unit
                    )
        result.append(normalized)
    return tuple(result)


def _derive_drives(
    joints: tuple[Mapping[str, Any], ...],
    *,
    meters_per_unit: float = 1.0,
) -> tuple[Mapping[str, Any], ...]:
    result: list[Mapping[str, Any]] = []
    for joint in joints:
        joint_path = joint.get("path")
        if not isinstance(joint_path, str):
            continue
        for axis, prefix in _DRIVE_AXES.items():
            authored_fields = {
                source_name: target_name
                for source_name, target_name in _DRIVE_FIELDS.items()
                if authored(joint, prefix + source_name)
            }
            if not authored_fields:
                continue
            # A USD drive can author stiffness/damping while leaving its type at
            # the schema fallback (for example Aloha's wheel joints).  The
            # fallback is still an explicit loader fact; only a missing mode is
            # invalid.
            mode = record_value(joint, prefix + "type", default=None)
            if mode is None:
                raise ValueError(f"{joint_path}: authored {axis} drive attributes require {prefix}type")
            explicit_mode = record_value(joint, "lambda_sim:drive:mode", authored_only=True)
            if explicit_mode is not None and explicit_mode not in {"position", "velocity"}:
                raise ValueError(f"{joint_path}: unsupported explicit drive mode {explicit_mode!r}")
            drive: dict[str, Any] = {
                "path": f"{joint_path}.__drive_{axis}",
                "joint_path": joint_path,
                "mode": str(mode) if explicit_mode is None else explicit_mode,
            }
            for source_name, target_name in authored_fields.items():
                if source_name == "type":
                    continue
                value = record_value(
                    joint,
                    prefix + source_name,
                    default=None,
                    authored_only=True,
                )
                if value is not None:
                    drive[target_name] = value
            if explicit_mode is not None:
                angle = 180.0 / math.pi if axis == "angular" else 1.0 / meters_per_unit
                for name in ("target_position", "target_velocity"):
                    if name in drive:
                        drive[name] = as_float(drive[name], label=f"{joint_path} {name}") / angle
                gain_scale = angle * meters_per_unit**2 if axis == "angular" else 1.0
                for name in ("stiffness", "damping"):
                    if name in drive:
                        drive[name] = as_float(drive[name], label=f"{joint_path} {name}") * gain_scale
                if "effort_limit" in drive:
                    drive["effort_limit"] *= meters_per_unit ** (2 if axis == "angular" else 1)
            result.append(drive)
    return tuple(result)


def _flatten_prim_record(record: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(record)
    attrs = record.get("attributes")
    if isinstance(attrs, Mapping):
        for key in (
            "points",
            "faceVertexIndices",
            "faceVertexCounts",
            "physics:approximation",
            "physics:collisionEnabled",
        ):
            if key in attrs and key not in merged:
                merged[key] = attrs[key]
    return merged


def _targeted_prim_records(
    raw_prims: Mapping[str, Any],
    paths: Iterable[str],
    *,
    object_name: str,
    inactive_roots: frozenset[str] = frozenset(),
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for path in dict.fromkeys(paths):
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"{object_name}: usd_physics.prims has invalid path {path!r}")
        if _is_inactive_path(path, inactive_roots):
            continue
        if path not in raw_prims:
            continue
        record = raw_prims[path]
        if not isinstance(record, Mapping):
            raise TypeError(f"{object_name}: usd_physics.prims[{path!r}] must be a mapping")
        result[path] = _flatten_prim_record(record)
    return result


def _prim_records(
    physics: Mapping[str, Any],
    *,
    object_name: str,
    inactive_roots: frozenset[str] = frozenset(),
) -> dict[str, Mapping[str, Any]]:
    value = physics.get("prims", {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{object_name}: usd_physics.prims must be a mapping")
    result: dict[str, Mapping[str, Any]] = {}
    for path, record in value.items():
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"{object_name}: usd_physics.prims has invalid path {path!r}")
        if not isinstance(record, Mapping):
            raise TypeError(f"{object_name}: usd_physics.prims[{path!r}] must be a mapping")
        if _is_inactive_path(path, inactive_roots):
            continue
        # New GeoDomain records keep USD attributes in a nested mapping;
        # flatten the raw mesh arrays for the shared mesh compiler.
        result[path] = _flatten_prim_record(record)
    return result


def _merge_record(index_record: Mapping[str, Any], prim_record: Mapping[str, Any]) -> Mapping[str, Any]:
    merged = dict(prim_record)
    merged.update(index_record)
    prim_attributes = prim_record.get("attributes", {})
    index_attributes = index_record.get("attributes", {})
    if isinstance(prim_attributes, Mapping) and isinstance(index_attributes, Mapping):
        merged["attributes"] = {**prim_attributes, **index_attributes}
    return merged


def _indexed_records(
    physics: Mapping[str, Any],
    prims: Mapping[str, Mapping[str, Any]],
    key: str,
    *aliases: str,
) -> tuple[Mapping[str, Any], ...]:
    value: Any = physics.get(key)
    if value is None:
        for alias in aliases:
            value = physics.get(alias)
            if value is not None:
                break
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"usd_physics.{key} must be a list")
    result: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(f"usd_physics.{key}[{index}] must be a mapping")
        path = item.get("path")
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"usd_physics.{key}[{index}].path must be an absolute USD path")
        if path in seen:
            raise ValueError(f"usd_physics.{key} contains duplicate path {path!r}")
        seen.add(path)
        result.append(_merge_record(item, prims.get(path, {})))
    return tuple(result)


def _decode_loader_value(value: Any, *, decode_sequences: bool = True) -> Any:
    """Decode Ektro's host representation for one USD attribute value.

    Numeric buffers use ``data`` for the base64 payload and ``encoding`` only
    to name the codec.  Keeping this decoder here preserves GeoDomain as raw
    input while giving the rigid compiler normal Python numeric sequences.
    """
    if isinstance(value, Mapping):
        if "default_state" in value and "default" in value:
            state = value["default_state"]
            if state in {"absent", "blocked"}:
                return None
            return _decode_loader_value(value["default"], decode_sequences=decode_sequences)
        if "usd_type" in value and "value" in value:
            raw = value["value"]
            if isinstance(raw, Mapping) and "default_state" in raw and "default" in raw:
                raw = raw["default"]
            decoded = _decode_loader_value(raw, decode_sequences=decode_sequences)
            if isinstance(decoded, dict) and "default_state" in decoded and "default" in decoded:
                decoded = _decode_loader_value(decoded, decode_sequences=decode_sequences)
            shape = tuple(int(v) for v in value.get("shape", ()))
            if shape and isinstance(decoded, list) and shape != (len(decoded),):
                return _reshape(decoded, shape)
            return decoded
        if "numeric_buffer_version" in value and "data" in value:
            import base64
            import struct

            encoded = value["data"]
            if not isinstance(encoded, str):
                raise TypeError("numeric buffer data must be base64 text")
            encoded += "=" * ((4 - len(encoded) % 4) % 4)
            raw = base64.b64decode(encoded, validate=False)
            fmt = str(value.get("format", "f"))
            size = struct.calcsize(fmt)
            if len(raw) % size:
                raise ValueError("numeric buffer byte length is not divisible by element size")
            count = len(raw) // size
            vals = struct.unpack("<" + fmt * count, raw)
            shape = tuple(int(v) for v in value.get("shape", ()))
            return _reshape(list(vals), shape) if shape else list(vals)
        if "shape" in value and "value" in value:
            decoded = _decode_loader_value(value["value"], decode_sequences=decode_sequences)
            shape = tuple(int(v) for v in value.get("shape", ()))
            return _reshape(decoded, shape) if shape and isinstance(decoded, list) else decoded
        if "real" in value and "imaginary" in value:
            imaginary = _decode_loader_value(value["imaginary"], decode_sequences=decode_sequences)
            return [value["real"], *imaginary]
        return {key: _decode_loader_value(item, decode_sequences=decode_sequences) for key, item in value.items()}
    if decode_sequences and isinstance(value, (list, tuple)):
        return type(value)(_decode_loader_value(item, decode_sequences=decode_sequences) for item in value)
    return value


def _reshape(values: list[Any], shape: tuple[int, ...]) -> Any:
    expected = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"invalid numeric buffer shape: {shape}")
        expected *= dim
    if expected != len(values):
        raise ValueError(f"numeric buffer shape {shape} expects {expected} values, got {len(values)}")
    if len(shape) <= 1:
        return values
    width = 1
    for dim in shape[1:]:
        width *= dim
    return [_reshape(values[offset : offset + width], shape[1:]) for offset in range(0, len(values), width)]


def record_value(
    record: Mapping[str, Any],
    *names: str,
    default: Any = None,
    authored_only: bool = False,
    decode_sequences: bool = True,
) -> Any:
    """Read and decode a value from a flat record or its attribute mapping."""
    attrs = record.get("attributes", {})
    if attrs is None:
        attrs = {}
    if not isinstance(attrs, Mapping):
        raise TypeError(f"record {record.get('path', '<unknown>')!r} attributes must be a mapping")
    for name in names:
        if name in record:
            return _decode_loader_value(record[name], decode_sequences=decode_sequences)
        if name in attrs:
            value = attrs[name]
            if authored_only and isinstance(value, Mapping):
                state = value.get("default_state")
                if state is not None and state != "authored":
                    continue
            return _decode_loader_value(value, decode_sequences=decode_sequences)
    return default


def authored(record: Mapping[str, Any], *names: str) -> bool:
    """Check whether the source explicitly authored any requested attribute."""
    values = record.get("authored", ())
    if isinstance(values, Mapping) and values:
        return any(bool(values.get(name, False)) for name in names)
    if isinstance(values, (set, frozenset, list, tuple)) and values:
        return any(name in values for name in names)
    attrs = record.get("attributes", {})
    for name in names:
        value = attrs.get(name) if isinstance(attrs, Mapping) else None
        if isinstance(value, Mapping) and value.get("default_state") is not None:
            if value.get("default_state") == "authored":
                return True
            continue
        if record_value(record, name, default=None) is not None:
            return True
    return False


def as_float(value: Any, *, label: str) -> float:
    """Decode a finite source scalar."""
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def as_vector(value: Any, count: int, *, label: str) -> tuple[float, ...]:
    """Decode a fixed-width source vector."""
    if hasattr(value, "to_list"):
        value = value.to_list()
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"{label} must contain {count} values")
    return tuple(as_float(item, label=label) for item in value)


def as_quaternion(value: Any, *, label: str) -> tuple[float, float, float, float]:
    """Decode an orientation in source XYZW order."""
    result = as_vector(value, 4, label=label)
    norm = math.sqrt(sum(item * item for item in result))
    if norm <= 0.0:
        raise ValueError(f"{label} must not be zero")
    return tuple(item / norm for item in result)


def as_matrix(value: Any, *, label: str) -> ek.mat44:
    """Decode a four-by-four source transform."""
    if isinstance(value, ek.mat44):
        return value
    if hasattr(value, "to_list"):
        value = value.to_list()
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{label} must be a 4x4 matrix")
    rows = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"{label} must be a 4x4 matrix")
        rows.append([as_float(item, label=label) for item in row])
    return ek.mat44(rows)


def matrix_pose(value: ek.mat44, *, label: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Extract translation and XYZW orientation from a transform (stripping scale if present)."""
    translation = (float(value[0, 3]), float(value[1, 3]), float(value[2, 3]))
    cols = []
    for col in range(3):
        c0, c1, c2 = float(value[0, col]), float(value[1, col]), float(value[2, col])
        norm = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        if norm > 1.0e-12:
            cols.append((c0 / norm, c1 / norm, c2 / norm))
        else:
            cols.append((1.0 if col == 0 else 0.0, 1.0 if col == 1 else 0.0, 1.0 if col == 2 else 0.0))
    det = (
        cols[0][0] * (cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1])
        - cols[1][0] * (cols[0][1] * cols[2][2] - cols[0][2] * cols[2][1])
        + cols[2][0] * (cols[0][1] * cols[1][2] - cols[0][2] * cols[1][1])
    )
    if det < 0.0:
        cols[2] = (-cols[2][0], -cols[2][1], -cols[2][2])
    rotation = ek.mat33([[cols[col][row] for col in range(3)] for row in range(3)])
    quaternion = ek.math.quat_from_matrix(rotation)
    quat = as_quaternion(quaternion.to_list(), label=f"{label} quaternion")
    return translation, quat


def pose_value(
    record: Mapping[str, Any],
    *,
    label: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
    """Read a source pose, returning None if it was not authored."""
    value = record_value(
        record,
        "pose",
        "local_pose",
        "world_pose",
        "local_transform",
        "world_transform",
        "xform",
        default=None,
    )
    if value is None:
        return None
    if isinstance(value, Mapping):
        position = value.get("position", value.get("translation"))
        quaternion = value.get("quaternion_xyzw", value.get("quaternion"))
        if position is None or quaternion is None:
            raise ValueError(f"{label}: pose requires position and quaternion_xyzw")
        return as_vector(position, 3, label=f"{label} position"), as_quaternion(
            quaternion,
            label=f"{label} quaternion",
        )
    return matrix_pose(as_matrix(value, label=f"{label} pose"), label=label)


def node_index_by_path(domain: Any) -> dict[str, int]:
    """Index transformation nodes by source path."""
    result: dict[str, int] = {}
    for node_id, node in enumerate(getattr(domain, "xform_nodes", ())):
        path = str(getattr(node, "path", ""))
        if path in result:
            raise ValueError(f"duplicate GeoDomain xform path: {path}")
        if path:
            result[path] = node_id
    return result


def world_matrix(source: GeoDomainRecords, node_id: int, *, label: str) -> ek.mat44:
    """Read the composed world transform for a source node."""
    return as_matrix(source.domain.get_world_transform(node_id), label=f"{label} world xform")


def closest_ancestor(path: str, candidates: set[str]) -> str | None:
    """Return the nearest matching parent path."""
    current = path.rsplit("/", 1)[0] if "/" in path[1:] else ""
    while current:
        if current in candidates:
            return current
        current = current.rsplit("/", 1)[0] if "/" in current[1:] else ""
    return None
