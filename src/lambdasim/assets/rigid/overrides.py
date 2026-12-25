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

"""Immutable compile-time physical property overrides for rigid entities."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lambdasim.assets.rigid.description import (
    Actuator,
    CollisionGeom,
    RigidBody,
    RigidEntityDesc,
    RigidJoint,
)

_DEFAULT_GEOM_FRICTION: tuple[float, float, float] = (1.0, 0.005, 0.0001)
_SUPPORTED_DRIVE_MODES = frozenset({"position", "velocity", "force"})
_ACTUATED_JOINT_TYPES = frozenset({"hinge", "slide"})


def normalize_target_paths(
    paths: str | Sequence[str] | None,
    *,
    label: str,
) -> tuple[str, ...] | None:
    """Validate and normalize optional target path selectors for one entity."""
    if paths is None:
        return None
    if isinstance(paths, str):
        if not paths.strip():
            raise ValueError(f"{label} entries must be non-empty strings")
        return (paths,)
    if isinstance(paths, (bytes, bytearray)) or not isinstance(paths, Sequence):
        raise TypeError(f"{label} must be a sequence of path strings or None")
    items = tuple(paths)
    if not items:
        raise ValueError(f"{label} must not be empty when provided")
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label} entries must be non-empty strings")
    if len(set(items)) != len(items):
        raise ValueError(f"{label} must not contain duplicate paths")
    return items


def _finite_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return scalar


def _non_negative_float(value: Any, *, label: str) -> float:
    scalar = _finite_float(value, label=label)
    if scalar < 0.0:
        raise ValueError(f"{label} must be non-negative, got {scalar!r}")
    return scalar


def _positive_float(value: Any, *, label: str) -> float:
    scalar = _finite_float(value, label=label)
    if scalar <= 0.0:
        raise ValueError(f"{label} must be positive, got {scalar!r}")
    return scalar


def normalize_vec3(
    value: Any,
    *,
    label: str,
) -> tuple[float, float, float]:
    """Validate and convert a 3D vector input into a tuple of finite floats."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be a 3-vector")
    try:
        items = tuple(value[i] for i in range(3))
        length = len(value)
    except (TypeError, KeyError, IndexError) as exc:
        raise TypeError(f"{label} must be a 3-vector") from exc
    if length != 3:
        raise ValueError(f"{label} must have length 3, got {length}")
    return (
        _finite_float(items[0], label=f"{label}[0]"),
        _finite_float(items[1], label=f"{label}[1]"),
        _finite_float(items[2], label=f"{label}[2]"),
    )


def normalize_inertia_matrix(value: Any) -> tuple[tuple[float, float, float], ...]:
    """Validate symmetry and physical positive-definiteness of a 3x3 inertia tensor."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError("inertia must be a 3x3 matrix")
    rows: list[list[float]] = []
    for r in range(3):
        row: list[float] = []
        for c in range(3):
            try:
                entry = value[r, c]
            except (TypeError, KeyError, IndexError):
                try:
                    entry = value[r][c]
                except (TypeError, KeyError, IndexError) as exc:
                    raise TypeError("inertia must be a 3x3 matrix") from exc
            row.append(_finite_float(entry, label=f"inertia[{r}, {c}]"))
        rows.append(row)
    for r in range(3):
        for c in range(r + 1, 3):
            if abs(rows[r][c] - rows[c][r]) > 1.0e-9:
                raise ValueError("inertia matrix must be symmetric")
            avg = 0.5 * (rows[r][c] + rows[c][r])
            rows[r][c] = avg
            rows[c][r] = avg
    eigenvalues = np.linalg.eigvalsh(np.asarray(rows, dtype=np.float64))
    if not bool(np.all(eigenvalues > 0.0)):
        raise ValueError("inertia matrix must be strictly positive definite")
    if float(eigenvalues[0] + eigenvalues[1]) < float(eigenvalues[2]) * (1.0 - 1.0e-6):
        raise ValueError("principal moments of inertia must satisfy the triangle inequality")
    return tuple(tuple(row) for row in rows)


@dataclass(frozen=True, slots=True)
class EntityRigidMembership:
    """Resolved body, collider, and joint identifiers belonging to one rigid entity."""

    bodies: frozenset[str]
    """Body paths owned by the entity."""
    geoms: frozenset[str]
    """Collider paths owned by the entity."""
    joints: frozenset[str]
    """Joint paths owned by the entity."""


@dataclass(frozen=True, slots=True)
class BodyPropertyOverride:
    """Immutable compile-time override for rigid-body inertial and sleep properties."""

    links: tuple[str, ...] | None = None
    """Optional link paths within the entity; ``None`` targets all links of the entity."""
    mass: float | None = None
    """Override body mass [kg]."""
    center_of_mass: tuple[float, float, float] | None = None
    """Override link-local center of mass [m]."""
    inertia: tuple[tuple[float, float, float], ...] | None = None
    """Override 3x3 symmetric body inertia tensor about the center of mass [kg*m^2]."""
    gravcomp: float | None = None
    """Override gravity compensation fraction in [0, 1]."""
    starts_asleep: bool | None = None
    """Override initial sleeping state."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "links", normalize_target_paths(self.links, label="links"))
        if self.mass is not None:
            object.__setattr__(self, "mass", _positive_float(self.mass, label="mass"))
        if self.center_of_mass is not None:
            object.__setattr__(
                self,
                "center_of_mass",
                normalize_vec3(self.center_of_mass, label="center_of_mass"),
            )
        if self.inertia is not None:
            object.__setattr__(self, "inertia", normalize_inertia_matrix(self.inertia))
        if self.gravcomp is not None:
            gravcomp = _finite_float(self.gravcomp, label="gravcomp")
            if not 0.0 <= gravcomp <= 1.0:
                raise ValueError(f"gravcomp must be in [0, 1], got {gravcomp!r}")
            object.__setattr__(self, "gravcomp", gravcomp)
        if self.starts_asleep is not None and not isinstance(self.starts_asleep, bool):
            raise TypeError("starts_asleep must be a bool")
        if all(
            value is None
            for value in (
                self.mass,
                self.center_of_mass,
                self.inertia,
                self.gravcomp,
                self.starts_asleep,
            )
        ):
            raise ValueError("at least one body property must be specified")


@dataclass(frozen=True, slots=True)
class ContactPropertyOverride:
    """Immutable compile-time override for collider friction, margin, and filter properties."""

    links: tuple[str, ...] | None = None
    """Optional link paths within the entity; mutually exclusive with ``geoms``."""
    geoms: tuple[str, ...] | None = None
    """Optional collider paths within the entity; mutually exclusive with ``links``."""
    sliding_friction: float | None = None
    """Override unitless sliding friction coefficient."""
    torsional_friction: float | None = None
    """Override torsional friction coefficient [m]."""
    rolling_friction: float | None = None
    """Override rolling friction coefficient [m]."""
    collision_enabled: bool | None = None
    """Override whether selected colliders generate contacts."""
    collision_group: int | None = None
    """Override integer collision group in [0, 31]."""
    margin: float | None = None
    """Override contact detection margin [m]."""
    gap: float | None = None
    """Override inactive buffer region inside the contact margin [m]."""

    def __post_init__(self) -> None:
        if self.links is not None and self.geoms is not None:
            raise ValueError("pass at most one of links or geoms, not both")
        object.__setattr__(self, "links", normalize_target_paths(self.links, label="links"))
        object.__setattr__(self, "geoms", normalize_target_paths(self.geoms, label="geoms"))
        for field_name in ("sliding_friction", "torsional_friction", "rolling_friction", "margin", "gap"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _non_negative_float(value, label=field_name))
        if self.collision_enabled is not None and not isinstance(self.collision_enabled, bool):
            raise TypeError("collision_enabled must be a bool")
        if self.collision_group is not None:
            if isinstance(self.collision_group, bool) or not isinstance(self.collision_group, int):
                raise TypeError("collision_group must be an int")
            if not 0 <= self.collision_group < 32:
                raise ValueError(f"collision_group must be in [0, 31], got {self.collision_group!r}")
        if all(
            value is None
            for value in (
                self.sliding_friction,
                self.torsional_friction,
                self.rolling_friction,
                self.collision_enabled,
                self.collision_group,
                self.margin,
                self.gap,
            )
        ):
            raise ValueError("at least one contact property must be specified")


@dataclass(frozen=True, slots=True)
class JointPropertyOverride:
    """Immutable compile-time override for scalar hinge or slide joint parameters."""

    joints: tuple[str, ...] | None = None
    """Optional joint paths within the entity; ``None`` targets all hinge/slide joints."""
    limit_lower: float | None = None
    """Override lower joint position limit [rad] or [m]."""
    limit_upper: float | None = None
    """Override upper joint position limit [rad] or [m]."""
    velocity_limit: float | None = None
    """Override maximum commanded joint speed [rad/s] or [m/s]."""
    passive_damping: float | None = None
    """Override passive joint damping [N*m*s/rad] or [N*s/m]."""
    friction: float | None = None
    """Override dry joint friction [N*m] or [N]."""
    armature: float | None = None
    """Override added joint rotor inertia [kg*m^2] or [kg]."""
    initial_position: float | None = None
    """Override initial joint coordinate [rad] or [m]."""
    initial_velocity: float | None = None
    """Override initial joint speed [rad/s] or [m/s]."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints", normalize_target_paths(self.joints, label="joints"))
        for field_name in ("limit_lower", "limit_upper", "initial_position", "initial_velocity"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _finite_float(value, label=field_name))
        for field_name in ("velocity_limit", "passive_damping", "friction", "armature"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _non_negative_float(value, label=field_name))
        if self.limit_lower is not None and self.limit_upper is not None and self.limit_lower > self.limit_upper:
            raise ValueError(f"joint limit_lower ({self.limit_lower}) must not exceed limit_upper ({self.limit_upper})")
        if all(
            value is None
            for value in (
                self.limit_lower,
                self.limit_upper,
                self.velocity_limit,
                self.passive_damping,
                self.friction,
                self.armature,
                self.initial_position,
                self.initial_velocity,
            )
        ):
            raise ValueError("at least one joint property must be specified")


@dataclass(frozen=True, slots=True)
class ActuatorPropertyOverride:
    """Immutable compile-time override for joint drive mode, gains, and effort limits."""

    joints: tuple[str, ...] | None = None
    """Optional joint paths within the entity; ``None`` targets existing drives or hinge/slide joints."""
    mode: str | None = None
    """Override drive mode: ``"position"``, ``"velocity"``, or ``"force"``."""
    stiffness: float | None = None
    """Override position gain [N*m/rad] or [N/m]."""
    damping: float | None = None
    """Override velocity gain [N*m*s/rad] or [N*s/m]."""
    target_position: float | None = None
    """Override initial position setpoint [rad] or [m]."""
    target_velocity: float | None = None
    """Override initial velocity setpoint [rad/s] or [m/s]."""
    effort_limit: float | None = None
    """Override symmetric drive force or torque limit [N] or [N*m]."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints", normalize_target_paths(self.joints, label="joints"))
        if self.mode is not None:
            if not isinstance(self.mode, str):
                raise TypeError("mode must be a string")
            normalized_mode = self.mode.strip().lower()
            if normalized_mode not in _SUPPORTED_DRIVE_MODES:
                raise ValueError(
                    f"unsupported drive mode {self.mode!r}; expected one of {sorted(_SUPPORTED_DRIVE_MODES)}"
                )
            object.__setattr__(self, "mode", normalized_mode)
        for field_name in ("stiffness", "damping", "effort_limit"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _non_negative_float(value, label=field_name))
        for field_name in ("target_position", "target_velocity"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _finite_float(value, label=field_name))
        if all(
            value is None
            for value in (
                self.mode,
                self.stiffness,
                self.damping,
                self.target_position,
                self.target_velocity,
                self.effort_limit,
            )
        ):
            raise ValueError("at least one actuator property must be specified")


def _validate_subset(
    requested: tuple[str, ...],
    available: frozenset[str],
    *,
    entity_name: str,
    kind_label: str,
) -> frozenset[str]:
    missing = tuple(path for path in requested if path not in available)
    if missing:
        raise ValueError(f"{entity_name}: unknown {kind_label} path(s): {missing!r}")
    return frozenset(requested)


def _apply_body_override(
    entity_name: str,
    override: BodyPropertyOverride,
    membership: EntityRigidMembership,
    bodies: list[RigidBody],
) -> None:
    if override.links is None:
        targets = membership.bodies
        if not targets:
            raise ValueError(f"{entity_name}: entity has no rigid bodies to configure")
    else:
        targets = _validate_subset(override.links, membership.bodies, entity_name=entity_name, kind_label="link")
    for idx, body in enumerate(bodies):
        if body.path not in targets:
            continue
        changes: dict[str, Any] = {}
        if override.mass is not None:
            changes["mass"] = override.mass
        if override.center_of_mass is not None:
            changes["center_of_mass"] = override.center_of_mass
        if override.inertia is not None:
            changes["inertia"] = override.inertia
            # Clear USD principal axes because the override tensor is already in link frame.
            changes["principal_axes"] = None
        if override.gravcomp is not None:
            changes["gravcomp"] = override.gravcomp
        if override.starts_asleep is not None:
            changes["starts_asleep"] = override.starts_asleep
        bodies[idx] = replace(body, **changes)


def _merge_friction(
    existing: tuple[float, ...],
    override: ContactPropertyOverride,
) -> tuple[float, ...]:
    coefficients = (override.sliding_friction, override.torsional_friction, override.rolling_friction)
    if all(value is None for value in coefficients):
        return existing
    base = list(_DEFAULT_GEOM_FRICTION)
    for idx in range(min(len(existing), 3)):
        base[idx] = float(existing[idx])
    for idx, value in enumerate(coefficients):
        if value is not None:
            base[idx] = float(value)
    return tuple(base)


def _apply_contact_override(
    entity_name: str,
    override: ContactPropertyOverride,
    membership: EntityRigidMembership,
    geoms: list[CollisionGeom],
) -> None:
    if override.geoms is not None:
        targets = _validate_subset(override.geoms, membership.geoms, entity_name=entity_name, kind_label="geom")
    elif override.links is not None:
        selected_links = _validate_subset(
            override.links,
            membership.bodies,
            entity_name=entity_name,
            kind_label="link",
        )
        matched = {geom.path for geom in geoms if geom.path in membership.geoms and geom.body_path in selected_links}
        missing_links = tuple(
            link
            for link in override.links
            if not any(geom.path in matched and geom.body_path == link for geom in geoms)
        )
        if missing_links:
            raise ValueError(f"{entity_name}: link(s) have no collision geometry: {missing_links!r}")
        targets = frozenset(matched)
    else:
        targets = membership.geoms
        if not targets:
            raise ValueError(f"{entity_name}: entity has no collision geometries to configure")

    for idx, geom in enumerate(geoms):
        if geom.path not in targets:
            continue
        changes: dict[str, Any] = {
            "friction": _merge_friction(geom.friction, override),
        }
        if override.collision_enabled is not None:
            changes["collision_enabled"] = override.collision_enabled
        if override.collision_group is not None:
            changes["collision_group"] = override.collision_group
        if override.margin is not None:
            changes["margin"] = override.margin
        if override.gap is not None:
            changes["gap"] = override.gap
        geoms[idx] = replace(geom, **changes)


def _apply_joint_override(
    entity_name: str,
    override: JointPropertyOverride,
    membership: EntityRigidMembership,
    joints: list[RigidJoint],
    init_pos: dict[str, tuple[float, ...]],
    init_vel: dict[str, tuple[float, ...]],
) -> None:
    if override.joints is None:
        targets = frozenset(
            joint.path
            for joint in joints
            if joint.path in membership.joints and joint.joint_type in _ACTUATED_JOINT_TYPES
        )
        if not targets:
            raise ValueError(f"{entity_name}: entity has no hinge or slide joints to configure")
    else:
        targets = _validate_subset(override.joints, membership.joints, entity_name=entity_name, kind_label="joint")

    for idx, joint in enumerate(joints):
        if joint.path not in targets:
            continue
        if joint.joint_type not in _ACTUATED_JOINT_TYPES:
            raise NotImplementedError(
                f"{entity_name}: joint {joint.path!r} has unsupported type {joint.joint_type!r}; "
                "expected hinge or slide"
            )
        # RigidJoint stores hinge limits in degrees (matching MjSpec default degree=True)
        # while the public setter accepts SI radians for hinge and meters for slide.
        is_hinge = joint.joint_type == "hinge"
        if override.limit_lower is not None:
            lower = (math.degrees(override.limit_lower),) if is_hinge else (override.limit_lower,)
        else:
            lower = joint.limit_lower
        if override.limit_upper is not None:
            upper = (math.degrees(override.limit_upper),) if is_hinge else (override.limit_upper,)
        else:
            upper = joint.limit_upper
        if bool(lower) != bool(upper) or (lower and lower[0] > upper[0]):
            raise ValueError(f"{joint.path}: joint limits require matching ordered bounds")
        changes: dict[str, Any] = {
            "limit_lower": lower,
            "limit_upper": upper,
        }
        if override.velocity_limit is not None:
            changes["velocity_limit"] = override.velocity_limit
        if override.passive_damping is not None:
            changes["passive_damping"] = (override.passive_damping,)
        if override.friction is not None:
            changes["friction"] = (override.friction,)
        if override.armature is not None:
            changes["armature"] = (override.armature,)
        if override.initial_position is not None:
            if lower:
                lower_si = math.radians(lower[0]) if is_hinge else lower[0]
                upper_si = math.radians(upper[0]) if is_hinge else upper[0]
                if not lower_si <= override.initial_position <= upper_si:
                    raise ValueError(
                        f"{joint.path}: initial_position {override.initial_position} outside [{lower_si}, {upper_si}]"
                    )
            pos_tuple = (override.initial_position,)
            changes["initial_position"] = pos_tuple
            # Keep initial_state synchronized because _initial_joint_state prefers it over RigidJoint.
            init_pos[joint.path] = pos_tuple
        if override.initial_velocity is not None:
            vel_tuple = (override.initial_velocity,)
            changes["initial_velocity"] = vel_tuple
            init_vel[joint.path] = vel_tuple
        joints[idx] = replace(joint, **changes)


def _apply_actuator_override(
    entity_name: str,
    override: ActuatorPropertyOverride,
    membership: EntityRigidMembership,
    joints: list[RigidJoint],
    actuators: list[Actuator],
) -> None:
    joint_by_path = {joint.path: joint for joint in joints if joint.path in membership.joints}
    actuators_by_joint: dict[str, list[int]] = {}
    for idx, actuator in enumerate(actuators):
        if actuator.joint_path in membership.joints:
            actuators_by_joint.setdefault(actuator.joint_path, []).append(idx)

    if override.joints is None:
        if actuators_by_joint:
            target_joints = tuple(path for path in joint_by_path if path in actuators_by_joint)
        else:
            target_joints = tuple(
                joint.path
                for joint in joints
                if joint.path in membership.joints and joint.joint_type in _ACTUATED_JOINT_TYPES
            )
        if not target_joints:
            raise ValueError(f"{entity_name}: entity has no actuators or hinge/slide joints to configure")
    else:
        _validate_subset(override.joints, membership.joints, entity_name=entity_name, kind_label="joint")
        target_joints = override.joints

    for joint_path in target_joints:
        joint = joint_by_path[joint_path]
        if joint.joint_type not in _ACTUATED_JOINT_TYPES:
            raise NotImplementedError(
                f"{entity_name}: joint {joint_path!r} has unsupported type {joint.joint_type!r}; "
                "expected hinge or slide"
            )
        existing_indices = actuators_by_joint.get(joint_path, [])
        if existing_indices:
            for act_idx in existing_indices:
                actuator = actuators[act_idx]
                changes: dict[str, Any] = {}
                if override.mode is not None:
                    changes["mode"] = override.mode
                if override.stiffness is not None:
                    changes["stiffness"] = override.stiffness
                if override.damping is not None:
                    changes["damping"] = override.damping
                if override.target_position is not None:
                    changes["target_position"] = (override.target_position,)
                if override.target_velocity is not None:
                    changes["target_velocity"] = (override.target_velocity,)
                if override.effort_limit is not None:
                    changes["effort_limit"] = (override.effort_limit,)
                actuators[act_idx] = replace(actuator, **changes)
        else:
            if override.mode is None:
                raise ValueError(f"{joint_path}: mode is required when creating a new actuator")
            new_actuator = Actuator(
                path=f"{joint_path}/drive",
                joint_path=joint_path,
                mode=override.mode,
                stiffness=0.0 if override.stiffness is None else override.stiffness,
                damping=0.0 if override.damping is None else override.damping,
                target_position=() if override.target_position is None else (override.target_position,),
                target_velocity=() if override.target_velocity is None else (override.target_velocity,),
                effort_limit=() if override.effort_limit is None else (override.effort_limit,),
            )
            actuators_by_joint.setdefault(joint_path, []).append(len(actuators))
            actuators.append(new_actuator)


def apply_rigid_property_overrides(
    desc: RigidEntityDesc,
    overrides_by_entity: Mapping[str, Sequence[Any]],
    membership_by_entity: Mapping[str, EntityRigidMembership],
) -> RigidEntityDesc:
    """Return a new ``RigidEntityDesc`` with compile-time entity property overrides applied."""
    if not overrides_by_entity:
        return desc
    bodies = list(desc.bodies)
    geoms = list(desc.geoms)
    joints = list(desc.joints)
    actuators = list(desc.actuators)
    init_pos = dict(desc.initial_state.joint_positions)
    init_vel = dict(desc.initial_state.joint_velocities)

    for entity_name, entity_overrides in overrides_by_entity.items():
        membership = membership_by_entity[entity_name]
        for override in entity_overrides:
            if isinstance(override, BodyPropertyOverride):
                _apply_body_override(entity_name, override, membership, bodies)
            elif isinstance(override, ContactPropertyOverride):
                _apply_contact_override(entity_name, override, membership, geoms)
            elif isinstance(override, JointPropertyOverride):
                _apply_joint_override(entity_name, override, membership, joints, init_pos, init_vel)
            elif isinstance(override, ActuatorPropertyOverride):
                _apply_actuator_override(entity_name, override, membership, joints, actuators)
            else:
                raise TypeError(f"unsupported override type: {type(override).__name__}")

    actuators.sort(key=lambda item: (item.joint_path, item.path))
    return replace(
        desc,
        bodies=tuple(bodies),
        geoms=tuple(geoms),
        joints=tuple(joints),
        actuators=tuple(actuators),
        initial_state=replace(
            desc.initial_state,
            joint_positions=tuple(init_pos.items()),
            joint_velocities=tuple(init_vel.items()),
        ),
    )
