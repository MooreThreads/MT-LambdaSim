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

"""Define public XPBD configuration consumed by the packed Vera runtime."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class XPBDCloth:
    """Configure material, collision group, and constraint stiffness scaling."""

    contact_material: str
    """Logical contact material name used by the caller."""
    collision_group: str
    """Logical collision group name used by the caller."""
    distance_stiffness_scale: float = 1.0
    """Scale authored distance-constraint stiffness."""
    bend_stiffness_scale: float = 1.0
    """Scale authored bending-constraint stiffness."""

    def __post_init__(self) -> None:
        if not self.contact_material:
            raise ValueError("contact_material must not be empty")
        if not self.collision_group:
            raise ValueError("collision_group must not be empty")
        for name in ("distance_stiffness_scale", "bend_stiffness_scale"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class RigidCollisionProxy:
    """Select collision geometry for cloth contact with exact source ownership."""

    contact_material: str = "rigid"
    """Logical contact material name used by the caller."""
    collision_group: str = "rigid"
    """Logical collision group name used by the caller."""
    body_paths: tuple[str, ...] = ()
    """Rigid body paths whose enabled collision geometry forms the proxy."""
    world_geom_paths: tuple[str, ...] = ()
    """Compiled static collision geometry paths forming the proxy."""
    geometry_paths: tuple[str, ...] = ()
    """Exact compiled collision geometry paths, including body-owned or world geometry."""

    def __post_init__(self) -> None:
        if not self.contact_material or not self.collision_group:
            raise ValueError("contact_material and collision_group must not be empty")
        source_count = sum(bool(paths) for paths in (self.body_paths, self.world_geom_paths, self.geometry_paths))
        if source_count != 1:
            raise ValueError("collision proxy requires exactly one geometry source")
        for name, values in (
            ("body_paths", self.body_paths),
            ("world_geom_paths", self.world_geom_paths),
            ("geometry_paths", self.geometry_paths),
        ):
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{name} must contain non-empty strings")


@dataclass(frozen=True, slots=True)
class SyntheticBoxCollider:
    """Define one XPBD-only box with a transform for every environment."""

    contact_material: str
    """Logical contact material name used by the caller."""
    collision_group: str
    """Logical collision group name used by the caller."""
    half_extents: tuple[float, float, float]
    """Box half-extents in the box frame [m]."""
    poses: tuple[tuple[float, float, float, float, float, float, float], ...]
    """One ENV-local XYZW pose per environment."""

    def __post_init__(self) -> None:
        if not self.contact_material or not self.collision_group:
            raise ValueError("contact_material and collision_group must not be empty")
        if len(self.half_extents) != 3:
            raise ValueError("half_extents must contain exactly three values")
        extents = tuple(float(value) for value in self.half_extents)
        if any(not math.isfinite(value) or value <= 0.0 for value in extents):
            raise ValueError("half_extents must be finite and positive")
        object.__setattr__(self, "half_extents", extents)
        if not self.poses:
            raise ValueError("poses must contain one pose per environment")
        normalized = []
        for pose in self.poses:
            if len(pose) != 7:
                raise ValueError("synthetic box poses must contain XYZ position and XYZW quaternion")
            values = tuple(float(value) for value in pose)
            if any(not math.isfinite(value) for value in values):
                raise ValueError("synthetic box poses must be finite")
            quaternion_norm = math.sqrt(sum(value * value for value in values[3:]))
            if quaternion_norm <= 1.0e-12:
                raise ValueError("synthetic box pose quaternions must be nonzero")
            normalized.append(values)
        object.__setattr__(self, "poses", tuple(normalized))


@dataclass(frozen=True, slots=True)
class XPBDContact:
    """Configure contact friction and enabled logical group pairs."""

    default_friction: float = 0.5
    """Default sliding friction coefficient."""
    enabled_group_pairs: tuple[tuple[str, str], ...] = (("cloth", "cloth"),)
    """Collision group pairs allowed to generate contacts."""
    disabled_group_pairs: tuple[tuple[str, str], ...] = ()
    """Collision group pairs explicitly disabled after the default policy."""

    def __post_init__(self) -> None:
        friction = float(self.default_friction)
        if not math.isfinite(friction) or friction < 0.0:
            raise ValueError("default_friction must be finite and non-negative")
        object.__setattr__(self, "default_friction", friction)
        for name, pairs in (
            ("enabled_group_pairs", self.enabled_group_pairs),
            ("disabled_group_pairs", self.disabled_group_pairs),
        ):
            normalized = []
            for pair in pairs:
                if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                    raise ValueError(f"{name} entries must be two-item sequences")
                left, right = pair
                if not isinstance(left, str) or not isinstance(right, str) or not left or not right:
                    raise ValueError(f"{name} entries must contain non-empty strings")
                normalized.append((left, right))
            object.__setattr__(self, name, tuple(normalized))


@dataclass(frozen=True, slots=True)
class XPBDConfig:
    """Configure one packed single-topology XPBD batch."""

    cloths: Mapping[str, XPBDCloth]
    """SoftEntity path to cloth contact configuration."""
    rigid_colliders: Mapping[str, RigidCollisionProxy]
    """Logical proxy name to rigid or world collision geometry."""
    contact: XPBDContact
    """Contact friction and collision-group policy."""
    synthetic_colliders: Mapping[str, SyntheticBoxCollider] = field(default_factory=dict)
    """Logical proxy name to XPBD-only synthetic box geometry."""
    src_paths: tuple[str, ...] = ()
    """Rigid subtree paths selected for collision proxies."""
    src_tags: tuple[str, ...] = ()
    """Rigid body or articulation tags selected for collision proxies."""
    substep_count: int = 2
    """XPBD substeps performed by each Scene step."""
    constraint_iterations: int = 20
    """Constraint projection iterations per XPBD substep."""
    collision_passes: int = 4
    """Collision passes per XPBD substep."""
    collision_response_iterations: int = 1
    """Collision response iterations for each collision pass."""
    post_collision_passes: int = 0
    """Additional collision passes after projection."""
    post_collision_response_iterations: int = 10
    """Collision response iterations for each post-collision pass."""
    collision_relaxation: float = 1.0
    """Collision correction relaxation in the open interval ``(0, 1]``."""
    enable_self_collision: bool = True
    """Enable cloth-to-cloth self collision."""
    enable_bending: bool = True
    """Project authored bending constraints."""
    pair_capacity: int | None = None
    """Per-ENV collision pair capacity; ``None`` uses Vera's estimator."""
    contact_capacity: int | None = None
    """Per-ENV contact capacity; ``None`` uses Vera's estimator."""
    use_graph: bool = False
    """Capture and replay one fixed-dt packed physics frame."""
    attachment_capture_radius: float = 0.0
    """Nearest-collider capture radius; positive enables one XPBD attachment group."""
    attachment_stiffness: float = 1.0e4
    """XPBD attachment stiffness."""
    attachment_damping_time: float = 0.0
    """XPBD attachment damping time."""

    def __post_init__(self) -> None:
        if not isinstance(self.cloths, Mapping) or not self.cloths:
            raise ValueError("cloths must be a non-empty mapping")
        if not isinstance(self.rigid_colliders, Mapping):
            raise TypeError("rigid_colliders must be a mapping")
        if not isinstance(self.synthetic_colliders, Mapping):
            raise TypeError("synthetic_colliders must be a mapping")
        if not isinstance(self.contact, XPBDContact):
            raise TypeError("contact must be XPBDContact")
        duplicate_names = sorted(set(self.rigid_colliders) & set(self.synthetic_colliders))
        if duplicate_names:
            raise ValueError(f"collision proxy names must be unique across geometry sources: {duplicate_names}")
        for name, proxy in self.rigid_colliders.items():
            if not isinstance(name, str) or not name or not isinstance(proxy, RigidCollisionProxy):
                raise TypeError("rigid_colliders must map non-empty names to RigidCollisionProxy values")
        for name, proxy in self.synthetic_colliders.items():
            if not isinstance(name, str) or not name or not isinstance(proxy, SyntheticBoxCollider):
                raise TypeError("synthetic_colliders must map non-empty names to SyntheticBoxCollider values")
        for name, values in (
            ("src_paths", self.src_paths),
            ("src_tags", self.src_tags),
        ):
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{name} must contain non-empty strings")
        object.__setattr__(self, "src_paths", tuple(self.src_paths))
        object.__setattr__(self, "src_tags", tuple(self.src_tags))
        for name, value in (
            ("substep_count", self.substep_count),
            ("constraint_iterations", self.constraint_iterations),
            ("collision_passes", self.collision_passes),
            ("collision_response_iterations", self.collision_response_iterations),
            ("post_collision_passes", self.post_collision_passes),
            ("post_collision_response_iterations", self.post_collision_response_iterations),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.substep_count == 0:
            raise ValueError("substep_count must be positive")
        if float(self.attachment_capture_radius) < 0.0:
            raise ValueError("attachment_capture_radius must be nonnegative")
        for name in (
            "attachment_capture_radius",
            "attachment_stiffness",
            "attachment_damping_time",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        relaxation = float(self.collision_relaxation)
        if not math.isfinite(relaxation) or relaxation <= 0.0 or relaxation > 1.0:
            raise ValueError("collision_relaxation must be finite and in (0, 1]")
        object.__setattr__(self, "collision_relaxation", relaxation)
        for name, value in (
            ("pair_capacity", self.pair_capacity),
            ("contact_capacity", self.contact_capacity),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        groups = {cloth.collision_group for cloth in self.cloths.values()} | {
            proxy.collision_group for proxy in self.rigid_colliders.values()
        } | {proxy.collision_group for proxy in self.synthetic_colliders.values()}
        unknown = sorted(
            {
                group
                for pair in (*self.contact.enabled_group_pairs, *self.contact.disabled_group_pairs)
                for group in pair
                if group not in groups
            }
        )
        if unknown:
            raise ValueError(f"unknown collision groups: {unknown}")


__all__ = [
    "RigidCollisionProxy",
    "SyntheticBoxCollider",
    "XPBDCloth",
    "XPBDConfig",
    "XPBDContact",
]
