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

"""Store immutable host descriptions consumed by the packed XPBD runtime."""

from __future__ import annotations

from dataclasses import dataclass

import ektro as ek

from lambdasim.solvers.xpbd.options import XPBDConfig


@dataclass(frozen=True, slots=True)
class XPBDTopologyKey:
    """Identify physically incompatible cloth templates."""

    point_count: int
    """Number of SimMesh points."""
    triangle_indices_key: bytes
    """Stable digest of triangle point indices."""
    constraint_count: int
    """Number of authored constraints."""
    constraint_indices_key: bytes
    """Stable digest of remapped constraint point indices."""
    constraint_types_key: bytes
    """Stable digest of constraint type values."""
    constraint_color_offsets: tuple[int, ...]
    """Primitive offsets for each sorted constraint color."""
    collider_topology_key: bytes
    """Stable digest of collider triangle topology."""


@dataclass(frozen=True, slots=True)
class XPBDConstraintTemplateSignature:
    """Identify one compiled XPBD constraint template independent of its path."""

    mesh_points_key: bytes
    """Hash key of packed mesh point positions."""
    triangle_indices_key: bytes
    """Hash key of mesh triangle indices."""
    mass_key: bytes
    """Hash key of particle mass values."""
    pscale_key: bytes
    """Hash key of particle scale values."""
    constraint_count: int
    """Number of compiled constraints."""
    constraint_indices_key: bytes
    """Hash key of constraint index buffers."""
    constraint_offsets_key: bytes
    """Hash key of constraint offset buffers."""
    constraint_primitive_type_key: bytes
    """Hash key of constraint primitive types."""
    constraint_types_key: bytes
    """Hash key of constraint type identifiers."""
    constraint_restlength_key: bytes
    """Hash key of constraint rest lengths."""
    constraint_stiffness_key: bytes
    """Hash key of constraint stiffness values."""
    constraint_compress_stiffness_key: bytes
    """Hash key of constraint compression stiffness values."""
    constraint_damping_key: bytes
    """Hash key of constraint damping values."""
    constraint_color_key: bytes
    """Hash key of constraint color values."""

    def differing_fields(
        self,
        other: XPBDConstraintTemplateSignature,
    ) -> tuple[str, ...]:
        """Return the semantic fields that differ from another signature."""

        return tuple(
            name
            for name in self.__dataclass_fields__
            if getattr(self, name) != getattr(other, name)
        )


@dataclass(frozen=True, slots=True)
class XPBDTopologyTemplate:
    """Describe one homogeneous VeraFiber topology template."""

    topology_geometry: ek.Geometry
    """Shared SimMesh topology and initial vertex attributes."""
    constraint_geometry: ek.Geometry
    """Constraints remapped into the SimMesh point domain."""
    key: XPBDTopologyKey
    """Physical compatibility identity."""
    point_count: int
    """Number of points per environment."""
    triangle_count: int
    """Number of triangles per environment."""
    constraint_count: int
    """Number of constraints per environment."""


@dataclass(frozen=True, slots=True)
class XPBDClothSpec:
    """Describe one logical cloth mapped onto a shared topology."""

    entity_path: str
    """Scene SoftEntity path."""
    simulation_mesh_path: str
    """Exact SimMesh view path."""
    contact_material: str
    """Logical contact material name."""
    collision_group: str
    """Logical collision group name."""
    point_range: tuple[int, int]
    """Half-open point span in the packed topology; v1 uses ``(0, V)``."""


@dataclass(frozen=True, slots=True)
class XPBDColliderBinding:
    """Map each collider point to a rigid body column or static world position."""

    body_columns: ek.EkArray
    """Rigid body column per collider point; ``-1`` means static world geometry."""
    local_positions: ek.EkArray
    """Collider point positions in body-local coordinates."""
    static_positions: ek.EkArray
    """Collider point positions in Scene world coordinates."""
    body_paths: tuple[str, ...]
    """Rigid body paths used by dynamic points."""
    body_paths_by_column: tuple[str, ...] = ()
    """Rigid body path indexed by each value in ``body_columns``."""
    synthetic_poses: ek.EkArray | None = None
    """Per-ENV XYZW transforms indexed by negative synthetic body columns."""


@dataclass(frozen=True, slots=True)
class XPBDSceneDesc:
    """Provide the complete immutable input for one packed XPBD runtime."""

    device: str
    """Device owning every compile-time array and runtime buffer."""
    gravity: tuple[float, float, float]
    """Scene gravity in ``[m/s^2]``."""
    topology_template: XPBDTopologyTemplate
    """Shared packed XPBD topology."""
    env_origins: ek.EkArray
    """Per-ENV translation origins with dtype ``ek.vec3``."""
    cloths: tuple[XPBDClothSpec, ...]
    """Logical cloth mappings."""
    collider_geometry: ek.Geometry | None
    """Optional shared collider mesh topology."""
    collider_binding: XPBDColliderBinding | None
    """Optional collider-to-rigid mapping."""
    body_solver: str | None
    """Unique prior solver publishing ``body_q`` for dynamic colliders."""
    pair_capacity: int | None
    """Per-ENV collision pair capacity."""
    contact_capacity: int | None
    """Per-ENV contact capacity."""
    solver_options: XPBDConfig
    """Packed solver configuration."""


__all__ = [
    "XPBDClothSpec",
    "XPBDColliderBinding",
    "XPBDConstraintTemplateSignature",
    "XPBDSceneDesc",
    "XPBDTopologyKey",
    "XPBDTopologyTemplate",
]
