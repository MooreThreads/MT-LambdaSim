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

"""Immutable host-side descriptions consumed by the v0.7 IPC runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import ektro as ek
from alphacore_ektro.solid_dynamics.ipc import AffineBodyMassProperties

from lambdasim.assets.rigid.description import RigidEntityDesc
from lambdasim.assets.rigid.selection import RigidSelection
from lambdasim.solvers.ipc.options import IPCContact, IPCNativeOptions


@dataclass(frozen=True, slots=True)
class IPCClothSpec:
    """Compiled TriangleFEM cloth data before builder handles are created."""

    entity_path: str
    # SoftEntity path receiving the compiled cloth.
    rest_positions: ek.EkArray
    # Rest positions [m] in the selected device domain.
    initial_positions: ek.EkArray
    # Initial positions [m] in the selected device domain.
    initial_velocities: ek.EkArray
    # Initial point velocities [m/s].
    triangles: ek.EkArray
    # Triangle point indices.
    masses: ek.EkArray
    # Point masses [kg].
    contact_thickness: ek.EkArray
    # Per-point contact thickness [m].
    edges: ek.EkArray
    # Distance-constraint point pairs.
    stiffness: ek.EkArray
    # Per-edge spring stiffness.
    rest_lengths: ek.EkArray
    # Per-edge rest lengths [m].
    pin_indices: tuple[int, ...]
    # Cloth points pinned to fixed targets.
    pin_initial_targets: ek.EkArray | None
    # Initial pin targets [m], or None when no pins are configured.
    contact_material: str
    # AlphaCore contact material name.
    collision_group: str
    # AlphaCore collision group name.


@dataclass(frozen=True, slots=True)
class IPCCollisionProxySpec:
    """Compiled AlphaCore collision proxy before its initial q is bound."""

    name: str
    # Logical proxy name.
    motion_type: Literal["dynamic", "fixed"]
    # Whether MuJoCo drives the proxy or it is static.
    body_paths: tuple[str, ...]
    # MuJoCo body paths in proxy-local body order.
    surface_local_positions: ek.EkArray
    # Collision surface points in proxy-local coordinates [m].
    surface_triangles: ek.EkArray
    # Collision surface triangle point indices.
    surface_body_ids: ek.EkArray
    # Proxy-local body index for each surface point.
    surface_contact_thickness: ek.EkArray
    # Per-surface-point contact thickness [m].
    mass_properties: AffineBodyMassProperties | None
    # Dynamic proxy mass properties, or None for fixed proxies.
    volume: ek.EkArray | None
    # Per-body affine volume [m^3] for dynamic proxies.
    shape_stiffness: ek.EkArray | None
    # Per-body affine shape stiffness.
    translation_strength: float
    # Soft-transform translation strength.
    rotation_strength: float
    # Soft-transform rotation strength.
    fixed_initial_q: ek.EkArray | None
    # Fixed proxy initial affine transforms.
    contact_material: str
    # AlphaCore contact material name.
    collision_group: str
    # AlphaCore collision group name.


@dataclass(frozen=True, slots=True)
class IPCCollisionBodyIndex:
    """Stable body-path mapping used to resolve one rigid producer's body_q columns."""

    proxy_index: int
    # Index of the collision proxy set.
    proxy_body_index: int
    # Index of the body within that proxy set.
    body_path: str
    # Rigid body path used to resolve body_q.
    body_solver: str
    # Solver name publishing the body_q storage for this path.
    body_from_proxy: ek.mat44
    # Transform from proxy-local to producer body coordinates.


@dataclass(frozen=True, slots=True)
class IPCCollisionBodyBinding:
    """Resolved rigid body_q column for one collision proxy body."""

    proxy_index: int
    # Index of the collision proxy set.
    proxy_body_index: int
    # Index of the body within that proxy set.
    body_solver: str
    # Solver name publishing the selected body_q storage.
    body_column: int
    # Column in the producer body_q for this body.
    body_from_proxy: ek.mat44
    # Transform from proxy-local to producer body coordinates.


@dataclass(frozen=True, slots=True)
class IPCSceneDesc:
    """Complete immutable input for one single-environment IPC problem."""

    device: str
    # Device owning every compile-time array and runtime buffer.
    gravity: tuple[float, float, float]
    # World gravity [m/s^2].
    rigid_description: RigidEntityDesc | None
    # Shared rigid description used for collision proxies.
    rigid_selection: RigidSelection | None
    # Rigid records selected for collision proxies.
    rigid_body_paths: tuple[str, ...]
    # Shared body path order used by every configured rigid producer.
    cloths: tuple[IPCClothSpec, ...]
    # Compiled cloth domains.
    collision_proxies: tuple[IPCCollisionProxySpec, ...]
    # Compiled rigid collision proxy sets.
    collision_bodies: tuple[IPCCollisionBodyIndex, ...]
    # Dynamic proxy bodies mapped to rigid producer body paths.
    contact: IPCContact
    # Contact defaults and pair policy.
    substep_count: int
    # Native IPC substeps per Scene step.
    native_options: IPCNativeOptions
    # AlphaCore numerical options.


__all__ = [
    "IPCClothSpec",
    "IPCCollisionBodyBinding",
    "IPCCollisionBodyIndex",
    "IPCCollisionProxySpec",
    "IPCSceneDesc",
]
