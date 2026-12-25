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

"""Configuration and tool specifications for the v0.7 ACE TLMPM-Lite cutting solver."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class CuttingToolDeclaration:
    """Declarative binding of one rigid entity (or box primitive) as a cutting tool or analytical box collider."""

    rigid_entity: Any
    """Owning ``RigidEntity`` handle whose body pose/twist drives this tool slot."""
    filter: Any = None
    """Optional ``AssetFilter`` selecting the tool geom within the rigid entity."""
    half_extents: tuple[float, float, float] | None = None
    """Optional box half-extents [m] in geom/COM local axes; inferred from compiled box geom when omitted."""
    cut_index: int = -1
    """Cut plane index in ``0..max_cuts-1``, or ``-1`` for non-cutting analytical box contact."""
    cutting_energy: float = 0.5
    """Critical fracture energy threshold parameter ``G_c`` used when ``cut_index >= 0``."""
    sharpness: float = 0.9
    """Blade sharpness parameter in ``(0, 1)`` used when ``cut_index >= 0``."""
    friction: float | None = None
    """Optional metadata override (currently informational; cutting contact uses ``CuttingConfig`` friction)."""

    def __post_init__(self) -> None:
        if isinstance(self.cut_index, bool) or not isinstance(self.cut_index, int) or not -1 <= self.cut_index < 8:
            raise ValueError("cut_index must be -1 or in 0..7")
        if self.cut_index >= 0:
            if not math.isfinite(float(self.cutting_energy)) or float(self.cutting_energy) <= 0.0:
                raise ValueError("cutting_energy must be positive when cut_index >= 0")
            if not 0.0 < float(self.sharpness) < 1.0:
                raise ValueError("sharpness must lie in (0, 1)")
        if self.half_extents is not None and (
            len(self.half_extents) != 3
            or any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in self.half_extents)
        ):
            raise ValueError("half_extents must contain 3 positive finite lengths [m]")


@dataclass(frozen=True, slots=True)
class CuttingConfig:
    """Solver-owned configuration for ACE TLMPM-Lite solid cutting (``solid_dynamics.cutting``).

    Supports pure elastic fixed-corotated solids (``elastic_material`` / ``model_kind == 1``)
    with persistent ternary ``side_code`` cutting planes and particle-pair re-contact.
    """

    grid_spacing: float
    """Reference grid cell spacing [m] (typically ``2 * particle_pitch`` for TLMPM-Lite)."""
    grid_resolution: tuple[int, int, int] | None = None
    """Optional reference cell resolution ``(nx, ny, nz)``; auto-derived if omitted."""
    grid_origin: tuple[float, float, float] | None = None
    """Optional lower-corner reference grid origin [m]; auto-derived if omitted."""
    node_anchor: tuple[float, float, float] | None = None
    """Optional rest-space anchor for ``create_anchored_reference_grid`` when deriving the grid."""
    materials: Sequence[Any] = field(default_factory=tuple)
    """Sequence of elastic fixed-corotated ``SolidMaterialSpec`` rows (``model_kind == 1``)."""
    max_substep_dt: float = 2.5e-4
    """Maximum explicit coupling tick / substep duration [s]."""
    max_substeps: int = 4096
    """Maximum substeps allowed per outer ``Scene.step`` frame."""
    cfl_safety: float = 0.4
    """Explicit CFL safety factor in ``(0, 1]``."""
    flip_ratio: float = 0.95
    """FLIP/PIC blend ratio in ``[0, 1]``."""
    max_cuts: int = 4
    """Maximum number of distinct cut indices (ternary digits) in ``1..8``."""
    max_active_codes: int = 8
    """Maximum ``(object_id, side_code)`` logical slots per environment."""
    max_blocks_per_group: int | None = None
    """Optional sparse reference block quota ``Q`` per environment."""
    contact_radius_scale: float = 1.0
    """Proxy sphere diameter scale relative to ``cbrt(rest_volume)``."""
    normal_scale: float = 0.1
    """Dimensionless normal penalty coefficient in ``proxy_response``."""
    friction_static: float = 0.3
    """Static Coulomb friction coefficient for tool and self-contact impulses."""
    friction_dynamic: float = 0.2
    """Dynamic Coulomb friction coefficient (must be ``<= friction_static``)."""
    tangent_stiffness: float = 0.05
    """Dimensionless tangential penalty stiffness coefficient in ``friction_impulse``."""
    tangent_damping: float = 0.1
    """Dimensionless tangential penalty damping ratio in ``friction_impulse``."""
    reference_neighbor_cells: float = 2.0
    """Reference-space distance threshold (in ``grid_spacing`` units) excluding same-side neighbors."""
    max_contact_pairs: int = 0
    """Per-environment pair-contact buffer capacity (``0`` defaults to ``8 * env_capacity``)."""
    max_neighbors: int = 96
    """Per-particle HashGrid neighbor capacity."""
    band_width_cells: float = 6.0
    """Lateral cutting/labeling band half-width in ``grid_spacing`` units."""
    rear_cells: float = 2.0
    """Rear wake depth behind blade edge (in ``grid_spacing`` units) where side codes are labeled."""
    min_cut_speed: float = 0.0
    """Minimum blade advance speed along local ``-Z`` edge [m/s] to accumulate cut work."""
    contact_speed_bound: float = 2.0
    """Upper particle speed bound [m/s] used to size world contact HashGrid cells and check trials."""
    contact_bounds_margin: float = 1.0
    """Relative expansion margin around reference grid for contact HashGrid when ``world_bounds`` is omitted."""
    world_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    """Optional world AABB ``(lower, upper)`` [m] for particle contact search and bounds checks."""
    max_proxy_radius: float | None = None
    """Optional proxy sphere radius bound [m]; auto-derived from particle ``rest_volume`` if omitted."""
    reference_contact_pitch: float | None = None
    """Optional reference spacing [m] (e.g. ``0.00375``) for ``match_uniform_proxy_contact`` calibration."""
    particle_contact_pitch: float | None = None
    """Particle spacing [m] corresponding to this scene for ``match_uniform_proxy_contact`` calibration."""
    enable_material_contact: bool = True
    """Enable world-space particle-pair contact impulses across separated cut surfaces."""
    enable_reset: bool = True
    """Retain initial particle/cut snapshot for masked episode reset."""
    execution: Literal["eager", "graph"] = "eager"
    """Execution mode: ``"eager"`` launches tick kernels directly; ``"graph"`` captures one interpolated tick graph."""
    check_status_every_step: bool = True
    """Read per-env solver status after each step (disable in graph mode for zero per-step host sync)."""
    boundary_mode: int = 0
    """Default rigid node-projection mode for non-tool boundaries (0=slip, 1=sticky, 2=separate)."""
    boundary_friction: float = 0.2
    """Default Coulomb friction for rigid node-projection boundaries."""
    boundary_thickness: float = 0.0
    """Default contact activation band thickness [m] for rigid node-projection boundaries."""
    sdf_voxel_size: float | None = None
    """Voxel size [m] for baking non-tool rigid boundary SDFs; defaults to ``0.5 * grid_spacing``."""
    sdf_padding: float = 0.01
    """Padding [m] around rigid boundary mesh AABB when baking local SDFs."""
