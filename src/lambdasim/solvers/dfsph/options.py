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

"""Configuration and particle source recipes for the v0.7 ACE DFSPH solver."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from alphacore_ektro.fluid_dynamics.sph.secondary import SecondaryParams


@dataclass(frozen=True, slots=True)
class FluidParticleSource:
    """Initial particle state for one fluid entity owned by ``DFSPHSolver``.

    Arrays may be supplied per-environment (shape ``(W, C_e, ...)``) or shared across all
    environments (shape ``(C_e, ...)``).
    """

    positions: Any
    """Initial particle positions in world coordinates [m]."""
    velocities: Any | None = None
    """Optional initial particle velocities [m/s]; defaults to zero."""
    active: Any | None = None
    """Optional initial per-slot active flags (0/1); defaults to all 1."""
    container: Any | None = None
    """Optional owning RigidEntity; when set, positions are container-local and transformed by body_q on reset."""


@dataclass(frozen=True, slots=True)
class DFSPHConfig:
    """Solver-owned configuration for ACE multi-environment DOP DFSPH."""

    rest_density: float = 1000.0
    """Reference fluid density [kg/m^3]."""
    particle_radius: float = 0.005
    """Particle radius [m] (spacing = 2 * particle_radius)."""
    support_radius: float | None = None
    """Kernel support radius [m]; defaults to ``4.0 * particle_radius``."""
    particle_volume_scale: float = 1.0
    """Scale factor on per-particle rest volume ``scale * (2 * particle_radius)^3`` (e.g. 0.8 for SPlisHSPlasH)."""
    viscosity: float = 0.01
    """Kinematic viscosity [m^2/s]."""
    viscosity_model: Literal["explicit", "weiler2018"] = "explicit"
    """Viscosity solver model: ``'explicit'`` or ``'weiler2018'`` implicit viscosity."""
    boundary_viscosity: float = 0.0
    """Independent wall kinematic viscosity [m^2/s] for explicit or implicit viscosity."""
    viscosity_tolerance: float = 1e-5
    """PCG convergence tolerance for Weiler 2018 implicit viscosity."""
    viscosity_max_iterations: int = 100
    """Maximum PCG iterations for Weiler 2018 implicit viscosity."""
    surface_tension: float = 0.0728
    """Fluid surface tension coefficient [N/m] (defaults to 20 C water: 0.0728)."""
    surface_tension_model: Literal["becker2007", "akinci2013"] = "akinci2013"
    """Surface tension model: ``'akinci2013'`` or ``'becker2007'``."""
    surface_tension_boundary: float = 0.0
    """Boundary adhesion / surface tension coefficient."""
    xsph_coefficient: float = 0.05
    """Fluid XSPH velocity smoothing coefficient (0 disables fluid XSPH)."""
    xsph_boundary_coefficient: float = 0.0
    """Boundary XSPH velocity smoothing coefficient (0 disables boundary XSPH)."""
    substeps: int = 1
    """Number of fixed fluid substeps per outer ``Scene.step(dt)``."""
    max_neighbors: int = 64
    """Per-particle neighbor capacity."""
    max_density_iterations: int = 30
    """Maximum DFSPH density solver iterations."""
    max_divergence_iterations: int = 30
    """Maximum DFSPH divergence solver iterations."""
    density_error_percent: float = 0.05
    """DFSPH density error tolerance in percent (used by percent convergence mode)."""
    divergence_error_percent: float = 0.1
    """DFSPH divergence error tolerance in percent (used by percent convergence mode)."""
    density_tolerance: float = 1e-3
    """DFSPH density error tolerance."""
    divergence_tolerance: float = 1e-3
    """DFSPH divergence error tolerance."""
    relaxation_factor: float = 0.5
    """DFSPH pressure relaxation factor."""
    world_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    """World-space hash-grid lower bound [m]."""
    world_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """World-space hash-grid upper bound [m]."""
    spatial_reorder_interval: int = 0
    """Periodic Morton reorder interval in steps (0 disables reorder)."""
    verlet_skin: float = 0.0
    """Verlet skin distance [m] for neighbor reuse (0.0 rebuilds every step)."""
    stagnation_patience: int = 4
    """Freeze an env early after K consecutive iterations with <1% error reduction (0 disables)."""
    boundary_collision_mode: Literal["sampled", "segment_sweep"] = "sampled"
    """Select sampled walls or additional particle trajectory collision checks during advection."""
    segment_sweep_max_samples: int = 512
    """Maximum distance samples per particle sweep."""
    segment_sweep_max_contacts: int = 8
    """Maximum contacts resolved per particle sweep."""
    segment_sweep_safety_factor: float = 0.8
    """Conservative distance stepping factor in (0, 1]."""
    segment_sweep_slop_radius_fraction: float = 0.01
    """Contact separation slop as a fraction of particle radius."""
    secondary: SecondaryParams | None = None
    """Optional ACE one-way foam, spray and bubble parameters; None disables the secondary system."""
    secondary_roi_origin: tuple[float, float, float] | tuple[tuple[float, float, float], ...] | None = None
    """Stationary foam head grid's lower corner [m], shared or per environment; required for a foam head."""

    adaptive_execution: Literal["graph", "device", "host"] = "graph"
    """Prefer conditional graph execution; use device iteration masking on backends without conditional graphs."""

    open_bottom: bool = False
    """Retire liquid at world_min.z while preserving slots for observations and reset."""

    def __post_init__(self) -> None:
        if not isinstance(self.open_bottom, bool):
            raise TypeError("open_bottom must be a bool")
        if self.open_bottom and self.spatial_reorder_interval:
            raise ValueError("open_bottom requires stable particle slots (spatial_reorder_interval=0)")
        if self.adaptive_execution not in ("graph", "device", "host"):
            raise ValueError("adaptive_execution must be 'graph', 'device' or 'host'")
        origin = self.secondary_roi_origin
        if origin is None:
            return
        message = "secondary_roi_origin must have shape (3,) or (E, 3) with finite float32 coordinates"

        def vec3(row):
            values = tuple(row)
            if len(values) != 3 or not all(
                isinstance(x, Real) and isfinite(x) and abs(x) <= 3.4028234663852886e38 for x in values
            ):
                raise ValueError(message)
            return tuple(map(float, values))

        try:
            rows = tuple(origin)
            if not rows:
                raise ValueError(message)
            normalized = vec3(rows) if isinstance(rows[0], Real) else tuple(vec3(row) for row in rows)
        except TypeError as exc:
            raise ValueError(message) from exc
        object.__setattr__(self, "secondary_roi_origin", normalized)
