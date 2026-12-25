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

"""Configure MuJoCo physics and host-model construction."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields


@dataclass(frozen=True, slots=True)
class MujocoPhysicsOptions:
    """Set the integrator and contact solver options for the compiled model.

    Optional overrides with value None retain the model defaults unless a field says otherwise.
    """

    solver: str = "newton"
    """Algorithm used to solve contact and joint constraints."""
    integrator: str = "implicitfast"
    """Time integrator used for the unconstrained and constrained motion."""
    cone: str = "pyramidal"
    """Friction cone approximation used in the constraint problem."""
    jacobian: str | None = None
    """Constraint Jacobian storage format; None keeps the model default."""
    timestep: float | None = None
    """Integration timestep override [s]; None uses the source scene value."""
    wind: tuple[float, float, float] | None = None
    """Ambient wind velocity [m/s]."""
    magnetic: tuple[float, float, float] | None = None
    """Magnetic field vector used by magnetometer sensors."""
    density: float | None = None
    """Ambient medium density [kg/m^3] used for drag and lift."""
    viscosity: float | None = None
    """Dynamic viscosity of the ambient medium [Pa*s]."""
    impratio: float | None = None
    """Ratio of tangential to normal contact impedance."""
    tolerance: float | None = None
    """Convergence threshold for the constraint solver."""
    ls_tolerance: float | None = None
    """Convergence threshold for the line search."""
    noslip_tolerance: float | None = None
    """Convergence threshold for the slip correction solve."""
    ccd_tolerance: float | None = None
    """Tolerance for convex collision queries."""
    iterations: int | None = None
    """Constraint solve iteration limit; higher limits can improve convergence at higher cost."""
    ls_iterations: int | None = None
    """Line-search iteration limit per solver iteration."""
    multiccd: bool | None = None
    """Generate several contact points between a pair of convex meshes when supported."""
    noslip_iterations: int | None = None
    """Maximum iterations for the slip correction solve; zero disables it."""
    ccd_iterations: int | None = None
    """Maximum iterations per convex collision query."""
    sdf_initpoints: int | None = None
    """Number of starting samples for SDF contact search."""
    sdf_iterations: int | None = None
    """Iteration limit per SDF contact search."""
    sleep_tolerance: float | None = None
    """Native threshold for deciding when supported bodies may sleep."""
    o_friction: tuple[float, ...] | None = None
    """Global friction override when contact override is enabled."""
    o_margin: float | None = None
    """Global contact margin override [m]."""
    o_solimp: tuple[float, ...] | None = None
    """Global constraint impedance override."""
    o_solref: tuple[float, ...] | None = None
    """Global constraint response override."""
    disableflags: int | None = None
    """Native bitmask of disabled model features."""
    enableflags: int | None = None
    """Native bitmask of enabled optional features."""
    disableactuator: int | None = None
    """Native mask for actuator groups excluded from control."""

    def __post_init__(self) -> None:
        for name in ("solver", "integrator", "cone"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "multiccd":
                if value is not None and not isinstance(value, bool):
                    raise ValueError("multiccd must be a bool")
                continue
            if value is None or field.name in {
                "solver",
                "integrator",
                "cone",
                "jacobian",
                "wind",
                "magnetic",
                "o_friction",
                "o_solimp",
                "o_solref",
            }:
                continue
            if field.name == "noslip_iterations":
                # Native MuJoCo uses zero to disable NoSlip post-processing.
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("noslip_iterations must be a non-negative integer")
                continue
            if field.name.endswith("iterations"):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{field.name} must be a positive integer")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{field.name} must be finite when provided")
        for name in ("wind", "magnetic"):
            value = getattr(self, name)
            if value is not None and (len(value) != 3 or not all(math.isfinite(float(item)) for item in value)):
                raise ValueError(f"{name} must be a finite 3-vector")


@dataclass(frozen=True, slots=True)
class MujocoBuildConfig:
    """Set host-model capacities, collision compilation and motion-driven bodies."""

    nconmax: int | None = None
    """Native contact-pool capacity; None lets MuJoCo-Ektro choose the default."""
    njmax: int | None = None
    """Constraint capacity per world; None lets MuJoCo-Ektro choose the default."""
    # MuJoCo-Warp's rigid USD importer uses Mesh.MAX_HULL_VERTICES (64) for
    # imported mesh collision assets unless the caller overrides it. Keep the
    # same host-model default so put_model() and Ektro receive the same convex
    # mesh graph. None leaves MuJoCo's own MjsMesh default unchanged.
    mesh_maxhullvert: int | None = 64
    """Maximum vertices in an imported convex hull; None keeps the native compiler default."""
    # When enabled, CollisionGeom.collision_group is interpreted as the
    # collision-filter bit index as well as the MuJoCo visual geom group. This
    # is opt-in because an authored collision_group of zero is otherwise just
    # the default rendering group, not a request to disable same-group
    # contacts.
    collision_filter_from_group: bool = False
    """Use authored geometry groups as collision filtering bits."""
    # Free roots driven by external poses through mocap + weld constraints.
    # These are rigid-entity paths, in the same namespace as src_paths.
    mocap_body_paths: tuple[str, ...] = ()
    """Source paths of bodies driven by prescribed poses and weld constraints."""

    def __post_init__(self) -> None:
        paths = self.mocap_body_paths
        if not isinstance(paths, tuple) or any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError("mocap_body_paths must be a tuple of non-empty body paths")
        if len(set(paths)) != len(paths):
            raise ValueError("mocap_body_paths must contain unique body paths")
        for name in ("nconmax", "njmax"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        value = self.mesh_maxhullvert
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError("mesh_maxhullvert must be a non-negative integer or None")
