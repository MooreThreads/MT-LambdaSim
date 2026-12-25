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

"""Configuration and particle source recipes for the v0.7 ACE MPM-Lite solver."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, Literal

import numpy as np


def _lame_wave_speed(youngs_modulus: float, poissons_ratio: float, density: float) -> tuple[float, float, float]:
    E = float(youngs_modulus)
    nu = float(poissons_ratio)
    rho = float(density)
    if E <= 0.0 or not (-1.0 < nu < 0.5) or rho <= 0.0:
        raise ValueError("material requires E > 0, -1 < nu < 0.5, density > 0")
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    c_p = math.sqrt((lam + 2.0 * mu) / rho) * 1.1
    return mu, lam, c_p


def elastic_material(*, youngs_modulus: float, poissons_ratio: float, density: float = 1000.0) -> Any:
    """Construct an ACE elastic ``SolidMaterialSpec`` from ``(E, nu, density)``."""
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    mu, lam, c_p = _lame_wave_speed(youngs_modulus, poissons_ratio, density)
    return SolidMaterialSpec(model_kind=1, mu=mu, lam=lam, wave_speed_bound=c_p)


def von_mises_material(
    *,
    youngs_modulus: float,
    poissons_ratio: float,
    yield_stress: float,
    density: float = 1000.0,
) -> Any:
    """Construct an ACE von Mises elasto-plastic ``SolidMaterialSpec``."""
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    mu, lam, c_p = _lame_wave_speed(youngs_modulus, poissons_ratio, density)
    return SolidMaterialSpec(model_kind=2, mu=mu, lam=lam, wave_speed_bound=c_p, yield_stress=float(yield_stress))


def sand_material(
    *,
    youngs_modulus: float,
    poissons_ratio: float,
    friction_angle_deg: float = 30.0,
    density: float = 1000.0,
) -> Any:
    """Construct an ACE Drucker-Prager sand ``SolidMaterialSpec``."""
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    mu, lam, c_p = _lame_wave_speed(youngs_modulus, poissons_ratio, density)
    return SolidMaterialSpec(
        model_kind=3, mu=mu, lam=lam, wave_speed_bound=c_p, friction_angle_deg=float(friction_angle_deg)
    )


def nacc_material(
    *,
    youngs_modulus: float,
    poissons_ratio: float,
    nacc_M: float = 1.2,
    nacc_beta: float = 0.3,
    nacc_xi: float = 0.5,
    density: float = 1000.0,
) -> Any:
    """Construct an ACE Non-Associative Cam-Clay (NACC) ``SolidMaterialSpec``."""
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    mu, lam, c_p = _lame_wave_speed(youngs_modulus, poissons_ratio, density)
    return SolidMaterialSpec(
        model_kind=4,
        mu=mu,
        lam=lam,
        wave_speed_bound=c_p,
        nacc_M=float(nacc_M),
        nacc_beta=float(nacc_beta),
        nacc_xi=float(nacc_xi),
    )


def snow_material(
    *,
    youngs_modulus: float,
    poissons_ratio: float,
    hardening: float = 10.0,
    theta_c: float = 2.5e-2,
    theta_s: float = 7.5e-3,
    density: float = 1000.0,
) -> Any:
    """Construct an ACE snow ``SolidMaterialSpec``."""
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    mu, lam, c_p = _lame_wave_speed(youngs_modulus, poissons_ratio, density)
    return SolidMaterialSpec(
        model_kind=5,
        mu=mu,
        lam=lam,
        wave_speed_bound=c_p,
        snow_hardening=float(hardening),
        snow_theta_c=float(theta_c),
        snow_theta_s=float(theta_s),
    )


def foam_material(
    *,
    youngs_modulus: float,
    poissons_ratio: float,
    power: float = 2.0,
    viscosity: float = 5.0,
    density: float = 1000.0,
) -> Any:
    """Construct an ACE visco-plastic foam ``SolidMaterialSpec``."""
    from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec

    mu, lam, c_p = _lame_wave_speed(youngs_modulus, poissons_ratio, density)
    return SolidMaterialSpec(
        model_kind=6,
        mu=mu,
        lam=lam,
        wave_speed_bound=c_p,
        foam_power=float(power),
        foam_viscosity=float(viscosity),
    )


@dataclass(frozen=True, slots=True)
class SolidParticleSource:
    """Initial particle state for one solid entity owned by ``MPMLiteSolver``.

    Arrays may be supplied per-environment (shape ``(W, C_e, ...)``) or shared across all
    environments (shape ``(C_e, ...)``).
    """

    positions: Any
    """Initial particle positions in world coordinates [m]."""
    rest_volumes: Any
    """Initial particle reference volumes V0 [m^3] (scalar or per-particle array)."""
    masses: Any
    """Particle masses [kg] (scalar or per-particle array)."""
    velocities: Any | None = None
    """Optional initial particle velocities [m/s]; defaults to zero."""
    material_slots: Any = 0
    """Material table slot index (scalar int or per-particle int32 array)."""
    active: Any | None = None
    """Optional initial per-slot active flags (0/1); defaults to all 1."""

    @classmethod
    def from_extruded_polygon(
        cls,
        contours: Sequence[Sequence[tuple[float, float]]],
        *,
        depth: float,
        unit: float,
        pitch: float,
        offset: tuple[float, float, float],
        material_slot: int = 0,
        density: float = 1000.0,
    ) -> SolidParticleSource:
        """Fill an extruded XZ polygon with cell-centred particles of equal rest volume.

        Args:
            contours: Simple exterior ring followed by disjoint interior holes, in drawing units.
            depth: Extrusion along Y in drawing units, centered on zero.
            unit: Metres per drawing unit.
            pitch: Maximum grid spacing [m].
            offset: World translation [m] applied after scaling the drawing.
            material_slot: Solid material table index.
            density: Mass per unit volume [kg/m^3].
        """
        if not contours or not all(math.isfinite(v) and v > 0 for v in (depth, unit, pitch, density)):
            raise ValueError("polygon requires contours and positive finite depth, unit, pitch and density")
        if (
            len(offset) != 3
            or not all(map(math.isfinite, offset))
            or type(material_slot) is not int
            or material_slot < 0
        ):
            raise ValueError("polygon requires a finite 3D offset and nonnegative integer material_slot")
        rings = tuple(np.asarray(ring, dtype=np.float64) for ring in contours)
        if any(r.ndim != 2 or r.shape[1] != 2 or len(r) < 3 or not np.isfinite(r).all() for r in rings):
            raise ValueError("each polygon contour requires at least three finite XZ vertices")
        xmin, zmin = rings[0].min(axis=0)
        width, height = np.ptp(rings[0], axis=0)
        axes = []
        for length, lo in ((width, xmin), (depth, -depth / 2), (height, zmin)):
            n = max(1, math.ceil(length * unit / pitch))
            axes.append((np.arange(n) + 0.5) * length / n + lo)
        x, y, z = np.meshgrid(*axes, indexing="ij")
        inside = np.zeros(x.shape, dtype=bool)
        area = 0.0
        for i, ring in enumerate(contours):
            edges = tuple(pairwise((*ring, ring[0])))
            twice_area = sum(x0 * z1 - x1 * z0 for (x0, z0), (x1, z1) in edges)
            for (x0, z0), (x1, z1) in edges:
                if z0 != z1:
                    inside ^= ((z0 > z) != (z1 > z)) & (x < x0 + (z - z0) * (x1 - x0) / (z1 - z0))
            area += (1 if i == 0 else -1) * abs(twice_area) / 2
        if area <= 0 or not inside.any():
            raise ValueError("polygon has no sampled interior; check contours and pitch")
        points = (unit * np.column_stack((x[inside], y[inside], z[inside]))).astype(np.float32)
        points += np.asarray(offset, dtype=np.float32)
        volume = float(area * depth * unit**3 / len(points))
        return cls(positions=points, rest_volumes=volume, masses=volume * density, material_slots=material_slot)


@dataclass(frozen=True, slots=True)
class MPMLiteConfig:
    """Solver-owned configuration for ACE explicit solid MPM-Lite."""

    grid_spacing: float
    """Uniform grid cell spacing [m]."""
    grid_resolution: tuple[int, int, int] | None = None
    """Optional cell resolution ``(nx, ny, nz)``; auto-derived from particle bounds if omitted."""
    grid_origin: tuple[float, float, float] | None = None
    """Optional lower-corner world origin [m]; auto-derived from particle bounds if omitted."""
    materials: Sequence[Any] = field(default_factory=tuple)
    """Sequence of ACE ``SolidMaterialParams`` rows shared across the group."""
    max_substep_dt: float = 2.5e-5
    """Maximum explicit substep duration [s]."""
    max_substeps: int = 64
    """Maximum substeps allowed per outer coupling tick."""
    max_blocks_per_group: int | None = None
    """Optional sparse block quota Q per environment."""
    reorder_interval: int = 0
    """Periodic spatial-material reorder interval in frames (0 disables reorder)."""
    enable_reset: bool = True
    """Retain initial particle/material snapshot for masked episode reset."""
    execution: Literal["eager", "graph"] = "eager"
    """ACE execution mode for grouped MPM-Lite."""
    boundary_mode: int = 0
    """Default rigid boundary projection mode (0=slip, 1=sticky, 2=separate)."""
    boundary_friction: float = 0.0
    """Default Coulomb friction coefficient for rigid boundary contacts."""
    boundary_thickness: float = 0.0
    """Default rigid boundary activation band thickness [m]."""
    sdf_voxel_size: float | None = None
    """Voxel size [m] for baking rigid boundary SDFs; defaults to ``grid_spacing``."""
    sdf_padding: float = 0.01
    """Padding [m] around rigid boundary mesh AABB when baking local SDFs."""
