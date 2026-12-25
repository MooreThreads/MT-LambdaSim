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

"""General geometric particle sampling recipes shared by MPM and DFSPH solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from random import Random
from typing import Any

import numpy as np

from lambdasim.core.selection import AssetFilter


@dataclass(frozen=True, slots=True)
class BoxSampling:
    """Uniform axis-aligned box particle sampling recipe usable by both MPM and DFSPH."""

    lower: tuple[float, float, float]
    """Lower corner of the sampled box in world coordinates [m]."""
    upper: tuple[float, float, float]
    """Upper corner of the sampled box in world coordinates [m]."""
    spacing: float
    """Uniform particle spacing [m]."""
    density: float = 1000.0
    """Material density [kg/m^3] used to derive particle mass."""
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Initial uniform velocity [m/s]."""
    material_slot: int = 0
    """Material table slot index (used by multi-material MPM solvers)."""

    def __post_init__(self) -> None:
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("lower and upper must be 3-tuples [m]")
        if not math.isfinite(float(self.spacing)) or float(self.spacing) <= 0.0:
            raise ValueError("spacing must be a positive finite float [m]")
        if not math.isfinite(float(self.density)) or float(self.density) <= 0.0:
            raise ValueError("density must be a positive finite float [kg/m^3]")
        for i in range(3):
            if float(self.upper[i]) < float(self.lower[i]):
                raise ValueError(f"upper[{i}] must be >= lower[{i}]")

    def sample(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return ``(positions[N,3], velocities[N,3], rest_volume, mass)``."""
        dx = float(self.spacing)
        axes = []
        for i in range(3):
            lo, hi = float(self.lower[i]), float(self.upper[i])
            n = max(1, math.floor((hi - lo) / dx + 1e-6) + 1)
            axes.append(np.linspace(lo, lo + (n - 1) * dx, n, dtype=np.float32))
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        vels = np.broadcast_to(np.asarray(self.velocity, dtype=np.float32)[None, :], pts.shape).copy()
        v0 = dx**3
        mass = float(self.density) * v0
        return pts, vels, v0, mass


@dataclass(frozen=True, slots=True)
class SphereSampling:
    """Uniform grid sampling inside a sphere in world coordinates [m]."""

    center: tuple[float, float, float]
    """Sphere center [m]."""
    radius: float
    """Sphere radius [m]."""
    spacing: float
    """Uniform particle spacing [m]."""
    density: float = 1000.0
    """Material density [kg/m^3]."""
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Initial uniform velocity [m/s]."""
    material_slot: int = 0
    """Material table slot index."""

    def __post_init__(self) -> None:
        if len(self.center) != 3:
            raise ValueError("center must be a 3-tuple [m]")
        if not math.isfinite(float(self.radius)) or float(self.radius) <= 0.0:
            raise ValueError("radius must be a positive finite float [m]")
        if not math.isfinite(float(self.spacing)) or float(self.spacing) <= 0.0:
            raise ValueError("spacing must be a positive finite float [m]")
        if not math.isfinite(float(self.density)) or float(self.density) <= 0.0:
            raise ValueError("density must be a positive finite float [kg/m^3]")

    def sample(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return ``(positions[N,3], velocities[N,3], rest_volume, mass)``."""
        dx = float(self.spacing)
        r = float(self.radius)
        c = np.asarray(self.center, dtype=np.float32)
        n = max(1, math.floor(2.0 * r / dx + 1e-6) + 1)
        lin = np.linspace(-r, r, n, dtype=np.float32)
        grid = np.stack(np.meshgrid(lin, lin, lin, indexing="ij"), axis=-1).reshape(-1, 3)
        mask = np.sum(grid * grid, axis=-1) <= (r * r + 1e-12)
        pts = grid[mask] + c[None, :]
        if pts.shape[0] == 0:
            pts = c[None, :].copy()
        vels = np.broadcast_to(np.asarray(self.velocity, dtype=np.float32)[None, :], pts.shape).copy()
        v0 = dx**3
        return pts, vels, v0, float(self.density) * v0


@dataclass(frozen=True, slots=True)
class CylinderSampling:
    """Uniform grid sampling inside a Z-aligned cylinder in world coordinates [m]."""

    center: tuple[float, float, float]
    """Cylinder center [m]."""
    radius: float
    """Cylinder radius [m]."""
    height: float
    """Cylinder height along Z [m]."""
    spacing: float
    """Uniform particle spacing [m]."""
    density: float = 1000.0
    """Material density [kg/m^3]."""
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Initial uniform velocity [m/s]."""
    material_slot: int = 0
    """Material table slot index."""

    def __post_init__(self) -> None:
        if len(self.center) != 3:
            raise ValueError("center must be a 3-tuple [m]")
        if not math.isfinite(float(self.radius)) or float(self.radius) <= 0.0:
            raise ValueError("radius must be a positive finite float [m]")
        if not math.isfinite(float(self.height)) or float(self.height) <= 0.0:
            raise ValueError("height must be a positive finite float [m]")
        if not math.isfinite(float(self.spacing)) or float(self.spacing) <= 0.0:
            raise ValueError("spacing must be a positive finite float [m]")
        if not math.isfinite(float(self.density)) or float(self.density) <= 0.0:
            raise ValueError("density must be a positive finite float [kg/m^3]")

    def sample(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return ``(positions[N,3], velocities[N,3], rest_volume, mass)``."""
        dx = float(self.spacing)
        r = float(self.radius)
        h = float(self.height)
        c = np.asarray(self.center, dtype=np.float32)
        nxy = max(1, math.floor(2.0 * r / dx + 1e-6) + 1)
        nz = max(1, math.floor(h / dx + 1e-6) + 1)
        xy = np.linspace(-r, r, nxy, dtype=np.float32)
        z = np.linspace(-0.5 * h, 0.5 * h, nz, dtype=np.float32)
        grid = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
        mask = (grid[:, 0] ** 2 + grid[:, 1] ** 2) <= (r * r + 1e-12)
        pts = grid[mask] + c[None, :]
        if pts.shape[0] == 0:
            pts = c[None, :].copy()
        vels = np.broadcast_to(np.asarray(self.velocity, dtype=np.float32)[None, :], pts.shape).copy()
        v0 = dx**3
        return pts, vels, v0, float(self.density) * v0


@dataclass(frozen=True, slots=True, kw_only=True)
class HeapSampling:
    """Seed overlapping paraboloid heaps on one shared horizontal lattice."""

    heaps: tuple[tuple[float, float, float, float, float], ...]
    """(center_x, center_y, radius_x, radius_y, peak height) per heap, in lattice spacings."""
    spacing: float
    """Lattice spacing [m]."""
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World XY origin and floor elevation [m]."""
    jitter: float = 0.12
    """Maximum displacement as a fraction of spacing, less than half a cell."""
    seed: int = 0
    """Random seed for heap placement jitter."""
    density: float = 1000.0
    """Particle mass density [kg/m^3]."""
    material_slot: int = 0
    """Material slot index assigned to sampled particles."""

    def __post_init__(self):
        if not math.isfinite(self.spacing) or self.spacing <= 0 or not math.isfinite(self.density) or self.density <= 0:
            raise ValueError("heap spacing and density must be positive and finite")
        if not 0 <= self.jitter < 0.5:
            raise ValueError("heap jitter must lie in [0, 0.5)")
        if type(self.seed) is not int or type(self.material_slot) is not int or self.material_slot < 0:
            raise ValueError("heap seed must be an integer and material_slot a nonnegative integer")
        heaps = tuple(tuple(h) for h in self.heaps)
        if not heaps or any(len(h) != 5 or not all(map(math.isfinite, h)) or min(h[2:]) <= 0 for h in heaps):
            raise ValueError("heaps require finite centers and positive finite radii and heights")
        if len(self.origin) != 3 or not all(map(math.isfinite, self.origin)):
            raise ValueError("heap origin requires three finite world coordinates")
        object.__setattr__(self, "heaps", heaps)
        object.__setattr__(self, "origin", tuple(self.origin))

    def sample(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return positions, zero velocities, uniform rest volume and mass."""
        rng = Random(self.seed)
        heights = {}
        for x, y, rx, ry, peak in self.heaps:
            for i in range(math.ceil(x - rx), math.floor(x + rx) + 1):
                for j in range(math.ceil(y - ry), math.floor(y + ry) + 1):
                    height = peak * (1 - ((i - x) / rx) ** 2 - ((j - y) / ry) ** 2)
                    if height > heights.get((i, j), 0):
                        heights[i, j] = height
        points = []
        for (i, j), h in sorted(heights.items()):
            # Randomize the fractional top cell; all layers beneath it remain occupied.
            for k in range(math.floor(h + rng.random())):
                points.append(
                    tuple(
                        o + (c + rng.uniform(-self.jitter, self.jitter)) * self.spacing
                        for o, c in zip(self.origin, (i, j, k + 0.5), strict=True)
                    )
                )
        if not points:
            raise ValueError("heap sampling produced no occupied cells; increase heap dimensions")
        pts = np.asarray(points, dtype=np.float32)
        volume = self.spacing**3
        return pts, np.zeros_like(pts), volume, self.density * volume


@dataclass(frozen=True, slots=True)
class VolumeSampling:
    """Declarative container-interior sampling recipe for fluid/granular initialization."""

    container: Any
    """Owning ``RigidEntity`` handle containing the interior cavity mesh."""
    filter: AssetFilter | None = None
    """Optional ``AssetFilter`` selecting the interior volume prim."""
    volume: float | None = None
    """Target fill volume [m^3] (optional; fills full cavity if omitted)."""
    wall_clearance: float = 0.0
    """Minimum clearance from cavity walls [m]."""
    volume_tolerance: float | None = None
    """Optional tolerance [m^3] on realized volume ``N * spacing^3``."""
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Initial uniform velocity [m/s]."""
