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

"""Read standalone procedural volume materials for the native path tracer."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from lambdasim.rendering.types import PBRMaterial

__all__ = ["FoamMaterial"]


@dataclass(kw_only=True)
class FoamMaterial(PBRMaterial):
    """Describe a scattering medium bounded by an oriented triangle mesh."""

    foam_extinction: float
    """Maximum extinction coefficient [1/m]."""
    foam_scale: float
    """Spatial frequency of the procedural pore field."""
    foam_albedo: tuple[float, float, float]
    """Linear RGB scattering albedo."""
    foam_reflection: float
    """Boundary reflectivity."""
    foam_bump: float
    """Boundary bump strength."""
    foam_phase: float
    """Fourth coordinate of the pore field."""
    foam_coordinates: tuple[tuple[float, ...], ...]
    """Three float4 rows mapping world positions into field coordinates."""

    def __post_init__(self) -> None:
        if not isfinite(self.foam_extinction) or self.foam_extinction < 0:
            raise ValueError("foam_extinction must be finite and nonnegative")
        if not isfinite(self.foam_scale) or self.foam_scale <= 0:
            raise ValueError("foam_scale must be positive and finite")
        if (
            not 0 <= self.foam_reflection <= 1
            or not isfinite(self.foam_bump)
            or self.foam_bump < 0
            or not isfinite(self.foam_phase)
        ):
            raise ValueError("invalid foam_reflection, foam_bump or foam_phase")
        if len(self.foam_albedo) != 3 or not all(0 <= v <= 1 for v in self.foam_albedo):
            raise ValueError("foam_albedo requires three linear RGB values in [0, 1]")
        if len(self.foam_coordinates) != 3 or any(
            len(row) != 4 or not all(map(isfinite, row)) for row in self.foam_coordinates
        ):
            raise ValueError("foam_coordinates requires three finite float4 rows")

    @classmethod
    def from_usd(cls, path: str | Path) -> FoamMaterial:
        """Read a default-prim material with a constant PreviewSurface and authored foam attributes."""
        # Plain material rendering does not need to initialize the USD plugins.
        from pxr import Usd, UsdShade

        stage = Usd.Stage.Open(str(path))
        prim = stage.GetDefaultPrim()
        if not prim or not prim.IsA(UsdShade.Material):
            raise ValueError(f"{path}: expected a default Material prim")
        material = UsdShade.Material(prim)
        shader, _, _ = material.ComputeSurfaceSource()
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            raise ValueError(f"{path}: expected a connected UsdPreviewSurface")

        def constant(name):
            socket = shader.GetInput(name)
            if not socket or socket.HasConnectedSource() or socket.Get() is None:
                raise ValueError(f"{path}: expected a constant PreviewSurface input {name}")
            value = socket.Get()
            if name == "diffuseColor":
                if str(socket.GetTypeName()) not in ("color3f", "float3") or not all(map(isfinite, value)):
                    raise ValueError(f"{path}: expected finite RGB {name}")
                return tuple(value)
            if str(socket.GetTypeName()) != "float" or not 0 <= value <= 1:
                raise ValueError(f"{path}: expected {name} in [0, 1]")
            return value

        def foam(name, types=("float",)):
            attr = prim.GetAttribute(f"pathTracer:foam:{name}")
            if not attr or not attr.HasAuthoredValue() or attr.Get() is None:
                raise ValueError(f"{path}: missing pathTracer:foam:{name}")
            if str(attr.GetTypeName()) not in types:
                raise ValueError(f"{path}: pathTracer:foam:{name} expects {types}, got {attr.GetTypeName()}")
            return attr.Get()

        return cls(
            albedo=constant("diffuseColor"),
            roughness=constant("roughness"),
            metalness=constant("metallic"),
            opacity=constant("opacity"),
            foam_extinction=foam("extinction"),
            foam_scale=foam("scale"),
            foam_albedo=tuple(foam("albedo", ("color3f", "float3"))),
            foam_reflection=foam("reflection"),
            foam_bump=foam("bump"),
            foam_phase=foam("phase"),
            foam_coordinates=tuple(map(tuple, foam("coordinates", ("float4[]",)))),
        )
