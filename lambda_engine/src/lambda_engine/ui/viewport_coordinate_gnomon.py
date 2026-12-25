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

"""Pure screen-space model for the viewport coordinate gnomon."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .gizmo_screen_geometry import (
    project_world_direction_to_screen,
    project_world_to_screen,
)
from .viewport_renderer import Vec3Tuple, ViewportCamera


GnomonAxisName = Literal["x", "y", "z"]
ScreenPoint = tuple[float, float]
ColorRGB = tuple[float, float, float]

_AXIS_DATA: tuple[tuple[GnomonAxisName, ColorRGB, Vec3Tuple], ...] = (
    ("x", (0.9098, 0.2902, 0.2275), (1.0, 0.0, 0.0)),
    ("y", (0.2824, 0.7216, 0.3529), (0.0, 1.0, 0.0)),
    ("z", (0.3098, 0.5608, 0.9098), (0.0, 0.0, 1.0)),
)
_EPSILON = 1.0e-9


def _finite_scalar(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _finite_point(value: object, label: str) -> ScreenPoint:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must contain two finite scalars")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{label} must contain two finite scalars") from exc
    if len(components) != 2:
        raise ValueError(f"{label} must contain two finite scalars")
    return (
        _finite_scalar(components[0], f"{label}[0]"),
        _finite_scalar(components[1], f"{label}[1]"),
    )


def _finite_color(value: object, label: str) -> ColorRGB:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must contain three finite components")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{label} must contain three finite components") from exc
    if len(components) != 3:
        raise ValueError(f"{label} must contain three finite components")
    result = tuple(
        _finite_scalar(component, f"{label}[{index}]")
        for index, component in enumerate(components)
    )
    if any(component < 0.0 or component > 1.0 for component in result):
        raise ValueError(f"{label} components must be in [0, 1]")
    return result  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class GnomonAxis:
    name: GnomonAxisName
    color: ColorRGB
    endpoint: ScreenPoint
    visible: bool

    def __post_init__(self) -> None:
        if self.name not in {"x", "y", "z"}:
            raise ValueError(f"unsupported gnomon axis: {self.name!r}")
        _finite_color(self.color, "color")
        _finite_point(self.endpoint, "endpoint")
        if type(self.visible) is not bool:
            raise TypeError("visible must be a bool")


@dataclass(frozen=True, slots=True)
class ViewportCoordinateGnomonSnapshot:
    origin: ScreenPoint
    axes: tuple[GnomonAxis, ...]

    def __post_init__(self) -> None:
        _finite_point(self.origin, "origin")
        if len(self.axes) != 3:
            raise ValueError("axes must contain exactly three entries")
        names = tuple(axis.name for axis in self.axes)
        if names != ("x", "y", "z"):
            raise ValueError("axes must be ordered x, y, z")


class ViewportCoordinateGnomon:
    """Compute a fixed-size, camera-oriented viewport coordinate indicator."""

    def __init__(
        self,
        *,
        size_pixels: float = 15.4,
        margin_pixels: float = 14.0,
    ) -> None:
        self._size_pixels = _finite_scalar(size_pixels, "size_pixels")
        self._margin_pixels = _finite_scalar(margin_pixels, "margin_pixels")
        if self._size_pixels <= 0.0:
            raise ValueError("size_pixels must be greater than zero")
        if self._margin_pixels < 0.0:
            raise ValueError("margin_pixels must be non-negative")

    @property
    def size_pixels(self) -> float:
        return self._size_pixels

    @property
    def margin_pixels(self) -> float:
        return self._margin_pixels

    def snapshot(
        self,
        camera: ViewportCamera,
        viewport_width: int,
        viewport_height: int,
        *,
        reference_world_point: Vec3Tuple | None = None,
    ) -> ViewportCoordinateGnomonSnapshot:
        if not isinstance(camera, ViewportCamera):
            raise TypeError("camera must be a ViewportCamera")
        if (
            type(viewport_width) is not int
            or type(viewport_height) is not int
            or viewport_width <= 0
            or viewport_height <= 0
        ):
            raise ValueError("viewport dimensions must be positive integers")

        reference = (
            camera.target
            if reference_world_point is None
            else _finite_vec3(reference_world_point, "reference_world_point")
        )
        # Clip real Gizmo references, but the fallback target is a virtual
        # direction reference that can be outside the scene's near/far range.
        if reference_world_point is not None and project_world_to_screen(
            camera,
            reference,
            viewport_width,
            viewport_height,
        ) is None:
            reference = camera.target
        origin = (
            self._margin_pixels + self._size_pixels,
            float(viewport_height) - self._margin_pixels - self._size_pixels,
        )
        axes: list[GnomonAxis] = []
        for name, color, direction in _AXIS_DATA:
            screen_direction = project_world_direction_to_screen(
                camera,
                direction,
                viewport_width,
                viewport_height,
                world_origin=reference,
            )
            screen_length = math.hypot(
                screen_direction[0],
                screen_direction[1],
            )
            if screen_length <= _EPSILON:
                axes.append(GnomonAxis(name, color, origin, False))
                continue
            endpoint = (
                origin[0]
                + screen_direction[0] / screen_length * self._size_pixels,
                origin[1]
                + screen_direction[1] / screen_length * self._size_pixels,
            )
            axes.append(GnomonAxis(name, color, endpoint, True))
        return ViewportCoordinateGnomonSnapshot(origin, tuple(axes))


def _finite_vec3(value: object, label: str) -> Vec3Tuple:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must contain three finite scalars")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{label} must contain three finite scalars") from exc
    if len(components) != 3:
        raise ValueError(f"{label} must contain three finite scalars")
    return tuple(
        _finite_scalar(component, f"{label}[{index}]")
        for index, component in enumerate(components)
    )  # type: ignore[return-value]


__all__ = [
    "GnomonAxis",
    "GnomonAxisName",
    "ViewportCoordinateGnomon",
    "ViewportCoordinateGnomonSnapshot",
]
