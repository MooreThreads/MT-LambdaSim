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

"""Headless pure-data SensorComponent base class for simulation sensors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

import ektro as ek

from lambdasim.components.base import Component

Vec3Like = ek.vec3 | Sequence[float]


def _validate_sensor_name(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("sensor name must be a string")
    return value.strip()


def _validate_bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{label} must be a bool")
    return value


def _validate_non_negative_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    scalar = float(value)
    if not isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return scalar


def _validate_vec3(value: Any, label: str) -> ek.vec3:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an ek.vec3 or 3-element numeric sequence")
    try:
        length = len(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be an ek.vec3 or 3-element numeric sequence") from exc
    if length != 3:
        raise ValueError(f"{label} must have exactly 3 components")
    coords: list[float] = []
    for axis in range(3):
        item = value[axis]
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{label} components must be real numbers")
        scalar = float(item)
        if not isfinite(scalar):
            raise ValueError(f"{label} components must be finite")
        coords.append(scalar)
    return ek.vec3(coords[0], coords[1], coords[2])


def _vec3_equal(left: ek.vec3, right: ek.vec3) -> bool:
    return (
        float(left[0]) == float(right[0])
        and float(left[1]) == float(right[1])
        and float(left[2]) == float(right[2])
    )


def _vec3_to_list(value: ek.vec3) -> list[float]:
    return [float(value[0]), float(value[1]), float(value[2])]


class SensorComponent(Component):
    """Pure-data base class shared by camera, LiDAR, IMU, and other simulation sensors."""

    def __init__(
        self,
        *,
        name: str = "",
        enabled: bool = True,
        update_rate_hz: float = 0.0,
        local_position: Vec3Like = (0.0, 0.0, 0.0),
        local_rotation: Vec3Like = (0.0, 0.0, 0.0),
    ) -> None:
        """Initialize sensor component options and local mount transform."""
        super().__init__()
        self._name: str = _validate_sensor_name(name)
        self._enabled: bool = _validate_bool(enabled, "enabled")
        self._update_rate_hz: float = _validate_non_negative_float(
            update_rate_hz,
            "update_rate_hz",
        )
        self._local_position: ek.vec3 = _validate_vec3(local_position, "local_position")
        self._local_rotation: ek.vec3 = _validate_vec3(local_rotation, "local_rotation")

    @property
    def name(self) -> str:
        """Return the logical sensor name, or an empty string for default naming."""
        return self._name

    @property
    def enabled(self) -> bool:
        """Return whether this sensor is enabled."""
        return self._enabled

    @property
    def update_rate_hz(self) -> float:
        """Return the target sampling rate in Hz (0.0 means step/render driven)."""
        return self._update_rate_hz

    @property
    def local_position(self) -> ek.vec3:
        """Return the sensor mount translation [m] relative to the attached node."""
        return ek.vec3(
            float(self._local_position[0]),
            float(self._local_position[1]),
            float(self._local_position[2]),
        )

    @property
    def local_rotation(self) -> ek.vec3:
        """Return the sensor mount XYZ Euler rotation [deg] relative to the attached node."""
        return ek.vec3(
            float(self._local_rotation[0]),
            float(self._local_rotation[1]),
            float(self._local_rotation[2]),
        )

    def set_name(self, name: str) -> None:
        """Update the logical sensor name and notify listeners when changed."""
        validated = _validate_sensor_name(name)
        if validated == self._name:
            return
        self._name = validated
        self._notify_changed()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable this sensor and notify listeners when changed."""
        validated = _validate_bool(enabled, "enabled")
        if validated == self._enabled:
            return
        self._enabled = validated
        self._notify_changed()

    def set_update_rate_hz(self, update_rate_hz: float) -> None:
        """Update the sampling rate in Hz and notify listeners when changed."""
        validated = _validate_non_negative_float(update_rate_hz, "update_rate_hz")
        if validated == self._update_rate_hz:
            return
        self._update_rate_hz = validated
        self._notify_changed()

    def set_local_position(self, local_position: Vec3Like) -> None:
        """Update the local mount translation [m] and notify listeners when changed."""
        validated = _validate_vec3(local_position, "local_position")
        if _vec3_equal(validated, self._local_position):
            return
        self._local_position = validated
        self._notify_changed()

    def set_local_rotation(self, local_rotation: Vec3Like) -> None:
        """Update the local mount XYZ Euler rotation [deg] and notify listeners when changed."""
        validated = _validate_vec3(local_rotation, "local_rotation")
        if _vec3_equal(validated, self._local_rotation):
            return
        self._local_rotation = validated
        self._notify_changed()

    def set_local_pose(
        self,
        local_position: Vec3Like,
        local_rotation: Vec3Like,
    ) -> None:
        """Atomically update both local mount translation and Euler rotation."""
        pos = _validate_vec3(local_position, "local_position")
        rot = _validate_vec3(local_rotation, "local_rotation")
        if _vec3_equal(pos, self._local_position) and _vec3_equal(rot, self._local_rotation):
            return
        self._local_position = pos
        self._local_rotation = rot
        self._notify_changed()

    def resolve_local_xform(self) -> ek.mat44:
        """Return the sensor's local rigid transform relative to its mount node."""
        return ek.math.transform_from_euler(self._local_position, self._local_rotation)

    def resolve_sensor_world_xform(
        self,
        *,
        parent_world_xform: ek.mat44 | None = None,
    ) -> ek.mat44:
        """Return the sensor's world-space transform composed with its mount node."""
        parent = self.resolve_world_xform() if parent_world_xform is None else parent_world_xform
        return parent @ self.resolve_local_xform()

    def _serialize_sensor_fields(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "enabled": self._enabled,
            "update_rate_hz": self._update_rate_hz,
            "local_position": _vec3_to_list(self._local_position),
            "local_rotation": _vec3_to_list(self._local_rotation),
        }

    @staticmethod
    def _parse_sensor_fields(data: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(data, Mapping):
            raise TypeError("sensor payload data must be a mapping")
        return {
            "name": _validate_sensor_name(data.get("name", "")),
            "enabled": _validate_bool(data.get("enabled", True), "enabled"),
            "update_rate_hz": _validate_non_negative_float(
                data.get("update_rate_hz", 0.0),
                "update_rate_hz",
            ),
            "local_position": _validate_vec3(
                data.get("local_position", (0.0, 0.0, 0.0)),
                "local_position",
            ),
            "local_rotation": _validate_vec3(
                data.get("local_rotation", (0.0, 0.0, 0.0)),
                "local_rotation",
            ),
        }


__all__ = ["SensorComponent"]
