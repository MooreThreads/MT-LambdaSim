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

"""Optical RGB / Depth / Segmentation CameraSensorComponent built on SensorComponent."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING, Any

import ektro as ek

from lambdasim.components.registry import component
from lambdasim.components.sensor import (
    SensorComponent,
    Vec3Like,
    _validate_bool,
)

if TYPE_CHECKING:
    from lambdasim.rendering.source import CameraSpec

_SCHEMA_VERSION = 1
_DEFAULT_SENSOR_HEIGHT_MM = 24.0
_EPSILON = 1.0e-12


def _validate_positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    scalar = float(value)
    if not isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return scalar


def _validate_fov_y(value: Any) -> float:
    scalar = _validate_positive_float(value, "fov_y")
    if scalar >= 180.0:
        raise ValueError("fov_y must be strictly less than 180 degrees")
    return scalar


def _validate_positive_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an int")
    if value < 1:
        raise ValueError(f"{label} must be >= 1")
    return value


def _validate_clip_range(near: Any, far: Any) -> tuple[float, float]:
    near_val = _validate_positive_float(near, "near")
    far_val = _validate_positive_float(far, "far")
    if far_val <= near_val:
        raise ValueError("far must be strictly greater than near")
    return near_val, far_val


def _camera_pose_vectors_from_mat44(
    world: ek.mat44,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Extract (position, target, up) tuples from a world-space camera transform using ektro math."""
    pos = ek.vec3(float(world[0, 3]), float(world[1, 3]), float(world[2, 3]))
    raw_forward = ek.vec3(-float(world[0, 2]), -float(world[1, 2]), -float(world[2, 2]))
    raw_up = ek.vec3(float(world[0, 1]), float(world[1, 1]), float(world[2, 1]))
    forward_len = float(ek.math.length(raw_forward))
    forward = raw_forward * (1.0 / forward_len) if forward_len > _EPSILON else ek.vec3(0.0, 0.0, -1.0)
    up_len = float(ek.math.length(raw_up))
    up = raw_up * (1.0 / up_len) if up_len > _EPSILON else ek.vec3(0.0, 1.0, 0.0)
    target = pos + forward
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(target[0]), float(target[1]), float(target[2])),
        (float(up[0]), float(up[1]), float(up[2])),
    )


@component(
    type_id="lambdasim.camera_sensor",
    allow_multiple=True,
    allowed_targets=("scene", "entity", "node"),
)
class CameraSensorComponent(SensorComponent):
    """Pinhole optical camera sensor supporting RGB and optional Depth / Segmentation channels."""

    def __init__(
        self,
        *,
        name: str = "",
        enabled: bool = True,
        update_rate_hz: float = 0.0,
        local_position: Vec3Like = (0.0, 0.0, 0.0),
        local_rotation: Vec3Like = (0.0, 0.0, 0.0),
        fov_y: float = 60.0,
        near: float = 0.1,
        far: float = 100.0,
        width: int = 640,
        height: int = 480,
        enable_rgb: bool = True,
        enable_depth: bool = False,
        enable_segmentation: bool = False,
    ) -> None:
        """Initialize camera sensor options and optical parameters."""
        super().__init__(
            name=name,
            enabled=enabled,
            update_rate_hz=update_rate_hz,
            local_position=local_position,
            local_rotation=local_rotation,
        )
        self._fov_y: float = _validate_fov_y(fov_y)
        self._near, self._far = _validate_clip_range(near, far)
        self._width: int = _validate_positive_int(width, "width")
        self._height: int = _validate_positive_int(height, "height")
        self._enable_rgb: bool = _validate_bool(enable_rgb, "enable_rgb")
        self._enable_depth: bool = _validate_bool(enable_depth, "enable_depth")
        self._enable_segmentation: bool = _validate_bool(
            enable_segmentation,
            "enable_segmentation",
        )

    @property
    def fov_y(self) -> float:
        """Return the vertical field of view in degrees."""
        return self._fov_y

    @property
    def near(self) -> float:
        """Return the near clipping distance in meters."""
        return self._near

    @property
    def far(self) -> float:
        """Return the far clipping distance in meters."""
        return self._far

    @property
    def width(self) -> int:
        """Return the output image width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Return the output image height in pixels."""
        return self._height

    @property
    def enable_rgb(self) -> bool:
        """Return whether the RGB color output channel is enabled."""
        return self._enable_rgb

    @property
    def enable_depth(self) -> bool:
        """Return whether the depth output channel is enabled."""
        return self._enable_depth

    @property
    def enable_segmentation(self) -> bool:
        """Return whether the segmentation output channel is enabled."""
        return self._enable_segmentation

    def focal_length_mm(self, *, sensor_height_mm: float = _DEFAULT_SENSOR_HEIGHT_MM) -> float:
        """Compute the equivalent focal length [mm] for a given sensor height [mm]."""
        sensor_h = _validate_positive_float(sensor_height_mm, "sensor_height_mm")
        half_rad = ek.math.radians(self._fov_y) * 0.5
        return float(sensor_h / (2.0 * ek.math.tan(half_rad)))

    def set_focal_length_mm(
        self,
        focal_length: float,
        *,
        sensor_height_mm: float = _DEFAULT_SENSOR_HEIGHT_MM,
    ) -> None:
        """Set vertical FOV from an equivalent focal length [mm] and sensor height [mm]."""
        focal = _validate_positive_float(focal_length, "focal_length")
        sensor_h = _validate_positive_float(sensor_height_mm, "sensor_height_mm")
        fov_y = float(ek.math.degrees(2.0 * ek.math.atan(sensor_h / (2.0 * focal))))
        self.set_fov_y(fov_y)

    def set_fov_y(self, fov_y: float) -> None:
        """Update vertical field of view [deg] and notify listeners when changed."""
        validated = _validate_fov_y(fov_y)
        if validated == self._fov_y:
            return
        self._fov_y = validated
        self._notify_changed()

    def set_near(self, near: float) -> None:
        """Update near clipping distance [m] and notify listeners when changed."""
        near_val, _ = _validate_clip_range(near, self._far)
        if near_val == self._near:
            return
        self._near = near_val
        self._notify_changed()

    def set_far(self, far: float) -> None:
        """Update far clipping distance [m] and notify listeners when changed."""
        _, far_val = _validate_clip_range(self._near, far)
        if far_val == self._far:
            return
        self._far = far_val
        self._notify_changed()

    def set_clip_range(self, near: float, far: float) -> None:
        """Atomically update both near and far clipping distances [m]."""
        near_val, far_val = _validate_clip_range(near, far)
        if near_val == self._near and far_val == self._far:
            return
        self._near = near_val
        self._far = far_val
        self._notify_changed()

    def set_width(self, width: int) -> None:
        """Update output image width [px] and notify listeners when changed."""
        validated = _validate_positive_int(width, "width")
        if validated == self._width:
            return
        self._width = validated
        self._notify_changed()

    def set_height(self, height: int) -> None:
        """Update output image height [px] and notify listeners when changed."""
        validated = _validate_positive_int(height, "height")
        if validated == self._height:
            return
        self._height = validated
        self._notify_changed()

    def set_enable_rgb(self, enabled: bool) -> None:
        """Toggle RGB channel output and notify listeners when changed."""
        validated = _validate_bool(enabled, "enable_rgb")
        if validated == self._enable_rgb:
            return
        self._enable_rgb = validated
        self._notify_changed()

    def set_enable_depth(self, enabled: bool) -> None:
        """Toggle Depth channel output and notify listeners when changed."""
        validated = _validate_bool(enabled, "enable_depth")
        if validated == self._enable_depth:
            return
        self._enable_depth = validated
        self._notify_changed()

    def set_enable_segmentation(self, enabled: bool) -> None:
        """Toggle Segmentation channel output and notify listeners when changed."""
        validated = _validate_bool(enabled, "enable_segmentation")
        if validated == self._enable_segmentation:
            return
        self._enable_segmentation = validated
        self._notify_changed()

    def to_camera_spec(self, *, name: str | None = None) -> CameraSpec:
        """Project this sensor into a rendering CameraSpec using its current pose."""
        from lambdasim.rendering.source import CameraSpec
        from lambdasim.rendering.types import Camera

        spec_name = self._name if name is None else name.strip()
        if not spec_name:
            spec_name = "camera_sensor"
        world = self.resolve_sensor_world_xform() if self.attached else self.resolve_local_xform()
        pos, target, up = _camera_pose_vectors_from_mat44(world)
        camera = Camera(
            pos=pos,
            lookat=target,
            up=up,
            vfov=self._fov_y,
            focal_length=self.focal_length_mm(),
            near=self._near,
            far=self._far,
        )
        follow = None if self.entity is None else self.entity.name
        return CameraSpec(
            name=spec_name,
            pose=camera,
            width=self._width,
            height=self._height,
            follow_entity=follow,
        )

    def clone(self) -> CameraSensorComponent:
        """Return an unattached deep copy of this CameraSensorComponent."""
        return CameraSensorComponent(
            name=self._name,
            enabled=self._enabled,
            update_rate_hz=self._update_rate_hz,
            local_position=self.local_position,
            local_rotation=self.local_rotation,
            fov_y=self._fov_y,
            near=self._near,
            far=self._far,
            width=self._width,
            height=self._height,
            enable_rgb=self._enable_rgb,
            enable_depth=self._enable_depth,
            enable_segmentation=self._enable_segmentation,
        )

    def on_serialization(self) -> dict[str, Any]:
        """Serialize into the versioned lambdasim.camera_sensor JSON dictionary."""
        data = self._serialize_sensor_fields()
        data.update(
            {
                "fov_y": self._fov_y,
                "near": self._near,
                "far": self._far,
                "width": self._width,
                "height": self._height,
                "enable_rgb": self._enable_rgb,
                "enable_depth": self._enable_depth,
                "enable_segmentation": self._enable_segmentation,
            },
        )
        return {"version": _SCHEMA_VERSION, "data": data}

    @classmethod
    def on_deserialization(
        cls,
        payload: Mapping[str, Any],
    ) -> CameraSensorComponent:
        """Construct an unattached CameraSensorComponent from a decoded USD payload."""
        if not isinstance(payload, Mapping):
            raise TypeError("CameraSensorComponent payload must be a mapping")
        version = payload.get("version")
        if version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported CameraSensorComponent schema version: {version!r}")
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise TypeError("CameraSensorComponent payload data must be a mapping")
        base_fields = cls._parse_sensor_fields(data)
        return cls(
            **base_fields,
            fov_y=data.get("fov_y", 60.0),
            near=data.get("near", 0.1),
            far=data.get("far", 100.0),
            width=data.get("width", 640),
            height=data.get("height", 480),
            enable_rgb=data.get("enable_rgb", True),
            enable_depth=data.get("enable_depth", False),
            enable_segmentation=data.get("enable_segmentation", False),
        )


__all__ = ["CameraSensorComponent"]
