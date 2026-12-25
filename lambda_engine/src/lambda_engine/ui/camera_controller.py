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

"""Qt-independent camera interaction state for the LambdaEngine viewport."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .gizmo_screen_geometry import (
    project_world_to_screen as _project_world_to_screen,
    world_length_for_screen_pixels as _world_length_for_screen_pixels,
)
from .viewport_renderer import ViewportCamera


Vec3 = tuple[float, float, float]

_ORBIT_RADIANS_PER_PIXEL = 0.01
_ZOOM_SPEED = 0.16
_MIN_CAMERA_DISTANCE = 0.01
_MAX_CAMERA_DISTANCE = 1.0e6
_FRAME_FIT_MARGIN = 1.10
_FRAME_NEAR_MARGIN = 1.05
_EPSILON = 1.0e-12


@dataclass(frozen=True)
class _CameraSnapshot:
    position: Vec3
    target: Vec3
    up: Vec3
    fov_y_degrees: float
    near: float
    far: float


class ViewportCameraController:
    """Own camera interaction state while borrowing a :class:`ViewportCamera`."""

    def __init__(self, camera: ViewportCamera) -> None:
        if not isinstance(camera, ViewportCamera):
            raise TypeError("ViewportCameraController expects a ViewportCamera")
        self._camera = camera
        self._validate_camera_geometry()
        self._yaw, self._pitch = _orbit_angles(
            self._camera.position,
            self._camera.target,
            self._camera.up,
        )
        self._distance = _distance(self._camera.position, self._camera.target)
        self._scene_radius: float | None = None
        self._home_camera = _snapshot_camera(self._camera)
        self._home_scene_radius: float | None = None
        self._focus_pivot: Vec3 | None = None
        self._orbit_pivot: Vec3 | None = None
        self._world_up = _normalize(self._camera.up, "camera up")

    @property
    def focus_pivot(self) -> Vec3 | None:
        return self._focus_pivot

    @property
    def orbit_pivot(self) -> Vec3 | None:
        return self._orbit_pivot

    def sync_from_camera(self) -> None:
        """Re-read orbit coordinates after an external camera mutation."""

        self._validate_camera_geometry()
        self._yaw, self._pitch = _orbit_angles(
            self._camera.position,
            self._camera.target,
            self._camera.up,
        )
        self._distance = _distance(
            self._camera.position,
            self._camera.target,
        )

    def frame_bounds(
        self,
        bounds_min: Vec3,
        bounds_max: Vec3,
        *,
        viewport_aspect: float = 1.0,
    ) -> None:
        lower = _finite_vec3(bounds_min, "bounds_min")
        upper = _finite_vec3(bounds_max, "bounds_max")
        if any(lower[index] > upper[index] for index in range(3)):
            raise ValueError("bounds_min must not exceed bounds_max")
        aspect = _finite_scalar(viewport_aspect, "viewport_aspect")
        if aspect <= 0.0:
            raise ValueError("viewport_aspect must be positive")

        target = tuple(
            (lower[axis] + upper[axis]) * 0.5
            for axis in range(3)
        )
        corners = _aabb_corners(lower, upper)
        view_direction, camera_right, camera_up = _camera_basis(
            self._camera.position,
            self._camera.target,
            self._camera.up,
        )
        distance = _frame_fit_distance(
            corners,
            target,
            view_direction,
            camera_right,
            camera_up,
            self._camera.fov_y_degrees,
            self._camera.near,
            aspect,
        )
        radius = max(_distance(corner, target) for corner in corners)
        self._scene_radius = max(radius, _EPSILON)
        distance = self._clamp_distance(distance)

        self._camera.target = target
        self._camera.position = _add(
            target,
            _scale(view_direction, -distance),
        )
        self._focus_pivot = target
        self._orbit_pivot = None
        self.sync_from_camera()
        self._home_camera = _snapshot_camera(self._camera)
        self._home_scene_radius = self._scene_radius

    def frame_empty(self) -> None:
        """Restore the documented default camera for an empty viewport."""

        self._camera.position = (3.0, -3.0, 2.5)
        self._camera.target = (0.0, 0.0, 0.0)
        self._camera.up = (0.0, 0.0, 1.0)
        self._world_up = (0.0, 0.0, 1.0)
        self._scene_radius = None
        self._focus_pivot = None
        self._orbit_pivot = None
        self.sync_from_camera()
        self._home_camera = _snapshot_camera(self._camera)
        self._home_scene_radius = None

    def resolve_pivot(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
        depth_world_point: Vec3 | None = None,
    ) -> Vec3:
        _validate_viewport_size(viewport_width, viewport_height)
        _finite_scalar(screen_x, "screen_x")
        _finite_scalar(screen_y, "screen_y")
        if depth_world_point is not None:
            return _finite_vec3(depth_world_point, "depth_world_point")

        ray_origin, ray_direction = self._screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        plane_point = (
            self._focus_pivot
            if self._focus_pivot is not None
            else self._camera.target
        )
        forward = _normalize(
            _sub(self._camera.target, self._camera.position),
            "camera forward",
        )
        denominator = _dot(ray_direction, forward)
        if abs(denominator) <= 1.0e-8:
            return plane_point

        distance = _dot(_sub(plane_point, ray_origin), forward) / denominator
        if distance < 0.0:
            return plane_point
        return _add(ray_origin, _scale(ray_direction, distance))

    def screen_ray(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> tuple[Vec3, Vec3]:
        """根据 Qt 屏幕坐标生成世界空间屏幕射线。"""

        _validate_viewport_size(viewport_width, viewport_height)
        _finite_scalar(screen_x, "screen_x")
        _finite_scalar(screen_y, "screen_y")
        return self._screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )

    def project_world_to_screen(
        self,
        point: Vec3,
        viewport_width: int,
        viewport_height: int,
    ) -> tuple[float, float] | None:
        """把世界空间点投影到 Qt 左上角原点的屏幕坐标。"""

        return _project_world_to_screen(
            self._camera,
            point,
            viewport_width,
            viewport_height,
        )

    def world_length_for_screen_pixels(
        self,
        world_point: Vec3,
        viewport_height: int,
        length_pixels: float,
    ) -> float | None:
        """换算指定世界点深度处的 Qt 逻辑像素长度。"""

        return _world_length_for_screen_pixels(
            self._camera,
            world_point,
            viewport_height,
            length_pixels,
        )

    def begin_orbit(self, pivot: Vec3 | None) -> None:
        if pivot is None:
            self._orbit_pivot = None
            return
        resolved = _finite_vec3(pivot, "orbit pivot")
        self._orbit_pivot = resolved
        self._focus_pivot = resolved

    def orbit_by_pixels(
        self,
        dx: float,
        dy: float,
    ) -> None:
        dx = _finite_scalar(dx, "dx")
        dy = _finite_scalar(dy, "dy")
        pivot = self._orbit_pivot
        if pivot is None:
            pivot = self._camera.target

        eye = self._camera.position
        target = self._camera.target
        world_up = self._world_up
        forward = _normalize(_sub(target, eye), "orbit forward")
        screen_up = _normalize(self._camera.up, "camera up")
        screen_up = _normalize(
            _sub(screen_up, _scale(forward, _dot(screen_up, forward))),
            "orbit screen up",
        )
        # 正立时 yaw 绕 world up，保持地平线水平；倒置后 screen up 与世界 up
        # 反向，用同样的 world-up 轴需要翻符号，否则屏幕上的水平旋转会反向。
        yaw_sign = 1.0 if _dot(screen_up, world_up) >= 0.0 else -1.0
        yaw_delta = -dx * _ORBIT_RADIANS_PER_PIXEL * yaw_sign
        pitch_delta = dy * _ORBIT_RADIANS_PER_PIXEL

        yaw_eye = _add(
            pivot,
            _rotate_axis(_sub(eye, pivot), world_up, yaw_delta),
        )
        yaw_target = _add(
            pivot,
            _rotate_axis(_sub(target, pivot), world_up, yaw_delta),
        )
        screen_up = _rotate_axis(screen_up, world_up, yaw_delta)

        forward = _normalize(
            _sub(yaw_target, yaw_eye),
            "orbit forward",
        )
        screen_up = _normalize(
            _sub(screen_up, _scale(forward, _dot(screen_up, forward))),
            "orbit screen up",
        )
        right = _normalize(
            _cross(forward, screen_up),
            "orbit right",
        )
        rotated_eye = _add(
            pivot,
            _rotate_axis(_sub(yaw_eye, pivot), right, pitch_delta),
        )
        rotated_target = _add(
            pivot,
            _rotate_axis(_sub(yaw_target, pivot), right, pitch_delta),
        )
        rotated_up = _rotate_axis(screen_up, right, pitch_delta)
        self._camera.up = _normalize(rotated_up, "camera up")
        self._set_camera_from_eye_target(rotated_eye, rotated_target)

    def end_orbit(self) -> None:
        self._orbit_pivot = None

    def pan_by_pixels(
        self,
        dx: float,
        dy: float,
        viewport_height: int,
    ) -> None:
        dx = _finite_scalar(dx, "dx")
        dy = _finite_scalar(dy, "dy")
        _validate_viewport_size(1, viewport_height)

        eye = self._camera.position
        target = self._camera.target
        forward, right, up = _camera_basis(
            eye,
            target,
            self._camera.up,
        )
        distance = _distance(eye, target)
        units_per_pixel = (
            2.0
            * distance
            * math.tan(math.radians(self._camera.fov_y_degrees) * 0.5)
            / max(1.0, float(viewport_height))
        )
        delta = _add(
            _scale(right, -dx * units_per_pixel),
            _scale(up, -dy * units_per_pixel),
        )
        self._camera.position = _add(eye, delta)
        self._camera.target = _add(target, delta)
        if self._focus_pivot is not None:
            self._focus_pivot = _add(self._focus_pivot, delta)
        if self._orbit_pivot is not None:
            self._orbit_pivot = _add(self._orbit_pivot, delta)
        self.sync_from_camera()

    def zoom_by_scroll(self, scroll_steps: float) -> None:
        scroll_steps = _finite_scalar(scroll_steps, "scroll_steps")
        distance = _distance(self._camera.position, self._camera.target)
        desired_distance = self._clamp_distance(
            distance * math.exp(-scroll_steps * _ZOOM_SPEED),
        )
        direction = _normalize(
            _sub(self._camera.position, self._camera.target),
            "camera orbit direction",
        )
        self._camera.position = _add(
            self._camera.target,
            _scale(direction, desired_distance),
        )
        self.sync_from_camera()

    def reset_camera(self) -> None:
        _restore_camera(self._camera, self._home_camera)
        self._scene_radius = self._home_scene_radius
        self._focus_pivot = None
        self._orbit_pivot = None
        self.sync_from_camera()

    def _screen_ray(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> tuple[Vec3, Vec3]:
        forward, right, up = _camera_basis(
            self._camera.position,
            self._camera.target,
            self._camera.up,
        )
        aspect = float(viewport_width) / float(viewport_height)
        tan_half_fovy = math.tan(
            math.radians(self._camera.fov_y_degrees) * 0.5,
        )
        ndc_x = (screen_x / float(viewport_width)) * 2.0 - 1.0
        ndc_y = 1.0 - (screen_y / float(viewport_height)) * 2.0
        ray_direction = _normalize(
            _add(
                forward,
                _add(
                    _scale(right, ndc_x * aspect * tan_half_fovy),
                    _scale(up, ndc_y * tan_half_fovy),
                ),
            ),
            "screen ray",
        )
        return self._camera.position, ray_direction

    def _set_camera_from_eye_target(
        self,
        eye: Vec3,
        target: Vec3,
    ) -> None:
        distance = _distance(eye, target)
        if distance <= _EPSILON:
            raise ValueError("camera position must differ from camera target")
        direction = _scale(_sub(eye, target), 1.0 / distance)
        self._distance = self._clamp_distance(distance)
        self._camera.target = _finite_vec3(target, "camera target")
        self._camera.position = _add(
            self._camera.target,
            _scale(direction, self._distance),
        )
        self._yaw, self._pitch = _orbit_angles(
            self._camera.position,
            self._camera.target,
            self._camera.up,
        )

    def _clamp_distance(self, distance: float) -> float:
        radius = self._scene_radius
        if radius is None:
            minimum = _MIN_CAMERA_DISTANCE
            maximum = _MAX_CAMERA_DISTANCE
        else:
            radius = max(1.0e-6, radius)
            minimum = max(_MIN_CAMERA_DISTANCE, radius * 1.0e-5)
            maximum = max(_MAX_CAMERA_DISTANCE, radius * 100.0)
        return _clamp(distance, minimum, maximum)

    def _validate_camera_geometry(self) -> None:
        _normalize(
            _sub(self._camera.target, self._camera.position),
            "camera forward",
        )
        _camera_basis(
            self._camera.position,
            self._camera.target,
            self._camera.up,
        )


def _snapshot_camera(camera: ViewportCamera) -> _CameraSnapshot:
    return _CameraSnapshot(
        position=camera.position,
        target=camera.target,
        up=camera.up,
        fov_y_degrees=camera.fov_y_degrees,
        near=camera.near,
        far=camera.far,
    )


def _restore_camera(
    camera: ViewportCamera,
    snapshot: _CameraSnapshot,
) -> None:
    camera.position = snapshot.position
    camera.target = snapshot.target
    camera.up = snapshot.up
    camera.fov_y_degrees = snapshot.fov_y_degrees
    camera.near = snapshot.near
    camera.far = snapshot.far


def _finite_scalar(value: object, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a finite scalar") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite scalar")
    return result


def _finite_vec3(value: object, label: str) -> Vec3:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must contain exactly three finite scalars")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            f"{label} must contain exactly three finite scalars",
        ) from exc
    if len(components) != 3:
        raise ValueError(f"{label} must contain exactly three finite scalars")
    result = tuple(
        _finite_scalar(component, f"{label}[{index}]")
        for index, component in enumerate(components)
    )
    return result  # type: ignore[return-value]


def _validate_viewport_size(width: int, height: int) -> None:
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("viewport_width must be a positive integer")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("viewport_height must be a positive integer")


def _distance(first: Vec3, second: Vec3) -> float:
    return math.sqrt(_dot(_sub(first, second), _sub(first, second)))


def _normalize(value: Vec3, label: str) -> Vec3:
    length = math.sqrt(_dot(value, value))
    if length <= _EPSILON:
        raise ValueError(f"{label} must not be zero")
    return _scale(value, 1.0 / length)


def _dot(first: Vec3, second: Vec3) -> float:
    return sum(first[index] * second[index] for index in range(3))


def _cross(first: Vec3, second: Vec3) -> Vec3:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _add(first: Vec3, second: Vec3) -> Vec3:
    return tuple(
        first[index] + second[index]
        for index in range(3)
    )  # type: ignore[return-value]


def _sub(first: Vec3, second: Vec3) -> Vec3:
    return tuple(
        first[index] - second[index]
        for index in range(3)
    )  # type: ignore[return-value]


def _scale(value: Vec3, factor: float) -> Vec3:
    return tuple(
        component * factor
        for component in value
    )  # type: ignore[return-value]


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _rotate_axis(value: Vec3, axis: Vec3, angle: float) -> Vec3:
    unit_axis = _normalize(axis, "rotation axis")
    cosine = math.cos(angle)
    sine = math.sin(angle)
    parallel = _scale(unit_axis, _dot(unit_axis, value))
    perpendicular = _sub(value, parallel)
    tangent = _cross(unit_axis, value)
    return _add(
        parallel,
        _add(
            _scale(perpendicular, cosine),
            _scale(tangent, sine),
        ),
    )


def _camera_basis(
    eye: Vec3,
    target: Vec3,
    up_hint: Vec3,
) -> tuple[Vec3, Vec3, Vec3]:
    forward = _normalize(_sub(target, eye), "camera forward")
    interaction_up = _normalize(up_hint, "camera up")
    right = _normalize(_cross(forward, interaction_up), "camera right")
    up = _normalize(_cross(right, forward), "camera basis up")
    return forward, right, up


def _aabb_corners(lower: Vec3, upper: Vec3) -> tuple[Vec3, ...]:
    """Return all eight corners of an axis-aligned world-space bound."""

    return tuple(
        (x, y, z)
        for x in (lower[0], upper[0])
        for y in (lower[1], upper[1])
        for z in (lower[2], upper[2])
    )


def _frame_fit_distance(
    corners: tuple[Vec3, ...],
    target: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    fov_y_degrees: float,
    near: float,
    aspect: float,
) -> float:
    """Solve a camera distance that contains every projected AABB corner."""

    tan_half_vertical = math.tan(math.radians(fov_y_degrees) * 0.5)
    tan_half_horizontal = tan_half_vertical * aspect
    required_distance = _MIN_CAMERA_DISTANCE
    for corner in corners:
        relative = _sub(corner, target)
        camera_x = _dot(relative, right)
        camera_y = _dot(relative, up)
        camera_z = _dot(relative, forward)
        required_distance = max(
            required_distance,
            abs(camera_x) * _FRAME_FIT_MARGIN / tan_half_horizontal
            - camera_z,
            abs(camera_y) * _FRAME_FIT_MARGIN / tan_half_vertical
            - camera_z,
            near * _FRAME_NEAR_MARGIN - camera_z,
        )
    return required_distance


def _orbit_basis(up_hint: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    interaction_up = _normalize(up_hint, "camera up")
    reference_axes = (
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    reference = min(
        reference_axes,
        key=lambda axis: abs(_dot(axis, interaction_up)),
    )
    horizontal_forward = _normalize(
        _sub(
            reference,
            _scale(interaction_up, _dot(reference, interaction_up)),
        ),
        "orbit horizontal forward",
    )
    horizontal_right = _normalize(
        _cross(interaction_up, horizontal_forward),
        "orbit horizontal right",
    )
    return horizontal_forward, horizontal_right, interaction_up


def _orbit_angles(
    eye: Vec3,
    target: Vec3,
    up_hint: Vec3,
) -> tuple[float, float]:
    offset = _sub(eye, target)
    distance = _distance(eye, target)
    direction = _scale(offset, 1.0 / distance)
    horizontal_forward, horizontal_right, interaction_up = _orbit_basis(up_hint)
    pitch = math.asin(
        _clamp(_dot(direction, interaction_up), -1.0, 1.0),
    )
    yaw = math.atan2(
        _dot(direction, horizontal_right),
        _dot(direction, horizontal_forward),
    )
    return yaw, pitch
