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

"""RT Gizmo 共用的屏幕空间布局和纯几何计算。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import ektro as ek

from .viewport_renderer import Vec3Tuple, ViewportCamera


ScreenPoint = tuple[float, float]
WorldSegment = tuple[Vec3Tuple, Vec3Tuple]

_TRANSLATE_AXIS_RATIO = 0.58
_PLANE_CENTER_RATIO = 0.28
_PLANE_HALF_SIZE_RATIO = 0.065
_ROTATE_RING_RATIO = 1.0
_ROTATE_INNER_GUARD_RATIO = 0.72
_ROTATE_RING_SEGMENTS = 64
_REFERENCE_DIRECTION_LENGTH = 1.0e-6
_EPSILON = 1.0e-12


@dataclass(frozen=True, slots=True)
class GizmoScreenLayout:
    """保存一个 RT Gizmo 的不可变屏幕空间布局。"""

    size_pixels: float
    translate_axis_pixels: float
    plane_center_pixels: float
    plane_half_size_pixels: float
    rotate_ring_pixels: float
    rotate_inner_guard_pixels: float


def resolve_gizmo_screen_layout(
    size_pixels: float,
) -> GizmoScreenLayout:
    """根据名义外半径生成唯一的 RT Gizmo 屏幕布局。"""

    size = _positive_scalar(size_pixels, "size_pixels")
    return GizmoScreenLayout(
        size_pixels=size,
        translate_axis_pixels=size * _TRANSLATE_AXIS_RATIO,
        plane_center_pixels=size * _PLANE_CENTER_RATIO,
        plane_half_size_pixels=size * _PLANE_HALF_SIZE_RATIO,
        rotate_ring_pixels=size * _ROTATE_RING_RATIO,
        rotate_inner_guard_pixels=size * _ROTATE_INNER_GUARD_RATIO,
    )


@dataclass(frozen=True, slots=True)
class GizmoWorldLayout:
    translate_axis_length: float
    plane_center: float
    plane_half_size: float
    rotate_ring_radius: float
    rotate_inner_guard_pixels: float


def resolve_gizmo_world_layout(
    *,
    size_pixels: float,
    size_world: float | None,
    world_origin: Vec3Tuple,
    viewport_height: int,
    world_length_for_pixels: Callable[[Vec3Tuple, int, float], float | None],
) -> GizmoWorldLayout | None:
    layout = resolve_gizmo_screen_layout(size_pixels)
    if size_world is None:
        lengths = [world_length_for_pixels(world_origin, viewport_height, pixels) for pixels in
                   (layout.translate_axis_pixels, layout.plane_center_pixels,
                    layout.plane_half_size_pixels, layout.rotate_ring_pixels)]
        if any(length is None for length in lengths):
            return None
        return GizmoWorldLayout(*lengths, layout.rotate_inner_guard_pixels)
    radius = _positive_scalar(size_world, "size_world")
    unit = world_length_for_pixels(world_origin, viewport_height, 1.0)
    if unit is None:
        return None
    return GizmoWorldLayout(radius * _TRANSLATE_AXIS_RATIO, radius * _PLANE_CENTER_RATIO,
                            radius * _PLANE_HALF_SIZE_RATIO, radius * _ROTATE_RING_RATIO,
                            radius * _ROTATE_INNER_GUARD_RATIO / unit)


def world_length_for_screen_pixels(
    camera: ViewportCamera,
    world_point: Vec3Tuple,
    viewport_height: int,
    length_pixels: float,
) -> float | None:
    """把指定深度处的 Qt 逻辑像素长度换算为世界空间长度。"""

    if not isinstance(camera, ViewportCamera):
        raise TypeError("camera 必须是 ViewportCamera")
    _positive_viewport_size(1, viewport_height)
    point = _finite_vec3(world_point, "world_point")
    pixels = _positive_scalar(length_pixels, "length_pixels")
    forward, _right, _up = _camera_basis(camera)
    depth = _dot(_sub(point, camera.position), forward)
    if depth < camera.near or depth > camera.far:
        return None
    visible_height = (
        2.0
        * depth
        * math.tan(math.radians(camera.fov_y_degrees) * 0.5)
    )
    return pixels * visible_height / float(viewport_height)


def project_world_to_screen(
    camera: ViewportCamera,
    world_point: Vec3Tuple,
    viewport_width: int,
    viewport_height: int,
) -> ScreenPoint | None:
    """把世界点投影到以 Qt widget 左上角为原点的逻辑像素坐标。"""

    if not isinstance(camera, ViewportCamera):
        raise TypeError("camera 必须是 ViewportCamera")
    _positive_viewport_size(viewport_width, viewport_height)
    point = _finite_vec3(world_point, "world_point")
    forward, right, up = _camera_basis(camera)
    relative = _sub(point, camera.position)
    depth = _dot(relative, forward)
    if depth < camera.near or depth > camera.far:
        return None

    tan_half_fovy = math.tan(
        math.radians(camera.fov_y_degrees) * 0.5,
    )
    aspect = float(viewport_width) / float(viewport_height)
    ndc_x = _dot(relative, right) / (depth * tan_half_fovy * aspect)
    ndc_y = _dot(relative, up) / (depth * tan_half_fovy)
    return (
        (ndc_x + 1.0) * 0.5 * float(viewport_width),
        (1.0 - ndc_y) * 0.5 * float(viewport_height),
    )


def project_world_direction_to_screen(
    camera: ViewportCamera,
    world_direction: Vec3Tuple,
    viewport_width: int,
    viewport_height: int,
    *,
    world_origin: Vec3Tuple | None = None,
) -> ScreenPoint:
    """Project a virtual world direction through the perspective derivative.

    The optional ``world_origin`` selects the perspective reference point.
    Off-center Gizmo references retain their perspective effect. A virtual
    reference only needs positive forward depth; real point clipping remains
    in project_world_to_screen(). The derivative is scaled by the original
    reference length to preserve the gnomon's edge-on threshold.
    """

    if not isinstance(camera, ViewportCamera):
        raise TypeError("camera 必须是 ViewportCamera")
    _positive_viewport_size(viewport_width, viewport_height)
    direction = _finite_vec3(world_direction, "world_direction")
    origin = camera.target if world_origin is None else _finite_vec3(
        world_origin,
        "world_origin",
    )
    forward, right, up = (ek.vec3d(*axis) for axis in _camera_basis(camera))
    relative = ek.vec3d(*origin) - ek.vec3d(*camera.position)
    world_axis = ek.vec3d(*direction)
    depth = float(ek.math.dot(relative, forward))
    if depth <= 0.0:
        raise ValueError("world_origin must be in front of the camera")
    depth_delta = float(ek.math.dot(world_axis, forward))
    x = float(ek.math.dot(relative, right))
    y = float(ek.math.dot(relative, up))
    dx = float(ek.math.dot(world_axis, right))
    dy = float(ek.math.dot(world_axis, up))
    tan_half_fovy = float(ek.math.tan(ek.math.radians(camera.fov_y_degrees * 0.5)))
    # NDC aspect cancels against viewport width, leaving one pixel scale.
    scale = viewport_height * _REFERENCE_DIRECTION_LENGTH / (2.0 * tan_half_fovy * depth * depth)
    return (
        scale * (dx * depth - x * depth_delta),
        -scale * (dy * depth - y * depth_delta),
    )


def visible_rotate_ring_segments(
    origin: Vec3Tuple,
    axis_u: Vec3Tuple,
    axis_v: Vec3Tuple,
    ring_world_radius: float,
    origin_screen: ScreenPoint,
    inner_guard_pixels: float,
    project_world_point: Callable[[Vec3Tuple], ScreenPoint | None],
) -> tuple[WorldSegment, ...]:
    """生成旋转环，并在屏幕空间精确裁掉中心禁入圆内的线段。"""

    center = _finite_vec3(origin, "origin")
    basis_u = _finite_vec3(axis_u, "axis_u")
    basis_v = _finite_vec3(axis_v, "axis_v")
    radius = _positive_scalar(ring_world_radius, "ring_world_radius")
    screen_center = _finite_vec2(origin_screen, "origin_screen")
    guard = _positive_scalar(inner_guard_pixels, "inner_guard_pixels")
    if not callable(project_world_point):
        raise TypeError("project_world_point 必须是可调用对象")

    points = tuple(
        _add(
            center,
            _add(
                _scale(
                    basis_u,
                    math.cos(math.tau * index / _ROTATE_RING_SEGMENTS)
                    * radius,
                ),
                _scale(
                    basis_v,
                    math.sin(math.tau * index / _ROTATE_RING_SEGMENTS)
                    * radius,
                ),
            ),
        )
        for index in range(_ROTATE_RING_SEGMENTS)
    )
    projected = tuple(project_world_point(point) for point in points)
    result: list[WorldSegment] = []
    for index, world_start in enumerate(points):
        world_end = points[(index + 1) % len(points)]
        screen_start = projected[index]
        screen_end = projected[(index + 1) % len(projected)]
        if screen_start is None or screen_end is None:
            continue
        result.extend(
            _clip_world_segment_outside_screen_circle(
                world_start,
                world_end,
                screen_start,
                screen_end,
                screen_center,
                guard,
            ),
        )
    return tuple(result)


def _clip_world_segment_outside_screen_circle(
    world_start: Vec3Tuple,
    world_end: Vec3Tuple,
    screen_start: ScreenPoint,
    screen_end: ScreenPoint,
    center: ScreenPoint,
    radius: float,
) -> tuple[WorldSegment, ...]:
    direction = (
        screen_end[0] - screen_start[0],
        screen_end[1] - screen_start[1],
    )
    offset = (
        screen_start[0] - center[0],
        screen_start[1] - center[1],
    )
    quadratic = direction[0] * direction[0] + direction[1] * direction[1]
    if quadratic <= _EPSILON:
        if _screen_length_squared(offset) < radius * radius:
            return ()
        return ((world_start, world_end),)

    linear = 2.0 * (
        offset[0] * direction[0] + offset[1] * direction[1]
    )
    constant = _screen_length_squared(offset) - radius * radius
    discriminant = linear * linear - 4.0 * quadratic * constant
    breakpoints = [0.0, 1.0]
    if discriminant > _EPSILON:
        root = math.sqrt(discriminant)
        first = (-linear - root) / (2.0 * quadratic)
        second = (-linear + root) / (2.0 * quadratic)
        breakpoints.extend(
            value
            for value in (first, second)
            if 0.0 < value < 1.0
        )
    breakpoints.sort()

    result: list[WorldSegment] = []
    for start_t, end_t in zip(breakpoints, breakpoints[1:]):
        middle_t = (start_t + end_t) * 0.5
        middle = (
            offset[0] + direction[0] * middle_t,
            offset[1] + direction[1] * middle_t,
        )
        if _screen_length_squared(middle) < radius * radius:
            continue
        result.append(
            (
                _lerp(world_start, world_end, start_t),
                _lerp(world_start, world_end, end_t),
            ),
        )
    return tuple(result)


def _camera_basis(
    camera: ViewportCamera,
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    forward = _normalize(
        _sub(camera.target, camera.position),
        "camera forward",
    )
    up_hint = _normalize(camera.up, "camera up")
    right = _normalize(_cross(forward, up_hint), "camera right")
    up = _normalize(_cross(right, forward), "camera basis up")
    return forward, right, up


def _positive_viewport_size(width: int, height: int) -> None:
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("viewport_width 必须是正整数")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("viewport_height 必须是正整数")


def _positive_scalar(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} 必须是有限正数")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} 必须是有限正数") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} 必须是有限正数")
    return result


def _finite_scalar(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} 必须是有限数")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} 必须是有限数") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} 必须是有限数")
    return result


def _finite_vec2(value: object, label: str) -> ScreenPoint:
    try:
        components = tuple(value)
    except TypeError as exc:
        raise TypeError(f"{label} 必须包含两个有限数") from exc
    if len(components) != 2:
        raise ValueError(f"{label} 必须包含两个有限数")
    return (
        _finite_scalar(components[0], f"{label}[0]"),
        _finite_scalar(components[1], f"{label}[1]"),
    )


def _finite_vec3(value: object, label: str) -> Vec3Tuple:
    try:
        components = tuple(value)
    except TypeError as exc:
        raise TypeError(f"{label} 必须包含三个有限数") from exc
    if len(components) != 3:
        raise ValueError(f"{label} 必须包含三个有限数")
    return (
        _finite_scalar(components[0], f"{label}[0]"),
        _finite_scalar(components[1], f"{label}[1]"),
        _finite_scalar(components[2], f"{label}[2]"),
    )


def _normalize(value: Vec3Tuple, label: str) -> Vec3Tuple:
    length = math.sqrt(_dot(value, value))
    if length <= _EPSILON:
        raise ValueError(f"{label} 不能是零向量")
    return _scale(value, 1.0 / length)


def _dot(first: Vec3Tuple, second: Vec3Tuple) -> float:
    return sum(first[index] * second[index] for index in range(3))


def _cross(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _add(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    return (
        first[0] + second[0],
        first[1] + second[1],
        first[2] + second[2],
    )


def _sub(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    return (
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    )


def _scale(value: Vec3Tuple, factor: float) -> Vec3Tuple:
    return (
        value[0] * factor,
        value[1] * factor,
        value[2] * factor,
    )


def _lerp(
    start: Vec3Tuple,
    end: Vec3Tuple,
    factor: float,
) -> Vec3Tuple:
    return (
        start[0] + (end[0] - start[0]) * factor,
        start[1] + (end[1] - start[1]) * factor,
        start[2] + (end[2] - start[2]) * factor,
    )


def _screen_length_squared(value: ScreenPoint) -> float:
    return value[0] * value[0] + value[1] * value[1]
