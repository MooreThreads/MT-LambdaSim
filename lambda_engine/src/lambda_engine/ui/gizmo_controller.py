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

"""LambdaEngine Gizmo 的 Qt 无关拾取和拖拽控制器。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .camera_controller import ViewportCameraController
from .gizmo import Gizmo
from .gizmo_screen_geometry import (
    resolve_gizmo_world_layout,
    visible_rotate_ring_segments,
)
from .viewport_renderer import (
    GizmoSpace,
    Mat44Tuple,
    Vec3Tuple,
    _gizmo_axes,
    _validate_gizmo_world_xform,
)


AxisHandle = Literal["x", "y", "z"]
PlaneHandle = Literal["xy", "yz", "xz"]
RotateHandle = Literal["rx", "ry", "rz"]
ScreenPoint = tuple[float, float]
ScreenRay = tuple[Vec3Tuple, Vec3Tuple]

_AXIS_DIRECTIONS: dict[AxisHandle, Vec3Tuple] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}
_AXIS_PICK_THRESHOLD_PIXELS = 7.0
_ROTATE_PICK_THRESHOLD_PIXELS = 7.0
_EPSILON = 1.0e-12


@dataclass(frozen=True)
class TranslateAxisPick:
    """记录一次 translate axis picking 的结果。"""

    gizmo: Gizmo
    handle: AxisHandle
    axis_origin: Vec3Tuple
    axis_dir: Vec3Tuple
    distance_pixels: float

    def __post_init__(self) -> None:
        if not isinstance(self.gizmo, Gizmo):
            raise TypeError("TranslateAxisPick.gizmo 必须是 Gizmo")
        if self.handle not in _AXIS_DIRECTIONS:
            raise ValueError("TranslateAxisPick.handle 必须是 x、y 或 z")
        axis_origin = _finite_vec3(self.axis_origin, "axis_origin")
        axis_dir = _finite_vec3(self.axis_dir, "axis_dir")
        expected = _axis_for_handle(
            self.gizmo.world_xform,
            self.gizmo.space,
            self.handle,
        )
        if not _vec3_close(axis_dir, expected):
            raise ValueError("TranslateAxisPick.axis_dir 与 Gizmo space 不一致")
        distance = _finite_scalar(self.distance_pixels, "distance_pixels")
        if distance < 0.0:
            raise ValueError("distance_pixels 不能为负数")
        object.__setattr__(self, "axis_origin", axis_origin)
        object.__setattr__(self, "axis_dir", axis_dir)
        object.__setattr__(self, "distance_pixels", distance)


@dataclass(frozen=True)
class TranslatePlanePick:
    """记录一次 translate plane picking 的结果。"""

    gizmo: Gizmo
    handle: PlaneHandle
    plane_origin: Vec3Tuple
    plane_normal: Vec3Tuple
    distance_pixels: float

    def __post_init__(self) -> None:
        if not isinstance(self.gizmo, Gizmo):
            raise TypeError("TranslatePlanePick.gizmo 必须是 Gizmo")
        if self.handle not in {"xy", "yz", "xz"}:
            raise ValueError(
                "TranslatePlanePick.handle 必须是 xy、yz 或 xz",
            )
        plane_origin = _finite_vec3(self.plane_origin, "plane_origin")
        plane_normal = _finite_vec3(self.plane_normal, "plane_normal")
        expected = _plane_basis_for_handle(
            _gizmo_axes(self.gizmo.world_xform, self.gizmo.space),
            self.handle,
        )[2]
        if not _vec3_close(plane_normal, expected):
            raise ValueError(
                "TranslatePlanePick.plane_normal 与 Gizmo space 不一致",
            )
        distance = _finite_scalar(self.distance_pixels, "distance_pixels")
        if distance < 0.0:
            raise ValueError("distance_pixels 不能为负数")
        object.__setattr__(self, "plane_origin", plane_origin)
        object.__setattr__(self, "plane_normal", plane_normal)
        object.__setattr__(self, "distance_pixels", distance)


@dataclass(frozen=True)
class TranslateDragSession:
    """保存一次轴向拖拽的固定起点。"""

    gizmo: Gizmo
    handle: AxisHandle
    axis_origin: Vec3Tuple
    axis_dir: Vec3Tuple
    start_position: Vec3Tuple
    start_parameter: float
    start_world_xform: Mat44Tuple

    def __post_init__(self) -> None:
        if not isinstance(self.gizmo, Gizmo):
            raise TypeError("TranslateDragSession.gizmo 必须是 Gizmo")
        if self.handle not in _AXIS_DIRECTIONS:
            raise ValueError("TranslateDragSession.handle 必须是 x、y 或 z")
        axis_origin = _finite_vec3(self.axis_origin, "axis_origin")
        axis_dir = _finite_vec3(self.axis_dir, "axis_dir")
        start_position = _finite_vec3(self.start_position, "start_position")
        expected = _axis_for_handle(
            self.start_world_xform,
            self.gizmo.space,
            self.handle,
        )
        if not _vec3_close(axis_dir, expected):
            raise ValueError("TranslateDragSession.axis_dir 与 Gizmo space 不一致")
        start_parameter = _finite_scalar(
            self.start_parameter,
            "start_parameter",
        )
        start_world_xform = _validate_gizmo_world_xform(
            self.start_world_xform,
            "start_world_xform",
        )
        object.__setattr__(self, "axis_origin", axis_origin)
        object.__setattr__(self, "axis_dir", axis_dir)
        object.__setattr__(self, "start_position", start_position)
        object.__setattr__(self, "start_parameter", start_parameter)
        object.__setattr__(self, "start_world_xform", start_world_xform)


@dataclass(frozen=True)
class TranslatePlaneDragSession:
    """保存一次平面拖拽的固定起点。"""

    gizmo: Gizmo
    handle: PlaneHandle
    plane_origin: Vec3Tuple
    plane_normal: Vec3Tuple
    start_hit: Vec3Tuple
    start_world_xform: Mat44Tuple

    def __post_init__(self) -> None:
        if not isinstance(self.gizmo, Gizmo):
            raise TypeError("TranslatePlaneDragSession.gizmo 必须是 Gizmo")
        if self.handle not in {"xy", "yz", "xz"}:
            raise ValueError(
                "TranslatePlaneDragSession.handle 必须是 xy、yz 或 xz",
            )
        plane_origin = _finite_vec3(self.plane_origin, "plane_origin")
        plane_normal = _finite_vec3(self.plane_normal, "plane_normal")
        start_hit = _finite_vec3(self.start_hit, "start_hit")
        start_world_xform = _validate_gizmo_world_xform(
            self.start_world_xform,
            "start_world_xform",
        )
        expected = _plane_basis_for_handle(
            _gizmo_axes(start_world_xform, self.gizmo.space),
            self.handle,
        )[2]
        if not _vec3_close(plane_normal, expected):
            raise ValueError(
                "TranslatePlaneDragSession.plane_normal 与 Gizmo space 不一致",
            )
        object.__setattr__(self, "plane_origin", plane_origin)
        object.__setattr__(self, "plane_normal", plane_normal)
        object.__setattr__(self, "start_hit", start_hit)
        object.__setattr__(self, "start_world_xform", start_world_xform)


@dataclass(frozen=True)
class RotateRingPick:
    """记录一次旋转环拾取结果。"""

    gizmo: Gizmo
    handle: RotateHandle
    origin: Vec3Tuple
    axis_world: Vec3Tuple
    distance_pixels: float

    def __post_init__(self) -> None:
        if not isinstance(self.gizmo, Gizmo):
            raise TypeError("RotateRingPick.gizmo 必须是 Gizmo")
        if self.handle not in {"rx", "ry", "rz"}:
            raise ValueError("RotateRingPick.handle 必须是 rx、ry 或 rz")
        origin = _finite_vec3(self.origin, "origin")
        axis_world = _finite_vec3(self.axis_world, "axis_world")
        expected = _axis_for_rotate_handle(
            self.gizmo.world_xform,
            self.gizmo.space,
            self.handle,
        )
        if not _vec3_close(axis_world, expected):
            raise ValueError("RotateRingPick.axis_world 与 Gizmo space 不一致")
        distance = _finite_scalar(self.distance_pixels, "distance_pixels")
        if distance < 0.0:
            raise ValueError("distance_pixels 不能为负数")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "axis_world", axis_world)
        object.__setattr__(self, "distance_pixels", distance)


@dataclass(frozen=True)
class RotateDragSession:
    """保存一次旋转环拖拽的冻结状态。"""

    gizmo: Gizmo
    handle: RotateHandle
    space: GizmoSpace
    origin: Vec3Tuple
    axis_world: Vec3Tuple
    start_vector: Vec3Tuple
    start_world_xform: Mat44Tuple

    def __post_init__(self) -> None:
        if not isinstance(self.gizmo, Gizmo):
            raise TypeError("RotateDragSession.gizmo 必须是 Gizmo")
        if self.handle not in {"rx", "ry", "rz"}:
            raise ValueError("RotateDragSession.handle 必须是 rx、ry 或 rz")
        if self.space not in {"world", "local"}:
            raise ValueError("RotateDragSession.space 必须是 world 或 local")
        if self.space != self.gizmo.space:
            raise ValueError("RotateDragSession.space 必须与 Gizmo 一致")
        start_world_xform = _validate_gizmo_world_xform(
            self.start_world_xform,
            "start_world_xform",
        )
        origin = _finite_vec3(self.origin, "origin")
        axis_world = _normalize(self.axis_world, "axis_world")
        start_vector = _normalize(self.start_vector, "start_vector")
        expected = _axis_for_rotate_handle(
            start_world_xform,
            self.space,
            self.handle,
        )
        if not _vec3_close(axis_world, expected):
            raise ValueError("RotateDragSession.axis_world 与起始 space 不一致")
        if abs(_dot(axis_world, start_vector)) > 1.0e-6:
            raise ValueError("RotateDragSession.start_vector 必须位于旋转平面")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "axis_world", axis_world)
        object.__setattr__(self, "start_vector", start_vector)
        object.__setattr__(self, "start_world_xform", start_world_xform)


class TranslateGizmoController:
    """负责 world/local TranslateGizmo 的轴向拾取和拖拽。"""

    def __init__(
        self,
        camera: ViewportCameraController,
        *,
        pick_threshold_pixels: float = _AXIS_PICK_THRESHOLD_PIXELS,
    ) -> None:
        if not isinstance(camera, ViewportCameraController):
            raise TypeError(
                "TranslateGizmoController.camera 必须是 ViewportCameraController",
            )
        threshold = _finite_scalar(
            pick_threshold_pixels,
            "pick_threshold_pixels",
        )
        if threshold <= 0.0:
            raise ValueError("pick_threshold_pixels 必须为正数")
        self._camera = camera
        self._pick_threshold_pixels = threshold
        self._session: TranslateDragSession | TranslatePlaneDragSession | None = None

    @property
    def active(self) -> bool:
        """返回是否存在活动的轴向拖拽会话。"""

        return self._session is not None

    @property
    def session(self) -> TranslateDragSession | TranslatePlaneDragSession | None:
        """返回当前拖拽会话快照。"""

        return self._session

    def pick_axis(
        self,
        gizmos: tuple[Gizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> TranslateAxisPick | None:
        """根据屏幕距离拾取最近的 world/local 轴。"""

        self._validate_screen_input(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        candidates = tuple(gizmos)
        best: TranslateAxisPick | None = None
        best_distance = self._pick_threshold_pixels
        screen_point = (float(screen_x), float(screen_y))

        for gizmo in reversed(candidates):
            if not gizmo.visible or gizmo.mode not in {"translate", "rt"}:
                continue
            origin = _gizmo_translation(gizmo.world_xform)
            layout = resolve_gizmo_world_layout(
                size_pixels=gizmo.size_pixels, size_world=gizmo.size_world,
                world_origin=origin, viewport_height=viewport_height,
                world_length_for_pixels=self._camera.world_length_for_screen_pixels,
            )
            if layout is None:
                continue
            axis_length = layout.translate_axis_length
            if axis_length is None:
                continue
            start_screen = self._camera.project_world_to_screen(
                origin,
                viewport_width,
                viewport_height,
            )
            if start_screen is None:
                continue
            axes = _gizmo_axes(gizmo.world_xform, gizmo.space)
            for handle, axis_dir in zip(
                ("x", "y", "z"),
                axes,
                strict=True,
            ):
                end = _add(origin, _scale(axis_dir, axis_length))
                end_screen = self._camera.project_world_to_screen(
                    end,
                    viewport_width,
                    viewport_height,
                )
                if end_screen is None:
                    continue
                distance = _screen_distance_to_segment(
                    screen_point,
                    start_screen,
                    end_screen,
                )
                if distance >= best_distance:
                    continue
                best = TranslateAxisPick(
                    gizmo=gizmo,
                    handle=handle,
                    axis_origin=origin,
                    axis_dir=axis_dir,
                    distance_pixels=distance,
                )
                best_distance = distance
        return best

    def pick_plane(
        self,
        gizmos: tuple[Gizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> TranslatePlanePick | None:
        """根据屏幕四边形拾取最近的 world/local 平移平面。"""

        self._validate_screen_input(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        best: TranslatePlanePick | None = None
        best_distance = self._pick_threshold_pixels
        screen_point = (float(screen_x), float(screen_y))
        for gizmo in reversed(tuple(gizmos)):
            if not gizmo.visible or gizmo.mode not in {"translate", "rt"}:
                continue
            origin = _gizmo_translation(gizmo.world_xform)
            layout = resolve_gizmo_world_layout(
                size_pixels=gizmo.size_pixels, size_world=gizmo.size_world,
                world_origin=origin, viewport_height=viewport_height,
                world_length_for_pixels=self._camera.world_length_for_screen_pixels,
            )
            if layout is None:
                continue
            plane_center = layout.plane_center
            plane_half_size = layout.plane_half_size
            if plane_center is None or plane_half_size is None:
                continue
            axes = _gizmo_axes(gizmo.world_xform, gizmo.space)
            for handle in ("xy", "yz", "xz"):
                axis_u, axis_v, plane_normal = _plane_basis_for_handle(
                    axes,
                    handle,
                )
                center = _add(
                    origin,
                    _add(
                        _scale(axis_u, plane_center),
                        _scale(axis_v, plane_center),
                    ),
                )
                corners = tuple(
                    _add(
                        center,
                        _add(
                            _scale(axis_u, sign_u * plane_half_size),
                            _scale(axis_v, sign_v * plane_half_size),
                        ),
                    )
                    for sign_u, sign_v in (
                        (-1.0, -1.0),
                        (1.0, -1.0),
                        (1.0, 1.0),
                        (-1.0, 1.0),
                    )
                )
                projected = tuple(
                    self._camera.project_world_to_screen(
                        point,
                        viewport_width,
                        viewport_height,
                    )
                    for point in corners
                )
                if any(point is None for point in projected):
                    continue
                polygon = tuple(
                    point for point in projected if point is not None
                )
                if _screen_polygon_area(polygon) <= _EPSILON:
                    # 该平面在当前视角下退化成一条线；不能把它当作
                    # 平面操作柄，否则会抢走同一条轴线的拾取结果。
                    continue
                distance = _screen_distance_to_polygon(
                    screen_point,
                    polygon,
                )
                if distance >= best_distance:
                    continue
                best = TranslatePlanePick(
                    gizmo=gizmo,
                    handle=handle,
                    plane_origin=origin,
                    plane_normal=plane_normal,
                    distance_pixels=distance,
                )
                best_distance = distance
        return best

    def begin_drag(
        self,
        gizmos: tuple[Gizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        """尝试在当前屏幕位置建立轴向拖拽会话。"""

        if self._session is not None:
            raise RuntimeError(
                "TranslateGizmoController 已经存在活动拖拽",
            )
        pick = self.pick_axis(
            gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if pick is None:
            return False

        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        start_parameter = _closest_axis_parameter(
            pick.axis_origin,
            pick.axis_dir,
            ray_origin,
            ray_direction,
        )
        if start_parameter is None:
            return False

        session = TranslateDragSession(
            gizmo=pick.gizmo,
            handle=pick.handle,
            axis_origin=pick.axis_origin,
            axis_dir=pick.axis_dir,
            start_position=pick.axis_origin,
            start_parameter=start_parameter,
            start_world_xform=pick.gizmo.world_xform,
        )
        pick.gizmo.begin_drag(pick.handle)
        self._session = session
        return True

    def begin_plane_drag(
        self,
        gizmos: tuple[Gizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        """尝试在当前屏幕位置建立平面拖拽会话。"""

        if self._session is not None:
            raise RuntimeError(
                "TranslateGizmoController 已经存在活动拖拽",
            )
        pick = self.pick_plane(
            gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if pick is None:
            return False
        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        start_hit = _ray_plane_hit(
            ray_origin,
            ray_direction,
            pick.plane_origin,
            pick.plane_normal,
        )
        if start_hit is None:
            return False
        session = TranslatePlaneDragSession(
            gizmo=pick.gizmo,
            handle=pick.handle,
            plane_origin=pick.plane_origin,
            plane_normal=pick.plane_normal,
            start_hit=start_hit,
            start_world_xform=pick.gizmo.world_xform,
        )
        pick.gizmo.begin_drag(pick.handle)
        self._session = session
        return True

    def update_drag(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        """根据新屏幕位置更新当前轴向拖拽。"""

        session = self._session
        if session is None:
            raise RuntimeError(
                "TranslateGizmoController 没有活动拖拽",
            )
        self._validate_screen_input(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if isinstance(session, TranslatePlaneDragSession):
            current_hit = _ray_plane_hit(
                ray_origin,
                ray_direction,
                session.plane_origin,
                session.plane_normal,
            )
            if current_hit is None:
                return True
            delta = _sub(current_hit, session.start_hit)
            next_world_xform = _translate_from_plane_session(session, delta)
        else:
            current_parameter = _closest_axis_parameter(
                session.axis_origin,
                session.axis_dir,
                ray_origin,
                ray_direction,
            )
            if current_parameter is None:
                return True
            delta = current_parameter - session.start_parameter
            next_world_xform = _translate_from_session(session, delta)
        session.gizmo.set_world_xform(next_world_xform)
        session.gizmo.notify_change()
        return True

    def end_drag(self) -> None:
        """结束当前轴向拖拽并清理 Gizmo 状态。"""

        session = self._session
        if session is None:
            return
        try:
            session.gizmo.end_drag()
        finally:
            self._session = None

    def _validate_screen_input(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> None:
        _finite_scalar(screen_x, "screen_x")
        _finite_scalar(screen_y, "screen_y")
        _validate_viewport_size(viewport_width, viewport_height)


class RotateGizmoController:
    """负责 world/local RotateGizmo 的旋转环拾取和拖拽。"""

    def __init__(
        self,
        camera: ViewportCameraController,
        *,
        pick_threshold_pixels: float = _ROTATE_PICK_THRESHOLD_PIXELS,
    ) -> None:
        if not isinstance(camera, ViewportCameraController):
            raise TypeError(
                "RotateGizmoController.camera 必须是 ViewportCameraController",
            )
        threshold = _finite_scalar(
            pick_threshold_pixels,
            "pick_threshold_pixels",
        )
        if threshold <= 0.0:
            raise ValueError("pick_threshold_pixels 必须为正数")
        self._camera = camera
        self._pick_threshold_pixels = threshold
        self._session: RotateDragSession | None = None

    @property
    def active(self) -> bool:
        """返回是否存在活动的旋转拖拽会话。"""

        return self._session is not None

    @property
    def session(self) -> RotateDragSession | None:
        """返回当前旋转拖拽会话。"""

        return self._session

    def pick_ring(
        self,
        gizmos: tuple[Gizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> RotateRingPick | None:
        """根据屏幕折线距离拾取最近的旋转环。"""

        self._validate_screen_input(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        best: RotateRingPick | None = None
        best_distance = self._pick_threshold_pixels
        screen_point = (float(screen_x), float(screen_y))
        for gizmo in reversed(tuple(gizmos)):
            if not gizmo.visible or gizmo.mode not in {"rotate", "rt"}:
                continue
            origin = _gizmo_translation(gizmo.world_xform)
            origin_screen = self._camera.project_world_to_screen(
                origin,
                viewport_width,
                viewport_height,
            )
            if origin_screen is None:
                continue
            layout = resolve_gizmo_world_layout(
                size_pixels=gizmo.size_pixels, size_world=gizmo.size_world,
                world_origin=origin, viewport_height=viewport_height,
                world_length_for_pixels=self._camera.world_length_for_screen_pixels,
            )
            if layout is None:
                continue
            ring_radius = layout.rotate_ring_radius
            if ring_radius is None:
                continue
            axes = _gizmo_axes(gizmo.world_xform, gizmo.space)
            for handle in ("rx", "ry", "rz"):
                _axis, axis_u, axis_v = _rotate_ring_basis(axes, handle)
                segments = visible_rotate_ring_segments(
                    origin,
                    axis_u,
                    axis_v,
                    ring_radius,
                    origin_screen,
                    layout.rotate_inner_guard_pixels,
                    lambda point: self._camera.project_world_to_screen(
                        point,
                        viewport_width,
                        viewport_height,
                    ),
                )
                distance = _screen_distance_to_world_segments(
                    self._camera,
                    segments,
                    screen_point,
                    viewport_width,
                    viewport_height,
                )
                if distance is None or distance >= best_distance:
                    continue
                best = RotateRingPick(
                    gizmo=gizmo,
                    handle=handle,
                    origin=origin,
                    axis_world=_rotate_axis_for_handle(axes, handle),
                    distance_pixels=distance,
                )
                best_distance = distance
        return best

    def begin_drag(
        self,
        gizmos: tuple[Gizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        """尝试在当前屏幕位置建立旋转拖拽会话。"""

        if self._session is not None:
            raise RuntimeError("RotateGizmoController 已经存在活动拖拽")
        pick = self.pick_ring(
            gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if pick is None:
            return False
        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        start_hit = _ray_plane_hit(
            ray_origin,
            ray_direction,
            pick.origin,
            pick.axis_world,
        )
        if start_hit is None:
            return False
        start_offset = _sub(start_hit, pick.origin)
        if _dot(start_offset, start_offset) <= _EPSILON:
            return False
        session = RotateDragSession(
            gizmo=pick.gizmo,
            handle=pick.handle,
            space=pick.gizmo.space,
            origin=pick.origin,
            axis_world=pick.axis_world,
            start_vector=_normalize(start_offset, "start_vector"),
            start_world_xform=pick.gizmo.world_xform,
        )
        pick.gizmo.begin_drag(pick.handle)
        self._session = session
        return True

    def update_drag(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        """根据当前鼠标位置更新冻结轴上的旋转。"""

        session = self._session
        if session is None:
            raise RuntimeError("RotateGizmoController 没有活动拖拽")
        self._validate_screen_input(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        hit = _ray_plane_hit(
            ray_origin,
            ray_direction,
            session.origin,
            session.axis_world,
        )
        if hit is None:
            return True
        current_offset = _sub(hit, session.origin)
        if _dot(current_offset, current_offset) <= _EPSILON:
            return True
        current_vector = _normalize(current_offset, "current_vector")
        angle = _signed_angle_about_axis(
            session.start_vector,
            current_vector,
            session.axis_world,
        )
        session.gizmo.set_world_xform(
            _rotate_from_session(session, angle),
        )
        session.gizmo.notify_change()
        return True

    def end_drag(self) -> None:
        """结束当前旋转拖拽并清理 Gizmo 状态。"""

        session = self._session
        if session is None:
            return
        try:
            session.gizmo.end_drag()
        finally:
            self._session = None

    def _validate_screen_input(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> None:
        _finite_scalar(screen_x, "screen_x")
        _finite_scalar(screen_y, "screen_y")
        _validate_viewport_size(viewport_width, viewport_height)


def _gizmo_translation(world_xform: Mat44Tuple) -> Vec3Tuple:
    """读取 row-major 变换矩阵中的平移部分。"""

    return (
        world_xform[3],
        world_xform[7],
        world_xform[11],
    )


def _axis_for_handle(
    world_xform: Mat44Tuple,
    space: GizmoSpace,
    handle: AxisHandle,
) -> Vec3Tuple:
    """按逻辑平移 handle 返回 world/local 世界方向。"""

    axes = _gizmo_axes(world_xform, space)
    return axes[("x", "y", "z").index(handle)]


def _plane_basis_for_handle(
    axes: tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple],
    handle: PlaneHandle,
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    """返回平面内 U/V 方向和法线方向。"""

    axis_x, axis_y, axis_z = axes
    if handle == "xy":
        return axis_x, axis_y, axis_z
    if handle == "yz":
        return axis_y, axis_z, axis_x
    if handle == "xz":
        return axis_x, axis_z, axis_y
    raise ValueError(f"不支持的平移平面 handle: {handle!r}")


def _axis_for_rotate_handle(
    world_xform: Mat44Tuple,
    space: GizmoSpace,
    handle: RotateHandle,
) -> Vec3Tuple:
    """按逻辑旋转 handle 返回 world/local 世界方向。"""

    return _rotate_axis_for_handle(
        _gizmo_axes(world_xform, space),
        handle,
    )


def _rotate_axis_for_handle(
    axes: tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple],
    handle: RotateHandle,
) -> Vec3Tuple:
    """从一组三轴中返回旋转 handle 的法线轴。"""

    return axes[("rx", "ry", "rz").index(handle)]


def _rotate_ring_basis(
    axes: tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple],
    handle: RotateHandle,
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    """返回旋转环的法线、U 和 V 轴。"""

    axis_x, axis_y, axis_z = axes
    if handle == "rx":
        return axis_x, axis_y, axis_z
    if handle == "ry":
        return axis_y, axis_z, axis_x
    if handle == "rz":
        return axis_z, axis_x, axis_y
    raise ValueError(f"不支持的旋转 handle: {handle!r}")


def _screen_distance_to_world_segments(
    camera: ViewportCameraController,
    segments: tuple[tuple[Vec3Tuple, Vec3Tuple], ...],
    screen_point: ScreenPoint,
    viewport_width: int,
    viewport_height: int,
) -> float | None:
    """计算屏幕点到世界空间线段集合的最短像素距离。"""

    best: float | None = None
    for world_start, world_end in segments:
        start = camera.project_world_to_screen(
            world_start,
            viewport_width,
            viewport_height,
        )
        end = camera.project_world_to_screen(
            world_end,
            viewport_width,
            viewport_height,
        )
        if start is None or end is None:
            continue
        distance = _screen_distance_to_segment(screen_point, start, end)
        if best is None or distance < best:
            best = distance
    return best


def _ray_plane_hit(
    ray_origin: Vec3Tuple,
    ray_direction: Vec3Tuple,
    plane_origin: Vec3Tuple,
    plane_normal: Vec3Tuple,
) -> Vec3Tuple | None:
    """返回屏幕射线与旋转平面的前向交点。"""

    direction = _normalize(ray_direction, "ray_direction")
    normal = _normalize(plane_normal, "plane_normal")
    denominator = _dot(direction, normal)
    if abs(denominator) <= 1.0e-8:
        return None
    distance = _dot(_sub(plane_origin, ray_origin), normal) / denominator
    if distance < 0.0:
        return None
    return _add(ray_origin, _scale(direction, distance))


def _signed_angle_about_axis(
    start_vector: Vec3Tuple,
    current_vector: Vec3Tuple,
    axis: Vec3Tuple,
) -> float:
    """计算绕指定轴从起始向量到当前向量的有符号角。"""

    start = _normalize(start_vector, "start_vector")
    current = _normalize(current_vector, "current_vector")
    axis_world = _normalize(axis, "axis")
    sine = _dot(axis_world, _cross(start, current))
    cosine = max(-1.0, min(1.0, _dot(start, current)))
    return math.atan2(sine, cosine)


def _rotate_from_session(
    session: RotateDragSession,
    angle: float,
) -> Mat44Tuple:
    """使用冻结世界轴左乘起始旋转，并保留平移。"""

    delta = _rotation_axis_matrix(
        session.axis_world,
        _finite_scalar(angle, "angle"),
    )
    start = session.start_world_xform
    start_rotation = (
        (start[0], start[1], start[2]),
        (start[4], start[5], start[6]),
        (start[8], start[9], start[10]),
    )
    rotation = _mat33_multiply(delta, start_rotation)
    return _validate_gizmo_world_xform(
        (
            rotation[0][0],
            rotation[0][1],
            rotation[0][2],
            start[3],
            rotation[1][0],
            rotation[1][1],
            rotation[1][2],
            start[7],
            rotation[2][0],
            rotation[2][1],
            rotation[2][2],
            start[11],
            0.0,
            0.0,
            0.0,
            1.0,
        ),
        "rotated_world_xform",
    )


def _rotation_axis_matrix(
    axis: Vec3Tuple,
    angle: float,
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    """使用 Rodrigues 公式构造 row-major 3x3 旋转矩阵。"""

    x, y, z = _normalize(axis, "axis")
    cosine = math.cos(angle)
    sine = math.sin(angle)
    one_minus_cosine = 1.0 - cosine
    return (
        (
            cosine + x * x * one_minus_cosine,
            x * y * one_minus_cosine - z * sine,
            x * z * one_minus_cosine + y * sine,
        ),
        (
            y * x * one_minus_cosine + z * sine,
            cosine + y * y * one_minus_cosine,
            y * z * one_minus_cosine - x * sine,
        ),
        (
            z * x * one_minus_cosine - y * sine,
            z * y * one_minus_cosine + x * sine,
            cosine + z * z * one_minus_cosine,
        ),
    )


def _mat33_multiply(
    first: tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple],
    second: tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple],
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    """计算两个 row-major 3x3 矩阵的乘积。"""

    return tuple(
        tuple(
            sum(first[row][inner] * second[inner][column] for inner in range(3))
            for column in range(3)
        )
        for row in range(3)
    )  # type: ignore[return-value]


def _translate_from_session(
    session: TranslateDragSession,
    delta: float,
) -> Mat44Tuple:
    """从拖拽起点构造只改变平移部分的变换矩阵。"""

    next_position = _add(
        session.start_position,
        _scale(session.axis_dir, _finite_scalar(delta, "delta")),
    )
    values = list(session.start_world_xform)
    values[3] = next_position[0]
    values[7] = next_position[1]
    values[11] = next_position[2]
    return tuple(values)


def _translate_from_plane_session(
    session: TranslatePlaneDragSession,
    delta: Vec3Tuple,
) -> Mat44Tuple:
    """从平面拖拽起点构造只改变平移部分的变换矩阵。"""

    next_position = _add(
        session.plane_origin,
        _finite_vec3(delta, "delta"),
    )
    values = list(session.start_world_xform)
    values[3] = next_position[0]
    values[7] = next_position[1]
    values[11] = next_position[2]
    return tuple(values)


def _closest_axis_parameter(
    axis_origin: Vec3Tuple,
    axis_dir: Vec3Tuple,
    ray_origin: Vec3Tuple,
    ray_dir: Vec3Tuple,
) -> float | None:
    """计算屏幕射线和无限轴线最近点在轴线上的参数。"""

    axis = _normalize(axis_dir, "axis direction")
    ray = _normalize(ray_dir, "screen ray direction")
    dot_axis_ray = _dot(axis, ray)
    denominator = 1.0 - dot_axis_ray * dot_axis_ray
    if abs(denominator) <= 1.0e-8:
        return None
    offset = _sub(axis_origin, ray_origin)
    dot_axis_offset = _dot(axis, offset)
    dot_ray_offset = _dot(ray, offset)
    return (
        dot_axis_ray * dot_ray_offset - dot_axis_offset
    ) / denominator


def _screen_distance_to_segment(
    point: ScreenPoint,
    start: ScreenPoint,
    end: ScreenPoint,
) -> float:
    """计算二维点到二维线段的最短距离。"""

    px, py = point
    ax, ay = start
    bx, by = end
    delta_x = bx - ax
    delta_y = by - ay
    denominator = delta_x * delta_x + delta_y * delta_y
    if denominator <= _EPSILON:
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
    parameter = (
        (px - ax) * delta_x + (py - ay) * delta_y
    ) / denominator
    parameter = max(0.0, min(1.0, parameter))
    closest = (
        ax + delta_x * parameter,
        ay + delta_y * parameter,
    )
    return math.sqrt(
        (px - closest[0]) ** 2
        + (py - closest[1]) ** 2,
    )


def _screen_distance_to_polygon(
    point: ScreenPoint,
    polygon: tuple[ScreenPoint, ...],
) -> float:
    """计算点到凸屏幕多边形的距离，内部点距离为零。"""

    if len(polygon) < 3:
        raise ValueError("polygon 至少需要三个顶点")
    signs = []
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        edge = (end[0] - start[0], end[1] - start[1])
        offset = (point[0] - start[0], point[1] - start[1])
        signs.append(edge[0] * offset[1] - edge[1] * offset[0])
    has_positive = any(sign > _EPSILON for sign in signs)
    has_negative = any(sign < -_EPSILON for sign in signs)
    if not (has_positive and has_negative):
        return 0.0
    return min(
        _screen_distance_to_segment(
            point,
            polygon[index],
            polygon[(index + 1) % len(polygon)],
        )
        for index in range(len(polygon))
    )


def _screen_polygon_area(
    polygon: tuple[ScreenPoint, ...],
) -> float:
    """返回屏幕多边形的绝对面积。"""

    return abs(
        sum(
            start[0] * end[1] - end[0] * start[1]
            for start, end in zip(
                polygon,
                polygon[1:] + polygon[:1],
            )
        )
        * 0.5
    )


def _validate_viewport_size(width: int, height: int) -> None:
    """校验 viewport 尺寸。"""

    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("viewport_width 必须是正整数")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("viewport_height 必须是正整数")


def _finite_scalar(value: object, label: str) -> float:
    """把输入转换为有限浮点数。"""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} 必须是有限标量") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} 必须是有限标量")
    return result


def _finite_vec3(value: object, label: str) -> Vec3Tuple:
    """把输入转换为三个有限浮点数。"""

    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} 必须包含三个有限标量")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{label} 必须包含三个有限标量") from exc
    if len(components) != 3:
        raise ValueError(f"{label} 必须包含三个有限标量")
    result = tuple(
        _finite_scalar(component, f"{label}[{index}]")
        for index, component in enumerate(components)
    )
    return result  # type: ignore[return-value]


def _normalize(value: Vec3Tuple, label: str) -> Vec3Tuple:
    """返回归一化向量。"""

    length = math.sqrt(_dot(value, value))
    if length <= _EPSILON:
        raise ValueError(f"{label} 不能为零")
    return _scale(value, 1.0 / length)


def _dot(first: Vec3Tuple, second: Vec3Tuple) -> float:
    """计算两个三维向量的点积。"""

    return sum(first[index] * second[index] for index in range(3))


def _cross(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    """计算两个三维向量的叉积。"""

    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _add(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    """计算两个三维向量的和。"""

    return tuple(
        first[index] + second[index]
        for index in range(3)
    )  # type: ignore[return-value]


def _sub(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    """计算两个三维向量的差。"""

    return tuple(
        first[index] - second[index]
        for index in range(3)
    )  # type: ignore[return-value]


def _scale(value: Vec3Tuple, factor: float) -> Vec3Tuple:
    """计算向量和标量的乘积。"""

    return tuple(
        component * factor
        for component in value
    )  # type: ignore[return-value]


def _vec3_close(
    first: Vec3Tuple,
    second: Vec3Tuple,
) -> bool:
    """判断两个三维向量是否足够接近。"""

    return all(
        abs(first[index] - second[index]) <= 1.0e-6
        for index in range(3)
    )
