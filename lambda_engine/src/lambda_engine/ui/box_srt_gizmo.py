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

"""Viewport-owned Box SRT state, shared handle geometry and one-face resizing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product
import math
from numbers import Real

import ektro as ek

from .camera_controller import ViewportCameraController
from .gizmo import Gizmo
from .gizmo_controller import (
    _closest_axis_parameter,
    _finite_scalar,
    _screen_distance_to_polygon,
    _screen_polygon_area,
    _validate_viewport_size,
)
from .viewport_renderer import (
    BoxFaceHandle,
    Mat44Tuple,
    Vec3Tuple,
    ViewportGizmoRecord,
    _gizmo_axes,
    _validate_gizmo_world_xform,
)


_BOX_FACES: dict[BoxFaceHandle, tuple[int, float]] = {
    "box_x_minus": (0, -1.0), "box_x_plus": (0, 1.0),
    "box_y_minus": (1, -1.0), "box_y_plus": (1, 1.0),
    "box_z_minus": (2, -1.0), "box_z_plus": (2, 1.0),
}
_MIN_SIZE = 1.0e-4


@dataclass(frozen=True)
class BoxSRTState:
    """Rigid world frame at the box center, plus three full scene-unit lengths."""

    world_xform: Mat44Tuple
    size: Vec3Tuple

    def __post_init__(self) -> None:
        world = _validate_gizmo_world_xform(self.world_xform, "BoxSRTState.world_xform")
        values = tuple(self.size)
        if len(values) != 3:
            raise ValueError("Box size must contain three lengths")
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
            raise TypeError("Box size must contain real scalars")
        try:
            size = tuple(float(value) for value in values)
        except OverflowError as exc:
            raise ValueError("Box size must be finite") from exc
        if any(not math.isfinite(value) or value < _MIN_SIZE for value in size):
            raise ValueError("Box size must be finite and at least 1e-4")
        object.__setattr__(self, "world_xform", world)
        object.__setattr__(self, "size", size)


class BoxSRTGizmo:
    """Compose the existing RT Gizmo with box dimensions and six face handles."""

    def __init__(
        self,
        name: str,
        *,
        state: BoxSRTState,
        size_pixels: float = 96.0,
        visible: bool = True,
        on_change: Callable[[BoxSRTState], None] | None = None,
    ) -> None:
        if not isinstance(state, BoxSRTState):
            raise TypeError("state must be a BoxSRTState")
        if on_change is not None and not callable(on_change):
            raise TypeError("on_change must be callable or None")
        self._size = state.size
        self._on_change = on_change
        self._hovered_face: BoxFaceHandle | None = None
        self._active_face: BoxFaceHandle | None = None
        self._transform_gizmo = Gizmo(
            name, world_xform=state.world_xform, mode="rt", space="local",
            size_pixels=size_pixels, visible=visible, on_change=self._on_transform_change,
        )

    @property
    def name(self) -> str:
        return self._transform_gizmo.name

    @property
    def state(self) -> BoxSRTState:
        return BoxSRTState(self._transform_gizmo.world_xform, self._size)

    @property
    def transform_gizmo(self) -> Gizmo:
        self.name  # Preserve the existing viewport-owned invalidation contract.
        return self._transform_gizmo

    @property
    def hovered_face(self) -> BoxFaceHandle | None:
        self.name
        return self._hovered_face

    @property
    def active_face(self) -> BoxFaceHandle | None:
        self.name
        return self._active_face

    def set_state(self, state: BoxSRTState) -> None:
        if not isinstance(state, BoxSRTState):
            raise TypeError("state must be a BoxSRTState")
        self._transform_gizmo.set_world_xform(state.world_xform)
        self._size = state.size

    def set_hovered_face(self, face: BoxFaceHandle | None) -> None:
        self.name
        if face is not None and face not in _BOX_FACES:
            raise ValueError(f"unknown Box face: {face!r}")
        self._hovered_face = face

    def begin_resize(self, face: BoxFaceHandle) -> None:
        self.name
        if face not in _BOX_FACES:
            raise ValueError(f"unknown Box face: {face!r}")
        if self._active_face is not None or self._transform_gizmo.dragging:
            raise RuntimeError("Box Gizmo already has an active drag")
        self._hovered_face = None
        self._active_face = face

    def end_resize(self) -> None:
        self.name
        self._active_face = None

    def notify_change(self) -> None:
        self.name
        if self._on_change is not None:
            self._on_change(self.state)

    def to_render_record(self) -> ViewportGizmoRecord:
        return replace(
            self._transform_gizmo.to_render_record(), box_size=self._size,
            hovered_box_face=self._hovered_face, active_box_face=self._active_face,
        )

    def _on_transform_change(self, world_xform: Mat44Tuple) -> None:
        self.notify_change()

    def _invalidate(self) -> None:
        self._on_change = None
        self._hovered_face = None
        self._active_face = None
        self._transform_gizmo._invalidate()


@dataclass(frozen=True)
class BoxFacePick:
    gizmo: BoxSRTGizmo
    face: BoxFaceHandle
    distance_pixels: float
    ray_depth: float


@dataclass(frozen=True)
class BoxResizeSession:
    gizmo: BoxSRTGizmo
    face: BoxFaceHandle
    start_state: BoxSRTState
    axis_index: int
    outward_axis: Vec3Tuple
    face_origin: Vec3Tuple
    start_parameter: float


class BoxResizeController:
    def __init__(self, camera: ViewportCameraController) -> None:
        self._camera = camera
        self._session: BoxResizeSession | None = None

    @property
    def active(self) -> bool:
        return self._session is not None

    @property
    def session(self) -> BoxResizeSession | None:
        return self._session

    def pick_face(
        self,
        gizmos: tuple[BoxSRTGizmo, ...],
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> BoxFacePick | None:
        _validate_viewport_size(viewport_width, viewport_height)
        screen = (_finite_scalar(screen_x, "screen_x"), _finite_scalar(screen_y, "screen_y"))
        if not gizmos:  # Normal for existing viewports that only have RT handles.
            return None
        ray_origin, ray_direction = self._camera.screen_ray(*screen, viewport_width, viewport_height)
        best: BoxFacePick | None = None
        # Flatten the box/face iteration so every rejection stays at one level.
        for gizmo, face in product(reversed(gizmos), _BOX_FACES):
            record = gizmo.to_render_record()
            if not record.visible:
                continue
            quad = _box_face_quad(
                record, face, viewport_height,
                world_length_for_pixels=self._camera.world_length_for_screen_pixels,
            )
            if quad is None:
                continue
            polygon = tuple(self._camera.project_world_to_screen(
                point, viewport_width, viewport_height,
            ) for point in quad)
            if any(point is None for point in polygon):
                continue
            if _screen_polygon_area(polygon) < 1.0:
                continue
            distance = _screen_distance_to_polygon(screen, polygon)
            if distance > 3.0:
                continue
            axis, sign = _BOX_FACES[face]
            outward = tuple(sign * value for value in _gizmo_axes(record.world_xform, "local")[axis])
            center = (ek.vec3d(*quad[0]) + ek.vec3d(*quad[2])) * 0.5
            if _closest_axis_parameter(tuple(center), outward, ray_origin, ray_direction) is None:
                continue
            depth = float(ek.math.dot(center - ek.vec3d(*ray_origin), ek.vec3d(*ray_direction)))
            if depth <= 0.0:
                continue
            if best is None or (distance, depth) < (best.distance_pixels, best.ray_depth):
                best = BoxFacePick(gizmo, face, distance, depth)
        return best

    def begin_drag(
        self,
        pick: BoxFacePick,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        if self.active:
            raise RuntimeError("Box resize already has an active session")
        state = pick.gizmo.state
        axis, sign = _BOX_FACES[pick.face]
        outward = tuple(sign * value for value in _gizmo_axes(state.world_xform, "local")[axis])
        center = ek.vec3d(state.world_xform[3], state.world_xform[7], state.world_xform[11])
        face_origin = tuple(center + ek.vec3d(*outward) * (state.size[axis] * 0.5))
        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x, screen_y, viewport_width, viewport_height,
        )
        parameter = _closest_axis_parameter(face_origin, outward, ray_origin, ray_direction)
        if parameter is None:
            return False
        pick.gizmo.begin_resize(pick.face)
        self._session = BoxResizeSession(
            pick.gizmo, pick.face, state, axis, outward, face_origin, parameter,
        )
        return True

    def update_drag(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        session = self._session
        if session is None:
            raise RuntimeError("Box resize has no active session")
        ray_origin, ray_direction = self._camera.screen_ray(
            screen_x, screen_y, viewport_width, viewport_height,
        )
        parameter = _closest_axis_parameter(
            session.face_origin, session.outward_axis, ray_origin, ray_direction,
        )
        if parameter is None:
            return True
        size = list(session.start_state.size)
        delta = parameter - session.start_parameter
        length = max(size[session.axis_index] + delta, _MIN_SIZE)
        center_delta = ek.vec3d(*session.outward_axis) * ((length - size[session.axis_index]) * 0.5)
        size[session.axis_index] = length
        world = list(session.start_state.world_xform)
        for row in range(3):
            world[row * 4 + 3] += center_delta[row]
        state = BoxSRTState(tuple(world), tuple(size))
        if state != session.gizmo.state:
            session.gizmo.set_state(state)
            session.gizmo.notify_change()
        return True

    def end_drag(self) -> None:
        session = self._session
        if session is None:
            return
        try:
            session.gizmo.end_resize()
        finally:
            self._session = None


def _box_wire_segments(
    record: ViewportGizmoRecord,
) -> tuple[tuple[Vec3Tuple, Vec3Tuple], ...]:
    if record.box_size is None:
        raise ValueError("Box wire geometry requires box_size")
    world = ek.mat44d([record.world_xform[i:i + 4] for i in range(0, 16, 4)])
    corners = [tuple((world @ ek.vec4d(
        *(factor * length for factor, length in zip(signs, record.box_size)), 1.0,
    ))[:3]) for signs in product((-0.5, 0.5), repeat=3)]
    return tuple((corners[index], corners[index ^ bit])
                 for index in range(8) for bit in (1, 2, 4) if index < index ^ bit)


def _box_face_quad(
    record: ViewportGizmoRecord,
    face: BoxFaceHandle,
    viewport_height: int,
    *,
    world_length_for_pixels: Callable[[Vec3Tuple, int, float], float | None],
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple, Vec3Tuple] | None:
    if record.box_size is None:
        raise ValueError("Box face geometry requires box_size")
    axis, sign = _BOX_FACES[face]
    axes = tuple(ek.vec3d(*value) for value in _gizmo_axes(record.world_xform, "local"))
    center = ek.vec3d(record.world_xform[3], record.world_xform[7], record.world_xform[11])
    center += axes[axis] * (sign * record.box_size[axis] * 0.5)
    half_size = world_length_for_pixels(tuple(center), viewport_height, 6.0)
    if half_size is None:
        return None
    u, v = axes[(axis + 1) % 3] * half_size, axes[(axis + 2) % 3] * half_size
    return tuple(tuple(center + u * a + v * b) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
