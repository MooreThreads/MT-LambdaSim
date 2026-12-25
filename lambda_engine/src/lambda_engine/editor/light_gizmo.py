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

"""Qt-independent 3D wireframe overlay, picking, and shape drag for v0.7 lights."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal

import ektro as ek
from lambdasim.entities.base import Entity
from lambdasim.rendering.types import (
    DirectionalLight,
    DiskLight,
    DomeLight,
    PointLight,
    RectLight,
    SphereLight,
    SupportedLight,
)
from lambdasim.scene.scene import Scene

from ..ui.camera_controller import ViewportCameraController
from ..ui.gizmo_controller import _screen_distance_to_segment
from ..ui.viewport_renderer import (
    GizmoMode,
    Vec3Tuple,
    ViewportLightGizmoRecord,
    ViewportLightHandleRecord,
    ViewportLightLineRecord,
)

LightKind = Literal["rect", "sphere", "disk", "point", "directional", "dome"]

LIGHT_KIND_LABELS: tuple[tuple[LightKind, str], ...] = (
    ("rect", "Rect Light"),
    ("sphere", "Sphere Light"),
    ("disk", "Disk Light"),
    ("point", "Point Light"),
    ("directional", "Directional Light"),
    ("dome", "Dome Light"),
)

_SELECTED_COLOR: Vec3Tuple = (1.0, 0.78, 0.12)
_UNSELECTED_COLOR: Vec3Tuple = (0.85, 0.62, 0.15)
_DISABLED_COLOR: Vec3Tuple = (0.45, 0.45, 0.48)
_HANDLE_COLOR: Vec3Tuple = (1.0, 0.72, 0.05)
_HANDLE_HOVER_COLOR: Vec3Tuple = (1.0, 0.9, 0.35)
_HANDLE_ACTIVE_COLOR: Vec3Tuple = (1.0, 1.0, 0.85)

_HANDLE_SIZE_PIXELS = 12.0
_CIRCLE_SEGMENTS = 48
_MIN_SHAPE_EXTENT = 1.0e-3
_POINT_CROSS_RADIUS = 0.22
_DIRECTIONAL_RAY_LENGTH = 1.2
_DIRECTIONAL_RAY_SPACING = 0.3
_ARROW_HEAD_RATIO = 0.18
_WORLD_AXES: tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _vec3_tuple(value: Any) -> Vec3Tuple:
    return (float(value[0]), float(value[1]), float(value[2]))


def _add(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    return (first[0] + second[0], first[1] + second[1], first[2] + second[2])


def _sub(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    return (first[0] - second[0], first[1] - second[1], first[2] - second[2])


def _scale(value: Vec3Tuple, factor: float) -> Vec3Tuple:
    return (value[0] * factor, value[1] * factor, value[2] * factor)


def _dot(first: Vec3Tuple, second: Vec3Tuple) -> float:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


def _cross(first: Vec3Tuple, second: Vec3Tuple) -> Vec3Tuple:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _unit_vec3(value: Vec3Tuple, fallback: Vec3Tuple) -> Vec3Tuple:
    length_sq = _dot(value, value)
    if not math.isfinite(length_sq) or length_sq <= 1.0e-12:
        return fallback
    inv_len = 1.0 / math.sqrt(length_sq)
    return _scale(value, inv_len)


def _orthonormal_frame(
    direction: Vec3Tuple,
    tangent_hint: Vec3Tuple | None = None,
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    """Return right-handed (axis_x, axis_y, axis_z) where -axis_z is the emission direction."""
    emission = _unit_vec3(direction, (0.0, 0.0, -1.0))
    axis_z = _scale(emission, -1.0)
    candidate = tangent_hint
    if candidate is None:
        candidate = (1.0, 0.0, 0.0) if abs(axis_z[0]) < 0.9 else (0.0, 1.0, 0.0)
    projected = _sub(candidate, _scale(axis_z, _dot(candidate, axis_z)))
    if _dot(projected, projected) <= 1.0e-10:
        fallback_ref = (1.0, 0.0, 0.0) if abs(axis_z[0]) < 0.9 else (0.0, 1.0, 0.0)
        projected = _sub(fallback_ref, _scale(axis_z, _dot(fallback_ref, axis_z)))
    axis_x = _unit_vec3(projected, (1.0, 0.0, 0.0))
    axis_y = _unit_vec3(_cross(axis_z, axis_x), (0.0, 1.0, 0.0))
    return axis_x, axis_y, axis_z


def _mat44_from_frame(
    origin: Vec3Tuple,
    axis_x: Vec3Tuple,
    axis_y: Vec3Tuple,
    axis_z: Vec3Tuple,
) -> ek.mat44:
    return ek.mat44(
        [
            [axis_x[0], axis_y[0], axis_z[0], origin[0]],
            [axis_x[1], axis_y[1], axis_z[1], origin[1]],
            [axis_x[2], axis_y[2], axis_z[2], origin[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def _closest_axis_parameter(
    axis_origin: Vec3Tuple,
    axis_dir: Vec3Tuple,
    ray_origin: Vec3Tuple,
    ray_dir: Vec3Tuple,
) -> float | None:
    axis = _unit_vec3(axis_dir, (1.0, 0.0, 0.0))
    ray = _unit_vec3(ray_dir, (0.0, 0.0, -1.0))
    dot_ar = _dot(axis, ray)
    denom = 1.0 - dot_ar * dot_ar
    if abs(denom) <= 1.0e-8:
        return None
    offset = _sub(axis_origin, ray_origin)
    return (dot_ar * _dot(ray, offset) - _dot(axis, offset)) / denom


def _circle_points(
    center: Vec3Tuple,
    axis_u: Vec3Tuple,
    axis_v: Vec3Tuple,
    radius: float,
) -> tuple[Vec3Tuple, ...]:
    step = 2.0 * math.pi / _CIRCLE_SEGMENTS
    return tuple(
        _add(
            center,
            _add(
                _scale(axis_u, math.cos(step * idx) * radius),
                _scale(axis_v, math.sin(step * idx) * radius),
            ),
        )
        for idx in range(_CIRCLE_SEGMENTS)
    )


def _arrow_lines(
    origin: Vec3Tuple,
    direction: Vec3Tuple,
    side_axis: Vec3Tuple,
    length: float,
    color: Vec3Tuple,
    width_pixels: float,
) -> tuple[ViewportLightLineRecord, ...]:
    tip = _add(origin, _scale(direction, length))
    head_len = max(length * _ARROW_HEAD_RATIO, 0.06)
    head_half = head_len * 0.55
    head_base = _sub(tip, _scale(direction, head_len))
    wing_a = _add(head_base, _scale(side_axis, head_half))
    wing_b = _sub(head_base, _scale(side_axis, head_half))
    return (
        ViewportLightLineRecord(points=(origin, tip), color=color, width_pixels=width_pixels),
        ViewportLightLineRecord(points=(wing_a, tip, wing_b), color=color, width_pixels=width_pixels),
    )


def _aabb_from_points(points: tuple[Vec3Tuple, ...], *, min_half_extent: float = 0.2) -> ek.AABB:
    min_x = min(point[0] for point in points)
    min_y = min(point[1] for point in points)
    min_z = min(point[2] for point in points)
    max_x = max(point[0] for point in points)
    max_y = max(point[1] for point in points)
    max_z = max(point[2] for point in points)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    cz = (min_z + max_z) * 0.5
    hx = max((max_x - min_x) * 0.5, min_half_extent)
    hy = max((max_y - min_y) * 0.5, min_half_extent)
    hz = max((max_z - min_z) * 0.5, min_half_extent)
    return ek.AABB(
        min=ek.vec3(cx - hx, cy - hy, cz - hz),
        max=ek.vec3(cx + hx, cy + hy, cz + hz),
    )


def scene_light_entities(scene: Scene) -> tuple[Entity, ...]:
    """Return light-kind entities in Scene registration order matching Scene.lights."""
    if not isinstance(scene, Scene):
        raise TypeError("scene must be a lambdasim Scene")
    return tuple(entity for entity in scene.entities if entity.kind == "light")


def scene_light_index(
    scene: Scene,
    entity: Entity,
) -> int | None:
    """Resolve the 0-based index in scene.lights corresponding to a light Entity."""
    if not isinstance(scene, Scene):
        raise TypeError("scene must be a lambdasim Scene")
    if not isinstance(entity, Entity):
        raise TypeError("entity must be a lambdasim Entity")
    if entity.kind != "light":
        return None
    for index, candidate in enumerate(scene_light_entities(scene)):
        if candidate is entity:
            return index if index < len(scene.lights) else None
    return None


def scene_light_for_entity(
    scene: Scene,
    entity: Entity,
) -> tuple[int, Any] | None:
    """Return (light_index, light_dataclass) for a light Entity, or None."""
    index = scene_light_index(scene, entity)
    if index is None:
        return None
    return (index, scene.lights[index])


def create_default_light(kind: LightKind) -> Any:
    """Construct a sensible default v0.7 light dataclass placed above the origin."""
    if kind == "rect":
        return RectLight(
            center=(0.0, 0.0, 2.5),
            size=(1.5, 1.5),
            dir=(0.0, 0.0, -1.0),
            area_tangent=(1.0, 0.0, 0.0),
            intensity=10.0,
            castShadow=True,
        )
    if kind == "sphere":
        return SphereLight(
            center=(0.0, 0.0, 2.5),
            radius=0.4,
            intensity=10.0,
            castShadow=True,
        )
    if kind == "disk":
        return DiskLight(
            center=(0.0, 0.0, 2.5),
            radius=0.75,
            dir=(0.0, 0.0, -1.0),
            intensity=10.0,
            castShadow=True,
        )
    if kind == "point":
        return PointLight(
            pos=(0.0, 0.0, 2.5),
            intensity=10.0,
            castShadow=True,
        )
    if kind == "directional":
        direction = _unit_vec3((0.3, -0.4, -0.866), (0.0, 0.0, -1.0))
        return DirectionalLight(
            dir=direction,
            intensity=3.0,
            angle=1.0,
            castShadow=True,
        )
    if kind == "dome":
        return DomeLight(
            color=(1.0, 1.0, 1.0),
            intensity=1.0,
        )
    raise ValueError(f"unsupported light kind: {kind!r}")


def light_gizmo_mode(light: Any) -> GizmoMode | None:
    """Return the generic RT Gizmo mode for one light ('rt'/'translate'/'rotate'/None)."""
    if not isinstance(light, SupportedLight):
        raise TypeError(f"unsupported light type: {type(light).__name__}")
    if isinstance(light, (RectLight, DiskLight)):
        return "rt"
    if isinstance(light, (SphereLight, PointLight)):
        return "translate"
    if isinstance(light, DirectionalLight):
        return "rotate"
    return None


def light_world_xform(light: Any) -> ek.mat44 | None:
    """Build a rigid world transform (-Z = emission dir, +X = tangent) for RT Gizmo display."""
    if not isinstance(light, SupportedLight):
        raise TypeError(f"unsupported light type: {type(light).__name__}")
    if isinstance(light, DomeLight):
        return None
    if isinstance(light, RectLight):
        axis_x, axis_y, axis_z = _orthonormal_frame(
            _vec3_tuple(light.dir),
            _vec3_tuple(light.area_tangent),
        )
        return _mat44_from_frame(_vec3_tuple(light.center), axis_x, axis_y, axis_z)
    if isinstance(light, DiskLight):
        axis_x, axis_y, axis_z = _orthonormal_frame(_vec3_tuple(light.dir))
        return _mat44_from_frame(_vec3_tuple(light.center), axis_x, axis_y, axis_z)
    if isinstance(light, DirectionalLight):
        axis_x, axis_y, axis_z = _orthonormal_frame(_vec3_tuple(light.dir))
        return _mat44_from_frame((0.0, 0.0, 0.0), axis_x, axis_y, axis_z)
    origin = _vec3_tuple(light.center) if isinstance(light, SphereLight) else _vec3_tuple(light.pos)
    return _mat44_from_frame(origin, _WORLD_AXES[0], _WORLD_AXES[1], _WORLD_AXES[2])


def apply_light_world_xform(
    light: Any,
    world_xform: ek.mat44,
) -> Any:
    """Return an updated light dataclass after an RT Gizmo move/rotate without numpy."""
    if not isinstance(light, SupportedLight):
        raise TypeError(f"unsupported light type: {type(light).__name__}")
    if not isinstance(world_xform, ek.mat44):
        raise TypeError("world_xform must be an ek.mat44")
    if isinstance(light, DomeLight):
        return light

    origin = (float(world_xform[0, 3]), float(world_xform[1, 3]), float(world_xform[2, 3]))
    col_x = (float(world_xform[0, 0]), float(world_xform[1, 0]), float(world_xform[2, 0]))
    col_z = (float(world_xform[0, 2]), float(world_xform[1, 2]), float(world_xform[2, 2]))
    axis_x = _unit_vec3(col_x, (1.0, 0.0, 0.0))
    axis_z = _unit_vec3(col_z, (0.0, 0.0, 1.0))
    emission = _scale(axis_z, -1.0)

    if isinstance(light, RectLight):
        tangent_proj = _sub(axis_x, _scale(axis_z, _dot(axis_x, axis_z)))
        tangent = _unit_vec3(tangent_proj, (1.0, 0.0, 0.0))
        return replace(light, center=origin, dir=emission, area_tangent=tangent)
    if isinstance(light, DiskLight):
        return replace(light, center=origin, dir=emission)
    if isinstance(light, SphereLight):
        return replace(light, center=origin)
    if isinstance(light, PointLight):
        return replace(light, pos=origin)
    return replace(light, dir=emission)


def light_bounds(light: Any) -> ek.AABB | None:
    """Return a world-space framing AABB for F-key focusing, or None for DomeLight."""
    if not isinstance(light, SupportedLight):
        raise TypeError(f"unsupported light type: {type(light).__name__}")
    if isinstance(light, DomeLight):
        return None
    if isinstance(light, RectLight):
        center = _vec3_tuple(light.center)
        width, height = max(float(light.size[0]), 0.0), max(float(light.size[1]), 0.0)
        axis_x, axis_y, axis_z = _orthonormal_frame(
            _vec3_tuple(light.dir),
            _vec3_tuple(light.area_tangent),
        )
        hw, hh = width * 0.5, height * 0.5
        dir_len = max(width, height) * 0.5
        points = (
            _add(_add(center, _scale(axis_x, -hw)), _scale(axis_y, -hh)),
            _add(_add(center, _scale(axis_x, hw)), _scale(axis_y, -hh)),
            _add(_add(center, _scale(axis_x, hw)), _scale(axis_y, hh)),
            _add(_add(center, _scale(axis_x, -hw)), _scale(axis_y, hh)),
            _add(center, _scale(axis_z, -dir_len)),
        )
        return _aabb_from_points(points)
    if isinstance(light, SphereLight):
        center = _vec3_tuple(light.center)
        radius = max(float(light.radius), 0.2)
        return ek.AABB(
            min=ek.vec3(center[0] - radius, center[1] - radius, center[2] - radius),
            max=ek.vec3(center[0] + radius, center[1] + radius, center[2] + radius),
        )
    if isinstance(light, DiskLight):
        center = _vec3_tuple(light.center)
        radius = max(float(light.radius), 0.2)
        axis_x, axis_y, axis_z = _orthonormal_frame(_vec3_tuple(light.dir))
        points = (
            _add(center, _scale(axis_x, -radius)),
            _add(center, _scale(axis_x, radius)),
            _add(center, _scale(axis_y, -radius)),
            _add(center, _scale(axis_y, radius)),
            _add(center, _scale(axis_z, -radius)),
        )
        return _aabb_from_points(points)
    if isinstance(light, PointLight):
        pos = _vec3_tuple(light.pos)
        return _aabb_from_points((pos,), min_half_extent=0.35)
    axis_x, axis_y, axis_z = _orthonormal_frame(_vec3_tuple(light.dir))
    emission = _scale(axis_z, -1.0)
    points = (
        (0.0, 0.0, 0.0),
        _scale(emission, _DIRECTIONAL_RAY_LENGTH),
        _scale(axis_x, _DIRECTIONAL_RAY_SPACING),
        _scale(axis_x, -_DIRECTIONAL_RAY_SPACING),
        _scale(axis_y, _DIRECTIONAL_RAY_SPACING),
        _scale(axis_y, -_DIRECTIONAL_RAY_SPACING),
    )
    return _aabb_from_points(points, min_half_extent=0.5)


def _wireframe_color(light: Any, *, selected: bool) -> Vec3Tuple:
    if not bool(getattr(light, "enable", True)):
        return _DISABLED_COLOR
    return _SELECTED_COLOR if selected else _UNSELECTED_COLOR


def _handle_color(*, hovered: bool, active: bool) -> Vec3Tuple:
    if active:
        return _HANDLE_ACTIVE_COLOR
    if hovered:
        return _HANDLE_HOVER_COLOR
    return _HANDLE_COLOR


def _build_light_lines_and_handles(
    light: Any,
    *,
    selected: bool,
    hovered_handle: str | None,
    active_handle: str | None,
) -> tuple[tuple[ViewportLightLineRecord, ...], tuple[ViewportLightHandleRecord, ...]]:
    color = _wireframe_color(light, selected=selected)
    width_px = 2.0 if selected else 1.5

    if isinstance(light, RectLight):
        return _build_rect_overlay(light, color, width_px, selected, hovered_handle, active_handle)
    if isinstance(light, SphereLight):
        return _build_sphere_overlay(light, color, width_px, selected, hovered_handle, active_handle)
    if isinstance(light, DiskLight):
        return _build_disk_overlay(light, color, width_px, selected, hovered_handle, active_handle)
    if isinstance(light, PointLight):
        return _build_point_overlay(light, color, width_px), ()
    if isinstance(light, DirectionalLight):
        return _build_directional_overlay(light, color, width_px), ()
    return (), ()


def _make_handles(
    entries: tuple[tuple[str, Vec3Tuple], ...],
    *,
    hovered_handle: str | None,
    active_handle: str | None,
) -> tuple[ViewportLightHandleRecord, ...]:
    return tuple(
        ViewportLightHandleRecord(
            handle_id=handle_id,
            world_position=position,
            color=_handle_color(
                hovered=hovered_handle == handle_id,
                active=active_handle == handle_id,
            ),
            size_pixels=_HANDLE_SIZE_PIXELS,
            hovered=hovered_handle == handle_id,
            active=active_handle == handle_id,
        )
        for handle_id, position in entries
    )


def _build_rect_overlay(
    light: RectLight,
    color: Vec3Tuple,
    width_px: float,
    selected: bool,
    hovered_handle: str | None,
    active_handle: str | None,
) -> tuple[tuple[ViewportLightLineRecord, ...], tuple[ViewportLightHandleRecord, ...]]:
    center = _vec3_tuple(light.center)
    width = max(float(light.size[0]), _MIN_SHAPE_EXTENT)
    height = max(float(light.size[1]), _MIN_SHAPE_EXTENT)
    axis_x, axis_y, axis_z = _orthonormal_frame(
        _vec3_tuple(light.dir),
        _vec3_tuple(light.area_tangent),
    )
    emission = _scale(axis_z, -1.0)
    hw, hh = width * 0.5, height * 0.5
    p00 = _add(_add(center, _scale(axis_x, -hw)), _scale(axis_y, -hh))
    p10 = _add(_add(center, _scale(axis_x, hw)), _scale(axis_y, -hh))
    p11 = _add(_add(center, _scale(axis_x, hw)), _scale(axis_y, hh))
    p01 = _add(_add(center, _scale(axis_x, -hw)), _scale(axis_y, hh))
    dir_len = max(max(width, height) * 0.5, 0.25)
    lines = (
        ViewportLightLineRecord(points=(p00, p10, p11, p01), color=color, width_pixels=width_px, closed=True),
        *_arrow_lines(center, emission, axis_x, dir_len, color, width_px),
    )
    if not selected:
        return lines, ()
    handles = _make_handles(
        (
            ("width_minus", _add(center, _scale(axis_x, -hw))),
            ("width_plus", _add(center, _scale(axis_x, hw))),
            ("height_minus", _add(center, _scale(axis_y, -hh))),
            ("height_plus", _add(center, _scale(axis_y, hh))),
        ),
        hovered_handle=hovered_handle,
        active_handle=active_handle,
    )
    return lines, handles


def _build_sphere_overlay(
    light: SphereLight,
    color: Vec3Tuple,
    width_px: float,
    selected: bool,
    hovered_handle: str | None,
    active_handle: str | None,
) -> tuple[tuple[ViewportLightLineRecord, ...], tuple[ViewportLightHandleRecord, ...]]:
    center = _vec3_tuple(light.center)
    radius = max(float(light.radius), _MIN_SHAPE_EXTENT)
    lines = tuple(
        ViewportLightLineRecord(
            points=_circle_points(center, axis_u, axis_v, radius),
            color=color,
            width_pixels=width_px,
            closed=True,
        )
        for axis_u, axis_v in (
            (_WORLD_AXES[0], _WORLD_AXES[1]),
            (_WORLD_AXES[1], _WORLD_AXES[2]),
            (_WORLD_AXES[0], _WORLD_AXES[2]),
        )
    )
    if not selected:
        return lines, ()
    handles = _make_handles(
        (
            ("radius_x_minus", _add(center, _scale(_WORLD_AXES[0], -radius))),
            ("radius_x_plus", _add(center, _scale(_WORLD_AXES[0], radius))),
            ("radius_y_minus", _add(center, _scale(_WORLD_AXES[1], -radius))),
            ("radius_y_plus", _add(center, _scale(_WORLD_AXES[1], radius))),
            ("radius_z_minus", _add(center, _scale(_WORLD_AXES[2], -radius))),
            ("radius_z_plus", _add(center, _scale(_WORLD_AXES[2], radius))),
        ),
        hovered_handle=hovered_handle,
        active_handle=active_handle,
    )
    return lines, handles


def _build_disk_overlay(
    light: DiskLight,
    color: Vec3Tuple,
    width_px: float,
    selected: bool,
    hovered_handle: str | None,
    active_handle: str | None,
) -> tuple[tuple[ViewportLightLineRecord, ...], tuple[ViewportLightHandleRecord, ...]]:
    center = _vec3_tuple(light.center)
    radius = max(float(light.radius), _MIN_SHAPE_EXTENT)
    axis_x, axis_y, axis_z = _orthonormal_frame(_vec3_tuple(light.dir))
    emission = _scale(axis_z, -1.0)
    dir_len = max(radius, 0.25)
    lines = (
        ViewportLightLineRecord(
            points=_circle_points(center, axis_x, axis_y, radius),
            color=color,
            width_pixels=width_px,
            closed=True,
        ),
        *_arrow_lines(center, emission, axis_x, dir_len, color, width_px),
    )
    if not selected:
        return lines, ()
    handles = _make_handles(
        (
            ("radius_u_minus", _add(center, _scale(axis_x, -radius))),
            ("radius_u_plus", _add(center, _scale(axis_x, radius))),
            ("radius_v_minus", _add(center, _scale(axis_y, -radius))),
            ("radius_v_plus", _add(center, _scale(axis_y, radius))),
        ),
        hovered_handle=hovered_handle,
        active_handle=active_handle,
    )
    return lines, handles


def _build_point_overlay(
    light: PointLight,
    color: Vec3Tuple,
    width_px: float,
) -> tuple[ViewportLightLineRecord, ...]:
    pos = _vec3_tuple(light.pos)
    r = _POINT_CROSS_RADIUS
    d = r * 0.6
    return (
        ViewportLightLineRecord(
            points=(_add(pos, (-r, 0.0, 0.0)), _add(pos, (r, 0.0, 0.0))),
            color=color,
            width_pixels=width_px,
        ),
        ViewportLightLineRecord(
            points=(_add(pos, (0.0, -r, 0.0)), _add(pos, (0.0, r, 0.0))),
            color=color,
            width_pixels=width_px,
        ),
        ViewportLightLineRecord(
            points=(_add(pos, (0.0, 0.0, -r)), _add(pos, (0.0, 0.0, r))),
            color=color,
            width_pixels=width_px,
        ),
        ViewportLightLineRecord(
            points=(
                _add(pos, (d, 0.0, 0.0)),
                _add(pos, (0.0, d, 0.0)),
                _add(pos, (-d, 0.0, 0.0)),
                _add(pos, (0.0, -d, 0.0)),
            ),
            color=color,
            width_pixels=width_px,
            closed=True,
        ),
    )


def _build_directional_overlay(
    light: DirectionalLight,
    color: Vec3Tuple,
    width_px: float,
) -> tuple[ViewportLightLineRecord, ...]:
    axis_x, axis_y, axis_z = _orthonormal_frame(_vec3_tuple(light.dir))
    emission = _scale(axis_z, -1.0)
    offsets = (
        (0.0, 0.0, 0.0),
        _scale(axis_x, _DIRECTIONAL_RAY_SPACING),
        _scale(axis_x, -_DIRECTIONAL_RAY_SPACING),
    )
    lines: list[ViewportLightLineRecord] = []
    for origin in offsets:
        lines.extend(_arrow_lines(origin, emission, axis_y, _DIRECTIONAL_RAY_LENGTH, color, width_px))
    return tuple(lines)


@dataclass(frozen=True, slots=True)
class LightShapeHandlePick:
    """Resolved shape handle pick for the currently selected light."""

    entity: Entity
    light_index: int
    handle_id: str
    distance_pixels: float


@dataclass(frozen=True, slots=True)
class _LightShapeDragSession:
    entity: Entity
    light_index: int
    handle_id: str
    center: Vec3Tuple
    axis_world: Vec3Tuple
    side_sign: float
    start_parameter: float
    start_size: tuple[float, float] | None
    start_radius: float | None


def _shape_drag_axis(
    light: Any,
    handle_id: str,
) -> tuple[Vec3Tuple, Vec3Tuple, float, tuple[float, float] | None, float | None] | None:
    side_sign = -1.0 if handle_id.endswith("_minus") else 1.0
    if isinstance(light, RectLight):
        axis_x, axis_y, _ = _orthonormal_frame(
            _vec3_tuple(light.dir),
            _vec3_tuple(light.area_tangent),
        )
        axis = axis_x if handle_id.startswith("width_") else axis_y
        size = (max(float(light.size[0]), _MIN_SHAPE_EXTENT), max(float(light.size[1]), _MIN_SHAPE_EXTENT))
        return (_vec3_tuple(light.center), axis, side_sign, size, None)
    if isinstance(light, SphereLight):
        axis_index = "xyz".index(handle_id[7])
        return (_vec3_tuple(light.center), _WORLD_AXES[axis_index], side_sign, None, float(light.radius))
    if isinstance(light, DiskLight):
        axis_x, axis_y, _ = _orthonormal_frame(_vec3_tuple(light.dir))
        axis = axis_x if handle_id.startswith("radius_u_") else axis_y
        return (_vec3_tuple(light.center), axis, side_sign, None, float(light.radius))
    return None


class LightGizmoControllerV07:
    """Build ViewportLightGizmoRecord overlays and handle wireframe pick / shape drag."""

    def __init__(
        self,
        camera: ViewportCameraController,
        *,
        pick_padding_pixels: float = 4.0,
        wireframe_pick_pixels: float = 10.0,
    ) -> None:
        if not isinstance(camera, ViewportCameraController):
            raise TypeError("camera must be a ViewportCameraController")
        padding = float(pick_padding_pixels)
        wire_pick = float(wireframe_pick_pixels)
        if not math.isfinite(padding) or padding < 0.0:
            raise ValueError("pick_padding_pixels must be non-negative and finite")
        if not math.isfinite(wire_pick) or wire_pick <= 0.0:
            raise ValueError("wireframe_pick_pixels must be positive and finite")
        self._camera = camera
        self._pick_padding_pixels = padding
        self._wireframe_pick_pixels = wire_pick
        self._hovered_handle: str | None = None
        self._session: _LightShapeDragSession | None = None

    @property
    def dragging(self) -> bool:
        return self._session is not None

    @property
    def hovered_handle(self) -> str | None:
        return self._hovered_handle

    def build_records(
        self,
        scene: Scene | None,
        *,
        selected_entity: Entity | None = None,
    ) -> tuple[ViewportLightGizmoRecord, ...]:
        """Generate constant light wireframes and selected-light shape handles."""
        if scene is None:
            return ()
        light_entities = scene_light_entities(scene)
        lights = scene.lights
        count = min(len(light_entities), len(lights))
        active_handle = None if self._session is None else self._session.handle_id
        records: list[ViewportLightGizmoRecord] = []
        for index in range(count):
            entity = light_entities[index]
            light = lights[index]
            if isinstance(light, DomeLight):
                continue
            is_selected = selected_entity is entity
            lines, handles = _build_light_lines_and_handles(
                light,
                selected=is_selected,
                hovered_handle=self._hovered_handle if is_selected else None,
                active_handle=active_handle if is_selected else None,
            )
            if not lines and not handles:
                continue
            records.append(
                ViewportLightGizmoRecord(
                    name=f"light-gizmo:{index}:{entity.name}",
                    light_id=entity.name,
                    lines=lines,
                    handles=handles,
                    visible=True,
                ),
            )
        return tuple(records)

    def pick_wireframe(
        self,
        scene: Scene | None,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> Entity | None:
        """Pick the closest visible light wireframe in screen space."""
        if scene is None or width <= 0 or height <= 0:
            return None
        screen_point = (float(x), float(y))
        light_entities = scene_light_entities(scene)
        lights = scene.lights
        count = min(len(light_entities), len(lights))
        best_entity: Entity | None = None
        best_distance = self._wireframe_pick_pixels

        for index in range(count):
            entity = light_entities[index]
            light = lights[index]
            if isinstance(light, DomeLight):
                continue
            lines, _ = _build_light_lines_and_handles(
                light,
                selected=False,
                hovered_handle=None,
                active_handle=None,
            )
            distance = self._lines_screen_distance(lines, screen_point, width, height)
            if distance is not None and distance <= best_distance:
                best_distance = distance
                best_entity = entity
        return best_entity

    def pick_handle(
        self,
        scene: Scene | None,
        selected_entity: Entity | None,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> LightShapeHandlePick | None:
        """Pick the nearest shape handle of the currently selected light."""
        if scene is None or selected_entity is None or width <= 0 or height <= 0:
            return None
        resolved = scene_light_for_entity(scene, selected_entity)
        if resolved is None:
            return None
        light_index, light = resolved
        _, handles = _build_light_lines_and_handles(
            light,
            selected=True,
            hovered_handle=None,
            active_handle=None,
        )
        if not handles:
            return None
        screen_point = (float(x), float(y))
        best: LightShapeHandlePick | None = None
        best_distance = float("inf")
        for handle in handles:
            projected = self._camera.project_world_to_screen(handle.world_position, width, height)
            if projected is None:
                continue
            distance = _screen_distance_to_segment(screen_point, projected, projected)
            threshold = handle.size_pixels * 0.5 + self._pick_padding_pixels
            if distance <= threshold and distance < best_distance:
                best_distance = distance
                best = LightShapeHandlePick(
                    entity=selected_entity,
                    light_index=light_index,
                    handle_id=handle.handle_id,
                    distance_pixels=distance,
                )
        return best

    def update_hover(
        self,
        scene: Scene | None,
        selected_entity: Entity | None,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> str | None:
        pick = self.pick_handle(scene, selected_entity, x, y, width, height)
        self._hovered_handle = None if pick is None else pick.handle_id
        return self._hovered_handle

    def clear_hover(self) -> bool:
        if self._hovered_handle is None:
            return False
        self._hovered_handle = None
        return True

    def begin_drag(
        self,
        scene: Scene | None,
        selected_entity: Entity | None,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> bool:
        if self._session is not None:
            raise RuntimeError("LightGizmoControllerV07 already has an active drag")
        pick = self.pick_handle(scene, selected_entity, x, y, width, height)
        if pick is None or scene is None:
            return False
        light = scene.lights[pick.light_index]
        axis_info = _shape_drag_axis(light, pick.handle_id)
        if axis_info is None:
            return False
        center, axis_world, side_sign, start_size, start_radius = axis_info
        ray_origin, ray_dir = self._camera.screen_ray(x, y, width, height)
        start_param = _closest_axis_parameter(center, axis_world, ray_origin, ray_dir)
        if start_param is None:
            return False
        self._hovered_handle = None
        self._session = _LightShapeDragSession(
            entity=pick.entity,
            light_index=pick.light_index,
            handle_id=pick.handle_id,
            center=center,
            axis_world=axis_world,
            side_sign=side_sign,
            start_parameter=start_param,
            start_size=start_size,
            start_radius=start_radius,
        )
        return True

    def update_drag(
        self,
        scene: Scene | None,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> Entity | None:
        """Update dragged Rect/Sphere/Disk size or radius via scene.update_light()."""
        session = self._session
        if session is None:
            raise RuntimeError("LightGizmoControllerV07 has no active drag")
        if scene is None:
            return None
        resolved = scene_light_for_entity(scene, session.entity)
        if resolved is None:
            return None
        light_index, current_light = resolved
        ray_origin, ray_dir = self._camera.screen_ray(x, y, width, height)
        current_param = _closest_axis_parameter(
            session.center,
            session.axis_world,
            ray_origin,
            ray_dir,
        )
        if current_param is None:
            return None
        delta = current_param - session.start_parameter
        updated = _apply_shape_drag(current_light, session, delta)
        if updated is None:
            return None
        scene.update_light(light_index, updated)
        return session.entity

    def end_drag(self) -> Entity | None:
        session = self._session
        self._session = None
        return None if session is None else session.entity

    def _lines_screen_distance(
        self,
        lines: tuple[ViewportLightLineRecord, ...],
        screen_point: tuple[float, float],
        width: int,
        height: int,
    ) -> float | None:
        best: float | None = None
        for line in lines:
            projected = [
                self._camera.project_world_to_screen(point, width, height)
                for point in line.points
            ]
            pair_count = len(projected) if line.closed else len(projected) - 1
            for index in range(pair_count):
                first = projected[index]
                second = projected[(index + 1) % len(projected)]
                if first is None or second is None:
                    continue
                distance = _screen_distance_to_segment(screen_point, first, second)
                if best is None or distance < best:
                    best = distance
        return best


def _apply_shape_drag(
    light: Any,
    session: _LightShapeDragSession,
    delta: float,
) -> Any | None:
    if isinstance(light, RectLight) and session.start_size is not None:
        is_width = session.handle_id.startswith("width_")
        base = session.start_size[0] if is_width else session.start_size[1]
        next_extent = max(base + 2.0 * session.side_sign * delta, _MIN_SHAPE_EXTENT)
        next_size = (
            (next_extent, session.start_size[1])
            if is_width
            else (session.start_size[0], next_extent)
        )
        return replace(light, size=next_size)
    if isinstance(light, (SphereLight, DiskLight)) and session.start_radius is not None:
        next_radius = max(session.start_radius + session.side_sign * delta, _MIN_SHAPE_EXTENT)
        return replace(light, radius=next_radius)
    return None


__all__ = [
    "LIGHT_KIND_LABELS",
    "LightGizmoControllerV07",
    "LightKind",
    "LightShapeHandlePick",
    "apply_light_world_xform",
    "create_default_light",
    "light_bounds",
    "light_gizmo_mode",
    "light_world_xform",
    "scene_light_entities",
    "scene_light_for_entity",
    "scene_light_index",
]
