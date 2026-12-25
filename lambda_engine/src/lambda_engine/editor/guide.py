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

"""Visual Guide geometry records and depth-occluded screen-space picking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

import ektro as ek
from lambdasim.components.base import Component
from lambdasim.entities.base import Entity

Vec3Tuple = tuple[float, float, float]

_DEPTH_BIAS = 2.0 / (2**24 - 1)
_EPSILON = 1.0e-12


def _validate_non_empty_name(
    value: object,
    label: str,
) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def _validate_vec3_tuple(
    value: object,
    label: str,
) -> Vec3Tuple:
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-tuple of finite numbers")
    coords: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{label} coordinates must be real numbers")
        scalar = float(item)
        if not isfinite(scalar):
            raise ValueError(f"{label} coordinates must be finite")
        coords.append(scalar)
    return (coords[0], coords[1], coords[2])


def _validate_points(
    points: object,
    label: str,
) -> tuple[Vec3Tuple, ...]:
    if not isinstance(points, tuple):
        raise TypeError(f"{label} must be a tuple of 3D point tuples")
    return tuple(_validate_vec3_tuple(point, label) for point in points)


def _validate_index(
    index: object,
    upper_bound: int,
    label: str,
) -> int:
    if type(index) is not int:
        raise TypeError(f"{label} indices must be integers")
    if index < 0 or index >= upper_bound:
        raise IndexError(f"{label} index {index} is out of range for {upper_bound} point(s)")
    return index


def _validate_opacity(
    value: object,
    label: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    scalar = float(value)
    if not isfinite(scalar) or not 0.0 <= scalar <= 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1]")
    return scalar


def _validate_color(
    value: object,
    label: str,
) -> Vec3Tuple:
    color = _validate_vec3_tuple(value, label)
    if any(not 0.0 <= channel <= 1.0 for channel in color):
        raise ValueError(f"{label} channels must be in [0, 1]")
    return color


@dataclass(frozen=True, slots=True)
class PolyLineGuide:
    """Immutable local-space polyline geometry for a Visual Guide part."""

    name: str
    """Unique guide part identifier within its owning component."""

    points: tuple[Vec3Tuple, ...]
    """Local-space vertex positions in meters [m]."""

    edges: tuple[tuple[int, int], ...]
    """Vertex index pairs defining rendered and pickable line segments."""

    def __post_init__(self) -> None:
        _validate_non_empty_name(self.name, "PolyLineGuide.name")
        points = _validate_points(self.points, "PolyLineGuide.points")
        if not isinstance(self.edges, tuple):
            raise TypeError("PolyLineGuide.edges must be a tuple of index pairs")
        validated_edges: list[tuple[int, int]] = []
        point_count = len(points)
        for edge in self.edges:
            if not isinstance(edge, tuple) or len(edge) != 2:
                raise ValueError("PolyLineGuide edge must be a 2-tuple of vertex indices")
            first = _validate_index(edge[0], point_count, "PolyLineGuide.edges")
            second = _validate_index(edge[1], point_count, "PolyLineGuide.edges")
            validated_edges.append((first, second))
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "edges", tuple(validated_edges))


@dataclass(frozen=True, slots=True)
class TriangleGuide:
    """Immutable local-space translucent triangle mesh for a Visual Guide part."""

    name: str
    """Unique guide part identifier within its owning component."""

    points: tuple[Vec3Tuple, ...]
    """Local-space vertex positions in meters [m]."""

    triangles: tuple[tuple[int, int, int], ...]
    """Vertex index triples defining rendered and pickable triangles."""

    color: Vec3Tuple = (0.65, 0.65, 0.65)
    """Base RGB color with channels in [0, 1]."""

    opacity: float = 0.18
    """Base surface opacity in [0, 1]."""

    def __post_init__(self) -> None:
        _validate_non_empty_name(self.name, "TriangleGuide.name")
        points = _validate_points(self.points, "TriangleGuide.points")
        if not isinstance(self.triangles, tuple):
            raise TypeError("TriangleGuide.triangles must be a tuple of index triples")
        validated_triangles: list[tuple[int, int, int]] = []
        point_count = len(points)
        for triangle in self.triangles:
            if not isinstance(triangle, tuple) or len(triangle) != 3:
                raise ValueError("TriangleGuide triangle must be a 3-tuple of vertex indices")
            i0 = _validate_index(triangle[0], point_count, "TriangleGuide.triangles")
            i1 = _validate_index(triangle[1], point_count, "TriangleGuide.triangles")
            i2 = _validate_index(triangle[2], point_count, "TriangleGuide.triangles")
            validated_triangles.append((i0, i1, i2))
        color = _validate_color(self.color, "TriangleGuide.color")
        opacity = _validate_opacity(self.opacity, "TriangleGuide.opacity")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "triangles", tuple(validated_triangles))
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "opacity", opacity)


@dataclass(frozen=True, slots=True)
class GuideDrawRecord:
    """World-space guide draw record consumed by the renderer and screen-space picker."""

    entity: Entity | None
    """Owning Entity of the component, or None for a scene-root component."""

    xform_node_id: int | None
    """Mount XformNode index, or None when attached to the Scene or Entity root."""

    component: Component
    """Attached Component instance that emitted this guide."""

    guide: PolyLineGuide | TriangleGuide
    """Local-space guide geometry descriptor."""

    world_points: tuple[Vec3Tuple, ...]
    """World-space vertex positions [m] matching guide.points element-by-element."""

    selected: bool = False
    """Whether the guide part is highlighted as actively selected."""

    color_override: Vec3Tuple | None = None
    """Optional RGB override color in [0, 1]."""

    opacity: float = 1.0
    """Opacity override in [0, 1]; triangle guides fall back to guide.opacity when 1.0."""

    def __post_init__(self) -> None:
        if self.entity is not None and not isinstance(self.entity, Entity):
            raise TypeError("GuideDrawRecord.entity must be an Entity or None")
        if self.xform_node_id is not None and (type(self.xform_node_id) is not int or self.xform_node_id < 0):
            raise ValueError("GuideDrawRecord.xform_node_id must be a non-negative integer or None")
        if self.entity is None and self.xform_node_id is not None:
            raise ValueError("Scene root GuideDrawRecord must not carry xform_node_id")
        if not isinstance(self.component, Component):
            raise TypeError("GuideDrawRecord.component must be a Component")
        if not isinstance(self.guide, (PolyLineGuide, TriangleGuide)):
            raise TypeError("GuideDrawRecord.guide must be a PolyLineGuide or TriangleGuide")
        world_points = _validate_points(self.world_points, "GuideDrawRecord.world_points")
        if len(world_points) != len(self.guide.points):
            raise ValueError("GuideDrawRecord.world_points length must match guide.points")
        if type(self.selected) is not bool:
            raise TypeError("GuideDrawRecord.selected must be a bool")
        color_override = (
            None
            if self.color_override is None
            else _validate_color(self.color_override, "GuideDrawRecord.color_override")
        )
        opacity = _validate_opacity(self.opacity, "GuideDrawRecord.opacity")
        object.__setattr__(self, "world_points", world_points)
        object.__setattr__(self, "color_override", color_override)
        object.__setattr__(self, "opacity", opacity)


@dataclass(frozen=True, slots=True)
class GuidePickResult:
    """Screen-space guide pick hit identifying the mounted component and guide part."""

    entity: Entity | None
    """Owning Entity of the picked component, or None for a scene-root component."""

    xform_node_id: int | None
    """Mount XformNode index, or None when mounted at the Scene or Entity root."""

    component: Component
    """Picked Component instance."""

    guide_name: str
    """Picked guide part name."""

    def __post_init__(self) -> None:
        if self.entity is not None and not isinstance(self.entity, Entity):
            raise TypeError("GuidePickResult.entity must be an Entity or None")
        if self.xform_node_id is not None and (type(self.xform_node_id) is not int or self.xform_node_id < 0):
            raise ValueError("GuidePickResult.xform_node_id must be a non-negative integer or None")
        if self.entity is None and self.xform_node_id is not None:
            raise ValueError("Scene root GuidePickResult must not carry xform_node_id")
        if not isinstance(self.component, Component):
            raise TypeError("GuidePickResult.component must be a Component")
        _validate_non_empty_name(self.guide_name, "GuidePickResult.guide_name")


@dataclass(frozen=True, slots=True)
class _SegmentHit:
    record_index: int
    edge_index: int
    distance_squared: float
    depth: float


def _clip_segment_to_frustum(
    first: ek.vec4d,
    second: ek.vec4d,
) -> tuple[ek.vec4d, ek.vec4d] | None:
    enter = 0.0
    leave = 1.0
    planes = (
        (float(first[3] + sign * first[axis]), float(second[3] + sign * second[axis]))
        for axis in range(3)
        for sign in (-1.0, 1.0)
    )
    for start_dist, end_dist in planes:
        if start_dist < 0.0 and end_dist < 0.0:
            return None
        if start_dist < 0.0:
            enter = max(enter, start_dist / (start_dist - end_dist))
        if end_dist < 0.0:
            leave = min(leave, start_dist / (start_dist - end_dist))
        if enter > leave:
            return None
    delta = second - first
    return first + delta * enter, first + delta * leave


def _nearest_point_on_segment(
    start_px: tuple[float, float],
    end_px: tuple[float, float],
    cursor_px: tuple[float, float],
) -> tuple[tuple[float, float], float, float] | None:
    start = ek.vec2d(start_px[0], start_px[1])
    end = ek.vec2d(end_px[0], end_px[1])
    cursor = ek.vec2d(cursor_px[0], cursor_px[1])
    delta = end - start
    length_sq = float(ek.math.dot(delta, delta))
    if length_sq <= _EPSILON:
        return None
    t = min(1.0, max(0.0, float(ek.math.dot(cursor - start, delta)) / length_sq))
    nearest = start + delta * t
    offset = cursor - nearest
    return (float(nearest[0]), float(nearest[1])), float(ek.math.dot(offset, offset)), t


def _read_validated_depth(
    read_scene_depth: Callable[[int, int], float],
    pixel_x: int,
    pixel_y: int,
) -> float:
    depth = read_scene_depth(pixel_x, pixel_y)
    if isinstance(depth, bool) or not isinstance(depth, (int, float)):
        raise TypeError("scene depth must be a real number")
    scalar = float(depth)
    if not isfinite(scalar) or not 0.0 <= scalar <= 1.0:
        raise ValueError("scene depth must be finite and in [0, 1]")
    return scalar


def _evaluate_polyline_record(
    record_index: int,
    record: GuideDrawRecord,
    *,
    world_to_clip: ek.mat44d,
    screen_position: tuple[float, float],
    viewport_width: int,
    viewport_height: int,
    read_scene_depth: Callable[[int, int], float],
    radius_sq: float,
) -> _SegmentHit | None:
    guide = record.guide
    if not isinstance(guide, PolyLineGuide):
        return None

    clip_points = tuple(
        world_to_clip @ ek.vec4d(point[0], point[1], point[2], 1.0)
        for point in record.world_points
    )
    best: _SegmentHit | None = None
    best_key: tuple[float, float, int] | None = None

    for edge_index, (first_id, second_id) in enumerate(guide.edges):
        clipped = _clip_segment_to_frustum(clip_points[first_id], clip_points[second_id])
        if clipped is None:
            continue
        first_clip, second_clip = clipped
        first_w = float(first_clip[3])
        second_w = float(second_clip[3])
        if abs(first_w) <= _EPSILON or abs(second_w) <= _EPSILON:
            continue
        first_ndc = first_clip / first_w
        second_ndc = second_clip / second_w
        start_px = (
            (float(first_ndc[0]) + 1.0) * 0.5 * viewport_width,
            (1.0 - float(first_ndc[1])) * 0.5 * viewport_height,
        )
        end_px = (
            (float(second_ndc[0]) + 1.0) * 0.5 * viewport_width,
            (1.0 - float(second_ndc[1])) * 0.5 * viewport_height,
        )
        nearest_info = _nearest_point_on_segment(start_px, end_px, screen_position)
        if nearest_info is None:
            continue
        nearest_px, dist_sq, t = nearest_info
        if dist_sq > radius_sq:
            continue

        depth = ((1.0 - t) * float(first_ndc[2]) + t * float(second_ndc[2])) * 0.5 + 0.5
        sample_x = min(viewport_width - 1, max(0, int(round(nearest_px[0]))))
        sample_y = min(viewport_height - 1, max(0, int(round(nearest_px[1]))))
        scene_depth = _read_validated_depth(read_scene_depth, sample_x, sample_y)
        if depth > scene_depth + _DEPTH_BIAS:
            continue

        key = (dist_sq, depth, edge_index)
        if best_key is None or key < best_key:
            best_key = key
            best = _SegmentHit(record_index, edge_index, dist_sq, depth)
    return best


def _pick_segment_records(
    records: tuple[GuideDrawRecord, ...],
    *,
    world_to_clip: ek.mat44d,
    screen_position: tuple[float, float],
    viewport_width: int,
    viewport_height: int,
    read_scene_depth: Callable[[int, int], float],
    radius_pixels: float,
) -> _SegmentHit | None:
    radius_sq = radius_pixels * radius_pixels
    best: _SegmentHit | None = None
    best_key: tuple[float, float, int, int] | None = None

    for record_index, record in enumerate(records):
        hit = _evaluate_polyline_record(
            record_index,
            record,
            world_to_clip=world_to_clip,
            screen_position=screen_position,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            read_scene_depth=read_scene_depth,
            radius_sq=radius_sq,
        )
        if hit is None:
            continue
        key = (hit.distance_squared, hit.depth, hit.record_index, hit.edge_index)
        if best_key is None or key < best_key:
            best_key = key
            best = hit
    return best


def _intersect_ray_triangle(
    origin: ek.vec3d,
    direction: ek.vec3d,
    world_points: tuple[Vec3Tuple, ...],
    triangle: tuple[int, int, int],
) -> ek.vec3d | None:
    a = ek.vec3d(*world_points[triangle[0]])
    b = ek.vec3d(*world_points[triangle[1]])
    c = ek.vec3d(*world_points[triangle[2]])
    edge1 = b - a
    edge2 = c - a
    h = ek.math.cross(direction, edge2)
    determinant = float(ek.math.dot(edge1, h))
    if abs(determinant) <= _EPSILON:
        return None
    offset = origin - a
    u = float(ek.math.dot(offset, h)) / determinant
    if u < 0.0 or u > 1.0:
        return None
    q = ek.math.cross(offset, edge1)
    v = float(ek.math.dot(direction, q)) / determinant
    if v < 0.0 or u + v > 1.0:
        return None
    t = float(ek.math.dot(edge2, q)) / determinant
    if not 0.0 <= t <= 1.0:
        return None
    return origin + direction * t


def _evaluate_triangle_record(
    record: GuideDrawRecord,
    *,
    origin: ek.vec3d,
    direction: ek.vec3d,
    world_to_clip: ek.mat44d,
    max_depth: float,
) -> float | None:
    guide = record.guide
    if not isinstance(guide, TriangleGuide):
        return None
    best_depth: float | None = None
    for triangle in guide.triangles:
        point = _intersect_ray_triangle(origin, direction, record.world_points, triangle)
        if point is None:
            continue
        clip = world_to_clip @ ek.vec4d(float(point[0]), float(point[1]), float(point[2]), 1.0)
        clip_w = float(clip[3])
        if clip_w <= 0.0:
            continue
        depth = (float(clip[2]) / clip_w + 1.0) * 0.5
        if not 0.0 <= depth <= 1.0 or depth > max_depth:
            continue
        if best_depth is None or depth < best_depth:
            best_depth = depth
    return best_depth


def _pick_triangle_records(
    records: tuple[GuideDrawRecord, ...],
    *,
    world_to_clip: ek.mat44d,
    screen_position: tuple[float, float],
    viewport_width: int,
    viewport_height: int,
    read_scene_depth: Callable[[int, int], float],
) -> int | None:
    if not any(isinstance(record.guide, TriangleGuide) for record in records):
        return None

    inverse = ek.math.inverse(world_to_clip)
    x, y = screen_position
    ndc_x = 2.0 * x / viewport_width - 1.0
    ndc_y = 1.0 - 2.0 * y / viewport_height
    near = inverse @ ek.vec4d(ndc_x, ndc_y, -1.0, 1.0)
    far = inverse @ ek.vec4d(ndc_x, ndc_y, 1.0, 1.0)
    near_w = float(near[3])
    far_w = float(far[3])
    if abs(near_w) <= _EPSILON or abs(far_w) <= _EPSILON:
        return None

    origin = ek.vec3d(float(near[0]) / near_w, float(near[1]) / near_w, float(near[2]) / near_w)
    end = ek.vec3d(float(far[0]) / far_w, float(far[1]) / far_w, float(far[2]) / far_w)
    direction = end - origin

    sample_x = min(viewport_width - 1, max(0, int(round(x))))
    sample_y = min(viewport_height - 1, max(0, int(round(y))))
    max_depth = _read_validated_depth(read_scene_depth, sample_x, sample_y) + _DEPTH_BIAS

    best_index: int | None = None
    best_depth: float | None = None
    for record_index, record in enumerate(records):
        depth = _evaluate_triangle_record(
            record,
            origin=origin,
            direction=direction,
            world_to_clip=world_to_clip,
            max_depth=max_depth,
        )
        if depth is None:
            continue
        if best_depth is None or depth < best_depth:
            best_depth = depth
            best_index = record_index
    return best_index


def _validate_pick_inputs(
    records: tuple[GuideDrawRecord, ...],
    *,
    world_to_clip: ek.mat44d,
    screen_position: tuple[float, float],
    viewport_width: int,
    viewport_height: int,
    read_scene_depth: Callable[[int, int], float],
    radius_pixels: float,
) -> tuple[float, float]:
    if not isinstance(records, tuple):
        raise TypeError("records must be a tuple of GuideDrawRecord values")
    if any(not isinstance(record, GuideDrawRecord) for record in records):
        raise TypeError("records must contain only GuideDrawRecord instances")
    if type(viewport_width) is not int or type(viewport_height) is not int:
        raise TypeError("viewport dimensions must be integers")
    if viewport_width <= 0 or viewport_height <= 0:
        raise ValueError("guide viewport dimensions must be positive")
    if not isinstance(screen_position, tuple) or len(screen_position) != 2:
        raise ValueError("guide screen position must be a 2-tuple of finite coordinates")
    sx, sy = screen_position
    if (
        isinstance(sx, bool)
        or isinstance(sy, bool)
        or not isinstance(sx, (int, float))
        or not isinstance(sy, (int, float))
    ):
        raise TypeError("guide screen position coordinates must be real numbers")
    pos = (float(sx), float(sy))
    if not isfinite(pos[0]) or not isfinite(pos[1]):
        raise ValueError("guide screen position must contain two finite coordinates")
    if not 0.0 <= pos[0] < viewport_width or not 0.0 <= pos[1] < viewport_height:
        raise ValueError("guide screen position is outside the viewport")
    if isinstance(radius_pixels, bool) or not isinstance(radius_pixels, (int, float)):
        raise TypeError("guide pick radius must be a real number")
    if not isfinite(float(radius_pixels)) or float(radius_pixels) <= 0.0:
        raise ValueError("guide pick radius must be finite and positive")
    if not isinstance(world_to_clip, ek.mat44d):
        raise TypeError("guide projection must be ek.mat44d")
    if not all(isfinite(float(world_to_clip[row, col])) for row in range(4) for col in range(4)):
        raise ValueError("guide projection must be finite")
    if not callable(read_scene_depth):
        raise TypeError("read_scene_depth must be callable")
    return pos


def pick_guide_records(
    records: tuple[GuideDrawRecord, ...],
    *,
    world_to_clip: ek.mat44d,
    screen_position: tuple[float, float],
    viewport_width: int,
    viewport_height: int,
    read_scene_depth: Callable[[int, int], float],
    radius_pixels: float = 4.0,
) -> GuidePickResult | None:
    """Pick the nearest unoccluded Visual Guide at a logical viewport coordinate.

    Polyline segments are tested first with frustum clipping and pixel-radius distance
    ranking; triangle faces are tested only when no segment hits. Both stages reject hits
    occluded behind the scene depth buffer read through ``read_scene_depth``.

    Args:
        records: Visible world-space guide draw records to test.
        world_to_clip: Projection-view clip matrix as ``ek.mat44d``.
        screen_position: Logical pixel coordinate ``(x, y)`` with top-left origin.
        viewport_width: Positive logical viewport width in pixels.
        viewport_height: Positive logical viewport height in pixels.
        read_scene_depth: Callback returning depth in ``[0, 1]`` for logical pixel ``(x, y)``.
        radius_pixels: Positive segment hit tolerance radius in logical pixels.

    Returns:
        The winning ``GuidePickResult``, or ``None`` when no visible guide is hit.
    """
    pos = _validate_pick_inputs(
        records,
        world_to_clip=world_to_clip,
        screen_position=screen_position,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        read_scene_depth=read_scene_depth,
        radius_pixels=radius_pixels,
    )
    if not records:
        return None

    segment_hit = _pick_segment_records(
        records,
        world_to_clip=world_to_clip,
        screen_position=pos,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        read_scene_depth=read_scene_depth,
        radius_pixels=float(radius_pixels),
    )
    if segment_hit is not None:
        record = records[segment_hit.record_index]
        return GuidePickResult(
            entity=record.entity,
            xform_node_id=record.xform_node_id,
            component=record.component,
            guide_name=record.guide.name,
        )

    face_index = _pick_triangle_records(
        records,
        world_to_clip=world_to_clip,
        screen_position=pos,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        read_scene_depth=read_scene_depth,
    )
    if face_index is None:
        return None
    record = records[face_index]
    return GuidePickResult(
        entity=record.entity,
        xform_node_id=record.xform_node_id,
        component=record.component,
        guide_name=record.guide.name,
    )


def _extend_aabb_points(
    bounds: ek.AABB | None,
    world_points: tuple[Vec3Tuple, ...],
) -> ek.AABB | None:
    if not world_points:
        return bounds
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for px, py, pz in world_points:
        x = float(px)
        y = float(py)
        z = float(pz)
        if not (isfinite(x) and isfinite(y) and isfinite(z)):
            raise ValueError("GuideDrawRecord.world_points must contain finite coordinates")
        xs.append(x)
        ys.append(y)
        zs.append(z)
    lo = ek.vec3(min(xs), min(ys), min(zs))
    hi = ek.vec3(max(xs), max(ys), max(zs))
    if bounds is None:
        return ek.AABB(min=lo, max=hi)
    return ek.AABB(
        min=ek.vec3(
            min(float(bounds.min[0]), float(lo[0])),
            min(float(bounds.min[1]), float(lo[1])),
            min(float(bounds.min[2]), float(lo[2])),
        ),
        max=ek.vec3(
            max(float(bounds.max[0]), float(hi[0])),
            max(float(bounds.max[1]), float(hi[1])),
            max(float(bounds.max[2]), float(hi[2])),
        ),
    )


def guide_bounds_from_records(
    records: Sequence[GuideDrawRecord],
) -> ek.AABB | None:
    """Compute a world-space ek.AABB enclosing all points in records, or None when empty."""
    bounds: ek.AABB | None = None
    for record in records:
        if not isinstance(record, GuideDrawRecord):
            raise TypeError("records must contain GuideDrawRecord items")
        bounds = _extend_aabb_points(bounds, record.world_points)
    return bounds


__all__ = [
    "GuideDrawRecord",
    "GuidePickResult",
    "PolyLineGuide",
    "TriangleGuide",
    "Vec3Tuple",
    "guide_bounds_from_records",
    "pick_guide_records",
]
