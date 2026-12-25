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

"""Read-only navigation mesh construction, AABB obstacle filtering, and path planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math
from typing import TYPE_CHECKING

import ektro as ek

from lambdasim.navigation.kernels import mark_point_obstacles_from_aabbs_kernel
from lambdasim.navigation.path_follower import WaypointPath2D

if TYPE_CHECKING:
    from lambdasim.entities.base import Entity

_GEOMETRY_EPSILON = 1.0e-6
_PLANE_TOLERANCE = 1.0e-4
_CLEARANCE_BISECTION_STEPS = 64
_PlanePoint = tuple[float, float]


@dataclass(frozen=True, slots=True)
class NavigationPath:
    """Immutable 3D world-space navigation route returned by ``NavigationMesh``."""

    found: bool
    """Whether a valid walkable corridor exists between start and goal."""
    points: tuple[ek.vec3, ...]
    """Ordered funnel-smoothed world 3D waypoints [m] along the navigation plane."""
    polygon_ids: tuple[int, ...]
    """Ordered walkable polygon IDs traversed from start to goal."""
    length: float
    """Total Euclidean 3D polyline length [m]; ``0.0`` when not found or single-point."""

    def to_waypoint_path(
        self,
        *,
        closed: bool = False,
        final_yaw: float | None = None,
    ) -> WaypointPath2D:
        """Project world 3D route points to a deduplicated world XY ``WaypointPath2D``.

        Args:
            closed: Whether to interpret the projected points as a closed loop.
            final_yaw: Optional terminal world yaw angle [rad] aligned upon arrival.

        Returns:
            Immutable ``WaypointPath2D`` in world XY meters.

        Raises:
            ValueError: If ``self.found`` is ``False`` or fewer than 2 distinct XY points remain.
        """
        if not self.found:
            raise ValueError("cannot convert an unfound NavigationPath to WaypointPath2D")
        projected: list[tuple[float, float]] = []
        for point in self.points:
            xy = (float(point[0]), float(point[1]))
            if projected and math.hypot(xy[0] - projected[-1][0], xy[1] - projected[-1][1]) <= _GEOMETRY_EPSILON:
                continue
            projected.append(xy)
        if closed and len(projected) >= 2:
            if math.hypot(projected[-1][0] - projected[0][0], projected[-1][1] - projected[0][1]) <= _GEOMETRY_EPSILON:
                projected.pop()
        return WaypointPath2D(points=tuple(projected), closed=closed, final_yaw=final_yaw)


@dataclass(frozen=True, slots=True)
class _Portal:
    vertex_a: int
    vertex_b: int


@dataclass(frozen=True, slots=True)
class _NavigationLink:
    neighbor_polygon: int
    portal_id: int
    left_vertex: int
    right_vertex: int


@dataclass(frozen=True, slots=True)
class _DirectedPortal:
    left: ek.vec3
    right: ek.vec3


@dataclass(frozen=True, slots=True)
class _NavigationFrame:
    origin: ek.vec3
    u: ek.vec3
    v: ek.vec3
    normal: ek.vec3


def _require_nonnegative_padding(
    padding: float,
    *,
    label: str = "padding",
) -> float:
    if isinstance(padding, bool) or not isinstance(padding, (int, float)):
        raise ValueError(f"{label} must be a finite scalar >= 0 [m], got {padding!r}")
    value = float(padding)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be a finite scalar >= 0 [m], got {padding!r}")
    return value


def _inflate_aabb_xy(
    box: ek.AABB,
    padding: float,
) -> ek.AABB:
    if not isinstance(box, ek.AABB):
        raise TypeError("obstacle_aabbs entries must be ek.AABB instances")
    lo = box.min
    hi = box.max
    return ek.AABB(
        min=ek.vec3(float(lo[0]) - padding, float(lo[1]) - padding, float(lo[2])),
        max=ek.vec3(float(hi[0]) + padding, float(hi[1]) + padding, float(hi[2])),
    )


def collect_obstacle_aabbs(
    entities: Sequence[Entity],
    *,
    padding: float = 0.0,
) -> tuple[ek.AABB, ...]:
    """Collect visible world-space AABBs from entities and inflate XY bounds by ``padding`` [m].

    Entities whose ``world_bounds`` is ``None`` (hidden or empty geometry) are skipped.

    Args:
        entities: Sequence of scene entities treated as static obstacles.
        padding: Non-negative XY inflation radius [m] added to each AABB minimum and maximum.

    Returns:
        Tuple of inflated world-space ``ek.AABB`` volumes.
    """
    pad = _require_nonnegative_padding(padding, label="padding")
    if isinstance(entities, (str, bytes, bytearray)) or not isinstance(entities, Sequence):
        raise TypeError("entities must be a sequence of Entity handles")
    collected: list[ek.AABB] = []
    for entity in entities:
        bounds = entity.world_bounds
        if bounds is None:
            continue
        collected.append(_inflate_aabb_xy(bounds, pad))
    return tuple(collected)


def _as_vec3(value: object) -> ek.vec3:
    if isinstance(value, ek.vec3):
        return ek.vec3(float(value[0]), float(value[1]), float(value[2]))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) and len(value) == 3:
        return ek.vec3(float(value[0]), float(value[1]), float(value[2]))
    raise ValueError("vec3 value must contain three scalars")


def _distance_3d(a: ek.vec3, b: ek.vec3) -> float:
    return math.sqrt(
        (float(a[0]) - float(b[0])) ** 2
        + (float(a[1]) - float(b[1])) ** 2
        + (float(a[2]) - float(b[2])) ** 2,
    )


def _polyline_length(points: tuple[ek.vec3, ...]) -> float:
    total = 0.0
    for first, second in zip(points, points[1:]):
        total += _distance_3d(first, second)
    return total


def _dot_3d(a: ek.vec3, b: ek.vec3) -> float:
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])


def _cross_3d(a: ek.vec3, b: ek.vec3) -> ek.vec3:
    return ek.vec3(
        float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
        float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
        float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
    )


def _normalize_3d(value: ek.vec3) -> ek.vec3:
    norm = math.sqrt(_dot_3d(value, value))
    if norm <= _GEOMETRY_EPSILON:
        raise ValueError("navigation plane basis is degenerate")
    return ek.vec3(float(value[0]) / norm, float(value[1]) / norm, float(value[2]) / norm)


def _cross_2d(origin: _PlanePoint, a: _PlanePoint, b: _PlanePoint) -> float:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def _same_point_2d(a: _PlanePoint, b: _PlanePoint) -> bool:
    return abs(a[0] - b[0]) <= _GEOMETRY_EPSILON and abs(a[1] - b[1]) <= _GEOMETRY_EPSILON


def _lerp_2d(a: _PlanePoint, b: _PlanePoint, t: float) -> _PlanePoint:
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _project_point(frame: _NavigationFrame, point: ek.vec3) -> _PlanePoint:
    rel = ek.vec3(
        float(point[0]) - float(frame.origin[0]),
        float(point[1]) - float(frame.origin[1]),
        float(point[2]) - float(frame.origin[2]),
    )
    return (_dot_3d(rel, frame.u), _dot_3d(rel, frame.v))


def _unproject_point(frame: _NavigationFrame, point: _PlanePoint) -> ek.vec3:
    return ek.vec3(
        float(frame.origin[0]) + point[0] * float(frame.u[0]) + point[1] * float(frame.v[0]),
        float(frame.origin[1]) + point[0] * float(frame.u[1]) + point[1] * float(frame.v[1]),
        float(frame.origin[2]) + point[0] * float(frame.u[2]) + point[1] * float(frame.v[2]),
    )


def _polygon_normal(
    vertices: tuple[int, ...],
    positions: tuple[ek.vec3, ...],
) -> ek.vec3:
    nx = 0.0
    ny = 0.0
    nz = 0.0
    count = len(vertices)
    for idx, vid in enumerate(vertices):
        cur = positions[vid]
        nxt = positions[vertices[(idx + 1) % count]]
        nx += (float(cur[1]) - float(nxt[1])) * (float(cur[2]) + float(nxt[2]))
        ny += (float(cur[2]) - float(nxt[2])) * (float(cur[0]) + float(nxt[0]))
        nz += (float(cur[0]) - float(nxt[0])) * (float(cur[1]) + float(nxt[1]))
    return _normalize_3d(ek.vec3(nx, ny, nz))


def _infer_navigation_frame(
    polygons: tuple[tuple[int, ...], ...],
    positions: tuple[ek.vec3, ...],
) -> _NavigationFrame:
    if not polygons:
        raise ValueError("navigation mesh requires at least one walkable polygon")
    normal: ek.vec3 | None = None
    origin = positions[polygons[0][0]]
    for polygon in polygons:
        try:
            normal = _polygon_normal(polygon, positions)
            origin = positions[polygon[0]]
            break
        except ValueError:
            continue
    if normal is None:
        raise ValueError("polygon normal is degenerate")

    reference = ek.vec3(1.0, 0.0, 0.0)
    if abs(_dot_3d(reference, normal)) > 0.9:
        reference = ek.vec3(0.0, 1.0, 0.0)
    u = _normalize_3d(_cross_3d(reference, normal))
    v = _normalize_3d(_cross_3d(normal, u))
    return _NavigationFrame(origin=origin, u=u, v=v, normal=normal)


def _validate_coplanar(
    frame: _NavigationFrame,
    positions: tuple[ek.vec3, ...],
    polygons: tuple[tuple[int, ...], ...],
) -> None:
    used_vertices = {vid for poly in polygons for vid in poly}
    for vid in used_vertices:
        pos = positions[vid]
        rel = ek.vec3(
            float(pos[0]) - float(frame.origin[0]),
            float(pos[1]) - float(frame.origin[1]),
            float(pos[2]) - float(frame.origin[2]),
        )
        if abs(_dot_3d(rel, frame.normal)) > _PLANE_TOLERANCE:
            raise ValueError("walkable polygons must be coplanar")


def _polygon_area_2d(
    vertices: tuple[int, ...],
    positions: tuple[_PlanePoint, ...],
) -> float:
    area = 0.0
    count = len(vertices)
    for idx, vid in enumerate(vertices):
        cur = positions[vid]
        nxt = positions[vertices[(idx + 1) % count]]
        area += cur[0] * nxt[1] - nxt[0] * cur[1]
    return 0.5 * area


def _validate_convex_polygon(
    polygon_id: int,
    vertices: tuple[int, ...],
    positions: tuple[_PlanePoint, ...],
) -> None:
    if abs(_polygon_area_2d(vertices, positions)) <= _GEOMETRY_EPSILON:
        raise ValueError(f"polygon {polygon_id} is degenerate in the navigation plane")
    turn_sign = 0
    count = len(vertices)
    for idx in range(count):
        prev_p = positions[vertices[idx - 1]]
        cur_p = positions[vertices[idx]]
        next_p = positions[vertices[(idx + 1) % count]]
        turn = _cross_2d(cur_p, next_p, prev_p)
        if abs(turn) <= _GEOMETRY_EPSILON:
            continue
        cur_sign = 1 if turn > 0.0 else -1
        if turn_sign == 0:
            turn_sign = cur_sign
            continue
        if turn_sign != cur_sign:
            raise ValueError(f"polygon {polygon_id} is not convex in the navigation plane")


def _point_in_polygon_2d(
    point: _PlanePoint,
    vertices: tuple[int, ...],
    positions: tuple[_PlanePoint, ...],
) -> bool:
    side = 0
    count = len(vertices)
    for idx, vid in enumerate(vertices):
        start_p = positions[vid]
        end_p = positions[vertices[(idx + 1) % count]]
        cross = _cross_2d(start_p, end_p, point)
        if abs(cross) <= _GEOMETRY_EPSILON:
            continue
        cur_side = 1 if cross > 0.0 else -1
        if side == 0:
            side = cur_side
            continue
        if side != cur_side:
            return False
    return True


def _orient_portal(
    polygon_a: int,
    polygon_b: int,
    vertex_a: int,
    vertex_b: int,
    positions: tuple[_PlanePoint, ...],
    centroids: tuple[_PlanePoint, ...],
) -> tuple[int, int]:
    start_c = centroids[polygon_a]
    end_c = centroids[polygon_b]
    edge_a = positions[vertex_a]
    edge_b = positions[vertex_b]
    midpoint = (0.5 * (edge_a[0] + edge_b[0]), 0.5 * (edge_a[1] + edge_b[1]))
    side_a = (end_c[0] - start_c[0]) * (edge_a[1] - midpoint[1]) - (end_c[1] - start_c[1]) * (edge_a[0] - midpoint[0])
    if side_a > 0.0:
        return vertex_a, vertex_b
    return vertex_b, vertex_a


def _closest_point_on_segment_2d(
    point: _PlanePoint,
    edge_start: _PlanePoint,
    edge_end: _PlanePoint,
) -> tuple[float, _PlanePoint]:
    ex = edge_end[0] - edge_start[0]
    ey = edge_end[1] - edge_start[1]
    len_sq = ex * ex + ey * ey
    if len_sq <= _GEOMETRY_EPSILON:
        closest = edge_start
    else:
        proj = ((point[0] - edge_start[0]) * ex + (point[1] - edge_start[1]) * ey) / len_sq
        proj = min(max(proj, 0.0), 1.0)
        closest = (edge_start[0] + proj * ex, edge_start[1] + proj * ey)
    dx = point[0] - closest[0]
    dy = point[1] - closest[1]
    return dx * dx + dy * dy, closest


def _point_segment_distance_2d(
    point: _PlanePoint,
    edge_start: _PlanePoint,
    edge_end: _PlanePoint,
) -> float:
    dist_sq, _ = _closest_point_on_segment_2d(point, edge_start, edge_end)
    return math.sqrt(dist_sq)


def _portal_clearance_at_t(
    portal: tuple[_PlanePoint, _PlanePoint],
    t: float,
    edge_ids: tuple[int, ...],
    unshared_edges: tuple[tuple[int, int, int], ...],
    positions: tuple[_PlanePoint, ...],
) -> float:
    point = _lerp_2d(portal[0], portal[1], t)
    return min(
        _point_segment_distance_2d(point, positions[unshared_edges[eid][1]], positions[unshared_edges[eid][2]])
        for eid in edge_ids
    )


def _find_portal_max_clearance(
    portal: tuple[_PlanePoint, _PlanePoint],
    left_edge_ids: tuple[int, ...],
    right_edge_ids: tuple[int, ...],
    unshared_edges: tuple[tuple[int, int, int], ...],
    positions: tuple[_PlanePoint, ...],
) -> tuple[float, float]:
    if not right_edge_ids:
        t_at_max = 1.0
    elif not left_edge_ids:
        t_at_max = 0.0
    else:
        lower = 0.0
        upper = 1.0
        for _ in range(_CLEARANCE_BISECTION_STEPS):
            mid = 0.5 * (lower + upper)
            left_c = _portal_clearance_at_t(portal, mid, left_edge_ids, unshared_edges, positions)
            right_c = _portal_clearance_at_t(portal, mid, right_edge_ids, unshared_edges, positions)
            if left_c < right_c:
                lower = mid
            else:
                upper = mid
        t_at_max = 0.5 * (lower + upper)
    max_clearance = _portal_clearance_at_t(portal, t_at_max, left_edge_ids + right_edge_ids, unshared_edges, positions)
    return t_at_max, max_clearance


def _find_valid_t_interval(
    portal: tuple[_PlanePoint, _PlanePoint],
    left_edge_ids: tuple[int, ...],
    right_edge_ids: tuple[int, ...],
    target_clearance: float,
    unshared_edges: tuple[tuple[int, int, int], ...],
    positions: tuple[_PlanePoint, ...],
) -> tuple[float, float]:
    t_min = 0.0
    if left_edge_ids:
        lower = 0.0
        upper = 1.0
        for _ in range(_CLEARANCE_BISECTION_STEPS):
            mid = 0.5 * (lower + upper)
            if _portal_clearance_at_t(portal, mid, left_edge_ids, unshared_edges, positions) < target_clearance:
                lower = mid
            else:
                upper = mid
        t_min = upper

    t_max = 1.0
    if right_edge_ids:
        lower = 0.0
        upper = 1.0
        for _ in range(_CLEARANCE_BISECTION_STEPS):
            mid = 0.5 * (lower + upper)
            if _portal_clearance_at_t(portal, mid, right_edge_ids, unshared_edges, positions) >= target_clearance:
                lower = mid
            else:
                upper = mid
        t_max = lower
    return t_min, t_max


def _clip_portal_by_unshared_edges(
    portal: _DirectedPortal,
    left_edge_ids: tuple[int, ...],
    right_edge_ids: tuple[int, ...],
    boundary_clearance: float,
    unshared_edges: tuple[tuple[int, int, int], ...],
    frame: _NavigationFrame,
    projected_positions: tuple[_PlanePoint, ...],
) -> _DirectedPortal:
    if not left_edge_ids and not right_edge_ids:
        return portal
    portal_2d = (_project_point(frame, portal.left), _project_point(frame, portal.right))
    t_at_max, max_clearance = _find_portal_max_clearance(
        portal_2d,
        left_edge_ids,
        right_edge_ids,
        unshared_edges,
        projected_positions,
    )
    effective = min(boundary_clearance, max_clearance)
    if effective >= max_clearance - _GEOMETRY_EPSILON:
        mid_pt = _unproject_point(frame, _lerp_2d(portal_2d[0], portal_2d[1], t_at_max))
        return _DirectedPortal(left=mid_pt, right=mid_pt)
    t_min, t_max = _find_valid_t_interval(
        portal_2d,
        left_edge_ids,
        right_edge_ids,
        effective,
        unshared_edges,
        projected_positions,
    )
    return _DirectedPortal(
        left=_unproject_point(frame, _lerp_2d(portal_2d[0], portal_2d[1], t_min)),
        right=_unproject_point(frame, _lerp_2d(portal_2d[0], portal_2d[1], t_max)),
    )


def _funnel(
    start: ek.vec3,
    portals: tuple[_DirectedPortal, ...],
    goal: ek.vec3,
    frame: _NavigationFrame,
) -> tuple[ek.vec3, ...]:
    start_2d = _project_point(frame, start)
    goal_2d = _project_point(frame, goal)
    if not portals:
        return (start,) if _same_point_2d(start_2d, goal_2d) else (start, goal)

    all_portals = portals + (_DirectedPortal(left=goal, right=goal),)
    points = [start]
    apex = start
    apex_2d = start_2d
    left = start
    left_2d = start_2d
    right = start
    right_2d = start_2d
    left_index = 0
    right_index = 0
    portal_index = 0

    while portal_index < len(all_portals):
        next_left = all_portals[portal_index].left
        next_right = all_portals[portal_index].right
        next_left_2d = _project_point(frame, next_left)
        next_right_2d = _project_point(frame, next_right)

        if _cross_2d(apex_2d, right_2d, next_right_2d) >= -_GEOMETRY_EPSILON:
            if _same_point_2d(apex_2d, right_2d) or _cross_2d(apex_2d, left_2d, next_right_2d) < 0.0:
                right = next_right
                right_2d = next_right_2d
                right_index = portal_index
            else:
                if not _same_point_2d(_project_point(frame, points[-1]), left_2d):
                    points.append(left)
                apex, apex_2d = left, left_2d
                left, left_2d, right, right_2d = apex, apex_2d, apex, apex_2d
                right_index = left_index
                portal_index = left_index + 1
                continue

        if _cross_2d(apex_2d, left_2d, next_left_2d) <= _GEOMETRY_EPSILON:
            if _same_point_2d(apex_2d, left_2d) or _cross_2d(apex_2d, right_2d, next_left_2d) > 0.0:
                left = next_left
                left_2d = next_left_2d
                left_index = portal_index
            else:
                if not _same_point_2d(_project_point(frame, points[-1]), right_2d):
                    points.append(right)
                apex, apex_2d = right, right_2d
                left, left_2d, right, right_2d = apex, apex_2d, apex, apex_2d
                left_index = right_index
                portal_index = right_index + 1
                continue

        portal_index += 1

    if not _same_point_2d(_project_point(frame, points[-1]), goal_2d):
        points.append(goal)
    return tuple(points)


def _mark_obstacle_flags_device(
    positions: ek.EkArray,
    world_xform: ek.mat44,
    obstacle_aabbs: tuple[ek.AABB, ...],
    *,
    device: str,
) -> tuple[int, ...]:
    point_count = int(positions.shape[0])
    if not obstacle_aabbs or point_count == 0:
        return (0,) * point_count
    if str(positions.device) == device:
        pos_dev = positions
    else:
        pos_dev = ek.array(positions.to_list(), dtype=ek.vec3, device=device)
    aabb_min = ek.array([box.min for box in obstacle_aabbs], dtype=ek.vec3, device=device)
    aabb_max = ek.array([box.max for box in obstacle_aabbs], dtype=ek.vec3, device=device)
    out_flags = ek.zeros((point_count,), dtype=ek.int32, device=device)
    ek.launch(
        mark_point_obstacles_from_aabbs_kernel,
        dim=point_count,
        args=[pos_dev, world_xform, aabb_min, aabb_max, len(obstacle_aabbs), out_flags],
        device=device,
    )
    return tuple(int(v) for v in out_flags.to_list())


def _transform_positions_host(
    raw_positions: ek.EkArray,
    world_xform: ek.mat44 | None,
) -> tuple[ek.vec3, ...]:
    pts = tuple(_as_vec3(row) for row in raw_positions.to_list())
    if world_xform is None:
        return pts
    return tuple(ek.math.transform_point(world_xform, pt) for pt in pts)


def _read_optional_point_obstacle_attr(
    view: ek.GeoViewHandle,
    point_obstacle_attr: str | None,
    point_count: int,
) -> tuple[int, ...] | None:
    if point_obstacle_attr is None:
        return None
    if (
        not isinstance(point_obstacle_attr, str)
        or not point_obstacle_attr
        or point_obstacle_attr != point_obstacle_attr.strip()
    ):
        raise ValueError("point_obstacle_attr must be a non-empty name without surrounding whitespace")
    try:
        obstacles = view.point_attrib(point_obstacle_attr)
    except (IndexError, KeyError) as exc:
        raise ValueError(f"point obstacle attribute {point_obstacle_attr!r} is unavailable on view") from exc
    if obstacles.dtype != ek.int32:
        raise TypeError("point obstacle attribute must have dtype ek.int32")
    if tuple(obstacles.shape) != (point_count,):
        raise ValueError("point obstacle attribute must be scalar with one value per view point")
    flags = tuple(int(v) for v in obstacles.to_list())
    if any(v not in (0, 1) for v in flags):
        raise ValueError("point obstacle attribute values must be 0 or 1")
    return flags


class NavigationMesh:
    """Immutable convex-polygon navigation graph built without mutating source GeoDomain assets."""

    def __init__(
        self,
        *,
        positions: tuple[ek.vec3, ...],
        navigation_frame: _NavigationFrame,
        projected_positions: tuple[_PlanePoint, ...],
        polygon_vertices: tuple[tuple[int, ...], ...],
        polygon_centroids: tuple[ek.vec3, ...],
        polygon_normals: tuple[ek.vec3, ...],
        portals: tuple[_Portal, ...],
        adjacency_links: tuple[tuple[_NavigationLink, ...], ...],
        unshared_edges: tuple[tuple[int, int, int], ...],
        vertex_unshared_edge_ids: tuple[tuple[int, ...], ...],
    ) -> None:
        """Store immutable precomputed navigation polygons, portals, and boundary metadata.

        Args:
            positions: World-space 3D vertex coordinates [m].
            navigation_frame: Orthonormal plane basis shared by all walkable polygons.
            projected_positions: Vertices projected onto the 2D navigation plane [m].
            polygon_vertices: Vertex index tuples for each walkable convex polygon.
            polygon_centroids: World 3D polygon centroids [m].
            polygon_normals: Unit polygon surface normals.
            portals: Shared undirected edges connecting adjacent polygons.
            adjacency_links: Per-polygon directed neighbor links referencing ``portals``.
            unshared_edges: Non-shared boundary edges ``(polygon_id, vertex_a, vertex_b)``.
            vertex_unshared_edge_ids: Incident boundary edge IDs indexed by vertex ID.
        """
        self.positions = positions
        self._navigation_frame = navigation_frame
        self._projected_positions = projected_positions
        self.polygon_vertices = polygon_vertices
        self.polygon_centroids = polygon_centroids
        self.polygon_normals = polygon_normals
        self.portals = portals
        self.adjacency_links = adjacency_links
        self.unshared_edges = unshared_edges
        self.vertex_unshared_edge_ids = vertex_unshared_edge_ids
        self._neighbors = tuple(tuple(link.neighbor_polygon for link in links) for links in adjacency_links)
        self._cached_boundary_clearance: float | None = None
        self._clearance_portal_cache: dict[_NavigationLink, _DirectedPortal] = {}

    @classmethod
    def from_geo_view(
        cls,
        view: ek.GeoViewHandle,
        *,
        world_xform: ek.mat44 | None = None,
        position_attr: str = "P",
        obstacle_aabbs: Sequence[ek.AABB] = (),
        aabb_padding: float = 0.0,
        point_obstacle_attr: str | None = None,
        device: str = "cpu",
    ) -> NavigationMesh:
        """Build a NavigationMesh from one GeoView using temporary obstacle masks.

        Source ``GeoDomain`` point attributes and vertex arrays are read only and never mutated.

        Args:
            view: Walkable geometry view handle.
            world_xform: Optional rigid/affine transform placing view vertices in world space [m].
            position_attr: Point attribute name storing vertex positions (default ``"P"``).
            obstacle_aabbs: World-space 3D AABB obstacles [m] blocking overlapping vertices.
            aabb_padding: Non-negative XY inflation radius [m] applied to ``obstacle_aabbs``.
            point_obstacle_attr: Optional pre-existing read-only ``int32`` obstacle point attribute.
            device: Logical device used to execute temporary AABB obstacle marking.

        Returns:
            Immutable world-space ``NavigationMesh``.
        """
        if not isinstance(view, ek.GeoViewHandle):
            raise TypeError("view must be an ek.GeoViewHandle")
        if world_xform is not None and not isinstance(world_xform, ek.mat44):
            raise TypeError("world_xform must be an ek.mat44 or None")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty logical device string")
        pad = _require_nonnegative_padding(aabb_padding, label="aabb_padding")

        point_range = view.desc.point_range
        vertex_range = view.desc.vertex_range
        if point_range is None or vertex_range is None:
            raise ValueError("GeoView requires valid point_range and vertex_range")
        point_origin = int(point_range[0])
        point_count = int(point_range[1]) - point_origin
        vertex_origin = int(vertex_range[0])

        raw_positions = view.point_attrib(position_attr)
        if raw_positions.dtype != ek.vec3:
            raise TypeError("position attribute must have dtype ek.vec3")
        raw_indices = [int(v) - point_origin for v in view.intrinsic_attrib("vertex_point_indices").to_list()]
        raw_offsets = [int(v) - vertex_origin for v in view.intrinsic_attrib("primitive_vertex_offsets").to_list()]

        inflated_aabbs = tuple(_inflate_aabb_xy(box, pad) for box in obstacle_aabbs)
        xform_mat = ek.math.identity(ek.mat44) if world_xform is None else world_xform
        aabb_flags = _mark_obstacle_flags_device(raw_positions, xform_mat, inflated_aabbs, device=device)
        attr_flags = _read_optional_point_obstacle_attr(view, point_obstacle_attr, point_count)

        combined_flags: tuple[int, ...] | None = None
        if inflated_aabbs or attr_flags is not None:
            if attr_flags is None:
                combined_flags = aabb_flags
            else:
                combined_flags = tuple(1 if (a or b) else 0 for a, b in zip(aabb_flags, attr_flags, strict=True))

        world_positions = _transform_positions_host(raw_positions, world_xform)
        mesh = cls._from_walkable_polygons(world_positions, tuple(raw_offsets), tuple(raw_indices))
        if combined_flags is None:
            return mesh
        return mesh._filter_point_obstacles(combined_flags)

    @classmethod
    def from_entity(
        cls,
        entity: Entity,
        *,
        view_index: int = 0,
        obstacle_entities: Sequence[Entity] = (),
        obstacle_aabbs: Sequence[ek.AABB] = (),
        aabb_padding: float = 0.0,
        position_attr: str = "P",
        point_obstacle_attr: str | None = None,
        device: str = "cpu",
    ) -> NavigationMesh:
        """Build a world-space NavigationMesh from a walkable Entity and static obstacles.

        Args:
            entity: Walkable ground entity providing a ``GeoDomain``.
            view_index: Zero-based GeoView index within ``entity.geo_domain``.
            obstacle_entities: Static obstacle entities whose ``world_bounds`` block traversal.
            obstacle_aabbs: Additional explicit world-space 3D obstacle AABBs [m].
            aabb_padding: Non-negative XY inflation radius [m] applied once to all obstacle AABBs.
            position_attr: Point attribute name storing local vertex positions.
            point_obstacle_attr: Optional pre-existing read-only ``int32`` obstacle point attribute.
            device: Logical device used to execute temporary AABB obstacle marking.

        Returns:
            Immutable world-space ``NavigationMesh``.
        """
        pad = _require_nonnegative_padding(aabb_padding, label="aabb_padding")
        entity_aabbs = collect_obstacle_aabbs(obstacle_entities, padding=pad)
        extra_aabbs = tuple(_inflate_aabb_xy(box, pad) for box in obstacle_aabbs)
        merged_aabbs = (*entity_aabbs, *extra_aabbs)

        domain = entity.geo_domain
        view = domain.get_view_handle(view_index)
        node_id = view.desc.xform_node_id
        resolved_node_id = node_id if isinstance(node_id, int) and node_id >= 0 else None
        world_xform = entity.get_world_xform(xform_node_id=resolved_node_id)
        return cls.from_geo_view(
            view,
            world_xform=world_xform,
            position_attr=position_attr,
            obstacle_aabbs=merged_aabbs,
            aabb_padding=0.0,
            point_obstacle_attr=point_obstacle_attr,
            device=device,
        )

    @classmethod
    def _from_walkable_polygons(
        cls,
        positions: tuple[ek.vec3, ...],
        offsets: tuple[int, ...],
        indices: tuple[int, ...],
    ) -> NavigationMesh:
        cls._validate_array_shapes(positions, offsets, indices)
        polygons = cls._build_polygon_vertices(offsets, indices)
        frame = _infer_navigation_frame(polygons, positions)
        _validate_coplanar(frame, positions, polygons)
        projected = tuple(_project_point(frame, pt) for pt in positions)
        for poly_id, verts in enumerate(polygons):
            _validate_convex_polygon(poly_id, verts, projected)
        centroids = cls._build_centroids(polygons, positions)
        projected_centroids = tuple(_project_point(frame, c) for c in centroids)
        normals = tuple(_polygon_normal(verts, positions) for verts in polygons)
        portals, links, unshared, vertex_edges = cls._build_adjacency(polygons, projected, projected_centroids)
        return cls(
            positions=positions,
            navigation_frame=frame,
            projected_positions=projected,
            polygon_vertices=polygons,
            polygon_centroids=centroids,
            polygon_normals=normals,
            portals=portals,
            adjacency_links=links,
            unshared_edges=unshared,
            vertex_unshared_edge_ids=vertex_edges,
        )

    def _filter_point_obstacles(
        self,
        point_obstacles: tuple[int, ...],
    ) -> NavigationMesh:
        kept_ids = tuple(
            poly_id
            for poly_id, verts in enumerate(self.polygon_vertices)
            if not any(point_obstacles[vid] == 1 for vid in verts)
        )
        if not kept_ids:
            raise ValueError("no walkable polygons remain after obstacle filtering")
        polygons = tuple(self.polygon_vertices[idx] for idx in kept_ids)
        centroids = tuple(self.polygon_centroids[idx] for idx in kept_ids)
        normals = tuple(self.polygon_normals[idx] for idx in kept_ids)
        projected_centroids = tuple(_project_point(self._navigation_frame, pt) for pt in centroids)
        portals, links, unshared, vertex_edges = self._build_adjacency(
            polygons,
            self._projected_positions,
            projected_centroids,
        )
        return type(self)(
            positions=self.positions,
            navigation_frame=self._navigation_frame,
            projected_positions=self._projected_positions,
            polygon_vertices=polygons,
            polygon_centroids=centroids,
            polygon_normals=normals,
            portals=portals,
            adjacency_links=links,
            unshared_edges=unshared,
            vertex_unshared_edge_ids=vertex_edges,
        )

    @staticmethod
    def _validate_array_shapes(
        positions: tuple[ek.vec3, ...],
        offsets: tuple[int, ...],
        indices: tuple[int, ...],
    ) -> None:
        if not positions:
            raise ValueError("positions must not be empty")
        if len(offsets) < 2:
            raise ValueError("polygon offsets must have length >= 2")
        if offsets[0] != 0 or offsets[-1] != len(indices):
            raise ValueError("polygon offsets must start at 0 and end at indices length")
        if any(curr < prev for prev, curr in zip(offsets[:-1], offsets[1:])):
            raise ValueError("polygon offsets must be non-decreasing")
        if indices and (min(indices) < 0 or max(indices) >= len(positions)):
            raise ValueError("polygon indices contain an out-of-range vertex ID")

    @staticmethod
    def _build_polygon_vertices(
        offsets: tuple[int, ...],
        indices: tuple[int, ...],
    ) -> tuple[tuple[int, ...], ...]:
        polygons: list[tuple[int, ...]] = []
        for poly_id in range(len(offsets) - 1):
            verts = tuple(indices[offsets[poly_id] : offsets[poly_id + 1]])
            if len(verts) < 3:
                raise ValueError(f"polygon {poly_id} must contain at least three vertices")
            if len(set(verts)) != len(verts):
                raise ValueError(f"polygon {poly_id} contains a repeated vertex")
            polygons.append(verts)
        return tuple(polygons)

    @staticmethod
    def _build_centroids(
        polygons: tuple[tuple[int, ...], ...],
        positions: tuple[ek.vec3, ...],
    ) -> tuple[ek.vec3, ...]:
        centroids: list[ek.vec3] = []
        for verts in polygons:
            inv_n = 1.0 / float(len(verts))
            centroids.append(
                ek.vec3(
                    sum(float(positions[v][0]) for v in verts) * inv_n,
                    sum(float(positions[v][1]) for v in verts) * inv_n,
                    sum(float(positions[v][2]) for v in verts) * inv_n,
                ),
            )
        return tuple(centroids)

    @staticmethod
    def _build_adjacency(
        polygons: tuple[tuple[int, ...], ...],
        positions: tuple[_PlanePoint, ...],
        centroids: tuple[_PlanePoint, ...],
    ) -> tuple[
        tuple[_Portal, ...],
        tuple[tuple[_NavigationLink, ...], ...],
        tuple[tuple[int, int, int], ...],
        tuple[tuple[int, ...], ...],
    ]:
        edge_owners: dict[tuple[int, int], list[int]] = {}
        for poly_id, verts in enumerate(polygons):
            poly_edges: set[tuple[int, int]] = set()
            count = len(verts)
            for idx, va in enumerate(verts):
                vb = verts[(idx + 1) % count]
                edge = (va, vb) if va < vb else (vb, va)
                if edge in poly_edges:
                    raise ValueError(f"polygon {poly_id} contains a repeated edge")
                poly_edges.add(edge)
                edge_owners.setdefault(edge, []).append(poly_id)

        links: list[list[_NavigationLink]] = [[] for _ in polygons]
        portals: list[_Portal] = []
        unshared_edges: list[tuple[int, int, int]] = []
        vertex_unshared: list[list[int]] = [[] for _ in positions]
        polygon_pairs: set[tuple[int, int]] = set()

        for edge, owners in sorted(edge_owners.items()):
            if len(owners) > 2:
                raise ValueError(f"edge {edge} is non-manifold")
            if len(owners) == 1:
                eid = len(unshared_edges)
                unshared_edges.append((owners[0], edge[0], edge[1]))
                vertex_unshared[edge[0]].append(eid)
                vertex_unshared[edge[1]].append(eid)
                continue
            if len(owners) != 2:
                continue
            poly_a, poly_b = sorted(owners)
            pair = (poly_a, poly_b)
            if pair in polygon_pairs:
                raise ValueError(f"polygons {poly_a} and {poly_b} share multiple edges")
            polygon_pairs.add(pair)

            portal_id = len(portals)
            va, vb = edge
            portals.append(_Portal(vertex_a=va, vertex_b=vb))
            left, right = _orient_portal(poly_a, poly_b, va, vb, positions, centroids)
            links[poly_a].append(_NavigationLink(poly_b, portal_id, left, right))
            links[poly_b].append(_NavigationLink(poly_a, portal_id, right, left))

        return (
            tuple(portals),
            tuple(tuple(sorted(poly_links, key=lambda item: item.neighbor_polygon)) for poly_links in links),
            tuple(unshared_edges),
            tuple(tuple(eids) for eids in vertex_unshared),
        )

    @property
    def polygon_count(self) -> int:
        """Number of walkable convex polygons in this navigation mesh."""
        return len(self.polygon_vertices)

    def _validate_polygon_id(self, polygon_id: int) -> None:
        if isinstance(polygon_id, bool) or not isinstance(polygon_id, int) or not 0 <= polygon_id < self.polygon_count:
            raise ValueError(f"polygon id {polygon_id} is outside [0, {self.polygon_count})")

    def neighbors(
        self,
        polygon_id: int,
    ) -> tuple[int, ...]:
        """Return sorted neighbor polygon IDs sharing an edge with ``polygon_id``."""
        self._validate_polygon_id(polygon_id)
        return self._neighbors[polygon_id]

    def locate_polygon(
        self,
        point: ek.vec3,
    ) -> int:
        """Return the walkable polygon ID containing ``point`` [m], or raise ``ValueError``."""
        pt = _as_vec3(point)
        rel = ek.vec3(
            float(pt[0]) - float(self._navigation_frame.origin[0]),
            float(pt[1]) - float(self._navigation_frame.origin[1]),
            float(pt[2]) - float(self._navigation_frame.origin[2]),
        )
        if abs(_dot_3d(rel, self._navigation_frame.normal)) > _PLANE_TOLERANCE:
            raise ValueError("point is outside the navigation mesh plane")
        projected = _project_point(self._navigation_frame, pt)
        for poly_id, verts in enumerate(self.polygon_vertices):
            if _point_in_polygon_2d(projected, verts, self._projected_positions):
                return poly_id
        raise ValueError("point is outside the navigation mesh")

    def _closest_walkable_point(
        self,
        point: ek.vec3,
    ) -> tuple[int, ek.vec3]:
        pt = _as_vec3(point)
        projected = _project_point(self._navigation_frame, pt)
        plane_pt = _unproject_point(self._navigation_frame, projected)
        for poly_id, verts in enumerate(self.polygon_vertices):
            if _point_in_polygon_2d(projected, verts, self._projected_positions):
                return poly_id, plane_pt

        rel_normal = ek.vec3(
            float(pt[0]) - float(plane_pt[0]),
            float(pt[1]) - float(plane_pt[1]),
            float(pt[2]) - float(plane_pt[2]),
        )
        normal_dist = _dot_3d(rel_normal, self._navigation_frame.normal)
        normal_sq = normal_dist * normal_dist
        closest: tuple[float, int, ek.vec3] | None = None
        for poly_id, verts in enumerate(self.polygon_vertices):
            count = len(verts)
            for idx, vid in enumerate(verts):
                nxt_vid = verts[(idx + 1) % count]
                dist_sq, edge_pt = _closest_point_on_segment_2d(
                    projected,
                    self._projected_positions[vid],
                    self._projected_positions[nxt_vid],
                )
                total_sq = dist_sq + normal_sq
                is_better = (
                    closest is None
                    or total_sq < closest[0] - _GEOMETRY_EPSILON
                    or (abs(total_sq - closest[0]) <= _GEOMETRY_EPSILON and poly_id < closest[1])
                )
                if is_better:
                    closest = (total_sq, poly_id, _unproject_point(self._navigation_frame, edge_pt))
        if closest is None:
            raise RuntimeError("navigation mesh contains no walkable boundary")
        return closest[1], closest[2]

    def _cached_clearance_portal(
        self,
        link: _NavigationLink,
        boundary_clearance: float,
    ) -> _DirectedPortal:
        if self._cached_boundary_clearance != boundary_clearance:
            self._cached_boundary_clearance = boundary_clearance
            self._clearance_portal_cache.clear()
        cached = self._clearance_portal_cache.get(link)
        if cached is not None:
            return cached
        raw_portal = _DirectedPortal(
            left=self.positions[link.left_vertex],
            right=self.positions[link.right_vertex],
        )
        clipped = _clip_portal_by_unshared_edges(
            raw_portal,
            self.vertex_unshared_edge_ids[link.left_vertex],
            self.vertex_unshared_edge_ids[link.right_vertex],
            boundary_clearance,
            self.unshared_edges,
            self._navigation_frame,
            self._projected_positions,
        )
        self._clearance_portal_cache[link] = clipped
        return clipped

    def _astar(
        self,
        start_polygon: int,
        goal_polygon: int,
    ) -> tuple[tuple[int, ...], tuple[_NavigationLink, ...]]:
        if start_polygon == goal_polygon:
            return (start_polygon,), ()
        goal_center = self.polygon_centroids[goal_polygon]
        open_heap: list[tuple[float, float, int]] = [
            (_distance_3d(self.polygon_centroids[start_polygon], goal_center), 0.0, start_polygon),
        ]
        best_g: dict[int, float] = {start_polygon: 0.0}
        came_from: dict[int, tuple[int, _NavigationLink]] = {}

        while open_heap:
            _, cur_g, cur_poly = heapq.heappop(open_heap)
            if cur_g > best_g.get(cur_poly, math.inf) + _GEOMETRY_EPSILON:
                continue
            if cur_poly == goal_polygon:
                break
            cur_center = self.polygon_centroids[cur_poly]
            for link in self.adjacency_links[cur_poly]:
                nxt = link.neighbor_polygon
                tentative_g = cur_g + _distance_3d(cur_center, self.polygon_centroids[nxt])
                if tentative_g < best_g.get(nxt, math.inf) - _GEOMETRY_EPSILON:
                    best_g[nxt] = tentative_g
                    came_from[nxt] = (cur_poly, link)
                    f_score = tentative_g + _distance_3d(self.polygon_centroids[nxt], goal_center)
                    heapq.heappush(open_heap, (f_score, tentative_g, nxt))

        if goal_polygon not in came_from:
            return (), ()
        poly_path: list[int] = [goal_polygon]
        link_path: list[_NavigationLink] = []
        cursor = goal_polygon
        while cursor != start_polygon:
            prev_poly, link = came_from[cursor]
            poly_path.append(prev_poly)
            link_path.append(link)
            cursor = prev_poly
        poly_path.reverse()
        link_path.reverse()
        return tuple(poly_path), tuple(link_path)

    def _find_path_between(
        self,
        start_polygon: int,
        goal_polygon: int,
        start: ek.vec3,
        goal: ek.vec3,
        *,
        boundary_clearance: float,
    ) -> NavigationPath:
        polygon_path, link_path = self._astar(start_polygon, goal_polygon)
        if not polygon_path:
            return NavigationPath(found=False, points=(), polygon_ids=(), length=0.0)
        if boundary_clearance == 0.0:
            portals = tuple(
                _DirectedPortal(left=self.positions[link.left_vertex], right=self.positions[link.right_vertex])
                for link in link_path
            )
        else:
            portals = tuple(self._cached_clearance_portal(link, boundary_clearance) for link in link_path)
        points = _funnel(start, portals, goal, self._navigation_frame)
        return NavigationPath(
            found=True,
            points=points,
            polygon_ids=polygon_path,
            length=_polyline_length(points),
        )

    def find_path(
        self,
        start_polygon: int,
        goal_polygon: int,
        *,
        boundary_clearance: float = 0.0,
    ) -> NavigationPath:
        """Plan a shortest funnel-smoothed path between two polygon centroids.

        Args:
            start_polygon: Starting walkable polygon ID.
            goal_polygon: Goal walkable polygon ID.
            boundary_clearance: Minimum portal clearance [m] (>= 0) from unshared boundaries.

        Returns:
            ``NavigationPath`` containing smoothed world 3D waypoints [m] and length [m].
        """
        self._validate_polygon_id(start_polygon)
        self._validate_polygon_id(goal_polygon)
        clearance = _require_nonnegative_padding(boundary_clearance, label="boundary_clearance")
        return self._find_path_between(
            start_polygon,
            goal_polygon,
            self.polygon_centroids[start_polygon],
            self.polygon_centroids[goal_polygon],
            boundary_clearance=clearance,
        )

    def find_path_by_points(
        self,
        start: ek.vec3,
        goal: ek.vec3,
        *,
        boundary_clearance: float = 0.0,
    ) -> NavigationPath:
        """Plan a shortest funnel-smoothed path between two world 3D points [m].

        Args:
            start: World-space start point [m], snapped to the closest walkable point if outside.
            goal: World-space goal point [m], snapped to the closest walkable point if outside.
            boundary_clearance: Minimum portal clearance [m] (>= 0) from unshared boundaries.

        Returns:
            ``NavigationPath`` containing smoothed world 3D waypoints [m] and length [m].
        """
        return self.find_path_by_route_points((start, goal), boundary_clearance=boundary_clearance)

    def find_path_by_route_points(
        self,
        route_points: Sequence[ek.vec3],
        *,
        boundary_clearance: float = 0.0,
    ) -> NavigationPath:
        """Plan a multi-leg shortest funnel-smoothed path through ordered world 3D waypoints [m].

        Args:
            route_points: Sequence of at least two world-space 3D waypoints [m].
            boundary_clearance: Minimum portal clearance [m] (>= 0) from unshared boundaries.

        Returns:
            Concatenated ``NavigationPath`` across all legs, or ``found=False`` if any leg fails.
        """
        if isinstance(route_points, (str, bytes, bytearray)) or not isinstance(route_points, Sequence):
            raise TypeError("route_points must be a sequence of ek.vec3 points")
        if len(route_points) < 2:
            raise ValueError("route_points must contain at least start and goal")
        clearance = _require_nonnegative_padding(boundary_clearance, label="boundary_clearance")
        resolved = tuple(self._closest_walkable_point(pt) for pt in route_points)

        polygon_ids: list[int] = []
        points: list[ek.vec3] = []
        for (start_poly, start_pt), (goal_poly, goal_pt) in zip(resolved, resolved[1:]):
            segment = self._find_path_between(
                start_poly,
                goal_poly,
                start_pt,
                goal_pt,
                boundary_clearance=clearance,
            )
            if not segment.found:
                return NavigationPath(found=False, points=(), polygon_ids=(), length=0.0)
            poly_start = 1 if (polygon_ids and polygon_ids[-1] == segment.polygon_ids[0]) else 0
            polygon_ids.extend(segment.polygon_ids[poly_start:])
            pt_start = 0
            if points and _same_point_2d(
                _project_point(self._navigation_frame, points[-1]),
                _project_point(self._navigation_frame, segment.points[0]),
            ):
                pt_start = 1
            points.extend(segment.points[pt_start:])

        final_points = tuple(points)
        return NavigationPath(
            found=True,
            points=final_points,
            polygon_ids=tuple(polygon_ids),
            length=_polyline_length(final_points),
        )


__all__ = [
    "NavigationMesh",
    "NavigationPath",
    "collect_obstacle_aabbs",
]
