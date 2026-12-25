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

"""Unit and integration tests for read-only NavigationMesh, AABB obstacle filtering, and Funnel planning."""

from __future__ import annotations

import math

import ektro as ek
from ektro.tests.devices import get_devices
import pytest

import lambdasim as ls
from lambdasim.navigation import (
    NavigationMesh,
    NavigationPath,
    collect_obstacle_aabbs,
)


@pytest.mark.parametrize("device", get_devices())
def test_navmesh_from_entity_avoids_obstacle_without_mutating_geo_domain(device: str) -> None:
    scene = ls.Scene(num_envs=1)
    floor = scene.add_plane(
        name="floor",
        width=6.0,
        length=6.0,
        res_x=12,
        res_y=12,
        pos=(0.0, 0.0, 0.0),
        physics=False,
    )
    obstacle = scene.add_box(
        name="center_pillar",
        pos=(0.0, 0.0, 0.5),
        half_extents=(0.45, 0.45, 0.6),
        physics=False,
    )
    hidden = scene.add_box(
        name="hidden_box",
        pos=(2.0, 0.0, 0.5),
        half_extents=(0.3, 0.3, 0.6),
        physics=False,
        visible=False,
    )
    try:
        # Capture exact pre-build GeoDomain point attribute keys and vertex data.
        view_before = floor.geo_domain.get_view_handle(0)
        attr_names_before = set(view_before.point_attrib_names())
        positions_before = view_before.point_attrib("P").to_list()

        # Hidden entity has world_bounds == None and must be skipped.
        aabbs = collect_obstacle_aabbs((obstacle, hidden), padding=0.2)
        assert len(aabbs) == 1
        assert math.isclose(float(aabbs[0].min[0]), -0.65, abs_tol=1.0e-5)
        assert math.isclose(float(aabbs[0].max[0]), 0.65, abs_tol=1.0e-5)

        nav_full = NavigationMesh.from_entity(floor, device=device)
        nav_blocked = NavigationMesh.from_entity(
            floor,
            obstacle_entities=(obstacle, hidden),
            aabb_padding=0.15,
            device=device,
        )
        assert nav_blocked.polygon_count < nav_full.polygon_count

        # Source GeoDomain must be completely unchanged (zero injected attributes, zero vertex edits).
        view_after = floor.geo_domain.get_view_handle(0)
        assert set(view_after.point_attrib_names()) == attr_names_before
        assert view_after.point_attrib("P").to_list() == positions_before

        # Straight line through center (from (-2, 0) to (+2, 0)) must detour around the pillar.
        start = ek.vec3(-2.0, 0.0, 0.0)
        goal = ek.vec3(2.0, 0.0, 0.0)
        direct_route = nav_full.find_path_by_points(start, goal)
        detour_route = nav_blocked.find_path_by_points(start, goal)
        assert direct_route.found is True
        assert detour_route.found is True
        assert math.isclose(direct_route.length, 4.0, abs_tol=1.0e-4)
        assert detour_route.length > 4.2
        assert len(detour_route.points) >= 3

        # Detour must stay outside the obstacle's core footprint.
        assert any(abs(float(pt[1])) > 0.45 for pt in detour_route.points)

        # Clearance widens the corner distance from unshared obstacle boundaries.
        cleared_route = nav_blocked.find_path_by_points(start, goal, boundary_clearance=0.25)
        assert cleared_route.found is True
        assert cleared_route.length > detour_route.length

        # Convert to world XY WaypointPath2D with terminal yaw.
        wp_path = cleared_route.to_waypoint_path(final_yaw=1.5707963)
        assert wp_path.closed is False
        assert wp_path.final_yaw is not None
        assert math.isclose(wp_path.final_yaw, 1.5707963, abs_tol=1.0e-6)
        assert len(wp_path.points) == len(cleared_route.points)
        assert math.isclose(wp_path.points[0][0], -2.0, abs_tol=1.0e-4)
        assert math.isclose(wp_path.points[-1][0], 2.0, abs_tol=1.0e-4)
    finally:
        scene.close()


def test_navmesh_locate_neighbors_multi_leg_and_errors() -> None:
    scene = ls.Scene(num_envs=1)
    floor = scene.add_plane(
        name="floor",
        width=4.0,
        length=4.0,
        res_x=4,
        res_y=4,
        pos=(1.0, 2.0, 0.0),
        physics=False,
    )
    try:
        nav = NavigationMesh.from_entity(floor, device="cpu")
        assert nav.polygon_count > 0

        # World-shifted floor center is at (1.0, 2.0, 0.0).
        center_poly = nav.locate_polygon(ek.vec3(1.0, 2.0, 0.0))
        assert 0 <= center_poly < nav.polygon_count
        assert len(nav.neighbors(center_poly)) > 0

        # Multi-leg route through three world points.
        route = nav.find_path_by_route_points(
            (
                ek.vec3(-0.5, 0.5, 0.0),
                ek.vec3(2.5, 0.5, 0.0),
                ek.vec3(2.5, 3.5, 0.0),
            ),
        )
        assert route.found is True
        assert math.isclose(route.length, 6.0, abs_tol=1.0e-4)

        # Direct polygon-to-polygon query.
        poly_route = nav.find_path(0, nav.polygon_count - 1)
        assert poly_route.found is True
        assert poly_route.length > 0.0

        # Outside point raises ValueError on locate_polygon.
        with pytest.raises(ValueError, match="outside"):
            nav.locate_polygon(ek.vec3(10.0, 10.0, 0.0))

        # Unfound NavigationPath cannot convert to WaypointPath2D.
        unfound = NavigationPath(found=False, points=(), polygon_ids=(), length=0.0)
        with pytest.raises(ValueError, match="unfound"):
            unfound.to_waypoint_path()

        # Deduplication collapses duplicate consecutive 3D points before WaypointPath2D creation.
        dup_path = NavigationPath(
            found=True,
            points=(ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0), ek.vec3(1.0, 0.0, 0.0)),
            polygon_ids=(0,),
            length=1.0,
        )
        wp = dup_path.to_waypoint_path()
        assert wp.points == ((0.0, 0.0), (1.0, 0.0))
    finally:
        scene.close()
