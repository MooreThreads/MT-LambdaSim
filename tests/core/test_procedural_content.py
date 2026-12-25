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

"""Tests for pure-Ektro procedural geometry generators and polygon triangulation."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import ektro as ek
import pytest
from ektro.tests.devices import get_devices

from lambdasim import procedural_content

DEVICES = [str(dev) for dev in get_devices()]


def _signed_triangle_volume(positions: list[list[float]], triangles: list[list[int]]) -> float:
    total = 0.0
    for i0, i1, i2 in triangles:
        p0 = positions[i0]
        p1 = positions[i1]
        p2 = positions[i2]
        cx = p1[1] * p2[2] - p1[2] * p2[1]
        cy = p1[2] * p2[0] - p1[0] * p2[2]
        cz = p1[0] * p2[1] - p1[1] * p2[0]
        total += (p0[0] * cx + p0[1] * cy + p0[2] * cz) / 6.0
    return total


def test_procedural_content_has_no_numpy_or_trimesh_imports() -> None:
    module_path = Path(procedural_content.__file__).resolve()
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "numpy" not in imported
    assert "trimesh" not in imported


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,corners,prim_factor", [("grid", 4, 1), ("triangle", 3, 2), ("cross", 3, 2)])
def test_create_grid_and_plane_geometry(device: str, mode: str, corners: int, prim_factor: int) -> None:
    domain = procedural_content.create_grid(
        ek.vec3(1.0, -2.0, 0.5),
        ek.vec3(4.0, 6.0, 0.0),
        4,
        3,
        mode,  # type: ignore[arg-type]
        path="/Floor",
        color=(0.3, 0.4, 0.5),
        device=device,
    )
    assert domain.source_format == "procedural:grid"
    geo = domain.geometries[0]
    assert geo.header.points == 12
    assert geo.header.primitives == 6 * prim_factor
    assert geo.header.vertices == 6 * prim_factor * corners
    assert str(geo.point_attribs["P"].device) == device
    normals = geo.point_attribs["N"].to_list()
    assert all(pytest.approx(n) == [0.0, 0.0, 1.0] for n in normals)
    uvs = geo.vertex_attribs["uv"].to_list()
    assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in uvs)
    assert len(domain.materials()) == 1
    assert domain.get_material(0).model_id == "UsdPreviewSurface"

    plane = procedural_content.create_plane(width=8.0, length=4.0, res_x=3, res_y=2, color=None, device=device)
    assert plane.source_format == "procedural:plane"
    assert len(plane.materials()) == 0
    pts = plane.geometries[0].point_attribs["P"].to_list()
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    assert pytest.approx(min(xs)) == -4.0
    assert pytest.approx(max(xs)) == 4.0
    assert pytest.approx(min(ys)) == -2.0
    assert pytest.approx(max(ys)) == 2.0
    assert all(pytest.approx(z) == 0.0 for z in zs)


@pytest.mark.parametrize("device", DEVICES)
def test_create_box_geometry_and_outward_normals(device: str) -> None:
    domain = procedural_content.create_box(
        (0.2, 0.3, 0.4),
        path="/Crate",
        color=(0.8, 0.5, 0.2),
        device=device,
    )
    assert domain.source_format == "procedural:box"
    geo = domain.geometries[0]
    assert geo.header.points == 24
    assert geo.header.primitives == 12
    assert geo.header.vertices == 36
    assert str(geo.point_attribs["P"].device) == device
    pts = geo.point_attribs["P"].to_list()
    idx = geo.intrinsic_attribs["vertex_point_indices"].to_list()
    tris = [[idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]] for t in range(12)]
    assert pytest.approx(_signed_triangle_volume(pts, tris), rel=1e-4) == 8.0 * 0.2 * 0.3 * 0.4
    normals = geo.point_attribs["N"].to_list()
    for n in normals:
        assert pytest.approx(math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2), abs=1e-5) == 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_create_sphere_geometry_and_normals(device: str) -> None:
    radius = 0.75
    segments = 24
    rings = 12
    domain = procedural_content.create_sphere(
        radius=radius,
        segments=segments,
        rings=rings,
        color=(0.85, 0.22, 0.07),
        device=device,
    )
    assert domain.source_format == "procedural:sphere"
    geo = domain.geometries[0]
    assert geo.header.points == 2 + (rings - 1) * segments
    assert geo.header.primitives == 2 * segments * (rings - 1)
    assert geo.header.vertices == 6 * segments * (rings - 1)
    assert str(geo.point_attribs["P"].device) == device
    pts = geo.point_attribs["P"].to_list()
    normals = geo.point_attribs["N"].to_list()
    for p, n in zip(pts, normals):
        dist = math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2)
        assert pytest.approx(dist, abs=1e-4) == radius
        assert pytest.approx(n[0] * radius, abs=1e-4) == p[0]
        assert pytest.approx(n[1] * radius, abs=1e-4) == p[1]
        assert pytest.approx(n[2] * radius, abs=1e-4) == p[2]
    uvs = geo.vertex_attribs["uv"].to_list()
    assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in uvs)
    idx = geo.intrinsic_attribs["vertex_point_indices"].to_list()
    tris = [[idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]] for t in range(geo.header.primitives)]
    assert _signed_triangle_volume(pts, tris) > 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_create_cylinder_and_surfaces(device: str, axis: str) -> None:
    radius = 0.25
    height = 0.8
    segments = 20
    domain = procedural_content.create_cylinder(
        radius=radius,
        height=height,
        axis=axis,  # type: ignore[arg-type]
        segments=segments,
        color=(0.2, 0.7, 0.4),
        device=device,
    )
    assert domain.source_format == "procedural:cylinder"
    geo = domain.geometries[0]
    assert geo.header.points == 4 * segments + 2
    assert geo.header.primitives == 4 * segments
    assert geo.header.vertices == 12 * segments
    pts = geo.point_attribs["P"].to_list()
    idx = geo.intrinsic_attribs["vertex_point_indices"].to_list()
    tris = [[idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]] for t in range(geo.header.primitives)]
    expected_poly_vol = segments * 0.5 * (radius**2) * math.sin(2.0 * math.pi / segments) * height
    assert pytest.approx(_signed_triangle_volume(pts, tris), rel=1e-4) == expected_poly_vol

    cyl_surf = procedural_content.create_cylinder_surface(
        radius=radius,
        height=height,
        axis=axis,  # type: ignore[arg-type]
        segments=segments,
        device=device,
    )
    assert cyl_surf.geometry_type == "Cylinder"
    assert cyl_surf.positions.shape == (2 * segments + 2,)
    assert cyl_surf.triangles.shape == (4 * segments,)
    assert str(cyl_surf.positions.device) == device
    assert pytest.approx(_signed_triangle_volume(cyl_surf.positions.to_list(), cyl_surf.triangles.to_list()), rel=1e-4) == expected_poly_vol


@pytest.mark.parametrize("device", DEVICES)
def test_cube_and_sphere_surfaces_and_triangulate_polygons(device: str) -> None:
    cube = procedural_content.create_cube_surface((0.3, 0.4, 0.5), device=device)
    assert cube.geometry_type == "Cube"
    assert cube.positions.shape == (8,)
    assert cube.triangles.shape == (12,)
    assert pytest.approx(_signed_triangle_volume(cube.positions.to_list(), cube.triangles.to_list()), rel=1e-4) == 8.0 * 0.3 * 0.4 * 0.5

    sphere = procedural_content.create_sphere_surface(radius=0.5, segments=16, rings=8, device=device)
    assert sphere.geometry_type == "Sphere"
    assert sphere.positions.shape == (2 + 7 * 16,)
    assert sphere.triangles.shape == (2 * 16 * 7,)
    assert _signed_triangle_volume(sphere.positions.to_list(), sphere.triangles.to_list()) > 0.0

    offsets = ek.array([0, 3, 7, 12], dtype=ek.int32, device=device)
    indices = ek.array([0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 4, 5], dtype=ek.int32, device=device)
    tris = procedural_content.triangulate_polygons(offsets, indices, point_count=6, device=device)
    assert str(tris.device) == device
    assert tris.dtype == ek.vec3i
    assert tris.to_list() == [
        [0, 1, 2],
        [0, 1, 2],
        [0, 2, 3],
        [1, 2, 3],
        [1, 3, 4],
        [1, 4, 5],
    ]


def test_procedural_content_validation_errors() -> None:
    with pytest.raises(TypeError):
        procedural_content.create_grid((0.0, 0.0, 0.0), ek.vec3(1.0, 1.0, 0.0), 2, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        procedural_content.create_grid(ek.vec3(0.0, 0.0, 0.0), ek.vec3(1.0, 1.0, 1.0), 2, 2)
    with pytest.raises(ValueError):
        procedural_content.create_plane(width=0.0, length=1.0)
    with pytest.raises(ValueError):
        procedural_content.create_box((0.5, -0.1, 0.5))
    with pytest.raises(ValueError):
        procedural_content.create_sphere(radius=0.5, segments=2, rings=4)
    with pytest.raises(ValueError):
        procedural_content.create_cylinder(radius=0.5, height=1.0, axis="W")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        procedural_content.create_sphere(radius=0.5, path="no_leading_slash")
    with pytest.raises(ValueError):
        procedural_content.create_sphere(radius=0.5, color=(-0.1, 0.2, 0.3))
    with pytest.raises(OverflowError):
        procedural_content.create_grid(ek.vec3(0.0, 0.0, 0.0), ek.vec3(1.0, 1.0, 0.0), 50000, 50000)

    bad_offsets = ek.array([0, 2], dtype=ek.int32, device="cpu")
    bad_indices = ek.array([0, 1], dtype=ek.int32, device="cpu")
    with pytest.raises(ValueError):
        procedural_content.triangulate_polygons(bad_offsets, bad_indices, device="cpu")

    oob_offsets = ek.array([0, 3], dtype=ek.int32, device="cpu")
    oob_indices = ek.array([0, 1, 5], dtype=ek.int32, device="cpu")
    with pytest.raises(ValueError):
        procedural_content.triangulate_polygons(oob_offsets, oob_indices, point_count=4, device="cpu")
