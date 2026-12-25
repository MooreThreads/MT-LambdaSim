# -*- coding: utf-8 -*-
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

"""Author the assets used by ``examples/flexible/ipc_cloth_robot.py``.

- geometry.usdc:    /Deformable/SimMesh    triangle mesh + mass/contact_thickness
- constraints.usdc: /Constraints/Curves    distance constraints (structural + shear)

Run:
    .venv/bin/python assets/cloth/go2_cloth/author_asset.py
"""
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom

ASSET_DIR = Path(__file__).resolve().parent
COLUMNS = 17
ROWS = 13
SIZE_X = 0.75
SIZE_Y = 0.60
DROP_HEIGHT = 0.50    # meters
TOTAL_MASS = 0.05     # kg
CONTACT_THICKNESS = 0.002
STRUCTURAL_STIFFNESS = 450.0
SHEAR_STIFFNESS = 225.0
METERS_PER_UNIT = 1.0


def _new_stage(filename: str) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(ASSET_DIR / filename))
    UsdGeom.SetStageMetersPerUnit(stage, METERS_PER_UNIT)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def grid_points() -> list[Gf.Vec3f]:
    """Flat XY grid at the authored drop height."""

    dx = SIZE_X / (COLUMNS - 1)
    dy = SIZE_Y / (ROWS - 1)
    return [
        Gf.Vec3f(-0.5 * SIZE_X + column * dx, -0.5 * SIZE_Y + row * dy, DROP_HEIGHT)
        for row in range(ROWS)
        for column in range(COLUMNS)
    ]


def grid_triangles() -> tuple[list[int], list[int]]:
    """Two counter-clockwise triangles per grid cell."""

    counts: list[int] = []
    indices: list[int] = []
    for row in range(ROWS - 1):
        for column in range(COLUMNS - 1):
            lower = row * COLUMNS + column
            upper = lower + COLUMNS
            counts.extend((3, 3))
            indices.extend((lower, lower + 1, upper + 1))
            indices.extend((lower, upper + 1, upper))
    return counts, indices


def grid_edges() -> list[tuple[int, int, float]]:
    """Structural (horizontal/vertical) and shear (diagonal) distance springs."""

    edges: list[tuple[int, int, float]] = []
    for row in range(ROWS):
        for column in range(COLUMNS - 1):
            edges.append((row * COLUMNS + column, row * COLUMNS + column + 1, STRUCTURAL_STIFFNESS))
    for row in range(ROWS - 1):
        for column in range(COLUMNS):
            edges.append((row * COLUMNS + column, (row + 1) * COLUMNS + column, STRUCTURAL_STIFFNESS))
    for row in range(ROWS - 1):
        for column in range(COLUMNS - 1):
            lower = row * COLUMNS + column
            edges.append((lower, lower + COLUMNS + 1, SHEAR_STIFFNESS))
            edges.append((lower + 1, lower + COLUMNS, SHEAR_STIFFNESS))
    return edges


def author_geometry() -> None:
    stage = _new_stage("geometry.usdc")
    root = UsdGeom.Xform.Define(stage, "/Deformable")
    stage.SetDefaultPrim(root.GetPrim())
    points = grid_points()
    counts, indices = grid_triangles()
    mesh = UsdGeom.Mesh.Define(stage, "/Deformable/SimMesh")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    primvars = UsdGeom.PrimvarsAPI(mesh)
    per_vertex_mass = TOTAL_MASS / len(points)
    primvars.CreatePrimvar("mass", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
        [per_vertex_mass] * len(points)
    )
    primvars.CreatePrimvar(
        "contact_thickness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    ).Set([CONTACT_THICKNESS] * len(points))
    UsdGeom.PointBased(mesh).CreateVelocitiesAttr([Gf.Vec3f(0.0)] * len(points))
    stage.GetRootLayer().Save()


def author_constraints() -> None:
    stage = _new_stage("constraints.usdc")
    root = UsdGeom.Xform.Define(stage, "/Constraints")
    stage.SetDefaultPrim(root.GetPrim())
    points = grid_points()
    edges = grid_edges()
    curve_points: list[Gf.Vec3f] = []
    rest_lengths: list[float] = []
    stiffness: list[float] = []
    for first, second, value in edges:
        curve_points.extend((points[first], points[second]))
        rest_lengths.append(float((points[second] - points[first]).GetLength()))
        stiffness.append(value)
    curves = UsdGeom.BasisCurves.Define(stage, "/Constraints/Curves")
    curves.CreateTypeAttr(UsdGeom.Tokens.linear)
    curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr([2] * len(edges))
    curves.CreatePointsAttr(curve_points)
    curves.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(curve_points))
    primvars = UsdGeom.PrimvarsAPI(curves)
    primvars.CreatePrimvar(
        "axSolidConstraintType", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform
    ).Set([1] * len(edges))
    primvars.CreatePrimvar(
        "stiffness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform
    ).Set(stiffness)
    primvars.CreatePrimvar(
        "restlength", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform
    ).Set(rest_lengths)
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    author_geometry()
    author_constraints()
    print(f"authored {ASSET_DIR}/geometry.usdc and constraints.usdc: "
          f"{COLUMNS}x{ROWS} points, {2 * (COLUMNS - 1) * (ROWS - 1)} triangles, "
          f"{len(grid_edges())} distance constraints")
