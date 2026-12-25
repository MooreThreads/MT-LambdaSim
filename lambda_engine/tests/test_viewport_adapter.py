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

"""Unit tests for v07 OpenGL viewport adapter role filtering and USD visibility."""

from __future__ import annotations

from pathlib import Path

from pxr import Usd, UsdGeom

from lambda_engine.editor.viewport_adapter import (
    GeoDomainViewportAdapter,
    SceneViewportAdapter,
)
import lambdasim as ls

_REPO_ROOT = Path(__file__).resolve().parents[2]
_G1D_MOBILE_URDF = _REPO_ROOT / "assets/robots/g1_d/g1_d_mobile_with_dex1_1.urdf"
_FACTORY_BOX_USD = _REPO_ROOT / "assets/demo/factory/lx_with_factory_parts.usda"


def test_viewport_adapter_filters_urdf_collision_views() -> None:
    """URDF views tagged role='collision' must be excluded from OpenGL snapshots."""
    scene = ls.Scene()
    robot = scene.add_rigid(_G1D_MOBILE_URDF, name="g1_d", kinematic=True)
    domain = robot.geo_domain

    visual_ids = {
        vid
        for vid in range(domain.num_geo_views())
        if domain.get_view(vid).role == "visual"
    }
    collision_ids = {
        vid
        for vid in range(domain.num_geo_views())
        if domain.get_view(vid).role == "collision"
    }
    assert len(visual_ids) == 39
    assert len(collision_ids) == 35

    scene_snap = SceneViewportAdapter.build_snapshot(scene)
    scene_view_ids = {record.view_id for record in scene_snap.records}
    assert scene_view_ids == visual_ids
    assert scene_view_ids.isdisjoint(collision_ids)
    assert all(record.visible for record in scene_snap.records)

    domain_snap = GeoDomainViewportAdapter.build_snapshot(domain, object_name="g1_d")
    assert {record.view_id for record in domain_snap.records} == visual_ids
    assert all(record.visible for record in domain_snap.records)


def test_viewport_adapter_filters_usd_collision_views_and_keeps_primitives() -> None:
    """USD collision views must be excluded while visual/default views and primitives stay visible."""
    scene = ls.Scene()
    box = scene.add_rigid(_FACTORY_BOX_USD, name="box")
    scene.add_plane(name="ground")
    scene.add_box(name="table", half_extents=(0.25, 0.2, 0.02), static=True)
    scene.add_sphere(name="ball", radius=0.08)
    scene.add_cylinder(name="peg", radius=0.04, height=0.15)

    snap = SceneViewportAdapter.build_snapshot(scene)
    box_records = [record for record in snap.records if record.object_name == "box"]
    box_domain = box.geo_domain
    expected_box_views = {
        vid
        for vid in range(box_domain.num_geo_views())
        if box_domain.get_view(vid).role != "collision"
    }
    assert len(expected_box_views) == 31
    assert {record.view_id for record in box_records} == expected_box_views
    assert all(record.visible for record in box_records)

    prim_names = {record.object_name for record in snap.records if record.object_name != "box"}
    assert prim_names == {"ground", "table", "ball", "peg"}
    assert all(record.visible for record in snap.records if record.object_name != "box")


def _define_triangle_mesh(stage: Usd.Stage, path: str) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    return mesh


def test_viewport_adapter_respects_usd_authored_invisible_visibility(tmp_path: Path) -> None:
    """Direct and inherited USD visibility='invisible' must set ViewportMeshRecord.visible=False."""
    usd_path = tmp_path / "visibility.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    _define_triangle_mesh(stage, "/Root/VisibleMesh")
    hidden_mesh = _define_triangle_mesh(stage, "/Root/HiddenMesh")
    hidden_mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)

    hidden_group = UsdGeom.Xform.Define(stage, "/Root/HiddenGroup")
    hidden_group.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    _define_triangle_mesh(stage, "/Root/HiddenGroup/ChildMesh")
    stage.GetRootLayer().Save()

    scene = ls.Scene()
    entity = scene.add_visual(usd_path, name="vis_asset")
    domain = entity.geo_domain

    scene_snap = SceneViewportAdapter.build_snapshot(scene)
    scene_vis_by_path = {
        domain.get_view(int(record.view_id)).path: record.visible
        for record in scene_snap.records
        if record.view_id is not None
    }
    assert scene_vis_by_path == {
        "/Root/VisibleMesh": True,
        "/Root/HiddenMesh": False,
        "/Root/HiddenGroup/ChildMesh": False,
    }

    domain_snap = GeoDomainViewportAdapter.build_snapshot(domain, object_name="vis_asset")
    domain_vis_by_path = {
        domain.get_view(int(record.view_id)).path: record.visible
        for record in domain_snap.records
        if record.view_id is not None
    }
    assert domain_vis_by_path == scene_vis_by_path
