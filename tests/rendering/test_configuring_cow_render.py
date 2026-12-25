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

"""Tests for configuring-state ray tracing, COW material/pose sync, and ektro signature fallback."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import ektro as ek
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Sdf
import pytest
from ektro.tests.devices import get_devices

from lambdasim import (
    DomeLight,
    InteractiveRenderSync,
    RectLight,
    RenderConfig,
    Scene,
)
from lambdasim.rendering import template as template_mod
from lambdasim.rendering.types import Camera


def _write_two_node_textured_usd(path: Path) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, "/Root")
    child = UsdGeom.Xform.Define(stage, "/Root/Child")
    child.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))

    mesh = UsdGeom.Mesh.Define(stage, "/Root/Child/Tri")
    mesh.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    primvars = UsdGeom.PrimvarsAPI(mesh)
    uv = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(0.0, 1.0)])

    mat = UsdShade.Material.Define(stage, "/Root/Looks/Mat0")
    shader = UsdShade.Shader.Define(stage, "/Root/Looks/Mat0/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.2, 0.4, 0.8))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    stage.SetDefaultPrim(root.GetPrim())
    stage.GetRootLayer().Save()
    return path


def _write_rigid_usd(path: Path) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    body = UsdGeom.Xform.Define(stage, "/Body")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Body/Geom")
    cube.CreateSizeAttr(0.4)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    vis = UsdGeom.Mesh.Define(stage, "/Body/Visual")
    vis.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.4, 0.0, 0.0), Gf.Vec3f(0.0, 0.4, 0.0)])
    vis.CreateFaceVertexCountsAttr([3])
    vis.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()
    return path


def _world_vertex_positions(template: template_mod.RenderTemplate, geom_idx: int) -> np.ndarray:
    local = template.base_geoms[geom_idx].positions.numpy()
    pose = template.rigid_transforms.numpy()[geom_idx]
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_quat(pose[3:]).as_matrix()
    return local @ rot.T + pose[:3]


class _NoopBackend:
    def prepare(self, scene, *, config, device):
        self.scene = scene
        self.config = config
        self.device = device
        self.render_calls = 0

    def set_config(self, config):
        self.config = config

    def render(self, *, camera_index, scene_changed):
        self.render_calls += 1
        return {"color": self.scene.rigid_transforms.numpy().copy(), "scene_changed": scene_changed}

    def close(self):
        self.scene = None


def test_configuring_scene_renders_visual_rigid_and_soft_rest_poses(tmp_path: Path) -> None:
    visual_usd = _write_two_node_textured_usd(tmp_path / "vis.usda")
    rigid_usd = _write_rigid_usd(tmp_path / "rigid.usda")
    soft_usd = Path("assets/cloth/twisted_curtain/geometry.usdc")

    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)

        box = scene.add_box("box", half_extents=(0.2, 0.2, 0.2), pos=(2.0, 3.0, 4.0))
        rigid = scene.add_rigid(rigid_usd, name="rigid_cube", initial_transform=(-1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0))
        vis = scene.add_visual(visual_usd, name="vis_tri")
        if soft_usd.is_file():
            scene.add_soft(
                str(soft_usd),
                constraints="assets/cloth/twisted_curtain/constraints.usdc",
                simulation_mesh="/Curtain/SimMesh",
                name="cloth",
            )
        scene.add_light(DomeLight(intensity=1.0), name="dome")
        assert not scene.finalized

        sync = InteractiveRenderSync(scene=scene, device="cpu", backend=_NoopBackend)
        stack.callback(sync.close)
        tpl = sync.build()

        # Rigid box must sit at (2, 3, 4), not collapsed to origin.
        box_idx = tpl.entity_geom_ranges["box"][0]
        assert tpl.rigid_transforms.numpy()[box_idx, :3] == pytest.approx([2.0, 3.0, 4.0], abs=1e-5)

        rigid_idx = tpl.entity_geom_ranges["rigid_cube"][0]
        assert tpl.rigid_transforms.numpy()[rigid_idx, :3] == pytest.approx([-1.0, 2.0, 0.5], abs=1e-5)

        # Unfinalized soft entity renders as static rest mesh in base_geoms without SimData.
        if soft_usd.is_file():
            assert "cloth" in tpl.entity_geom_ranges
            assert not tpl.soft_geoms

        # Move visual entity root in configuring mode -> incremental sync_transforms() updates in place.
        vis_idx = tpl.entity_geom_ranges["vis_tri"][0]
        moved = ek.math.transform_compose(
            ek.vec3(5.0, -1.0, 2.0),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(1.0, 1.0, 1.0),
        )
        vis.set_world_xform(moved)
        sync.sync_transforms()
        assert not sync.transform_sync_needs_rebuild
        pts = _world_vertex_positions(tpl, vis_idx)
        assert pts[0] == pytest.approx([5.0, -1.0, 3.0], abs=1e-4)

        # Move rigid box root in configuring mode -> incremental sync_transforms() updates in place.
        box.set_world_xform(
            ek.math.transform_compose(ek.vec3(-3.0, 1.0, 2.0), ek.quat(0.0, 0.0, 0.0, 1.0), ek.vec3(1.0, 1.0, 1.0))
        )
        sync.sync_transforms()
        assert not sync.transform_sync_needs_rebuild
        assert tpl.rigid_transforms.numpy()[box_idx, :3] == pytest.approx([-3.0, 1.0, 2.0], abs=1e-5)

        # Scale change flags transform_sync_needs_rebuild so delegate can rebuild cleanly.
        vis.set_world_xform(
            ek.math.transform_compose(ek.vec3(5.0, -1.0, 2.0), ek.quat(0.0, 0.0, 0.0, 1.0), ek.vec3(2.0, 2.0, 2.0))
        )
        sync.sync_transforms()
        assert sync.transform_sync_needs_rebuild
        tpl_rebuilt = sync.build()
        vis_idx_2 = tpl_rebuilt.entity_geom_ranges["vis_tri"][0]
        pts_scaled = _world_vertex_positions(tpl_rebuilt, vis_idx_2)
        assert pts_scaled[1] - pts_scaled[0] == pytest.approx([2.0, 0.0, 0.0], abs=1e-4)

        # Internal XformNode edit updates vertices after rebuild (in both configuring and finalized states).
        child_node_id = next(
            nid for nid, node in enumerate(vis.geo_domain.xform_nodes) if node.path == "/Root/Child"
        )
        cur_child = vis.get_world_xform(xform_node_id=child_node_id)
        shifted_child = ek.mat44(cur_child.to_list())
        shifted_child[2, 3] = float(shifted_child[2, 3]) + 3.0
        vis.set_world_xform(shifted_child, xform_node_id=child_node_id)
        tpl_child = sync.build()
        pts_child = _world_vertex_positions(tpl_child, tpl_child.entity_geom_ranges["vis_tri"][0])
        assert pts_child[0, 2] == pytest.approx(pts_scaled[0, 2] + 3.0, abs=1e-4)
        assert rigid is not None


@pytest.mark.parametrize("do_finalize", (False, True))
def test_cow_material_edit_sync_in_place_and_rebuild(tmp_path: Path, do_finalize: bool) -> None:
    visual_usd = _write_two_node_textured_usd(tmp_path / "mat_vis.usda")
    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        vis = scene.add_visual(visual_usd, name="vis_mat")
        scene.add_light(DomeLight(intensity=1.0), name="dome")
        if do_finalize:
            scene.finalize(device="cpu")

        sync = InteractiveRenderSync(scene=scene, device="cpu", backend=_NoopBackend)
        stack.callback(sync.close)
        tpl = sync.build()

        mat_slot = int(tpl.base_geoms[0].material_id)
        assert tpl.materials[mat_slot].albedo == pytest.approx((0.2, 0.4, 0.8), abs=1e-4)
        assert tpl.materials[mat_slot].roughness == pytest.approx(0.6, abs=1e-4)

        # Edit material parameter -> triggers COW _owned_geo_domain; sync_materials updates in place without rebuild.
        mat_asset = vis.get_material("/Root/Child/Tri")
        assert mat_asset is not None
        mat_asset.set_parameter("diffuseColor", value=(0.9, 0.1, 0.2))
        mat_asset.set_parameter("roughness", value=0.15)
        assert vis._owned_geo_domain is not None

        positions_ptr_before = tpl.base_geoms[0].positions.ptr
        sync.sync_materials()
        assert tpl.base_geoms[0].positions.ptr == positions_ptr_before
        assert tpl.materials[mat_slot].albedo == pytest.approx((0.9, 0.1, 0.2), abs=1e-4)
        assert tpl.materials[mat_slot].roughness == pytest.approx(0.15, abs=1e-4)

        # Rebuilding also reads _owned_geo_domain (never reverting to stale immutable asset GeoDomain).
        tpl_rebuilt = sync.build()
        rebuilt_slot = int(tpl_rebuilt.base_geoms[0].material_id)
        assert tpl_rebuilt.materials[rebuilt_slot].albedo == pytest.approx((0.9, 0.1, 0.2), abs=1e-4)
        assert tpl_rebuilt.materials[rebuilt_slot].roughness == pytest.approx(0.15, abs=1e-4)

        # Assign a brand-new material and rebuild -> new material takes effect.
        gold = scene.create_material(name="GoldMat")
        gold.set_parameter("diffuseColor", value=(0.95, 0.8, 0.2))
        gold.set_parameter("metallic", value=0.9)
        scene.assign_material(gold, vis, view_id=0)
        tpl_assigned = sync.build()
        assigned_slot = int(tpl_assigned.base_geoms[0].material_id)
        assert tpl_assigned.materials[assigned_slot].albedo == pytest.approx((0.95, 0.8, 0.2), abs=1e-4)
        assert tpl_assigned.materials[assigned_slot].metalness == pytest.approx(0.9, abs=1e-4)


def test_configuring_to_finalized_transition_switches_to_sim_data(tmp_path: Path) -> None:
    rigid_usd = _write_rigid_usd(tmp_path / "kinematic_rigid.usda")
    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        body = scene.add_rigid(
            rigid_usd,
            name="cube",
            kinematic=True,
            initial_transform=(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0),
        )
        scene.add_light(DomeLight(intensity=1.0), name="dome")

        sync = InteractiveRenderSync(scene=scene, device="cpu", backend=_NoopBackend)
        stack.callback(sync.close)
        tpl_cfg = sync.build()
        assert tpl_cfg.rigid_transforms.numpy()[0, 2] == pytest.approx(2.0, abs=1e-5)

        scene.finalize(device="cpu")
        scene.reset()
        body.set_root_pose(np.asarray([[0.5, -0.5, 3.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        scene.forward()

        tpl_fin = sync.build()
        assert tpl_fin.rigid_transforms.numpy()[0, :3] == pytest.approx([0.5, -0.5, 3.0], abs=1e-4)
        body.set_root_pose(np.asarray([[1.25, 0.75, 1.5, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        scene.forward()
        sync.sync_transforms()
        assert tpl_fin.rigid_transforms.numpy()[0, :3] == pytest.approx([1.25, 0.75, 1.5], abs=1e-4)


def test_build_view_material_meshes_legacy_signature_fallback(tmp_path: Path, monkeypatch) -> None:
    visual_usd = _write_two_node_textured_usd(tmp_path / "fallback.usda")
    monkeypatch.setattr(template_mod, "_BUILD_VIEW_MESHES_SUPPORTS_ATTRIB_FILTER", False)
    calls: list[tuple] = []
    real_fn = ek.build_view_material_meshes

    def _legacy_wrapper(view_handle):
        calls.append((view_handle,))
        return real_fn(view_handle)

    monkeypatch.setattr(ek, "build_view_material_meshes", _legacy_wrapper)
    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        scene.add_visual(visual_usd, name="vis")
        sync = InteractiveRenderSync(scene=scene, device="cpu", backend=_NoopBackend)
        stack.callback(sync.close)
        tpl = sync.build()
        assert len(calls) == 1
        assert len(tpl.base_geoms) == 1
        assert tpl.base_geoms[0].positions.shape == (3, 3)


@pytest.mark.parametrize("device", get_devices(include_cpu=False))
def test_configuring_ektro_gpu_render_live_pose_and_cow_material(tmp_path: Path, device: str) -> None:
    pytest.importorskip("lambdarenderer")
    if str(device).startswith("musa"):
        pytest.skip("lambdarenderer-ektro wavefront kernels are pending MUSA warp ballot support")

    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        ball = scene.add_sphere("ball", pos=(0.0, 0.0, 0.5), radius=0.45, color=(0.9, 0.1, 0.1), physics=False)
        scene.add_light(DomeLight(intensity=1.2, color=(1.0, 1.0, 1.0)), name="dome")
        scene.add_light(
            RectLight(center=(0.0, -2.0, 2.0), size=(2.0, 2.0), dir=(0.0, 0.7, -0.7), intensity=10.0),
            name="key",
        )
        assert not scene.finalized

        cfg = RenderConfig(width=64, height=48, spp=2, max_bounce=2, enable_denoising=False, enable_taa=False)
        sync = InteractiveRenderSync(scene=scene, device=device, config=cfg, backend="ektro")
        stack.callback(sync.close)
        cam = Camera(pos=(0.0, -1.6, 0.5), lookat=(0.0, 0.0, 0.5), up=(0.0, 0.0, 1.0))
        tpl = sync.build(camera=cam)
        out_red = sync.render()["color"].copy()
        assert out_red.shape == (48, 64, 3)
        center_red = out_red[24, 32]
        assert int(center_red[0]) > int(center_red[2])

        # Edit ball material to blue via COW -> sync_materials() in place (no geometry rebuild).
        mat = ball.get_materials()[0]
        mat.set_parameter("diffuseColor", value=(0.05, 0.15, 0.95))
        geom_ptr_before = tpl.base_geoms[0].positions.ptr
        sync.sync_materials()
        assert tpl.base_geoms[0].positions.ptr == geom_ptr_before
        out_blue = sync.render()["color"].copy()
        center_blue = out_blue[24, 32]
        assert int(center_blue[2]) > int(center_blue[0])

        # Move ball far off-screen in configuring mode -> sync_transforms() updates pose in place.
        ball.set_world_xform(
            ek.math.transform_compose(ek.vec3(10.0, 0.0, 0.5), ek.quat(0.0, 0.0, 0.0, 1.0), ek.vec3(1.0, 1.0, 1.0))
        )
        sync.sync_transforms()
        assert not sync.transform_sync_needs_rebuild
        out_moved = sync.render()["color"].copy()
        assert not np.array_equal(out_blue, out_moved)
