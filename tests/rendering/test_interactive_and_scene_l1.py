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

"""Tests for Scene L1 APIs, USD purpose/material projection, and InteractiveRenderSync."""

from contextlib import ExitStack

import numpy as np
import pytest
from ektro.tests.devices import get_devices
from pxr import Usd, UsdGeom

from lambdasim import (
    CameraSpec,
    DirectionalLight,
    DomeLight,
    InteractiveRenderSync,
    MujocoEktroSolver,
    PointLight,
    RectLight,
    RenderConfig,
    Scene,
    SphereLight,
)
from lambdasim.assets.usd.material_projection import (
    material_parameter_is_connected,
    material_parameter_value,
    resolve_material_texture,
)
from lambdasim.assets.usd.purpose import effective_view_purposes, normalize_display_purposes
from lambdasim.rendering.types import Camera, project_lights_for_backend


def _usd_with_camera_and_purposes(tmp_path):
    path = tmp_path / "scene_purposes.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    render_mesh = UsdGeom.Mesh.Define(stage, "/RenderTri")
    render_mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    render_mesh.CreateFaceVertexCountsAttr([3])
    render_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    render_mesh.CreatePurposeAttr(UsdGeom.Tokens.render)

    guide_mesh = UsdGeom.Mesh.Define(stage, "/GuideTri")
    guide_mesh.CreatePointsAttr([(0, 0, 1), (1, 0, 1), (0, 1, 1)])
    guide_mesh.CreateFaceVertexCountsAttr([3])
    guide_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    guide_mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)

    cam = UsdGeom.Camera.Define(stage, "/AuthoredCam")
    cam.CreateFocalLengthAttr(35.0)
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateClippingRangeAttr((0.2, 500.0))
    UsdGeom.XformCommonAPI(cam).SetTranslate((1.0, 2.0, 3.0))

    stage.GetRootLayer().Save()
    return path


def test_scene_l1_lights_cameras_step_callbacks_and_initial_transform(tmp_path):
    usd_path = _usd_with_camera_and_purposes(tmp_path)
    with ExitStack() as stack:
        scene = Scene(num_envs=2)
        stack.callback(scene.close)

        box = scene.add_box("box", half_extents=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5))
        visual = scene.add_visual(usd_path, name="props", initial_transform=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        scene.add_camera(CameraSpec("main", Camera(pos=(0.0, -2.0, 1.0), lookat=(0.0, 0.0, 0.5))))

        assert scene.light_revision == 0
        scene.add_light(DomeLight(intensity=0.5))
        scene.add_light(SphereLight(center=(1.0, 2.0, 3.0), radius=0.25, intensity=4.0))
        assert scene.light_revision == 2
        assert len(scene.lights) == 2
        assert isinstance(scene.lights[1], SphereLight)

        projected = project_lights_for_backend(scene.lights)
        assert isinstance(projected[1], PointLight)
        assert projected[1].pos == (1.0, 2.0, 3.0)

        scene.update_light(0, DirectionalLight(dir=(0.0, 0.0, -1.0), intensity=2.0))
        assert scene.light_revision == 3
        assert isinstance(scene.lights[0], DirectionalLight)

        cams = scene.list_viewport_cameras()
        cam_paths = [c.camera_path for c in cams]
        assert "main" in cam_paths
        assert "/AuthoredCam" in cam_paths

        main_pose = scene.get_viewport_camera("main", env_index=1)
        assert main_pose.position == (0.0, -2.0, 1.0)
        usd_pose = scene.get_viewport_camera("/AuthoredCam", env_index=0)
        assert usd_pose.position == pytest.approx((11.0, 2.0, 3.0))
        assert usd_pose.near == pytest.approx(0.2)

        purposes = effective_view_purposes(visual.asset_for(0).geo_domain)
        assert set(purposes) == {"render", "guide"}
        assert normalize_display_purposes(("render",)) == ("default", "render")
        assert callable(material_parameter_value)
        assert callable(material_parameter_is_connected)
        assert callable(resolve_material_texture)

        scene.add_solver(MujocoEktroSolver())
        scene.finalize(device="cpu")
        scene.reset()

        steps = []
        cb = scene.subscribe_step_completed(lambda ctx: steps.append(ctx.step_index))
        scene.step(dt=1.0 / 120.0)
        assert steps == [1]
        scene.unsubscribe_step_completed(cb)
        scene.step(dt=1.0 / 120.0)
        assert steps == [1]
        assert box.get_link_poses().shape == (2, 1, 7)


def test_add_rigid_initial_transform_shifts_compiled_body(tmp_path):
    path = tmp_path / "rigid_box.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    from pxr import UsdPhysics

    xform = UsdGeom.Xform.Define(stage, "/Body")
    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Body/Geom")
    cube.CreateSizeAttr(0.2)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()

    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        body = scene.add_rigid(
            path,
            name="cube",
            initial_transform=(1.5, -2.0, 3.0, 0.0, 0.0, 0.0, 1.0),
        )
        scene.add_solver(MujocoEktroSolver())
        scene.finalize(device="cpu")
        scene.reset()
        pos = body.get_link_poses().numpy()[0, 0, :3]
        assert pos == pytest.approx([1.5, -2.0, 3.0], abs=1e-4)


def test_interactive_render_sync_lifecycle_previews_and_backend_switch(tmp_path):
    usd_path = _usd_with_camera_and_purposes(tmp_path)
    calls = []

    class StubBackend:
        def __init__(self, tag):
            self.tag = tag
            self.closed = False

        def prepare(self, scene, *, config, device):
            self.scene = scene
            self.config = config
            calls.append(("prepare", self.tag, len(scene.base_geoms)))

        def set_config(self, config):
            self.config = config
            calls.append(("config", self.tag, config.spp))

        def render(self, *, camera_index, scene_changed):
            calls.append(("render", self.tag, camera_index, scene_changed))
            return {
                "color": self.scene.rigid_transforms.numpy().copy(),
                "lights": len(self.scene.lights),
            }

        def close(self):
            self.closed = True
            calls.append(("close", self.tag))

    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        box = scene.add_box("box", half_extents=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5))
        scene.add_visual(usd_path, name="props")
        scene.add_light(DomeLight(intensity=0.8))
        scene.add_solver(MujocoEktroSolver())
        scene.finalize(device="cpu")
        scene.reset()

        sync = InteractiveRenderSync(
            scene=scene,
            device="cpu",
            config=RenderConfig(width=64, height=48, spp=2, warmup_frames=0),
            backend=lambda: StubBackend("b1"),
        )
        stack.callback(sync.close)

        rs_render_only = sync.build(display_purposes=("render",))
        count_render_only = len(rs_render_only.base_geoms)
        rs_with_guide = sync.build(display_purposes=("render", "guide"))
        assert len(rs_with_guide.base_geoms) == count_render_only + 1

        # Transform previews must overlay on active transforms without mutating SimData.
        before_sim = box.get_link_poses().numpy().copy()
        sync.sync_transform_previews([("box", (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))])
        out = sync.render()
        assert out["color"][0, 0] == pytest.approx(before_sim[0, 0, 0] + 2.0, abs=1e-5)
        assert np.allclose(box.get_link_poses().numpy(), before_sim)

        # Clearing previews restores canonical transforms.
        sync.sync_transform_previews([])
        out_restored = sync.render()
        assert out_restored["color"][0, 0] == pytest.approx(before_sim[0, 0, 0], abs=1e-5)

        # Light sync, camera update, config update, and live backend switch.
        scene.update_light(0, SphereLight(center=(0.0, 0.0, 2.0), radius=0.3, intensity=3.0))
        sync.sync_lights()
        sync.set_camera(Camera(pos=(1.0, -2.0, 1.5), lookat=(0.0, 0.0, 0.5)))
        sync.set_config(RenderConfig(width=64, height=48, spp=8, warmup_frames=0))
        sync.set_backend(lambda: StubBackend("b2"))
        out_b2 = sync.render()
        assert out_b2["lights"] == 1
        assert ("config", "b1", 8) in calls
        assert ("close", "b1") in calls
        assert ("prepare", "b2", len(rs_with_guide.base_geoms)) in calls


@pytest.mark.parametrize("device", get_devices(include_cpu=False))
def test_interactive_render_sync_ektro_gpu(device):
    pytest.importorskip("lambdarenderer")
    with ExitStack() as stack:
        scene = Scene(num_envs=1)
        stack.callback(scene.close)
        scene.add_box("box", half_extents=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5))
        scene.add_table("table")
        scene.add_light(DomeLight(intensity=1.0))
        scene.add_light(
            RectLight(
                center=(0.5, -0.5, 1.5),
                size=(0.5, 0.5),
                dir=(0.0, 0.0, -1.0),
                area_tangent=(1.0, 0.0, 0.0),
                intensity=2.0,
            )
        )
        scene.add_solver(MujocoEktroSolver())
        scene.finalize(device=device)
        scene.reset()

        cfg = RenderConfig(width=64, height=48, spp=2, enable_depth=True, warmup_frames=0)
        sync = InteractiveRenderSync(scene=scene, device=device, config=cfg, backend="ektro")
        stack.callback(sync.close)
        sync.build(camera=Camera(pos=(0.0, -1.2, 1.0), lookat=(0.0, 0.0, 0.5), up=(0.0, 0.0, 1.0)))
        assert sync.backend_name == "ektro"
        out = sync.render()
        assert out["color"].shape == (48, 64, 3)
        assert out["depth"].shape == (48, 64)


def test_fixed_rigid_mount_preserves_each_environment_pose(tmp_path):
    from pxr import UsdPhysics

    path = tmp_path / "fixed_box.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    body_prim = UsdGeom.Xform.Define(stage, "/Body").GetPrim()
    stage.SetDefaultPrim(body_prim)
    UsdPhysics.RigidBodyAPI.Apply(body_prim)
    cube = UsdGeom.Cube.Define(stage, "/Body/Geom")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    poses = ((0., 0., .8, 0., 0., 0., 1.), (.2, -.3, 1., 0., 0., 1., 0.))

    with ExitStack() as stack:
        scene = Scene(num_envs=2)
        stack.callback(scene.close)
        body = scene.add_rigid(path, name="fixture", static=True, initial_transform=poses)
        assert scene.rigid_mounts(1)[0].initial_transform == poses[1]
        scene.add_solver(MujocoEktroSolver())
        scene.finalize(device="cpu")
        scene.reset()
        np.testing.assert_allclose(body.get_link_poses().numpy()[:, 0], poses, atol=1e-6)


def test_omnipbr_literal_albedo_upload_preserves_texture_and_uv_transform(tmp_path):
    import ektro as ek
    from PIL import Image

    from lambdasim.rendering.template import RenderTemplate

    path = tmp_path / "desk_albedo.png"
    Image.new("RGB", (2, 2), (208, 132, 67)).save(path)
    params = {
        "diffuse_texture": ek.MaterialParameter("diffuse_texture", "asset", str(path)),
        "diffuse_color_constant": ek.MaterialParameter("diffuse_color_constant", "color3f", (.5, .5, .5)),
        "texture_scale": ek.MaterialParameter("texture_scale", "float2", (2., 3.)),
        "texture_translate": ek.MaterialParameter("texture_translate", "float2", (.25, .1)),
        "diffuse_tint": ek.MaterialParameter("diffuse_tint", "color3f", (.8, .9, 1.)),
        "normalmap_texture": ek.MaterialParameter("normalmap_texture", "asset", str(path)),
        "bump_factor": ek.MaterialParameter("bump_factor", "float", .5),
        "reflectionroughness_texture": ek.MaterialParameter("reflectionroughness_texture", "asset", str(path)),
        "reflection_roughness_texture_influence": ek.MaterialParameter("reflection_roughness_texture_influence", "float", .5),
        "reflection_roughness_constant": ek.MaterialParameter("reflection_roughness_constant", "float", .2),
        "specular_level": ek.MaterialParameter("specular_level", "float", 0.),
    }
    desc = ek.MaterialDescription("desk", "usd:Shader", parameters=params)
    projection = resolve_material_texture(desc, "diffuseColor")
    assert projection.path == str(path)
    assert projection.uv_primvar == "uv"
    assert projection.uv_transform == ((2., 0., .25), (0., 3., .1))
    assert projection.scale == (.8, .9, 1., 1.)
    native = RenderTemplate(device="cpu")._material(desc)
    assert native.albedo.shape == (2, 2, 4)
    assert native.albedo_sampler.uv_offset == (.25, .9)
    assert native.normal.shape == (2, 2, 4)
    assert native.normal_sampler.scale == (1., -1., 2., 1.)
    assert native.roughness.shape == (2, 2, 1)
    assert native.roughness_sampler.scale == (.5,) * 4
    assert native.roughness_sampler.bias == (.1,) * 4
    assert native.use_specular_workflow


def test_render_template_projects_authored_ior():
    import ektro as ek
    from lambdasim.rendering.template import RenderTemplate

    desc = ek.MaterialDescription("glass", "UsdPreviewSurface", parameters={
        "ior": ek.MaterialParameter("ior", "float", 1.45, authored=True),
    })
    assert RenderTemplate(device="cpu")._material(desc).ior == 1.45
