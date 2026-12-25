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

"""Integration tests for ENV routing, frame delivery and native resource ownership."""

from contextlib import ExitStack

import numpy as np
import pytest
from ektro.tests.devices import get_devices
from pxr import Usd, UsdGeom

from lambdasim import CameraSpec, RenderConfig, Scene
from lambdasim.rendering import LambdaRender
from lambdasim.rendering.backend import LambdaRenderBackend
from lambdasim.rendering.types import Camera, RenderRigidBodyGeometry


def _decorate(tmp_path, suffix, extent):
    path = tmp_path / f"{suffix}.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/Decor")
    mesh.CreatePointsAttr([(0, 0, 0), (extent, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()
    return path


def _world(stack, device, *, decor=(), ids=()):
    scene = Scene(num_envs=len(ids) or 1)
    stack.callback(scene.close)
    box = scene.add_box("box", half_extents=(0.1, 0.1, 0.1))
    scene.add_table("table")
    if decor:
        scene.add_visual(variants=decor, variant_ids=ids, name="decoration")
    for name, x in (("left", -0.4), ("right", 0.4)):
        scene.add_camera(CameraSpec(name, Camera(pos=(x, -1.0, 1.0), lookat=(0, 0, 0.5))))
    from lambdasim import MujocoEktroSolver

    scene.add_solver(MujocoEktroSolver())
    scene.finalize(device=device)
    scene.reset()
    box.set_root_pose(np.asarray([(i, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) for i in range(scene.num_envs)], dtype=np.float32))
    scene.forward()
    return scene


def _session(stack, scene, *, warmup=0, depth=False):
    cfg = RenderConfig(
        width=64, height=48, spp=1, enable_depth=depth, warmup_frames=warmup, enable_denoising=False, enable_taa=False
    )
    render = LambdaRender(
        scene=scene, device=scene.sim_data.device, config=cfg, camera_names=("left", "right"), backend="ektro"
    )
    stack.callback(render.close)
    render.prepare()
    return render


class RecordingBackend:
    """Record the actual provider output and native call order, without producing pixels."""

    def prepare(self, scene, *, config, device):
        self.scene = scene

    def render(self, *, camera_index, scene_changed):
        return {
            "color": (
                camera_index,
                scene_changed,
                self.scene.rigid_transforms.numpy().tolist(),
                self.scene.base_geoms[-1].positions.numpy().tolist(),
            )
        }

    def close(self):
        self.scene = None


@pytest.mark.parametrize("ids,order", [((0, 0, 1), (0, 1, 2, 0)), ((0, 1, 0), (0, 2, 1, 0))])
def test_visual_variants_share_physics_not_mesh_or_pose(tmp_path, monkeypatch, ids, order):
    monkeypatch.setattr("lambdasim.rendering.render.create_render_backend", lambda *_a, **_k: RecordingBackend())
    with ExitStack() as stack:
        plain = _world(stack, "cpu", ids=ids)
        decor = (_decorate(tmp_path, "short", 1), _decorate(tmp_path, "long", 2))
        scene = _world(stack, "cpu", decor=decor, ids=ids)
        assert scene.physics_groups[0].compositions == plain.physics_groups[0].compositions
        assert scene.sim_data.binding("box", "body_q") == plain.sim_data.binding("box", "body_q")
        decor_entity = scene.get_entity("decoration")
        assert decor_entity.variant_by_env == ids and decor_entity.kind == "visual"
        render = _session(stack, scene)
        monkeypatch.setattr(
            scene, "render_sources_for", lambda *a, **kw: pytest.fail("resolved sources during capture")
        )
        assert render.pool.created == 0
        shared_ptr = None
        for i, env in enumerate(order):
            if i == 3:
                scene.step(dt=1 / 120)
            cam, changed, transforms, vertices = render.capture(env_id=env, camera="left")
            assert changed and cam == (2 if i == 1 else 0)
            assert transforms[0] == pytest.approx(scene._entities["box"].get_link_poses().numpy()[env, 0].tolist())
            assert transforms[1:] == [[0, 0, 0, 0, 0, 0, 1]] * (len(transforms) - 1)
            assert vertices[1][0] == (2 if ids[env] else 1)
            resident = render.pool.resident[render.pool.keys[env]].render_scene
            if i == 0:
                shared_ptr = resident.base_geoms[-1].positions.ptr
            elif i == 3:
                assert resident.base_geoms[-1].positions.ptr == shared_ptr
        assert (render.pool.created, render.pool.hits, render.pool.evicted) == (3, 1, 2)
        cam, changed, *_ = render.capture(env_id=0, camera="right")
        assert cam == 1 and not changed
        scene.invalidate()
        with pytest.raises(RuntimeError, match="generation"):
            render.capture(env_id=0, camera="left")
        render.close()
        assert not render.static_cache._parts


@pytest.mark.parametrize("failure", ("prepare", "warmup", "capture"))
def test_failed_entry_is_released_and_session_cannot_retry(monkeypatch, failure):
    events = []

    class Broken(RecordingBackend):
        def prepare(self, scene, **kwargs):
            super().prepare(scene, **kwargs)
            events.append("open")
            if failure == "prepare":
                raise RuntimeError("injected preparation failure")

        def render(self, **kwargs):
            events.append("render")
            raise RuntimeError("injected render failure")

        def close(self):
            if self.scene is not None:
                events.append("close")
            super().close()

    monkeypatch.setattr("lambdasim.rendering.render.create_render_backend", lambda *_a, **_k: Broken())
    with ExitStack() as stack:
        scene = _world(stack, "cpu")
        render = _session(stack, scene, warmup=int(failure == "warmup"))
        with pytest.raises(RuntimeError, match="injected"):
            render.capture(env_id=0, camera="left")
        with pytest.raises(RuntimeError, match="failed"):
            render.capture(env_id=0, camera="left")
        render.close()
        assert events == (["open", "close"] if failure == "prepare" else ["open", "render", "close"])
        scene.step(dt=1 / 120)


def test_warmup_waits_and_releases_each_read(monkeypatch):
    events = []

    class Probe(RecordingBackend):
        def render(self, **kwargs):
            events.append(("draw", kwargs["camera_index"], kwargs["scene_changed"]))
            return super().render(**kwargs)

    monkeypatch.setattr("lambdasim.rendering.render.create_render_backend", lambda *_a, **_k: Probe())
    with ExitStack() as stack:
        scene = _world(stack, "cpu")
        render = _session(stack, scene, warmup=1)
        with pytest.raises(KeyError):
            render.capture(env_id=0, camera="typo")
        with pytest.raises(ValueError):
            render.capture(env_id=-1, camera="left")
        render.capture(env_id=0, camera="right")
        assert events == [
            ("draw", 0, True),
            ("draw", 1, False),
            ("draw", 1, False),
        ]


@pytest.mark.parametrize("device", get_devices(include_cpu=False))
def test_native_depth_rgb_and_camera_sequence(device):
    with ExitStack() as stack:
        scene = _world(stack, device)
        render = _session(stack, scene, depth=True, warmup=1)
        epoch = scene.sim_data.revision
        for camera in ("left", "right", "left"):
            outputs = render.capture_outputs(env_id=0, camera=camera)
            assert outputs["color"].shape == (48, 64, 3) and str(outputs["color"].dtype) == "uint8"
            assert outputs["depth"].shape == (48, 64) and str(outputs["depth"].dtype) == "float32"
        assert scene.sim_data.revision == epoch
        assert (render.pool.created, render.pool.hits, render.pool.evicted) == (1, 2, 0)
        # A replay can supply its own pose snapshot with no simulation reference at the backend.
        from dataclasses import replace

        import ektro as ek

        original = next(iter(render.pool.resident.values())).render_scene
        poses = ek.clone(original.rigid_transforms)
        replay_scene = replace(
            original,
            rigid_transforms=poses,
            rigid_geoms=[RenderRigidBodyGeometry(g.geoms_id, poses) for g in original.rigid_geoms],
        )
        ek.synchronize(device)
        replay = LambdaRenderBackend()
        stack.callback(replay.close)
        replay.prepare(replay_scene, device=device, config=render.config)
        recorded = replay.render(camera_index=0, scene_changed=True)
        assert recorded["depth"].tobytes() == outputs["depth"].tobytes()
        assert not hasattr(scene, "prepare_rigid_cameras")
        assert not hasattr(scene, "capture_render_group")
        render.close()
        with pytest.raises(RuntimeError, match="closed"):
            render.capture(env_id=0, camera="left")
        scene.step(dt=1 / 120)


def test_ektro_backend_adapter_and_protocol_validation(monkeypatch):
    lr = pytest.importorskip("lambdarenderer")
    import ektro as ek
    from lambdarenderer.protocol import SceneReader, capture_scene

    from lambdasim.rendering.backend import EktroRenderBackend, _ektro_scene_view

    created = []

    class FakeEktroRenderer:
        def __init__(self, scene, config, device, *, debug=False):
            source = capture_scene(scene)
            SceneReader(debug=True).validate(source)
            self.scene = source
            self.config = config
            self.device = device
            self.debug = debug
            self.camera_index = 0
            self.updates = 0
            self.closed = False
            created.append(self)

        def set_render_config(self, config):
            self.config = config

        def update_scene(self, scene):
            source = capture_scene(scene)
            SceneReader(debug=True).validate(source)
            self.scene = source
            self.updates += 1

        def set_camera_index(self, index):
            self.camera_index = index

        def reset_accumulation(self, camera_index=None):
            del camera_index

        def render(self):
            h, w = self.config.height, self.config.width
            rgb = ek.zeros((h, w, 3), dtype=ek.uint8, device="cpu")
            depth = ek.zeros((h, w), dtype=ek.float32, device="cpu")
            return lr.RenderResult(linear_rgb=None, display_rgb=rgb, sample_count=self.config.spp, depth=depth)

        def close(self):
            self.closed = True

    monkeypatch.setattr(lr, "Renderer", FakeEktroRenderer)

    with ExitStack() as stack:
        scene = _world(stack, "cpu")
        cfg = RenderConfig(width=64, height=48, spp=2, enable_depth=True, warmup_frames=0)
        render = LambdaRender(
            scene=scene,
            device="cpu",
            config=cfg,
            camera_names=("left", "right"),
            backend="ektro",
        )
        stack.callback(render.close)
        render.prepare()
        outputs = render.capture_outputs(env_id=0, camera="left")
        assert outputs["color"].shape == (48, 64, 3) and str(outputs["color"].dtype) == "uint8"
        assert outputs["depth"].shape == (48, 64) and str(outputs["depth"].dtype) == "float32"
        assert outputs["sample_count"] == 2
        right = render.capture(env_id=0, camera="right")
        assert right.shape == (48, 64, 3) and str(right.dtype) == "uint8"
        assert len(created) == 1
        assert created[0].updates == 1
        assert created[0].camera_index == 1
        assert isinstance(render.pool.resident[render.pool.keys[0]].backend, EktroRenderBackend)

        # Also validate direct device-array zero-copy mode.
        direct = EktroRenderBackend(return_device_arrays=True)
        stack.callback(direct.close)
        raw_scene = render.pool.resident[render.pool.keys[0]].render_scene
        adapted = _ektro_scene_view(raw_scene)
        assert all(type(g.geo_flag) is bool for g in adapted.base_geoms)
        direct.prepare(raw_scene, config=cfg, device="cpu")
        dev_out = direct.render(camera_index=0, scene_changed=False)
        assert isinstance(dev_out["color"], ek.EkArray)
        assert isinstance(dev_out["depth"], ek.EkArray)
