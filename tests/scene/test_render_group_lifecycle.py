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

"""RenderSlot lifecycle, RenderCache LRU residency, RenderTemplate, and light sync tests."""

from types import SimpleNamespace

import ektro as ek
import numpy as np
import pytest

from lambdasim import (
    DomeLight,
    MujocoBuildConfig,
    MujocoEktroSolver,
    RenderConfig,
    Scene,
    SimData,
    resolve_asset_path,
)
from lambdasim.rendering.cache import RenderCache, RenderSlot
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate
from lambdasim.rendering.types import Camera


def test_render_slot_prepare_warmup_capture_close():
    events = []

    class FakeBackend:
        def prepare(self, scene, *, config, device):
            events.append("prepare")

        def render(self, *, camera_index, scene_changed):
            events.append(("render", camera_index, scene_changed))
            return {"color": len(events)}

        def close(self):
            events.append("close")

    template = SimpleNamespace(
        device="cpu",
        camera_names=("head",),
        sync_env=lambda env_id, body_poses=None: None,
    )
    slot = RenderSlot(
        template,
        RenderConfig(warmup_frames=3),
        env_ids=(0,),
        backend_factory=FakeBackend,
    )
    slot.prepare()
    with pytest.raises(RuntimeError):
        slot.capture(env_id=0, camera="head")
    slot.warmup()
    assert len([e for e in events if isinstance(e, tuple)]) == 3
    slot.capture(env_id=0, camera="head")
    slot.close()
    assert events[0] == "prepare" and events[-1] == "close"


def test_render_slot_skips_warmup_when_backend_has_no_temporal_history():
    events = []

    class StatelessBackend:
        requires_temporal_warmup = False

        def prepare(self, scene, *, config, device):
            events.append("prepare")

        def render(self, *, camera_index, scene_changed):
            events.append(("render", camera_index, scene_changed))
            return {"color": len(events)}

        def close(self):
            events.append("close")

    template = SimpleNamespace(
        device="cpu",
        camera_names=("head",),
        sync_env=lambda env_id, body_poses=None: None,
    )
    slot = RenderSlot(
        template,
        RenderConfig(warmup_frames=5),
        env_ids=(0,),
        backend_factory=StatelessBackend,
    )
    slot.prepare()
    with pytest.raises(ValueError, match="non-negative"):
        slot.warmup(-1)
    slot.warmup(5)
    assert [e for e in events if isinstance(e, tuple)] == []
    slot.capture(env_id=0, camera="head")
    assert len([e for e in events if isinstance(e, tuple)]) == 1
    slot.close()


def test_renderer_cache_groups_rows_and_reads_current_pose_after_eviction():
    poses = [10, 20, 30]
    events = []

    class ProbeSlot:
        def __init__(self, key, rows):
            self.key = key
            self.env_ids = rows

        def prepare(self, *, config=None):
            events.append(("create", self.key, self.env_ids))

        def warmup(self, count=0):
            events.append(("warm", self.key, count))

        def capture(self, *, env_id, camera):
            return poses[env_id], camera

        def close(self):
            events.append(("close", self.key))

    pool = RenderCache(keys=("a", "a", "b"), capacity=1, factory=lambda key, rows: ProbeSlot(key, rows))
    pool.prepare(config=SimpleNamespace(warmup_frames=5))
    assert pool.capture(env_id=1, camera="head") == (20, "head")
    assert pool.capture(env_id=0, camera="closeup") == (10, "closeup")
    assert pool.capture(env_id=2, camera="head") == (30, "head")
    poses[0] = 40
    assert pool.capture(env_id=0, camera="head") == (40, "head")
    assert (pool.created, pool.hits, pool.evicted) == (3, 1, 2)
    pool.close()
    assert events == [
        ("create", "a", (0, 1)),
        ("warm", "a", 5),
        ("close", "a"),
        ("create", "b", (2,)),
        ("warm", "b", 5),
        ("close", "b"),
        ("create", "a", (0, 1)),
        ("warm", "a", 5),
        ("close", "a"),
    ]


def test_two_cameras_sync_one_row_once_per_epoch():
    seen = []
    epoch = [0]
    template = RenderTemplate(
        device="cpu",
        base_geoms=[None],
        rigid_transforms=ek.zeros((1, 7), dtype=ek.float32, device="cpu"),
    )
    template.trans_indexes = ek.array([1], dtype=ek.int32, device="cpu")
    slot = RenderSlot(
        template,
        None,
        env_ids=(0,),
        body_poses=ek.zeros((1, 1, 7), dtype=ek.float32, device="cpu"),
        revision=lambda: epoch[0],
    )
    slot.backend = SimpleNamespace(
        render=lambda *, camera_index, scene_changed: (seen.append(1) if scene_changed else None, {"color": 0})[1]
    )
    slot.camera_names = ("head", "closeup")
    slot._camera_indices = {(0, "head"): 0, (0, "closeup"): 1}
    slot._state = "ready"
    slot.capture(env_id=0, camera="head")
    slot.capture(env_id=0, camera="closeup")
    epoch[0] += 1
    slot.capture(env_id=0, camera="head")
    assert seen == [1, 1]


def test_renderer_multiple_lights_and_generic_producer():
    seen_lights = []
    sim_data = SimData(device="cpu", num_envs=1)
    template = RenderTemplate(
        device="cpu",
        base_geoms=[None],
        lights=[DomeLight(), DomeLight()],
        rigid_transforms=ek.zeros((1, 7), dtype=ek.float32, device="cpu"),
    )
    template.trans_indexes = ek.array([1], dtype=ek.int32, device="cpu")
    slot = RenderSlot(
        template,
        RenderConfig(),
        env_ids=(0,),
        body_poses=ek.zeros((1, 1, 7), dtype=ek.float32, device="cpu"),
        revision=lambda: sim_data.revision,
        sync_lights=lambda target: seen_lights.append(list(target.lights)),
    )
    slot.backend = SimpleNamespace(
        render=lambda *, camera_index, scene_changed: {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
    )
    slot.camera_names = ("head",)
    slot._camera_indices = {(0, "head"): 0}
    slot._state = "ready"
    slot.capture(env_id=0, camera="head")
    assert len(seen_lights) == 1 and len(seen_lights[0]) == 2


def test_render_static_cache_shares_geometry_buffers():
    scene = Scene(num_envs=2)
    scene.add_box("box", half_extents=(0.1, 0.1, 0.1), pos=(0, 0, 0.2))
    scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=10, njmax=30)))
    scene.finalize(device="cpu")
    try:
        desc = scene._physics_groups["physics"].compositions[0]
        cache = RenderStaticCache(device="cpu")
        cams = lambda _env: (Camera(pos=(1, 0, 1), lookat=(0, 0, 0)),)
        t1 = RenderTemplate.from_scene(
            scene, desc, cams, device="cpu", env_ids=(0,), names=("main",), static_cache=cache
        )
        t2 = RenderTemplate.from_scene(
            scene, desc, cams, device="cpu", env_ids=(1,), names=("main",), static_cache=cache
        )
        assert len(t1.base_geoms) == len(t2.base_geoms) == 1
        assert t1.base_geoms[0].positions.ptr == t2.base_geoms[0].positions.ptr
        assert t1.base_geoms[0].indices.ptr == t2.base_geoms[0].indices.ptr
    finally:
        scene.close()


def test_render_config_depth_opt_in():
    lr = pytest.importorskip("lambdarenderer")

    cfg_default = RenderConfig().to_ektro()
    assert int(cfg_default.output_mask) == int(lr.RenderOutput.COLOR)
    cfg_depth = RenderConfig(enable_depth=True).to_ektro()
    assert int(cfg_depth.output_mask) == int(lr.RenderOutput.COLOR | lr.RenderOutput.DEPTH)


def test_default_visual_template_excludes_usd_physics_colliders():
    bottle_usd = resolve_asset_path("objects/001_bottle/0/001_bottle_0.usda")
    scene = Scene()
    bottle = scene.add_rigid(bottle_usd, name="bottle")
    scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=16, njmax=64)))
    scene.finalize(device="cpu")
    try:
        desc = scene._physics_groups["physics"].compositions[0]
        cams = lambda _env: (Camera(pos=(1, 0, 1), lookat=(0, 0, 0)),)
        template = RenderTemplate.from_scene(scene, desc, cams, device="cpu", env_ids=(0,), names=("main",))
        assert bottle.name == "bottle"
        assert len(template.base_geoms) == 1
    finally:
        scene.close()


def test_default_visual_template_falls_back_to_collider_when_no_separate_visual_exists(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    usd_path = tmp_path / "collider_only.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    root_prim = UsdGeom.Xform.Define(stage, "/BoxOnly")
    stage.SetDefaultPrim(root_prim.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    body = UsdGeom.Xform.Define(stage, "/BoxOnly/Body")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/BoxOnly/Body/ColliderMesh")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.GetRootLayer().Save()

    scene = Scene()
    scene.add_rigid(usd_path, name="box_only")
    scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=16, njmax=64)))
    scene.finalize(device="cpu")
    try:
        desc = scene._physics_groups["physics"].compositions[0]
        cams = lambda _env: (Camera(pos=(1, 0, 1), lookat=(0, 0, 0)),)
        template = RenderTemplate.from_scene(scene, desc, cams, device="cpu", env_ids=(0,), names=("main",))
        assert len(template.base_geoms) == 1
    finally:
        scene.close()


def test_visual_template_excludes_standalone_static_collider_and_keeps_deferred_prims_unexpanded(tmp_path, monkeypatch):
    from pxr import Usd, UsdGeom, UsdPhysics
    from ektro._src.usd.compact_source import DeferredPrims

    usd_path = tmp_path / "static_col_and_vis.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    vis = UsdGeom.Mesh.Define(stage, "/World/VisualMesh")
    vis.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    vis.CreateFaceVertexCountsAttr([3])
    vis.CreateFaceVertexIndicesAttr([0, 1, 2])

    col = UsdGeom.Mesh.Define(stage, "/World/StaticCollider")
    col.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    col.CreateFaceVertexCountsAttr([3])
    col.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())

    inactive = UsdGeom.Xform.Define(stage, "/World/Inactive")
    dead_col = UsdGeom.Mesh.Define(stage, "/World/Inactive/DeadCol")
    dead_col.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    dead_col.CreateFaceVertexCountsAttr([3])
    dead_col.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(dead_col.GetPrim())
    inactive.GetPrim().SetActive(False)
    stage.GetRootLayer().Save()

    scene = Scene()
    scene.add_visual(usd_path, name="static_scene")
    scene.finalize(device="cpu")
    try:
        resolved_paths: list[str] = []
        orig_resolve = DeferredPrims.resolve

        def spy_resolve(self, path):
            resolved_paths.append(path)
            return orig_resolve(self, path)

        monkeypatch.setattr(DeferredPrims, "resolve", spy_resolve)
        cams = lambda _env: (Camera(pos=(1, 0, 1), lookat=(0, 0, 0)),)
        template = RenderTemplate.from_scene(scene, None, cams, device="cpu", env_ids=(0,), names=("main",))
        assert len(template.base_geoms) == 1
        assert "/World/VisualMesh" not in resolved_paths
        assert "/World/StaticCollider" not in resolved_paths
        assert resolved_paths == []
    finally:
        scene.close()
