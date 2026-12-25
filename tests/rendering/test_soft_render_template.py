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

"""Verify IPC cloth positions are bound to the native soft-render contract."""

from contextlib import ExitStack

import numpy as np
import pytest

from lambdasim import (
    CameraSpec,
    IPCConfig,
    IPCContact,
    IPCSolver,
    IPCTriangleFEM,
    LambdaRender,
    RenderConfig,
    Scene,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
)
from lambdasim.rendering.cache import RenderSlot
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate
from lambdasim.rendering.types import Camera


def _scene() -> Scene:
    scene = Scene()
    scene.add_camera(
        CameraSpec(
            "head",
            Camera(pos=(2.0, -2.0, 1.0), lookat=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)),
        )
    )
    scene.add_soft(
        "assets/cloth/twisted_curtain/geometry.usdc",
        constraints="assets/cloth/twisted_curtain/constraints.usdc",
        simulation_mesh="/Curtain/SimMesh",
        name="cloth",
    )
    scene.add_solver(
        IPCSolver(
            IPCConfig(
                cloths={
                    "cloth": IPCTriangleFEM(
                        contact_material="cloth",
                        collision_group="cloth",
                    )
                },
                collision_proxies={},
                contact=IPCContact(
                    default_friction=0.5,
                    enabled_group_pairs=(("cloth", "cloth"),),
                ),
            )
        )
    )
    scene.finalize(device="cpu")
    scene.reset()
    return scene


def test_ipc_positions_are_borrowed_by_soft_render_geometry():
    with ExitStack() as stack:
        scene = _scene()
        stack.callback(scene.close)
        cloth = scene.entities[0]
        description = scene.compile_rigid(env_id=0).description
        template = RenderTemplate.from_scene(
            scene,
            description,
            lambda env_id: scene.sensors.for_env(env_id),
            device="cpu",
            env_ids=(0,),
            names=("head",),
            static_cache=RenderStaticCache(device="cpu"),
        )

        geometry = template.soft_geoms[0]
        positions = cloth.read("positions").array
        assert geometry.indices.shape == (8890, 3)
        assert geometry.offset_indices.to_list() == [0, 8890]
        assert geometry.material_ids.to_list() == [0]
        assert geometry.positions is positions
        assert positions.ptr == geometry.positions.ptr

        before = float(positions[0, 2])
        scene.step(dt=1.0 / 120.0)
        assert float(positions[0, 2]) < before
        assert geometry.positions.ptr == positions.ptr


def test_cloth_only_prepare_binds_camera_without_rigid_solver(monkeypatch):
    class RecordingSlot:
        def __init__(self, template, config, **kwargs):
            self.render_scene = template
            self.config = config
            self.body_poses = kwargs["body_poses"]

        def prepare(self, *, config=None):
            self.config = config

        def warmup(self, count=None):
            self.warmup_count = count

        def capture(self, **view):
            return self.render_scene

        def close(self):
            self.render_scene = None

    monkeypatch.setattr("lambdasim.rendering.render.RenderSlot", RecordingSlot)
    with ExitStack() as stack:
        scene = _scene()
        stack.callback(scene.close)
        monkeypatch.setattr(
            scene,
            "compile_rigid",
            lambda **kwargs: pytest.fail(f"renderer recompiled rigid scene: {kwargs}"),
        )
        render = LambdaRender(
            scene=scene,
            device="cpu",
            config=RenderConfig(width=64, height=48, spp=1, warmup_frames=0),
        )
        stack.callback(render.close)
        pool = render.prepare()
        template = render.capture(env_id=0, camera="head")
        slot = pool.resident[pool.keys[0]]
        assert slot.body_poses is None
        assert len(template.soft_geoms) == 1
        assert template.rigid_geoms == []


def test_soft_only_renderer_updates_native_scene_without_body_poses():
    class StubBackend:
        def __init__(self):
            self.updates = 0
            self.camera = None

        def render(self, *, camera_index, scene_changed):
            if scene_changed:
                self.updates += 1
            self.camera = camera_index
            return {"color": "frame"}

    with ExitStack() as stack:
        scene = _scene()
        stack.callback(scene.close)
        description = scene.compile_rigid(env_id=0).description
        template = RenderTemplate.from_scene(
            scene,
            description,
            lambda env_id: scene.sensors.for_env(env_id),
            device="cpu",
            env_ids=(0,),
            names=("head",),
            static_cache=RenderStaticCache(device="cpu"),
        )
        slot = RenderSlot(template, RenderConfig(), env_ids=(0,), body_poses=None)
        backend = StubBackend()
        slot.backend = backend
        slot.camera_names = ("head",)
        slot._camera_indices = {(0, "head"): 0}
        slot._state = "ready"

        assert slot.capture(env_id=0, camera="head") == "frame"
        assert backend.updates == 1
        assert backend.camera == 0


def test_bound_high_mesh_preserves_face_varying_uv_seams():
    with ExitStack() as stack:
        scene = Scene()
        stack.callback(scene.close)
        scene.add_soft(
            "assets/cloth/sweater_highlow/sweater_8_bound.usdc",
            constraints="assets/cloth/sweater_highlow/constraint.usda",
            simulation_mesh="/Asset/Geometry/SimMesh",
            name="sweater",
        )
        scene.add_solver(
            XPBDSolver(
                XPBDConfig(
                    cloths={"sweater": XPBDCloth("fabric", "cloth")},
                    rigid_colliders={},
                    contact=XPBDContact(enabled_group_pairs=(("cloth", "cloth"),)),
                    substep_count=1,
                    constraint_iterations=1,
                    collision_passes=0,
                    enable_self_collision=False,
                )
            )
        )
        scene.finalize(device="cpu")
        scene.reset()
        template = RenderTemplate.from_scene(
            scene,
            None,
            lambda env_id: (),
            device="cpu",
            env_ids=(0,),
            names=(),
            static_cache=RenderStaticCache(device="cpu"),
        )

        geometry = template.soft_geoms[0]
        copy_vertex_index = template.soft_copy_vertex_index
        assert copy_vertex_index is not None
        source_indices = copy_vertex_index.numpy()
        uv = geometry.uv.numpy()
        assert source_indices.shape == (geometry.indices.shape[0] * 3,)
        assert uv.shape == (source_indices.shape[0], 2)
        assert np.unique(source_indices).shape[0] < source_indices.shape[0]

        point_ids, counts = np.unique(source_indices, return_counts=True)
        repeated = point_ids[counts > 1]
        assert any(np.unique(uv[source_indices == point_id], axis=0).shape[0] > 1 for point_id in repeated)

        template.sync_soft_positions(0)
        origin = np.asarray(tuple(template.soft_position_origins[0]), dtype=np.float32)
        source_positions = template.soft_positions[0].numpy() + origin
        np.testing.assert_allclose(template.soft_render_positions.numpy(), source_positions[source_indices], atol=1e-6)

        template.sync_soft_normals(0)
        source_normals = template.soft_normals[0].numpy()
        np.testing.assert_allclose(template.soft_render_normals.numpy(), source_normals[source_indices], atol=1e-6)
