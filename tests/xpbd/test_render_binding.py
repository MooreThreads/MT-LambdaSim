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

import numpy as np

from lambdasim import Scene, XPBDCloth, XPBDConfig, XPBDContact, XPBDSolver
from lambdasim.rendering.cache import RenderSlot
from lambdasim.rendering.config import RenderConfig
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate


def test_packed_positions_bind_to_shared_soft_render_template():
    scene = Scene(num_envs=2)
    scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        initial_transform=((0.0, 0.0, 0.5), (0.5, 0.0, 0.5)),
        name="tshirt",
    )
    solver = XPBDSolver(
        XPBDConfig(
            cloths={"tshirt": XPBDCloth("fabric", "cloth")},
            rigid_colliders={},
            contact=XPBDContact(enabled_group_pairs=(("cloth", "cloth"),)),
            substep_count=1,
            constraint_iterations=1,
            collision_passes=0,
            enable_self_collision=False,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device="cpu")
    try:
        template = RenderTemplate.from_scene(
            scene,
            None,
            lambda env_id: (),
            device="cpu",
            env_ids=(0, 1),
            names=(),
            static_cache=RenderStaticCache(device="cpu"),
        )
        assert tuple(template.soft_positions.shape) == (2, 5128, 3)
        assert template.soft_position_origins.to_list() == [
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.5],
        ]
        assert tuple(template.soft_geoms[0].positions.shape) == (29787, 3)
        assert template.soft_geoms[0].uv.shape == (29787, 2)
        assert tuple(template.soft_geoms[0].indices.shape) == (9929, 3)

        class StubBackend:
            def render(self, *, camera_index, scene_changed):
                del camera_index, scene_changed
                return {"color": "frame"}

        slot = RenderSlot(template, RenderConfig(width=8, height=8, spp=1), env_ids=(0, 1), body_poses=None)
        slot.backend = StubBackend()
        slot.camera_names = ("head",)
        slot._camera_indices = {(0, "head"): 0, (1, "head"): 1}
        slot._state = "ready"
        assert slot.capture_outputs(env_id=1, camera="head")["color"] == "frame"
        source_indices = template.soft_copy_vertex_index.numpy()
        expected = scene.sim_data.storage(scene.sim_data.binding("tshirt", "positions"))[1].numpy() + np.array(
            [0.5, 0.0, 0.5],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            template.soft_render_positions.numpy(),
            expected[source_indices],
            atol=1.0e-6,
        )
    finally:
        scene.close()
