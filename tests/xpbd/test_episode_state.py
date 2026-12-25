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

import ektro as ek
import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import Scene, XPBDCloth, XPBDConfig, XPBDContact, XPBDSolver


@pytest.mark.parametrize("device", get_devices())
def test_selected_episode_state_is_applied_by_next_reset(device):
    scene = Scene(num_envs=2)
    cloth = scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        initial_transform=((0.0, 0.0, 0.5), (0.5, 0.0, 0.5)),
        name="tshirt",
    )
    use_graph = ek.graph_capabilities(device).capture_replay
    solver = XPBDSolver(
        XPBDConfig(
            cloths={"tshirt": XPBDCloth("fabric", "cloth")},
            rigid_colliders={},
            contact=XPBDContact(enabled_group_pairs=(("cloth", "cloth"),)),
            substep_count=1,
            constraint_iterations=2,
            collision_passes=1,
            post_collision_passes=0,
            enable_self_collision=False,
            use_graph=use_graph,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    try:
        baseline = cloth.get_positions().numpy().copy()
        scene.step(dt=1.0 / 120.0)
        after_step = cloth.get_positions().numpy().copy()
        assert np.any(np.abs(after_step - baseline) > 0.0)
        graph = solver.runtime.graph
        if use_graph:
            assert graph is not None

        delta = np.array([0.04, -0.03, 0.02], dtype=np.float32)
        episode = baseline + delta
        origins = solver.runtime.desc.env_origins.to_numpy()
        solver.set_episode_state(
            env_ids=(0, 1),
            positions=episode + origins[:, None, :],
            entity_path="tshirt",
        )
        scene.reset(env_ids=(0, 1))
        if use_graph:
            assert solver.runtime.graph is graph
        reset = cloth.get_positions().numpy()
        np.testing.assert_allclose(reset, episode, atol=1.0e-6)

        selected_episode = episode.copy()
        selected_episode[0] += np.array([0.08, 0.0, 0.0], dtype=np.float32)
        solver.set_episode_state(
            env_ids=(0,),
            positions=selected_episode[[0]] + origins[0, None, :],
            entity_path="tshirt",
        )
        scene.reset(env_ids=(0,))
        partial = cloth.get_positions().numpy()
        np.testing.assert_allclose(partial[0], selected_episode[0], atol=1.0e-6)
        np.testing.assert_allclose(partial[1], episode[1], atol=1.0e-6)
    finally:
        scene.close()
