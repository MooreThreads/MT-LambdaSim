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
import pytest
from ektro.tests.devices import get_devices

from lambdasim import Scene, XPBDCloth, XPBDConfig, XPBDContact, XPBDSolver


@pytest.mark.parametrize("device", get_devices())
def test_packed_multi_env_step_and_selected_reset(device):
    scene = Scene(num_envs=2)
    cloth = scene.add_soft(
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
            constraint_iterations=2,
            collision_passes=1,
            post_collision_passes=0,
            enable_self_collision=False,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    try:
        before = cloth.get_positions().numpy().copy()
        scene.step(dt=1.0 / 120.0)
        after = cloth.get_positions().numpy()
        assert before.shape == (2, 5128, 3)
        assert np.isfinite(after).all()
        assert np.any(np.abs(after - before) > 0.0)
        assert solver.status() == 0

        scene.reset(env_ids=(0,))
        reset = cloth.get_positions().numpy()
        np.testing.assert_array_equal(reset[0], before[0])
        np.testing.assert_array_equal(reset[1], after[1])

        with pytest.raises(NotImplementedError, match="all ENV"):
            scene.step(dt=1.0 / 120.0, env_ids=(0,))
    finally:
        scene.close()
