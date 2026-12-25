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

from lambdasim import IPCConfig, IPCContact, IPCSolver, IPCTriangleFEM

from ._fixtures import cloth_scene


@pytest.mark.parametrize("device", get_devices())
def test_cloth_falls_and_republishes_zero_copy_fields(device):
    scene, cloth = cloth_scene(device=device)
    solver = IPCSolver(
        IPCConfig(
            cloths={
                "cloth": IPCTriangleFEM(
                    contact_material="cloth",
                    collision_group="cloth",
                )
            },
            collision_proxies={},
            contact=IPCContact(default_friction=0.5, enabled_group_pairs=(("cloth", "cloth"),)),
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    scene.reset()
    handle = solver.runtime.cloth_handles["cloth"]
    assert cloth.get_positions().array.ptr == solver.runtime.state.fem(handle).positions.ptr
    assert cloth.get_velocities().array.ptr == solver.runtime.state.fem(handle).velocity.ptr
    before = cloth.get_positions().numpy().copy()
    for _ in range(3):
        scene.step(dt=1.0 / 60.0)
    after = cloth.get_positions().numpy()
    assert after.shape == (4, 3)
    assert np.all(after[:, 2] < before[:, 2])
    assert tuple(cloth.get_velocities().shape) == (4, 3)
    scene.reset()
    np.testing.assert_allclose(cloth.get_positions().numpy(), before, atol=1.0e-6)
    scene.close()
