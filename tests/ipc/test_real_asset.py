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

from lambdasim import (
    IPCConfig,
    IPCContact,
    IPCNativeOptions,
    IPCSolver,
    IPCTriangleFEM,
    Scene,
)


@pytest.mark.parametrize("device", get_devices())
def test_twisted_curtain_compiles_and_steps(device):
    scene = Scene()
    cloth = scene.add_soft(
        "assets/cloth/twisted_curtain/geometry.usdc",
        constraints="assets/cloth/twisted_curtain/constraints.usdc",
        simulation_mesh="/Curtain/SimMesh",
        name="cloth",
    )
    solver = IPCSolver(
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
            native_options=IPCNativeOptions(max_newton_iters=2, max_cg_iters=20),
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    assert cloth.get_positions().shape == (4608, 3)
    assert tuple(solver.runtime.desc.cloths[0].triangles.shape) == (8890, 3)
    assert tuple(solver.runtime.desc.cloths[0].edges.shape) == (17942, 2)
    before = cloth.get_positions().numpy().copy()
    scene.step(dt=1.0 / 120.0)
    after = cloth.get_positions().numpy()
    assert np.isfinite(after).all()
    assert np.max(np.abs(after - before)) > 0.0
    scene.close()
