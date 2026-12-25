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
    IPCCollisionProxy,
    IPCConfig,
    IPCContact,
    IPCSolver,
    IPCTriangleFEM,
    MujocoEktroSolver,
    Scene,
)

GO2_BODIES = (
    "/go2_description/base",
    "/go2_description/FL_hip",
    "/go2_description/FR_hip",
    "/go2_description/Head_upper",
    "/go2_description/RL_hip",
    "/go2_description/RR_hip",
    "/go2_description/FL_thigh",
    "/go2_description/FR_thigh",
    "/go2_description/Head_lower",
    "/go2_description/RL_thigh",
    "/go2_description/RR_thigh",
    "/go2_description/FL_calf",
    "/go2_description/FR_calf",
    "/go2_description/RL_calf",
    "/go2_description/RR_calf",
    "/go2_description/FL_foot",
    "/go2_description/FR_foot",
    "/go2_description/RL_foot",
    "/go2_description/RR_foot",
)


@pytest.mark.parametrize("device", get_devices())
def test_go2_body_q_drives_real_collision_proxy(device):
    scene = Scene()
    scene.add_rigid("assets/robots/go2/usd/go2.usd", name="go2")
    cloth = scene.add_soft(
        "assets/cloth/go2_cloth/geometry.usdc",
        constraints="assets/cloth/go2_cloth/constraints.usdc",
        simulation_mesh="/Deformable/SimMesh",
        name="cloth",
    )
    scene.add_solver(MujocoEktroSolver())
    solver = IPCSolver(
        IPCConfig(
            cloths={
                "cloth": IPCTriangleFEM(
                    contact_material="cloth",
                    collision_group="cloth",
                )
            },
            collision_proxies={
                "go2": IPCCollisionProxy(
                    body_paths=GO2_BODIES,
                    contact_material="go2",
                    collision_group="go2",
                )
            },
            contact=IPCContact(
                default_friction=0.8,
                enabled_group_pairs=(("cloth", "go2"),),
            ),
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    body_q = scene.sim_data.group_storage("physics", "body_q", owner="mujoco_ektro")
    assert tuple(solver.runtime.all_targets.shape) == (len(GO2_BODIES), 4)
    assert cloth.get_positions().shape == (221, 3)
    np.testing.assert_allclose(
        solver.runtime.all_targets.numpy()[:, 0],
        body_q.numpy()[0, :, :3],
        atol=1.0e-6,
    )
    scene.step(dt=1.0 / 120.0)
    assert np.isfinite(cloth.get_positions().numpy()).all()
    np.testing.assert_allclose(
        solver.runtime.all_targets.numpy()[:, 0],
        body_q.numpy()[0, :, :3],
        atol=1.0e-5,
    )
    scene.close()
