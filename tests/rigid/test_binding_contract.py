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

from lambdasim import Scene
from lambdasim.assets.registry import Asset
from lambdasim.solvers import BaseSolver


class FakeRigidBackend(BaseSolver):
    name = "rigid-test"

    def finalize(self, scene, sim_data, compiled_rigid_by_env):
        del scene, compiled_rigid_by_env
        sim_data.register_field("robot", "qpos", np.zeros((sim_data.num_envs, 1), dtype=np.float32))

    def step(self, ctx):
        dt, env_ids = ctx.dt, ctx.env_ids
        self.last = (dt, env_ids)


def test_field_binding_is_published():
    scene = Scene(num_envs=2)
    robot = scene.add_rigid(Asset.from_geo_domain(object()), name="robot")
    scene.add_solver(FakeRigidBackend())
    scene.finalize(device="cpu")
    assert scene.sim_data.binding("robot", "qpos").owner == "solver"
    assert robot.variant_by_env == (0, 0)
    assert robot.get_qpos().shape == (2, 1)
    scene.close()
