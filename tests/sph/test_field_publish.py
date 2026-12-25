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
from lambdasim.solvers import DFSPHSolver
from lambdasim.solvers.dfsph.solver import FluidCompileContext


class Backend:
    _output_group = "fluid"

    def finalize__ektro(self, scene, num_envs, sim_data):
        sim_data.data["fluid"] = {"positions": np.zeros((8, 3))}

    def step__ektro(self, context):
        pass

    def on_reset(self):
        pass

    def close(self):
        pass


def test_sph_publishes_packed_particle_fields():
    scene = Scene()
    fluid = scene.add_fluid(name="fluid")
    scene.add_solver(DFSPHSolver(Backend(), compile_context=FluidCompileContext(object())))
    scene.finalize(device="cpu")
    assert fluid.get_positions().shape == (8, 3)
