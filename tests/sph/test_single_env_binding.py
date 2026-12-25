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

from lambdasim import Scene
from lambdasim.solvers import DFSPHSolver
from lambdasim.solvers.dfsph.solver import FluidCompileContext


class Backend:
    def __init__(self):
        self.seen = None

    def finalize__ektro(self, scene, num_envs, sim_data):
        self.seen = (scene.fluid_dynamics_scene, num_envs, sim_data)

    def step__ektro(self, context):
        self.context = context

    def on_reset(self):
        self.reset = True

    def close(self):
        self.closed = True


def test_sph_receives_only_explicit_fluid_context():
    fluid = object()
    backend = Backend()
    scene = Scene()
    scene.add_solver(DFSPHSolver(backend, compile_context=FluidCompileContext(fluid_dynamics_scene=fluid)))
    scene.finalize(device="cpu")
    assert backend.seen[0] is fluid and backend.seen[1] == 1
    scene.step(dt=1 / 60)
    assert backend.context.step_index == 1
    scene.close()
