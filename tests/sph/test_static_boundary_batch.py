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
from lambdasim.solvers.dfsph.compiler import compile_dfsph_boundaries
from lambdasim.solvers.dfsph.solver import DFSPHSolver


def compile_static(solver, n):
    return compile_dfsph_boundaries(scene=None, sim_data=None, compiled_rigid_by_env=(),
        boundary_declarations=[], box_boundaries=[], mesh_boundaries=solver._mesh_boundaries,
        num_envs=n, total_particles=n, support_radius=.04, spacing=.02, device='cpu',
        boundary_collision_mode='none')[1]


def test_batch_has_distinct_geometry_ids_and_env_local_poses():
    v = np.float32([[0,0,0], [.1,0,0], [0,.1,0], [0,0,.1]])
    tri = [[0,2,1], [0,1,3], [1,2,3], [0,3,2]]
    poses = [(0., .1, .38), (0., .2, .364), (0., .3, .392), (0., .4, .392)]
    quats = [(0.,0.,0.,1.), (0.,0.,1.,0.), (0.,1.,0.,0.), (1.,0.,0.,0.)]
    solver = DFSPHSolver()
    solver.bind_mesh_boundary_batch([(v * scale, tri, p, q) for scale,p,q in
                                     zip((1., 2., 3., 3.), poses, quats, strict=True)])
    solver.bind_mesh_boundary(v, tri, position=(1,2,3))  # legacy broadcast
    c = compile_static(solver, 4)
    assert c.stride == 2
    assert list(map(len, c.map_pools)) == [3, 1]
    np.testing.assert_array_equal(c.asset_ids.to_numpy().reshape(4,2), [[0,0],[1,0],[2,0],[2,0]])
    t = c.bodies.transforms.to_numpy().reshape(4,2,7)
    np.testing.assert_allclose(t[:,0,:3], poses)
    np.testing.assert_allclose(t[:,0,3:], quats)
    np.testing.assert_allclose(t[:,1,:3], [[1,2,3]]*4)
    with pytest.raises(ValueError, match='expected 2 static mesh rows'):
        compile_static(solver, 2)
