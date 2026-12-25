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

from lambdasim import (
    MujocoEktroSolver,
    RigidCollisionProxy,
    Scene,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
)


def test_dynamic_rigid_collider_reads_simdata_body_q():
    scene = Scene()
    box = scene.add_box(
        "box",
        pos=(0.0, 0.0, 0.05),
        half_extents=(0.2, 0.2, 0.05),
        mass=1.0,
    )
    box.set_body_properties(gravcomp=1.0)
    scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        initial_transform=(0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0),
        name="tshirt",
    )
    rigid = MujocoEktroSolver()
    rigid.name = "rigid"
    scene.add_solver(rigid)
    solver = XPBDSolver(
        XPBDConfig(
            cloths={"tshirt": XPBDCloth("fabric", "cloth")},
            rigid_colliders={
                "box": RigidCollisionProxy(
                    contact_material="box",
                    collision_group="box",
                    body_paths=("box",),
                )
            },
            contact=XPBDContact(
                default_friction=0.5,
                enabled_group_pairs=(("cloth", "box"),),
            ),
            substep_count=1,
            constraint_iterations=1,
            collision_passes=1,
            post_collision_passes=0,
            enable_self_collision=False,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device="cpu")
    try:
        body_q = scene.sim_data.group_storage("physics", "body_q", owner="rigid")
        expected = body_q.numpy()[0, 0, :3]
        collider = solver.runtime.collider_end.numpy().reshape(-1, 3)
        assert collider.shape[0] > 0
        np.testing.assert_allclose(collider.mean(axis=0), expected, atol=1.0e-5)
        assert np.all(collider[:, 2] >= expected[2] - 0.05001)
        assert np.all(collider[:, 2] <= expected[2] + 0.05001)
        scene.step(dt=1.0 / 120.0)
        assert solver.status() == 0
    finally:
        scene.close()
