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
)

from ._fixtures import cloth_asset, constraint_asset


@pytest.mark.parametrize("device", get_devices())
def test_body_owned_collision_proxy_tracks_simdata_body_q(device):
    from lambdasim import Scene

    scene = Scene()
    cloth = scene.add_soft(
        cloth_asset(device=device),
        constraints=constraint_asset(device=device),
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    box = scene.add_box(
        "box",
        pos=(0.0, 0.0, 0.8),
        half_extents=(0.3, 0.3, 0.1),
        mass=1.0,
    )
    box.set_body_properties(gravcomp=1.0)
    rigid_solver = MujocoEktroSolver()
    rigid_solver.name = "external_rigid"
    scene.add_solver(rigid_solver)
    solver = IPCSolver(
        IPCConfig(
            cloths={
                "cloth": IPCTriangleFEM(
                    contact_material="cloth",
                    collision_group="cloth",
                )
            },
            collision_proxies={
                "box": IPCCollisionProxy(
                    body_paths=("box",),
                    contact_material="box",
                    collision_group="box",
                )
            },
            contact=IPCContact(
                default_friction=0.8,
                enabled_group_pairs=(("cloth", "box"),),
            ),
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    scene.reset()

    assert tuple(target.body_solver for target in solver.runtime.rigid_targets) == ("external_rigid",)
    body_q = scene.sim_data.group_storage("physics", "body_q", owner="external_rigid")
    np.testing.assert_allclose(
        solver.runtime.all_targets.numpy()[0, 0],
        body_q.numpy()[0, 0, :3],
        atol=1.0e-6,
    )
    before = body_q.numpy().copy()
    event_order = []
    upload_targets = solver.runtime.upload_collision_targets
    step_runtime = solver.runtime.step

    def counted_upload():
        event_order.append("pre_simulate")
        upload_targets()

    def counted_step(*, dt):
        event_order.append("step")
        step_runtime(dt=dt)

    solver.runtime.upload_collision_targets = counted_upload
    solver.runtime.step = counted_step
    scene.step(dt=1.0 / 120.0)
    assert event_order == ["pre_simulate", "step"]
    after = body_q.numpy()
    np.testing.assert_allclose(after[:, :, :3], before[:, :, :3], atol=1.0e-4)
    np.testing.assert_allclose(
        solver.runtime.all_targets.numpy()[0, 0],
        after[0, 0, :3],
        atol=1.0e-5,
    )
    assert cloth.get_positions().shape == (4, 3)
    scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_fixed_world_collider_stops_falling_cloth(device):
    from lambdasim import Scene

    scene = Scene()
    cloth = scene.add_soft(
        cloth_asset(device=device),
        constraints=constraint_asset(device=device),
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    scene.add_box(
        "table",
        pos=(0.0, 0.0, 0.8),
        half_extents=(0.4, 0.4, 0.1),
        static=True,
    )
    solver = IPCSolver(
        IPCConfig(
            cloths={
                "cloth": IPCTriangleFEM(
                    contact_material="cloth",
                    collision_group="cloth",
                )
            },
            collision_proxies={
                "table": IPCCollisionProxy(
                    world_geom_paths=("table/Collision",),
                    contact_material="table",
                    collision_group="table",
                )
            },
            contact=IPCContact(
                default_friction=0.8,
                enabled_group_pairs=(("cloth", "table"),),
            ),
            substep_count=2,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    scene.reset()
    solver.runtime.upload_collision_targets = lambda: pytest.fail("world-owned colliders must not read MuJoCo body_q")
    for _ in range(80):
        scene.step(dt=1.0 / 120.0)
    positions = cloth.get_positions().numpy()
    assert np.all(positions[:, 2] > 0.89)
    assert np.all(np.isfinite(positions))
    scene.close()
