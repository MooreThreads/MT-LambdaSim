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

from lambdasim import (
    IPCCollisionProxy,
    IPCConfig,
    IPCContact,
    IPCSolver,
    IPCTriangleFEM,
    Scene,
)
from lambdasim.solvers import BaseSolver

from ._fixtures import cloth_asset, constraint_asset


def _cloth():
    return IPCTriangleFEM(
        contact_material="cloth",
        collision_group="cloth",
    )


def test_collision_proxy_requires_exactly_one_geometry_source():
    with pytest.raises(ValueError, match="exactly one"):
        IPCCollisionProxy(
            contact_material="rigid",
            collision_group="rigid",
        )
    with pytest.raises(ValueError, match="exactly one"):
        IPCCollisionProxy(
            body_paths=("body",),
            world_geom_paths=("/world/geom",),
            contact_material="rigid",
            collision_group="rigid",
        )
    dynamic = IPCCollisionProxy(
        body_paths=("body",),
        contact_material="rigid",
        collision_group="rigid",
    )
    assert dynamic.body_paths == ("body",)
    with pytest.raises(TypeError):
        IPCCollisionProxy(
            body_solver="rigid_solver",
            world_geom_paths=("/world/geom",),
            contact_material="rigid",
            collision_group="rigid",
        )


def test_contact_pairs_require_registered_groups():
    with pytest.raises(ValueError, match="unknown collision groups"):
        IPCConfig(
            cloths={"cloth": _cloth()},
            collision_proxies={},
            contact=IPCContact(
                default_friction=0.5,
                enabled_group_pairs=(("cloth", "missing"),),
            ),
        )


class _RigidStorageSolver(BaseSolver):
    entity_kinds = frozenset({"rigid"})

    def __init__(self, name):
        self.name = name

    def finalize(self, scene, sim_data, compiled_rigid_by_env):
        del scene
        body_count = len(compiled_rigid_by_env[0].description.bodies)
        body_q = np.zeros((sim_data.num_envs, body_count, 7), dtype=np.float32)
        sim_data.bind_group(
            "body",
            "physics",
            "body_q",
            body_q,
            tuple(range(body_count)),
            owner=self.name,
        )


def _scene_with_ipc_cloth():
    scene = Scene()
    scene.add_soft(
        cloth_asset(),
        constraints=constraint_asset(),
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    scene.add_box("body", half_extents=(0.1, 0.1, 0.1))
    return scene


def _ipc_with_body_proxy():
    return IPCSolver(
        IPCConfig(
            cloths={"cloth": _cloth()},
            collision_proxies={
                "body": IPCCollisionProxy(
                    body_paths=("body",),
                    contact_material="rigid",
                    collision_group="rigid",
                )
            },
            contact=IPCContact(
                default_friction=0.5,
                enabled_group_pairs=(("cloth", "rigid"),),
            ),
        )
    )


def test_multiple_rigid_solvers_are_rejected_at_ipc_finalize():
    scene = _scene_with_ipc_cloth()
    scene.add_solver(_RigidStorageSolver("rigid_a"))
    scene.add_solver(_RigidStorageSolver("rigid_b"))
    scene.add_solver(_ipc_with_body_proxy())

    with pytest.raises(NotImplementedError, match="exactly one body_q producer"):
        scene.finalize(device="cpu")


def test_ipc_requires_rigid_solver_to_be_registered_first():
    scene = _scene_with_ipc_cloth()
    scene.add_solver(_ipc_with_body_proxy())
    scene.add_solver(_RigidStorageSolver("rigid"))

    with pytest.raises(KeyError, match="no storage owner"):
        scene.finalize(device="cpu")
