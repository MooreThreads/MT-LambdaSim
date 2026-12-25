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

import pytest
from ektro.tests.devices import get_devices

from lambdasim import IPCConfig, IPCContact, IPCSolver, IPCTriangleFEM, Scene
from lambdasim.solvers.ipc.compiler import compile_ipc_scene

from ._fixtures import cloth_asset, cloth_scene, constraint_asset


def test_add_soft_attaches_constraint_asset_without_entity():
    scene = Scene()
    constraints = constraint_asset()
    cloth = scene.add_soft(
        cloth_asset(),
        constraints=constraints,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    assert cloth.constraint_asset is constraints
    assert tuple(entity.name for entity in scene.entities) == ("cloth",)


@pytest.mark.parametrize("device", get_devices())
def test_compiler_builds_triangle_cloth_from_geodomain(device):
    scene, _ = cloth_scene(device=device)
    config = IPCConfig(
        cloths={
            "cloth": IPCTriangleFEM(
                contact_material="cloth",
                collision_group="cloth",
            )
        },
        collision_proxies={},
        contact=IPCContact(default_friction=0.5),
    )
    desc = compile_ipc_scene(
        config=config,
        scene=scene,
        device=device,
        rigid_description=None,
        rigid_selection=None,
    )
    cloth = desc.cloths[0]
    assert tuple(cloth.rest_positions.shape) == (4,)
    assert tuple(cloth.triangles.shape) == (2, 3)
    assert tuple(cloth.edges.shape) == (5, 2)
    assert tuple(cloth.stiffness.shape) == (5,)


def test_compiler_applies_soft_entity_initial_transform():
    baseline_scene, _ = cloth_scene()
    config = IPCConfig(
        cloths={"cloth": IPCTriangleFEM(contact_material="cloth", collision_group="cloth")},
        collision_proxies={},
        contact=IPCContact(default_friction=0.5),
    )
    baseline = compile_ipc_scene(
        config=config,
        scene=baseline_scene,
        device="cpu",
        rigid_description=None,
        rigid_selection=None,
    )

    scene = Scene()
    scene.add_soft(
        cloth_asset(),
        constraints=constraint_asset(),
        simulation_mesh="/Cloth/SimMesh",
        initial_transform=(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0),
        name="cloth",
    )
    desc = compile_ipc_scene(
        config=config,
        scene=scene,
        device="cpu",
        rigid_description=None,
        rigid_selection=None,
    )
    initial_z = tuple(float(point[2]) for point in desc.cloths[0].initial_positions.to_list())
    rest_z = tuple(float(point[2]) for point in desc.cloths[0].rest_positions.to_list())
    baseline_initial_z = tuple(float(point[2]) for point in baseline.cloths[0].initial_positions.to_list())
    baseline_rest_z = tuple(float(point[2]) for point in baseline.cloths[0].rest_positions.to_list())
    assert initial_z == pytest.approx(tuple(value + 2.0 for value in baseline_initial_z))
    assert rest_z == pytest.approx(tuple(value + 2.0 for value in baseline_rest_z))


def test_compiler_converts_y_up_asset_to_z_up():
    config = IPCConfig(
        cloths={"cloth": IPCTriangleFEM(contact_material="cloth", collision_group="cloth")},
        collision_proxies={},
        contact=IPCContact(default_friction=0.5),
    )
    z_up_scene, _ = cloth_scene()
    z_up = compile_ipc_scene(
        config=config,
        scene=z_up_scene,
        device="cpu",
        rigid_description=None,
        rigid_selection=None,
    )

    cloth = cloth_asset()
    constraints = constraint_asset()
    cloth.geo_domain.metadata["usd_stage"]["up_axis"] = "Y"
    constraints.geo_domain.metadata["usd_stage"]["up_axis"] = "Y"
    y_up_scene = Scene()
    y_up_scene.add_soft(
        cloth,
        constraints=constraints,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    y_up = compile_ipc_scene(
        config=config,
        scene=y_up_scene,
        device="cpu",
        rigid_description=None,
        rigid_selection=None,
    )

    expected = tuple((point[0], -point[2], point[1]) for point in z_up.cloths[0].initial_positions.to_list())
    actual = tuple(tuple(float(value) for value in point) for point in y_up.cloths[0].initial_positions.to_list())
    assert tuple(value for point in actual for value in point) == pytest.approx(
        tuple(value for point in expected for value in point)
    )


def test_add_soft_requires_constraint_asset():
    scene = Scene()
    with pytest.raises(TypeError, match="constraints"):
        scene.add_soft(cloth_asset(), name="cloth")  # type: ignore[call-arg]


def test_solver_requires_ipc_config():
    with pytest.raises(TypeError, match="IPCConfig"):
        IPCSolver(object())
