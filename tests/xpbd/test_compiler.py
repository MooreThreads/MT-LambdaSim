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

from dataclasses import replace

import pytest
from pxr import Usd

from lambdasim import (
    RigidCollisionProxy,
    Scene,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
)
from lambdasim.solvers.xpbd import constraint_template_signature


def test_tshirt_compiles_one_packed_topology():
    scene = Scene()
    cloth = scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        name="tshirt",
    )
    solver = XPBDSolver(
        XPBDConfig(
            cloths={
                "tshirt": XPBDCloth(
                    "fabric",
                    "cloth",
                    distance_stiffness_scale=30.0,
                )
            },
            rigid_colliders={},
            contact=XPBDContact(enabled_group_pairs=(("cloth", "cloth"),)),
            substep_count=1,
            constraint_iterations=1,
            collision_passes=0,
            enable_self_collision=False,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device="cpu")
    try:
        desc = solver.runtime.desc
        assert desc.topology_template.point_count == 5128
        assert desc.topology_template.triangle_count == 9929
        assert desc.topology_template.constraint_count == 29787
        assert tuple(cloth.get_positions().shape) == (1, 5128, 3)
        constraint_geometry = desc.topology_template.constraint_geometry
        types = constraint_geometry.primitive_attribs["axSolidConstraintType"].to_list()
        stiffness = constraint_geometry.primitive_attribs["stiffness"].to_list()
        distance_values = [value for value, kind in zip(stiffness, types) if kind == 1]
        bend_values = [value for value, kind in zip(stiffness, types) if kind == 2]
        assert distance_values
        assert bend_values
        assert min(distance_values) == pytest.approx(3000.0, abs=1.0e-3)
        assert max(distance_values) == pytest.approx(3000.0, abs=1.0e-3)
        assert min(bend_values) == pytest.approx(0.0001000166, abs=1.0e-9)
        assert max(bend_values) == pytest.approx(0.0001000166, abs=1.0e-9)
    finally:
        scene.close()


def test_collision_proxy_requires_exactly_one_geometry_source():
    with pytest.raises(ValueError, match="exactly one"):
        RigidCollisionProxy()
    with pytest.raises(ValueError, match="exactly one"):
        RigidCollisionProxy(
            body_paths=("body",),
            world_geom_paths=("table/Collision",),
        )


@pytest.mark.parametrize("name", ("distance_stiffness_scale", "bend_stiffness_scale"))
def test_xpbd_cloth_stiffness_scale_must_be_finite_and_positive(name):
    with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
        XPBDCloth("fabric", "cloth", **{name: 0.0})


def test_xpbd_requires_one_mesh_per_soft_entity():
    scene = Scene()
    with pytest.raises(TypeError, match="simulation_mesh"):
        scene.add_soft(
            "assets/cloth/tshirt_solid/solid_geometry.usd",
            constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        )


def test_sphere_collider_max_eta_has_one_value_per_triangle():
    scene = Scene()
    scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        name="tshirt",
    )
    scene.add_sphere("support", radius=0.28, pos=(0.0, 0.0, 0.24), static=True)
    solver = XPBDSolver(
        XPBDConfig(
            cloths={"tshirt": XPBDCloth("fabric", "cloth")},
            rigid_colliders={
                "support": RigidCollisionProxy(
                    contact_material="support",
                    collision_group="support",
                    world_geom_paths=("support/Collision",),
                )
            },
            contact=XPBDContact(enabled_group_pairs=(("cloth", "support"),)),
            constraint_iterations=1,
            collision_passes=1,
            enable_self_collision=False,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device="cpu")
    try:
        collider = solver.runtime.desc.collider_geometry
        assert int(collider.primitive_attribs["maxEta"].size) == int(collider.num_primitives())
    finally:
        scene.close()


def test_constraint_template_signature_is_path_independent(tmp_path):
    scene = Scene()
    cloth = scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        name="tshirt",
    )
    copied = tmp_path / "constraint.usd"
    stage = Usd.Stage.Open("assets/cloth/tshirt_solid/solid_constraint.usd")
    stage.GetRootLayer().customLayerData["path_independence_test"] = True
    stage.GetRootLayer().Export(str(copied))
    try:
        original = constraint_template_signature(
            scene=scene,
            entity=cloth,
            constraint_source="assets/cloth/tshirt_solid/solid_constraint.usd",
            env_id=0,
        )
        equivalent = constraint_template_signature(
            scene=scene,
            entity=cloth,
            constraint_source=copied,
            env_id=0,
        )
        assert equivalent == original
        changed = replace(original, constraint_damping_key=b"different")
        assert changed.differing_fields(original) == ("constraint_damping_key",)
    finally:
        scene.close()
