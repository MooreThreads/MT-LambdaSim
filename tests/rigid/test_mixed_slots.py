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

"""Verify mixed model rows against the same scene compiled independently."""

import numpy as np
import pytest

from lambdasim import MujocoEktroSolver, Scene


def make_drop(z, radius, mass, *, num_envs=1):
    scene = Scene(num_envs=num_envs)
    scene.add_box("desk", pos=(0, 0, z - 0.05), half_extents=(0.4, 0.3, 0.05), static=True)
    ball = scene.add_sphere("ball", pos=(0, 0, z + radius + 0.03), radius=radius, mass=mass)
    return scene, ball, scene.compile_rigid().description


def test_two_table_heights_contacts_and_reset_match_standalone():
    rows = (make_drop(0.3, 0.02, 0.6), make_drop(0.6, 0.06, 1.2))
    scene = Scene(num_envs=2)
    desk_poses = tuple(sc._entities["desk"]._spec.initial_transform for sc, _, _ in rows)
    ball_poses = tuple(sc._entities["ball"]._spec.initial_transform for sc, _, _ in rows)
    scene.add_rigid(
        variants=tuple(sc._entities["desk"]._spec.asset for sc, _, _ in rows),
        name="desk",
        static=True,
        initial_transform=desk_poses,
    )
    ball = scene.add_rigid(
        variants=tuple(sc._entities["ball"]._spec.asset for sc, _, _ in rows),
        name="ball",
        initial_transform=ball_poses,
    )
    scene.add_solver(MujocoEktroSolver(substep_count=5))
    refs = []
    for other, item, desc in rows:
        other.add_solver(MujocoEktroSolver(substep_count=5))
        other.finalize(device="cpu")
        refs.append(other)
    try:
        scene.finalize(device="cpu")
        for s in (*refs, scene):
            s.reset()
        initial = ball.get_link_poses().numpy().copy()
        # Includes free fall and first contact with two different fixed table heights.
        for _ in range(24):
            for s in (*refs, scene):
                s.step(dt=0.01)
        expected = np.stack([item.get_link_poses().numpy()[0] for _, item, _ in rows])
        np.testing.assert_allclose(ball.get_link_poses().numpy(), expected, atol=1e-5)
        scene.reset()
        np.testing.assert_allclose(ball.get_link_poses().numpy(), initial, atol=1e-6)
    finally:
        for s in (*refs, scene):
            s.close()


def test_variant_topology_change_rejected_before_step():
    base_scene, ball, _base = make_drop(0.3, 0.02, 1.0, num_envs=1)
    variant = Scene().add_sphere("ball", radius=0.02, static=True)._spec.asset
    scene = Scene(num_envs=2)
    scene.add_rigid(base_scene._entities["desk"]._spec.asset, name="desk", static=True)
    scene.add_rigid(variants=(ball._spec.asset, variant), name="ball")
    scene.add_solver(MujocoEktroSolver())
    with pytest.raises(ValueError, match="ENV 1: incompatible body count"):
        scene.finalize(device="cpu")
    assert not scene.finalized


def test_mixed_mesh_variants_skip_hulls_for_disabled_colliders():
    from dataclasses import replace

    from lambdasim.assets.rigid.selection import select_rigid_description
    from lambdasim.solvers.mujoco.options import MujocoBuildConfig, MujocoPhysicsOptions
    from lambdasim.solvers.mujoco.variants import compile_variant_models

    scene = Scene()
    scene.add_box("desk", half_extents=(0.4, 0.3, 0.05), static=True)
    desc = scene.compile_rigid().description
    vertices = (0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.)
    faces = (0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3)
    disabled = replace(
        desc.geoms[0],
        geom_type="mesh",
        mesh_vertices=vertices,
        mesh_faces=faces,
        collision_enabled=False,
    )
    rows = tuple(
        replace(desc, geoms=(disabled, replace(
            disabled,
            path=disabled.path + "_active",
            mesh_vertices=tuple(scale * value for value in vertices),
            collision_enabled=True,
        )))
        for scale in (0.2, 0.4)
    )

    models = compile_variant_models(
        rows, select_rigid_description(rows[0]), MujocoPhysicsOptions(), MujocoBuildConfig()
    )
    assert models.carrier.ngeom == 2
    for original, slots, mesh_ids in zip(models.originals, models.slots, models.mesh_ids, strict=True):
        disabled_id = original.geom(disabled.path).id
        slot = slots[disabled_id]
        assert models.carrier.geom_contype[slot] == models.carrier.geom_conaffinity[slot] == 0
        assert models.carrier.mesh_graphadr[mesh_ids[original.geom_dataid[disabled_id]]] == -1
        active_id = original.geom(disabled.path + "_active").id
        assert models.carrier.mesh_graphadr[mesh_ids[original.geom_dataid[active_id]]] >= 0


def test_authored_and_generated_drives_with_same_joint_and_zero_targets():
    from dataclasses import replace

    from lambdasim.assets.rigid.description import Actuator
    from lambdasim.solvers.mujoco.variants import _compatible_actuator_recipes

    joint = "/oven/door_hinge"
    added = Actuator(path=joint + "/drive", joint_path=joint, mode="position")
    authored = replace(added, path=joint + ".__drive_angular", target_position=(0.0,), target_velocity=(0.0,))
    assert _compatible_actuator_recipes((added,), (authored,))
    assert not _compatible_actuator_recipes((added,), (replace(authored, target_position=(0.5,)),))
    assert not _compatible_actuator_recipes((added,), (replace(authored, joint_path="/other"),))
