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

"""XPBD attachments preserve explicit capture and follow rigid colliders."""

import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import (
    MujocoEktroSolver,
    RigidCollisionProxy,
    Scene,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
)


@pytest.mark.parametrize("device", get_devices())
def test_attachment_captures_on_next_step_and_follows_collider(device):
    scene = Scene()
    box = scene.add_box(
        "box",
        pos=(0.0, 0.0, 0.30),
        half_extents=(0.10, 0.10, 0.05),
        mass=1.0,
    )
    box.set_body_properties(gravcomp=1.0)
    cloth = scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        initial_transform=(0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0),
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
            constraint_iterations=10,
            collision_passes=2,
            post_collision_passes=0,
            enable_self_collision=False,
            use_graph=device.startswith("musa"),
            attachment_capture_radius=0.10,
            attachment_stiffness=1.0e4,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    try:
        # Capture the step graph before enabling the dynamic attachment.
        for _ in range(2):
            scene.step(dt=1.0 / 120.0)

        positions = cloth.get_positions().numpy()[0]
        colliders = solver.runtime.collider_end.numpy().reshape(-1, 3)
        distances = (
            np.linalg.norm(
                positions[:, None, :] - colliders[None, :, :],
                axis=-1,
            )
            .min(axis=1)
        )
        explicit = np.argsort(distances, kind="stable")[-64:].astype(np.int32)
        solver.set_attachment(
            env_ids=(0,),
            particle_ids_by_env={0: explicit.tolist()},
        )
        explicitly_active = (
            solver.runtime.native_solver.attachment_data.Active.numpy()
            .reshape(-1)
        )
        np.testing.assert_array_equal(
            np.flatnonzero(explicitly_active), np.sort(explicit)
        )
        solver.release_attachment(env_ids=(0,))

        nearest = np.argsort(distances, kind="stable")[:64].astype(np.int32)
        before = positions[nearest].copy()

        solver.set_attachment(
            env_ids=(0,),
            particle_ids_by_env={0: nearest.tolist()},
        )
        scene.step(dt=1.0 / 120.0)
        active = solver.runtime.native_solver.attachment_data.Active.numpy().reshape(-1)
        assert int(active.sum()) > 0

        # A changed attachment mask while grasp is already enabled must force a
        # release/capture edge and replace the previous particle selection.
        replacement = np.argsort(
            np.linalg.norm(
                positions[:, None, :] - colliders[None, :, :],
                axis=-1,
            ).min(axis=1),
            kind="stable",
        )[64:128].astype(np.int32)
        solver.set_attachment(
            env_ids=(0,),
            particle_ids_by_env={0: replacement.tolist()},
        )
        scene.step(dt=1.0 / 120.0)
        replaced = solver.runtime.native_solver.attachment_data.Active.numpy().reshape(-1)
        assert int(replaced.sum()) > 0
        assert not np.any(replaced[nearest])

        box.set_root_pose(
            np.asarray([[0.0, 0.0, 0.42, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        )
        for _ in range(30):
            scene.step(dt=1.0 / 120.0)
        after = cloth.get_positions().numpy()[0, nearest]
        assert float((after[:, 2] - before[:, 2]).mean()) > 0.01

        attached = np.flatnonzero(replaced)
        before_rotation_offset = (
            solver.runtime.native_solver.attachment_data.Offset.to_numpy()
            .reshape(-1, 3)[attached]
            .copy()
        )
        half_sqrt = np.float32(np.sqrt(0.5))
        box.set_root_pose(
            np.asarray(
                [[0.0, 0.0, 0.42, 0.0, 0.0, half_sqrt, half_sqrt]],
                dtype=np.float32,
            )
        )
        scene.step(dt=1.0 / 120.0)
        after_rotation_offset = (
            solver.runtime.native_solver.attachment_data.Offset.to_numpy()
            .reshape(-1, 3)[attached]
        )
        expected_offset = np.stack(
            (
                -before_rotation_offset[:, 1],
                before_rotation_offset[:, 0],
                before_rotation_offset[:, 2],
            ),
            axis=1,
        )
        np.testing.assert_allclose(
            after_rotation_offset, expected_offset, atol=2.0e-5
        )

        solver.release_attachment(env_ids=(0,))
        scene.step(dt=1.0 / 120.0)
        released = solver.runtime.native_solver.attachment_data.Active.numpy().reshape(-1)
        assert int(released.sum()) == 0
        assert solver.status() == 0
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_explicit_attachment_rows_stay_env_local(device):
    scene = Scene(num_envs=2)
    box = scene.add_box(
        "box",
        pos=(0.0, 0.0, 0.30),
        half_extents=(0.10, 0.10, 0.05),
        mass=1.0,
    )
    box.set_body_properties(gravcomp=1.0)
    scene.add_soft(
        "assets/cloth/tshirt_solid/solid_geometry.usd",
        constraints="assets/cloth/tshirt_solid/solid_constraint.usd",
        simulation_mesh="/Geometry/SimMesh/SimMesh",
        initial_transform=(0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0),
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
            constraint_iterations=10,
            collision_passes=2,
            post_collision_passes=0,
            enable_self_collision=False,
            use_graph=device.startswith("musa"),
            attachment_capture_radius=0.10,
            attachment_stiffness=1.0e4,
        )
    )
    scene.add_solver(solver)
    scene.finalize(device=device)
    try:
        scene.step(dt=1.0 / 120.0)
        point_count = int(solver.runtime.desc.topology_template.point_count)
        env_zero = list(range(24))
        env_one = list(range(100, 124))
        solver.set_attachment(
            env_ids=(0, 1),
            particle_ids_by_env={0: env_zero, 1: env_one},
        )

        def active_rows():
            return (
                solver.runtime.native_solver.attachment_data.Active.numpy()
                .reshape(2, point_count)
            )

        rows = active_rows()
        np.testing.assert_array_equal(np.flatnonzero(rows[0]), env_zero)
        np.testing.assert_array_equal(np.flatnonzero(rows[1]), env_one)

        scene.step(dt=1.0 / 120.0)
        rows = active_rows()
        np.testing.assert_array_equal(np.flatnonzero(rows[0]), env_zero)
        np.testing.assert_array_equal(np.flatnonzero(rows[1]), env_one)

        solver.release_attachment(env_ids=(0,))
        rows = active_rows()
        assert not np.any(rows[0])
        np.testing.assert_array_equal(np.flatnonzero(rows[1]), env_one)
    finally:
        scene.close()
