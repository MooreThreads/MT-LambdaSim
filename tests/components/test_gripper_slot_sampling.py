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

"""Unit and integration tests for GripperSlotComponent.sample_pose_groups and IKSolver.solve_batch."""

from __future__ import annotations

import math
import random

import ektro as ek
from ektro.tests.devices import get_devices
import pytest

import lambdasim as ls
from lambdasim.components import GripperSlotComponent
from lambdasim.kinematics import IKSolver
from lambdasim.robotics import GripperSlot

FR3_USD = "assets/robots/fr3/fr3_franka_hand.usda"
FR3_ACTIVE_JOINTS = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)
FR3_HOME = (0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.04, 0.04)


def _det3(mat: ek.mat44) -> float:
    m = mat.to_list()
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _assert_right_handed_rigid(mat: ek.mat44) -> None:
    rows = mat.to_list()
    assert rows[3] == [0.0, 0.0, 0.0, 1.0]
    for c1 in range(3):
        for c2 in range(3):
            dot = sum(rows[r][c1] * rows[r][c2] for r in range(3))
            expected = 1.0 if c1 == c2 else 0.0
            assert math.isclose(dot, expected, abs_tol=1.0e-5)
    assert math.isclose(_det3(mat), 1.0, abs_tol=1.0e-5)


def test_sample_pose_groups_determinism_pairing_and_parent_xform() -> None:
    # Real dual-slot pattern: two slots in group_a both have LR=0, plus a second group_b of width 2.
    slots = (
        GripperSlot(
            center=ek.vec3(0.0, 0.15, 0.05),
            forward=ek.vec3(0.0, -1.0, 0.0),
            span_axis=ek.vec3(1.0, 0.0, 0.0),
            up_range=0.08,
            slot_input_angle=20.0,
            LR=0,
            GroupName="group_a",
        ),
        GripperSlot(
            center=ek.vec3(0.0, -0.15, 0.05),
            forward=ek.vec3(0.0, 1.0, 0.0),
            span_axis=ek.vec3(-1.0, 0.0, 0.0),
            up_range=0.12,
            slot_input_angle=30.0,
            LR=0,
            GroupName="group_a",
        ),
        GripperSlot(
            center=ek.vec3(0.15, 0.0, 0.05),
            forward=ek.vec3(-1.0, 0.0, 0.0),
            span_axis=ek.vec3(0.0, -1.0, 0.0),
            up_range=0.10,
            slot_input_angle=15.0,
            LR=0,
            GroupName="group_b",
        ),
        GripperSlot(
            center=ek.vec3(-0.15, 0.0, 0.05),
            forward=ek.vec3(1.0, 0.0, 0.0),
            span_axis=ek.vec3(0.0, 1.0, 0.0),
            up_range=0.10,
            slot_input_angle=15.0,
            LR=1,
            GroupName="group_b",
        ),
    )
    comp = GripperSlotComponent(slots)

    # Global random state must not be touched.
    random.seed(12345)
    expected_next = random.random()
    random.seed(12345)
    groups_a = comp.sample_pose_groups(count=50, seed=7)
    assert random.random() == expected_next

    groups_b = comp.sample_pose_groups(count=50, seed=7)
    assert len(groups_a) == 50
    for idx in range(50):
        assert len(groups_a[idx]) == 2
        for slot_i in range(2):
            assert groups_a[idx][slot_i].to_list() == groups_b[idx][slot_i].to_list()
            _assert_right_handed_rigid(groups_a[idx][slot_i])

    # With 2 source groups, (0, 2) and (1, 3) are positive/opposite-span partners.
    for base_idx in range(0, 48, 4):
        for offset in (0, 1):
            pos_group = groups_a[base_idx + offset]
            flip_group = groups_a[base_idx + offset + 2]
            for slot_i in range(2):
                p_rows = pos_group[slot_i].to_list()
                f_rows = flip_group[slot_i].to_list()
                for row in range(3):
                    assert math.isclose(f_rows[row][0], -p_rows[row][0], abs_tol=1.0e-6)
                    assert math.isclose(f_rows[row][1], -p_rows[row][1], abs_tol=1.0e-6)
                    assert math.isclose(f_rows[row][2], p_rows[row][2], abs_tol=1.0e-6)
                    assert math.isclose(f_rows[row][3], p_rows[row][3], abs_tol=1.0e-6)

    # Explicit parent_world_xform transforms every sampled pose without any SimData dependency.
    parent_rot_z_90 = ek.mat44(
        [
            [0.0, -1.0, 0.0, 0.6],
            [1.0, 0.0, 0.0, -0.2],
            [0.0, 0.0, 1.0, 0.4],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    world_groups = comp.sample_pose_groups(count=12, seed=7, parent_world_xform=parent_rot_z_90)
    for idx in range(12):
        for slot_i in range(2):
            expected_mat = (parent_rot_z_90 @ groups_a[idx][slot_i]).to_list()
            actual_mat = world_groups[idx][slot_i].to_list()
            for r in range(4):
                for c in range(4):
                    assert math.isclose(actual_mat[r][c], expected_mat[r][c], abs_tol=1.0e-5)


@pytest.mark.parametrize("device", get_devices())
def test_sample_pose_groups_integrates_with_ik_solver_solve_batch(device: str) -> None:
    scene = ls.Scene(num_envs=1)
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    scene.finalize(device=device)
    ik = IKSolver(
        robot,
        ee_links="fr3_hand_tcp",
        active_joints=FR3_ACTIVE_JOINTS,
    )
    try:
        robot.set_qpos((FR3_HOME,))
        ee0 = ik.compute_ee_poses()[0, 0]
        rows = ee0.to_list()
        center = ek.vec3(rows[0][3] + 0.04, rows[1][3] - 0.03, rows[2][3])
        # Rotate span 45 deg around forward so both positive and opposite-span partners are well-conditioned.
        span = ek.math.normalize(
            ek.vec3(
                rows[0][0] + rows[0][1],
                rows[1][0] + rows[1][1],
                rows[2][0] + rows[2][1],
            ),
        )
        forward = ek.vec3(rows[0][2], rows[1][2], rows[2][2])

        slot = GripperSlot(
            center=center,
            forward=forward,
            span_axis=span,
            up_range=0.04,
            slot_input_angle=10.0,
            LR=0,
            GroupName="top",
        )
        comp = GripperSlotComponent((slot,))
        pose_groups = comp.sample_pose_groups(count=10, seed=11)

        batch_res = ik.solve_batch(pose_groups, env_id=0)
        assert batch_res.best_index is not None
        assert tuple(batch_res.joint_positions.shape) == (10, ik.model.nq)
        assert batch_res.success.to_list()[batch_res.best_index] == 1
        assert batch_res.position_error.to_list()[batch_res.best_index] < 1.0e-3
        assert batch_res.rotation_error.to_list()[batch_res.best_index] < 1.0e-2

        # Verify numerical equivalence with solve_direction_up_batch on identical frames.
        du_candidates = []
        for (mat,) in pose_groups:
            m = mat.to_list()
            pos = ek.vec3(m[0][3], m[1][3], m[2][3])
            direction = ek.vec3(m[0][2], m[1][2], m[2][2])
            up = ek.vec3(m[0][1], m[1][1], m[2][1])
            du_candidates.append((pos, direction, up))
        du_res = ik.solve_direction_up_batch(du_candidates, env_id=0)
        assert batch_res.best_index == du_res.best_index
        q_a = batch_res.joint_positions.to_list()[batch_res.best_index]
        q_b = du_res.joint_positions.to_list()[du_res.best_index]
        for a, b in zip(q_a, q_b, strict=True):
            assert math.isclose(a, b, abs_tol=1.0e-5)
    finally:
        ik.close()
        scene.close()


def test_sample_pose_groups_error_contracts() -> None:
    empty_comp = GripperSlotComponent()
    with pytest.raises(ValueError, match="no slots"):
        empty_comp.sample_pose_groups(count=4)

    uneven_comp = GripperSlotComponent(
        (
            GripperSlot(GroupName="a"),
            GripperSlot(GroupName="a"),
            GripperSlot(GroupName="b"),
        ),
    )
    with pytest.raises(ValueError, match="expected 2"):
        uneven_comp.sample_pose_groups(count=4)

    valid_comp = GripperSlotComponent((GripperSlot(GroupName="a"),))
    with pytest.raises(ValueError, match="positive integer"):
        valid_comp.sample_pose_groups(count=0)
    with pytest.raises(TypeError, match="seed"):
        valid_comp.sample_pose_groups(count=2, seed="bad")  # type: ignore[arg-type]
