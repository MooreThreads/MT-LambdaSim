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

"""Verify pure-Ektro FK against host MuJoCo kinematics across all 5 joint types and devices."""

from __future__ import annotations

import math
import random

import ektro as ek
from ektro.tests.devices import get_devices
import mujoco
import pytest

import lambdasim as ls
from lambdasim.assets.rigid.description import (
    RigidBody,
    RigidEntityDesc,
    RigidInitialState,
    RigidJoint,
    RigidSceneConfig,
)
from lambdasim.assets.rigid.kinematics import (
    body_local_pose,
    hinge_ref_radians,
    joint_axis_in_child,
    joint_si_limits,
)
from lambdasim.assets.rigid.selection import select_rigid_description
from lambdasim.kinematics.ik_solver import KinematicModel
from lambdasim.kinematics.kernels import fk_batch_kernel
from lambdasim.solvers.mujoco.compiler import _build_mujoco_spec
from lambdasim.solvers.mujoco.options import MujocoBuildConfig, MujocoPhysicsOptions

FR3_USD = "assets/robots/fr3/fr3_franka_hand.usda"
GO2_USD = "assets/robots/go2/usd/go2.usd"


def _quat_angle_error(
    q_xyzw_a: tuple[float, float, float, float],
    q_xyzw_b: tuple[float, float, float, float],
) -> float:
    ax, ay, az, aw = q_xyzw_a
    bx, by, bz, bw = q_xyzw_b
    rx = aw * bx - ax * bw - ay * bz + az * by
    ry = aw * by + ax * bz - ay * bw - az * bx
    rz = aw * bz - ax * by + ay * bx - az * bw
    rw = aw * bw + ax * bx + ay * by + az * bz
    return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), abs(rw))


def _assert_fk_matches_mujoco(
    desc: RigidEntityDesc,
    qpos_samples: list[list[float]],
    *,
    device: str,
) -> None:
    selection = select_rigid_description(desc)
    host_model = _build_mujoco_spec(
        desc,
        selection,
        MujocoPhysicsOptions(),
        MujocoBuildConfig(),
    ).compile()
    host_data = mujoco.MjData(host_model)
    model = KinematicModel.from_rigid_description(desc, selection=selection, device=device)
    assert model.nq == int(host_model.nq)
    assert model.nv == int(host_model.nv)

    batch_size = len(qpos_samples)
    nbody = len(model.link_paths)
    qpos_dev = ek.array(qpos_samples, dtype=ek.float32, device=device)
    env_mask = ek.array([1] * batch_size, dtype=ek.int32, device=device)
    body_world = ek.zeros((batch_size, nbody), dtype=ek.mat44, device=device)
    body_q = ek.zeros((batch_size, nbody, 7), dtype=ek.float32, device=device)
    ek.launch(
        fk_batch_kernel,
        dim=batch_size,
        args=[model.device_data, qpos_dev, env_mask, body_world, body_q],
        device=device,
    )
    got_body_q = body_q.to_list()

    joint_by_path = {joint.path: joint for joint in desc.joints}
    for b, row in enumerate(qpos_samples):
        q_mj = [0.0] * int(host_model.nq)
        cursor = 0
        for jp in model.joint_paths:
            joint = joint_by_path[jp]
            jid = int(mujoco.mj_name2id(host_model, mujoco.mjtObj.mjOBJ_JOINT, jp))
            adr = int(host_model.jnt_qposadr[jid])
            if joint.joint_type == "free":
                q_mj[adr : adr + 3] = row[cursor : cursor + 3]
                qx, qy, qz, qw = row[cursor + 3 : cursor + 7]
                q_mj[adr + 3 : adr + 7] = [qw, qx, qy, qz]
                cursor += 7
            elif joint.joint_type == "ball":
                qx, qy, qz, qw = row[cursor : cursor + 4]
                q_mj[adr : adr + 4] = [qw, qx, qy, qz]
                cursor += 4
            else:
                q_mj[adr] = row[cursor]
                cursor += 1
        host_data.qpos[:] = q_mj
        mujoco.mj_kinematics(host_model, host_data)

        for idx, body_path in enumerate(model.link_paths):
            bid = int(mujoco.mj_name2id(host_model, mujoco.mjtObj.mjOBJ_BODY, body_path))
            ref_pos = tuple(float(v) for v in host_data.xpos[bid])
            ref_wxyz = tuple(float(v) for v in host_data.xquat[bid])
            ref_xyzw = (ref_wxyz[1], ref_wxyz[2], ref_wxyz[3], ref_wxyz[0])
            got = got_body_q[b][idx]
            pos_err = math.sqrt(
                (got[0] - ref_pos[0]) ** 2
                + (got[1] - ref_pos[1]) ** 2
                + (got[2] - ref_pos[2]) ** 2
            )
            rot_err = _quat_angle_error((got[3], got[4], got[5], got[6]), ref_xyzw)
            assert pos_err < 1.0e-5, f"{body_path} batch {b}: pos_err={pos_err}"
            assert rot_err < 1.0e-5, f"{body_path} batch {b}: rot_err={rot_err}"


def _random_unit_quat(
    rng: random.Random,
) -> tuple[float, float, float, float]:
    axis = ek.math.normalize(ek.vec3(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
    q = ek.math.quat_from_axis_angle(axis, rng.uniform(-math.pi, math.pi))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _sample_qpos_rows(
    model: KinematicModel,
    desc: RigidEntityDesc,
    *,
    count: int,
    seed: int,
) -> list[list[float]]:
    rng = random.Random(seed)
    joint_by_path = {joint.path: joint for joint in desc.joints}
    rows: list[list[float]] = [list(model.initial_qpos)]
    for _ in range(count - 1):
        row: list[float] = []
        dof_idx = 0
        for jp in model.joint_paths:
            joint = joint_by_path[jp]
            if joint.joint_type == "free":
                pos = (rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.2, 1.2))
                row.extend(pos)
                row.extend(_random_unit_quat(rng))
                dof_idx += 7
            elif joint.joint_type == "ball":
                row.extend(_random_unit_quat(rng))
                dof_idx += 4
            else:
                lo, hi = model.dof_limits[dof_idx]
                low_v = -1.0 if not math.isfinite(lo) else lo
                high_v = 1.0 if not math.isfinite(hi) else hi
                row.append(rng.uniform(low_v, high_v))
                dof_idx += 1
        rows.append(row)
    return rows


def _synthetic_five_joint_desc() -> RigidEntityDesc:
    """Build one synthetic RigidEntityDesc exercising free, hinge (non-zero q_ref), slide, ball, and fixed."""
    q_ref_rad = 0.45
    q_hinge = ek.math.quat_from_axis_angle(ek.vec3(0.0, 0.0, 1.0), q_ref_rad)
    q_hinge_xyzw = (float(q_hinge[0]), float(q_hinge[1]), float(q_hinge[2]), float(q_hinge[3]))
    id_quat = (0.0, 0.0, 0.0, 1.0)
    diag_i = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))

    b0 = RigidBody("/root", None, ((0.1, -0.2, 0.5), id_quat), 1.0, None, diag_i, 0.0, 0.0, True)
    b1 = RigidBody("/hinge_link", "/root", ((0.3, -0.2, 0.5), q_hinge_xyzw), 1.0, None, diag_i, 0.0, 0.0, True)
    b2 = RigidBody("/slide_link", "/hinge_link", ((0.3, -0.2, 0.75), q_hinge_xyzw), 1.0, None, diag_i, 0.0, 0.0, True)
    b3 = RigidBody("/ball_link", "/slide_link", ((0.3, -0.2, 0.95), q_hinge_xyzw), 1.0, None, diag_i, 0.0, 0.0, True)
    b4 = RigidBody("/tcp_link", "/ball_link", ((0.3, -0.2, 1.1), q_hinge_xyzw), 1.0, None, diag_i, 0.0, 0.0, True)

    j_free = RigidJoint("/j_free", True, None, "/root", "free", ((0.0, 0.0, 0.0), id_quat), ((0.0, 0.0, 0.0), id_quat), (0.0, 0.0, 1.0))
    j_hinge = RigidJoint(
        "/j_hinge",
        True,
        "/root",
        "/hinge_link",
        "hinge",
        ((0.2, 0.0, 0.0), id_quat),
        ((0.0, 0.0, 0.0), id_quat),
        (0.0, 0.0, 1.0),
        limit_lower=(-90.0,),
        limit_upper=(90.0,),
    )
    j_slide = RigidJoint(
        "/j_slide",
        True,
        "/hinge_link",
        "/slide_link",
        "slide",
        ((0.0, 0.0, 0.25), id_quat),
        ((0.0, 0.0, 0.0), id_quat),
        (1.0, 0.0, 0.0),
        limit_lower=(-0.2,),
        limit_upper=(0.2,),
    )
    j_ball = RigidJoint(
        "/j_ball",
        True,
        "/slide_link",
        "/ball_link",
        "ball",
        ((0.0, 0.0, 0.2), id_quat),
        ((0.0, 0.0, 0.0), id_quat),
        (0.0, 0.0, 1.0),
    )
    j_fixed = RigidJoint(
        "/j_fixed",
        True,
        "/ball_link",
        "/tcp_link",
        "fixed",
        ((0.0, 0.0, 0.15), id_quat),
        ((0.0, 0.0, 0.0), id_quat),
        (0.0, 0.0, 1.0),
    )
    return RigidEntityDesc(
        scene=RigidSceneConfig(gravity=(0.0, 0.0, -9.81), up_axis="Z", meters_per_unit=1.0),
        articulations=(),
        bodies=(b0, b1, b2, b3, b4),
        joints=(j_free, j_hinge, j_slide, j_ball, j_fixed),
        geoms=(),
        actuators=(),
        initial_state=RigidInitialState(),
    )


@pytest.mark.parametrize("device", get_devices())
def test_fr3_fk_matches_mujoco(device: str) -> None:
    scene = ls.Scene()
    scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    desc = scene.compile_rigid().description
    model = KinematicModel.from_rigid_description(desc, device=device)
    samples = _sample_qpos_rows(model, desc, count=6, seed=101)
    _assert_fk_matches_mujoco(desc, samples, device=device)


@pytest.mark.parametrize("device", get_devices())
def test_go2_floating_base_fk_matches_mujoco(device: str) -> None:
    scene = ls.Scene()
    scene.add_rigid(GO2_USD, name="go2", kinematic=True)
    desc = scene.compile_rigid().description
    model = KinematicModel.from_rigid_description(desc, device=device)
    samples = _sample_qpos_rows(model, desc, count=6, seed=202)
    _assert_fk_matches_mujoco(desc, samples, device=device)


@pytest.mark.parametrize("device", get_devices())
def test_all_five_joint_types_and_nonzero_qref_match_mujoco(device: str) -> None:
    desc = _synthetic_five_joint_desc()
    model = KinematicModel.from_rigid_description(desc, device=device)
    body_by_path = {b.path: b for b in desc.bodies}
    hinge_joint = next(j for j in desc.joints if j.joint_type == "hinge")
    ref_rad = hinge_ref_radians(hinge_joint, body_by_path["/hinge_link"], body_by_path["/root"])
    assert math.isclose(ref_rad, 0.45, abs_tol=1.0e-5)
    assert math.isclose(joint_si_limits(hinge_joint)[0][0], -math.pi / 2.0, abs_tol=1.0e-6)
    assert math.isclose(joint_si_limits(hinge_joint)[0][1], math.pi / 2.0, abs_tol=1.0e-6)
    samples = _sample_qpos_rows(model, desc, count=6, seed=303)
    _assert_fk_matches_mujoco(desc, samples, device=device)


@pytest.mark.parametrize("device", get_devices())
def test_lock_collapse_and_joint_property_overrides_align(device: str) -> None:
    scene = ls.Scene()
    robot = scene.add_rigid(FR3_USD, name="fr3", kinematic=True)
    joint1 = "/World/Embodies/fr3_franka_hand/Joints/fr3_joint1"
    joint7 = "/World/Embodies/fr3_franka_hand/Joints/fr3_joint7"
    robot.set_joint_properties(
        joints=(joint1,),
        limit_lower=-1.0,
        limit_upper=1.0,
        velocity_limit=1.5,
    )
    robot.lock_joints((joint7,))
    robot.collapse_fixed_joints(True)
    scene.finalize(device=device)
    try:
        desc = scene.physics_groups[0].compositions[0]
        model = KinematicModel.from_rigid_description(desc, device=device)
        assert joint7 not in model.joint_paths
        limits = robot.get_dof_limits()
        # Verify SI radian conversion rather than raw degrees.
        assert math.isclose(limits[0][0], -1.0, abs_tol=1.0e-5)
        assert math.isclose(limits[0][1], 1.0, abs_tol=1.0e-5)
        assert math.isclose(model.q_velocity_limit[0], 1.5, abs_tol=1.0e-6)
        samples = _sample_qpos_rows(model, desc, count=4, seed=404)
        _assert_fk_matches_mujoco(desc, samples, device=device)
    finally:
        scene.close()


def test_shared_helpers_match_compiled_mujoco_spec() -> None:
    desc = _synthetic_five_joint_desc()
    selection = select_rigid_description(desc)
    spec = _build_mujoco_spec(desc, selection, MujocoPhysicsOptions(), MujocoBuildConfig())
    body_by_path = {b.path: b for b in desc.bodies}
    hinge_joint = next(j for j in desc.joints if j.joint_type == "hinge")
    local_pose = body_local_pose(body_by_path["/hinge_link"], body_by_path["/root"])
    axis_child = joint_axis_in_child(hinge_joint)
    ref_deg = math.degrees(hinge_ref_radians(hinge_joint, body_by_path["/hinge_link"], body_by_path["/root"]))
    spec_body = spec.body("/hinge_link")
    spec_joint = spec.joint("/j_hinge")
    assert all(math.isclose(float(a), float(b), abs_tol=1.0e-6) for a, b in zip(spec_body.pos, local_pose[0]))
    assert all(math.isclose(float(a), float(b), abs_tol=1.0e-6) for a, b in zip(spec_joint.axis, axis_child))
    assert math.isclose(float(spec_joint.ref), ref_deg, abs_tol=1.0e-4)
