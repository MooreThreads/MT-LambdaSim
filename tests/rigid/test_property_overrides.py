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

"""Verify compile-time rigid property overrides without mutating cached assets."""

import math
from copy import deepcopy

import ektro as ek
import mujoco
import numpy as np
import pytest

from lambdasim import (
    AssetFilter,
    MujocoBuildConfig,
    MujocoEktroSolver,
    MujocoPhysicsOptions,
    Scene,
    resolve_asset_path,
)


def test_body_and_contact_overrides_on_procedural_entities_and_table():
    scene = Scene(num_envs=1)
    table = scene.add_table("table", pos=(0.0, 0.0, 0.5))
    box = scene.add_box("box", pos=(0.0, 0.0, 0.6), half_extents=(0.05, 0.05, 0.05), mass=1.0)
    scene.add_box("other", pos=(0.4, 0.0, 0.6), half_extents=(0.05, 0.05, 0.05), mass=1.0)

    inertia = ek.mat33([[0.02, 0.002, 0.0], [0.002, 0.03, 0.0], [0.0, 0.0, 0.04]])
    box.set_body_properties(
        mass=3.5,
        center_of_mass=ek.vec3(0.01, -0.02, 0.03),
        inertia=inertia,
        gravcomp=0.75,
        starts_asleep=True,
    )
    compiled_desc = scene.compile_rigid().description
    assert next(b for b in compiled_desc.bodies if b.path == "box").starts_asleep is True
    # Reset starts_asleep to False before MuJoCo-Ektro put_model, which rejects mjSLEEP_INIT.
    box.set_body_properties(starts_asleep=False)
    box.set_contact_properties(
        sliding_friction=0.9,
        torsional_friction=0.02,
        rolling_friction=0.003,
        collision_enabled=False,
        collision_group=4,
        margin=0.01,
        gap=0.002,
    )
    table.set_contact_properties(
        geoms=("table/Top/Collision",),
        sliding_friction=0.45,
        margin=0.005,
    )

    solver = scene.add_solver(
        MujocoEktroSolver(
            physics_options=MujocoPhysicsOptions(
                disableflags=int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) | int(mujoco.mjtDisableBit.mjDSBL_MULTICCD),
            ),
            build_config=MujocoBuildConfig(nconmax=16, njmax=64),
        )
    )
    scene.finalize(device="cpu")
    try:
        desc = solver.rigid_entity
        body_by_path = {b.path: b for b in desc.bodies}
        geom_by_path = {g.path: g for g in desc.geoms}

        assert body_by_path["box"].mass == pytest.approx(3.5)
        assert body_by_path["box"].center_of_mass == pytest.approx((0.01, -0.02, 0.03))
        assert body_by_path["box"].principal_axes is None
        assert body_by_path["box"].gravcomp == pytest.approx(0.75)
        assert body_by_path["box"].starts_asleep is False
        assert body_by_path["other"].mass == pytest.approx(1.0)
        assert body_by_path["other"].gravcomp == pytest.approx(0.0)

        assert geom_by_path["box/Collision"].friction == pytest.approx((0.9, 0.02, 0.003))
        assert geom_by_path["box/Collision"].collision_enabled is False
        assert geom_by_path["box/Collision"].collision_group == 4
        assert geom_by_path["box/Collision"].margin == pytest.approx(0.01)
        assert geom_by_path["box/Collision"].gap == pytest.approx(0.002)
        assert geom_by_path["table/Top/Collision"].friction == pytest.approx((0.45, 0.005, 0.0001))
        assert geom_by_path["table/Top/Collision"].margin == pytest.approx(0.005)
        assert geom_by_path["table/Leg0/Collision"].friction == ()

        host_model = solver.runtime.host_model
        box_bid = host_model.body("box").id
        assert host_model.body_mass[box_bid] == pytest.approx(3.5)
        assert host_model.body_gravcomp[box_bid] == pytest.approx(0.75)
        np.testing.assert_allclose(host_model.body_ipos[box_bid], [0.01, -0.02, 0.03], atol=1e-6)
        box_gid = host_model.geom("box/Collision").id
        assert host_model.geom_contype[box_gid] == 0
        assert host_model.geom_conaffinity[box_gid] == 0
        assert host_model.geom_group[box_gid] == 4
        assert host_model.geom_margin[box_gid] == pytest.approx(0.01)
        table_top_gid = host_model.geom("table/Top/Collision").id
        assert host_model.geom_margin[table_top_gid] == pytest.approx(0.005)
    finally:
        scene.close()


def test_usd_articulation_joint_actuator_and_local_overrides_keep_asset_readonly():
    aloha_usd = resolve_asset_path("robots/aloha-agilex/aloha-agilex.usda")
    bottle_usd = resolve_asset_path("objects/001_bottle/0/001_bottle_0.usda")

    ref_scene = Scene(num_envs=1)
    ref_robot = ref_scene.add_rigid(aloha_usd, name="robot")
    ref_bottle = ref_scene.add_rigid(bottle_usd, name="bottle")
    ref_physics_before = deepcopy(ref_bottle._spec.asset.geo_domain.metadata["usd_physics"])
    ref_desc = ref_scene.compile_rigid().description
    ref_bottle_mass = next(b.mass for b in ref_desc.bodies if b.path == "/World/Objects/_001_bottle_0")
    ref_j1 = next(j for j in ref_desc.joints if j.path == "/World/Embodies/aloha_agilex/Joints/fl_joint1")
    ref_j2 = next(j for j in ref_desc.joints if j.path == "/World/Embodies/aloha_agilex/Joints/fl_joint2")

    scene = Scene(num_envs=1)
    robot = scene.add_rigid(aloha_usd, name="robot")
    bottle = scene.add_rigid(bottle_usd, name="bottle")

    # Whole-entity override followed by link-scoped override (later call wins for that link).
    robot.set_body_properties(gravcomp=0.5)
    robot.set_body_properties(
        links=("/World/Embodies/aloha_agilex/Links/fl_link1",),
        mass=2.25,
        inertia=np.diag([0.05, 0.06, 0.07]),
        gravcomp=1.0,
    )
    robot.set_contact_properties(
        links=("/World/Embodies/aloha_agilex/Links/fl_link7",),
        sliding_friction=1.4,
        margin=0.004,
    )
    robot.set_joint_properties(
        joints=("/World/Embodies/aloha_agilex/Joints/fl_joint1",),
        limit_lower=-1.2,
        limit_upper=1.2,
        velocity_limit=2.5,
        passive_damping=0.8,
        friction=0.15,
        armature=0.05,
        initial_position=0.35,
        initial_velocity=-0.25,
    )
    robot.set_joint_properties(
        joints=("/World/Embodies/aloha_agilex/Joints/fl_joint7",),
        limit_lower=0.0,
        limit_upper=0.03,
    )
    robot.set_actuator_properties(
        joints=("/World/Embodies/aloha_agilex/Joints/fl_joint1",),
        mode="position",
        stiffness=420.0,
        damping=28.0,
        target_position=0.4,
        effort_limit=35.0,
    )
    bottle.set_body_properties(mass=0.88)

    solver = scene.add_solver(
        MujocoEktroSolver(
            physics_options=MujocoPhysicsOptions(multiccd=False),
            build_config=MujocoBuildConfig(nconmax=64, njmax=256),
        )
    )
    scene.finalize(device="cpu")
    try:
        desc = solver.rigid_entity
        body_map = {b.path: b for b in desc.bodies}
        joint_map = {j.path: j for j in desc.joints}
        geom_map = {g.path: g for g in desc.geoms}
        act_map = {a.joint_path: a for a in desc.actuators}

        assert body_map["/World/Embodies/aloha_agilex/Links/fl_link1"].mass == pytest.approx(2.25)
        assert body_map["/World/Embodies/aloha_agilex/Links/fl_link1"].principal_axes is None
        assert body_map["/World/Embodies/aloha_agilex/Links/fl_link1"].gravcomp == pytest.approx(1.0)
        assert body_map["/World/Embodies/aloha_agilex/Links/fl_link2"].gravcomp == pytest.approx(0.5)
        assert body_map["/World/Objects/_001_bottle_0"].mass == pytest.approx(0.88)

        assert geom_map["/World/Embodies/aloha_agilex/Links/fl_link7/Collisions/collision_0/collision_0"].friction[
            0
        ] == pytest.approx(1.4)
        assert geom_map[
            "/World/Embodies/aloha_agilex/Links/fl_link7/Collisions/collision_0/collision_0"
        ].margin == pytest.approx(0.004)
        assert geom_map["/World/Embodies/aloha_agilex/Links/fl_link2/Collisions/collision_0/collision_0"].friction == ()

        j1 = joint_map["/World/Embodies/aloha_agilex/Joints/fl_joint1"]
        j2 = joint_map["/World/Embodies/aloha_agilex/Joints/fl_joint2"]
        assert j1.limit_lower == pytest.approx((-math.degrees(1.2),))
        assert j1.limit_upper == pytest.approx((math.degrees(1.2),))
        j7 = joint_map["/World/Embodies/aloha_agilex/Joints/fl_joint7"]
        assert j7.limit_lower == pytest.approx((0.0,))
        assert j7.limit_upper == pytest.approx((0.03,))
        assert j1.velocity_limit == pytest.approx(2.5)
        assert j1.passive_damping == pytest.approx((0.8,))
        assert j1.friction == pytest.approx((0.15,))
        assert j1.armature == pytest.approx((0.05,))
        assert j1.initial_position == pytest.approx((0.35,))
        assert j1.initial_velocity == pytest.approx((-0.25,))
        # Non-targeted joints retain original values.
        assert j2.limit_lower == pytest.approx(ref_j2.limit_lower)
        assert j2.limit_upper == pytest.approx(ref_j2.limit_upper)

        act1 = act_map["/World/Embodies/aloha_agilex/Joints/fl_joint1"]
        assert act1.stiffness == pytest.approx(420.0)
        assert act1.damping == pytest.approx(28.0)
        assert act1.target_position == pytest.approx((0.4,))
        assert act1.effort_limit == pytest.approx((35.0,))

        # Host model and initial state reflect the overrides.
        host_model = solver.runtime.host_model
        host_data = solver.runtime.host_data
        j1_id = host_model.joint("/World/Embodies/aloha_agilex/Joints/fl_joint1").id
        np.testing.assert_allclose(host_model.jnt_range[j1_id], [-1.2, 1.2], atol=1e-6)
        j7_id = host_model.joint("/World/Embodies/aloha_agilex/Joints/fl_joint7").id
        np.testing.assert_allclose(host_model.jnt_range[j7_id], [0.0, 0.03], atol=1e-6)
        assert host_data.qpos[host_model.jnt_qposadr[j1_id]] == pytest.approx(0.35)
        assert host_data.qvel[host_model.jnt_dofadr[j1_id]] == pytest.approx(-0.25)
        np.testing.assert_allclose(host_model.jnt_actfrcrange[j1_id], [-35.0, 35.0], atol=1e-6)
        assert robot.get_qpos().numpy()[0, 0] == pytest.approx(0.35)

        # AssetRegistry source GeoDomain remained strictly immutable.
        assert bottle._spec.asset.geo_domain.metadata["usd_physics"] == ref_physics_before
        fresh_scene = Scene(num_envs=1)
        fresh_scene.add_rigid(bottle_usd, name="bottle")
        fresh_desc = fresh_scene.compile_rigid().description
        fresh_mass = next(b.mass for b in fresh_desc.bodies if b.path == "/World/Objects/_001_bottle_0")
        assert fresh_mass == pytest.approx(ref_bottle_mass)
        assert ref_robot is not None and ref_j1 is not None
    finally:
        scene.close()


def test_per_env_property_overrides_expand_across_rows_and_affect_physics():
    scene = Scene(num_envs=2)
    scene.add_box("ground", pos=(0.0, 0.0, -0.05), half_extents=(1.0, 1.0, 0.05), static=True)
    box = scene.add_box("box", pos=(0.0, 0.0, 0.5), half_extents=(0.05, 0.05, 0.05), mass=1.0)

    box.set_body_properties(mass=2.0, gravcomp=1.0, env_ids=(0,))
    box.set_body_properties(mass=5.0, gravcomp=0.0, env_ids=(1,))
    box.set_contact_properties(sliding_friction=0.2, env_ids=(0,))
    box.set_contact_properties(sliding_friction=0.9, env_ids=(1,))

    solver = scene.add_solver(MujocoEktroSolver(substep_count=4, build_config=MujocoBuildConfig(nconmax=16, njmax=64)))
    scene.finalize(device="cpu")
    try:
        assert len(solver.variants) == 2
        box_bid = solver.runtime.host_model.body("box").id
        box_gid = int(np.where(solver.runtime.host_model.geom_bodyid == box_bid)[0][0])
        np.testing.assert_allclose(solver.runtime.ektro_model.body_mass.numpy()[:, box_bid], [2.0, 5.0], atol=1e-5)
        np.testing.assert_allclose(
            solver.runtime.ektro_model.geom_friction.numpy()[:, box_gid, 0],
            [0.2, 0.9],
            atol=1e-5,
        )

        scene.reset()
        for _ in range(15):
            scene.step(dt=1.0 / 60.0)
        z_positions = box.get_link_poses().numpy()[:, 0, 2]
        assert z_positions[0] == pytest.approx(0.5, abs=1e-4)
        assert z_positions[1] < 0.35
    finally:
        scene.close()


def test_per_env_actuator_gain_overrides_on_shared_usd_robot():
    aloha_usd = resolve_asset_path("robots/aloha-agilex/aloha-agilex.usda")
    scene = Scene(num_envs=2)
    robot = scene.add_rigid(aloha_usd, name="robot")
    robot.set_actuator_properties(
        joints=("/World/Embodies/aloha_agilex/Joints/fl_joint1",),
        stiffness=200.0,
        damping=15.0,
        env_ids=(0,),
    )
    robot.set_actuator_properties(
        joints=("/World/Embodies/aloha_agilex/Joints/fl_joint1",),
        stiffness=800.0,
        damping=45.0,
        env_ids=(1,),
    )
    solver = scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=32, njmax=128)))
    scene.finalize(device="cpu")
    try:
        act_id = solver.runtime.host_model.actuator("/World/Embodies/aloha_agilex/Joints/fl_joint1.__drive_angular").id
        gainprm = solver.runtime.ektro_model.actuator_gainprm.numpy()
        biasprm = solver.runtime.ektro_model.actuator_biasprm.numpy()
        assert gainprm[0, act_id, 0] == pytest.approx(200.0)
        assert gainprm[1, act_id, 0] == pytest.approx(800.0)
        assert biasprm[0, act_id, 1] == pytest.approx(-200.0)
        assert biasprm[1, act_id, 1] == pytest.approx(-800.0)
        assert biasprm[0, act_id, 2] == pytest.approx(-15.0)
        assert biasprm[1, act_id, 2] == pytest.approx(-45.0)
    finally:
        scene.close()


def test_override_validation_and_ownership_guards():
    aloha_usd = resolve_asset_path("robots/aloha-agilex/aloha-agilex.usda")
    bottle_usd = resolve_asset_path("objects/001_bottle/0/001_bottle_0.usda")

    scene = Scene(num_envs=2)
    robot = scene.add_rigid(aloha_usd, name="robot")
    bottle = scene.add_rigid(bottle_usd, name="bottle")
    table = scene.add_table("table")

    with pytest.raises(ValueError, match="at least one body property"):
        bottle.set_body_properties()
    with pytest.raises(ValueError, match="at least one contact property"):
        bottle.set_contact_properties()
    with pytest.raises(ValueError, match="at least one joint property"):
        robot.set_joint_properties()
    with pytest.raises(ValueError, match="at least one actuator property"):
        robot.set_actuator_properties()
    with pytest.raises(ValueError, match="not both"):
        bottle.set_contact_properties(links=("a",), geoms=("b",), sliding_friction=0.5)
    with pytest.raises(ValueError, match="empty"):
        bottle.set_body_properties(mass=1.0, env_ids=())
    with pytest.raises(ValueError, match="symmetric"):
        bottle.set_body_properties(inertia=[[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        bottle.set_body_properties(inertia=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="limit_lower"):
        robot.set_joint_properties(limit_lower=1.0, limit_upper=-1.0)
    with pytest.raises(TypeError, match="finite real scalar"):
        bottle.set_body_properties(mass=True)  # type: ignore[arg-type]

    # Cross-entity path rejection at compile time.
    bottle.set_body_properties(links=("/World/Embodies/aloha_agilex/Links/fl_link1",), mass=2.0)
    with pytest.raises(ValueError, match="unknown link"):
        scene.compile_rigid()

    # Static table has no rigid bodies.
    scene2 = Scene(num_envs=1)
    t2 = scene2.add_table("table")
    t2.set_body_properties(mass=1.0)
    with pytest.raises(ValueError, match="no rigid bodies"):
        scene2.compile_rigid()

    # Out-of-bounds initial_position vs limits.
    scene3 = Scene(num_envs=1)
    r3 = scene3.add_rigid(aloha_usd, name="robot")
    r3.set_joint_properties(
        joints=("/World/Embodies/aloha_agilex/Joints/fl_joint1",),
        limit_lower=-0.5,
        limit_upper=0.5,
        initial_position=0.8,
    )
    with pytest.raises(ValueError, match="outside"):
        scene3.compile_rigid()

    # Free joint cannot be targeted by joint properties.
    scene4 = Scene(num_envs=1)
    b4 = scene4.add_rigid(bottle_usd, name="bottle", filter=AssetFilter("/World/Objects/_001_bottle_0"))
    b4.set_joint_properties(joints=("/World/Objects/_001_bottle_0.__free_base",), passive_damping=0.1)
    with pytest.raises(NotImplementedError, match="unsupported type"):
        scene4.compile_rigid()

    # Post-finalize calls are rejected.
    scene5 = Scene(num_envs=1)
    b5 = scene5.add_box("box", half_extents=(0.05, 0.05, 0.05))
    scene5.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=8, njmax=32)))
    scene5.finalize(device="cpu")
    try:
        with pytest.raises(RuntimeError, match="before finalize"):
            b5.set_body_properties(mass=2.0)
        with pytest.raises(RuntimeError, match="before finalize"):
            b5.set_contact_properties(sliding_friction=0.5)
        with pytest.raises(RuntimeError, match="before finalize"):
            b5.set_joint_properties(passive_damping=0.1)
        with pytest.raises(RuntimeError, match="before finalize"):
            b5.set_actuator_properties(stiffness=10.0)
    finally:
        scene5.close()
        assert table.name == "table"


def test_actuator_creation_and_missing_mode_guard():
    from dataclasses import replace

    from lambdasim.assets.rigid.description import RigidJoint
    from lambdasim.assets.rigid.overrides import (
        ActuatorPropertyOverride,
        EntityRigidMembership,
        apply_rigid_property_overrides,
    )

    scene = Scene(num_envs=1)
    scene.add_box("box", half_extents=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.5))
    base_desc = scene.compile_rigid().description
    hinge_joint = RigidJoint(
        path="/box/hinge",
        authored=True,
        parent_body_path=None,
        child_body_path="box",
        joint_type="hinge",
        parent_pose=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        child_pose=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        axis=(0.0, 0.0, 1.0),
    )
    unactuated_desc = replace(base_desc, joints=(hinge_joint,), actuators=())
    membership = {
        "box": EntityRigidMembership(
            bodies=frozenset({"box"}),
            geoms=frozenset({"box/Collision"}),
            joints=frozenset({"/box/hinge"}),
        )
    }
    with pytest.raises(ValueError, match="mode is required"):
        apply_rigid_property_overrides(
            unactuated_desc,
            {"box": (ActuatorPropertyOverride(stiffness=50.0),)},
            membership,
        )

    created = apply_rigid_property_overrides(
        unactuated_desc,
        {
            "box": (
                ActuatorPropertyOverride(
                    mode="position",
                    stiffness=80.0,
                    damping=4.0,
                    target_position=0.25,
                    effort_limit=10.0,
                ),
            )
        },
        membership,
    )
    assert len(created.actuators) == 1
    act = created.actuators[0]
    assert act.joint_path == "/box/hinge"
    assert act.mode == "position"
    assert act.stiffness == pytest.approx(80.0)
    assert act.damping == pytest.approx(4.0)
    assert act.target_position == pytest.approx((0.25,))
    assert act.effort_limit == pytest.approx((10.0,))
