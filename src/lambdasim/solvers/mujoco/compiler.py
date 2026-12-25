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

"""Compile interpreted rigid topology to the native MuJoCo model specification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import mujoco
import numpy as np

from lambdasim.assets.rigid.description import (
    Actuator,
    CollisionGeom,
    RigidBody,
    RigidEntityDesc,
    RigidJoint,
)
from lambdasim.assets.rigid.kinematics import (
    body_local_pose,
    hinge_ref_radians,
    joint_axis_in_child,
)
from lambdasim.assets.rigid.selection import RigidSelection
from lambdasim.solvers.mujoco.kernels import (
    _CONTROL_DIRECT,
    _CONTROL_JOINT_TARGET_POS,
    _CONTROL_JOINT_TARGET_VEL,
)
from lambdasim.solvers.mujoco.options import (
    MujocoBuildConfig,
    MujocoPhysicsOptions,
)

_OPTION_ENUMS = {
    "solver": {
        "pgs": int(mujoco.mjtSolver.mjSOL_PGS),
        "cg": int(mujoco.mjtSolver.mjSOL_CG),
        "newton": int(mujoco.mjtSolver.mjSOL_NEWTON),
    },
    "integrator": {
        "euler": int(mujoco.mjtIntegrator.mjINT_EULER),
        "rk4": int(mujoco.mjtIntegrator.mjINT_RK4),
        "implicit": int(mujoco.mjtIntegrator.mjINT_IMPLICIT),
        "implicitfast": int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
    },
    "cone": {
        "pyramidal": int(mujoco.mjtCone.mjCONE_PYRAMIDAL),
        "elliptic": int(mujoco.mjtCone.mjCONE_ELLIPTIC),
    },
    "jacobian": {
        "dense": int(mujoco.mjtJacobian.mjJAC_DENSE),
        "sparse": int(mujoco.mjtJacobian.mjJAC_SPARSE),
        "auto": int(mujoco.mjtJacobian.mjJAC_AUTO),
    },
}


def _actuator_control_source(mode: str) -> int:
    normalized = mode.strip().lower()
    if normalized in {"force", "motor", "torque"}:
        return _CONTROL_DIRECT
    if normalized in {"position", "position_velocity", "positionvelocity"}:
        return _CONTROL_JOINT_TARGET_POS
    if normalized in {"velocity", "velocity_velocity"}:
        return _CONTROL_JOINT_TARGET_VEL
    raise NotImplementedError(f"unsupported actuator mode {mode!r}")


def _wxyz(quaternion_xyzw):
    return (quaternion_xyzw[3], quaternion_xyzw[0], quaternion_xyzw[1], quaternion_xyzw[2])


def _set_option(option: Any, name: str, value: Any) -> None:
    if value is None:
        return
    if name in _OPTION_ENUMS:
        key = str(value).lower()
        if key not in _OPTION_ENUMS[name]:
            raise NotImplementedError(f"MuJoCo option {name}={value!r} is unsupported")
        value = _OPTION_ENUMS[name][key]
    setattr(option, name, value)


def _set_body_inertial(spec_body: Any, body: RigidBody) -> None:
    if not body.dynamic:
        return
    if body.mass is None or body.inertia is None:
        raise ValueError(f"{body.path}: dynamic body mass/inertia is missing")
    spec_body.mass = float(body.mass)
    diagonal = (body.inertia[0][0], body.inertia[1][1], body.inertia[2][2])
    off_diagonal = [
        body.inertia[0][1],
        body.inertia[0][2],
        body.inertia[1][2],
        body.inertia[1][0],
        body.inertia[2][0],
        body.inertia[2][1],
    ]
    if any(abs(value) > 1.0e-10 for value in off_diagonal):
        spec_body.fullinertia = (
            diagonal[0],
            diagonal[1],
            diagonal[2],
            body.inertia[0][1],
            body.inertia[0][2],
            body.inertia[1][2],
        )
    else:
        spec_body.inertia = diagonal
    if body.center_of_mass is not None:
        spec_body.ipos = body.center_of_mass
    if body.principal_axes is not None:
        spec_body.iquat = _wxyz(body.principal_axes)
    spec_body.gravcomp = float(body.gravcomp)


def _joint_damping_vector(values: tuple[float, ...]) -> tuple[float, float, float]:
    """Convert one-dimensional hinge/slide damping to MjsJoint's vec3 field."""
    if not values:
        raise ValueError("joint damping values cannot be empty")
    if len(values) > 3:
        raise ValueError(f"joint damping expects at most three values, got {len(values)}")
    padded = tuple(float(value) for value in values) + (0.0,) * (3 - len(values))
    return padded


def _geom_type(name: str):
    values = {
        "plane": mujoco.mjtGeom.mjGEOM_PLANE,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
        "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "mesh": mujoco.mjtGeom.mjGEOM_MESH,
    }
    if name not in values:
        raise NotImplementedError(f"unsupported MuJoCo primitive geom type: {name!r}")
    return values[name]


def _signed_int32_mask(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value >= 0x80000000 else value


def _collision_filter_masks(group: int) -> tuple[int, int]:
    if isinstance(group, bool) or not isinstance(group, int) or not 0 <= group < 32:
        raise ValueError(f"collision_group must be an integer in [0, 31], got {group!r}")
    contype = 1 << group
    conaffinity = 0xFFFFFFFF ^ contype
    return _signed_int32_mask(contype), _signed_int32_mask(conaffinity)


def _geom_size(geom: CollisionGeom) -> tuple[float, float, float]:
    values = tuple(float(value) for value in geom.size)
    if geom.geom_type == "sphere":
        if len(values) != 1:
            raise ValueError(f"{geom.path}: sphere size must contain a radius")
        return (values[0], 0.0, 0.0)
    if geom.geom_type in {"cylinder", "capsule"}:
        if len(values) != 2:
            raise ValueError(f"{geom.path}: {geom.geom_type} size must contain radius and half-height")
        return (values[0], values[1], 0.0)
    if geom.geom_type in {"box", "ellipsoid"}:
        if len(values) != 3:
            raise ValueError(f"{geom.path}: {geom.geom_type} size must contain three values")
        return values  # type: ignore[return-value]
    raise ValueError(f"{geom.path}: unsupported sized geom type {geom.geom_type!r}")


def _add_geom(
    parent: Any,
    geom: CollisionGeom,
    *,
    mesh_name: str | None = None,
    world: bool = False,
    collision_filter_from_group: bool = False,
) -> Any:
    target = parent.add_geom()
    target.name = geom.path
    target.type = _geom_type(geom.geom_type)
    if geom.geom_type == "mesh":
        if mesh_name is None:
            raise ValueError(f"{geom.path}: mesh asset name is missing")
        target.meshname = mesh_name
    elif geom.geom_type == "plane":
        # MuJoCo requires all three plane size entries to be positive, while
        # USD/LambdaSim plane records commonly use a zero third extent.
        values = tuple(float(value) for value in geom.size)
        if len(values) != 3:
            raise ValueError(f"{geom.path}: plane size must have three values")
        positive = next((value for value in values if value > 0.0), None)
        if positive is None:
            values = (5.0, 5.0, 5.0)
        else:
            values = tuple(value if value > 0.0 else positive for value in values)
        target.size = values
    else:
        target.size = _geom_size(geom)
    target.pos = geom.local_pose[0]
    target.quat = _wxyz(geom.local_pose[1])
    target.group = int(geom.collision_group)
    target.margin = float(geom.margin)
    target.gap = float(geom.gap)
    if geom.friction:
        target.friction = geom.friction
    if geom.condim is not None:
        target.condim = int(geom.condim)
    if geom.solref:
        target.solref = geom.solref
    if geom.solimp:
        target.solimp = geom.solimp
    if not geom.collision_enabled:
        target.contype = 0
        target.conaffinity = 0
    elif collision_filter_from_group and int(geom.collision_group) > 0:
        # Group 0 uses MuJoCo defaults (contype=1, conaffinity=1) so scene objects
        # collide with each other and with grouped entities; groups >= 1 disable
        # intra-group self-collision while colliding with all other groups.
        target.contype, target.conaffinity = _collision_filter_masks(int(geom.collision_group))
    return target


def _add_mesh_asset(
    spec: Any,
    geom: CollisionGeom,
    *,
    maxhullvert: int | None,
    name: str | None = None,
) -> str:
    if not geom.mesh_vertices or not geom.mesh_faces:
        raise ValueError(f"{geom.path}: mesh vertices/faces are missing")
    mesh_name = name or f"{geom.path}.__mesh"
    mesh = spec.add_mesh()
    mesh.name = mesh_name
    mesh.uservert = list(geom.mesh_vertices)
    mesh.userface = list(geom.mesh_faces)
    if maxhullvert is not None:
        mesh.maxhullvert = int(maxhullvert)
    return mesh_name


def _add_actuator(spec: Any, actuator: Actuator, joint_by_path: Mapping[str, RigidJoint]) -> None:
    joint = joint_by_path.get(actuator.joint_path)
    if joint is None:
        raise ValueError(f"{actuator.path}: actuator joint {actuator.joint_path!r} is unavailable")
    if joint.joint_type not in {"hinge", "slide"}:
        raise NotImplementedError(f"{actuator.path}: actuator target joint type {joint.joint_type!r} is unsupported")
    item = spec.add_actuator()
    item.name = actuator.path
    item.trntype = mujoco.mjtTrn.mjTRN_JOINT
    item.target = actuator.joint_path
    mode = actuator.mode.strip().lower()
    if mode in {"force", "motor", "torque"}:
        item.set_to_motor()
    elif mode in {"position", "position_velocity", "positionvelocity"}:
        item.set_to_position(float(actuator.stiffness), float(actuator.damping))
    elif mode in {"velocity", "velocity_velocity"}:
        item.set_to_velocity(float(actuator.damping))
    else:
        raise NotImplementedError(f"{actuator.path}: unsupported actuator mode {actuator.mode!r}")
    if actuator.control_range is not None:
        item.ctrllimited = True
        item.ctrlrange = actuator.control_range
    if actuator.force_range is not None:
        item.forcelimited = True
        item.forcerange = actuator.force_range


def _joint_effort_limits(
    rigid_entity: RigidEntityDesc,
    selection: RigidSelection,
) -> dict[str, float]:
    """Collect one aggregate actuator force limit for each selected joint.

    ``Actuator.effort_limit`` is authored per drive, but MuJoCo applies the
    equivalent limit after all actuators acting on a joint have been summed.
    The comparison path may therefore have both position and velocity
    actuators for one joint; their authored limits must agree.
    """
    actuator_by_path = {actuator.path: actuator for actuator in rigid_entity.actuators}
    limits: dict[str, float] = {}
    for actuator_path in selection.actuator_paths:
        actuator = actuator_by_path[actuator_path]
        if not actuator.effort_limit:
            continue
        if len(actuator.effort_limit) != 1:
            raise NotImplementedError(f"{actuator.path}: only scalar effort_limit is supported for hinge/slide joints")
        limit = float(actuator.effort_limit[0])
        if not math.isfinite(limit) or limit < 0.0:
            raise ValueError(f"{actuator.path}: effort_limit must be a finite non-negative scalar")
        previous = limits.get(actuator.joint_path)
        if previous is not None and not math.isclose(previous, limit, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"{actuator.joint_path}: selected actuators have conflicting effort_limit values")
        limits[actuator.joint_path] = limit
    return limits


def _apply_joint_effort_limit(item: Any, joint_path: str, effort_limits: Mapping[str, float]) -> None:
    limit = effort_limits.get(joint_path)
    if limit is None:
        return
    item.actfrclimited = True
    # MuJoCo requires strictly actfrcrange[0] < actfrcrange[1]; passive joints with
    # authored effort_limit == 0.0 (e.g. mobile castor wheels) use an epsilon bound.
    bound = max(float(limit), 1.0e-9)
    item.actfrcrange = (-bound, bound)


def _initial_control_targets(
    rigid_entity: RigidEntityDesc,
    selection: RigidSelection,
    *,
    num_envs: int,
    q_total: int,
    qd_total: int,
    q_starts: list[int],
    qd_starts: list[int],
    joint_index_by_path: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Expand actuator target records into environment-wide control arrays."""

    q_row = np.zeros((1, q_total), dtype=np.float32)
    qd_row = np.zeros((1, qd_total), dtype=np.float32)
    actuator_by_path = {actuator.path: actuator for actuator in rigid_entity.actuators}
    position_targets: dict[int, float] = {}
    velocity_targets: dict[int, float] = {}
    for actuator_path in selection.actuator_paths:
        actuator = actuator_by_path[actuator_path]
        joint_index = joint_index_by_path[actuator.joint_path]
        for raw, targets, starts, label in (
            (actuator.target_position, position_targets, q_starts, "target_position"),
            (actuator.target_velocity, velocity_targets, qd_starts, "target_velocity"),
        ):
            if not raw:
                continue
            if len(raw) != 1:
                raise NotImplementedError(f"{actuator.path}: only scalar {label} is supported for hinge/slide joints")
            value = float(raw[0])
            if not math.isfinite(value):
                raise ValueError(f"{actuator.path}: {label} must be finite")
            target = starts[joint_index]
            previous = targets.get(target)
            if previous is not None and not math.isclose(previous, value, rel_tol=0.0, abs_tol=1.0e-9):
                raise ValueError(f"{actuator.path}: conflicting {label} values for the same joint")
            targets[target] = value
    for target, value in position_targets.items():
        q_row[0, target] = value
    for target, value in velocity_targets.items():
        qd_row[0, target] = value
    joint_target_pos = np.repeat(q_row, num_envs, axis=0)
    joint_target_vel = np.repeat(qd_row, num_envs, axis=0)
    return joint_target_pos, joint_target_vel


def _build_mujoco_spec(
    rigid_entity: RigidEntityDesc,
    selection: RigidSelection,
    physics_options: MujocoPhysicsOptions,
    build_config: MujocoBuildConfig,
    mesh_bank=None,
):
    body_by_path = {body.path: body for body in rigid_entity.bodies}
    joint_by_child = {
        joint.child_body_path: joint for joint in rigid_entity.joints if joint.path in selection.joint_paths
    }
    geom_by_body: dict[str, list[CollisionGeom]] = {}
    for geom in rigid_entity.geoms:
        if geom.path not in selection.geom_paths or geom.body_path is None:
            continue
        geom_by_body.setdefault(geom.body_path, []).append(geom)
    spec = mujoco.MjSpec()
    joint_effort_limits = _joint_effort_limits(rigid_entity, selection)
    meshes = [g for g in rigid_entity.geoms if g.path in selection.geom_paths and g.geom_type == "mesh"]
    if mesh_bank is None:
        mesh_names = {g.path: _add_mesh_asset(spec, g, maxhullvert=build_config.mesh_maxhullvert) for g in meshes}
    else:
        for name, geom in mesh_bank.values():
            _add_mesh_asset(spec, geom, name=name, maxhullvert=build_config.mesh_maxhullvert)
        mesh_names = {g.path: mesh_bank[(g.mesh_vertices, g.mesh_faces)][0] for g in meshes}
    spec.option.gravity = rigid_entity.scene.gravity
    _set_option(
        spec.option,
        "timestep",
        physics_options.timestep if physics_options.timestep is not None else rigid_entity.scene.timestep,
    )
    for field in fields(physics_options):
        name = field.name
        if name == "multiccd":
            if physics_options.multiccd is not None:
                bit = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
                spec.option.disableflags = (
                    spec.option.disableflags & ~bit if physics_options.multiccd else spec.option.disableflags | bit
                )
            continue
        if name == "timestep":
            continue
        _set_option(spec.option, name, getattr(physics_options, name))
    if build_config.nconmax is not None:
        spec.nconmax = build_config.nconmax
    if build_config.njmax is not None:
        spec.njmax = build_config.njmax

    body_handles: dict[str, Any] = {}
    for body in rigid_entity.bodies:
        if body.path not in selection.body_paths:
            continue
        parent = body_handles.get(body.parent_path, spec.worldbody)
        if body.parent_path is not None and body.parent_path not in body_handles:
            raise ValueError(f"{body.path}: selected parent body is unavailable")
        handle = parent.add_body(name=body.path)
        local_pose = body_local_pose(body, body_by_path.get(body.parent_path))
        handle.pos = local_pose[0]
        handle.quat = _wxyz(local_pose[1])
        _set_body_inertial(handle, body)
        if body.starts_asleep:
            handle.sleep = mujoco.mjtSleepPolicy.mjSLEEP_INIT
            spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        joint = joint_by_child.get(body.path)
        if joint is not None:
            # USD Physics default: parent and child bodies joined by a joint do not self-collide.
            # MuJoCo skips auto-exclusion when the parent is welded to world (weldid == 0), so
            # emit explicit <contact><exclude> for every non-free joint with a parent body.
            if joint.joint_type != "free" and body.parent_path is not None:
                ex = spec.add_exclude()
                ex.bodyname1 = body.parent_path
                ex.bodyname2 = body.path
            if joint.joint_type == "free":
                handle.add_joint(name=joint.path, type=mujoco.mjtJoint.mjJNT_FREE)
            elif joint.joint_type == "hinge":
                item = handle.add_joint(name=joint.path, type=mujoco.mjtJoint.mjJNT_HINGE)
                item.axis = joint_axis_in_child(joint)
                item.pos = joint.child_pose[0]
                parent_body = body_by_path.get(body.parent_path) if body.parent_path is not None else None
                ref_deg = math.degrees(hinge_ref_radians(joint, body, parent_body))
                if abs(ref_deg) > 1e-4:
                    item.ref = ref_deg
                if joint.friction:
                    item.frictionloss = joint.friction[0]
                if joint.friction_solimp:
                    item.solimp_friction = joint.friction_solimp
                if joint.passive_damping:
                    item.damping = _joint_damping_vector(joint.passive_damping)
                if joint.armature:
                    item.armature = joint.armature[0]
                if joint.limit_lower and joint.limit_upper:
                    item.limited = True
                    item.range = (joint.limit_lower[0], joint.limit_upper[0])
                _apply_joint_effort_limit(item, joint.path, joint_effort_limits)
            elif joint.joint_type == "slide":
                item = handle.add_joint(name=joint.path, type=mujoco.mjtJoint.mjJNT_SLIDE)
                item.axis = joint_axis_in_child(joint)
                item.pos = joint.child_pose[0]
                if joint.friction:
                    item.frictionloss = joint.friction[0]
                if joint.friction_solimp:
                    item.solimp_friction = joint.friction_solimp
                if joint.passive_damping:
                    item.damping = _joint_damping_vector(joint.passive_damping)
                if joint.armature:
                    item.armature = joint.armature[0]
                if joint.limit_lower and joint.limit_upper:
                    item.limited = True
                    item.range = (joint.limit_lower[0], joint.limit_upper[0])
                _apply_joint_effort_limit(item, joint.path, joint_effort_limits)
            elif joint.joint_type == "ball":
                handle.add_joint(name=joint.path, type=mujoco.mjtJoint.mjJNT_BALL)
            elif joint.joint_type != "fixed":
                raise NotImplementedError(f"unsupported joint type {joint.joint_type!r}")
            if joint.joint_type in {"hinge", "slide"} and joint.limit_lower and joint.limit_upper:
                if joint.limit_solref:
                    item.solref_limit = joint.limit_solref
                if joint.limit_solimp:
                    item.solimp_limit = joint.limit_solimp
        for geom in geom_by_body.get(body.path, ()):
            _add_geom(
                handle,
                geom,
                mesh_name=mesh_names.get(geom.path),
                collision_filter_from_group=build_config.collision_filter_from_group,
            )
        body_handles[body.path] = handle
    for geom in rigid_entity.geoms:
        if geom.path in selection.world_geom_paths:
            _add_geom(
                spec.worldbody,
                geom,
                mesh_name=mesh_names.get(geom.path),
                world=True,
                collision_filter_from_group=build_config.collision_filter_from_group,
            )
    for path in build_config.mocap_body_paths:
        body = body_by_path.get(path)
        joint = joint_by_child.get(path)
        if path not in selection.body_paths or body is None:
            raise ValueError(f"{path}: mocap target must select an existing body")
        if body.parent_path is not None or joint is None or joint.joint_type != "free":
            raise ValueError(f"{path}: mocap target requires a free root body")
        target_name = "/__lambdasim_mocap__" + path
        target = spec.worldbody.add_body(name=target_name, mocap=True)
        target.pos = body.pose[0]
        target.quat = _wxyz(body.pose[1])
        weld = spec.add_equality(
            name=target_name,
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=target_name,
            name2=path,
        )
        weld.data = (0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1)
        weld.solref = (0.02, 1)
        weld.solimp = (0.99, 0.99, 0.001, 0.5, 2)
    actuator_by_path = {actuator.path: actuator for actuator in rigid_entity.actuators}
    joint_by_path = {joint.path: joint for joint in rigid_entity.joints}
    for actuator_path in selection.actuator_paths:
        _add_actuator(spec, actuator_by_path[actuator_path], joint_by_path)
    return spec


def _find_name_id(model: Any, object_type: Any, name: str) -> int:
    try:
        return int(mujoco.mj_name2id(model, object_type, name))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"compiled MuJoCo model has no object named {name!r}") from exc


def _initial_joint_state(rigid_entity, selection, host_model):
    """Read this composition's authored joint state in native qpos/qvel order."""
    joint_by_path = {joint.path: joint for joint in rigid_entity.joints}
    qpos_initial = [0.0] * int(host_model.nq)
    qvel_initial = [0.0] * int(host_model.nv)
    initial_positions = dict(rigid_entity.initial_state.joint_positions)
    initial_velocities = dict(rigid_entity.initial_state.joint_velocities)
    for joint_path in selection.joint_paths:
        joint = joint_by_path[joint_path]
        limit = joint.velocity_limit
        if limit is not None:
            if type(limit) not in (int, float) or not math.isfinite(limit) or not 0.0 <= limit <= 3.4028234663852886e38:
                raise ValueError(f"{joint_path}: velocity_limit must be a finite non-negative float32 scalar")
            if joint.joint_type not in {"hinge", "slide"}:
                raise NotImplementedError(f"{joint_path}: velocity_limit requires a hinge or slide joint")
        initial_position = initial_positions.get(joint_path, joint.initial_position)
        initial_velocity = initial_velocities.get(joint_path, joint.initial_velocity)
        joint_id = _find_name_id(host_model, mujoco.mjtObj.mjOBJ_JOINT, joint_path)
        qpos_address = int(host_model.jnt_qposadr[joint_id])
        qvel_address = int(host_model.jnt_dofadr[joint_id])
        if joint.joint_type == "free":
            values = initial_position
            if len(values) != 7:
                raise ValueError(f"{joint.path}: free joint initial position must have 7 values")
            qpos_initial[qpos_address : qpos_address + 3] = values[:3]
            qpos_initial[qpos_address + 3 : qpos_address + 7] = _wxyz(values[3:7])
            if len(initial_velocity) == 6:
                qvel_initial[qvel_address : qvel_address + 6] = initial_velocity
        elif joint.joint_type in {"hinge", "slide"} and initial_position:
            qpos_initial[qpos_address] = initial_position[0]
            if initial_velocity:
                qvel_initial[qvel_address] = initial_velocity[0]
        elif joint.joint_type == "ball" and len(initial_position) == 4:
            qpos_initial[qpos_address : qpos_address + 4] = _wxyz(initial_position)
            if initial_velocity:
                qvel_initial[qvel_address : qvel_address + 3] = initial_velocity[:3]
    return qpos_initial, qvel_initial
