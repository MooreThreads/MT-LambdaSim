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

"""Stateless pure-Ektro rigid kinematics helpers shared across dynamics and IK."""

from __future__ import annotations

from collections.abc import Sequence
import math

import ektro as ek

from lambdasim.assets.rigid.description import (
    Pose,
    RigidBody,
    RigidEntityDesc,
    RigidJoint,
)
from lambdasim.assets.rigid.selection import (
    RigidSelection,
    select_rigid_description,
)

JOINT_FIXED = 0
JOINT_HINGE = 1
JOINT_SLIDE = 2
JOINT_BALL = 3
JOINT_FREE = 4


def pose_to_mat44(
    pose: Pose,
) -> ek.mat44:
    """Convert a rigid ``(position, xyzw_quat)`` pose to an ``ek.mat44``."""
    position, quaternion = pose
    quat = ek.math.normalize(
        ek.quat(
            float(quaternion[0]),
            float(quaternion[1]),
            float(quaternion[2]),
            float(quaternion[3]),
        )
    )
    rotation = ek.math.quat_to_matrix(quat)
    return ek.mat44(
        [
            [float(rotation[0, 0]), float(rotation[0, 1]), float(rotation[0, 2]), float(position[0])],
            [float(rotation[1, 0]), float(rotation[1, 1]), float(rotation[1, 2]), float(position[1])],
            [float(rotation[2, 0]), float(rotation[2, 1]), float(rotation[2, 2]), float(position[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _mat44_to_pose(
    matrix: ek.mat44,
) -> Pose:
    rotation = ek.mat33([[float(matrix[row, col]) for col in range(3)] for row in range(3)])
    quat = ek.math.normalize(ek.math.quat_from_matrix(rotation))
    return (
        (float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])),
        (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
    )


def body_local_pose(
    body: RigidBody,
    parent: RigidBody | None,
) -> Pose:
    """Compute ``body`` rest pose relative to ``parent`` (or world when ``parent is None``)."""
    world = pose_to_mat44(body.pose)
    parent_world = pose_to_mat44(parent.pose) if parent is not None else ek.math.identity(ek.mat44)
    return _mat44_to_pose(ek.math.inverse(parent_world) @ world)


def joint_axis_in_child(
    joint: RigidJoint,
) -> tuple[float, float, float]:
    """Express ``joint.axis`` (authored in the joint frame) in the child body's local frame."""
    quat = ek.math.normalize(
        ek.quat(
            float(joint.child_pose[1][0]),
            float(joint.child_pose[1][1]),
            float(joint.child_pose[1][2]),
            float(joint.child_pose[1][3]),
        )
    )
    axis = ek.vec3(float(joint.axis[0]), float(joint.axis[1]), float(joint.axis[2]))
    if float(ek.math.length(axis)) <= 1.0e-12:
        raise ValueError(f"{joint.path}: joint axis must be non-zero")
    rotated = ek.math.normalize(ek.math.quat_rotate(quat, axis))
    return (float(rotated[0]), float(rotated[1]), float(rotated[2]))


def hinge_ref_radians(
    joint: RigidJoint,
    body: RigidBody,
    parent: RigidBody | None,
) -> float:
    """Compute signed hinge rest reference angle q_ref in radians matching USD and MuJoCo."""
    parent_world = pose_to_mat44(parent.pose) if parent is not None else ek.math.identity(ek.mat44)
    child_world = pose_to_mat44(body.pose)
    frame0 = parent_world @ pose_to_mat44(joint.parent_pose)
    frame1 = child_world @ pose_to_mat44(joint.child_pose)
    rel = ek.math.inverse(frame0) @ frame1
    _, quat_xyzw = _mat44_to_pose(rel)
    axis = joint.axis
    axis_len = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    if axis_len <= 1.0e-12:
        raise ValueError(f"{joint.path}: hinge joint axis must be non-zero")
    ux = axis[0] / axis_len
    uy = axis[1] / axis_len
    uz = axis[2] / axis_len
    dot = float(quat_xyzw[0] * ux + quat_xyzw[1] * uy + quat_xyzw[2] * uz)
    angle_rad = 2.0 * math.atan2(dot, float(quat_xyzw[3]))
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def joint_si_limits(
    joint: RigidJoint,
) -> tuple[tuple[float, float], ...]:
    """Return per-DOF SI ``(lower, upper)`` position bounds in ``[rad]`` or ``[m]``."""
    kind = joint.joint_type
    if kind == "fixed":
        return ()
    if kind == "free":
        return ((-math.inf, math.inf),) * 7
    if kind == "ball":
        return ((-math.inf, math.inf),) * 4
    if kind == "hinge":
        if joint.limit_lower and joint.limit_upper:
            return ((math.radians(float(joint.limit_lower[0])), math.radians(float(joint.limit_upper[0]))),)
        return ((-math.inf, math.inf),)
    if kind == "slide":
        if joint.limit_lower and joint.limit_upper:
            return ((float(joint.limit_lower[0]), float(joint.limit_upper[0])),)
        return ((-math.inf, math.inf),)
    raise NotImplementedError(f"unsupported joint type {kind!r}")


def body_owners_by_entity(
    description: RigidEntityDesc,
    entity_paths: Sequence[str] = (),
) -> dict[str, str]:
    """Map each compiled body path in ``description`` to its owning logical entity path."""
    owners: dict[str, str] = {}
    for body_path, canonical in description.body_canonical_paths:
        if canonical and canonical.endswith(body_path):
            owners[body_path] = canonical[: -len(body_path)]
    entity_set = set(entity_paths)
    for body in description.bodies:
        if body.path in entity_set:
            owners[body.path] = body.path
    return owners


def select_entity_rigid(
    description: RigidEntityDesc,
    entity_path: str,
    *,
    selection: RigidSelection | None = None,
    entity_paths: Sequence[str] = (),
) -> RigidSelection:
    """Filter ``selection`` (or full ``description``) to bodies, joints, and actuators owned by ``entity_path``."""
    base = select_rigid_description(description) if selection is None else selection
    paths = tuple(entity_paths) if entity_paths else (entity_path,)
    owners = body_owners_by_entity(description, paths)
    owned_bodies = tuple(path for path in base.body_paths if owners.get(path) == entity_path)
    if not owned_bodies:
        raise ValueError(f"entity {entity_path!r} owns no rigid bodies in description")
    owned_body_set = set(owned_bodies)
    joint_by_path = {joint.path: joint for joint in description.joints}
    owned_joints = tuple(
        path
        for path in base.joint_paths
        if path in joint_by_path and joint_by_path[path].child_body_path in owned_body_set
    )
    owned_joint_set = set(owned_joints)
    geom_by_path = {geom.path: geom for geom in description.geoms}
    owned_geoms = tuple(
        path
        for path in base.geom_paths
        if path in geom_by_path and geom_by_path[path].body_path in owned_body_set
    )
    actuator_by_path = {act.path: act for act in description.actuators}
    owned_actuators = tuple(
        path
        for path in base.actuator_paths
        if path in actuator_by_path and actuator_by_path[path].joint_path in owned_joint_set
    )
    return RigidSelection(
        body_paths=owned_bodies,
        joint_paths=owned_joints,
        geom_paths=owned_geoms,
        actuator_paths=owned_actuators,
        world_geom_paths=(),
    )


__all__ = [
    "JOINT_BALL",
    "JOINT_FIXED",
    "JOINT_FREE",
    "JOINT_HINGE",
    "JOINT_SLIDE",
    "body_local_pose",
    "body_owners_by_entity",
    "hinge_ref_radians",
    "joint_axis_in_child",
    "joint_si_limits",
    "pose_to_mat44",
    "select_entity_rigid",
]
