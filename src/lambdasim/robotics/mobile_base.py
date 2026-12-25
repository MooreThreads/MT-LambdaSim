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

"""Stateless mobile base protocol and differential-drive binding over rigid entities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal, Protocol, runtime_checkable

import ektro as ek

from lambdasim.assets.rigid.description import (
    RigidBody,
    RigidEntityDesc,
    RigidJoint,
)
from lambdasim.assets.rigid.kinematics import (
    body_local_pose,
    joint_axis_in_child,
    pose_to_mat44,
)
from lambdasim.assets.rigid.primitives import CompiledEntity
from lambdasim.robotics.kernels import (
    DiffDriveParams,
    diff_drive_step_kinematic_kernel,
    diff_drive_step_pose_target_kernel,
    diff_drive_wheel_vel_kernel,
    diff_drive_write_wheel_vel_kernel,
    extract_base_planar_poses_kernel,
)

DriveMode = Literal["wheel_velocity", "pose_target", "kinematic"]

_VALID_DRIVE_MODES = frozenset({"wheel_velocity", "pose_target", "kinematic"})
_JOINT_QPOS_WIDTHS: dict[str, int] = {
    "fixed": 0,
    "hinge": 1,
    "slide": 1,
    "ball": 4,
    "free": 7,
}
_MIN_DIMENSION_METERS = 1.0e-5
_MAX_RADIUS_REL_ERROR = 1.0e-3
_ORTHO_TOLERANCE = 1.0e-4
_UP_ALIGNMENT_TOLERANCE = 1.0e-4


class MobileBaseError(ValueError):
    """Raised when mobile base topology, geometry, or command validation fails."""


@runtime_checkable
class _RigidEntityHandle(Protocol):
    """Structural contract for a finalized rigid entity bound to a scene."""

    kind: str
    path: str
    _scene: Any
    _spec: Any

    @property
    def kinematic(self) -> bool:
        ...

    @property
    def link_paths(self) -> tuple[str, ...]:
        ...

    @property
    def joint_paths(self) -> tuple[str, ...]:
        ...

    @property
    def actuated_joint_paths(self) -> tuple[str, ...]:
        ...

    @property
    def body_target_paths(self) -> tuple[str, ...]:
        ...

    def get_link_poses(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> Any:
        ...

    def get_qpos(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> Any:
        ...

    def set_qpos(
        self,
        values: Any,
        *,
        env_ids: Iterable[int] | None = None,
        defer_forward: bool = False,
    ) -> None:
        ...

    def get_body_targets(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> Any:
        ...

    def set_body_targets(
        self,
        poses: Any,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        ...

    def read(
        self,
        field: str,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> Any:
        ...

    def set_control(
        self,
        values: Any,
        *,
        env_ids: Iterable[int] | None = None,
        target: str = "ctrl",
    ) -> None:
        ...


class MobileBase(Protocol):
    """Protocol shared by wheeled and non-holonomic mobile base bindings."""

    @property
    def robot(self) -> Any:
        """Bound finalized rigid entity handle."""
        ...

    @property
    def device(self) -> str:
        """Compute device aligned with the owning finalized scene."""
        ...

    def get_planar_poses(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> ek.EkArray:
        """Return world planar poses (x, y, yaw) in [m] and [rad] shaped (selected_envs, 3)."""
        ...

    def apply_command(
        self,
        linear_velocity: float | Sequence[float] | ek.EkArray,
        angular_velocity: float | Sequence[float] | ek.EkArray,
        *,
        mode: DriveMode,
        dt: float | None = None,
        env_ids: Iterable[int] | None = None,
        defer_forward: bool = False,
    ) -> None:
        """Apply planar velocity commands [m/s] and [rad/s] to SimData under the chosen drive mode."""
        ...

    def close(self) -> None:
        """Release cached device scratch buffers owned by this mobile base binding."""
        ...


@dataclass(frozen=True, slots=True)
class DifferentialDriveSpec:
    """Immutable resolved topology and geometry summary for a differential-drive base."""

    base_link_path: str
    """Canonical path of the chassis base link."""
    base_link_index: int
    """Column index of ``base_link_path`` inside ``robot.link_paths``."""
    left_wheel_joint_path: str
    """Canonical path of the left drive wheel hinge joint."""
    right_wheel_joint_path: str
    """Canonical path of the right drive wheel hinge joint."""
    left_qpos_col: int
    """Scalar column index of the left wheel angle [rad] in entity ``qpos``."""
    right_qpos_col: int
    """Scalar column index of the right wheel angle [rad] in entity ``qpos``."""
    left_actuated_col: int | None
    """Column index of the left wheel drive in ``joint_target_vel``, or ``None`` if unactuated."""
    right_actuated_col: int | None
    """Column index of the right wheel drive in ``joint_target_vel``, or ``None`` if unactuated."""
    root_qpos_start: int | None
    """Starting column index of the 7-DOF free base pose in entity ``qpos``, or ``None``."""
    body_target_col: int | None
    """Column index of ``base_link_path`` inside ``robot.body_target_paths``, or ``None``."""
    wheel_radius: float
    """Effective drive wheel radius [m]."""
    wheel_separation: float
    """Center-to-center track width between left and right wheel anchors [m]."""
    local_forward_axis: ek.vec3
    """Unit forward axis in the base link local frame."""
    local_up_axis: ek.vec3
    """Unit up axis in the base link local frame."""
    forward_yaw_offset: float
    """Yaw angle [rad] of ``local_forward_axis`` in the base link local XY plane."""
    left_joint_sign: float
    """Sign multiplier (+1.0 or -1.0) mapping positive forward wheel rotation to left joint rate."""
    right_joint_sign: float
    """Sign multiplier (+1.0 or -1.0) mapping positive forward wheel rotation to right joint rate."""


@dataclass(slots=True)
class _ScratchWorkspace:
    """Reusable per-batch-size device buffers owned by one DifferentialDriveBase."""

    planar_poses: ek.EkArray
    wheel_vel: ek.EkArray


def _require_unit_vec3(
    value: Any,
    *,
    label: str,
) -> ek.vec3:
    if isinstance(value, ek.vec3):
        coords = (float(value[0]), float(value[1]), float(value[2]))
    elif (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 3
        and all(not isinstance(item, bool) and isinstance(item, (int, float)) for item in value)
    ):
        coords = (float(value[0]), float(value[1]), float(value[2]))
    else:
        raise TypeError(f"{label} must be an ek.vec3 or a 3-sequence of finite floats")
    if not all(math.isfinite(item) for item in coords):
        raise MobileBaseError(f"{label} must contain finite components")
    norm = math.sqrt(coords[0] * coords[0] + coords[1] * coords[1] + coords[2] * coords[2])
    if norm <= 1.0e-8:
        raise MobileBaseError(f"{label} must be non-zero")
    return ek.vec3(coords[0] / norm, coords[1] / norm, coords[2] / norm)


def _require_joint_sign(
    value: float,
    *,
    label: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MobileBaseError(f"{label} must be +1.0 or -1.0, got {value!r}")
    parsed = float(value)
    if parsed not in (-1.0, 1.0):
        raise MobileBaseError(f"{label} must be +1.0 or -1.0, got {value!r}")
    return parsed


def _require_positive_dimension(
    value: float,
    *,
    label: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MobileBaseError(f"{label} must be a positive finite scalar [m], got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= _MIN_DIMENSION_METERS:
        raise MobileBaseError(f"{label} must exceed {_MIN_DIMENSION_METERS} m, got {value!r}")
    return parsed


def _match_unique_path(
    target: str,
    candidates: tuple[str, ...],
    *,
    label: str,
) -> tuple[int, str]:
    if not isinstance(target, str) or not target.strip():
        raise MobileBaseError(f"{label} must be a non-empty path or name string")
    for idx, path in enumerate(candidates):
        if path == target:
            return idx, path
    suffix = "/" + target
    matches = [(idx, path) for idx, path in enumerate(candidates) if path.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        matched = [path for _, path in matches]
        raise MobileBaseError(f"ambiguous {label} {target!r}; matches {matched}")
    raise MobileBaseError(f"unknown {label} {target!r}")


def _find_optional_index(
    path: str,
    candidates: tuple[str, ...],
) -> int | None:
    for idx, item in enumerate(candidates):
        if item == path:
            return idx
    return None


def _extract_rigid_description(
    robot: _RigidEntityHandle,
) -> RigidEntityDesc:
    group_id = robot._spec.group_id
    for group in robot._scene.physics_groups:
        if group.group_id != group_id:
            continue
        if not group.compositions:
            break
        comp = group.compositions[0]
        if isinstance(comp, RigidEntityDesc):
            return comp
        if isinstance(comp, CompiledEntity):
            return comp.description
    raise RuntimeError(f"Scene has no compiled RigidEntityDesc for entity {robot.path!r}")


def _ancestor_chain(
    body_path: str | None,
    body_by_path: dict[str, RigidBody],
) -> list[str]:
    chain: list[str] = []
    cursor = body_path
    while cursor is not None:
        chain.append(cursor)
        body = body_by_path.get(cursor)
        if body is None:
            break
        cursor = body.parent_path
    return chain


def _resolve_base_link_path(
    description: RigidEntityDesc,
    robot: _RigidEntityHandle,
    left_joint: RigidJoint,
    right_joint: RigidJoint,
    base_link: str | None,
) -> tuple[int, str]:
    if base_link is not None:
        return _match_unique_path(base_link, robot.link_paths, label="base_link")
    body_by_path = {body.path: body for body in description.bodies}
    left_ancestors = _ancestor_chain(left_joint.parent_body_path, body_by_path)
    right_set = set(_ancestor_chain(right_joint.parent_body_path, body_by_path))
    for candidate in left_ancestors:
        if candidate in right_set:
            idx = _find_optional_index(candidate, robot.link_paths)
            if idx is not None:
                return idx, candidate
    raise MobileBaseError(
        "could not infer a common parent base_link for "
        f"{left_joint.path!r} and {right_joint.path!r}; pass base_link explicitly",
    )


def _anchor_in_base_frame(
    description: RigidEntityDesc,
    base_link_path: str,
    wheel_joint: RigidJoint,
) -> ek.vec3:
    body_by_path = {body.path: body for body in description.bodies}
    joint_by_child = {joint.path: joint for joint in description.joints}
    child_to_joint = {joint.child_body_path: joint for joint in joint_by_child.values()}

    cursor = wheel_joint.parent_body_path
    chain: list[RigidBody] = []
    while cursor is not None and cursor != base_link_path:
        body = body_by_path.get(cursor)
        if body is None:
            raise MobileBaseError(
                f"wheel joint {wheel_joint.path!r} is not a descendant of base_link {base_link_path!r}",
            )
        incoming = child_to_joint.get(cursor)
        if incoming is not None and incoming.joint_type != "fixed":
            raise MobileBaseError(
                f"non-fixed joint {incoming.path!r} lies between base_link {base_link_path!r} "
                f"and wheel joint {wheel_joint.path!r}",
            )
        chain.append(body)
        cursor = body.parent_path
    if cursor != base_link_path:
        raise MobileBaseError(
            f"wheel joint {wheel_joint.path!r} is not attached under base_link {base_link_path!r}",
        )

    transform = ek.math.identity(ek.mat44)
    for body in reversed(chain):
        parent_body = body_by_path.get(body.parent_path) if body.parent_path is not None else None
        transform = transform @ pose_to_mat44(body_local_pose(body, parent_body))
    transform = transform @ pose_to_mat44(wheel_joint.parent_pose)
    return ek.vec3(float(transform[0, 3]), float(transform[1, 3]), float(transform[2, 3]))


def _derive_wheel_separation(
    description: RigidEntityDesc,
    base_link_path: str,
    left_joint: RigidJoint,
    right_joint: RigidJoint,
    lateral_axis: ek.vec3,
) -> float:
    p_left = _anchor_in_base_frame(description, base_link_path, left_joint)
    p_right = _anchor_in_base_frame(description, base_link_path, right_joint)
    diff = p_left - p_right
    separation = abs(float(ek.math.dot(diff, lateral_axis)))
    if not math.isfinite(separation) or separation <= _MIN_DIMENSION_METERS:
        raise MobileBaseError(
            f"derived wheel_separation={separation:.6g} m between {left_joint.path!r} and {right_joint.path!r} "
            "is degenerate; check wheel joints or specify wheel_separation explicitly",
        )
    return separation


def _mesh_wheel_radius(
    mesh_vertices: tuple[float, ...],
    local_pose: tuple[tuple[float, float, float], tuple[float, float, float, float]],
    anchor: tuple[float, float, float],
    axis: tuple[float, float, float],
) -> float:
    mat = pose_to_mat44(local_pose).to_list()
    m00, m01, m02, m03 = mat[0]
    m10, m11, m12, m13 = mat[1]
    m20, m21, m22, m23 = mat[2]
    cx, cy, cz = float(anchor[0]), float(anchor[1]), float(anchor[2])
    ax0, ax1, ax2 = float(axis[0]), float(axis[1]), float(axis[2])
    max_r2 = 0.0
    for idx in range(0, len(mesh_vertices), 3):
        vx = mesh_vertices[idx]
        vy = mesh_vertices[idx + 1]
        vz = mesh_vertices[idx + 2]
        px = m00 * vx + m01 * vy + m02 * vz + m03 - cx
        py = m10 * vx + m11 * vy + m12 * vz + m13 - cy
        pz = m20 * vx + m21 * vy + m22 * vz + m23 - cz
        proj = px * ax0 + py * ax1 + pz * ax2
        dx = px - proj * ax0
        dy = py - proj * ax1
        dz = pz - proj * ax2
        r2 = dx * dx + dy * dy + dz * dz
        if r2 > max_r2:
            max_r2 = r2
    return math.sqrt(max_r2)


def _derive_single_wheel_radius(
    description: RigidEntityDesc,
    wheel_joint: RigidJoint,
) -> float:
    axis = joint_axis_in_child(wheel_joint)
    anchor = wheel_joint.child_pose[0]
    best_radius = 0.0
    for geom in description.geoms:
        if geom.body_path != wheel_joint.child_body_path:
            continue
        if geom.geom_type in {"cylinder", "capsule", "sphere"} and geom.size:
            candidate = float(geom.size[0])
        elif geom.geom_type == "mesh" and len(geom.mesh_vertices) >= 3:
            candidate = _mesh_wheel_radius(geom.mesh_vertices, geom.local_pose, anchor, axis)
        else:
            continue
        if candidate > best_radius:
            best_radius = candidate
    if not math.isfinite(best_radius) or best_radius <= _MIN_DIMENSION_METERS:
        raise MobileBaseError(
            f"unable to derive wheel_radius from collision geoms on {wheel_joint.child_body_path!r}; "
            "pass wheel_radius explicitly",
        )
    return best_radius


def _derive_wheel_radius(
    description: RigidEntityDesc,
    left_joint: RigidJoint,
    right_joint: RigidJoint,
) -> float:
    left_radius = _derive_single_wheel_radius(description, left_joint)
    right_radius = _derive_single_wheel_radius(description, right_joint)
    rel_err = abs(left_radius - right_radius) / max(left_radius, right_radius)
    if rel_err > _MAX_RADIUS_REL_ERROR:
        raise MobileBaseError(
            f"left wheel radius ({left_radius:.6f} m) and right wheel radius ({right_radius:.6f} m) "
            f"differ by {rel_err:.4%}; pass wheel_radius explicitly",
        )
    return 0.5 * (left_radius + right_radius)


def _compute_qpos_starts(
    joint_paths: tuple[str, ...],
    joint_by_path: dict[str, RigidJoint],
) -> dict[str, int]:
    starts: dict[str, int] = {}
    cursor = 0
    for jp in joint_paths:
        joint = joint_by_path.get(jp)
        if joint is None or joint.joint_type not in _JOINT_QPOS_WIDTHS:
            raise MobileBaseError(f"joint {jp!r} missing from RigidEntityDesc")
        starts[jp] = cursor
        cursor += _JOINT_QPOS_WIDTHS[joint.joint_type]
    return starts


def _find_free_root_qpos_start(
    base_link_path: str,
    joint_paths: tuple[str, ...],
    joint_by_path: dict[str, RigidJoint],
    qpos_starts: dict[str, int],
) -> int | None:
    for jp in joint_paths:
        joint = joint_by_path[jp]
        if joint.joint_type == "free" and joint.child_body_path == base_link_path:
            return qpos_starts[jp]
    return None


def _coerce_command_array(
    value: float | Sequence[float] | ek.EkArray,
    *,
    batch_size: int,
    device: str,
    label: str,
) -> ek.EkArray:
    if isinstance(value, ek.EkArray):
        if value.dtype != ek.float32:
            raise MobileBaseError(f"{label} EkArray must have dtype ek.float32, got {value.dtype}")
        if str(value.device) != device:
            raise MobileBaseError(f"{label} resides on {value.device!r}, expected {device!r}")
        if tuple(value.shape) != (batch_size,):
            raise MobileBaseError(f"{label} must have shape ({batch_size},), got {tuple(value.shape)}")
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        scalar = float(value)
        if not math.isfinite(scalar):
            raise MobileBaseError(f"{label} must be finite, got {value!r}")
        return ek.array([scalar] * batch_size, dtype=ek.float32, device=device)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        items = tuple(value)
        if len(items) != batch_size:
            raise MobileBaseError(f"{label} length {len(items)} must match batch size {batch_size}")
        parsed: list[float] = []
        for idx, item in enumerate(items):
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise MobileBaseError(f"{label}[{idx}] must be a finite scalar, got {item!r}")
            parsed.append(float(item))
        return ek.array(parsed, dtype=ek.float32, device=device)
    raise TypeError(f"{label} must be a float, sequence of floats, or 1D float32 ek.EkArray")


def _infer_batch_size(
    linear_velocity: float | Sequence[float] | ek.EkArray,
    angular_velocity: float | Sequence[float] | ek.EkArray,
    *,
    env_count: int | None,
) -> int:
    if env_count is not None:
        if isinstance(env_count, bool) or not isinstance(env_count, int) or env_count <= 0:
            raise MobileBaseError(f"env_count must be a positive integer, got {env_count!r}")
        return env_count
    for value in (linear_velocity, angular_velocity):
        if isinstance(value, ek.EkArray):
            if len(value.shape) != 1 or int(value.shape[0]) <= 0:
                raise MobileBaseError(f"command array must be 1D non-empty, got shape {tuple(value.shape)}")
            return int(value.shape[0])
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            if not value:
                raise MobileBaseError("command sequence must not be empty")
            return len(value)
    return 1


class DifferentialDriveBase:
    """Stateless differential-drive binding over a finalized RigidEntity.

    All runtime chassis poses, wheel velocities, and joint angles stay inside the scene's
    authoritative ``SimData`` buffers. This handle caches only immutable topology indices,
    derived wheel geometry, and per-batch-size device scratch outputs.
    """

    def __init__(
        self,
        robot: Any,
        *,
        left_wheel_joint: str,
        right_wheel_joint: str,
        base_link: str | None = None,
        local_forward_axis: ek.vec3 = ek.vec3(1.0, 0.0, 0.0),
        local_up_axis: ek.vec3 = ek.vec3(0.0, 0.0, 1.0),
        left_joint_sign: float = 1.0,
        right_joint_sign: float = 1.0,
        wheel_radius: float | None = None,
        wheel_separation: float | None = None,
    ) -> None:
        """Bind to a finalized rigid entity and resolve differential-drive topology and geometry.

        Args:
            robot: Finalized ``RigidEntity`` handle (dynamic or ``kinematic=True``).
            left_wheel_joint: Full joint path or unique trailing name of the left wheel hinge.
            right_wheel_joint: Full joint path or unique trailing name of the right wheel hinge.
            base_link: Optional full path or unique trailing name of the chassis link; when
                ``None``, inferred from the lowest common parent body of both wheel joints.
            local_forward_axis: Unit forward axis in ``base_link`` local coordinates.
            local_up_axis: Unit vertical axis in ``base_link`` local coordinates (must align
                with world ``+Z`` for planar integration).
            left_joint_sign: Rotation sign (+1.0 or -1.0) mapping positive forward roll to the
                left wheel joint coordinate.
            right_joint_sign: Rotation sign (+1.0 or -1.0) mapping positive forward roll to the
                right wheel joint coordinate.
            wheel_radius: Optional explicit wheel radius [m]; derived from wheel collision
                geometry when ``None``.
            wheel_separation: Optional explicit track width [m]; derived from wheel joint
                anchor separation along ``local_up_axis x local_forward_axis`` when ``None``.

        Raises:
            TypeError: If ``robot`` is not a rigid entity handle or axes have invalid types.
            RuntimeError: If the owning scene is not finalized.
            MobileBaseError: If joint/link lookup, axis orthogonality, or dimension derivation fails.
        """
        if not isinstance(robot, _RigidEntityHandle) or robot.kind != "rigid":
            raise TypeError("robot must be a RigidEntity handle")
        scene = robot._scene
        if not scene.finalized:
            raise RuntimeError("DifferentialDriveBase requires a finalized Scene")

        fwd_axis = _require_unit_vec3(local_forward_axis, label="local_forward_axis")
        up_axis = _require_unit_vec3(local_up_axis, label="local_up_axis")
        if abs(float(ek.math.dot(fwd_axis, up_axis))) > _ORTHO_TOLERANCE:
            raise MobileBaseError("local_forward_axis and local_up_axis must be orthogonal")
        if abs(float(up_axis[2]) - 1.0) > _UP_ALIGNMENT_TOLERANCE:
            raise MobileBaseError("local_up_axis must align with +Z (0, 0, 1) for planar motion")
        fwd_xy_norm = math.hypot(float(fwd_axis[0]), float(fwd_axis[1]))
        if fwd_xy_norm <= _MIN_DIMENSION_METERS:
            raise MobileBaseError("local_forward_axis must have a non-zero projection in the XY plane")
        forward_yaw_offset = math.atan2(float(fwd_axis[1]), float(fwd_axis[0]))
        lateral_axis = ek.math.normalize(ek.math.cross(up_axis, fwd_axis))

        left_sign = _require_joint_sign(left_joint_sign, label="left_joint_sign")
        right_sign = _require_joint_sign(right_joint_sign, label="right_joint_sign")

        description = _extract_rigid_description(robot)
        joint_by_path = {joint.path: joint for joint in description.joints}
        _, left_joint_path = _match_unique_path(left_wheel_joint, robot.joint_paths, label="left_wheel_joint")
        _, right_joint_path = _match_unique_path(right_wheel_joint, robot.joint_paths, label="right_wheel_joint")
        if left_joint_path == right_joint_path:
            raise MobileBaseError("left_wheel_joint and right_wheel_joint must be distinct joints")
        left_joint = joint_by_path[left_joint_path]
        right_joint = joint_by_path[right_joint_path]
        if left_joint.joint_type != "hinge" or right_joint.joint_type != "hinge":
            raise MobileBaseError("wheel joints must be hinge joints")

        base_link_index, base_link_path = _resolve_base_link_path(
            description,
            robot,
            left_joint,
            right_joint,
            base_link,
        )
        resolved_separation = (
            _require_positive_dimension(wheel_separation, label="wheel_separation")
            if wheel_separation is not None
            else _derive_wheel_separation(description, base_link_path, left_joint, right_joint, lateral_axis)
        )
        resolved_radius = (
            _require_positive_dimension(wheel_radius, label="wheel_radius")
            if wheel_radius is not None
            else _derive_wheel_radius(description, left_joint, right_joint)
        )

        qpos_starts = _compute_qpos_starts(robot.joint_paths, joint_by_path)
        actuated_starts = _compute_qpos_starts(robot.actuated_joint_paths, joint_by_path)
        root_qpos_start = _find_free_root_qpos_start(base_link_path, robot.joint_paths, joint_by_path, qpos_starts)
        body_target_col = _find_optional_index(base_link_path, robot.body_target_paths)

        device = str(scene.sim_data.device)
        params = DiffDriveParams()
        params.wheel_radius = float(resolved_radius)
        params.wheel_separation = float(resolved_separation)
        params.left_sign = left_sign
        params.right_sign = right_sign
        params.fwd_x = float(fwd_axis[0])
        params.fwd_y = float(fwd_axis[1])
        params.fwd_z = float(fwd_axis[2])
        params.forward_yaw_offset = float(forward_yaw_offset)

        self._robot = robot
        self._scene = scene
        self._device = device
        self._generation = int(scene.sim_data.generation)
        self._spec = DifferentialDriveSpec(
            base_link_path=base_link_path,
            base_link_index=base_link_index,
            left_wheel_joint_path=left_joint_path,
            right_wheel_joint_path=right_joint_path,
            left_qpos_col=qpos_starts[left_joint_path],
            right_qpos_col=qpos_starts[right_joint_path],
            left_actuated_col=actuated_starts.get(left_joint_path),
            right_actuated_col=actuated_starts.get(right_joint_path),
            root_qpos_start=root_qpos_start,
            body_target_col=body_target_col,
            wheel_radius=resolved_radius,
            wheel_separation=resolved_separation,
            local_forward_axis=fwd_axis,
            local_up_axis=up_axis,
            forward_yaw_offset=forward_yaw_offset,
            left_joint_sign=left_sign,
            right_joint_sign=right_sign,
        )
        self._params = params
        self._workspaces: dict[int, _ScratchWorkspace] = {}
        self._dummy_joint_target_vel = ek.zeros((1, 1), dtype=ek.float32, device=device)
        self._closed = False

    def _require_valid_generation(self) -> None:
        if self._closed:
            raise RuntimeError("DifferentialDriveBase is closed")
        if not self._scene.finalized or int(self._scene.sim_data.generation) != self._generation:
            raise RuntimeError("DifferentialDriveBase is invalidated because its owning Scene changed generation")

    def _acquire_workspace(
        self,
        batch_size: int,
    ) -> _ScratchWorkspace:
        ws = self._workspaces.get(batch_size)
        if ws is None:
            ws = _ScratchWorkspace(
                planar_poses=ek.zeros((batch_size, 3), dtype=ek.float32, device=self._device),
                wheel_vel=ek.zeros((batch_size, 2), dtype=ek.float32, device=self._device),
            )
            self._workspaces[batch_size] = ws
        return ws

    @property
    def robot(self) -> Any:
        """Bound finalized rigid entity handle."""
        return self._robot

    @property
    def device(self) -> str:
        """Compute device aligned with the owning finalized scene."""
        return self._device

    @property
    def spec(self) -> DifferentialDriveSpec:
        """Resolved immutable differential-drive topology and wheel dimensions."""
        return self._spec

    def get_planar_poses(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> ek.EkArray:
        """Extract world planar poses ``(x, y, yaw)`` in [m] and [rad] from ``SimData['body_q']``.

        Args:
            env_ids: External environment IDs to read. ``None`` reads all environments.

        Returns:
            Device-resident ``float32`` array shaped ``(selected_envs, 3)``.
        """
        self._require_valid_generation()
        rows = self._scene._normalize_env_ids(env_ids)
        if not rows:
            raise MobileBaseError("env_ids must not be empty")
        body_q = self._robot.get_link_poses(env_ids=rows).refresh()
        ws = self._acquire_workspace(len(rows))
        ek.launch(
            extract_base_planar_poses_kernel,
            dim=len(rows),
            args=[
                body_q,
                self._spec.base_link_index,
                self._params.fwd_x,
                self._params.fwd_y,
                self._params.fwd_z,
                ws.planar_poses,
            ],
            device=self._device,
        )
        return ek.clone(ws.planar_poses)

    def wheel_velocities(
        self,
        linear_velocity: float | Sequence[float] | ek.EkArray,
        angular_velocity: float | Sequence[float] | ek.EkArray,
        *,
        env_count: int | None = None,
    ) -> ek.EkArray:
        """Compute signed left and right wheel angular velocities [rad/s] on the scene device.

        Args:
            linear_velocity: Forward speed [m/s] as scalar, sequence, or 1D float32 ``ek.EkArray``.
            angular_velocity: Yaw rate [rad/s] about ``+local_up_axis``.
            env_count: Optional explicit batch size when broadcasting scalar inputs.

        Returns:
            Device-resident ``float32`` array shaped ``(batch_size, 2)`` with columns
            ``(left_omega, right_omega)`` in [rad/s].
        """
        self._require_valid_generation()
        batch_size = _infer_batch_size(linear_velocity, angular_velocity, env_count=env_count)
        v_arr = _coerce_command_array(
            linear_velocity,
            batch_size=batch_size,
            device=self._device,
            label="linear_velocity",
        )
        w_arr = _coerce_command_array(
            angular_velocity,
            batch_size=batch_size,
            device=self._device,
            label="angular_velocity",
        )
        ws = self._acquire_workspace(batch_size)
        ek.launch(
            diff_drive_wheel_vel_kernel,
            dim=batch_size,
            args=[v_arr, w_arr, self._params, ws.wheel_vel],
            device=self._device,
        )
        return ek.clone(ws.wheel_vel)

    def _apply_wheel_velocity(
        self,
        v_arr: ek.EkArray,
        w_arr: ek.EkArray,
        rows: tuple[int, ...],
    ) -> None:
        if self._robot.kinematic:
            raise MobileBaseError("mode='wheel_velocity' requires a dynamic RigidEntity (kinematic=False)")
        if self._spec.left_actuated_col is None or self._spec.right_actuated_col is None:
            raise MobileBaseError("mode='wheel_velocity' requires actuators on both wheel joints")
        jvel = self._robot.read("joint_target_vel", env_ids=rows).refresh()
        ek.launch(
            diff_drive_write_wheel_vel_kernel,
            dim=len(rows),
            args=[
                v_arr,
                w_arr,
                self._params,
                self._spec.left_actuated_col,
                self._spec.right_actuated_col,
                jvel,
            ],
            device=self._device,
        )
        self._robot.set_control(jvel, env_ids=rows, target="joint_target_vel")

    def _apply_pose_target(
        self,
        v_arr: ek.EkArray,
        w_arr: ek.EkArray,
        rows: tuple[int, ...],
        dt: float,
    ) -> None:
        if self._robot.kinematic:
            raise MobileBaseError("mode='pose_target' requires a dynamic RigidEntity (kinematic=False)")
        if self._spec.body_target_col is None:
            raise MobileBaseError(
                f"mode='pose_target' requires {self._spec.base_link_path!r} in robot.body_target_paths",
            )
        write_wheels = int(self._spec.left_actuated_col is not None and self._spec.right_actuated_col is not None)
        left_act = 0 if self._spec.left_actuated_col is None else self._spec.left_actuated_col
        right_act = 0 if self._spec.right_actuated_col is None else self._spec.right_actuated_col
        body_targets = self._robot.get_body_targets(env_ids=rows).refresh()
        jvel = (
            self._robot.read("joint_target_vel", env_ids=rows).refresh()
            if write_wheels
            else self._dummy_joint_target_vel
        )
        ek.launch(
            diff_drive_step_pose_target_kernel,
            dim=len(rows),
            args=[
                v_arr,
                w_arr,
                float(dt),
                self._params,
                self._spec.body_target_col,
                write_wheels,
                left_act,
                right_act,
                body_targets,
                jvel,
            ],
            device=self._device,
        )
        self._robot.set_body_targets(body_targets, env_ids=rows)
        if write_wheels:
            self._robot.set_control(jvel, env_ids=rows, target="joint_target_vel")

    def _apply_kinematic(
        self,
        v_arr: ek.EkArray,
        w_arr: ek.EkArray,
        rows: tuple[int, ...],
        dt: float,
        *,
        defer_forward: bool,
    ) -> None:
        if not self._robot.kinematic:
            raise MobileBaseError("mode='kinematic' requires a RigidEntity declared with kinematic=True")
        if self._spec.root_qpos_start is None:
            raise MobileBaseError(
                f"mode='kinematic' requires a free root joint driving {self._spec.base_link_path!r}",
            )
        qpos = self._robot.get_qpos(env_ids=rows).refresh()
        ek.launch(
            diff_drive_step_kinematic_kernel,
            dim=len(rows),
            args=[
                v_arr,
                w_arr,
                float(dt),
                self._params,
                self._spec.root_qpos_start,
                self._spec.left_qpos_col,
                self._spec.right_qpos_col,
                qpos,
            ],
            device=self._device,
        )
        self._robot.set_qpos(qpos, env_ids=rows, defer_forward=defer_forward)

    def apply_command(
        self,
        linear_velocity: float | Sequence[float] | ek.EkArray,
        angular_velocity: float | Sequence[float] | ek.EkArray,
        *,
        mode: DriveMode,
        dt: float | None = None,
        env_ids: Iterable[int] | None = None,
        defer_forward: bool = False,
    ) -> None:
        """Apply planar velocity commands to ``SimData`` under the selected drive mode.

        Args:
            linear_velocity: Forward speed [m/s] along ``local_forward_axis``.
            angular_velocity: Yaw rate [rad/s] around ``+local_up_axis``.
            mode: Execution mode: ``"wheel_velocity"``, ``"pose_target"``, or ``"kinematic"``.
            dt: Integration timestep [s], required and strictly positive for ``"pose_target"``
                and ``"kinematic"``.
            env_ids: External environment IDs to update; ``None`` updates all environments.
            defer_forward: When ``True`` in ``"kinematic"`` mode, skip immediate ``Scene.forward()``.

        Raises:
            MobileBaseError: If ``mode``, ``dt``, ``env_ids``, command shapes, or entity capabilities
                violate the mode contract.
            RuntimeError: If this binding is closed or its owning scene changed generation.
        """
        self._require_valid_generation()
        if mode not in _VALID_DRIVE_MODES:
            raise MobileBaseError(f"unsupported drive mode {mode!r}; expected one of {sorted(_VALID_DRIVE_MODES)}")
        rows = self._scene._normalize_env_ids(env_ids)
        if not rows:
            raise MobileBaseError("env_ids must not be empty")
        v_arr = _coerce_command_array(
            linear_velocity,
            batch_size=len(rows),
            device=self._device,
            label="linear_velocity",
        )
        w_arr = _coerce_command_array(
            angular_velocity,
            batch_size=len(rows),
            device=self._device,
            label="angular_velocity",
        )
        if mode == "wheel_velocity":
            self._apply_wheel_velocity(v_arr, w_arr, rows)
            return

        valid_dt = (
            dt is not None
            and not isinstance(dt, bool)
            and isinstance(dt, (int, float))
            and math.isfinite(float(dt))
            and float(dt) > 0.0
        )
        if not valid_dt:
            raise MobileBaseError(f"mode={mode!r} requires a positive finite dt [s], got {dt!r}")
        step_dt = float(dt)
        if mode == "pose_target":
            self._apply_pose_target(v_arr, w_arr, rows, step_dt)
            return
        self._apply_kinematic(v_arr, w_arr, rows, step_dt, defer_forward=defer_forward)

    def close(self) -> None:
        """Release cached device scratch buffers owned by this mobile base binding."""
        if self._closed:
            return
        self._workspaces.clear()
        self._closed = True


__all__ = [
    "DifferentialDriveBase",
    "DifferentialDriveSpec",
    "DriveMode",
    "MobileBase",
    "MobileBaseError",
]
