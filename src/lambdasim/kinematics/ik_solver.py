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

"""Explicitly owned pure-Ektro kinematic model, batched IK solver, and rate-limited planner."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

import ektro as ek

from lambdasim.assets.rigid.description import RigidEntityDesc
from lambdasim.assets.rigid.kinematics import (
    JOINT_BALL,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_HINGE,
    JOINT_SLIDE,
    body_local_pose,
    hinge_ref_radians,
    joint_axis_in_child,
    joint_si_limits,
    pose_to_mat44,
    select_entity_rigid,
)
from lambdasim.assets.rigid.selection import (
    RigidSelection,
    select_rigid_description,
)
from lambdasim.kinematics.kernels import (
    IKBatchData,
    KinematicModelData,
    ee_world_xform_kernel,
    fk_batch_kernel,
    ik_accept_kernel,
    ik_bounded_step_kernel,
    ik_finalize_kernel,
    ik_fk_variants_kernel,
    ik_init_kernel,
    ik_jacobian_kernel,
    ik_normal_system_kernel,
    ik_prepare_variants_kernel,
    ik_residual_kernel,
)
from lambdasim.kinematics.protocol import IKResult
from lambdasim.kinematics.trajectory import (
    JointTrajectory,
    _EASING_PEAK_SLOPE,
    _coerce_rigid_mat44,
    _interpolate_rigid_mat44,
    _rotation_angle_between,
)

if TYPE_CHECKING:
    from lambdasim.entities.rigid import RigidEntity

_JOINT_KIND_CODES: dict[str, int] = {
    "fixed": JOINT_FIXED,
    "hinge": JOINT_HINGE,
    "slide": JOINT_SLIDE,
    "ball": JOINT_BALL,
    "free": JOINT_FREE,
}
_JOINT_WIDTHS: dict[str, tuple[int, int]] = {
    "fixed": (0, 0),
    "hinge": (1, 1),
    "slide": (1, 1),
    "ball": (4, 3),
    "free": (7, 6),
}
_LINE_SEARCH_VARIANTS = 8


def _translation_mat44(
    offset: tuple[float, float, float],
) -> ek.mat44:
    return ek.mat44(
        [
            [1.0, 0.0, 0.0, float(offset[0])],
            [0.0, 1.0, 0.0, float(offset[1])],
            [0.0, 0.0, 1.0, float(offset[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _topological_body_order(
    description: RigidEntityDesc,
    selected_body_paths: tuple[str, ...],
) -> tuple[str, ...]:
    body_by_path = {body.path: body for body in description.bodies}
    selected_set = set(selected_body_paths)
    for path in selected_body_paths:
        parent = body_by_path[path].parent_path
        if parent is not None and parent not in selected_set:
            raise ValueError(f"{path}: parent body {parent!r} is missing from rigid selection")

    ordered: list[str] = []
    placed: set[str] = set()
    remaining = list(selected_body_paths)
    while remaining:
        next_remaining: list[str] = []
        progressed = False
        for path in remaining:
            parent = body_by_path[path].parent_path
            if parent is None or parent in placed:
                ordered.append(path)
                placed.add(path)
                progressed = True
            else:
                next_remaining.append(path)
        if not progressed:
            raise ValueError("rigid body hierarchy contains a cycle")
        remaining = next_remaining
    return tuple(ordered)


def _match_unique_path(
    target: str,
    candidates: tuple[str, ...],
    label: str,
) -> int:
    if not target.strip():
        raise ValueError(f"{label} name must be a non-empty string")
    for idx, path in enumerate(candidates):
        if path == target:
            return idx
    suffix = "/" + target
    matches = [idx for idx, path in enumerate(candidates) if path.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        matched_paths = [candidates[idx] for idx in matches]
        raise ValueError(f"ambiguous {label} {target!r}; matches {matched_paths}")
    raise KeyError(f"unknown {label} {target!r}")


def _validate_positive_finite(
    name: str,
    value: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite scalar")
    parsed = float(value)
    if not isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return parsed


def _validate_nonnegative_finite(
    name: str,
    value: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite scalar")
    parsed = float(value)
    if not isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
    return parsed


def _validate_positive_int(
    name: str,
    value: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_max_position_error(
    value: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("max_position_error must be a positive scalar or +inf")
    parsed = float(value)
    if math.isnan(parsed) or parsed <= 0.0:
        raise ValueError(f"max_position_error must be positive or +inf, got {value!r}")
    return parsed


def _is_flat16(
    value: Any,
) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 16
        and all(not isinstance(item, bool) and isinstance(item, (int, float)) for item in value)
    )


def _is_single_xform(
    value: Any,
) -> bool:
    return isinstance(value, (ek.mat44, ek.transform)) or _is_flat16(value)


def _is_vec3_like(
    value: Any,
) -> bool:
    if isinstance(value, ek.vec3):
        return True
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 3
        and all(not isinstance(item, bool) and isinstance(item, (int, float)) for item in value)
    )


def _coerce_vec3(
    value: Any,
    name: str,
) -> ek.vec3:
    if not _is_vec3_like(value):
        raise TypeError(f"{name} must be an ek.vec3 or a 3-sequence of floats")
    x = float(value[0])
    y = float(value[1])
    z = float(value[2])
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        raise ValueError(f"{name} must contain finite components")
    return ek.vec3(x, y, z)


def _orthonormal_frame_pair(
    direction: ek.vec3,
    up: ek.vec3,
    name: str,
) -> tuple[ek.vec3, ek.vec3]:
    if float(ek.math.length(direction)) <= 1.0e-8 or float(ek.math.length(up)) <= 1.0e-8:
        raise ValueError(f"{name}: direction and up vectors must be non-zero")
    d = ek.math.normalize(direction)
    u = ek.math.normalize(up)
    orthogonal = u - ek.math.dot(u, d) * d
    if float(ek.math.length(orthogonal)) <= 1.0e-6:
        raise ValueError(f"{name}: direction and up vectors must not be parallel")
    u_unit = ek.math.normalize(orthogonal)
    side = ek.math.normalize(ek.math.cross(u_unit, d))
    return d, ek.math.cross(d, side)


def _extract_target_frame(
    xform: ek.mat44,
) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
    position = ek.vec3(float(xform[0, 3]), float(xform[1, 3]), float(xform[2, 3]))
    direction = ek.vec3(float(xform[0, 2]), float(xform[1, 2]), float(xform[2, 2]))
    up = ek.vec3(float(xform[0, 1]), float(xform[1, 1]), float(xform[2, 1]))
    d_norm, u_norm = _orthonormal_frame_pair(direction, up, "target_xform")
    return position, d_norm, u_norm


def _normalize_batch_xforms(
    target_xforms: Any,
    *,
    batch_size: int,
    ee_count: int,
) -> list[list[ek.mat44]]:
    if _is_single_xform(target_xforms):
        if ee_count != 1:
            raise ValueError(f"solver is bound to {ee_count} end-effectors; expected {ee_count} target xforms")
        mat = _coerce_rigid_mat44(target_xforms, "target_xforms", allow_flat16=True)
        return [[mat] for _ in range(batch_size)]
    if isinstance(target_xforms, (str, bytes, bytearray)) or not isinstance(target_xforms, Sequence):
        raise TypeError("target_xforms must be an ek.mat44, ek.transform, 16-float tuple, or sequence")
    items = tuple(target_xforms)
    if not items:
        raise ValueError("target_xforms must not be empty")
    if all(_is_single_xform(item) for item in items):
        if ee_count == 1:
            if len(items) == 1:
                mat = _coerce_rigid_mat44(items[0], "target_xforms[0]", allow_flat16=True)
                return [[mat] for _ in range(batch_size)]
            if len(items) != batch_size:
                raise ValueError(f"expected {batch_size} target xforms for batch size {batch_size}, got {len(items)}")
            return [
                [_coerce_rigid_mat44(item, f"target_xforms[{idx}]", allow_flat16=True)]
                for idx, item in enumerate(items)
            ]
        if len(items) != ee_count:
            raise ValueError(f"expected {ee_count} end-effector xforms, got {len(items)}")
        row = [_coerce_rigid_mat44(item, f"target_xforms[{idx}]", allow_flat16=True) for idx, item in enumerate(items)]
        return [list(row) for _ in range(batch_size)]
    if len(items) == 1 and batch_size > 1:
        items = items * batch_size
    if len(items) != batch_size:
        raise ValueError(f"expected {batch_size} batch rows in target_xforms, got {len(items)}")
    rows: list[list[ek.mat44]] = []
    for b, raw_row in enumerate(items):
        if isinstance(raw_row, (str, bytes, bytearray)) or not isinstance(raw_row, Sequence):
            raise TypeError(f"target_xforms[{b}] must be a sequence of {ee_count} xforms")
        if len(raw_row) != ee_count:
            raise ValueError(f"target_xforms[{b}] expected {ee_count} xforms, got {len(raw_row)}")
        rows.append(
            [_coerce_rigid_mat44(item, f"target_xforms[{b}][{e}]", allow_flat16=True) for e, item in enumerate(raw_row)]
        )
    return rows


def _normalize_batch_vectors(
    values: Any,
    *,
    batch_size: int,
    ee_count: int,
    name: str,
) -> list[list[ek.vec3]]:
    if _is_vec3_like(values):
        if ee_count != 1:
            raise ValueError(f"{name}: expected {ee_count} vectors for {ee_count} end-effectors")
        vec = _coerce_vec3(values, name)
        return [[vec] for _ in range(batch_size)]
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a vec3 or sequence of vec3")
    items = tuple(values)
    if not items:
        raise ValueError(f"{name} must not be empty")
    if all(_is_vec3_like(item) for item in items):
        if ee_count == 1:
            if len(items) == 1:
                vec = _coerce_vec3(items[0], f"{name}[0]")
                return [[vec] for _ in range(batch_size)]
            if len(items) != batch_size:
                raise ValueError(f"{name}: expected {batch_size} vectors, got {len(items)}")
            return [[_coerce_vec3(item, f"{name}[{idx}]")] for idx, item in enumerate(items)]
        if len(items) != ee_count:
            raise ValueError(f"{name}: expected {ee_count} end-effector vectors, got {len(items)}")
        row = [_coerce_vec3(item, f"{name}[{idx}]") for idx, item in enumerate(items)]
        return [list(row) for _ in range(batch_size)]
    if len(items) == 1 and batch_size > 1:
        items = items * batch_size
    if len(items) != batch_size:
        raise ValueError(f"{name}: expected {batch_size} batch rows, got {len(items)}")
    rows: list[list[ek.vec3]] = []
    for b, raw_row in enumerate(items):
        if isinstance(raw_row, (str, bytes, bytearray)) or not isinstance(raw_row, Sequence):
            raise TypeError(f"{name}[{b}] must be a sequence of {ee_count} vectors")
        if len(raw_row) != ee_count:
            raise ValueError(f"{name}[{b}] expected {ee_count} vectors, got {len(raw_row)}")
        rows.append([_coerce_vec3(item, f"{name}[{b}][{e}]") for e, item in enumerate(raw_row)])
    return rows


def _normalize_ee_vectors(
    values: Sequence[ek.vec3] | ek.vec3 | None,
    *,
    ee_count: int,
    default: ek.vec3,
    name: str,
) -> list[ek.vec3]:
    if values is None:
        return [default for _ in range(ee_count)]
    if _is_vec3_like(values):
        if ee_count != 1:
            raise ValueError(f"{name}: expected {ee_count} vectors")
        return [_coerce_vec3(values, name)]
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of {ee_count} vectors")
    items = tuple(values)
    if len(items) != ee_count:
        raise ValueError(f"{name}: expected {ee_count} vectors, got {len(items)}")
    return [_coerce_vec3(item, f"{name}[{idx}]") for idx, item in enumerate(items)]


def _normalize_candidate_vec_row(
    value: Any,
    *,
    ee_count: int,
    name: str,
) -> list[ek.vec3]:
    if _is_vec3_like(value):
        if ee_count != 1:
            raise ValueError(f"{name}: expected {ee_count} end-effector vectors")
        return [_coerce_vec3(value, name)]
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a vec3 or sequence of {ee_count} vec3")
    items = tuple(value)
    if len(items) != ee_count:
        raise ValueError(f"{name}: expected {ee_count} vectors, got {len(items)}")
    return [_coerce_vec3(item, f"{name}[{e}]") for e, item in enumerate(items)]


def _subdivide_se3_waypoints(
    waypoints: Sequence[Any],
    *,
    ee_count: int,
    max_linear_step: float,
    max_angular_step: float,
) -> list[tuple[ek.mat44, ...]]:
    raw_waypoints = tuple(waypoints)
    if len(raw_waypoints) < 2:
        raise ValueError("waypoints must contain at least two poses")
    parsed: list[tuple[ek.mat44, ...]] = []
    for idx, item in enumerate(raw_waypoints):
        if _is_single_xform(item):
            if ee_count != 1:
                raise ValueError(f"waypoints[{idx}] requires {ee_count} end-effector xforms")
            parsed.append((_coerce_rigid_mat44(item, f"waypoints[{idx}]", allow_flat16=True),))
            continue
        if isinstance(item, (str, bytes, bytearray)) or not isinstance(item, Sequence):
            raise TypeError(f"waypoints[{idx}] must be an xform or sequence of {ee_count} xforms")
        if len(item) != ee_count:
            raise ValueError(f"waypoints[{idx}] expected {ee_count} xforms, got {len(item)}")
        parsed.append(
            tuple(_coerce_rigid_mat44(x, f"waypoints[{idx}][{e}]", allow_flat16=True) for e, x in enumerate(item))
        )

    dense: list[tuple[ek.mat44, ...]] = [parsed[0]]
    for seg_idx in range(len(parsed) - 1):
        left_row = parsed[seg_idx]
        right_row = parsed[seg_idx + 1]
        max_dp = 0.0
        max_dtheta = 0.0
        for left_m, right_m in zip(left_row, right_row, strict=True):
            dp = float(
                ek.math.length(
                    ek.vec3(
                        float(right_m[0, 3]) - float(left_m[0, 3]),
                        float(right_m[1, 3]) - float(left_m[1, 3]),
                        float(right_m[2, 3]) - float(left_m[2, 3]),
                    )
                )
            )
            dtheta = _rotation_angle_between(left_m, right_m)
            if dp > max_dp:
                max_dp = dp
            if dtheta > max_dtheta:
                max_dtheta = dtheta
        steps = max(1, math.ceil(max_dp / max_linear_step), math.ceil(max_dtheta / max_angular_step))
        for step in range(1, steps + 1):
            alpha = step / steps
            dense.append(
                tuple(
                    _interpolate_rigid_mat44(left_m, right_m, alpha)
                    for left_m, right_m in zip(left_row, right_row, strict=True)
                )
            )
    return dense


def _compute_rate_limited_times(
    knot_q_by_env: list[list[list[float]]],
    active_dofs: tuple[int, ...],
    v_eff: tuple[float, ...],
    *,
    easing: str,
) -> tuple[float, ...]:
    c_peak = _EASING_PEAK_SLOPE[easing]
    knot_count = len(knot_q_by_env[0])
    times = [0.0]
    for k in range(knot_count - 1):
        max_ratio = 0.0
        for env_knots in knot_q_by_env:
            left_q = env_knots[k]
            right_q = env_knots[k + 1]
            for a, dof in enumerate(active_dofs):
                ratio = abs(right_q[dof] - left_q[dof]) / v_eff[a]
                if ratio > max_ratio:
                    max_ratio = ratio
        dt_k = max(1.0e-4, c_peak * max_ratio)
        times.append(times[-1] + dt_k)
    return tuple(times)


class KinematicModel:
    """Immutable device-resident kinematic constants compiled directly from RigidEntityDesc."""

    def __init__(
        self,
        *,
        device: str,
        nq: int,
        nv: int,
        link_paths: tuple[str, ...],
        joint_paths: tuple[str, ...],
        fixed_joint_paths: tuple[str, ...],
        joint_q_starts: tuple[int, ...],
        joint_kinds: tuple[int, ...],
        actuated_joint_paths: tuple[str, ...],
        actuator_paths: tuple[str, ...],
        dof_limits: tuple[tuple[float, float], ...],
        actuated_dof_limits: tuple[tuple[float, float], ...],
        q_velocity_limit: tuple[float, ...],
        initial_qpos: tuple[float, ...],
        device_data: KinematicModelData,
    ) -> None:
        """Store compiled read-only kinematic metadata and device-resident constant arrays."""
        self._device = device
        self._nq = nq
        self._nv = nv
        self._link_paths = link_paths
        self._joint_paths = joint_paths
        self._fixed_joint_paths = fixed_joint_paths
        self._joint_q_starts = joint_q_starts
        self._joint_kinds = joint_kinds
        self._actuated_joint_paths = actuated_joint_paths
        self._actuator_paths = actuator_paths
        self._dof_limits = dof_limits
        self._actuated_dof_limits = actuated_dof_limits
        self._q_velocity_limit = q_velocity_limit
        self._initial_qpos = initial_qpos
        self._device_data = device_data

    @classmethod
    def from_rigid_description(
        cls,
        description: RigidEntityDesc,
        *,
        selection: RigidSelection | None = None,
        entity_path: str | None = None,
        entity_paths: Sequence[str] = (),
        device: str = "cpu",
    ) -> KinematicModel:
        """Compile a RigidEntityDesc (whole scene or one entity) into read-only device arrays."""
        if not isinstance(description, RigidEntityDesc):
            raise TypeError("description must be a RigidEntityDesc")
        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty logical device string")
        if entity_path is not None:
            resolved = select_entity_rigid(
                description,
                entity_path,
                selection=selection,
                entity_paths=entity_paths,
            )
        else:
            resolved = select_rigid_description(description) if selection is None else selection

        ordered_body_paths = _topological_body_order(description, resolved.body_paths)
        body_by_path = {body.path: body for body in description.bodies}
        body_index = {path: idx for idx, path in enumerate(ordered_body_paths)}
        joint_by_path = {joint.path: joint for joint in description.joints}
        actuator_by_path = {act.path: act for act in description.actuators}
        actuated_joint_set = {
            actuator_by_path[ap].joint_path for ap in resolved.actuator_paths if ap in actuator_by_path
        }

        joint_by_child: dict[str, Any] = {}
        fixed_joint_paths: list[str] = []
        for jp in resolved.joint_paths:
            joint = joint_by_path[jp]
            if joint.child_body_path in joint_by_child:
                raise ValueError(f"{joint.child_body_path}: multiple incoming joints are unsupported")
            joint_by_child[joint.child_body_path] = joint
            if joint.joint_type == "fixed":
                fixed_joint_paths.append(jp)

        hinge_refs: dict[str, float] = {}
        for jp in resolved.joint_paths:
            joint = joint_by_path[jp]
            if joint.joint_type != "hinge":
                continue
            child_body = body_by_path[joint.child_body_path]
            parent_body = body_by_path.get(child_body.parent_path) if child_body.parent_path is not None else None
            hinge_refs[jp] = hinge_ref_radians(joint, child_body, parent_body)

        initial_positions = dict(description.initial_state.joint_positions)
        joint_paths: list[str] = []
        joint_q_starts_list: list[int] = []
        joint_kinds_list: list[int] = []
        q_start_by_joint: dict[str, int] = {}
        q_lower: list[float] = []
        q_upper: list[float] = []
        q_vel_limit: list[float] = []
        dof_limits: list[tuple[float, float]] = []
        actuated_joint_paths: list[str] = []
        actuated_dof_limits: list[tuple[float, float]] = []
        actuated_q_col: list[int] = []
        initial_qpos: list[float] = []
        nq = 0
        nv = 0

        for jp in resolved.joint_paths:
            joint = joint_by_path[jp]
            kind_str = joint.joint_type
            if kind_str not in _JOINT_KIND_CODES:
                raise NotImplementedError(f"unsupported joint type {kind_str!r}")
            if kind_str == "fixed":
                continue
            nq_j, nv_j = _JOINT_WIDTHS[kind_str]
            q_start_by_joint[jp] = nq
            joint_paths.append(jp)
            joint_q_starts_list.append(nq)
            joint_kinds_list.append(_JOINT_KIND_CODES[kind_str])

            limits_si = joint_si_limits(joint)
            dof_limits.extend(limits_si)
            for lo, hi in limits_si:
                q_lower.append(lo)
                q_upper.append(hi)

            if kind_str in {"hinge", "slide"}:
                vlim = math.inf if joint.velocity_limit is None else float(joint.velocity_limit)
                q_vel_limit.append(vlim)
            else:
                q_vel_limit.extend([math.inf] * nq_j)

            authored = initial_positions.get(jp, joint.initial_position)
            if kind_str == "free":
                if len(authored) == 7:
                    initial_qpos.extend(float(v) for v in authored)
                elif len(authored) == 0:
                    child_pose = body_by_path[joint.child_body_path].pose
                    initial_qpos.extend(float(v) for v in (*child_pose[0], *child_pose[1]))
                else:
                    raise ValueError(f"{jp}: free joint initial position must have 7 values")
            elif kind_str == "ball":
                if len(authored) == 4:
                    initial_qpos.extend(float(v) for v in authored)
                elif len(authored) == 0:
                    initial_qpos.extend((0.0, 0.0, 0.0, 1.0))
                else:
                    raise ValueError(f"{jp}: ball joint initial position must have 4 values")
            elif kind_str == "hinge":
                initial_qpos.append(float(authored[0]) if authored else float(hinge_refs[jp]))
            else:
                initial_qpos.append(float(authored[0]) if authored else 0.0)

            if jp in actuated_joint_set:
                actuated_joint_paths.append(jp)
                actuated_dof_limits.extend(limits_si)
                actuated_q_col.extend(range(nq, nq + nq_j))

            nq += nq_j
            nv += nv_j

        body_parent: list[int] = []
        body_joint_kind: list[int] = []
        body_q_start: list[int] = []
        body_q_ref: list[float] = []
        body_joint_axis: list[ek.vec3] = []
        body_x_p: list[ek.mat44] = []
        body_x_c_inv: list[ek.mat44] = []
        identity_mat = ek.math.identity(ek.mat44)

        for body_path in ordered_body_paths:
            body = body_by_path[body_path]
            parent_body = body_by_path.get(body.parent_path) if body.parent_path is not None else None
            parent_idx = -1 if body.parent_path is None else body_index[body.parent_path]
            local_mat = pose_to_mat44(body_local_pose(body, parent_body))
            joint = joint_by_child.get(body_path)
            if joint is None or joint.joint_type == "fixed":
                body_parent.append(parent_idx)
                body_joint_kind.append(JOINT_FIXED)
                body_q_start.append(-1)
                body_q_ref.append(0.0)
                body_joint_axis.append(ek.vec3(0.0, 0.0, 1.0))
                body_x_p.append(local_mat)
                body_x_c_inv.append(identity_mat)
                continue
            kind_str = joint.joint_type
            body_parent.append(parent_idx)
            body_joint_kind.append(_JOINT_KIND_CODES[kind_str])
            body_q_start.append(q_start_by_joint[joint.path])
            if kind_str == "free":
                body_q_ref.append(0.0)
                body_joint_axis.append(ek.vec3(0.0, 0.0, 1.0))
                body_x_p.append(identity_mat)
                body_x_c_inv.append(identity_mat)
                continue
            p_c = joint.child_pose[0]
            t_pos = _translation_mat44(p_c)
            t_neg = _translation_mat44((-float(p_c[0]), -float(p_c[1]), -float(p_c[2])))
            body_x_p.append(local_mat @ t_pos)
            body_x_c_inv.append(t_neg)
            if kind_str == "hinge":
                body_q_ref.append(float(hinge_refs[joint.path]))
                body_joint_axis.append(ek.vec3(*joint_axis_in_child(joint)))
            elif kind_str == "slide":
                body_q_ref.append(0.0)
                body_joint_axis.append(ek.vec3(*joint_axis_in_child(joint)))
            else:
                body_q_ref.append(0.0)
                body_joint_axis.append(ek.vec3(0.0, 0.0, 1.0))

        model_data = KinematicModelData()
        model_data.body_parent = ek.array(body_parent, dtype=ek.int32, device=device)
        model_data.body_joint_kind = ek.array(body_joint_kind, dtype=ek.int32, device=device)
        model_data.body_q_start = ek.array(body_q_start, dtype=ek.int32, device=device)
        model_data.body_q_ref = ek.array(body_q_ref, dtype=ek.float32, device=device)
        model_data.body_joint_axis = ek.array(body_joint_axis, dtype=ek.vec3, device=device)
        model_data.body_X_p = ek.array(body_x_p, dtype=ek.mat44, device=device)
        model_data.body_X_c_inv = ek.array(body_x_c_inv, dtype=ek.mat44, device=device)
        model_data.q_lower = (
            ek.array(q_lower, dtype=ek.float32, device=device)
            if q_lower
            else ek.zeros((0,), dtype=ek.float32, device=device)
        )
        model_data.q_upper = (
            ek.array(q_upper, dtype=ek.float32, device=device)
            if q_upper
            else ek.zeros((0,), dtype=ek.float32, device=device)
        )
        model_data.actuated_q_col = (
            ek.array(actuated_q_col, dtype=ek.int32, device=device)
            if actuated_q_col
            else ek.zeros((0,), dtype=ek.int32, device=device)
        )

        return cls(
            device=device,
            nq=nq,
            nv=nv,
            link_paths=ordered_body_paths,
            joint_paths=tuple(joint_paths),
            fixed_joint_paths=tuple(fixed_joint_paths),
            joint_q_starts=tuple(joint_q_starts_list),
            joint_kinds=tuple(joint_kinds_list),
            actuated_joint_paths=tuple(actuated_joint_paths),
            actuator_paths=resolved.actuator_paths,
            dof_limits=tuple(dof_limits),
            actuated_dof_limits=tuple(actuated_dof_limits),
            q_velocity_limit=tuple(q_vel_limit),
            initial_qpos=tuple(initial_qpos),
            device_data=model_data,
        )

    @property
    def device(self) -> str:
        """Target compute device string."""
        return self._device

    @property
    def nq(self) -> int:
        """Generalized coordinate count."""
        return self._nq

    @property
    def nv(self) -> int:
        """Generalized velocity count."""
        return self._nv

    @property
    def link_paths(self) -> tuple[str, ...]:
        """Parent-first body paths matching body arrays."""
        return self._link_paths

    @property
    def joint_paths(self) -> tuple[str, ...]:
        """Ordered non-fixed joint paths."""
        return self._joint_paths

    @property
    def actuated_joint_paths(self) -> tuple[str, ...]:
        """Ordered actuated joint paths matching ``actuated_q_col``."""
        return self._actuated_joint_paths

    @property
    def actuator_paths(self) -> tuple[str, ...]:
        """Ordered actuator paths in the compiled selection."""
        return self._actuator_paths

    @property
    def dof_limits(self) -> tuple[tuple[float, float], ...]:
        """Per-qpos SI ``(lower, upper)`` position bounds in ``[rad]`` or ``[m]``."""
        return self._dof_limits

    @property
    def actuated_dof_limits(self) -> tuple[tuple[float, float], ...]:
        """Actuated-column SI ``(lower, upper)`` position bounds in ``[rad]`` or ``[m]``."""
        return self._actuated_dof_limits

    @property
    def q_velocity_limit(self) -> tuple[float, ...]:
        """Per-qpos SI velocity limits [rad/s] or [m/s]; inf when unbounded."""
        return self._q_velocity_limit

    @property
    def initial_qpos(self) -> tuple[float, ...]:
        """Default rest-pose generalized coordinates in XYZW order."""
        return self._initial_qpos

    @property
    def device_data(self) -> KinematicModelData:
        """Native Ektro struct consumed by FK and IK kernels."""
        return self._device_data

    def resolve_link_index(
        self,
        link: int | str,
    ) -> int:
        """Resolve an integer index, full USD path, or unique suffix to a body index."""
        if isinstance(link, int) and not isinstance(link, bool):
            if not 0 <= link < len(self._link_paths):
                raise IndexError(f"link index {link} out of range for {len(self._link_paths)} links")
            return link
        if isinstance(link, str):
            return _match_unique_path(link, self._link_paths, "link")
        raise TypeError(f"link must be an int or str, got {type(link).__name__}")

    def resolve_active_dof_indices(
        self,
        active_joints: Sequence[int | str] | None,
    ) -> tuple[int, ...]:
        """Resolve active joint names or indices to sorted scalar qpos indices."""
        if active_joints is None:
            scalar_dofs = tuple(
                self._joint_q_starts[idx]
                for idx, kind in enumerate(self._joint_kinds)
                if kind in (JOINT_HINGE, JOINT_SLIDE)
            )
            if not scalar_dofs:
                raise ValueError("kinematic model has no scalar hinge or slide joints for IK")
            return scalar_dofs
        if isinstance(active_joints, (str, bytes, bytearray)) or not isinstance(active_joints, Sequence):
            raise TypeError("active_joints must be a sequence of joint names or indices, or None")
        if not active_joints:
            raise ValueError("active_joints must not be empty")
        resolved: list[int] = []
        seen_joints: set[int] = set()
        for item in active_joints:
            if isinstance(item, int) and not isinstance(item, bool):
                if not 0 <= item < len(self._joint_paths):
                    raise IndexError(f"joint index {item} out of range for {len(self._joint_paths)} joints")
                joint_idx = item
            elif isinstance(item, str):
                try:
                    joint_idx = _match_unique_path(item, self._joint_paths, "joint")
                except KeyError:
                    suffix = "/" + item
                    if any(path == item or path.endswith(suffix) for path in self._fixed_joint_paths):
                        raise ValueError(f"joint {item!r} is fixed and cannot be active in IK") from None
                    raise
            else:
                raise TypeError(f"active_joints entries must be int or str, got {type(item).__name__}")
            if joint_idx in seen_joints:
                raise ValueError(f"duplicate active joint {item!r}")
            kind = self._joint_kinds[joint_idx]
            if kind not in (JOINT_HINGE, JOINT_SLIDE):
                raise ValueError(f"joint {self._joint_paths[joint_idx]!r} is not a scalar hinge or slide joint")
            seen_joints.add(joint_idx)
            resolved.append(self._joint_q_starts[joint_idx])
        return tuple(sorted(resolved))


class _IKBatchWorkspace:
    """Reusable per-batch-size device buffers owned by one ``IKSolver`` instance."""

    def __init__(
        self,
        *,
        batch_size: int,
        nq: int,
        nu: int,
        nbody: int,
        ee_count: int,
        active_count: int,
        device: str,
    ) -> None:
        self.batch_size = batch_size
        self.variant_count = 1 + max(active_count, _LINE_SEARCH_VARIANTS)
        self.residual_count = 9 * ee_count
        self.q_initial = ek.zeros((batch_size, nq), dtype=ek.float32, device=device)
        self.target_position = ek.zeros((batch_size, ee_count), dtype=ek.vec3, device=device)
        self.target_direction = ek.zeros((batch_size, ee_count), dtype=ek.vec3, device=device)
        self.target_up = ek.zeros((batch_size, ee_count), dtype=ek.vec3, device=device)
        self.joint_q = ek.zeros((batch_size, nq), dtype=ek.float32, device=device)
        self.actuated_q = ek.zeros((batch_size, nu), dtype=ek.float32, device=device)
        self.status = ek.zeros((batch_size,), dtype=ek.int32, device=device)
        self.trial_q = ek.zeros((batch_size, self.variant_count, nq), dtype=ek.float32, device=device)
        self.body_world = ek.zeros((batch_size, self.variant_count, nbody), dtype=ek.mat44, device=device)
        self.residual = ek.zeros((batch_size, self.variant_count, self.residual_count), dtype=ek.float32, device=device)
        self.metrics = ek.zeros((batch_size, self.variant_count, 3), dtype=ek.float32, device=device)
        self.objective = ek.zeros((batch_size, self.variant_count), dtype=ek.float64, device=device)
        self.jacobian = ek.zeros((batch_size, self.residual_count, active_count), dtype=ek.float32, device=device)
        self.H = ek.zeros((batch_size, active_count, active_count), dtype=ek.float32, device=device)
        self.system = ek.zeros((batch_size, active_count, active_count), dtype=ek.float32, device=device)
        self.g = ek.zeros((batch_size, active_count), dtype=ek.float32, device=device)
        self.rhs = ek.zeros((batch_size, active_count), dtype=ek.float32, device=device)
        self.step = ek.zeros((batch_size, active_count), dtype=ek.float32, device=device)
        self.free_mask = ek.zeros((batch_size, active_count), dtype=ek.int32, device=device)
        self.success = ek.zeros((batch_size,), dtype=ek.int32, device=device)
        self.cost = ek.zeros((batch_size,), dtype=ek.float64, device=device)
        self.pos_err = ek.zeros((batch_size,), dtype=ek.float32, device=device)
        self.rot_err = ek.zeros((batch_size,), dtype=ek.float32, device=device)
        self.fk_env_mask = ek.array([1] * batch_size, dtype=ek.int32, device=device)
        self.fk_body_world = ek.zeros((batch_size, nbody), dtype=ek.mat44, device=device)
        self.fk_body_q = ek.zeros((batch_size, nbody, 7), dtype=ek.float32, device=device)
        self.ee_world = ek.zeros((batch_size, ee_count), dtype=ek.mat44, device=device)


class IKSolver:
    """Explicitly owned pure-Ektro batched IK solver and rate-limited trajectory planner."""

    def __init__(
        self,
        robot: RigidEntity,
        *,
        ee_links: str | int | Sequence[str | int],
        active_joints: Sequence[int | str] | None = None,
        ee_local_xforms: ek.mat44 | ek.transform | Sequence[ek.mat44 | ek.transform | None] | None = None,
        use_joint_limits: bool = True,
        max_iters: int = 32,
        position_tol: float = 1.0e-3,
        rotation_tol: float = 1.0e-2,
        position_weight: float = 1.0,
        rotation_weight: float = 1.0,
        damping: float = 1.0e-3,
        max_step_norm: float = 0.25,
        max_position_error: float = float("inf"),
    ) -> None:
        """Bind to a finalized RigidEntity's compiled RigidEntityDesc and allocate device constants."""
        if getattr(robot, "kind", None) != "rigid" or not hasattr(robot, "_scene") or not hasattr(robot, "get_qpos"):
            raise TypeError("robot must be a RigidEntity handle")
        scene = robot._scene
        if not scene.finalized:
            raise RuntimeError("IKSolver requires a finalized Scene")
        if type(use_joint_limits) is not bool:
            raise TypeError("use_joint_limits must be a bool")

        self._max_iters = _validate_positive_int("max_iters", max_iters)
        self._position_tol = _validate_positive_finite("position_tol", position_tol)
        self._rotation_tol = _validate_positive_finite("rotation_tol", rotation_tol)
        self._position_weight = _validate_nonnegative_finite("position_weight", position_weight)
        self._rotation_weight = _validate_nonnegative_finite("rotation_weight", rotation_weight)
        if self._position_weight + self._rotation_weight <= 0.0:
            raise ValueError("position_weight and rotation_weight cannot both be zero")
        self._damping = _validate_positive_finite("damping", damping)
        self._max_step_norm = _validate_positive_finite("max_step_norm", max_step_norm)
        self._max_position_error = _validate_max_position_error(max_position_error)
        self._use_joint_limits = use_joint_limits

        description = self._extract_rigid_description(robot)
        device = str(scene.sim_data.device)
        entity_paths = tuple(entity.path for entity in scene.entities if entity.kind == "rigid")
        model = KinematicModel.from_rigid_description(
            description,
            entity_path=robot.path,
            entity_paths=entity_paths,
            device=device,
        )

        if isinstance(ee_links, (str, int)) and not isinstance(ee_links, bool):
            raw_ee_links: tuple[str | int, ...] = (ee_links,)
        elif isinstance(ee_links, Sequence) and not isinstance(ee_links, (bytes, bytearray)):
            raw_ee_links = tuple(ee_links)
        else:
            raise TypeError("ee_links must be a link name, index, or non-empty sequence")
        if not raw_ee_links:
            raise ValueError("ee_links must not be empty")
        resolved_ee_indices = tuple(model.resolve_link_index(item) for item in raw_ee_links)
        ee_count = len(resolved_ee_indices)
        resolved_local_xforms = self._normalize_local_xforms(ee_local_xforms, ee_count)
        resolved_active_dofs = model.resolve_active_dof_indices(active_joints)

        self._robot = robot
        self._scene = scene
        self._generation = int(scene.sim_data.generation)
        self._device = device
        self._model = model
        self._ee_link_indices = resolved_ee_indices
        self._ee_local_xforms = resolved_local_xforms
        self._active_dof_indices = resolved_active_dofs
        self._active_dofs_dev = ek.array(resolved_active_dofs, dtype=ek.int32, device=device)
        self._ee_body_dev = ek.array(resolved_ee_indices, dtype=ek.int32, device=device)
        self._ee_local_dev = ek.array(resolved_local_xforms, dtype=ek.mat44, device=device)
        self._default_local_dir_dev = ek.array([ek.vec3(0.0, 0.0, 1.0)] * ee_count, dtype=ek.vec3, device=device)
        self._default_local_up_dev = ek.array([ek.vec3(0.0, 1.0, 0.0)] * ee_count, dtype=ek.vec3, device=device)
        self._workspaces: dict[int, _IKBatchWorkspace] = {}
        self._closed = False

    @staticmethod
    def _extract_rigid_description(
        robot: RigidEntity,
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
            desc = getattr(comp, "description", None)
            if isinstance(desc, RigidEntityDesc):
                return desc
        raise RuntimeError(f"Scene has no compiled RigidEntityDesc for entity {robot.path!r}")

    @staticmethod
    def _normalize_local_xforms(
        ee_local_xforms: ek.mat44 | ek.transform | Sequence[ek.mat44 | ek.transform | None] | None,
        ee_count: int,
    ) -> tuple[ek.mat44, ...]:
        identity = ek.math.identity(ek.mat44)
        if ee_local_xforms is None:
            return tuple(ek.mat44(identity.to_list()) for _ in range(ee_count))
        if _is_single_xform(ee_local_xforms):
            if ee_count != 1:
                raise ValueError(f"ee_local_xforms must provide {ee_count} transforms for {ee_count} end-effectors")
            return (_coerce_rigid_mat44(ee_local_xforms, "ee_local_xforms", allow_flat16=True),)
        if isinstance(ee_local_xforms, (str, bytes, bytearray)) or not isinstance(ee_local_xforms, Sequence):
            raise TypeError("ee_local_xforms must be an ek.mat44, ek.transform, sequence, or None")
        items = tuple(ee_local_xforms)
        if len(items) != ee_count:
            raise ValueError(f"ee_local_xforms length {len(items)} must match ee_links count {ee_count}")
        return tuple(
            ek.mat44(identity.to_list())
            if item is None
            else _coerce_rigid_mat44(item, f"ee_local_xforms[{idx}]", allow_flat16=True)
            for idx, item in enumerate(items)
        )

    def _require_valid_generation(self) -> None:
        if self._closed:
            raise RuntimeError("IKSolver is closed")
        if not self._scene.finalized or int(self._scene.sim_data.generation) != self._generation:
            raise RuntimeError("IKSolver is invalidated because its owning Scene changed generation or closed")

    def _acquire_workspace(
        self,
        batch_size: int,
    ) -> _IKBatchWorkspace:
        ws = self._workspaces.get(batch_size)
        if ws is None:
            ws = _IKBatchWorkspace(
                batch_size=batch_size,
                nq=self._model.nq,
                nu=len(self._model.actuated_joint_paths),
                nbody=len(self._model.link_paths),
                ee_count=len(self._ee_link_indices),
                active_count=len(self._active_dof_indices),
                device=self._device,
            )
            self._workspaces[batch_size] = ws
        return ws

    def _resolve_seed_qpos(
        self,
        *,
        qpos: ek.EkArray | None,
        env_ids: Iterable[int] | None,
    ) -> ek.EkArray:
        if qpos is None:
            view = self._robot.get_qpos(env_ids=env_ids)
            return view.refresh()
        if hasattr(qpos, "refresh"):
            seed = qpos.refresh()
        elif isinstance(qpos, ek.EkArray):
            seed = qpos
        else:
            raise TypeError("qpos must be an ek.EkArray, FieldView, or None")
        if seed.dtype != ek.float32:
            raise ValueError(f"qpos must have dtype ek.float32, got {seed.dtype}")
        if str(seed.device) != self._device:
            raise ValueError(f"qpos resides on {seed.device!r}, expected {self._device!r}")
        if len(seed.shape) == 1:
            if int(seed.shape[0]) != self._model.nq:
                raise ValueError(f"qpos length {seed.shape[0]} must match entity nq {self._model.nq}")
            return ek.array([seed.to_list()], dtype=ek.float32, device=self._device)
        if len(seed.shape) != 2 or int(seed.shape[1]) != self._model.nq or int(seed.shape[0]) <= 0:
            raise ValueError(f"qpos must have shape (B >= 1, {self._model.nq}), got {tuple(seed.shape)}")
        return seed

    @property
    def robot(self) -> RigidEntity:
        """Bound logical RigidEntity handle."""
        return self._robot

    @property
    def model(self) -> KinematicModel:
        """Read-only device kinematic model built from the entity's RigidEntityDesc."""
        return self._model

    @property
    def device(self) -> str:
        """Compute device aligned with the owning finalized Scene."""
        return self._device

    @property
    def ee_link_indices(self) -> tuple[int, ...]:
        """Resolved body indices for the bound end-effector links."""
        return self._ee_link_indices

    @property
    def active_dof_indices(self) -> tuple[int, ...]:
        """Resolved sorted scalar qpos indices optimized by this solver."""
        return self._active_dof_indices

    def compute_ee_poses(
        self,
        *,
        qpos: ek.EkArray | None = None,
        env_ids: Iterable[int] | None = None,
    ) -> ek.EkArray:
        """Evaluate world-space 4x4 TCP poses shaped (B, E) for the bound end-effectors."""
        self._require_valid_generation()
        q_seed = self._resolve_seed_qpos(qpos=qpos, env_ids=env_ids)
        batch_size = int(q_seed.shape[0])
        ws = self._acquire_workspace(batch_size)
        ek.launch(
            fk_batch_kernel,
            dim=batch_size,
            args=[
                self._model.device_data,
                q_seed,
                ws.fk_env_mask,
                ws.fk_body_world,
                ws.fk_body_q,
            ],
            device=self._device,
        )
        ek.launch(
            ee_world_xform_kernel,
            dim=(batch_size, len(self._ee_link_indices)),
            args=[
                ws.fk_body_world,
                self._ee_body_dev,
                self._ee_local_dev,
                ws.ee_world,
            ],
            device=self._device,
        )
        return ek.clone(ws.ee_world)

    def _run_batch_solve(
        self,
        *,
        q_seed: ek.EkArray,
        target_positions: list[list[ek.vec3]],
        target_directions: list[list[ek.vec3]],
        target_ups: list[list[ek.vec3]],
        local_dir_dev: ek.EkArray,
        local_up_dev: ek.EkArray,
        max_iters: int,
        position_tol: float,
        rotation_tol: float,
        position_weight: float,
        rotation_weight: float,
        damping: float,
        max_step_norm: float,
    ) -> IKResult:
        batch_size = int(q_seed.shape[0])
        active_count = len(self._active_dof_indices)
        res_count = 9 * len(self._ee_link_indices)
        fd_variants = 1 + active_count
        ls_variants = 1 + _LINE_SEARCH_VARIANTS

        ws = self._acquire_workspace(batch_size)
        ws.q_initial.assign(q_seed)
        ws.target_position.assign(ek.array(target_positions, dtype=ek.vec3, device=self._device))
        ws.target_direction.assign(ek.array(target_directions, dtype=ek.vec3, device=self._device))
        ws.target_up.assign(ek.array(target_ups, dtype=ek.vec3, device=self._device))

        batch_data = IKBatchData()
        batch_data.q_initial = ws.q_initial
        batch_data.active_dofs = self._active_dofs_dev
        batch_data.ee_body = self._ee_body_dev
        batch_data.ee_local = self._ee_local_dev
        batch_data.local_direction = local_dir_dev
        batch_data.local_up = local_up_dev
        batch_data.target_position = ws.target_position
        batch_data.target_direction = ws.target_direction
        batch_data.target_up = ws.target_up
        batch_data.joint_q = ws.joint_q
        batch_data.actuated_q = ws.actuated_q
        batch_data.status = ws.status
        batch_data.trial_q = ws.trial_q
        batch_data.body_world = ws.body_world
        batch_data.residual = ws.residual
        batch_data.metrics = ws.metrics
        batch_data.objective = ws.objective
        batch_data.jacobian = ws.jacobian
        batch_data.H = ws.H
        batch_data.system = ws.system
        batch_data.g = ws.g
        batch_data.rhs = ws.rhs
        batch_data.step = ws.step
        batch_data.free_mask = ws.free_mask
        batch_data.success = ws.success
        batch_data.cost = ws.cost
        batch_data.pos_err = ws.pos_err
        batch_data.rot_err = ws.rot_err
        batch_data.use_joint_limits = 1 if self._use_joint_limits else 0
        batch_data.position_tol = float(position_tol)
        batch_data.rotation_tol = float(rotation_tol)
        batch_data.position_weight = float(position_weight)
        batch_data.rotation_weight = float(rotation_weight)
        batch_data.damping = float(damping)
        batch_data.max_position_error = float(self._max_position_error)
        batch_data.max_step_norm = float(max_step_norm)

        model_data = self._model.device_data
        ek.launch(ik_init_kernel, dim=batch_size, args=[model_data, batch_data], device=self._device)
        for _ in range(max_iters):
            ek.launch(ik_prepare_variants_kernel, dim=(batch_size, fd_variants), args=[batch_data], device=self._device)
            ek.launch(
                ik_fk_variants_kernel,
                dim=(batch_size, fd_variants),
                args=[model_data, batch_data],
                device=self._device,
            )
            ek.launch(ik_residual_kernel, dim=(batch_size, fd_variants), args=[batch_data], device=self._device)
            ek.launch(
                ik_jacobian_kernel,
                dim=(batch_size, res_count, active_count),
                args=[batch_data],
                device=self._device,
            )
            ek.launch(
                ik_normal_system_kernel,
                dim=(batch_size, active_count),
                args=[batch_data],
                device=self._device,
            )
            ek.launch(ik_bounded_step_kernel, dim=batch_size, args=[model_data, batch_data], device=self._device)
            ek.launch(
                ik_fk_variants_kernel,
                dim=(batch_size, ls_variants),
                args=[model_data, batch_data],
                device=self._device,
            )
            ek.launch(ik_residual_kernel, dim=(batch_size, ls_variants), args=[batch_data], device=self._device)
            ek.launch(ik_accept_kernel, dim=batch_size, args=[batch_data], device=self._device)

        ek.launch(ik_prepare_variants_kernel, dim=(batch_size, 1), args=[batch_data], device=self._device)
        ek.launch(ik_fk_variants_kernel, dim=(batch_size, 1), args=[model_data, batch_data], device=self._device)
        ek.launch(ik_residual_kernel, dim=(batch_size, 1), args=[batch_data], device=self._device)
        ek.launch(ik_finalize_kernel, dim=batch_size, args=[model_data, batch_data], device=self._device)

        statuses = ws.status.to_list()
        failed_rows = [idx for idx, code in enumerate(statuses) if int(code) == 3]
        if failed_rows:
            raise FloatingPointError(f"IK numerical failure in batch rows: {failed_rows}")

        success_list = ws.success.to_list()
        cost_list = ws.cost.to_list()
        best_index: int | None = None
        best_cost = math.inf
        for idx, (ok, row_cost) in enumerate(zip(success_list, cost_list, strict=True)):
            if int(ok) == 1 and float(row_cost) < best_cost:
                best_cost = float(row_cost)
                best_index = idx

        actuated = ek.clone(ws.actuated_q) if len(self._model.actuated_joint_paths) > 0 else None
        return IKResult(
            joint_positions=ek.clone(ws.joint_q),
            success=ek.clone(ws.success),
            trajectory_time=None,
            actuated_positions=actuated,
            cost=ek.clone(ws.cost),
            position_error=ek.clone(ws.pos_err),
            rotation_error=ek.clone(ws.rot_err),
            best_index=best_index,
        )

    def solve(
        self,
        target_xforms: Any,
        *,
        qpos: ek.EkArray | None = None,
        env_ids: Iterable[int] | None = None,
        max_iters: int | None = None,
        position_tol: float | None = None,
        rotation_tol: float | None = None,
        position_weight: float | None = None,
        rotation_weight: float | None = None,
        damping: float | None = None,
        max_step_norm: float | None = None,
    ) -> IKResult:
        """Solve steady-state 6-DoF IK for native ek.mat44/ek.transform targets."""
        self._require_valid_generation()
        q_seed = self._resolve_seed_qpos(qpos=qpos, env_ids=env_ids)
        batch_size = int(q_seed.shape[0])
        ee_count = len(self._ee_link_indices)
        xform_rows = _normalize_batch_xforms(target_xforms, batch_size=batch_size, ee_count=ee_count)

        positions: list[list[ek.vec3]] = []
        directions: list[list[ek.vec3]] = []
        ups: list[list[ek.vec3]] = []
        for row in xform_rows:
            row_p: list[ek.vec3] = []
            row_d: list[ek.vec3] = []
            row_u: list[ek.vec3] = []
            for mat in row:
                pos, direction, up = _extract_target_frame(mat)
                row_p.append(pos)
                row_d.append(direction)
                row_u.append(up)
            positions.append(row_p)
            directions.append(row_d)
            ups.append(row_u)

        resolved_iters = self._max_iters if max_iters is None else _validate_positive_int("max_iters", max_iters)
        resolved_pos_tol = (
            self._position_tol if position_tol is None else _validate_positive_finite("position_tol", position_tol)
        )
        resolved_rot_tol = (
            self._rotation_tol if rotation_tol is None else _validate_positive_finite("rotation_tol", rotation_tol)
        )
        resolved_pos_w = (
            self._position_weight
            if position_weight is None
            else _validate_nonnegative_finite("position_weight", position_weight)
        )
        resolved_rot_w = (
            self._rotation_weight
            if rotation_weight is None
            else _validate_nonnegative_finite("rotation_weight", rotation_weight)
        )
        if resolved_pos_w + resolved_rot_w <= 0.0:
            raise ValueError("position_weight and rotation_weight cannot both be zero")
        resolved_damping = self._damping if damping is None else _validate_positive_finite("damping", damping)
        resolved_step_norm = (
            self._max_step_norm
            if max_step_norm is None
            else _validate_positive_finite("max_step_norm", max_step_norm)
        )

        return self._run_batch_solve(
            q_seed=q_seed,
            target_positions=positions,
            target_directions=directions,
            target_ups=ups,
            local_dir_dev=self._default_local_dir_dev,
            local_up_dev=self._default_local_up_dev,
            max_iters=resolved_iters,
            position_tol=resolved_pos_tol,
            rotation_tol=resolved_rot_tol,
            position_weight=resolved_pos_w,
            rotation_weight=resolved_rot_w,
            damping=resolved_damping,
            max_step_norm=resolved_step_norm,
        )

    def solve_batch(
        self,
        candidates: Sequence[Any],
        *,
        qpos: ek.EkArray | None = None,
        env_id: int = 0,
        max_iters: int | None = None,
    ) -> IKResult:
        """Evaluate rigid pose candidates in parallel from one environment state and report best_index.

        Args:
            candidates: Non-empty sequence of ``C`` candidate pose groups. Each entry holds
                ``ee_count`` rigid ``ek.mat44`` / ``ek.transform`` transforms (or a single
                transform when this solver is bound to one end-effector), with positions in [m].
            qpos: Optional single-environment seed shaped ``(1, nq)`` or ``(nq,)`` in [rad] / [m].
                When ``None``, reads ``robot.get_qpos(env_ids=(env_id,))``.
            env_id: External environment ID used when ``qpos`` is ``None``.
            max_iters: Optional positive override for the iteration cap.

        Returns:
            ``IKResult`` with batch dimension ``C`` and ``best_index`` selecting the lowest-cost
            converged candidate, or ``None`` if no candidate converged.

        Raises:
            TypeError: If ``candidates`` is not a sequence or ``env_id`` is not an integer.
            ValueError: If ``candidates`` is empty, candidate widths mismatch ``ee_links``,
                or ``qpos`` does not contain exactly one seed row.
        """
        self._require_valid_generation()
        if isinstance(candidates, (str, bytes, bytearray)) or not isinstance(candidates, Sequence):
            raise TypeError("candidates must be a non-empty sequence of pose groups")
        candidate_list = tuple(candidates)
        if not candidate_list:
            raise ValueError("candidates must not be empty")
        if isinstance(env_id, bool) or not isinstance(env_id, int):
            raise TypeError("env_id must be an int")

        if qpos is None:
            single_q = self._robot.get_qpos(env_ids=(env_id,)).refresh()
        else:
            single_q = self._resolve_seed_qpos(qpos=qpos, env_ids=None)
            if int(single_q.shape[0]) != 1:
                raise ValueError(f"solve_batch expects a single seed row, got {single_q.shape[0]}")

        seed_row = single_q.to_list()[0]
        candidate_count = len(candidate_list)
        q_tiled = ek.array([seed_row for _ in range(candidate_count)], dtype=ek.float32, device=self._device)

        ee_count = len(self._ee_link_indices)
        pos_rows: list[list[ek.vec3]] = []
        dir_rows: list[list[ek.vec3]] = []
        up_rows: list[list[ek.vec3]] = []
        for idx, candidate in enumerate(candidate_list):
            if _is_single_xform(candidate):
                if ee_count != 1:
                    raise ValueError(f"candidates[{idx}] requires {ee_count} end-effector xforms")
                raw_mats = (_coerce_rigid_mat44(candidate, f"candidates[{idx}]", allow_flat16=True),)
            else:
                if isinstance(candidate, (str, bytes, bytearray)) or not isinstance(candidate, Sequence):
                    raise TypeError(f"candidates[{idx}] must be an xform or sequence of {ee_count} xforms")
                if len(candidate) != ee_count:
                    raise ValueError(f"candidates[{idx}] expected {ee_count} xforms, got {len(candidate)}")
                raw_mats = tuple(
                    _coerce_rigid_mat44(item, f"candidates[{idx}][{e}]", allow_flat16=True)
                    for e, item in enumerate(candidate)
                )
            row_p: list[ek.vec3] = []
            row_d: list[ek.vec3] = []
            row_u: list[ek.vec3] = []
            for mat in raw_mats:
                pos, direction, up = _extract_target_frame(mat)
                row_p.append(pos)
                row_d.append(direction)
                row_u.append(up)
            pos_rows.append(row_p)
            dir_rows.append(row_d)
            up_rows.append(row_u)

        resolved_iters = self._max_iters if max_iters is None else _validate_positive_int("max_iters", max_iters)
        return self._run_batch_solve(
            q_seed=q_tiled,
            target_positions=pos_rows,
            target_directions=dir_rows,
            target_ups=up_rows,
            local_dir_dev=self._default_local_dir_dev,
            local_up_dev=self._default_local_up_dev,
            max_iters=resolved_iters,
            position_tol=self._position_tol,
            rotation_tol=self._rotation_tol,
            position_weight=self._position_weight,
            rotation_weight=self._rotation_weight,
            damping=self._damping,
            max_step_norm=self._max_step_norm,
        )

    def _prepare_local_axes(
        self,
        local_directions: Sequence[ek.vec3] | None,
        local_ups: Sequence[ek.vec3] | None,
    ) -> tuple[ek.EkArray, ek.EkArray]:
        if local_directions is None and local_ups is None:
            return self._default_local_dir_dev, self._default_local_up_dev
        ee_count = len(self._ee_link_indices)
        raw_dirs = _normalize_ee_vectors(
            local_directions,
            ee_count=ee_count,
            default=ek.vec3(0.0, 0.0, 1.0),
            name="local_directions",
        )
        raw_ups = _normalize_ee_vectors(
            local_ups,
            ee_count=ee_count,
            default=ek.vec3(0.0, 1.0, 0.0),
            name="local_ups",
        )
        norm_dirs: list[ek.vec3] = []
        norm_ups: list[ek.vec3] = []
        for idx, (d_vec, u_vec) in enumerate(zip(raw_dirs, raw_ups, strict=True)):
            d_norm, u_norm = _orthonormal_frame_pair(d_vec, u_vec, f"local_axes[{idx}]")
            norm_dirs.append(d_norm)
            norm_ups.append(u_norm)
        return (
            ek.array(norm_dirs, dtype=ek.vec3, device=self._device),
            ek.array(norm_ups, dtype=ek.vec3, device=self._device),
        )

    def solve_direction_up(
        self,
        positions: Any,
        directions: Any,
        ups: Any,
        *,
        local_directions: Sequence[ek.vec3] | None = None,
        local_ups: Sequence[ek.vec3] | None = None,
        qpos: ek.EkArray | None = None,
        env_ids: Iterable[int] | None = None,
        max_iters: int | None = None,
        position_tol: float | None = None,
        rotation_tol: float | None = None,
    ) -> IKResult:
        """Solve batched Direction-Up IK across selected environments."""
        self._require_valid_generation()
        q_seed = self._resolve_seed_qpos(qpos=qpos, env_ids=env_ids)
        batch_size = int(q_seed.shape[0])
        ee_count = len(self._ee_link_indices)

        pos_rows = _normalize_batch_vectors(positions, batch_size=batch_size, ee_count=ee_count, name="positions")
        dir_rows = _normalize_batch_vectors(directions, batch_size=batch_size, ee_count=ee_count, name="directions")
        up_rows = _normalize_batch_vectors(ups, batch_size=batch_size, ee_count=ee_count, name="ups")

        norm_dirs: list[list[ek.vec3]] = []
        norm_ups: list[list[ek.vec3]] = []
        for b in range(batch_size):
            row_d: list[ek.vec3] = []
            row_u: list[ek.vec3] = []
            for e in range(ee_count):
                d_norm, u_norm = _orthonormal_frame_pair(dir_rows[b][e], up_rows[b][e], f"target[{b}][{e}]")
                row_d.append(d_norm)
                row_u.append(u_norm)
            norm_dirs.append(row_d)
            norm_ups.append(row_u)

        local_dir_dev, local_up_dev = self._prepare_local_axes(local_directions, local_ups)
        resolved_iters = self._max_iters if max_iters is None else _validate_positive_int("max_iters", max_iters)
        resolved_pos_tol = (
            self._position_tol if position_tol is None else _validate_positive_finite("position_tol", position_tol)
        )
        resolved_rot_tol = (
            self._rotation_tol if rotation_tol is None else _validate_positive_finite("rotation_tol", rotation_tol)
        )

        return self._run_batch_solve(
            q_seed=q_seed,
            target_positions=pos_rows,
            target_directions=norm_dirs,
            target_ups=norm_ups,
            local_dir_dev=local_dir_dev,
            local_up_dev=local_up_dev,
            max_iters=resolved_iters,
            position_tol=resolved_pos_tol,
            rotation_tol=resolved_rot_tol,
            position_weight=self._position_weight,
            rotation_weight=self._rotation_weight,
            damping=self._damping,
            max_step_norm=self._max_step_norm,
        )

    def solve_direction_up_batch(
        self,
        candidates: Sequence[tuple[Any, Any, Any]],
        *,
        local_directions: Sequence[ek.vec3] | None = None,
        local_ups: Sequence[ek.vec3] | None = None,
        qpos: ek.EkArray | None = None,
        env_id: int = 0,
        max_iters: int | None = None,
    ) -> IKResult:
        """Evaluate C grasp or pose candidates in parallel from one env state and report best_index."""
        self._require_valid_generation()
        if isinstance(candidates, (str, bytes, bytearray)) or not isinstance(candidates, Sequence):
            raise TypeError("candidates must be a non-empty sequence of (positions, directions, ups) tuples")
        candidate_list = tuple(candidates)
        if not candidate_list:
            raise ValueError("candidates must not be empty")
        if isinstance(env_id, bool) or not isinstance(env_id, int):
            raise TypeError("env_id must be an int")

        if qpos is None:
            single_q = self._robot.get_qpos(env_ids=(env_id,)).refresh()
        else:
            single_q = self._resolve_seed_qpos(qpos=qpos, env_ids=None)
            if int(single_q.shape[0]) != 1:
                raise ValueError(f"solve_direction_up_batch expects a single seed row, got {single_q.shape[0]}")

        seed_row = single_q.to_list()[0]
        candidate_count = len(candidate_list)
        q_tiled = ek.array([seed_row for _ in range(candidate_count)], dtype=ek.float32, device=self._device)

        ee_count = len(self._ee_link_indices)
        pos_rows: list[list[ek.vec3]] = []
        dir_rows: list[list[ek.vec3]] = []
        up_rows: list[list[ek.vec3]] = []
        for idx, candidate in enumerate(candidate_list):
            if not isinstance(candidate, Sequence) or len(candidate) != 3:
                raise ValueError(f"candidates[{idx}] must be a (positions, directions, ups) 3-tuple")
            c_pos = _normalize_candidate_vec_row(candidate[0], ee_count=ee_count, name=f"candidates[{idx}].positions")
            c_dir = _normalize_candidate_vec_row(candidate[1], ee_count=ee_count, name=f"candidates[{idx}].directions")
            c_up = _normalize_candidate_vec_row(candidate[2], ee_count=ee_count, name=f"candidates[{idx}].ups")
            row_d: list[ek.vec3] = []
            row_u: list[ek.vec3] = []
            for e in range(ee_count):
                d_norm, u_norm = _orthonormal_frame_pair(c_dir[e], c_up[e], f"candidates[{idx}][{e}]")
                row_d.append(d_norm)
                row_u.append(u_norm)
            pos_rows.append(c_pos)
            dir_rows.append(row_d)
            up_rows.append(row_u)

        local_dir_dev, local_up_dev = self._prepare_local_axes(local_directions, local_ups)
        resolved_iters = self._max_iters if max_iters is None else _validate_positive_int("max_iters", max_iters)
        return self._run_batch_solve(
            q_seed=q_tiled,
            target_positions=pos_rows,
            target_directions=dir_rows,
            target_ups=up_rows,
            local_dir_dev=local_dir_dev,
            local_up_dev=local_up_dev,
            max_iters=resolved_iters,
            position_tol=self._position_tol,
            rotation_tol=self._rotation_tol,
            position_weight=self._position_weight,
            rotation_weight=self._rotation_weight,
            damping=self._damping,
            max_step_norm=self._max_step_norm,
        )

    def _resolve_active_velocity_limits(
        self,
        velocity_limits: float | Sequence[float] | None,
        velocity_scale: float,
    ) -> tuple[float, ...]:
        scale = _validate_positive_finite("velocity_scale", velocity_scale)
        active_count = len(self._active_dof_indices)
        if velocity_limits is None:
            raw = [self._model.q_velocity_limit[dof] for dof in self._active_dof_indices]
        elif isinstance(velocity_limits, (int, float)) and not isinstance(velocity_limits, bool):
            raw = [float(velocity_limits)] * active_count
        elif isinstance(velocity_limits, Sequence) and not isinstance(velocity_limits, (str, bytes, bytearray)):
            if len(velocity_limits) != active_count:
                raise ValueError(
                    f"velocity_limits length {len(velocity_limits)} must match active joint count {active_count}"
                )
            raw = [float(v) if not isinstance(v, bool) else math.nan for v in velocity_limits]
        else:
            raise TypeError("velocity_limits must be a positive float, sequence of floats, or None")

        effective: list[float] = []
        for idx, value in enumerate(raw):
            if not isfinite(value) or value <= 0.0:
                dof = self._active_dof_indices[idx]
                raise ValueError(
                    f"active DOF {dof} lacks a finite positive velocity_limit; "
                    "configure robot.set_joint_properties(..., velocity_limit=...) or pass velocity_limits"
                )
            effective.append(value * scale)
        return tuple(effective)

    def plan_trajectory(
        self,
        waypoints: Sequence[Any],
        *,
        qpos: ek.EkArray | None = None,
        env_ids: Iterable[int] | None = None,
        velocity_limits: float | Sequence[float] | None = None,
        max_linear_step: float = 0.02,
        max_angular_step: float = 0.15,
        velocity_scale: float = 1.0,
        easing: Literal["linear", "cubic", "quintic"] = "cubic",
        max_iters: int | None = None,
    ) -> JointTrajectory:
        """Plan a rate-limited, warm-start-chained JointTrajectory over Cartesian waypoints."""
        self._require_valid_generation()
        if easing not in _EASING_PEAK_SLOPE:
            raise ValueError(f"easing must be linear, cubic or quintic, got {easing!r}")
        lin_step = _validate_positive_finite("max_linear_step", max_linear_step)
        ang_step = _validate_positive_finite("max_angular_step", max_angular_step)
        v_eff = self._resolve_active_velocity_limits(velocity_limits, velocity_scale)
        dense_xforms = _subdivide_se3_waypoints(
            waypoints,
            ee_count=len(self._ee_link_indices),
            max_linear_step=lin_step,
            max_angular_step=ang_step,
        )

        cur_q = self._resolve_seed_qpos(qpos=qpos, env_ids=env_ids)
        batch_size = int(cur_q.shape[0])
        nu = len(self._model.actuated_joint_paths)
        all_success = [1] * batch_size
        knot_q_by_env: list[list[list[float]]] = [[] for _ in range(batch_size)]
        knot_act_by_env: list[list[list[float]]] = [[] for _ in range(batch_size)]

        for knot_xform in dense_xforms:
            target = knot_xform[0] if len(self._ee_link_indices) == 1 else knot_xform
            res = self.solve(target, qpos=cur_q, max_iters=max_iters)
            cur_q = res.joint_positions
            q_rows = res.joint_positions.to_list()
            ok_rows = res.success.to_list()
            act_rows = res.actuated_positions.to_list() if res.actuated_positions is not None else None
            for b in range(batch_size):
                knot_q_by_env[b].append(q_rows[b])
                if act_rows is not None:
                    knot_act_by_env[b].append(act_rows[b])
                if int(ok_rows[b]) == 0:
                    all_success[b] = 0

        knot_times = _compute_rate_limited_times(
            knot_q_by_env,
            self._active_dof_indices,
            v_eff,
            easing=easing,
        )
        knot_qpos_dev = ek.array(knot_q_by_env, dtype=ek.float32, device=self._device)
        knot_act_dev = ek.array(knot_act_by_env, dtype=ek.float32, device=self._device) if nu > 0 else None
        success_dev = ek.array(all_success, dtype=ek.int32, device=self._device)
        return JointTrajectory(
            times=knot_times,
            knot_qpos=knot_qpos_dev,
            knot_actuated=knot_act_dev,
            success=success_dev,
            easing=easing,
        )

    def close(self) -> None:
        """Deterministically release device workspace buffers and topology arrays."""
        if self._closed:
            return
        self._workspaces.clear()
        self._closed = True


__all__ = ["IKSolver", "KinematicModel"]
