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

"""Sample eased Cartesian trajectories at a specified point on a grasped tool."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
import math
from math import isfinite
from typing import Literal

import ektro as ek
from scipy.spatial.transform import Rotation

from lambdasim.kinematics.kernels import joint_traj_sample_kernel

__all__ = ["JointTrajectory", "PoseTrajectory", "ToolPath", "ToolPose", "Waypoint"]

_HOMOGENEOUS_ATOL = 1.0e-5
_ORTHONORMAL_ATOL = 1.0e-4
_EASING_PEAK_SLOPE: dict[str, float] = {
    "linear": 1.0,
    "cubic": 1.5,
    "quintic": 1.875,
}


def _vector(values, count, name):
    values = tuple(float(x) for x in values)
    if len(values) != count or not all(map(isfinite, values)):
        raise ValueError(f"{name} requires {count} finite components")
    return values


@dataclass(frozen=True, slots=True)
class ToolPose:
    """TCP position in world metres and world orientation of the wrist."""

    position: tuple[float, float, float]
    """World TCP position [m]."""
    rotation: Rotation
    """World orientation of the wrist link."""

    def __post_init__(self):
        object.__setattr__(self, "position", _vector(self.position, 3, "position"))
        if (
            not isinstance(self.rotation, Rotation)
            or not self.rotation.single
            or not all(map(isfinite, self.rotation.as_quat()))
        ):
            raise ValueError("ToolPose requires a single finite rotation")


@dataclass(frozen=True, slots=True)
class Waypoint:
    """Specify a time, reference-point position [m], finger travel [m] and tool orientation."""

    time: float
    """Absolute path time, in a consistent unit such as ticks or seconds."""
    position: tuple[float, float, float]
    """World position of the tool reference point [m]."""
    aperture: float
    """Travel of each jaw [m], half the symmetric opening."""
    rotation: Rotation | Sequence = field(default_factory=Rotation.identity)
    """Single rotation, 3x3 matrix, or explicit angles for the path's Euler axes."""

    def __post_init__(self):
        if not isfinite(self.time) or not isfinite(self.aperture) or self.aperture < 0:
            raise ValueError("waypoint time and aperture must be finite; aperture must be nonnegative")
        object.__setattr__(self, "position", _vector(self.position, 3, "position"))


class ToolPath:
    """Interpolate a moving reference point and recover a wrist pose about that point."""

    def __init__(
        self,
        waypoints: Sequence[Waypoint],
        *,
        reference=(0.0, 0.0, 0.0),
        wrist_rotation: Rotation | None = None,
        easing: Literal["linear", "cubic", "quintic"] = "cubic",
        euler_axes: str | None = None,
        degrees: bool = False,
    ) -> None:
        """Compile a path from time-ordered points.

        Args:
            waypoints: At least two points, with strictly increasing times [s] or ticks.
            reference: Vector from TCP to reference point [m], in tool coordinates.
            wrist_rotation: Wrist orientation relative to the tool; defaults to identity.
            easing: Constant-rate interpolation, or cubic or quintic smoothstep on each segment.
            euler_axes: Interpolate authored (unwrapped) Euler channels in this SciPy axis
                sequence. Without axes, rotations and matrices follow the shortest arc.
            degrees: Units for explicit Euler angles; defaults to radians.
        """
        self._points = tuple(waypoints)
        self._times = tuple(p.time for p in self._points)
        if len(self._times) < 2 or any(a >= b for a, b in pairwise(self._times)):
            raise ValueError("ToolPath requires two or more strictly increasing waypoint times")
        if easing not in ("linear", "cubic", "quintic"):
            raise ValueError("easing must be linear, cubic or quintic")
        self._easing = easing
        self._reference = _vector(reference, 3, "reference")
        self._wrist = Rotation.identity() if wrist_rotation is None else wrist_rotation
        if not isinstance(self._wrist, Rotation) or not self._wrist.single:
            raise ValueError("wrist_rotation must be a single rotation")
        self._axes = euler_axes
        self._degrees = degrees
        if euler_axes is not None:
            self._angles = tuple(_vector(p.rotation, len(euler_axes), "Euler angles") for p in self._points)
            self._euler(self._angles[0])
        else:
            self._rotations = tuple(
                p.rotation if isinstance(p.rotation, Rotation) else Rotation.from_matrix(p.rotation)
                for p in self._points
            )
            if not all(r.single and all(map(isfinite, r.as_quat())) for r in self._rotations):
                raise ValueError("each waypoint requires a single finite rotation")
            self._arcs = tuple((a.inv() * b).as_rotvec() for a, b in pairwise(self._rotations))

    def _euler(self, angles):
        return Rotation.from_euler(self._axes, angles[0] if len(angles) == 1 else angles, degrees=self._degrees)

    def sample(self, t: float) -> tuple[ToolPose, float]:
        """Return the wrist pose and aperture, holding endpoints outside the path interval."""
        if not isfinite(t):
            raise ValueError("sample time must be finite")
        i = min(max(0, bisect_right(self._times, t) - 1), len(self._times) - 2)
        a, b = self._points[i : i + 2]
        u = min(1.0, max(0.0, (t - a.time) / (b.time - a.time)))
        w = u
        if self._easing == "cubic":
            w = u * u * (3 - 2 * u)
        elif self._easing == "quintic":
            w = u**3 * (10 + u * (-15 + 6 * u))

        def lerp(x, y):
            return x + w * (y - x)

        if self._axes is not None:
            rotation = self._euler(tuple(map(lerp, self._angles[i], self._angles[i + 1])))
        else:
            rotation = self._rotations[i] * Rotation.from_rotvec(w * self._arcs[i])
        offset = rotation.apply(self._reference)
        position = tuple(lerp(x, y) - d for x, y, d in zip(a.position, b.position, offset, strict=True))
        return ToolPose(position, rotation * self._wrist), lerp(a.aperture, b.aperture)


def _eval_easing(
    u: float,
    easing: str,
) -> float:
    clamped = min(1.0, max(0.0, u))
    if easing == "linear":
        return clamped
    if easing == "cubic":
        return clamped * clamped * (3.0 - 2.0 * clamped)
    if easing == "quintic":
        return clamped * clamped * clamped * (10.0 + clamped * (-15.0 + 6.0 * clamped))
    raise ValueError(f"easing must be linear, cubic or quintic, got {easing!r}")


def _segment_and_weight(
    times: tuple[float, ...],
    time: float,
    easing: str,
) -> tuple[int, float]:
    if isinstance(time, bool) or not isinstance(time, (int, float)) or not isfinite(float(time)):
        raise ValueError("sample time must be a finite scalar")
    t = float(time)
    if t <= times[0]:
        return 0, 0.0
    if t >= times[-1]:
        return len(times) - 2, 1.0
    seg = min(max(0, bisect_right(times, t) - 1), len(times) - 2)
    u = (t - times[seg]) / (times[seg + 1] - times[seg])
    return seg, _eval_easing(u, easing)


def _mat44_from_pos_quat(
    position: ek.vec3,
    rotation: ek.quat,
) -> ek.mat44:
    rot = ek.math.quat_to_matrix(ek.math.normalize(rotation))
    return ek.mat44(
        [
            [float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), float(position[0])],
            [float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), float(position[1])],
            [float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), float(position[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _mat44_to_rot_quat(
    matrix: ek.mat44,
) -> ek.quat:
    rot = ek.mat33([[float(matrix[row, col]) for col in range(3)] for row in range(3)])
    return ek.math.normalize(ek.math.quat_from_matrix(rot))


def _coerce_rigid_mat44(
    value: object,
    name: str,
    *,
    allow_flat16: bool = False,
) -> ek.mat44:
    if isinstance(value, ek.transform):
        position = value.p
        quat = value.q
        comps = (
            float(position[0]),
            float(position[1]),
            float(position[2]),
            float(quat[0]),
            float(quat[1]),
            float(quat[2]),
            float(quat[3]),
        )
        if not all(isfinite(c) for c in comps):
            raise ValueError(f"{name} transform must contain finite values")
        q_len = math.sqrt(comps[3] ** 2 + comps[4] ** 2 + comps[5] ** 2 + comps[6] ** 2)
        if q_len <= 1.0e-12:
            raise ValueError(f"{name} transform quaternion must be non-zero")
        return _mat44_from_pos_quat(
            ek.vec3(comps[0], comps[1], comps[2]),
            ek.quat(comps[3], comps[4], comps[5], comps[6]),
        )
    if isinstance(value, ek.mat44):
        rows = value.to_list()
    elif (
        allow_flat16
        and isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 16
        and all(not isinstance(item, bool) and isinstance(item, (int, float)) for item in value)
    ):
        flat = [float(item) for item in value]
        rows = [flat[row * 4 : (row + 1) * 4] for row in range(4)]
    else:
        raise TypeError(f"{name} must be an ek.mat44 or ek.transform")

    for row in rows:
        for entry in row:
            if not isfinite(float(entry)):
                raise ValueError(f"{name} must contain finite values")
    for col in range(4):
        expected = 1.0 if col == 3 else 0.0
        if abs(float(rows[3][col]) - expected) > _HOMOGENEOUS_ATOL:
            raise ValueError(f"{name} must have homogeneous bottom row [0, 0, 0, 1]")
    axis0 = ek.vec3(float(rows[0][0]), float(rows[1][0]), float(rows[2][0]))
    axis1 = ek.vec3(float(rows[0][1]), float(rows[1][1]), float(rows[2][1]))
    axis2 = ek.vec3(float(rows[0][2]), float(rows[1][2]), float(rows[2][2]))
    for axis in (axis0, axis1, axis2):
        if abs(float(ek.math.length(axis)) - 1.0) > _ORTHONORMAL_ATOL:
            raise ValueError(f"{name} rotation columns must have unit length")
    if (
        abs(float(ek.math.dot(axis0, axis1))) > _ORTHONORMAL_ATOL
        or abs(float(ek.math.dot(axis0, axis2))) > _ORTHONORMAL_ATOL
        or abs(float(ek.math.dot(axis1, axis2))) > _ORTHONORMAL_ATOL
    ):
        raise ValueError(f"{name} rotation must be orthonormal")
    if float(ek.math.length(ek.math.cross(axis0, axis1) - axis2)) > _ORTHONORMAL_ATOL:
        raise ValueError(f"{name} rotation must be a proper right-handed rotation")
    return ek.mat44([[float(v) for v in row] for row in rows])


def _interpolate_rigid_mat44(
    left: ek.mat44,
    right: ek.mat44,
    weight: float,
) -> ek.mat44:
    p0 = ek.vec3(float(left[0, 3]), float(left[1, 3]), float(left[2, 3]))
    p1 = ek.vec3(float(right[0, 3]), float(right[1, 3]), float(right[2, 3]))
    pos = p0 * (1.0 - weight) + p1 * weight
    q0 = _mat44_to_rot_quat(left)
    q1 = _mat44_to_rot_quat(right)
    dot = float(q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3])
    if dot < 0.0:
        q1 = ek.quat(-float(q1[0]), -float(q1[1]), -float(q1[2]), -float(q1[3]))
    quat = ek.math.normalize(ek.math.quat_slerp(q0, q1, float(weight)))
    return _mat44_from_pos_quat(pos, quat)


def _rotation_angle_between(
    left: ek.mat44,
    right: ek.mat44,
) -> float:
    q0 = _mat44_to_rot_quat(left)
    q1 = _mat44_to_rot_quat(right)
    ax, ay, az, aw = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
    bx, by, bz, bw = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    rx = aw * bx - ax * bw - ay * bz + az * by
    ry = aw * by + ax * bz - ay * bw - az * bx
    rz = aw * bz - ax * by + ay * bx - az * bw
    rw = aw * bw + ax * bx + ay * by + az * bz
    return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), abs(rw))


class PoseTrajectory:
    """Time-parameterized rigid SE(3) pose trajectory using pure Ektro math."""

    def __init__(
        self,
        *,
        times: Sequence[float],
        xforms: Sequence[ek.mat44 | ek.transform],
        easing: Literal["linear", "cubic", "quintic"] = "cubic",
    ) -> None:
        """Build a rigid pose trajectory from strictly increasing timestamps."""
        if easing not in _EASING_PEAK_SLOPE:
            raise ValueError(f"easing must be linear, cubic or quintic, got {easing!r}")
        raw_times = tuple(times)
        if len(raw_times) < 2:
            raise ValueError("PoseTrajectory requires at least two keyframes")
        parsed_times: list[float] = []
        for idx, value in enumerate(raw_times):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"times[{idx}] must be a finite scalar")
            parsed_times.append(float(value))
        if any(a >= b for a, b in pairwise(parsed_times)):
            raise ValueError("times must be strictly increasing")
        raw_xforms = tuple(xforms)
        if len(raw_xforms) != len(parsed_times):
            raise ValueError(f"xforms length {len(raw_xforms)} must match times length {len(parsed_times)}")
        normalized = tuple(
            _coerce_rigid_mat44(item, f"xforms[{idx}]", allow_flat16=True)
            for idx, item in enumerate(raw_xforms)
        )
        self._times = tuple(parsed_times)
        self._xforms = normalized
        self._easing = easing

    @property
    def start_time(self) -> float:
        """Timestamp of the first keyframe [s]."""
        return self._times[0]

    @property
    def end_time(self) -> float:
        """Timestamp of the last keyframe [s]."""
        return self._times[-1]

    @property
    def duration(self) -> float:
        """Total duration ``end_time - start_time`` [s]."""
        return self._times[-1] - self._times[0]

    @property
    def times(self) -> tuple[float, ...]:
        """Immutable keyframe timestamps [s]."""
        return self._times

    @property
    def xforms(self) -> tuple[ek.mat44, ...]:
        """Immutable normalized rigid keyframe matrices."""
        return tuple(ek.mat44(item.to_list()) for item in self._xforms)

    def sample(
        self,
        time: float,
    ) -> ek.mat44:
        """Interpolate the rigid pose at ``time`` [s] via lerp and shortest-arc SLERP."""
        seg, weight = _segment_and_weight(self._times, time, self._easing)
        if weight <= 0.0:
            return ek.mat44(self._xforms[seg].to_list())
        if weight >= 1.0:
            return ek.mat44(self._xforms[seg + 1].to_list())
        return _interpolate_rigid_mat44(self._xforms[seg], self._xforms[seg + 1], weight)


class JointTrajectory:
    """Immutable rate-limited joint-space trajectory sampled on device without runtime IK."""

    def __init__(
        self,
        *,
        times: Sequence[float],
        knot_qpos: ek.EkArray,
        knot_actuated: ek.EkArray | None,
        success: ek.EkArray,
        easing: Literal["linear", "cubic", "quintic"] = "cubic",
    ) -> None:
        """Initialize an immutable joint-space trajectory from pre-solved device knots."""
        if easing not in _EASING_PEAK_SLOPE:
            raise ValueError(f"easing must be linear, cubic or quintic, got {easing!r}")
        raw_times = tuple(times)
        if len(raw_times) < 2:
            raise ValueError("JointTrajectory requires at least two knot timestamps")
        parsed_times: list[float] = []
        for idx, value in enumerate(raw_times):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"times[{idx}] must be a finite scalar")
            parsed_times.append(float(value))
        if any(a >= b for a, b in pairwise(parsed_times)):
            raise ValueError("times must be strictly increasing")
        if not isinstance(knot_qpos, ek.EkArray):
            raise TypeError("knot_qpos must be an ek.EkArray")
        if len(knot_qpos.shape) != 3 or knot_qpos.dtype != ek.float32:
            raise ValueError("knot_qpos must be a float32 array shaped (B, K, nq)")
        batch_size, knot_count, _ = (int(dim) for dim in knot_qpos.shape)
        if batch_size <= 0 or knot_count != len(parsed_times):
            raise ValueError("knot_qpos shape must match (B >= 1, len(times), nq)")
        device = str(knot_qpos.device)
        if knot_actuated is not None:
            if not isinstance(knot_actuated, ek.EkArray):
                raise TypeError("knot_actuated must be an ek.EkArray or None")
            if (
                len(knot_actuated.shape) != 3
                or knot_actuated.dtype != ek.float32
                or int(knot_actuated.shape[0]) != batch_size
                or int(knot_actuated.shape[1]) != knot_count
                or str(knot_actuated.device) != device
            ):
                raise ValueError("knot_actuated must be a float32 array shaped (B, K, nu) on the same device")
        if not isinstance(success, ek.EkArray):
            raise TypeError("success must be an ek.EkArray")
        if tuple(int(dim) for dim in success.shape) != (batch_size,) or str(success.device) != device:
            raise ValueError("success must be shaped (B,) on the same device as knot_qpos")
        self._times = tuple(parsed_times)
        self._easing = easing
        self._device = device
        self._batch_size = batch_size
        self._knot_qpos = knot_qpos
        self._knot_actuated = knot_actuated
        self._success = success
        self._all_succeeded = all(int(flag) != 0 for flag in success.to_list())

    @property
    def times(self) -> tuple[float, ...]:
        """Strictly increasing knot timestamps [s]."""
        return self._times

    @property
    def duration(self) -> float:
        """Total planned reachable duration [s]."""
        return self._times[-1] - self._times[0]

    @property
    def device(self) -> str:
        """Device holding trajectory knot buffers."""
        return self._device

    @property
    def batch_size(self) -> int:
        """Number of batch rows (environments)."""
        return self._batch_size

    @property
    def success(self) -> ek.EkArray:
        """Per-row int32 convergence mask across all planned knots."""
        return self._success

    @property
    def all_succeeded(self) -> bool:
        """Whether every batch row converged at every planned knot."""
        return self._all_succeeded

    @property
    def knot_qpos(self) -> ek.EkArray:
        """Planned generalized coordinates shaped (B, K, nq)."""
        return self._knot_qpos

    @property
    def knot_actuated(self) -> ek.EkArray | None:
        """Planned actuated joint targets shaped (B, K, nu), or None when unactuated."""
        return self._knot_actuated

    def sample_qpos(
        self,
        time: float,
    ) -> ek.EkArray:
        """Sample generalized coordinates [B, nq] at ``time`` [s] on ``self.device``."""
        seg, weight = _segment_and_weight(self._times, time, self._easing)
        dof_count = int(self._knot_qpos.shape[2])
        out = ek.zeros((self._batch_size, dof_count), dtype=ek.float32, device=self._device)
        if dof_count > 0:
            ek.launch(
                joint_traj_sample_kernel,
                dim=(self._batch_size, dof_count),
                args=[self._knot_qpos, seg, float(weight), out],
                device=self._device,
            )
        return out

    def sample_targets(
        self,
        time: float,
    ) -> ek.EkArray:
        """Sample actuated joint targets [B, nu] at ``time`` [s] for ``robot.set_joint_targets``."""
        if self._knot_actuated is None or int(self._knot_actuated.shape[2]) == 0:
            raise RuntimeError("JointTrajectory has no actuated joints to sample")
        seg, weight = _segment_and_weight(self._times, time, self._easing)
        act_count = int(self._knot_actuated.shape[2])
        out = ek.zeros((self._batch_size, act_count), dtype=ek.float32, device=self._device)
        ek.launch(
            joint_traj_sample_kernel,
            dim=(self._batch_size, act_count),
            args=[self._knot_actuated, seg, float(weight), out],
            device=self._device,
        )
        return out
