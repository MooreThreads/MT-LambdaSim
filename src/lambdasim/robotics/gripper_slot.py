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

"""Immutable GripperSlot value object with ektro rigid-frame math and JSON serialization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isfinite
from typing import Any

import ektro as ek

_DEG_TO_RAD = 3.141592653589793 / 180.0
_AXIS_TOL = 1.0e-5
_RIGID_TOL = 1.0e-4
_UNSET = object()
_REQUIRED_KEYS = frozenset(
    {
        "center",
        "forward",
        "span_axis",
        "up_range",
        "slot_input_angle",
        "LR",
    },
)
_ALL_KEYS = _REQUIRED_KEYS | {"GroupName"}


def _require_finite_scalar(
    value: Any,
    *,
    label: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    scalar = float(value)
    if not isfinite(scalar):
        raise ValueError(f"{label} must be finite")
    return scalar


def _require_up_range(
    value: Any,
) -> float:
    scalar = _require_finite_scalar(value, label="up_range")
    if scalar <= 0.0:
        raise ValueError("up_range must be a positive finite scalar")
    return scalar


def _require_lr(
    value: Any,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError("LR must be 0 or 1")
    return value


def _require_group_name(
    value: Any,
) -> str:
    if not isinstance(value, str):
        raise TypeError("GroupName must be a string")
    return value


def _require_vec3(
    value: Any,
    *,
    label: str,
) -> ek.vec3:
    if not isinstance(value, ek.vec3):
        raise TypeError(f"{label} must be an ek.vec3")
    coords = (float(value[0]), float(value[1]), float(value[2]))
    if not all(isfinite(item) for item in coords):
        raise ValueError(f"{label} must contain finite coordinates")
    return ek.vec3(coords[0], coords[1], coords[2])


def _require_vec3_list(
    value: Any,
    *,
    label: str,
) -> ek.vec3:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-element list")
    coords = [_require_finite_scalar(item, label=label) for item in value]
    return _require_vec3(ek.vec3(coords[0], coords[1], coords[2]), label=label)


def _require_orthonormal_axes(
    forward: ek.vec3,
    span_axis: ek.vec3,
) -> tuple[ek.vec3, ek.vec3]:
    fwd = _require_vec3(forward, label="forward")
    span = _require_vec3(span_axis, label="span_axis")
    if abs(float(ek.math.length(fwd)) - 1.0) > _AXIS_TOL:
        raise ValueError("forward must be a unit vector")
    if abs(float(ek.math.length(span)) - 1.0) > _AXIS_TOL:
        raise ValueError("span_axis must be a unit vector")
    if abs(float(ek.math.dot(fwd, span))) > _AXIS_TOL:
        raise ValueError("forward and span_axis must be orthogonal")
    return fwd, span


def _require_rigid_mat44(
    xform: ek.mat44,
    *,
    label: str,
) -> ek.mat44:
    if not isinstance(xform, ek.mat44):
        raise TypeError(f"{label} must be an ek.mat44")
    rows = xform.to_list()
    for row in rows:
        for item in row:
            if not isfinite(float(item)):
                raise ValueError(f"{label} must contain finite values")
    for col in range(4):
        expected = 1.0 if col == 3 else 0.0
        if abs(float(rows[3][col]) - expected) > _RIGID_TOL:
            raise ValueError(f"{label} must have homogeneous last row [0, 0, 0, 1]")

    columns = [
        ek.vec3(float(rows[0][col]), float(rows[1][col]), float(rows[2][col]))
        for col in range(3)
    ]
    for column in columns:
        if abs(float(ek.math.length(column)) - 1.0) > _RIGID_TOL:
            raise ValueError(f"{label} must be a rigid transform without scaling")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if abs(float(ek.math.dot(columns[i], columns[j]))) > _RIGID_TOL:
            raise ValueError(f"{label} must have orthogonal rotation columns")

    rotation = ek.mat33([[float(rows[r][c]) for c in range(3)] for r in range(3)])
    det = float(ek.math.determinant(rotation))
    if not isfinite(det) or abs(det - 1.0) > _RIGID_TOL:
        raise ValueError(f"{label} must be a right-handed rigid transform with det == +1")
    return ek.mat44(rows)


class GripperSlot:
    """Immutable single grasp-slot value object defined in a mount node's local frame."""

    def __init__(
        self,
        *,
        center: ek.vec3 | None = None,
        forward: ek.vec3 | None = None,
        span_axis: ek.vec3 | None = None,
        up_range: float = 2.0,
        slot_input_angle: float = 0.0,
        LR: int = 0,
        GroupName: str = "",
    ) -> None:
        """Initialize an immutable grasp slot in its mount node's local coordinate frame."""
        self._center: ek.vec3 = _require_vec3(
            ek.vec3(0.0, 0.0, 0.0) if center is None else center,
            label="center",
        )
        self._forward, self._span_axis = _require_orthonormal_axes(
            ek.vec3(0.0, 0.0, 1.0) if forward is None else forward,
            ek.vec3(1.0, 0.0, 0.0) if span_axis is None else span_axis,
        )
        self._up_range: float = _require_up_range(up_range)
        self._slot_input_angle: float = _require_finite_scalar(
            slot_input_angle,
            label="slot_input_angle",
        )
        self._lr: int = _require_lr(LR)
        self._group_name: str = _require_group_name(GroupName)

    @property
    def center(self) -> ek.vec3:
        """Return a copy of the local grasp center [m]."""
        return ek.vec3(float(self._center[0]), float(self._center[1]), float(self._center[2]))

    @property
    def forward(self) -> ek.vec3:
        """Return a copy of the local unit insertion axis."""
        return ek.vec3(float(self._forward[0]), float(self._forward[1]), float(self._forward[2]))

    @property
    def span_axis(self) -> ek.vec3:
        """Return a copy of the local unit gripper closing axis."""
        return ek.vec3(
            float(self._span_axis[0]),
            float(self._span_axis[1]),
            float(self._span_axis[2]),
        )

    @property
    def up_axis(self) -> ek.vec3:
        """Return the derived local longitudinal unit axis cross(forward, span_axis)."""
        return ek.math.normalize(ek.math.cross(self._forward, self._span_axis))

    @property
    def up_range(self) -> float:
        """Return the total longitudinal span length [m] along up_axis."""
        return self._up_range

    @property
    def slot_input_angle(self) -> float:
        """Return the total permitted approach angle range [deg]."""
        return self._slot_input_angle

    @property
    def LR(self) -> int:
        """Return the left/right hand side identifier (0 or 1)."""
        return self._lr

    @property
    def GroupName(self) -> str:
        """Return the logical grasp group name, or empty string when ungrouped."""
        return self._group_name

    def __eq__(
        self,
        other: object,
    ) -> bool:
        if not isinstance(other, GripperSlot):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return (
            "GripperSlot("
            f"center={self._center.to_list()!r}, "
            f"forward={self._forward.to_list()!r}, "
            f"span_axis={self._span_axis.to_list()!r}, "
            f"up_range={self._up_range!r}, "
            f"slot_input_angle={self._slot_input_angle!r}, "
            f"LR={self._lr!r}, "
            f"GroupName={self._group_name!r})"
        )

    def replace(
        self,
        *,
        center: Any = _UNSET,
        forward: Any = _UNSET,
        span_axis: Any = _UNSET,
        up_range: Any = _UNSET,
        slot_input_angle: Any = _UNSET,
        LR: Any = _UNSET,
        GroupName: Any = _UNSET,
    ) -> GripperSlot:
        """Return a new validated GripperSlot with selected fields replaced."""
        return GripperSlot(
            center=self._center if center is _UNSET else center,
            forward=self._forward if forward is _UNSET else forward,
            span_axis=self._span_axis if span_axis is _UNSET else span_axis,
            up_range=self._up_range if up_range is _UNSET else up_range,
            slot_input_angle=(
                self._slot_input_angle if slot_input_angle is _UNSET else slot_input_angle
            ),
            LR=self._lr if LR is _UNSET else LR,
            GroupName=self._group_name if GroupName is _UNSET else GroupName,
        )

    def with_pose(
        self,
        *,
        center: ek.vec3,
        forward: ek.vec3,
        span_axis: ek.vec3,
    ) -> GripperSlot:
        """Return a new validated GripperSlot with center, forward, and span_axis updated."""
        return GripperSlot(
            center=center,
            forward=forward,
            span_axis=span_axis,
            up_range=self._up_range,
            slot_input_angle=self._slot_input_angle,
            LR=self._lr,
            GroupName=self._group_name,
        )

    def eval_local_xform(self) -> ek.mat44:
        """Construct the local rigid transform with columns (span_axis, up_axis, forward, center)."""
        span = self._span_axis
        up = self.up_axis
        fwd = self._forward
        pos = self._center
        return ek.mat44(
            [
                [float(span[0]), float(up[0]), float(fwd[0]), float(pos[0])],
                [float(span[1]), float(up[1]), float(fwd[1]), float(pos[1])],
                [float(span[2]), float(up[2]), float(fwd[2]), float(pos[2])],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )

    def eval_world_xform(
        self,
        *,
        parent_world_xform: ek.mat44,
    ) -> ek.mat44:
        """Evaluate the rigid world transform of this grasp slot given a rigid parent transform."""
        parent = _require_rigid_mat44(parent_world_xform, label="parent_world_xform")
        return parent @ self.eval_local_xform()

    def eval_world_grasp_frame(
        self,
        *,
        input_angle_factor: float = 0.0,
        parent_world_xform: ek.mat44 | None = None,
    ) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
        """Evaluate the (up, forward, span_axis) unit basis after approach-angle rotation."""
        factor = _require_finite_scalar(input_angle_factor, label="input_angle_factor")
        forward_axis = self._forward
        up_axis = self.up_axis
        span_axis = self._span_axis

        rad = self._slot_input_angle * 0.5 * factor * _DEG_TO_RAD
        cos_a = ek.math.cos(rad)
        sin_a = ek.math.sin(rad)

        rotated_forward = ek.vec3(
            float(forward_axis[0]) * cos_a + float(up_axis[0]) * sin_a,
            float(forward_axis[1]) * cos_a + float(up_axis[1]) * sin_a,
            float(forward_axis[2]) * cos_a + float(up_axis[2]) * sin_a,
        )
        rotated_up = ek.vec3(
            float(up_axis[0]) * cos_a - float(forward_axis[0]) * sin_a,
            float(up_axis[1]) * cos_a - float(forward_axis[1]) * sin_a,
            float(up_axis[2]) * cos_a - float(forward_axis[2]) * sin_a,
        )
        rotated_span = ek.vec3(float(span_axis[0]), float(span_axis[1]), float(span_axis[2]))

        if parent_world_xform is not None:
            parent = _require_rigid_mat44(parent_world_xform, label="parent_world_xform")
            rotated_up = ek.math.transform_vector(parent, rotated_up)
            rotated_forward = ek.math.transform_vector(parent, rotated_forward)
            rotated_span = ek.math.transform_vector(parent, rotated_span)
        return rotated_up, rotated_forward, rotated_span

    def eval_grasp_position(
        self,
        *,
        up_offset: float = 0.0,
        forward_distance: float = 0.0,
        parent_world_xform: ek.mat44 | None = None,
    ) -> ek.vec3:
        """Evaluate a grasp sample point along up_axis and backed off along -forward."""
        clamped_offset = _require_finite_scalar(up_offset, label="up_offset")
        distance = _require_finite_scalar(forward_distance, label="forward_distance")
        if clamped_offset > 1.0:
            clamped_offset = 1.0
        elif clamped_offset < -1.0:
            clamped_offset = -1.0

        local_point = (
            self._center
            + self.up_axis * (0.5 * self._up_range * clamped_offset)
            - self._forward * distance
        )
        if parent_world_xform is not None:
            parent = _require_rigid_mat44(parent_world_xform, label="parent_world_xform")
            return ek.math.transform_point(parent, local_point)
        return local_point

    def to_dict(self) -> dict[str, Any]:
        """Serialize the 7 local grasp slot fields into a plain dictionary."""
        return {
            "center": self._center.to_list(),
            "forward": self._forward.to_list(),
            "up_range": self._up_range,
            "span_axis": self._span_axis.to_list(),
            "slot_input_angle": self._slot_input_angle,
            "LR": self._lr,
            "GroupName": self._group_name,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> GripperSlot:
        """Validate a plain dictionary and construct an immutable GripperSlot."""
        if not isinstance(data, Mapping):
            raise TypeError("GripperSlot data must be a dict")
        keys = set(data.keys())
        if keys not in (_REQUIRED_KEYS, _ALL_KEYS):
            raise ValueError(
                "GripperSlot data must contain the 6 required fields and optional GroupName",
            )
        return cls(
            center=_require_vec3_list(data["center"], label="center"),
            forward=_require_vec3_list(data["forward"], label="forward"),
            span_axis=_require_vec3_list(data["span_axis"], label="span_axis"),
            up_range=_require_up_range(data["up_range"]),
            slot_input_angle=_require_finite_scalar(
                data["slot_input_angle"],
                label="slot_input_angle",
            ),
            LR=_require_lr(data["LR"]),
            GroupName=_require_group_name(data.get("GroupName", "")),
        )

    def to_json(self) -> str:
        """Serialize local grasp slot fields to formatted JSON without NaN or Inf."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    @classmethod
    def from_json(
        cls,
        text: str,
    ) -> GripperSlot:
        """Deserialize a JSON string into an immutable GripperSlot."""
        if not isinstance(text, str):
            raise TypeError("GripperSlot JSON input must be a string")
        return cls.from_dict(json.loads(text))
