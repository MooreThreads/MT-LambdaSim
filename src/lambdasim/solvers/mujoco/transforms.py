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

"""Quaternion and pose contracts at the rigid-solver boundary.

LambdaSim, Ektro, LambdaRender and RoboEvolve expose ``(x, y, z, w)``.
MuJoCo-native arrays use ``(w, x, y, z)``.  These helpers are the only
component-order conversion allowed in the rigid backend.
"""

from __future__ import annotations

import math
from typing import Any


def _validate_quaternion(value: Any, *, name: str) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an iterable of four finite numbers") from exc
    if len(values) != 4:
        raise ValueError(f"{name} must contain four values")
    if not all(math.isfinite(item) for item in values):
        raise ValueError(f"{name} must contain only finite values")
    return values  # type: ignore[return-value]


def lambdasim_xyzw_to_mujoco_wxyz(quaternion_xyzw: Any) -> tuple[float, float, float, float]:
    """Convert one public LambdaSim/Ektro quaternion to MuJoCo order."""
    x, y, z, w = _validate_quaternion(quaternion_xyzw, name="quaternion_xyzw")
    return (w, x, y, z)


def mujoco_wxyz_to_lambdasim_xyzw(quaternion_wxyz: Any) -> tuple[float, float, float, float]:
    """Convert one MuJoCo-native quaternion to the public XYZW order."""
    w, x, y, z = _validate_quaternion(quaternion_wxyz, name="quaternion_wxyz")
    return (x, y, z, w)


def pose_xyzw_to_mujoco_wxyz(pose_xyzw: Any) -> tuple[float, ...]:
    """Convert ``(px,py,pz,qx,qy,qz,qw)`` to MuJoCo pose order."""
    try:
        values = tuple(float(item) for item in pose_xyzw)
    except (TypeError, ValueError) as exc:
        raise TypeError("pose_xyzw must contain seven finite numbers") from exc
    if len(values) != 7:
        raise ValueError("pose_xyzw must contain seven values")
    return values[:3] + lambdasim_xyzw_to_mujoco_wxyz(values[3:])


def pose_mujoco_wxyz_to_xyzw(pose_wxyz: Any) -> tuple[float, ...]:
    """Convert ``(px,py,pz,qw,qx,qy,qz)`` to the public XYZW pose order."""
    try:
        values = tuple(float(item) for item in pose_wxyz)
    except (TypeError, ValueError) as exc:
        raise TypeError("pose_wxyz must contain seven finite numbers") from exc
    if len(values) != 7:
        raise ValueError("pose_wxyz must contain seven values")
    return values[:3] + mujoco_wxyz_to_lambdasim_xyzw(values[3:])


__all__ = [
    "lambdasim_xyzw_to_mujoco_wxyz",
    "mujoco_wxyz_to_lambdasim_xyzw",
    "pose_mujoco_wxyz_to_xyzw",
    "pose_xyzw_to_mujoco_wxyz",
]
