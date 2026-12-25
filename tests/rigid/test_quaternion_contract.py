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

from __future__ import annotations

import math

import pytest

from lambdasim.solvers.mujoco.transforms import (
    lambdasim_xyzw_to_mujoco_wxyz,
    mujoco_wxyz_to_lambdasim_xyzw,
    pose_mujoco_wxyz_to_xyzw,
    pose_xyzw_to_mujoco_wxyz,
)


def test_quaternion_boundary_is_explicit_and_reversible() -> None:
    xyzw = (0.1, 0.2, 0.3, 0.9)
    assert lambdasim_xyzw_to_mujoco_wxyz(xyzw) == (0.9, 0.1, 0.2, 0.3)
    assert mujoco_wxyz_to_lambdasim_xyzw((0.9, 0.1, 0.2, 0.3)) == xyzw


def test_pose_boundary_preserves_translation() -> None:
    pose = (1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9)
    assert pose_xyzw_to_mujoco_wxyz(pose) == (1.0, 2.0, 3.0, 0.9, 0.1, 0.2, 0.3)
    assert pose_mujoco_wxyz_to_xyzw(pose_xyzw_to_mujoco_wxyz(pose)) == pose


@pytest.mark.parametrize("value", [(0.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 1.0)])
def test_invalid_quaternion_is_rejected(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        lambdasim_xyzw_to_mujoco_wxyz(value)
