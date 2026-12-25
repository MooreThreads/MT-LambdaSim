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

"""Describe the joint targets returned by an inverse kinematics planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class IKResult:
    """Joint targets and per-environment convergence status from an IK solve."""

    joint_positions: Any
    """Joint coordinates in entity qpos order [rad] or [m], shaped (B, entity_nq)."""
    success: Any
    """Convergence mask for each batch row."""
    trajectory_time: Any | None = None
    """Trajectory duration [s], if supplied by the planner."""
    actuated_positions: Any | None = None
    """Joint targets in entity actuated_joint_paths order, shaped (B, entity_nu)."""
    cost: Any | None = None
    """Final squared objective value per batch row."""
    position_error: Any | None = None
    """Maximum end-effector position error per batch row [m]."""
    rotation_error: Any | None = None
    """Maximum end-effector orientation error per batch row [rad]."""
    best_index: int | None = None
    """Index of the lowest-cost converged row, or None when no row converged."""


class IKPlanner(Protocol):
    """Planner boundary; implementation may be Curobo or another IK solver."""

    def plan_batch(self, current_joint_positions: Any, target_gripper_poses: list[Any], *, arm: str) -> IKResult:
        """Compute targets for the requested end-effector poses."""
        ...


class IKControlError(RuntimeError):
    """Signal that a joint solution cannot be applied to the requested ENVs."""
