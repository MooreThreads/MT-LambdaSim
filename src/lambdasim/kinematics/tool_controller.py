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

"""Bind a six-axis arm and parallel gripper to Cartesian wrist targets."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Protocol

import numpy as np

from lambdasim.entities.rigid import RigidEntity
from lambdasim.kinematics.protocol import IKControlError
from lambdasim.kinematics.trajectory import ToolPose

__all__ = ["GripperToolController"]


class _IKSolver(Protocol):
    def solve(
        self,
        seed: np.ndarray,
        position: tuple[float, float, float],
        rotation: np.ndarray,
        /,
    ) -> tuple[np.ndarray, float, float]:
        """Return six joint angles [rad] and world pose residuals [m, rad]."""
        ...


def _resolve(paths, name):
    matches = [path for path in paths if path == name or path.rsplit("/", 1)[-1] == name]
    if len(matches) != 1:
        raise ValueError(f"expected one binding for {name!r}, found {matches}")
    return matches[0]


class GripperToolController:
    """Track TCP goals for one robot and environment through its joint drives."""

    def __init__(
        self,
        robot: RigidEntity,
        *,
        ik_solver: _IKSolver,
        link: str,
        joints: Sequence[str],
        tolerances: tuple[float, float] = (0.001, 0.02),
        env_id: int = 0,
    ) -> None:
        """Bind the compiled robot by exact paths or unique terminal names.

        Args:
            robot: Fixed-base robot with scalar joints.
            ik_solver: Solver bound to the wrist TCP and the same six ordered arm joints.
            link: Wrist link name or path.
            joints: Six ordered arm joints, followed by positive and negative finger joints.
            tolerances: Maximum translational [m] and angular [rad] IK residuals.
            env_id: Environment to control; commands preserve the other environments.
        """
        if len(tolerances) != 2 or not all(isfinite(t) and t >= 0 for t in tolerances):
            raise ValueError("tolerances must contain two nonnegative finite limits")
        self._robot = robot
        self._rows = (env_id,)
        self._tolerances = tuple(tolerances)
        self.link_path = _resolve(robot.link_paths, link)
        self.joint_paths = tuple(_resolve(robot.actuated_joint_paths, name) for name in joints)
        if len(self.joint_paths) != 8 or len(set(self.joint_paths)) != 8:
            raise ValueError("gripper requires six distinct arm joints and two distinct finger joints")
        self._cols = [robot.actuated_joint_paths.index(path) for path in self.joint_paths]
        qpaths = robot.joint_paths
        for path in self.joint_paths:
            if qpaths.count(path) != 1:
                raise ValueError(f"expected one qpos binding for {path!r}")
        self._qcols = [qpaths.index(path) for path in self.joint_paths]
        self._ik = ik_solver

    def _jaw_targets(self, aperture: float):
        if not isfinite(aperture) or aperture < 0:
            raise ValueError("aperture must be nonnegative and finite [m]")
        # Read the latest row: another controller can command the other arm between calls.
        targets = self._robot.read("joint_target_pos", env_ids=self._rows).numpy().copy()
        targets[0, self._cols[6:]] = (aperture, -aperture)
        return targets

    def set_aperture(self, aperture: float) -> None:
        """Command symmetric finger travel [m] without changing the arm drive targets."""
        self._robot.set_joint_targets(self._jaw_targets(aperture), env_ids=self._rows)

    def _targets(self, pose: ToolPose, aperture: float):
        targets = self._jaw_targets(aperture)
        angles, dp, dr = self._ik.solve(targets[0, self._cols[:6]], pose.position, pose.rotation.as_matrix())
        if not (dp <= self._tolerances[0] and dr <= self._tolerances[1] and all(map(isfinite, angles))):
            raise IKControlError(f"{self.link_path}: IK residuals {dp:g} m, {dr:g} rad exceed {self._tolerances}")
        targets[0, self._cols[:6]] = angles
        return targets

    def initial_state(self, pose: ToolPose, aperture: float) -> dict:
        """Return robot-only overrides for Scene.reset(initial=..., env_ids=(env_id,))."""
        targets = self._targets(pose, aperture)
        qpos = self._robot.get_qpos(env_ids=self._rows).numpy().copy()
        if qpos.shape[1] != len(self._robot.joint_paths):
            raise ValueError("gripper initialization requires fixed-base scalar robot joints")
        qpos[0, self._qcols] = targets[0, self._cols]
        return {self._robot.path: {"qpos": qpos, "joint_target_pos": targets}}

    def track(self, pose: ToolPose, aperture: float) -> None:
        """Solve from the latest drive targets and publish only new joint targets."""
        self._robot.set_joint_targets(self._targets(pose, aperture), env_ids=self._rows)
