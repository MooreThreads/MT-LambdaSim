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

"""Declare the ALOHA tabletop and its calibrated position drives."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Any, Literal

import ektro as ek
import numpy as np

from lambdasim.assets.registry import resolve_asset_path
from lambdasim.assets.rigid.description import RigidEntityDesc
from lambdasim.entities.rigid import RigidEntity
from lambdasim.kinematics import GripperToolController, IKSolver
from lambdasim.solvers.mujoco.options import MujocoBuildConfig, MujocoPhysicsOptions
from lambdasim.solvers.mujoco.solver import SolverMuJoCo

if TYPE_CHECKING:
    from lambdasim.scene.scene import Scene

__all__ = ["AlohaTabletop"]

_ROOT = "/World/Embodies/aloha_agilex/"
_ARMATURE = (0.03, 0.03, 0.02, 0.01, 0.008, 0.008)
_DAMPING = (0.2, 0.2, 0.15, 0.1, 0.08, 0.08)
_ARMS = {"left": "fl", "right": "fr"}
_ARM_JOINTS = {f"{prefix}_joint{i + 1}": i for prefix in _ARMS.values() for i in range(6)}
_FINGER_JOINTS = {f"{prefix}_joint{i}" for prefix in _ARMS.values() for i in (7, 8)}
_ALOHA_FALLBACK_SEEDS = (
    (0.0, 0.9, -1.4, 0.0, 0.6, 0.0),
    (0.0, 1.4, -0.5, 0.0, -0.8, 0.0),
    (0.0, 0.1, -2.2, 0.0, 0.8, 0.0),
)


class _AlohaArmIK:
    """Adapt ``lambdasim.kinematics.IKSolver`` to ``GripperToolController``'s solve contract."""

    def __init__(
        self,
        robot: RigidEntity,
        *,
        link: str,
        joints: tuple[str, ...],
        tool_frame: tuple[float, float, float],
        tolerances: tuple[float, float],
        env_id: int,
    ) -> None:
        tcp_local = ek.math.transform_to_matrix(
            ek.transform(
                ek.vec3(float(tool_frame[0]), float(tool_frame[1]), float(tool_frame[2])),
                ek.math.quat_identity(),
            )
        )
        self._robot = robot
        self._env_id = env_id
        self._tolerances = tolerances
        self._arm_q_cols = tuple(robot.joint_paths.index(path) for path in joints)
        self._solver = IKSolver(
            robot,
            ee_links=link,
            active_joints=joints,
            ee_local_xforms=tcp_local,
            max_iters=64,
            position_tol=max(0.5 * float(tolerances[0]), 1.0e-5),
            rotation_tol=max(0.5 * float(tolerances[1]), 1.0e-4),
        )

    def _build_seed_row(
        self,
        q_base: list[float],
        arm_seed: Any,
    ) -> list[float]:
        row = list(q_base)
        for col, value in zip(self._arm_q_cols, arm_seed, strict=True):
            row[col] = float(value)
        return row

    def solve(
        self,
        seed: np.ndarray,
        position: tuple[float, float, float],
        rotation: np.ndarray,
        /,
    ) -> tuple[np.ndarray, float, float]:
        """Solve six-DoF wrist TCP pose with warm-start first and multi-seed singularity fallback."""
        target = ek.mat44(
            [
                [float(rotation[0, 0]), float(rotation[0, 1]), float(rotation[0, 2]), float(position[0])],
                [float(rotation[1, 0]), float(rotation[1, 1]), float(rotation[1, 2]), float(position[1])],
                [float(rotation[2, 0]), float(rotation[2, 1]), float(rotation[2, 2]), float(position[2])],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        q_base = self._robot.get_qpos(env_ids=(self._env_id,)).refresh().to_list()[0]
        device = self._solver.device

        # Try single warm-start seed first to preserve trajectory branch continuity.
        warm_row = self._build_seed_row(q_base, seed)
        warm_res = self._solver.solve(
            target,
            qpos=ek.array([warm_row], dtype=ek.float32, device=device),
        )
        warm_dp = float(warm_res.position_error.to_list()[0])
        warm_dr = float(warm_res.rotation_error.to_list()[0])
        if warm_dp <= self._tolerances[0] and warm_dr <= self._tolerances[1]:
            q_sol = warm_res.joint_positions.to_list()[0]
            return np.asarray([q_sol[c] for c in self._arm_q_cols], dtype=np.float64), warm_dp, warm_dr

        # Fall back to parallel multi-seed solve to escape ALOHA's folded home singularity.
        seed_rows = [warm_row, *(self._build_seed_row(q_base, preset) for preset in _ALOHA_FALLBACK_SEEDS)]
        batch_res = self._solver.solve(
            target,
            qpos=ek.array(seed_rows, dtype=ek.float32, device=device),
        )
        chosen = batch_res.best_index
        if chosen is None:
            costs = batch_res.cost.to_list()
            chosen = min(range(len(costs)), key=lambda idx: float(costs[idx]))
        q_sol = batch_res.joint_positions.to_list()[chosen]
        dp = float(batch_res.position_error.to_list()[chosen])
        dr = float(batch_res.rotation_error.to_list()[chosen])
        return np.asarray([q_sol[c] for c in self._arm_q_cols], dtype=np.float64), dp, dr

    def close(self) -> None:
        """Release device IK workspace buffers."""
        self._solver.close()


def _aloha_dynamics(desc: RigidEntityDesc, finger_gains: tuple[float, float]) -> RigidEntityDesc:
    joints = []
    for joint in desc.joints:
        index = _ARM_JOINTS.get(joint.path.rsplit("/", 1)[-1])
        if joint.path.startswith(_ROOT) and index is not None:
            joint = replace(joint, armature=(_ARMATURE[index],), passive_damping=(_DAMPING[index],))
        joints.append(joint)
    actuators = []
    for actuator in desc.actuators:
        if actuator.joint_path.startswith(_ROOT):
            finger = actuator.joint_path.rsplit("/", 1)[-1] in _FINGER_JOINTS
            kp, kd = finger_gains if finger else (1000.0, 100.0)
            actuator = replace(actuator, mode="position", stiffness=kp, damping=kd, effort_limit=(1000.0,))
        actuators.append(actuator)
    bodies = tuple(replace(b, gravcomp=1.0) if b.path.startswith(_ROOT + "Links/") else b for b in desc.bodies)
    base = tuple(_ROOT + f"Links/{prefix}_base_link/Collisions/" for prefix in _ARMS.values())
    geoms = tuple(
        replace(g, condim=6, friction=(2.0, 0.04, 0.0001), solref=(2 / 500, 500 / (2 * sqrt(50000))))
        for g in desc.geoms
        if g.collision_enabled and "/Visuals/" not in g.path and not g.path.startswith(base)
    )
    return replace(desc, joints=tuple(joints), actuators=tuple(actuators), bodies=bodies, geoms=geoms)


@dataclass(frozen=True, slots=True)
class AlohaTabletop:
    """Hold the declared robot, procedural table and rigid solver."""

    robot: RigidEntity
    table: RigidEntity
    solver: SolverMuJoCo

    @classmethod
    def declare(
        cls,
        scene: Scene,
        *,
        table: Mapping[str, Any] | None = None,
        dynamics: MujocoPhysicsOptions | None = None,
        substeps: int = 10,
        finger_gains: tuple[float, float] = (1000.0, 100.0),
        configure_dynamics: Callable[[RigidEntityDesc], RigidEntityDesc] | None = None,
        use_graph: bool = True,
    ) -> AlohaTabletop:
        """Declare the rig; callers add task objects before finalizing the scene.

        Args:
            scene: Configuring scene to receive the entities and solver.
            table: Overrides of Scene.add_table keyword arguments; default top Z is 0.84 m.
            dynamics: Override the Newton/implicitfast/elliptic MuJoCo physics options.
            substeps: Number of rigid integration substeps per scene step.
            finger_gains: Position stiffness [N/m] and damping [N*s/m] of both grippers.
            configure_dynamics: Optional transform applied after the calibrated contact and drive profile.
            use_graph: Enable device graph replay; disable on CPU.
        """

        if len(finger_gains) != 2 or not all(isfinite(g) and g >= 0 for g in finger_gains):
            raise ValueError("finger_gains requires nonnegative finite stiffness and damping")

        def configure(desc):
            calibrated = _aloha_dynamics(desc, finger_gains)
            return calibrated if configure_dynamics is None else configure_dynamics(calibrated)

        solver = SolverMuJoCo(
            physics_options=dynamics
            or MujocoPhysicsOptions(
                solver="newton", integrator="implicitfast", cone="elliptic", impratio=1000, iterations=15, multiccd=True
            ),
            build_config=MujocoBuildConfig(nconmax=512, njmax=2048),
            substep_count=substeps,
            use_graph=use_graph,
            configure_dynamics=configure,
        )
        robot = scene.add_rigid(
            resolve_asset_path("robots/aloha-agilex/aloha-agilex.usda"), name="robot", load_cameras=False
        )
        options = {"pos": (0.84, 0.29, 0.84), "width": 0.60, "length": 0.72, "height": 0.84}
        if table is not None:
            options.update(table)
        return cls(robot, scene.add_table(**options), scene.add_solver(solver))

    def bind_gripper(
        self,
        *,
        arm: Literal["left", "right"] = "left",
        tool_frame=(0.14, 0.0, 0.0),
        tolerances=(0.001, 0.02),
        env_id: int = 0,
    ) -> GripperToolController:
        """Bind a named arm of the finalized robot to its wrist-local TCP [m]."""
        if arm not in _ARMS:
            raise ValueError("arm must be 'left' or 'right'")
        if len(tool_frame) != 3 or not all(map(isfinite, tool_frame)):
            raise ValueError("tool_frame must be a finite link-local 3-vector")
        prefix = _ARMS[arm]
        link = f"{_ROOT}Links/{prefix}_link6"
        joints = tuple(f"{_ROOT}Joints/{prefix}_joint{i}" for i in range(1, 9))
        if not self.robot._scene.finalized:
            raise RuntimeError("finalize the scene before binding a gripper")
        ik_solver = _AlohaArmIK(
            self.robot,
            link=link,
            joints=joints[:6],
            tool_frame=(float(tool_frame[0]), float(tool_frame[1]), float(tool_frame[2])),
            tolerances=(float(tolerances[0]), float(tolerances[1])),
            env_id=env_id,
        )
        return GripperToolController(
            self.robot,
            ik_solver=ik_solver,
            link=link,
            joints=joints,
            tolerances=tolerances,
            env_id=env_id,
        )
