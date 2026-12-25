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

"""Track native arrays and captured steps for a compiled rigid batch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lambdasim.assets.rigid.selection import RigidSelection


@dataclass(slots=True)
class MujocoEktroRuntime:
    """Retain the rigid runtime, initial snapshots and fixed-address control buffers."""

    # --------------------------------------------------------------------------------
    # ---------------------- core native models & batch identity ---------------------
    # --------------------------------------------------------------------------------
    host_model: Any
    """Compiled MuJoCo model used to allocate the native batch."""
    host_data: Any
    """Host initialization data for the compiled model."""
    ektro_model: Any
    """Native model containing topology and physics parameters for the batch."""
    ektro_data: Any
    """Native data containing the authoritative per-world state and workspaces."""
    selection: RigidSelection
    """Source paths included in this runtime."""
    device: str
    """Device owning the native arrays and graph."""
    num_envs: int
    """Number of world rows in the native batch."""
    body_mapping: Any
    """Device map from published link slots to native body IDs."""
    all_rows: Any
    """Fixed device indices covering the entire native batch."""

    # --------------------------------------------------------------------------------
    # ------------------ actuator routing & velocity-rate limiting -------------------
    # --------------------------------------------------------------------------------
    actuator_qpos_addresses: Any
    """Native joint position column for each position drive."""
    actuator_control_source: Any
    """Device code selecting direct control, position or velocity for each drive."""
    actuator_q_target_indices: Any
    """Column in the position target buffer for each position drive."""
    actuator_qd_target_indices: Any
    """Column in the velocity target buffer for each velocity drive."""
    actuator_velocity_limits: Any
    """Rate bounds for target positions [rad/s] or [m/s]."""
    requested_actuator_ctrl: Any
    """Requested controls before any position-rate limiting."""
    applied_position_targets: Any
    """Position commands most recently applied by the rate limiter [rad] or [m]."""
    has_velocity_limits: bool
    """Whether any actuator has a finite joint velocity limit requiring per-substep rate limiting."""

    # --------------------------------------------------------------------------------
    # --------------------------- reset snapshots & mask -----------------------------
    # --------------------------------------------------------------------------------
    initial_qpos: Any
    """Reset snapshot of native joint coordinates with WXYZ rotations."""
    initial_qvel: Any
    """Reset snapshot of native generalized velocities [rad/s] or [m/s]."""
    initial_target_pos: Any
    """Reset snapshot of authored position commands [rad] or [m]."""
    initial_target_vel: Any
    """Reset snapshot of authored rate commands [rad/s] or [m/s]."""
    reset_mask: Any
    """Fixed-address boolean array selecting worlds to reset."""

    # --------------------------------------------------------------------------------
    # --------------- partial-step active mask & frozen world buffers ----------------
    # --------------------------------------------------------------------------------
    active_mask: Any
    """Fixed-address boolean array selecting worlds to advance inside the step graph."""
    all_active: bool = True
    """Whether ``active_mask`` currently enables every world row."""
    frozen_time: Any | None = None
    """Snapshot of simulation time [s] for inactive worlds during a partial step."""
    frozen_qpos: Any | None = None
    """Snapshot of native generalized positions for inactive worlds during a partial step."""
    frozen_qvel: Any | None = None
    """Snapshot of native generalized velocities for inactive worlds during a partial step."""
    frozen_qacc_warmstart: Any | None = None
    """Snapshot of constraint warm-start accelerations for inactive worlds."""
    frozen_qacc: Any | None = None
    """Snapshot of generalized accelerations for inactive worlds."""
    frozen_act: Any | None = None
    """Snapshot of actuator activations for inactive worlds when stateful drives exist."""
    frozen_act_dot: Any | None = None
    """Snapshot of activation derivatives for inactive worlds when stateful drives exist."""

    # --------------------------------------------------------------------------------
    # -------------------------- captured execution graphs ---------------------------
    # --------------------------------------------------------------------------------
    last_substep_dt: float | None = None
    """Most recent substep timestep [s] written to ``ektro_model.opt.timestep``."""
    step_graph: Any | None = None
    """Captured native step, when graph execution is enabled."""
    kinematics_writeback_graph: Any | None = None
    """Captured kinematics + com_pos + com_vel + body state writeback graph."""
    graph_signature: object = None
    """Shape, schedule and storage identity associated with the captured graph."""

    # --------------------------------------------------------------------------------
    # ----------------------- optional mocap kinematic targets -----------------------
    # --------------------------------------------------------------------------------
    mocap_indices: Any | None = None
    """Native mocap indices for externally posed links."""
    body_target_pose: Any | None = None
    """Requested motion-capture poses as positions [m] and XYZW quaternions."""
    previous_body_target_pose: Any | None = None
    """Prior motion targets used to interpolate substep poses."""
    initial_body_target_pose: Any | None = None
    """Reset snapshot for the motion-capture targets."""
