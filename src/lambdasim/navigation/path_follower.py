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

"""Batched world-frame stop-and-turn path-following controller backed by Ektro kernels."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import ektro as ek

from lambdasim.navigation.kernels import (
    PathFollowStateData,
    PathRouteBatchData,
    path_follow_step_kernel,
)

PHASE_TURN = 0
PHASE_DRIVE = 1
PHASE_ALIGN_FINAL = 2
PHASE_FINISHED = 3

_POINT_DEDUP_EPS = 1.0e-6
_MAX_CACHED_INDEX_ARRAYS = 64


class PathFollowError(ValueError):
    """Raised when waypoint path or path-following runtime contracts fail validation."""


@dataclass(frozen=True, slots=True)
class WaypointPath2D:
    """Immutable 2D waypoint polyline in world XY coordinates [m]."""

    points: tuple[tuple[float, float], ...]
    """Ordered world XY waypoints [m]. Open paths need >= 2 points; closed loops need >= 3."""
    closed: bool = False
    """Whether the final waypoint connects back to ``points[0]`` to form a closed loop."""
    final_yaw: float | None = None
    """Optional terminal world yaw angle [rad] aligned after reaching the end of the route."""

    def __post_init__(self) -> None:
        if type(self.closed) is not bool:
            raise PathFollowError("WaypointPath2D.closed must be a bool")
        if self.final_yaw is not None:
            if isinstance(self.final_yaw, bool) or not isinstance(self.final_yaw, (int, float)):
                raise PathFollowError("WaypointPath2D.final_yaw must be a finite scalar [rad] or None")
            parsed_yaw = float(self.final_yaw)
            if not math.isfinite(parsed_yaw):
                raise PathFollowError("WaypointPath2D.final_yaw must be finite")
            object.__setattr__(self, "final_yaw", parsed_yaw)

        if isinstance(self.points, (str, bytes, bytearray)) or not isinstance(self.points, Sequence):
            raise PathFollowError("WaypointPath2D.points must be a sequence of (x, y) pairs")
        normalized: list[tuple[float, float]] = []
        for idx, pt in enumerate(self.points):
            if isinstance(pt, (str, bytes, bytearray)) or not isinstance(pt, Sequence) or len(pt) != 2:
                raise PathFollowError(f"WaypointPath2D.points[{idx}] must be a 2-tuple (x, y)")
            x_raw, y_raw = pt[0], pt[1]
            if isinstance(x_raw, bool) or isinstance(y_raw, bool):
                raise PathFollowError(f"WaypointPath2D.points[{idx}] coordinates must be finite floats")
            x_val, y_val = float(x_raw), float(y_raw)
            if not (math.isfinite(x_val) and math.isfinite(y_val)):
                raise PathFollowError(f"WaypointPath2D.points[{idx}] must contain finite coordinates")
            normalized.append((x_val, y_val))

        min_points = 3 if self.closed else 2
        if len(normalized) < min_points:
            raise PathFollowError(f"WaypointPath2D requires at least {min_points} points, got {len(normalized)}")
        for idx in range(len(normalized) - 1):
            seg_len = math.hypot(
                normalized[idx + 1][0] - normalized[idx][0],
                normalized[idx + 1][1] - normalized[idx][1],
            )
            if seg_len <= _POINT_DEDUP_EPS:
                raise PathFollowError(f"WaypointPath2D has duplicate consecutive points at index {idx}")
        if self.closed:
            close_len = math.hypot(
                normalized[-1][0] - normalized[0][0],
                normalized[-1][1] - normalized[0][1],
            )
            if close_len <= _POINT_DEDUP_EPS:
                raise PathFollowError("closed WaypointPath2D must not repeat the start point at the end")
        object.__setattr__(self, "points", tuple(normalized))


@dataclass(frozen=True, slots=True)
class PathFollowOutput:
    """Device-resident batched control output returned by ``PathFollowController.step()``."""

    linear_velocity: ek.EkArray
    """Commanded forward speed [m/s] shaped ``(selected_envs,)`` on the controller device."""
    angular_velocity: ek.EkArray
    """Commanded yaw rate [rad/s] shaped ``(selected_envs,)`` on the controller device."""
    phase: ek.EkArray
    """Integer state-machine stage code (0..3) shaped ``(selected_envs,)``."""
    target_waypoint_index: ek.EkArray
    """Active target waypoint index per selected environment shaped ``(selected_envs,)``."""
    distance_error: ek.EkArray
    """Euclidean XY distance [m] to the active target waypoint shaped ``(selected_envs,)``."""
    heading_error: ek.EkArray
    """Signed heading error [rad] wrapped to ``[-pi, pi)`` shaped ``(selected_envs,)``."""
    finished: ek.EkArray
    """Integer completion flag (``0`` or ``1``) shaped ``(selected_envs,)``."""


@dataclass(slots=True)
class _PathOutputWorkspace:
    """Reusable per-batch-size device output buffers owned by PathFollowController."""

    linear_velocity: ek.EkArray
    angular_velocity: ek.EkArray
    phase: ek.EkArray
    target_waypoint_index: ek.EkArray
    distance_error: ek.EkArray
    heading_error: ek.EkArray
    finished: ek.EkArray


def _require_positive_finite(
    value: Any,
    *,
    label: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PathFollowError(f"{label} must be a positive finite scalar, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise PathFollowError(f"{label} must be positive and finite, got {value!r}")
    return parsed


def _require_nonnegative_finite(
    value: Any,
    *,
    label: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PathFollowError(f"{label} must be a non-negative finite scalar, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise PathFollowError(f"{label} must be non-negative and finite, got {value!r}")
    return parsed


def _require_positive_int(
    value: Any,
    *,
    label: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PathFollowError(f"{label} must be a positive integer, got {value!r}")
    return value


def _normalize_unique_env_ids(
    env_ids: Iterable[int] | None,
    num_envs: int,
) -> tuple[int, ...]:
    if env_ids is None:
        return tuple(range(num_envs))
    rows = tuple(env_ids)
    if not rows:
        raise PathFollowError("env_ids must not be empty")
    for env_id in rows:
        if isinstance(env_id, bool) or not isinstance(env_id, int) or env_id < 0 or env_id >= num_envs:
            raise PathFollowError(f"env_ids must be within [0, {num_envs}), got {env_id!r}")
    if len(set(rows)) != len(rows):
        raise PathFollowError("env_ids must not contain duplicates")
    return rows


def _expand_paths(
    paths: WaypointPath2D | Sequence[WaypointPath2D],
    expected_count: int,
) -> tuple[WaypointPath2D, ...]:
    if isinstance(paths, WaypointPath2D):
        return (paths,) * expected_count
    if isinstance(paths, (str, bytes, bytearray)) or not isinstance(paths, Sequence):
        raise TypeError("paths must be a WaypointPath2D or a sequence of WaypointPath2D")
    items = tuple(paths)
    if len(items) != expected_count:
        raise PathFollowError(f"expected {expected_count} path(s), got {len(items)}")
    for idx, item in enumerate(items):
        if not isinstance(item, WaypointPath2D):
            raise TypeError(f"paths[{idx}] must be a WaypointPath2D")
    return items


def _build_route_batch_data(
    routes: Sequence[WaypointPath2D],
    *,
    device: str,
) -> PathRouteBatchData:
    points: list[ek.vec2] = []
    offsets: list[int] = [0]
    closed: list[int] = []
    has_final_yaw: list[int] = []
    final_yaw: list[float] = []
    for route in routes:
        for px, py in route.points:
            points.append(ek.vec2(px, py))
        offsets.append(len(points))
        closed.append(1 if route.closed else 0)
        has_final_yaw.append(1 if route.final_yaw is not None else 0)
        final_yaw.append(0.0 if route.final_yaw is None else route.final_yaw)

    data = PathRouteBatchData()
    data.points_xy = ek.array(points, dtype=ek.vec2, device=device)
    data.offsets = ek.array(offsets, dtype=ek.int32, device=device)
    data.closed = ek.array(closed, dtype=ek.int32, device=device)
    data.has_final_yaw = ek.array(has_final_yaw, dtype=ek.int32, device=device)
    data.final_yaw = ek.array(final_yaw, dtype=ek.float32, device=device)
    return data


class PathFollowController:
    """Batched world-frame stop-and-turn controller running on CPU, Vulkan, or MUSA.

    Maintains per-environment waypoint index, stage, and lap counters on the configured
    compute device, supporting heterogeneous per-environment routes, optional terminal
    heading alignment, and bit-exact isolation when stepping or resetting subsets of envs.
    """

    def __init__(
        self,
        paths: WaypointPath2D | Sequence[WaypointPath2D],
        *,
        drive_speed: float = 0.5,
        turn_rate: float = 1.0,
        waypoint_tolerance: float = 0.03,
        heading_tolerance: float = 0.03,
        laps: int = 1,
        num_envs: int = 1,
        device: str = "cpu",
    ) -> None:
        """Initialize batched stop-and-turn path following on the requested device.

        Args:
            paths: One ``WaypointPath2D`` broadcast across all environments, or a sequence
                of length ``num_envs`` assigning a distinct route per environment.
            drive_speed: Maximum forward linear speed [m/s] (> 0).
            turn_rate: Maximum in-place angular speed [rad/s] (> 0).
            waypoint_tolerance: Arrival distance threshold [m] (>= 0).
            heading_tolerance: Heading alignment threshold [rad] in ``[0, pi)``.
            laps: Number of full loops to traverse for closed paths (>= 1).
            num_envs: Total number of parallel environments (>= 1).
            device: Target logical compute device string (such as ``"cpu"`` or ``"vulkan:0"``).

        Raises:
            TypeError: If ``paths`` contains non-``WaypointPath2D`` items.
            PathFollowError: If numeric limits, ``laps``, ``num_envs``, ``device``, or route
                lengths violate contract bounds.
        """
        self._drive_speed = _require_positive_finite(drive_speed, label="drive_speed")
        self._turn_rate = _require_positive_finite(turn_rate, label="turn_rate")
        self._waypoint_tolerance = _require_nonnegative_finite(
            waypoint_tolerance,
            label="waypoint_tolerance",
        )
        self._heading_tolerance = _require_nonnegative_finite(
            heading_tolerance,
            label="heading_tolerance",
        )
        if self._heading_tolerance >= math.pi:
            raise PathFollowError(f"heading_tolerance must be < pi rad, got {heading_tolerance!r}")
        self._laps = _require_positive_int(laps, label="laps")
        self._num_envs = _require_positive_int(num_envs, label="num_envs")
        if not isinstance(device, str) or not device.strip():
            raise PathFollowError("device must be a non-empty logical device string")
        self._device = str(device)

        self._routes: list[WaypointPath2D] = list(_expand_paths(paths, self._num_envs))
        self._route_data = _build_route_batch_data(self._routes, device=self._device)

        state = PathFollowStateData()
        state.waypoint_index = ek.array([1] * self._num_envs, dtype=ek.int32, device=self._device)
        state.phase = ek.array([PHASE_TURN] * self._num_envs, dtype=ek.int32, device=self._device)
        state.completed_laps = ek.zeros((self._num_envs,), dtype=ek.int32, device=self._device)
        self._state_data = state

        self._output_workspaces: dict[int, _PathOutputWorkspace] = {}
        self._env_index_cache: OrderedDict[tuple[int, ...], ek.EkArray] = OrderedDict()
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("PathFollowController is closed")

    def _acquire_output_workspace(
        self,
        batch_size: int,
    ) -> _PathOutputWorkspace:
        ws = self._output_workspaces.get(batch_size)
        if ws is None:
            ws = _PathOutputWorkspace(
                linear_velocity=ek.zeros((batch_size,), dtype=ek.float32, device=self._device),
                angular_velocity=ek.zeros((batch_size,), dtype=ek.float32, device=self._device),
                phase=ek.zeros((batch_size,), dtype=ek.int32, device=self._device),
                target_waypoint_index=ek.zeros((batch_size,), dtype=ek.int32, device=self._device),
                distance_error=ek.zeros((batch_size,), dtype=ek.float32, device=self._device),
                heading_error=ek.zeros((batch_size,), dtype=ek.float32, device=self._device),
                finished=ek.zeros((batch_size,), dtype=ek.int32, device=self._device),
            )
            self._output_workspaces[batch_size] = ws
        return ws

    def _acquire_env_indices(
        self,
        rows: tuple[int, ...],
    ) -> ek.EkArray:
        cached = self._env_index_cache.get(rows)
        if cached is not None:
            self._env_index_cache.move_to_end(rows)
            return cached
        arr = ek.array(rows, dtype=ek.int32, device=self._device)
        if len(self._env_index_cache) >= _MAX_CACHED_INDEX_ARRAYS:
            self._env_index_cache.popitem(last=False)
        self._env_index_cache[rows] = arr
        return arr

    @property
    def num_envs(self) -> int:
        """Total number of parallel environments tracked by this controller."""
        return self._num_envs

    @property
    def device(self) -> str:
        """Logical compute device owning route and controller state buffers."""
        return self._device

    @property
    def finished(self) -> ek.EkArray:
        """Device ``int32`` flag array shaped ``(num_envs,)`` where ``1`` marks finished envs."""
        self._require_open()
        phases = self._state_data.phase.to_list()
        flags = [1 if int(code) == PHASE_FINISHED else 0 for code in phases]
        return ek.array(flags, dtype=ek.int32, device=self._device)

    def set_paths(
        self,
        paths: WaypointPath2D | Sequence[WaypointPath2D],
        *,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Replace routes and reset controller state for selected environments.

        Args:
            paths: One ``WaypointPath2D`` broadcast across ``env_ids``, or a sequence matching
                ``len(env_ids)``.
            env_ids: External environment IDs to update; ``None`` updates all environments.
                Unselected environments retain their routes and state bit-for-bit.
        """
        self._require_open()
        rows = _normalize_unique_env_ids(env_ids, self._num_envs)
        replacements = _expand_paths(paths, len(rows))
        for env_id, route in zip(rows, replacements, strict=True):
            self._routes[env_id] = route
        self._route_data = _build_route_batch_data(self._routes, device=self._device)
        self.reset(env_ids=rows)

    def reset(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Reset waypoint index, stage, and lap counter for selected environments.

        Args:
            env_ids: External environment IDs to reset; ``None`` resets all environments.
                Unselected environments keep their exact device state unchanged.
        """
        self._require_open()
        rows = _normalize_unique_env_ids(env_ids, self._num_envs)
        if len(rows) == self._num_envs:
            self._state_data.waypoint_index.assign(
                ek.array([1] * self._num_envs, dtype=ek.int32, device=self._device),
            )
            self._state_data.phase.assign(
                ek.array([PHASE_TURN] * self._num_envs, dtype=ek.int32, device=self._device),
            )
            self._state_data.completed_laps.zero_()
            return

        wp_list = [int(v) for v in self._state_data.waypoint_index.to_list()]
        phase_list = [int(v) for v in self._state_data.phase.to_list()]
        lap_list = [int(v) for v in self._state_data.completed_laps.to_list()]
        for env_id in rows:
            wp_list[env_id] = 1
            phase_list[env_id] = PHASE_TURN
            lap_list[env_id] = 0
        self._state_data.waypoint_index.assign(ek.array(wp_list, dtype=ek.int32, device=self._device))
        self._state_data.phase.assign(ek.array(phase_list, dtype=ek.int32, device=self._device))
        self._state_data.completed_laps.assign(ek.array(lap_list, dtype=ek.int32, device=self._device))

    def step(
        self,
        poses_xy_yaw: ek.EkArray,
        dt: float,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> PathFollowOutput:
        """Advance selected environments one control tick and emit batched velocity commands.

        Args:
            poses_xy_yaw: Device-resident ``float32`` array shaped ``(selected_envs, 3)``
                holding world planar poses ``(x [m], y [m], yaw [rad])`` on ``self.device``.
            dt: Control timestep [s] (> 0).
            env_ids: External environment IDs corresponding to the rows of ``poses_xy_yaw``.
                ``None`` selects all environments in canonical order.

        Returns:
            ``PathFollowOutput`` containing device-resident command and telemetry arrays shaped
            ``(selected_envs,)``.
        """
        self._require_open()
        step_dt = _require_positive_finite(dt, label="dt")
        rows = _normalize_unique_env_ids(env_ids, self._num_envs)
        if not isinstance(poses_xy_yaw, ek.EkArray):
            raise TypeError("poses_xy_yaw must be an ek.EkArray")
        if poses_xy_yaw.dtype != ek.float32:
            raise PathFollowError(f"poses_xy_yaw must have dtype ek.float32, got {poses_xy_yaw.dtype}")
        if str(poses_xy_yaw.device) != self._device:
            raise PathFollowError(f"poses_xy_yaw resides on {poses_xy_yaw.device!r}, expected {self._device!r}")
        if tuple(poses_xy_yaw.shape) != (len(rows), 3):
            raise PathFollowError(f"poses_xy_yaw must have shape ({len(rows)}, 3), got {tuple(poses_xy_yaw.shape)}")

        env_idx_arr = self._acquire_env_indices(rows)
        ws = self._acquire_output_workspace(len(rows))
        ek.launch(
            path_follow_step_kernel,
            dim=len(rows),
            args=[
                env_idx_arr,
                poses_xy_yaw,
                step_dt,
                self._drive_speed,
                self._turn_rate,
                self._waypoint_tolerance,
                self._heading_tolerance,
                self._laps,
                self._route_data,
                self._state_data,
                ws.linear_velocity,
                ws.angular_velocity,
                ws.phase,
                ws.target_waypoint_index,
                ws.distance_error,
                ws.heading_error,
                ws.finished,
            ],
            device=self._device,
        )
        return PathFollowOutput(
            linear_velocity=ek.clone(ws.linear_velocity),
            angular_velocity=ek.clone(ws.angular_velocity),
            phase=ek.clone(ws.phase),
            target_waypoint_index=ek.clone(ws.target_waypoint_index),
            distance_error=ek.clone(ws.distance_error),
            heading_error=ek.clone(ws.heading_error),
            finished=ek.clone(ws.finished),
        )

    def close(self) -> None:
        """Release cached device output workspaces and index arrays."""
        if self._closed:
            return
        self._output_workspaces.clear()
        self._env_index_cache.clear()
        self._closed = True


__all__ = [
    "PHASE_ALIGN_FINAL",
    "PHASE_DRIVE",
    "PHASE_FINISHED",
    "PHASE_TURN",
    "PathFollowController",
    "PathFollowError",
    "PathFollowOutput",
    "WaypointPath2D",
]
