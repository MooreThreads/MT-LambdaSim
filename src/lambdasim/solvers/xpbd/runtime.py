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

"""Run one packed VeraFiber XPBD batch and publish its gathered state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import ektro as ek
import numpy as np
from alphacore_ektro.solver.vera_fiber import PackedXPBDGraph, VeraFiberSolver

from lambdasim.core.simdata import SimData
from lambdasim.solvers.xpbd.description import XPBDSceneDesc
from lambdasim.solvers.xpbd.kernels import (
    gather_collider_endpoints,
    rotate_attachment_offsets,
)


class XPBDRuntime:
    """Own one packed XPBD solver, graph and gathered SimData fields."""

    def __init__(self) -> None:
        self.desc: XPBDSceneDesc | None = None
        self.native_solver: VeraFiberSolver | None = None
        self.positions: ek.EkArray | None = None
        self.velocities: ek.EkArray | None = None
        self.positions_vec: ek.EkArray | None = None
        self.velocities_vec: ek.EkArray | None = None
        self.reset_mask: ek.EkArray | None = None
        self.body_q: ek.EkArray | None = None
        self.previous_body_q: ek.EkArray | None = None
        self.synthetic_poses: ek.EkArray | None = None
        self.collider_start: ek.EkArray | None = None
        self.collider_end: ek.EkArray | None = None
        self.collider_status: ek.EkArray | None = None
        self.graph: PackedXPBDGraph | None = None
        self.poison: BaseException | None = None
        self.attachment_control: np.ndarray | None = None
        self.pending_attachment_mask = False
        self.pending_attachment_edge = False

    @classmethod
    def build(
        cls,
        *,
        desc: XPBDSceneDesc,
        sim_data: SimData,
    ) -> XPBDRuntime:
        """Allocate and initialize one packed XPBD runtime."""

        runtime = cls()
        runtime.desc = desc
        point_count = desc.topology_template.point_count
        options = desc.solver_options
        native = VeraFiberSolver(
            device=desc.device,
            constraint_iterations=options.constraint_iterations,
            num_sub_steps=options.substep_count,
            collision_passes=options.collision_passes,
            collision_response_iterations=options.collision_response_iterations,
            post_collision_passes=options.post_collision_passes,
            post_collision_response_iterations=options.post_collision_response_iterations,
            collision_relaxation=options.collision_relaxation,
            enable_self_collision=options.enable_self_collision,
            enable_bending=options.enable_bending,
        )
        native.gravity = ek.vec3(*desc.gravity)
        # Vera's built-in ground plane follows its native Y-up convention. Packed
        # v0.7 scenes use Scene Z-up coordinates and provide explicit colliders.
        native.ground_collision_enabled = False
        native.cloth_contact_static_mu = options.contact.default_friction
        native.cloth_contact_dynamic_mu = options.contact.default_friction
        native.collider_contact_static_mu = options.contact.default_friction
        native.collider_contact_dynamic_mu = options.contact.default_friction
        native.grasp_capture_radius = options.attachment_capture_radius
        native.grasp_attachment_stiffness = options.attachment_stiffness
        native.grasp_attachment_damping_time = options.attachment_damping_time
        try:
            native.init_from_packed_geometry(
                desc.topology_template.topology_geometry,
                desc.topology_template.constraint_geometry,
                desc.env_origins,
                collider=desc.collider_geometry,
                pair_capacity=desc.pair_capacity,
                contact_capacity=desc.contact_capacity,
            )
            runtime.native_solver = native
            runtime.positions_vec = ek.empty(
                (sim_data.num_envs, point_count),
                dtype=ek.vec3,
                device=desc.device,
            )
            runtime.velocities_vec = ek.empty(
                (sim_data.num_envs, point_count),
                dtype=ek.vec3,
                device=desc.device,
            )
            runtime.positions = runtime.positions_vec.view(
                ek.float32,
                shape=(sim_data.num_envs, point_count, 3),
            )
            runtime.velocities = runtime.velocities_vec.view(
                ek.float32,
                shape=(sim_data.num_envs, point_count, 3),
            )
            native.gather_state(runtime.positions_vec, runtime.velocities_vec)
            runtime.reset_mask = ek.zeros(
                (sim_data.num_envs,),
                dtype=ek.int32,
                device=desc.device,
            )
            if options.attachment_capture_radius > 0.0:
                runtime.attachment_control = np.zeros(
                    (sim_data.num_envs,),
                    dtype=np.int32,
                )
            runtime._initialize_colliders(sim_data)
            return runtime
        except BaseException:
            native.close()
            raise

    def _initialize_colliders(self, sim_data: SimData) -> None:
        assert self.desc is not None
        binding = self.desc.collider_binding
        if binding is None:
            return
        point_count = int(binding.body_columns.shape[0])
        packed_count = sim_data.num_envs * point_count
        self.collider_start = ek.zeros(
            (packed_count,),
            dtype=ek.vec3,
            device=self.desc.device,
        )
        self.collider_end = ek.zeros(
            (packed_count,),
            dtype=ek.vec3,
            device=self.desc.device,
        )
        self.collider_status = ek.zeros(
            (packed_count,),
            dtype=ek.int32,
            device=self.desc.device,
        )
        if self.desc.body_solver is None:
            body_q = ek.zeros(
                (sim_data.num_envs, 1, 7),
                dtype=ek.float32,
                device=self.desc.device,
            )
        else:
            body_q = sim_data.group_storage("physics", "body_q", owner=self.desc.body_solver)
            if body_q.dtype is not ek.float32 or body_q.ndim != 3 or int(body_q.shape[2]) != 7:
                raise TypeError(f"{self.desc.body_solver} body_q must be float32 [W,B,7]")
            if str(body_q.device) != str(self.desc.device):
                raise ValueError(f"{self.desc.body_solver} body_q must live on {self.desc.device}")
            maximum_body = max(
                (int(value) for value in binding.body_columns.to_list() if int(value) >= 0),
                default=-1,
            )
            if maximum_body >= int(body_q.shape[1]):
                raise ValueError(
                    f"{self.desc.body_solver} body_q has {int(body_q.shape[1])} bodies; "
                    f"collider references body column {maximum_body}"
                )
        synthetic_count = max(
            (-2 - int(value) for value in binding.body_columns.to_list() if int(value) <= -2),
            default=-1,
        ) + 1
        if synthetic_count:
            synthetic_poses = binding.synthetic_poses
            expected_shape = (sim_data.num_envs, synthetic_count, 7)
            if synthetic_poses is None or tuple(synthetic_poses.shape) != expected_shape:
                actual = None if synthetic_poses is None else tuple(synthetic_poses.shape)
                raise ValueError(f"XPBD synthetic collider poses require shape {expected_shape}, got {actual}")
            self.synthetic_poses = synthetic_poses
        else:
            self.synthetic_poses = ek.zeros(
                (sim_data.num_envs, 1, 7),
                dtype=ek.float32,
                device=self.desc.device,
            )
        self.body_q = body_q
        self.previous_body_q = ek.clone(body_q, device=self.desc.device)
        self.upload_collider_poses()

    def register_fields(self, sim_data: SimData) -> None:
        """Publish gathered positions and velocities as packed entity fields."""

        if self.positions is None or self.velocities is None or self.desc is None:
            raise RuntimeError("XPBD runtime is not initialized")
        for spec in self.desc.cloths:
            start, end = spec.point_range
            sim_data.register_field(
                spec.entity_path,
                "positions",
                self.positions[:, start:end],
                mode="packed_span",
                owner="xpbd",
            )
            sim_data.register_field(
                spec.entity_path,
                "velocities",
                self.velocities[:, start:end],
                mode="packed_span",
                owner="xpbd",
            )

    def upload_collider_poses(self) -> None:
        """Gather previous and current rigid collider points for Vera interpolation."""

        binding = None if self.desc is None else self.desc.collider_binding
        native = self.native_solver
        if binding is None or native is None:
            return
        if self.body_q is None or self.previous_body_q is None:
            return
        if self.synthetic_poses is None:
            raise RuntimeError("XPBD synthetic collider poses are not initialized")
        if self.collider_start is None or self.collider_end is None or self.collider_status is None:
            raise RuntimeError("XPBD collider buffers are not initialized")
        packed_count = int(self.collider_start.shape[0])
        ek.fill(self.collider_status, 0)
        for body_q, output in (
            (self.previous_body_q, self.collider_start),
            (self.body_q, self.collider_end),
        ):
            ek.launch(
                gather_collider_endpoints,
                dim=packed_count,
                args=[
                    body_q,
                    binding.body_columns,
                    binding.local_positions,
                    binding.static_positions,
                    self.synthetic_poses,
                    self.collider_status,
                    output,
                ],
                device=self.desc.device,
            )
        native.set_collider_pose(self.collider_start, self.collider_end)
        if (
            native.attachment_data is not None
            and self.positions_vec is not None
        ):
            row_count = int(np.prod(self.positions_vec.shape))
            ek.launch(
                rotate_attachment_offsets,
                dim=row_count,
                args=[
                    native.attachment_data.Active,
                    native.attachment_data.ColliderPoint,
                    native.attachment_data.Offset,
                    native.attachment_data.NextOffset,
                    binding.body_columns,
                    self.previous_body_q,
                    self.body_q,
                    self.synthetic_poses,
                    native.env_layout.point_env,
                ],
                device=self.desc.device,
            )
        ek.copy(self.previous_body_q, self.body_q)

    def step(self, *, dt: float) -> None:
        """Advance all packed ENV rows once and gather accepted state."""

        if self.native_solver is None or self.positions_vec is None or self.velocities_vec is None:
            raise RuntimeError("XPBD runtime is not initialized")
        if self.poison is not None:
            raise RuntimeError("XPBD runtime is poisoned") from self.poison
        try:
            self._apply_pending_attachment_mask()
            if self.desc is not None and self.desc.solver_options.use_graph:
                if self.graph is None:
                    self.graph = PackedXPBDGraph(self.native_solver)
                    self.graph.capture(dt)
                self.graph.replay()
            else:
                self.native_solver.step(dt)
            self.native_solver.gather_state(self.positions_vec, self.velocities_vec)
        except BaseException as exc:
            self.poison = exc
            raise

    def set_attachment(
        self,
        *,
        env_ids: tuple[int, ...],
        particle_ids_by_env: Mapping[int, Sequence[int]],
        parent_links_by_env: Mapping[int, Sequence[str]] | None = None,
    ) -> None:
        """Attach explicitly selected particles to the nearest allowed collider.

        ``particle_ids_by_env`` is already the authoritative capture result from
        the interaction layer. Reapplying a second distance scan in the native
        one-shot edge can miss particles because it observes a different
        collider/time snapshot. Build the active constraints directly from the
        same particle IDs and the current published collider positions instead.
        """

        if self.native_solver is None or self.desc is None or self.attachment_control is None:
            raise RuntimeError("XPBD runtime has no attachment channel")
        binding = self.desc.collider_binding
        attachment = self.native_solver.attachment_data
        if binding is None or attachment is None:
            raise RuntimeError("XPBD runtime has no collider attachment binding")
        point_count = int(self.desc.topology_template.point_count)
        env_count = int(self.attachment_control.shape[0])
        total_points = env_count * point_count
        capture = np.zeros((env_count, point_count), dtype=np.int32)
        active = np.zeros((env_count, point_count), dtype=np.int32)
        collider_points = np.zeros((env_count, point_count), dtype=np.int32)
        offsets = np.zeros((env_count, point_count, 3), dtype=np.float32)
        body_columns = binding.body_columns.to_numpy().reshape(-1)
        collider_starts = self.native_solver.env_layout.env_collider_start.to_numpy().reshape(-1)
        collider_count = int(self.native_solver.env_layout.collider_points_per_env)
        particle_positions = self.native_solver.solid_data.PrdP.to_numpy().reshape(
            env_count, point_count, 3
        )
        collider_positions = self.native_solver.collider_P.to_numpy().reshape(-1, 3)
        collider_status = (
            self.collider_status.to_numpy().reshape(env_count, collider_count)
            if self.collider_status is not None
            else np.zeros((env_count, collider_count), dtype=np.int32)
        )
        for env_id in env_ids:
            ids = np.asarray(particle_ids_by_env.get(env_id, ()), dtype=np.int64).reshape(-1)
            if ids.size == 0:
                continue
            if ids.min() < 0 or ids.max() >= point_count:
                raise ValueError(f"env {env_id} particle ids must lie in [0, {point_count})")
            ids = np.unique(ids)
            allowed = self._attachment_collider_points_for_parents(
                env_id,
                () if parent_links_by_env is None else parent_links_by_env.get(env_id, ()),
                body_columns,
                collider_starts,
                collider_count,
                collider_status,
            )
            if allowed.size == 0:
                raise ValueError(
                    f"env {env_id} attachment has no usable collider points"
                )
            collider_start = int(collider_starts[env_id])
            anchors = collider_positions[collider_start + allowed]
            points = particle_positions[env_id, ids]
            nearest = np.argmin(
                np.linalg.norm(points[:, None, :] - anchors[None, :, :], axis=2),
                axis=1,
            )
            capture[env_id, ids] = 1
            active[env_id, ids] = 1
            collider_points[env_id, ids] = allowed[nearest]
            offsets[env_id, ids] = points - anchors[nearest]

        ek.copy(
            attachment.CaptureMask,
            ek.array(capture.reshape(-1), dtype=ek.int32, device=self.desc.device),
        )
        ek.copy(
            attachment.Active,
            ek.array(active.reshape(-1), dtype=ek.int32, device=self.desc.device),
        )
        ek.copy(
            attachment.ColliderPoint,
            ek.array(
                collider_points.reshape(-1),
                dtype=ek.int32,
                device=self.desc.device,
            ),
        )
        ek.copy(
            attachment.Offset,
            ek.array(
                offsets.reshape(total_points, 3),
                dtype=ek.vec3,
                device=self.desc.device,
            ),
        )
        ek.copy(
            attachment.NextOffset,
            ek.array(
                offsets.reshape(total_points, 3),
                dtype=ek.vec3,
                device=self.desc.device,
            ),
        )
        ek.fill(attachment.Lambda, ek.vec3(0.0, 0.0, 0.0))

        self.attachment_control.fill(0)
        self.attachment_control[list(env_ids)] = 1
        control = ek.array(
            self.attachment_control,
            dtype=ek.int32,
            device=self.desc.device,
        )
        ek.copy(self.native_solver.grasp_mask, control)
        ek.copy(self.native_solver.prev_grasp_mask, control)
        self.pending_attachment_mask = False
        self.pending_attachment_edge = False

    def _attachment_collider_points_for_parents(
        self,
        env_id: int,
        parent_links: Sequence[str],
        body_columns: np.ndarray,
        collider_starts: np.ndarray,
        collider_count: int,
        collider_status: np.ndarray,
    ) -> np.ndarray:
        local = np.arange(collider_count, dtype=np.int64)
        # ``body_columns`` stores one collider template per environment. The
        # packed collider positions are offset by ``start``, while the body
        # metadata is addressed with the env-local collider index.
        columns = body_columns[:collider_count]
        allowed = local[
            (columns >= 0) & (collider_status[env_id] == 0)
        ]
        binding = None if self.desc is None else self.desc.collider_binding
        paths = () if binding is None else binding.body_paths_by_column
        if not parent_links or not paths:
            return allowed
        tokens: list[str] = []
        for parent in parent_links:
            base = str(parent).rsplit("/", 1)[-1].lower()
            if base.startswith("fl_") or "left" in base:
                tokens.extend(("fl_", "left"))
            if base.startswith("fr_") or "right" in base:
                tokens.extend(("fr_", "right"))
        if not tokens:
            return allowed
        matching = np.asarray(
            [
                column >= 0
                and int(column) < len(paths)
                and any(
                    str(paths[int(column)]).rsplit("/", 1)[-1]
                    .lower()
                    .startswith(token)
                    for token in tokens
                )
                for column in columns
            ],
            dtype=bool,
        )
        preferred = allowed[matching[allowed]]
        return preferred if preferred.size else allowed

    def release_attachment(self, *, env_ids: tuple[int, ...]) -> None:
        """Release the original Vera attachment group for selected environments."""

        if self.native_solver is None or self.attachment_control is None:
            raise RuntimeError("XPBD runtime has no attachment channel")
        attachment = self.native_solver.attachment_data
        if attachment is None:
            raise RuntimeError("XPBD runtime has no attachment buffers")
        point_count = int(self.desc.topology_template.point_count)
        env_count = int(self.attachment_control.shape[0])
        active = attachment.Active.to_numpy().reshape(env_count, point_count)
        collider_points = attachment.ColliderPoint.to_numpy().reshape(
            env_count, point_count
        )
        offset = attachment.Offset.to_numpy().reshape(
            env_count, point_count, 3
        )
        next_offset = attachment.NextOffset.to_numpy().reshape(
            env_count, point_count, 3
        )
        lambda_value = attachment.Lambda.to_numpy().reshape(
            env_count, point_count, 3
        )
        for env_id in env_ids:
            active[env_id] = 0
            collider_points[env_id] = 0
            offset[env_id] = 0.0
            next_offset[env_id] = 0.0
            lambda_value[env_id] = 0.0
        ek.copy(
            attachment.Active,
            ek.array(
                active.reshape(-1),
                dtype=ek.int32,
                device=self.desc.device,
            ),
        )
        ek.copy(
            attachment.ColliderPoint,
            ek.array(
                collider_points.reshape(-1),
                dtype=ek.int32,
                device=self.desc.device,
            ),
        )
        for target, values in (
            (attachment.Offset, offset),
            (attachment.NextOffset, next_offset),
            (attachment.Lambda, lambda_value),
        ):
            ek.copy(
                target,
                ek.array(
                    values.reshape(-1, 3),
                    dtype=ek.vec3,
                    device=self.desc.device,
                ),
            )
        self.attachment_control[list(env_ids)] = 0
        control = ek.array(
            self.attachment_control,
            dtype=ek.int32,
            device=self.desc.device,
        )
        ek.copy(self.native_solver.grasp_mask, control)
        ek.copy(self.native_solver.prev_grasp_mask, control)
        self.pending_attachment_mask = False
        self.pending_attachment_edge = False

    def _apply_pending_attachment_mask(self) -> None:
        """Apply mask changes after current rigid collider poses are uploaded."""

        if not self.pending_attachment_mask:
            return
        if self.native_solver is None or self.attachment_control is None:
            raise RuntimeError("XPBD runtime has no attachment channel")
        if self.pending_attachment_edge:
            self.native_solver.set_grasp_mask(
                ek.zeros(
                    (self.attachment_control.shape[0],),
                    dtype=ek.int32,
                    device=self.desc.device,
                )
            )
        self.native_solver.set_grasp_mask(
            ek.array(self.attachment_control, dtype=ek.int32, device=self.desc.device)
        )
        self.pending_attachment_mask = False
        self.pending_attachment_edge = False

    def set_episode_state(
        self,
        *,
        env_ids: tuple[int, ...],
        positions,
        velocities=None,
        entity_path: str | None = None,
    ) -> None:
        """Stage particle state used by the next masked episode reset."""

        if self.native_solver is None or self.desc is None:
            raise RuntimeError("XPBD runtime is not initialized")
        selected = tuple(int(env_id) for env_id in env_ids)
        if not selected:
            return
        env_count = int(self.desc.env_origins.shape[0])
        if any(env_id < 0 or env_id >= env_count for env_id in selected):
            raise ValueError(f"env_ids must lie in [0, {env_count})")
        if len(set(selected)) != len(selected):
            raise ValueError("env_ids must be unique")
        if entity_path is None:
            if len(self.desc.cloths) != 1:
                raise ValueError(
                    "entity_path is required for a multi-cloth XPBD template"
                )
            cloth = self.desc.cloths[0]
        else:
            matching = [
                spec for spec in self.desc.cloths if spec.entity_path == entity_path
            ]
            if len(matching) != 1:
                raise KeyError(
                    f"Unknown XPBD cloth entity {entity_path!r}; "
                    f"available={[spec.entity_path for spec in self.desc.cloths]}"
                )
            cloth = matching[0]
        start, end = cloth.point_range
        point_count = end - start

        target_device = self.desc.device
        expected = (len(selected), point_count, 3)
        position_host = np.asarray(positions, dtype=np.float32)
        if tuple(position_host.shape) != expected:
            raise ValueError(
                f"episode positions must have shape {expected}, "
                f"got {tuple(position_host.shape)}"
            )
        if not bool(np.isfinite(position_host).all()):
            raise ValueError("episode positions must contain only finite values")
        position_values = ek.array(position_host, dtype=ek.float32, device=target_device)
        if velocities is None:
            velocity_values = ek.zeros(expected, dtype=ek.float32, device=target_device)
        else:
            velocity_host = np.asarray(velocities, dtype=np.float32)
            if tuple(velocity_host.shape) != expected:
                raise ValueError(
                    f"episode velocities must have shape {expected}, "
                    f"got {tuple(velocity_host.shape)}"
                )
            if not bool(np.isfinite(velocity_host).all()):
                raise ValueError("episode velocities must contain only finite values")
            velocity_values = ek.array(velocity_host, dtype=ek.float32, device=target_device)

        total_points = int(self.desc.topology_template.point_count)
        for target, values in (
            (self.native_solver.EpisodePosition, position_values),
            (self.native_solver.EpisodeVelocity, velocity_values),
        ):
            if int(target.nbytes) != env_count * total_points * 3 * 4:
                raise RuntimeError("Vera episode state has an unexpected point count")
            packed = target.view(ek.float32, shape=(env_count, total_points, 3))
            for row_index, env_id in enumerate(selected):
                ek.copy(packed[env_id, start:end, :], values[row_index])
        ek.synchronize(target_device)

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Reset selected ENV rows and refresh gathered state."""

        if self.native_solver is None or self.reset_mask is None:
            raise RuntimeError("XPBD runtime is not initialized")
        if self.positions_vec is None or self.velocities_vec is None:
            raise RuntimeError("XPBD state buffers are not initialized")
        if self.poison is not None:
            raise RuntimeError("XPBD runtime is poisoned") from self.poison
        values = [0] * int(self.reset_mask.shape[0])
        for env_id in env_ids:
            values[env_id] = 1
        self.reset_mask.assign(values)
        self.native_solver.reset(self.reset_mask)
        if self.attachment_control is not None:
            self.attachment_control[list(env_ids)] = 0
            self.pending_attachment_mask = True
            self.pending_attachment_edge = False
        self.native_solver.gather_state(self.positions_vec, self.velocities_vec)
        if self.body_q is not None and self.previous_body_q is not None:
            ek.copy(self.previous_body_q, self.body_q)

    def status(self) -> int:
        """Return a rollout-boundary status combining native and collider failures."""

        if self.native_solver is None:
            raise RuntimeError("XPBD runtime is not initialized")
        status = int(self.native_solver.status())
        if status != 0:
            return status
        if self.collider_status is not None and any(int(value) != 0 for value in self.collider_status.to_list()):
            return 1
        return 0

    def close(self) -> None:
        """Release graph and native resources."""

        if self.graph is not None:
            self.graph.close()
            self.graph = None
        if self.native_solver is not None:
            self.native_solver.close()
        self.native_solver = None
        self.attachment_control = None
        self.pending_attachment_mask = False
        self.pending_attachment_edge = False
        self.desc = None
        self.positions = None
        self.velocities = None
        self.positions_vec = None
        self.velocities_vec = None
        self.reset_mask = None
        self.body_q = None
        self.previous_body_q = None
        self.synthetic_poses = None
        self.collider_start = None
        self.collider_end = None
        self.collider_status = None


def bind_runtime_fields(runtime: XPBDRuntime, sim_data: SimData) -> None:
    """Publish XPBDRuntime-owned packed fields into SimData."""

    runtime.register_fields(sim_data)


__all__ = ["XPBDRuntime", "bind_runtime_fields"]
