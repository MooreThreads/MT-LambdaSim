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

"""Multi-environment ACE explicit solid MPM-Lite adapter for LambdaSim v0.7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import ektro as ek
import numpy as np

from lambdasim.core.types import SolverFieldSpec, StepContext
from lambdasim.solvers.couplers.rigid_continuum import (
    _write_boundary_motion,
    bind_rigid_group_kinematics,
    expand_per_env,
    register_particle_entity_fields,
    resolve_rigid_boundary_meshes_by_env,
)
from lambdasim.solvers.mpm.options import MPMLiteConfig, SolidParticleSource
from lambdasim.solvers.protocol import BaseSolver


@runtime_checkable
class _SolidSampler(Protocol):
    @property
    def material_slot(self) -> int:
        ...

    def sample(self) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, float | np.ndarray]:
        """Return world positions [m], velocities [m/s], rest volumes [m^3] and masses [kg]."""
        ...


def _solid_source(source: object, entity_path: str) -> SolidParticleSource:
    if isinstance(source, SolidParticleSource):
        return source
    if not isinstance(source, _SolidSampler):
        raise TypeError(
            f"entity {entity_path!r} requires a SolidParticleSource or a sampler with sample() and material_slot"
        )
    positions, velocities, volumes, masses = source.sample()
    return SolidParticleSource(
        positions=positions,
        velocities=velocities,
        rest_volumes=volumes,
        masses=masses,
        material_slots=source.material_slot,
    )


@dataclass(slots=True)
class _RigidCouplingState:
    body_q: Any
    body_qd: Any
    source_rows: Any
    body_columns: Any
    local_origins: Any
    walls: Any
    stride: int


class MPMLiteSolver(BaseSolver):
    """Advance multi-environment solid MPM-Lite particles driven by one-way rigid boundaries."""

    name = "mpm_lite"
    entity_kinds = frozenset({"particle"})
    supports_batch = True
    supports_selected_reset = True
    supports_selected_step = True

    def __init__(self, config: MPMLiteConfig) -> None:
        """Initialize the explicit solid MPM-Lite solver adapter."""
        if not isinstance(config, MPMLiteConfig):
            raise TypeError("config must be an MPMLiteConfig")
        self.config = config
        self._sim: Any = None
        self._sim_data: Any = None
        self._device: str | None = None
        self._num_envs: int = 0
        self._env_capacity: int = 0
        self._run_mask: Any = None
        self._reset_mask: Any = None
        self._coupling: _RigidCouplingState | None = None
        self._entity_counts: dict[str, Any] = {}

    def field_specs(self, scene) -> tuple[SolverFieldSpec, ...]:
        """Declare the canonical packed particle fields published by MPM-Lite."""
        del scene
        return (
            SolverFieldSpec("positions", (3,), storage_mode="packed_span"),
            SolverFieldSpec("velocities", (3,), storage_mode="packed_span"),
            SolverFieldSpec("active", (), storage_mode="packed_span"),
            SolverFieldSpec("rest_volume", (), storage_mode="packed_span"),
            SolverFieldSpec("count", (), storage_mode="row_slice"),
        )

    def finalize(self, scene, sim_data, compiled_rigid_by_env) -> None:
        """Compile particle sources and rigid SDF boundaries, and register canonical fields."""
        from alphacore_ektro.mpm.data_types import MPMParticle_Data
        from alphacore_ektro.mpm import create_grid
        from alphacore_ektro.solid_dynamics import mpm as ace_mpm
        from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialStateView, SolidMPMParams

        entities = [e for e in scene.entities if getattr(e, "solver", None) is self]
        if not entities:
            raise ValueError("MPMLiteSolver requires at least one ParticleEntity added via scene.add_particles()")

        num_envs = sim_data.num_envs
        device = sim_data.device
        self._num_envs = num_envs
        self._device = device
        self._sim_data = sim_data

        entity_spans: list[tuple[Any, int, int]] = []
        pos_parts: list[np.ndarray] = []
        vel_parts: list[np.ndarray] = []
        vol_parts: list[np.ndarray] = []
        mass_parts: list[np.ndarray] = []
        slot_parts: list[np.ndarray] = []
        active_parts: list[np.ndarray] = []

        cursor = 0
        for entity in entities:
            source = _solid_source(entity._spec.material, entity.path)
            raw_pos = np.asarray(source.positions, dtype=np.float32)
            if raw_pos.ndim == 2 and raw_pos.shape[1] == 3:
                count = int(raw_pos.shape[0])
            elif raw_pos.ndim == 3 and raw_pos.shape[0] == num_envs and raw_pos.shape[2] == 3:
                count = int(raw_pos.shape[1])
            else:
                raise ValueError(f"entity {entity.path!r} positions must have shape (C, 3) or ({num_envs}, C, 3)")

            pos_parts.append(expand_per_env(source.positions, num_envs, count, (3,), np.float32))
            vel_parts.append(
                expand_per_env(
                    0.0 if source.velocities is None else source.velocities, num_envs, count, (3,), np.float32
                )
            )
            vol_parts.append(expand_per_env(source.rest_volumes, num_envs, count, (), np.float32))
            mass_parts.append(expand_per_env(source.masses, num_envs, count, (), np.float32))
            slot_parts.append(expand_per_env(source.material_slots, num_envs, count, (), np.int32))
            active_parts.append(
                expand_per_env(1 if source.active is None else source.active, num_envs, count, (), np.int32)
            )
            entity_spans.append((entity, cursor, count))
            cursor += count

        env_capacity = cursor
        total_particles = num_envs * env_capacity
        self._env_capacity = env_capacity

        positions = np.concatenate(pos_parts, axis=1).reshape(total_particles, 3)
        velocities = np.concatenate(vel_parts, axis=1).reshape(total_particles, 3)
        rest_volumes = np.concatenate(vol_parts, axis=1).reshape(total_particles)
        masses = np.concatenate(mass_parts, axis=1).reshape(total_particles)
        material_slots = np.concatenate(slot_parts, axis=1).reshape(total_particles)
        active = np.concatenate(active_parts, axis=1).reshape(total_particles)

        eye_f = np.broadcast_to(np.eye(3, dtype=np.float32), (total_particles, 3, 3)).copy()
        particles = MPMParticle_Data(
            Length=total_particles,
            positions=ek.array(positions, dtype=ek.vec3, device=device),
            velocities=ek.array(velocities, dtype=ek.vec3, device=device),
            affine=ek.zeros(total_particles, dtype=ek.mat33, device=device),
            mass=ek.array(masses, dtype=ek.float32, device=device),
            rest_volume=ek.array(rest_volumes, dtype=ek.float32, device=device),
            active=ek.array(active, dtype=ek.int32, device=device),
        )
        material_state = SolidMaterialStateView(
            material_slot=ek.array(material_slots, dtype=ek.int32, device=device),
            elastic_F=ek.array(eye_f, dtype=ek.mat33, device=device),
            logJp=ek.zeros(total_particles, dtype=ek.float32, device=device),
        )
        dx = float(self.config.grid_spacing)
        if self.config.grid_origin is None or self.config.grid_resolution is None:
            pad = 4.0 * dx
            lo = positions.min(axis=0) - pad
            hi = positions.max(axis=0) + pad
            origin = tuple(float(v) for v in lo) if self.config.grid_origin is None else self.config.grid_origin
            if self.config.grid_resolution is None:
                res = tuple(max(8, int(np.ceil((hi[i] - origin[i]) / dx))) for i in range(3))
            else:
                res = self.config.grid_resolution
        else:
            origin = self.config.grid_origin
            res = self.config.grid_resolution
        grid = create_grid(
            res,
            spacing=dx,
            origin=origin,
        )
        table = ace_mpm.create_material_table(list(self.config.materials), device=device)
        execution = self.config.execution
        if execution == "graph":
            caps = ek.graph_capabilities(device)
            if not (caps.capture_replay and caps.capture_module_load and caps.capture_safe_memcpy):
                execution = "eager"
        params = SolidMPMParams(
            gravity=ek.vec3(*scene.gravity),
            max_substep_dt=self.config.max_substep_dt,
            max_substeps=self.config.max_substeps,
            enable_reset=self.config.enable_reset,
            reorder_interval=self.config.reorder_interval,
            execution=execution,
        )

        boundary_pool = None
        rigid_boundary = None
        if self.boundary_declarations:
            boundary_pool, rigid_boundary, self._coupling = self._compile_boundaries(
                scene, sim_data, compiled_rigid_by_env, num_envs, device
            )

        self._sim = ace_mpm.create_sim_data(
            particles,
            grid,
            None,
            table,
            material_state,
            params,
            device=device,
            num_envs=num_envs,
            max_blocks_per_group=self.config.max_blocks_per_group,
            boundary_pool=boundary_pool,
            rigid_boundary=rigid_boundary,
        )
        ace_mpm.initialize(self._sim)

        self._run_mask = ek.ones(num_envs, dtype=ek.int32, device=device)
        self._reset_mask = ek.zeros(num_envs, dtype=ek.int32, device=device)

        if self._coupling is not None:
            self._publish_boundary_motion(self._run_mask)

        self._entity_counts = register_particle_entity_fields(
            sim_data,
            owner=self.name,
            entity_spans=entity_spans,
            packed_fields={
                "positions": particles.positions,
                "velocities": particles.velocities,
                "active": particles.active,
                "rest_volume": particles.rest_volume,
            },
            active_np=active,
            num_envs=num_envs,
            env_capacity=env_capacity,
            device=device,
        )

    def _compile_boundaries(self, scene, sim_data, compiled_rigid_by_env, num_envs: int, device: str):
        from alphacore_ektro.geometric.sdf import (
            TriangleMeshView,
            build_sdf,
            create_field,
            create_workspace,
            pack_sdf_assets,
            read_report,
        )
        from alphacore_ektro.mpm.data_types import MultiEnvRigidBoundaryView
        from scipy.spatial.transform import Rotation

        if not compiled_rigid_by_env:
            raise RuntimeError("MPMLiteSolver.bind_boundary requires a compiled rigid scene")

        sdf_fields: list[Any] = []
        baked_by_key: dict[tuple[Any, ...], int] = {}
        per_slot_cols: list[list[int]] = []
        per_slot_coms: list[list[tuple[float, float, float]]] = []
        per_slot_aids: list[list[int]] = []
        per_slot_modes: list[int] = []
        per_slot_frictions: list[float] = []
        per_slot_thicknesses: list[float] = []
        body_q = None
        body_qd = None

        voxel = self.config.sdf_voxel_size if self.config.sdf_voxel_size is not None else self.config.grid_spacing
        pad = float(self.config.sdf_padding)

        for decl in self.boundary_declarations:
            pose_binding, body_q, body_qd = bind_rigid_group_kinematics(
                sim_data,
                decl.rigid_entity,
                body_q=body_q,
                body_qd=body_qd,
                solver_name="MPMLiteSolver",
            )
            env_entries = resolve_rigid_boundary_meshes_by_env(
                scene=scene,
                rigid_entity=decl.rigid_entity,
                pose_binding=pose_binding,
                compiled_rigid_by_env=compiled_rigid_by_env,
                num_envs=num_envs,
                asset_filter=decl.filter,
                preferred_roles=("fluid_collision",),
                allow_geo_domain=True,
            )

            mode = int(self.config.boundary_mode if decl.mode is None else decl.mode)
            friction = float(self.config.boundary_friction if decl.friction is None else decl.friction)
            thickness = float(self.config.boundary_thickness if decl.thickness is None else decl.thickness)

            local_slot_count = len(env_entries[0])
            for local_slot in range(local_slot_count):
                cols_env: list[int] = []
                coms_env: list[tuple[float, float, float]] = []
                aids_env: list[int] = []
                for env_id in range(num_envs):
                    entry = env_entries[env_id][local_slot]
                    bake_key = (
                        entry.cache_key,
                        entry.body_col == -1,
                        entry.body_from_mesh_pos,
                        entry.body_from_mesh_quat,
                        entry.com,
                    )
                    aid = baked_by_key.get(bake_key)
                    if aid is None:
                        verts = entry.verts
                        if entry.has_local_pose:
                            rot = Rotation.from_quat(entry.body_from_mesh_quat).as_matrix().astype(np.float32)
                            verts = verts @ rot.T + np.asarray(entry.body_from_mesh_pos, dtype=np.float32)[None, :]
                        if entry.body_col != -1:
                            verts = verts - np.asarray(entry.com, dtype=np.float32)[None, :]
                        lo = verts.min(axis=0) - pad
                        hi = verts.max(axis=0) + pad
                        res = tuple(max(2, int(np.ceil((hi[i] - lo[i]) / voxel))) for i in range(3))
                        field = create_field(
                            res,
                            tuple(float(v) for v in lo),
                            (float(voxel), float(voxel), float(voxel)),
                            device=device,
                        )
                        mesh_view = TriangleMeshView(
                            positions=ek.array(
                                np.ascontiguousarray(verts, dtype=np.float32), dtype=ek.vec3, device=device
                            ),
                            triangles=ek.array(entry.tris, dtype=ek.vec3i, device=device),
                        )
                        ws = create_workspace(mesh_view, field)
                        build_sdf(mesh_view, field, ws)
                        report = read_report(ws)
                        if report["status"] != 0:
                            raise RuntimeError(f"SDF bake failed for {entry.name!r}: {report}")
                        aid = len(sdf_fields)
                        sdf_fields.append(field)
                        baked_by_key[bake_key] = aid
                    cols_env.append(entry.body_col)
                    coms_env.append(entry.com if entry.body_col != -1 else (0.0, 0.0, 0.0))
                    aids_env.append(aid)
                per_slot_cols.append(cols_env)
                per_slot_coms.append(coms_env)
                per_slot_aids.append(aids_env)
                per_slot_modes.append(mode)
                per_slot_frictions.append(friction)
                per_slot_thicknesses.append(thickness)

        pool = pack_sdf_assets(sdf_fields, device=device)
        stride = len(per_slot_cols)
        total_slots = num_envs * stride

        flat_cols: list[int] = []
        flat_coms: list[tuple[float, float, float]] = []
        flat_aids: list[int] = []
        for env_id in range(num_envs):
            for s in range(stride):
                flat_cols.append(per_slot_cols[s][env_id])
                flat_coms.append(per_slot_coms[s][env_id])
                flat_aids.append(per_slot_aids[s][env_id])

        walls = MultiEnvRigidBoundaryView(
            num_envs=num_envs,
            body_stride=stride,
            body_asset_id=ek.array(flat_aids, dtype=ek.int32, device=device),
            body_pos=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_quat=ek.array([(0.0, 0.0, 0.0, 1.0)] * total_slots, dtype=ek.vec4, device=device),
            body_lin_vel=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_ang_vel=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_friction=ek.array(per_slot_frictions * num_envs, dtype=ek.float32, device=device),
            body_mode=ek.array(per_slot_modes * num_envs, dtype=ek.int32, device=device),
            body_thickness=ek.array(per_slot_thicknesses * num_envs, dtype=ek.float32, device=device),
            body_force_out=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_torque_out=ek.zeros(total_slots, dtype=ek.vec3, device=device),
        )
        coupling = _RigidCouplingState(
            body_q=body_q,
            body_qd=body_qd,
            source_rows=ek.array(tuple(range(num_envs)), dtype=ek.int32, device=device),
            body_columns=ek.array(flat_cols, dtype=ek.int32, device=device),
            local_origins=ek.array(flat_coms, dtype=ek.vec3, device=device),
            walls=walls,
            stride=stride,
        )
        return pool, walls, coupling

    def _publish_boundary_motion(self, mask: Any) -> None:
        if self._coupling is None:
            return
        c = self._coupling
        ek.launch(
            _write_boundary_motion,
            dim=(self._num_envs, c.stride),
            args=[
                c.body_q,
                c.body_qd,
                c.source_rows,
                c.body_columns,
                c.local_origins,
                c.walls.body_asset_id,
                mask,
                c.stride,
                c.walls.body_pos,
                c.walls.body_quat,
                c.walls.body_lin_vel,
                c.walls.body_ang_vel,
            ],
            device=self._device,
        )

    def set_execution_mask(self, env_ids: tuple[int, ...]) -> None:
        """Update the fixed-address device execution mask before replaying a coupled Graph."""
        if self._sim is None:
            raise RuntimeError("MPMLiteSolver is not finalized")
        selected = set(env_ids)
        self._run_mask.assign([int(r in selected) for r in range(self._num_envs)])

    def emit_step_stages(self, ctx: StepContext) -> None:
        """Emit pure device boundary-motion and grouped MPM frame stages into an outer capture."""
        from alphacore_ektro.solid_dynamics import mpm as ace_mpm

        if self._sim is None:
            raise RuntimeError("MPMLiteSolver is not finalized")
        self._publish_boundary_motion(self._run_mask)
        ace_mpm.emit_step_stages(self._sim, frame_dt=ctx.dt, execution_mask=self._run_mask)

    def step(self, ctx: StepContext) -> None:
        """Advance solid MPM-Lite particles for the selected environments."""
        from alphacore_ektro.solid_dynamics import mpm as ace_mpm

        if self._sim is None:
            raise RuntimeError("MPMLiteSolver is not finalized")
        selected = set(ctx.env_ids)
        self._run_mask.assign([int(r in selected) for r in range(self._num_envs)])
        self._publish_boundary_motion(self._run_mask)
        mask_arg = None if self._sim.block_topology is None else self._run_mask
        ace_mpm.step(self._sim, frame_dt=ctx.dt, execution_mask=mask_arg)

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Restore the initial solid particle and material snapshot for selected environments."""
        from alphacore_ektro.solid_dynamics import mpm as ace_mpm

        if self._sim is None:
            raise RuntimeError("MPMLiteSolver is not finalized")
        selected = set(env_ids)
        self._reset_mask.assign([int(r in selected) for r in range(self._num_envs)])
        self._publish_boundary_motion(self._reset_mask)
        mask_arg = None if self._sim.block_topology is None else self._reset_mask
        ace_mpm.reset(self._sim, env_mask=mask_arg)

    def close(self) -> None:
        """Release the MPM-Lite runtime and clear solver state."""
        if self._sim is not None:
            from alphacore_ektro.solid_dynamics import mpm as ace_mpm

            ace_mpm.release(self._sim)
            self._sim = None
        self._coupling = None
        self._sim_data = None
        self._entity_counts.clear()
