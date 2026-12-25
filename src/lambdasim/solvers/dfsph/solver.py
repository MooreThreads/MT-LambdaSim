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

"""Multi-environment DOP DFSPH (with optional Weiler 2018 implicit viscosity) and single-ENV adapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import ektro as ek
import numpy as np

from lambdasim.assets.continuum.boundary import BoxBoundaryDeclaration
from lambdasim.assets.continuum.sampling import (
    BoxSampling,
    CylinderSampling,
    SphereSampling,
    VolumeSampling,
)
from lambdasim.assets.registry import Asset
from lambdasim.assets.rigid.primitives import CompiledEntity
from lambdasim.core.selection import AssetFilter
from lambdasim.core.types import SolverFieldSpec, StepContext
from lambdasim.solvers.couplers.rigid_continuum import (
    _publish_boundary_substep_transforms,
    _write_interpolated_boundary_motion,
    expand_per_env,
    register_particle_entity_fields,
    sync_masked_rigid_state,
)
from lambdasim.solvers.dfsph.compiler import _SPHBoundaryCouplingState, compile_dfsph_boundaries
from lambdasim.solvers.dfsph.options import DFSPHConfig, FluidParticleSource
from lambdasim.solvers.dfsph.volume_sampling import sample_volume_source
from lambdasim.solvers.protocol import BaseSolver


@dataclass(slots=True)
class _SPHContainerFluidSpan:
    span_offset: int
    span_count: int
    local_positions: Any
    local_velocities: Any
    init_active: Any
    body_q: Any
    body_cols: Any


@ek.kernel
def _restore_container_fluid_span_kernel(
    local_positions: ek.array[ek.vec3],
    local_velocities: ek.array[ek.vec3],
    init_active: ek.array[ek.int32],
    body_q: ek.array3d[ek.float32],
    body_cols: ek.array[ek.int32],
    reset_mask: ek.array[ek.int32],
    env_capacity: int,
    span_offset: int,
    span_count: int,
    positions: ek.array[ek.vec3],
    velocities: ek.array[ek.vec3],
    active: ek.array[ek.int32],
):
    env, local_idx = ek.tid()
    if reset_mask[env] == 0:
        return
    dst = env * env_capacity + span_offset + local_idx
    src = env * span_count + local_idx
    col = body_cols[env]
    lp = local_positions[src]
    lv = local_velocities[src]
    if col >= 0:
        p = ek.vec3(body_q[env, col, 0], body_q[env, col, 1], body_q[env, col, 2])
        q = ek.quat(body_q[env, col, 3], body_q[env, col, 4], body_q[env, col, 5], body_q[env, col, 6])
        positions[dst] = p + ek.math.quat_rotate(q, lp)
        velocities[dst] = ek.math.quat_rotate(q, lv)
    else:
        positions[dst] = lp
        velocities[dst] = lv
    active[dst] = init_active[src]


@ek.kernel
def _restore_fluid_counts_kernel(
    initial: ek.array[ek.int32],
    counts: ek.array[ek.int32],
    mask: ek.array[ek.int32],
    num_envs: int,
):
    i = ek.tid()
    if mask[i % num_envs] != 0:
        counts[i] = initial[i]


@ek.kernel
def _restore_fluid_particles_kernel(
    init_positions: ek.array[ek.vec3],
    init_velocities: ek.array[ek.vec3],
    init_active: ek.array[ek.int32],
    reset_mask: ek.array[ek.int32],
    env_capacity: int,
    positions: ek.array[ek.vec3],
    velocities: ek.array[ek.vec3],
    active: ek.array[ek.int32],
):
    idx = ek.tid()
    env = idx // env_capacity
    if reset_mask[env] == 0:
        return
    positions[idx] = init_positions[idx]
    velocities[idx] = init_velocities[idx]
    active[idx] = init_active[idx]


@dataclass(frozen=True, slots=True)
class FluidCompileContext:
    """Explicit DFSPH description required by the single-ENV SolverSPH adapter."""

    fluid_dynamics_scene: Any
    """Native source volumes, initial particles and solid boundaries."""
    source_paths: tuple[str, ...] = ()
    """Scene entity paths registered as fluid sources."""
    boundary_paths: tuple[str, ...] = ()
    """Scene entity paths registered as solid boundaries."""


@dataclass(frozen=True, slots=True)
class SecondarySnapshot:
    """Active secondary particles of one environment, copied to host at observation time."""

    positions: np.ndarray
    """World-space centres [m]."""
    radii: np.ndarray
    """Effective physical radii [m]."""
    kind: np.ndarray
    """Wet foam (0), spray (1), bubble (2), or receiver surface carrier (3)."""


class DFSPHSolver(BaseSolver):
    """Advance and publish particle state via ACE DFSPH (multi-ENV DOP or single-ENV adapter)."""

    name = "dfsph"
    entity_kinds = frozenset({"fluid", "particle"})

    def __init__(
        self,
        backend: Any = None,
        *,
        compile_context: Any | None = None,
        config: DFSPHConfig | None = None,
    ) -> None:
        """Initialize a multi-environment ACE DFSPH solver or single-environment backend adapter."""
        if config is not None and backend is not None:
            raise ValueError("DFSPHSolver accepts either config (multi-env) or backend (single-env), not both")
        self.backend = backend
        self.compile_context = compile_context
        self.config = config
        self._sim_data = None
        self._sim: Any = None
        self._secondary: Any = None
        self._sim_params: Any = None
        self._solver_params: Any = None
        self._device: str | None = None
        self._num_envs: int = 0
        self._env_capacity: int = 0
        self._run_mask: Any = None
        self._run_mask_key: tuple | None = None
        self._boundary_capture = False
        self._boundary_graphs: dict[float, ek.Graph] = {}
        self._boundary_graph_key: tuple | None = None
        self._reset_mask: Any = None
        self._init_positions: Any = None
        self._init_velocities: Any = None
        self._init_active: Any = None
        self._coupling: _SPHBoundaryCouplingState | None = None
        self._container_spans: list[_SPHContainerFluidSpan] = []
        self._box_boundaries: list[Any] = []
        self._mesh_boundaries: list[dict[str, Any]] = []
        self._entity_counts: dict[str, Any] = {}
        self._packed_counts: ek.EkArray | None = None
        self._initial_counts: ek.EkArray | None = None
        if config is not None:
            self.supports_batch = True
            self.supports_selected_reset = True
            self.supports_selected_step = True
        else:
            self.supports_batch = False
            self.supports_selected_reset = False
            self.supports_selected_step = False

    def bind_box_boundary(
        self,
        lower: tuple[float, float, float],
        upper: tuple[float, float, float],
        *,
        wall_thickness: float | None = None,
        open_top: bool = False,
        name: str = "box_boundary",
    ) -> None:
        """Bind a static hollow-box AABB boundary baked into a single Field Volume Map.

        The interior cavity spans ``[lower, upper]``; by default all 6 faces are enclosed
        (set ``open_top=True`` for a 5-wall open-top container). Does not require a rigid solver.
        """
        self._box_boundaries.append(
            BoxBoundaryDeclaration(
                lower=tuple(float(v) for v in lower),
                upper=tuple(float(v) for v in upper),
                wall_thickness=None if wall_thickness is None else float(wall_thickness),
                open_top=bool(open_top),
                name=str(name),
            )
        )

    def bind_mesh_boundary(
        self,
        vertices: Any,
        triangles: Any,
        *,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        name: str = "mesh_boundary",
    ) -> None:
        """Bind a static closed triangle mesh boundary baked into a single Field Volume Map."""
        self._mesh_boundaries.append(
            {
                "vertices": np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
                "triangles": np.asarray(triangles, dtype=np.int32).reshape(-1, 3),
                "position": tuple(float(v) for v in position),
                "orientation": tuple(float(v) for v in orientation),
                "name": str(name),
            }
        )

    def bind_mesh_boundary_batch(self, rows, *, name: str = "mesh_boundary") -> None:
        """Bind one static slot with an env-local (mesh, pose) for each world.

        Each row is (vertices, triangles, position_xyz, orientation_xyzw).
        Unlike bind_mesh_boundary(), a single row is never broadcast.
        """
        meshes = []
        for vertices, triangles, position, orientation in rows:
            p, q = tuple(map(float, position)), tuple(map(float, orientation))
            if len(p) != 3 or len(q) != 4:
                raise ValueError(f"{name}: expected xyz and xyzw for each static mesh pose")
            meshes.append(dict(vertices=np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
                               triangles=np.asarray(triangles, dtype=np.int32).reshape(-1, 3),
                               position=p, orientation=q))
        if not meshes:
            raise ValueError(f"{name}: empty static mesh batch")
        self._mesh_boundaries.append(dict(name=str(name), rows=meshes))

    def field_specs(self, scene):
        """Declare the packed particle fields exposed by the solver."""
        del scene
        if self.config is not None:
            return (
                SolverFieldSpec("positions", (3,), storage_mode="packed_span"),
                SolverFieldSpec("velocities", (3,), storage_mode="packed_span"),
                SolverFieldSpec("active", (), storage_mode="packed_span"),
                SolverFieldSpec("count", (), storage_mode="row_slice"),
            )
        return tuple(
            SolverFieldSpec(name, tail, storage_mode="packed_span")
            for name, tail in [("positions", (3,)), ("velocities", (3,)), ("count", ()), ("mass", ())]
        )

    def finalize(self, scene, sim_data, compiled_rigid_by_env=()) -> None:
        """Build the fluid runtime and publish its canonical particle fields."""
        if self.config is not None:
            self._finalize_multi_env(scene, sim_data, compiled_rigid_by_env)
            return
        if sim_data.num_envs != 1:
            raise NotImplementedError("DFSPH supports one environment")
        if self.compile_context is None:
            raise NotImplementedError("DFSPH requires an explicit FluidCompileContext")
        bridge = SimpleNamespace(data={})
        self.backend.finalize__ektro(self.compile_context, 1, bridge)
        output = bridge.data.get(getattr(self.backend, "_output_group", "fluid"), {})
        entities = [entity for entity in scene.entities if entity.kind == "fluid"]
        for entity in entities:
            if len(entities) > 1:
                raise NotImplementedError(
                    "DFSPH multiple packed fluid entity offsets must be supplied by native runtime"
                )
            for name, key in [
                ("positions", "positions"),
                ("velocities", "velocities"),
                ("count", "ParticleCount"),
                ("mass", "mass"),
            ]:
                if key in output:
                    sim_data.register_field(entity.path, name, output[key], mode="packed_span", owner=self.name)
        self._sim_data = sim_data

    def _finalize_multi_env(self, scene, sim_data, compiled_rigid_by_env) -> None:
        from alphacore_ektro.fluid_dynamics.sph import dfsph as ace_dfsph
        from alphacore_ektro.fluid_dynamics.sph.data_types import SPHParticle_Data
        from alphacore_ektro.fluid_dynamics.sph.params import DFSPHParams, SPHBoundaryParams, SPHSimParams
        from alphacore_ektro.geometric.volume_maps import SegmentSweepParams

        cfg = self.config
        assert cfg is not None
        entities = [e for e in scene.entities if getattr(e, "solver", None) is self]
        if not entities:
            raise ValueError(
                "DFSPHSolver(config=...) requires at least one ParticleEntity added via scene.add_particles()"
            )

        num_envs = sim_data.num_envs
        origin = cfg.secondary_roi_origin
        if origin is not None and isinstance(origin[0], tuple) and len(origin) != num_envs:
            raise ValueError(f"secondary_roi_origin requires {num_envs} environment rows, got {len(origin)}")
        device = sim_data.device
        self._clear_boundary_graphs()
        self._num_envs = num_envs
        self._device = device
        self._sim_data = sim_data

        entity_spans: list[tuple[Any, int, int]] = []
        pos_parts: list[np.ndarray] = []
        vel_parts: list[np.ndarray] = []
        active_parts: list[np.ndarray] = []

        particle_radius = float(cfg.particle_radius)
        support_radius = float(cfg.support_radius) if cfg.support_radius is not None else 4.0 * particle_radius
        spacing = 2.0 * particle_radius
        vol_scale = float(getattr(cfg, "particle_volume_scale", 1.0))
        if vol_scale <= 0.0:
            raise ValueError(f"DFSPHConfig.particle_volume_scale must be > 0, got {vol_scale}")
        particle_mass = vol_scale * float(cfg.rest_density) * (spacing**3)

        self._container_spans = []
        cursor = 0
        for entity in entities:
            source = entity._spec.material
            if isinstance(source, VolumeSampling):
                loc_pos, loc_vel, loc_act, body_q_arr, body_cols_np = sample_volume_source(
                    source,
                    particle_radius=particle_radius,
                    num_envs=num_envs,
                    sim_data=sim_data,
                    compiled_rigid_by_env=compiled_rigid_by_env,
                    device=device,
                )
                count = int(loc_pos.shape[1])
                pos_parts.append(loc_pos)
                vel_parts.append(loc_vel)
                active_parts.append(loc_act)
                self._container_spans.append(
                    _SPHContainerFluidSpan(
                        span_offset=cursor,
                        span_count=count,
                        local_positions=ek.array(loc_pos.reshape(-1, 3), dtype=ek.vec3, device=device),
                        local_velocities=ek.array(loc_vel.reshape(-1, 3), dtype=ek.vec3, device=device),
                        init_active=ek.array(loc_act.reshape(-1), dtype=ek.int32, device=device),
                        body_q=body_q_arr,
                        body_cols=ek.array(body_cols_np, dtype=ek.int32, device=device),
                    )
                )
                entity_spans.append((entity, cursor, count))
                cursor += count
                continue
            if isinstance(source, (BoxSampling, SphereSampling, CylinderSampling)):
                pts, vels, _, _ = source.sample()
                source = FluidParticleSource(positions=pts, velocities=vels)
            if not isinstance(source, FluidParticleSource):
                raise TypeError(
                    f"entity {entity.path!r} source must be FluidParticleSource, "
                    "BoxSampling, SphereSampling, CylinderSampling, or VolumeSampling"
                )
            raw_pos = np.asarray(source.positions, dtype=np.float32)
            if raw_pos.ndim == 2 and raw_pos.shape[1] == 3:
                count = int(raw_pos.shape[0])
            elif raw_pos.ndim == 3 and raw_pos.shape[0] == num_envs and raw_pos.shape[2] == 3:
                count = int(raw_pos.shape[1])
            else:
                raise ValueError(f"entity {entity.path!r} positions must have shape (C, 3) or ({num_envs}, C, 3)")
            loc_pos = expand_per_env(source.positions, num_envs, count, (3,), np.float32)
            loc_vel = expand_per_env(
                0.0 if source.velocities is None else source.velocities, num_envs, count, (3,), np.float32
            )
            loc_act = expand_per_env(1 if source.active is None else source.active, num_envs, count, (), np.int32)
            pos_parts.append(loc_pos)
            vel_parts.append(loc_vel)
            active_parts.append(loc_act)
            if getattr(source, "container", None) is not None:
                c_ent = source.container
                c_binding = sim_data.binding(c_ent.path, "body_q")
                c_body_q = sim_data.storage(c_binding)
                c_col = int(c_binding.offsets[0]) if c_binding.offsets else -1
                c_cols = np.full((num_envs,), c_col, dtype=np.int32)
                self._container_spans.append(
                    _SPHContainerFluidSpan(
                        span_offset=cursor,
                        span_count=count,
                        local_positions=ek.array(loc_pos.reshape(-1, 3), dtype=ek.vec3, device=device),
                        local_velocities=ek.array(loc_vel.reshape(-1, 3), dtype=ek.vec3, device=device),
                        init_active=ek.array(loc_act.reshape(-1), dtype=ek.int32, device=device),
                        body_q=c_body_q,
                        body_cols=ek.array(c_cols, dtype=ek.int32, device=device),
                    )
                )
            entity_spans.append((entity, cursor, count))
            cursor += count

        env_capacity = cursor
        total_particles = num_envs * env_capacity
        self._env_capacity = env_capacity

        positions_np = np.concatenate(pos_parts, axis=1).reshape(total_particles, 3)
        velocities_np = np.concatenate(vel_parts, axis=1).reshape(total_particles, 3)
        active_np = np.concatenate(active_parts, axis=1).reshape(total_particles)

        pos_arr = ek.array(positions_np, dtype=ek.vec3, device=device)
        vel_arr = ek.array(velocities_np, dtype=ek.vec3, device=device)
        act_arr = ek.array(active_np, dtype=ek.int32, device=device)
        self._init_positions = ek.clone(pos_arr)
        self._init_velocities = ek.clone(vel_arr)
        self._init_active = ek.clone(act_arr)

        if self._container_spans:
            all_mask = ek.ones(num_envs, dtype=ek.int32, device=device)
            for span in self._container_spans:
                ek.launch(
                    _restore_container_fluid_span_kernel,
                    dim=(num_envs, span.span_count),
                    args=[
                        span.local_positions,
                        span.local_velocities,
                        span.init_active,
                        span.body_q,
                        span.body_cols,
                        all_mask,
                        env_capacity,
                        span.span_offset,
                        span.span_count,
                        pos_arr,
                        vel_arr,
                        act_arr,
                    ],
                    device=device,
                )

        particles = SPHParticle_Data(
            positions=pos_arr,
            velocities=vel_arr,
            active=act_arr,
            mass=ek.full(total_particles, particle_mass, dtype=ek.float32, device=device),
            radius=ek.full(total_particles, particle_radius, dtype=ek.float32, device=device),
            length=total_particles,
        )
        sim_params = SPHSimParams(
            rest_density=float(cfg.rest_density),
            particle_mass=particle_mass,
            particle_radius=particle_radius,
            support_radius=support_radius,
            viscosity=float(cfg.viscosity),
            surface_tension=float(cfg.surface_tension),
            surface_tension_model=cfg.surface_tension_model,
            surface_tension_boundary=float(cfg.surface_tension_boundary),
            gravity=scene.gravity,
            world_min=cfg.world_min,
            open_bottom=cfg.open_bottom,
            world_max=cfg.world_max,
            viscosity_model=cfg.viscosity_model,
            boundary_viscosity=float(cfg.boundary_viscosity),
            xsph_coefficient=float(cfg.xsph_coefficient),
            xsph_boundary_coefficient=float(cfg.xsph_boundary_coefficient),
        )
        sweep_params = SegmentSweepParams(
            max_samples=cfg.segment_sweep_max_samples,
            max_contacts=cfg.segment_sweep_max_contacts,
            safety_factor=cfg.segment_sweep_safety_factor,
            slop_radius_fraction=cfg.segment_sweep_slop_radius_fraction,
        )
        boundary_params = SPHBoundaryParams(
            kernel_radius=support_radius,
            sampling_mode=cfg.boundary_collision_mode,
            reaction_enabled=False,
            segment_sweep=sweep_params,
        )
        execution = cfg.adaptive_execution
        if execution == "graph":
            caps = ek.graph_capabilities(device)
            if not (caps.capture_replay and caps.conditional_graph):
                execution = "device"
        solver_params = DFSPHParams(
            adaptive_execution=execution,
            density_error_percent=float(cfg.density_error_percent),
            divergence_error_percent=float(cfg.divergence_error_percent),
            density_tolerance=float(cfg.density_tolerance),
            divergence_tolerance=float(cfg.divergence_tolerance),
            max_density_iterations=int(cfg.max_density_iterations),
            max_divergence_iterations=int(cfg.max_divergence_iterations),
            relaxation_factor=float(cfg.relaxation_factor),
            spatial_reorder_interval=int(cfg.spatial_reorder_interval),
            verlet_skin=float(cfg.verlet_skin),
            stagnation_patience=int(cfg.stagnation_patience),
        )

        viscosity_solver_params = None
        if cfg.viscosity_model == "weiler2018":
            from alphacore_ektro.fluid_dynamics.sph.viscosity.weiler2018 import WeilerSolveParams

            viscosity_solver_params = WeilerSolveParams(
                tolerance=float(cfg.viscosity_tolerance),
                max_iterations=int(cfg.viscosity_max_iterations),
                neighbors_per_particle=int(cfg.max_neighbors),
            )

        boundary_data = None
        if self.boundary_declarations or self._box_boundaries or self._mesh_boundaries:
            boundary_data, self._coupling = compile_dfsph_boundaries(
                scene=scene,
                sim_data=sim_data,
                compiled_rigid_by_env=compiled_rigid_by_env,
                boundary_declarations=self.boundary_declarations,
                box_boundaries=self._box_boundaries,
                mesh_boundaries=self._mesh_boundaries,
                num_envs=num_envs,
                total_particles=total_particles,
                support_radius=support_radius,
                spacing=spacing,
                device=device,
                boundary_collision_mode=cfg.boundary_collision_mode,
            )

        self._sim_params = sim_params
        self._solver_params = solver_params
        group_sizes = ()
        if cfg.open_bottom:
            group_sizes = tuple(size for _, _, size in entity_spans)
            self._packed_counts = ek.empty(num_envs * len(group_sizes), dtype=ek.int32, device=device)

        self._sim = ace_dfsph.create_sim_data(
            particles,
            boundary=boundary_data,
            boundary_params=boundary_params,
            segment_sweep_binding=None if self._coupling is None else self._coupling.segment_sweep_binding,
            sim_params=sim_params,
            solver_params=solver_params,
            device=device,
            num_envs=num_envs,
            max_neighbors=int(cfg.max_neighbors),
            active_counts=self._packed_counts,
            group_sizes=group_sizes,
            viscosity_solver_params=viscosity_solver_params,
        )
        ace_dfsph.initialize(self._sim, sim_params, solver_params)
        if cfg.secondary is not None:
            self._initialize_secondary(particles)

        self._run_mask = ek.ones(num_envs, dtype=ek.int32, device=device)
        self._run_mask_key = (self._run_mask, self._run_mask.ptr, frozenset(range(num_envs)))
        self._boundary_capture = self._coupling is not None and ek.graph_capabilities(device).capture_replay
        self._reset_mask = ek.zeros(num_envs, dtype=ek.int32, device=device)

        if self._coupling is not None:
            self._sample_boundaries(self._run_mask, alpha=1.0, reset_history=True)

        self._entity_counts = register_particle_entity_fields(
            sim_data,
            owner=self.name,
            entity_spans=entity_spans,
            packed_fields={
                "positions": pos_arr,
                "velocities": vel_arr,
                "active": act_arr,
            },
            active_np=active_np,
            num_envs=num_envs,
            env_capacity=env_capacity,
            device=device,
            packed_counts=self._packed_counts,
        )
        if self._packed_counts is not None:
            self._initial_counts = ek.clone(self._packed_counts)

    def _initialize_secondary(self, particles) -> None:
        from alphacore_ektro.fluid_dynamics.sph import secondary

        cfg = self.config
        params = cfg.secondary
        caps = ek.graph_capabilities(self._device)
        if params.execution != "device" and (
            not caps.capture_replay or (params.execution == "conditional_graph" and not caps.conditional_graph)
        ):
            params = replace(params, execution="device")
        if cfg.spatial_reorder_interval and (params.dissolved_gas is not None or params.impact_rate):
            raise ValueError("secondary gas and impact sources require spatial_reorder_interval=0")
        coupling = self._coupling
        boundary = (
            None
            if coupling is None
            else secondary.SecondaryBoundary_Data(
                coupling.map_pools, coupling.bodies, coupling.asset_ids, coupling.stride
            )
        )
        origin = None
        if cfg.secondary_roi_origin is not None:
            xyz = np.broadcast_to(cfg.secondary_roi_origin, (self._num_envs, 3)).copy()
            origin = ek.array(xyz, dtype=ek.vec3, device=self._device)
        incoming = ek.empty_like(particles.velocities) if params.impact_rate else None
        self._secondary = secondary.create_sim_data(
            particles,
            fluid_params=self._sim_params,
            params=params,
            num_envs=self._num_envs,
            boundary=boundary,
            pre_collision_velocities=incoming,
            roi_origin=origin,
        )
        secondary.initialize(self._secondary)

    @property
    def secondary_enabled(self) -> bool:
        """Return whether an initialized secondary pool is available for observation."""
        return self._secondary is not None

    def get_secondary_particles(self, *, env_id: int) -> SecondarySnapshot:
        """Copy only active slots of one enabled secondary system into an independent host snapshot."""
        sim = self._secondary
        if sim is None:
            raise RuntimeError("secondary particles require a finalized DFSPHSolver with secondary enabled")
        if not 0 <= env_id < self._num_envs:
            raise ValueError(f"secondary env_id {env_id} outside [0, {self._num_envs})")
        pool = sim.state
        capacity = sim.params.capacity
        row = slice(env_id * capacity, (env_id + 1) * capacity)
        active = pool.active[row].to_numpy() != 0
        positions = pool.positions[row].to_numpy()[active]
        radii = sim.params.radius * np.cbrt(pool.volume[row].to_numpy()[active])
        kind = pool.kind[row].to_numpy()[active]
        if sim.carriers is not None:
            capacity = sim.params.carriers.capacity
            row = slice(env_id * capacity, (env_id + 1) * capacity)
            active = sim.carriers.active[row].to_numpy() != 0
            positions = np.concatenate((positions, sim.carriers.positions[row].to_numpy()[active]))
            radii = np.concatenate((radii, sim.carriers.radius[row].to_numpy()[active]))
            kind = np.concatenate((kind, np.full(active.sum(), 3, dtype=kind.dtype)))
        return SecondarySnapshot(positions, radii, kind)

    def _sync_prev_rigid_state(self, mask: Any) -> None:
        if self._coupling is None or self._device is None:
            return
        c = self._coupling
        sync_masked_rigid_state(
            c.body_q,
            c.body_q_prev,
            c.body_qd,
            c.body_qd_prev,
            mask,
            num_envs=self._num_envs,
            device=self._device,
        )

    def _sample_boundaries(self, mask: Any, *, alpha: float, reset_history: bool = False) -> None:
        if self._coupling is None:
            return
        from alphacore_ektro.geometric.volume_maps import sample_grouped_field_maps

        c = self._coupling
        if c.body_q is not None and int(c.body_q.shape[1]) > 0:
            ek.launch(
                _write_interpolated_boundary_motion,
                dim=(self._num_envs, c.stride),
                args=[
                    c.body_q_prev,
                    c.body_q,
                    c.body_qd_prev,
                    c.body_qd,
                    c.source_rows,
                    c.body_columns,
                    c.body_from_mesh_pos,
                    c.body_from_mesh_quat,
                    c.asset_ids,
                    mask,
                    c.stride,
                    float(alpha),
                    c.pos_buf,
                    c.rot_buf,
                    c.bodies.linear_velocities,
                    c.bodies.angular_velocities,
                ],
                device=self._device,
            )
            ek.launch(
                _publish_boundary_substep_transforms,
                dim=self._num_envs * c.stride,
                args=[
                    c.pos_buf,
                    c.rot_buf,
                    mask,
                    c.stride,
                    int(reset_history),
                    c.bodies.previous_transforms,
                    c.bodies.transforms,
                ],
                device=self._device,
            )
        for slot_pool, ws in zip(c.map_pools, c.workspaces):
            sample_grouped_field_maps(
                slot_pool,
                self._sim.sph.particles.positions,
                ws,
                c.asset_ids,
                env_capacity=self._env_capacity,
                body_stride=c.stride,
            )

    def _clear_boundary_graphs(self) -> None:
        if self._boundary_graphs:
            ek.synchronize(self._device)
            for graph in self._boundary_graphs.values():
                graph.close()
            self._boundary_graphs.clear()
        self._boundary_graph_key = None

    def _prepare_boundary_graphs(self, substeps: int) -> None:
        # Check bindings once for all alphas. Keep the referenced arrays alive until the graphs close.
        c = self._coupling
        arrays = [
            self._sim.sph.particles.positions, self._run_mask, c.body_q_prev, c.body_q, c.body_qd_prev, c.body_qd,
            c.source_rows, c.body_columns, c.body_from_mesh_pos, c.body_from_mesh_quat, c.asset_ids, c.pos_buf,
            c.rot_buf, c.bodies.linear_velocities, c.bodies.angular_velocities, c.bodies.previous_transforms,
            c.bodies.transforms,
        ]
        fields = []
        for pool, ws in zip(c.map_pools, c.workspaces, strict=True):
            ws.require_live()
            b, s = ws.bodies, ws.samples
            arrays.extend((
                b.transforms, b.linear_velocities, b.angular_velocities, s.distance, s.gradient, s.volume,
                s.volume_gradient, s.boundary_points, s.normals, s.velocities, s.valid, s.body_ids,
            ))
            for asset in pool:
                arrays.append(asset.shape_pose)
                fields.append(asset.body_id)
                for field in (asset.distance_field, asset.volume_field):
                    arrays.append(field.values)
                    fields.append((
                        field, field.dtype, field.layout, bytes(field.resolution), bytes(field.xform),
                        bytes(field.voxel_size), bytes(field.ghost_size), field.distribution,
                    ))
        bindings = tuple(None if a is None else (a, a.ptr, a.shape, a.strides, a.dtype) for a in arrays)
        key = (
            self._sim_data.generation,
            self._num_envs,
            self._env_capacity,
            c.stride,
            substeps,
            bindings,
            tuple(fields),
        )
        if key != self._boundary_graph_key:
            self._clear_boundary_graphs()
            self._boundary_graph_key = key

    def _replay_boundary_sample(self, alpha: float) -> None:
        graph = self._boundary_graphs.get(alpha)
        if graph is None:
            with ek.ScopedCapture(device=self._device) as capture:
                self._sample_boundaries(self._run_mask, alpha=alpha)
            graph = capture.graph
            self._boundary_graphs[alpha] = graph
        ek.capture_launch(graph)

    def _restore_particles_for_mask(self, mask: Any) -> None:
        p = self._sim.sph.particles
        ek.launch(
            _restore_fluid_particles_kernel,
            dim=self._num_envs * self._env_capacity,
            args=[
                self._init_positions,
                self._init_velocities,
                self._init_active,
                mask,
                self._env_capacity,
                p.positions,
                p.velocities,
                p.active,
            ],
            device=self._device,
        )
        if self._packed_counts is not None:
            ek.launch(
                _restore_fluid_counts_kernel,
                dim=self._packed_counts.size,
                args=[self._initial_counts, self._packed_counts, mask, self._num_envs],
                device=self._device,
            )
        for span in self._container_spans:
            ek.launch(
                _restore_container_fluid_span_kernel,
                dim=(self._num_envs, span.span_count),
                args=[
                    span.local_positions,
                    span.local_velocities,
                    span.init_active,
                    span.body_q,
                    span.body_cols,
                    mask,
                    self._env_capacity,
                    span.span_offset,
                    span.span_count,
                    p.positions,
                    p.velocities,
                    p.active,
                ],
                device=self._device,
            )

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Restore the initial particle state of the selected environments."""
        if self._sim_data is None:
            raise RuntimeError("DFSPHSolver is not finalized")
        if self.config is not None:
            from alphacore_ektro.fluid_dynamics.sph import dfsph as ace_dfsph

            selected = set(env_ids)
            self._reset_mask.assign([int(r in selected) for r in range(self._num_envs)])
            self._restore_particles_for_mask(self._reset_mask)
            ace_dfsph.reset(self._sim, env_mask=self._reset_mask)
            if self._secondary is not None:
                from alphacore_ektro.fluid_dynamics.sph import secondary

                secondary.reset(self._secondary, env_mask=self._reset_mask)
            if self._coupling is not None:
                self._sync_prev_rigid_state(self._reset_mask)
                self._sample_boundaries(self._reset_mask, alpha=1.0, reset_history=True)
            return
        if env_ids != (0,):
            raise NotImplementedError("DFSPH reset supports env_ids=(0,)")
        callback = getattr(self.backend, "on_reset", None)
        if callable(callback):
            callback()

    def on_rigid_reset_synced(self, *, env_ids: tuple[int, ...]) -> None:
        """Re-sync container-bound particles and boundary pose history after rigid initial overrides."""
        if self._sim is None or self.config is None:
            return
        from alphacore_ektro.fluid_dynamics.sph import dfsph as ace_dfsph

        selected = set(env_ids)
        self._reset_mask.assign([int(r in selected) for r in range(self._num_envs)])
        if self._container_spans:
            self._restore_particles_for_mask(self._reset_mask)
            ace_dfsph.reset(self._sim, env_mask=self._reset_mask)
        if self._coupling is not None:
            self._sync_prev_rigid_state(self._reset_mask)
            self._sample_boundaries(self._reset_mask, alpha=1.0, reset_history=True)

    def upload_control(self, *, env_ids: tuple[int, ...]) -> None:
        """Leave particle inputs unchanged during the control phase."""
        return

    def set_execution_mask(self, env_ids: tuple[int, ...]) -> None:
        """Update the fixed-address device execution mask before replaying a coupled Graph."""
        if self._sim is None:
            raise RuntimeError("DFSPHSolver is not finalized")
        selected = frozenset(env_ids)
        key = (self._run_mask, self._run_mask.ptr, selected)
        if key != self._run_mask_key:
            self._run_mask.assign([int(r in selected) for r in range(self._num_envs)])
            self._run_mask_key = key

    def emit_step_stages(self, ctx: StepContext) -> None:
        """Emit pure device boundary-interpolation and DFSPH substep stages into an outer capture."""
        if self._secondary is not None:
            raise NotImplementedError("outer graph capture with ACE secondary particles is unsupported")
        # The outer graph owns capture; emit device stages instead of starting a nested ACE capture.
        self._advance_substeps(ctx, outer_capture=True)

    def _advance_substeps(self, ctx: StepContext, *, outer_capture: bool = False) -> None:
        from alphacore_ektro.fluid_dynamics.sph import dfsph as ace_dfsph

        sec = self._secondary
        if sec is not None:
            from alphacore_ektro.fluid_dynamics.sph import secondary

        if self._sim is None or self.config is None:
            raise RuntimeError("DFSPHSolver(config=...) is not finalized")
        substeps = max(1, int(self.config.substeps))
        substep_dt = float(ctx.dt) / substeps
        params = self._solver_params
        if outer_capture and params.adaptive_execution != "device":
            params = replace(params, adaptive_execution="device")
        mask_arg = None if self._num_envs == 1 else self._run_mask
        replay_boundaries = self._boundary_capture and not outer_capture
        if replay_boundaries:
            self._prepare_boundary_graphs(substeps)
        for j in range(1, substeps + 1):
            if replay_boundaries:
                self._replay_boundary_sample(j / substeps)
            elif self._coupling is not None:
                self._sample_boundaries(self._run_mask, alpha=j / substeps)
            if sec is not None and sec.pre_collision_velocities is not None:
                ek.copy(sec.pre_collision_velocities, sec.particles.velocities)
            ace_dfsph.step(
                self._sim,
                self._sim_params,
                params,
                substep_dt,
                execution_mask=mask_arg,
            )
            if sec is not None:
                secondary.step(sec, substep_dt, execution_mask=self._run_mask)
        if self._coupling is not None:
            self._sync_prev_rigid_state(self._run_mask)

    def step(self, ctx: StepContext):
        """Advance the fluid by the scene timestep [s]."""
        if self.config is not None:
            self.set_execution_mask(ctx.env_ids)
            self._advance_substeps(ctx)
            return
        if ctx.env_ids != (0,):
            raise ValueError("DFSPH supports ENV 0 only")
        self.backend.step__ektro(ctx)

    def close(self) -> None:
        """Release the particle solver and its field bindings."""
        self._clear_boundary_graphs()
        if self._secondary is not None:
            from alphacore_ektro.fluid_dynamics.sph import secondary

            ek.synchronize(self._device)
            secondary.release(self._secondary)
            self._secondary = None
        if self._sim is not None:
            from alphacore_ektro.fluid_dynamics.sph import dfsph as ace_dfsph

            ace_dfsph.release(self._sim)
            self._sim = None
        if callable(getattr(self.backend, "close", None)):
            self.backend.close()
        self._sim_data = None
        self._entity_counts.clear()
        self._packed_counts = None
        self._initial_counts = None


class FluidImporter:
    """Resolve fluid sources into a description for the particle solver."""

    def __init__(self, compiler: Callable[..., Any] | None = None) -> None:
        """Store an optional fluid source compiler callable."""
        self.compiler = compiler

    def compile(
        self,
        *,
        entity_path: str,
        asset: Asset | None,
        asset_filter: AssetFilter | None = None,
    ) -> CompiledEntity:
        """Compile a fluid entity source asset into a normalized compiled entity description."""
        if not isinstance(entity_path, str) or not entity_path.strip():
            raise ValueError("entity_path must be a non-empty string")
        if self.compiler is None:
            raise NotImplementedError("FluidImporter requires a native fluid compiler")
        return self.compiler(entity_path=entity_path, asset=asset, asset_filter=asset_filter)
