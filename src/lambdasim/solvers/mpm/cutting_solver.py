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

"""Multi-environment ACE TLMPM-Lite cutting solver adapter for LambdaSim v0.7."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import ektro as ek
import numpy as np

from lambdasim.assets.continuum.boundary import box_primitive_mesh
from lambdasim.assets.continuum.sampling import BoxSampling, CylinderSampling, SphereSampling
from lambdasim.core.types import SolverFieldSpec, StepContext
from lambdasim.solvers.couplers.rigid_continuum import (
    _write_interpolated_boundary_motion,
    bind_rigid_group_kinematics,
    expand_per_env,
    register_particle_entity_fields,
    resolve_rigid_boundary_meshes_by_env,
    sync_masked_rigid_state,
)
from lambdasim.solvers.mpm.cutting_options import CuttingConfig, CuttingToolDeclaration
from lambdasim.solvers.mpm.options import SolidParticleSource
from lambdasim.solvers.protocol import BaseSolver


@dataclass(slots=True)
class _CuttingCouplingState:
    body_q: Any
    body_qd: Any
    body_q_prev: Any
    body_qd_prev: Any
    source_rows: Any
    body_columns: Any
    body_from_mesh_pos: Any
    body_from_mesh_quat: Any
    asset_ids: Any
    bodies: Any
    pool: Any
    stride: int
    tool_slots_by_decl: list[list[int]]


@ek.kernel
def _set_cut_index_batch_kernel(
    cut_index_col: ek.array[ek.int32],
    code_digit_col: ek.array[ek.int32],
    env_mask: ek.array[ek.int32],
    tool_count: ek.int32,
    slot: ek.int32,
    cut_index: ek.int32,
    code_digit: ek.int32,
) -> None:
    e = ek.int32(ek.tid())
    if env_mask[e] == 0:
        return
    g = e * tool_count + slot
    cut_index_col[g] = cut_index
    code_digit_col[g] = code_digit


class MPMCuttingSolver(BaseSolver):
    """Advance multi-environment elastic TLMPM-Lite solids with persistent side-code cutting.

    Wraps ACE's ``solid_dynamics.cutting`` TL-Lite runtime (``bind_lite_tick``,
    ``launch_lite_substep``, and ``reset_lite_tick``) and couples MuJoCo rigid bodies as either:
    - analytical particle-level box tools/colliders via ``bind_cutting_tool(...)``, or
    - grid-node SDF boundaries via ``bind_boundary(...)``.
    """

    name = "mpm_cutting"
    entity_kinds = frozenset({"particle"})
    supports_batch = True
    supports_selected_reset = True
    supports_selected_step = True

    def __init__(self, config: CuttingConfig) -> None:
        """Initialize the TLMPM-Lite cutting solver adapter with its validated configuration."""
        if not isinstance(config, CuttingConfig):
            raise TypeError("config must be a CuttingConfig")
        self.config = config
        self._tool_declarations: list[CuttingToolDeclaration] = []
        self._workspace: Any = None
        self._sim_data: Any = None
        self._device: str | None = None
        self._num_envs: int = 0
        self._env_capacity: int = 0
        self._gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
        self._scene_gravity_ready: bool = False
        self._run_mask: Any = None
        self._reset_mask: Any = None
        self._cmd_mask: Any = None
        self._coupling: _CuttingCouplingState | None = None
        self._entity_counts: dict[str, Any] = {}
        self._step_graph: Any = None
        self._step_execution = "eager"
        self._step_graph_key: tuple | None = None
        self._tick_dt: float = 0.0
        self._tool_count: int = 0
        self._max_blocks_per_group: int = 0

    @property
    def tool_declarations(self) -> tuple[CuttingToolDeclaration, ...]:
        """Return declared cutting tool / analytical box collider bindings."""
        return tuple(self._tool_declarations)

    def bind_cutting_tool(
        self,
        rigid_entity,
        *,
        filter=None,
        half_extents: tuple[float, float, float] | None = None,
        cut_index: int = -1,
        cutting_energy: float = 0.5,
        sharpness: float = 0.9,
        friction: float | None = None,
    ) -> int:
        """Bind a rigid entity as an analytical box tool/collider before finalize.

        Returns the declaration handle index (for ``set_tool_cut_index``).
        """
        decl = CuttingToolDeclaration(
            rigid_entity=rigid_entity,
            filter=filter,
            half_extents=half_extents,
            cut_index=cut_index,
            cutting_energy=cutting_energy,
            sharpness=sharpness,
            friction=friction,
        )
        self._tool_declarations.append(decl)
        return len(self._tool_declarations) - 1

    def field_specs(self, scene) -> tuple[SolverFieldSpec, ...]:
        """Declare canonical packed particle and side-code fields published by MPMCuttingSolver."""
        del scene
        return (
            SolverFieldSpec("positions", (3,), storage_mode="packed_span"),
            SolverFieldSpec("velocities", (3,), storage_mode="packed_span"),
            SolverFieldSpec("active", (), storage_mode="packed_span"),
            SolverFieldSpec("rest_volume", (), storage_mode="packed_span"),
            SolverFieldSpec("side_code", (), storage_mode="packed_span"),
            SolverFieldSpec("count", (), storage_mode="row_slice"),
        )

    def _resolve_params(self, pitch_estimate: float):
        from alphacore_ektro.solid_dynamics.cutting.data_types import CuttingParams
        from alphacore_ektro.solid_dynamics.cutting.lite import match_uniform_proxy_contact

        cfg = self.config
        if not self._scene_gravity_ready:
            raise RuntimeError("gravity not resolved")
        params = CuttingParams(
            gravity=ek.vec3(*self._gravity),
            max_substep_dt=float(cfg.max_substep_dt),
            max_substeps=int(cfg.max_substeps),
            cfl_safety=float(cfg.cfl_safety),
            flip_ratio=float(cfg.flip_ratio),
            max_cuts=int(cfg.max_cuts),
            max_active_codes=int(cfg.max_active_codes),
            contact_radius_scale=float(cfg.contact_radius_scale),
            normal_scale=float(cfg.normal_scale),
            friction_static=float(cfg.friction_static),
            friction_dynamic=float(cfg.friction_dynamic),
            tangent_stiffness=float(cfg.tangent_stiffness),
            tangent_damping=float(cfg.tangent_damping),
            reference_neighbor_cells=float(cfg.reference_neighbor_cells),
            max_contact_pairs=int(cfg.max_contact_pairs),
            band_width_cells=float(cfg.band_width_cells),
            rear_cells=float(cfg.rear_cells),
            min_cut_speed=float(cfg.min_cut_speed),
            contact_speed_bound=float(cfg.contact_speed_bound),
            contact_bounds_margin=float(cfg.contact_bounds_margin),
            enable_material_contact=bool(cfg.enable_material_contact),
            enable_reset=bool(cfg.enable_reset),
            execution="eager",
        )
        if cfg.reference_contact_pitch is not None:
            p_m = float(cfg.particle_contact_pitch) if cfg.particle_contact_pitch is not None else pitch_estimate
            params = match_uniform_proxy_contact(
                params,
                reference_pitch_m=float(cfg.reference_contact_pitch),
                pitch_m=p_m,
                tick_dt=float(cfg.max_substep_dt),
            )
        return params

    def finalize(self, scene, sim_data, compiled_rigid_by_env) -> None:
        """Compile particle sources, cutting tools, and rigid boundaries, then register canonical fields."""
        from alphacore_ektro.mpm.data_types import MPMParticle_Data
        from alphacore_ektro.mpm import create_grid
        from alphacore_ektro.solid_dynamics.cutting.lite import create_anchored_reference_grid
        from alphacore_ektro.solid_dynamics import mpm as ace_mpm
        from alphacore_ektro.solid_dynamics.cutting.data_types import CuttingParticle_Data, CuttingStateView
        from alphacore_ektro.solid_dynamics.cutting.lite import bind_lite_tick
        from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialStateView

        entities = [e for e in scene.entities if getattr(e, "solver", None) is self]
        if not entities:
            raise ValueError("MPMCuttingSolver requires at least one ParticleEntity added via scene.add_particles()")

        device = str(sim_data.device)
        if not device.startswith("musa:"):
            raise ValueError(
                f"MPMCuttingSolver requires an explicit MUSA device ('musa:<idx>'), got {device!r}"
            )

        if not self.config.materials:
            raise ValueError("CuttingConfig.materials must contain at least one elastic_material(...) entry")
        for idx, mat in enumerate(self.config.materials):
            if int(getattr(mat, "model_kind", 0)) != 1:
                raise ValueError(
                    f"CuttingConfig.materials[{idx}] has model_kind={getattr(mat, 'model_kind', None)}; "
                    "MPMCuttingSolver only supports elastic fixed-corotated materials (elastic_material, model_kind=1)"
                )

        num_envs = sim_data.num_envs
        self._num_envs = num_envs
        self._device = device
        self._sim_data = sim_data
        caps = ek.graph_capabilities(device)
        graph_supported = all(
            getattr(caps, name, False)
            for name in (
                "capture_replay",
                "capture_module_load",
                "capture_safe_memcpy",
                "capture_fill_arange",
                "capture_sort_by_key",
                "capture_arena",
            )
        )
        self._step_execution = "graph" if self.config.execution == "graph" and graph_supported else "eager"
        self._gravity = tuple(float(v) for v in scene.gravity)
        self._scene_gravity_ready = True

        entity_spans: list[tuple[Any, int, int]] = []
        pos_parts: list[np.ndarray] = []
        vel_parts: list[np.ndarray] = []
        vol_parts: list[np.ndarray] = []
        mass_parts: list[np.ndarray] = []
        slot_parts: list[np.ndarray] = []
        active_parts: list[np.ndarray] = []
        obj_id_parts: list[np.ndarray] = []

        cursor = 0
        for obj_idx, entity in enumerate(entities):
            source = entity._spec.material
            if isinstance(source, (BoxSampling, SphereSampling, CylinderSampling)):
                pts, vels, v0, mass = source.sample()
                source = SolidParticleSource(
                    positions=pts,
                    velocities=vels,
                    rest_volumes=v0,
                    masses=mass,
                    material_slots=source.material_slot,
                )
            if not isinstance(source, SolidParticleSource):
                raise TypeError(
                    f"entity {entity.path!r} source must be SolidParticleSource, "
                    "BoxSampling, SphereSampling, or CylinderSampling"
                )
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
            obj_id_parts.append(np.full((num_envs, count), obj_idx, dtype=np.int32))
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
        object_ids = np.concatenate(obj_id_parts, axis=1).reshape(total_particles)

        pitch_est = float(np.cbrt(float(np.median(rest_volumes))))
        params = self._resolve_params(pitch_est)
        self._tick_dt = float(params.max_substep_dt)

        dx = float(self.config.grid_spacing)
        if self.config.grid_origin is not None and self.config.grid_resolution is not None:
            grid = create_grid(
                tuple(int(v) for v in self.config.grid_resolution),
                spacing=dx,
                origin=tuple(float(v) for v in self.config.grid_origin),
            )
        else:
            ref_lo = positions.min(axis=0) - 0.5 * pitch_est
            ref_hi = positions.max(axis=0) + 0.5 * pitch_est
            anchor = (
                tuple(float(v) for v in self.config.node_anchor)
                if self.config.node_anchor is not None
                else (
                    float(0.5 * (ref_lo[0] + ref_hi[0])),
                    float(0.5 * (ref_lo[1] + ref_hi[1])),
                    float(ref_lo[2]),
                )
            )
            grid = create_anchored_reference_grid(
                tuple(float(v) for v in ref_lo),
                tuple(float(v) for v in ref_hi),
                node_anchor=anchor,
                spacing=dx,
                padding_cells=1,
            )

        eye_f = np.broadcast_to(np.eye(3, dtype=np.float32), (total_particles, 3, 3)).copy()
        mpm_particles = MPMParticle_Data(
            positions=ek.array(positions, dtype=ek.vec3, device=device),
            velocities=ek.array(velocities, dtype=ek.vec3, device=device),
            affine=ek.zeros(total_particles, dtype=ek.mat33, device=device),
            mass=ek.array(masses, dtype=ek.float32, device=device),
            rest_volume=ek.array(rest_volumes, dtype=ek.float32, device=device),
            active=ek.array(active, dtype=ek.int32, device=device),
            Length=total_particles,
        )
        ref_arr = ek.array(positions.copy(), dtype=ek.vec3, device=device)
        cutting_particles = CuttingParticle_Data(particles=mpm_particles, reference=ref_arr)

        material_table = ace_mpm.create_material_table(list(self.config.materials), device=device)
        material_state = SolidMaterialStateView(
            material_slot=ek.array(material_slots, dtype=ek.int32, device=device),
            elastic_F=ek.array(eye_f, dtype=ek.mat33, device=device),
            logJp=ek.zeros(total_particles, dtype=ek.float32, device=device),
        )

        if self.boundary_declarations or self._tool_declarations:
            pool, bodies, tool_table, tool_body, self._coupling, tool_count = self._compile_boundaries_and_tools(
                scene, sim_data, compiled_rigid_by_env, num_envs, dx, device
            )
        else:
            pool, bodies, tool_table, tool_body, self._coupling, tool_count = None, None, None, None, None, 0
        self._tool_count = tool_count

        cutting_state = CuttingStateView(
            side_code=ek.zeros(total_particles, dtype=ek.int32, device=device),
            cut_progress=ek.zeros(total_particles * int(params.max_cuts), dtype=ek.float32, device=device),
            tool_history=ek.zeros(total_particles * tool_count, dtype=ek.vec3, device=device),
            Length=total_particles,
            CutCount=int(params.max_cuts),
            ToolCount=tool_count,
        )

        if self.config.max_blocks_per_group is None:
            bx, by, bz = ((int(n) + 3) // 4 for n in grid.node_resolution)
            total_phys_blocks = bx * by * bz
            q_est = max(
                64,
                int(params.max_active_codes) * min(total_phys_blocks, max(16, (env_capacity + 7) // 8 + 32)),
            )
            max_blocks = q_est
        else:
            max_blocks = int(self.config.max_blocks_per_group)
        self._max_blocks_per_group = max_blocks

        if self.config.max_proxy_radius is not None:
            max_proxy_radius = float(self.config.max_proxy_radius)
        else:
            max_vol = float(np.max(rest_volumes))
            max_proxy_radius = 0.5 * float(params.contact_radius_scale) * float(max_vol ** (1.0 / 3.0)) * 1.001

        if self.config.world_bounds is not None:
            wb = self.config.world_bounds
            world_bounds = (
                tuple(float(v) for v in wb[0]),
                tuple(float(v) for v in wb[1]),
            )
        else:
            lo_w = np.minimum(positions.min(axis=0), np.array(grid.origin, dtype=np.float32)) - 0.5
            hi_w = (
                np.maximum(
                    positions.max(axis=0),
                    np.array(
                        [grid.origin[i] + grid.spacing * grid.cell_resolution[i] for i in range(3)],
                        dtype=np.float32,
                    ),
                )
                + 0.5
            )
            world_bounds = (
                tuple(float(v) for v in lo_w),
                tuple(float(v) for v in hi_w),
            )

        self._workspace = bind_lite_tick(
            cutting_particles,
            cutting_state,
            tool_table,
            grid,
            material_table,
            material_state,
            params,
            device=device,
            num_envs=num_envs,
            object_id=ek.array(object_ids, dtype=ek.int32, device=device),
            max_blocks_per_group=max_blocks,
            max_proxy_radius=max_proxy_radius,
            world_bounds=world_bounds,
            max_neighbors=int(self.config.max_neighbors),
            tool_body=tool_body,
            bodies=bodies,
            pool=pool,
        )

        init_statuses = self._workspace.report.status.to_list()
        for r, code in enumerate(init_statuses):
            if code != 0:
                raise RuntimeError(f"MPMCuttingSolver initialization failed in env {r}: status={code}")

        self._run_mask = ek.ones(num_envs, dtype=ek.int32, device=device)
        self._reset_mask = ek.zeros(num_envs, dtype=ek.int32, device=device)
        self._cmd_mask = ek.ones(num_envs, dtype=ek.int32, device=device)

        if self._coupling is not None:
            self._publish_boundary_motion(self._run_mask, alpha=1.0)

        self._entity_counts = register_particle_entity_fields(
            sim_data,
            owner=self.name,
            entity_spans=entity_spans,
            packed_fields={
                "positions": mpm_particles.positions,
                "velocities": mpm_particles.velocities,
                "active": mpm_particles.active,
                "rest_volume": mpm_particles.rest_volume,
                "side_code": cutting_state.side_code,
            },
            active_np=active,
            num_envs=num_envs,
            env_capacity=env_capacity,
            device=device,
        )

    def _compile_boundaries_and_tools(
        self,
        scene,
        sim_data,
        compiled_rigid_by_env,
        num_envs: int,
        dx: float,
        device: str,
    ):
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
        from alphacore_ektro.solid_dynamics.cutting import create_tools
        from alphacore_ektro.solid_dynamics.cutting.data_types import CuttingToolSpec

        if not compiled_rigid_by_env:
            raise RuntimeError("MPMCuttingSolver boundary/tool bindings require a compiled rigid scene")

        sdf_fields: list[Any] = []
        baked_by_key: dict[tuple[Any, ...], int] = {}
        dummy_box_asset_idx: int | None = None
        per_slot_aids: list[list[int]] = []
        per_slot_cols: list[list[int]] = []
        per_slot_pos: list[list[tuple[float, float, float]]] = []
        per_slot_quat: list[list[tuple[float, float, float, float]]] = []
        per_slot_modes: list[int] = []
        per_slot_frictions: list[float] = []
        per_slot_thicknesses: list[float] = []
        body_q = None
        body_qd = None

        voxel = float(self.config.sdf_voxel_size) if self.config.sdf_voxel_size is not None else 0.5 * dx
        pad = float(self.config.sdf_padding)

        # 1) Regular SDF node-projection boundaries (`bind_boundary`)
        for decl in self.boundary_declarations:
            pose_binding, body_q, body_qd = bind_rigid_group_kinematics(
                sim_data,
                decl.rigid_entity,
                body_q=body_q,
                body_qd=body_qd,
                solver_name="MPMCuttingSolver",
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

            for local_slot in range(len(env_entries[0])):
                aids_env: list[int] = []
                cols_env: list[int] = []
                pos_env: list[tuple[float, float, float]] = []
                quat_env: list[tuple[float, float, float, float]] = []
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
                    aids_env.append(aid)
                    cols_env.append(entry.body_col)
                    pos_env.append(entry.com if entry.body_col != -1 else (0.0, 0.0, 0.0))
                    quat_env.append((0.0, 0.0, 0.0, 1.0))
                per_slot_aids.append(aids_env)
                per_slot_cols.append(cols_env)
                per_slot_pos.append(pos_env)
                per_slot_quat.append(quat_env)
                per_slot_modes.append(mode)
                per_slot_frictions.append(friction)
                per_slot_thicknesses.append(thickness)

        # 2) Analytical box tool / collider declarations (`bind_cutting_tool`)
        tool_specs_local: list[CuttingToolSpec] = []
        tool_body_local: list[int] = []
        tool_slots_by_decl: list[list[int]] = []

        if self._tool_declarations and not sdf_fields:
            verts, tris = box_primitive_mesh((0.02, 0.02, 0.02))
            vh = 0.01
            field = create_field((8, 8, 8), (-0.04, -0.04, -0.04), (vh, vh, vh), device=device)
            mesh_view = TriangleMeshView(
                positions=ek.array(verts, dtype=ek.vec3, device=device),
                triangles=ek.array(tris, dtype=ek.vec3i, device=device),
            )
            ws = create_workspace(mesh_view, field)
            build_sdf(mesh_view, field, ws)
            dummy_box_asset_idx = 0
            sdf_fields.append(field)

        placeholder_asset = 0 if dummy_box_asset_idx is None else dummy_box_asset_idx
        identity_mat = ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        for decl in self._tool_declarations:
            pose_binding, body_q, body_qd = bind_rigid_group_kinematics(
                sim_data,
                decl.rigid_entity,
                body_q=body_q,
                body_qd=body_qd,
                solver_name="MPMCuttingSolver",
            )
            env_entries = resolve_rigid_boundary_meshes_by_env(
                scene=scene,
                rigid_entity=decl.rigid_entity,
                pose_binding=pose_binding,
                compiled_rigid_by_env=compiled_rigid_by_env,
                num_envs=num_envs,
                asset_filter=decl.filter,
                allow_geo_domain=False,
            )
            local_slot_count = len(env_entries[0])
            if decl.cut_index >= 0 and local_slot_count > 1:
                raise ValueError(
                    f"Cutting tool declaration with cut_index={decl.cut_index} matched "
                    f"multiple geoms ({local_slot_count}); use filter=... to select a single box geom per cut_index"
                )
            decl_slots: list[int] = []
            tool_friction = float(self.config.friction_dynamic if decl.friction is None else decl.friction)
            for local_slot in range(local_slot_count):
                ref_entry = env_entries[0][local_slot]
                if decl.half_extents is not None:
                    hx, hy, hz = (float(v) for v in decl.half_extents)
                elif ref_entry.geom_type == "box" and len(ref_entry.geom_size) == 3:
                    hx, hy, hz = (
                        float(ref_entry.geom_size[0]),
                        float(ref_entry.geom_size[1]),
                        float(ref_entry.geom_size[2]),
                    )
                else:
                    raise ValueError(
                        f"Cutting tool geom {ref_entry.name!r} is not a box primitive; "
                        "pass half_extents=(hx, hy, hz) explicitly"
                    )

                cols_env: list[int] = []
                pos_env: list[tuple[float, float, float]] = []
                quat_env: list[tuple[float, float, float, float]] = []
                for env_id in range(num_envs):
                    entry = env_entries[env_id][local_slot]
                    cols_env.append(entry.body_col)
                    if decl.half_extents is not None:
                        pos_env.append((0.0, 0.0, 0.0))
                        quat_env.append((0.0, 0.0, 0.0, 1.0))
                    else:
                        pos_env.append(entry.body_from_mesh_pos)
                        quat_env.append(entry.body_from_mesh_quat)

                body_slot = len(per_slot_cols)
                per_slot_aids.append([placeholder_asset] * num_envs)
                per_slot_cols.append(cols_env)
                per_slot_pos.append(pos_env)
                per_slot_quat.append(quat_env)
                per_slot_modes.append(0)
                per_slot_frictions.append(tool_friction)
                per_slot_thicknesses.append(0.0)

                tool_idx = len(tool_specs_local)
                tool_body_local.append(body_slot)
                decl_slots.append(tool_idx)
                tool_specs_local.append(
                    CuttingToolSpec(
                        shape="box",
                        position=ek.vec3(0.0, 0.0, 0.0),
                        rotation=identity_mat,
                        half_extents=ek.vec3(hx, hy, hz),
                        cut_index=int(decl.cut_index),
                        cutting_energy=float(decl.cutting_energy) if decl.cut_index >= 0 else 0.0,
                        sharpness=float(decl.sharpness),
                    )
                )
            tool_slots_by_decl.append(decl_slots)

        pool = pack_sdf_assets(sdf_fields, device=device)
        stride = len(per_slot_cols)
        total_slots = num_envs * stride

        flat_aids: list[int] = []
        flat_cols: list[int] = []
        flat_pos: list[tuple[float, float, float]] = []
        flat_quat: list[tuple[float, float, float, float]] = []
        for env_id in range(num_envs):
            for s in range(stride):
                flat_aids.append(per_slot_aids[s][env_id])
                flat_cols.append(per_slot_cols[s][env_id])
                flat_pos.append(per_slot_pos[s][env_id])
                flat_quat.append(per_slot_quat[s][env_id])

        bodies = MultiEnvRigidBoundaryView(
            num_envs=num_envs,
            body_stride=stride,
            body_asset_id=ek.array(flat_aids, dtype=ek.int32, device=device),
            body_pos=ek.array(flat_pos, dtype=ek.vec3, device=device),
            body_quat=ek.array(flat_quat, dtype=ek.vec4, device=device),
            body_lin_vel=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_ang_vel=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_friction=ek.array(per_slot_frictions * num_envs, dtype=ek.float32, device=device),
            body_mode=ek.array(per_slot_modes * num_envs, dtype=ek.int32, device=device),
            body_thickness=ek.array(per_slot_thicknesses * num_envs, dtype=ek.float32, device=device),
            body_force_out=ek.zeros(total_slots, dtype=ek.vec3, device=device),
            body_torque_out=ek.zeros(total_slots, dtype=ek.vec3, device=device),
        )

        if tool_specs_local:
            batched_specs = tuple(tool_specs_local) * num_envs
            # create_tools validates uniqueness of cut_index across all passed rows;
            # disable at creation and populate batched cut_index / code_digit per env.
            safe_specs = tuple(
                replace(spec, cut_index=-1, cutting_energy=float(spec.cutting_energy)) for spec in batched_specs
            )
            tool_table = create_tools(safe_specs, device=device).table
            cut_indices = [int(spec.cut_index) for spec in tool_specs_local] * num_envs
            code_digits = [
                3 ** int(spec.cut_index) if spec.cut_index >= 0 else 0 for spec in tool_specs_local
            ] * num_envs
            tool_table.cut_index.assign(cut_indices)
            tool_table.code_digit.assign(code_digits)
            tool_body = ek.array(tool_body_local * num_envs, dtype=ek.int32, device=device)
            tool_count = len(tool_specs_local)
        else:
            tool_table = None
            tool_body = None
            tool_count = 0

        coupling = _CuttingCouplingState(
            body_q=body_q,
            body_qd=body_qd,
            body_q_prev=None if body_q is None else ek.clone(body_q),
            body_qd_prev=None if body_qd is None else ek.clone(body_qd),
            source_rows=ek.array(tuple(range(num_envs)), dtype=ek.int32, device=device),
            body_columns=ek.array(flat_cols, dtype=ek.int32, device=device),
            bodies=bodies,
            body_from_mesh_pos=ek.array(flat_pos, dtype=ek.vec3, device=device),
            body_from_mesh_quat=ek.array(flat_quat, dtype=ek.vec4, device=device),
            asset_ids=bodies.body_asset_id,
            pool=pool,
            stride=stride,
            tool_slots_by_decl=tool_slots_by_decl,
        )
        return pool, bodies, tool_table, tool_body, coupling, tool_count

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

    def _publish_boundary_motion(self, mask: Any, *, alpha: float = 1.0) -> None:
        if self._coupling is None:
            return
        c = self._coupling
        if c.body_q is None:
            return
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
                c.bodies.body_pos,
                c.bodies.body_quat,
                c.bodies.body_lin_vel,
                c.bodies.body_ang_vel,
            ],
            device=self._device,
        )

    def set_tool_cut_index(
        self,
        tool_handle: int,
        cut_index: int,
        *,
        env_ids: tuple[int, ...] | None = None,
    ) -> None:
        """Activate (``0..max_cuts-1``) or disable (``-1``) cutting for a bound tool declaration."""
        if self._workspace is None or self._coupling is None or self._workspace.tools is None:
            raise RuntimeError("MPMCuttingSolver has no bound tools or is not finalized")
        if (
            isinstance(tool_handle, bool)
            or not isinstance(tool_handle, int)
            or not 0 <= tool_handle < len(self._coupling.tool_slots_by_decl)
        ):
            raise ValueError(f"invalid tool_handle: {tool_handle!r}")
        max_cuts = int(self.config.max_cuts)
        if isinstance(cut_index, bool) or not isinstance(cut_index, int) or not -1 <= cut_index < max_cuts:
            raise ValueError(f"cut_index must be -1 or in [0, {max_cuts})")

        slots = self._coupling.tool_slots_by_decl[tool_handle]
        if cut_index >= 0 and len(slots) > 1:
            raise ValueError("cannot enable cutting on a multi-geom tool declaration")

        if env_ids is None:
            ek.fill(self._cmd_mask, 1)
        else:
            selected = set(env_ids)
            self._cmd_mask.assign([int(r in selected) for r in range(self._num_envs)])

        table = self._workspace.tools.table
        digit = (3**cut_index) if cut_index >= 0 else 0
        for slot in slots:
            ek.launch(
                _set_cut_index_batch_kernel,
                dim=self._num_envs,
                args=[
                    table.cut_index,
                    table.code_digit,
                    self._cmd_mask,
                    self._tool_count,
                    slot,
                    cut_index,
                    digit,
                ],
                device=self._device,
            )

    def read_report(self) -> dict[str, Any]:
        """Synchronize and return per-environment status and diagnostic counters."""
        if self._workspace is None:
            raise RuntimeError("MPMCuttingSolver is not finalized")
        ek.synchronize(self._device)
        r = self._workspace.report
        s = self._workspace.stats
        c = self._workspace.control
        return {
            "status": r.status.to_list(),
            "active_count": r.active_count.to_list(),
            "completed_substeps": r.completed_substeps.to_list(),
            "sim_time": r.sim_time.to_list(),
            "max_speed": r.max_speed.to_list(),
            "dt_limit": r.dt_limit.to_list(),
            "work": s.work.to_list(),
            "overlap": s.overlap.to_list(),
            "labelled": s.labelled.to_list(),
            "pool_overflow": r.pool_overflow.to_list(),
            "body_contact_error": c.body_contact_error.to_list(),
            "activation_error": c.activation_error.to_list(),
        }

    def set_execution_mask(self, env_ids: tuple[int, ...]) -> None:
        """Update the fixed-address device execution mask for selected environments."""
        if self._workspace is None:
            raise RuntimeError("MPMCuttingSolver is not finalized")
        selected = set(env_ids)
        self._run_mask.assign([int(r in selected) for r in range(self._num_envs)])
        ek.copy(self._workspace.control.execution_mask, self._run_mask)

    def step(self, ctx: StepContext) -> None:
        """Advance TLMPM-Lite cutting across ``n = ceil(dt / tick_dt)`` ticks with boundary interpolation."""
        from alphacore_ektro.solid_dynamics.cutting.lite import validate_graph_support
        from alphacore_ektro.solid_dynamics.cutting.lite import launch_lite_substep

        if self._workspace is None:
            raise RuntimeError("MPMCuttingSolver is not finalized")

        w = self._workspace
        selected = set(ctx.env_ids)
        self._run_mask.assign([int(r in selected) for r in range(self._num_envs)])

        dt = float(ctx.dt)
        tick_dt = float(w.params.max_substep_dt)
        n = max(1, math.ceil(dt / tick_dt))
        if n > int(w.params.max_substeps):
            raise ValueError(f"tick count {n} exceeds max_substeps={w.params.max_substeps}")

        actual_tick_dt = dt / n
        ek.fill(w.control.substep_dt, actual_tick_dt)
        ek.fill(w.control.frame_dt, actual_tick_dt)

        def _run_frame_ticks() -> None:
            ek.copy(w.control.execution_mask, self._run_mask)
            for j in range(1, n + 1):
                if self._coupling is not None:
                    self._publish_boundary_motion(self._run_mask, alpha=(j - 1) / n)
                launch_lite_substep(w)
            self._sync_prev_rigid_state(self._run_mask)

        if self._step_execution == "graph":
            graph_key = (n, actual_tick_dt)
            if self._step_graph is None or self._step_graph_key != graph_key:
                if self._step_graph is not None:
                    ek.synchronize(self._device)
                    self._step_graph.close()
                    self._step_graph = None
                validate_graph_support(self._device)
                with ek.ScopedCapture(device=self._device, force_module_load=False) as cap:
                    _run_frame_ticks()
                self._step_graph = cap.graph
                self._step_graph_key = graph_key
            ek.capture_launch(self._step_graph)
        else:
            _run_frame_ticks()

        if self.config.check_status_every_step:
            statuses = w.report.status.to_list()
            for r in ctx.env_ids:
                if statuses[r] != 0:
                    diag = self.read_report()
                    raise RuntimeError(f"MPMCuttingSolver step failed in env {r}: status={statuses[r]}, diag={diag}")

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Restore the initial particle, cut-state, and boundary snapshot for selected environments."""
        from alphacore_ektro.solid_dynamics.cutting.lite import reset_lite_tick

        if self._workspace is None:
            raise RuntimeError("MPMCuttingSolver is not finalized")
        selected = set(env_ids)
        self._reset_mask.assign([int(r in selected) for r in range(self._num_envs)])
        self._sync_prev_rigid_state(self._reset_mask)
        if self._coupling is not None and self._coupling.body_q is not None:
            self._publish_boundary_motion(self._reset_mask, alpha=1.0)
        reset_lite_tick(self._workspace, env_mask=self._reset_mask)

    def on_rigid_reset_synced(self, *, env_ids: tuple[int, ...]) -> None:
        """Re-sync boundary pose history after rigid initial overrides in ``Scene.reset``."""
        if self._workspace is None or self._coupling is None or self._coupling.body_q is None:
            return
        selected = set(env_ids)
        self._reset_mask.assign([int(r in selected) for r in range(self._num_envs)])
        self._sync_prev_rigid_state(self._reset_mask)
        self._publish_boundary_motion(self._reset_mask, alpha=1.0)

    def close(self) -> None:
        """Release captured graphs, SDF boundary pool, and cutting workspace references."""
        if self._step_graph is not None:
            if self._device is not None:
                ek.synchronize(self._device)
            self._step_graph.close()
            self._step_graph = None
            self._step_graph_key = None
        if self._coupling is not None and self._coupling.pool is not None:
            self._coupling.pool.release()
        self._coupling = None
        self._workspace = None
        self._sim_data = None
        self._entity_counts.clear()
