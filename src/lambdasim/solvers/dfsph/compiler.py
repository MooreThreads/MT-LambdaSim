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

"""Boundary baking and deduplicated Field Volume Map pool compilation for DFSPH."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import ektro as ek

from lambdasim.assets.continuum.boundary import hollow_box_mesh
from lambdasim.solvers.couplers.rigid_continuum import (
    bind_rigid_group_kinematics,
    resolve_rigid_boundary_meshes_by_env,
)


@dataclass(slots=True)
class _SPHBoundaryCouplingState:
    body_q: Any
    body_qd: Any
    body_q_prev: Any
    body_qd_prev: Any
    source_rows: Any
    body_columns: Any
    body_from_mesh_pos: Any
    body_from_mesh_quat: Any
    asset_ids: Any
    pos_buf: Any
    rot_buf: Any
    bodies: Any
    map_pools: tuple[tuple[Any, ...], ...]
    workspaces: tuple[Any, ...]
    stride: int
    segment_sweep_binding: Any = None


def compile_dfsph_boundaries(
    *,
    scene: Any,
    sim_data: Any,
    compiled_rigid_by_env: Sequence[Any],
    boundary_declarations: Sequence[Any],
    box_boundaries: Sequence[Any],
    mesh_boundaries: Sequence[dict[str, Any]],
    num_envs: int,
    total_particles: int,
    support_radius: float,
    spacing: float,
    device: str,
    boundary_collision_mode: str,
) -> tuple[Any, _SPHBoundaryCouplingState]:
    """Bake deduplicated ACE Field Volume Maps and build the coupled rigid boundary runtime state."""
    from alphacore_ektro.fluid_dynamics.sph.data_types import SPHBoundary_Data
    from alphacore_ektro.geometric.sdf import TriangleMeshView
    from alphacore_ektro.geometric.volume_maps import (
        GroupedFieldContactBinding,
        RigidBody_Data,
        bake_field_volume_map,
        create_field_volume_map,
        create_workspace,
    )

    if boundary_declarations and not compiled_rigid_by_env:
        raise RuntimeError("DFSPHSolver.bind_boundary requires a compiled rigid scene")

    map_pools: list[tuple[Any, ...]] = []
    per_slot_cols: list[list[int]] = []
    per_slot_pos: list[list[tuple[float, float, float]]] = []
    per_slot_quat: list[list[tuple[float, float, float, float]]] = []
    per_slot_asset_ids: list[list[int]] = []
    body_q = None
    body_qd = None

    bake_spacing = spacing if str(device).startswith("cpu") else spacing / 3.0

    for decl in boundary_declarations:
        pose_binding, body_q, body_qd = bind_rigid_group_kinematics(
            sim_data,
            decl.rigid_entity,
            body_q=body_q,
            body_qd=body_qd,
            solver_name="DFSPHSolver",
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

        local_slot_count = len(env_entries[0])
        for local_slot in range(local_slot_count):
            slot_idx = len(map_pools)
            baked_by_key: dict[Any, int] = {}
            slot_maps: list[Any] = []
            cols_env: list[int] = []
            pos_env: list[tuple[float, float, float]] = []
            quat_env: list[tuple[float, float, float, float]] = []
            aids_env: list[int] = []
            for env_id in range(num_envs):
                entry = env_entries[env_id][local_slot]
                aid = baked_by_key.get(entry.cache_key)
                if aid is None:
                    mesh_view = TriangleMeshView(
                        positions=ek.array(entry.verts, dtype=ek.vec3, device=device),
                        triangles=ek.array(entry.tris, dtype=ek.vec3i, device=device),
                    )
                    baked = bake_field_volume_map(
                        mesh_view,
                        support_radius=support_radius,
                        spacing=bake_spacing,
                        name=entry.name,
                    )
                    vmap = create_field_volume_map(
                        baked.distance_field,
                        baked.volume_field,
                        body_id=slot_idx,
                    )
                    aid = len(slot_maps)
                    slot_maps.append(vmap)
                    baked_by_key[entry.cache_key] = aid
                cols_env.append(entry.body_col)
                pos_env.append(entry.body_from_mesh_pos)
                quat_env.append(entry.body_from_mesh_quat)
                aids_env.append(aid)
            map_pools.append(tuple(slot_maps))
            per_slot_cols.append(cols_env)
            per_slot_pos.append(pos_env)
            per_slot_quat.append(quat_env)
            per_slot_asset_ids.append(aids_env)

    for box_decl in box_boundaries:
        thickness = (
            float(box_decl.wall_thickness) if box_decl.wall_thickness is not None else max(2.0 * support_radius, 0.05)
        )
        verts, tris = hollow_box_mesh(
            box_decl.lower,
            box_decl.upper,
            wall_thickness=thickness,
            open_top=box_decl.open_top,
        )
        mesh_view = TriangleMeshView(
            positions=ek.array(verts, dtype=ek.vec3, device=device),
            triangles=ek.array(tris, dtype=ek.vec3i, device=device),
        )
        slot_idx = len(map_pools)
        baked = bake_field_volume_map(
            mesh_view,
            support_radius=support_radius,
            spacing=bake_spacing,
            name=box_decl.name,
        )
        vmap = create_field_volume_map(
            baked.distance_field,
            baked.volume_field,
            body_id=slot_idx,
        )
        map_pools.append((vmap,))
        per_slot_cols.append([-1] * num_envs)
        per_slot_pos.append([(0.0, 0.0, 0.0)] * num_envs)
        per_slot_quat.append([(0.0, 0.0, 0.0, 1.0)] * num_envs)
        per_slot_asset_ids.append([0] * num_envs)

    for mesh_decl in mesh_boundaries:
        rows = mesh_decl.get("rows")
        if rows is not None and len(rows) != num_envs:
            raise ValueError(f"{mesh_decl['name']}: expected {num_envs} static mesh rows, got {len(rows)}")
        # The original single-mesh API broadcasts a single bake and pose.
        declared = rows if rows is not None else [mesh_decl]
        slot_maps, ids, geometry_ids = [], [], {}
        for row in declared:
            key = (row['vertices'].tobytes(), row['triangles'].tobytes())
            if key not in geometry_ids:
                view = TriangleMeshView(
                    positions=ek.array(row['vertices'], dtype=ek.vec3, device=device),
                    triangles=ek.array(row['triangles'], dtype=ek.vec3i, device=device),
                )
                baked = bake_field_volume_map(view, support_radius=support_radius,
                                              spacing=bake_spacing, name=mesh_decl['name'])
                geometry_ids[key] = len(slot_maps)
                slot_maps.append(create_field_volume_map(baked.distance_field, baked.volume_field,
                                                        body_id=len(map_pools)))
            ids.append(geometry_ids[key])
        repeat = num_envs if rows is None else 1
        map_pools.append(tuple(slot_maps))
        per_slot_cols.append([-1] * num_envs)
        per_slot_pos.append([row['position'] for row in declared] * repeat)
        per_slot_quat.append([row['orientation'] for row in declared] * repeat)
        per_slot_asset_ids.append(ids * repeat)

    stride = len(map_pools)
    total_slots = num_envs * stride
    flat_cols: list[int] = []
    flat_pos: list[tuple[float, float, float]] = []
    flat_quat: list[tuple[float, float, float, float]] = []
    flat_aids: list[int] = []
    for env_id in range(num_envs):
        for s in range(stride):
            flat_cols.append(per_slot_cols[s][env_id])
            flat_pos.append(per_slot_pos[s][env_id])
            flat_quat.append(per_slot_quat[s][env_id])
            flat_aids.append(per_slot_asset_ids[s][env_id])

    init_vec7 = [(*p, *q) for p, q in zip(flat_pos, flat_quat)]

    pos_buf = ek.array(flat_pos, dtype=ek.vec3, device=device)
    rot_buf = ek.array(flat_quat, dtype=ek.vec4, device=device)
    transforms = ek.array(init_vec7, dtype=ek.vec7, device=device)
    lin_vel = ek.zeros(total_slots, dtype=ek.vec3, device=device)
    ang_vel = ek.zeros(total_slots, dtype=ek.vec3, device=device)
    bodies = RigidBody_Data(
        transforms=transforms,
        previous_transforms=ek.clone(transforms),
        linear_velocities=lin_vel,
        angular_velocities=ang_vel,
        length=total_slots,
    )
    workspaces = tuple(create_workspace(pool[0], total_particles, bodies=bodies) for pool in map_pools)
    asset_ids = ek.array(flat_aids, dtype=ek.int32, device=device)

    coupling = _SPHBoundaryCouplingState(
        body_q=body_q,
        body_qd=body_qd,
        body_q_prev=None if body_q is None else ek.clone(body_q),
        body_qd_prev=None if body_qd is None else ek.clone(body_qd),
        source_rows=ek.array(tuple(range(num_envs)), dtype=ek.int32, device=device),
        body_columns=ek.array(flat_cols, dtype=ek.int32, device=device),
        body_from_mesh_pos=ek.array(flat_pos, dtype=ek.vec3, device=device),
        body_from_mesh_quat=ek.array(flat_quat, dtype=ek.vec4, device=device),
        asset_ids=asset_ids,
        pos_buf=pos_buf,
        rot_buf=rot_buf,
        bodies=bodies,
        map_pools=tuple(map_pools),
        workspaces=workspaces,
        stride=stride,
        segment_sweep_binding=(
            GroupedFieldContactBinding(map_pools, workspaces, asset_ids, num_envs=num_envs)
            if boundary_collision_mode == "segment_sweep" else None
        ),
    )
    boundary_data = SPHBoundary_Data(
        positions=ek.empty(0, dtype=ek.vec3, device=device),
        volumes=ek.empty(0, dtype=ek.float32, device=device),
        velocities=ek.empty(0, dtype=ek.vec3, device=device),
        active=ek.empty(0, dtype=ek.int32, device=device),
        body_transforms=transforms,
        linear_velocities=lin_vel,
        angular_velocities=ang_vel,
        length=0,
        volume_maps=tuple(ws.samples for ws in workspaces),
    )
    return boundary_data, coupling
