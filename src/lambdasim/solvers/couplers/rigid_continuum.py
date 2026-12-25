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

"""Shared rigid-to-continuum boundary compilation, motion publishing, and particle field registration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import ektro as ek
import numpy as np

from lambdasim.assets.continuum.boundary import (
    _compose_se3,
    box_primitive_mesh,
    extract_geo_domain_view_mesh,
    resolve_view_body_node_id,
    select_geo_domain_mesh_views,
)
from lambdasim.core.selection import AssetFilter


@ek.kernel
def _write_boundary_motion(
    body_q: ek.array3d[ek.float32],
    body_qd: ek.array3d[ek.float32],
    source_rows: ek.array[ek.int32],
    body_columns: ek.array[ek.int32],
    local_origins: ek.array[ek.vec3],
    asset_ids: ek.array[ek.int32],
    execution_mask: ek.array[ek.int32],
    stride: int,
    positions: ek.array[ek.vec3],
    rotations: ek.array[ek.vec4],
    linear_velocities: ek.array[ek.vec3],
    angular_velocities: ek.array[ek.vec3],
):
    """Write one row/slot in world coordinates, with axes parallel to the body (MPM's COM frame).

    Static slots (body column -1) retain their initialized pose and zero twist. Disabled assets (-1)
    and paused rows retain all columns. The compiler supplies validated source rows and body columns.
    """
    row, slot = ek.tid()
    dst = row * stride + slot
    body = body_columns[dst]
    if execution_mask[row] == 0 or asset_ids[dst] == -1 or body == -1:
        return
    src = source_rows[row]
    origin = ek.vec3(body_q[src, body, 0], body_q[src, body, 1], body_q[src, body, 2])
    xyzw = ek.vec4(body_q[src, body, 3], body_q[src, body, 4], body_q[src, body, 5], body_q[src, body, 6])
    offset = ek.math.quat_rotate(ek.quat(xyzw[0], xyzw[1], xyzw[2], xyzw[3]), local_origins[dst])
    velocity = ek.vec3(body_qd[src, body, 0], body_qd[src, body, 1], body_qd[src, body, 2])
    omega = ek.vec3(body_qd[src, body, 3], body_qd[src, body, 4], body_qd[src, body, 5])
    positions[dst] = origin + offset
    rotations[dst] = xyzw
    linear_velocities[dst] = velocity + ek.math.cross(omega, offset)
    angular_velocities[dst] = omega


@ek.kernel
def _write_interpolated_boundary_motion(
    body_q_start: ek.array3d[ek.float32],
    body_q_end: ek.array3d[ek.float32],
    body_qd_start: ek.array3d[ek.float32],
    body_qd_end: ek.array3d[ek.float32],
    source_rows: ek.array[ek.int32],
    body_columns: ek.array[ek.int32],
    body_from_mesh_pos: ek.array[ek.vec3],
    body_from_mesh_quat: ek.array[ek.vec4],
    asset_ids: ek.array[ek.int32],
    execution_mask: ek.array[ek.int32],
    stride: int,
    alpha: float,
    positions: ek.array[ek.vec3],
    rotations: ek.array[ek.vec4],
    linear_velocities: ek.array[ek.vec3],
    angular_velocities: ek.array[ek.vec3],
):
    """Interpolate rigid body motion at ``alpha in [0, 1]`` and compose ``body_from_mesh`` (SPH/cutting substeps).

    Uses linear translation/velocity interpolation and shortest-arc normalized quaternion interpolation
    in the same hemisphere (xyzw), then composes ``world_from_body(alpha) * body_from_mesh``.
    Static slots (body column -1), disabled assets (-1), and paused rows retain their columns.
    """
    row, slot = ek.tid()
    dst = row * stride + slot
    body = body_columns[dst]
    if execution_mask[row] == 0 or asset_ids[dst] == -1 or body == -1:
        return
    src = source_rows[row]
    one_minus_a = 1.0 - alpha

    p0 = ek.vec3(body_q_start[src, body, 0], body_q_start[src, body, 1], body_q_start[src, body, 2])
    p1 = ek.vec3(body_q_end[src, body, 0], body_q_end[src, body, 1], body_q_end[src, body, 2])
    origin = one_minus_a * p0 + alpha * p1

    q0 = ek.vec4(
        body_q_start[src, body, 3],
        body_q_start[src, body, 4],
        body_q_start[src, body, 5],
        body_q_start[src, body, 6],
    )
    q1 = ek.vec4(
        body_q_end[src, body, 3],
        body_q_end[src, body, 4],
        body_q_end[src, body, 5],
        body_q_end[src, body, 6],
    )
    dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
    sign = 1.0
    if dot < 0.0:
        sign = -1.0
    qi = ek.vec4(
        one_minus_a * q0[0] + alpha * sign * q1[0],
        one_minus_a * q0[1] + alpha * sign * q1[1],
        one_minus_a * q0[2] + alpha * sign * q1[2],
        one_minus_a * q0[3] + alpha * sign * q1[3],
    )
    q_norm = ek.math.sqrt(qi[0] * qi[0] + qi[1] * qi[1] + qi[2] * qi[2] + qi[3] * qi[3])
    inv_norm = 1.0 / ek.math.max(q_norm, 1.0e-12)
    q_body = ek.quat(qi[0] * inv_norm, qi[1] * inv_norm, qi[2] * inv_norm, qi[3] * inv_norm)

    v0 = ek.vec3(body_qd_start[src, body, 0], body_qd_start[src, body, 1], body_qd_start[src, body, 2])
    v1 = ek.vec3(body_qd_end[src, body, 0], body_qd_end[src, body, 1], body_qd_end[src, body, 2])
    velocity = one_minus_a * v0 + alpha * v1

    w0 = ek.vec3(body_qd_start[src, body, 3], body_qd_start[src, body, 4], body_qd_start[src, body, 5])
    w1 = ek.vec3(body_qd_end[src, body, 3], body_qd_end[src, body, 4], body_qd_end[src, body, 5])
    omega = one_minus_a * w0 + alpha * w1

    local_q = body_from_mesh_quat[dst]
    q_mesh = ek.quat(local_q[0], local_q[1], local_q[2], local_q[3])
    q_world = q_body * q_mesh

    offset = ek.math.quat_rotate(q_body, body_from_mesh_pos[dst])
    positions[dst] = origin + offset
    rotations[dst] = ek.vec4(q_world[0], q_world[1], q_world[2], q_world[3])
    linear_velocities[dst] = velocity + ek.math.cross(omega, offset)
    angular_velocities[dst] = omega


@ek.kernel
def _publish_boundary_substep_transforms(
    positions: ek.array[ek.vec3],
    rotations: ek.array[ek.vec4],
    execution_mask: ek.array[ek.int32],
    stride: int,
    reset_history: int,
    previous_transforms: ek.array[ek.vec7],
    transforms: ek.array[ek.vec7],
):
    """Publish adjacent substep poses; a reset establishes a stationary interval."""
    idx = ek.tid()
    if execution_mask[idx // stride] == 0:
        return
    p = positions[idx]
    q = rotations[idx]
    end = ek.vec7(p[0], p[1], p[2], q[0], q[1], q[2], q[3])
    if reset_history != 0:
        previous_transforms[idx] = end
    else:
        previous_transforms[idx] = transforms[idx]
    transforms[idx] = end


@ek.kernel
def _copy_masked_rigid_state(
    src: ek.array3d[ek.float32],
    dst: ek.array3d[ek.float32],
    mask: ek.array[ek.int32],
    width: int,
):
    """Copy rigid state rows ``[env, body, :width]`` only for environments with ``mask[env] != 0``."""
    env, body = ek.tid()
    if mask[env] == 0:
        return
    for c in range(width):
        dst[env, body, c] = src[env, body, c]


@dataclass(frozen=True, slots=True)
class ResolvedBoundaryMesh:
    """Normalized host-side boundary mesh mount resolved for one environment and geom/view."""

    cache_key: tuple[Any, ...]
    """Deduplication key identifying the mesh-local geometry before runtime pose mounting."""
    name: str
    """Diagnostic prim or geom path."""
    verts: np.ndarray
    """Mesh-local right-handed metric vertices ``(V, 3)`` float32."""
    tris: np.ndarray
    """Zero-based triangle indices ``(T, 3)`` int32."""
    body_col: int
    """Column index in the rigid group's ``body_q``/``body_qd`` arrays, or ``-1`` if static."""
    body_from_mesh_pos: tuple[float, float, float]
    """Mount translation from mesh frame to body frame (or world frame if static) [m]."""
    body_from_mesh_quat: tuple[float, float, float, float]
    """Mount unit quaternion ``(x, y, z, w)`` from mesh frame to body (or world) frame."""
    com: tuple[float, float, float]
    """Owning body center of mass in body frame [m] (zeros for static mounts)."""
    geom_type: str | None = None
    """Optional compiled primitive geom type (e.g. ``'box'``)."""
    geom_size: tuple[float, ...] = ()
    """Optional compiled primitive geom half-extents / dimensions [m]."""
    has_local_pose: bool = False
    """True when the resolved mount carries a non-default local pose transform."""


def expand_per_env(
    value: Any,
    num_envs: int,
    count: int,
    tail_shape: tuple[int, ...],
    dtype: Any,
) -> np.ndarray:
    """Broadcast a scalar, single-env array, or per-env array to ``(num_envs, count, *tail_shape)``."""
    if np.isscalar(value):
        return np.full((num_envs, count, *tail_shape), value, dtype=dtype)
    arr = np.asarray(value, dtype=dtype)
    if arr.shape == (count, *tail_shape):
        return np.broadcast_to(arr[None, ...], (num_envs, count, *tail_shape)).copy()
    if arr.shape == (num_envs, count, *tail_shape):
        return arr.copy()
    raise ValueError(f"expected shape {(count, *tail_shape)} or {(num_envs, count, *tail_shape)}, got {arr.shape}")


def sync_masked_rigid_state(
    body_q: Any,
    body_q_prev: Any,
    body_qd: Any,
    body_qd_prev: Any,
    mask: Any,
    *,
    num_envs: int,
    device: str,
) -> None:
    """Snapshot current rigid poses/twists into ``prev`` buffers only for masked environments."""
    if body_q is None or body_q_prev is None:
        return
    num_bodies = int(body_q.shape[1])
    if num_bodies <= 0:
        return
    ek.launch(
        _copy_masked_rigid_state,
        dim=(num_envs, num_bodies),
        args=[body_q, body_q_prev, mask, 7],
        device=device,
    )
    if body_qd is not None and body_qd_prev is not None:
        ek.launch(
            _copy_masked_rigid_state,
            dim=(num_envs, num_bodies),
            args=[body_qd, body_qd_prev, mask, 6],
            device=device,
        )


def resolve_rigid_body_column(
    rigid_entity,
    pose_binding,
    body_path: str | None,
    desc_body_paths: list[str],
) -> int:
    """Resolve the group ``body_q`` column for ``body_path`` belonging to ``rigid_entity``."""
    if body_path is None or pose_binding is None or not pose_binding.offsets:
        return -1
    if len(pose_binding.offsets) == 1:
        return int(pose_binding.offsets[0])
    link_paths = getattr(rigid_entity, "_link_paths", None)
    if link_paths and body_path in link_paths:
        local_idx = link_paths.index(body_path)
        if local_idx < len(pose_binding.offsets):
            return int(pose_binding.offsets[local_idx])
    if body_path in desc_body_paths:
        global_idx = desc_body_paths.index(body_path)
        if global_idx < len(pose_binding.offsets):
            return int(pose_binding.offsets[global_idx])
    raise KeyError(f"body_path {body_path!r} not found in link bindings of rigid entity {rigid_entity.path!r}")


def bind_rigid_group_kinematics(
    sim_data: Any,
    rigid_entity: Any,
    *,
    body_q: Any,
    body_qd: Any,
    solver_name: str,
) -> tuple[Any, Any, Any]:
    """Borrow ``body_q``/``body_qd`` for ``rigid_entity`` and verify single-rigid-group membership."""
    pose_binding = sim_data.binding(rigid_entity.path, "body_q")
    twist_binding = sim_data.binding(rigid_entity.path, "body_qd")
    q_arr = sim_data.storage(pose_binding)
    qd_arr = sim_data.storage(twist_binding)
    if body_q is None:
        body_q, body_qd = q_arr, qd_arr
    elif body_q is not q_arr or body_qd is not qd_arr:
        raise NotImplementedError(f"{solver_name} currently requires all bound rigids in the same rigid group")
    return pose_binding, body_q, body_qd


def resolve_rigid_boundary_meshes_by_env(
    *,
    scene: Any,
    rigid_entity: Any,
    pose_binding: Any,
    compiled_rigid_by_env: Sequence[Any],
    num_envs: int,
    asset_filter: AssetFilter | None = None,
    preferred_roles: tuple[str, ...] = (),
    allow_geo_domain: bool = True,
) -> list[list[ResolvedBoundaryMesh]]:
    """Resolve one rigid boundary declaration into per-env lists of ``ResolvedBoundaryMesh`` records.

    When ``allow_geo_domain`` is True and the rigid entity carries a ``GeoDomain`` matching
    ``asset_filter`` or ``preferred_roles``, normalized metric meshes are extracted directly from
    ``GeoDomain`` (preserving per-env variants and 4-role separation). Otherwise, compiled MuJoCo
    mesh/box geoms from ``compiled_rigid_by_env`` are matched.
    """
    init_tf = getattr(getattr(rigid_entity, "_spec", None), "initial_transform", None)
    init_pos = (0.0, 0.0, 0.0) if init_tf is None else (float(init_tf[0]), float(init_tf[1]), float(init_tf[2]))
    init_quat = (
        (0.0, 0.0, 0.0, 1.0)
        if init_tf is None
        else (float(init_tf[3]), float(init_tf[4]), float(init_tf[5]), float(init_tf[6]))
    )

    env_entries: list[list[ResolvedBoundaryMesh]] = []
    for env_id in range(num_envs):
        desc = (
            compiled_rigid_by_env[env_id].description
            if env_id < len(compiled_rigid_by_env)
            else compiled_rigid_by_env[0].description
        )
        bodies_by_path = {b.path: b for b in desc.bodies}
        entity_body_paths = [b.path for b in desc.bodies]
        aliases = dict(getattr(desc, "body_path_aliases", ()))
        asset = rigid_entity.asset_for(env_id)
        domain = asset.geo_domain if allow_geo_domain and asset is not None else None

        geo_views = (
            select_geo_domain_mesh_views(
                domain,
                asset_filter=asset_filter,
                preferred_roles=preferred_roles,
            )
            if domain is not None
            else []
        )

        entries: list[ResolvedBoundaryMesh] = []
        if geo_views:
            body_path_set = set(bodies_by_path.keys())
            for view_idx in geo_views:
                view = domain.get_view(view_idx)
                body_path, body_node_id = resolve_view_body_node_id(domain, view_idx, body_path_set, aliases)
                col = resolve_rigid_body_column(rigid_entity, pose_binding, body_path, entity_body_paths)
                com = (
                    tuple(float(v) for v in (bodies_by_path[body_path].center_of_mass or (0.0, 0.0, 0.0)))
                    if col >= 0 and body_path is not None and body_path in bodies_by_path
                    else (0.0, 0.0, 0.0)
                )
                verts, tris, lp_pos, lp_quat = extract_geo_domain_view_mesh(
                    domain,
                    view_idx,
                    body_xform_node_id=body_node_id if col >= 0 else None,
                )
                if col < 0 and init_tf is not None:
                    lp_pos, lp_quat = _compose_se3(init_pos, init_quat, lp_pos, lp_quat)
                entries.append(
                    ResolvedBoundaryMesh(
                        cache_key=("geo", asset.key, view.path),
                        name=view.path,
                        verts=verts,
                        tris=tris,
                        body_col=col,
                        body_from_mesh_pos=lp_pos,
                        body_from_mesh_quat=lp_quat,
                        com=com,
                        has_local_pose=True,
                    )
                )
        else:
            root = None if asset_filter is None else asset_filter.root
            entity_links = {
                src
                for src, canon in getattr(desc, "body_canonical_paths", ())
                if canon == rigid_entity.path or (canon is not None and canon.startswith(rigid_entity.path + "/"))
            }

            def _matches_entity(
                g,
                _root=root,
                _entity_links=entity_links,
                _entity_path=rigid_entity.path,
            ) -> bool:
                gp = g.path.lstrip("/")
                if _root is not None:
                    r = _root.lstrip("/")
                    return gp == r or gp.startswith(r + "/") or gp.endswith("/" + r)
                if g.body_path is not None and g.body_path in _entity_links:
                    return True
                p = _entity_path.lstrip("/")
                return (
                    gp == p
                    or gp.startswith(p + "/")
                    or (g.body_path is None and len(compiled_rigid_by_env) == 1 and len(scene.entities) <= 2)
                )

            matched_geoms = [
                g
                for g in desc.geoms
                if ((g.mesh_vertices and g.mesh_faces) or (g.geom_type == "box" and len(g.size) == 3))
                and _matches_entity(g)
            ]
            if not matched_geoms:
                raise ValueError(f"boundary filter {root!r} on {rigid_entity.path!r} matched no mesh/box geoms")

            asset_key = None if asset is None else asset.key
            for geom in matched_geoms:
                if geom.mesh_vertices and geom.mesh_faces:
                    verts = np.asarray(geom.mesh_vertices, dtype=np.float32).reshape(-1, 3)
                    tris = np.asarray(geom.mesh_faces, dtype=np.int32).reshape(-1, 3)
                else:
                    verts, tris = box_primitive_mesh(geom.size)
                lp_pos = (0.0, 0.0, 0.0)
                lp_quat = (0.0, 0.0, 0.0, 1.0)
                has_local_pose = geom.local_pose is not None
                if geom.local_pose is not None:
                    lp_pos = tuple(float(v) for v in geom.local_pose[0])
                    lp_quat = tuple(float(v) for v in geom.local_pose[1])
                if geom.body_path is None or not pose_binding.offsets:
                    col = -1
                    com = (0.0, 0.0, 0.0)
                else:
                    body = bodies_by_path[geom.body_path]
                    com = tuple(float(v) for v in (body.center_of_mass or (0.0, 0.0, 0.0)))
                    col = resolve_rigid_body_column(rigid_entity, pose_binding, body.path, entity_body_paths)
                entries.append(
                    ResolvedBoundaryMesh(
                        cache_key=("geom", asset_key, geom.path),
                        name=geom.path,
                        verts=verts,
                        tris=tris,
                        body_col=col,
                        body_from_mesh_pos=lp_pos,
                        body_from_mesh_quat=lp_quat,
                        com=com,
                        geom_type=getattr(geom, "geom_type", None),
                        geom_size=tuple(float(v) for v in getattr(geom, "size", ())),
                        has_local_pose=has_local_pose,
                    )
                )
        env_entries.append(entries)

    local_slot_count = len(env_entries[0])
    if any(len(e) != local_slot_count for e in env_entries):
        raise ValueError(
            f"boundary {rigid_entity.path!r} matched inconsistent mesh counts across envs: "
            f"{[len(e) for e in env_entries]}"
        )
    return env_entries


def register_particle_entity_fields(
    sim_data: Any,
    *,
    owner: str,
    entity_spans: Sequence[tuple[Any, int, int]],
    packed_fields: Mapping[str, Any],
    active_np: np.ndarray,
    num_envs: int,
    env_capacity: int,
    device: str,
    packed_counts: ek.EkArray | None = None,
) -> dict[str, Any]:
    """Register packed per-entity particle columns and per-row active counts in ``SimData``."""
    entity_counts: dict[str, Any] = {}
    for index, (entity, span_offset, span_count) in enumerate(entity_spans):
        offsets = tuple(row * env_capacity + span_offset for row in range(num_envs))
        counts = tuple(span_count for _ in range(num_envs))
        for field_name, storage_arr in packed_fields.items():
            sim_data.register_field(
                entity.path,
                field_name,
                storage_arr,
                mode="packed_span",
                owner=owner,
                offsets=offsets,
                counts=counts,
            )
        active_counts = np.array(
            [
                int(active_np[row * env_capacity + span_offset : row * env_capacity + span_offset + span_count].sum())
                for row in range(num_envs)
            ],
            dtype=np.int32,
        )
        if packed_counts is None:
            count_arr = ek.array(active_counts, dtype=ek.int32, device=device)
        else:
            start = index * num_envs
            count_arr = packed_counts[start : start + num_envs]
            count_arr.assign(active_counts)
        entity_counts[entity.path] = count_arr
        sim_data.register_field(
            entity.path,
            "count",
            count_arr,
            mode="row_slice",
            owner=owner,
        )
    return entity_counts
