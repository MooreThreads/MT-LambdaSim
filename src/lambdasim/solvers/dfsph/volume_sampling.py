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

"""Container-interior volume sampling for DFSPH fluid initialization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ektro as ek
import numpy as np
from scipy.spatial.transform import Rotation

from lambdasim.assets.continuum.boundary import (
    _compose_se3,
    extract_geo_domain_view_mesh,
    resolve_view_body_node_id,
    select_geo_domain_mesh_views,
)
from lambdasim.solvers.couplers.rigid_continuum import resolve_rigid_body_column


def sample_volume_source(
    source: Any,
    *,
    particle_radius: float,
    num_envs: int,
    sim_data: Any,
    compiled_rigid_by_env: Sequence[Any],
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, np.ndarray]:
    """Sample container-local particles from a ``vessel_interior`` mesh via ACE SDF and VolumeSampling."""
    from alphacore_ektro.geometric.sdf import (
        SDFQuery_Data,
        TriangleMeshView,
        build_sdf,
        create_field,
        sample_sdf,
    )
    from alphacore_ektro.geometric.sdf import create_workspace as create_sdf_workspace
    from alphacore_ektro.geometric.sdf import release as release_sdf
    from alphacore_ektro.geometric.volume_sampling import (
        VolumeSamplingParams,
        read_report,
        sample_volume,
    )
    from alphacore_ektro.geometric.volume_sampling import create_workspace as create_vs_workspace
    from alphacore_ektro.geometric.volume_sampling import release as release_vs

    container = source.container
    spacing = 2.0 * float(particle_radius)
    voxel = min(spacing * 0.5, 0.0025)

    pose_binding = None
    body_q_arr = None
    try:
        pose_binding = sim_data.binding(container.path, "body_q")
        body_q_arr = sim_data.storage(pose_binding)
    except (KeyError, AttributeError):
        pose_binding = None
        body_q_arr = None

    init_tf = getattr(getattr(container, "_spec", None), "initial_transform", None)
    init_pos = (0.0, 0.0, 0.0) if init_tf is None else (float(init_tf[0]), float(init_tf[1]), float(init_tf[2]))
    init_quat = (
        (0.0, 0.0, 0.0, 1.0)
        if init_tf is None
        else (float(init_tf[3]), float(init_tf[4]), float(init_tf[5]), float(init_tf[6]))
    )

    cache: dict[tuple[Any, ...], np.ndarray] = {}
    env_points: list[np.ndarray] = []
    body_cols: list[int] = []

    for env_id in range(num_envs):
        asset = container.asset_for(env_id)
        domain = asset.geo_domain
        if domain is None:
            raise ValueError(f"VolumeSampling container {container.path!r} has no GeoDomain")
        desc = (
            compiled_rigid_by_env[env_id].description
            if env_id < len(compiled_rigid_by_env)
            else (compiled_rigid_by_env[0].description if compiled_rigid_by_env else None)
        )
        body_paths = {b.path for b in desc.bodies} if desc is not None else set()
        body_path_list = [b.path for b in desc.bodies] if desc is not None else []
        aliases = dict(getattr(desc, "body_path_aliases", ())) if desc is not None else {}

        views = select_geo_domain_mesh_views(
            domain,
            asset_filter=source.filter,
            preferred_roles=("vessel_interior",),
        )
        if not views:
            raise ValueError(
                f"VolumeSampling filter {source.filter!r} on {container.path!r} matched no interior mesh view"
            )
        view_idx = views[0]
        body_path, body_node_id = resolve_view_body_node_id(domain, view_idx, body_paths, aliases)
        col = resolve_rigid_body_column(container, pose_binding, body_path, body_path_list)
        body_cols.append(col)

        cache_key = (asset.key, view_idx, col == -1, source.volume, source.wall_clearance, particle_radius)
        pts_local = cache.get(cache_key)
        if pts_local is None:
            verts, tris, rel_pos, rel_quat = extract_geo_domain_view_mesh(
                domain,
                view_idx,
                body_xform_node_id=body_node_id if col >= 0 else None,
            )
            if col < 0:
                rel_pos, rel_quat = _compose_se3(init_pos, init_quat, rel_pos, rel_quat)
            verts_local = (
                Rotation.from_quat(rel_quat).apply(verts.astype(np.float64))
                + np.asarray(rel_pos, dtype=np.float64)[None, :]
            ).astype(np.float32)

            bmin = verts_local.min(axis=0)
            bmax = verts_local.max(axis=0)
            pad = max(4.0 * voxel, 0.01)
            origin = tuple(float(c) for c in (bmin - pad))
            ext = (bmax + pad) - (bmin - pad)
            res = tuple(int(np.ceil(e / voxel)) + 1 for e in ext)

            mesh_view = TriangleMeshView(
                positions=ek.array(verts_local, dtype=ek.vec3, device=device),
                triangles=ek.array(tris, dtype=ek.vec3i, device=device),
            )
            sdf_field = create_field(res, origin, (voxel, voxel, voxel), device=device, name="volume_sampling_sdf")
            sdf_ws = create_sdf_workspace(mesh_view, sdf_field)
            try:
                build_sdf(mesh_view, sdf_field, sdf_ws)
                est_max = max(64, int(np.prod(np.ceil((bmax - bmin) / spacing) + 3)))
                out_pos = ek.empty(est_max, dtype=ek.vec3, device=device)
                vs_params = VolumeSamplingParams(
                    radius=float(particle_radius),
                    mode="regular",
                    region_min=tuple(float(c) for c in bmin),
                    region_max=tuple(float(c) for c in bmax),
                )
                vs_ws = create_vs_workspace(sdf_field, out_pos, vs_params)
                try:
                    sample_volume(sdf_field, out_pos, vs_ws)
                    rep = read_report(vs_ws)
                finally:
                    release_vs(vs_ws)
                n_sel = int(rep["selected"])
                sampled = out_pos.to_numpy()[:n_sel].astype(np.float32, copy=True)

                clearance = float(source.wall_clearance)
                if clearance > 0.0 and sampled.shape[0] > 0:
                    q_pos = ek.array(sampled, dtype=ek.vec3, device=device)
                    q_dist = ek.empty(sampled.shape[0], dtype=ek.float32, device=device)
                    q_grad = ek.empty(sampled.shape[0], dtype=ek.vec3, device=device)
                    sample_sdf(sdf_field, SDFQuery_Data(positions=q_pos, distances=q_dist, gradients=q_grad))
                    dists = q_dist.to_numpy()
                    sampled = sampled[dists <= -clearance]
            finally:
                release_sdf(sdf_ws)

            if sampled.shape[0] == 0:
                raise ValueError(
                    f"VolumeSampling produced 0 particles for {container.path!r} "
                    f"(wall_clearance={source.wall_clearance})"
                )

            if source.volume is not None:
                target_vol = float(source.volume)
                target_n = max(1, round(target_vol / (spacing**3)))
                order = np.argsort(sampled[:, 2], kind="stable")
                sampled = sampled[order[: min(target_n, sampled.shape[0])]]
                realized_vol = float(sampled.shape[0]) * (spacing**3)
                if source.volume_tolerance is not None and abs(realized_vol - target_vol) > float(
                    source.volume_tolerance
                ):
                    raise ValueError(
                        f"VolumeSampling realized {realized_vol:.6e} m^3 vs target {target_vol:.6e} m^3 "
                        f"(tol={source.volume_tolerance:.6e})"
                    )
                if sampled.shape[0] < target_n and source.volume_tolerance is None:
                    raise ValueError(
                        f"VolumeSampling cavity held {sampled.shape[0]} particles "
                        f"(< target {target_n} for {target_vol:.6e} m^3)"
                    )

            pts_local = np.ascontiguousarray(sampled, dtype=np.float32)
            cache[cache_key] = pts_local
        env_points.append(pts_local)

    max_count = max(int(p.shape[0]) for p in env_points)
    loc_pos = np.zeros((num_envs, max_count, 3), dtype=np.float32)
    loc_vel = np.zeros((num_envs, max_count, 3), dtype=np.float32)
    loc_act = np.zeros((num_envs, max_count), dtype=np.int32)
    v_init = np.asarray(source.velocity, dtype=np.float32)
    for env_id, pts in enumerate(env_points):
        n = int(pts.shape[0])
        loc_pos[env_id, :n] = pts
        loc_vel[env_id, :n] = v_init[None, :]
        loc_act[env_id, :n] = 1

    if body_q_arr is None or getattr(body_q_arr, "shape", (0, 0, 0))[1] == 0:
        body_q_arr = ek.zeros((max(1, num_envs), 1, 7), dtype=ek.float32, device=device)

    return loc_pos, loc_vel, loc_act, body_q_arr, np.asarray(body_cols, dtype=np.int32)
