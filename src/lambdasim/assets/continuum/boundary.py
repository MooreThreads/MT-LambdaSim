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

"""Shared rigid-to-continuum boundary declarations and mesh bindings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from lambdasim.core.selection import AssetFilter


@dataclass(frozen=True, slots=True)
class BoxBoundaryDeclaration:
    """Declarative static hollow-box AABB boundary baked into a single volume map / SDF."""

    lower: tuple[float, float, float]
    """Interior AABB minimum corner ``(x, y, z)`` [m]."""
    upper: tuple[float, float, float]
    """Interior AABB maximum corner ``(x, y, z)`` [m]."""
    wall_thickness: float | None = None
    """Solid wall thickness [m]; defaults to solver-appropriate thickness when omitted."""
    open_top: bool = False
    """If True, leave the ``+Z`` face open; otherwise enclose all 6 faces."""
    name: str = "box_boundary"
    """Diagnostic name for the baked boundary."""

    def __post_init__(self) -> None:
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("lower and upper must be 3-tuples")
        for lo, hi in zip(self.lower, self.upper):
            if not (math.isfinite(float(lo)) and math.isfinite(float(hi))):
                raise ValueError("lower and upper must be finite")
            if float(hi) <= float(lo):
                raise ValueError(f"upper must be strictly greater than lower, got {self.lower} .. {self.upper}")
        if self.wall_thickness is not None and (
            not math.isfinite(float(self.wall_thickness)) or float(self.wall_thickness) <= 0.0
        ):
            raise ValueError(f"wall_thickness must be positive, got {self.wall_thickness}")


@dataclass(frozen=True, slots=True)
class BoundaryDeclaration:
    """Declarative one-way rigid boundary binding attached to a continuum solver before finalize."""

    rigid_entity: Any
    """Owning ``RigidEntity`` handle whose body motion drives the boundary."""
    filter: AssetFilter | None = None
    """Optional ``AssetFilter`` selecting boundary meshes within the rigid asset."""
    mode: int | None = None
    """Optional per-boundary contact mode override (e.g. MPM 0=slip, 1=sticky, 2=separate)."""
    friction: float | None = None
    """Optional per-boundary Coulomb friction override."""
    thickness: float | None = None
    """Optional per-boundary contact activation band thickness override [m]."""


@dataclass(frozen=True, slots=True)
class RigidBoundaryMeshBinding:
    """Compiled mount record binding one normalized mesh-local triangle mesh to a rigid body.

    Shared by DFSPH and MPM-Lite adapters; contains geometry identity, body ownership, and
    the rigid mount transform ``body_from_mesh`` without baking solver-specific SDFs or
    volume maps.
    """

    entity_path: str
    """Logical ``RigidEntity`` path in the owning scene."""
    variant_index: int
    """Asset variant index within the entity's declared variants."""
    source_prim_path: str
    """Source USD/asset prim path used for diagnostics."""
    positions: Any
    """Read-only mesh-local metric vertices ``ek.vec3[V]`` on the target device."""
    triangles: Any
    """Read-only zero-based local triangle indices ``ek.vec3i[T]`` on the target device."""
    mesh_cache_key: str
    """Content/version cache key for the normalized mesh-local geometry."""
    body: str | None
    """Unique moving body/link name, or ``None`` for a world-fixed static mount."""
    body_from_mesh_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Right-handed metric translation from mesh frame to body frame [m]."""
    body_from_mesh_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Right-handed unit quaternion ``(x, y, z, w)`` rotating mesh frame into body frame."""

    def __post_init__(self) -> None:
        if not isinstance(self.entity_path, str) or not self.entity_path.strip():
            raise ValueError("entity_path must be a non-empty string")
        if isinstance(self.variant_index, bool) or not isinstance(self.variant_index, int) or self.variant_index < 0:
            raise ValueError("variant_index must be a non-negative integer")
        if not isinstance(self.mesh_cache_key, str) or not self.mesh_cache_key.strip():
            raise ValueError("mesh_cache_key must be a non-empty string")
        if self.body is not None and (not isinstance(self.body, str) or not self.body.strip()):
            raise ValueError("body must be a non-empty string or None for static mounts")
        if len(self.body_from_mesh_pos) != 3 or not all(math.isfinite(float(v)) for v in self.body_from_mesh_pos):
            raise ValueError("body_from_mesh_pos must be a finite 3-tuple")
        if len(self.body_from_mesh_quat) != 4 or not all(math.isfinite(float(v)) for v in self.body_from_mesh_quat):
            raise ValueError("body_from_mesh_quat must be a finite 4-tuple (x, y, z, w)")
        norm_sq = sum(float(v) * float(v) for v in self.body_from_mesh_quat)
        if not math.isfinite(norm_sq) or abs(norm_sq - 1.0) > 1e-3:
            raise ValueError(f"body_from_mesh_quat must be a unit quaternion, got norm^2={norm_sq}")

    @property
    def is_static(self) -> bool:
        """Return True when this mesh mount is fixed in world coordinates."""
        return self.body is None


def box_primitive_mesh(half_extents: tuple[float, float, float]):
    """Return outward-oriented ``(vertices[8,3], triangles[12,3])`` for an axis-aligned box."""
    import numpy as np

    hx, hy, hz = (float(half_extents[0]), float(half_extents[1]), float(half_extents[2]))
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z
            [4, 5, 6],
            [4, 6, 7],  # +Z
            [0, 1, 5],
            [0, 5, 4],  # -Y
            [2, 3, 7],
            [2, 7, 6],  # +Y
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
        ],
        dtype=np.int32,
    )
    return verts, tris


def hollow_box_mesh(
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    *,
    wall_thickness: float = 0.05,
    open_top: bool = False,
):
    """Return watertight ``(vertices[16,3], triangles[T,3])`` for a hollow AABB shell.

    The interior cavity spans ``[lower, upper]`` with inward-pointing normals (fluid-facing);
    the solid shell extends outward by ``wall_thickness`` on all enclosed sides.
    """
    import numpy as np

    ix0, iy0, iz0 = (float(lower[0]), float(lower[1]), float(lower[2]))
    ix1, iy1, iz1 = (float(upper[0]), float(upper[1]), float(upper[2]))
    t = float(wall_thickness)
    if t <= 0.0:
        raise ValueError(f"wall_thickness must be positive, got {t}")

    ox0, oy0, oz0 = ix0 - t, iy0 - t, iz0 - t
    ox1, oy1, oz1 = ix1 + t, iy1 + t, (iz1 if open_top else iz1 + t)

    verts = np.array(
        [
            # Outer 0..7
            [ox0, oy0, oz0],
            [ox1, oy0, oz0],
            [ox1, oy1, oz0],
            [ox0, oy1, oz0],
            [ox0, oy0, oz1],
            [ox1, oy0, oz1],
            [ox1, oy1, oz1],
            [ox0, oy1, oz1],
            # Inner 8..15
            [ix0, iy0, iz0],
            [ix1, iy0, iz0],
            [ix1, iy1, iz0],
            [ix0, iy1, iz0],
            [ix0, iy0, iz1],
            [ix1, iy0, iz1],
            [ix1, iy1, iz1],
            [ix0, iy1, iz1],
        ],
        dtype=np.float32,
    )
    faces = [
        # Outer shell (outward normals)
        [0, 2, 1],
        [0, 3, 2],  # -Z
        [0, 1, 5],
        [0, 5, 4],  # -Y
        [2, 3, 7],
        [2, 7, 6],  # +Y
        [0, 4, 7],
        [0, 7, 3],  # -X
        [1, 2, 6],
        [1, 6, 5],  # +X
        # Inner cavity (inward normals into fluid)
        [8, 9, 10],
        [8, 10, 11],  # -Z floor (+Z normal)
        [8, 13, 9],
        [8, 12, 13],  # -Y wall (+Y normal)
        [10, 15, 11],
        [10, 14, 15],  # +Y wall (-Y normal)
        [8, 15, 12],
        [8, 11, 15],  # -X wall (+X normal)
        [9, 14, 10],
        [9, 13, 14],  # +X wall (-X normal)
    ]
    if open_top:
        faces.extend(
            [
                [4, 5, 13],
                [4, 13, 12],  # -Y rim (+Z normal)
                [5, 6, 14],
                [5, 14, 13],  # +X rim (+Z normal)
                [6, 7, 15],
                [6, 15, 14],  # +Y rim (+Z normal)
                [7, 4, 12],
                [7, 12, 15],  # -X rim (+Z normal)
            ]
        )
    else:
        faces.extend(
            [
                [4, 5, 6],
                [4, 6, 7],  # Outer +Z
                [12, 14, 13],
                [12, 15, 14],  # Inner +Z (-Z normal)
            ]
        )
    return verts, np.array(faces, dtype=np.int32)


def _matrix_to_rigid_pose_and_scale(
    matrix: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], Any]:
    """Decompose a 4x4 affine transform into ``(pos, quat_xyzw, linear_scale_3x3)``."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    pos = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))
    lin = m[:3, :3]
    u, s, vt = np.linalg.svd(lin)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        s[-1] *= -1.0
        rot = u @ vt
    scale_mat = rot.T @ lin
    quat = Rotation.from_matrix(rot).as_quat()  # xyzw
    return pos, (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), scale_mat


def _compose_se3(
    pos_a: tuple[float, float, float],
    quat_a: tuple[float, float, float, float],
    pos_b: tuple[float, float, float],
    quat_b: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return ``T_a * T_b`` for SE(3) poses with ``(x, y, z, w)`` quaternions."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    ra = Rotation.from_quat(quat_a)
    rb = Rotation.from_quat(quat_b)
    p = np.asarray(pos_a, dtype=np.float64) + ra.apply(np.asarray(pos_b, dtype=np.float64))
    q = (ra * rb).as_quat()
    return (float(p[0]), float(p[1]), float(p[2])), (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def select_geo_domain_mesh_views(
    domain: Any,
    *,
    asset_filter: AssetFilter | None = None,
    preferred_roles: tuple[str, ...] = (),
) -> list[int]:
    """Select Mesh view indices from a ``GeoDomain`` by filter or canonical role."""
    if domain is None:
        return []
    mesh_indices = [
        idx
        for idx in range(domain.num_geo_views())
        if domain.get_view(idx).attributes.get("usd_geometry_type") == "Mesh"
    ]
    if asset_filter is not None:
        matched = [idx for idx in mesh_indices if asset_filter.matches(domain.get_view(idx).path)]
        if matched:
            return matched
        if (
            asset_filter.root != "/"
            and not asset_filter.include
            and not asset_filter.exclude
            and not asset_filter.patterns
        ):
            tail = asset_filter.root.lstrip("/")
            return [
                idx
                for idx in mesh_indices
                if (p := domain.get_view(idx).path.lstrip("/")) == tail
                or p.endswith("/" + tail)
                or f"/{tail}/" in domain.get_view(idx).path
            ]
        return []
    if preferred_roles:
        role_set = set(preferred_roles)
        by_role = [idx for idx in mesh_indices if domain.get_view(idx).role in role_set]
        if by_role:
            return by_role
    return []


def extract_geo_domain_view_mesh(
    domain: Any,
    view_index: int,
    *,
    body_xform_node_id: int | None = None,
) -> tuple[Any, Any, tuple[float, float, float], tuple[float, float, float, float]]:
    """Extract normalized right-handed metric ``(vertices[V,3], triangles[T,3], rel_pos, rel_quat_xyzw)``.

    ``rel_pos, rel_quat_xyzw`` is ``body_from_mesh`` when ``body_xform_node_id`` is given,
    otherwise ``asset_root_from_mesh``. Any non-rigid scale in the relative transform is baked
    into ``vertices`` so the returned pose is pure SE(3).
    """
    import numpy as np

    view = domain.get_view(view_index)
    handle = domain.get_view_handle(view_index)
    geom = handle.geometry

    stage_meta = (getattr(domain, "metadata", None) or {}).get("usd_stage") or {}
    meters = float(stage_meta.get("meters_per_unit", stage_meta.get("metersPerUnit", 1.0)))

    pts_all = geom.point_attribs["__ektro_origin_P"].to_numpy().astype(np.float32)
    pstart = 0 if view.point_range is None else int(view.point_range[0])
    pcount = int(handle.num_points())
    pts = pts_all[pstart : pstart + pcount].copy()
    if abs(meters - 1.0) > 1e-9:
        pts *= np.float32(meters)

    topo = geom.mesh(position_attr="__ektro_origin_P").topology.loop_triangles()
    all_tris = topo.point_indices.numpy().astype(np.int32)
    mask = (all_tris[:, 0] >= pstart) & (all_tris[:, 0] < pstart + pcount)
    tris = np.ascontiguousarray(all_tris[mask] - pstart, dtype=np.int32)

    orientation = view.attributes.get("usd_schema_attribs", {}).get("orientation", {}).get("value")
    if orientation == "leftHanded":
        tris = np.ascontiguousarray(tris[:, [0, 2, 1]], dtype=np.int32)

    def _node_world_mat(node_id: int) -> np.ndarray:
        raw = domain.get_world_transform(node_id)
        mat = np.asarray(raw, dtype=np.float64).reshape(4, 4).copy()
        if abs(meters - 1.0) > 1e-9:
            mat[:3, 3] *= meters
        return mat

    view_node_id = handle.get_xform_node_id()
    t_view = _node_world_mat(view_node_id) if view_node_id >= 0 else np.eye(4, dtype=np.float64)
    if body_xform_node_id is not None and body_xform_node_id >= 0:
        t_body = _node_world_mat(body_xform_node_id)
        t_rel = np.linalg.inv(t_body) @ t_view
    else:
        t_rel = t_view

    rel_pos, rel_quat, scale_mat = _matrix_to_rigid_pose_and_scale(t_rel)
    if not np.allclose(scale_mat, np.eye(3), atol=1e-6):
        pts = np.ascontiguousarray((pts.astype(np.float64) @ scale_mat.T).astype(np.float32))
        if np.linalg.det(scale_mat) < 0.0:
            tris = np.ascontiguousarray(tris[:, [0, 2, 1]], dtype=np.int32)

    return pts, tris, rel_pos, rel_quat


def resolve_view_body_node_id(
    domain: Any,
    view_index: int,
    body_paths: set[str],
    body_path_aliases: dict[str, str] | None = None,
) -> tuple[str | None, int | None]:
    """Walk up ``domain`` xform ancestors from ``view_index`` to find its owning compiled rigid body."""
    handle = domain.get_view_handle(view_index)
    node_id = handle.get_xform_node_id()
    aliases = body_path_aliases or {}
    while node_id >= 0:
        node = domain.get_xform_node(node_id)
        if node.path in body_paths:
            return node.path, node_id
        aliased = aliases.get(node.path)
        if aliased is not None and aliased in body_paths:
            return aliased, node_id
        node_id = node.parent_id
    return None, None
