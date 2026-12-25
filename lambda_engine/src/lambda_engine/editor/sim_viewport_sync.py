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

"""Read-only zero-COW SimData to OpenGL viewport projection for LambdaEngine v0.7."""

from __future__ import annotations

from array import array
import ctypes
from dataclasses import dataclass
import math
import struct

import ektro as ek
from lambdasim.entities.base import Entity
from lambdasim.entities.deformable import SoftEntity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.entities.rigid import RigidEntity
from lambdasim.scene.scene import Scene

from ..ui.qt_opengl_renderer import _source_cache_key
from ..ui.viewport_renderer import (
    Mat44Tuple,
    Vec3Tuple,
    ViewportParticleCloud,
    ViewportRenderSnapshot,
)
from .viewport_adapter import _entity_geo_domain
from .viewport_transforms import _ViewportTransformState

_DEFAULT_PARTICLE_COLOR: Vec3Tuple = (0.22, 0.58, 0.92)
_DEFAULT_PARTICLE_RADIUS: float = 0.01


@dataclass(frozen=True, slots=True)
class _RigidNodeBinding:
    entity_id: int
    xform_node_id: int
    link_index: int
    local_offset: ek.mat44


@dataclass(frozen=True, slots=True)
class _SoftSourceBinding:
    source_cache_key: object
    geometry_point_count: int
    view_point_start: int
    sim_point_start: int
    point_count: int
    subset_point_indices: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class SimViewportFrame:
    """Committed per-step runtime visual projection for one OpenGL viewport."""

    runtime_positions: tuple[tuple[object, object], ...]
    particle_clouds: tuple[ViewportParticleCloud, ...]
    particle_bounds: ek.AABB | None
    sim_revision: int


def pose7_to_mat44(
    px: float,
    py: float,
    pz: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> ek.mat44:
    """Convert one XYZ + XYZW rigid pose into a row-major ek.mat44 without numpy."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 1.0e-12:
        inv = 1.0 / norm
        x, y, z, w = qx * inv, qy * inv, qz * inv, qw * inv
    else:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return ek.mat44(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), float(px)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), float(py)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), float(pz)],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _mat44_to_tuple(matrix: ek.mat44) -> Mat44Tuple:
    return tuple(float(matrix[row, col]) for row in range(4) for col in range(4))


def _orthonormalize_rigid_mat44(matrix: ek.mat44) -> ek.mat44:
    """Strip authored scale from a 4x4 rest transform, matching RenderTemplate."""
    cols: list[list[float]] = []
    for col in range(3):
        vx = float(matrix[0, col])
        vy = float(matrix[1, col])
        vz = float(matrix[2, col])
        length = math.sqrt(vx * vx + vy * vy + vz * vz)
        if length > 1.0e-12:
            inv = 1.0 / length
            cols.append([vx * inv, vy * inv, vz * inv])
        else:
            cols.append([1.0 if col == 0 else 0.0, 1.0 if col == 1 else 0.0, 1.0 if col == 2 else 0.0])
    return ek.mat44(
        [
            [cols[0][0], cols[1][0], cols[2][0], float(matrix[0, 3])],
            [cols[0][1], cols[1][1], cols[2][1], float(matrix[1, 3])],
            [cols[0][2], cols[1][2], cols[2][2], float(matrix[2, 3])],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _rigid_inverse(matrix: ek.mat44) -> ek.mat44:
    """Invert an orthonormal rigid 4x4 matrix without numpy."""
    tx, ty, tz = float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])
    r00, r01, r02 = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    r10, r11, r12 = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])
    r20, r21, r22 = float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])
    itx = -(r00 * tx + r10 * ty + r20 * tz)
    ity = -(r01 * tx + r11 * ty + r21 * tz)
    itz = -(r02 * tx + r12 * ty + r22 * tz)
    return ek.mat44(
        [
            [r00, r10, r20, itx],
            [r01, r11, r21, ity],
            [r02, r12, r22, itz],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _cpu_contiguous(value: ek.EkArray) -> ek.EkArray:
    if str(value.device) == "cpu" and value.is_contiguous:
        return value
    return ek.clone(value, device="cpu")


def _extract_env_xyz_bytes(
    arr: ek.EkArray,
    *,
    expected_points: int | None = None,
) -> tuple[bytes, int]:
    """Return contiguous float32 XYZ bytes and point count for a single env slice."""
    host = _cpu_contiguous(arr)
    shape = tuple(int(dim) for dim in host.shape)
    if len(shape) == 3:
        point_count = shape[1]
        if shape[2] != 3:
            raise ValueError(f"expected (*, N, 3) positions, got {shape}")
    elif len(shape) == 2:
        point_count = shape[0]
        if shape[1] != 3:
            raise ValueError(f"expected (N, 3) positions, got {shape}")
    elif len(shape) == 1 and host.dtype == ek.vec3:
        point_count = shape[0]
    else:
        raise ValueError(f"unsupported position array shape={shape}, dtype={host.dtype}")
    if expected_points is not None and point_count != expected_points:
        raise ValueError(f"position point count mismatch: got {point_count}, expected {expected_points}")
    nbytes = point_count * 12
    raw = ctypes.string_at(host.ptr, nbytes)
    return raw, point_count


def _bytes_to_vec3_array(raw: bytes, point_count: int) -> ek.EkArray:
    """Wrap packed float32 XYZ bytes into a CPU contiguous ek.array[ek.vec3]."""
    out = ek.empty((point_count,), dtype=ek.vec3, device="cpu")
    if point_count > 0:
        ctypes.memmove(out.ptr, raw, point_count * 12)
    return out


def _gather_subset_bytes(
    view_raw: bytes,
    subset_indices: tuple[int, ...],
) -> bytes:
    out = bytearray(len(subset_indices) * 12)
    for dst_index, src_index in enumerate(subset_indices):
        src_off = src_index * 12
        dst_off = dst_index * 12
        out[dst_off : dst_off + 12] = view_raw[src_off : src_off + 12]
    return bytes(out)


def _compact_active_particles(
    raw_xyz: bytes,
    total_points: int,
    active_arr: ek.EkArray | None,
) -> tuple[bytes, int, ek.AABB | None]:
    """Filter active particles and compute world AABB in a single pass without numpy."""
    if total_points <= 0:
        return b"", 0, None
    floats = struct.unpack_from(f"{total_points * 3}f", raw_xyz, 0)
    active_flags: list[int] | None = None
    if active_arr is not None:
        host_active = _cpu_contiguous(active_arr)
        active_flags = [int(v) for v in host_active.to_list()[:total_points]]

    out = array("f")
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    count = 0
    for idx in range(total_points):
        if active_flags is not None and active_flags[idx] == 0:
            continue
        base = idx * 3
        px, py, pz = floats[base], floats[base + 1], floats[base + 2]
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            continue
        out.append(px)
        out.append(py)
        out.append(pz)
        if px < min_x:
            min_x = px
        if py < min_y:
            min_y = py
        if pz < min_z:
            min_z = pz
        if px > max_x:
            max_x = px
        if py > max_y:
            max_y = py
        if pz > max_z:
            max_z = pz
        count += 1
    if count == 0:
        return b"", 0, None
    bounds = ek.AABB(
        min=ek.vec3(min_x, min_y, min_z),
        max=ek.vec3(max_x, max_y, max_z),
    )
    return out.tobytes(), count, bounds


def _union_aabb(first: ek.AABB | None, second: ek.AABB | None) -> ek.AABB | None:
    if first is None:
        return second
    if second is None:
        return first
    return ek.AABB(
        min=ek.vec3(
            min(float(first.min[0]), float(second.min[0])),
            min(float(first.min[1]), float(second.min[1])),
            min(float(first.min[2]), float(second.min[2])),
        ),
        max=ek.vec3(
            max(float(first.max[0]), float(second.max[0])),
            max(float(first.max[1]), float(second.max[1])),
            max(float(first.max[2]), float(second.max[2])),
        ),
    )


def _resolve_particle_radius(entity: ParticleEntity) -> float:
    display = getattr(entity, "_display", None)
    if isinstance(display, dict) and display.get("particle_radius"):
        radius = float(display["particle_radius"])
        if math.isfinite(radius) and radius > 0.0:
            return radius
    cfg = getattr(entity.solver, "config", None)
    radius = getattr(cfg, "particle_radius", None)
    if radius is not None and math.isfinite(float(radius)) and float(radius) > 0.0:
        return float(radius)
    return _DEFAULT_PARTICLE_RADIUS


def _resolve_particle_color(entity: ParticleEntity) -> Vec3Tuple:
    vis = entity.visualization
    if vis is not None and vis.color is not None:
        return vis.color
    display = getattr(entity, "_display", None)
    mat = display.get("material") if isinstance(display, dict) else None
    base_color = getattr(mat, "base_color", None)
    if base_color is not None and len(base_color) >= 3:
        return (float(base_color[0]), float(base_color[1]), float(base_color[2]))
    return _DEFAULT_PARTICLE_COLOR


class SceneSimViewportSync:
    """Project committed SimData outputs for env_index into OpenGL viewport overlays (0 COW)."""

    def __init__(
        self,
        scene: Scene,
        *,
        env_index: int = 0,
    ) -> None:
        if not isinstance(scene, Scene):
            raise TypeError("scene must be a lambdasim Scene")
        if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
            raise ValueError("env_index must be a non-negative int")
        self._scene = scene
        self._env_index = env_index
        self._bound_snapshot_id: int | None = None
        self._rigid_bindings: dict[int, tuple[_RigidNodeBinding, ...]] = {}
        self._soft_bindings: dict[int, tuple[_SoftSourceBinding, ...]] = {}

    @property
    def env_index(self) -> int:
        return self._env_index

    def invalidate_bindings(self) -> None:
        """Clear cached rigid/soft topology bindings after snapshot rebuild."""
        self._bound_snapshot_id = None
        self._rigid_bindings.clear()
        self._soft_bindings.clear()

    def _ensure_bindings(self, snapshot: ViewportRenderSnapshot) -> None:
        key = id(snapshot.records)
        if self._bound_snapshot_id == key:
            return
        self._rigid_bindings.clear()
        self._soft_bindings.clear()
        self._build_rigid_bindings()
        self._build_soft_bindings(snapshot)
        self._bound_snapshot_id = key

    def _build_rigid_bindings(self) -> None:
        for entity in self._scene.entities:
            if not isinstance(entity, RigidEntity):
                continue
            domain = _entity_geo_domain(entity)
            if domain is None or not entity.link_paths:
                continue
            bindings = self._resolve_entity_rigid_bindings(entity, domain)
            if bindings:
                self._rigid_bindings[id(entity)] = bindings

    @staticmethod
    def _resolve_entity_rigid_bindings(
        entity: RigidEntity,
        domain: ek.GeoDomain,
    ) -> tuple[_RigidNodeBinding, ...]:
        link_to_idx = {path: idx for idx, path in enumerate(entity.link_paths)}
        asset = entity.asset_for(0)
        prim = None if asset is None else asset.metadata.get("primitive")
        prim_idx = None
        if prim is not None and not prim.static and prim.path in link_to_idx:
            prim_idx = link_to_idx[prim.path]
        result: list[_RigidNodeBinding] = []
        for node_id in range(domain.num_xform_nodes()):
            binding = SceneSimViewportSync._bind_one_rigid_node(
                entity,
                domain,
                node_id,
                link_to_idx,
                prim_idx,
            )
            if binding is not None:
                result.append(binding)
        return tuple(result)

    @staticmethod
    def _bind_one_rigid_node(
        entity: RigidEntity,
        domain: ek.GeoDomain,
        node_id: int,
        link_to_idx: dict[str, int],
        prim_idx: int | None,
    ) -> _RigidNodeBinding | None:
        ancestor = node_id
        matched_idx: int | None = None
        while ancestor >= 0:
            anc_path = domain.get_xform_node(ancestor).path
            if anc_path in link_to_idx:
                matched_idx = link_to_idx[anc_path]
                break
            ancestor = int(domain.get_xform_node(ancestor).parent_id)
        node_rest = domain.get_world_transform(node_id)
        if matched_idx is not None and ancestor >= 0:
            body_rest = _orthonormalize_rigid_mat44(domain.get_world_transform(ancestor))
            local_offset = _rigid_inverse(body_rest) @ node_rest
            return _RigidNodeBinding(id(entity), node_id, matched_idx, local_offset)
        if prim_idx is not None:
            return _RigidNodeBinding(id(entity), node_id, prim_idx, node_rest)
        return None

    def _build_soft_bindings(self, snapshot: ViewportRenderSnapshot) -> None:
        records_by_name: dict[str, list[object]] = {}
        for record in snapshot.records:
            records_by_name.setdefault(record.object_name, []).append(record)
        for entity in self._scene.entities:
            if not isinstance(entity, SoftEntity):
                continue
            domain = _entity_geo_domain(entity)
            if domain is None:
                continue
            entity_records = records_by_name.get(entity.name, [])
            if not entity_records:
                continue
            bindings = self._resolve_entity_soft_bindings(entity, domain, entity_records)
            if bindings:
                self._soft_bindings[id(entity)] = bindings

    @staticmethod
    def _resolve_entity_soft_bindings(
        entity: SoftEntity,
        domain: ek.GeoDomain,
        entity_records: list[object],
    ) -> tuple[_SoftSourceBinding, ...]:
        view_sim_starts: dict[int, tuple[int, int]] = {}
        sim_cursor = 0
        for mesh_path in entity.render_mesh_paths:
            for vid in range(domain.num_geo_views()):
                if domain.get_view(vid).path != mesh_path:
                    continue
                handle = domain.get_view_handle(vid)
                pts = int(handle.num_points())
                view_sim_starts[vid] = (sim_cursor, pts)
                sim_cursor += pts
                break
        bindings: list[_SoftSourceBinding] = []
        for record in entity_records:
            view_id = record.view_id
            if view_id is None or view_id not in view_sim_starts:
                continue
            sim_start, pts = view_sim_starts[view_id]
            source = record.source
            view_desc = domain.get_view(view_id)
            view_start = 0 if view_desc.point_range is None else int(view_desc.point_range[0])
            bindings.append(
                _SoftSourceBinding(
                    source_cache_key=_source_cache_key(source),
                    geometry_point_count=int(source.point_count),
                    view_point_start=view_start,
                    sim_point_start=sim_start,
                    point_count=pts,
                    subset_point_indices=source.subset_point_indices,
                )
            )
        return tuple(bindings)

    def _sync_rigids(self, transform_state: _ViewportTransformState | None) -> None:
        if transform_state is None or not self._rigid_bindings:
            return
        overrides: dict[tuple[int, int], Mat44Tuple] = {}
        env_ids = (self._env_index,)
        for entity in self._scene.entities:
            bindings = self._rigid_bindings.get(id(entity))
            if not bindings:
                continue
            try:
                poses_view = entity.get_link_poses(env_ids=env_ids)
            except KeyError:
                continue
            host = _cpu_contiguous(poses_view.refresh())
            num_links = int(host.shape[1])
            flat = struct.unpack_from(f"{num_links * 7}f", ctypes.string_at(host.ptr, num_links * 28), 0)
            for item in bindings:
                base = item.link_index * 7
                body_world = pose7_to_mat44(
                    flat[base],
                    flat[base + 1],
                    flat[base + 2],
                    flat[base + 3],
                    flat[base + 4],
                    flat[base + 5],
                    flat[base + 6],
                )
                world = body_world @ item.local_offset
                overrides[(item.entity_id, item.xform_node_id)] = _mat44_to_tuple(world)
        if overrides:
            transform_state.set_runtime_matrices(overrides)

    def _sync_softs(self) -> tuple[tuple[object, object], ...]:
        if not self._soft_bindings:
            return ()
        env_ids = (self._env_index,)
        packed_by_key: dict[object, bytearray] = {}
        counts_by_key: dict[object, int] = {}
        for entity in self._scene.entities:
            bindings = self._soft_bindings.get(id(entity))
            if not bindings or not isinstance(entity, SoftEntity):
                continue
            raw_xyz = self._read_soft_xyz_bytes(entity, env_ids)
            if raw_xyz is None:
                continue
            for item in bindings:
                slice_bytes = raw_xyz[item.sim_point_start * 12 : (item.sim_point_start + item.point_count) * 12]
                if item.subset_point_indices is not None:
                    subset_raw = _gather_subset_bytes(slice_bytes, item.subset_point_indices)
                    packed_by_key[item.source_cache_key] = bytearray(subset_raw)
                    counts_by_key[item.source_cache_key] = len(item.subset_point_indices)
                    continue
                buf = packed_by_key.get(item.source_cache_key)
                if buf is None:
                    buf = bytearray(item.geometry_point_count * 12)
                    packed_by_key[item.source_cache_key] = buf
                    counts_by_key[item.source_cache_key] = item.geometry_point_count
                dst_off = item.view_point_start * 12
                buf[dst_off : dst_off + len(slice_bytes)] = slice_bytes
        return tuple(
            (key, _bytes_to_vec3_array(bytes(buf), counts_by_key[key]))
            for key, buf in packed_by_key.items()
        )

    @staticmethod
    def _read_soft_xyz_bytes(
        entity: SoftEntity,
        env_ids: tuple[int, ...],
    ) -> bytes | None:
        try:
            view = (
                entity.get_deform_positions(env_ids=env_ids)
                if entity.render_binding_path is not None
                else entity.get_positions(env_ids=env_ids)
            )
        except KeyError:
            return None
        raw, _ = _extract_env_xyz_bytes(view.refresh())
        return raw

    def _sync_particles(
        self,
        revision: int,
    ) -> tuple[tuple[ViewportParticleCloud, ...], ek.AABB | None]:
        env_ids = (self._env_index,)
        clouds: list[ViewportParticleCloud] = []
        total_bounds: ek.AABB | None = None
        for entity in self._scene.entities:
            if not isinstance(entity, ParticleEntity):
                continue
            if entity.render_mode == "gaussian":
                continue
            try:
                pos_arr = entity.get_positions(env_ids=env_ids).refresh()
            except KeyError:
                continue
            active_arr: ek.EkArray | None = None
            try:
                active_arr = entity.get_active(env_ids=env_ids).refresh()
            except KeyError:
                active_arr = None
            raw_xyz, total_points = _extract_env_xyz_bytes(pos_arr)
            compact_raw, active_count, bounds = _compact_active_particles(
                raw_xyz,
                total_points,
                active_arr,
            )
            total_bounds = _union_aabb(total_bounds, bounds)
            visible = True if entity.visualization is None else bool(entity.visualization.visible)
            clouds.append(
                ViewportParticleCloud(
                    cloud_id=entity.name,
                    positions=compact_raw,
                    point_count=active_count,
                    point_radius=_resolve_particle_radius(entity),
                    color=_resolve_particle_color(entity),
                    visible=visible,
                    revision=revision,
                )
            )
        return tuple(clouds), total_bounds

    def sync(
        self,
        snapshot: ViewportRenderSnapshot,
    ) -> SimViewportFrame | None:
        """Read latest SimData for env_index, update rigid runtime matrices, and return overlays."""
        if not self._scene.finalized:
            return None
        self._ensure_bindings(snapshot)
        sim_revision = int(self._scene.sim_data.revision)
        self._sync_rigids(snapshot.transform_state)
        runtime_positions = self._sync_softs()
        particle_clouds, particle_bounds = self._sync_particles(sim_revision)
        return SimViewportFrame(
            runtime_positions=runtime_positions,
            particle_clouds=particle_clouds,
            particle_bounds=particle_bounds,
            sim_revision=sim_revision,
        )


__all__ = [
    "SceneSimViewportSync",
    "SimViewportFrame",
    "pose7_to_mat44",
]
