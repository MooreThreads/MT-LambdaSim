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

"""Compile rigid visual sources into the native renderer's immutable scene geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import inspect
from typing import Any

import ektro as ek
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from lambdasim.assets.rigid.reader import read_collider_paths
from lambdasim.assets.usd.purpose import effective_view_purposes, normalize_display_purposes
from lambdasim.assets.usd.visual_schema import (
    TextureSampler,
    _load_texture_to_ek_array,
    material_parameter_value,
    resolve_material_texture,
)
from lambdasim.rendering.types import (
    GeoFlag,
    PBRMaterial,
    RenderGeometry,
    RenderRigidBodyGeometry,
    RenderScene,
    RenderSoftBodyGeometry,
    project_lights_for_backend,
)


def _material_scalar(value: Any, name: str) -> float:
    """Normalize a literal material scalar across Ektro USD parameter representations."""
    if isinstance(value, ek.EkArray):
        values = np.asarray(value.numpy())
        if values.size != 1:
            raise ValueError(f"{name} must be a scalar material parameter")
        return float(values.reshape(-1)[0])
    return float(value)


def _read_rgbe_hdr(path: str) -> np.ndarray:
    """Decode a Radiance ``.hdr`` (32-bit RLE RGBE) file to linear ``(H, W, 3)`` float32."""
    from pathlib import Path

    file_path = Path(path).resolve(strict=True)
    with file_path.open("rb") as stream:
        if stream.readline().strip() not in (b"#?RADIANCE", b"#?RGBE"):
            raise ValueError(f"Not a Radiance HDR file: {file_path}")
        encoding = None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Truncated Radiance HDR header: {file_path}")
            if not line.strip():
                break
            if line.startswith(b"FORMAT="):
                encoding = line.strip().split(b"=", 1)[1]
        if encoding != b"32-bit_rle_rgbe":
            raise ValueError(f"Unsupported Radiance HDR encoding {encoding!r}: {file_path}")
        res = stream.readline().split()
        if len(res) != 4 or res[0] not in (b"-Y", b"+Y") or res[2] not in (b"+X", b"-X"):
            raise ValueError(f"Unsupported Radiance HDR resolution/orientation: {file_path}")
        height, width = int(res[1]), int(res[3])
        first = stream.read(4)
        if len(first) != 4:
            raise ValueError(f"Truncated Radiance HDR pixel data: {file_path}")
        if 8 <= width < 32768 and first[:2] == b"\x02\x02" and first[2] < 128:
            pixels = bytearray(width * height * 4)
            for row in range(height):
                header = first if row == 0 else stream.read(4)
                if len(header) != 4 or header[:2] != b"\x02\x02" or (header[2] << 8 | header[3]) != width:
                    raise ValueError(f"Radiance HDR scanline mismatch: {file_path}")
                scan = bytearray(width * 4)
                for ch in range(4):
                    vals = bytearray()
                    while len(vals) < width:
                        code = stream.read(1)[0]
                        cnt = code - 128 if code > 128 else code
                        if cnt == 0 or len(vals) + cnt > width:
                            raise ValueError(f"Invalid Radiance HDR RLE run length: {file_path}")
                        vals.extend(stream.read(1) * cnt if code > 128 else stream.read(cnt))
                    scan[ch::4] = vals
                pixels[row * width * 4 : (row + 1) * width * 4] = scan
        else:
            raw = bytearray(first)
            raw.extend(stream.read())
            pixels = raw[: width * height * 4]
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)
    exp = arr[..., 3].astype(np.int32)
    scale = np.where(exp != 0, np.ldexp(np.ones_like(exp, dtype=np.float32), exp - 136), 0.0)
    rgb = arr[..., :3].astype(np.float32) * scale[..., None]
    if res[2] == b"-X":
        rgb = rgb[:, ::-1]
    if res[0] == b"+Y":
        rgb = rgb[::-1]
    return np.ascontiguousarray(rgb, dtype=np.float32)


def _load_hdr_to_ek_array(path: str, *, device: str) -> Any:
    return ek.array(_read_rgbe_hdr(path), device=device)


def _build_view_meshes_supports_attrib_filter() -> bool:
    """Return whether the installed ``ek.build_view_material_meshes`` accepts attrib filter kwargs."""
    try:
        params = inspect.signature(ek.build_view_material_meshes).parameters
    except (TypeError, ValueError):
        return False
    return "attrib_names" in params and "include_topology" in params


_BUILD_VIEW_MESHES_SUPPORTS_ATTRIB_FILTER = _build_view_meshes_supports_attrib_filter()


def _mat44_to_np(matrix: ek.mat44) -> np.ndarray:
    """Convert an ``ek.mat44`` into a ``(4, 4)`` float64 numpy array."""
    return np.asarray(matrix.to_list(), dtype=np.float64).reshape(4, 4)


def _initial_transform_to_np(initial_transform: Any) -> np.ndarray:
    """Convert an entity spec ``initial_transform`` into a ``(4, 4)`` float64 matrix."""
    if initial_transform is None:
        return np.eye(4, dtype=np.float64)
    if isinstance(initial_transform, ek.mat44):
        return _mat44_to_np(initial_transform)
    if isinstance(initial_transform, tuple) and len(initial_transform) == 7:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.from_quat(initial_transform[3:]).as_matrix()
        mat[:3, 3] = initial_transform[:3]
        return mat
    return np.eye(4, dtype=np.float64)


def _entity_root_pose_edited(entity: Any, spec: Any) -> bool:
    """Return whether ``entity.world_xform`` diverges from ``spec.initial_transform``."""
    if entity is None:
        return False
    if getattr(entity, "parent", None) is not None:
        return True
    current = _mat44_to_np(entity.world_xform)
    initial = _initial_transform_to_np(spec.initial_transform)
    return not np.allclose(current, initial, atol=1e-6, rtol=1e-6)


def _effective_entity_domain(entity: Any) -> Any:
    """Return an entity's live COW GeoDomain if present, else its base asset GeoDomain."""
    owned = getattr(entity, "_owned_geo_domain", None)
    if owned is not None:
        return owned
    asset = entity.asset_for(0)
    return None if asset is None else asset.geo_domain


def _live_node_world_matrix(entity: Any, domain: Any, node_id: int) -> np.ndarray:
    """Resolve the current world matrix for one XformNode, honoring live ``entity._geo_pose``."""
    if entity is not None:
        geo_pose = getattr(entity, "_geo_pose", None)
        if geo_pose is not None and 0 <= node_id < len(geo_pose.world_xforms):
            return _mat44_to_np(geo_pose.world_xforms[node_id])
        active_domain = domain if domain is not None else _effective_entity_domain(entity)
        return _mat44_to_np(entity.world_xform) @ _mat44_to_np(active_domain.get_world_transform(node_id))
    return _mat44_to_np(domain.get_world_transform(node_id))


def _split_rigid_and_scale(
    matrix: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float, float, float, float, float, float], tuple[float, float, float]]:
    """Decompose an affine 4x4 matrix into a right-handed rigid matrix, 7-tuple pose, and signed scales."""
    linear = np.asarray(matrix[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(linear, axis=0)
    safe_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    raw_rot = linear / safe_norms
    det = float(np.linalg.det(raw_rot))
    sign_x = -1.0 if det < 0.0 else 1.0
    if det < 0.0:
        raw_rot = raw_rot.copy()
        raw_rot[:, 0] *= -1.0
    u_mat, _, vt_mat = np.linalg.svd(raw_rot)
    rot_mat = u_mat @ vt_mat
    if float(np.linalg.det(rot_mat)) < 0.0:
        u_mat[:, -1] *= -1.0
        rot_mat = u_mat @ vt_mat
    quat = Rotation.from_matrix(rot_mat).as_quat()
    rigid_mat = np.eye(4, dtype=np.float64)
    rigid_mat[:3, :3] = rot_mat
    rigid_mat[:3, 3] = matrix[:3, 3]
    pose = (
        float(matrix[0, 3]),
        float(matrix[1, 3]),
        float(matrix[2, 3]),
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
    )
    scale_xyz = (
        float(sign_x * col_norms[0]),
        float(col_norms[1]),
        float(col_norms[2]),
    )
    return rigid_mat, pose, scale_xyz


def _resolve_visual_view_transform(
    *,
    domain: Any,
    spec: Any,
    entity: Any,
    node: int,
    ancestor: int,
    resolved_body_path: str | None,
    configuring: bool,
    entity_pose_edited: bool,
) -> tuple[np.ndarray, str | None, int | None, tuple[float, float, float]]:
    """Compute baked mesh transform, solver body path, and configuring pose binding for one visual view."""
    if configuring and entity is not None:
        node_world = _live_node_world_matrix(entity, domain, node)
        ref_node_id = ancestor if ancestor >= 0 else None
        ref_world = (
            _live_node_world_matrix(entity, domain, ancestor)
            if ancestor >= 0
            else _mat44_to_np(entity.world_xform)
        )
        rigid_mat, _, baked_scale = _split_rigid_and_scale(ref_world)
        return np.linalg.solve(rigid_mat, node_world), None, ref_node_id, baked_scale

    view_matrix = _mat44_to_np(domain.get_world_transform(node))
    if ancestor >= 0:
        # Strip the body's rigid pose, retaining authored scale in the vertices.
        body = _mat44_to_np(domain.get_world_transform(ancestor))
        body[:3, :3] /= np.linalg.norm(body[:3, :3], axis=0)
        return np.linalg.solve(body, view_matrix), domain.get_xform_node(ancestor).path, None, (1.0, 1.0, 1.0)
    if resolved_body_path is not None:
        return view_matrix, resolved_body_path, None, (1.0, 1.0, 1.0)
    if entity is not None and entity_pose_edited:
        return _live_node_world_matrix(entity, domain, node), None, None, (1.0, 1.0, 1.0)
    if spec.initial_transform is not None:
        return _initial_transform_to_np(spec.initial_transform) @ view_matrix, None, None, (1.0, 1.0, 1.0)
    return view_matrix, None, None, (1.0, 1.0, 1.0)


@ek.kernel
def _select_rigid_pose(
    poses: ek.array3d[ek.float32],
    row: int,
    mapping: ek.array[ek.int32],
    slots: ek.array2d[ek.float32],
):
    index = ek.tid()
    body = mapping[index]
    if body > 0:
        for column in range(7):
            slots[index, column] = poses[row, body - 1, column]


@ek.kernel
def _translate_soft_positions(
    positions: ek.array2d[ek.float32],
    origin: ek.vec3,
    output: ek.array2d[ek.float32],
):
    index = ek.tid()
    output[index, 0] = positions[index, 0] + origin[0]
    output[index, 1] = positions[index, 1] + origin[1]
    output[index, 2] = positions[index, 2] + origin[2]


@ek.kernel
def _expand_soft_positions(
    positions: ek.array2d[ek.float32],
    source_indices: ek.array[ek.uint32],
    origin: ek.vec3,
    output: ek.array2d[ek.float32],
):
    index = ek.tid()
    source = source_indices[index]
    output[index, 0] = positions[source, 0] + origin[0]
    output[index, 1] = positions[source, 1] + origin[1]
    output[index, 2] = positions[source, 2] + origin[2]


@ek.kernel
def _copy_soft_normals(
    normals: ek.array2d[ek.float32],
    output: ek.array2d[ek.float32],
):
    index = ek.tid()
    output[index, 0] = normals[index, 0]
    output[index, 1] = normals[index, 1]
    output[index, 2] = normals[index, 2]


@ek.kernel
def _expand_soft_normals(
    normals: ek.array2d[ek.float32],
    source_indices: ek.array[ek.uint32],
    output: ek.array2d[ek.float32],
):
    index = ek.tid()
    source = source_indices[index]
    output[index, 0] = normals[source, 0]
    output[index, 1] = normals[source, 1]
    output[index, 2] = normals[source, 2]


@dataclass(frozen=True, slots=True)
class _CachedVisualPart:
    """Immutable GPU geometry and material bundle shared across RenderTemplate instances."""

    materials: tuple[PBRMaterial, ...]
    geometries: tuple[RenderGeometry, ...]
    body_paths: tuple[str | None, ...]
    material_ids: tuple[int | None, ...] = ()


class RenderStaticCache:
    """Cache immutable GPU visual meshes and textures across RenderTemplate builds.

    Shared assets (such as a robot arm or tabletop reused across multiple asset groups
    and LRU re-admissions) are uploaded to the device once per ``(AssetKey, selection,
    static, body_roots)`` instead of duplicating GPU buffers and re-decoding textures.
    """

    def __init__(self, *, device: str) -> None:
        """Initialize an empty GPU visual geometry and texture cache on ``device``."""
        self.device = str(device)
        self._textures: dict[tuple[str, bool, str | None, int | None], Any] = {}
        self._parts: dict[tuple[Any, ...], _CachedVisualPart] = {}

    def load_texture(self, path: str, *, single_channel: bool, color_space: str | None, channel: int | None):
        """Return a cached device texture array or decode and upload it once."""
        key = (path, single_channel, color_space, channel)
        cached = self._textures.get(key)
        if cached is not None:
            return cached
        pixels = _load_texture_to_ek_array(
            path,
            self.device,
            single_channel=single_channel,
            color_space=color_space,
            channel=channel,
        )
        if pixels is not None:
            self._textures[key] = pixels
        return pixels

    def clear(self) -> None:
        """Release all cached static geometry and texture references."""
        self._parts.clear()
        self._textures.clear()


@dataclass
class RenderTemplate(RenderScene):
    """Own GPU mesh buffers once and map each geometry to a solver body or static world."""

    device: str = "musa:0"
    """Device that owns the visual mesh and transform buffers."""
    geom_slots: list = field(default_factory=list)
    """One-based solver body slot for each mesh; zero denotes world geometry."""
    soft_position_origins: Any = None
    """Per-ENV translation applied to gathered env-local soft positions."""
    soft_render_positions: Any = None
    """Reusable world-space soft-position scratch for one captured ENV."""
    soft_normals: Any = None
    """Borrowed point-level soft normals for every ENV, or ``None`` for direct rendering."""
    soft_render_normals: Any = None
    """Reusable corner-expanded soft-normal scratch for one captured ENV."""
    soft_copy_vertex_index: Any = None
    """Physics point index for each corner-expanded render vertex."""
    entity_geom_ranges: dict[str, tuple[int, int]] = field(default_factory=dict)
    """Map logical entity names to ``(start, end)`` slice indices into ``base_geoms``."""
    material_sources: list[tuple[int, Any, int]] = field(default_factory=list)
    """Map template material slots to ``(slot, entity, local_material_id)`` for in-place refresh."""
    configuring_pose_bindings: list[tuple[int, Any, int | None, tuple[float, float, float]]] = field(
        default_factory=list,
    )
    """Map configuring-state geometry indices to ``(geom_idx, entity, ref_node_id, baked_scale_xyz)``."""

    @classmethod
    def from_scene(
        cls,
        scene,
        desc,
        cameras,
        *,
        device,
        env_ids,
        names,
        static_cache=None,
        sources=None,
        display_purposes: tuple[str, ...] = ("default", "render"),
        override_domains: Mapping[str, Any] | None = None,
    ):
        """Resolve rigid and deformable visual views before the first frame.

        ``desc`` is ``None`` for a pure deformable Scene with no rigid composition.
        """
        normalized_purposes = normalize_display_purposes(display_purposes)
        result = cls(device=device)
        result.camera_names = names
        slots = {} if desc is None else {body.path: index + 1 for index, body in enumerate(desc.bodies)}
        aliases = {} if desc is None else dict(getattr(desc, "body_path_aliases", ()))
        mounts = {entity.name: entity._spec for entity in scene.entities}
        mounts.update((spec.name, spec) for spec in scene.rigid_mounts(env_ids[0]))
        cache = static_cache if static_cache is not None and static_cache.device == str(device) else None
        configuring = not bool(getattr(scene, "finalized", True))
        active_sources = tuple(scene.render_sources) if sources is None else tuple(sources)
        soft_sources = []
        for source in active_sources:
            entity = scene._entities.get(source.path)
            spec = mounts[source.path]
            if source.asset is not None and source.asset is not spec.asset:
                spec = replace(spec, asset=source.asset)
            elif entity is not None and entity.has_per_env_assets:
                spec = replace(spec, asset=entity.asset_for(env_ids[0]))
            override_domain = None if override_domains is None else override_domains.get(source.path)
            owned_domain = None if entity is None else getattr(entity, "_owned_geo_domain", None)
            effective_override = override_domain if override_domain is not None else owned_domain
            domain = effective_override if effective_override is not None else spec.asset.geo_domain
            start_geom = len(result.base_geoms)
            if domain is None:
                if "primitive" in spec.asset.metadata or "table_parts" in spec.asset.metadata:
                    result._add_primitives(
                        spec,
                        slots,
                        static_cache=None if configuring else cache,
                        entity=entity,
                        configuring=configuring,
                    )
            elif getattr(entity, "kind", None) == "soft" and not configuring:
                asset = entity.asset_for(env_ids[0])
                soft_sources.append((entity, spec, asset, source.filter))
            else:
                result._add_visual_views(
                    spec,
                    slots,
                    source.filter,
                    aliases=aliases,
                    static_cache=cache,
                    domain_override=effective_override,
                    display_purposes=normalized_purposes,
                    entity=entity,
                    configuring=configuring,
                )
            end_geom = len(result.base_geoms)
            if end_geom > start_geom:
                result.entity_geom_ranges[source.path] = (start_geom, end_geom)
        if len(soft_sources) > 1:
            raise NotImplementedError("the current renderer supports one visible soft entity per scene")
        if soft_sources:
            entity, spec, asset, source_filter = soft_sources[0]
            result._add_soft_view(
                scene,
                entity,
                spec,
                asset,
                source_filter,
                env_ids=env_ids,
                device=device,
                static_cache=cache,
            )
        if result.base_geoms:
            result.trans_indexes = ek.array(result.geom_slots, dtype=ek.int32, device=device)
            poses = np.zeros((len(result.base_geoms), 7), np.float32)
            poses[:, 6] = 1
            result.rigid_transforms = ek.array(poses, dtype=ek.float32, device=device)
            result.rigid_geoms = [
                RenderRigidBodyGeometry(
                    geoms_id=ek.array(
                        np.arange(len(result.base_geoms), dtype=np.uint32),
                        dtype=ek.uint32,
                        device=device,
                    ),
                    transforms=result.rigid_transforms,
                )
            ]
        else:
            result.trans_indexes = None
            result.rigid_transforms = None
            result.rigid_geoms = []
        # Camera indices are stable per (ENV, camera) so native TAA/denoising histories are independent.
        # TODO: Support moving/link-attached cameras via CameraSpec.follow_entity by updating
        # cameras_trans from live body_poses each frame instead of baking identity transforms.
        for env_id in env_ids:
            result.cameras_sensor.extend(cameras(env_id))
        transforms = np.zeros((1, len(result.cameras_sensor), 7), dtype=np.float32)
        transforms[:, :, 6] = 1
        result.cameras_trans = ek.array(transforms, dtype=ek.float32, device=device)
        result.lights = project_lights_for_backend(scene.lights)
        light_poses = np.zeros((1, len(result.lights), 7), np.float32)
        light_poses[:, :, 6] = 1
        for light_idx, light in enumerate(result.lights):
            if getattr(light, "texture", None) is not None:
                rot = np.asarray(getattr(light, "rotation", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64)
                q = ek.quat(float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))
                pole_axis = str(getattr(light, "pole_axis", "Y"))
                if pole_axis == "Z":
                    q = q * ek.math.quat_from_axis_angle(ek.vec3(1.0, 0.0, 0.0), np.pi / 2.0)
                q = ek.math.normalize(q * ek.math.quat_from_axis_angle(ek.vec3(0.0, 1.0, 0.0), -np.pi / 2.0))
                light_poses[0, light_idx, 3:] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                if isinstance(light.texture, str):
                    light.texture = _load_hdr_to_ek_array(light.texture, device=device)
        result.light_trans = ek.array(light_poses, dtype=ek.float32, device=device)
        return result

    def _add_soft_view(
        self,
        scene,
        entity,
        spec,
        asset,
        asset_filter,
        *,
        env_ids,
        device,
        static_cache=None,
    ):
        """Bind one compatible soft-surface template backed by all ENV positions."""

        if entity.render_binding_path is not None:
            return self._add_bound_soft_view(
                scene,
                entity,
                spec,
                asset,
                env_ids=env_ids,
                device=device,
                static_cache=static_cache,
            )

        owned_domain = getattr(entity, "_owned_geo_domain", None)
        domain = owned_domain if owned_domain is not None else asset.geo_domain
        if domain is None:
            raise ValueError(f"{spec.name}: deformable rendering requires a GeoDomain")
        selected = []
        for view_index in range(domain.num_geo_views()):
            view = domain.get_view(view_index)
            if asset_filter is not None and not asset_filter.matches(view.path):
                continue
            if view.role == "collision" or view.attributes.get("purpose") in ("proxy", "guide"):
                continue
            selected.append(view_index)
        if len(selected) != 1:
            raise ValueError(f"{spec.name}: soft rendering requires exactly one visible mesh view")

        view_index = selected[0]
        view = domain.get_view(view_index)
        if view.attributes.get("usd_geometry_type") != "Mesh":
            raise NotImplementedError(f"{view.path}: soft rendering requires a Mesh view")
        handle = domain.get_view_handle(view_index)
        topology = handle.geometry.mesh(position_attr="__ektro_origin_P").topology.loop_triangles()
        source_triangles = topology.point_indices.numpy().tolist()
        point_start = 0 if view.point_range is None else int(view.point_range[0])
        point_count = int(handle.num_points())
        render_triangles = tuple(
            tuple(int(component) - point_start for component in triangle) for triangle in source_triangles
        )

        physics_asset = entity.asset_for(env_ids[0])
        physics_domain = physics_asset.geo_domain
        if physics_domain is None:
            raise ValueError(f"{spec.name}: deformable physics requires a GeoDomain")
        physics_matches = [
            view_id
            for view_id in range(physics_domain.num_geo_views())
            if physics_domain.get_view(view_id).path == entity.simulation_mesh_path
        ]
        if len(physics_matches) != 1:
            raise ValueError(
                f"{spec.name}: expected one SimMesh at {entity.simulation_mesh_path!r}, found {len(physics_matches)}"
            )
        physics_handle = physics_domain.get_view_handle(physics_matches[0])
        physics_topology = physics_handle.geometry.mesh(position_attr="__ektro_origin_P").topology.loop_triangles()
        physics_point_start = int(physics_domain.get_view(physics_matches[0]).point_range[0])
        physics_triangles = tuple(
            tuple(int(component) - physics_point_start for component in triangle)
            for triangle in physics_topology.point_indices.numpy().tolist()
        )
        if int(physics_handle.num_points()) != point_count or physics_triangles != render_triangles:
            raise ValueError(f"{spec.name}: RenderMesh and SimMesh require identical point order and triangle indices")

        material_ids = []
        triangle_chunks = []
        primitive_chunks = []
        offset_indices = [0]
        textured = False
        for batch in domain.get_view_material_batches(view_index):
            primitive_indices = tuple(int(value) for value in batch.primitive_indices)
            if not primitive_indices:
                continue
            if batch.material_id is None or batch.material_id < 0:
                material = PBRMaterial()
            else:
                material = self._material(domain.get_material(batch.material_id), static_cache=static_cache)
            textured = textured or self._material_has_texture(material)
            self.materials.append(material)
            mat_slot = len(self.materials) - 1
            material_ids.append(mat_slot)
            if batch.material_id is not None and batch.material_id >= 0:
                self.material_sources.append((mat_slot, entity, int(batch.material_id)))
            for primitive_index in primitive_indices:
                triangle_chunks.append(render_triangles[primitive_index])
                primitive_chunks.append(primitive_index)
            offset_indices.append(len(triangle_chunks))
        if not triangle_chunks:
            raise ValueError(f"{view.path}: soft view has no renderable triangles")
        if any(component < 0 or component >= point_count for triangle in triangle_chunks for component in triangle):
            raise ValueError(f"{view.path}: soft triangle index is outside its point range")

        binding = scene.sim_data.binding(spec.name, "positions")
        positions = scene.sim_data.storage(binding)
        if positions.dtype is not ek.float32:
            raise TypeError(f"{spec.name}: positions must be an Ektro float32 array")
        packed_shape = (scene.num_envs, point_count, 3)
        single_shape = (point_count, 3)
        positions_shape = tuple(positions.shape)
        if positions_shape not in {packed_shape, single_shape} or str(positions.device) != str(device):
            raise ValueError(
                f"{spec.name}: positions must have shape {packed_shape} or {single_shape} on {device}; "
                f"got {tuple(positions.shape)} on {positions.device}"
            )
        if positions_shape == single_shape and len(env_ids) != 1:
            raise ValueError(f"{spec.name}: unbatched positions require exactly one ENV")

        point_uv = handle.geometry.point_attribs.get("uv")
        vertex_uv = handle.geometry.vertex_attribs.get("uv")
        if vertex_uv is None:
            vertex_uv = handle.geometry.vertex_attribs.get("st")
        use_corner_expansion = point_uv is None and vertex_uv is not None
        copy_vertex_index = None
        expanded_uv = None
        expanded_indices = tuple(triangle_chunks)
        expanded_offset_indices = tuple(offset_indices)
        if use_corner_expansion:
            vertex_indices = topology.vertex_indices.numpy().tolist()
            uv_values = vertex_uv.to_list()
            corner_indices = []
            uv_corners = []
            for primitive_index in primitive_chunks:
                primitive_triangle = triangle_chunks[len(corner_indices) // 3]
                for corner, vertex_index in enumerate(vertex_indices[primitive_index]):
                    corner_indices.append(primitive_triangle[corner])
                    uv_corners.append(tuple(float(value) for value in uv_values[int(vertex_index)]))
            copy_vertex_index = ek.array(corner_indices, dtype=ek.uint32, device=device)
            expanded_uv = ek.array(uv_corners, dtype=ek.float32, device=device).view(
                ek.float32,
                shape=(len(corner_indices), 2),
            )
            ordered_indices = tuple(
                tuple(3 * triangle + corner for corner in range(3)) for triangle in range(len(triangle_chunks))
            )
            expanded_indices = ordered_indices
        if point_uv is not None:
            uv = ek.clone(point_uv, device=device).view(ek.float32, shape=(point_count, 2))
        elif expanded_uv is not None:
            uv = expanded_uv
        elif textured:
            uv_count = len(copy_vertex_index) if copy_vertex_index is not None else point_count
            uv = ek.zeros((uv_count, 2), dtype=ek.float32, device=device)
        else:
            uv = None
        render_point_count = len(copy_vertex_index) if copy_vertex_index is not None else point_count
        geometry = RenderSoftBodyGeometry(
            positions=positions if positions_shape == single_shape else positions[env_ids[0]],
            offset_positions=ek.array([0, render_point_count], dtype=ek.uint32, device=device),
            indices=ek.array(expanded_indices, dtype=ek.uint32, device=device),
            offset_indices=ek.array(expanded_offset_indices, dtype=ek.uint32, device=device),
            uv=uv,
            normals=None,
            offset_uv=(ek.array([0, render_point_count], dtype=ek.uint32, device=device) if uv is not None else None),
            offset_normals=None,
            copy_vertex_index=None,
            material_ids=ek.array(material_ids, dtype=ek.uint32, device=device),
        )
        self.soft_geoms = [geometry]
        self.soft_positions = positions
        soft_solvers = scene.solvers_for("physics")
        soft_solver = next(
            (solver for solver in soft_solvers if "soft" in getattr(solver, "entity_kinds", ())),
            None,
        )
        runtime_desc = getattr(getattr(soft_solver, "runtime", None), "desc", None)
        self.soft_position_origins = getattr(runtime_desc, "env_origins", None)
        if self.soft_position_origins is None:
            self.soft_position_origins = ek.zeros(
                (scene.num_envs,),
                dtype=ek.vec3,
                device=device,
            )
        if copy_vertex_index is not None or positions_shape == packed_shape:
            self.soft_render_positions = ek.zeros(
                (render_point_count, 3),
                dtype=ek.float32,
                device=device,
            )
            geometry.positions = self.soft_render_positions
        self.soft_copy_vertex_index = copy_vertex_index

    def _add_bound_soft_view(
        self,
        scene,
        entity,
        spec,
        asset,
        *,
        env_ids,
        device,
        static_cache=None,
    ) -> None:
        """Bind a deformer-owned high mesh with its dynamic UV-matched normals."""

        owned_domain = getattr(entity, "_owned_geo_domain", None)
        domain = owned_domain if owned_domain is not None else asset.geo_domain
        if domain is None:
            raise ValueError(f"{spec.name}: deformable rendering requires a GeoDomain")
        if not entity.render_mesh_paths:
            raise ValueError(f"{spec.name}: bound soft entity has no RenderMesh")

        high_views = []
        for path in entity.render_mesh_paths:
            matches = [view_id for view_id in range(domain.num_geo_views()) if domain.get_view(view_id).path == path]
            if len(matches) != 1:
                raise ValueError(f"{spec.name}: expected one RenderMesh at {path!r}")
            view_id = matches[0]
            view = domain.get_view(view_id)
            if view.attributes.get("usd_geometry_type") != "Mesh":
                raise ValueError(f"{spec.name}: {path!r} is not a Mesh")
            high_views.append((view_id, view, domain.get_view_handle(view_id)))

        positions_binding = scene.sim_data.binding(spec.name, "deform_positions")
        normals_binding = scene.sim_data.binding(spec.name, "deform_normals")
        positions = scene.sim_data.storage(positions_binding)
        normals = scene.sim_data.storage(normals_binding)
        combined_point_count = sum(int(handle.num_points()) for _, _, handle in high_views)
        packed_shape = (scene.num_envs, combined_point_count, 3)
        single_shape = (combined_point_count, 3)
        if tuple(positions.shape) not in {packed_shape, single_shape}:
            raise ValueError(
                f"{spec.name}: deform_positions must have shape {packed_shape} or {single_shape}; "
                f"got {tuple(positions.shape)}"
            )
        if tuple(normals.shape) != tuple(positions.shape):
            raise ValueError(
                f"{spec.name}: deform_normals shape {tuple(normals.shape)} must match "
                f"deform_positions {tuple(positions.shape)}"
            )
        if positions.dtype is not ek.float32 or normals.dtype is not ek.float32:
            raise TypeError(f"{spec.name}: deform_positions and deform_normals must be float32")
        if str(positions.device) != str(device) or str(normals.device) != str(device):
            raise ValueError(f"{spec.name}: deformer fields must live on {device}")
        if tuple(positions.shape) == single_shape and len(env_ids) != 1:
            raise ValueError(f"{spec.name}: unbatched deform fields require exactly one ENV")

        material_ids = []
        triangle_indices = []
        offset_indices = [0]
        combined_copy_vertex_indices = []
        combined_uv_values = []
        has_uv = False
        use_corner_expansion = False
        textured = False
        covered_triangles = 0
        expected_triangles = 0
        point_offset = 0
        render_point_count = 0
        for _, view, handle in high_views:
            topology = handle.geometry.mesh(position_attr="__ektro_origin_P").topology.loop_triangles()
            point_start = 0 if view.point_range is None else int(view.point_range[0])
            point_end = point_start + int(handle.num_points())
            vertex_start = 0 if view.vertex_range is None else int(view.vertex_range[0])
            vertex_end = vertex_start + int(handle.num_vertices())
            primitive_start = 0 if view.primitive_range is None else int(view.primitive_range[0])
            point_rows = tuple(tuple(int(value) for value in row) for row in topology.point_indices.to_list())
            vertex_rows = tuple(tuple(int(value) for value in row) for row in topology.vertex_indices.to_list())
            primitive_rows = tuple(int(value) for value in topology.primitive_indices.to_list())
            if not (len(point_rows) == len(vertex_rows) == len(primitive_rows)):
                raise ValueError(f"{view.path}: inconsistent triangulation attribute lengths")
            owned = tuple(
                triangle_id
                for triangle_id, point_triangle in enumerate(point_rows)
                if all(point_start <= component < point_end for component in point_triangle)
                and all(vertex_start <= component < vertex_end for component in vertex_rows[triangle_id])
            )
            point_triangles = tuple(
                tuple(component - point_start for component in point_rows[triangle_id])
                for triangle_id in owned
            )
            vertex_triangles = tuple(
                tuple(component - vertex_start for component in vertex_rows[triangle_id])
                for triangle_id in owned
            )
            primitive_ids = tuple(primitive_rows[triangle_id] - primitive_start for triangle_id in owned)
            if not point_triangles:
                raise ValueError(f"{view.path}: RenderMesh has no triangles")
            expected_triangles += len(point_triangles)
            triangles_by_primitive: dict[int, list[int]] = {}
            for triangle_id, primitive_id in enumerate(primitive_ids):
                triangles_by_primitive.setdefault(primitive_id, []).append(triangle_id)

            point_uv = handle.geometry.point_attribs.get("uv")
            vertex_uv = handle.geometry.vertex_attribs.get("uv")
            if vertex_uv is None:
                vertex_uv = handle.geometry.vertex_attribs.get("st")
            point_uv_values = None if point_uv is None else point_uv.to_list()
            vertex_uv_values = None if vertex_uv is None else vertex_uv.to_list()
            has_uv = has_uv or point_uv_values is not None or vertex_uv_values is not None

            view_corner_expansion = point_uv_values is None and vertex_uv_values is not None
            use_corner_expansion = use_corner_expansion or view_corner_expansion
            triangle_render_indices = []
            if view_corner_expansion:
                for triangle_id, point_triangle in enumerate(point_triangles):
                    vertex_triangle = vertex_triangles[triangle_id]
                    render_triangle = []
                    for corner in range(3):
                        combined_copy_vertex_indices.append(point_offset + point_triangle[corner])
                        uv_vertex_id = vertex_start + vertex_triangle[corner]
                        combined_uv_values.append(
                            tuple(float(value) for value in vertex_uv_values[uv_vertex_id])
                        )
                        render_triangle.append(render_point_count)
                        render_point_count += 1
                    triangle_render_indices.append(tuple(render_triangle))
            else:
                point_render_indices = tuple(
                    render_point_count + point_id for point_id in range(int(handle.num_points()))
                )
                for point_id, render_point_id in enumerate(point_render_indices):
                    combined_copy_vertex_indices.append(point_offset + point_id)
                    if point_uv_values is None:
                        combined_uv_values.append((0.0, 0.0))
                    else:
                        combined_uv_values.append(tuple(float(value) for value in point_uv_values[point_id]))
                render_point_count += int(handle.num_points())
                triangle_render_indices = [
                    tuple(point_render_indices[point_id] for point_id in point_triangle)
                    for point_triangle in point_triangles
                ]

            batches = domain.get_view_material_batches(handle.view_id)
            batch_specs = (
                tuple((batch.material_id, tuple(int(value) for value in batch.primitive_indices)) for batch in batches)
                if batches
                else ((-1, tuple(range(max(primitive_ids) + 1))),)
            )
            view_covered: list[int] = []
            for material_id, primitive_selection in batch_specs:
                selected_triangles = [
                    triangle_id
                    for primitive_id in primitive_selection
                    for triangle_id in triangles_by_primitive.get(primitive_id, ())
                ]
                if not selected_triangles:
                    continue
                if material_id is None or material_id < 0:
                    material = PBRMaterial()
                else:
                    material = self._material(
                        domain.get_material(material_id),
                        static_cache=static_cache,
                    )
                textured = textured or self._material_has_texture(material)
                self.materials.append(material)
                mat_slot = len(self.materials) - 1
                material_ids.append(mat_slot)
                if material_id is not None and material_id >= 0:
                    self.material_sources.append((mat_slot, entity, int(material_id)))
                for triangle_id in selected_triangles:
                    triangle_indices.append(triangle_render_indices[triangle_id])
                offset_indices.append(len(triangle_indices))
                view_covered.extend(selected_triangles)
                covered_triangles += len(selected_triangles)
            if sorted(view_covered) != list(range(len(point_triangles))):
                raise ValueError(f"{view.path}: material batches do not cover every RenderMesh triangle")
            point_offset += int(handle.num_points())

        if covered_triangles != expected_triangles:
            raise ValueError(
                f"{spec.name}: material chunks contain {covered_triangles} triangles, expected {expected_triangles}"
            )
        if any(
            component < 0 or component >= render_point_count
            for triangle in triangle_indices
            for component in triangle
        ):
            raise ValueError(f"{spec.name}: combined RenderMesh triangle is outside the vertex range")

        uv = (
            ek.array(combined_uv_values, dtype=ek.float32, device=device).view(
                ek.float32,
                shape=(render_point_count, 2),
            )
            if has_uv or textured
            else None
        )
        copy_vertex_index = (
            ek.array(combined_copy_vertex_indices, dtype=ek.uint32, device=device)
            if use_corner_expansion
            else None
        )
        position_scratch = ek.zeros((render_point_count, 3), dtype=ek.float32, device=device)
        normal_scratch = ek.zeros((render_point_count, 3), dtype=ek.float32, device=device)
        geometry = RenderSoftBodyGeometry(
            positions=position_scratch,
            offset_positions=ek.array([0, render_point_count], dtype=ek.uint32, device=device),
            indices=ek.array(triangle_indices, dtype=ek.uint32, device=device),
            offset_indices=ek.array(offset_indices, dtype=ek.uint32, device=device),
            uv=uv,
            normals=normal_scratch,
            offset_uv=(ek.array([0, render_point_count], dtype=ek.uint32, device=device) if uv is not None else None),
            offset_normals=ek.array([0, render_point_count], dtype=ek.uint32, device=device),
            copy_vertex_index=None,
            material_ids=ek.array(material_ids, dtype=ek.uint32, device=device),
        )
        self.soft_geoms = [geometry]
        self.soft_positions = positions
        self.soft_normals = normals
        self.soft_render_positions = position_scratch
        self.soft_render_normals = normal_scratch
        self.soft_copy_vertex_index = copy_vertex_index
        soft_solver = next(
            (solver for solver in scene.solvers_for("physics") if "soft" in getattr(solver, "entity_kinds", ())),
            None,
        )
        runtime_desc = getattr(getattr(soft_solver, "runtime", None), "desc", None)
        self.soft_position_origins = getattr(runtime_desc, "env_origins", None)
        if self.soft_position_origins is None:
            self.soft_position_origins = ek.zeros((scene.num_envs,), dtype=ek.vec3, device=device)

    @staticmethod
    def _material_has_texture(material):
        """Return whether a projected material contains a device texture."""

        return any(
            getattr(material, name) is not None and hasattr(getattr(material, name), "ptr")
            for name in ("albedo", "roughness", "metalness", "normal", "opacity", "emissive_color")
        )

    def _append_cached_part(
        self,
        part: _CachedVisualPart,
        slots: dict[str, int],
        *,
        entity: Any = None,
    ) -> None:
        mat_offset = len(self.materials)
        self.materials.extend(part.materials)
        if entity is not None:
            for local_idx, local_mid in enumerate(part.material_ids):
                if local_mid is not None and local_mid >= 0:
                    self.material_sources.append((mat_offset + local_idx, entity, int(local_mid)))
        for geom, body_path in zip(part.geometries, part.body_paths):
            slot = 0 if body_path is None else slots[body_path]
            self.geom_slots.append(slot)
            self.base_geoms.append(
                RenderGeometry(
                    positions=geom.positions,
                    indices=geom.indices,
                    normals=geom.normals,
                    uv=geom.uv,
                    material_id=int(geom.material_id) + mat_offset,
                    geo_flag=geom.geo_flag,
                )
            )

    def _add_primitives(
        self,
        spec,
        slots,
        *,
        static_cache=None,
        entity: Any = None,
        configuring: bool = False,
    ):
        entity_pose_edited = _entity_root_pose_edited(entity, spec)
        use_part_cache = static_cache is not None and not configuring and not entity_pose_edited
        cache_key = ("primitive", spec.asset.key, bool(spec.static))
        if use_part_cache and cache_key in static_cache._parts:
            self._append_cached_part(static_cache._parts[cache_key], slots, entity=entity)
            return

        options = spec.asset.metadata
        parts = options.get("table_parts") or (options["primitive"],)
        color = options.get("color") or (0.8, 0.8, 0.8)
        mat = PBRMaterial(albedo=color, roughness=0.7)
        local_materials = [mat]
        local_geoms = []
        local_body_paths: list[str | None] = []
        baked_scale = (1.0, 1.0, 1.0)
        local_scale_mat: np.ndarray | None = None
        if configuring and entity is not None:
            entity_world = _mat44_to_np(entity.world_xform)
            rigid_mat, _, baked_scale = _split_rigid_and_scale(entity_world)
            local_scale_mat = np.linalg.solve(rigid_mat, entity_world)
        elif entity_pose_edited and entity is not None:
            local_scale_mat = _mat44_to_np(entity.world_xform)

        for part in parts:
            if options.get("top_texture_path"):
                raise NotImplementedError(f"{spec.path}: procedural tabletop texture mapping is not implemented")
            if part.kind == "box":
                mesh = trimesh.creation.box(extents=2 * np.asarray(part.size))
            elif part.kind == "sphere":
                mesh = trimesh.creation.icosphere(radius=part.size[0])
            else:
                raise ValueError(f"{part.path}: unsupported primitive {part.kind}")
            body_path = None if (configuring or part.static) else part.path
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            if part.static:
                vertices = Rotation.from_quat(part.quaternion_xyzw).apply(vertices) + part.position
            if local_scale_mat is not None and (configuring or part.static):
                vertices = vertices @ local_scale_mat[:3, :3].T + local_scale_mat[:3, 3]
            local_geoms.append(self._make_geometry(vertices, np.asarray(mesh.faces).reshape(-1, 3), 0))
            local_body_paths.append(body_path)

        cached = _CachedVisualPart(
            tuple(local_materials),
            tuple(local_geoms),
            tuple(local_body_paths),
            (None,),
        )
        if use_part_cache:
            static_cache._parts[cache_key] = cached
        start_geom = len(self.base_geoms)
        self._append_cached_part(cached, slots, entity=entity)
        if configuring and entity is not None:
            for offset in range(len(local_geoms)):
                self.configuring_pose_bindings.append((start_geom + offset, entity, None, baked_scale))

    @staticmethod
    def _collider_paths(spec, domain) -> frozenset[str]:
        if getattr(domain, "metadata", None) is None:
            return frozenset()
        try:
            return read_collider_paths(spec.name, domain)
        except (KeyError, TypeError, ValueError):
            return frozenset()

    @staticmethod
    def _is_collider_view(view_path: str, collider_paths: frozenset[str]) -> bool:
        if not collider_paths:
            return False
        if view_path in collider_paths:
            return True
        return any(view_path.startswith(prefix + "/") for prefix in collider_paths)

    @staticmethod
    def _has_bound_material(domain, view_index: int, view) -> bool:
        del domain, view_index
        if view.attributes.get("usd_material_binding") is not None:
            return True
        if view.material_id is not None and view.material_id >= 0:
            return True
        return any(
            subset.material_id is not None and subset.material_id >= 0
            for subset in view.material_subsets
        )

    @staticmethod
    def _is_invisible_view(domain, view_path: str) -> bool:
        metadata = getattr(domain, "metadata", None)
        if not isinstance(metadata, Mapping):
            return False
        scene_props = metadata.get("scene_properties")
        if not isinstance(scene_props, Mapping):
            return False
        prims = scene_props.get("prims")
        if not isinstance(prims, Mapping):
            return False
        path = view_path
        while path:
            rec = prims.get(path)
            if isinstance(rec, Mapping):
                vis = rec.get("visibility")
                if isinstance(vis, Mapping) and vis.get("default") == "invisible":
                    return True
                path = rec.get("parent")
            else:
                idx = path.rfind("/")
                path = path[:idx] if idx > 0 else None
        return False

    def _add_visual_views(
        self,
        spec,
        slots,
        asset_filter,
        *,
        aliases: Mapping[str, str | None] | None = None,
        static_cache=None,
        domain_override=None,
        display_purposes: tuple[str, ...] = ("default", "render"),
        entity: Any = None,
        configuring: bool = False,
    ):
        domain = spec.asset.geo_domain if domain_override is None else domain_override
        entity_pose_edited = (entity is not None) and (
            getattr(entity, "_geo_pose", None) is not None or _entity_root_pose_edited(entity, spec)
        )
        use_part_cache = (
            static_cache is not None
            and domain_override is None
            and not configuring
            and not entity_pose_edited
        )
        purposes = effective_view_purposes(domain)
        allowed_purposes = set(display_purposes)
        alias_map = dict(aliases or {})
        xform_node_by_path = (
            {domain.get_xform_node(nid).path: nid for nid in range(domain.num_xform_nodes())}
            if alias_map
            else {}
        )
        collider_paths = self._collider_paths(spec, domain) if asset_filter is None else frozenset()
        prim = spec.asset.metadata.get("primitive")
        candidates: list[tuple[int, Any, Any, int, str | None, bool]] = []
        for index in range(domain.num_geo_views()):
            view = domain.get_view(index)
            if asset_filter is not None and not asset_filter.matches(view.path):
                continue
            if (
                view.role in ("collision", "rigid_collision", "fluid_collision", "vessel_interior")
                or purposes[index] not in allowed_purposes
                or self._is_invisible_view(domain, view.path)
            ):
                continue
            is_collider = self._is_collider_view(view.path, collider_paths) and not self._has_bound_material(
                domain, index, view
            )
            handle = domain.get_view_handle(index)
            node = handle.get_xform_node_id()
            ancestor = node
            while ancestor >= 0:
                anc_path = domain.get_xform_node(ancestor).path
                if anc_path in slots or anc_path in alias_map:
                    break
                ancestor = domain.get_xform_node(ancestor).parent_id
            collapsed_to_world = False
            if ancestor >= 0:
                anc_path = domain.get_xform_node(ancestor).path
                if anc_path not in slots and anc_path in alias_map:
                    target = alias_map[anc_path]
                    if target is None:
                        ancestor = -1
                        collapsed_to_world = True
                    elif target in slots and target in xform_node_by_path:
                        ancestor = xform_node_by_path[target]
                    else:
                        ancestor = -1
            if ancestor < 0 and prim is not None and not prim.static and prim.path in slots:
                body_path = prim.path
            elif not configuring and ancestor < 0 and not spec.static and not collapsed_to_world:
                if is_collider:
                    continue
                raise ValueError(f"{spec.name}: visual {view.path} has no compiled rigid body ancestor")
            else:
                body_path = domain.get_xform_node(ancestor).path if ancestor >= 0 else None
            candidates.append((index, view, handle, ancestor, body_path, is_collider))

        # Auto-exclude physics colliders per body when dedicated visual views exist,
        # falling back to collider meshes only if a body has no separate visual mesh.
        bodies_with_visuals = {body_path for *_, body_path, is_collider in candidates if not is_collider}
        body_binding_sig: list[tuple[int, str | None]] = []
        view_nodes: list[tuple[int, Any, Any, int, str | None]] = []
        for index, view, handle, ancestor, body_path, is_collider in candidates:
            if is_collider and body_path in bodies_with_visuals:
                continue
            body_binding_sig.append((index, body_path))
            view_nodes.append((index, view, handle, ancestor, body_path))

        cache_key = (
            "visual",
            spec.asset.key,
            asset_filter,
            bool(spec.static),
            spec.initial_transform,
            display_purposes,
            tuple(body_binding_sig),
        )
        if use_part_cache and cache_key in static_cache._parts:
            self._append_cached_part(static_cache._parts[cache_key], slots, entity=entity)
            return

        material_slots: dict[Any, int] = {}
        local_materials: list[PBRMaterial] = []
        local_material_ids: list[int | None] = []
        local_geoms: list[RenderGeometry] = []
        local_body_paths: list[str | None] = []
        local_pose_bindings: list[tuple[int | None, tuple[float, float, float]]] = []
        for index, view, handle, ancestor, resolved_body_path in view_nodes:
            node = handle.get_xform_node_id()
            matrix, body_path, ref_node_id, baked_scale = _resolve_visual_view_transform(
                domain=domain,
                spec=spec,
                entity=entity,
                node=node,
                ancestor=ancestor,
                resolved_body_path=resolved_body_path,
                configuring=configuring,
                entity_pose_edited=entity_pose_edited,
            )
            for mid, local, normals, uv in self._extract_view_batches(domain, index, view, handle):
                if mid not in material_slots:
                    material_slots[mid] = len(local_materials)
                    local_material_ids.append(int(mid) if mid is not None and mid >= 0 else None)
                    local_materials.append(
                        self._material(domain.get_material(mid), static_cache=static_cache)
                        if mid is not None and mid >= 0
                        else PBRMaterial()
                    )
                positions = local @ matrix[:3, :3].T + matrix[:3, 3]
                # TODO: Deduplicate indexed mesh vertices instead of uploading unindexed triangle soup
                # to reduce visual vertex/normal/UV GPU memory footprint by ~3x.
                faces = np.arange(len(positions), dtype=np.int32).reshape(-1, 3)
                if normals is not None:
                    normals = normals @ np.linalg.inv(matrix[:3, :3])
                    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                mat_index = material_slots[mid]
                mat_obj = local_materials[mat_index]
                has_texture = any(
                    isinstance(getattr(mat_obj, attr), ek.EkArray)
                    for attr in ("albedo", "roughness", "metalness", "normal", "emissive_color")
                )
                if uv is None and has_texture:
                    uv = np.zeros((len(positions), 2), dtype=np.float32)
                local_geoms.append(self._make_geometry(positions, faces, mat_index, uv, normals))
                local_body_paths.append(body_path)
                if configuring and entity is not None:
                    local_pose_bindings.append((ref_node_id, baked_scale))

        if not local_geoms:
            raise ValueError(f"{spec.name}: visual selection produced no renderable mesh")
        cached = _CachedVisualPart(
            tuple(local_materials),
            tuple(local_geoms),
            tuple(local_body_paths),
            tuple(local_material_ids),
        )
        if use_part_cache:
            static_cache._parts[cache_key] = cached
        start_geom = len(self.base_geoms)
        self._append_cached_part(cached, slots, entity=entity)
        if configuring and entity is not None:
            for offset, (ref_node_id, baked_scale) in enumerate(local_pose_bindings):
                self.configuring_pose_bindings.append((start_geom + offset, entity, ref_node_id, baked_scale))

    def _extract_view_batches(self, domain, view_index, view, handle):
        candidate_mids: list[int] = []
        if view.material_id is not None and view.material_id >= 0:
            candidate_mids.append(view.material_id)
        for subset in view.material_subsets:
            if subset.material_id is not None and subset.material_id >= 0:
                candidate_mids.append(subset.material_id)

        source = handle.geometry
        constants = view.attributes.get("usd_constant_attribs", {})
        can_use_native_batches = True
        for mid in dict.fromkeys(candidate_mids):
            tex = resolve_material_texture(domain.get_material(mid), "diffuseColor")
            if tex is None:
                continue
            primvar = tex.uv_primvar
            in_domains = sum(
                primvar in getattr(source, owner + "_attribs") for owner in ("point", "vertex", "primitive")
            )
            if primvar not in constants and in_domains != 1:
                can_use_native_batches = False
                break

        if can_use_native_batches:
            # Ektro expands each triangle into three corners with aligned normal/UV data.
            if _BUILD_VIEW_MESHES_SUPPORTS_ATTRIB_FILTER:
                native_batches = ek.build_view_material_meshes(
                    handle,
                    attrib_names=("__ektro_origin_P", "normals", "N", "uv"),
                    include_topology=False,
                )
            else:
                native_batches = ek.build_view_material_meshes(handle)
            return tuple(
                (
                    batch.material_id,
                    mesh.geo.point_attribs["__ektro_origin_P"].numpy(),
                    self._optional_attrib(mesh, "normals", "N"),
                    self._optional_attrib(mesh, "uv"),
                )
                for batch, mesh in native_batches
            )

        batches = domain.get_view_material_batches(view_index)
        if not batches:
            return ()

        # CAD-exported robot meshes may bind a swatch texture without authoring a UV primvar.
        loops = source.mesh(position_attr="__ektro_origin_P").topology.loop_triangles()
        point_tri = loops.point_indices.numpy()
        vertex_tri = loops.vertex_indices.numpy()
        prim_tri = loops.primitive_indices.numpy()
        origin_p = source.point_attribs["__ektro_origin_P"].numpy()
        begin = 0 if view.primitive_range is None else int(view.primitive_range[0])

        extracted = []
        for batch in batches:
            face_ids = np.asarray(batch.primitive_indices, dtype=np.int64) + begin
            tri_mask = np.isin(prim_tri, face_ids)
            pts_idx = point_tri[tri_mask].reshape(-1)
            vtx_idx = vertex_tri[tri_mask].reshape(-1)
            local = origin_p[pts_idx]
            normals = None
            for attr_name in ("normals", "N"):
                if attr_name in source.point_attribs:
                    normals = source.point_attribs[attr_name].numpy()[pts_idx]
                    break
                if attr_name in source.vertex_attribs:
                    normals = source.vertex_attribs[attr_name].numpy()[vtx_idx]
                    break
                if attr_name in source.primitive_attribs:
                    prim_normals = source.primitive_attribs[attr_name].numpy()[prim_tri[tri_mask]]
                    normals = np.repeat(prim_normals, 3, axis=0)
                    break
            uv = np.zeros((len(local), 2), dtype=np.float32)
            extracted.append((batch.material_id, local, normals, uv))
        return tuple(extracted)

    @staticmethod
    def _optional_attrib(
        mesh: Any,
        *names: str,
    ) -> Any:
        for name in names:
            for owner in ("point", "vertex"):
                values = getattr(mesh.geo, owner + "_attribs")
                if name in values:
                    return values[name].numpy()
        return None

    def _material(self, description, *, static_cache=None):
        if description.model_id not in {"UsdPreviewSurface", "usd:Shader"}:
            path = description.metadata.get("usd_path", description.model_id)
            raise NotImplementedError(f"{path}: unsupported shader {description.model_id}")
        material = PBRMaterial()
        legacy_names = {
            "diffuseColor": "diffuse_color_constant",
            "roughness": "reflection_roughness_constant",
            "metallic": "metallic_constant",
            "opacity": "opacity_constant",
        } if description.model_id == "usd:Shader" else {}
        for prop, key in [
            ("albedo", "diffuseColor"),
            ("roughness", "roughness"),
            ("metalness", "metallic"),
            ("normal", "normal"),
            ("opacity", "opacity"),
            ("emissive_color", "emissiveColor"),
        ]:
            texture = resolve_material_texture(description, key)
            if texture is None:
                if prop != "normal":
                    names = (key, legacy_names[key]) if key in legacy_names else (key,)
                    value = material_parameter_value(description, names, default=getattr(material, prop))
                    if prop == "opacity":
                        value = _material_scalar(value, "opacity")
                    setattr(material, prop, value)
                    if prop == "opacity" and material.opacity < 1.0:
                        material.opacity_mode = "transparent"
                continue
            if static_cache is not None:
                pixels = static_cache.load_texture(
                    texture.path,
                    single_channel=texture.channel is not None,
                    color_space=texture.color_space,
                    channel=texture.channel,
                )
            else:
                pixels = _load_texture_to_ek_array(
                    texture.path,
                    self.device,
                    single_channel=texture.channel is not None,
                    color_space=texture.color_space,
                    channel=texture.channel,
                )
            if pixels is None:
                raise ValueError(
                    f"{getattr(description, 'path', getattr(description, 'name', '<material>'))}: "
                    f"cannot load {texture.path}"
                )
            setattr(material, prop, pixels)
            a, b = texture.uv_transform
            setattr(
                material,
                prop + "_sampler",
                TextureSampler(
                    uv_row0=(a[0], a[1]),
                    uv_row1=(-b[0], -b[1]),
                    uv_offset=(a[2], 1.0 - b[2]),
                    scale=texture.scale,
                    bias=texture.bias,
                    wrapS=texture.wrap_s,
                    wrapT=texture.wrap_t,
                ),
            )
        if (
            legacy_names
            and isinstance(material.metalness, (int, float))
            and material.metalness == 0.0
            and material_parameter_value(description, ("specular_level",), None) == 0.0
        ):
            material.use_specular_workflow = True
        ior = description.parameters.get("ior")
        if ior is not None and ior.authored and ior.value is not None:
            material.ior = _material_scalar(ior.value, "ior")
        return material

    def _make_geometry(self, positions, faces, material, uv=None, normals=None) -> RenderGeometry:
        def upload(values, dtype):
            return ek.array(np.ascontiguousarray(values), dtype=dtype, device=self.device)

        return RenderGeometry(
            positions=upload(np.asarray(positions, np.float32), ek.float32),
            indices=upload(np.asarray(faces, np.uint32), ek.uint32),
            material_id=material,
            geo_flag=GeoFlag.VISIBLE | GeoFlag.IS_RIGID,
            uv=upload(np.asarray(uv, np.float32), ek.float32) if uv is not None else None,
            normals=upload(np.asarray(normals, np.float32), ek.float32) if normals is not None else None,
        )

    def _upload(self, positions, faces, material, slot, uv=None, normals=None):
        self.geom_slots.append(slot)
        self.base_geoms.append(self._make_geometry(positions, faces, material, uv, normals))

    def sync_rigid_poses(self, env_id: int, body_poses: Any) -> None:
        """Copy the selected environment's rigid body poses from ``SimData`` into ``rigid_transforms``."""
        if body_poses is not None and self.base_geoms and self.trans_indexes is not None:
            ek.launch(
                _select_rigid_pose,
                dim=len(self.base_geoms),
                args=[body_poses, env_id, self.trans_indexes, self.rigid_transforms],
                device=body_poses.device,
            )

    def sync_configuring_poses(self) -> bool:
        """Write live configuring-state entity rigid poses into ``rigid_transforms``; return False if scale changed."""
        if not self.configuring_pose_bindings or self.rigid_transforms is None:
            return True
        poses = self.rigid_transforms.numpy().copy()
        resolved: dict[tuple[int, int | None], tuple[tuple[float, ...], tuple[float, float, float]]] = {}
        for geom_idx, entity, ref_node_id, baked_scale in self.configuring_pose_bindings:
            key = (id(entity), ref_node_id)
            cached_pose = resolved.get(key)
            if cached_pose is None:
                live_world = (
                    _mat44_to_np(entity.world_xform)
                    if ref_node_id is None
                    else _live_node_world_matrix(entity, None, ref_node_id)
                )
                _, pose, cur_scale = _split_rigid_and_scale(live_world)
                cached_pose = (pose, cur_scale)
                resolved[key] = cached_pose
            pose, cur_scale = cached_pose
            if any(abs(cur_scale[axis] - baked_scale[axis]) > 1e-5 for axis in range(3)):
                return False
            poses[geom_idx] = pose
        ek.copy(self.rigid_transforms, ek.array(poses, dtype=ek.float32, device=self.device))
        return True

    def sync_materials(
        self,
        *,
        static_cache: RenderStaticCache | None = None,
    ) -> None:
        """Re-project bound ``PBRMaterial`` entries in place from each Entity's live ``GeoDomain``."""
        if not self.material_sources:
            return
        cache = static_cache if static_cache is not None and static_cache.device == str(self.device) else None
        updated_slots: dict[int, PBRMaterial] = {}
        for mat_slot, entity, local_mid in self.material_sources:
            if not 0 <= mat_slot < len(self.materials):
                continue
            domain = _effective_entity_domain(entity)
            if domain is None or local_mid >= domain.num_materials():
                continue
            projected = self._material(domain.get_material(local_mid), static_cache=cache)
            self.materials[mat_slot] = projected
            updated_slots[mat_slot] = projected
        for geom in self.base_geoms:
            mat_obj = updated_slots.get(int(geom.material_id))
            if mat_obj is not None and geom.uv is None and self._material_has_texture(mat_obj):
                geom.uv = ek.zeros((int(geom.positions.shape[0]), 2), dtype=ek.float32, device=self.device)

    def sync_soft_positions(self, env_id: int) -> None:
        """Copy or expand the selected environment's deformable positions into render scratch buffers."""
        soft_positions = getattr(self, "soft_positions", None)
        if soft_positions is None:
            return
        origins = getattr(self, "soft_position_origins", None)
        scratch = getattr(self, "soft_render_positions", None)
        copy_vertex_index = getattr(self, "soft_copy_vertex_index", None)
        if origins is not None and scratch is not None:
            row = soft_positions[env_id] if soft_positions.ndim == 3 else soft_positions
            kernel = _expand_soft_positions if copy_vertex_index is not None else _translate_soft_positions
            args = (
                [row, copy_vertex_index, origins[env_id], scratch]
                if copy_vertex_index is not None
                else [row, origins[env_id], scratch]
            )
            ek.launch(
                kernel,
                dim=int(scratch.shape[0]),
                args=args,
                device=soft_positions.device,
            )
        else:
            for geometry in getattr(self, "soft_geoms", ()):
                if geometry is not None:
                    geometry.positions = soft_positions[env_id] if soft_positions.ndim == 3 else soft_positions

    def sync_soft_normals(self, env_id: int) -> None:
        """Copy or expand the selected environment's deformable normals into render scratch buffers."""
        soft_normals = getattr(self, "soft_normals", None)
        if soft_normals is None:
            return
        scratch = getattr(self, "soft_render_normals", None)
        copy_vertex_index = getattr(self, "soft_copy_vertex_index", None)
        if scratch is not None:
            row = soft_normals[env_id] if soft_normals.ndim == 3 else soft_normals
            kernel = _expand_soft_normals if copy_vertex_index is not None else _copy_soft_normals
            args = [row, copy_vertex_index, scratch] if copy_vertex_index is not None else [row, scratch]
            ek.launch(
                kernel,
                dim=int(scratch.shape[0]),
                args=args,
                device=soft_normals.device,
            )
        else:
            for geometry in getattr(self, "soft_geoms", ()):
                if geometry is not None:
                    geometry.normals = soft_normals[env_id] if soft_normals.ndim == 3 else soft_normals

    def sync_env(self, env_id: int, *, body_poses: Any = None) -> None:
        """Synchronize rigid poses plus deformable positions and normals for one environment."""
        self.sync_rigid_poses(env_id, body_poses)
        self.sync_soft_positions(env_id)
        self.sync_soft_normals(env_id)
