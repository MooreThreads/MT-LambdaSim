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

"""Adapt lambdasim Scene and Entity objects into ViewportRenderSnapshot records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math
from numbers import Real

import ektro as ek
from lambdasim.assets.usd.material_projection import (
    MaterialTextureProjection,
    material_parameter_is_connected,
    material_parameter_value,
    resolve_material_texture,
)
from lambdasim.assets.usd.purpose import (
    effective_view_purposes,
    normalize_display_purposes,
)
from lambdasim.entities.base import Entity, VisualizationSetting
from lambdasim.entities.deformable import SoftEntity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.scene.bounds import transform_aabb
from lambdasim.scene.scene import Scene

from ..ui.material_library import ViewportMaterialLibrary
from ..ui.viewport_renderer import (
    Mat44Tuple,
    PositionUploadPolicy,
    ViewportGaussianSplat,
    ViewportMaterialBinding,
    ViewportMeshRecord,
    ViewportMeshSource,
    ViewportMeshTransform,
    ViewportRenderSnapshot,
)
from ..ui.viewport_vertex_staging import stage_origin_bounds
from .viewport_transforms import _PackedMatrixPalette, _ViewportTransformState

_ORIGIN_POSITION_ATTR = "__ektro_origin_P"
_POINT_XFORM_NODE_ID_ATTR = "PointXformNodeId"
_NON_VISUAL_VIEW_ROLES = frozenset({
    "collision",
    "rigid_collision",
    "fluid_collision",
    "vessel_interior",
})

_OGL_STANDARD_UNIFORMS = {
    "base_color": "material_base_color",
    "baseColor": "material_base_color",
    "diffuseColor": "material_base_color",
    "roughness": "material_roughness",
    "metallic": "material_metallic",
    "metalness": "material_metallic",
    "emissiveColor": "material_emissive_color",
    "emission": "material_emissive_color",
}
_OGL_PREVIEW_DEFAULTS = {
    "material_roughness": 0.5,
    "material_metallic": 0.0,
    "material_emissive_color": (0.0, 0.0, 0.0),
}


def _identity_mat44() -> Mat44Tuple:
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def _mat44_to_tuple(matrix: ek.mat44) -> Mat44Tuple:
    rows = matrix.to_list()
    return tuple(float(rows[row][col]) for row in range(4) for col in range(4))


def _build_gaussian_splat_record(
    entity: ParticleEntity,
    *,
    object_id: int,
) -> ViewportGaussianSplat | None:
    splat_data = entity.splat_data
    if splat_data is None or entity.render_mode != "gaussian":
        return None
    display = entity.gaussian_display
    setting = entity.visualization or VisualizationSetting()
    eff_sh = (
        splat_data.sh_degree
        if display.sh_degree is None
        else min(int(display.sh_degree), splat_data.sh_degree)
    )
    raw_col_revs = getattr(splat_data, "column_revisions", None)
    col_revs = (
        tuple(sorted((str(k), int(v)) for k, v in raw_col_revs.items()))
        if raw_col_revs is not None
        else ()
    )
    return ViewportGaussianSplat(
        splat_id=f"gs:{id(entity)}",
        object_name=entity.name,
        object_id=object_id,
        data=splat_data,
        model_xform=_mat44_to_tuple(entity.world_xform),
        visible=bool(setting.visible),
        display_mode=display.display_mode,
        sh_degree=eff_sh,
        scale_modifier=display.scale_modifier,
        opacity_modifier=display.opacity_modifier,
        data_revision=entity.data_revision,
        transform_revision=entity.transform_revision,
        capacity=entity.particle_capacity,
        column_revisions=col_revs,
    )


def _matrix_palette(value: ek.EkArray) -> _PackedMatrixPalette | tuple[Mat44Tuple, ...]:
    if isinstance(value, ek.EkArray):
        if int(value.shape[0]) == 0:
            return ()
        return _PackedMatrixPalette(value)
    return ()


def _aabb_values(
    bounds: ek.AABB,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    lo = (float(bounds.min[0]), float(bounds.min[1]), float(bounds.min[2]))
    hi = (float(bounds.max[0]), float(bounds.max[1]), float(bounds.max[2]))
    return lo, hi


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


def _vec3_or_none(value: object | None) -> tuple[float, float, float] | None:
    if value is None:
        return None
    components = tuple(float(component) for component in value)  # type: ignore[arg-type]
    if len(components) != 3:
        raise ValueError("material base color must contain three scalars")
    return (components[0], components[1], components[2])


def _ogl_uniform_value(value: object, parameter_name: str) -> object:
    if isinstance(value, bool):
        raise TypeError(f"OpenGL material parameter {parameter_name!r} cannot use bool")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, (tuple, list)):
        components = tuple(float(c) for c in value)
        if len(components) != 3:
            raise ValueError(f"OpenGL material parameter {parameter_name!r} must be scalar or vec3")
        return components
    raise TypeError(f"OpenGL material parameter {parameter_name!r} must be scalar or vec3")


def _material_uniform_values(
    description: ek.MaterialDescription | None,
    *,
    use_preview_defaults: bool,
) -> tuple[tuple[str, object], ...]:
    if description is None:
        return tuple(_OGL_PREVIEW_DEFAULTS.items()) if use_preview_defaults else ()
    uniforms: dict[str, object] = dict(_OGL_PREVIEW_DEFAULTS) if use_preview_defaults else {}
    for parameter in description.parameters.values():
        param_name = str(parameter.name)
        if material_parameter_is_connected(description, param_name):
            continue
        metadata = getattr(parameter, "metadata", {}) or {}
        if "ogl_uniform" in metadata:
            uniform_name = metadata["ogl_uniform"]
        else:
            uniform_name = _OGL_STANDARD_UNIFORMS.get(param_name)
        if not uniform_name:
            continue
        val = material_parameter_value(description, (param_name,), None)
        if val is None:
            continue
        uniforms[uniform_name] = _ogl_uniform_value(val, param_name)
    return tuple(uniforms.items())


def _resolve_uv_attribute(view: object, authored_name: str | None) -> str:
    candidates = (
        authored_name,
        "uv" if authored_name in {None, "st"} else None,
        "st" if authored_name == "uv" else None,
    )
    for candidate in candidates:
        if candidate and view.has_vertex_attrib(candidate):
            return candidate
    return authored_name or "uv"


def _material_coverage(
    description: ek.MaterialDescription | None,
    *,
    base_color_texture: MaterialTextureProjection | None,
) -> tuple[float, MaterialTextureProjection | None, float]:
    if description is None:
        return 1.0, None, 0.0
    threshold = material_parameter_value(description, ("opacityThreshold",), 0.0)
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        threshold = 0.0
    threshold_f = max(0.0, min(1.0, float(threshold)))
    if material_parameter_is_connected(description, "opacity"):
        opacity_tex = resolve_material_texture(description, "opacity")
        if (
            opacity_tex is not None
            and base_color_texture is not None
            and opacity_tex.channel == 3
            and opacity_tex.path == base_color_texture.path
            and opacity_tex.uv_primvar == base_color_texture.uv_primvar
            and opacity_tex.uv_transform == base_color_texture.uv_transform
        ):
            return 1.0, opacity_tex, threshold_f
    opacity = material_parameter_value(description, ("opacity", "opacity_constant"), 1.0)
    if isinstance(opacity, bool) or not isinstance(opacity, Real) or not math.isfinite(float(opacity)):
        opacity = 1.0
    return max(0.0, min(1.0, float(opacity))), None, threshold_f


def build_material_binding(
    description: ek.MaterialDescription | None,
    *,
    view: object | None = None,
    material_name: str | None = None,
) -> ViewportMaterialBinding | None:
    if description is None and material_name is None:
        return None
    base_color = _vec3_or_none(
        None
        if description is None
        else material_parameter_value(
            description,
            ("diffuseColor", "base_color", "baseColor", "diffuse_color_constant"),
            None,
        ),
    )
    texture = (
        None
        if description is None
        else resolve_material_texture(description, "diffuseColor")
    )
    uv_attribute = "uv"
    texture_path: str | None = None
    color_space = "srgb"
    uv_transform = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    if texture is not None and view is not None:
        try:
            uv_attribute = _resolve_uv_attribute(view, texture.uv_primvar)
            if view.has_vertex_attrib(uv_attribute):
                texture_path = texture.path
                color_space = texture.color_space
                uv_transform = texture.uv_transform
        except ValueError:
            texture_path = None
    elif texture is not None:
        texture_path = texture.path
        color_space = texture.color_space
        uv_transform = texture.uv_transform
        uv_attribute = texture.uv_primvar or "uv"

    opacity, opacity_tex, opacity_threshold = _material_coverage(
        description,
        base_color_texture=texture if texture_path is not None else None,
    )
    if opacity_tex is not None and uv_attribute != opacity_tex.uv_primvar:
        opacity_tex = None
    resolved_name = material_name or "usd_surface_default"
    uniforms = _material_uniform_values(
        description,
        use_preview_defaults=(resolved_name == "usd_surface_default"),
    )
    return ViewportMaterialBinding(
        name=resolved_name,
        uniform_values=uniforms,
        base_color=base_color if resolved_name == "usd_surface_default" else None,
        base_color_texture_path=texture_path,
        color_space=color_space,  # type: ignore[arg-type]
        uv_attribute=uv_attribute,
        opacity=opacity,
        opacity_texture=opacity_tex,
        opacity_threshold=opacity_threshold,
        base_color_uv_transform=uv_transform,
    )


def _geometry_has_render_source(geometry: ek.GeoData) -> bool:
    return int(geometry.num_points()) > 0 or _ORIGIN_POSITION_ATTR in geometry.point_attribs


def _range_or_full(
    raw: tuple[int, int] | None,
    count: int,
) -> tuple[int, int]:
    if raw is None:
        return (0, count)
    return (int(raw[0]), int(raw[1]))


def _source_from_view(
    view: object | None,
    *,
    geometry_id: int,
    geometry: ek.GeoData,
    origin_aabb: ek.AABB | None,
    source_revision: int | str | None,
    position_upload: PositionUploadPolicy,
    uv_attribute: str = "uv",
    material_id: int | None = None,
    material_uv_primvar: str | None = None,
    material_batch_key: tuple[int, ...] | None = None,
    render_topology: object | None = None,
    subset_point_indices: tuple[int, ...] | None = None,
) -> ViewportMeshSource:
    point_count = int(geometry.num_points())
    primitive_count = int(geometry.num_primitives())
    vertex_count = int(geometry.num_vertices())
    if view is None:
        point_range = (0, point_count)
        primitive_range = (0, primitive_count)
        vertex_range = (0, vertex_count)
        origin_positions = geometry.point_attribs.get(
            _ORIGIN_POSITION_ATTR,
            geometry.point_attribs["P"],
        )
        node_ids = geometry.point_attribs.get(_POINT_XFORM_NODE_ID_ATTR)
        if node_ids is None:
            node_ids = ek.zeros((point_count,), dtype=ek.int32, device="cpu")
        uv_values = geometry.vertex_attribs.get(uv_attribute)
        view_id: int | None = None
    else:
        desc = view.desc
        point_range = _range_or_full(desc.point_range, point_count)
        primitive_range = _range_or_full(desc.primitive_range, primitive_count)
        vertex_range = _range_or_full(desc.vertex_range, vertex_count)
        origin_positions = (
            view.point_attrib(_ORIGIN_POSITION_ATTR)
            if view.has_point_attrib(_ORIGIN_POSITION_ATTR)
            else view.point_attrib("P")
        )
        node_ids = (
            view.point_attrib(_POINT_XFORM_NODE_ID_ATTR)
            if view.has_point_attrib(_POINT_XFORM_NODE_ID_ATTR)
            else ek.zeros((point_count,), dtype=ek.int32, device="cpu")
        )
        uv_values = (
            view.vertex_attrib(uv_attribute)
            if view.has_vertex_attrib(uv_attribute)
            else None
        )
        view_id = int(view.view_id)
    return ViewportMeshSource(
        source_key=(id(geometry), view_id),
        geometry_id=int(geometry_id),
        geometry=geometry,
        view=view,
        origin_positions=origin_positions,
        point_xform_node_ids=node_ids,
        point_range=point_range,
        primitive_range=primitive_range,
        vertex_range=vertex_range,
        point_count=point_count,
        primitive_count=primitive_count,
        vertex_count=vertex_count,
        origin_aabb=origin_aabb,
        position_upload=position_upload,
        render_topology=render_topology,
        uv_values=uv_values,
        uv_attribute=uv_attribute,
        source_revision=source_revision,
        material_id=material_id,
        material_uv_primvar=material_uv_primvar,
        material_batch_key=material_batch_key,
        subset_point_indices=subset_point_indices,
    )


def _extract_subset_point_indices(
    view_handle: object,
    batch: object,
    subset_point_count: int,
) -> tuple[int, ...] | None:
    """Map subset mesh points back to view-local point indices for dynamic soft meshes."""
    if subset_point_count <= 0:
        return None
    geometry = view_handle.geometry
    offsets = geometry.primitive_offsets().to_list()
    vert_pts = geometry.vertex_point_indices().to_list()
    point_start = 0 if view_handle.desc.point_range is None else int(view_handle.desc.point_range[0])
    seen: set[int] = set()
    ordered: list[int] = []
    for prim_idx in batch.primitive_indices:
        begin = int(offsets[int(prim_idx)])
        end = int(offsets[int(prim_idx) + 1])
        for v_idx in range(begin, end):
            local_pt = int(vert_pts[v_idx]) - point_start
            if local_pt not in seen:
                seen.add(local_pt)
                ordered.append(local_pt)
    if len(ordered) == subset_point_count:
        return tuple(ordered)
    return None


def _entity_geo_domain(entity: Entity) -> ek.GeoDomain | None:
    if entity._owned_geo_domain is not None:
        return entity._owned_geo_domain
    asset = entity.asset_for(0)
    if asset is None or not isinstance(asset.geo_domain, ek.GeoDomain):
        return None
    return asset.geo_domain


def _view_visibility_path(domain: ek.GeoDomain, view_id: int) -> str:
    view = domain.get_view(view_id)
    if view.path:
        return str(view.path)
    if view.xform_node_id is None:
        return ""
    return str(domain.get_xform_node(int(view.xform_node_id)).path or "")


def _entity_view_visible(domain: ek.GeoDomain, view_id: int) -> bool:
    metadata = getattr(domain, "metadata", None)
    if not isinstance(metadata, dict) or "scene_properties" not in metadata:
        return True
    model = metadata["scene_properties"]
    prims = model.get("prims") if isinstance(model, dict) else None
    if not isinstance(prims, dict):
        return True
    path = _view_visibility_path(domain, view_id)
    if not path or path not in prims:
        return True
    current: str | None = path
    while current is not None:
        record = prims.get(current)
        if not isinstance(record, dict):
            return True
        if not record.get("active", True):
            return False
        current = record.get("parent")
    if not prims[path].get("imageable", False):
        return True
    return domain.compute_visibility(path) != "invisible"


class SceneViewportAdapter:
    """Convert a lambdasim Scene into ViewportRenderSnapshot records."""

    @staticmethod
    def build_material_binding(
        description: ek.MaterialDescription | None,
        *,
        view: object | None = None,
        material_name: str | None = None,
    ) -> ViewportMaterialBinding | None:
        return build_material_binding(
            description,
            view=view,
            material_name=material_name,
        )

    @staticmethod
    def build_snapshot(
        scene: Scene,
        object_id_for: Callable[[Entity], int] | None = None,
        material_name_for: Callable[[Entity, int], str | None] | None = None,
        source_revision: int | str | None = None,
        *,
        entities: tuple[Entity, ...] | None = None,
        display_purposes: tuple[str, ...] = ("default", "render"),
        materials: ViewportMaterialLibrary | None = None,
    ) -> ViewportRenderSnapshot:
        del materials
        if not isinstance(scene, Scene):
            raise TypeError("SceneViewportAdapter expects a lambdasim Scene")
        display_purposes = normalize_display_purposes(display_purposes)

        if object_id_for is None:
            ids: dict[int, int] = {}

            def _auto_id(entity: Entity) -> int:
                key = id(entity)
                existing = ids.get(key)
                if existing is not None:
                    return existing
                assigned = len(ids) + 1
                ids[key] = assigned
                return assigned

            object_id_for = _auto_id

        records: list[ViewportMeshRecord] = []
        transforms: list[ViewportMeshTransform] = []
        gaussian_splats: list[ViewportGaussianSplat] = []
        target_entities = scene.entities if entities is None else entities
        parent_identity = _identity_mat44()
        active_owners: dict[int, Entity] = {}

        for entity in target_entities:
            if isinstance(entity, ParticleEntity) and entity.render_mode == "gaussian" and entity.splat_data is not None:
                splat_record = _build_gaussian_splat_record(
                    entity,
                    object_id=object_id_for(entity),
                )
                if splat_record is not None:
                    gaussian_splats.append(splat_record)
                continue
            domain = _entity_geo_domain(entity)
            if domain is None:
                continue
            setting = entity.visualization or VisualizationSetting()
            palette = _matrix_palette(entity.geo_pose.world_xforms)
            purposes = effective_view_purposes(domain)
            object_id: int | None = None
            is_deformable = entity.kind in {"soft", "fluid", "particle"}
            position_upload: PositionUploadPolicy = (
                "once_per_paint" if is_deformable else "once_per_resource"
            )

            soft_render_paths = (
                frozenset(entity.render_mesh_paths)
                if scene.finalized and isinstance(entity, SoftEntity)
                else None
            )
            view_ids = tuple(
                vid
                for vid in range(domain.num_geo_views())
                if _geometry_has_render_source(
                    domain.get_geometry(domain.get_view(vid).geometry_id),
                )
                and (
                    soft_render_paths is None
                    or domain.get_view(vid).path in soft_render_paths
                )
            )
            for view_id in view_ids:
                if purposes[view_id] not in display_purposes:
                    continue
                view_desc = domain.get_view(view_id)
                if view_desc.role in _NON_VISUAL_VIEW_ROLES:
                    continue
                view_handle = domain.get_view_handle(view_id)
                geometry_id = int(view_desc.geometry_id)
                geometry = domain.get_geometry(geometry_id)
                if object_id is None:
                    object_id = object_id_for(entity)
                material_name = (
                    None
                    if material_name_for is None
                    else material_name_for(entity, view_id)
                )
                origin_aabb = domain.get_view_origin_p_aabb(view_id)
                view_visible = _entity_view_visible(domain, view_id)

                if view_desc.material_subsets:
                    built_items = []
                    for batch_index, (batch, mesh) in enumerate(
                        ek.build_view_material_meshes(view_handle),
                    ):
                        mat_id = batch.material_id
                        mat_desc = None if mat_id is None else domain.get_material(mat_id)
                        texture = (
                            None
                            if mat_desc is None
                            else resolve_material_texture(mat_desc, "diffuseColor")
                        )
                        binding = build_material_binding(
                            mat_desc,
                            view=view_handle,
                            material_name=material_name,
                        )
                        batch_pos = mesh.geo.point_attribs.get(
                            _ORIGIN_POSITION_ATTR,
                            mesh.geo.point_attribs["P"],
                        )
                        subset_indices = (
                            _extract_subset_point_indices(
                                view_handle,
                                batch,
                                int(mesh.geo.num_points()),
                            )
                            if is_deformable
                            else None
                        )
                        src = _source_from_view(
                            None,
                            geometry_id=geometry_id,
                            geometry=mesh.geo,
                            origin_aabb=stage_origin_bounds(batch_pos),
                            source_revision=source_revision,
                            position_upload=position_upload,
                            uv_attribute="uv" if binding is None else binding.uv_attribute,
                            material_id=mat_id,
                            material_uv_primvar=None if texture is None else texture.uv_primvar,
                            material_batch_key=(batch_index, id(mesh.geo)),
                            render_topology=mesh.topology,
                            subset_point_indices=subset_indices,
                        )
                        src = replace(
                            src,
                            source_key=(id(geometry), view_id),
                            view=view_handle,
                        )
                        built_items.append((src, binding))
                else:
                    mat_id = view_desc.material_id
                    mat_desc = None if mat_id is None else domain.get_material(mat_id)
                    texture = (
                        None
                        if mat_desc is None
                        else resolve_material_texture(mat_desc, "diffuseColor")
                    )
                    binding = build_material_binding(
                        mat_desc,
                        view=view_handle,
                        material_name=material_name,
                    )
                    src = _source_from_view(
                        view_handle,
                        geometry_id=geometry_id,
                        geometry=geometry,
                        origin_aabb=origin_aabb,
                        source_revision=source_revision,
                        position_upload=position_upload,
                        uv_attribute="uv" if binding is None else binding.uv_attribute,
                        material_id=mat_id,
                        material_uv_primvar=None if texture is None else texture.uv_primvar,
                    )
                    built_items = [(src, binding)]

                for source, binding in built_items:
                    record = ViewportMeshRecord(
                        object_name=entity.name,
                        geometry_id=geometry_id,
                        source=source,
                        parent_xform=parent_identity,
                        color=setting.color,
                        mode=setting.mode,
                        visible=setting.visible and view_visible,
                        object_id=object_id,
                        shading=setting.shading,
                        view_id=view_id,
                        material_binding=binding,
                    )
                    transform = ViewportMeshTransform(
                        object_id=object_id,
                        geometry_id=geometry_id,
                        view_id=view_id,
                        parent_xform=parent_identity,
                        xform_palette=palette,
                    )
                    records.append(record)
                    transforms.append(transform)
                    if not is_deformable and domain.num_xform_nodes() > 0:
                        active_owners[id(entity)] = entity

        bounds = SceneViewportAdapter.bounds_for_scene(scene)
        bounds_min, bounds_max = (None, None) if bounds is None else _aabb_values(bounds)
        snapshot = ViewportRenderSnapshot(
            records=tuple(records),
            transforms=tuple(
                {
                    (item.object_id, item.geometry_id, item.view_id): item
                    for item in transforms
                }.values(),
            ),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            gaussian_splats=tuple(gaussian_splats),
        )
        if active_owners:
            snapshot = replace(
                snapshot,
                transform_state=_ViewportTransformState(active_owners, snapshot),
            )
        return snapshot

    @staticmethod
    def bounds_for_scene(scene: Scene) -> ek.AABB | None:
        if not isinstance(scene, Scene):
            raise TypeError("SceneViewportAdapter expects a lambdasim Scene")
        total: ek.AABB | None = None
        for entity in scene.entities:
            is_gaussian = isinstance(entity, ParticleEntity) and entity.splat_data is not None
            if _entity_geo_domain(entity) is None and not is_gaussian:
                continue
            entity_bounds = entity.world_bounds
            total = _union_aabb(total, entity_bounds)
        return total


class GeoDomainViewportAdapter:
    """Adapt a standalone GeoDomain into a ViewportRenderSnapshot."""

    @staticmethod
    def build_snapshot(
        geo_domain: ek.GeoDomain,
        *,
        object_name: str = "geo_domain",
        display_purposes: tuple[str, ...] = ("default", "render"),
        source_revision: int | str | None = None,
    ) -> ViewportRenderSnapshot:
        if not isinstance(geo_domain, ek.GeoDomain):
            raise TypeError("GeoDomainViewportAdapter expects an ektro.GeoDomain")
        display_purposes = normalize_display_purposes(display_purposes)
        purposes = effective_view_purposes(geo_domain)
        pose = geo_domain.create_pose(device="cpu")
        palette = _matrix_palette(pose.world_xforms)
        parent_identity = _identity_mat44()
        records: list[ViewportMeshRecord] = []
        transforms: list[ViewportMeshTransform] = []
        total_bounds: ek.AABB | None = None

        for view_id in range(geo_domain.num_geo_views()):
            if purposes[view_id] not in display_purposes:
                continue
            view_desc = geo_domain.get_view(view_id)
            if view_desc.role in _NON_VISUAL_VIEW_ROLES:
                continue
            geometry = geo_domain.get_geometry(view_desc.geometry_id)
            if not _geometry_has_render_source(geometry):
                continue
            view_visible = _entity_view_visible(geo_domain, view_id)
            view_handle = geo_domain.get_view_handle(view_id)
            mat_desc = (
                None
                if view_desc.material_id is None
                else geo_domain.get_material(view_desc.material_id)
            )
            binding = build_material_binding(mat_desc, view=view_handle)
            origin_aabb = geo_domain.get_view_origin_p_aabb(view_id)
            if origin_aabb is None:
                origin_positions = geometry.point_attribs.get(
                    _ORIGIN_POSITION_ATTR,
                    geometry.point_attribs["P"],
                )
                origin_aabb = stage_origin_bounds(origin_positions)
            if origin_aabb is not None:
                if view_desc.xform_node_id is not None:
                    world_mat = ek.mat44(pose.world_xforms[int(view_desc.xform_node_id)].to_list())
                    total_bounds = _union_aabb(total_bounds, transform_aabb(origin_aabb, world_mat))
                else:
                    total_bounds = _union_aabb(total_bounds, origin_aabb)
            source = _source_from_view(
                view_handle,
                geometry_id=int(view_desc.geometry_id),
                geometry=geometry,
                origin_aabb=origin_aabb,
                source_revision=source_revision,
                position_upload="once_per_resource",
                uv_attribute="uv" if binding is None else binding.uv_attribute,
                material_id=view_desc.material_id,
            )
            records.append(
                ViewportMeshRecord(
                    object_name=object_name,
                    geometry_id=int(view_desc.geometry_id),
                    source=source,
                    parent_xform=parent_identity,
                    color=(0.8, 0.8, 0.8),
                    mode="surface",
                    visible=view_visible,
                    object_id=1,
                    shading="flat_lambert",
                    view_id=view_id,
                    material_binding=binding,
                ),
            )
            transforms.append(
                ViewportMeshTransform(
                    object_id=1,
                    geometry_id=int(view_desc.geometry_id),
                    view_id=view_id,
                    parent_xform=parent_identity,
                    xform_palette=palette,
                ),
            )
        bounds_min, bounds_max = (
            (None, None) if total_bounds is None else _aabb_values(total_bounds)
        )
        return ViewportRenderSnapshot(
            records=tuple(records),
            transforms=tuple(transforms),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
        )


__all__ = [
    "GeoDomainViewportAdapter",
    "SceneViewportAdapter",
    "build_material_binding",
    "_material_coverage",
]
