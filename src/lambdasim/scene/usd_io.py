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

"""Save, load, and validate canonical USD scene hierarchies for v0.7 scenes."""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ektro as ek
from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils

from lambdasim.assets.registry import Asset
from lambdasim.components.ops import (
    restore_components_from_payload,
    serialize_entity_domain_components,
    serialize_key_components,
)
from lambdasim.rendering.types import (
    DirectionalLight,
    DiskLight,
    DomeLight,
    PointLight,
    RectLight,
    SphereLight,
)
from lambdasim.scene.material_asset import clone_material_description

if TYPE_CHECKING:
    from lambdasim.entities.base import Entity
    from lambdasim.scene.scene import Scene

__all__ = [
    "clone_geo_domain_shallow",
    "load_scene_usd",
    "resolve_entity_paths",
    "save_scene_usd",
]

_USD_SUFFIXES = frozenset({".usd", ".usda", ".usdc"})
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STAGE_METADATA_KEYS = (
    "upAxis",
    "metersPerUnit",
    "kilogramsPerUnit",
    "timeCodesPerSecond",
    "framesPerSecond",
    "startTimeCode",
    "endTimeCode",
)


def _valid_identifier(
    token: str,
) -> bool:
    return isinstance(token, str) and bool(_IDENTIFIER_RE.fullmatch(token))


def _sanitize_identifier(
    name: str,
    *,
    fallback: str = "Material",
) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def _copy_schema_value(
    value: Any,
) -> Any:
    if isinstance(value, ek.EkArray):
        return value
    if isinstance(value, dict):
        return {key: _copy_schema_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_schema_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_schema_value(item) for item in value)
    return deepcopy(value)


def clone_geo_domain_shallow(
    geo_domain: ek.GeoDomain,
    *,
    clone_materials: bool = True,
) -> ek.GeoDomain:
    """Clone mutable GeoDomain schema tables while sharing read-only geometry buffers."""
    if not isinstance(geo_domain, ek.GeoDomain):
        raise TypeError("geo_domain must be an ektro.GeoDomain")

    cloned = ek.GeoDomain(
        source_path=geo_domain.source_path,
        source_format=geo_domain.source_format,
        attributes=_copy_schema_value(geo_domain.attributes),
        metadata=_copy_schema_value(geo_domain.metadata),
        string_attribs=dict(geo_domain.string_attribs),
    )
    cloned.geometries = list(geo_domain.geometries)
    for description in geo_domain.materials():
        cloned.add_material(
            clone_material_description(description) if clone_materials else description,
        )
    cloned.views = [
        ek.GeoView(
            geometry_id=view.geometry_id,
            name=view.name,
            path=view.path,
            role=view.role,
            local_transform=deepcopy(view.local_transform),
            point_range=view.point_range,
            primitive_range=view.primitive_range,
            vertex_range=view.vertex_range,
            material_id=view.material_id,
            xform_node_id=view.xform_node_id,
            attributes=_copy_schema_value(view.attributes),
            string_attribs=dict(view.string_attribs),
            material_subsets=deepcopy(view.material_subsets),
            material_subset_family_type=view.material_subset_family_type,
        )
        for view in geo_domain.views
    ]
    cloned.groups = [
        ek.GeoGroup(
            name=group.name,
            role=group.role,
            geometry_ids=list(group.geometry_ids),
            view_ids=list(group.view_ids),
            target_view_ids=list(group.target_view_ids),
            attributes=_copy_schema_value(group.attributes),
        )
        for group in geo_domain.groups
    ]
    cloned.xform_nodes = [
        ek.XformNode(
            parent_id=node.parent_id,
            local_bind_xform=deepcopy(node.local_bind_xform),
            path=node.path,
            name=node.name,
            metadata=_copy_schema_value(node.metadata),
        )
        for node in geo_domain.xform_nodes
    ]
    cloned.xform_topo_order = list(geo_domain.xform_topo_order)
    cloned._cameras = deepcopy(geo_domain._cameras)
    cloned._next_camera_id = geo_domain._next_camera_id
    cloned._origin_p_aabbs = tuple(geo_domain._origin_p_aabbs)
    cloned.copy_instance_relations_from(geo_domain)
    return cloned


def _validate_usd_output_path(
    output_path: Path,
    *,
    overwrite: bool,
) -> None:
    if output_path.suffix.casefold() not in _USD_SUFFIXES:
        raise ValueError(
            f"USD output path must end with .usd, .usda, or .usdc: {output_path}",
        )
    if not output_path.parent.is_dir():
        raise FileNotFoundError(
            f"USD output directory does not exist: {output_path.parent}",
        )
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"USD output already exists: {output_path}")


def _create_temporary_path(
    output_path: Path,
) -> Path:
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=output_path.suffix,
        dir=str(output_path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    temp_path.unlink()
    return temp_path


def _ordered_entities(
    scene: Scene,
) -> tuple[Entity, ...]:
    entities = scene.entities
    by_id = {id(entity): entity for entity in entities}
    visiting: set[int] = set()
    visited: set[int] = set()
    ordered: list[Entity] = []

    def visit(
        entity: Entity,
    ) -> None:
        key = id(entity)
        if key in visited:
            return
        if key in visiting:
            raise ValueError(f"cyclic Entity parent hierarchy at {entity.name!r}")
        visiting.add(key)
        parent = entity.parent
        if parent is not None:
            if id(parent) not in by_id:
                raise ValueError(
                    f"Entity {entity.name!r} references parent outside this Scene",
                )
            visit(parent)
        visiting.remove(key)
        visited.add(key)
        ordered.append(entity)

    for entity in entities:
        visit(entity)
    return tuple(ordered)


def _optional_geo_domain(
    entity: Entity,
) -> ek.GeoDomain | None:
    """Return the entity's GeoDomain when present, or None for non-geometry entities."""
    if entity._owned_geo_domain is not None:
        return entity._owned_geo_domain
    asset = entity.asset_for(0)
    if asset is None or not isinstance(asset.geo_domain, ek.GeoDomain):
        return None
    return asset.geo_domain


def resolve_entity_paths(
    scene: Scene,
) -> dict[str, str]:
    """Validate and resolve canonical ``/root/obj/...`` USD paths for all scene entities."""
    ordered = _ordered_entities(scene)
    paths_by_name: dict[str, str] = {}
    occupied: dict[str, tuple[int, str, int | None]] = {}

    for entity in ordered:
        if entity.name in paths_by_name:
            raise ValueError(f"duplicate Entity name: {entity.name!r}")
        if not _valid_identifier(entity.name):
            raise ValueError(
                f"Entity name is not a valid USD identifier: {entity.name!r}",
            )
        parent = entity.parent
        default_prefix = "/root/lights" if entity.kind == "light" else "/root/obj"
        prefix = default_prefix if parent is None else paths_by_name[parent.name]
        entity_path = f"{prefix}/{entity.name}"
        if entity_path in occupied:
            raise ValueError(f"duplicate USD entity path: {entity_path}")
        paths_by_name[entity.name] = entity_path
        occupied[entity_path] = (id(entity), "entity", None)

    for entity in ordered:
        domain = _optional_geo_domain(entity)
        if domain is None:
            continue
        base_path = paths_by_name[entity.name]
        entries: list[tuple[str, str, int | None]] = [
            (node.path, "xform", node_id)
            for node_id, node in enumerate(domain.xform_nodes)
        ]
        entries.extend(
            (view.path, "view", view.xform_node_id)
            for view in domain.views
        )
        entries.extend(
            (camera.path, "camera", camera.xform_node_id)
            for camera in domain.cameras()
        )
        for local_path, kind, node_id in entries:
            if local_path == "" and kind != "camera":
                continue
            if not isinstance(local_path, str) or not local_path.startswith("/"):
                raise ValueError(f"invalid GeoDomain prim path: {local_path!r}")
            tokens = local_path.split("/")[1:]
            if not tokens or not all(_valid_identifier(token) for token in tokens):
                raise ValueError(f"invalid GeoDomain prim path: {local_path!r}")
            full_path = base_path + local_path
            previous = occupied.get(full_path)
            if previous is None and kind != "camera":
                occupied[full_path] = (id(entity), kind, node_id)
                continue
            if kind in {"view", "camera"} and previous == (id(entity), "xform", node_id):
                occupied[full_path] = (id(entity), kind, node_id)
                continue
            if kind == "camera" and previous is None:
                occupied[full_path] = (id(entity), kind, node_id)
                continue
            raise ValueError(f"duplicate or inconsistent Scene content path: {full_path}")

    return paths_by_name


def _usd_matrix_from_ektro(
    matrix: ek.mat44,
) -> Gf.Matrix4d:
    rows = matrix.to_list()
    flat = [float(value) for row in rows for value in row]
    return Gf.Matrix4d(*flat).GetTranspose()


def _ektro_matrix_from_usd(
    matrix: Gf.Matrix4d,
) -> ek.mat44:
    return ek.mat44(
        [[float(matrix[col][row]) for col in range(4)] for row in range(4)],
    )


_USD_WRITER_LOCATION_KINDS = frozenset(
    {
        "camera",
        "geometry",
        "material",
        "pose",
        "scene_property",
        "view",
        "xform",
    }
)


def _strip_unsupported_usd_import_locations(domain: ek.GeoDomain) -> None:
    """Drop import mappings that the Ektro USD writer cannot project."""
    usd_import = domain.metadata.get("usd_import")
    if not isinstance(usd_import, dict):
        return
    properties = usd_import.get("properties")
    if not isinstance(properties, dict):
        return
    for entry in properties.values():
        if not isinstance(entry, dict):
            continue
        locations = entry.get("locations")
        if not isinstance(locations, list):
            continue
        entry["locations"] = [
            location
            for location in locations
            if isinstance(location, dict)
            and location.get("owner_kind") in _USD_WRITER_LOCATION_KINDS
        ]


def _prepare_entity_save_domain(
    entity: Entity,
) -> ek.GeoDomain:
    source = entity.geo_domain
    target = clone_geo_domain_shallow(source, clone_materials=False)
    _strip_unsupported_usd_import_locations(target)
    pose = entity.geo_pose
    for node_id, node in enumerate(target.xform_nodes):
        node.local_bind_xform = ek.mat44(pose.local_xforms[node_id].to_list())
    return target


def _set_bound_material_custom_name(
    stage: Usd.Stage,
    prim_path: str,
    description: ek.MaterialDescription,
) -> None:
    explicit_name = description.metadata.get("lambda_asset_name")
    if not isinstance(explicit_name, str) or not explicit_name.strip():
        return
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        return
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if material:
        material.GetPrim().SetCustomDataByKey("lambda_asset_name", explicit_name)


def _write_bound_material_names(
    stage: Usd.Stage,
    entity_path: str,
    domain: ek.GeoDomain,
) -> None:
    for view in domain.views:
        if not view.path:
            continue
        view_full_path = entity_path + view.path
        if view.material_id is not None:
            _set_bound_material_custom_name(
                stage,
                view_full_path,
                domain.get_material(view.material_id),
            )
        for subset in view.material_subsets:
            if subset.material_id is None:
                continue
            subset_full_path = view_full_path.rstrip("/") + "/" + subset.name
            _set_bound_material_custom_name(
                stage,
                subset_full_path,
                domain.get_material(subset.material_id),
            )


def _write_unbound_materials(
    stage: Usd.Stage,
    scene: Scene,
) -> None:
    from ektro._src.usd import writer as ek_writer
    import pxr

    unbound = [asset for asset in scene.material_assets if asset.usage_count == 0]
    if not unbound:
        return
    scope_path = "/root/Looks/Library"
    UsdGeom.Scope.Define(stage, scope_path)
    used_names: set[str] = set()
    for index, asset in enumerate(unbound):
        base = _sanitize_identifier(asset.name, fallback=f"Material_{index}")
        candidate = base
        suffix = 2
        while candidate in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        target_path = f"{scope_path}/{candidate}"
        desc = clone_material_description(asset.description)
        desc.provenance["material_path"] = target_path
        material = ek_writer._create_material(
            stage,
            desc,
            None,
            index,
            scope_path,
            pxr,
            path_map={target_path: target_path},
        )
        material.GetPrim().SetCustomDataByKey("lambda_asset_name", asset.name)


def _write_light_orientation(
    prim: Usd.Prim,
    position: tuple[float, float, float],
    direction: tuple[float, float, float],
    tangent: tuple[float, float, float] | None = None,
) -> None:
    dx, dy, dz = (float(direction[0]), float(direction[1]), float(direction[2]))
    d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d_len <= 1e-12:
        z_axis = ek.vec3(0.0, 0.0, 1.0)
    else:
        z_axis = ek.vec3(-dx / d_len, -dy / d_len, -dz / d_len)
    if tangent is not None:
        tx, ty, tz = (float(tangent[0]), float(tangent[1]), float(tangent[2]))
        t_len = math.sqrt(tx * tx + ty * ty + tz * tz)
        x_axis = ek.vec3(tx / t_len, ty / t_len, tz / t_len) if t_len > 1e-12 else ek.vec3(1.0, 0.0, 0.0)
    else:
        ref = ek.vec3(1.0, 0.0, 0.0) if abs(float(z_axis[0])) < 0.9 else ek.vec3(0.0, 1.0, 0.0)
        x_axis = ek.math.normalize(ek.math.cross(ref, z_axis))
    y_axis = ek.math.normalize(ek.math.cross(z_axis, x_axis))
    x_axis = ek.math.normalize(ek.math.cross(y_axis, z_axis))
    mat = ek.mat44(
        [
            [float(x_axis[0]), float(y_axis[0]), float(z_axis[0]), float(position[0])],
            [float(x_axis[1]), float(y_axis[1]), float(z_axis[1]), float(position[1])],
            [float(x_axis[2]), float(y_axis[2]), float(z_axis[2]), float(position[2])],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    UsdGeom.Xformable(prim).AddTransformOp().Set(_usd_matrix_from_ektro(mat))


def _write_light_range(
    prim: Usd.Prim,
    light: Any,
) -> None:
    light_range = float(getattr(light, "range", 0.0))
    if light_range > 0.0:
        prim.CreateAttribute("lambda:range", Sdf.ValueTypeNames.Float).Set(light_range)


def _define_usd_light(
    stage: Usd.Stage,
    light_path: str,
    light: Any,
) -> Any:
    if isinstance(light, RectLight):
        usd_light = UsdLux.RectLight.Define(stage, light_path)
        usd_light.CreateWidthAttr().Set(float(light.size[0]))
        usd_light.CreateHeightAttr().Set(float(light.size[1]))
        _write_light_orientation(
            usd_light.GetPrim(),
            light.center,
            light.dir,
            light.area_tangent,
        )
        _write_light_range(usd_light.GetPrim(), light)
        return usd_light
    if isinstance(light, SphereLight):
        usd_light = UsdLux.SphereLight.Define(stage, light_path)
        usd_light.CreateRadiusAttr().Set(float(light.radius))
        UsdGeom.Xformable(usd_light.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(float(light.center[0]), float(light.center[1]), float(light.center[2])),
        )
        _write_light_range(usd_light.GetPrim(), light)
        return usd_light
    if isinstance(light, DiskLight):
        usd_light = UsdLux.DiskLight.Define(stage, light_path)
        usd_light.CreateRadiusAttr().Set(float(light.radius))
        _write_light_orientation(usd_light.GetPrim(), light.center, light.dir)
        _write_light_range(usd_light.GetPrim(), light)
        return usd_light
    if isinstance(light, PointLight):
        usd_light = UsdLux.SphereLight.Define(stage, light_path)
        usd_light.CreateTreatAsPointAttr().Set(True)
        UsdGeom.Xformable(usd_light.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(float(light.pos[0]), float(light.pos[1]), float(light.pos[2])),
        )
        _write_light_range(usd_light.GetPrim(), light)
        return usd_light
    if isinstance(light, DirectionalLight):
        usd_light = UsdLux.DistantLight.Define(stage, light_path)
        usd_light.CreateAngleAttr().Set(float(light.angle))
        _write_light_orientation(usd_light.GetPrim(), (0.0, 0.0, 0.0), light.dir)
        return usd_light
    if isinstance(light, DomeLight):
        usd_light = UsdLux.DomeLight.Define(stage, light_path)
        prim = usd_light.GetPrim()
        if isinstance(light.texture, (str, Path)) and str(light.texture).strip():
            usd_light.CreateTextureFileAttr().Set(Sdf.AssetPath(str(light.texture)))
        prim.CreateAttribute("lambda:poleAxis", Sdf.ValueTypeNames.String).Set(str(light.pole_axis))
        rot = light.rotation
        prim.CreateAttribute("lambda:rotation", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])),
        )
        return usd_light
    raise NotImplementedError(f"unsupported light type: {type(light).__name__}")


def _write_scene_lights(
    stage: Usd.Stage,
    scene: Scene,
) -> None:
    light_entities = [entity for entity in scene.entities if entity.kind == "light"]
    if len(light_entities) != len(scene.lights):
        raise RuntimeError(
            f"Scene light entities ({len(light_entities)}) do not match scene.lights ({len(scene.lights)})",
        )
    for light_entity, light in zip(light_entities, scene.lights):
        light_path = f"/root/lights/{light_entity.name}"
        usd_light = _define_usd_light(stage, light_path, light)
        prim = usd_light.GetPrim()
        usd_light.CreateColorAttr().Set(
            Gf.Vec3f(float(light.color[0]), float(light.color[1]), float(light.color[2])),
        )
        usd_light.CreateIntensityAttr().Set(float(light.intensity))
        usd_light.CreateEnableColorTemperatureAttr().Set(bool(light.enable_color_temperature))
        usd_light.CreateColorTemperatureAttr().Set(float(light.color_temperature))
        UsdLux.ShadowAPI.Apply(prim).CreateShadowEnableAttr().Set(bool(light.castShadow))
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set(
            UsdGeom.Tokens.inherited if light.enable else UsdGeom.Tokens.invisible,
        )
        _write_prim_components(
            prim,
            serialize_key_components(scene, entity=light_entity),
        )


def _read_prim_components(
    prim: Usd.Prim,
) -> dict[str, Any] | None:
    if not prim.HasAttribute("ektro:components"):
        return None
    raw = prim.GetAttribute("ektro:components").Get()
    if raw is None:
        return None
    decoded = ek.usd.schema_data.decode_schema_data(raw)
    if not isinstance(decoded, dict):
        raise ValueError(f"ektro:components on {prim.GetPath()} must decode to a dict")
    return decoded


def _write_prim_components(
    prim: Usd.Prim,
    payload: Mapping[str, Any],
) -> None:
    if not payload:
        return
    prim.CreateAttribute("ektro:components", Sdf.ValueTypeNames.String).Set(
        ek.usd.schema_data.encode_schema_data(dict(payload)),
    )


def _prune_empty_entity_components(
    stage: Usd.Stage,
    entity_path: str,
) -> None:
    entity_prim = stage.GetPrimAtPath(entity_path)
    if not entity_prim:
        return
    for prim in Usd.PrimRange(entity_prim):
        if prim.GetPath() == entity_prim.GetPath():
            continue
        if not prim.HasAttribute("ektro:components"):
            continue
        decoded = _read_prim_components(prim)
        if not decoded:
            prim.RemoveProperty("ektro:components")


def save_scene_usd(
    scene: Scene,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save a Scene to USD using canonical ``/root/obj`` entity wrappers."""
    output_path = Path(path).expanduser().resolve()
    _validate_usd_output_path(output_path, overwrite=overwrite)
    if any(
        entity.kind == "particle" and getattr(entity, "render_mode", None) == "gaussian"
        for entity in scene.entities
    ):
        raise NotImplementedError(
            "Saving scenes containing 3DGS ParticleEntity (render_mode='gaussian') to USD is not yet supported"
        )
    entity_paths = resolve_entity_paths(scene)
    ordered = _ordered_entities(scene)
    temp_path = _create_temporary_path(output_path)

    try:
        stage = Usd.Stage.CreateNew(str(temp_path))
        if stage is None:
            raise RuntimeError(f"failed to create USD stage: {temp_path}")
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/root")
        stage.SetDefaultPrim(root.GetPrim())
        _write_prim_components(root.GetPrim(), serialize_key_components(scene))
        UsdGeom.Xform.Define(stage, "/root/obj")
        UsdGeom.Scope.Define(stage, "/root/lights")
        UsdGeom.Scope.Define(stage, "/root/Looks")

        for entity in ordered:
            if entity.kind == "light":
                continue
            entity_path = entity_paths[entity.name]
            entity_prim = UsdGeom.Xform.Define(stage, entity_path)
            UsdGeom.Xformable(entity_prim.GetPrim()).AddTransformOp().Set(
                _usd_matrix_from_ektro(entity.root_xform),
            )
            _write_prim_components(
                entity_prim.GetPrim(),
                serialize_key_components(scene, entity=entity),
            )
            if _optional_geo_domain(entity) is None:
                continue
            save_domain = _prepare_entity_save_domain(entity)
            serialize_entity_domain_components(scene, entity, save_domain)
            if save_domain.num_xform_nodes() > 0 or save_domain.num_geo_views() > 0:
                ek.usd.write_geo_domain_to_stage(
                    stage,
                    save_domain,
                    root_path=entity_path,
                    material_root_path="/root/Looks",
                    write_stage_metadata=False,
                )
                _prune_empty_entity_components(stage, entity_path)
                _write_bound_material_names(stage, entity_path, save_domain)

        _write_unbound_materials(stage, scene)
        _write_scene_lights(stage, scene)
        stage.GetPrimAtPath("/root/obj").SetTypeName("Scope")
        stage.GetRootLayer().Save()
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return output_path


def _scene_import_source_layer(
    stage: Usd.Stage,
) -> Sdf.Layer:
    root = stage.GetRootLayer()
    if not stage.GetSessionLayer().empty or stage.GetLayerStack(includeSessionLayers=False) != [root]:
        return stage.Flatten(addSourceFileComment=False)
    prims = Usd.PrimRange(stage.GetPseudoRoot(), Usd.PrimAllPrimsPredicate)
    if any(prim.GetPrimIndex().rootNode.children for prim in prims):
        return stage.Flatten(addSourceFileComment=False)
    return root


def _collect_material_dependencies(
    stage: Usd.Stage,
    subtree_roots: tuple[Sdf.Path, ...],
) -> tuple[tuple[Sdf.Path, ...], tuple[tuple[Sdf.Path, Sdf.Path], ...]]:
    prims: list[Usd.Prim] = []
    for root_path in subtree_roots:
        root_prim = stage.GetPrimAtPath(root_path)
        if not root_prim:
            continue
        prims.extend(
            prim
            for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
            if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset)
        )
    if not prims:
        return (), ()
    materials, _ = UsdShade.MaterialBindingAPI.ComputeBoundMaterials(prims)
    bindings = tuple(
        (prim.GetPath(), material.GetPath())
        for prim, material in zip(prims, materials)
        if material
    )
    pending = [material.GetPath() for material in materials if material]
    roots: set[Sdf.Path] = set()
    visited: set[Sdf.Path] = set()
    while pending:
        path = pending.pop()
        if path in visited or any(path.HasPrefix(root) for root in roots):
            continue
        visited.add(path)
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"missing material network dependency: {path}")
        if not (
            prim.IsA(UsdShade.Material)
            or prim.IsA(UsdShade.NodeGraph)
            or prim.IsA(UsdShade.Shader)
        ):
            raise ValueError(
                f"material network dependency must be Material, NodeGraph, or Shader: {path}",
            )
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            if ancestor.IsA(UsdShade.Material):
                prim = ancestor
                break
            ancestor = ancestor.GetParent()
        resolved = prim.GetPath()
        if resolved != path and resolved in visited:
            continue
        path = resolved
        visited.add(path)
        if not any(path.HasPrefix(root_path) for root_path in subtree_roots):
            roots.add(path)
        for node in Usd.PrimRange(prim):
            for attr in node.GetAttributes():
                pending.extend(target.GetPrimPath() for target in attr.GetConnections())
    top_roots = tuple(
        sorted(
            path
            for path in roots
            if not any(parent in roots for parent in path.GetPrefixes()[:-1])
        ),
    )
    return top_roots, bindings


def _build_entity_anonymous_stage(
    stage: Usd.Stage,
    source_layer: Sdf.Layer,
    shell_prim: Usd.Prim,
    *,
    is_direct_gprim: bool,
) -> tuple[Usd.Stage, dict[str, str]]:
    anonymous = Usd.Stage.CreateInMemory("entity.usda", stage.GetPathResolverContext())
    for key in _STAGE_METADATA_KEYS:
        if stage.HasAuthoredMetadata(key):
            anonymous.SetMetadata(key, stage.GetMetadata(key))

    shell_path = shell_prim.GetPath()
    if is_direct_gprim:
        copy_pairs = ((shell_path, Sdf.Path("/" + shell_prim.GetName())),)
    else:
        copy_pairs = tuple(
            (child.GetPath(), Sdf.Path("/" + child.GetName()))
            for child in shell_prim.GetChildren()
        )
    subtree_roots = tuple(src for src, _ in copy_pairs)
    dependencies, bindings = _collect_material_dependencies(stage, subtree_roots)
    layer = anonymous.GetRootLayer()

    with Sdf.ChangeBlock():
        for src, dst in copy_pairs:
            if not Sdf.CopySpec(source_layer, src, layer, dst):
                raise ValueError(f"cannot copy USD entity subtree: {src}")
        for dep in dependencies:
            if any(dep.HasPrefix(dst) or dst.HasPrefix(dep) for _, dst in copy_pairs):
                raise ValueError(f"material dependency overlaps entity root: {dep}")
            Sdf.CreatePrimInLayer(layer, dep.GetParentPath())
            if not Sdf.CopySpec(source_layer, dep, layer, dep):
                raise ValueError(f"cannot copy material dependency: {dep}")

    if is_direct_gprim:
        gprim_prim = anonymous.GetPrimAtPath(copy_pairs[0][1])
        UsdGeom.Xformable(gprim_prim).ClearXformOpOrder()
        for prop_name in tuple(gprim_prim.GetPropertyNames()):
            if prop_name.startswith("xformOp:"):
                gprim_prim.RemoveProperty(prop_name)
        if gprim_prim.HasProperty("ektro:components"):
            gprim_prim.RemoveProperty("ektro:components")

    def remap_path(
        original: Sdf.Path,
    ) -> Sdf.Path:
        for src, dst in copy_pairs:
            if original.HasPrefix(src):
                return original.ReplacePrefix(src, dst)
        return original

    mapped_bindings = {
        remap_path(target): remap_path(material)
        for target, material in bindings
    }
    view_to_material_name: dict[str, str] = {}
    for target_path, material_path in mapped_bindings.items():
        mat_prim = anonymous.GetPrimAtPath(material_path)
        if mat_prim:
            explicit = mat_prim.GetCustomDataByKey("lambda_asset_name")
            if isinstance(explicit, str) and explicit.strip():
                view_to_material_name[str(target_path)] = explicit

    for _, dst in copy_pairs:
        for target in Usd.PrimRange(anonymous.GetPrimAtPath(dst)):
            for rel in tuple(target.GetAuthoredRelationships()):
                if not rel.GetName().startswith("material:binding"):
                    continue
                if (
                    rel.GetName() == "material:binding"
                    and rel.GetTargets() == [mapped_bindings.get(target.GetPath())]
                ):
                    continue
                target.RemoveProperty(rel.GetName())
    for target_path, material_path in mapped_bindings.items():
        target = anonymous.GetPrimAtPath(target_path)
        if not target:
            continue
        direct = target.GetRelationship("material:binding")
        if direct and direct.GetTargets() == [material_path]:
            continue
        UsdShade.MaterialBindingAPI.Apply(target).Bind(
            UsdShade.Material(anonymous.GetPrimAtPath(material_path)),
        )

    with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
        UsdUtils.ModifyAssetPaths(
            layer,
            lambda asset_path: Sdf.ComputeAssetPathRelativeToLayer(source_layer, asset_path),
        )
    if len(copy_pairs) == 1:
        anonymous.SetDefaultPrim(anonymous.GetPrimAtPath(copy_pairs[0][1]))
    return anonymous, view_to_material_name


def _materialize_standalone_xforms(
    anonymous: Usd.Stage,
    domain: ek.GeoDomain,
) -> None:
    node_ids = {node.path: node_id for node_id, node in enumerate(domain.xform_nodes)}
    initial_count = len(node_ids)
    xform_cache = UsdGeom.XformCache()
    for top_prim in anonymous.GetPseudoRoot().GetChildren():
        if top_prim.GetName() == "root":
            top_children = (top_prim,)
        else:
            top_children = (top_prim,)
        for root_prim in top_children:
            if not (UsdGeom.Xformable(root_prim) or root_prim.IsA(UsdGeom.Scope)):
                continue
            for prim in Usd.PrimRange(root_prim):
                if not (UsdGeom.Xformable(prim) or prim.IsA(UsdGeom.Scope)):
                    continue
                prim_path = str(prim.GetPath())
                if prim_path in node_ids:
                    continue
                matrix = xform_cache.GetLocalToWorldTransform(prim)
                parent_prim = prim.GetParent()
                if parent_prim and not parent_prim.IsPseudoRoot():
                    parent_world = xform_cache.GetLocalToWorldTransform(parent_prim)
                    matrix = matrix * parent_world.GetInverse()
                    parent_id = node_ids.get(str(parent_prim.GetPath()), -1)
                else:
                    parent_id = -1
                node_meta: dict[str, Any] = {"usd_type_name": prim.GetTypeName()}
                comp_payload = _read_prim_components(prim)
                if comp_payload is not None:
                    node_meta["lambda_components"] = comp_payload
                node_ids[prim_path] = domain.add_xform_node(
                    parent_id=parent_id,
                    path=prim_path,
                    name=prim.GetName(),
                    local_bind_xform=_ektro_matrix_from_usd(matrix),
                    metadata=node_meta,
                )
    if len(node_ids) != initial_count:
        from ektro._src.domain.instances import _bind_instance_graph
        from ektro._src.usd.instances import _read_instance_graph

        _bind_instance_graph(domain, _read_instance_graph(anonymous))


def _load_entity_from_shell(
    stage: Usd.Stage,
    source_layer: Sdf.Layer,
    shell_prim: Usd.Prim,
    *,
    device: str,
) -> tuple[str, Asset, ek.mat44, dict[str, Any] | None]:
    shell_components = _read_prim_components(shell_prim)
    local_matrix = UsdGeom.Xformable(shell_prim).GetLocalTransformation()
    root_xform = _ektro_matrix_from_usd(local_matrix)
    is_direct_gprim = shell_prim.IsA(UsdGeom.Gprim)
    has_children = bool(shell_prim.GetChildren())
    source_file = str(stage.GetRootLayer().realPath or stage.GetRootLayer().identifier)

    if not is_direct_gprim and not has_children:
        domain = ek.GeoDomain(source_path=source_file, source_format="usd")
        asset = Asset.from_geo_domain(
            domain,
            source_uri=f"{source_file}#{shell_prim.GetPath()}",
            source_format="usd",
        )
        return shell_prim.GetName(), asset, root_xform, shell_components

    anonymous, view_to_material_name = _build_entity_anonymous_stage(
        stage,
        source_layer,
        shell_prim,
        is_direct_gprim=is_direct_gprim,
    )
    domain = ek.usd.load_geo_domain_from_stage(
        anonymous,
        device=device,
        load_cameras=True,
    )
    _materialize_standalone_xforms(anonymous, domain)
    domain.source_path = source_file
    for view in domain.views:
        if view.material_id is not None:
            explicit_name = view_to_material_name.get(view.path)
            if explicit_name:
                domain.get_material(view.material_id).metadata["lambda_asset_name"] = explicit_name
        for subset in view.material_subsets:
            if subset.material_id is None:
                continue
            subset_path = view.path.rstrip("/") + "/" + subset.name
            explicit_name = view_to_material_name.get(subset_path)
            if explicit_name:
                domain.get_material(subset.material_id).metadata["lambda_asset_name"] = explicit_name

    asset = Asset.from_geo_domain(
        domain,
        source_uri=f"{source_file}#{shell_prim.GetPath()}",
        source_format="usd",
    )
    return shell_prim.GetName(), asset, root_xform, shell_components


def _load_unbound_materials(
    stage: Usd.Stage,
    source_layer: Sdf.Layer,
    scene: Scene,
    *,
    device: str,
) -> None:
    library_scope = stage.GetPrimAtPath("/root/Looks/Library")
    if not library_scope:
        return
    for prim in library_scope.GetChildren():
        if not prim.IsA(UsdShade.Material):
            continue
        anonymous = Usd.Stage.CreateInMemory("unbound_material.usda", stage.GetPathResolverContext())
        layer = anonymous.GetRootLayer()
        mat_path = prim.GetPath()
        with Sdf.ChangeBlock():
            Sdf.CreatePrimInLayer(layer, mat_path.GetParentPath())
            if not Sdf.CopySpec(source_layer, mat_path, layer, mat_path):
                continue
        mesh = UsdGeom.Mesh.Define(anonymous, "/_MaterialProbe")
        mesh.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
            UsdShade.Material(anonymous.GetPrimAtPath(mat_path)),
        )
        with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
            UsdUtils.ModifyAssetPaths(
                layer,
                lambda asset_path: Sdf.ComputeAssetPathRelativeToLayer(source_layer, asset_path),
            )
        probe_domain = ek.usd.load_geo_domain_from_stage(
            anonymous,
            device=device,
            load_cameras=False,
        )
        if probe_domain.num_materials() == 0:
            continue
        description = clone_material_description(probe_domain.get_material(0))
        explicit = prim.GetCustomDataByKey("lambda_asset_name")
        mat_name = explicit if isinstance(explicit, str) and explicit.strip() else prim.GetName()
        scene.create_material(description, name=mat_name)


def _read_light_range(
    prim: Usd.Prim,
) -> float:
    if not prim.HasAttribute("lambda:range"):
        return 0.0
    raw = prim.GetAttribute("lambda:range").Get()
    return 0.0 if raw is None else float(raw)


def _read_dome_light_attrs(
    prim: Usd.Prim,
) -> tuple[str | None, str, tuple[float, float, float, float]]:
    dome = UsdLux.DomeLight(prim)
    tex_val = dome.GetTextureFileAttr().Get()
    tex_path = ""
    if tex_val is not None:
        tex_path = str(getattr(tex_val, "resolvedPath", "") or getattr(tex_val, "path", "") or "")
    texture = tex_path if tex_path else None
    pole_axis = "Y"
    if prim.HasAttribute("lambda:poleAxis"):
        raw_axis = prim.GetAttribute("lambda:poleAxis").Get()
        if raw_axis is not None and str(raw_axis):
            pole_axis = str(raw_axis)
    rotation = (0.0, 0.0, 0.0, 1.0)
    if prim.HasAttribute("lambda:rotation"):
        raw_rot = prim.GetAttribute("lambda:rotation").Get()
        if raw_rot is not None:
            rotation = (float(raw_rot[0]), float(raw_rot[1]), float(raw_rot[2]), float(raw_rot[3]))
    return texture, pole_axis, rotation


def _build_light_from_prim(
    prim: Usd.Prim,
    pos: tuple[float, float, float],
    forward: tuple[float, float, float],
    tangent: tuple[float, float, float],
    common: dict[str, Any],
    light_range: float,
) -> Any:
    if prim.IsA(UsdLux.RectLight):
        rect = UsdLux.RectLight(prim)
        return RectLight(
            center=pos,
            size=(float(rect.GetWidthAttr().Get() or 1.0), float(rect.GetHeightAttr().Get() or 1.0)),
            dir=forward,
            area_tangent=tangent,
            range=light_range,
            **common,
        )
    if prim.IsA(UsdLux.SphereLight):
        sphere = UsdLux.SphereLight(prim)
        if bool(sphere.GetTreatAsPointAttr().Get() or False):
            return PointLight(pos=pos, range=light_range, **common)
        radius = float(sphere.GetRadiusAttr().Get() or 0.5)
        return SphereLight(center=pos, radius=radius, range=light_range, **common)
    if prim.IsA(UsdLux.DiskLight):
        disk = UsdLux.DiskLight(prim)
        return DiskLight(
            center=pos,
            radius=float(disk.GetRadiusAttr().Get() or 0.5),
            dir=forward,
            range=light_range,
            **common,
        )
    if prim.IsA(UsdLux.DistantLight):
        distant = UsdLux.DistantLight(prim)
        return DirectionalLight(
            dir=forward,
            angle=float(distant.GetAngleAttr().Get() or 0.0),
            **common,
        )
    if prim.IsA(UsdLux.DomeLight):
        texture, pole_axis, rotation = _read_dome_light_attrs(prim)
        return DomeLight(
            texture=texture,
            pole_axis=pole_axis,
            rotation=rotation,
            **common,
        )
    raise NotImplementedError(f"unsupported saved light type: {prim.GetTypeName()}")


def _read_saved_lights(
    stage: Usd.Stage,
    scene: Scene,
) -> None:
    root = stage.GetPrimAtPath("/root/lights")
    if not root:
        return
    if not root.IsA(UsdGeom.Scope):
        raise ValueError("/root/lights must be a Scope")
    xform_cache = UsdGeom.XformCache()
    for prim in root.GetChildren():
        usd_light = UsdLux.LightAPI(prim)
        world = xform_cache.GetLocalToWorldTransform(prim)
        pos_vec = world.ExtractTranslation()
        pos = (float(pos_vec[0]), float(pos_vec[1]), float(pos_vec[2]))
        forward = (-float(world[2][0]), -float(world[2][1]), -float(world[2][2]))
        tangent = (float(world[0][0]), float(world[0][1]), float(world[0][2]))
        raw_color = usd_light.GetColorAttr().Get()
        color = (
            (1.0, 1.0, 1.0)
            if raw_color is None
            else (float(raw_color[0]), float(raw_color[1]), float(raw_color[2]))
        )
        intensity_attr = usd_light.GetIntensityAttr().Get()
        intensity = 1.0 if intensity_attr is None else float(intensity_attr)
        enable_temp = bool(usd_light.GetEnableColorTemperatureAttr().Get() or False)
        temp_attr = usd_light.GetColorTemperatureAttr().Get()
        color_temp = 6500.0 if temp_attr is None else float(temp_attr)
        cast_shadow = bool(UsdLux.ShadowAPI(prim).GetShadowEnableAttr().Get() or False)
        enable = UsdGeom.Imageable(prim).GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible
        common = {
            "enable": enable,
            "castShadow": cast_shadow,
            "color": color,
            "intensity": intensity,
            "color_temperature": color_temp,
            "enable_color_temperature": enable_temp,
        }
        light_obj = _build_light_from_prim(
            prim,
            pos,
            forward,
            tangent,
            common,
            _read_light_range(prim),
        )
        light_entity = scene.add_light(light_obj, name=prim.GetName())
        light_components = _read_prim_components(prim)
        if light_components is not None:
            restore_components_from_payload(scene, light_components, entity=light_entity)


def load_scene_usd(
    scene_cls: type[Scene],
    path: str | Path,
    *,
    device: str = "cpu",
) -> Scene:
    """Load entities, transforms, materials, and lights from a canonical ``/root/obj`` USD stage."""
    input_path = Path(path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    stage = Usd.Stage.Open(str(input_path))
    if stage is None:
        raise ValueError(f"failed to open USD Scene: {input_path}")
    root = stage.GetPrimAtPath("/root")
    namespace = stage.GetPrimAtPath("/root/obj")
    if not root or not root.IsA(UsdGeom.Xform) or not namespace or not namespace.IsA(UsdGeom.Scope):
        raise ValueError("Scene USD requires Xform /root and Scope /root/obj")
    prims = list(namespace.GetChildren())
    if any(not UsdGeom.Xformable(prim) for prim in prims):
        raise ValueError("Entity roots under /root/obj must be Xformable")

    source_layer = _scene_import_source_layer(stage)
    scene = scene_cls()
    root_components = _read_prim_components(root)
    if root_components is not None:
        restore_components_from_payload(scene, root_components)
    for prim in prims:
        entity_name, asset, root_xform, shell_components = _load_entity_from_shell(
            stage,
            source_layer,
            prim,
            device=device,
        )
        entity = scene.add_visual(asset, name=entity_name, load_cameras=True)
        entity._set_root_xform_direct(root_xform)
        if shell_components is not None:
            restore_components_from_payload(scene, shell_components, entity=entity)

    _load_unbound_materials(stage, source_layer, scene, device=device)
    _read_saved_lights(stage, scene)
    resolve_entity_paths(scene)
    return scene
