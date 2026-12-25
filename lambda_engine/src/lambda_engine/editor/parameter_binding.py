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

"""Direct ParameterPanel bindings for lambdasim Entity and MaterialAsset."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import inspect
import math
from math import isfinite
from pathlib import Path
from typing import Any

import ektro as ek
from lambdasim.assets.usd.material_projection import (
    material_parameter_is_connected,
    material_parameter_value,
    resolve_material_texture,
)
from lambdasim.components import Component, get_component_type, list_component_types
from lambdasim.entities.base import Entity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.gaussian.data import GaussianDisplayConfig
from lambdasim.rendering.types import (
    DirectionalLight,
    DiskLight,
    DomeLight,
    PointLight,
    RectLight,
    SphereLight,
)
from lambdasim.scene.material_asset import MaterialAsset
from lambdasim.scene.scene import Scene

from ..ui.parameter import (
    BoolParameter,
    ColorParameter,
    EnumOption,
    EnumParameter,
    FilePathParameter,
    Float3Parameter,
    FloatParameter,
    IntParameter,
    Parameter,
    StringParameter,
    TransformParameter,
    TransformRole,
)
from ..ui.parameter_editor import (
    BoolEditor,
    ColorEditor,
    EnumEditor,
    FilePathEditor,
    Float3Editor,
    FloatEditor,
    IntEditor,
    ParameterEditor,
    StringEditor,
    TransformEditor,
)
from ..ui.parameter_panel import ParameterGroup
from ..ui.viewport_renderer import GizmoSpace
from .component_adapter import (
    ComponentGroupSession,
    build_fallback_component_session,
    component_display_name,
    get_component_editor_adapter,
)
from .light_gizmo import scene_light_for_entity
from .outliner import PrimSelection
from .viewport_adapter import _entity_geo_domain

_TRANSFORM_TRANSLATE = "transform.translate"
_TRANSFORM_ROTATE = "transform.rotate"
_TRANSFORM_SCALE = "transform.scale"
_TRANSFORM_SPACE = "transform.space"
_LIGHT_PARAM_PREFIX = "light."
_GAUSSIAN_PARAM_PREFIX = "gaussian."
_MATERIAL_NAME = "material.name"
_MATERIAL_TYPE = "material.type"
_MATERIAL_PARAM_PREFIX = "material.param."
_MATERIAL_TEXTURE_PREFIX = "material.texture."
_MATERIAL_BINDING_PREFIX = "material.binding."
_UNBOUND_OPTION_VALUE = "__none__"

_MATERIAL_SUPPORTED_TYPES = {
    "float",
    "double",
    "half",
    "int",
    "bool",
    "string",
    "token",
    "asset",
    "float3",
    "point3f",
    "vector3f",
    "normal3f",
    "double3",
    "point3d",
    "vector3d",
    "normal3d",
    "color3f",
    "color4f",
}


@dataclass(frozen=True, slots=True)
class MaterialSelection:
    """Selection value object for editing one MaterialAsset directly in ParameterPanel."""

    prim_path: str
    asset: MaterialAsset

    def __post_init__(self) -> None:
        if not isinstance(self.prim_path, str) or not self.prim_path:
            raise ValueError("MaterialSelection.prim_path must not be empty")
        if not isinstance(self.asset, MaterialAsset):
            raise TypeError("MaterialSelection.asset must be a MaterialAsset")

    @property
    def canonical_path(self) -> str:
        return f"/root/Looks/{self.asset.name}"


def _euler_from_rotation_mat44(xform: ek.mat44) -> ek.vec3:
    """Extract world XYZ Euler degrees matching ek.math.transform_from_euler."""
    r00 = float(xform[0, 0])
    r01 = float(xform[0, 1])
    r10 = float(xform[1, 0])
    r11 = float(xform[1, 1])
    r20 = float(xform[2, 0])
    r21 = float(xform[2, 1])
    r22 = float(xform[2, 2])
    pitch_sine = max(-1.0, min(1.0, -r20))
    pitch = ek.math.asin(pitch_sine)
    if abs(ek.math.cos(pitch)) > 1.0e-7:
        roll = ek.math.atan2(r21, r22)
        yaw = ek.math.atan2(r10, r00)
    else:
        roll = 0.0
        yaw = ek.math.atan2(-r01, r11)
    return ek.vec3(
        ek.math.degrees(roll),
        ek.math.degrees(pitch),
        ek.math.degrees(yaw),
    )


def decompose_world_trs(
    xform: ek.mat44,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Decompose an affine ek.mat44 into (translate, euler_degrees, scale) via ektro math."""
    translate, rotation, scale = ek.math.transform_decompose(xform)
    rot_mat = ek.math.transform_compose(ek.vec3(0.0, 0.0, 0.0), rotation, ek.vec3(1.0, 1.0, 1.0))
    euler = _euler_from_rotation_mat44(rot_mat)
    return (
        (float(translate[0]), float(translate[1]), float(translate[2])),
        (float(euler[0]), float(euler[1]), float(euler[2])),
        (float(scale[0]), float(scale[1]), float(scale[2])),
    )


def compose_world_trs(
    translate: tuple[float, float, float],
    euler_degrees: tuple[float, float, float],
    scale: tuple[float, float, float],
) -> ek.mat44:
    """Compose (translate, euler_degrees, scale) into an ek.mat44 via ektro math."""
    t_vec = ek.vec3(float(translate[0]), float(translate[1]), float(translate[2]))
    e_vec = ek.vec3(float(euler_degrees[0]), float(euler_degrees[1]), float(euler_degrees[2]))
    s_vec = ek.vec3(float(scale[0]), float(scale[1]), float(scale[2]))
    rt = ek.math.transform_from_euler(t_vec, e_vec)
    _, rotation, _ = ek.math.transform_decompose(rt)
    return ek.math.transform_compose(t_vec, rotation, s_vec)


@dataclass(frozen=True, slots=True)
class ComponentAddEntry:
    """Candidate component entry displayed in the ParameterPanel Add Component picker."""

    type_id: str
    """Registered USD component type identifier."""

    display_name: str
    """Human-readable label shown in the picker list."""

    reason: str | None
    """None when addable on the current selection, or the rejection reason text."""


@dataclass(frozen=True, slots=True)
class MaterialSlotRow:
    """One editable material slot row for a selected Mesh view or GeomSubset."""

    view_id: int
    """GeoView index within the selected Entity GeoDomain."""

    subset_name: str | None
    """GeomSubset name for face-level bindings, or None for whole-view default binding."""

    asset: MaterialAsset | None
    """Currently bound shared MaterialAsset, or None when the slot is unbound."""

    def __post_init__(self) -> None:
        if isinstance(self.view_id, bool) or not isinstance(self.view_id, int) or self.view_id < 0:
            raise ValueError("MaterialSlotRow.view_id must be a non-negative integer")
        if self.subset_name is not None:
            if not isinstance(self.subset_name, str):
                raise TypeError("MaterialSlotRow.subset_name must be a string or None")
            if not self.subset_name or self.subset_name != self.subset_name.strip():
                raise ValueError(
                    "MaterialSlotRow.subset_name must be a non-empty string without outer whitespace",
                )
        if self.asset is not None and not isinstance(self.asset, MaterialAsset):
            raise TypeError("MaterialSlotRow.asset must be a MaterialAsset or None")


def _collect_view_material_slot_rows(
    domain: ek.GeoDomain,
    view_id: int,
    assets_by_desc_id: dict[int, MaterialAsset],
) -> list[MaterialSlotRow]:
    view = domain.get_view(view_id)
    default_asset = (
        None
        if view.material_id is None
        else assets_by_desc_id[id(domain.get_material(view.material_id))]
    )
    if not view.material_subsets:
        return [MaterialSlotRow(view_id=view_id, subset_name=None, asset=default_asset)]

    rows: list[MaterialSlotRow] = []
    primitive_count = domain.get_view_handle(view_id).num_primitives()
    covered_faces = sum(len(subset.primitive_indices) for subset in view.material_subsets)
    if default_asset is not None or covered_faces < primitive_count:
        rows.append(MaterialSlotRow(view_id=view_id, subset_name=None, asset=default_asset))
    for subset in view.material_subsets:
        subset_asset = (
            None
            if subset.material_id is None
            else assets_by_desc_id[id(domain.get_material(subset.material_id))]
        )
        rows.append(
            MaterialSlotRow(
                view_id=view_id,
                subset_name=subset.name,
                asset=subset_asset,
            ),
        )
    return rows


def _supports_zero_arg_init(component_type: type[Component]) -> bool:
    try:
        signature = inspect.signature(component_type)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if param.default is inspect.Parameter.empty:
            return False
    return True


class SceneParameterBinding:
    """Bind PrimSelection and MaterialSelection to lambdasim Entity, Component, and MaterialAsset."""

    def __init__(
        self,
        scene: Scene | None = None,
        *,
        on_transform_changed: Callable[[Entity, int | None], None] | None = None,
        on_transform_space_changed: Callable[[Entity, int | None, GizmoSpace], None] | None = None,
        on_material_changed: Callable[[MaterialAsset], None] | None = None,
        on_material_binding_changed: Callable[[Entity, int | None], None] | None = None,
        on_component_changed: Callable[[Entity | None, int | None], None] | None = None,
        on_light_changed: Callable[[Entity], None] | None = None,
        on_gaussian_display_changed: Callable[[ParticleEntity], None] | None = None,
    ) -> None:
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("scene must be a lambdasim Scene or None")
        if on_transform_space_changed is not None and not callable(on_transform_space_changed):
            raise TypeError("on_transform_space_changed must be callable or None")
        if on_material_binding_changed is not None and not callable(on_material_binding_changed):
            raise TypeError("on_material_binding_changed must be callable or None")
        if on_component_changed is not None and not callable(on_component_changed):
            raise TypeError("on_component_changed must be callable or None")
        if on_light_changed is not None and not callable(on_light_changed):
            raise TypeError("on_light_changed must be callable or None")
        if on_gaussian_display_changed is not None and not callable(on_gaussian_display_changed):
            raise TypeError("on_gaussian_display_changed must be callable or None")
        self._scene: Scene | None = scene
        self._on_transform_changed = on_transform_changed
        self._on_transform_space_changed = on_transform_space_changed
        self._on_material_changed = on_material_changed
        self._on_material_binding_changed = on_material_binding_changed
        self._on_component_changed = on_component_changed
        self._on_light_changed = on_light_changed
        self._on_gaussian_display_changed = on_gaussian_display_changed
        self._active_selection: PrimSelection | MaterialSelection | None = None
        self._active_editors: dict[str, ParameterEditor] = {}
        self._transform_spaces: dict[tuple[int, int | None], GizmoSpace] = {}
        self._slot_row_editors: dict[str, MaterialSlotRow] = {}
        self._slot_option_assets: dict[str, dict[str, MaterialAsset | None]] = {}
        self._material_groups: list[tuple[str, MaterialAsset]] = []
        self._parameter_to_material: dict[str, tuple[str, MaterialAsset]] = {}
        self._component_sessions: list[ComponentGroupSession] = []
        self._parameter_to_session: dict[str, ComponentGroupSession] = {}
        self._committing_component = False

    @property
    def scene(self) -> Scene | None:
        return self._scene

    def _reset_active_state(self) -> None:
        self._close_component_sessions()
        self._active_editors.clear()
        self._slot_row_editors.clear()
        self._slot_option_assets.clear()
        self._material_groups.clear()
        self._parameter_to_material.clear()

    def set_scene(self, scene: Scene | None) -> None:
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("scene must be a lambdasim Scene or None")
        self._reset_active_state()
        self._transform_spaces.clear()
        self._scene = scene
        self._active_selection = None

    def gizmo_space_for(
        self,
        entity: Entity,
        xform_node_id: int | None = None,
    ) -> GizmoSpace:
        """Return the stored editor-only Gizmo Space preference for one Entity or node."""
        self._require_entity(entity)
        return self._transform_spaces.get((id(entity), xform_node_id), "world")

    def set_gizmo_space(
        self,
        entity: Entity,
        xform_node_id: int | None,
        space: GizmoSpace,
    ) -> bool:
        """Update the editor-only Gizmo Space preference; return True only when changed."""
        self._require_entity(entity)
        if space not in ("world", "local"):
            raise ValueError(f"unsupported Gizmo space: {space!r}")
        key = (id(entity), xform_node_id)
        previous = self._transform_spaces.get(key, "world")
        if previous == space:
            return False
        self._transform_spaces[key] = space
        return True

    def clear_selection(self) -> None:
        self._reset_active_state()
        self._active_selection = None

    def material_slot_rows(
        self,
        selection: PrimSelection,
    ) -> tuple[MaterialSlotRow, ...]:
        """Enumerate editable MaterialSlotRow items for the selected Mesh node without COW."""
        if not isinstance(selection, PrimSelection):
            raise TypeError("selection must be a PrimSelection")
        self._require_selection_target(selection)
        if selection.entity is None or self._scene is None or not selection.view_ids:
            return ()
        domain = _entity_geo_domain(selection.entity)
        if domain is None:
            return ()
        assets_by_desc_id = {id(asset.description): asset for asset in self._scene.material_assets}
        rows: list[MaterialSlotRow] = []
        for view_id in selection.view_ids:
            if 0 <= view_id < domain.num_geo_views():
                rows.extend(_collect_view_material_slot_rows(domain, view_id, assets_by_desc_id))
        return tuple(rows)

    def build(
        self,
        selection: PrimSelection | MaterialSelection,
    ) -> tuple[ParameterGroup, ...]:
        self._reset_active_state()
        self._active_selection = selection

        if isinstance(selection, MaterialSelection):
            self._require_material_asset(selection.asset)
            group = self._build_material_group(
                selection.asset,
                group_name="material",
                label="Material",
                prefix="material",
                collapsible=False,
            )
            return (group,)

        if not isinstance(selection, PrimSelection):
            raise TypeError("selection must be a PrimSelection or MaterialSelection")
        self._require_selection_target(selection)
        if selection.entity is None:
            return tuple(self._build_component_groups(selection))
        if selection.node_kind == "light":
            groups: list[ParameterGroup] = [self._build_light_group(selection)]
            groups.extend(self._build_component_groups(selection))
            return tuple(groups)
        groups = [self._build_transform_group(selection)]
        if (
            isinstance(selection.entity, ParticleEntity)
            and selection.xform_node_id is None
            and selection.entity.render_mode == "gaussian"
            and selection.entity.splat_data is not None
        ):
            groups.append(self._build_gaussian_group(selection.entity))
        slot_rows = self.material_slot_rows(selection)
        if slot_rows:
            groups.append(self._build_material_bindings_group(selection, slot_rows))
            groups.extend(self._build_inline_material_groups(slot_rows))
        groups.extend(self._build_component_groups(selection))
        return tuple(groups)

    def component_add_entries(
        self,
        selection: PrimSelection,
        query: str = "",
    ) -> tuple[ComponentAddEntry, ...]:
        """Enumerate registered component types filtered by query with per-node availability."""
        if not isinstance(selection, PrimSelection):
            raise TypeError("selection must be a PrimSelection")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        self._require_selection_target(selection)

        needle = query.strip().casefold()
        candidates: list[tuple[str, type[Component]]] = [
            (component_display_name(comp_cls), comp_cls)
            for comp_cls in list_component_types()
        ]
        candidates.sort(key=lambda item: (item[0].casefold(), item[1].type_id))

        entries: list[ComponentAddEntry] = []
        for display_name, comp_cls in candidates:
            if needle and needle not in display_name.casefold() and needle not in comp_cls.type_id.casefold():
                continue
            reason = self.component_add_reason(comp_cls.type_id, selection)
            entries.append(
                ComponentAddEntry(
                    type_id=comp_cls.type_id,
                    display_name=display_name,
                    reason=reason,
                ),
            )
        return tuple(entries)

    def _is_scene_readonly(self) -> bool:
        return self._scene is not None and bool(self._scene.finalized)

    def component_add_reason(
        self,
        type_id: str,
        selection: PrimSelection,
    ) -> str | None:
        """Return None if type_id can be added to selection, or a rejection reason string."""
        if not isinstance(type_id, str):
            raise TypeError("type_id must be a string")
        if not isinstance(selection, PrimSelection):
            raise TypeError("selection must be a PrimSelection")
        self._require_selection_target(selection)
        assert self._scene is not None
        if self._is_scene_readonly():
            return "仿真已 finalize，运行态禁止编辑"

        comp_cls = get_component_type(type_id)
        if comp_cls is None:
            return f"未注册组件: {type_id}"

        if selection.entity is None:
            target_kind = "scene"
        elif selection.xform_node_id is None:
            target_kind = "entity"
        else:
            target_kind = "node"
        if target_kind not in comp_cls.allowed_targets:
            allowed = ", ".join(comp_cls.allowed_targets)
            return f"仅支持 {allowed} 节点"

        existing = self._scene.get_components(
            entity=selection.entity,
            xform_node_id=selection.xform_node_id,
            component_type=comp_cls,
        )
        if not comp_cls.allow_multiple and existing:
            return "当前节点已添加"

        adapter = get_component_editor_adapter(comp_cls)
        if adapter is not None:
            return adapter.add_reason(
                self._scene,
                selection.entity,
                selection.xform_node_id,
            )
        if not _supports_zero_arg_init(comp_cls):
            return "缺少编辑器适配器"
        return None

    def add_component(
        self,
        type_id: str,
        selection: PrimSelection,
    ) -> Component:
        """Construct and attach one registered component to the selected node."""
        if not isinstance(type_id, str):
            raise TypeError("type_id must be a string")
        if not isinstance(selection, PrimSelection):
            raise TypeError("selection must be a PrimSelection")
        self._require_selection_target(selection)
        assert self._scene is not None
        if self._is_scene_readonly():
            raise RuntimeError("cannot add component when Scene is finalized")

        reason = self.component_add_reason(type_id, selection)
        if reason is not None:
            raise ValueError(reason)
        comp_cls = get_component_type(type_id)
        assert comp_cls is not None

        adapter = get_component_editor_adapter(comp_cls)
        if adapter is not None:
            comp = adapter.create_component(
                self._scene,
                selection.entity,
                selection.xform_node_id,
            )
        else:
            comp = comp_cls()
        return self._scene.add_component(
            comp,
            entity=selection.entity,
            xform_node_id=selection.xform_node_id,
        )

    def remove_component(
        self,
        component: Component,
    ) -> None:
        """Detach and remove an attached component from the active Scene."""
        if not isinstance(component, Component):
            raise TypeError("component must be a Component instance")
        if self._scene is None:
            raise ValueError("SceneParameterBinding has no active Scene")
        if self._is_scene_readonly():
            raise RuntimeError("cannot remove component when Scene is finalized")
        self._scene.remove_component(component)

    def commit(
        self,
        selection: PrimSelection | MaterialSelection,
        parameter: Parameter,
        value: object,
    ) -> None:
        if not isinstance(parameter, Parameter):
            raise TypeError("parameter must be a Parameter")
        name = parameter.name

        session = self._parameter_to_session.get(name)
        if session is not None:
            if self._is_scene_readonly():
                raise RuntimeError("cannot edit component parameters when Scene is finalized")
            if not isinstance(selection, PrimSelection):
                raise TypeError("component parameters require PrimSelection")
            self._require_selection_target(selection)
            if session.component.scene is not self._scene:
                raise RuntimeError("component session is no longer attached to this Scene")
            self._committing_component = True
            try:
                session.commit(parameter, value)
            finally:
                self._committing_component = False
            if self._on_component_changed is not None:
                self._on_component_changed(selection.entity, selection.xform_node_id)
            return

        if name == _TRANSFORM_SPACE:
            self._commit_transform_space(selection, parameter, value)
            return

        if name.startswith(_LIGHT_PARAM_PREFIX):
            self._commit_light_parameter(selection, parameter, value)
            return

        if name.startswith(_GAUSSIAN_PARAM_PREFIX):
            self._commit_gaussian_parameter(selection, parameter, value)
            return

        if name in {_TRANSFORM_TRANSLATE, _TRANSFORM_ROTATE, _TRANSFORM_SCALE}:
            if self._is_scene_readonly():
                raise RuntimeError("cannot edit transform when Scene is finalized")
            self._commit_transform_trs(selection, parameter, value)
            return

        if name in self._slot_row_editors:
            self._commit_material_binding(selection, parameter, value)
            return

        material_entry = self._parameter_to_material.get(name)
        if material_entry is None:
            raise KeyError(f"unsupported parameter: {name!r}")
        prefix, asset = material_entry
        self._require_material_asset(asset)
        self._commit_material_parameter(selection, prefix, asset, parameter, value)

    def _commit_transform_space(
        self,
        selection: PrimSelection | MaterialSelection,
        parameter: Parameter,
        value: object,
    ) -> None:
        if not isinstance(selection, PrimSelection):
            raise TypeError("transform parameters require PrimSelection")
        if selection.entity is None:
            raise ValueError("scene root has no transform")
        normalized_space = str(parameter._normalize_value(value))
        changed = self.set_gizmo_space(
            selection.entity,
            selection.xform_node_id,
            normalized_space,  # type: ignore[arg-type]
        )
        if changed and self._on_transform_space_changed is not None:
            self._on_transform_space_changed(
                selection.entity,
                selection.xform_node_id,
                normalized_space,  # type: ignore[arg-type]
            )

    def _commit_transform_trs(
        self,
        selection: PrimSelection | MaterialSelection,
        parameter: Parameter,
        value: object,
    ) -> None:
        if not isinstance(selection, PrimSelection):
            raise TypeError("transform parameters require PrimSelection")
        if selection.entity is None:
            raise ValueError("scene root has no transform")
        self._require_entity(selection.entity)
        current = selection.entity.get_world_xform(
            xform_node_id=selection.xform_node_id,
        )
        translate, euler, scale = decompose_world_trs(current)
        normalized = parameter._normalize_value(value)
        if parameter.name == _TRANSFORM_TRANSLATE:
            translate = normalized  # type: ignore[assignment]
        elif parameter.name == _TRANSFORM_ROTATE:
            euler = normalized  # type: ignore[assignment]
        else:
            if any(abs(float(axis)) <= 1.0e-8 for axis in normalized):  # type: ignore[union-attr]
                raise ValueError("scale components must be non-zero")
            scale = normalized  # type: ignore[assignment]
        next_world = compose_world_trs(translate, euler, scale)
        selection.entity.set_world_xform(
            next_world,
            xform_node_id=selection.xform_node_id,
        )
        if self._on_transform_changed is not None:
            self._on_transform_changed(selection.entity, selection.xform_node_id)

    def _commit_material_binding(
        self,
        selection: PrimSelection | MaterialSelection,
        parameter: Parameter,
        value: object,
    ) -> None:
        if not isinstance(selection, PrimSelection):
            raise TypeError("material binding parameters require PrimSelection")
        if selection.entity is None:
            raise ValueError("scene root has no material bindings")
        self._require_entity(selection.entity)
        assert self._scene is not None
        name = parameter.name
        row = self._slot_row_editors[name]
        option_key = str(parameter._normalize_value(value))
        target_asset = self._slot_option_assets[name][option_key]
        if target_asset is None:
            self._scene.unbind_material(
                selection.entity,
                row.view_id,
                subset_name=row.subset_name,
            )
        else:
            self._scene.assign_material(
                target_asset,
                selection.entity,
                row.view_id,
                subset_name=row.subset_name,
            )
        if self._on_material_binding_changed is not None:
            self._on_material_binding_changed(selection.entity, selection.xform_node_id)

    def _commit_material_parameter(
        self,
        selection: PrimSelection | MaterialSelection,
        prefix: str,
        asset: MaterialAsset,
        parameter: Parameter,
        value: object,
    ) -> None:
        name = parameter.name
        if name == f"{prefix}.name":
            asset.rename(str(parameter._normalize_value(value)))
            if self._on_material_changed is not None:
                self._on_material_changed(asset)
            if (
                isinstance(selection, PrimSelection)
                and selection.entity is not None
                and self._on_material_binding_changed is not None
            ):
                self._on_material_binding_changed(selection.entity, selection.xform_node_id)
            return

        tex_prefix = f"{prefix}.texture."
        if name.startswith(tex_prefix):
            param_name = name[len(tex_prefix) :]
            texture_path = str(parameter._normalize_value(value)).strip()
            if not texture_path:
                raise ValueError("texture path must be a non-empty local file path")
            asset.set_texture(param_name, path=texture_path)
            if self._on_material_changed is not None:
                self._on_material_changed(asset)
            return

        param_prefix = f"{prefix}.param."
        if name.startswith(param_prefix):
            param_name = name[len(param_prefix) :]
            description = asset.description
            if material_parameter_is_connected(description, param_name):
                raise PermissionError(f"material parameter is texture-driven: {param_name!r}")
            spec = description.get_parameter(param_name)
            if spec is None:
                raise KeyError(f"unknown material parameter: {param_name!r}")
            normalized = parameter._normalize_value(value)
            if isinstance(normalized, tuple):
                normalized = tuple(float(item) for item in normalized)
            asset.set_parameter(
                param_name,
                type_name=spec.type_name,
                value=normalized,
                metadata=spec.metadata,
            )
            if self._on_material_changed is not None:
                self._on_material_changed(asset)
            return

        raise KeyError(f"unsupported parameter: {name!r}")

    def sync(
        self,
        selection: PrimSelection | MaterialSelection | None = None,
        editors: tuple[ParameterEditor, ...] | None = None,
    ) -> None:
        target = self._active_selection if selection is None else selection
        if target is None:
            return
        editor_map = (
            self._active_editors
            if editors is None
            else {editor.parameter.name: editor for editor in editors}
        )
        if isinstance(target, PrimSelection):
            groups = self._sync_prim_selection(target, editor_map, editors is not None)
        elif isinstance(target, MaterialSelection):
            groups = (("material", target.asset),)
        else:
            return

        for prefix, asset in groups:
            self._sync_material_group(prefix, asset, editor_map)

    def _sync_prim_selection(
        self,
        target: PrimSelection,
        editor_map: dict[str, ParameterEditor],
        filter_editors: bool,
    ) -> tuple[tuple[str, MaterialAsset], ...]:
        if self._scene is None:
            return ()
        if target.entity is None:
            if target is self._active_selection:
                self._sync_component_sessions(editor_map if filter_editors else None)
            return ()
        if not any(e is target.entity for e in self._scene.entities):
            return ()
        if target.node_kind == "light":
            resolved = scene_light_for_entity(self._scene, target.entity)
            if resolved is not None:
                _sync_light_editors(resolved[1], editor_map)
            if target is self._active_selection:
                self._sync_component_sessions(editor_map if filter_editors else None)
            return ()
        current = target.entity.get_world_xform(xform_node_id=target.xform_node_id)
        translate, euler, scale = decompose_world_trs(current)
        space = self.gizmo_space_for(target.entity, target.xform_node_id)
        for key, val in (
            (_TRANSFORM_TRANSLATE, translate),
            (_TRANSFORM_ROTATE, euler),
            (_TRANSFORM_SCALE, scale),
            (_TRANSFORM_SPACE, space),
        ):
            editor = editor_map.get(key)
            if editor is not None:
                editor.set_value(val, notify=False)
        if target is self._active_selection:
            if (
                isinstance(target.entity, ParticleEntity)
                and target.xform_node_id is None
                and target.entity.render_mode == "gaussian"
                and target.entity.splat_data is not None
            ):
                self._sync_gaussian_editors(target.entity, editor_map)
            self._sync_component_sessions(editor_map if filter_editors else None)
            return tuple(self._material_groups)
        return self._material_groups_for_prim(target)

    def _material_groups_for_prim(
        self,
        selection: PrimSelection,
    ) -> tuple[tuple[str, MaterialAsset], ...]:
        unique_assets = self._unique_slot_assets(self.material_slot_rows(selection))
        if len(unique_assets) == 1:
            return (("material", unique_assets[0]),)
        return tuple((f"material.{index}", asset) for index, asset in enumerate(unique_assets))

    @staticmethod
    def _sync_material_group(
        prefix: str,
        asset: MaterialAsset,
        editor_map: dict[str, ParameterEditor],
    ) -> None:
        name_editor = editor_map.get(f"{prefix}.name")
        if name_editor is not None:
            name_editor.set_value(asset.name, notify=False)
        description = asset.description
        param_prefix = f"{prefix}.param."
        tex_prefix = f"{prefix}.texture."
        for param_name, spec in description.parameters.items():
            connected = material_parameter_is_connected(description, param_name)
            editor = editor_map.get(f"{param_prefix}{param_name}")
            if editor is not None:
                editor.set_editable(not connected)
                if not connected:
                    raw = _read_material_value(description, param_name, spec.type_name)
                    if raw is not None:
                        editor.set_value(raw, notify=False)
            tex_editor = editor_map.get(f"{tex_prefix}{param_name}")
            if tex_editor is not None:
                proj = resolve_material_texture(description, param_name)
                tex_editor.set_value("" if proj is None else proj.path, notify=False)

    def _close_component_sessions(self) -> None:
        for session in self._component_sessions:
            session.close()
        self._component_sessions.clear()
        self._parameter_to_session.clear()

    def _sync_component_sessions(
        self,
        editor_filter: dict[str, ParameterEditor] | None,
    ) -> None:
        for session in tuple(self._component_sessions):
            if session.component.scene is not self._scene:
                continue
            if editor_filter is not None and not any(
                editor.parameter.name in editor_filter for editor in session.group.editors
            ):
                continue
            session.sync()

    def _build_component_groups(
        self,
        selection: PrimSelection,
    ) -> list[ParameterGroup]:
        assert self._scene is not None
        components = self._scene.get_components(
            entity=selection.entity,
            xform_node_id=selection.xform_node_id,
        )
        type_totals: dict[type[Component], int] = {}
        for comp in components:
            comp_type = type(comp)
            type_totals[comp_type] = type_totals.get(comp_type, 0) + 1

        readonly = self._is_scene_readonly()
        type_seen: dict[type[Component], int] = {}
        groups: list[ParameterGroup] = []
        for index, comp in enumerate(components):
            comp_type = type(comp)
            ordinal = type_seen.get(comp_type, 0) + 1
            type_seen[comp_type] = ordinal
            group_name = f"component_{index}"
            adapter = get_component_editor_adapter(comp_type)

            def on_remove(target_comp: Component = comp) -> None:
                self.remove_component(target_comp)

            remove_cb = None if readonly else on_remove
            if adapter is not None:
                session = adapter.create_session(
                    comp,
                    group_name=group_name,
                    on_remove=remove_cb,
                )
            else:
                session = build_fallback_component_session(
                    comp,
                    group_name=group_name,
                    on_remove=remove_cb,
                )
            if type_totals[comp_type] > 1:
                session = replace(
                    session,
                    group=replace(session.group, label=f"{session.group.label} #{ordinal}"),
                )
            self._component_sessions.append(session)
            for editor in session.group.editors:
                if readonly:
                    editor.parameter.set_editable(False)
                self._active_editors[editor.parameter.name] = editor
                self._parameter_to_session[editor.parameter.name] = session
            groups.append(session.group)
        return groups

    def _commit_light_parameter(
        self,
        selection: PrimSelection | MaterialSelection,
        parameter: Parameter,
        value: object,
    ) -> None:
        if not isinstance(selection, PrimSelection) or selection.node_kind != "light":
            raise TypeError("light parameters require a light PrimSelection")
        if selection.entity is None or self._scene is None:
            raise ValueError("light parameter commit requires an active Scene and light Entity")
        self._require_entity(selection.entity)
        resolved = scene_light_for_entity(self._scene, selection.entity)
        if resolved is None:
            raise KeyError(f"light Entity is not backed by Scene.lights: {selection.entity.name!r}")
        light_index, current_light = resolved
        field_name = parameter.name[len(_LIGHT_PARAM_PREFIX) :]
        normalized = parameter._normalize_value(value)
        next_light = _apply_light_field_update(current_light, field_name, normalized)
        self._scene.update_light(light_index, next_light)
        _sync_light_editors(next_light, self._active_editors)
        if self._on_light_changed is not None:
            self._on_light_changed(selection.entity)

    def _build_light_group(self, selection: PrimSelection) -> ParameterGroup:
        assert self._scene is not None
        assert selection.entity is not None
        resolved = scene_light_for_entity(self._scene, selection.entity)
        if resolved is None:
            raise KeyError(f"light Entity is not backed by Scene.lights: {selection.entity.name!r}")
        _, light = resolved
        editors: list[ParameterEditor] = [
            BoolEditor(BoolParameter(name="light.enable", label="Enable", value=bool(light.enable))),
            BoolEditor(
                BoolParameter(
                    name="light.cast_shadow",
                    label="Cast Shadow",
                    value=bool(light.castShadow),
                ),
            ),
            ColorEditor(
                ColorParameter(
                    name="light.color",
                    label="Color",
                    value=tuple(float(channel) for channel in light.color),
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.intensity",
                    label="Intensity",
                    value=float(light.intensity),
                    minimum=0.0,
                    step=0.5,
                ),
            ),
            BoolEditor(
                BoolParameter(
                    name="light.enable_color_temperature",
                    label="Use Color Temp",
                    value=bool(light.enable_color_temperature),
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.color_temperature",
                    label="Color Temp (K)",
                    value=float(light.color_temperature),
                    minimum=1000.0,
                    maximum=40000.0,
                    step=100.0,
                    decimals=1,
                ),
            ),
        ]
        editors.extend(_build_light_type_editors(light))
        for editor in editors:
            self._active_editors[editor.parameter.name] = editor
        return ParameterGroup(
            name="light",
            label="Light",
            secondary_label=type(light).__name__,
            editors=tuple(editors),
        )

    def _build_gaussian_group(self, entity: ParticleEntity) -> ParameterGroup:
        splat = entity.splat_data
        assert splat is not None
        display = entity.gaussian_display
        eff_sh = splat.sh_degree if display.sh_degree is None else min(display.sh_degree, splat.sh_degree)
        editors: list[ParameterEditor] = [
            StringEditor(
                StringParameter(
                    name="gaussian.info",
                    label="Splats",
                    value=f"{splat.count:,} splats · SH{splat.sh_degree}",
                    editable=False,
                ),
            ),
            BoolEditor(
                BoolParameter(
                    name="gaussian.visible",
                    label="Visible",
                    value=bool(entity.visualization.visible),
                ),
            ),
            EnumEditor(
                EnumParameter(
                    name="gaussian.display_mode",
                    label="Display Mode",
                    value=display.display_mode,
                    options=(
                        EnumOption(value="splat", label="Splat"),
                        EnumOption(value="point", label="Point Cloud"),
                    ),
                ),
            ),
            IntEditor(
                IntParameter(
                    name="gaussian.sh_degree",
                    label="SH Degree",
                    value=int(eff_sh),
                    minimum=0,
                    maximum=int(splat.sh_degree),
                    step=1,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="gaussian.scale_modifier",
                    label="Scale Modifier",
                    value=float(display.scale_modifier),
                    minimum=0.05,
                    maximum=5.0,
                    step=0.05,
                    decimals=2,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="gaussian.opacity_modifier",
                    label="Opacity Modifier",
                    value=float(display.opacity_modifier),
                    minimum=0.0,
                    maximum=2.0,
                    step=0.05,
                    decimals=2,
                ),
            ),
        ]
        for editor in editors:
            self._active_editors[editor.parameter.name] = editor
        return ParameterGroup(
            name="gaussian",
            label="Gaussian Splat",
            secondary_label=f"SH{splat.sh_degree}",
            editors=tuple(editors),
        )

    @staticmethod
    def _sync_gaussian_editors(
        entity: ParticleEntity,
        editor_map: dict[str, ParameterEditor],
    ) -> None:
        splat = entity.splat_data
        if splat is None:
            return
        display = entity.gaussian_display
        eff_sh = splat.sh_degree if display.sh_degree is None else min(display.sh_degree, splat.sh_degree)
        for key, val in (
            ("gaussian.info", f"{splat.count:,} splats · SH{splat.sh_degree}"),
            ("gaussian.visible", bool(entity.visualization.visible)),
            ("gaussian.display_mode", display.display_mode),
            ("gaussian.sh_degree", int(eff_sh)),
            ("gaussian.scale_modifier", float(display.scale_modifier)),
            ("gaussian.opacity_modifier", float(display.opacity_modifier)),
        ):
            editor = editor_map.get(key)
            if editor is not None:
                editor.set_value(val, notify=False)

    def _commit_gaussian_parameter(
        self,
        selection: PrimSelection | MaterialSelection,
        parameter: Parameter,
        value: object,
    ) -> None:
        if not isinstance(selection, PrimSelection) or not isinstance(selection.entity, ParticleEntity):
            raise TypeError("gaussian parameters require a 3DGS ParticleEntity selection")
        entity = selection.entity
        if entity.render_mode != "gaussian" or entity.splat_data is None:
            raise ValueError(f"entity {entity.name!r} is not a 3DGS ParticleEntity")
        normalized = parameter._normalize_value(value)
        name = parameter.name
        display = entity.gaussian_display
        if name == "gaussian.visible":
            entity.visualization = replace(entity.visualization, visible=bool(normalized))
        elif name == "gaussian.display_mode":
            entity.gaussian_display = replace(display, display_mode=str(normalized))  # type: ignore[arg-type]
        elif name == "gaussian.sh_degree":
            clamped = max(0, min(int(entity.splat_data.sh_degree), int(normalized)))
            entity.gaussian_display = replace(display, sh_degree=clamped)
        elif name == "gaussian.scale_modifier":
            entity.gaussian_display = replace(display, scale_modifier=float(normalized))
        elif name == "gaussian.opacity_modifier":
            entity.gaussian_display = replace(display, opacity_modifier=float(normalized))
        else:
            raise KeyError(f"unsupported gaussian parameter: {name!r}")
        if self._on_gaussian_display_changed is not None:
            self._on_gaussian_display_changed(entity)

    def _build_transform_group(self, selection: PrimSelection) -> ParameterGroup:
        assert selection.entity is not None
        editable = not self._is_scene_readonly()
        current = selection.entity.get_world_xform(xform_node_id=selection.xform_node_id)
        translate, euler, scale = decompose_world_trs(current)
        editors = (
            TransformEditor(
                TransformParameter(
                    name=_TRANSFORM_TRANSLATE,
                    label="Translate",
                    value=translate,
                    role=TransformRole.TRANSLATION,
                    editable=editable,
                ),
            ),
            TransformEditor(
                TransformParameter(
                    name=_TRANSFORM_ROTATE,
                    label="Rotate",
                    value=euler,
                    role=TransformRole.ROTATION_EULER,
                    editable=editable,
                ),
            ),
            Float3Editor(
                Float3Parameter(
                    name=_TRANSFORM_SCALE,
                    label="Scale",
                    value=scale,
                    editable=editable,
                ),
            ),
            EnumEditor(
                EnumParameter(
                    name=_TRANSFORM_SPACE,
                    label="Gizmo Space",
                    value=self.gizmo_space_for(selection.entity, selection.xform_node_id),
                    options=(
                        EnumOption("world", "World"),
                        EnumOption("local", "Local"),
                    ),
                ),
            ),
        )
        for editor in editors:
            self._active_editors[editor.parameter.name] = editor
        return ParameterGroup(
            name="transform",
            label="Transform",
            editors=editors,
        )

    @staticmethod
    def _unique_slot_assets(
        slot_rows: tuple[MaterialSlotRow, ...],
    ) -> list[MaterialAsset]:
        unique_assets: list[MaterialAsset] = []
        seen_ids: set[int] = set()
        for row in slot_rows:
            if row.asset is None or id(row.asset) in seen_ids:
                continue
            seen_ids.add(id(row.asset))
            unique_assets.append(row.asset)
        return unique_assets

    def _build_material_bindings_group(
        self,
        selection: PrimSelection,
        slot_rows: tuple[MaterialSlotRow, ...],
    ) -> ParameterGroup:
        assert self._scene is not None
        assert selection.entity is not None
        scene_assets = self._scene.material_assets
        domain = _entity_geo_domain(selection.entity)
        multi_view = len({row.view_id for row in slot_rows}) > 1
        editors: list[ParameterEditor] = []

        for index, row in enumerate(slot_rows):
            param_name = f"{_MATERIAL_BINDING_PREFIX}{index}"
            slot_label = row.subset_name or "Default"
            label = f"View {row.view_id} / {slot_label}" if multi_view else slot_label
            view_has_default = (
                domain is not None
                and 0 <= row.view_id < domain.num_geo_views()
                and domain.get_view(row.view_id).material_id is not None
            )
            allow_unbind = row.subset_name is None or not view_has_default
            options: list[EnumOption] = []
            option_map: dict[str, MaterialAsset | None] = {}
            if allow_unbind or row.asset is None:
                options.append(EnumOption(_UNBOUND_OPTION_VALUE, "<None>"))
                option_map[_UNBOUND_OPTION_VALUE] = None
            current_value = _UNBOUND_OPTION_VALUE
            for asset_index, candidate in enumerate(scene_assets):
                option_key = f"asset:{asset_index}"
                options.append(EnumOption(option_key, candidate.name))
                option_map[option_key] = candidate
                if candidate is row.asset:
                    current_value = option_key
            editor = EnumEditor(
                EnumParameter(
                    name=param_name,
                    label=label,
                    value=current_value,
                    options=tuple(options),
                ),
            )
            editors.append(editor)
            self._active_editors[param_name] = editor
            self._slot_row_editors[param_name] = row
            self._slot_option_assets[param_name] = option_map

        actions: list[tuple[str, Callable[[], None]]] = []
        target_for_new = next((item for item in slot_rows if item.asset is None), None)
        if target_for_new is None and len(slot_rows) == 1:
            target_for_new = slot_rows[0]
        if target_for_new is not None:
            def on_create_and_bind(target: MaterialSlotRow = target_for_new) -> None:
                self._create_and_assign_material(selection, target)

            actions.append(("+ New Material", on_create_and_bind))

        return ParameterGroup(
            name="material_bindings",
            label="Material Bindings",
            secondary_label=f"{len(slot_rows)} Slots" if len(slot_rows) > 1 else None,
            editors=tuple(editors),
            actions=tuple(actions),
        )

    def _build_inline_material_groups(
        self,
        slot_rows: tuple[MaterialSlotRow, ...],
    ) -> list[ParameterGroup]:
        unique_assets = self._unique_slot_assets(slot_rows)
        if not unique_assets:
            return []
        if len(unique_assets) == 1:
            return [
                self._build_material_group(
                    unique_assets[0],
                    group_name="material",
                    label="Material",
                    prefix="material",
                    collapsible=False,
                ),
            ]
        return [
            self._build_material_group(
                asset,
                group_name=f"material_{index}",
                label=f"Material · {asset.name}",
                prefix=f"material.{index}",
                collapsible=True,
            )
            for index, asset in enumerate(unique_assets)
        ]

    def _create_and_assign_material(
        self,
        selection: PrimSelection,
        target: MaterialSlotRow,
    ) -> None:
        if self._scene is None:
            raise ValueError("SceneParameterBinding has no active Scene")
        if selection.entity is None:
            raise ValueError("scene root has no material bindings")
        self._require_entity(selection.entity)
        created = self._scene.create_material()
        self._scene.assign_material(
            created,
            selection.entity,
            target.view_id,
            subset_name=target.subset_name,
        )
        if self._on_material_binding_changed is not None:
            self._on_material_binding_changed(selection.entity, selection.xform_node_id)

    def _build_material_group(
        self,
        asset: MaterialAsset,
        *,
        group_name: str,
        label: str,
        prefix: str,
        collapsible: bool,
    ) -> ParameterGroup:
        description = asset.description
        name_key = f"{prefix}.name"
        type_key = f"{prefix}.type"
        param_prefix = f"{prefix}.param."
        tex_prefix = f"{prefix}.texture."
        editors: list[ParameterEditor] = [
            StringEditor(
                StringParameter(
                    name=name_key,
                    label="Name",
                    value=asset.name,
                ),
            ),
            StringEditor(
                StringParameter(
                    name=type_key,
                    label="Type",
                    value=description.model_id or "",
                    editable=False,
                ),
            ),
        ]
        for param_name, spec in description.parameters.items():
            if spec.type_name not in _MATERIAL_SUPPORTED_TYPES:
                continue
            connected = material_parameter_is_connected(description, param_name)
            editor = _make_material_parameter_editor(
                description,
                param_name,
                spec.type_name,
                connected=connected,
                param_prefix=param_prefix,
            )
            if editor is not None:
                editors.append(editor)
            if spec.type_name in {"color3f", "float"}:
                proj = resolve_material_texture(description, param_name)
                editors.append(
                    FilePathEditor(
                        FilePathParameter(
                            name=f"{tex_prefix}{param_name}",
                            label=f"{param_name} Texture",
                            value="" if proj is None else proj.path,
                            allow_empty=True,
                        ),
                    ),
                )
        self._material_groups.append((prefix, asset))
        for editor in editors:
            self._active_editors[editor.parameter.name] = editor
            self._parameter_to_material[editor.parameter.name] = (prefix, asset)
        return ParameterGroup(
            name=group_name,
            label=label,
            secondary_label=description.model_id or "Material",
            collapsible=collapsible,
            editors=tuple(editors),
        )

    def _require_selection_target(self, selection: PrimSelection) -> None:
        if selection.entity is None:
            if self._scene is None:
                raise ValueError("SceneParameterBinding has no active Scene")
            return
        self._require_entity(selection.entity)

    def _require_entity(self, entity: Entity) -> None:
        if self._scene is None or not any(candidate is entity for candidate in self._scene.entities):
            raise ValueError("selected Entity is not registered in this Scene")

    def _require_material_asset(self, asset: MaterialAsset) -> None:
        if self._scene is None:
            raise ValueError("SceneParameterBinding has no active Scene")
        if not any(candidate is asset for candidate in self._scene.material_assets):
            raise ValueError("selected MaterialAsset is not registered in this Scene")


def _read_material_value(
    description: ek.MaterialDescription,
    name: str,
    type_name: str,
) -> object | None:
    value = material_parameter_value(description, (name,), None)
    if value is None:
        return None
    if type_name in {"float", "double", "half"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
            return 0.0
        return float(value)
    if type_name == "int":
        return int(value) if not isinstance(value, bool) else int(bool(value))
    if type_name == "bool":
        return bool(value)
    if type_name in {"string", "token", "asset"}:
        return str(value)
    if isinstance(value, (tuple, list)):
        expected = 4 if type_name == "color4f" else 3
        if len(value) == expected and all(
            not isinstance(item, bool) and isinstance(item, (int, float)) and isfinite(float(item))
            for item in value
        ):
            return tuple(float(item) for item in value)
    return None


def _make_material_parameter_editor(
    description: ek.MaterialDescription,
    name: str,
    type_name: str,
    *,
    connected: bool,
    param_prefix: str = _MATERIAL_PARAM_PREFIX,
) -> ParameterEditor | None:
    param_key = f"{param_prefix}{name}"
    raw = _read_material_value(description, name, type_name)
    editable = not connected
    if type_name in {"float", "double", "half"}:
        val = 0.0 if raw is None else float(raw)
        return FloatEditor(FloatParameter(name=param_key, label=name, value=val, editable=editable))
    if type_name == "int":
        val = 0 if raw is None else int(raw)
        return IntEditor(IntParameter(name=param_key, label=name, value=val, editable=editable))
    if type_name == "bool":
        val = False if raw is None else bool(raw)
        return BoolEditor(BoolParameter(name=param_key, label=name, value=val, editable=editable))
    if type_name in {"string", "token", "asset"}:
        val = "" if raw is None else str(raw)
        return StringEditor(StringParameter(name=param_key, label=name, value=val, editable=editable))
    if type_name == "color3f":
        val = (0.8, 0.8, 0.8) if raw is None else raw
        return ColorEditor(ColorParameter(name=param_key, label=name, value=val, editable=editable))
    if type_name == "color4f":
        val = (0.8, 0.8, 0.8, 1.0) if raw is None else raw
        return ColorEditor(
            ColorParameter(name=param_key, label=name, value=val, has_alpha=True, editable=editable),
        )
    val = (0.0, 0.0, 0.0) if raw is None else raw
    return Float3Editor(Float3Parameter(name=param_key, label=name, value=val, editable=editable))


def _normalize_nonzero_vec3(
    value: object,
    label: str,
) -> tuple[float, float, float]:
    vec = tuple(float(component) for component in value)  # type: ignore[union-attr]
    length_sq = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]
    if not isfinite(length_sq) or length_sq <= 1.0e-12:
        raise ValueError(f"{label} must be a non-zero finite vector")
    inv_len = 1.0 / math.sqrt(length_sq)
    return (vec[0] * inv_len, vec[1] * inv_len, vec[2] * inv_len)


def _orthogonal_tangent(
    tangent: tuple[float, float, float],
    normal: tuple[float, float, float],
) -> tuple[float, float, float]:
    dot_tn = tangent[0] * normal[0] + tangent[1] * normal[1] + tangent[2] * normal[2]
    projected = (
        tangent[0] - normal[0] * dot_tn,
        tangent[1] - normal[1] * dot_tn,
        tangent[2] - normal[2] * dot_tn,
    )
    length_sq = projected[0] ** 2 + projected[1] ** 2 + projected[2] ** 2
    if length_sq <= 1.0e-10:
        fallback = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
        dot_fn = fallback[0] * normal[0] + fallback[1] * normal[1] + fallback[2] * normal[2]
        projected = (
            fallback[0] - normal[0] * dot_fn,
            fallback[1] - normal[1] * dot_fn,
            fallback[2] - normal[2] * dot_fn,
        )
    return _normalize_nonzero_vec3(projected, "area_tangent")


def _quat_to_euler_degrees(quat: tuple[float, float, float, float]) -> tuple[float, float, float]:
    rot_mat = ek.math.transform_compose(
        ek.vec3(0.0, 0.0, 0.0),
        ek.quat(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
        ek.vec3(1.0, 1.0, 1.0),
    )
    euler = _euler_from_rotation_mat44(rot_mat)
    return (float(euler[0]), float(euler[1]), float(euler[2]))


def _euler_degrees_to_quat(euler: tuple[float, float, float]) -> tuple[float, float, float, float]:
    rt = ek.math.transform_from_euler(
        ek.vec3(0.0, 0.0, 0.0),
        ek.vec3(float(euler[0]), float(euler[1]), float(euler[2])),
    )
    _, rotation, _ = ek.math.transform_decompose(rt)
    return (float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3]))


def _dome_texture_display(texture: Any) -> tuple[str, bool]:
    if texture is None:
        return ("", True)
    if isinstance(texture, (str, Path)):
        return (str(texture), True)
    return ("<Array>", False)


def _build_light_type_editors(light: Any) -> list[ParameterEditor]:
    if isinstance(light, RectLight):
        return [
            Float3Editor(Float3Parameter(name="light.center", label="Center", value=light.center)),
            Float3Editor(Float3Parameter(name="light.dir", label="Direction", value=light.dir)),
            Float3Editor(
                Float3Parameter(
                    name="light.area_tangent",
                    label="Tangent",
                    value=light.area_tangent,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.width",
                    label="Width",
                    value=float(light.size[0]),
                    minimum=1.0e-3,
                    step=0.1,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.height",
                    label="Height",
                    value=float(light.size[1]),
                    minimum=1.0e-3,
                    step=0.1,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.range",
                    label="Range",
                    value=float(light.range),
                    minimum=0.0,
                    step=0.5,
                ),
            ),
        ]
    if isinstance(light, SphereLight):
        return [
            Float3Editor(Float3Parameter(name="light.center", label="Center", value=light.center)),
            FloatEditor(
                FloatParameter(
                    name="light.radius",
                    label="Radius",
                    value=float(light.radius),
                    minimum=1.0e-3,
                    step=0.05,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.range",
                    label="Range",
                    value=float(light.range),
                    minimum=0.0,
                    step=0.5,
                ),
            ),
        ]
    if isinstance(light, DiskLight):
        return [
            Float3Editor(Float3Parameter(name="light.center", label="Center", value=light.center)),
            Float3Editor(Float3Parameter(name="light.dir", label="Direction", value=light.dir)),
            FloatEditor(
                FloatParameter(
                    name="light.radius",
                    label="Radius",
                    value=float(light.radius),
                    minimum=1.0e-3,
                    step=0.05,
                ),
            ),
            FloatEditor(
                FloatParameter(
                    name="light.range",
                    label="Range",
                    value=float(light.range),
                    minimum=0.0,
                    step=0.5,
                ),
            ),
        ]
    if isinstance(light, PointLight):
        return [
            Float3Editor(Float3Parameter(name="light.pos", label="Position", value=light.pos)),
            FloatEditor(
                FloatParameter(
                    name="light.range",
                    label="Range",
                    value=float(light.range),
                    minimum=0.0,
                    step=0.5,
                ),
            ),
        ]
    if isinstance(light, DirectionalLight):
        return [
            Float3Editor(Float3Parameter(name="light.dir", label="Direction", value=light.dir)),
            FloatEditor(
                FloatParameter(
                    name="light.angle",
                    label="Angle (deg)",
                    value=float(light.angle),
                    minimum=0.0,
                    maximum=180.0,
                    step=0.5,
                ),
            ),
        ]
    if isinstance(light, DomeLight):
        tex_text, tex_editable = _dome_texture_display(light.texture)
        pole = str(light.pole_axis).upper()
        if pole not in {"Y", "Z"}:
            pole = "Y"
        return [
            FilePathEditor(
                FilePathParameter(
                    name="light.texture",
                    label="Texture",
                    value=tex_text,
                    name_filter="HDR / Images (*.hdr *.exr *.png *.jpg *.jpeg);;All Files (*)",
                    allow_empty=True,
                    editable=tex_editable,
                ),
            ),
            EnumEditor(
                EnumParameter(
                    name="light.pole_axis",
                    label="Pole Axis",
                    value=pole,
                    options=(EnumOption("Y", "Y"), EnumOption("Z", "Z")),
                ),
            ),
            Float3Editor(
                Float3Parameter(
                    name="light.rotation",
                    label="Rotation",
                    value=_quat_to_euler_degrees(light.rotation),
                    step=1.0,
                ),
            ),
        ]
    return []


def _apply_light_field_update(light: Any, field_name: str, value: object) -> Any:
    if field_name == "enable":
        return replace(light, enable=bool(value))
    if field_name == "cast_shadow":
        return replace(light, castShadow=bool(value))
    if field_name == "color":
        rgb = tuple(float(channel) for channel in value)  # type: ignore[union-attr]
        return replace(light, color=rgb)
    if field_name == "intensity":
        return replace(light, intensity=float(value))  # type: ignore[arg-type]
    if field_name == "enable_color_temperature":
        return replace(light, enable_color_temperature=bool(value))
    if field_name == "color_temperature":
        return replace(light, color_temperature=float(value))  # type: ignore[arg-type]
    if field_name == "range" and hasattr(light, "range"):
        return replace(light, range=float(value))  # type: ignore[arg-type]
    if field_name == "center" and hasattr(light, "center"):
        pos = tuple(float(axis) for axis in value)  # type: ignore[union-attr]
        return replace(light, center=pos)
    if field_name == "pos" and isinstance(light, PointLight):
        pos = tuple(float(axis) for axis in value)  # type: ignore[union-attr]
        return replace(light, pos=pos)
    if field_name == "radius" and isinstance(light, (SphereLight, DiskLight)):
        return replace(light, radius=float(value))  # type: ignore[arg-type]
    if field_name == "width" and isinstance(light, RectLight):
        return replace(light, size=(float(value), float(light.size[1])))  # type: ignore[arg-type]
    if field_name == "height" and isinstance(light, RectLight):
        return replace(light, size=(float(light.size[0]), float(value)))  # type: ignore[arg-type]
    if field_name == "dir" and isinstance(light, (RectLight, DiskLight, DirectionalLight)):
        direction = _normalize_nonzero_vec3(value, "dir")
        if isinstance(light, RectLight):
            tangent = _orthogonal_tangent(
                tuple(float(axis) for axis in light.area_tangent),  # type: ignore[arg-type]
                direction,
            )
            return replace(light, dir=direction, area_tangent=tangent)
        return replace(light, dir=direction)
    if field_name == "area_tangent" and isinstance(light, RectLight):
        raw_tangent = _normalize_nonzero_vec3(value, "area_tangent")
        direction = _normalize_nonzero_vec3(light.dir, "dir")
        tangent = _orthogonal_tangent(raw_tangent, direction)
        return replace(light, area_tangent=tangent)
    if field_name == "angle" and isinstance(light, DirectionalLight):
        return replace(light, angle=float(value))  # type: ignore[arg-type]
    if field_name == "texture" and isinstance(light, DomeLight):
        text = str(value).strip()
        return replace(light, texture=None if not text else text)
    if field_name == "pole_axis" and isinstance(light, DomeLight):
        return replace(light, pole_axis=str(value).upper())
    if field_name == "rotation" and isinstance(light, DomeLight):
        euler = tuple(float(axis) for axis in value)  # type: ignore[union-attr]
        return replace(light, rotation=_euler_degrees_to_quat(euler))
    raise KeyError(f"unsupported light parameter for {type(light).__name__}: {field_name!r}")


def _light_type_editor_values(light: Any) -> dict[str, object]:
    if isinstance(light, RectLight):
        return {
            "light.center": tuple(float(axis) for axis in light.center),
            "light.dir": tuple(float(axis) for axis in light.dir),
            "light.area_tangent": tuple(float(axis) for axis in light.area_tangent),
            "light.width": float(light.size[0]),
            "light.height": float(light.size[1]),
            "light.range": float(light.range),
        }
    if isinstance(light, SphereLight):
        return {
            "light.center": tuple(float(axis) for axis in light.center),
            "light.radius": float(light.radius),
            "light.range": float(light.range),
        }
    if isinstance(light, DiskLight):
        return {
            "light.center": tuple(float(axis) for axis in light.center),
            "light.dir": tuple(float(axis) for axis in light.dir),
            "light.radius": float(light.radius),
            "light.range": float(light.range),
        }
    if isinstance(light, PointLight):
        return {
            "light.pos": tuple(float(axis) for axis in light.pos),
            "light.range": float(light.range),
        }
    if isinstance(light, DirectionalLight):
        return {
            "light.dir": tuple(float(axis) for axis in light.dir),
            "light.angle": float(light.angle),
        }
    if isinstance(light, DomeLight):
        pole = str(light.pole_axis).upper()
        return {
            "light.pole_axis": pole if pole in {"Y", "Z"} else "Y",
            "light.rotation": _quat_to_euler_degrees(light.rotation),
        }
    return {}


def _sync_light_editors(
    light: Any,
    editor_map: dict[str, ParameterEditor],
) -> None:
    values: dict[str, object] = {
        "light.enable": bool(light.enable),
        "light.cast_shadow": bool(light.castShadow),
        "light.color": tuple(float(channel) for channel in light.color),
        "light.intensity": float(light.intensity),
        "light.enable_color_temperature": bool(light.enable_color_temperature),
        "light.color_temperature": float(light.color_temperature),
    }
    values.update(_light_type_editor_values(light))
    if isinstance(light, DomeLight):
        tex_text, tex_editable = _dome_texture_display(light.texture)
        tex_editor = editor_map.get("light.texture")
        if tex_editor is not None:
            tex_editor.set_editable(tex_editable)
            tex_editor.set_value(tex_text, notify=False)
    for key, val in values.items():
        editor = editor_map.get(key)
        if editor is not None:
            editor.set_value(val, notify=False)


__all__ = [
    "ComponentAddEntry",
    "MaterialSelection",
    "MaterialSlotRow",
    "SceneParameterBinding",
    "compose_world_trs",
    "decompose_world_trs",
]
