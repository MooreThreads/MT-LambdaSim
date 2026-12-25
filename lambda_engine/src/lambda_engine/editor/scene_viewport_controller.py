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

"""Selection, RT Gizmo binding, and framing controller for v0.7 viewports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Literal

import ektro as ek
from lambdasim.components.base import Component
from lambdasim.entities.base import Entity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.scene.material_asset import MaterialAsset
from lambdasim.scene.scene import Scene

from ..ui.gizmo import Gizmo
from ..ui.parameter_panel import ParameterPanel
from ..ui.viewport_renderer import GizmoMode, GizmoSpace, Mat44Tuple
from .component_adapter import (
    ComponentGizmoTarget,
    get_component_editor_adapter,
)
from .guide import GuideDrawRecord, GuidePickResult, guide_bounds_from_records
from .light_gizmo import (
    apply_light_world_xform,
    light_bounds,
    light_gizmo_mode,
    light_world_xform,
    scene_light_for_entity,
)
from .outliner import PrimSelection, SceneOutliner
from .parameter_binding import (
    MaterialSelection,
    SceneParameterBinding,
    decompose_world_trs,
)
from .viewport import ScenePickResult, SceneViewport

_SELECTED_OBJECT_GIZMO_NAME = "selected_object_gizmo"
_COMPONENT_GIZMO_NAME = "component_gizmo"
_RESERVED_GIZMO_NAMES = frozenset({_SELECTED_OBJECT_GIZMO_NAME, _COMPONENT_GIZMO_NAME})
_IDENTITY: Mat44Tuple = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat44_to_tuple(mat: ek.mat44) -> Mat44Tuple:
    rows = mat.to_list()
    return (
        float(rows[0][0]), float(rows[0][1]), float(rows[0][2]), float(rows[0][3]),
        float(rows[1][0]), float(rows[1][1]), float(rows[1][2]), float(rows[1][3]),
        float(rows[2][0]), float(rows[2][1]), float(rows[2][2]), float(rows[2][3]),
        float(rows[3][0]), float(rows[3][1]), float(rows[3][2]), float(rows[3][3]),
    )


def _tuple_to_mat44(values: Mat44Tuple) -> ek.mat44:
    return ek.mat44(
        [
            [values[0], values[1], values[2], values[3]],
            [values[4], values[5], values[6], values[7]],
            [values[8], values[9], values[10], values[11]],
            [values[12], values[13], values[14], values[15]],
        ],
    )


def _rt_only_tuple(world: ek.mat44) -> Mat44Tuple:
    translate, rotation, _ = ek.math.transform_decompose(world)
    rt = ek.math.transform_compose(translate, rotation, ek.vec3(1.0, 1.0, 1.0))
    return _mat44_to_tuple(rt)


@dataclass(frozen=True)
class _GizmoRegistration:
    name: str
    get_world_xform: Callable[[], Mat44Tuple]
    on_change: Callable[[Mat44Tuple], None]


def _same_prim_selection(
    left: PrimSelection | None,
    right: PrimSelection | None,
) -> bool:
    if left is None or right is None:
        return left is right
    return (
        left.node_kind == right.node_kind
        and left.entity is right.entity
        and left.xform_node_id == right.xform_node_id
        and left.view_ids == right.view_ids
        and left.prim_path == right.prim_path
    )


class SceneViewportController:
    """Coordinate viewport picking, RT Gizmo dragging, component guides, and F-key framing."""

    def __init__(
        self,
        viewport: SceneViewport,
        *,
        click_threshold_pixels: float = 4.0,
    ) -> None:
        if not isinstance(viewport, SceneViewport):
            raise TypeError("SceneViewportController.viewport must be a SceneViewport")
        threshold = _finite_scalar(click_threshold_pixels, "click_threshold_pixels")
        if threshold <= 0.0:
            raise ValueError("click_threshold_pixels must be positive")

        self._viewport = viewport
        self._click_threshold_pixels = threshold
        self._selected_prim: PrimSelection | None = None
        self._gizmo_selection: PrimSelection | None = None
        self._selected_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._pose_subscribed_entity: Entity | None = None
        self._component_subscribed_scene: Scene | None = None
        self._component_gizmo_target: ComponentGizmoTarget | None = None
        self._focused_guide_component: Component | None = None
        self._generic_bindings: dict[str, _GizmoRegistration] = {}
        self._gizmo_syncing = False
        self._visual_update_pending = True
        self._closed = False
        self._gizmo_changed_callback: Callable[[], None] | None = None
        self._scene_changed_callback: Callable[[], None] | None = None
        self._transform_changed_callback: Callable[[Entity, int | None], None] | None = None
        self._material_changed_callback: Callable[[MaterialAsset], None] | None = None
        self._material_binding_changed_callback: Callable[[Entity, int | None], None] | None = None
        self._component_changed_callback: Callable[[Entity | None, int | None], None] | None = None
        self._light_changed_callback: Callable[[Entity], None] | None = None
        self._last_light_revision: int = (
            -1 if viewport.scene is None else int(viewport.scene.light_revision)
        )
        self._drag_finish_callback: Callable[[], None] = viewport.end_gizmo_drag

        self._outliner = SceneOutliner(viewport.scene)
        self._parameter_binding = SceneParameterBinding(
            viewport.scene,
            on_transform_changed=self._on_panel_transform_changed,
            on_transform_space_changed=self._on_panel_transform_space_changed,
            on_material_changed=self._on_panel_material_changed,
            on_material_binding_changed=self._on_panel_material_binding_changed,
            on_light_changed=self._on_panel_light_changed,
            on_gaussian_display_changed=self._on_panel_gaussian_display_changed,
        )
        self._parameter_panel = ParameterPanel(source=self._parameter_binding)
        self._selected_object_gizmo = viewport.add_gizmo(
            _SELECTED_OBJECT_GIZMO_NAME,
            world_xform=_IDENTITY,
            mode="rt",
            visible=False,
            on_change=self._on_selected_gizmo_changed,
        )
        self._component_gizmo = viewport.add_gizmo(
            _COMPONENT_GIZMO_NAME,
            world_xform=_IDENTITY,
            mode="rt",
            space="local",
            size_world=0.05,
            visible=False,
            on_change=self._on_component_gizmo_changed,
        )
        viewport.set_light_shape_changed_callback(self._on_light_shape_changed)
        self._subscribe_scene_components(viewport.scene)
        viewport.subscribe_scene_changed(self._on_viewport_scene_changed)
        self.sync()

    @property
    def viewport(self) -> SceneViewport:
        return self._viewport

    @property
    def outliner(self) -> SceneOutliner:
        return self._outliner

    @property
    def parameter_panel(self) -> ParameterPanel:
        return self._parameter_panel

    @property
    def parameter_binding(self) -> SceneParameterBinding:
        return self._parameter_binding

    @property
    def selected_prim(self) -> PrimSelection | None:
        return self._selected_prim

    @property
    def selected_entity(self) -> Entity | None:
        return None if self._selected_prim is None else self._selected_prim.entity

    @property
    def selected_object_gizmo(self) -> Gizmo:
        return self._selected_object_gizmo

    @property
    def component_gizmo(self) -> Gizmo:
        return self._component_gizmo

    @property
    def component_gizmo_target(self) -> ComponentGizmoTarget | None:
        return self._component_gizmo_target

    @property
    def focused_guide_component(self) -> Component | None:
        return self._focused_guide_component

    @property
    def gizmo_selection(self) -> PrimSelection | None:
        return self._gizmo_selection

    @property
    def click_threshold_pixels(self) -> float:
        return self._click_threshold_pixels

    @property
    def preview_xforms(self) -> tuple[tuple[str, Mat44Tuple], ...]:
        return ()

    def set_gizmo_changed_callback(self, callback: Callable[[], None] | None) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._gizmo_changed_callback = callback

    def set_scene_changed_callback(self, callback: Callable[[], None] | None) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._scene_changed_callback = callback

    def set_transform_changed_callback(
        self,
        callback: Callable[[Entity, int | None], None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._transform_changed_callback = callback

    def set_material_changed_callback(
        self,
        callback: Callable[[MaterialAsset], None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._material_changed_callback = callback

    def set_material_binding_changed_callback(
        self,
        callback: Callable[[Entity, int | None], None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._material_binding_changed_callback = callback

    def set_component_changed_callback(
        self,
        callback: Callable[[Entity | None, int | None], None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._component_changed_callback = callback

    def set_light_changed_callback(
        self,
        callback: Callable[[Entity], None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._light_changed_callback = callback

    def pick_light_at(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> Entity | None:
        """Pick a visible light wireframe at logical viewport coordinates."""
        self._sync_scene_binding()
        return self._viewport.pick_light_wireframe(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )

    def on_light_pick(self, entity: Entity) -> PrimSelection:
        """Select a light Entity picked from its 3D wireframe overlay."""
        self._sync_scene_binding()
        selection = self._outliner.selection_for_entity(entity)
        self.on_prim_selected(selection)
        return selection

    def set_drag_finish_callback(self, callback: Callable[[], None]) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._drag_finish_callback = callback

    def _collect_guide_components(self, scene: Scene) -> tuple[Component, ...]:
        collected: list[Component] = []
        seen_ids: set[int] = set()
        if self._selected_prim is not None:
            entity = self._selected_prim.entity
            if entity is None:
                selected_comps = scene.get_components(entity=None, xform_node_id=None)
            elif self._is_entity_registered(entity):
                selected_comps = entity.get_components(include_nodes=True)
            else:
                selected_comps = ()
            for comp in selected_comps:
                seen_ids.add(id(comp))
                collected.append(comp)
        for comp in scene.find_components():
            if id(comp) in seen_ids:
                continue
            adapter = get_component_editor_adapter(type(comp))
            if adapter is not None and bool(getattr(adapter, "always_show_guides", False)):
                seen_ids.add(id(comp))
                collected.append(comp)
        return tuple(collected)

    def guide_records(
        self,
        *,
        exclude_camera_path: str | None = None,
    ) -> tuple[GuideDrawRecord, ...]:
        """Collect Visual Guide draw records for selected components and always-visible adapters."""
        if self._closed:
            return ()
        scene = self._viewport.scene
        if scene is None:
            return ()

        records: list[GuideDrawRecord] = []
        gizmo_target = self._component_gizmo_target
        for comp in self._collect_guide_components(scene):
            adapter = get_component_editor_adapter(type(comp))
            if adapter is None:
                continue
            if (
                exclude_camera_path is not None
                and scene.viewport_camera_path_for(comp) == exclude_camera_path
            ):
                continue
            active_token = (
                gizmo_target.highlight_token
                if gizmo_target is not None and gizmo_target.component is comp
                else None
            )
            records.extend(adapter.build_guides(comp, active_token=active_token))
        return tuple(records)

    def on_guide_pick(
        self,
        pick: GuidePickResult,
    ) -> PrimSelection:
        """Focus selection on the picked guide's mount node and activate any component Gizmo target."""
        if not isinstance(pick, GuidePickResult):
            raise TypeError("pick must be a GuidePickResult")
        self._sync_scene_binding()
        comp = pick.component
        entity_valid = (
            pick.entity is None
            if comp.entity is None
            else (comp.entity is pick.entity and self._is_entity_registered(pick.entity))
        )
        if (
            comp.scene is not self._viewport.scene
            or comp.xform_node_id != pick.xform_node_id
            or not entity_valid
        ):
            raise RuntimeError("component guide pick is no longer attached to this Scene")
        adapter = get_component_editor_adapter(type(comp))
        if adapter is None:
            raise RuntimeError(f"no component editor adapter registered for {type(comp).__name__}")

        gizmo_target = adapter.create_gizmo_target(pick)
        world_tuple: Mat44Tuple | None = None
        if gizmo_target is not None:
            if gizmo_target.component is not comp:
                raise RuntimeError("gizmo target component does not match guide pick")
            if gizmo_target.gizmo_mode not in ("rt", "translate", "rotate"):
                raise ValueError(f"unsupported component gizmo mode: {gizmo_target.gizmo_mode!r}")
            if gizmo_target.gizmo_space not in ("world", "local"):
                raise ValueError(f"unsupported component gizmo space: {gizmo_target.gizmo_space!r}")
            world_tuple = _mat44_to_tuple(gizmo_target.gizmo_world_xform())

        if pick.entity is None:
            prim_target = self._outliner.selection_for_scene()
        else:
            prim_target = self._outliner.selection_for_entity(
                pick.entity,
                xform_node_id=pick.xform_node_id,
            )
        if not _same_prim_selection(self._selected_prim, prim_target):
            self.on_prim_selected(prim_target)
        else:
            self._drag_finish_callback()
            self.clear_component_gizmo_target()

        self._focused_guide_component = comp
        if gizmo_target is not None and world_tuple is not None:
            self._selected_object_gizmo.set_visible(False)
            self._component_gizmo_target = gizmo_target
            self._component_gizmo.set_mode(gizmo_target.gizmo_mode)
            self._component_gizmo.set_space(gizmo_target.gizmo_space)
            self._component_gizmo.set_size_world(gizmo_target.gizmo_size_world)
            self._component_gizmo.set_world_xform(world_tuple)
            self._component_gizmo.set_visible(True)
        else:
            self._sync_gizmo_from_target()
        self._request_visual_update()
        return prim_target

    def clear_component_gizmo_target(self) -> None:
        """Clear any active component Gizmo target and Guide focus, hiding the component Gizmo."""
        if self._closed:
            return
        if not self._viewport._closed:
            if self._component_gizmo.dragging:
                self._drag_finish_callback()
            self._component_gizmo.set_visible(False)
            self._component_gizmo.clear_interaction_state()
        had_state = (
            self._component_gizmo_target is not None
            or self._focused_guide_component is not None
        )
        if self._component_gizmo_target is not None:
            self._component_gizmo_target.end_drag()
        self._component_gizmo_target = None
        self._focused_guide_component = None
        if had_state:
            self._request_visual_update()

    def set_selection(self, selection: PrimSelection | None) -> None:
        self.on_prim_selected(selection, preserve_gizmo_focus=False)

    def select_material(self, asset: MaterialAsset | None) -> None:
        self._sync_scene_binding()
        self._drag_finish_callback()
        self.clear_component_gizmo_target()
        self._unsubscribe_selected_pose()
        self._selected_prim = None
        self._gizmo_selection = None
        self._selected_object_gizmo.set_visible(False)
        self._viewport.set_selected_light_entity(None)
        if asset is None:
            self._parameter_panel.clear()
        else:
            selection = MaterialSelection(prim_path=f"material://{asset.name}", asset=asset)
            self._parameter_panel.set_selection(selection)
        self._request_visual_update()

    def on_prim_selected(
        self,
        selection: PrimSelection | None,
        *,
        preserve_gizmo_focus: bool = False,
    ) -> None:
        self._sync_scene_binding()
        self._drag_finish_callback()
        self.clear_component_gizmo_target()
        self._unsubscribe_selected_pose()
        self._parameter_panel.clear()
        self._selected_prim = None
        self._gizmo_selection = None
        self._selected_object_gizmo.set_visible(False)
        self._viewport.set_selected_light_entity(None)
        if selection is None:
            self._parameter_binding.clear_selection()
            self._request_visual_update()
            return
        if not isinstance(selection, PrimSelection):
            raise TypeError("selection must be a PrimSelection or None")
        if selection.entity is None:
            if self._viewport.scene is None:
                raise ValueError("viewport has no active Scene")
            self._parameter_panel.set_selection(selection)
            self._selected_prim = selection
            self._request_visual_update()
            return
        if not self._is_entity_registered(selection.entity):
            raise ValueError("selected Entity does not belong to the viewport Scene")

        if selection.node_kind == "light":
            self._viewport.set_selected_light_entity(selection.entity)
            self._parameter_panel.set_selection(selection)
            self._selected_prim = selection
            self._gizmo_selection = selection
            self._sync_gizmo_from_target()
            self._request_visual_update()
            return

        self._parameter_panel.set_selection(selection)
        self._selected_prim = selection
        focus = selection
        if preserve_gizmo_focus:
            focus = self._outliner.selection_for_entity(selection.entity)
        self._gizmo_selection = focus
        self._subscribe_selected_pose(focus.entity)
        self._sync_gizmo_from_target()
        self._request_visual_update()

    def on_pick_result(self, result: ScenePickResult | None) -> PrimSelection | None:
        if result is not None and not isinstance(result, ScenePickResult):
            raise TypeError("result must be a ScenePickResult or None")
        self._sync_scene_binding()
        if result is None:
            self.on_prim_selected(None)
            return None
        selection = (
            self._outliner.selection_for_entity(result.entity)
            if result.view_id is None
            else self._outliner.selection_for_view_id(result.entity, result.view_id)
        )
        self.on_prim_selected(selection, preserve_gizmo_focus=True)
        return selection

    def on_viewport_pick(self, pick: ScenePickResult | None) -> ScenePickResult | None:
        self.on_pick_result(pick)
        return pick

    def on_viewport_double_click(
        self,
        pick: ScenePickResult | None,
    ) -> ScenePickResult | None:
        selection = self.on_pick_result(pick)
        if selection is not None:
            self._gizmo_selection = selection
            self._sync_gizmo_from_target()
            self._request_visual_update()
        return pick

    def reset_gizmo_focus(self) -> None:
        self._sync_scene_binding()
        if self._selected_prim is None:
            return
        self.clear_component_gizmo_target()
        if self._selected_prim.entity is None:
            self._gizmo_selection = None
        else:
            self._gizmo_selection = self._outliner.selection_for_entity(self._selected_prim.entity)
        self._sync_gizmo_from_target()
        self._request_visual_update()

    def _frame_focused_guide(self, *, viewport_aspect: float) -> bool:
        focused_records = tuple(
            record
            for record in self.guide_records()
            if record.component is self._focused_guide_component
        )
        guide_bounds = guide_bounds_from_records(focused_records)
        if guide_bounds is None:
            return False
        return self._viewport.frame_bounds(guide_bounds, viewport_aspect=viewport_aspect)

    def frame_selection(self, *, viewport_aspect: float = 1.0) -> bool:
        """Frame the focused component Guide, selected geometry, or mount-node Guide bounds."""
        self.sync()
        selection = self._selected_prim
        if selection is None:
            return False
        if not self._is_selection_live(selection):
            self.set_selection(None)
            return False
        if self._focused_guide_component is not None:
            return self._frame_focused_guide(viewport_aspect=viewport_aspect)
        if selection.entity is None:
            scene_records = tuple(
                record
                for record in self.guide_records()
                if record.entity is None and record.xform_node_id is None
            )
            guide_bounds = guide_bounds_from_records(scene_records)
            if guide_bounds is not None:
                return self._viewport.frame_bounds(guide_bounds, viewport_aspect=viewport_aspect)
            self._viewport.frame_scene(viewport_aspect=viewport_aspect)
            return True
        if selection.node_kind == "light":
            scene = self._viewport.scene
            if scene is None or selection.entity is None:
                return False
            resolved = scene_light_for_entity(scene, selection.entity)
            if resolved is None:
                return False
            return self._viewport.frame_bounds(
                light_bounds(resolved[1]),
                viewport_aspect=viewport_aspect,
            )
        if selection.xform_node_id is None:
            bounds = selection.entity.world_bounds
        elif selection.view_ids:
            bounds = selection.entity.world_bounds_for_views(selection.view_ids)
        else:
            bounds = selection.entity.world_bounds_for_node(selection.xform_node_id)
        if bounds is not None:
            return self._viewport.frame_bounds(bounds, viewport_aspect=viewport_aspect)
        node_records = tuple(
            record
            for record in self.guide_records()
            if record.entity is selection.entity
            and record.xform_node_id == selection.xform_node_id
        )
        return self._viewport.frame_bounds(
            guide_bounds_from_records(node_records),
            viewport_aspect=viewport_aspect,
        )

    def frame_selected_prim(self, *, viewport_aspect: float = 1.0) -> bool:
        return self.frame_selection(viewport_aspect=viewport_aspect)

    def on_gizmo_drag_started(self) -> None:
        self._sync_scene_binding()
        if self._component_gizmo.dragging:
            if self._component_gizmo_target is None:
                raise RuntimeError("component gizmo drag started without an active gizmo target")
            self._component_gizmo_target.begin_drag()
            return
        if (
            self._gizmo_selection is not None
            and self._gizmo_selection.entity is not None
            and self._gizmo_selection.node_kind != "light"
        ):
            current = self._gizmo_selection.entity.get_world_xform(
                xform_node_id=self._gizmo_selection.xform_node_id,
            )
            _, _, self._selected_scale = decompose_world_trs(current)

    def on_gizmo_drag_ended(self) -> None:
        if self._component_gizmo_target is not None:
            self._component_gizmo_target.end_drag()
        self._sync_component_gizmo_target()
        self._sync_gizmo_from_target()
        self._parameter_binding.sync()
        self._request_visual_update()

    def _apply_object_gizmo_space(self, space: GizmoSpace) -> None:
        if self._viewport._closed or self._selected_object_gizmo.space == space:
            return
        if self._selected_object_gizmo.dragging:
            self._drag_finish_callback()
        self._selected_object_gizmo.set_space(space)

    def _on_panel_transform_space_changed(
        self,
        entity: Entity,
        xform_node_id: int | None,
        space: GizmoSpace,
    ) -> None:
        if self._closed or self._viewport._closed:
            return
        focus = self._gizmo_selection
        if focus is None or focus.entity is not entity or focus.xform_node_id != xform_node_id:
            return
        self._apply_object_gizmo_space(space)
        self._request_visual_update()

    def _set_gizmo_space(self, gizmo: Gizmo, space: GizmoSpace) -> None:
        self._sync_scene_binding()
        if gizmo.dragging:
            self._drag_finish_callback()
        gizmo.set_space(space)
        if (
            gizmo is self._selected_object_gizmo
            and self._gizmo_selection is not None
            and self._gizmo_selection.entity is not None
        ):
            self._parameter_binding.set_gizmo_space(
                self._gizmo_selection.entity,
                self._gizmo_selection.xform_node_id,
                space,
            )
            self._parameter_binding.sync()
        self._request_visual_update()

    def sync(self) -> None:
        self._sync_scene_binding()
        scene = self._viewport.scene
        if scene is not None and int(scene.light_revision) != self._last_light_revision:
            self._last_light_revision = int(scene.light_revision)
            self._viewport.mark_light_changed()
        for name, registration in self._generic_bindings.items():
            self._viewport.update_gizmo(name, registration.get_world_xform())
        self._visual_update_pending = True
        self.flush_visual_updates()

    def flush_visual_updates(self) -> None:
        if self._closed or not self._visual_update_pending:
            return
        self._gizmo_syncing = True
        self._visual_update_pending = False
        try:
            if self._selected_prim is not None and not self._is_selection_live(
                self._selected_prim,
            ):
                self.on_prim_selected(None)
            self._sync_component_gizmo_target()
            self._sync_gizmo_from_target()
            self._parameter_binding.sync()
        finally:
            self._gizmo_syncing = False

    def add_gizmo(
        self,
        *,
        name: str,
        get_world_xform: Callable[[], Mat44Tuple],
        on_change: Callable[[Mat44Tuple], None],
        mode: GizmoMode = "rt",
        size_pixels: float = 96.0,
    ) -> Gizmo:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("generic Gizmo name must be non-empty")
        if name in _RESERVED_GIZMO_NAMES:
            raise ValueError(f"{name!r} is reserved")
        if name in self._generic_bindings:
            raise ValueError(f"generic Gizmo is already registered: {name!r}")
        registration = _GizmoRegistration(name, get_world_xform, on_change)
        gizmo = self._viewport.add_gizmo(
            name,
            world_xform=registration.get_world_xform(),
            mode=mode,
            size_pixels=size_pixels,
            on_change=lambda world_xform: self._on_generic_gizmo_change(name, world_xform),
        )
        self._generic_bindings[name] = registration
        return gizmo

    def remove_gizmo(self, name: str) -> None:
        if name in _RESERVED_GIZMO_NAMES:
            raise ValueError(f"{name!r} cannot be removed")
        if name not in self._generic_bindings:
            raise KeyError(name)
        self._viewport.remove_gizmo(name)
        del self._generic_bindings[name]

    def close(self) -> None:
        if self._closed:
            return
        self.clear_component_gizmo_target()
        if not self._viewport._closed:
            self._drag_finish_callback()
            self._component_gizmo.set_on_change(None)
            self._viewport.set_selected_light_entity(None)
            self._viewport.set_light_shape_changed_callback(None)
            try:
                self._viewport.unsubscribe_scene_changed(self._on_viewport_scene_changed)
            except ValueError:
                pass
        self._unsubscribe_selected_pose()
        self._unsubscribe_scene_components()
        self._parameter_panel.clear()
        self._outliner.set_scene(None)
        self._parameter_binding.set_scene(None)
        self._selected_prim = None
        self._gizmo_selection = None
        self._gizmo_changed_callback = None
        self._scene_changed_callback = None
        self._transform_changed_callback = None
        self._material_changed_callback = None
        self._component_changed_callback = None
        self._light_changed_callback = None
        self._closed = True

    def _is_scene_readonly(self) -> bool:
        scene = self._viewport.scene
        return scene is not None and bool(scene.finalized)

    def _on_selected_gizmo_changed(self, world_xform: Mat44Tuple) -> None:
        if self._gizmo_syncing or self._gizmo_selection is None:
            return
        target = self._gizmo_selection
        if target.node_kind == "light":
            self._apply_light_gizmo_change(target, world_xform)
            return
        if self._is_scene_readonly():
            return
        if target.entity is None or not self._is_entity_registered(target.entity):
            return
        rt_mat = _tuple_to_mat44(world_xform)
        translate, rotation, _ = ek.math.transform_decompose(rt_mat)
        sx, sy, sz = self._selected_scale
        composed = ek.math.transform_compose(translate, rotation, ek.vec3(sx, sy, sz))
        self._gizmo_syncing = True
        try:
            target.entity.set_world_xform(
                composed,
                xform_node_id=target.xform_node_id,
            )
            self._parameter_binding.sync()
        finally:
            self._gizmo_syncing = False
        if self._transform_changed_callback is not None:
            self._transform_changed_callback(target.entity, target.xform_node_id)
        self._request_visual_update()

    def _apply_light_gizmo_change(
        self,
        target: PrimSelection,
        world_xform: Mat44Tuple,
    ) -> None:
        scene = self._viewport.scene
        if scene is None or target.entity is None or not self._is_entity_registered(target.entity):
            return
        resolved = scene_light_for_entity(scene, target.entity)
        if resolved is None:
            return
        light_index, current_light = resolved
        next_light = apply_light_world_xform(current_light, _tuple_to_mat44(world_xform))
        self._gizmo_syncing = True
        try:
            scene.update_light(light_index, next_light)
            self._last_light_revision = int(scene.light_revision)
            self._viewport.mark_light_changed()
            self._parameter_binding.sync()
        finally:
            self._gizmo_syncing = False
        if self._light_changed_callback is not None:
            self._light_changed_callback(target.entity)
        self._request_visual_update()

    def _on_panel_light_changed(self, entity: Entity) -> None:
        if self._closed or self._viewport._closed:
            return
        scene = self._viewport.scene
        if scene is not None:
            self._last_light_revision = int(scene.light_revision)
        self._viewport.mark_light_changed()
        self._sync_gizmo_from_target()
        if self._light_changed_callback is not None:
            self._light_changed_callback(entity)
        self._request_visual_update()

    def _on_light_shape_changed(self, entity: Entity) -> None:
        if self._closed or self._viewport._closed:
            return
        scene = self._viewport.scene
        if scene is not None:
            self._last_light_revision = int(scene.light_revision)
        self._parameter_binding.sync()
        self._sync_gizmo_from_target()
        if self._light_changed_callback is not None:
            self._light_changed_callback(entity)
        self._request_visual_update()

    def _on_component_gizmo_changed(self, world_xform: Mat44Tuple) -> None:
        if self._gizmo_syncing or self._is_scene_readonly():
            return
        if self._closed or self._component_gizmo_target is None:
            raise RuntimeError("component gizmo drag is stale")
        gizmo_target = self._component_gizmo_target
        comp = gizmo_target.component
        entity_live = comp.entity is None or self._is_entity_registered(comp.entity)
        if comp.scene is not self._viewport.scene or not entity_live:
            self.clear_component_gizmo_target()
            self._sync_gizmo_from_target()
            raise RuntimeError("component is no longer attached to this Scene")
        handle = self._component_gizmo.active_handle
        if handle is None:
            raise RuntimeError("component gizmo change requires an active drag")
        operation: Literal["translate", "rotate"] = (
            "rotate" if handle.startswith("r") else "translate"
        )
        self._gizmo_syncing = True
        try:
            changed = gizmo_target.apply_drag(_tuple_to_mat44(world_xform), operation=operation)
            if changed:
                self._parameter_binding.sync()
        except RuntimeError:
            self.clear_component_gizmo_target()
            self._sync_gizmo_from_target()
            raise
        finally:
            self._gizmo_syncing = False
        self._request_visual_update()

    def _on_generic_gizmo_change(self, name: str, world_xform: Mat44Tuple) -> None:
        if self._gizmo_syncing:
            return
        self._generic_bindings[name].on_change(world_xform)

    def _on_panel_transform_changed(
        self,
        entity: Entity,
        xform_node_id: int | None,
    ) -> None:
        self._sync_component_gizmo_target()
        self._sync_gizmo_from_target()
        if self._transform_changed_callback is not None:
            self._transform_changed_callback(entity, xform_node_id)
        self._request_visual_update()

    def _on_panel_material_changed(self, asset: MaterialAsset) -> None:
        if self._material_changed_callback is not None:
            self._material_changed_callback(asset)
        self._request_visual_update()

    def _on_panel_gaussian_display_changed(self, entity: ParticleEntity) -> None:
        if self._closed or self._viewport._closed:
            return
        self._viewport.refresh_gaussian_splat(entity)
        self._request_visual_update()

    def _on_panel_material_binding_changed(
        self,
        entity: Entity,
        xform_node_id: int | None,
    ) -> None:
        if self._closed:
            return
        self._viewport.sync_scene()
        if (
            self._parameter_panel.source is not None
            and self._parameter_panel.selection is not None
        ):
            self._parameter_panel.refresh()
        if self._material_binding_changed_callback is not None:
            self._material_binding_changed_callback(entity, xform_node_id)
        self._request_visual_update()

    def _on_component_changed(
        self,
        event: str,
        entity: Entity | None,
        xform_node_id: int | None,
        component: Component,
    ) -> None:
        if self._closed:
            return
        matches_selection = (
            self._selected_prim is not None
            and self._selected_prim.entity is entity
            and self._selected_prim.xform_node_id == xform_node_id
        )
        if event in ("added", "removed"):
            target_removed = (
                self._component_gizmo_target is not None
                and self._component_gizmo_target.component is component
            )
            focus_removed = self._focused_guide_component is component
            if event == "removed" and (target_removed or focus_removed):
                self.clear_component_gizmo_target()
                self._sync_gizmo_from_target()
            if matches_selection and self._parameter_panel.selection is not None:
                self._parameter_panel.refresh()
        elif event == "changed" and not self._gizmo_syncing:
            self._sync_component_gizmo_target()
            if matches_selection and not self._parameter_binding._committing_component:
                self._parameter_binding.sync()

        if self._component_changed_callback is not None:
            self._component_changed_callback(entity, xform_node_id)
        self._request_visual_update()

    def _on_selected_entity_pose_changed(
        self,
        _entity: Entity,
        _changed_node_ids: tuple[int, ...] | None,
    ) -> None:
        if self._gizmo_syncing or self._closed:
            return
        self._request_visual_update()

    def _on_viewport_scene_changed(self, _scene: Scene | None) -> None:
        if self._viewport._closed or self._closed:
            self._unsubscribe_selected_pose()
            self._unsubscribe_scene_components()
            return
        self._sync_scene_binding()
        self._request_visual_update()

    def _sync_scene_binding(self) -> None:
        if self._closed:
            raise RuntimeError("SceneViewportController is closed")
        scene = self._viewport.scene
        if self._parameter_binding.scene is scene:
            return
        self._drag_finish_callback()
        self.clear_component_gizmo_target()
        self._unsubscribe_selected_pose()
        self._unsubscribe_scene_components()
        self._parameter_panel.clear()
        self._selected_prim = None
        self._gizmo_selection = None
        if not self._viewport._closed:
            self._selected_object_gizmo.set_visible(False)
            self._viewport.set_selected_light_entity(None)
        self._last_light_revision = -1 if scene is None else int(scene.light_revision)
        self._outliner.set_scene(scene)
        self._parameter_binding.set_scene(scene)
        self._subscribe_scene_components(scene)
        if self._scene_changed_callback is not None:
            self._scene_changed_callback()

    def _sync_component_gizmo_target(self) -> None:
        if self._closed or self._viewport._closed:
            return
        if self._focused_guide_component is not None:
            focused = self._focused_guide_component
            focused_entity_live = (
                focused.entity is None or self._is_entity_registered(focused.entity)
            )
            focused_live = (
                focused.scene is self._viewport.scene
                and focused_entity_live
                and self._selected_prim is not None
                and self._selected_prim.entity is focused.entity
                and self._selected_prim.xform_node_id == focused.xform_node_id
            )
            if not focused_live:
                self.clear_component_gizmo_target()
                self._sync_gizmo_from_target()
                return
        gizmo_target = self._component_gizmo_target
        if gizmo_target is None:
            return
        comp = gizmo_target.component
        entity_registered = comp.entity is None or self._is_entity_registered(comp.entity)
        if not entity_registered or not gizmo_target.sync(
            self._viewport.scene,
            self._selected_prim,
            dragging=self._component_gizmo.dragging,
        ):
            self.clear_component_gizmo_target()
            self._sync_gizmo_from_target()
            return
        if not self._component_gizmo.dragging:
            if self._is_scene_readonly():
                self._component_gizmo.set_visible(False)
                self._selected_object_gizmo.set_visible(False)
                return
            world = gizmo_target.gizmo_world_xform()
            self._component_gizmo.set_world_xform(_mat44_to_tuple(world))
            self._component_gizmo.set_visible(True)
            self._selected_object_gizmo.set_visible(False)

    def _sync_gizmo_from_target(self) -> None:
        if self._viewport._closed:
            return
        if self._component_gizmo_target is not None:
            self._selected_object_gizmo.set_visible(False)
            return
        target = self._gizmo_selection
        if target is not None and target.node_kind == "light":
            self._sync_light_gizmo(target)
            return
        if self._is_scene_readonly():
            self._selected_object_gizmo.set_visible(False)
            self._component_gizmo.set_visible(False)
            return
        if target is None or target.entity is None or not self._is_entity_registered(target.entity):
            self._selected_object_gizmo.set_visible(False)
            return
        if self._selected_object_gizmo.mode != "rt":
            if self._selected_object_gizmo.dragging:
                self._drag_finish_callback()
            self._selected_object_gizmo.set_mode("rt")
        world = target.entity.get_world_xform(xform_node_id=target.xform_node_id)
        _, _, self._selected_scale = decompose_world_trs(world)
        space = self._parameter_binding.gizmo_space_for(target.entity, target.xform_node_id)
        self._apply_object_gizmo_space(space)
        self._selected_object_gizmo.set_world_xform(_rt_only_tuple(world))
        self._selected_object_gizmo.set_visible(True)

    def _sync_light_gizmo(self, target: PrimSelection) -> None:
        scene = self._viewport.scene
        if scene is None or target.entity is None or not self._is_entity_registered(target.entity):
            self._selected_object_gizmo.set_visible(False)
            return
        resolved = scene_light_for_entity(scene, target.entity)
        if resolved is None:
            self._selected_object_gizmo.set_visible(False)
            return
        _, light = resolved
        mode = light_gizmo_mode(light)
        world = light_world_xform(light)
        if mode is None or world is None:
            self._selected_object_gizmo.set_visible(False)
            return
        if self._selected_object_gizmo.mode != mode:
            if self._selected_object_gizmo.dragging:
                self._drag_finish_callback()
            self._selected_object_gizmo.set_mode(mode)
        space = self._parameter_binding.gizmo_space_for(target.entity, None)
        self._apply_object_gizmo_space(space)
        if not self._selected_object_gizmo.dragging:
            self._selected_object_gizmo.set_world_xform(_mat44_to_tuple(world))
        self._selected_object_gizmo.set_visible(True)

    def _subscribe_scene_components(self, scene: Scene | None) -> None:
        self._unsubscribe_scene_components()
        if scene is None:
            return
        scene.subscribe_component_changed(self._on_component_changed)
        self._component_subscribed_scene = scene

    def _unsubscribe_scene_components(self) -> None:
        if self._component_subscribed_scene is not None:
            try:
                self._component_subscribed_scene.unsubscribe_component_changed(
                    self._on_component_changed,
                )
            except ValueError:
                pass
            self._component_subscribed_scene = None

    def _subscribe_selected_pose(self, entity: Entity) -> None:
        self._unsubscribe_selected_pose()
        entity.subscribe_pose_changed(self._on_selected_entity_pose_changed)
        self._pose_subscribed_entity = entity

    def _unsubscribe_selected_pose(self) -> None:
        if self._pose_subscribed_entity is not None:
            try:
                self._pose_subscribed_entity.unsubscribe_pose_changed(
                    self._on_selected_entity_pose_changed,
                )
            except ValueError:
                pass
            self._pose_subscribed_entity = None

    def _request_visual_update(self) -> None:
        if self._closed:
            return
        self._visual_update_pending = True
        if self._gizmo_changed_callback is not None:
            self._gizmo_changed_callback()

    def _is_selection_live(self, selection: PrimSelection) -> bool:
        if selection.entity is None:
            return self._viewport.scene is not None
        return self._is_entity_registered(selection.entity)

    def _is_entity_registered(self, entity: Entity) -> bool:
        scene = self._viewport.scene
        return scene is not None and any(candidate is entity for candidate in scene.entities)


def _finite_scalar(value: object, label: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a finite scalar") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite scalar")
    return result


__all__ = ["SceneViewportController"]
