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

"""L2 tests for 101.2: Outliner /root scene root and Transform Gizmo Space switching."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from math import isclose
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

import lambda_engine as lev07
from lambda_engine.ui.parameter import Parameter, StringParameter
from lambda_engine.ui.parameter_editor import EnumEditor, StringEditor
from lambda_engine.ui.parameter_panel import ParameterGroup
from lambda_engine.ui.qt_opengl_renderer import _camera_matrices
from lambda_engine.ui.viewport_renderer import GizmoMode, GizmoSpace
from lambda_engine.editor import component_adapter as _component_adapter_mod
from lambda_engine.editor.component_adapter import (
    ComponentEditorAdapter,
    ComponentGizmoTarget,
    ComponentGroupSession,
    register_component_editor_adapter,
)
from lambda_engine.editor.guide import GuideDrawRecord, GuidePickResult, PolyLineGuide
from lambda_engine.editor.outliner import PrimSelection, SceneOutliner
from lambda_engine.editor.viewport import ScenePickResult
import lambdasim as ls
from lambdasim.components import Component
from lambdasim.components import registry as component_registry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"


@pytest.fixture(autouse=True)
def _clean_v07_singletons() -> Iterator[None]:
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


@contextmanager
def _temporary_component_and_adapter(
    cls: type[Component],
    *,
    type_id: str,
    allowed_targets: tuple[str, ...],
    adapter_factory: Callable[[type[Component]], ComponentEditorAdapter] | None = None,
    allow_multiple: bool = False,
) -> Iterator[type[Component]]:
    registered = ls.component(
        type_id=type_id,
        allow_multiple=allow_multiple,
        allowed_targets=allowed_targets,  # type: ignore[arg-type]
    )(cls)
    if adapter_factory is not None:
        register_component_editor_adapter(adapter_factory(registered))
    try:
        yield registered
    finally:
        _component_adapter_mod._ADAPTERS_BY_TYPE.pop(registered, None)
        component_registry._COMPONENTS_BY_ID.pop(type_id, None)
        component_registry._COMPONENTS_BY_TYPE.pop(registered, None)


def _find_editor(controller, name: str):
    return next(
        editor
        for editor in controller.parameter_panel.editors
        if editor.parameter.name == name
    )


def _mat44_close(left: ek.mat44, right: ek.mat44, *, abs_tol: float = 1e-6) -> bool:
    left_rows = left.to_list()
    right_rows = right.to_list()
    for row_idx in range(4):
        for col_idx in range(4):
            if not isclose(float(left_rows[row_idx][col_idx]), float(right_rows[row_idx][col_idx]), abs_tol=abs_tol):
                return False
    return True


def _project_world_to_screen(viewport, point: tuple[float, float, float], width: int, height: int) -> tuple[float, float]:
    projection, view = _camera_matrices(viewport.camera, width, height)
    matrix = projection * view
    rows = [matrix.row(index) for index in range(4)]
    w2c = ek.mat44d([(row.x(), row.y(), row.z(), row.w()) for row in rows])
    clip = w2c @ ek.vec4d(point[0], point[1], point[2], 1.0)
    inv_w = 1.0 / float(clip[3])
    ndc_x = float(clip[0]) * inv_w
    ndc_y = float(clip[1]) * inv_w
    return ((ndc_x * 0.5 + 0.5) * width, (0.5 - ndc_y * 0.5) * height)


def test_outliner_scene_root_hierarchy_default_expansion_and_disambiguation() -> None:
    assert SceneOutliner(None).snapshot().roots == ()
    with pytest.raises(ValueError, match="no active Scene"):
        SceneOutliner(None).selection_for_scene()

    # PrimSelection scene-root invariants reject malformed payloads.
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        with pytest.raises(TypeError, match="entity=None"):
            PrimSelection(entity=box, xform_node_id=None, prim_path="/root", node_kind="scene")
        with pytest.raises(ValueError, match="xform_node_id"):
            PrimSelection(entity=None, xform_node_id=0, prim_path="/root", node_kind="scene")
        with pytest.raises(ValueError, match="view_ids"):
            PrimSelection(entity=None, xform_node_id=None, prim_path="/root", node_kind="scene", view_ids=(0,))
        with pytest.raises(ValueError, match="prim_path"):
            PrimSelection(entity=None, xform_node_id=None, prim_path="/bad", node_kind="scene")
        with pytest.raises(ValueError, match="canonical_path"):
            PrimSelection(
                entity=None,
                xform_node_id=None,
                prim_path="/root",
                node_kind="scene",
                canonical_path="/bad",
            )
        with pytest.raises(ValueError, match="unsupported PrimSelection.node_kind"):
            PrimSelection(entity=None, xform_node_id=None, prim_path="/root", node_kind="category")

        app = lev07.create_application(scene, argv=["test_outliner_scene_root"])
        try:
            layout = app.main_window.editor_layout
            controller = layout.controller
            outliner = layout.outliner
            outliner_widget = layout.outliner_widget
            snapshot = outliner.snapshot()

            assert snapshot.roots == ("scene:root",)
            scene_node = snapshot.node("scene:root")
            assert scene_node.kind == "scene"
            assert scene_node.name == "Scene"
            assert scene_node.type_name == "Scene"
            assert scene_node.path == "/root"
            assert scene_node.canonical_path == "/root"
            assert scene_node.entity is None
            assert scene_node.xform_node_id is None
            assert scene_node.children == ("category:geometry", "category:lights")

            geom_node = snapshot.node("category:geometry")
            assert geom_node.kind == "category"
            assert geom_node.parent_key == "scene:root"
            with pytest.raises(ValueError, match="not selectable"):
                outliner.selection_for_key("category:geometry")

            # Qt tree expands Scene and Geometry by default and keeps Geometry non-selectable.
            scene_index = outliner_widget.model.index_for_key("scene:root")
            geom_index = outliner_widget.model.index_for_key("category:geometry")
            assert outliner_widget.tree.isExpanded(scene_index)
            assert outliner_widget.tree.isExpanded(geom_index)
            assert not bool(outliner_widget.model.flags(geom_index) & Qt.ItemFlag.ItemIsSelectable)
            assert bool(outliner_widget.model.flags(scene_index) & Qt.ItemFlag.ItemIsSelectable)
            assert outliner_widget._selection_from_indexes((geom_index,)) is None

            # Selecting Scene root via Qt emits node_kind="scene" and survives flush_visual_updates().
            scene_sel = outliner_widget._selection_from_indexes((scene_index,))
            assert scene_sel == outliner.selection_for_scene()
            assert scene_sel is not None
            assert scene_sel.node_kind == "scene"
            assert scene_sel.entity is None
            assert scene_sel.canonical_path == "/root"

            outliner_widget.focus_selection(scene_sel)
            assert outliner_widget.tree.currentIndex() == scene_index
            assert controller.selected_prim == scene_sel
            controller.flush_visual_updates()
            assert controller.selected_prim == scene_sel

            # Refreshing snapshot preserves default root expansion.
            outliner_widget.set_snapshot(outliner.snapshot())
            assert outliner_widget.tree.isExpanded(outliner_widget.model.index_for_key("scene:root"))
            assert outliner_widget.tree.isExpanded(outliner_widget.model.index_for_key("category:geometry"))
        finally:
            app.main_window.close()
    finally:
        scene.close()


def test_scene_root_component_panel_edit_zero_cow_and_usd_roundtrip(
    tmp_path: Path,
) -> None:
    class DemoSceneConfig(Component):
        def __init__(self, label: str = "initial") -> None:
            super().__init__()
            self._label = label

        @property
        def label(self) -> str:
            return self._label

        def set_label(self, value: str) -> None:
            self._label = value
            self._notify_changed()

        def clone(self) -> DemoSceneConfig:
            return DemoSceneConfig(self._label)

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"label": self._label}}

        @classmethod
        def on_deserialization(cls, payload: dict[str, Any]) -> DemoSceneConfig:
            return cls(str(payload["data"]["label"]))

    class DemoSceneConfigAdapter:
        display_name = "DemoSceneConfig"

        def __init__(self, comp_type: type[Component]) -> None:
            self.component_type = comp_type

        def add_reason(self, scene, entity, xform_node_id) -> str | None:
            del scene, entity, xform_node_id
            return None

        def create_component(self, scene, entity, xform_node_id) -> DemoSceneConfig:
            del scene, entity, xform_node_id
            return DemoSceneConfig()

        def create_session(
            self,
            component: Component,
            *,
            group_name: str,
            on_remove: Callable[[], None],
        ) -> ComponentGroupSession:
            assert isinstance(component, DemoSceneConfig)
            editor = StringEditor(
                StringParameter(
                    name=f"{group_name}.label",
                    label="Label",
                    value=component.label,
                ),
            )
            group = ParameterGroup(
                name=group_name,
                label=self.display_name,
                editors=(editor,),
                actions=(("Remove Component", on_remove),),
            )

            def commit(parameter: Parameter, value: object) -> None:
                if parameter.name == editor.parameter.name:
                    component.set_label(str(value))

            def sync() -> None:
                editor.set_value(component.label, notify=False)

            return ComponentGroupSession(
                component=component,
                group=group,
                commit=commit,
                sync=sync,
                close=lambda: None,
            )

        def build_guides(
            self,
            component: Component,
            *,
            active_token: object = None,
        ) -> tuple[GuideDrawRecord, ...]:
            del component, active_token
            return ()

        def create_gizmo_target(self, pick: GuidePickResult) -> ComponentGizmoTarget | None:
            del pick
            return None

    with ExitStack() as stack:
        stack.enter_context(
            _temporary_component_and_adapter(
                DemoSceneConfig,
                type_id="test_101_2.scene_config",
                allowed_targets=("scene",),
                adapter_factory=DemoSceneConfigAdapter,
            ),
        )
        scene = ls.Scene()
        stack.callback(scene.close)
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        assert box._owned_geo_domain is None
        app = lev07.create_application(scene, argv=["test_scene_root_component"])
        stack.callback(app.main_window.close)
        layout = app.main_window.editor_layout
        controller = layout.controller
        binding = controller.parameter_binding
        panel_widget = layout.parameter_panel_widget

        scene_sel = controller.outliner.selection_for_scene()
        controller.on_prim_selected(scene_sel)

        # No Transform or Material groups on /root; Add Component button is visible.
        assert [group.name for group in controller.parameter_panel.groups] == []
        assert binding.material_slot_rows(scene_sel) == ()
        assert panel_widget.findChild(QPushButton, "component_add_button") is not None

        # Add Component filtering allows scene-only and blocks entity/node components.
        entries = {entry.type_id: entry for entry in binding.component_add_entries(scene_sel)}
        assert entries["test_101_2.scene_config"].reason is None
        assert entries["lambdasim.gripper_slot"].reason == "仅支持 entity, node 节点"

        # Commit transform parameter on scene root raises ValueError.
        with pytest.raises(ValueError, match="scene root has no transform"):
            binding.commit(
                scene_sel,
                StringParameter(name="transform.space", label="Gizmo Space", value="world"),
                "local",
            )

        # Add scene-root component, edit field, verify 0 COW and USD round-trip.
        added = binding.add_component("test_101_2.scene_config", scene_sel)
        assert isinstance(added, DemoSceneConfig)
        assert added.entity is None
        assert added.xform_node_id is None
        assert [group.name for group in controller.parameter_panel.groups] == ["component_0"]

        label_editor = _find_editor(controller, "component_0.label")
        label_editor.commit_user_value("edited_on_root")
        assert added.label == "edited_on_root"
        assert box._owned_geo_domain is None

        usd_path = tmp_path / "scene_root_comp.usda"
        scene.save_usd(usd_path)
        reloaded = ls.Scene.load_usd(usd_path)
        stack.callback(reloaded.close)
        restored = reloaded.get_components(entity=None, component_type=DemoSceneConfig)
        assert len(restored) == 1
        assert restored[0].label == "edited_on_root"

        # Remove component and confirm anti-resurrection on USD reload.
        binding.remove_component(added)
        assert scene.get_components(entity=None, component_type=DemoSceneConfig) == ()
        assert [group.name for group in controller.parameter_panel.groups] == []
        usd_removed_path = tmp_path / "scene_root_comp_removed.usda"
        scene.save_usd(usd_removed_path)
        reloaded_removed = ls.Scene.load_usd(usd_removed_path)
        stack.callback(reloaded_removed.close)
        assert reloaded_removed.get_components(entity=None, component_type=DemoSceneConfig) == ()


def test_scene_root_viewport_gizmo_hidden_ctrl_d_guide_pick_and_frame_selection() -> None:
    class SceneGuideComponent(Component):
        def __init__(self, target: tuple[float, float, float] = (4.0, 2.0, 0.5)) -> None:
            super().__init__()
            self.target = target

        def clone(self) -> SceneGuideComponent:
            return SceneGuideComponent(self.target)

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"target": list(self.target)}}

        @classmethod
        def on_deserialization(cls, payload: dict[str, Any]) -> SceneGuideComponent:
            raw = payload["data"]["target"]
            return cls((float(raw[0]), float(raw[1]), float(raw[2])))

    class _SceneGuideGizmoTarget:
        def __init__(self, comp: SceneGuideComponent) -> None:
            self._comp = comp

        @property
        def component(self) -> Component:
            return self._comp

        @property
        def highlight_token(self) -> object | None:
            return "scene_guide"

        @property
        def gizmo_mode(self) -> GizmoMode:
            return "translate"

        @property
        def gizmo_space(self) -> GizmoSpace:
            return "world"

        @property
        def gizmo_size_world(self) -> float | None:
            return 0.1

        def begin_drag(self) -> None:
            return None

        def end_drag(self) -> None:
            return None

        def gizmo_world_xform(self) -> ek.mat44:
            x, y, z = self._comp.target
            return ek.math.transform_from_euler(ek.vec3(x, y, z), ek.vec3(0.0, 0.0, 0.0))

        def apply_drag(self, world_xform: ek.mat44, *, operation) -> bool:
            del operation
            pos, _, _ = ek.math.transform_decompose(world_xform)
            self._comp.target = (float(pos[0]), float(pos[1]), float(pos[2]))
            return True

        def sync(self, scene, selected_prim, *, dragging: bool) -> bool:
            del dragging
            return (
                self._comp.scene is scene
                and selected_prim is not None
                and selected_prim.entity is None
                and selected_prim.xform_node_id is None
            )

    class SceneGuideAdapter:
        display_name = "SceneGuide"

        def __init__(self, comp_type: type[Component]) -> None:
            self.component_type = comp_type

        def add_reason(self, scene, entity, xform_node_id) -> str | None:
            del scene, entity, xform_node_id
            return None

        def create_component(self, scene, entity, xform_node_id) -> SceneGuideComponent:
            del scene, entity, xform_node_id
            return SceneGuideComponent()

        def create_session(
            self,
            component: Component,
            *,
            group_name: str,
            on_remove: Callable[[], None],
        ) -> ComponentGroupSession:
            group = ParameterGroup(
                name=group_name,
                label=self.display_name,
                editors=(),
                actions=(("Remove Component", on_remove),),
            )
            return ComponentGroupSession(
                component=component,
                group=group,
                commit=lambda _p, _v: None,
                sync=lambda: None,
                close=lambda: None,
            )

        def build_guides(
            self,
            component: Component,
            *,
            active_token: object | None = None,
        ) -> tuple[GuideDrawRecord, ...]:
            assert isinstance(component, SceneGuideComponent)
            cx, cy, cz = component.target
            pts = ((cx - 0.25, cy, cz), (cx + 0.25, cy, cz))
            return (
                GuideDrawRecord(
                    entity=None,
                    xform_node_id=None,
                    component=component,
                    guide=PolyLineGuide(name="scene_guide/axis", points=pts, edges=((0, 1),)),
                    world_points=pts,
                    selected=active_token == "scene_guide",
                ),
            )

        def create_gizmo_target(self, pick: GuidePickResult) -> ComponentGizmoTarget | None:
            assert isinstance(pick.component, SceneGuideComponent)
            return _SceneGuideGizmoTarget(pick.component)

    with _temporary_component_and_adapter(
        SceneGuideComponent,
        type_id="test_101_2.scene_guide",
        allowed_targets=("scene",),
        adapter_factory=SceneGuideAdapter,
    ):
        scene = ls.Scene()
        try:
            box = scene.add_visual(_LX_RAW_USDA, name="box")
            # GuideDrawRecord / GuidePickResult reject entity=None with non-None xform_node_id.
            dummy = SceneGuideComponent()
            with pytest.raises(ValueError, match="xform_node_id"):
                GuideDrawRecord(
                    entity=None,
                    xform_node_id=0,
                    component=dummy,
                    guide=PolyLineGuide(name="bad", points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), edges=((0, 1),)),
                    world_points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
                )
            with pytest.raises(ValueError, match="xform_node_id"):
                GuidePickResult(entity=None, xform_node_id=0, component=dummy, guide_name="bad")

            app = lev07.create_application(scene, argv=["test_scene_root_viewport"])
            try:
                layout = app.main_window.editor_layout
                controller = layout.controller
                scene_sel = controller.outliner.selection_for_scene()
                controller.on_prim_selected(scene_sel)

                # Selecting /root hides object gizmo and ignores Ctrl+D cleanly.
                assert controller.gizmo_selection is None
                assert controller.selected_object_gizmo.visible is False
                entity_count_before = len(scene.entities)
                app.main_window._duplicate_selected_entity()
                assert len(scene.entities) == entity_count_before

                # Without scene guides, F-key frames the entire scene around the box.
                assert controller.frame_selection(viewport_aspect=1.0) is True
                scene_framed_target = controller.viewport.camera.target
                assert abs(scene_framed_target[0]) < 1.0

                # Attach scene-root guide component, pick its guide, and verify focus + framing + Esc.
                comp = scene.add_component(SceneGuideComponent((4.0, 2.0, 0.5)), entity=None)
                records = controller.guide_records()
                assert len(records) == 1
                assert records[0].entity is None
                assert records[0].xform_node_id is None

                # Select box first, then pick scene-root guide -> focuses /root and activates component gizmo.
                controller.on_prim_selected(controller.outliner.selection_for_entity(box))
                pick = GuidePickResult(entity=None, xform_node_id=None, component=comp, guide_name="scene_guide/axis")
                focused_sel = controller.on_guide_pick(pick)
                assert focused_sel == scene_sel
                assert controller.selected_prim == scene_sel
                assert controller.component_gizmo.visible is True
                assert controller.selected_object_gizmo.visible is False

                layout._on_viewport_guide_picked(pick)
                assert layout.outliner_widget.tree.currentIndex() == layout.outliner_widget.model.index_for_key("scene:root")

                # F-key frames the focused scene-root guide around (4.0, 2.0, 0.5).
                assert controller.frame_selection(viewport_aspect=1.0) is True
                guide_framed_target = controller.viewport.camera.target
                assert isclose(guide_framed_target[0], 4.0, abs_tol=0.1)
                assert isclose(guide_framed_target[1], 2.0, abs_tol=0.1)
                assert isclose(guide_framed_target[2], 0.5, abs_tol=0.1)

                # Esc clears scene-root component gizmo target while keeping object gizmo hidden.
                controller.reset_gizmo_focus()
                assert controller.component_gizmo_target is None
                assert controller.component_gizmo.visible is False
                assert controller.gizmo_selection is None
                assert controller.selected_object_gizmo.visible is False
            finally:
                app.main_window.close()
        finally:
            scene.close()


def test_transform_gizmo_space_basic_zero_side_effects_and_idempotency() -> None:
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        rotated = ek.math.transform_from_euler(ek.vec3(0.5, -0.2, 0.1), ek.vec3(0.0, 0.0, 45.0))
        box.set_world_xform(rotated)
        assert box._owned_geo_domain is None

        app = lev07.create_application(scene, argv=["test_gizmo_space_basic"])
        try:
            controller = app.main_window.controller
            binding = controller.parameter_binding

            transform_events: list[tuple[ls.Entity, int | None]] = []
            visual_updates = 0

            def on_transform(entity: ls.Entity, node_id: int | None) -> None:
                transform_events.append((entity, node_id))

            def on_visual() -> None:
                nonlocal visual_updates
                visual_updates += 1

            controller.set_transform_changed_callback(on_transform)
            controller.set_gizmo_changed_callback(on_visual)

            box_sel = controller.outliner.selection_for_entity(box)
            controller.on_prim_selected(box_sel)
            transform_group = next(g for g in controller.parameter_panel.groups if g.name == "transform")
            assert [e.parameter.name for e in transform_group.editors] == [
                "transform.translate",
                "transform.rotate",
                "transform.scale",
                "transform.space",
            ]
            space_editor = _find_editor(controller, "transform.space")
            assert isinstance(space_editor, EnumEditor)
            assert space_editor.parameter.label == "Gizmo Space"
            assert [(opt.value, opt.label) for opt in space_editor.parameter.options] == [
                ("world", "World"),
                ("local", "Local"),
            ]
            assert space_editor.value == "world"
            assert controller.selected_object_gizmo.space == "world"

            visual_before = visual_updates
            before_xform = box.get_world_xform()

            # Switch World -> Local updates gizmo space without writing xform, COW, or transform callback.
            space_editor.commit_user_value("local")
            assert controller.selected_object_gizmo.space == "local"
            assert binding.gizmo_space_for(box) == "local"
            assert visual_updates == visual_before + 1
            assert transform_events == []
            assert _mat44_close(box.get_world_xform(), before_xform)
            assert box._owned_geo_domain is None

            # Re-committing same value is a no-op (no duplicate visual update or callback).
            visual_after_local = visual_updates
            assert binding.set_gizmo_space(box, None, "local") is False
            space_editor.commit_user_value("local")
            assert visual_updates == visual_after_local

            # Invalid space raises ValueError.
            with pytest.raises(ValueError, match="unsupported Gizmo space"):
                binding.set_gizmo_space(box, None, "screen")  # type: ignore[arg-type]
        finally:
            app.main_window.close()
    finally:
        scene.close()


def test_transform_gizmo_space_focus_isolation_memory_and_scene_switch_reset() -> None:
    scene = ls.Scene()
    scene2 = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        box2 = scene.add_visual(_LX_RAW_USDA, name="box2")
        box_b = scene2.add_visual(_LX_RAW_USDA, name="box_b")

        app = lev07.create_application(scene, argv=["test_gizmo_space_focus"])
        try:
            controller = app.main_window.controller
            binding = controller.parameter_binding

            # Single-click pick on child view 0: panel shows child mesh node, Gizmo focus stays at entity root.
            pick = ScenePickResult(
                object_id=controller.viewport.object_id_for(box),
                entity=box,
                view_id=0,
            )
            child_sel = controller.on_pick_result(pick)
            assert child_sel is not None
            child_node_id = child_sel.xform_node_id
            assert child_node_id is not None
            assert controller.gizmo_selection is not None
            assert controller.gizmo_selection.xform_node_id is None
            assert controller.selected_object_gizmo.space == "world"

            # Changing child node's space does NOT alter the Gizmo still focused on entity root.
            space_editor = _find_editor(controller, "transform.space")
            space_editor.commit_user_value("local")
            assert binding.gizmo_space_for(box, child_node_id) == "local"
            assert binding.gizmo_space_for(box, None) == "world"
            assert controller.selected_object_gizmo.space == "world"

            # Double-clicking child view 0 shifts Gizmo focus to child node and applies its "local" space.
            controller.on_viewport_double_click(pick)
            assert controller.gizmo_selection is not None
            assert controller.gizmo_selection.xform_node_id == child_node_id
            assert controller.selected_object_gizmo.space == "local"

            # Esc returns focus to entity root and restores root's "world" space.
            controller.reset_gizmo_focus()
            assert controller.gizmo_selection is not None
            assert controller.gizmo_selection.xform_node_id is None
            assert controller.selected_object_gizmo.space == "world"

            # Switching away to box2 and back remembers both root ("world") and child node ("local").
            controller.on_prim_selected(controller.outliner.selection_for_entity(box2))
            assert controller.selected_object_gizmo.space == "world"
            controller.on_prim_selected(controller.outliner.selection_for_entity(box, xform_node_id=child_node_id))
            assert controller.selected_object_gizmo.space == "local"
            assert _find_editor(controller, "transform.space").value == "local"
            controller.on_prim_selected(controller.outliner.selection_for_entity(box))
            assert controller.selected_object_gizmo.space == "world"
            assert _find_editor(controller, "transform.space").value == "world"

            # Switching scenes clears stored preferences.
            controller.viewport.set_scene(scene2)
            controller.sync()
            assert binding._transform_spaces == {}
            assert binding.gizmo_space_for(box_b) == "world"
        finally:
            app.main_window.close()
    finally:
        scene2.close()
        scene.close()


def test_transform_gizmo_space_mid_drag_and_context_menu_bidirectional_sync() -> None:
    with ExitStack() as stack:
        scene = ls.Scene()
        stack.callback(scene.close)
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        box.set_world_xform(
            ek.math.transform_from_euler(ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 30.0)),
        )
        app = lev07.create_application(scene, argv=["test_gizmo_space_drag_sync"])
        stack.callback(app.main_window.close)
        controller = app.main_window.controller
        viewport = controller.viewport
        binding = controller.parameter_binding

        box_sel = controller.outliner.selection_for_entity(box)
        controller.on_prim_selected(box_sel)
        assert controller.component_gizmo.space == "local"

        # Frame the scene and find a screen point hitting the +X translate handle of selected_object_gizmo.
        viewport.frame_scene(viewport_aspect=1.0)
        width, height = 600, 600
        start_px: tuple[float, float] | None = None
        for dist in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            sx, sy = _project_world_to_screen(viewport, (dist, 0.0, 0.0), width, height)
            if viewport.update_gizmo_hover(sx, sy, width, height) == "x":
                start_px = (sx, sy)
                break
        assert start_px is not None

        # Begin a real Gizmo drag and move +40px along screen X.
        assert viewport.begin_gizmo_drag(start_px[0], start_px[1], width, height) is True
        controller.on_gizmo_drag_started()
        assert controller.selected_object_gizmo.dragging is True
        viewport.update_gizmo_drag(start_px[0] + 40.0, start_px[1], width, height)
        dragged_xform = box.get_world_xform()
        assert not _mat44_close(
            dragged_xform,
            ek.math.transform_from_euler(ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 30.0)),
            abs_tol=1e-4,
        )

        # Switching space from the panel mid-drag cleanly ends drag, preserves pose, and switches space.
        transform_events_after_drag: list[tuple[ls.Entity, int | None]] = []
        controller.set_transform_changed_callback(
            lambda entity, node_id: transform_events_after_drag.append((entity, node_id)),
        )
        space_editor = _find_editor(controller, "transform.space")
        space_editor.commit_user_value("local")

        assert controller.selected_object_gizmo.dragging is False
        assert controller.selected_object_gizmo.space == "local"
        assert binding.gizmo_space_for(box) == "local"
        assert _mat44_close(box.get_world_xform(), dragged_xform)
        assert transform_events_after_drag == []
        assert controller.component_gizmo.space == "local"

        # Viewport right-click context menu path syncs back into panel and preference table.
        controller._set_gizmo_space(controller.selected_object_gizmo, "world")
        assert controller.selected_object_gizmo.space == "world"
        assert binding.gizmo_space_for(box) == "world"
        assert space_editor.value == "world"
        assert controller.component_gizmo.space == "local"

        controller._set_gizmo_space(controller.selected_object_gizmo, "local")
        assert controller.selected_object_gizmo.space == "local"
        assert binding.gizmo_space_for(box) == "local"
        assert space_editor.value == "local"
        assert controller.component_gizmo.space == "local"
