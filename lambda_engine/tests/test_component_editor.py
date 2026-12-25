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

"""L2 tests for ComponentEditorAdapter, Add Component picker, and ParameterPanel lifecycle."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from math import isclose
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QLineEdit, QListWidget, QPushButton

import lambda_engine as lev07
from lambda_engine.log_service import LogService
from lambda_engine.ui.parameter_panel import ParameterPanel
from lambda_engine.editor.qt_parameter_panel import QtParameterPanelWidget
from lambda_engine.widgets.list_parameter import QtListParameterWidget
import lambdasim as ls
from lambdasim.components import Component, GripperSlotComponent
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
def _temporary_component_class(
    cls: type[Component],
    *,
    type_id: str,
    allow_multiple: bool = False,
    allowed_targets: tuple[str, ...] = ("entity", "node"),
) -> Iterator[type[Component]]:
    registered = ls.component(
        type_id=type_id,
        allow_multiple=allow_multiple,
        allowed_targets=allowed_targets,  # type: ignore[arg-type]
    )(cls)
    try:
        yield registered
    finally:
        component_registry._COMPONENTS_BY_ID.pop(type_id, None)
        component_registry._COMPONENTS_BY_TYPE.pop(registered, None)


def test_component_add_entries_filtering_and_availability_rules() -> None:
    class EntityOnlyComponent(Component):
        def clone(self) -> Component:
            return EntityOnlyComponent()

        @classmethod
        def on_deserialization(cls, payload: Any) -> Component:
            del payload
            return cls()

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {}}

    class SceneOnlyComponent(Component):
        def clone(self) -> Component:
            return SceneOnlyComponent()

        @classmethod
        def on_deserialization(cls, payload: Any) -> Component:
            del payload
            return cls()

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {}}

    class RequiredArgComponent(Component):
        def __init__(self, required_name: str) -> None:
            super().__init__()
            self.required_name = required_name

        def clone(self) -> Component:
            return RequiredArgComponent(self.required_name)

        @classmethod
        def on_deserialization(cls, payload: Any) -> Component:
            return cls(str(payload["data"]["name"]))

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"name": self.required_name}}

    with (
        _temporary_component_class(
            EntityOnlyComponent,
            type_id="test.entity_only",
            allow_multiple=False,
            allowed_targets=("entity",),
        ),
        _temporary_component_class(
            SceneOnlyComponent,
            type_id="test.scene_only",
            allow_multiple=False,
            allowed_targets=("scene",),
        ),
        _temporary_component_class(
            RequiredArgComponent,
            type_id="test.required_arg",
            allow_multiple=False,
            allowed_targets=("entity", "node"),
        ),
    ):
        scene = ls.Scene()
        try:
            box = scene.add_visual(_LX_RAW_USDA, name="box")
            app = lev07.create_application(scene, argv=["test_add_entries"])
            try:
                controller = app.main_window.controller
                binding = controller.parameter_binding
                entity_sel = controller.outliner.selection_for_entity(box)
                node_sel = controller.outliner.selection_for_entity(box, xform_node_id=0)

                # Enumeration matches ls.components.list_component_types().
                all_entries = binding.component_add_entries(node_sel)
                entry_by_id = {entry.type_id: entry for entry in all_entries}
                registered_ids = {cls.type_id for cls in ls.components.list_component_types()}
                assert set(entry_by_id) == registered_ids
                assert entry_by_id["lambdasim.gripper_slot"].display_name == "GripperSlot"
                assert entry_by_id["lambdasim.gripper_slot"].reason is None

                # Substring filter matches display_name and type_id case-insensitively.
                filtered = binding.component_add_entries(node_sel, query="GRIP")
                assert [e.type_id for e in filtered] == ["lambdasim.gripper_slot"]
                assert binding.component_add_entries(node_sel, query="nonexistent_xyz") == ()

                # Target restrictions and missing adapter/zero-arg checks.
                scene_sel = controller.outliner.selection_for_scene()
                assert entry_by_id["test.entity_only"].reason == "仅支持 entity 节点"
                assert binding.component_add_reason("test.entity_only", entity_sel) is None
                assert entry_by_id["test.scene_only"].reason == "仅支持 scene 节点"
                assert binding.component_add_reason("test.scene_only", entity_sel) == "仅支持 scene 节点"
                assert binding.component_add_reason("test.scene_only", scene_sel) is None
                assert binding.component_add_reason("test.entity_only", scene_sel) == "仅支持 entity 节点"
                assert (
                    binding.component_add_reason("lambdasim.gripper_slot", scene_sel)
                    == "仅支持 entity, node 节点"
                )
                assert entry_by_id["test.required_arg"].reason == "缺少编辑器适配器"

                # Adding GripperSlotComponent once disables duplicate addition on the same node.
                added = binding.add_component("lambdasim.gripper_slot", node_sel)
                assert isinstance(added, GripperSlotComponent)
                assert binding.component_add_reason("lambdasim.gripper_slot", node_sel) == "当前节点已添加"
                with pytest.raises(ValueError, match="当前节点已添加"):
                    binding.add_component("lambdasim.gripper_slot", node_sel)

                # Non-rigid scaled node rejects GripperSlotComponent with a concrete reason.
                scaled_box = scene.add_visual(_LX_RAW_USDA, name="scaled_box")
                scaled_box.set_world_xform(
                    ek.math.transform_compose(
                        ek.vec3(0.0, 0.0, 0.0),
                        ek.quat(0.0, 0.0, 0.0, 1.0),
                        ek.vec3(2.0, 1.0, 1.0),
                    ),
                )
                scaled_sel = controller.outliner.selection_for_entity(scaled_box, xform_node_id=0)
                scaled_reason = binding.component_add_reason("lambdasim.gripper_slot", scaled_sel)
                assert scaled_reason is not None
                assert "without scaling" in scaled_reason
                with pytest.raises(ValueError, match="without scaling"):
                    binding.add_component("lambdasim.gripper_slot", scaled_sel)
            finally:
                app.main_window.close()
        finally:
            scene.close()


def test_qt_add_component_slots_editing_zero_cow_and_remove_anti_resurrection(
    tmp_path: Path,
) -> None:
    scene = ls.Scene()
    reloaded: ls.Scene | None = None
    reloaded_after_remove: ls.Scene | None = None
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        orig_geo_domain = box.geo_domain
        assert box._owned_geo_domain is None
        app = lev07.create_application(scene, argv=["test_qt_component_panel"])
        try:
            layout = app.main_window.editor_layout
            controller = layout.controller
            panel_widget = layout.parameter_panel_widget
            node_sel = controller.outliner.selection_for_entity(box, xform_node_id=0)

            # No selection -> no component footer.
            assert panel_widget.findChild(QPushButton, "component_add_button") is None

            # Material selection -> no component footer.
            mat = scene.create_material(name="TempMat")
            controller.select_material(mat)
            assert panel_widget.findChild(QPushButton, "component_add_button") is None

            # Select /Box node -> Add Component button is visible.
            controller.on_prim_selected(node_sel)
            add_btn = panel_widget.findChild(QPushButton, "component_add_button")
            search = panel_widget.findChild(QLineEdit, "component_add_search")
            results = panel_widget.findChild(QListWidget, "component_add_results")
            error_label = panel_widget.findChild(QLabel, "component_add_error")
            assert add_btn is not None and search is not None and results is not None
            assert error_label is not None
            assert not add_btn.isHidden()
            assert search.isHidden()
            assert results.isHidden()

            # Click Add Component -> opens search & shows GripperSlot enabled.
            add_btn.click()
            assert add_btn.isHidden()
            assert not search.isHidden()
            assert not results.isHidden()
            search.setText("grip")
            assert results.count() == 1
            item = results.item(0)
            assert item is not None
            assert item.text() == "GripperSlot"
            assert item.data(Qt.ItemDataRole.UserRole) == "lambdasim.gripper_slot"
            assert item.flags() != Qt.ItemFlag.NoItemFlags

            # Cancel via _close_component_search restores button; reopen and submit via Return.
            panel_widget._close_component_search()
            assert not add_btn.isHidden()
            assert search.isHidden()
            add_btn.click()
            search.setText("GripperSlot")
            search.returnPressed.emit()

            comp = box.get_component(GripperSlotComponent, xform_node_id=0)
            assert comp is not None
            assert len(comp) == 0

            # Reopen Add Component -> GripperSlot is now disabled with reason and tooltip.
            add_btn2 = panel_widget.findChild(QPushButton, "component_add_button")
            results2 = panel_widget.findChild(QListWidget, "component_add_results")
            error2 = panel_widget.findChild(QLabel, "component_add_error")
            assert add_btn2 is not None and results2 is not None and error2 is not None
            add_btn2.click()
            disabled_items = [
                results2.item(idx)
                for idx in range(results2.count())
                if results2.item(idx).data(Qt.ItemDataRole.UserRole) == "lambdasim.gripper_slot"
            ]
            assert len(disabled_items) == 1
            assert disabled_items[0].text() == "GripperSlot — 当前节点已添加"
            assert disabled_items[0].toolTip() == "当前节点已添加"
            assert disabled_items[0].flags() == Qt.ItemFlag.NoItemFlags

            # Submitting an unavailable type displays error and writes LogService.
            panel_widget._submit_component("lambdasim.gripper_slot")
            assert not error2.isHidden()
            assert "当前节点已添加" in error2.text()
            assert any(
                record.operation == "add_component"
                for record in app.system_module.log_service.records()
            )
            panel_widget._close_component_search()

            # ParameterPanel renders Slots QtListParameterWidget and Remove Component button.
            list_widgets = panel_widget.findChildren(QtListParameterWidget)
            assert len(list_widgets) == 1
            slots_widget = list_widgets[0]
            remove_btn = panel_widget.findChild(QPushButton, "parameter_action_component_0_0")
            assert remove_btn is not None
            assert remove_btn.text() == "Remove Component"

            # Click "+" twice in QtListParameterWidget (must not trigger Qt re-entrancy rebuild).
            slots_widget._append.click()
            slots_widget._append.click()
            assert len(comp) == 2
            assert isclose(comp.get_slot(0).up_range, 0.2, abs_tol=1e-6)
            assert not slots_widget._disposed

            # Edit slot 0 via ListEditor while testing non-Euler preservation on rotated slot 1.
            comp.set_slot(
                1,
                ls.robotics.GripperSlot(
                    center=ek.vec3(-0.147, 0.0, 0.129),
                    forward=ek.vec3(0.0, 0.0, -1.0),
                    span_axis=ek.vec3(-1.0, 0.0, 0.0),
                    up_range=0.15,
                    slot_input_angle=60.0,
                    LR=1,
                    GroupName="group_a",
                ),
            )
            rows = slots_widget.editor.value
            assert len(rows) == 2
            assert rows[1].LR == 1
            assert rows[1].GroupName == "group_a"

            # Update slot 1 center only: exact forward & span_axis must stay intact.
            rows[1].center = ek.vec3(-0.15, 0.02, 0.13)
            slots_widget.editor.set_item(1, rows[1])
            updated_slot1 = comp.get_slot(1)
            assert isclose(float(updated_slot1.center[0]), -0.15, abs_tol=1e-6)
            assert isclose(float(updated_slot1.center[1]), 0.02, abs_tol=1e-6)
            assert isclose(float(updated_slot1.forward[2]), -1.0, abs_tol=1e-6)
            assert isclose(float(updated_slot1.span_axis[0]), -1.0, abs_tol=1e-6)

            # Edit slot 0 fields via ListEditor.
            rows = slots_widget.editor.value
            rows[0].center = ek.vec3(0.138, 0.0, 0.13)
            rows[0].up_range = 0.18
            rows[0].slot_input_angle = 45.0
            rows[0].LR = 0
            rows[0].GroupName = "left_side"
            slots_widget.editor.set_item(0, rows[0])
            assert isclose(comp.get_slot(0).up_range, 0.18, abs_tol=1e-6)
            assert isclose(comp.get_slot(0).slot_input_angle, 45.0, abs_tol=1e-6)
            assert comp.get_slot(0).GroupName == "left_side"

            # Save USD with 2 slots, then test "-" and "Clear" buttons.
            saved_with_slots = scene.save_usd(tmp_path / "with_slots.usda", overwrite=True)
            slots_widget._remove.click()
            assert len(comp) == 1
            slots_widget._clear.click()
            assert len(comp) == 0

            # Zero GeoDomain COW throughout all component additions and slot edits.
            assert box._owned_geo_domain is None
            assert box.geo_domain is orig_geo_domain

            # Reload saved USD into editor, click Remove Component, save again -> anti-resurrection.
            reloaded = ls.Scene.load_usd(saved_with_slots)
            layout.viewport.set_scene(reloaded)
            reloaded_box = reloaded.get_entity("box")
            reloaded_comp = reloaded_box.get_component(GripperSlotComponent, xform_node_id=0)
            assert reloaded_comp is not None and len(reloaded_comp) == 2

            reloaded_sel = controller.outliner.selection_for_entity(reloaded_box, xform_node_id=0)
            controller.on_prim_selected(reloaded_sel)
            remove_btn2 = panel_widget.findChild(QPushButton, "parameter_action_component_0_0")
            assert remove_btn2 is not None
            remove_btn2.click()
            assert reloaded_box.get_component(GripperSlotComponent, xform_node_id=0) is None
            assert panel_widget.findChild(QPushButton, "parameter_action_component_0_0") is None

            saved_removed = reloaded.save_usd(tmp_path / "after_remove.usda", overwrite=True)
            reloaded_after_remove = ls.Scene.load_usd(saved_removed)
            assert (
                reloaded_after_remove.get_entity("box").get_component(
                    GripperSlotComponent,
                    xform_node_id=0,
                )
                is None
            )
        finally:
            app.main_window.close()
    finally:
        if reloaded_after_remove is not None:
            reloaded_after_remove.close()
        if reloaded is not None:
            reloaded.close()
        scene.close()


def test_unadapted_custom_component_fallback_card_and_multi_instance_labels() -> None:
    class MarkerComponent(Component):
        def clone(self) -> Component:
            return MarkerComponent()

        @classmethod
        def on_deserialization(cls, payload: Any) -> Component:
            del payload
            return cls()

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {}}

    with _temporary_component_class(
        MarkerComponent,
        type_id="test.marker",
        allow_multiple=True,
        allowed_targets=("entity", "node"),
    ):
        scene = ls.Scene()
        try:
            box = scene.add_visual(_LX_RAW_USDA, name="box")
            app = lev07.create_application(scene, argv=["test_fallback_card"])
            try:
                layout = app.main_window.editor_layout
                controller = layout.controller
                binding = controller.parameter_binding
                panel = layout.parameter_panel
                panel_widget = layout.parameter_panel_widget
                node_sel = controller.outliner.selection_for_entity(box, xform_node_id=0)
                controller.on_prim_selected(node_sel)

                first = binding.add_component("test.marker", node_sel)
                second = binding.add_component("test.marker", node_sel)
                assert isinstance(first, MarkerComponent)
                assert isinstance(second, MarkerComponent)

                comp_groups = [group for group in panel.groups if group.name.startswith("component_")]
                assert [group.label for group in comp_groups] == ["Marker #1", "Marker #2"]
                assert comp_groups[0].editors[0].parameter.editable is False
                assert comp_groups[0].editors[0].value == "test.marker"

                # Remove first marker via its Remove Component button.
                remove_first = panel_widget.findChild(QPushButton, "parameter_action_component_0_0")
                assert remove_first is not None
                remove_first.click()
                remaining = box.get_components(xform_node_id=0, component_type=MarkerComponent)
                assert remaining == (second,)
                comp_groups = [group for group in panel.groups if group.name.startswith("component_")]
                assert [group.label for group in comp_groups] == ["Marker"]
            finally:
                app.main_window.close()
        finally:
            scene.close()


def test_qt_parameter_panel_validates_component_callback_pairing() -> None:
    app = lev07.create_application(argv=["test_callback_pairing"])
    try:
        panel = ParameterPanel()
        with pytest.raises(ValueError, match="supplied together"):
            QtParameterPanelWidget(panel, on_list_components=lambda _s, _q: ())
        with pytest.raises(ValueError, match="supplied together"):
            QtParameterPanelWidget(panel, on_add_component=lambda _t, _s: None)  # type: ignore[arg-type,return-value]
        with pytest.raises(TypeError, match="callable"):
            QtParameterPanelWidget(
                panel,
                on_list_components="bad",  # type: ignore[arg-type]
                on_add_component="bad",  # type: ignore[arg-type]
            )
        widget = QtParameterPanelWidget(panel, log_service=LogService())
        widget.close()
    finally:
        app.main_window.close()
