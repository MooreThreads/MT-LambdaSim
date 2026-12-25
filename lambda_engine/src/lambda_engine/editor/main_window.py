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

"""Top-level LambdaEngine v0.7 editor MainWindow."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QMainWindow, QWidget

from lambdasim.scene.scene import Scene

from ..ui.qt_menu_bar import QtMenuBarProjection
from ..ui.ui_scale import DEFAULT_UI_SCALE, UiScaleController, scaled_font
from ..system_module import SystemModule
from ..viewport_manager import ViewportManager
from .layout import EditorLayout
from .light_gizmo import scene_light_for_entity
from .qt_viewport import QtViewportWidget
from .scene_viewport_controller import SceneViewportController
from .viewport import SceneViewport

WINDOW_OBJECT_NAME = "lambda_engine_v07_main_window"


def _active_system_module() -> SystemModule | None:
    try:
        return SystemModule.instance()
    except RuntimeError:
        return None


class MainWindow(QMainWindow):
    """Main editor window owning EditorLayout, TopMenuBar projection, and Ctrl+D clone."""

    def __init__(
        self,
        *,
        viewport_id: str = "viewport",
        ui_scale: float = DEFAULT_UI_SCALE,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        manager = ViewportManager.get_instance()
        system_module = _active_system_module()
        if not manager.has_viewport(viewport_id):
            manager.create_viewport(viewport_id=viewport_id)
        manager.get_viewport(viewport_id)
        if system_module is not None:
            system_module.set_primary_viewport(viewport_id)

        self._viewport_manager = manager
        self._viewport_id = viewport_id
        self.setObjectName(WINDOW_OBJECT_NAME)
        self.setWindowTitle("Lambda Engine v0.7")
        self.resize(1100, 720)
        self._base_font = self.font()
        self._ui_scale = UiScaleController(ui_scale, parent=self)

        self._editor_layout = EditorLayout(
            viewport_id=viewport_id,
            ui_scale=self._ui_scale,
            parent=self,
        )
        self.setCentralWidget(self._editor_layout)

        self._menu_projection: QtMenuBarProjection | None = None
        if system_module is not None:
            self._menu_projection = QtMenuBarProjection(
                system_module.top_menu_bar,
                self,
                tab_pane_font=scaled_font(self._base_font, ui_scale),
            )
        self._ui_scale.scale_changed.connect(self._apply_ui_scale)
        self._install_ui_scale_shortcuts()
        self._install_scene_edit_shortcuts()
        self._apply_ui_scale(self._ui_scale.scale)

    def _install_ui_scale_shortcuts(self) -> None:
        shortcuts = (
            ("Ctrl++", self._ui_scale.increase),
            ("Ctrl+=", self._ui_scale.increase),
            ("Ctrl+Shift+=", self._ui_scale.increase),
            ("Ctrl+-", self._ui_scale.decrease),
            ("Ctrl+0", self._ui_scale.reset),
        )
        self._ui_scale_shortcuts: list[QShortcut] = []
        for sequence, callback in shortcuts:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(callback)
            self._ui_scale_shortcuts.append(shortcut)

    def _install_scene_edit_shortcuts(self) -> None:
        self._scene_edit_shortcuts: list[QShortcut] = []
        for widget in (
            self._editor_layout.viewport_widget,
            self._editor_layout.outliner_widget,
        ):
            shortcut = QShortcut(QKeySequence("Ctrl+D"), widget)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._duplicate_selected_entity)
            self._scene_edit_shortcuts.append(shortcut)

    def _duplicate_selected_entity(self) -> None:
        """Clone the currently selected Entity via Scene.clone_entity()."""
        controller = self.controller
        selection = controller.selected_prim
        if selection is None or selection.entity is None:
            return
        scene = self.viewport.scene
        if scene is None or scene.finalized:
            return

        source = selection.entity
        if selection.node_kind == "light":
            resolved = scene_light_for_entity(scene, source)
            if resolved is None:
                return
            _, source_light = resolved
            clone = scene.add_light(
                replace(source_light),
                name=self._next_clone_name(scene, source.name),
            )
            layout = self._editor_layout
            layout._notify_scene_lights_changed(scene)
            layout.outliner_widget.set_snapshot(layout.outliner.snapshot())
            clone_selection = layout.outliner.selection_for_entity(clone)
            layout.outliner_widget.focus_selection(clone_selection)
            return

        clone = scene.clone_entity(
            source,
            name=self._next_clone_name(scene, source.name),
        )
        self.viewport_widget.sync_scene()
        layout = self._editor_layout
        layout.outliner_widget.set_snapshot(layout.outliner.snapshot())
        clone_selection = layout.outliner.selection_for_entity(clone)
        layout.outliner_widget.focus_selection(clone_selection)
        layout.sync_material_assets()

    @staticmethod
    def _next_clone_name(scene: Scene, source_name: str) -> str:
        existing_names = {entity.name for entity in scene.entities}
        base_name = f"{source_name}_copy"
        if base_name not in existing_names:
            return base_name
        index = 2
        while f"{base_name}_{index}" in existing_names:
            index += 1
        return f"{base_name}_{index}"

    def _apply_ui_scale(self, scale: float) -> None:
        self.setFont(scaled_font(self._base_font, scale))
        if self._menu_projection is not None:
            self._menu_projection.set_tab_pane_font(
                scaled_font(self._base_font, scale),
            )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._menu_projection is not None:
            self._menu_projection.close()
        self._editor_layout._close_managed_viewports()
        super().closeEvent(event)

    @property
    def editor_layout(self) -> EditorLayout:
        return self._editor_layout

    @property
    def viewport(self) -> SceneViewport:
        return self._editor_layout.viewport

    @property
    def controller(self) -> SceneViewportController:
        return self._editor_layout.controller

    @property
    def viewport_widget(self) -> QtViewportWidget:
        return self._editor_layout.viewport_widget

    @property
    def ui_scale(self) -> UiScaleController:
        return self._ui_scale


__all__ = [
    "MainWindow",
    "WINDOW_OBJECT_NAME",
]
