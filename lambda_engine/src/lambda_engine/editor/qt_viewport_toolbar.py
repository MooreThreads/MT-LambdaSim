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

"""Qt overlay toolbar projecting v0.7 ViewportRenderTask state."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QHBoxLayout, QMenu, QToolButton, QWidget

from ..ui.ui_scale import UiScaleController
from .viewport_render_session import ViewportRenderMode
from .viewport_render_task import ViewportRenderTask, ViewportViewSource


class QtViewportToolbarOverlay(QWidget):
    """Project View Select, Purpose, Grid, and Render Mode controls over the viewport."""

    grid_visibility_requested = Signal(bool)

    def __init__(
        self,
        task: ViewportRenderTask,
        *,
        ui_scale: UiScaleController,
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        if not isinstance(task, ViewportRenderTask):
            raise TypeError("task must be a ViewportRenderTask")
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be a UiScaleController")
        self._task = task
        self._ui_scale = ui_scale
        self._grid_visible = True
        self._grid_action: QAction | None = None
        self.setObjectName("viewport_toolbar_overlay")
        self._view_button = self._make_button("View Select")
        self._render_button = self._make_button("Render")
        self._view_menu = QMenu(self._view_button)
        self._render_menu = QMenu(self._render_button)
        self._view_button.setMenu(self._view_menu)
        self._render_button.setMenu(self._render_menu)
        self._view_menu.aboutToShow.connect(self.sync_from_task)
        self._render_menu.aboutToShow.connect(self.sync_from_task)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(self._ui_scale.px(4))
        layout.addWidget(self._view_button)
        layout.addWidget(self._render_button)
        parent.installEventFilter(self)
        self.sync_from_task()
        self._position_overlay()
        self.show()

    @property
    def view_button(self) -> QToolButton:
        return self._view_button

    @property
    def render_button(self) -> QToolButton:
        return self._render_button

    def set_grid_visible(self, visible: bool) -> None:
        self._grid_visible = visible
        if self._grid_action is not None:
            self._grid_action.setChecked(visible)

    def sync_from_task(self) -> None:
        self._rebuild_view_menu()
        self._rebuild_render_menu()
        self._view_button.setText(self._task.view_source.display_name)
        render_text = (
            "OpenGL" if self._task.render_mode == "opengl" else "Lambda Render"
        )
        self._render_button.setText(render_text)
        self.adjustSize()
        self._position_overlay()

    def eventFilter(self, watched: QWidget, event: QEvent) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._position_overlay()
        return super().eventFilter(watched, event)

    def _make_button(self, text: str) -> QToolButton:
        button = QToolButton(self)
        button.setText(text)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setStyleSheet(
            "QToolButton { color: #d0d0d0; background: #292929; "
            "border: 1px solid #3a3a3a; padding: 3px 8px; }"
            "QToolButton:hover { background: #343434; }",
        )
        return button

    def _rebuild_view_menu(self) -> None:
        self._view_menu.clear()
        camera_menu = self._view_menu.addMenu("Camera")
        free_source: ViewportViewSource | None = None
        for source in self._task.available_view_sources:
            if source.kind == "free":
                free_source = source
                continue
            action = camera_menu.addAction(
                f"{source.display_name}  {source.camera_path}",
            )
            action.setData(source.camera_path)
            action.setToolTip(source.camera_path or "")
            action.setCheckable(True)
            action.setChecked(source == self._task.view_source)
            action.triggered.connect(
                lambda _checked=False, selected=source: (
                    self._on_view_source_selected(selected)
                ),
            )
        camera_menu.setEnabled(bool(camera_menu.actions()))
        if free_source is None:
            raise RuntimeError("available_view_sources must contain Free")
        free_action = self._view_menu.addAction("Free")
        free_action.setData(free_source)
        free_action.setCheckable(True)
        free_action.setChecked(free_source == self._task.view_source)
        free_action.triggered.connect(
            lambda _checked=False, selected=free_source: (
                self._on_view_source_selected(selected)
            ),
        )
        self._view_menu.addSeparator()
        purpose_menu = self._view_menu.addMenu("Show By Purpose")
        for purpose in ("render", "proxy", "guide"):
            action = purpose_menu.addAction(purpose.title())
            action.setData(purpose)
            action.setCheckable(True)
            action.setChecked(purpose in self._task.viewport.display_purposes)
            action.triggered.connect(
                lambda checked, selected=purpose: self._on_purpose_toggled(selected, checked),
            )
        self._grid_action = self._view_menu.addAction("Show Grid")
        self._grid_action.setCheckable(True)
        self._grid_action.setChecked(self._grid_visible)
        self._grid_action.setEnabled(self._task.render_mode == "opengl")
        self._grid_action.triggered.connect(
            lambda checked: self.grid_visibility_requested.emit(checked),
        )

    def _on_purpose_toggled(self, purpose: str, checked: bool) -> None:
        selected = set(self._task.viewport.display_purposes)
        if checked:
            selected.add(purpose)
        else:
            selected.remove(purpose)
        self._task.viewport.set_display_purposes(tuple(selected))
        self._task.request_repaint()

    def _rebuild_render_menu(self) -> None:
        self._render_menu.clear()
        labels = {
            "opengl": "OpenGL",
            "lambda_render": "Lambda Render",
        }
        for mode in self._task.available_render_modes:
            action = QAction(labels[mode], self._render_menu)
            action.setData(mode)
            action.setCheckable(True)
            action.setChecked(mode == self._task.render_mode)
            action.triggered.connect(
                lambda _checked=False, selected=mode: (
                    self._on_render_mode_selected(selected)
                ),
            )
            self._render_menu.addAction(action)

    def _on_view_source_selected(self, source: ViewportViewSource) -> None:
        self._task.set_view_source(source)
        self.sync_from_task()
        self._task.request_repaint()

    def _on_render_mode_selected(self, mode: ViewportRenderMode) -> None:
        self._task.set_render_mode(mode)
        self.sync_from_task()
        self._task.request_repaint()

    def _position_overlay(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        size = self.sizeHint()
        self.setGeometry(
            max(0, parent.width() - size.width() - self._ui_scale.px(8)),
            self._ui_scale.px(8),
            size.width(),
            size.height(),
        )


__all__ = ["QtViewportToolbarOverlay"]
