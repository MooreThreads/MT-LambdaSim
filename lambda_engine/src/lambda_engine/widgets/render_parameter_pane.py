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

"""Qt view for the application-level RenderParameterRegistry."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lambda_engine.ui.parameter_panel import ParameterGroup
from lambda_engine.ui.render_parameters import RenderParameterRegistry

from .parameter_adapters import QtParameterAdapter
from lambda_engine.ui.ui_scale import UiScaleController, scaled_font


_RENDER_PARAMETER_TEXT_COLOR = "#b8b8b8"


class QtRenderParameterPaneWidget(QWidget):
    """Render groups owned by a :class:`RenderParameterRegistry`."""

    def __init__(
        self,
        registry: RenderParameterRegistry,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not isinstance(registry, RenderParameterRegistry):
            raise TypeError("registry must be a RenderParameterRegistry")
        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._registry = registry
        self._ui_scale = ui_scale
        self._adapter = QtParameterAdapter()
        self._base_font = self.font()
        self._expanded_groups: dict[str, bool] = {}
        self._root_layout = QVBoxLayout(self)
        self._root_layout.addStretch(1)
        self.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self._registry.subscribe_structure(self.rebuild)
        self._registry.subscribe_value(self._on_value_changed)
        self.set_ui_scale(self._ui_scale.scale)
        self.rebuild()

    @property
    def registry(self) -> RenderParameterRegistry:
        return self._registry

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        margin = self._ui_scale.px(6)
        self._root_layout.setContentsMargins(margin, margin, margin, margin)
        self._root_layout.setSpacing(self._ui_scale.px(6))
        self.setFont(scaled_font(self._base_font, self._ui_scale.scale))
        for layout in self.findChildren(QFormLayout):
            layout.setContentsMargins(*([self._ui_scale.px(8)] * 4))
            layout.setSpacing(self._ui_scale.px(6))

    def rebuild(self) -> None:
        self._clear_layout()
        groups = self._registry.groups_snapshot()
        if not groups:
            empty = QLabel("无渲染参数", self)
            empty.setObjectName("render_parameter_pane_empty")
            empty.setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Fixed,
            )
            self._root_layout.insertWidget(0, empty)
            return
        for group in groups:
            self._add_group(group)

    def _add_group(self, group: ParameterGroup) -> None:
        group_box = QGroupBox("" if group.collapsible else group.label, self)
        group_box.setObjectName(f"render_parameter_group_{group.name}")
        content = group_box
        if group.collapsible:
            layout = QVBoxLayout(group_box)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            button = QToolButton(group_box)
            button.setObjectName(f"render_parameter_group_toggle_{group.name}")
            button.setText(group.label)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setCheckable(True)
            button.setChecked(self._expanded_groups.get(group.name, False))
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            content = QWidget(group_box)
            content.setObjectName(f"render_parameter_group_content_{group.name}")
            layout.addWidget(button)
            layout.addWidget(content)
            button.toggled.connect(
                lambda expanded, name=group.name, body=content, toggle=button:
                self._set_group_expanded(name, expanded, body, toggle)
            )
            self._set_group_expanded(group.name, button.isChecked(), content, button)
        form = QFormLayout(content)
        margin = self._ui_scale.px(8)
        form.setContentsMargins(margin, margin, margin, margin)
        form.setSpacing(self._ui_scale.px(6))
        for editor in group.editors:
            editor_widget = self._adapter.create_widget(editor, parent=content)
            form.addRow(editor.parameter.label, editor_widget)
        self._root_layout.insertWidget(
            self._root_layout.count() - 1,
            group_box,
        )

    def _set_group_expanded(
        self,
        group_name: str,
        expanded: bool,
        content: QWidget,
        button: QToolButton,
    ) -> None:
        self._expanded_groups[group_name] = expanded
        content.setVisible(expanded)
        button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def _on_value_changed(self, _change: object) -> None:
        # ParameterEditor view bindings receive the value change directly.
        # This callback exists to keep the registry subscription explicit while
        # avoiding a full structure rebuild for ordinary value updates.
        del _change

    def _clear_layout(self) -> None:
        while self._root_layout.count() > 1:
            item = self._root_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def closeEvent(self, event: object) -> None:
        self._registry.unsubscribe_structure(self.rebuild)
        self._registry.unsubscribe_value(self._on_value_changed)
        super().closeEvent(event)  # type: ignore[arg-type]


__all__ = ["QtRenderParameterPaneWidget"]
