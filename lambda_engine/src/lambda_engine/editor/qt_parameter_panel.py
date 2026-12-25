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

"""Qt view for the editor ParameterPanel with Add Component picker."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from lambdasim.components.base import Component

from ..log_service import LogService
from ..ui.parameter_panel import ParameterGroup, ParameterPanel
from ..ui.ui_scale import UiScaleController, scaled_font
from ..widgets.parameter_adapters import QtParameterAdapter
from .outliner import PrimSelection
from .parameter_binding import ComponentAddEntry

_PARAMETER_TEXT_COLOR = "#b8b8b8"
_PARAMETER_GROUP_STYLE = """
QGroupBox#{name} {{
    margin-top: {title_margin}px;
    padding: 3px 2px 2px 2px;
}}
QGroupBox#{name}::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0px;
}}
QGroupBox#{name}, QGroupBox#{name} * {{ font-size: {font_size}pt; }}
QGroupBox#{name}:enabled, QGroupBox#{name} *:enabled {{ color: {text_color}; }}
QGroupBox#{name}:disabled, QGroupBox#{name} *:disabled {{ color: {disabled_color}; }}
"""


class QtParameterPanelWidget(QWidget):
    """Render editor ParameterPanel groups and an optional Add Component footer."""

    def __init__(
        self,
        panel: ParameterPanel,
        *,
        log_service: LogService | None = None,
        ui_scale: UiScaleController | None = None,
        on_list_components: Callable[[PrimSelection, str], tuple[ComponentAddEntry, ...]] | None = None,
        on_add_component: Callable[[str, PrimSelection], Component] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not isinstance(panel, ParameterPanel):
            raise TypeError("panel must be a ParameterPanel")
        if log_service is not None and not isinstance(log_service, LogService):
            raise TypeError("log_service must be a LogService or None")
        if (on_list_components is None) != (on_add_component is None):
            raise ValueError("on_list_components and on_add_component must be supplied together")
        if on_list_components is not None and (
            not callable(on_list_components) or not callable(on_add_component)
        ):
            raise TypeError("component add callbacks must be callable")
        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._panel = panel
        self._log_service = log_service
        self._ui_scale = ui_scale
        self._on_list_components = on_list_components
        self._on_add_component = on_add_component
        self._component_footer: QWidget | None = None
        self._component_add_button: QPushButton | None = None
        self._component_search: QLineEdit | None = None
        self._component_results: QListWidget | None = None
        self._component_error: QLabel | None = None
        self._search_selection: PrimSelection | None = None
        self._adapter = QtParameterAdapter(log_service=log_service)
        self._base_font = self.font()
        palette = self.palette()
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            for role in (
                QPalette.ColorRole.WindowText,
                QPalette.ColorRole.Text,
                QPalette.ColorRole.ButtonText,
            ):
                palette.setColor(group, role, QColor(_PARAMETER_TEXT_COLOR))
        self.setPalette(palette)
        self._root_layout = QVBoxLayout(self)
        self._root_layout.addStretch(1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._panel.subscribe(self.rebuild)
        self.set_ui_scale(self._ui_scale.scale)
        self.rebuild()

    @property
    def panel(self) -> ParameterPanel:
        return self._panel

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        margin = self._ui_scale.px(6)
        self._root_layout.setContentsMargins(margin, margin, margin, margin)
        self._root_layout.setSpacing(self._ui_scale.px(6))
        self.setFont(scaled_font(self._base_font, self._ui_scale.scale))
        if self._component_footer is not None:
            footer_layout = self._component_footer.layout()
            if footer_layout is not None:
                footer_layout.setSpacing(self._ui_scale.px(6))
            if self._component_results is not None:
                self._component_results.setMaximumHeight(self._ui_scale.px(160))
        for group_box in self.findChildren(QGroupBox):
            if group_box.title():
                group_box.setFont(self.font())
                group_box.setStyleSheet(
                    _PARAMETER_GROUP_STYLE.format(
                        name=group_box.objectName(),
                        title_margin=self.fontMetrics().height() + self._ui_scale.px(6),
                        font_size=self.font().pointSizeF(),
                        text_color=_PARAMETER_TEXT_COLOR,
                        disabled_color=self.palette()
                        .color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
                        .name(),
                    ),
                )
            form_margin = self._ui_scale.px(8)
            layout = group_box.layout()
            if isinstance(layout, QVBoxLayout):
                layout.setContentsMargins(form_margin, form_margin, form_margin, form_margin)
                layout.setSpacing(self._ui_scale.px(6))
            forms = (
                (layout,)
                if isinstance(layout, QFormLayout)
                else tuple(group_box.findChildren(QFormLayout))
            )
            for form in forms:
                inset = 0 if isinstance(layout, QVBoxLayout) else form_margin
                form.setContentsMargins(inset, inset, inset, inset)
                form.setSpacing(self._ui_scale.px(6))

    def rebuild(self) -> None:
        self._search_selection = None
        if self._component_footer is not None:
            self._component_footer.hide()
        self._component_footer = None
        self._component_add_button = None
        self._component_search = None
        self._component_results = None
        self._component_error = None
        self._clear_layout()
        self._add_path_header()
        if not self._panel.groups:
            empty = QLabel(
                "未选择对象" if self._panel.selection is None else "无可编辑参数",
                self,
            )
            empty.setObjectName("parameter_panel_empty")
            empty.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            self._root_layout.insertWidget(self._root_layout.count() - 1, empty)
            self._add_component_footer()
            return

        for group in self._panel.groups:
            if group.collapsible:
                group_box, form = self._build_collapsible_group_box(group)
            else:
                group_box, form = self._build_standard_group_box(group)
            for editor in group.editors:
                editor_widget = self._adapter.create_widget(editor, parent=group_box)
                form.addRow(editor.parameter.label, editor_widget)
            for index, (label, callback) in enumerate(group.actions):
                button = QPushButton(label, group_box)
                button.setObjectName(f"parameter_action_{group.name}_{index}")
                button.clicked.connect(lambda _checked=False, invoke=callback: invoke())
                form.addRow(button)
            self._root_layout.insertWidget(self._root_layout.count() - 1, group_box)
        self._add_component_footer()

    def _build_standard_group_box(
        self,
        group: ParameterGroup,
    ) -> tuple[QGroupBox, QFormLayout]:
        group_box = QGroupBox(
            group.label if group.secondary_label is None else "",
            self,
        )
        group_box.setObjectName(f"parameter_group_{group.name}")
        if group_box.title():
            group_box.setFont(self.font())
            group_box.setStyleSheet(
                _PARAMETER_GROUP_STYLE.format(
                    name=group_box.objectName(),
                    title_margin=self.fontMetrics().height() + self._ui_scale.px(6),
                    font_size=self.font().pointSizeF(),
                    text_color=_PARAMETER_TEXT_COLOR,
                    disabled_color=self.palette()
                    .color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
                    .name(),
                ),
            )
        form_margin = self._ui_scale.px(8)
        if group.secondary_label is None:
            form = QFormLayout(group_box)
            form.setContentsMargins(form_margin, form_margin, form_margin, form_margin)
            form.setSpacing(self._ui_scale.px(6))
            return group_box, form

        group_layout = QVBoxLayout(group_box)
        group_layout.setContentsMargins(form_margin, form_margin, form_margin, form_margin)
        group_layout.setSpacing(self._ui_scale.px(6))
        header = QWidget(group_box)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        title = QLabel(group.label, header)
        secondary = QLabel(group.secondary_label, header)
        secondary.setObjectName(f"parameter_group_{group.name}_secondary_label")
        secondary.setStyleSheet("color: #a0a0a0;")
        header_layout.addWidget(title)
        header_layout.addWidget(secondary)
        header_layout.addStretch(1)
        group_layout.addWidget(header)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(self._ui_scale.px(6))
        group_layout.addLayout(form)
        return group_box, form

    def _build_collapsible_group_box(
        self,
        group: ParameterGroup,
    ) -> tuple[QGroupBox, QFormLayout]:
        group_box = QGroupBox("", self)
        group_box.setObjectName(f"parameter_group_{group.name}")
        form_margin = self._ui_scale.px(8)
        group_layout = QVBoxLayout(group_box)
        group_layout.setContentsMargins(form_margin, form_margin, form_margin, form_margin)
        group_layout.setSpacing(self._ui_scale.px(6))

        header = QWidget(group_box)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        toggle = QToolButton(header)
        toggle.setObjectName(f"parameter_group_{group.name}_toggle")
        toggle.setCheckable(True)
        toggle.setChecked(False)
        toggle.setAutoRaise(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        toggle.setText(group.label)
        header_layout.addWidget(toggle)
        if group.secondary_label is not None:
            secondary = QLabel(group.secondary_label, header)
            secondary.setObjectName(f"parameter_group_{group.name}_secondary_label")
            secondary.setStyleSheet("color: #a0a0a0;")
            header_layout.addWidget(secondary)
        header_layout.addStretch(1)
        group_layout.addWidget(header)

        content = QWidget(group_box)
        content.setObjectName(f"parameter_group_{group.name}_content")
        content.setVisible(False)
        form = QFormLayout(content)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(self._ui_scale.px(6))
        group_layout.addWidget(content)

        def on_toggled(expanded: bool) -> None:
            toggle.setArrowType(
                Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow,
            )
            content.setVisible(expanded)

        toggle.toggled.connect(on_toggled)
        return group_box, form

    def _add_component_footer(self) -> None:
        if self._on_add_component is None or not isinstance(self._panel.selection, PrimSelection):
            return
        footer = QWidget(self)
        footer.setObjectName("component_add_footer")
        layout = QVBoxLayout(footer)
        layout.setContentsMargins(0, 32, 0, 0)
        layout.setSpacing(self._ui_scale.px(6))

        add_button = QPushButton("Add Component", footer)
        add_button.setObjectName("component_add_button")

        search = QLineEdit(footer)
        search.setObjectName("component_add_search")
        search.setPlaceholderText("Search Component...")

        results = QListWidget(footer)
        results.setObjectName("component_add_results")
        results_palette = results.palette()
        results_palette.setColor(QPalette.ColorRole.Base, QColor("#1e1e1e"))
        results.setPalette(results_palette)
        results.setMaximumHeight(self._ui_scale.px(160))

        error_label = QLabel(footer)
        error_label.setObjectName("component_add_error")
        error_label.setWordWrap(True)
        error_label.setTextFormat(Qt.TextFormat.PlainText)

        for control in (add_button, search, results, error_label):
            layout.addWidget(control)

        self._component_footer = footer
        self._component_add_button = add_button
        self._component_search = search
        self._component_results = results
        self._component_error = error_label

        add_button.clicked.connect(self._open_component_search)
        search.textChanged.connect(self._update_component_results)
        search.returnPressed.connect(self._submit_component)
        results.itemClicked.connect(
            lambda item: self._submit_component(item.data(Qt.ItemDataRole.UserRole)),
        )
        results.itemActivated.connect(
            lambda item: self._submit_component(item.data(Qt.ItemDataRole.UserRole)),
        )
        cancel = QShortcut(QKeySequence(Qt.Key.Key_Escape), footer)
        cancel.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        cancel.activated.connect(self._close_component_search)
        self._close_component_search()
        self._root_layout.insertWidget(self._root_layout.count() - 1, footer)

    def _open_component_search(self) -> None:
        if (
            self._component_footer is None
            or self._component_add_button is None
            or self._component_search is None
            or self._component_results is None
            or self._component_error is None
        ):
            return
        selection = self._panel.selection
        if not isinstance(selection, PrimSelection):
            return
        self._search_selection = selection
        self._component_add_button.hide()
        self._component_search.show()
        self._component_results.show()
        self._component_error.hide()
        self._component_search.clear()
        self._update_component_results()
        self._component_search.setFocus()

    def _update_component_results(self) -> None:
        selection = self._search_selection
        if (
            selection is None
            or self._on_list_components is None
            or self._component_search is None
            or self._component_results is None
        ):
            return
        if self._panel.selection is not selection:
            self._close_component_search()
            return

        query = self._component_search.text()
        results = self._component_results
        results.clear()
        entries = self._on_list_components(selection, query)
        if self._search_selection is not selection:
            return

        query_key = query.strip().casefold()
        first_enabled: QListWidgetItem | None = None
        exact_match: QListWidgetItem | None = None
        for entry in entries:
            item = QListWidgetItem(entry.display_name, results)
            item.setData(Qt.ItemDataRole.UserRole, entry.type_id)
            if entry.reason is not None:
                item.setText(f"{entry.display_name} — {entry.reason}")
                item.setToolTip(entry.reason)
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                continue
            item.setToolTip(entry.type_id)
            if first_enabled is None:
                first_enabled = item
            if query_key and (
                entry.display_name.casefold() == query_key
                or entry.type_id.casefold() == query_key
            ):
                exact_match = item

        if not entries:
            empty_item = QListWidgetItem("无匹配组件", results)
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            return

        target_item = exact_match if exact_match is not None else first_enabled
        if target_item is not None:
            results.setCurrentItem(target_item)

    def _submit_component(
        self,
        type_id: str | None = None,
    ) -> None:
        selection = self._search_selection
        if (
            selection is None
            or self._component_footer is None
            or self._on_add_component is None
            or self._component_results is None
            or self._component_error is None
        ):
            return
        if self._panel.selection is not selection:
            self._close_component_search()
            return
        if type_id is None:
            current_item = self._component_results.currentItem()
            if current_item is None:
                return
            type_id = current_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(type_id, str) or not type_id:
            return

        try:
            self._on_add_component(type_id, selection)
        except Exception as error:
            if self._search_selection is selection and self._component_error is not None:
                self._component_error.setText(str(error))
                self._component_error.show()
                self._update_component_results()
            if self._log_service is not None:
                self._log_service.error(
                    "component creation failed",
                    operation="add_component",
                    context={
                        "type_id": type_id,
                        "path": selection.canonical_path or selection.prim_path,
                    },
                    exception=error,
                )
            return
        self._close_component_search()

    def _close_component_search(self) -> None:
        self._search_selection = None
        if (
            self._component_footer is None
            or self._component_add_button is None
            or self._component_search is None
            or self._component_results is None
            or self._component_error is None
        ):
            return
        self._component_add_button.show()
        self._component_search.hide()
        self._component_results.hide()
        self._component_error.hide()

    def _add_path_header(self) -> None:
        selection = self._panel.selection
        if selection is None:
            return
        path = getattr(selection, "canonical_path", None) or selection.prim_path
        header = QWidget(self)
        header.setObjectName("parameter_path_header")
        layout = QVBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(self._ui_scale.px(6))
        row = QHBoxLayout()
        row.addWidget(QLabel("Path", header))
        row.addStretch(1)
        copy_button = QToolButton(header)
        copy_button.setObjectName("parameter_path_copy")
        copy_button.setAutoRaise(True)
        copy_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        copy_button.setToolTip("复制路径")
        copy_button.setAccessibleName("复制路径")
        copy_button.setCursor(Qt.CursorShape.PointingHandCursor)
        icon_side = self._ui_scale.px(18)
        icon = QIcon()
        pixel_ratio = self.devicePixelRatioF()
        for mode, color in ((QIcon.Mode.Normal, "#9c9c9c"), (QIcon.Mode.Active, "#dddddd")):
            pixmap = QPixmap(round(icon_side * pixel_ratio), round(icon_side * pixel_ratio))
            pixmap.setDevicePixelRatio(pixel_ratio)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.scale(icon_side / 24.0, icon_side / 24.0)
            painter.setPen(QPen(QColor(color), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(4, 8, 12, 13), 2, 2)
            back = QPainterPath()
            back.moveTo(9, 8)
            back.lineTo(9, 5)
            back.quadTo(9, 3, 11, 3)
            back.lineTo(19, 3)
            back.quadTo(21, 3, 21, 5)
            back.lineTo(21, 15)
            back.quadTo(21, 17, 19, 17)
            back.lineTo(16, 17)
            painter.drawPath(back)
            painter.end()
            icon.addPixmap(pixmap, mode)
        copy_button.setIcon(icon)
        copy_button.setIconSize(QSize(icon_side, icon_side))
        button_side = self._ui_scale.px(28)
        copy_button.setFixedSize(button_side, button_side)
        copy_button.setStyleSheet(
            "QToolButton#parameter_path_copy { background: transparent; border: 0; "
            f"border-radius: {self._ui_scale.px(6)}px; padding: 0; }}"
            "QToolButton#parameter_path_copy:hover:enabled { background: #3b3b3b; }"
            "QToolButton#parameter_path_copy:pressed:enabled { background: #454545; }",
        )
        copy_button.setEnabled(bool(path))
        copy_button.clicked.connect(self._copy_path)
        row.addWidget(copy_button)
        layout.addLayout(row)
        value = QLabel(path or "无可定位路径", header)
        value.setObjectName("parameter_path_value")
        value.setTextFormat(Qt.TextFormat.PlainText)
        value.setWordWrap(True)
        value.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard,
        )
        size_policy = value.sizePolicy()
        size_policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        value.setSizePolicy(size_policy)
        layout.addWidget(value)
        self._root_layout.insertWidget(self._root_layout.count() - 1, header)

    def _copy_path(self) -> None:
        selection = self._panel.selection
        if selection is None:
            return
        path = getattr(selection, "canonical_path", None) or selection.prim_path
        QApplication.clipboard().setText(path)

    def _clear_layout(self) -> None:
        while self._root_layout.count() > 1:
            item = self._root_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def closeEvent(self, event) -> None:
        try:
            self._panel.unsubscribe(self.rebuild)
        except ValueError:
            pass
        super().closeEvent(event)


__all__ = ["QtParameterPanelWidget"]
