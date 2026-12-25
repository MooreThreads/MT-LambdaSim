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

"""A record container whose fields use the shared parameter adapters."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QToolButton, QVBoxLayout, QWidget

from ..ui.parameter_editor import StructEditor


class QtStructParameterWidget(QWidget):
    def __init__(self, editor: StructEditor, *, parent: QWidget | None = None) -> None:
        if not isinstance(editor, StructEditor):
            raise TypeError("struct widget requires a StructEditor")
        super().__init__(parent)
        self.editor = editor
        self._disposed = False
        self._rendered_revision = None
        self._fields = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._fold = QToolButton(self)
        self._fold.setText(editor.parameter.label)
        self._fold.setCheckable(True)
        self._fold.setChecked(True)
        self._fold.setArrowType(Qt.ArrowType.DownArrow)
        self._fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._body = QWidget(self)
        self._form = QFormLayout(self._body)
        self._form.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._fold)
        layout.addWidget(self._body)

        def fold(checked):
            self._body.setVisible(checked)
            self._fold.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

        self._fold.toggled.connect(fold)
        editor._subscribe_view(self._sync)
        self.destroyed.connect(lambda _object=None: self.dispose())
        self._sync(editor)

    def _sync(self, editor: StructEditor) -> None:
        if self._disposed:
            return
        editor.group  # Refresh child permissions through the private binding.
        if self._rendered_revision != editor.revision:
            self._rebuild_fields()
        self.setEnabled(editor.parameter.enabled)
        self.setVisible(editor.parameter.visible)

    def _rebuild_fields(self) -> None:
        from .parameter_adapters import QtParameterAdapter

        self._dispose_fields()
        adapter = QtParameterAdapter()
        for child_editor in self.editor.group.editors:
            widget = adapter.create_widget(child_editor, self._body)
            self._form.addRow(child_editor.parameter.label, widget)
            self._form.labelForField(widget).setVisible(child_editor.parameter.visible)
            self._fields.append((child_editor, widget))
        self._rendered_revision = self.editor.revision

    def _dispose_fields(self) -> None:
        for _editor, widget in self._fields:
            widget._lambda_parameter_binding.dispose()
        self._fields.clear()
        while self._form.rowCount():
            # Rebuilds can run inside the field's editingFinished/key event.
            # Detach immediately, but keep its QObject alive until that stack returns.
            row = self._form.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                widget = item.widget()
                widget.hide()
                widget.deleteLater()

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.editor._unsubscribe_view(self._sync)
        self._dispose_fields()
