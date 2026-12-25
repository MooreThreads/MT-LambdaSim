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

"""Qt list container; element fields use the existing parameter adapters."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from ..ui.parameter_editor import Float3Editor, ListEditor, StructEditor, _make_editor
from ..ui.qt_tab_pane import _TAB_PANE_ACTION_BUTTON_STYLE


class QtListParameterWidget(QWidget):
    def __init__(
        self,
        editor: ListEditor,
        *,
        parent: QWidget | None = None,
    ) -> None:
        if not isinstance(editor, ListEditor):
            raise TypeError("list widget requires a ListEditor")
        super().__init__(parent)
        self.editor = editor
        self._disposed = False
        self._updating = False
        self._rendered_revision = None
        self._rows = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        layout.addLayout(header)
        self._fold = QToolButton(self)
        self._fold.setText(editor.parameter.label)
        self._fold.setCheckable(True)
        self._fold.setChecked(True)
        self._fold.setArrowType(Qt.ArrowType.DownArrow)
        self._fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._count = QSpinBox(self)
        self._count.setObjectName("list_count")
        self._count.setRange(editor.parameter._minimum_count, editor.parameter._maximum_count)
        self._count.setKeyboardTracking(False)
        self._append = QToolButton(self)
        self._remove = QToolButton(self)
        for button, text in ((self._append, "+"), (self._remove, "−")):
            button.setText(text)
            button.setAutoRaise(True)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setStyleSheet(_TAB_PANE_ACTION_BUTTON_STYLE)
        self._clear = QPushButton("Clear", self)
        for control in (self._fold, self._count, self._append, self._remove, self._clear):
            header.addWidget(control)
        self._body = QWidget(self)
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._body)

        def fold(checked):
            self._body.setVisible(checked)
            self._fold.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

        def run(operation):
            if self._disposed:
                raise RuntimeError("list widget is disposed")
            if self._updating:
                return
            try:
                self.editor._require_editable()
                operation()
            finally:
                self._sync(self.editor)

        self._run = run
        self._fold.toggled.connect(fold)
        self._count.editingFinished.connect(lambda: run(lambda: editor.resize(self._count.value())))
        self._append.clicked.connect(lambda: run(lambda: editor.append_item(editor.parameter.new_item_factory())))
        self._remove.clicked.connect(lambda: run(lambda: editor.remove_item(editor.parameter.count - 1)))
        self._clear.clicked.connect(lambda: run(editor.clear))
        editor._subscribe_view(self._sync)
        self.destroyed.connect(lambda _object=None: self.dispose())
        self._sync(editor)

    def _sync(self, editor: ListEditor) -> None:
        if self._disposed:
            return
        self._updating = True
        try:
            parameter = editor.parameter
            if self._rendered_revision != editor.revision:
                self._rebuild_rows()
            self._count.blockSignals(True)
            self._count.setValue(parameter.count)
            self._count.blockSignals(False)
            editable = parameter.editable and parameter.enabled
            can_add = editable and parameter.count < parameter._maximum_count
            self._count.setEnabled(editable)
            self._append.setEnabled(can_add)
            self._remove.setEnabled(editable and parameter.count > parameter._minimum_count)
            self._clear.setEnabled(editable and parameter._minimum_count == 0 and parameter.count > 0)
            values = editor.value
            for index, (row, item_editor, child, callback, remove, insert) in enumerate(self._rows):
                value = values[index]
                item_editor.set_value(tuple(value) if isinstance(item_editor, Float3Editor) else value, notify=False)
                item_editor.set_editable(editable and parameter.item_metadata.get("editable", True))
                item_editor.set_enabled(parameter.enabled and parameter.item_metadata.get("enabled", True))
                remove.setEnabled(editable and parameter.count > parameter._minimum_count)
                insert.setEnabled(can_add)
            self.setEnabled(parameter.enabled)
            self.setVisible(parameter.visible)
        finally:
            self._updating = False

    def _rebuild_rows(self) -> None:
        from .parameter_adapters import QtParameterAdapter

        self._dispose_rows()
        revision = self.editor.revision
        adapter = QtParameterAdapter()
        for index, value in enumerate(self.editor.value):
            row = QWidget(self._body)
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            remove, insert = QToolButton(row), QToolButton(row)
            for button, text in ((remove, "−"), (insert, "+")):
                button.setText(text)
                button.setAutoRaise(True)
                button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                button.setStyleSheet(_TAB_PANE_ACTION_BUTTON_STYLE)
            item_parameter = self.editor.parameter._make_item_parameter(index, value)
            item_editor = _make_editor(item_parameter)
            callback = lambda value, i=index, rev=revision: self._commit_item(rev, i, value)
            item_editor.subscribe(callback)
            child = adapter.create_widget(item_editor, row)

            def remove_item(_checked=False, i=index, rev=revision):
                if self._disposed or rev != self.editor.revision:
                    raise RuntimeError("list row revision is stale")
                self._run(lambda: self.editor.remove_item(i))

            def insert_item(_checked=False, i=index, rev=revision):
                if self._disposed or rev != self.editor.revision:
                    raise RuntimeError("list row revision is stale")
                self._run(lambda: self.editor.insert_item(i, self.editor.parameter.new_item_factory()))

            remove.clicked.connect(remove_item)
            insert.clicked.connect(insert_item)
            for control in (remove, insert, QLabel(f"{item_parameter.label} {index}", row)):
                layout.addWidget(control)
            layout.addWidget(child, 1)
            self._body_layout.addWidget(row)
            self._rows.append((row, item_editor, child, callback, remove, insert))
        self._rendered_revision = revision

    def _commit_item(self, revision: int, index: int, value: object) -> None:
        if self._disposed or revision != self.editor.revision:
            raise RuntimeError("list row revision is stale")
        self._run(lambda: self.editor.set_item(index, value))

    def _dispose_rows(self) -> None:
        for row, item_editor, child, callback, remove, insert in self._rows:
            item_editor.unsubscribe(callback)
            child._lambda_parameter_binding.dispose()
            if isinstance(item_editor, StructEditor):
                item_editor.close()
            remove.clicked.disconnect()
            insert.clicked.disconnect()
            self._body_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._rows.clear()

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.editor._unsubscribe_view(self._sync)
        self._dispose_rows()
