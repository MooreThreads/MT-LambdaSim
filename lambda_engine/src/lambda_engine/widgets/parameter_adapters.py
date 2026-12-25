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

"""Internal PySide6 adapters for LambdaEngine ParameterEditor objects."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from ..log_service import LogService
from ..ui.parameter import (
    BoolParameter,
    EnumParameter,
    FilePathParameter,
    Float3Parameter,
    FloatParameter,
    IntParameter,
    StringParameter,
)
from ..ui.parameter_editor import (
    BoolEditor,
    ColorEditor,
    EnumEditor,
    FilePathEditor,
    Float3Editor,
    FloatEditor,
    IntEditor,
    ListEditor,
    StructEditor,
    ParameterEditor,
    StringEditor,
    TransformEditor,
)
from .color_parameter import QtColorParameterWidget


_DEFAULT_MINIMUM = -sys.float_info.max
_DEFAULT_MAXIMUM = sys.float_info.max


def _configure_float_spin_box(
    spin_box: QDoubleSpinBox,
    parameter: FloatParameter | Float3Parameter,
) -> None:
    lower = (
        _DEFAULT_MINIMUM
        if parameter.minimum is None
        else parameter.minimum
    )
    upper = (
        _DEFAULT_MAXIMUM
        if parameter.maximum is None
        else parameter.maximum
    )
    spin_box.setRange(lower, upper)
    spin_box.setSingleStep(parameter.step)
    spin_box.setDecimals(parameter.decimals)
    spin_box.setKeyboardTracking(False)


class _QtEditorBinding:
    def __init__(self, editor: ParameterEditor, root: QWidget) -> None:
        self.editor = editor
        self.root = root
        self._disposed = False
        self._updating = False
        self._controls: tuple[QWidget, ...] = ()
        editor._subscribe_view(self._on_editor_changed)
        root.destroyed.connect(self._on_root_destroyed)

    def set_controls(self, controls: tuple[QWidget, ...]) -> None:
        self._controls = controls

    def sync(self) -> None:
        if self._disposed:
            return
        self._updating = True
        try:
            self._sync_value()
            self._sync_state()
        finally:
            self._updating = False

    def _sync_value(self) -> None:
        raise NotImplementedError

    def _sync_state(self) -> None:
        parameter = self.editor.parameter
        self.root.setVisible(parameter.visible)
        self.root.setEnabled(parameter.enabled)
        for control in self._controls:
            if isinstance(
                control,
                (QDoubleSpinBox, QSpinBox, QLineEdit),
            ):
                control.setReadOnly(not parameter.editable)

    def _on_editor_changed(self, _editor: ParameterEditor) -> None:
        self.sync()

    def _on_root_destroyed(self, _object: object = None) -> None:
        self.dispose()

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.editor._unsubscribe_view(self._on_editor_changed)

    @property
    def updating(self) -> bool:
        return self._updating


class _FloatBinding(_QtEditorBinding):
    def __init__(self, editor: FloatEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        spin_box = QDoubleSpinBox(root)
        _configure_float_spin_box(spin_box, editor.parameter)
        spin_box.editingFinished.connect(self._on_editing_finished)
        root.setLayout(QHBoxLayout())
        root.layout().setContentsMargins(0, 0, 0, 0)
        root.layout().addWidget(spin_box)
        self.spin_box = spin_box
        self.set_controls((spin_box,))
        self.sync()

    def _sync_value(self) -> None:
        self.spin_box.blockSignals(True)
        try:
            self.spin_box.setValue(self.editor.value)
        finally:
            self.spin_box.blockSignals(False)

    def _on_editing_finished(self) -> None:
        if self.updating:
            return
        try:
            self.editor.commit_user_value(float(self.spin_box.value()))
        except Exception:
            self.sync()
            raise


class _Float3Binding(_QtEditorBinding):
    def __init__(self, editor: Float3Editor, root: QWidget) -> None:
        super().__init__(editor, root)
        parameter = editor.parameter
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spin_boxes: list[QDoubleSpinBox] = []
        for index, axis in enumerate(parameter.axis_labels):
            spin_box = QDoubleSpinBox(root)
            _configure_float_spin_box(spin_box, parameter)
            spin_box.setObjectName(f"parameter_{parameter.name}_{axis}")
            spin_box.editingFinished.connect(lambda a=index: self._on_editing_finished(a))
            layout.addWidget(QLabel(axis, root))
            layout.addWidget(spin_box)
            self.spin_boxes.append(spin_box)
        self.set_controls(tuple(self.spin_boxes))
        self.sync()

    def _sync_value(self) -> None:
        for spin_box in self.spin_boxes:
            spin_box.blockSignals(True)
        try:
            for spin_box, value in zip(self.spin_boxes, self.editor.value):
                spin_box.setValue(value)
        finally:
            for spin_box in self.spin_boxes:
                spin_box.blockSignals(False)

    def _on_editing_finished(self, axis: int) -> None:
        if self.updating:
            return
        value = tuple(float(self.spin_boxes[axis].value()) if i == axis else v
                      for i, v in enumerate(self.editor.value))
        try:
            self.editor.commit_user_value(value)
        except Exception:
            self.sync()
            raise


class _TransformBinding(_QtEditorBinding):
    _AXIS_COLORS = ("#e84a3a", "#48b85a", "#4f8fe8")

    def __init__(self, editor: TransformEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        parameter = editor.parameter
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spin_boxes: list[QDoubleSpinBox] = []
        for index, (axis, color) in enumerate(zip(parameter.axis_labels, self._AXIS_COLORS)):
            slot = QWidget(root)
            slot_layout = QHBoxLayout(slot)
            slot_layout.setContentsMargins(0, 0, 0, 0)
            slot_layout.setSpacing(0)
            marker = QFrame(slot)
            marker.setFixedWidth(2)
            marker.setStyleSheet(f"background-color: {color};")
            marker.setFrameShape(QFrame.Shape.NoFrame)
            spin_box = QDoubleSpinBox(root)
            spin_box.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Fixed,
            )
            _configure_float_spin_box(spin_box, parameter)
            spin_box.setObjectName(f"parameter_{parameter.name}_{axis}")
            spin_box.editingFinished.connect(lambda a=index: self._on_editing_finished(a))
            slot_layout.addWidget(marker)
            slot_layout.addWidget(spin_box)
            layout.addWidget(slot, 1)
            self.spin_boxes.append(spin_box)
        self.set_controls(tuple(self.spin_boxes))
        self.sync()

    def _sync_value(self) -> None:
        for spin_box in self.spin_boxes:
            spin_box.blockSignals(True)
        try:
            for spin_box, value in zip(self.spin_boxes, self.editor.value):
                spin_box.setValue(value)
        finally:
            for spin_box in self.spin_boxes:
                spin_box.blockSignals(False)

    def _on_editing_finished(self, axis: int) -> None:
        if self.updating:
            return
        value = tuple(float(self.spin_boxes[axis].value()) if i == axis else v
                      for i, v in enumerate(self.editor.value))
        try:
            self.editor.commit_user_value(value)
        except Exception:
            self.sync()
            raise


class _ColorBinding(_QtEditorBinding):
    def __init__(
        self,
        editor: ColorEditor,
        root: QtColorParameterWidget,
    ) -> None:
        super().__init__(editor, root)
        self.sync()

    @property
    def color_root(self) -> QtColorParameterWidget:
        return self.root  # type: ignore[return-value]

    def _sync_value(self) -> None:
        self.color_root.set_color(self.editor.value)

    def _sync_state(self) -> None:
        parameter = self.editor.parameter
        self.root.setVisible(parameter.visible)
        self.color_root.set_editor_state(
            parameter.editable,
            parameter.enabled,
        )


class _StringBinding(_QtEditorBinding):
    def __init__(self, editor: StringEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        line_edit = QLineEdit(root)
        parameter = editor.parameter
        line_edit.setPlaceholderText(parameter.placeholder)
        if parameter.max_length is not None:
            line_edit.setMaxLength(parameter.max_length)
        line_edit.editingFinished.connect(self._on_editing_finished)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(line_edit)
        self.line_edit = line_edit
        self.set_controls((line_edit,))
        self.sync()

    def _sync_value(self) -> None:
        self.line_edit.blockSignals(True)
        try:
            self.line_edit.setText(self.editor.value)
        finally:
            self.line_edit.blockSignals(False)

    def _on_editing_finished(self) -> None:
        parameter = self.editor.parameter
        # A read-only QLineEdit still emits editingFinished on Enter.
        if self.updating or not parameter.editable or not parameter.enabled:
            return
        try:
            self.editor.commit_user_value(self.line_edit.text())
        except Exception:
            self.sync()
            raise


class _FilePathBinding(_QtEditorBinding):
    def __init__(self, editor: FilePathEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        parameter = editor.parameter
        line_edit = QLineEdit(root)
        line_edit.editingFinished.connect(self._on_editing_finished)
        browse_button = QPushButton("Browse...", root)
        browse_button.clicked.connect(self._browse)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(line_edit)
        layout.addWidget(browse_button)
        self.line_edit = line_edit
        self.browse_button = browse_button
        self.set_controls((line_edit, browse_button))
        del parameter
        self.sync()

    def _sync_value(self) -> None:
        self.line_edit.blockSignals(True)
        try:
            self.line_edit.setText(self.editor.value)
        finally:
            self.line_edit.blockSignals(False)

    def _sync_state(self) -> None:
        super()._sync_state()
        self.browse_button.setEnabled(
            self.editor.parameter.enabled
            and self.editor.parameter.editable,
        )

    def _on_editing_finished(self) -> None:
        if self.updating:
            return
        try:
            self.editor.commit_user_value(self.line_edit.text())
        except Exception:
            self.sync()
            raise

    def _browse(self) -> None:
        if self.updating:
            return
        parameter = self.editor.parameter
        selected_path, _ = QFileDialog.getOpenFileName(
            self.root,
            parameter.dialog_title,
            str(Path(self.editor.value).parent) if self.editor.value else "",
            parameter.name_filter,
        )
        if not selected_path:
            return
        try:
            self.editor.browse(selected_path)
        except Exception:
            self.sync()
            raise


class _BoolBinding(_QtEditorBinding):
    def __init__(self, editor: BoolEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        check_box = QCheckBox(root)
        check_box.clicked.connect(self._on_clicked)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(check_box)
        self.check_box = check_box
        self.set_controls((check_box,))
        self.sync()

    def _sync_value(self) -> None:
        self.check_box.blockSignals(True)
        try:
            self.check_box.setChecked(self.editor.value)
        finally:
            self.check_box.blockSignals(False)

    def _on_clicked(self, checked: bool) -> None:
        if self.updating:
            return
        if not self.editor.parameter.editable:
            self.sync()
            return
        try:
            self.editor.commit_user_value(bool(checked))
        except Exception:
            self.sync()
            raise


class _EnumBinding(_QtEditorBinding):
    def __init__(self, editor: EnumEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        combo_box = QComboBox(root)
        for option in editor.parameter.options:
            combo_box.addItem(option.label, option.value)
        combo_box.currentIndexChanged.connect(self._on_index_changed)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(combo_box)
        self.combo_box = combo_box
        self.set_controls((combo_box,))
        self.sync()

    def _sync_value(self) -> None:
        index = self.combo_box.findData(self.editor.value)
        if index < 0:
            raise ValueError("EnumParameter value is not in the combo box")
        self.combo_box.blockSignals(True)
        try:
            self.combo_box.setCurrentIndex(index)
        finally:
            self.combo_box.blockSignals(False)

    def _on_index_changed(self, index: int) -> None:
        if self.updating:
            return
        if not self.editor.parameter.editable:
            self.sync()
            return
        value = self.combo_box.itemData(index)
        try:
            self.editor.commit_user_value(value)
        except Exception:
            self.sync()
            raise


class _IntBinding(_QtEditorBinding):
    def __init__(self, editor: IntEditor, root: QWidget) -> None:
        super().__init__(editor, root)
        spin_box = QSpinBox(root)
        lower = -2_147_483_648 if editor.parameter.minimum is None else editor.parameter.minimum
        upper = 2_147_483_647 if editor.parameter.maximum is None else editor.parameter.maximum
        spin_box.setRange(lower, upper)
        spin_box.setSingleStep(editor.parameter.step)
        spin_box.valueChanged.connect(self._on_value_changed)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(spin_box)
        self.spin_box = spin_box
        self.set_controls((spin_box,))
        self.sync()

    def _sync_value(self) -> None:
        self.spin_box.blockSignals(True)
        try:
            self.spin_box.setValue(self.editor.value)
        finally:
            self.spin_box.blockSignals(False)

    def _on_value_changed(self, value: int) -> None:
        if self.updating:
            return
        try:
            self.editor.commit_user_value(int(value))
        except Exception:
            self.sync()
            raise


class QtParameterAdapter:
    """Map one ParameterEditor to an internal QWidget."""

    def __init__(self, log_service: LogService | None = None) -> None:
        if log_service is not None and not isinstance(log_service, LogService):
            raise TypeError("log_service must be a LogService or None")
        self._log_service = log_service

    def create_widget(
        self,
        editor: ParameterEditor,
        parent: QWidget | None = None,
    ) -> QWidget:
        if isinstance(editor, StructEditor):
            from .struct_parameter import QtStructParameterWidget

            root = QtStructParameterWidget(editor, parent=parent)
            root.setObjectName(f"parameter_editor_{editor.parameter.name}")
            root._lambda_parameter_binding = root
            return root
        if isinstance(editor, ListEditor):
            from .list_parameter import QtListParameterWidget

            root = QtListParameterWidget(editor, parent=parent)
            root.setObjectName(f"parameter_editor_{editor.parameter.name}")
            root._lambda_parameter_binding = root
            return root
        if isinstance(editor, TransformEditor):
            root = QWidget(parent)
            binding = _TransformBinding(editor, root)
        elif isinstance(editor, FloatEditor):
            root = QWidget(parent)
            binding = _FloatBinding(editor, root)
        elif isinstance(editor, ColorEditor):
            root = QtColorParameterWidget(
                editor,
                log_service=self._log_service,
                parent=parent,
            )
            binding = _ColorBinding(editor, root)
        elif isinstance(editor, Float3Editor):
            root = QWidget(parent)
            binding = _Float3Binding(editor, root)
        elif isinstance(editor, FilePathEditor):
            root = QWidget(parent)
            binding = _FilePathBinding(editor, root)
        elif isinstance(editor, StringEditor):
            root = QWidget(parent)
            binding = _StringBinding(editor, root)
        elif isinstance(editor, BoolEditor):
            root = QWidget(parent)
            binding = _BoolBinding(editor, root)
        elif isinstance(editor, EnumEditor):
            root = QWidget(parent)
            binding = _EnumBinding(editor, root)
        elif isinstance(editor, IntEditor):
            root = QWidget(parent)
            binding = _IntBinding(editor, root)
        else:
            raise TypeError("unsupported ParameterEditor")

        root.setObjectName(f"parameter_editor_{editor.parameter.name}")
        root._lambda_parameter_binding = binding  # type: ignore[attr-defined]
        return root


__all__ = ["QtParameterAdapter"]
