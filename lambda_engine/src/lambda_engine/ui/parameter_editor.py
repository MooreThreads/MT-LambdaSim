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

"""Qt-independent editor behavior for LambdaEngine parameters."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .color import ColorRGB, ColorRGBA, hsv_to_rgb, validate_rgb
from .parameter import (
    BoolParameter,
    ColorParameter,
    EnumParameter,
    FilePathParameter,
    Float3Parameter,
    FloatParameter,
    IntParameter,
    ListParameter,
    Parameter,
    StringParameter,
    StructParameter,
    TransformParameter,
)


EditorCallback = Callable[[object], None]
_ViewCallback = Callable[["ParameterEditor"], None]


class ParameterEditor:
    """Bind one Parameter to user-edit and external-sync semantics."""

    def __init__(self, parameter: Parameter) -> None:
        if not isinstance(parameter, Parameter):
            raise TypeError("parameter must be a Parameter")
        self._parameter = parameter
        self._user_callbacks: list[EditorCallback] = []
        self._view_callbacks: list[_ViewCallback] = []
        self._parameter.subscribe(self._on_parameter_changed)

    @property
    def parameter(self) -> Parameter:
        return self._parameter

    @property
    def value(self) -> object:
        return self._parameter.value

    def set_value(
        self,
        value: object,
        *,
        notify: bool = True,
    ) -> None:
        if type(notify) is not bool:
            raise TypeError("notify must be a bool")
        self._parameter.set_value(value, notify=notify)
        if not notify:
            self._notify_view()

    def commit_user_value(self, value: object) -> None:
        if not self._parameter.editable:
            raise PermissionError("parameter is not editable")
        if not self._parameter.enabled:
            raise PermissionError("parameter editor is disabled")
        self._parameter.set_value(value, notify=True)
        normalized = self._parameter.value
        for callback in tuple(self._user_callbacks):
            callback(normalized)

    def set_editable(self, editable: bool) -> None:
        self._parameter.set_editable(editable)
        self._notify_view()

    def set_enabled(self, enabled: bool) -> None:
        self._parameter.set_enabled(enabled)
        self._notify_view()

    def set_visible(self, visible: bool) -> None:
        self._parameter.set_visible(visible)
        self._notify_view()

    def subscribe(self, callback: EditorCallback) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._user_callbacks:
            raise ValueError("callback is already subscribed")
        self._user_callbacks.append(callback)

    def unsubscribe(self, callback: EditorCallback) -> None:
        try:
            self._user_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def _subscribe_view(self, callback: _ViewCallback) -> None:
        if not callable(callback):
            raise TypeError("view callback must be callable")
        if callback in self._view_callbacks:
            raise ValueError("view callback is already subscribed")
        self._view_callbacks.append(callback)

    def _unsubscribe_view(self, callback: _ViewCallback) -> None:
        try:
            self._view_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("view callback is not subscribed") from exc

    def _on_parameter_changed(
        self,
        _parameter: Parameter,
        _value: object,
    ) -> None:
        self._notify_view()

    def _notify_view(self) -> None:
        for callback in tuple(self._view_callbacks):
            callback(self)


class FloatEditor(ParameterEditor):
    def __init__(self, parameter: FloatParameter) -> None:
        if not isinstance(parameter, FloatParameter):
            raise TypeError("FloatEditor requires a FloatParameter")
        super().__init__(parameter)

    @property
    def value(self) -> float:
        return self.parameter.value


class Float3Editor(ParameterEditor):
    def __init__(self, parameter: Float3Parameter) -> None:
        if not isinstance(parameter, Float3Parameter):
            raise TypeError("Float3Editor requires a Float3Parameter")
        super().__init__(parameter)

    @property
    def value(self) -> tuple[float, float, float]:
        return self.parameter.value


class TransformEditor(ParameterEditor):
    def __init__(self, parameter: TransformParameter) -> None:
        if not isinstance(parameter, TransformParameter):
            raise TypeError("TransformEditor requires a TransformParameter")
        super().__init__(parameter)

    @property
    def value(self) -> tuple[float, float, float]:
        return self.parameter.value


class ColorEditor(ParameterEditor):
    def __init__(self, parameter: ColorParameter) -> None:
        if not isinstance(parameter, ColorParameter):
            raise TypeError("ColorEditor requires a ColorParameter")
        super().__init__(parameter)

    @property
    def value(self) -> ColorRGB | ColorRGBA:
        return self.parameter.value

    def commit_rgb(
        self,
        value: object,
    ) -> None:
        rgb = validate_rgb(value)
        if self.parameter.has_alpha:
            self.commit_user_value((*rgb, self.value[3]))
            return
        self.commit_user_value(rgb)

    def commit_hsv(self, value: object) -> None:
        self.commit_rgb(hsv_to_rgb(value))  # type: ignore[arg-type]


class StringEditor(ParameterEditor):
    def __init__(self, parameter: StringParameter) -> None:
        if not isinstance(parameter, StringParameter) or isinstance(
            parameter,
            FilePathParameter,
        ):
            raise TypeError("StringEditor requires a StringParameter")
        super().__init__(parameter)

    @property
    def value(self) -> str:
        return self.parameter.value


class FilePathEditor(ParameterEditor):
    def __init__(self, parameter: FilePathParameter) -> None:
        if not isinstance(parameter, FilePathParameter):
            raise TypeError("FilePathEditor requires a FilePathParameter")
        super().__init__(parameter)

    @property
    def value(self) -> str:
        return self.parameter.value

    def browse(self, selected_path: str) -> None:
        """Commit a path selected by a frontend file dialog."""

        if not isinstance(selected_path, str):
            raise TypeError("selected_path must be a string")
        self.commit_user_value(selected_path)


class BoolEditor(ParameterEditor):
    def __init__(self, parameter: BoolParameter) -> None:
        if not isinstance(parameter, BoolParameter):
            raise TypeError("BoolEditor requires a BoolParameter")
        super().__init__(parameter)

    @property
    def value(self) -> bool:
        return self.parameter.value


class EnumEditor(ParameterEditor):
    def __init__(self, parameter: EnumParameter) -> None:
        if not isinstance(parameter, EnumParameter):
            raise TypeError("EnumEditor requires an EnumParameter")
        super().__init__(parameter)

    @property
    def value(self) -> str:
        return self.parameter.value


class IntEditor(ParameterEditor):
    def __init__(self, parameter: IntParameter) -> None:
        if not isinstance(parameter, IntParameter):
            raise TypeError("IntEditor requires an IntParameter")
        super().__init__(parameter)

    @property
    def value(self) -> int:
        return self.parameter.value


class StructEditor(ParameterEditor):
    """Bind child fields to a detached record and commit complete snapshots."""

    def __init__(self, parameter: StructParameter) -> None:
        from .parameter_schema import _schema_values_equal

        if not isinstance(parameter, StructParameter):
            raise TypeError("StructEditor requires a StructParameter")
        self._revision = 0
        self._sync_serial = 0
        self._closed = False
        self._binding = None
        self._field_callbacks = []
        self._snapshot = parameter.value

        def track_change(_parameter, _value):
            value = parameter.value
            if not _schema_values_equal(parameter.dtype, self._snapshot, value):
                self._snapshot = value
                self._revision += 1
                self._rebuild_fields()

        self._track_change = track_change
        parameter.subscribe(track_change)
        super().__init__(parameter)
        self._rebuild_fields()

    @property
    def group(self):
        if self._closed:
            raise RuntimeError("struct editor is closed")
        self._binding.sync()
        return self._group

    @property
    def revision(self) -> int:
        return self._revision

    def set_value(self, value: object, *, notify: bool = True) -> None:
        from .parameter_schema import _schema_values_equal

        if self._closed:
            raise RuntimeError("struct editor is closed")
        if type(notify) is not bool:
            raise TypeError("notify must be a bool")
        normalized = self.parameter._normalize_value(value)
        if not notify:
            self._sync_serial += 1
        changed = not _schema_values_equal(self.parameter.dtype, self._snapshot, normalized)
        self.parameter.set_value(normalized, notify=notify and changed)
        if changed and not notify:
            self._snapshot = self.parameter.value
            self._revision += 1
            self._rebuild_fields()
            self._notify_view()

    def commit_user_value(self, value: object) -> None:
        from .parameter_schema import _schema_values_equal

        if self._closed:
            raise RuntimeError("struct editor is closed")
        if not self.parameter.editable or not self.parameter.enabled:
            raise PermissionError("struct parameter is read-only or disabled")
        normalized = self.parameter._normalize_value(value)
        previous = self.value
        if _schema_values_equal(self.parameter.dtype, previous, normalized):
            return
        sync_serial = self._sync_serial
        callbacks = tuple(self._user_callbacks)
        try:
            self.set_value(normalized)
            for callback in callbacks:
                callback(self.parameter._normalize_value(normalized))
        except Exception:
            # A list commit may synchronously close the row being edited.
            if not self._closed and self._sync_serial == sync_serial:
                self.set_value(previous, notify=False)
            raise

    def _rebuild_fields(self) -> None:
        from .parameter_schema import ParameterSchemaBinding

        for editor, callback in self._field_callbacks:
            editor.unsubscribe(callback)
        self._field_callbacks.clear()
        if self._binding is not None:
            self._binding.close()
        self._working = self.parameter.value
        self._binding = ParameterSchemaBinding(
            self._working,
            is_editable=lambda _name: self.parameter.editable and self.parameter.enabled,
        )
        self._group = self._binding.build(name=self.parameter.name, label=self.parameter.label)
        for editor in self._group.editors:
            callback = lambda value, p=editor.parameter, rev=self.revision: self._commit_field(rev, p, value)
            editor.subscribe(callback)
            self._field_callbacks.append((editor, callback))

    def _commit_field(self, revision: int, parameter: Parameter, value: object) -> None:
        if self._closed or revision != self.revision:
            raise RuntimeError("struct field revision is stale")
        if not self.parameter.editable or not self.parameter.enabled:
            raise PermissionError("struct parameter is read-only or disabled")
        self._binding.commit(parameter, value)
        self.commit_user_value(self._working)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.parameter.unsubscribe(self._track_change)
        self.parameter.unsubscribe(self._on_parameter_changed)
        for editor, callback in self._field_callbacks:
            editor.unsubscribe(callback)
        self._field_callbacks.clear()
        self._binding.close()


class ListEditor(ParameterEditor):
    """Edit complete list snapshots and invalidate old positional row callbacks."""

    def __init__(self, parameter: ListParameter) -> None:
        from .parameter_schema import _schema_values_equal

        if not isinstance(parameter, ListParameter):
            raise TypeError("ListEditor requires a ListParameter")
        self._revision = 0
        self._sync_serial = 0
        self._snapshot = parameter.value

        def track_change(_parameter, _value):
            value = parameter.value
            if not _schema_values_equal(list[parameter.item_type], self._snapshot, value):
                self._snapshot = value
                self._revision += 1

        parameter.subscribe(track_change)
        super().__init__(parameter)

    @property
    def revision(self) -> int:
        return self._revision

    def _require_editable(self) -> None:
        if not self.parameter.editable or not self.parameter.enabled:
            raise PermissionError("list parameter is read-only or disabled")

    def _splice(self, index: int, delete_count: int, values: Sequence[object]) -> None:
        self._require_editable()
        count = self.parameter.count
        if type(index) is not int or type(delete_count) is not int:
            raise TypeError("list indices and counts must be integers")
        if not 0 <= index <= count or not 0 <= delete_count <= count - index:
            raise IndexError("list edit is outside the current elements")
        candidate = self.value
        candidate[index:index + delete_count] = values
        self.commit_user_value(candidate)

    def set_item(self, index: int, value: object) -> None:
        self._require_editable()
        if type(index) is not int:
            raise TypeError("list index must be an integer")
        if not 0 <= index < self.parameter.count:
            raise IndexError("list index is outside the current elements")
        item = self.parameter._make_item_parameter(index, value)
        if not item.editable or not item.enabled:
            raise PermissionError("list item is read-only or disabled")
        self._splice(index, 1, [value])

    def insert_item(self, index: int, value: object) -> None:
        self._splice(index, 0, [value])

    def append_item(self, value: object) -> None:
        self._splice(self.parameter.count, 0, [value])

    def remove_item(self, index: int) -> None:
        self._splice(index, 1, [])

    def resize(self, count: int) -> None:
        self._require_editable()
        if type(count) is not int:
            raise TypeError("list count must be an integer")
        if not self.parameter._minimum_count <= count <= self.parameter._maximum_count:
            raise ValueError("list count is outside the declared limits")
        current = self.parameter.count
        if count <= current:
            self._splice(count, current - count, [])
            return
        self._splice(current, 0, [self.parameter.new_item_factory() for _ in range(count - current)])

    def clear(self) -> None:
        self.resize(0)

    def set_value(self, value: object, *, notify: bool = True) -> None:
        from .parameter_schema import _schema_values_equal

        if type(notify) is not bool:
            raise TypeError("notify must be a bool")
        normalized = self.parameter._normalize_value(value)
        if not notify:
            self._sync_serial += 1
        changed = not _schema_values_equal(list[self.parameter.item_type], self._snapshot, normalized)
        if not changed:
            self.parameter.set_value(normalized, notify=False)
            return
        self.parameter.set_value(normalized, notify=notify)
        if not notify:
            self._snapshot = self.parameter.value
            self._revision += 1
            self._notify_view()

    def commit_user_value(self, value: object) -> None:
        from .parameter_schema import _schema_values_equal

        self._require_editable()
        normalized = self.parameter._normalize_value(value)
        previous = self.value
        if _schema_values_equal(list[self.parameter.item_type], previous, normalized):
            return
        sync_serial = self._sync_serial
        try:
            self.set_value(normalized)
            for callback in tuple(self._user_callbacks):
                callback(self.parameter._normalize_value(normalized))
        except Exception:
            # A binding may already have refreshed the authoritative source.
            if self._sync_serial == sync_serial:
                self.set_value(previous, notify=False)
            raise


def _make_editor(parameter: Parameter) -> ParameterEditor:
    if isinstance(parameter, StructParameter):
        return StructEditor(parameter)
    if isinstance(parameter, ListParameter):
        return ListEditor(parameter)
    if isinstance(parameter, TransformParameter):
        return TransformEditor(parameter)
    if isinstance(parameter, FloatParameter):
        return FloatEditor(parameter)
    if isinstance(parameter, ColorParameter):
        return ColorEditor(parameter)
    if isinstance(parameter, Float3Parameter):
        return Float3Editor(parameter)
    if isinstance(parameter, FilePathParameter):
        return FilePathEditor(parameter)
    if isinstance(parameter, StringParameter):
        return StringEditor(parameter)
    if isinstance(parameter, BoolParameter):
        return BoolEditor(parameter)
    if isinstance(parameter, EnumParameter):
        return EnumEditor(parameter)
    if isinstance(parameter, IntParameter):
        return IntEditor(parameter)
    raise TypeError(f"unsupported render parameter type: {type(parameter)!r}")


__all__ = [
    "StructEditor",
    "ListEditor",
    "BoolEditor",
    "ColorEditor",
    "EditorCallback",
    "EnumEditor",
    "FilePathEditor",
    "Float3Editor",
    "FloatEditor",
    "IntEditor",
    "ParameterEditor",
    "StringEditor",
    "TransformEditor",
]
