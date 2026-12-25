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

"""Application-level render parameter registry for LambdaEngine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .parameter import (
    BoolParameter,
    ColorParameter,
    EnumParameter,
    FilePathParameter,
    Float3Parameter,
    FloatParameter,
    IntParameter,
    Parameter,
    StringParameter,
    TransformParameter,
)
from .parameter_editor import (
    BoolEditor,
    ColorEditor,
    EnumEditor,
    FilePathEditor,
    Float3Editor,
    FloatEditor,
    IntEditor,
    ParameterEditor,
    StringEditor,
    TransformEditor,
    _make_editor,
)
from .parameter_panel import ParameterGroup


RenderParameterCallback = Callable[["RenderParameterChange"], None]
RenderParameterStructureCallback = Callable[[], None]

_ENGINE_OWNER = "lambda_engine"
_RENDERER_OWNER = "lambda_render"
_RESERVED_OWNERS = frozenset((_ENGINE_OWNER, _RENDERER_OWNER))
_SOURCES = frozenset(("ui", "api", "renderer", "engine"))


def _require_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must not be empty")
    if value != value.strip():
        raise ValueError(f"{label} must not have leading or trailing whitespace")
    return value


@dataclass(frozen=True, slots=True)
class RenderParameterChange:
    parameter_id: str
    old_value: object
    new_value: object
    source: str


@dataclass(frozen=True, slots=True)
class RenderParameterHandle:
    parameter_id: str
    owner: str


@dataclass(slots=True)
class _GroupRecord:
    group_id: str
    label: str
    owner: str
    editors: list[ParameterEditor]
    collapsible: bool = False


@dataclass(slots=True)
class _ParameterRecord:
    parameter_id: str
    owner: str
    group_id: str
    parameter: Parameter
    editor: ParameterEditor
    on_change: RenderParameterCallback | None
    source_context: str | None = None
    last_value: object = None
    observer: Callable[[Parameter, object], None] | None = None


class RenderParameterRegistry:
    """Own application-level render parameters and their change semantics."""

    def __init__(self) -> None:
        self._groups: dict[str, _GroupRecord] = {}
        self._parameters: dict[str, _ParameterRecord] = {}
        self._structure_callbacks: list[RenderParameterStructureCallback] = []
        self._value_callbacks: list[RenderParameterCallback] = []
        self._closed = False

    def register_group(
        self,
        group_id: str,
        label: str,
        *,
        owner: str,
    ) -> None:
        self._require_open()
        group_id = _require_text(group_id, "group_id")
        label = _require_text(label, "label")
        owner = self._require_user_owner(owner)
        self._register_group(group_id, label, owner)

    def register_parameter(
        self,
        parameter_id: str,
        parameter: Parameter,
        *,
        group_id: str,
        owner: str,
        on_change: RenderParameterCallback | None = None,
    ) -> RenderParameterHandle:
        self._require_open()
        return self._register_parameter(
            parameter_id,
            parameter,
            group_id=group_id,
            owner=self._require_user_owner(owner),
            on_change=on_change,
        )

    def get_parameter(self, parameter_id: str) -> Parameter:
        self._require_open()
        return self._record(parameter_id).parameter

    def groups_snapshot(self) -> tuple[ParameterGroup, ...]:
        self._require_open()
        return tuple(
            ParameterGroup(
                name=group.group_id,
                label=group.label,
                editors=tuple(group.editors),
                collapsible=group.collapsible,
            )
            for group in self._groups.values()
        )

    def set_value(
        self,
        parameter_id: str,
        value: object,
        *,
        source: str = "api",
    ) -> None:
        self._require_open()
        source = _require_text(source, "source")
        if source not in _SOURCES:
            raise ValueError(f"unsupported render parameter source: {source!r}")
        record = self._record(parameter_id)
        self._set_record_value(record, value, source)

    def unregister(self, handle: RenderParameterHandle) -> None:
        self._require_open()
        if not isinstance(handle, RenderParameterHandle):
            raise TypeError("handle must be a RenderParameterHandle")
        if handle.owner in _RESERVED_OWNERS:
            raise PermissionError("reserved render parameter owner cannot be removed")
        record = self._parameters.get(handle.parameter_id)
        if record is None:
            raise ValueError("render parameter handle is no longer registered")
        if record.owner != handle.owner:
            raise ValueError("render parameter handle owner does not match")
        self._remove_record(record)
        self._notify_structure()

    def unregister_owner(self, owner: str) -> None:
        self._require_open()
        owner = self._require_user_owner(owner)
        records = [
            record
            for record in self._parameters.values()
            if record.owner == owner
        ]
        if not records:
            raise KeyError(f"render parameter owner is not registered: {owner!r}")
        for record in records:
            self._remove_record(record)
        for group_id, group in tuple(self._groups.items()):
            if group.owner == owner and not group.editors:
                del self._groups[group_id]
        self._notify_structure()

    def subscribe_structure(
        self,
        callback: RenderParameterStructureCallback,
    ) -> None:
        self._require_open()
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._structure_callbacks:
            raise ValueError("callback is already subscribed")
        self._structure_callbacks.append(callback)

    def unsubscribe_structure(
        self,
        callback: RenderParameterStructureCallback,
    ) -> None:
        try:
            self._structure_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def subscribe_value(self, callback: RenderParameterCallback) -> None:
        self._require_open()
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._value_callbacks:
            raise ValueError("callback is already subscribed")
        self._value_callbacks.append(callback)

    def unsubscribe_value(self, callback: RenderParameterCallback) -> None:
        try:
            self._value_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def register_engine_group(self, group_id: str, label: str) -> None:
        self._register_internal_group(group_id, label, _ENGINE_OWNER)

    def register_renderer_group(
        self,
        group_id: str,
        label: str,
        *,
        collapsible: bool = False,
    ) -> None:
        self._register_internal_group(
            group_id, label, _RENDERER_OWNER, collapsible=collapsible,
        )

    def register_engine_parameter(
        self,
        parameter_id: str,
        parameter: Parameter,
        *,
        group_id: str,
        on_change: RenderParameterCallback | None = None,
    ) -> None:
        self._register_internal_parameter(
            parameter_id,
            parameter,
            group_id=group_id,
            owner=_ENGINE_OWNER,
            on_change=on_change,
        )

    def register_renderer_parameter(
        self,
        parameter_id: str,
        parameter: Parameter,
        *,
        group_id: str,
        on_change: RenderParameterCallback | None = None,
    ) -> None:
        self._register_internal_parameter(
            parameter_id,
            parameter,
            group_id=group_id,
            owner=_RENDERER_OWNER,
            on_change=on_change,
        )

    def _register_internal_group(
        self,
        group_id: str,
        label: str,
        owner: str,
        *,
        collapsible: bool = False,
    ) -> None:
        self._require_open()
        self._register_group(
            _require_text(group_id, "group_id"),
            _require_text(label, "label"),
            owner,
            collapsible=collapsible,
        )

    def _register_internal_parameter(
        self,
        parameter_id: str,
        parameter: Parameter,
        *,
        group_id: str,
        owner: str,
        on_change: RenderParameterCallback | None,
    ) -> None:
        self._require_open()
        self._register_parameter(
            parameter_id,
            parameter,
            group_id=group_id,
            owner=owner,
            on_change=on_change,
        )

    def _register_group(
        self,
        group_id: str,
        label: str,
        owner: str,
        *,
        collapsible: bool = False,
    ) -> None:
        if type(collapsible) is not bool:
            raise TypeError("collapsible must be a bool")
        if group_id in self._groups:
            raise ValueError(f"render parameter group already exists: {group_id!r}")
        self._groups[group_id] = _GroupRecord(group_id, label, owner, [], collapsible)
        self._notify_structure()

    def _register_parameter(
        self,
        parameter_id: str,
        parameter: Parameter,
        *,
        group_id: str,
        owner: str,
        on_change: RenderParameterCallback | None,
    ) -> RenderParameterHandle:
        parameter_id = _require_text(parameter_id, "parameter_id")
        group_id = _require_text(group_id, "group_id")
        if not isinstance(parameter, Parameter):
            raise TypeError("parameter must be a Parameter")
        if on_change is not None and not callable(on_change):
            raise TypeError("on_change must be callable or None")
        if parameter_id in self._parameters:
            raise ValueError(
                f"render parameter already exists: {parameter_id!r}",
            )
        try:
            group = self._groups[group_id]
        except KeyError as exc:
            raise KeyError(f"render parameter group not found: {group_id!r}") from exc
        if group.owner != owner:
            raise PermissionError("parameter owner does not own the target group")
        editor = _make_editor(parameter)
        record = _ParameterRecord(
            parameter_id,
            owner,
            group_id,
            parameter,
            editor,
            on_change,
            last_value=parameter.value,
        )
        def observer(changed_parameter: Parameter, value: object) -> None:
            self._on_parameter_changed(record, changed_parameter, value)

        record.observer = observer
        parameter.subscribe(observer)
        original_commit = editor.commit_user_value
        editor.commit_user_value = (  # type: ignore[method-assign]
            lambda value, record=record, original=original_commit: self._commit_editor_value(
                record,
                original,
                value,
            )
        )
        self._parameters[parameter_id] = record
        group.editors.append(editor)
        self._notify_structure()
        return RenderParameterHandle(parameter_id, owner)

    def _commit_editor_value(
        self,
        record: _ParameterRecord,
        original_commit: Callable[[object], None],
        value: object,
    ) -> None:
        record.source_context = "ui"
        try:
            original_commit(value)
        finally:
            record.source_context = None

    def _on_parameter_changed(
        self,
        record: _ParameterRecord,
        parameter: Parameter,
        value: object,
    ) -> None:
        if self._closed:
            return
        source = record.source_context or "api"
        old_value = record.last_value
        record.last_value = value
        if old_value == value:
            return
        change = RenderParameterChange(
            record.parameter_id,
            old_value,
            value,
            source,
        )
        if record.on_change is not None:
            record.on_change(change)
        for callback in tuple(self._value_callbacks):
            callback(change)

    def _set_record_value(
        self,
        record: _ParameterRecord,
        value: object,
        source: str,
    ) -> None:
        record.source_context = source
        try:
            record.parameter.set_value(value)
        finally:
            record.source_context = None

    def _remove_record(self, record: _ParameterRecord) -> None:
        del self._parameters[record.parameter_id]
        if record.observer is not None:
            record.parameter.unsubscribe(record.observer)
        group = self._groups[record.group_id]
        group.editors.remove(record.editor)

    def _record(self, parameter_id: str) -> _ParameterRecord:
        parameter_id = _require_text(parameter_id, "parameter_id")
        try:
            return self._parameters[parameter_id]
        except KeyError as exc:
            raise KeyError(f"render parameter not found: {parameter_id!r}") from exc

    def _require_user_owner(self, owner: str) -> str:
        owner = _require_text(owner, "owner")
        if owner in _RESERVED_OWNERS:
            raise PermissionError(f"reserved render parameter owner: {owner!r}")
        return owner

    def _notify_structure(self) -> None:
        if self._closed:
            return
        for callback in tuple(self._structure_callbacks):
            callback()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RenderParameterRegistry has been shut down")

    def _close(self) -> None:
        self._closed = True
        self._structure_callbacks.clear()
        self._value_callbacks.clear()


__all__ = [
    "RenderParameterCallback",
    "RenderParameterChange",
    "RenderParameterHandle",
    "RenderParameterRegistry",
    "RenderParameterStructureCallback",
]
