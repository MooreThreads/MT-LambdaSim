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

"""Qt-independent ParameterPanel composition and selection binding."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .parameter import Parameter
from .parameter_editor import ParameterEditor


@runtime_checkable
class SelectionLike(Protocol):
    """Structural selection contract shared across editor outliner implementations."""

    @property
    def prim_path(self) -> str:
        ...


EditorSelection = SelectionLike
PanelStructureCallback = Callable[[], None]


def _require_name(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must not be empty")
    if value != value.strip():
        raise ValueError(f"{label} must not have leading or trailing whitespace")
    return value


@dataclass(frozen=True, slots=True)
class ParameterGroup:
    name: str
    label: str
    editors: tuple[ParameterEditor, ...]
    secondary_label: str | None = None
    collapsible: bool = False
    actions: tuple[tuple[str, Callable[[], None]], ...] = ()

    def __post_init__(self) -> None:
        if type(self.collapsible) is not bool:
            raise TypeError("ParameterGroup.collapsible must be a bool")
        _require_name(self.name, "ParameterGroup.name")
        _require_name(self.label, "ParameterGroup.label")
        if self.secondary_label is not None:
            _require_name(
                self.secondary_label,
                "ParameterGroup.secondary_label",
            )
        editors = tuple(self.editors)
        if any(not isinstance(editor, ParameterEditor) for editor in editors):
            raise TypeError("ParameterGroup.editors must contain ParameterEditor values")
        object.__setattr__(self, "editors", editors)
        actions = tuple(self.actions)
        for label, callback in actions:
            _require_name(label, "ParameterGroup action label")
            if not callable(callback):
                raise TypeError("ParameterGroup action callback must be callable")
        object.__setattr__(self, "actions", actions)


@runtime_checkable
class ParameterPanelSource(Protocol):
    def build(
        self,
        selection: EditorSelection,
    ) -> tuple[ParameterGroup, ...]: ...

    def commit(
        self,
        selection: EditorSelection,
        parameter: Parameter,
        value: object,
    ) -> None: ...


class ParameterPanel:
    """Own the active selection and the corresponding editor groups."""

    def __init__(
        self,
        *,
        source: ParameterPanelSource | None = None,
    ) -> None:
        self._source: ParameterPanelSource | None = None
        self._selection: EditorSelection | None = None
        self._groups: tuple[ParameterGroup, ...] = ()
        self._structure_callbacks: list[PanelStructureCallback] = []
        self._editor_callbacks: dict[ParameterEditor, Callable[[object], None]] = {}
        if source is not None:
            self.set_source(source)

    @property
    def source(self) -> ParameterPanelSource | None:
        return self._source

    @property
    def selection(self) -> EditorSelection | None:
        return self._selection

    @property
    def groups(self) -> tuple[ParameterGroup, ...]:
        return self._groups

    @property
    def editors(self) -> tuple[ParameterEditor, ...]:
        return tuple(
            editor
            for group in self._groups
            for editor in group.editors
        )

    def set_source(
        self,
        source: ParameterPanelSource | None,
    ) -> None:
        if source is not None and not isinstance(source, ParameterPanelSource):
            raise TypeError("source must implement ParameterPanelSource")

        if source is None:
            self._source = None
            self._replace_groups(())
            return

        new_groups = ()
        if self._selection is not None:
            new_groups = self._validate_groups(
                source.build(self._selection),
            )
        self._source = source
        self._replace_groups(new_groups)

    def set_selection(
        self,
        selection: EditorSelection | None,
    ) -> None:
        if selection is not None and not isinstance(
            selection,
            SelectionLike,
        ):
            raise TypeError("selection must be an EditorSelection or None")

        if selection is None:
            self.clear()
            return

        groups = ()
        if self._source is not None:
            groups = self._validate_groups(self._source.build(selection))
        self._selection = selection
        self._replace_groups(groups)

    def set_groups(
        self,
        groups: Iterable[ParameterGroup],
    ) -> None:
        self._replace_groups(self._validate_groups(groups))

    def clear(self) -> None:
        self._selection = None
        self._replace_groups(())

    def refresh(self) -> None:
        if self._source is None:
            raise RuntimeError("cannot refresh a panel without a source")
        if self._selection is None:
            raise RuntimeError("cannot refresh a panel without a selection")
        groups = self._validate_groups(self._source.build(self._selection))
        self._replace_groups(groups)

    def subscribe(self, callback: PanelStructureCallback) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._structure_callbacks:
            raise ValueError("callback is already subscribed")
        self._structure_callbacks.append(callback)

    def unsubscribe(self, callback: PanelStructureCallback) -> None:
        try:
            self._structure_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def _replace_groups(
        self,
        groups: tuple[ParameterGroup, ...],
    ) -> None:
        self._unsubscribe_editors()
        self._groups = groups
        for editor in self.editors:
            callback = self._make_editor_callback(editor)
            self._editor_callbacks[editor] = callback
            editor.subscribe(callback)
        for callback in tuple(self._structure_callbacks):
            callback()

    def _make_editor_callback(
        self,
        editor: ParameterEditor,
    ) -> Callable[[object], None]:
        def on_user_value(value: object) -> None:
            self._on_editor_commit(editor, value)

        return on_user_value

    def _on_editor_commit(
        self,
        editor: ParameterEditor,
        value: object,
    ) -> None:
        if self._source is None:
            return
        if self._selection is None:
            raise RuntimeError("parameter editor has no active selection")
        try:
            self._source.commit(
                self._selection,
                editor.parameter,
                value,
            )
        except Exception:
            self.refresh()
            raise

    def _unsubscribe_editors(self) -> None:
        for editor, callback in tuple(self._editor_callbacks.items()):
            editor.unsubscribe(callback)
        self._editor_callbacks.clear()

    @staticmethod
    def _validate_groups(
        groups: Iterable[ParameterGroup],
    ) -> tuple[ParameterGroup, ...]:
        normalized = tuple(groups)
        if any(not isinstance(group, ParameterGroup) for group in normalized):
            raise TypeError("groups must contain ParameterGroup values")

        group_names: set[str] = set()
        parameter_names: set[str] = set()
        for group in normalized:
            if group.name in group_names:
                raise ValueError(f"duplicate ParameterGroup name: {group.name!r}")
            group_names.add(group.name)
            for editor in group.editors:
                name = editor.parameter.name
                if name in parameter_names:
                    raise ValueError(f"duplicate parameter name: {name!r}")
                parameter_names.add(name)
        return normalized


__all__ = [
    "ParameterGroup",
    "ParameterPanel",
    "ParameterPanelSource",
    "PanelStructureCallback",
]
