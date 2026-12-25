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

"""Pure-Python parameter values and validation for LambdaEngine UI."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import is_dataclass
from enum import Enum
from math import isfinite
from pathlib import Path

import ektro as ek

from .color import ColorRGB, ColorRGBA, validate_rgb, validate_rgba


class ParameterKind(str, Enum):
    FLOAT = "float"
    FLOAT3 = "float3"
    STRING = "string"
    FILE = "file"
    BOOL = "bool"
    ENUM = "enum"
    INT = "int"
    COLOR = "color"
    TRANSFORM = "transform"
    LIST = "list"
    STRUCT = "struct"


class TransformRole(str, Enum):
    TRANSLATION = "translation"
    ROTATION_EULER = "rotation_euler"
    SCALE = "scale"


ParameterObserver = Callable[["Parameter", object], None]


def _require_non_empty_string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must not be empty")
    return value


def _require_name(value: object) -> str:
    name = _require_non_empty_string(value, "name")
    if name != name.strip():
        raise ValueError("name must not have leading or trailing whitespace")
    return name


def _require_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{label} must be a bool")
    return value


def _require_finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be an int or float")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _require_optional_float(value: object, label: str) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, label)


def _require_positive_float(value: object, label: str) -> float:
    result = _require_finite_float(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be greater than zero")
    return result


def _require_non_negative_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be a non-negative int")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _require_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an int")
    return value


def _require_optional_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, label)


class Parameter:
    """Base class for a validated, Qt-independent parameter value."""

    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        self._name = _require_name(name)
        self._label = _require_non_empty_string(label, "label")
        if not isinstance(tooltip, str):
            raise TypeError("tooltip must be a string")
        self._tooltip = tooltip
        self._editable = _require_bool(editable, "editable")
        self._enabled = _require_bool(enabled, "enabled")
        self._visible = _require_bool(visible, "visible")
        self._value = self._normalize_value(value)
        self._observers: list[ParameterObserver] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def label(self) -> str:
        return self._label

    @property
    def kind(self) -> ParameterKind:
        raise NotImplementedError

    @property
    def value(self) -> object:
        return self._value

    @property
    def tooltip(self) -> str:
        return self._tooltip

    @property
    def editable(self) -> bool:
        return self._editable

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def visible(self) -> bool:
        return self._visible

    def set_value(
        self,
        value: object,
        *,
        notify: bool = True,
    ) -> None:
        notify = _require_bool(notify, "notify")
        normalized = self._normalize_value(value)
        self._value = normalized
        if notify:
            for callback in tuple(self._observers):
                callback(self, normalized)

    def set_editable(self, editable: bool) -> None:
        self._editable = _require_bool(editable, "editable")

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = _require_bool(enabled, "enabled")

    def set_visible(self, visible: bool) -> None:
        self._visible = _require_bool(visible, "visible")

    def subscribe(self, callback: ParameterObserver) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._observers:
            raise ValueError("callback is already subscribed")
        self._observers.append(callback)

    def unsubscribe(self, callback: ParameterObserver) -> None:
        try:
            self._observers.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def _normalize_value(self, value: object) -> object:
        return value


class FloatParameter(Parameter):
    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        minimum: object = None,
        maximum: object = None,
        step: object = 0.1,
        decimals: object = 3,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        self._minimum = _require_optional_float(minimum, "minimum")
        self._maximum = _require_optional_float(maximum, "maximum")
        if (
            self._minimum is not None
            and self._maximum is not None
            and self._minimum > self._maximum
        ):
            raise ValueError("minimum must not exceed maximum")
        self._step = _require_positive_float(step, "step")
        self._decimals = _require_non_negative_int(decimals, "decimals")
        super().__init__(
            name=name,
            label=label,
            value=value,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.FLOAT

    @property
    def value(self) -> float:
        return self._value

    @property
    def minimum(self) -> float | None:
        return self._minimum

    @property
    def maximum(self) -> float | None:
        return self._maximum

    @property
    def step(self) -> float:
        return self._step

    @property
    def decimals(self) -> int:
        return self._decimals

    def _normalize_value(self, value: object) -> float:
        result = _require_finite_float(value, "value")
        if self._minimum is not None and result < self._minimum:
            raise ValueError("value is below minimum")
        if self._maximum is not None and result > self._maximum:
            raise ValueError("value is above maximum")
        return result


class Float3Parameter(Parameter):
    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        axis_labels: Iterable[object] = ("X", "Y", "Z"),
        minimum: object = None,
        maximum: object = None,
        step: object = 0.1,
        decimals: object = 3,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        labels = tuple(axis_labels)
        if len(labels) != 3:
            raise ValueError("axis_labels must contain exactly three labels")
        if any(
            not isinstance(axis, str) or not axis.strip()
            for axis in labels
        ):
            raise ValueError("axis_labels must contain non-empty strings")
        self._axis_labels = labels
        self._minimum = _require_optional_float(minimum, "minimum")
        self._maximum = _require_optional_float(maximum, "maximum")
        if (
            self._minimum is not None
            and self._maximum is not None
            and self._minimum > self._maximum
        ):
            raise ValueError("minimum must not exceed maximum")
        self._step = _require_positive_float(step, "step")
        self._decimals = _require_non_negative_int(decimals, "decimals")
        super().__init__(
            name=name,
            label=label,
            value=value,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.FLOAT3

    @property
    def value(self) -> tuple[float, float, float]:
        return self._value

    @property
    def axis_labels(self) -> tuple[str, str, str]:
        return self._axis_labels

    @property
    def minimum(self) -> float | None:
        return self._minimum

    @property
    def maximum(self) -> float | None:
        return self._maximum

    @property
    def step(self) -> float:
        return self._step

    @property
    def decimals(self) -> int:
        return self._decimals

    def _normalize_value(self, value: object) -> tuple[float, float, float]:
        if isinstance(value, (str, bytes)):
            raise TypeError("value must be an iterable of three numbers")
        try:
            values = tuple(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError("value must be an iterable of three numbers") from exc
        if len(values) != 3:
            raise ValueError("value must contain exactly three numbers")
        result = tuple(
            _require_finite_float(component, f"value[{index}]")
            for index, component in enumerate(values)
        )
        if self._minimum is not None and any(
            component < self._minimum for component in result
        ):
            raise ValueError("value contains a component below minimum")
        if self._maximum is not None and any(
            component > self._maximum for component in result
        ):
            raise ValueError("value contains a component above maximum")
        return result  # type: ignore[return-value]


class TransformParameter(Float3Parameter):
    """A three-component value with explicit transform semantics."""

    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        role: TransformRole | str,
        axis_labels: Iterable[object] = ("X", "Y", "Z"),
        minimum: object = None,
        maximum: object = None,
        step: object = 0.1,
        decimals: object = 3,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        try:
            self._role = (
                role
                if isinstance(role, TransformRole)
                else TransformRole(role)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("role must be a supported TransformRole") from exc
        super().__init__(
            name=name,
            label=label,
            value=value,
            axis_labels=axis_labels,
            minimum=minimum,
            maximum=maximum,
            step=step,
            decimals=decimals,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.TRANSFORM

    @property
    def role(self) -> TransformRole:
        return self._role


class ColorParameter(Parameter):
    """A finite RGB or explicitly selected RGBA parameter.

    Negative and greater-than-one components are preserved, including Alpha.
    The component count is fixed by ``has_alpha`` at construction.
    """

    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        has_alpha: bool = False,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        self._has_alpha = _require_bool(has_alpha, "has_alpha")
        super().__init__(
            name=name,
            label=label,
            value=value,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.COLOR

    @property
    def has_alpha(self) -> bool:
        return self._has_alpha

    @property
    def value(self) -> ColorRGB | ColorRGBA:
        return self._value

    def _normalize_value(
        self,
        value: object,
    ) -> ColorRGB | ColorRGBA:
        if self.has_alpha:
            return validate_rgba(value)
        return validate_rgb(value)


class StringParameter(Parameter):
    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        placeholder: str = "",
        max_length: object = None,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        if not isinstance(placeholder, str):
            raise TypeError("placeholder must be a string")
        if max_length is not None:
            max_length = _require_non_negative_int(max_length, "max_length")
        self._placeholder = placeholder
        self._max_length = max_length
        super().__init__(
            name=name,
            label=label,
            value=value,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.STRING

    @property
    def value(self) -> str:
        return self._value

    @property
    def placeholder(self) -> str:
        return self._placeholder

    @property
    def max_length(self) -> int | None:
        return self._max_length

    def _normalize_value(self, value: object) -> str:
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        if self._max_length is not None and len(value) > self._max_length:
            raise ValueError("value exceeds max_length")
        return value


class FilePathParameter(StringParameter):
    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        dialog_title: str = "Select File",
        name_filter: str = "All Files (*)",
        must_exist: bool = False,
        allow_empty: bool = False,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        if not isinstance(dialog_title, str):
            raise TypeError("dialog_title must be a string")
        if not isinstance(name_filter, str):
            raise TypeError("name_filter must be a string")
        must_exist = _require_bool(must_exist, "must_exist")
        allow_empty = _require_bool(allow_empty, "allow_empty")
        self._dialog_title = dialog_title
        self._name_filter = name_filter
        self._must_exist = must_exist
        self._allow_empty = allow_empty
        super().__init__(
            name=name,
            label=label,
            value=value,
            placeholder="",
            max_length=None,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.FILE

    @property
    def dialog_title(self) -> str:
        return self._dialog_title

    @property
    def name_filter(self) -> str:
        return self._name_filter

    @property
    def must_exist(self) -> bool:
        return self._must_exist

    @property
    def allow_empty(self) -> bool:
        return self._allow_empty

    def _normalize_value(self, value: object) -> str:
        result = super()._normalize_value(value)
        if not result and not self._allow_empty:
            raise ValueError("value must not be empty")
        if result and self._must_exist and not Path(result).is_file():
            raise FileNotFoundError(result)
        return result


class BoolParameter(Parameter):
    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.BOOL

    @property
    def value(self) -> bool:
        return self._value

    def _normalize_value(self, value: object) -> bool:
        if type(value) is not bool:
            raise TypeError("value must be a bool")
        return value


class EnumOption:
    __slots__ = ("_value", "_label")

    def __init__(self, value: object, label: object) -> None:
        self._value = _require_non_empty_string(value, "EnumOption.value")
        self._label = _require_non_empty_string(label, "EnumOption.label")

    @property
    def value(self) -> str:
        return self._value

    @property
    def label(self) -> str:
        return self._label

    def __repr__(self) -> str:
        return f"EnumOption(value={self.value!r}, label={self.label!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnumOption):
            return NotImplemented
        return self.value == other.value and self.label == other.label

    def __hash__(self) -> int:
        return hash((self.value, self.label))


class EnumParameter(Parameter):
    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        options: Iterable[EnumOption],
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        normalized_options = tuple(options)
        if not normalized_options:
            raise ValueError("options must contain at least one EnumOption")
        if any(not isinstance(option, EnumOption) for option in normalized_options):
            raise TypeError("options must contain EnumOption values")
        values = tuple(option.value for option in normalized_options)
        if len(set(values)) != len(values):
            raise ValueError("EnumOption values must be unique")
        self._options = normalized_options
        super().__init__(
            name=name,
            label=label,
            value=value,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.ENUM

    @property
    def value(self) -> str:
        return self._value

    @property
    def options(self) -> tuple[EnumOption, ...]:
        return self._options

    def _normalize_value(self, value: object) -> str:
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        if value not in {option.value for option in self._options}:
            raise ValueError(f"value is not a valid enum option: {value!r}")
        return value


class IntParameter(Parameter):
    def __init__(
        self,
        *,
        name: str,
        label: str,
        value: object,
        minimum: object = None,
        maximum: object = None,
        step: object = 1,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        self._minimum = _require_optional_int(minimum, "minimum")
        self._maximum = _require_optional_int(maximum, "maximum")
        if (
            self._minimum is not None
            and self._maximum is not None
            and self._minimum > self._maximum
        ):
            raise ValueError("minimum must not exceed maximum")
        self._step = _require_int(step, "step")
        if self._step <= 0:
            raise ValueError("step must be greater than zero")
        super().__init__(
            name=name,
            label=label,
            value=value,
            tooltip=tooltip,
            editable=editable,
            enabled=enabled,
            visible=visible,
        )

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.INT

    @property
    def value(self) -> int:
        return self._value

    @property
    def minimum(self) -> int | None:
        return self._minimum

    @property
    def maximum(self) -> int | None:
        return self._maximum

    @property
    def step(self) -> int:
        return self._step

    def _normalize_value(self, value: object) -> int:
        result = _require_int(value, "value")
        if self._minimum is not None and result < self._minimum:
            raise ValueError("value is below minimum")
        if self._maximum is not None and result > self._maximum:
            raise ValueError("value is above maximum")
        return result


class StructParameter(Parameter):
    """A detached dataclass value whose visible fields use the shared schema."""

    def __init__(
        self, *, name: str, value: object, dtype: type, label: str | None = None,
        tooltip: str = "", editable: bool = True, enabled: bool = True, visible: bool = True,
    ) -> None:
        from .parameter_schema import _struct_fields

        _struct_fields(dtype)
        self._dtype = dtype
        super().__init__(name=name, label=name if label is None else label, value=value,
                         tooltip=tooltip, editable=editable, enabled=enabled, visible=visible)

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.STRUCT

    @property
    def dtype(self) -> type:
        return self._dtype

    @property
    def value(self) -> object:
        from .parameter_schema import _copy_schema_value

        return _copy_schema_value(self._dtype, self._value)

    def _normalize_value(self, value: object) -> object:
        from .parameter_schema import (
            _collect_declared_fields, _coerce_schema_value, _copy_schema_value, _create_schema_parameter,
        )

        result = _copy_schema_value(self._dtype, value)
        for declaration in _collect_declared_fields(result):
            parameter = _create_schema_parameter(declaration, namespace=self.name)
            typed = _coerce_schema_value(declaration.dtype, parameter.value)
            object.__setattr__(result, declaration.name, typed)
        return result

    def set_value(self, value: object, *, notify: bool = True) -> None:
        notify = _require_bool(notify, "notify")
        self._value = self._normalize_value(value)
        if notify:
            for callback in tuple(self._observers):
                callback(self, self.value)


class ListParameter(Parameter):
    """A variable-length, typed list with detached mutable element values."""

    def __init__(
        self,
        *,
        name: str,
        value: list[object],
        item_type: type,
        item_metadata: Mapping[str, object],
        new_item_factory: Callable[[], object],
        label: str | None = None,
        minimum_count: int = 0,
        maximum_count: int | None = None,
        tooltip: str = "",
        editable: bool = True,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        from .parameter_schema import _require_ui_metadata

        if item_type not in (float, int, bool, str, ek.vec3, ek.vec3d) and not (
            isinstance(item_type, type) and is_dataclass(item_type)
        ):
            raise TypeError("unsupported list item_type")
        if not callable(new_item_factory):
            raise TypeError("new_item_factory must be callable")
        metadata = _require_ui_metadata(item_type, item_metadata)
        if metadata["ui"] not in (ParameterKind.FLOAT, ParameterKind.INT, ParameterKind.BOOL,
                                  ParameterKind.STRING, ParameterKind.FILE, ParameterKind.ENUM,
                                  ParameterKind.FLOAT3, ParameterKind.STRUCT):
            raise TypeError("unsupported list item editor kind")
        self._item_type = item_type
        self._item_metadata = metadata
        self._new_item_factory = new_item_factory
        self._minimum_count = _require_non_negative_int(minimum_count, "minimum_count")
        self._maximum_count = (2**31 - 1 if maximum_count is None
                               else _require_non_negative_int(maximum_count, "maximum_count"))
        if not self._minimum_count <= self._maximum_count <= 2**31 - 1:
            raise ValueError("list count limits must satisfy 0 <= minimum <= maximum <= 2**31-1")
        super().__init__(name=name, label=name if label is None else label, value=value,
                         tooltip=tooltip, editable=editable, enabled=enabled, visible=visible)

    @property
    def kind(self) -> ParameterKind:
        return ParameterKind.LIST

    @property
    def value(self) -> list[object]:
        if is_dataclass(self._item_type):
            from .parameter_schema import _copy_schema_value

            return [_copy_schema_value(self._item_type, item) for item in self._value]
        if self._item_type in (ek.vec3, ek.vec3d):
            return [self._item_type(*item) for item in self._value]
        return list(self._value)

    @property
    def count(self) -> int:
        return len(self._value)

    @property
    def item_type(self) -> type:
        return self._item_type

    @property
    def item_metadata(self) -> Mapping[str, object]:
        return self._item_metadata

    @property
    def new_item_factory(self) -> Callable[[], object]:
        return self._new_item_factory

    def _make_item_parameter(self, index: int, value: object) -> Parameter:
        from .parameter_schema import _PARAMETER_TYPES

        if type(value) in (ek.vec3, ek.vec3d) and type(value) is not self._item_type:
            raise TypeError("list vector item has a different declared type")
        options = {key: val for key, val in self._item_metadata.items() if key not in {"ui", "data"}}
        options.setdefault("label", self.name)
        if self._item_metadata["ui"] is ParameterKind.STRUCT:
            options["dtype"] = self._item_type
        return _PARAMETER_TYPES[self._item_metadata["ui"]](
            name=f"{self.name}[{index}]", value=value, **options,
        )

    def _normalize_value(self, value: object) -> list[object]:
        if not isinstance(value, list):
            raise TypeError("list parameter value must be a Python list")
        if not self._minimum_count <= len(value) <= self._maximum_count:
            raise ValueError("list count is outside the declared limits")
        result = []
        for index, item in enumerate(value):
            normalized = self._make_item_parameter(index, item).value
            if self._item_type in (ek.vec3, ek.vec3d):
                normalized = self._item_type(*normalized)
                if not all(isfinite(float(component)) for component in normalized):
                    raise ValueError("list item exceeds the declared vector dtype range")
            result.append(normalized)
        return result

    def set_value(self, value: object, *, notify: bool = True) -> None:
        notify = _require_bool(notify, "notify")
        self._value = self._normalize_value(value)
        if notify:
            for callback in tuple(self._observers):
                callback(self, self.value)


__all__ = [
    "StructParameter",
    "ListParameter",
    "BoolParameter",
    "ColorParameter",
    "EnumOption",
    "EnumParameter",
    "FilePathParameter",
    "Float3Parameter",
    "TransformParameter",
    "TransformRole",
    "FloatParameter",
    "IntParameter",
    "Parameter",
    "ParameterKind",
    "ParameterObserver",
    "StringParameter",
]
