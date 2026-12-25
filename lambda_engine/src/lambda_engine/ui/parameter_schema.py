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

"""Declarative parameter schemas and instance bindings, independent of Scene."""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import Field, dataclass, fields, is_dataclass
from math import isfinite
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, get_type_hints, get_origin, get_args

import ektro as ek

from .parameter import (
    BoolParameter, ColorParameter, EnumParameter, FilePathParameter,
    Float3Parameter, FloatParameter, IntParameter, ListParameter, Parameter, ParameterKind,
    StringParameter, StructParameter, TransformParameter, TransformRole,
)
from .parameter_editor import ParameterEditor, StructEditor, _make_editor

if TYPE_CHECKING:
    from .parameter_panel import ParameterGroup


def _component_base_class() -> type | None:
    module = sys.modules.get("lambda_engine.components.base")
    if module is None:
        return None
    base = getattr(module, "Component", None)
    return base if isinstance(base, type) else None


def _is_component_type(
    dtype: object,
) -> bool:
    base = _component_base_class()
    return base is not None and isinstance(dtype, type) and issubclass(dtype, base)


def _is_component_instance(
    instance: object,
) -> bool:
    base = _component_base_class()
    return base is not None and isinstance(instance, base)


_VECTORS = (ek.vec3, ek.vec3d, ek.vec4, ek.vec4d)
_PARAMETER_TYPES = {
    ParameterKind.FLOAT: FloatParameter,
    ParameterKind.INT: IntParameter,
    ParameterKind.BOOL: BoolParameter,
    ParameterKind.STRING: StringParameter,
    ParameterKind.FILE: FilePathParameter,
    ParameterKind.ENUM: EnumParameter,
    ParameterKind.FLOAT3: Float3Parameter,
    ParameterKind.TRANSFORM: TransformParameter,
    ParameterKind.COLOR: ColorParameter,
    ParameterKind.LIST: ListParameter,
    ParameterKind.STRUCT: StructParameter,
}
_UI_DTYPES = {
    ParameterKind.FLOAT: (float,),
    ParameterKind.INT: (int,),
    ParameterKind.BOOL: (bool,),
    ParameterKind.STRING: (str,),
    ParameterKind.FILE: (str,),
    ParameterKind.ENUM: (str,),
    ParameterKind.FLOAT3: (ek.vec3, ek.vec3d),
    ParameterKind.TRANSFORM: (ek.vec3, ek.vec3d),
    ParameterKind.COLOR: _VECTORS,
}
_COMMON_KEYS = {"ui", "data", "label", "tooltip", "editable", "enabled", "visible"}
_NUMBER_KEYS = {"minimum", "maximum", "step"}
_VECTOR_KEYS = _NUMBER_KEYS | {"decimals", "axis_labels"}
_UI_KEYS = {
    ParameterKind.FLOAT: _NUMBER_KEYS | {"decimals"},
    ParameterKind.INT: _NUMBER_KEYS,
    ParameterKind.BOOL: set(),
    ParameterKind.STRING: {"placeholder", "max_length"},
    ParameterKind.FILE: {"dialog_title", "name_filter", "must_exist", "allow_empty"},
    ParameterKind.ENUM: {"options"},
    ParameterKind.FLOAT3: _VECTOR_KEYS,
    ParameterKind.TRANSFORM: _VECTOR_KEYS | {"role"},
    ParameterKind.COLOR: set(),
    ParameterKind.LIST: {"item_metadata", "new_item_factory", "minimum_count", "maximum_count"},
    ParameterKind.STRUCT: set(),
}


@dataclass(frozen=True)
class _SchemaField:
    name: str
    dtype: object
    metadata: Mapping[str, object]
    get_value: Callable[[], object]
    set_value: Callable[[object], None] | None
    is_editable: Callable[[], bool] | None


def _struct_fields(
    dtype: type,
    *,
    ancestors: tuple[type, ...] = (),
) -> tuple[tuple[Field, object], ...]:
    if not isinstance(dtype, type) or not is_dataclass(dtype) or _is_component_type(dtype):
        raise TypeError("struct requires a dataclass value type, not a Component")
    if dtype in ancestors:
        raise TypeError(f"recursive struct type: {dtype.__name__}")
    if hasattr(dtype, "on_parameter_build"):
        raise TypeError("struct records require static field declarations")
    annotations = get_type_hints(dtype)
    result = []
    for declaration in fields(dtype):
        field_type = annotations[declaration.name]
        if field_type in (float, int, bool, str, *_VECTORS):
            result.append((declaration, field_type))
            continue
        try:
            _struct_fields(field_type, ancestors=(*ancestors, dtype))
        except (TypeError, NameError) as error:
            raise type(error)(f"{dtype.__name__}.{declaration.name}: {error}") from error
        result.append((declaration, field_type))
    return tuple(result)


def _copy_schema_value(dtype: object, value: object) -> object:
    if get_origin(dtype) is list:
        return [_copy_schema_value(get_args(dtype)[0], item) for item in value]
    if isinstance(dtype, type) and is_dataclass(dtype):
        if type(value) is not dtype:
            raise TypeError(f"expected an exact {dtype.__name__} instance")
        result = object.__new__(dtype)
        for declaration, field_type in _struct_fields(dtype):
            try:
                item = _copy_schema_value(field_type, getattr(value, declaration.name))
            except (TypeError, ValueError, AttributeError) as error:
                raise type(error)(f"{dtype.__name__}.{declaration.name}: {error}") from error
            object.__setattr__(result, declaration.name, item)
        return result
    if dtype in _VECTORS:
        return _coerce_schema_value(dtype, value)
    if type(value) is not dtype and not (dtype is float and type(value) is int):
        raise TypeError(f"expected {dtype.__name__} value")
    if dtype is float and not isfinite(value):
        raise ValueError("struct float must be finite")
    return dtype(value)


def _require_ui_metadata(
    dtype: object,
    metadata: Mapping[str, object],
) -> Mapping[str, object]:
    if not isinstance(metadata, Mapping):
        raise TypeError("field metadata must be a mapping")
    kind = ParameterKind(metadata["ui"])
    if kind is ParameterKind.LIST:
        args = get_args(dtype)
        if get_origin(dtype) is not list or len(args) != 1:
            raise TypeError("list parameters require list[T]")
        if args[0] not in (float, int, bool, str, ek.vec3, ek.vec3d):
            _struct_fields(args[0])
    elif kind is ParameterKind.STRUCT:
        _struct_fields(dtype)
    elif dtype not in _UI_DTYPES[kind]:
        raise TypeError(f"dtype {dtype!r} does not match ui={kind.value!r}")
    unknown = set(metadata) - _COMMON_KEYS - _UI_KEYS[kind]
    if unknown:
        raise ValueError(f"unknown UI configuration: {sorted(unknown)!r}")
    result = dict(metadata)
    result["ui"] = kind
    for key in ("editable", "enabled", "visible"):
        if key in result and type(result[key]) is not bool:
            raise TypeError(f"{key} must be a bool")
    for key in ("options", "axis_labels"):
        if key in result:
            result[key] = tuple(result[key])
    if kind is ParameterKind.TRANSFORM:
        result["role"] = TransformRole(result["role"])
    if kind is ParameterKind.ENUM and "options" not in result:
        raise ValueError("enum requires options")
    if kind is ParameterKind.LIST:
        result["item_metadata"] = _require_ui_metadata(get_args(dtype)[0], result["item_metadata"])
        if not callable(result["new_item_factory"]):
            raise TypeError("new_item_factory must be callable")
    return MappingProxyType(result)


def _collect_declared_fields(instance: object) -> tuple[_SchemaField, ...]:
    if isinstance(instance, type) or not is_dataclass(instance):
        raise TypeError("parameter schema requires an initialized dataclass instance")
    cls = type(instance)
    frozen = cls.__dataclass_params__.frozen
    result = []
    for declaration in fields(instance):
        if "ui" not in declaration.metadata:
            continue
        owner = next(base for base in cls.__mro__
                     if declaration.name in vars(base).get("__annotations__", {}))
        annotations = SimpleNamespace(__annotations__={declaration.name: declaration.type})
        try:
            dtype = get_type_hints(
                annotations, globalns=vars(sys.modules[owner.__module__]),
                localns=dict(vars(owner)),
            )[declaration.name]
            metadata = _require_ui_metadata(dtype, declaration.metadata)
        except (TypeError, ValueError, KeyError, NameError) as exc:
            raise type(exc)(f"{cls.__name__}.{declaration.name}: {exc}") from exc
        getter = lambda name=declaration.name: getattr(instance, name)
        setter = None if frozen else lambda value, name=declaration.name: setattr(instance, name, value)
        result.append(_SchemaField(declaration.name, dtype, metadata, getter, setter, None))
    return tuple(result)


def _coerce_schema_value(dtype: object, value: object) -> object:
    if get_origin(dtype) is list:
        return [_coerce_schema_value(get_args(dtype)[0], item) for item in value]
    if isinstance(dtype, type) and is_dataclass(dtype):
        return _copy_schema_value(dtype, value)
    if dtype not in _VECTORS:
        return dtype(value)
    result = dtype(*tuple(value))
    if not all(isfinite(float(component)) for component in result):
        raise ValueError("value exceeds the declared vector dtype range")
    return result


def _schema_values_equal(dtype: object, left: object, right: object) -> bool:
    if get_origin(dtype) is list:
        item_type = get_args(dtype)[0]
        return len(left) == len(right) and all(
            _schema_values_equal(item_type, a, b) for a, b in zip(left, right)
        )
    if dtype in _VECTORS:
        return tuple(left) == tuple(right)
    if isinstance(dtype, type) and is_dataclass(dtype):
        return all(_schema_values_equal(t, getattr(left, f.name), getattr(right, f.name))
                   for f, t in _struct_fields(dtype))
    return left == right


def _create_schema_parameter(
    field: _SchemaField,
    *,
    namespace: str,
) -> Parameter:
    metadata = field.metadata
    kind = metadata["ui"]
    options = {key: value for key, value in metadata.items() if key not in {"ui", "data"}}
    default_label = field.name
    if kind is ParameterKind.TRANSFORM:
        default_label = {
            TransformRole.TRANSLATION: "Translate",
            TransformRole.ROTATION_EULER: "Rotate",
            TransformRole.SCALE: "Scale",
        }[metadata["role"]]
    options.setdefault("label", default_label)
    if kind is ParameterKind.COLOR:
        options["has_alpha"] = field.dtype in (ek.vec4, ek.vec4d)
    if kind is ParameterKind.LIST:
        options["item_type"] = get_args(field.dtype)[0]
    if kind is ParameterKind.STRUCT:
        options["dtype"] = field.dtype
    try:
        parameter = _PARAMETER_TYPES[kind](
            name=f"{namespace}.{field.name}", value=field.get_value(), **options,
        )
        _coerce_schema_value(field.dtype, parameter.value)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{namespace}.{field.name}: {exc}") from exc
    return parameter


def _create_schema_editor(field: _SchemaField, *, namespace: str) -> ParameterEditor:
    return _make_editor(_create_schema_parameter(field, namespace=namespace))


class ParameterSchema:
    """Collect static and dynamic declarations before one build is sealed."""

    def __init__(self, instance: object) -> None:
        declared = _collect_declared_fields(instance)
        self._instance = instance
        self._declared_names = frozenset(field.name for field in fields(instance))
        self._fields = {field.name: field for field in declared}
        self._sealed = False

    def add_field(
        self, *, name: str, dtype: object, metadata: Mapping[str, object],
        get_value: Callable[[], object],
        set_value: Callable[[object], None] | None = None,
        is_editable: Callable[[], bool] | None = None,
    ) -> None:
        if self._sealed:
            raise RuntimeError("parameter schema is sealed")
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError("field name must be a nonempty, trimmed string")
        if name in self._declared_names or name in self._fields:
            raise ValueError(f"duplicate schema field: {name!r}")
        if not callable(get_value):
            raise TypeError("get_value must be callable")
        if set_value is not None and not callable(set_value):
            raise TypeError("set_value must be callable or None")
        if is_editable is not None and not callable(is_editable):
            raise TypeError("is_editable must be callable or None")
        try:
            validated = _require_ui_metadata(dtype, metadata)
        except (TypeError, ValueError, KeyError) as exc:
            raise type(exc)(f"{type(self._instance).__name__}.{name}: {exc}") from exc
        self._fields[name] = _SchemaField(name, dtype, validated, get_value, set_value, is_editable)

    def _seal(self) -> tuple[_SchemaField, ...]:
        self._sealed = True
        return tuple(self._fields.values())


class ParameterSchemaBinding:
    """Own current editors and route typed field edits to their real accessors."""

    def __init__(
        self, instance: object, *,
        refresh_values: Callable[[], None] | None = None,
        is_editable: Callable[[str], bool] | None = None,
        batch_fields: tuple[str, ...] = (),
        apply_changes: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        if isinstance(instance, type) or not is_dataclass(instance):
            raise TypeError("binding requires an initialized dataclass instance")
        for callback in (refresh_values, is_editable, apply_changes):
            if callback is not None and not callable(callback):
                raise TypeError("binding callbacks must be callable or None")
        batch_fields = tuple(batch_fields)
        if any(not isinstance(name, str) or not name for name in batch_fields):
            raise TypeError("batch_fields must contain field names")
        if len(set(batch_fields)) != len(batch_fields):
            raise ValueError("duplicate batch field")
        if bool(batch_fields) != (apply_changes is not None):
            raise ValueError("batch_fields and apply_changes must be provided together")
        self._instance = instance
        self._refresh_values = refresh_values
        self._is_editable = is_editable
        self._batch_fields = batch_fields
        self._apply_changes = apply_changes
        self._schema: ParameterSchema | None = None
        self._records: dict[str, tuple[Parameter, ParameterEditor, _SchemaField]] = {}
        self._closed = False

    def build(
        self, *, name: str, label: str,
        secondary_label: str | None = None, collapsible: bool = False,
    ) -> ParameterGroup:
        # ParameterPanel imports the scene outliner. Defer this dependency so
        # the shared schema module can be imported by Component and Gizmo.
        from .parameter_panel import ParameterGroup

        self._require_open()
        for _, editor, _ in self._records.values():
            if isinstance(editor, StructEditor):
                editor.close()
        self._records.clear()
        self._schema = None
        try:
            if self._refresh_values is not None:
                self._refresh_values()
            schema = ParameterSchema(self._instance)
            hook = getattr(self._instance, "on_parameter_build", None)
            if hook is not None:
                if not callable(hook):
                    raise TypeError("on_parameter_build must be callable")
                hook(schema)
            if _is_component_instance(self._instance) and not schema._fields:
                schema.add_field(
                    name="component.name", dtype=str,
                    metadata={"ui": "string", "label": "Name"},
                    get_value=lambda: type(self._instance).__name__.removesuffix("Component"),
                )
            declarations = schema._seal()
            self._schema = schema
            if not set(self._batch_fields).issubset(schema._fields):
                raise ValueError("batch_fields must be declared schema fields")
            for declaration in declarations:
                try:
                    editor = _create_schema_editor(declaration, namespace=name)
                except (TypeError, ValueError) as exc:
                    raise type(exc)(f"{type(self._instance).__name__}.{declaration.name}: {exc}") from exc
                self._records[declaration.name] = (editor.parameter, editor, declaration)
                editor.set_editable(self.is_field_editable(declaration.name))
            return ParameterGroup(
                name=name, label=label,
                editors=tuple(record[1] for record in self._records.values()),
                secondary_label=secondary_label, collapsible=collapsible,
            )
        except Exception:
            for _, editor, _ in self._records.values():
                if isinstance(editor, StructEditor):
                    editor.close()
            self._records.clear()
            self._schema = None
            raise

    def commit(self, parameter: Parameter, value: object) -> dict[str, object]:
        self._require_open()
        record = next((r for r in self._records.values() if r[0] is parameter), None)
        if record is None:
            raise ValueError("parameter does not belong to the active schema binding")
        return self.commit_fields({record[2].name: value})

    def commit_fields(self, changes: dict[str, object]) -> dict[str, object]:
        self._require_open()
        if not isinstance(changes, dict) or not changes:
            raise ValueError("expected a nonempty schema field batch")
        if self._refresh_values is not None:
            self._refresh_values()
        converted = {}
        for name, value in changes.items():
            field = self._field(name)
            if not self.is_field_editable(name):
                raise PermissionError(f"field is read-only: {name}")
            parameter = self._records[name][0]
            typed = _coerce_schema_value(field.dtype, parameter._normalize_value(value))
            current = self.get_value(name)
            same = _schema_values_equal(field.dtype, typed, current)
            if not same:
                converted[name] = typed
        if not converted:
            return {}
        batch = {name: value for name, value in converted.items() if name in self._batch_fields}
        written = False
        try:
            if batch:
                self._apply_changes(batch)
                written = True
            for name, value in converted.items():
                if name not in self._batch_fields:
                    self._field(name).set_value(value)
                    written = True
            self.sync()
        except Exception:
            self.sync()
            raise
        finally:
            if written and _is_component_instance(self._instance):
                self._instance.invalidate_guides()
        return {name: self.get_value(name) for name in converted}

    def sync(self) -> None:
        self._require_open()
        if self._schema is None:
            raise RuntimeError("parameter binding has not been built")
        if self._refresh_values is not None:
            self._refresh_values()
        for name, (_, editor, field) in self._records.items():
            editable = self.is_field_editable(name)
            if editor.parameter.editable != editable:
                editor.set_editable(editable)
            value = self.get_value(name)
            editor.set_value(tuple(value) if field.dtype in _VECTORS else value, notify=False)

    def get_value(self, field_name: str) -> object:
        field = self._field(field_name)
        normalized = self._records[field_name][0]._normalize_value(field.get_value())
        return _coerce_schema_value(field.dtype, normalized)

    def is_field_editable(self, field_name: str) -> bool:
        field = self._field(field_name)
        allowed = (field.set_value is not None and field.metadata.get("editable", True)
                   and field.metadata.get("enabled", True))
        policies = ((field.is_editable, ()), (self._is_editable, (field_name,)))
        for callback, arguments in policies:
            if callback is None:
                continue
            value = callback(*arguments)
            if type(value) is not bool:
                raise TypeError("editable callbacks must return a bool")
            allowed = allowed and value
        return allowed

    def close(self) -> None:
        if self._closed:
            return
        for _, editor, _ in self._records.values():
            if isinstance(editor, StructEditor):
                editor.close()
        self._records.clear()
        self._schema = None
        self._instance = None
        self._refresh_values = None
        self._is_editable = None
        self._apply_changes = None
        self._closed = True

    def _field(self, field_name: str) -> _SchemaField:
        self._require_open()
        if self._schema is None:
            raise RuntimeError("parameter binding has not been built")
        if field_name not in self._schema._fields:
            raise KeyError(f"unknown schema field: {field_name!r}")
        return self._schema._fields[field_name]

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("parameter schema binding is closed")


__all__ = ["ParameterSchema", "ParameterSchemaBinding"]
