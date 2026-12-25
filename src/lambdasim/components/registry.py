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

"""Module-level component registry and @component registration decorator."""

from __future__ import annotations

from collections.abc import Callable
from inspect import isabstract
from typing import TypeVar, overload

from lambdasim.components.base import Component, TargetKind

TComponent = TypeVar("TComponent", bound=Component)
_VALID_TARGETS = frozenset({"scene", "entity", "node"})
_COMPONENTS_BY_ID: dict[str, type[Component]] = {}
_COMPONENTS_BY_TYPE: dict[type[Component], str] = {}


def _resolve_type_id(
    component_type: type[Component],
    type_id: str | None,
) -> str:
    own_id = component_type.__dict__.get("type_id")
    if own_id is not None and not isinstance(own_id, str):
        raise TypeError(f"{component_type.__name__}.type_id must be a string")
    if type_id is not None:
        if not isinstance(type_id, str):
            raise TypeError("type_id must be a string")
        if own_id and own_id != type_id:
            raise ValueError(
                f"{component_type.__name__} declares type_id={own_id!r}, conflicting with {type_id!r}",
            )
        resolved = type_id
    else:
        inherited = getattr(component_type, "type_id", "")
        if not isinstance(inherited, str):
            raise TypeError(f"{component_type.__name__}.type_id must be a string")
        resolved = inherited
    if not resolved or resolved != resolved.strip():
        raise ValueError(
            f"{component_type.__name__}.type_id must be a non-empty string without outer whitespace",
        )
    return resolved


def _resolve_allow_multiple(
    component_type: type[Component],
    allow_multiple: bool | None,
) -> bool:
    resolved = component_type.allow_multiple if allow_multiple is None else allow_multiple
    if type(resolved) is not bool:
        raise TypeError(f"{component_type.__name__}.allow_multiple must be a bool")
    return resolved


def _resolve_allowed_targets(
    component_type: type[Component],
    allowed_targets: tuple[TargetKind, ...] | None,
) -> tuple[TargetKind, ...]:
    resolved = component_type.allowed_targets if allowed_targets is None else allowed_targets
    if not isinstance(resolved, tuple) or not resolved:
        raise ValueError(f"{component_type.__name__}.allowed_targets must be a non-empty tuple")
    for target in resolved:
        if not isinstance(target, str) or target not in _VALID_TARGETS:
            raise ValueError(f"unsupported allowed_target {target!r} on {component_type.__name__}")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{component_type.__name__}.allowed_targets must not contain duplicates")
    return resolved


def _register_class(
    component_type: type[TComponent],
    *,
    type_id: str | None = None,
    allow_multiple: bool | None = None,
    allowed_targets: tuple[TargetKind, ...] | None = None,
) -> type[TComponent]:
    if not isinstance(component_type, type) or not issubclass(component_type, Component):
        raise TypeError("component decorator requires a Component subclass")
    if component_type is Component:
        raise TypeError("Component base class cannot be registered directly")
    if isabstract(component_type):
        raise TypeError(f"abstract component class cannot be registered: {component_type.__name__}")

    resolved_id = _resolve_type_id(component_type, type_id)
    resolved_multiple = _resolve_allow_multiple(component_type, allow_multiple)
    resolved_targets = _resolve_allowed_targets(component_type, allowed_targets)

    if component_type in _COMPONENTS_BY_TYPE:
        raise ValueError(f"component class is already registered: {component_type.__name__}")
    if resolved_id in _COMPONENTS_BY_ID:
        existing = _COMPONENTS_BY_ID[resolved_id]
        raise ValueError(
            f"duplicate component type_id {resolved_id!r} (already registered by {existing.__name__})",
        )

    component_type.type_id = resolved_id
    component_type.allow_multiple = resolved_multiple
    component_type.allowed_targets = resolved_targets
    _COMPONENTS_BY_ID[resolved_id] = component_type
    _COMPONENTS_BY_TYPE[component_type] = resolved_id
    return component_type


@overload
def component(
    cls: type[TComponent],
) -> type[TComponent]:
    ...


@overload
def component(
    cls: None = None,
    *,
    type_id: str | None = None,
    allow_multiple: bool | None = None,
    allowed_targets: tuple[TargetKind, ...] | None = None,
) -> Callable[[type[TComponent]], type[TComponent]]:
    ...


def component(
    cls: type[TComponent] | None = None,
    *,
    type_id: str | None = None,
    allow_multiple: bool | None = None,
    allowed_targets: tuple[TargetKind, ...] | None = None,
) -> type[TComponent] | Callable[[type[TComponent]], type[TComponent]]:
    """Register a Component subclass in the global component registry."""
    def decorator(
        target_cls: type[TComponent],
    ) -> type[TComponent]:
        return _register_class(
            target_cls,
            type_id=type_id,
            allow_multiple=allow_multiple,
            allowed_targets=allowed_targets,
        )

    if cls is not None:
        if type_id is not None or allow_multiple is not None or allowed_targets is not None:
            raise TypeError("pass either a class directly or keyword options to @component")
        return decorator(cls)
    return decorator


def get_component_type(
    type_id: str,
) -> type[Component] | None:
    """Look up a registered Component subclass by its USD type_id, or return None."""
    if not isinstance(type_id, str):
        raise TypeError("type_id must be a string")
    return _COMPONENTS_BY_ID.get(type_id)


def require_registered_component_type(
    component_type: type[Component],
) -> type[Component]:
    """Verify that component_type is a registered Component subclass and return it."""
    if not isinstance(component_type, type) or not issubclass(component_type, Component):
        raise TypeError("component_type must be a Component subclass")
    if component_type not in _COMPONENTS_BY_TYPE:
        raise KeyError(f"component type is not registered: {component_type.__name__}")
    return component_type


def list_component_types() -> tuple[type[Component], ...]:
    """Return all registered Component subclasses in registration order."""
    return tuple(_COMPONENTS_BY_TYPE)
