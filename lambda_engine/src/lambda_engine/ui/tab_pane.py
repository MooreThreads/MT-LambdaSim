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

"""Qt-independent tabbed editor layout semantics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
import re
from typing import TypeAlias


_IDENTIFIER_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
LayoutCallback: TypeAlias = Callable[["TabPaneLayout"], None]


def _validate_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(
            f"{field_name} must be a snake_case identifier: {value!r}",
        )
    return value


def _validate_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


class InstancePolicy(Enum):
    """Number of instances allowed for one registered pane type."""

    SINGLETON = "singleton"
    MULTIPLE = "multiple"


class SplitOrientation(Enum):
    """Orientation of a semantic layout split."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class DropZone(Enum):
    """Semantic destination selected by a tab drag."""

    CENTER = "center"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"


class TabPane:
    """A Qt-independent, movable editor pane descriptor."""

    def __init__(
        self,
        pane_id: str,
        pane_type: str,
        title: str,
        *,
        view_key: str,
        closable: bool = False,
    ) -> None:
        self._pane_id = _validate_identifier(pane_id, "pane_id")
        self._pane_type = _validate_identifier(pane_type, "pane_type")
        self._title = _validate_text(title, "title")
        self._view_key = _validate_text(view_key, "view_key")
        if not isinstance(closable, bool):
            raise TypeError("closable must be bool")
        self._closable = closable

    @property
    def pane_id(self) -> str:
        return self._pane_id

    @property
    def pane_type(self) -> str:
        return self._pane_type

    @property
    def title(self) -> str:
        return self._title

    def set_title(self, title: str) -> None:
        self._title = _validate_text(title, "title")

    @property
    def view_key(self) -> str:
        return self._view_key

    @property
    def closable(self) -> bool:
        return self._closable


class TabPaneContainer:
    """A leaf in the layout tree containing an ordered tab group."""

    def __init__(self, container_id: str) -> None:
        self._container_id = _validate_identifier(container_id, "container_id")
        self._panes: list[TabPane] = []
        self._active_pane_id: str | None = None

    @property
    def container_id(self) -> str:
        return self._container_id

    @property
    def panes(self) -> tuple[TabPane, ...]:
        return tuple(self._panes)

    @property
    def active_pane_id(self) -> str | None:
        return self._active_pane_id

    @property
    def active_pane(self) -> TabPane | None:
        if self._active_pane_id is None:
            return None
        return self._panes[self._index_of(self._active_pane_id)]

    @property
    def can_close_active_pane(self) -> bool:
        pane = self.active_pane
        return pane is not None and pane.closable

    def add_pane(
        self,
        pane: TabPane,
        *,
        index: int | None = None,
        activate: bool = True,
    ) -> None:
        if not isinstance(pane, TabPane):
            raise TypeError("pane must be a TabPane")
        if any(existing.pane_id == pane.pane_id for existing in self._panes):
            raise ValueError(f"pane_id already exists in container: {pane.pane_id}")
        if not isinstance(activate, bool):
            raise TypeError("activate must be bool")
        insert_index = len(self._panes) if index is None else index
        if not isinstance(insert_index, int):
            raise TypeError("index must be int or None")
        if insert_index < 0 or insert_index > len(self._panes):
            raise IndexError(f"index out of range: {insert_index}")
        self._panes.insert(insert_index, pane)
        if activate or self._active_pane_id is None:
            self._active_pane_id = pane.pane_id

    def remove_pane(self, pane_id: str) -> TabPane:
        pane_index = self._index_of(pane_id)
        pane = self._panes.pop(pane_index)
        if pane.pane_id == self._active_pane_id:
            if not self._panes:
                self._active_pane_id = None
            else:
                next_index = min(pane_index, len(self._panes) - 1)
                self._active_pane_id = self._panes[next_index].pane_id
        return pane

    def activate(self, pane_id: str) -> None:
        self._index_of(pane_id)
        self._active_pane_id = pane_id

    def reorder(self, pane_id: str, index: int) -> None:
        if not isinstance(index, int):
            raise TypeError("index must be int")
        pane_index = self._index_of(pane_id)
        if index < 0 or index >= len(self._panes):
            raise IndexError(f"index out of range: {index}")
        if pane_index == index:
            return
        pane = self._panes.pop(pane_index)
        self._panes.insert(index, pane)

    def contains(self, pane_id: str) -> bool:
        return any(pane.pane_id == pane_id for pane in self._panes)

    def _index_of(self, pane_id: str) -> int:
        for index, pane in enumerate(self._panes):
            if pane.pane_id == pane_id:
                return index
        raise KeyError(f"pane_id not found: {pane_id}")

    def _clone(self) -> "TabPaneContainer":
        clone = TabPaneContainer(self.container_id)
        clone._panes = list(self._panes)
        clone._active_pane_id = self._active_pane_id
        return clone


class TabPaneSplit:
    """An internal binary node in a tab layout tree."""

    def __init__(
        self,
        orientation: SplitOrientation,
        first: "TabPaneLayoutNode",
        second: "TabPaneLayoutNode",
        *,
        ratio: float = 0.5,
    ) -> None:
        if not isinstance(orientation, SplitOrientation):
            raise TypeError("orientation must be a SplitOrientation")
        if not isinstance(first, (TabPaneContainer, TabPaneSplit)):
            raise TypeError("first must be a TabPane layout node")
        if not isinstance(second, (TabPaneContainer, TabPaneSplit)):
            raise TypeError("second must be a TabPane layout node")
        if not isinstance(ratio, (float, int)) or isinstance(ratio, bool):
            raise TypeError("ratio must be a float")
        ratio_value = float(ratio)
        if not 0.0 < ratio_value < 1.0:
            raise ValueError("ratio must satisfy 0.0 < ratio < 1.0")
        self.orientation = orientation
        self.first = first
        self.second = second
        self.ratio = ratio_value

    def _clone(self) -> "TabPaneSplit":
        return TabPaneSplit(
            self.orientation,
            _clone_node(self.first),
            _clone_node(self.second),
            ratio=self.ratio,
        )


TabPaneLayoutNode: TypeAlias = TabPaneContainer | TabPaneSplit


class TabPaneType:
    """Registry definition for one extensible pane type."""

    def __init__(
        self,
        pane_type: str,
        title: str,
        *,
        instance_policy: InstancePolicy = InstancePolicy.SINGLETON,
        closable: bool = False,
        user_creatable: bool = False,
    ) -> None:
        self._pane_type = _validate_identifier(pane_type, "pane_type")
        self._title = _validate_text(title, "title")
        if not isinstance(instance_policy, InstancePolicy):
            raise TypeError("instance_policy must be an InstancePolicy")
        if not isinstance(closable, bool):
            raise TypeError("closable must be bool")
        if not isinstance(user_creatable, bool):
            raise TypeError("user_creatable must be bool")
        self._instance_policy = instance_policy
        self._closable = closable
        self._user_creatable = user_creatable

    @property
    def pane_type(self) -> str:
        return self._pane_type

    @property
    def title(self) -> str:
        return self._title

    @property
    def instance_policy(self) -> InstancePolicy:
        return self._instance_policy

    @property
    def closable(self) -> bool:
        return self._closable

    @property
    def user_creatable(self) -> bool:
        return self._user_creatable


class TabPaneRegistry:
    """Registry for built-in and extension-provided pane types."""

    def __init__(self) -> None:
        self._types: dict[str, TabPaneType] = {}

    def register(self, pane_type: TabPaneType) -> None:
        if not isinstance(pane_type, TabPaneType):
            raise TypeError("pane_type must be a TabPaneType")
        if pane_type.pane_type in self._types:
            raise ValueError(f"pane type already registered: {pane_type.pane_type}")
        self._types[pane_type.pane_type] = pane_type

    def unregister(self, pane_type: str) -> None:
        _validate_identifier(pane_type, "pane_type")
        if pane_type not in self._types:
            raise KeyError(f"pane type not registered: {pane_type}")
        del self._types[pane_type]

    def get(self, pane_type: str) -> TabPaneType:
        _validate_identifier(pane_type, "pane_type")
        try:
            return self._types[pane_type]
        except KeyError as exc:
            raise KeyError(f"pane type not registered: {pane_type}") from exc

    def user_creatable_types(self) -> tuple[TabPaneType, ...]:
        return tuple(
            pane_type
            for pane_type in self._types.values()
            if pane_type.user_creatable
        )

    def create(
        self,
        pane_type: str,
        *,
        pane_id: str,
        view_key: str,
        closable: bool | None = None,
    ) -> TabPane:
        definition = self.get(pane_type)
        instance_closable = definition.closable if closable is None else closable
        if not isinstance(instance_closable, bool):
            raise TypeError("closable must be bool or None")
        if instance_closable and not definition.closable:
            raise ValueError(
                f"pane type is not closable: {definition.pane_type}",
            )
        return TabPane(
            pane_id,
            definition.pane_type,
            definition.title,
            view_key=view_key,
            closable=instance_closable,
        )

    def validate_instances(self, panes: Iterable[TabPane]) -> None:
        counts: dict[str, int] = {}
        pane_ids: set[str] = set()
        for pane in panes:
            if not isinstance(pane, TabPane):
                raise TypeError("layout panes must be TabPane instances")
            if pane.pane_id in pane_ids:
                raise ValueError(f"duplicate pane_id: {pane.pane_id}")
            pane_ids.add(pane.pane_id)
            definition = self.get(pane.pane_type)
            counts[pane.pane_type] = counts.get(pane.pane_type, 0) + 1
            if pane.closable and not definition.closable:
                raise ValueError(
                    f"pane type is not closable: {pane.pane_id}",
                )
            if (
                definition.instance_policy is InstancePolicy.SINGLETON
                and counts[pane.pane_type] > 1
            ):
                raise ValueError(
                    f"singleton pane type has multiple instances: {pane.pane_type}",
                )


@dataclass(frozen=True)
class DropPreview:
    """Pure data used by a Qt overlay to draw a drop target."""

    target_container_id: str | None
    zone: DropZone
    rect: tuple[float, float, float, float]
    visible: bool = True


class TabPaneDragSession:
    """Temporary state for one tab drag; it does not mutate a layout."""

    def __init__(self, pane_id: str, source_container_id: str) -> None:
        self._pane_id = _validate_identifier(pane_id, "pane_id")
        self._source_container_id = _validate_identifier(
            source_container_id,
            "source_container_id",
        )
        self._cancelled = False

    @property
    def pane_id(self) -> str:
        return self._pane_id

    @property
    def source_container_id(self) -> str:
        return self._source_container_id

    def update_preview(
        self,
        target_container_id: str | None,
        zone: DropZone,
        target_rect: tuple[float, float, float, float],
    ) -> DropPreview:
        if self._cancelled:
            raise RuntimeError("drag session has been cancelled")
        if not isinstance(zone, DropZone):
            raise TypeError("zone must be a DropZone")
        if target_container_id is not None:
            _validate_identifier(target_container_id, "target_container_id")
        elif zone is DropZone.CENTER:
            raise ValueError("a root preview cannot use the CENTER zone")
        if not isinstance(target_rect, tuple) or len(target_rect) != 4:
            raise ValueError("target_rect must be a 4-tuple")
        if any(not isinstance(value, (int, float)) for value in target_rect):
            raise TypeError("target_rect values must be numeric")
        if any(value < 0 for value in target_rect[2:]):
            raise ValueError("target_rect width and height must be non-negative")
        return DropPreview(
            target_container_id=target_container_id,
            zone=zone,
            rect=tuple(float(value) for value in target_rect),
        )

    def cancel(self) -> None:
        self._cancelled = True


class TabPaneLayout:
    """Own and mutate a binary tree of tab containers."""

    def __init__(
        self,
        root: TabPaneLayoutNode,
        *,
        registry: TabPaneRegistry | None = None,
    ) -> None:
        _require_node(root)
        if registry is not None and not isinstance(registry, TabPaneRegistry):
            raise TypeError("registry must be a TabPaneRegistry or None")
        self._root = root
        self._registry = registry
        self._callbacks: list[LayoutCallback] = []
        self._validate_root(root)

    @classmethod
    def single_container(
        cls,
        container_id: str,
        pane: TabPane,
        *,
        registry: TabPaneRegistry | None = None,
    ) -> "TabPaneLayout":
        container = TabPaneContainer(container_id)
        container.add_pane(pane)
        return cls(container, registry=registry)

    @property
    def root(self) -> TabPaneLayoutNode:
        return self._root

    def find_pane(self, pane_id: str) -> TabPane:
        _validate_identifier(pane_id, "pane_id")
        for pane in _iter_panes(self._root):
            if pane.pane_id == pane_id:
                return pane
        raise KeyError(f"pane_id not found: {pane_id}")

    def find_container(self, container_id: str) -> TabPaneContainer:
        _validate_identifier(container_id, "container_id")
        for container in _iter_containers(self._root):
            if container.container_id == container_id:
                return container
        raise KeyError(f"container_id not found: {container_id}")

    def container_for(self, pane_id: str) -> TabPaneContainer:
        _validate_identifier(pane_id, "pane_id")
        for container in _iter_containers(self._root):
            if container.contains(pane_id):
                return container
        raise KeyError(f"pane_id not found: {pane_id}")

    def user_creatable_types(self) -> tuple[TabPaneType, ...]:
        if self._registry is None:
            return ()
        return self._registry.user_creatable_types()

    def can_close_pane(self, pane_id: str) -> bool:
        pane = self.find_pane(pane_id)
        return pane.closable and sum(1 for _ in _iter_panes(self._root)) > 1

    def add_pane(
        self,
        pane: TabPane,
        target_container_id: str,
        *,
        activate: bool = True,
    ) -> None:
        if not isinstance(pane, TabPane):
            raise TypeError("pane must be a TabPane")
        _validate_identifier(target_container_id, "target_container_id")
        candidate = _clone_node(self._root)
        target = _find_container(candidate, target_container_id)
        target.add_pane(pane, activate=activate)
        self._validate_root(candidate)
        self._root = candidate
        self._publish_changed()

    def close_pane(self, pane_id: str) -> TabPane:
        if not self.can_close_pane(pane_id):
            raise ValueError(
                "pane 不可关闭，或者它是整个 layout 中最后一个 pane",
            )
        candidate = _clone_node(self._root)
        source = next(
            container
            for container in _iter_containers(candidate)
            if container.contains(pane_id)
        )
        removed = source.remove_pane(pane_id)
        collapsed = _collapse_empty_nodes(candidate)
        if collapsed is None:
            raise RuntimeError("close_pane 不能生成空 layout")
        self._validate_root(collapsed)
        self._root = collapsed
        self._publish_changed()
        return removed

    def move_pane(
        self,
        pane_id: str,
        target_container_id: str,
        zone: DropZone,
    ) -> None:
        _validate_identifier(pane_id, "pane_id")
        _validate_identifier(target_container_id, "target_container_id")
        if not isinstance(zone, DropZone):
            raise TypeError("zone must be a DropZone")
        source = self.container_for(pane_id)
        target = self.find_container(target_container_id)
        if source is target and zone is DropZone.CENTER:
            return
        if source is target and len(source.panes) == 1:
            raise ValueError("cannot split a container containing only the dragged pane")

        candidate = _clone_node(self._root)
        source_candidate = _find_container(candidate, source.container_id)
        target_candidate = _find_container(candidate, target.container_id)
        pane = source_candidate.remove_pane(pane_id)

        if zone is DropZone.CENTER:
            target_candidate.add_pane(pane)
        else:
            new_container = TabPaneContainer(
                _new_container_id(candidate, target_candidate.container_id, pane_id),
            )
            new_container.add_pane(pane)
            replacement = _make_split_for_drop(
                target_candidate,
                new_container,
                zone,
            )
            candidate = _replace_container(
                candidate,
                target_candidate.container_id,
                replacement,
            )

        collapsed = _collapse_empty_nodes(candidate)
        if collapsed is None:
            raise RuntimeError("moving a pane produced an empty layout")
        candidate = collapsed
        self._validate_root(candidate)
        self._root = candidate
        self._publish_changed()

    def move_pane_to_root_edge(
        self,
        pane_id: str,
        zone: DropZone,
    ) -> None:
        """Move a pane into a new row or column around the whole workspace."""

        _validate_identifier(pane_id, "pane_id")
        if not isinstance(zone, DropZone):
            raise TypeError("zone must be a DropZone")
        if zone is DropZone.CENTER:
            raise ValueError("root edge move requires a non-CENTER DropZone")

        source = self.container_for(pane_id)
        candidate = _clone_node(self._root)
        source_candidate = _find_container(candidate, source.container_id)
        pane = source_candidate.remove_pane(pane_id)
        remaining = _collapse_empty_nodes(candidate)
        if remaining is None:
            raise ValueError(
                "cannot create a root split when the dragged pane is the whole layout",
            )

        new_container = TabPaneContainer(
            _new_root_container_id(remaining, pane_id, zone),
        )
        new_container.add_pane(pane)
        candidate = _make_split_for_drop(remaining, new_container, zone)
        self._validate_root(candidate)
        self._root = candidate
        self._publish_changed()

    def subscribe(self, callback: LayoutCallback) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(self, callback: LayoutCallback) -> None:
        if callback not in self._callbacks:
            raise ValueError("callback is not subscribed")
        self._callbacks.remove(callback)

    def _publish_changed(self) -> None:
        for callback in tuple(self._callbacks):
            callback(self)

    def _validate_root(self, root: TabPaneLayoutNode) -> None:
        containers = list(_iter_containers(root))
        if not containers:
            raise ValueError("layout must contain at least one container")
        container_ids = [container.container_id for container in containers]
        if len(container_ids) != len(set(container_ids)):
            raise ValueError("container_id values must be unique")
        if any(not container.panes for container in containers):
            raise ValueError("layout cannot contain an empty container")
        panes = list(_iter_panes(root))
        pane_ids = [pane.pane_id for pane in panes]
        if len(pane_ids) != len(set(pane_ids)):
            raise ValueError("pane_id values must be unique")
        if self._registry is not None:
            self._registry.validate_instances(panes)


def _require_node(node: object) -> None:
    if not isinstance(node, (TabPaneContainer, TabPaneSplit)):
        raise TypeError("layout root must be a TabPaneContainer or TabPaneSplit")


def _clone_node(node: TabPaneLayoutNode) -> TabPaneLayoutNode:
    return node._clone()


def _iter_containers(
    node: TabPaneLayoutNode,
    _seen: set[int] | None = None,
) -> Iterable[TabPaneContainer]:
    if _seen is None:
        _seen = set()
    node_identity = id(node)
    if node_identity in _seen:
        raise ValueError("layout tree cannot contain shared nodes or cycles")
    _seen.add(node_identity)
    if isinstance(node, TabPaneContainer):
        yield node
        return
    yield from _iter_containers(node.first, _seen)
    yield from _iter_containers(node.second, _seen)


def _iter_panes(node: TabPaneLayoutNode) -> Iterable[TabPane]:
    for container in _iter_containers(node):
        yield from container.panes


def _find_container(
    node: TabPaneLayoutNode,
    container_id: str,
) -> TabPaneContainer:
    for container in _iter_containers(node):
        if container.container_id == container_id:
            return container
    raise KeyError(f"container_id not found: {container_id}")


def _new_container_id(
    root: TabPaneLayoutNode,
    target_container_id: str,
    pane_id: str,
) -> str:
    base = f"{target_container_id}_{pane_id}_split"
    candidate = base
    suffix = 2
    existing = {container.container_id for container in _iter_containers(root)}
    while candidate in existing:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _new_root_container_id(
    root: TabPaneLayoutNode,
    pane_id: str,
    zone: DropZone,
) -> str:
    base = f"workspace_{pane_id}_{zone.value}_split"
    candidate = base
    suffix = 2
    existing = {container.container_id for container in _iter_containers(root)}
    while candidate in existing:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _make_split_for_drop(
    target: TabPaneLayoutNode,
    new_container: TabPaneContainer,
    zone: DropZone,
) -> TabPaneSplit:
    if zone is DropZone.LEFT:
        return TabPaneSplit(
            SplitOrientation.HORIZONTAL,
            new_container,
            target,
            ratio=0.5,
        )
    if zone is DropZone.RIGHT:
        return TabPaneSplit(
            SplitOrientation.HORIZONTAL,
            target,
            new_container,
            ratio=0.5,
        )
    if zone is DropZone.TOP:
        return TabPaneSplit(
            SplitOrientation.VERTICAL,
            new_container,
            target,
            ratio=0.5,
        )
    if zone is DropZone.BOTTOM:
        return TabPaneSplit(
            SplitOrientation.VERTICAL,
            target,
            new_container,
            ratio=0.5,
        )
    raise ValueError("CENTER must be handled before creating a split")


def _replace_container(
    node: TabPaneLayoutNode,
    container_id: str,
    replacement: TabPaneLayoutNode,
) -> TabPaneLayoutNode:
    if isinstance(node, TabPaneContainer):
        if node.container_id != container_id:
            raise KeyError(f"container_id not found: {container_id}")
        return replacement
    if _contains_container(node.first, container_id):
        node.first = _replace_container(node.first, container_id, replacement)
        return node
    node.second = _replace_container(node.second, container_id, replacement)
    return node


def _contains_container(node: TabPaneLayoutNode, container_id: str) -> bool:
    return any(
        container.container_id == container_id
        for container in _iter_containers(node)
    )


def _collapse_empty_nodes(
    node: TabPaneLayoutNode,
) -> TabPaneLayoutNode | None:
    if isinstance(node, TabPaneContainer):
        return None if not node.panes else node
    first = _collapse_empty_nodes(node.first)
    second = _collapse_empty_nodes(node.second)
    if first is None:
        return second
    if second is None:
        return first
    node.first = first
    node.second = second
    return node


__all__ = [
    "DropPreview",
    "DropZone",
    "InstancePolicy",
    "LayoutCallback",
    "SplitOrientation",
    "TabPane",
    "TabPaneContainer",
    "TabPaneDragSession",
    "TabPaneLayout",
    "TabPaneLayoutNode",
    "TabPaneRegistry",
    "TabPaneSplit",
    "TabPaneType",
]
