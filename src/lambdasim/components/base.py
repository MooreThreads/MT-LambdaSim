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

"""Define the headless Component base class and attachment type aliases."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import ektro as ek

if TYPE_CHECKING:
    from lambdasim.entities.base import Entity
    from lambdasim.scene.scene import Scene

TargetKind = Literal["scene", "entity", "node"]
ComponentKey = tuple["Entity | None", int | None]
ComponentChangedCallback = Callable[["Component"], None]
ComponentEventCallback = Callable[[str, "Entity | None", int | None, "Component"], None]


class Component:
    """Headless domain component attachable to a scene root, entity root, or internal XformNode."""

    type_id: ClassVar[str] = ""
    allow_multiple: ClassVar[bool] = False
    allowed_targets: ClassVar[tuple[TargetKind, ...]] = ("scene", "entity", "node")

    def __init__(self) -> None:
        self._scene: Scene | None = None
        self._entity: Entity | None = None
        self._xform_node_id: int | None = None
        self._revision: int = 0
        self._changed_callbacks: list[ComponentChangedCallback] = []

    @property
    def scene(self) -> Scene | None:
        """Return the owning Scene when attached, or None when unattached."""
        return self._scene

    @property
    def entity(self) -> Entity | None:
        """Return the owning Entity, or None when unattached or attached to the scene root."""
        return self._entity

    @property
    def xform_node_id(self) -> int | None:
        """Return the internal XformNode index, or None for scene-root and entity-root mounts."""
        return self._xform_node_id

    @property
    def attached(self) -> bool:
        """Return whether this component is currently attached to a Scene."""
        return self._scene is not None

    @property
    def revision(self) -> int:
        """Return the monotonically increasing local data revision counter."""
        return self._revision

    def resolve_world_xform(self) -> ek.mat44:
        """Resolve the world-space transform of the attached scene root, entity root, or node."""
        if self._scene is None:
            raise RuntimeError(f"{type(self).__name__} is not attached to a Scene")
        if self._entity is None:
            return ek.math.identity(ek.mat44)
        return self._entity.get_world_xform(xform_node_id=self._xform_node_id)

    def subscribe_changed(
        self,
        callback: ComponentChangedCallback,
    ) -> None:
        """Register a listener invoked whenever this component's data mutates."""
        if not callable(callback):
            raise TypeError("component changed callback must be callable")
        if callback in self._changed_callbacks:
            raise ValueError("component changed callback is already subscribed")
        self._changed_callbacks.append(callback)

    def unsubscribe_changed(
        self,
        callback: ComponentChangedCallback,
    ) -> None:
        """Remove a previously registered change listener."""
        try:
            self._changed_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("component changed callback is not subscribed") from exc

    def _notify_changed(self) -> None:
        self._revision += 1
        for callback in tuple(self._changed_callbacks):
            callback(self)
        if self._scene is not None:
            from lambdasim.components.ops import notify_component_changed

            notify_component_changed(self._scene, self)

    def _attach(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> None:
        if self._scene is not None:
            raise RuntimeError(f"{type(self).__name__} is already attached to a Scene")
        self._scene = scene
        self._entity = entity
        self._xform_node_id = xform_node_id

    def _detach(self) -> None:
        self._scene = None
        self._entity = None
        self._xform_node_id = None

    def clone(self) -> Component:
        """Return an unattached deep copy of this component's domain state."""
        raise NotImplementedError(f"{type(self).__name__}.clone")

    @classmethod
    def on_deserialization(
        cls,
        payload: Mapping[str, Any],
    ) -> Component:
        """Construct an unattached component instance from a decoded USD payload mapping."""
        raise NotImplementedError(f"{cls.__name__}.on_deserialization")

    def on_serialization(self) -> dict[str, Any]:
        """Serialize this component into a schema-encodable single-instance dictionary."""
        raise NotImplementedError(f"{type(self).__name__}.on_serialization")
