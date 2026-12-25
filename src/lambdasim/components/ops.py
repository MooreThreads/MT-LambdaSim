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

"""Pure operations managing Scene component dictionaries, cloning, and USD persistence."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, TypeVar

import ektro as ek

from lambdasim.components.base import (
    Component,
    ComponentEventCallback,
    ComponentKey,
    TargetKind,
)
from lambdasim.components.registry import (
    get_component_type,
    require_registered_component_type,
)
from lambdasim.entities.base import Entity

if TYPE_CHECKING:
    from lambdasim.scene.scene import Scene

TComponent = TypeVar("TComponent", bound=Component)


def _validate_component_type(
    component_type: type[Component],
) -> None:
    if not isinstance(component_type, type) or not issubclass(component_type, Component):
        raise TypeError("component_type must be a Component subclass")


def _validate_key(
    scene: Scene,
    entity: Entity | None,
    xform_node_id: int | None,
) -> tuple[ComponentKey, TargetKind]:
    if entity is None:
        if xform_node_id is not None:
            raise ValueError("xform_node_id requires an Entity")
        return (None, None), "scene"
    if not isinstance(entity, Entity):
        raise TypeError("entity must be an Entity or None")
    if scene._entities.get(entity.name) is not entity:
        raise ValueError("entity does not belong to this Scene")
    if xform_node_id is None:
        return (entity, None), "entity"
    node_id = entity._validate_node_id(xform_node_id)
    return (entity, node_id), "node"


def _dispatch_event(
    scene: Scene,
    event: str,
    entity: Entity | None,
    xform_node_id: int | None,
    component: Component,
) -> None:
    for callback in tuple(scene._component_callbacks):
        callback(event, entity, xform_node_id, component)


def add_component(
    scene: Scene,
    component: Component,
    *,
    entity: Entity | None = None,
    xform_node_id: int | None = None,
) -> Component:
    """Attach a registered Component instance to the scene root, an entity root, or a node."""
    if not isinstance(component, Component):
        raise TypeError("component must be a Component instance")
    if component.attached:
        raise RuntimeError(f"{type(component).__name__} is already attached to a Scene")
    key, kind = _validate_key(scene, entity, xform_node_id)
    comp_cls = require_registered_component_type(type(component))
    if kind not in comp_cls.allowed_targets:
        raise ValueError(f"{comp_cls.__name__} cannot attach to target kind {kind!r}")

    existing = scene._components.get(key, ())
    if not comp_cls.allow_multiple and any(type(item) is comp_cls for item in existing):
        raise ValueError(
            f"{comp_cls.__name__} does not allow multiple instances on the same target",
        )

    component._attach(scene, key[0], key[1])
    scene._components.setdefault(key, []).append(component)
    _dispatch_event(scene, "added", key[0], key[1], component)
    return component


def remove_component(
    scene: Scene,
    component: Component,
) -> None:
    """Detach and remove an attached Component instance from this Scene."""
    if not isinstance(component, Component):
        raise TypeError("component must be a Component instance")
    if component.scene is not scene:
        raise ValueError("component is not attached to this Scene")
    key = (component.entity, component.xform_node_id)
    bucket = scene._components.get(key)
    if bucket is None or component not in bucket:
        raise RuntimeError("component attachment state is inconsistent")
    bucket.remove(component)
    if not bucket:
        scene._components.pop(key, None)
    component._detach()
    _dispatch_event(scene, "removed", key[0], key[1], component)


def get_components(
    scene: Scene,
    *,
    entity: Entity | None = None,
    xform_node_id: int | None = None,
    component_type: type[TComponent] | None = None,
    include_nodes: bool = False,
) -> tuple[Component, ...]:
    """Return attached components on one mount key or across all nodes of an Entity."""
    if type(include_nodes) is not bool:
        raise TypeError("include_nodes must be a bool")
    if component_type is not None:
        _validate_component_type(component_type)

    if include_nodes and entity is not None and xform_node_id is None:
        _validate_key(scene, entity, None)
        matching_keys = sorted(
            (key for key in scene._components if key[0] is entity),
            key=lambda item: -1 if item[1] is None else item[1],
        )
        collected: list[Component] = []
        for key in matching_keys:
            collected.extend(scene._components[key])
    else:
        key, _ = _validate_key(scene, entity, xform_node_id)
        collected = list(scene._components.get(key, ()))

    if component_type is None:
        return tuple(collected)
    return tuple(item for item in collected if isinstance(item, component_type))


def get_component(
    scene: Scene,
    component_type: type[TComponent],
    *,
    entity: Entity | None = None,
    xform_node_id: int | None = None,
) -> TComponent | None:
    """Return the unique matching component on one mount key, or None when absent."""
    _validate_component_type(component_type)
    matches = get_components(
        scene,
        entity=entity,
        xform_node_id=xform_node_id,
        component_type=component_type,
        include_nodes=False,
    )
    if not matches:
        return None
    if len(matches) > 1:
        raise RuntimeError(
            f"multiple {component_type.__name__} instances attached; use get_components()",
        )
    return matches[0]  # type: ignore[return-value]


def find_components(
    scene: Scene,
    component_type: type[TComponent] | None = None,
) -> tuple[Component, ...]:
    """Return all attached components in the Scene, optionally filtered by class."""
    if component_type is not None:
        _validate_component_type(component_type)
    result: list[Component] = []
    for bucket in scene._components.values():
        for item in bucket:
            if component_type is None or isinstance(item, component_type):
                result.append(item)
    return tuple(result)


def subscribe_component_changed(
    scene: Scene,
    callback: ComponentEventCallback,
) -> None:
    """Subscribe to scene-wide component added, removed, and changed events."""
    if not callable(callback):
        raise TypeError("component callback must be callable")
    if callback in scene._component_callbacks:
        raise ValueError("component callback is already subscribed")
    scene._component_callbacks.append(callback)


def unsubscribe_component_changed(
    scene: Scene,
    callback: ComponentEventCallback,
) -> None:
    """Unsubscribe a previously registered scene-wide component event listener."""
    try:
        scene._component_callbacks.remove(callback)
    except ValueError as exc:
        raise ValueError("component callback is not subscribed") from exc


def notify_component_changed(
    scene: Scene,
    component: Component,
) -> None:
    """Forward a component mutation notification to Scene component listeners."""
    _dispatch_event(scene, "changed", component.entity, component.xform_node_id, component)


def _rollback_components(
    scene: Scene,
    added: list[Component],
) -> None:
    for comp in reversed(added):
        if comp.scene is not scene:
            continue
        key = (comp.entity, comp.xform_node_id)
        bucket = scene._components.get(key)
        if bucket is not None and comp in bucket:
            bucket.remove(comp)
            if not bucket:
                scene._components.pop(key, None)
        comp._detach()


def _deserialize_one_entry(
    scene: Scene,
    key: ComponentKey,
    type_id: str,
    raw_record: Any,
    added: list[Component],
) -> None:
    if not isinstance(type_id, str) or not type_id:
        raise ValueError("component type_id must be a non-empty string")
    if not isinstance(raw_record, Mapping):
        raise ValueError(f"component record for {type_id!r} must be a dict")
    comp_cls = get_component_type(type_id)
    if comp_cls is None:
        scene._unknown_components.setdefault(key, {})[type_id] = deepcopy(dict(raw_record))
        return
    if not comp_cls.allow_multiple:
        comp = comp_cls.on_deserialization(raw_record)
        if not isinstance(comp, comp_cls):
            raise TypeError(f"{comp_cls.__name__}.on_deserialization returned {type(comp).__name__}")
        add_component(scene, comp, entity=key[0], xform_node_id=key[1])
        added.append(comp)
        return

    if set(raw_record.keys()) != {"items"} or not isinstance(raw_record["items"], list):
        raise ValueError(
            f"multi-instance component {type_id!r} requires a single 'items' list",
        )
    for index, item in enumerate(raw_record["items"]):
        if not isinstance(item, Mapping):
            raise ValueError(f"{type_id!r}.items[{index}] must be a dict")
        comp = comp_cls.on_deserialization(item)
        if not isinstance(comp, comp_cls):
            raise TypeError(f"{comp_cls.__name__}.on_deserialization returned {type(comp).__name__}")
        add_component(scene, comp, entity=key[0], xform_node_id=key[1])
        added.append(comp)


def restore_components_from_payload(
    scene: Scene,
    raw_components: Mapping[str, Any],
    *,
    entity: Entity | None = None,
    xform_node_id: int | None = None,
) -> tuple[Component, ...]:
    """Deserialize and attach components from a decoded ektro:components dictionary."""
    key, _ = _validate_key(scene, entity, xform_node_id)
    if not isinstance(raw_components, Mapping):
        raise TypeError("raw_components must be a dict")

    had_unknown = key in scene._unknown_components
    previous_unknown = deepcopy(scene._unknown_components[key]) if had_unknown else None
    added: list[Component] = []
    try:
        for type_id, raw_record in raw_components.items():
            _deserialize_one_entry(scene, key, type_id, raw_record, added)
    except BaseException:
        _rollback_components(scene, added)
        if had_unknown and previous_unknown is not None:
            scene._unknown_components[key] = previous_unknown
        else:
            scene._unknown_components.pop(key, None)
        raise
    return tuple(added)


def _domain_has_components(
    domain: ek.GeoDomain,
) -> bool:
    return any("lambda_components" in node.metadata for node in domain.xform_nodes)


def restore_entity_domain_components(
    scene: Scene,
    entity: Entity,
) -> tuple[Component, ...]:
    """Restore components embedded in an Entity's read-only GeoDomain XformNodes."""
    _validate_key(scene, entity, None)
    if entity.has_per_env_assets:
        assets = entity.assets_by_env or ()
        seen: set[int] = set()
        for asset in assets:
            if id(asset) in seen:
                continue
            seen.add(id(asset))
            if isinstance(asset.geo_domain, ek.GeoDomain) and _domain_has_components(asset.geo_domain):
                raise NotImplementedError("per-env variant components are not supported")
        return ()

    asset = entity.asset_for(0)
    if asset is None or not isinstance(asset.geo_domain, ek.GeoDomain):
        return ()

    restored: list[Component] = []
    touched_unknown_keys: list[ComponentKey] = []
    try:
        for node_id, node in enumerate(asset.geo_domain.xform_nodes):
            if "lambda_components" not in node.metadata:
                continue
            key = (entity, node_id)
            existed_before = key in scene._unknown_components
            items = restore_components_from_payload(
                scene,
                node.metadata["lambda_components"],
                entity=entity,
                xform_node_id=node_id,
            )
            restored.extend(items)
            if not existed_before and key in scene._unknown_components:
                touched_unknown_keys.append(key)
    except BaseException:
        _rollback_components(scene, restored)
        for key in touched_unknown_keys:
            scene._unknown_components.pop(key, None)
        raise
    return tuple(restored)


def clone_entity_components(
    scene: Scene,
    source: Entity,
    cloned: Entity,
) -> tuple[Component, ...]:
    """Deep-copy live components and unknown records from source Entity to cloned Entity."""
    _validate_key(scene, source, None)
    _validate_key(scene, cloned, None)
    source_entries = [
        (node_id, tuple(comps))
        for (target_entity, node_id), comps in scene._components.items()
        if target_entity is source
    ]
    copied_all: list[Component] = []
    for node_id, comps in source_entries:
        for comp in comps:
            copied = comp.clone()
            add_component(scene, copied, entity=cloned, xform_node_id=node_id)
            copied_all.append(copied)

    source_unknowns = [
        (node_id, unknown_map)
        for (target_entity, node_id), unknown_map in scene._unknown_components.items()
        if target_entity is source
    ]
    for node_id, unknown_map in source_unknowns:
        scene._unknown_components[(cloned, node_id)] = deepcopy(unknown_map)
    return tuple(copied_all)


def _serialize_record(
    comp_cls: type[Component],
    comp: Component,
) -> dict[str, Any]:
    record = comp.on_serialization()
    if not isinstance(record, dict):
        raise TypeError(f"{comp_cls.__name__}.on_serialization must return a dict")
    return record


def serialize_key_components(
    scene: Scene,
    *,
    entity: Entity | None = None,
    xform_node_id: int | None = None,
) -> dict[str, Any]:
    """Build the ektro:components dictionary for one scene-root, entity-root, or node key."""
    key, _ = _validate_key(scene, entity, xform_node_id)
    payload: dict[str, Any] = deepcopy(scene._unknown_components.get(key, {}))
    grouped: dict[str, tuple[type[Component], list[Component]]] = {}
    for comp in scene._components.get(key, ()):
        comp_cls = require_registered_component_type(type(comp))
        entry = grouped.get(comp_cls.type_id)
        if entry is None:
            grouped[comp_cls.type_id] = (comp_cls, [comp])
        else:
            entry[1].append(comp)

    for type_id, (comp_cls, group) in grouped.items():
        if type_id in payload:
            raise ValueError(f"component type_id conflicts with unknown payload: {type_id!r}")
        if not comp_cls.allow_multiple:
            if len(group) != 1:
                raise RuntimeError(
                    f"single-instance component {type_id!r} has {len(group)} instances",
                )
            payload[type_id] = _serialize_record(comp_cls, group[0])
            continue
        payload[type_id] = {
            "items": [_serialize_record(comp_cls, comp) for comp in group],
        }
    return payload


def _mapped_component_node_ids(
    geo_domain: ek.GeoDomain,
) -> set[int]:
    properties = geo_domain.metadata.get("usd_import", {}).get("properties", {})
    if not isinstance(properties, Mapping):
        return set()
    mapped: set[int] = set()
    for entry in properties.values():
        if not isinstance(entry, Mapping):
            continue
        for location in entry.get("locations", ()):
            if (
                isinstance(location, Mapping)
                and location.get("owner_kind") == "xform"
                and location.get("name") == "metadata.lambda_components"
                and isinstance(location.get("owner_id"), int)
            ):
                mapped.add(location["owner_id"])
    return mapped


def serialize_entity_domain_components(
    scene: Scene,
    entity: Entity,
    target_geo_domain: ek.GeoDomain,
) -> None:
    """Write live node components into an independent save-copy GeoDomain and prune deleted keys."""
    _validate_key(scene, entity, None)
    if not isinstance(target_geo_domain, ek.GeoDomain):
        raise TypeError("target_geo_domain must be an ek.GeoDomain")
    source_domain = entity.geo_domain
    if target_geo_domain is source_domain:
        raise ValueError("target_geo_domain must be an independent save copy")
    if len(target_geo_domain.xform_nodes) != len(source_domain.xform_nodes):
        raise ValueError("target_geo_domain node count does not match entity.geo_domain")

    mapped_nodes = _mapped_component_node_ids(target_geo_domain)
    for node_id, node in enumerate(target_geo_domain.xform_nodes):
        payload = serialize_key_components(scene, entity=entity, xform_node_id=node_id)
        if payload:
            node.metadata["lambda_components"] = payload
        elif node_id in mapped_nodes:
            node.metadata["lambda_components"] = {}
        else:
            node.metadata.pop("lambda_components", None)


def clear_scene_components(
    scene: Scene,
) -> None:
    """Detach every component and clear all component storage on the Scene."""
    for bucket in tuple(scene._components.values()):
        for comp in tuple(bucket):
            comp._detach()
    scene._components.clear()
    scene._unknown_components.clear()
    scene._component_callbacks.clear()
