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

"""Qt-independent lambdasim Scene and Entity hierarchy model for the outliner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lambdasim.entities.base import Entity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.scene.scene import Scene

from .viewport_adapter import _entity_geo_domain

_SCENE_ROOT_KEY = "scene:root"
_LIGHTS_CATEGORY_KEY = "category:lights"

OutlinerNodeKind = Literal[
    "scene",
    "category",
    "entity",
    "light",
    "xform",
    "mesh",
    "other",
]


@dataclass(frozen=True, slots=True)
class OutlinerNode:
    """One scene root, category, Entity root, or internal GeoDomain xform node."""

    key: str
    name: str
    kind: OutlinerNodeKind
    type_name: str
    path: str
    parent_key: str | None
    entity: Entity | None
    xform_node_id: int | None
    view_ids: tuple[int, ...]
    children: tuple[str, ...]
    canonical_path: str | None = None


@dataclass(frozen=True, slots=True)
class PrimSelection:
    """Selection value object for the Scene root, an Entity, or a GeoDomain XformNode."""

    entity: Entity | None
    xform_node_id: int | None
    prim_path: str
    node_kind: OutlinerNodeKind
    view_ids: tuple[int, ...] = ()
    canonical_path: str | None = None

    def __post_init__(self) -> None:
        if self.node_kind not in ("scene", "entity", "light", "xform", "mesh", "other"):
            raise ValueError(f"unsupported PrimSelection.node_kind: {self.node_kind!r}")
        if self.node_kind == "scene":
            self._validate_scene_selection()
            return
        if not isinstance(self.entity, Entity):
            raise TypeError("PrimSelection.entity must be a lambdasim Entity")
        if self.node_kind == "light" and self.entity.kind != "light":
            raise ValueError("Light selection requires an Entity with kind == 'light'")
        if self.xform_node_id is not None:
            if (
                isinstance(self.xform_node_id, bool)
                or not isinstance(self.xform_node_id, int)
                or self.xform_node_id < 0
            ):
                raise ValueError(
                    "PrimSelection.xform_node_id must be a non-negative integer",
                )
        if not isinstance(self.prim_path, str) or not self.prim_path:
            raise ValueError("PrimSelection.prim_path must not be empty")
        view_ids = tuple(self.view_ids)
        if any(
            isinstance(view_id, bool) or not isinstance(view_id, int) or view_id < 0
            for view_id in view_ids
        ):
            raise ValueError("PrimSelection.view_ids must contain non-negative integers")
        if self.node_kind in ("entity", "light"):
            if self.xform_node_id is not None:
                raise ValueError("Entity/Light selection must not carry xform_node_id")
            if view_ids:
                raise ValueError("Entity/Light selection must not carry view_ids")
        elif self.xform_node_id is None:
            raise ValueError(
                "PrimSelection.xform_node_id is required for non-Entity nodes",
            )
        object.__setattr__(self, "view_ids", view_ids)
        if self.canonical_path is not None:
            if not isinstance(self.canonical_path, str) or not self.canonical_path.startswith("/"):
                raise ValueError(
                    "PrimSelection.canonical_path must be an absolute path or None",
                )

    def _validate_scene_selection(self) -> None:
        if self.entity is not None:
            raise TypeError("Scene root selection must have entity=None")
        if self.xform_node_id is not None:
            raise ValueError("Scene root selection must not carry xform_node_id")
        if tuple(self.view_ids):
            raise ValueError("Scene root selection must not carry view_ids")
        if self.prim_path != "/root":
            raise ValueError("Scene root selection prim_path must be '/root'")
        if self.canonical_path is not None and self.canonical_path != "/root":
            raise ValueError("Scene root selection canonical_path must be '/root' or None")
        object.__setattr__(self, "view_ids", ())


@dataclass(frozen=True, slots=True)
class OutlinerSnapshot:
    """Immutable tree snapshot consumed by QtSceneOutlinerWidget."""

    roots: tuple[str, ...]
    nodes: tuple[OutlinerNode, ...]

    def __post_init__(self) -> None:
        roots = tuple(self.roots)
        nodes = tuple(self.nodes)
        node_by_key: dict[str, OutlinerNode] = {}
        for node in nodes:
            if node.key in node_by_key:
                raise ValueError(f"duplicate OutlinerNode key: {node.key!r}")
            node_by_key[node.key] = node
        if any(root not in node_by_key for root in roots):
            raise ValueError("OutlinerSnapshot roots must reference existing nodes")
        for node in nodes:
            if node.parent_key is not None and node.parent_key not in node_by_key:
                raise ValueError(
                    f"OutlinerNode parent does not exist: {node.parent_key!r}",
                )
            if any(child not in node_by_key for child in node.children):
                raise ValueError(
                    f"OutlinerNode children must reference existing nodes: {node.key!r}",
                )
        object.__setattr__(self, "roots", roots)
        object.__setattr__(self, "nodes", nodes)

    @property
    def node_keys(self) -> frozenset[str]:
        return frozenset(node.key for node in self.nodes)

    def node(self, key: str) -> OutlinerNode:
        for node in self.nodes:
            if node.key == key:
                return node
        raise KeyError(key)


_EMPTY_SNAPSHOT = OutlinerSnapshot(roots=(), nodes=())


def _entity_key(entity: Entity) -> str:
    return f"entity:{id(entity)}"


def _xform_node_key(entity_key: str, node_id: int) -> str:
    return f"{entity_key}:xform:{node_id}"


def _join_canonical_path(entity_path: str, local_path: str) -> str:
    cleaned = local_path.lstrip("/")
    if not cleaned:
        return entity_path
    return f"{entity_path}/{cleaned}"


class SceneOutliner:
    """Build a Scene -> Entity -> GeoDomain xform hierarchy without Qt."""

    def __init__(self, scene: Scene | None = None) -> None:
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("SceneOutliner.scene must be a lambdasim Scene or None")
        self._scene: Scene | None = scene

    @property
    def scene(self) -> Scene | None:
        return self._scene

    def set_scene(self, scene: Scene | None) -> None:
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("SceneOutliner.scene must be a lambdasim Scene or None")
        self._scene = scene

    def snapshot(self) -> OutlinerSnapshot:
        scene = self._scene
        if scene is None:
            return _EMPTY_SNAPSHOT

        entity_paths = scene.resolve_entity_paths()
        geometry_key = "category:geometry"
        nodes: list[OutlinerNode] = []
        child_entities: dict[int | None, list[Entity]] = {}
        light_entities: list[Entity] = []
        for entity in scene.entities:
            if entity.kind == "light":
                light_entities.append(entity)
                continue
            parent_id = None if entity.parent is None else id(entity.parent)
            child_entities.setdefault(parent_id, []).append(entity)

        def append_entity(entity: Entity, parent_key: str) -> str:
            key = _entity_key(entity)
            canonical = entity_paths[entity.name]
            xform_child_keys = _append_geo_domain_nodes(
                entity=entity,
                entity_key=key,
                entity_path=canonical,
                nodes=nodes,
            )
            nested_entity_keys = tuple(
                append_entity(child, key)
                for child in child_entities.get(id(entity), ())
            )
            entity_type_name = "Entity"
            if (
                isinstance(entity, ParticleEntity)
                and entity.render_mode == "gaussian"
                and entity.splat_data is not None
            ):
                splat = entity.splat_data
                entity_type_name = f"Particle (3DGS · {splat.count:,})"
            nodes.append(
                OutlinerNode(
                    key=key,
                    name=entity.name,
                    kind="entity",
                    type_name=entity_type_name,
                    path=canonical,
                    parent_key=parent_key,
                    entity=entity,
                    xform_node_id=None,
                    view_ids=(),
                    children=xform_child_keys + nested_entity_keys,
                    canonical_path=canonical,
                ),
            )
            return key

        top_keys = tuple(
            append_entity(entity, geometry_key)
            for entity in child_entities.get(None, ())
        )
        lights = scene.lights
        light_keys: list[str] = []
        for index, light_entity in enumerate(light_entities):
            key = _entity_key(light_entity)
            light_path = f"/root/lights/{light_entity.name}"
            type_name = type(lights[index]).__name__ if index < len(lights) else "Light"
            nodes.append(
                OutlinerNode(
                    key=key,
                    name=light_entity.name,
                    kind="light",
                    type_name=type_name,
                    path=light_path,
                    parent_key=_LIGHTS_CATEGORY_KEY,
                    entity=light_entity,
                    xform_node_id=None,
                    view_ids=(),
                    children=(),
                    canonical_path=light_path,
                ),
            )
            light_keys.append(key)

        nodes.append(
            OutlinerNode(
                key=geometry_key,
                name="Geometry",
                kind="category",
                type_name="Category",
                path="scene://geometry",
                parent_key=_SCENE_ROOT_KEY,
                entity=None,
                xform_node_id=None,
                view_ids=(),
                children=top_keys,
                canonical_path="/root/obj",
            ),
        )
        nodes.append(
            OutlinerNode(
                key=_LIGHTS_CATEGORY_KEY,
                name="Lights",
                kind="category",
                type_name="Category",
                path="scene://lights",
                parent_key=_SCENE_ROOT_KEY,
                entity=None,
                xform_node_id=None,
                view_ids=(),
                children=tuple(light_keys),
                canonical_path="/root/lights",
            ),
        )
        nodes.append(
            OutlinerNode(
                key=_SCENE_ROOT_KEY,
                name="Scene",
                kind="scene",
                type_name="Scene",
                path="/root",
                parent_key=None,
                entity=None,
                xform_node_id=None,
                view_ids=(),
                children=(geometry_key, _LIGHTS_CATEGORY_KEY),
                canonical_path="/root",
            ),
        )
        return OutlinerSnapshot(roots=(_SCENE_ROOT_KEY,), nodes=tuple(nodes))

    def selection_for_scene(self) -> PrimSelection:
        if self._scene is None:
            raise ValueError("SceneOutliner has no active Scene")
        return self.selection_for_key(_SCENE_ROOT_KEY)

    def selection_for_key(self, key: str) -> PrimSelection:
        node = self.snapshot().node(key)
        if node.kind == "category":
            raise ValueError(f"OutlinerNode is not selectable: {key!r}")
        return PrimSelection(
            entity=node.entity,
            xform_node_id=node.xform_node_id,
            prim_path=node.path,
            node_kind=node.kind,
            view_ids=node.view_ids,
            canonical_path=node.canonical_path,
        )

    def selection_for_entity(
        self,
        entity: Entity,
        *,
        xform_node_id: int | None = None,
    ) -> PrimSelection:
        if not isinstance(entity, Entity):
            raise TypeError("entity must be a lambdasim Entity")
        snapshot = self.snapshot()
        for node in snapshot.nodes:
            if node.entity is entity and node.xform_node_id == xform_node_id:
                return self.selection_for_key(node.key)
        raise KeyError("Entity/node selection is not present in the current OutlinerSnapshot")

    def selection_for_view_id(
        self,
        entity: Entity,
        view_id: int,
    ) -> PrimSelection:
        if not isinstance(entity, Entity):
            raise TypeError("entity must be a lambdasim Entity")
        if isinstance(view_id, bool) or not isinstance(view_id, int):
            raise TypeError("view_id must be an integer")
        if view_id < 0:
            raise ValueError("view_id must be non-negative")
        domain = _entity_geo_domain(entity)
        if domain is None:
            raise KeyError(f"Entity {entity.name!r} has no GeoDomain")
        view = domain.get_view(view_id)
        node_id = view.xform_node_id
        if node_id is None:
            return self.selection_for_entity(entity)
        snapshot = self.snapshot()
        for node in snapshot.nodes:
            if node.entity is entity and node.xform_node_id == node_id:
                entity_paths = self._scene.resolve_entity_paths() if self._scene else {}
                entity_path = entity_paths.get(entity.name, f"/root/obj/{entity.name}")
                canonical = _join_canonical_path(entity_path, str(view.path or node.path))
                return PrimSelection(
                    entity=entity,
                    xform_node_id=node.xform_node_id,
                    prim_path=str(view.path or node.path),
                    node_kind=node.kind,
                    view_ids=(view_id,),
                    canonical_path=canonical,
                )
        raise KeyError(
            f"GeoView is not present in the current OutlinerSnapshot: entity={entity.name!r}, view_id={view_id}",
        )


def _append_geo_domain_nodes(
    *,
    entity: Entity,
    entity_key: str,
    entity_path: str,
    nodes: list[OutlinerNode],
) -> tuple[str, ...]:
    domain = _entity_geo_domain(entity)
    if domain is None or len(domain.xform_nodes) == 0:
        return ()

    camera_node_ids = {camera.xform_node_id for camera in domain.cameras()}
    node_keys = {
        node_id: _xform_node_key(entity_key, node_id)
        for node_id in range(len(domain.xform_nodes))
    }
    children_by_parent: dict[int, list[int]] = {}
    root_ids: list[int] = []
    for node_id, xform_node in enumerate(domain.xform_nodes):
        parent_id = int(xform_node.parent_id)
        if parent_id < 0:
            root_ids.append(node_id)
        else:
            if parent_id >= len(domain.xform_nodes):
                raise ValueError(
                    f"GeoDomain xform node {node_id} has invalid parent_id {parent_id}",
                )
            children_by_parent.setdefault(parent_id, []).append(node_id)

    views_by_xform_node: dict[int, list[int]] = {}
    for view_id, view in enumerate(domain.views):
        if view.xform_node_id is not None:
            views_by_xform_node.setdefault(int(view.xform_node_id), []).append(view_id)

    def append_node(node_id: int, parent_key: str) -> None:
        xform_node = domain.xform_nodes[node_id]
        raw_path = str(xform_node.path or xform_node.name)
        metadata = xform_node.metadata or {}
        raw_type_name = metadata.get("usd_type_name")
        usd_type_name = "" if raw_type_name is None else str(raw_type_name)
        type_name = "Camera" if node_id in camera_node_ids else (usd_type_name or "Xform")
        kind: OutlinerNodeKind = (
            "mesh"
            if usd_type_name == "Mesh"
            else "xform"
            if usd_type_name == "Xform"
            else "other"
        )
        child_ids = tuple(children_by_parent.get(node_id, ()))
        child_keys = tuple(node_keys[child_id] for child_id in child_ids)
        view_ids = tuple(views_by_xform_node.get(node_id, ()))
        canonical = _join_canonical_path(entity_path, raw_path)
        nodes.append(
            OutlinerNode(
                key=node_keys[node_id],
                name=str(xform_node.name),
                kind=kind,
                type_name=type_name,
                path=raw_path,
                parent_key=parent_key,
                entity=entity,
                xform_node_id=node_id,
                view_ids=view_ids,
                children=child_keys,
                canonical_path=canonical,
            ),
        )
        for child_id in child_ids:
            append_node(child_id, node_keys[node_id])

    root_keys = tuple(node_keys[node_id] for node_id in root_ids)
    for root_id in root_ids:
        append_node(root_id, entity_key)
    return root_keys


__all__ = [
    "OutlinerNode",
    "OutlinerNodeKind",
    "OutlinerSnapshot",
    "PrimSelection",
    "SceneOutliner",
]
