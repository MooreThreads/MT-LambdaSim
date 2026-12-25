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

"""Material binding, unbinding, query, and usage helpers for Scene and Entity."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING

import ektro as ek

from lambdasim.entities.base import Entity
from lambdasim.scene.material_asset import MaterialAsset

if TYPE_CHECKING:
    from lambdasim.scene.scene import Scene


__all__ = [
    "assign_material",
    "collect_scene_material_usages",
    "get_entity_material",
    "get_entity_materials",
    "unbind_material",
]


def _validate_view_path(
    view_path: str,
) -> str:
    if not isinstance(view_path, str):
        raise TypeError("view_path must be a string")
    if not view_path or view_path != view_path.strip():
        raise ValueError("view_path must be a non-empty string without outer whitespace")
    return view_path


def _validate_subset_name(
    subset_name: str | None,
) -> str | None:
    if subset_name is None:
        return None
    if not isinstance(subset_name, str):
        raise TypeError("subset_name must be a string or None")
    if not subset_name or subset_name != subset_name.strip():
        raise ValueError("subset_name must be a non-empty string without outer whitespace")
    return subset_name


def _validate_scene_entity(
    scene: Scene,
    entity: Entity,
) -> None:
    if not isinstance(entity, Entity):
        raise TypeError("entity must be an Entity")
    if scene._entities.get(entity.name) is not entity:
        raise ValueError("entity must belong to this Scene")


def _validate_view_id(
    view_id: int,
) -> int:
    if isinstance(view_id, bool) or not isinstance(view_id, int):
        raise TypeError("view_id must be an integer")
    return view_id


def _replace_subset_material_id(
    subsets: tuple[ek.MaterialSubset, ...],
    subset_name: str,
    material_id: int | None,
) -> tuple[ek.MaterialSubset, ...]:
    matched = False
    updated: list[ek.MaterialSubset] = []
    for subset in subsets:
        if subset.name == subset_name:
            matched = True
            updated.append(
                ek.MaterialSubset(
                    name=subset.name,
                    primitive_indices=subset.primitive_indices,
                    material_id=material_id,
                    provenance=deepcopy(subset.provenance),
                ),
            )
            continue
        updated.append(subset)
    if not matched:
        raise KeyError(f"unknown material subset {subset_name!r}")
    return tuple(updated)


def _record_view_usages(
    entity: Entity,
    domain: ek.GeoDomain,
    view_id: int,
    usage_map: dict[int, list[tuple[Entity, int, str | None]]],
) -> None:
    view = domain.get_view(view_id)
    if view.material_id is not None:
        usages = usage_map.get(id(domain.get_material(view.material_id)))
        if usages is not None:
            usages.append((entity, view_id, None))
    for subset in view.material_subsets:
        if subset.material_id is None:
            continue
        usages = usage_map.get(id(domain.get_material(subset.material_id)))
        if usages is not None:
            usages.append((entity, view_id, subset.name))


def collect_scene_material_usages(
    scene: Scene,
    ordered_assets: Sequence[MaterialAsset],
) -> dict[int, list[tuple[Entity, int, str | None]]]:
    """Collect whole-view and GeomSubset usage entries for all discovered MaterialAssets."""
    usage_map: dict[int, list[tuple[Entity, int, str | None]]] = {
        id(asset.description): []
        for asset in ordered_assets
    }
    for entity in scene._entities.values():
        domain = scene._entity_geo_domain_or_none(entity)
        if domain is None:
            continue
        for view_id in range(domain.num_geo_views()):
            _record_view_usages(entity, domain, view_id, usage_map)
    return usage_map


def assign_material(
    scene: Scene,
    asset: MaterialAsset,
    entity: Entity,
    view_id: int,
    *,
    subset_name: str | None = None,
) -> None:
    """Assign an existing scene MaterialAsset to one GeoView or GeomSubset on an Entity."""
    if not isinstance(asset, MaterialAsset):
        raise TypeError("asset must be a MaterialAsset")
    if not any(candidate is asset for candidate in scene.material_assets):
        raise ValueError("asset must belong to this Scene")
    _validate_scene_entity(scene, entity)
    validated_view_id = _validate_view_id(view_id)
    resolved_subset = _validate_subset_name(subset_name)

    probe_domain = scene._entity_geo_domain_or_none(entity)
    if probe_domain is None:
        raise ValueError(f"Entity {entity.name!r} has no GeoDomain")
    if validated_view_id < 0 or validated_view_id >= probe_domain.num_geo_views():
        raise IndexError(f"view_id out of range: {validated_view_id}")
    if resolved_subset is not None:
        probe_view = probe_domain.get_view(validated_view_id)
        if not any(subset.name == resolved_subset for subset in probe_view.material_subsets):
            raise KeyError(
                f"unknown material subset {resolved_subset!r} on view {validated_view_id}",
            )

    scene._ensure_writable_material(asset)
    domain = entity._ensure_owned_geo_domain(clone_materials=False)
    local_id = next(
        (mid for mid, desc in enumerate(domain.materials()) if desc is asset.description),
        None,
    )
    if local_id is None:
        local_id = domain.add_material(asset.description)

    if resolved_subset is None:
        domain.set_view_material(validated_view_id, local_id)
    else:
        view = domain.get_view(validated_view_id)
        updated_subsets = _replace_subset_material_id(
            view.material_subsets,
            resolved_subset,
            local_id,
        )
        domain.set_view_material_subsets(
            validated_view_id,
            updated_subsets,
            family_type=view.material_subset_family_type,
        )
    asset._register_binding(domain, local_id)
    _ = scene.material_assets


def unbind_material(
    scene: Scene,
    entity: Entity,
    view_id: int,
    *,
    subset_name: str | None = None,
) -> None:
    """Clear the material binding on one GeoView or GeomSubset without deleting shared assets."""
    _validate_scene_entity(scene, entity)
    validated_view_id = _validate_view_id(view_id)
    resolved_subset = _validate_subset_name(subset_name)

    probe_domain = scene._entity_geo_domain_or_none(entity)
    if probe_domain is None:
        raise ValueError(f"Entity {entity.name!r} has no GeoDomain")
    if validated_view_id < 0 or validated_view_id >= probe_domain.num_geo_views():
        raise IndexError(f"view_id out of range: {validated_view_id}")
    probe_view = probe_domain.get_view(validated_view_id)

    if resolved_subset is None:
        if probe_view.material_id is None:
            return
        domain = entity._ensure_owned_geo_domain(clone_materials=False)
        domain.set_view_material(validated_view_id, None)
        _ = scene.material_assets
        return

    target_subset = next(
        (subset for subset in probe_view.material_subsets if subset.name == resolved_subset),
        None,
    )
    if target_subset is None:
        raise KeyError(
            f"unknown material subset {resolved_subset!r} on view {validated_view_id}",
        )
    if probe_view.material_id is not None:
        raise ValueError(
            f"cannot unbind subset {resolved_subset!r} while view {validated_view_id} has a default material; "
            "unbind the view default material first or assign a replacement material",
        )
    if target_subset.material_id is None:
        return

    domain = entity._ensure_owned_geo_domain(clone_materials=False)
    view = domain.get_view(validated_view_id)
    updated_subsets = _replace_subset_material_id(
        view.material_subsets,
        resolved_subset,
        None,
    )
    domain.set_view_material_subsets(
        validated_view_id,
        updated_subsets,
        family_type=view.material_subset_family_type,
    )
    _ = scene.material_assets


def get_entity_material(
    scene: Scene,
    entity: Entity,
    view_path: str,
    *,
    subset_name: str | None = None,
) -> MaterialAsset | None:
    """Return the MaterialAsset bound to one view path or GeomSubset, or None when unbound."""
    _validate_scene_entity(scene, entity)
    resolved_path = _validate_view_path(view_path)
    resolved_subset = _validate_subset_name(subset_name)

    domain = scene._entity_geo_domain_or_none(entity)
    view_handle = None if domain is None else domain.find_view_by_path(resolved_path)
    if domain is None or view_handle is None:
        raise KeyError(f"unknown view path {resolved_path!r} on entity {entity.name!r}")
    view = domain.get_view(view_handle.view_id)

    if resolved_subset is None:
        material_id = view.material_id
    else:
        subset = next(
            (item for item in view.material_subsets if item.name == resolved_subset),
            None,
        )
        if subset is None:
            raise KeyError(
                f"unknown material subset {resolved_subset!r} on view {resolved_path!r}",
            )
        material_id = subset.material_id
    if material_id is None:
        return None
    description = domain.get_material(material_id)
    assets_by_desc_id = {id(asset.description): asset for asset in scene.material_assets}
    return assets_by_desc_id[id(description)]


def _view_material_ids(
    view: ek.GeoView,
) -> tuple[int, ...]:
    ids: list[int] = []
    if view.material_id is not None:
        ids.append(view.material_id)
    for subset in view.material_subsets:
        if subset.material_id is not None:
            ids.append(subset.material_id)
    return tuple(ids)


def get_entity_materials(
    scene: Scene,
    entity: Entity,
    *,
    view_path: str | None = None,
) -> tuple[MaterialAsset, ...]:
    """Return unique MaterialAssets referenced by an Entity or one GeoView path."""
    _validate_scene_entity(scene, entity)

    domain = scene._entity_geo_domain_or_none(entity)
    if view_path is not None:
        resolved_path = _validate_view_path(view_path)
        view_handle = None if domain is None else domain.find_view_by_path(resolved_path)
        if domain is None or view_handle is None:
            raise KeyError(f"unknown view path {resolved_path!r} on entity {entity.name!r}")
        candidate_view_ids: tuple[int, ...] = (view_handle.view_id,)
    else:
        if domain is None:
            return ()
        candidate_view_ids = tuple(range(domain.num_geo_views()))
    if not candidate_view_ids:
        return ()

    assets_by_desc_id = {id(asset.description): asset for asset in scene.material_assets}
    collected: list[MaterialAsset] = []
    seen_ids: set[int] = set()
    for view_id in candidate_view_ids:
        view = domain.get_view(view_id)
        for material_id in _view_material_ids(view):
            asset = assets_by_desc_id[id(domain.get_material(material_id))]
            if id(asset) in seen_ids:
                continue
            seen_ids.add(id(asset))
            collected.append(asset)
    return tuple(collected)
