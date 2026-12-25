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

"""Maintain host-side world-space AABB caches for entities and xform subtrees."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import ektro as ek

__all__ = [
    "BoundsContractError",
    "BoundsLeafBinding",
    "EntityBoundsState",
    "transform_aabb",
]


class BoundsContractError(ValueError):
    """Raised when a bounds query violates the GeoView-to-XformNode contract."""


@dataclass(frozen=True, slots=True)
class BoundsLeafBinding:
    """Static bounds binding between one GeoView and one XformNode."""

    view_id: int
    """Zero-based GeoView index within the GeoDomain."""
    geometry_id: int
    """Zero-based geometry index referenced by the GeoView."""
    xform_node_id: int
    """Zero-based XformNode index driving the GeoView transform."""
    origin_p_aabb: ek.AABB
    """Local-space AABB computed from unposed origin positions."""

    def __post_init__(self) -> None:
        for name, value in (
            ("view_id", self.view_id),
            ("geometry_id", self.geometry_id),
            ("xform_node_id", self.xform_node_id),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(self.origin_p_aabb, ek.AABB):
            raise TypeError("origin_p_aabb must be an ek.AABB")


def _as_mat44(
    value: object,
) -> ek.mat44:
    if isinstance(value, ek.mat44):
        return value
    to_list = getattr(value, "to_list", None)
    if callable(to_list):
        return ek.mat44(to_list())
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return ek.mat44(tolist())
    return ek.mat44(value)


def _union_aabb(
    first: ek.AABB | None,
    second: ek.AABB | None,
) -> ek.AABB | None:
    if first is None:
        return second
    if second is None:
        return first
    return ek.AABB(
        min=ek.vec3(
            min(float(first.min[0]), float(second.min[0])),
            min(float(first.min[1]), float(second.min[1])),
            min(float(first.min[2]), float(second.min[2])),
        ),
        max=ek.vec3(
            max(float(first.max[0]), float(second.max[0])),
            max(float(first.max[1]), float(second.max[1])),
            max(float(first.max[2]), float(second.max[2])),
        ),
    )


def _require_index(
    value: object,
    *,
    label: str,
    count: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be a non-negative integer")
    if value < 0 or value >= count:
        raise IndexError(f"{label} out of range: {value}")
    return value


def transform_aabb(
    bounds: ek.AABB,
    xform: ek.mat44,
) -> ek.AABB:
    """Transform the eight corners of a local AABB and return the world AABB."""
    if not isinstance(bounds, ek.AABB):
        raise TypeError("bounds must be an ek.AABB")
    matrix = _as_mat44(xform)
    lo = bounds.min
    hi = bounds.max
    corners = (
        (float(lo[0]), float(lo[1]), float(lo[2])),
        (float(hi[0]), float(lo[1]), float(lo[2])),
        (float(lo[0]), float(hi[1]), float(lo[2])),
        (float(hi[0]), float(hi[1]), float(lo[2])),
        (float(lo[0]), float(lo[1]), float(hi[2])),
        (float(hi[0]), float(lo[1]), float(hi[2])),
        (float(lo[0]), float(hi[1]), float(hi[2])),
        (float(hi[0]), float(hi[1]), float(hi[2])),
    )
    rows = matrix.to_list()
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    r0, r1, r2 = rows[0], rows[1], rows[2]
    for cx, cy, cz in corners:
        xs.append(float(r0[0]) * cx + float(r0[1]) * cy + float(r0[2]) * cz + float(r0[3]))
        ys.append(float(r1[0]) * cx + float(r1[1]) * cy + float(r1[2]) * cz + float(r1[3]))
        zs.append(float(r2[0]) * cx + float(r2[1]) * cy + float(r2[2]) * cz + float(r2[3]))
    return ek.AABB(
        min=ek.vec3(min(xs), min(ys), min(zs)),
        max=ek.vec3(max(xs), max(ys), max(zs)),
    )


class EntityBoundsState:
    """Cache world-space AABBs per GeoView, per XformNode subtree, and for an entity."""

    def __init__(
        self,
        geo_domain: ek.GeoDomain,
        *,
        include_view: Callable[[int], bool] | None = None,
    ) -> None:
        """Build static leaf bindings and topological traversal tables for ``geo_domain``."""
        if not isinstance(geo_domain, ek.GeoDomain):
            raise TypeError("geo_domain must be an ek.GeoDomain")
        self._geo_domain = geo_domain
        self._node_count = len(geo_domain.xform_nodes)
        self._root_ids = self._build_node_roots()
        self._children = self._build_children()
        self._reverse_topo_order = tuple(reversed(tuple(geo_domain.xform_topo_order)))

        self._view_bindings: dict[int, BoundsLeafBinding] = {}
        self._view_origin_aabbs: dict[int, ek.AABB | None] = {}
        self._fallback_local_bounds: list[ek.AABB] = []
        bindings: list[BoundsLeafBinding] = []

        for view_id, view in enumerate(geo_domain.views):
            if include_view is not None and not include_view(view_id):
                self._view_origin_aabbs[view_id] = None
                continue
            origin_aabb = self._origin_aabb_for_view(geo_domain, view_id, view)
            self._view_origin_aabbs[view_id] = origin_aabb
            if origin_aabb is None:
                continue
            if view.xform_node_id is None:
                self._fallback_local_bounds.append(origin_aabb)
                continue
            node_id = _require_index(
                int(view.xform_node_id),
                label=f"view {view_id} xform_node_id",
                count=self._node_count,
            )
            binding = BoundsLeafBinding(
                view_id=view_id,
                geometry_id=int(view.geometry_id),
                xform_node_id=node_id,
                origin_p_aabb=origin_aabb,
            )
            bindings.append(binding)
            self._view_bindings[view_id] = binding

        self._leaf_bindings = tuple(bindings)
        self._view_bounds: dict[int, ek.AABB] = {}
        self._subtree_bounds: list[ek.AABB | None] = [None] * self._node_count
        self._entity_bounds: ek.AABB | None = None
        self._revision = 0

    @classmethod
    def from_geo_domain(
        cls,
        domain: ek.GeoDomain,
        *,
        include_view: Callable[[int], bool] | None = None,
    ) -> "EntityBoundsState":
        """Construct a bounds cache from static ``GeoDomain`` metadata."""
        return cls(domain, include_view=include_view)

    @property
    def revision(self) -> int:
        """Return the number of pose synchronizations performed on this cache."""
        return self._revision

    @property
    def leaf_bindings(self) -> tuple[BoundsLeafBinding, ...]:
        """Return immutable static view-to-node leaf bindings."""
        return self._leaf_bindings

    def sync_pose(
        self,
        world_xforms: ek.EkArray,
        *,
        entity_world_xform: ek.mat44 | None = None,
    ) -> None:
        """Recompute all cached view, node subtree, and entity bounds from ``world_xforms``."""
        shape = getattr(world_xforms, "shape", None)
        if tuple(shape or ()) != (self._node_count,):
            raise ValueError(
                f"world_xforms shape must match ({self._node_count},), got {shape!r}",
            )
        self._view_bounds.clear()
        direct_bounds: list[ek.AABB | None] = [None] * self._node_count

        for binding in self._leaf_bindings:
            matrix = _as_mat44(world_xforms[binding.xform_node_id])
            view_bounds = transform_aabb(binding.origin_p_aabb, matrix)
            self._view_bounds[binding.view_id] = view_bounds
            direct_bounds[binding.xform_node_id] = _union_aabb(
                direct_bounds[binding.xform_node_id],
                view_bounds,
            )

        for node_id in self._reverse_topo_order:
            subtree = direct_bounds[node_id]
            for child_id in self._children[node_id]:
                subtree = _union_aabb(subtree, self._subtree_bounds[child_id])
            self._subtree_bounds[node_id] = subtree

        entity_bounds: ek.AABB | None = None
        for root_id in self._root_ids:
            entity_bounds = _union_aabb(entity_bounds, self._subtree_bounds[root_id])

        if self._fallback_local_bounds:
            fallback_xform = (
                ek.math.identity(ek.mat44)
                if entity_world_xform is None
                else _as_mat44(entity_world_xform)
            )
            for local_aabb in self._fallback_local_bounds:
                entity_bounds = _union_aabb(
                    entity_bounds,
                    transform_aabb(local_aabb, fallback_xform),
                )

        self._entity_bounds = entity_bounds
        self._revision += 1

    def bounds_for_entity(self) -> ek.AABB | None:
        """Return the cached world-space AABB covering the entire entity."""
        return self._entity_bounds

    def bounds_for_node(
        self,
        xform_node_id: int,
    ) -> ek.AABB | None:
        """Return the cached world-space AABB for one XformNode subtree."""
        node_id = _require_index(
            xform_node_id,
            label="xform_node_id",
            count=self._node_count,
        )
        return self._subtree_bounds[node_id]

    def bounds_for_views(
        self,
        view_ids: Sequence[int],
    ) -> ek.AABB | None:
        """Return the union world-space AABB covering all requested GeoView indices."""
        result: ek.AABB | None = None
        view_count = len(self._geo_domain.views)
        for raw_view_id in view_ids:
            view_id = _require_index(
                raw_view_id,
                label="view_id",
                count=view_count,
            )
            origin_aabb = self._view_origin_aabbs.get(view_id)
            if origin_aabb is None:
                return None
            binding = self._view_bindings.get(view_id)
            if binding is None:
                view = self._geo_domain.views[view_id]
                raise BoundsContractError(
                    "GeoView bounds query requires a bound xform_node_id: "
                    f"view_id={view_id}, path={view.path!r}, geometry_id={view.geometry_id}",
                )
            result = _union_aabb(result, self._view_bounds[binding.view_id])
        return result

    @staticmethod
    def _origin_aabb_for_view(
        geo_domain: ek.GeoDomain,
        view_id: int,
        view: ek.GeoView,
    ) -> ek.AABB | None:
        shape = geo_domain.geometries[view.geometry_id].shape
        if shape is None:
            return geo_domain.get_view_origin_p_aabb(view_id)
        from ektro._src.usd.shapes import _shape_extent

        minimum, maximum = _shape_extent(shape)
        return ek.AABB(min=ek.vec3(*minimum), max=ek.vec3(*maximum))

    def _build_node_roots(self) -> tuple[int, ...]:
        if self._node_count == 0:
            return ()
        topo_order = tuple(self._geo_domain.xform_topo_order)
        if sorted(topo_order) != list(range(self._node_count)):
            raise ValueError(
                "GeoDomain.xform_topo_order must contain every xform node exactly once",
            )
        topo_pos = {node_id: pos for pos, node_id in enumerate(topo_order)}
        root_ids: list[int] = []
        for node_id, node in enumerate(self._geo_domain.xform_nodes):
            parent_id = int(node.parent_id)
            if parent_id < -1 or parent_id >= self._node_count:
                raise ValueError(f"xform node {node_id} has invalid parent_id {parent_id}")
            if parent_id == node_id:
                raise ValueError(f"xform node {node_id} cannot parent itself")
            if parent_id < 0:
                root_ids.append(node_id)
                continue
            if topo_pos[parent_id] >= topo_pos[node_id]:
                raise ValueError("GeoDomain.xform_topo_order must list parent before child")
        return tuple(root_ids)

    def _build_children(self) -> tuple[tuple[int, ...], ...]:
        children: list[list[int]] = [[] for _ in range(self._node_count)]
        for node_id, node in enumerate(self._geo_domain.xform_nodes):
            parent_id = int(node.parent_id)
            if parent_id >= 0:
                children[parent_id].append(node_id)
        return tuple(tuple(items) for items in children)
