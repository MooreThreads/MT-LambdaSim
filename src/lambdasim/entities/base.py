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

"""Declare entities and access their solver fields by logical name."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import ektro as ek

from lambdasim.assets.registry import Asset
from lambdasim.core.selection import AssetFilter
from lambdasim.core.simdata import FieldView

if TYPE_CHECKING:
    from lambdasim.components.base import Component
    from lambdasim.scene.bounds import EntityBoundsState
    from lambdasim.scene.material_asset import MaterialAsset
    from lambdasim.scene.scene import Scene

_TComponent = TypeVar("_TComponent", bound="Component")

_VISUALIZATION_MODES = frozenset({"surface", "wire", "wire_surface"})
_SHADING_MODES = frozenset({"unlit", "flat_lambert"})
_AFFINE_TOLERANCE = 1.0e-5


@dataclass(frozen=True)
class VisualizationSetting:
    """Viewport display color, shading, wireframe mode, and visibility for one entity."""

    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    """Fallback linear RGB color used when no surface material overrides shading."""
    mode: Literal["surface", "wire", "wire_surface"] = "surface"
    """Viewport surface and wireframe display mode."""
    shading: Literal["unlit", "flat_lambert"] = "flat_lambert"
    """Viewport fallback shading mode."""
    visible: bool = True
    """Whether this entity is visible in interactive viewports."""

    def __post_init__(self) -> None:
        color = tuple(float(value) for value in self.color)
        if len(color) != 3 or not all(isfinite(value) for value in color):
            raise ValueError("VisualizationSetting.color must be a finite RGB triple")
        if self.mode not in _VISUALIZATION_MODES:
            raise ValueError(f"unsupported visualization mode: {self.mode!r}")
        if self.shading not in _SHADING_MODES:
            raise ValueError(f"unsupported visualization shading: {self.shading!r}")
        object.__setattr__(self, "color", color)


def _require_affine_mat44(
    xform: ek.mat44,
    *,
    label: str,
) -> ek.mat44:
    if not isinstance(xform, ek.mat44):
        raise TypeError(f"{label} must be an ek.mat44")
    rows = xform.to_list()
    for row in rows:
        for value in row:
            if not isfinite(float(value)):
                raise ValueError(f"{label} must contain finite values")
    for col in range(4):
        expected = 1.0 if col == 3 else 0.0
        if abs(float(rows[3][col]) - expected) > _AFFINE_TOLERANCE:
            raise ValueError(f"{label} must have homogeneous last row [0, 0, 0, 1]")
    linear = ek.mat33([[float(rows[r][c]) for c in range(3)] for r in range(3)])
    determinant = float(ek.math.determinant(linear))
    if not isfinite(determinant) or abs(determinant) <= 1.0e-12:
        raise ValueError(f"{label} must have a non-singular linear part")
    return ek.mat44(rows)


def _root_xform_from_spec(
    initial_transform: Any,
) -> ek.mat44:
    if initial_transform is None:
        return ek.math.identity(ek.mat44)
    if isinstance(initial_transform, ek.mat44):
        return _require_affine_mat44(initial_transform, label="initial_transform")
    if isinstance(initial_transform, tuple) and len(initial_transform) == 7:
        px, py, pz, qx, qy, qz, qw = (float(v) for v in initial_transform)
        return ek.math.transform_compose(
            ek.vec3(px, py, pz),
            ek.quat(qx, qy, qz, qw),
            ek.vec3(1.0, 1.0, 1.0),
        )
    return ek.math.identity(ek.mat44)


def normalize_entity_tags(tags: Iterable[str] | None) -> tuple[str, ...]:
    """Validate and deduplicate logical entity tags while preserving declaration order."""
    if tags is None:
        return ()
    if isinstance(tags, (str, bytes, bytearray)):
        raise TypeError("tags must be a sequence of strings, not a single string")
    normalized: list[str] = []
    for item in tags:
        if not isinstance(item, str):
            raise TypeError("tags entries must be strings")
        if not item.strip():
            raise ValueError("tags must contain non-empty strings")
        normalized.append(item)
    return tuple(dict.fromkeys(normalized))


@dataclass(frozen=True, slots=True)
class _EntitySpec:
    """Internal immutable host declaration describing how an ``Asset`` is mounted into a ``Scene``."""

    name: str
    """Unique logical name in the scene namespace, such as ``"robot"`` or ``"bottle"``."""
    kind: str
    """Semantic entity kind: ``"rigid"``, ``"soft"``, ``"fluid"``, ``"visual"``, or ``"light"``."""
    asset: Asset | None
    """Immutable source asset referenced by this mount, or ``None`` for pure light/emitter specs."""
    assets_by_env: tuple[Asset, ...] | None = None
    """Optional per-ENV asset tuple for heterogeneous slots; ``None`` when all ENVs share ``asset``."""
    filter: AssetFilter | None = None
    """Optional USD subtree filter within ``asset``; ``None`` includes the entire asset."""
    visual_filter: AssetFilter | None = None
    """Optional override filter for visual geometry; ``None`` auto-excludes physics colliders."""
    visible: bool = True
    """Whether this mount participates in rendering."""
    static: bool = False
    """Whether this mount is fixed to the world frame rather than dynamically integrated."""
    kinematic: bool = False
    """Whether this rigid mount is driven purely by kinematics without dynamics integration."""
    initial_transform: Any = None
    """Optional root mount transform with position ``[m]`` and XYZW quaternion."""
    initial_transforms_by_env: tuple[Any, ...] | None = None
    """Optional root mounts indexed by environment for a rigid batch."""
    solver: Any = None
    """Optional explicit solver instance bound to this entity."""
    material: Any = None
    """Optional constitutive material recipe for deformable or continuum solvers."""
    group_id: str = "physics"
    """Internal compiled group identifier (``"physics"`` or ``"visual"``)."""
    tags: tuple[str, ...] = ()
    """Optional logical tags attached to this entity for scene-level lookup."""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("entity name must be a non-empty string")
        if self.kind not in {"rigid", "soft", "fluid", "particle", "visual", "light"}:
            raise ValueError(f"unsupported entity kind: {self.kind!r}")
        if not self.group_id:
            raise ValueError("group_id must not be empty")
        if type(self.kinematic) is not bool:
            raise TypeError("kinematic must be a bool")
        if self.kinematic and self.kind != "rigid":
            raise ValueError(f"kinematic=True is only supported for rigid entities, got {self.kind!r}")
        if self.static and self.kinematic:
            raise ValueError("static and kinematic are mutually exclusive")
        object.__setattr__(self, "tags", normalize_entity_tags(self.tags))

    @property
    def path(self) -> str:
        """Alias of ``name`` for internal compiler compatibility."""
        return self.name


class Entity:
    """Semantic handle to one logical actor instantiated across all environments of a ``Scene``.

    An ``Entity`` never owns numerical arrays and is never duplicated per environment. Instead,
    a single ``Entity`` instance (such as ``robot`` or ``bottle``) represents that logical actor
    across all ``num_envs`` parallel worlds. After ``Scene.finalize``, calling ``read`` or ``write``
    resolves ``(self.name, field)`` through ``Scene.sim_data`` and ``FieldBinding`` to address only
    this entity's columns or packed spans for the requested ``env_ids``.
    """

    kind = "entity"

    def __init__(self, scene: Scene, spec: _EntitySpec) -> None:
        """Bind a logical entity handle to its owning ``Scene`` and internal declaration.

        Args:
            scene: Owning ``Scene`` that manages compilation and ``SimData`` storage.
            spec: Internal immutable mount specification defining ``name``, ``kind``, and ``asset``.
        """
        self._scene = scene
        self._spec = spec
        self.kind = spec.kind
        self.name = spec.name

        # ======== engine interface member ========
        self._root_xform: ek.mat44 = _root_xform_from_spec(spec.initial_transform)
        self._parent: Entity | None = None
        self._owned_geo_domain: ek.GeoDomain | None = None
        self._geo_pose: ek.GeoPose | None = None
        self._visualization: VisualizationSetting = VisualizationSetting(visible=spec.visible)
        self._bounds_state: EntityBoundsState | None = None
        self._bounds_dirty: bool = True
        self._pose_callbacks: list[Callable[[Entity, tuple[int, ...] | None], None]] = []

    @property
    def path(self) -> str:
        """Logical identifier of this entity within the owning ``Scene``."""
        return self.name

    @property
    def tags(self) -> tuple[str, ...]:
        """Return logical tags attached to this entity."""
        return self._spec.tags

    @property
    def source_filter(self) -> AssetFilter | None:
        """Return the optional source path filter bound to this entity."""
        return self._spec.filter

    @property
    def has_per_env_assets(self) -> bool:
        """Return whether this entity uses distinct assets across environments."""
        return self._spec.assets_by_env is not None

    @property
    def assets_by_env(self) -> tuple[Asset, ...] | None:
        """Return the per-ENV asset tuple, or ``None`` when all ENVs share one asset."""
        return self._spec.assets_by_env

    def asset_for(self, env_id: int = 0) -> Asset | None:
        """Return the immutable ``Asset`` bound to this entity in ``env_id``."""
        num_envs = self._scene.num_envs
        if isinstance(env_id, bool) or not isinstance(env_id, int) or env_id < 0 or env_id >= num_envs:
            raise ValueError(f"env_id must be within [0, {num_envs})")
        if self._spec.assets_by_env is not None:
            return self._spec.assets_by_env[env_id]
        return self._spec.asset

    @property
    def variant_by_env(self) -> tuple[int, ...]:
        """Return the zero-based unique asset variant index for each environment."""
        assets = self._spec.assets_by_env
        if assets is None:
            return (0,) * self._scene.num_envs
        keys = [asset.key for asset in assets]
        ids = {key: idx for idx, key in enumerate(dict.fromkeys(keys))}
        return tuple(ids[key] for key in keys)

    def read(self, field: str, *, env_ids: Iterable[int] | None = None) -> FieldView:
        """Read one solver field in the selected environment order.

        Args:
            field: Published field name, such as ``qpos`` or ``positions``.
            env_ids: External ENV IDs. ``None`` reads all environments.

        Returns:
            Device-backed field view or gathered snapshot.

        Raises:
            KeyError: The solver has not published the requested field.
        """
        return self._scene.sim_data.view(self.name, field, env_ids=env_ids)

    def write(self, field: str, values: Any, *, env_ids: Iterable[int] | None = None) -> None:
        """Write values into this entity's slots in the solver array.

        Args:
            field: Published field name.
            values: Array in the field's units and selected shape.
            env_ids: External ENV IDs in the order of the input rows. ``None`` writes all environments.

        Raises:
            ValueError: The input dimensions or environment IDs do not match the field.
        """
        self._scene.sim_data.write(self.name, field, values, env_ids=env_ids)

    def _require_field(self, field: str) -> None:
        self._scene.sim_data.binding(self.name, field)

    # ======== engine interface method ========

    @property
    def geo_domain(self) -> ek.GeoDomain:
        """Return the active GeoDomain, lazily sharing the read-only source asset until edited."""
        if self._owned_geo_domain is not None:
            return self._owned_geo_domain
        asset = self.asset_for(0)
        if asset is None or not isinstance(asset.geo_domain, ek.GeoDomain):
            raise RuntimeError(f"Entity {self.name!r} has no GeoDomain")
        return asset.geo_domain

    @property
    def geo_pose(self) -> ek.GeoPose:
        """Return the CPU contiguous GeoPose whose world matrices include ``self.world_xform``."""
        if self._geo_pose is None:
            self._init_geo_pose()
        assert self._geo_pose is not None
        return self._geo_pose

    @property
    def parent(self) -> Entity | None:
        """Return the optional parent entity in the scene transform hierarchy."""
        return self._parent

    @property
    def root_xform(self) -> ek.mat44:
        """Return a copy of the entity-local root transform corresponding to ``/root/obj/<name>``."""
        return ek.mat44(self._root_xform.to_list())

    @property
    def world_xform(self) -> ek.mat44:
        """Return the entity world root transform composed with any parent hierarchy."""
        if self._parent is None:
            return ek.mat44(self._root_xform.to_list())
        return self._parent.world_xform @ self._root_xform

    @property
    def visualization(self) -> VisualizationSetting:
        """Return the viewport visualization settings for this entity."""
        return self._visualization

    @visualization.setter
    def visualization(
        self,
        value: VisualizationSetting,
    ) -> None:
        """Update the viewport visualization settings for this entity."""
        if not isinstance(value, VisualizationSetting):
            raise TypeError("visualization must be a VisualizationSetting")
        self._visualization = value

    @property
    def world_bounds(self) -> ek.AABB | None:
        """Return the world-space AABB covering this entity, or ``None`` when hidden or empty."""
        if not self._visualization.visible:
            return None
        self._ensure_bounds_current()
        assert self._bounds_state is not None
        return self._bounds_state.bounds_for_entity()

    def get_world_xform(
        self,
        *,
        xform_node_id: int | None = None,
    ) -> ek.mat44:
        """Return the world matrix of the entity root (``None``) or one internal XformNode."""
        if xform_node_id is None:
            return self.world_xform
        node_id = self._validate_node_id(xform_node_id)
        return ek.mat44(self.geo_pose.world_xforms[node_id].to_list())

    def set_world_xform(
        self,
        xform: ek.mat44,
        *,
        xform_node_id: int | None = None,
    ) -> None:
        """Update the entity root transform (zero COW) or one internal XformNode world transform."""
        target = _require_affine_mat44(xform, label="xform")
        if xform_node_id is None:
            if self._parent is None:
                self._root_xform = target
            else:
                self._root_xform = ek.math.inverse(self._parent.world_xform) @ target
            self._refresh_geo_pose()
            self._notify_pose_changed(None)
            self._propagate_to_children()
            return

        node_id = self._validate_node_id(xform_node_id)
        domain = self._ensure_owned_geo_domain(clone_materials=False)
        pose = self.geo_pose
        node = domain.xform_nodes[node_id]
        if node.parent_id < 0:
            parent_world = self.world_xform
        else:
            parent_world = ek.mat44(pose.world_xforms[node.parent_id].to_list())
        local_xform = ek.math.inverse(parent_world) @ target
        local_list = [ek.mat44(pose.local_xforms[i].to_list()) for i in range(len(domain.xform_nodes))]
        local_list[node_id] = local_xform
        pose.local_xforms = ek.array(local_list, dtype=ek.mat44, device="cpu")
        self._refresh_geo_pose()
        self._notify_pose_changed((node_id,))

    def world_bounds_for_node(
        self,
        xform_node_id: int,
    ) -> ek.AABB | None:
        """Return the world-space AABB for one internal XformNode subtree."""
        if not self._visualization.visible:
            return None
        self._ensure_bounds_current()
        assert self._bounds_state is not None
        return self._bounds_state.bounds_for_node(xform_node_id)

    def world_bounds_for_views(
        self,
        view_ids: Sequence[int],
    ) -> ek.AABB | None:
        """Return the union world-space AABB for the requested GeoView indices."""
        if not self._visualization.visible:
            return None
        self._ensure_bounds_current()
        assert self._bounds_state is not None
        return self._bounds_state.bounds_for_views(view_ids)

    def subscribe_pose_changed(
        self,
        callback: Callable[[Entity, tuple[int, ...] | None], None],
    ) -> None:
        """Register a listener invoked whenever root or internal node transforms change."""
        if not callable(callback):
            raise TypeError("pose callback must be callable")
        if callback in self._pose_callbacks:
            raise ValueError("pose callback is already subscribed")
        self._pose_callbacks.append(callback)

    def unsubscribe_pose_changed(
        self,
        callback: Callable[[Entity, tuple[int, ...] | None], None],
    ) -> None:
        """Remove a previously registered pose change listener."""
        try:
            self._pose_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("pose callback is not subscribed") from exc

    def _validate_node_id(
        self,
        xform_node_id: int,
    ) -> int:
        if isinstance(xform_node_id, bool) or not isinstance(xform_node_id, int):
            raise TypeError("xform_node_id must be an integer or None")
        count = len(self.geo_domain.xform_nodes)
        if xform_node_id < 0 or xform_node_id >= count:
            raise IndexError(f"xform_node_id out of range: {xform_node_id}")
        return xform_node_id

    def _ensure_owned_geo_domain(
        self,
        *,
        clone_materials: bool = False,
    ) -> ek.GeoDomain:
        if self._owned_geo_domain is not None:
            return self._owned_geo_domain
        from lambdasim.scene.usd_io import clone_geo_domain_shallow

        source = self.geo_domain
        owned = clone_geo_domain_shallow(source, clone_materials=clone_materials)
        self._owned_geo_domain = owned
        if self._geo_pose is not None:
            self._geo_pose.geo_domain = owned
        self._bounds_state = None
        self._bounds_dirty = True
        return owned

    def _set_root_xform_direct(
        self,
        xform: ek.mat44,
    ) -> None:
        self._root_xform = _require_affine_mat44(xform, label="root_xform")
        self._bounds_dirty = True
        if self._geo_pose is not None:
            self._refresh_geo_pose()

    def _init_geo_pose(self) -> None:
        domain = self.geo_domain
        node_count = len(domain.xform_nodes)
        if node_count == 0:
            empty = ek.zeros((0,), dtype=ek.mat44, device="cpu")
            self._geo_pose = ek.GeoPose(
                geo_domain=domain,
                local_xforms=empty,
                world_xforms=empty,
                device="cpu",
            )
            return
        local_list = [ek.mat44(node.local_bind_xform.to_list()) for node in domain.xform_nodes]
        local_arr = ek.array(local_list, dtype=ek.mat44, device="cpu")
        self._geo_pose = ek.GeoPose(
            geo_domain=domain,
            local_xforms=local_arr,
            world_xforms=local_arr,
            device="cpu",
        )
        self._refresh_geo_pose()

    def _refresh_geo_pose(self) -> None:
        self._bounds_dirty = True
        if self._geo_pose is None:
            return
        domain = self.geo_domain
        node_count = len(domain.xform_nodes)
        if node_count == 0:
            self._geo_pose.world_xforms = ek.zeros((0,), dtype=ek.mat44, device="cpu")
            return
        entity_world = self.world_xform
        local_xforms = self._geo_pose.local_xforms
        world_list: list[ek.mat44 | None] = [None] * node_count
        for node_id in domain.xform_topo_order:
            node = domain.xform_nodes[node_id]
            local_mat = ek.mat44(local_xforms[node_id].to_list())
            if node.parent_id < 0:
                world_list[node_id] = entity_world @ local_mat
            else:
                parent_world = world_list[node.parent_id]
                assert parent_world is not None
                world_list[node_id] = parent_world @ local_mat
        resolved = [mat for mat in world_list if mat is not None]
        self._geo_pose.world_xforms = ek.array(resolved, dtype=ek.mat44, device="cpu")

    def _ensure_bounds_current(self) -> None:
        if self._bounds_state is None:
            from lambdasim.scene.bounds import EntityBoundsState

            self._bounds_state = EntityBoundsState.from_geo_domain(self.geo_domain)
            self._bounds_dirty = True
        if self._bounds_dirty:
            self._bounds_state.sync_pose(
                self.geo_pose.world_xforms,
                entity_world_xform=self.world_xform,
            )
            self._bounds_dirty = False

    def _notify_pose_changed(
        self,
        changed_node_ids: tuple[int, ...] | None,
    ) -> None:
        for callback in tuple(self._pose_callbacks):
            callback(self, changed_node_ids)

    def _propagate_to_children(self) -> None:
        for candidate in self._scene.entities:
            if candidate._parent is not self:
                continue
            candidate._refresh_geo_pose()
            candidate._notify_pose_changed(None)
            candidate._propagate_to_children()

    # ======== component interface ========

    def add_component(
        self,
        component: Component,
        *,
        xform_node_id: int | None = None,
    ) -> Component:
        """Attach a registered Component to this Entity root or one internal XformNode."""
        from lambdasim.components import ops as component_ops

        return component_ops.add_component(
            self._scene,
            component,
            entity=self,
            xform_node_id=xform_node_id,
        )

    def remove_component(
        self,
        component: Component,
    ) -> None:
        """Detach and remove a Component currently attached to this Entity."""
        from lambdasim.components import ops as component_ops

        if component.entity is not self:
            raise ValueError("component is not attached to this Entity")
        component_ops.remove_component(self._scene, component)

    def get_components(
        self,
        *,
        xform_node_id: int | None = None,
        component_type: type[_TComponent] | None = None,
        include_nodes: bool = False,
    ) -> tuple[Component, ...]:
        """Return attached components on this Entity root, one node, or across all nodes."""
        from lambdasim.components import ops as component_ops

        return component_ops.get_components(
            self._scene,
            entity=self,
            xform_node_id=xform_node_id,
            component_type=component_type,
            include_nodes=include_nodes,
        )

    def get_component(
        self,
        component_type: type[_TComponent],
        *,
        xform_node_id: int | None = None,
    ) -> _TComponent | None:
        """Return the unique matching Component on this Entity root or one internal node."""
        from lambdasim.components import ops as component_ops

        return component_ops.get_component(
            self._scene,
            component_type,
            entity=self,
            xform_node_id=xform_node_id,
        )

    # ======== material interface ========

    def get_material(
        self,
        view_path: str,
        *,
        subset_name: str | None = None,
    ) -> MaterialAsset | None:
        """Return the MaterialAsset bound to one GeoView or GeomSubset, or None when unbound."""
        from lambdasim.scene import material_ops

        return material_ops.get_entity_material(
            self._scene,
            self,
            view_path,
            subset_name=subset_name,
        )

    def get_materials(
        self,
        *,
        view_path: str | None = None,
    ) -> tuple[MaterialAsset, ...]:
        """Return unique MaterialAssets referenced by this Entity or one GeoView path."""
        from lambdasim.scene import material_ops

        return material_ops.get_entity_materials(
            self._scene,
            self,
            view_path=view_path,
        )
