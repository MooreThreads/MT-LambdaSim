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

"""Pure LambdaEngine v0.7 viewport facade independent from Qt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import ektro as ek
from lambdasim.assets.usd.purpose import normalize_display_purposes
from lambdasim.entities.base import Entity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.scene.material_asset import MaterialAsset
from lambdasim.scene.scene import Scene

from ..ui.box_srt_gizmo import BoxResizeController, BoxSRTGizmo, BoxSRTState
from ..ui.camera_controller import ViewportCameraController
from ..ui.gizmo import Gizmo
from ..ui.gizmo_controller import (
    RotateGizmoController,
    RotateRingPick,
    TranslateAxisPick,
    TranslateGizmoController,
    TranslatePlanePick,
)
from ..ui.material_library import ViewportMaterial, ViewportMaterialLibrary
from ..ui.qt_opengl_renderer import PickIdCodec
from ..ui.viewport_renderer import (
    BoxFaceHandle,
    GizmoHandle,
    GizmoMode,
    GizmoSpace,
    Mat44Tuple,
    RenderBackend,
    RenderCallback,
    ViewportCamera,
    ViewportColorFrame,
    ViewportGizmoSnapshot,
    ViewportRenderRequest,
    ViewportRenderSnapshot,
)
from .light_gizmo import LightGizmoControllerV07, light_bounds
from .sim_viewport_sync import SceneSimViewportSync
from .viewport_adapter import (
    SceneViewportAdapter,
    _build_gaussian_splat_record,
    _entity_geo_domain,
    _union_aabb,
)
from .viewport_render_data import ViewportRenderDataSource

_EMPTY_SNAPSHOT = ViewportRenderSnapshot()
_EMPTY_GIZMO_SNAPSHOT = ViewportGizmoSnapshot()


class ViewportSnapshotProvider(Protocol):
    """Project a non-Scene data source into a ViewportRenderSnapshot."""

    def build_snapshot(
        self,
        *,
        camera: ViewportCamera,
        resolution: tuple[int, int],
        source: ViewportRenderDataSource,
        display_purposes: tuple[str, ...],
    ) -> ViewportRenderSnapshot:
        ...


class ObjectIdOverflowError(RuntimeError):
    """Raised when the 8-bit Object-ID table for this viewport is full."""


@dataclass(frozen=True, slots=True)
class ScenePickResult:
    """Resolved Entity and optional GeoView index from an Object-ID pick."""

    object_id: int
    entity: Entity
    view_id: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.object_id, bool) or not isinstance(self.object_id, int):
            raise TypeError("ScenePickResult.object_id must be an integer")
        if not 1 <= self.object_id <= 255:
            raise ValueError("ScenePickResult.object_id must lie in 1..255")
        if not isinstance(self.entity, Entity):
            raise TypeError("ScenePickResult.entity must be a lambdasim Entity")
        if self.view_id is not None:
            if isinstance(self.view_id, bool) or not isinstance(self.view_id, int):
                raise TypeError("ScenePickResult.view_id must be an integer or None")
            if self.view_id < 0 or self.view_id >= PickIdCodec._MAX_VIEW_CODE:
                raise ValueError("ScenePickResult.view_id exceeds 24-bit range")


class SceneViewport:
    """Borrow a lambdasim Scene and expose a Qt-independent viewport model."""

    def __init__(self, scene: Scene | None = None) -> None:
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("SceneViewport.scene must be a lambdasim Scene or None")
        self._scene: Scene | None = scene
        self._sim_sync: SceneSimViewportSync | None = None
        self._last_sim_revision: int = -1
        self._particle_bounds: ek.AABB | None = None
        self._display_purposes: tuple[str, ...] = ("default", "render")
        self._scene_changed_callbacks: list[Callable[[Scene | None], None]] = []
        self._particles_updated_callbacks: list[Callable[[ParticleEntity], None]] = []
        self._camera = ViewportCamera()
        self._camera_controller = ViewportCameraController(self._camera)
        self._translate_gizmo_controller = TranslateGizmoController(
            self._camera_controller,
        )
        self._rotate_gizmo_controller = RotateGizmoController(
            self._camera_controller,
        )
        self._box_resize_controller = BoxResizeController(self._camera_controller)
        self._light_gizmo_controller = LightGizmoControllerV07(self._camera_controller)
        self._selected_light_entity: Entity | None = None
        self._on_light_shape_changed: Callable[[Entity], None] | None = None
        self._box_gizmos: dict[str, BoxSRTGizmo] = {}
        self._materials = ViewportMaterialLibrary()
        self._entity_material_bindings: dict[int, str] = {}
        self._view_material_bindings: dict[tuple[int, int], str] = {}
        self._gizmos: dict[str, Gizmo] = {}
        self._object_id_to_entity: dict[int, Entity] = {}
        self._entity_to_object_id: dict[int, int] = {}
        self._next_object_id = 1
        self._source_revision = 0
        self._rendered_scene_revision: int | None = None
        self._geometry_revision = 0
        self._pending_scene_change_kind: Literal[
            "structure",
            "transform",
            "material",
            "light",
            "soft_geometry",
        ] = "structure"
        self._render_callback: RenderCallback | None = None
        self._render_callback_name: str | None = None
        self._render_backend: RenderBackend = "opengl"
        self._render_request_count = 0
        self._render_callback_count = 0
        self._last_render_camera: ViewportCamera | None = None
        self._snapshot_provider: ViewportSnapshotProvider | None = None
        self._closed = False
        self._material_asset_callbacks: dict[
            int,
            tuple[MaterialAsset, Callable[[MaterialAsset], None]],
        ] = {}
        self._pose_subscriptions: dict[int, Entity] = {}
        self._particle_subscriptions: dict[int, ParticleEntity] = {}
        self._snapshot = (
            self._build_snapshot(scene) if scene is not None else _EMPTY_SNAPSHOT
        )
        self._sim_sync = None
        self._last_sim_revision = -1
        self._particle_bounds = None
        self._bind_pose_subscriptions(scene)
        self._bind_particle_subscriptions(scene)
        self._bind_material_assets(scene)
        if scene is not None and scene.finalized:
            self.sync_simulation(env_index=0)
        self._dirty = True

    @property
    def scene(self) -> Scene | None:
        return self._scene

    @property
    def display_purposes(self) -> tuple[str, ...]:
        self._require_open()
        return self._display_purposes

    def set_display_purposes(self, purposes: tuple[str, ...]) -> None:
        self._require_open()
        normalized = normalize_display_purposes(purposes)
        if normalized == self._display_purposes:
            return
        self._display_purposes = normalized
        if self._snapshot_provider is None:
            self._snapshot = self._build_snapshot(self._scene)
        self._dirty = True

    @property
    def camera(self) -> ViewportCamera:
        return self._camera

    @property
    def camera_controller(self) -> ViewportCameraController:
        return self._camera_controller

    @property
    def materials(self) -> ViewportMaterialLibrary:
        self._require_open()
        return self._materials

    @property
    def snapshot(self) -> ViewportRenderSnapshot:
        return self._snapshot

    def set_snapshot_provider(self, provider: ViewportSnapshotProvider | None) -> None:
        self._require_open()
        if provider is not None and not callable(getattr(provider, "build_snapshot", None)):
            raise TypeError("provider must implement build_snapshot()")
        self._snapshot_provider = provider
        self._dirty = True

    def _sync_snapshot_provider(
        self,
        source: ViewportRenderDataSource,
        *,
        camera: ViewportCamera,
        resolution: tuple[int, int],
    ) -> None:
        self._require_open()
        provider = self._snapshot_provider
        if provider is None:
            raise RuntimeError("SceneViewport has no snapshot provider bound")
        self._snapshot = provider.build_snapshot(
            camera=camera,
            resolution=resolution,
            source=source,
            display_purposes=self._display_purposes,
        )
        self._dirty = True

    @property
    def gizmos(self) -> tuple[Gizmo, ...]:
        self._require_open()
        return tuple(self._gizmos.values())

    @property
    def gizmo_snapshot(self) -> ViewportGizmoSnapshot:
        self._require_open()
        records = tuple(
            self._box_gizmos[name].to_render_record()
            if name in self._box_gizmos
            else gizmo.to_render_record()
            for name, gizmo in self._gizmos.items()
        )
        light_records = self._light_gizmo_controller.build_records(
            self._scene,
            selected_entity=self._selected_light_entity,
        )
        if not records and not light_records:
            return _EMPTY_GIZMO_SNAPSHOT
        return ViewportGizmoSnapshot(records=records, light_records=light_records)

    def mark_light_changed(self) -> None:
        """Notify downstream renderers (e.g. Lambda Render) that Scene lights changed."""
        self._require_open()
        self._mark_scene_changed("light")

    def set_selected_light_entity(self, entity: Entity | None) -> None:
        """Bind or clear the light Entity whose shape resize handles are displayed."""
        self._require_open()
        if entity is not None:
            if not isinstance(entity, Entity):
                raise TypeError("entity must be a lambdasim Entity or None")
            if entity.kind != "light":
                raise ValueError("selected light entity must have kind == 'light'")
        if self._selected_light_entity is entity:
            return
        self._light_gizmo_controller.end_drag()
        self._light_gizmo_controller.clear_hover()
        self._selected_light_entity = entity

    def set_light_shape_changed_callback(
        self,
        callback: Callable[[Entity], None] | None,
    ) -> None:
        self._require_open()
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._on_light_shape_changed = callback

    def pick_light_wireframe(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> Entity | None:
        """Pick the closest visible light wireframe at logical viewport coordinates."""
        self._require_open()
        return self._light_gizmo_controller.pick_wireframe(
            self._scene,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )

    @property
    def dirty(self) -> bool:
        return self._dirty

    @property
    def render_callback_registered(self) -> bool:
        self._require_open()
        return self._render_callback is not None

    @property
    def active_render_callback(self) -> RenderCallback | None:
        """Return the currently registered external render callback (Fix-3)."""
        if self._closed:
            return None
        return self._render_callback

    @property
    def render_callback_name(self) -> str | None:
        self._require_open()
        return self._render_callback_name

    @property
    def render_backend(self) -> RenderBackend:
        self._require_open()
        return self._render_backend

    def set_render_backend(self, backend: RenderBackend) -> "SceneViewport":
        self._require_open()
        if not isinstance(backend, str):
            raise TypeError("viewport render backend must be a string")
        if backend not in {"opengl", "delegate"}:
            raise ValueError(f"unsupported viewport render backend: {backend!r}")
        if backend == "delegate" and self._render_callback is None:
            raise RuntimeError(
                "cannot activate delegate backend without a render callback",
            )
        self._render_backend = backend
        self._dirty = True
        return self

    def render_diagnostics(self) -> dict[str, object]:
        self._require_open()
        callback_diagnostics: object = None
        callback = self._render_callback
        provider = getattr(callback, "render_diagnostics", None)
        if callable(provider):
            callback_diagnostics = provider()
        return {
            "render_request_count": self._render_request_count,
            "render_callback_count": self._render_callback_count,
            "camera": self._last_render_camera,
            "delegate": callback_diagnostics,
        }

    def add_render_callback(
        self,
        callback: RenderCallback,
        *,
        name: str = "Lambda Render",
    ) -> "SceneViewport":
        self._require_open()
        if not callable(callback):
            raise TypeError("render callback must be callable")
        if self._render_callback is not None:
            raise RuntimeError("viewport already has a render callback")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("render callback name must be non-empty")
        self._render_callback = callback
        self._render_callback_name = name
        self._render_backend = "delegate"
        self._dirty = True
        return self

    def remove_render_callback(self) -> "SceneViewport":
        self._require_open()
        self._render_callback = None
        self._render_callback_name = None
        self._render_backend = "opengl"
        self._dirty = True
        return self

    def build_render_request(
        self,
        width: int,
        height: int,
        *,
        camera: ViewportCamera | None = None,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
    ) -> ViewportRenderRequest:
        self._require_open()
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            raise ValueError("render resolution must contain positive integers")
        source_camera = self._camera if camera is None else camera
        if not isinstance(source_camera, ViewportCamera):
            raise TypeError("camera must be a ViewportCamera or None")
        request_camera = ViewportCamera(
            position=source_camera.position,
            target=source_camera.target,
            up=source_camera.up,
            fov_y_degrees=source_camera.fov_y_degrees,
            near=source_camera.near,
            far=source_camera.far,
        )
        self._render_request_count += 1
        self._last_render_camera = request_camera
        return ViewportRenderRequest(
            scene=self._scene,
            camera=request_camera,
            resolution=(width, height),
            scene_revision=self._source_revision,
            scene_change_kind=self._pending_scene_change_kind,
            preview_xforms=preview_xforms,
            display_purposes=self._display_purposes,
        )

    def invoke_render_callback(
        self,
        request: ViewportRenderRequest,
    ) -> ViewportColorFrame:
        self._require_open()
        if self._render_callback is None:
            raise RuntimeError("viewport render callback is not registered")
        if not isinstance(request, ViewportRenderRequest):
            raise TypeError("request must be ViewportRenderRequest")
        self._render_callback_count += 1
        frame = self._render_callback(request)
        if not isinstance(frame, ViewportColorFrame):
            raise TypeError("render callback must return ViewportColorFrame")
        if (frame.width, frame.height) != request.resolution:
            raise ValueError(
                "render callback frame resolution does not match request",
            )
        self._rendered_scene_revision = request.scene_revision
        return frame

    def set_scene(self, scene: Scene | None) -> None:
        self._require_open()
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("SceneViewport.scene must be a lambdasim Scene or None")
        previous_scene = self._scene
        self._unbind_pose_subscriptions()
        self._unbind_particle_subscriptions()
        self._unbind_material_assets()
        self._light_gizmo_controller.end_drag()
        self._light_gizmo_controller.clear_hover()
        self._selected_light_entity = None
        self._scene = scene
        self._mark_scene_changed("structure")
        self._geometry_revision += 1
        self._object_id_to_entity.clear()
        self._entity_to_object_id.clear()
        self._entity_material_bindings.clear()
        self._view_material_bindings.clear()
        self._next_object_id = 1
        self._snapshot = (
            self._build_snapshot(scene) if scene is not None else _EMPTY_SNAPSHOT
        )
        self._sim_sync = None
        self._last_sim_revision = -1
        self._particle_bounds = None
        self._bind_pose_subscriptions(scene)
        self._bind_particle_subscriptions(scene)
        self._bind_material_assets(scene)
        if scene is not None and scene.finalized:
            self.sync_simulation(env_index=0)
        self._dirty = True
        if scene is not previous_scene:
            for callback in tuple(self._scene_changed_callbacks):
                callback(scene)

    def subscribe_particles_updated(
        self,
        callback: Callable[[ParticleEntity], None],
    ) -> None:
        self._require_open()
        if not callable(callback):
            raise TypeError("particles update callback must be callable")
        if callback in self._particles_updated_callbacks:
            raise ValueError("particles update callback is already subscribed")
        self._particles_updated_callbacks.append(callback)

    def unsubscribe_particles_updated(
        self,
        callback: Callable[[ParticleEntity], None],
    ) -> None:
        self._require_open()
        self._particles_updated_callbacks.remove(callback)

    def subscribe_scene_changed(self, callback: Callable[[Scene | None], None]) -> None:
        self._require_open()
        if not callable(callback):
            raise TypeError("scene change callback must be callable")
        if callback in self._scene_changed_callbacks:
            raise ValueError("scene change callback is already subscribed")
        self._scene_changed_callbacks.append(callback)

    def unsubscribe_scene_changed(self, callback: Callable[[Scene | None], None]) -> None:
        self._require_open()
        self._scene_changed_callbacks.remove(callback)

    def sync_scene(self) -> None:
        self._require_open()
        self._unbind_pose_subscriptions()
        self._unbind_particle_subscriptions()
        self._remove_stale_object_ids()
        self._mark_scene_changed("structure")
        self._geometry_revision += 1
        self._snapshot = (
            self._build_snapshot(self._scene)
            if self._scene is not None
            else _EMPTY_SNAPSHOT
        )
        if self._sim_sync is not None:
            self._sim_sync.invalidate_bindings()
        self._last_sim_revision = -1
        self._particle_bounds = None
        self._bind_pose_subscriptions(self._scene)
        self._bind_particle_subscriptions(self._scene)
        self._bind_material_assets(self._scene)
        if self._scene is not None and self._scene.finalized:
            self.sync_simulation(env_index=0)
        self._dirty = True

    def sync_simulation(
        self,
        *,
        env_index: int = 0,
    ) -> bool:
        """Project latest SimData revision for env_index onto the current OpenGL snapshot."""
        self._require_open()
        scene = self._scene
        if scene is None or not scene.finalized:
            return False
        if self._sim_sync is None or self._sim_sync.env_index != env_index:
            self._sim_sync = SceneSimViewportSync(scene, env_index=env_index)
            self._last_sim_revision = -1
        current_revision = int(scene.sim_data.revision)
        if current_revision == self._last_sim_revision:
            return False
        frame = self._sim_sync.sync(self._snapshot)
        if frame is None:
            return False
        self._particle_bounds = frame.particle_bounds
        self._snapshot = replace(
            self._snapshot,
            runtime_positions=frame.runtime_positions,
            particle_clouds=frame.particle_clouds,
        )
        self._last_sim_revision = frame.sim_revision
        self._mark_scene_changed("soft_geometry" if frame.runtime_positions else "transform")
        self._dirty = True
        return True

    def _on_pose_changed(
        self,
        owner: Entity,
        changed_node_ids: tuple[int, ...] | None,
    ) -> None:
        if self._closed:
            return
        state = self._snapshot.transform_state
        if state is not None and id(owner) in state._owners:
            state.mark_changed(owner, changed_node_ids)
        if isinstance(owner, ParticleEntity) and self._snapshot.gaussian_splats:
            self._refresh_gaussian_splat_record(owner)
        self._mark_scene_changed("structure" if changed_node_ids is not None else "transform")
        self._dirty = True

    def _on_particles_changed(self, owner: ParticleEntity) -> None:
        if self._closed:
            return
        if not self._refresh_gaussian_splat_record(owner):
            self.sync_scene()
        else:
            self._mark_scene_changed("soft_geometry")
            self._dirty = True
        for callback in tuple(self._particles_updated_callbacks):
            callback(owner)

    def _refresh_gaussian_splat_record(self, entity: ParticleEntity) -> bool:
        target_id = f"gs:{id(entity)}"
        splats = self._snapshot.gaussian_splats
        updated = []
        changed = False
        for item in splats:
            if item.splat_id == target_id:
                rebuilt = _build_gaussian_splat_record(entity, object_id=item.object_id)
                if rebuilt is not None:
                    updated.append(rebuilt)
                    changed = True
            else:
                updated.append(item)
        if changed:
            self._snapshot = replace(self._snapshot, gaussian_splats=tuple(updated))
        return changed

    def refresh_gaussian_splat(self, entity: ParticleEntity) -> None:
        """Update one 3DGS viewport record in-place without rebuilding mesh batches."""
        self._require_open()
        self._require_entity(entity)
        if not self._refresh_gaussian_splat_record(entity):
            self.sync_scene()
            return
        self._mark_scene_changed("material")
        self._dirty = True

    def _mark_scene_changed(self, kind: str) -> None:
        previous = self._pending_scene_change_kind
        if (
            self._rendered_scene_revision is not None
            and self._rendered_scene_revision != self._source_revision
        ):
            kinds = {previous, kind}
            if "structure" in kinds or (len(kinds) > 1 and "material" in kinds):
                kind = "structure"
            elif "soft_geometry" in kinds:
                kind = "soft_geometry"
            elif len(kinds) > 1:
                kind = "structure"
        self._source_revision += 1
        self._pending_scene_change_kind = kind  # type: ignore[assignment]
        self._dirty = True

    def set_material(
        self,
        entity: Entity,
        material: ViewportMaterial | str,
        *,
        view_id: int | None = None,
    ) -> None:
        self._require_open()
        self._require_entity(entity)
        domain = _entity_geo_domain(entity)
        if view_id is not None:
            if isinstance(view_id, bool) or not isinstance(view_id, int):
                raise TypeError("view_id must be an integer or None")
            if domain is None or view_id < 0 or view_id >= domain.num_geo_views():
                raise IndexError(f"view_id out of range: {view_id}")
        material_name = material.name if isinstance(material, ViewportMaterial) else material
        if not isinstance(material_name, str):
            raise TypeError("material must be ViewportMaterial or material name")
        resolved = self._materials.resolve(material_name)
        if isinstance(material, ViewportMaterial) and resolved is not material:
            raise ValueError("material must be registered in this SceneViewport")
        identity = id(entity)
        if view_id is None:
            self._entity_material_bindings[identity] = resolved.name
        else:
            self._view_material_bindings[(identity, view_id)] = resolved.name
        self.sync_scene()

    def _material_name_for(self, entity: Entity, view_id: int | None) -> str | None:
        identity = id(entity)
        if view_id is not None:
            explicit_view = self._view_material_bindings.get((identity, view_id))
            if explicit_view is not None:
                return explicit_view
        return self._entity_material_bindings.get(identity)

    def object_id_for(self, entity: Entity) -> int:
        self._require_open()
        self._require_entity(entity)
        identity = id(entity)
        existing = self._entity_to_object_id.get(identity)
        if existing is not None:
            return existing
        if self._next_object_id > 255:
            raise ObjectIdOverflowError("SceneViewport 8-bit Object-ID space is exhausted")
        object_id = self._next_object_id
        self._next_object_id += 1
        self._entity_to_object_id[identity] = object_id
        self._object_id_to_entity[object_id] = entity
        return object_id

    def resolve_object_id(self, object_id: int) -> ScenePickResult | None:
        return self.resolve_pick_id(object_id, None)

    def resolve_pick_id(
        self,
        object_id: int,
        view_id: int | None,
    ) -> ScenePickResult | None:
        self._require_open()
        if isinstance(object_id, bool) or not isinstance(object_id, int):
            raise TypeError("object_id must be an integer")
        if not 0 <= object_id <= 255:
            raise ValueError("object_id must lie in 0..255")
        if object_id == 0:
            if view_id is not None:
                raise ValueError("object_id=0 cannot carry a view_id")
            return None
        if view_id is not None:
            if isinstance(view_id, bool) or not isinstance(view_id, int):
                raise TypeError("view_id must be an integer or None")
            if view_id < 0 or view_id >= PickIdCodec._MAX_VIEW_CODE:
                raise ValueError("view_id exceeds 24-bit range")
        entity = self._object_id_to_entity.get(object_id)
        if entity is None:
            raise KeyError(f"unregistered Object-ID: {object_id}")
        if self._scene is None or not _contains_entity_identity(self._scene, entity):
            raise KeyError(f"Object-ID no longer belongs to current Scene: {object_id}")
        return ScenePickResult(object_id=object_id, entity=entity, view_id=view_id)

    def frame_scene(self, *, viewport_aspect: float = 1.0) -> None:
        self._require_open()
        bounds_min, bounds_max = self._snapshot.bounds_min, self._snapshot.bounds_max
        if self._scene is not None:
            scene_bounds = _union_aabb(
                SceneViewportAdapter.bounds_for_scene(self._scene),
                self._particle_bounds,
            )
            for light in self._scene.lights:
                scene_bounds = _union_aabb(scene_bounds, light_bounds(light))
            if scene_bounds is not None:
                bounds_min = _aabb_min_tuple(scene_bounds)
                bounds_max = _aabb_max_tuple(scene_bounds)
        if bounds_min is None or bounds_max is None:
            self._camera_controller.frame_empty()
            return
        self._camera_controller.frame_bounds(
            bounds_min,
            bounds_max,
            viewport_aspect=viewport_aspect,
        )

    def frame_bounds(
        self,
        bounds: ek.AABB | None,
        *,
        viewport_aspect: float = 1.0,
    ) -> bool:
        self._require_open()
        if bounds is None:
            return False
        self._camera_controller.frame_bounds(
            _aabb_min_tuple(bounds),
            _aabb_max_tuple(bounds),
            viewport_aspect=viewport_aspect,
        )
        return True

    def frame_entity(
        self,
        entity: Entity,
        *,
        viewport_aspect: float = 1.0,
    ) -> bool:
        self._require_open()
        self._require_entity(entity)
        return self.frame_bounds(entity.world_bounds, viewport_aspect=viewport_aspect)

    def frame_node(
        self,
        entity: Entity,
        xform_node_id: int,
        *,
        viewport_aspect: float = 1.0,
    ) -> bool:
        self._require_open()
        self._require_entity(entity)
        return self.frame_bounds(
            entity.world_bounds_for_node(xform_node_id),
            viewport_aspect=viewport_aspect,
        )

    def frame_views(
        self,
        entity: Entity,
        view_ids: tuple[int, ...],
        *,
        viewport_aspect: float = 1.0,
    ) -> bool:
        self._require_open()
        self._require_entity(entity)
        return self.frame_bounds(
            entity.world_bounds_for_views(view_ids),
            viewport_aspect=viewport_aspect,
        )

    def add_gizmo(
        self,
        name: str,
        *,
        world_xform: Mat44Tuple,
        mode: GizmoMode = "rt",
        space: GizmoSpace = "world",
        size_pixels: float = 96.0,
        visible: bool = True,
        on_change: Callable[[Mat44Tuple], None] | None = None,
        size_world: float | None = None,
    ) -> Gizmo:
        self._require_open()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Gizmo.name must be non-empty")
        if name in self._gizmos:
            raise ValueError(f"duplicate Gizmo name: {name!r}")
        gizmo = Gizmo(
            name,
            world_xform=world_xform,
            mode=mode,
            space=space,
            size_pixels=size_pixels,
            size_world=size_world,
            visible=visible,
            on_change=on_change,
        )
        self._gizmos[name] = gizmo
        return gizmo

    def add_box_srt_gizmo(
        self,
        name: str,
        *,
        state: BoxSRTState,
        size_pixels: float = 96.0,
        visible: bool = True,
        on_change: Callable[[BoxSRTState], None] | None = None,
    ) -> BoxSRTGizmo:
        self._require_open()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Gizmo.name must be non-empty")
        if name in self._gizmos:
            raise ValueError(f"duplicate Gizmo name: {name!r}")
        box = BoxSRTGizmo(
            name,
            state=state,
            size_pixels=size_pixels,
            visible=visible,
            on_change=on_change,
        )
        self._gizmos[name] = box.transform_gizmo
        self._box_gizmos[name] = box
        return box

    def get_gizmo(self, name: str) -> Gizmo:
        self._require_open()
        return self._gizmos[name]

    def update_gizmo(self, name: str, world_xform: Mat44Tuple) -> None:
        self._require_open()
        self._gizmos[name].set_world_xform(world_xform)

    def remove_gizmo(self, name: str) -> None:
        self._require_open()
        gizmo = self._gizmos[name]
        session = self._translate_gizmo_controller.session
        if session is not None and session.gizmo is gizmo:
            self._translate_gizmo_controller.end_drag()
        rotate_session = self._rotate_gizmo_controller.session
        if rotate_session is not None and rotate_session.gizmo is gizmo:
            self._rotate_gizmo_controller.end_drag()
        box = self._box_gizmos.pop(name, None)
        if box is not None:
            box_session = self._box_resize_controller.session
            if box_session is not None and box_session.gizmo is box:
                self._box_resize_controller.end_drag()
            box._invalidate()
        del self._gizmos[name]
        gizmo._invalidate()

    @property
    def gizmo_drag_active(self) -> bool:
        self._require_open()
        return (
            self._light_gizmo_controller.dragging
            or self._box_resize_controller.active
            or self._translate_gizmo_controller.active
            or self._rotate_gizmo_controller.active
        )

    def begin_gizmo_drag(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        self._require_open()
        if self.gizmo_drag_active:
            raise RuntimeError("SceneViewport already has an active gizmo drag")
        self.clear_gizmo_hover()
        if self._light_gizmo_controller.begin_drag(
            self._scene,
            self._selected_light_entity,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        ):
            return True
        box_pick = self._box_resize_controller.pick_face(
            tuple(self._box_gizmos.values()),
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if box_pick is not None:
            return self._box_resize_controller.begin_drag(
                box_pick,
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
        pick = self._pick_transform_gizmo_handle(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if pick is None:
            return False
        transform_gizmos = self.gizmos
        if isinstance(pick, TranslatePlanePick):
            return self._translate_gizmo_controller.begin_plane_drag(
                transform_gizmos,
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
        if isinstance(pick, TranslateAxisPick):
            return self._translate_gizmo_controller.begin_drag(
                transform_gizmos,
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
        return self._rotate_gizmo_controller.begin_drag(
            transform_gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )

    def update_gizmo_hover(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> GizmoHandle | BoxFaceHandle | str | None:
        self._require_open()
        if self.gizmo_drag_active:
            raise RuntimeError("cannot update passive gizmo hover while dragging")
        light_handle = self._light_gizmo_controller.update_hover(
            self._scene,
            self._selected_light_entity,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if light_handle is not None:
            self._clear_non_light_gizmo_hover()
            return light_handle
        box_pick = self._box_resize_controller.pick_face(
            tuple(self._box_gizmos.values()),
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if box_pick is not None:
            self.clear_gizmo_hover()
            box_pick.gizmo.set_hovered_face(box_pick.face)
            return box_pick.face
        pick = self._pick_transform_gizmo_handle(
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        self.clear_gizmo_hover()
        if pick is None:
            return None
        pick.gizmo.set_hovered_handle(pick.handle)
        return pick.handle

    def _clear_non_light_gizmo_hover(self) -> bool:
        changed = False
        for gizmo in self.gizmos:
            if gizmo.hovered_handle is not None:
                gizmo.set_hovered_handle(None)
                changed = True
        for box in self._box_gizmos.values():
            if box.hovered_face is not None:
                box.set_hovered_face(None)
                changed = True
        return changed

    def clear_gizmo_hover(self) -> bool:
        self._require_open()
        changed = self._clear_non_light_gizmo_hover()
        if self._light_gizmo_controller.clear_hover():
            changed = True
        return changed

    def _pick_transform_gizmo_handle(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> TranslateAxisPick | TranslatePlanePick | RotateRingPick | None:
        gizmos = self.gizmos
        plane = self._translate_gizmo_controller.pick_plane(
            gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        axis = self._translate_gizmo_controller.pick_axis(
            gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        rotate = self._rotate_gizmo_controller.pick_ring(
            gizmos,
            screen_x,
            screen_y,
            viewport_width,
            viewport_height,
        )
        if plane is None:
            translate = axis
        elif axis is None or plane.distance_pixels <= axis.distance_pixels:
            translate = plane
        else:
            translate = axis
        if translate is None:
            return rotate
        if rotate is None:
            return translate
        if translate.distance_pixels <= rotate.distance_pixels + 1.0e-6:
            return translate
        return rotate

    def update_gizmo_drag(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
    ) -> bool:
        self._require_open()
        if self._light_gizmo_controller.dragging:
            updated_entity = self._light_gizmo_controller.update_drag(
                self._scene,
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
            if updated_entity is not None:
                self.mark_light_changed()
                if self._on_light_shape_changed is not None:
                    self._on_light_shape_changed(updated_entity)
            return True
        if self._box_resize_controller.active:
            return self._box_resize_controller.update_drag(
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
        if self._rotate_gizmo_controller.active:
            return self._rotate_gizmo_controller.update_drag(
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
        if self._translate_gizmo_controller.active:
            return self._translate_gizmo_controller.update_drag(
                screen_x,
                screen_y,
                viewport_width,
                viewport_height,
            )
        raise RuntimeError("SceneViewport has no active gizmo drag")

    def end_gizmo_drag(self) -> None:
        self._require_open()
        self._light_gizmo_controller.end_drag()
        self._box_resize_controller.end_drag()
        self._rotate_gizmo_controller.end_drag()
        self._translate_gizmo_controller.end_drag()

    def begin_orbit(
        self,
        screen_x: float,
        screen_y: float,
        viewport_width: int,
        viewport_height: int,
        depth_world_point: tuple[float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        self._require_open()
        pivot = self._camera_controller.resolve_pivot(
            screen_x=screen_x,
            screen_y=screen_y,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            depth_world_point=depth_world_point,
        )
        self._camera_controller.begin_orbit(pivot)
        return pivot

    def orbit_by_pixels(self, dx: float, dy: float) -> None:
        self._require_open()
        self._camera_controller.orbit_by_pixels(dx, dy)

    def end_orbit(self) -> None:
        self._require_open()
        self._camera_controller.end_orbit()

    def pan_by_pixels(self, dx: float, dy: float, viewport_height: int) -> None:
        self._require_open()
        self._camera_controller.pan_by_pixels(dx, dy, viewport_height)

    def zoom_by_scroll(self, scroll_steps: float) -> None:
        self._require_open()
        self._camera_controller.zoom_by_scroll(scroll_steps)

    def reset_camera(self) -> None:
        self._require_open()
        self._camera_controller.reset_camera()

    def close(self) -> None:
        if self._closed:
            return
        self._unbind_pose_subscriptions()
        self._unbind_particle_subscriptions()
        self._unbind_material_assets()
        self._light_gizmo_controller.end_drag()
        self._light_gizmo_controller.clear_hover()
        self._selected_light_entity = None
        self._on_light_shape_changed = None
        self._box_resize_controller.end_drag()
        self._rotate_gizmo_controller.end_drag()
        self._translate_gizmo_controller.end_drag()
        for box in self._box_gizmos.values():
            box._invalidate()
        self._box_gizmos.clear()
        for gizmo in self._gizmos.values():
            gizmo._invalidate()
        self._gizmos.clear()
        self._object_id_to_entity.clear()
        self._entity_to_object_id.clear()
        self._entity_material_bindings.clear()
        self._view_material_bindings.clear()
        self._render_callback = None
        self._render_callback_name = None
        self._render_backend = "opengl"
        self._snapshot_provider = None
        self._closed = True
        self._snapshot = _EMPTY_SNAPSHOT
        self._dirty = True
        callbacks = tuple(self._scene_changed_callbacks)
        self._scene_changed_callbacks.clear()
        self._particles_updated_callbacks.clear()
        for callback in callbacks:
            callback(None)

    def _bind_particle_subscriptions(self, scene: Scene | None) -> None:
        self._unbind_particle_subscriptions()
        if scene is None:
            return
        for entity in scene.entities:
            if isinstance(entity, ParticleEntity) and entity.render_mode == "gaussian":
                entity.subscribe_particles_changed(self._on_particles_changed)
                self._particle_subscriptions[id(entity)] = entity

    def _unbind_particle_subscriptions(self) -> None:
        for entity in tuple(self._particle_subscriptions.values()):
            try:
                entity.unsubscribe_particles_changed(self._on_particles_changed)
            except ValueError:
                pass
        self._particle_subscriptions.clear()

    def _bind_pose_subscriptions(self, scene: Scene | None) -> None:
        self._unbind_pose_subscriptions()
        if scene is None:
            return
        for entity in scene.entities:
            entity.subscribe_pose_changed(self._on_pose_changed)
            self._pose_subscriptions[id(entity)] = entity

    def _unbind_pose_subscriptions(self) -> None:
        for entity in tuple(self._pose_subscriptions.values()):
            try:
                entity.unsubscribe_pose_changed(self._on_pose_changed)
            except ValueError:
                pass
        self._pose_subscriptions.clear()

    def _bind_material_assets(self, scene: Scene | None) -> None:
        self._unbind_material_assets()
        if scene is None:
            return
        callback = self._on_material_asset_changed
        for asset in scene.material_assets:
            asset.subscribe(callback)
            self._material_asset_callbacks[id(asset)] = (asset, callback)

    def _unbind_material_assets(self) -> None:
        for asset, callback in tuple(self._material_asset_callbacks.values()):
            try:
                asset.unsubscribe(callback)
            except ValueError:
                pass
        self._material_asset_callbacks.clear()

    def _on_material_asset_changed(self, asset: MaterialAsset) -> None:
        if self._closed:
            return
        self._require_open()
        bound_slots = {(id(domain), mid) for domain, mid in asset.bindings}
        updated_records = []
        changed = False
        for record in self._snapshot.records:
            entity = self._object_id_to_entity.get(record.object_id)
            if entity is None or record.view_id is None:
                updated_records.append(record)
                continue
            domain = _entity_geo_domain(entity)
            if domain is None or record.view_id >= domain.num_geo_views():
                updated_records.append(record)
                continue
            mat_id = record.source.material_id
            if mat_id is None:
                mat_id = domain.get_view(record.view_id).material_id
            if mat_id is None or (id(domain), mat_id) not in bound_slots:
                updated_records.append(record)
                continue
            view_handle = domain.get_view_handle(record.view_id)
            binding = SceneViewportAdapter.build_material_binding(
                domain.get_material(mat_id),
                view=view_handle,
                material_name=self._material_name_for(entity, record.view_id),
            )
            if binding != record.material_binding:
                updated_records.append(replace(record, material_binding=binding))
                changed = True
            else:
                updated_records.append(record)
        if changed:
            self._snapshot = replace(self._snapshot, records=tuple(updated_records))
        self._mark_scene_changed("material")

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SceneViewport is closed")

    def _require_entity(self, entity: Entity) -> None:
        if not isinstance(entity, Entity):
            raise TypeError("entity must be a lambdasim Entity")
        if self._scene is None or not _contains_entity_identity(self._scene, entity):
            raise ValueError("entity must belong to the current Scene")

    def _build_snapshot(self, scene: Scene | None) -> ViewportRenderSnapshot:
        if scene is None:
            return _EMPTY_SNAPSHOT
        return SceneViewportAdapter.build_snapshot(
            scene,
            self.object_id_for,
            material_name_for=self._material_name_for,
            source_revision=self._geometry_revision,
            display_purposes=self._display_purposes,
        )

    def _remove_stale_object_ids(self) -> None:
        scene = self._scene
        if scene is None:
            self._object_id_to_entity.clear()
            self._entity_to_object_id.clear()
            return
        live_identities = {id(entity) for entity in scene.entities}
        for identity in tuple(self._entity_to_object_id):
            if identity not in live_identities:
                object_id = self._entity_to_object_id.pop(identity)
                self._object_id_to_entity.pop(object_id, None)


def _contains_entity_identity(scene: Scene, target: Entity) -> bool:
    return any(candidate is target for candidate in scene.entities)


def _aabb_min_tuple(bounds: ek.AABB) -> tuple[float, float, float]:
    values = bounds.min.to_list()
    return (float(values[0]), float(values[1]), float(values[2]))


def _aabb_max_tuple(bounds: ek.AABB) -> tuple[float, float, float]:
    values = bounds.max.to_list()
    return (float(values[0]), float(values[1]), float(values[2]))


__all__ = [
    "ObjectIdOverflowError",
    "PickIdCodec",
    "ScenePickResult",
    "SceneViewport",
    "ViewportSnapshotProvider",
]
