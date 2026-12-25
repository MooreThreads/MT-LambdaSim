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

"""Single-environment interactive rendering synchronization for viewport delegates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import ektro as ek
import numpy as np

from lambdasim.assets.usd.purpose import normalize_display_purposes
from lambdasim.core.sampler import SceneSampler
from lambdasim.rendering.backend import create_render_backend
from lambdasim.rendering.config import RenderConfig
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate
from lambdasim.rendering.types import Camera, project_lights_for_backend

__all__ = ["InteractiveRenderSync"]


@ek.kernel
def _apply_rigid_preview_kernel(
    canonical: ek.array2d[ek.float32],
    active: ek.array2d[ek.float32],
    slot_start: int,
    delta_px: float,
    delta_py: float,
    delta_pz: float,
    delta_qx: float,
    delta_qy: float,
    delta_qz: float,
    delta_qw: float,
):
    """Left-compose one interactive world-space preview delta onto a contiguous rigid slice."""
    idx = slot_start + ek.tid()
    base = ek.transform(
        ek.vec3(canonical[idx, 0], canonical[idx, 1], canonical[idx, 2]),
        ek.math.normalize(ek.quat(canonical[idx, 3], canonical[idx, 4], canonical[idx, 5], canonical[idx, 6])),
    )
    delta = ek.transform(
        ek.vec3(delta_px, delta_py, delta_pz),
        ek.math.normalize(ek.quat(delta_qx, delta_qy, delta_qz, delta_qw)),
    )
    world = delta * base
    active[idx, 0] = world.p[0]
    active[idx, 1] = world.p[1]
    active[idx, 2] = world.p[2]
    active[idx, 3] = world.q[0]
    active[idx, 4] = world.q[1]
    active[idx, 5] = world.q[2]
    active[idx, 6] = world.q[3]


def _normalize_preview_delta(value: Any) -> tuple[float, float, float, float, float, float, float]:
    """Extract a 7-tuple ``(px, py, pz, qx, qy, qz, qw)`` from a transform or sequence."""
    if hasattr(value, "p") and hasattr(value, "q"):
        p = value.p
        q = value.q
        return (
            float(p[0]),
            float(p[1]),
            float(p[2]),
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
        )
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.shape != (7,):
        raise ValueError("preview delta must be a transform or 7-element pose (px, py, pz, qx, qy, qz, qw)")
    return tuple(float(v) for v in arr.tolist())  # type: ignore[return-value]


class InteractiveRenderSync(SceneSampler):
    """Single-ENV interactive render session supporting incremental updates and pluggable backends.

    Designed for editor viewports and interactive visualizers: supports structural rebuilds with
    ``display_purposes`` and in-memory ``override_domains``, transform-only refreshes, light-only
    refreshes, deformable vertex refreshes, non-destructive gizmo transform previews, free orbital
    camera updates, runtime ``RenderConfig`` changes, and switching between render
    backends.
    """

    def __init__(
        self,
        *,
        scene: Any,
        device: str,
        config: RenderConfig | None = None,
        env_index: int = 0,
        backend: str | Callable[[], Any] = "ektro",
    ) -> None:
        """Create an interactive render consumer bound to one environment of ``scene``."""
        super().__init__(scene=scene, device=device)
        if config is not None and not isinstance(config, RenderConfig):
            raise TypeError("config must be a RenderConfig or None")
        if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
            raise ValueError("env_index must be a non-negative int")
        if not isinstance(backend, str) and not callable(backend):
            raise TypeError("backend must be a backend name or callable factory")

        self.config: RenderConfig = RenderConfig() if config is None else config
        self._env_index = env_index
        self._backend_spec = backend
        self.static_cache: RenderStaticCache | None = None
        self._render_scene: RenderTemplate | None = None
        self._canonical_transforms: Any = None
        self._backend: Any | None = None
        self._dirty: bool = False
        self._transform_sync_needs_rebuild: bool = False
        self._active_camera: Camera = Camera(pos=(2.0, -2.0, 1.5), lookat=(0.0, 0.0, 0.5), up=(0.0, 0.0, 1.0))

    @property
    def env_index(self) -> int:
        """Return the environment row index observed by this interactive session."""
        return self._env_index

    @property
    def render_scene(self) -> RenderTemplate | None:
        """Return the currently built RenderTemplate, or ``None`` before ``build``."""
        return self._render_scene

    @property
    def backend_name(self) -> str | Callable[[], Any]:
        """Return the configured render backend selector or factory."""
        return self._backend_spec

    @property
    def transform_sync_needs_rebuild(self) -> bool:
        """Return whether the last configuring-state transform sync detected a scale change."""
        return self._transform_sync_needs_rebuild

    def _create_backend(self) -> Any:
        """Instantiate the configured RenderBackend."""
        return create_render_backend(self._backend_spec)

    def _rigid_body_poses(self) -> Any:
        """Return the borrowed rigid ``body_q`` buffer when rigid physics are bound."""
        if not self._scene.finalized:
            return None
        for group in getattr(self._scene, "physics_groups", ()):
            if group.compositions is None:
                continue
            try:
                return self._scene.sim_data.group_storage(group.group_id, "body_q")
            except KeyError:
                continue
        return None

    def build(
        self,
        *,
        env_index: int | None = None,
        display_purposes: tuple[str, ...] = ("default", "render"),
        override_domains: Mapping[str, Any] | None = None,
        camera: Camera | None = None,
        prepare_backend: bool = True,
    ) -> RenderTemplate:
        """Rebuild the RenderScene structure for ``env_index`` and optionally prepare the backend."""
        self._begin_operation()
        try:
            target_env = self._env_index if env_index is None else env_index
            if isinstance(target_env, bool) or not isinstance(target_env, int):
                raise TypeError("env_index must be an int")
            if not 0 <= target_env < self._scene.num_envs:
                raise IndexError(f"env_index {target_env} is outside [0, {self._scene.num_envs})")
            self._env_index = target_env

            normalized_purposes = normalize_display_purposes(display_purposes)
            if camera is not None:
                self._active_camera = camera

            if self._scene.finalized:
                self._bind_generation()

            rigid_groups = [
                group for group in getattr(self._scene, "physics_groups", ()) if group.compositions is not None
            ]
            if rigid_groups and target_env < len(rigid_groups[0].compositions):
                desc = rigid_groups[0].compositions[target_env]
            elif any(entity.kind == "rigid" for entity in self._scene.entities):
                desc = self._scene.compile_rigid(env_id=target_env).description
            else:
                desc = None

            if self.static_cache is None:
                self.static_cache = RenderStaticCache(device=self._device)

            sources = self._scene.render_sources_for("visual", env_id=target_env)
            template = RenderTemplate.from_scene(
                self._scene,
                desc,
                lambda _env: (self._active_camera,),
                device=self._device,
                env_ids=(target_env,),
                names=("viewport",),
                static_cache=self.static_cache,
                sources=sources,
                display_purposes=normalized_purposes,
                override_domains=override_domains,
            )

            self._render_scene = template
            self._sync_transforms_inplace(template, target_env)
            self._sync_soft_inplace(template, target_env)
            self._snapshot_canonical_transforms(template)
            self._transform_sync_needs_rebuild = False
            ek.synchronize(self._device)

            if self._backend is not None:
                old = self._backend
                self._backend = None
                old.close()
            if prepare_backend:
                backend = self._create_backend()
                try:
                    backend.prepare(template, config=self.config, device=self._device)
                except BaseException:
                    backend.close()
                    raise
                self._backend = backend

            self._dirty = False
            self._mark_ready()
            return template
        finally:
            self._end_operation()

    def _snapshot_canonical_transforms(self, template: RenderTemplate) -> None:
        """Clone committed rigid transforms so interactive gizmo previews never pollute canonical state."""
        if template.rigid_transforms is not None:
            self._canonical_transforms = ek.clone(template.rigid_transforms)
        else:
            self._canonical_transforms = None

    def _sync_transforms_inplace(self, template: RenderTemplate, env_index: int) -> bool:
        """Copy committed poses into ``template.rigid_transforms``; return False if scale changed."""
        if self._scene.finalized:
            template.sync_rigid_poses(env_index, self._rigid_body_poses())
            return True
        return template.sync_configuring_poses()

    def _sync_soft_inplace(self, template: RenderTemplate, env_index: int) -> None:
        """Copy committed soft body vertices and normals from ``SimData`` into render scratch buffers."""
        template.sync_soft_positions(env_index)
        template.sync_soft_normals(env_index)

    def sync_transforms(
        self,
        render_scene: RenderTemplate | None = None,
        *,
        env_index: int | None = None,
    ) -> RenderTemplate:
        """Refresh rigid or configuring poses in place without rebuilding the RenderScene."""
        self._begin_operation()
        try:
            target = self._render_scene if render_scene is None else render_scene
            if target is None:
                raise RuntimeError("build InteractiveRenderSync before syncing transforms")
            row = self._env_index if env_index is None else env_index
            in_place = self._sync_transforms_inplace(target, row)
            self._transform_sync_needs_rebuild = not in_place
            if in_place:
                self._snapshot_canonical_transforms(target)
                ek.synchronize(self._device)
                self._dirty = True
            return target
        finally:
            self._end_operation()

    def sync_materials(
        self,
        render_scene: RenderTemplate | None = None,
    ) -> RenderTemplate:
        """Refresh material parameter/texture projections in place without rebuilding geometry or BVH."""
        self._begin_operation()
        try:
            target = self._render_scene if render_scene is None else render_scene
            if target is None:
                raise RuntimeError("build InteractiveRenderSync before syncing materials")
            target.sync_materials(static_cache=self.static_cache)
            ek.synchronize(self._device)
            self._dirty = True
            return target
        finally:
            self._end_operation()

    def sync_lights(
        self,
        render_scene: RenderTemplate | None = None,
    ) -> RenderTemplate:
        """Refresh light declarations in place without rebuilding geometry or BVH."""
        self._begin_operation()
        try:
            target = self._render_scene if render_scene is None else render_scene
            if target is None:
                raise RuntimeError("build InteractiveRenderSync before syncing lights")
            target.lights = project_lights_for_backend(self._scene.lights)
            self._dirty = True
            return target
        finally:
            self._end_operation()

    def sync_soft_geometry(
        self,
        render_scene: RenderTemplate | None = None,
        *,
        env_index: int | None = None,
    ) -> RenderTemplate:
        """Refresh deformable vertices and normals in place from ``SimData``."""
        self._begin_operation()
        try:
            target = self._render_scene if render_scene is None else render_scene
            if target is None:
                raise RuntimeError("build InteractiveRenderSync before syncing soft geometry")
            row = self._env_index if env_index is None else env_index
            self._sync_soft_inplace(target, row)
            ek.synchronize(self._device)
            self._dirty = True
            return target
        finally:
            self._end_operation()

    def sync_transform_previews(
        self,
        previews: Sequence[tuple[str, Any]],
        *,
        render_scene: RenderTemplate | None = None,
    ) -> RenderTemplate:
        """Overlay non-destructive gizmo drag previews onto rigid transforms without mutating ``SimData``."""
        self._begin_operation()
        try:
            target = self._render_scene if render_scene is None else render_scene
            if target is None:
                raise RuntimeError("build InteractiveRenderSync before applying transform previews")
            if target.rigid_transforms is None or self._canonical_transforms is None:
                return target
            ek.copy(target.rigid_transforms, self._canonical_transforms)
            for entity_name, delta_pose in previews:
                span = target.entity_geom_ranges.get(entity_name)
                if span is None:
                    continue
                start, end = span
                count = end - start
                if count <= 0:
                    continue
                px, py, pz, qx, qy, qz, qw = _normalize_preview_delta(delta_pose)
                ek.launch(
                    _apply_rigid_preview_kernel,
                    dim=count,
                    args=[
                        self._canonical_transforms,
                        target.rigid_transforms,
                        start,
                        px,
                        py,
                        pz,
                        qx,
                        qy,
                        qz,
                        qw,
                    ],
                    device=target.rigid_transforms.device,
                )
            ek.synchronize(self._device)
            self._dirty = True
            return target
        finally:
            self._end_operation()

    def set_camera(self, camera: Camera) -> None:
        """Update the active interactive viewport camera in place."""
        self._begin_operation()
        try:
            if not isinstance(camera, Camera):
                raise TypeError("camera must be a Camera")
            self._active_camera = camera
            if self._render_scene is not None:
                if self._render_scene.cameras_sensor:
                    self._render_scene.cameras_sensor[0] = camera
                else:
                    self._render_scene.cameras_sensor.append(camera)
                self._dirty = True
        finally:
            self._end_operation()

    def set_config(self, config: RenderConfig) -> None:
        """Update render settings on the active backend without rebuilding geometry."""
        self._begin_operation()
        try:
            if not isinstance(config, RenderConfig):
                raise TypeError("config must be a RenderConfig")
            self.config = config
            if self._backend is not None:
                self._backend.set_config(config)
        finally:
            self._end_operation()

    def set_backend(self, backend: str | Callable[[], Any]) -> None:
        """Switch the active RenderBackend (for example between registered backend names) in place."""
        self._begin_operation()
        try:
            if not isinstance(backend, str) and not callable(backend):
                raise TypeError("backend must be a backend name or callable factory")
            self._backend_spec = backend
            if self._backend is not None:
                old = self._backend
                self._backend = None
                old.close()
            if self._render_scene is not None:
                new_backend = self._create_backend()
                try:
                    new_backend.prepare(self._render_scene, config=self.config, device=self._device)
                except BaseException:
                    new_backend.close()
                    raise
                self._backend = new_backend
                self._dirty = False
        finally:
            self._end_operation()

    def render(
        self,
        *,
        camera_index: int = 0,
        scene_changed: bool | None = None,
    ) -> dict[str, Any]:
        """Render the current interactive viewport frame through the active backend."""
        self._begin_operation()
        try:
            if self._render_scene is None or self._backend is None:
                raise RuntimeError("build InteractiveRenderSync with prepare_backend=True before rendering")
            changed = self._dirty if scene_changed is None else bool(scene_changed)
            outputs = self._backend.render(camera_index=camera_index, scene_changed=changed)
            if changed:
                self._dirty = False
            return outputs
        finally:
            self._end_operation()

    def _release_resources(self) -> None:
        """Release the active backend, canonical transform snapshot, and static GPU cache."""
        if self._backend is not None:
            backend = self._backend
            self._backend = None
            backend.close()
        self._render_scene = None
        self._canonical_transforms = None
        self._transform_sync_needs_rebuild = False
        if self.static_cache is not None:
            cache = self.static_cache
            self.static_cache = None
            cache.clear()
