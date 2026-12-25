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

"""Multi-ENV headless rendering consumer decoupled from Scene execution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from lambdasim.core.group_signature import CaptureSignature, RenderKey
from lambdasim.core.sampler import SceneSampler
from lambdasim.rendering.backend import create_render_backend
from lambdasim.rendering.cache import RenderCache, RenderSlot
from lambdasim.rendering.config import RenderConfig
from lambdasim.rendering.continuum import bind_secondary_displays, create_continuum_render_slot
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate
from lambdasim.rendering.types import project_lights_for_backend

__all__ = ["LambdaRender"]


class LambdaRender(SceneSampler):
    """Independent Scene consumer that captures multi-ENV camera frames via a RenderBackend.

    ``LambdaRender`` borrows a finalized ``Scene`` without mutating it, owns its own
    ``RenderStaticCache`` and bounded LRU ``RenderCache``, and supports switching between
    registered backends (such as ``"ektro"``) or custom backend factories.
    """

    def __init__(
        self,
        *,
        scene: Any,
        device: str,
        config: RenderConfig | None = None,
        cameras: Callable[[int], Sequence[Any]] | None = None,
        camera_names: Sequence[str] | None = None,
        max_resident: int = 1,
        render_group: str = "visual",
        backend: str | Callable[[], Any] = "ektro",
    ) -> None:
        """Create an independent headless renderer bound to a finalized Scene.

        Args:
            scene: Finalized ``Scene`` supplying static assets, lights, cameras, and ``SimData``.
            device: Explicit compute device used for GPU mesh buffers and rendering.
            config: Frame resolution, SPP, depth/segmentation flags, and warmup count.
            cameras: Optional callable ``(env_id) -> Sequence[Camera]`` overriding ``scene.sensors``.
            camera_names: Optional ordered subset of declared scene camera names to expose.
            max_resident: Maximum number of simultaneously resident backend contexts in the LRU pool.
            render_group: Named visual source group on ``scene`` (default ``"visual"``).
            backend: Backend selector (``"ektro"`` or a zero-arg backend factory).
        """
        super().__init__(scene=scene, device=device)
        if config is not None and not isinstance(config, RenderConfig):
            raise TypeError("config must be a RenderConfig or None")
        if isinstance(max_resident, bool) or not isinstance(max_resident, int) or max_resident < 1:
            raise ValueError("max_resident must be a positive integer")
        if not isinstance(render_group, str) or not render_group.strip():
            raise ValueError("render_group must be a non-empty string")
        if not isinstance(backend, str) and not callable(backend):
            raise TypeError("backend must be a backend name or callable factory")

        self.config: RenderConfig = RenderConfig() if config is None else config
        self._cameras_override = cameras
        self._requested_camera_names = None if camera_names is None else tuple(camera_names)
        self._max_resident = max_resident
        self._render_group_id = render_group
        self._backend = backend

        self.static_cache: RenderStaticCache | None = None
        self.pool: RenderCache | None = None
        self._camera_names: tuple[str, ...] = ()
        self._camera_name_set: frozenset[str] = frozenset()

    @property
    def camera_names(self) -> tuple[str, ...]:
        """Return the ordered camera names bound during preparation."""
        return self._camera_names

    @property
    def backend(self) -> str | Callable[[], Any]:
        """Return the configured backend selector or factory."""
        return self._backend

    def _resolve_backend_factory(self) -> Callable[[], Any]:
        """Return a zero-argument backend factory for the configured backend."""
        if isinstance(self._backend, str):
            return lambda: create_render_backend(self._backend)
        return self._backend

    def _resolve_cameras(self) -> tuple[Callable[[int], Sequence[Any]], tuple[str, ...]]:
        """Resolve the per-ENV camera callable and ordered camera names from Scene declarations."""
        specs = dict(getattr(self._scene, "_camera_specs", {}))
        if self._cameras_override is not None:
            names = tuple(specs) if self._requested_camera_names is None else self._requested_camera_names
            if not names:
                raise ValueError("register camera names with Scene.add_camera or pass camera_names")
            return self._cameras_override, names

        if not specs:
            raise ValueError("declare cameras with Scene.add_camera before preparing LambdaRender")
        if self._requested_camera_names is None:
            names = tuple(specs)
        else:
            missing = [name for name in self._requested_camera_names if name not in specs]
            if missing:
                raise KeyError(f"unknown camera names: {missing!r}")
            names = self._requested_camera_names
        if not names:
            raise ValueError("camera_names must not be empty")
        selected_specs = tuple(specs[name] for name in names)
        return (lambda env_id: tuple(spec.for_env(env_id) for spec in selected_specs)), names

    def prepare(self) -> RenderCache:
        """Compile per-ENV RenderKeys and initialize the bounded LRU RenderCache.

        All ``Scene.render_sources_for`` and rigid descriptions are resolved here so capture
        calls never re-parse source assets.
        """
        self._begin_operation()
        try:
            if self._state == "ready" and self.pool is not None:
                return self.pool
            if not self._scene.finalized:
                raise RuntimeError("finalize the scene before preparing LambdaRender")

            generation = self._bind_generation()
            cameras_fn, names = self._resolve_cameras()
            self._camera_names = names
            self._camera_name_set = frozenset(names)

            rigid_groups = [group for group in self._scene.physics_groups if group.compositions is not None]
            has_rigid = bool(rigid_groups) and any(entity.kind == "rigid" for entity in self._scene.entities)
            compositions = rigid_groups[0].compositions if has_rigid else None

            if has_rigid:
                physics_group_id = rigid_groups[0].group_id
                try:
                    body_poses = self._scene.sim_data.group_storage(physics_group_id, "body_q")
                except KeyError:
                    body_poses = None
            else:
                body_poses = None

            self.static_cache = RenderStaticCache(device=self._device)
            static_cache = self.static_cache

            sources_by_env = tuple(
                self._scene.render_sources_for(self._render_group_id, env_id=env_id)
                for env_id in range(self._scene.num_envs)
            )
            keys = []
            for env_id in range(self._scene.num_envs):
                env_sources = sources_by_env[env_id]
                asset_keys = tuple(source.asset.key for source in env_sources)
                render_mesh_paths = tuple(
                    (
                        entity.render_mesh_paths
                        if (entity := self._scene._entities.get(source.path)) is not None and entity.kind == "soft"
                        else ()
                    )
                    for source in env_sources
                )
                state_key = (
                    (compositions[env_id],)
                    if compositions is not None
                    else tuple((source.path, source.asset.key, source.filter) for source in env_sources)
                )
                keys.append(
                    RenderKey(
                        asset_keys,
                        render_mesh_paths,
                        state_key,
                        names,
                        self.config,
                        generation,
                    )
                )

            desc_by_key = {
                key: (None if compositions is None else compositions[env_id]) for env_id, key in enumerate(keys)
            }
            sources_by_key = {key: sources_by_env[env_id] for env_id, key in enumerate(keys)}
            state_sig_by_key = {
                key: (hash(compositions[env_id]) if compositions is not None else hash(key.assets))
                for env_id, key in enumerate(keys)
            }

            backend_factory = self._resolve_backend_factory()
            scene = self._scene
            device = self._device
            config = self.config
            group_id = self._render_group_id
            particle_entities = tuple(
                entity
                for entity in scene.entities
                if entity.kind in {"particle", "fluid"}
                and entity._spec.visible
                and not (entity._spec.solver is None and getattr(entity, "render_mode", None) == "gaussian")
            )

            secondary_displays = bind_secondary_displays(particle_entities)

            def create(key: RenderKey, rows: tuple[int, ...]) -> RenderSlot:
                state_signature = state_sig_by_key[key]
                rev_fn = lambda: CaptureSignature(
                    group_id,
                    scene.sim_data.generation,
                    scene.sim_data.revision,
                    state_signature,
                    names,
                    config,
                    getattr(scene, "light_revision", 0),
                )
                if particle_entities:
                    return create_continuum_render_slot(  # type: ignore[return-value]
                        scene,
                        desc_by_key[key],
                        cameras_fn,
                        config=config,
                        device=device,
                        env_ids=rows,
                        names=names,
                        static_cache=static_cache,
                        sources=sources_by_key[key],
                        particle_entities=particle_entities,
                        secondary_displays=secondary_displays,
                        body_poses=body_poses,
                        revision=rev_fn,
                        backend_factory=backend_factory,
                    )
                template = RenderTemplate.from_scene(
                    scene,
                    desc_by_key[key],
                    cameras_fn,
                    device=device,
                    env_ids=rows,
                    names=names,
                    static_cache=static_cache,
                    sources=sources_by_key[key],
                )
                return RenderSlot(
                    template,
                    config,
                    env_ids=rows,
                    body_poses=body_poses,
                    revision=rev_fn,
                    backend_factory=backend_factory,
                    sync_lights=lambda target: setattr(target, "lights", project_lights_for_backend(scene.lights)),
                )

            pool = RenderCache(keys=keys, capacity=self._max_resident, factory=create)
            pool.prepare(config=self.config)
            self.pool = pool
            self._mark_ready()
            return pool
        except BaseException:
            self._mark_failed()
            raise
        finally:
            self._end_operation()

    def _validate_target(self, env_id: int | None, camera: str | None) -> tuple[int, str]:
        """Validate env_id and camera name before touching resident backend entries."""
        if self._state != "ready" or self.pool is None:
            raise RuntimeError("prepare LambdaRender before capturing frames")
        resolved_env = 0 if env_id is None else env_id
        if isinstance(resolved_env, bool) or not isinstance(resolved_env, int):
            raise TypeError(f"env_id must be an int, got {type(resolved_env).__name__}")
        if not 0 <= resolved_env < self._scene.num_envs:
            raise ValueError(f"env_id {resolved_env} is outside [0, {self._scene.num_envs})")
        resolved_camera = self._camera_names[0] if camera is None else camera
        if resolved_camera not in self._camera_name_set:
            raise KeyError(f"unknown camera {resolved_camera!r}; registered: {self._camera_names!r}")
        return resolved_env, resolved_camera

    def capture(
        self,
        *,
        env_id: int | None = None,
        camera: str | None = None,
    ) -> Any:
        """Capture one RGB frame for the requested environment and camera."""
        self._begin_operation()
        try:
            resolved_env, resolved_camera = self._validate_target(env_id, camera)
            assert self.pool is not None
            try:
                return self.pool.capture(env_id=resolved_env, camera=resolved_camera)
            except BaseException:
                self._mark_failed()
                raise
        finally:
            self._end_operation()

    def capture_outputs(
        self,
        *,
        env_id: int | None = None,
        camera: str | None = None,
    ) -> dict[str, Any]:
        """Capture all configured outputs (for example color, depth, and segmentation)."""
        self._begin_operation()
        try:
            resolved_env, resolved_camera = self._validate_target(env_id, camera)
            assert self.pool is not None
            try:
                return self.pool.capture_outputs(env_id=resolved_env, camera=resolved_camera)
            except BaseException:
                self._mark_failed()
                raise
        finally:
            self._end_operation()

    def _release_resources(self) -> None:
        """Close all resident backend contexts and clear shared GPU static buffers."""
        if self.pool is not None:
            pool = self.pool
            self.pool = None
            pool.close()
        if self.static_cache is not None:
            self.static_cache.clear()
