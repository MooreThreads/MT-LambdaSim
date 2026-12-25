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

"""Keep render backends resident for recently observed asset compositions."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import ektro as ek

from lambdasim.rendering.backend import LambdaRenderBackend, create_render_backend
from lambdasim.profiling import profile_phase

__all__ = ["RenderCache", "RenderSlot"]


@dataclass
class RenderSlot:
    """One resident RenderTemplate + RenderBackend entry managed inside ``RenderCache``."""

    render_scene: Any
    """Template owning GPU mesh buffers and camera declarations."""
    config: Any
    """Frame quality and warmup settings."""
    env_ids: tuple[int, ...] = (0,)
    """External ENV IDs sharing this resident slot."""
    body_poses: Any = None
    """Borrowed ``SimData`` rigid pose array ``[ENV, body, 7]``."""
    revision: Callable[[], Any] = lambda: None
    """Callable returning the current capture signature."""
    backend_factory: Callable[[], Any] | str = LambdaRenderBackend
    """Backend name or factory constructing a RenderBackend instance."""
    sync_lights: Callable[[Any], None] | None = None
    """Optional callback refreshing ``render_scene.lights`` before backend sync."""
    backend: Any = field(default=None, init=False)
    """Active RenderBackend instance prepared for this slot."""
    camera_names: tuple[str, ...] = field(default=(), init=False)
    """Ordered camera names exposed by this template."""
    _camera_indices: dict[tuple[int, str], int] = field(default_factory=dict, init=False)
    """Map ``(env_id, camera_name)`` to the backend camera slot index."""
    _last_sync: Any = field(default=None, init=False)
    """Last ``(env_id, signature)`` synchronized to the backend."""
    _state: str = field(default="declared", init=False)
    """Lifecycle: declared, prepared, ready or closed."""

    def prepare(self, *, config: Any = None) -> None:
        """Construct and prepare the configured RenderBackend for this slot."""
        if self._state != "declared":
            raise RuntimeError("RenderSlot.prepare may be called only once")
        self._last_sync = None
        if config is not None:
            self.config = config
        self.camera_names = tuple(self.render_scene.camera_names)
        self._camera_indices = {
            (env, name): idx
            for idx, (env, name) in enumerate((env, name) for env in self.env_ids for name in self.camera_names)
        }
        backend = create_render_backend(self.backend_factory)
        self.backend = backend
        try:
            backend.prepare(self.render_scene, config=self.config, device=self.render_scene.device)
        except BaseException:
            self.close()
            raise
        self._state = "prepared"

    def _render(self, env_id: int, camera: str, *, update: bool) -> dict[str, Any]:
        """Synchronize live state when changed and invoke the active RenderBackend."""
        if self.backend is None:
            raise RuntimeError("render slot backend is not prepared")
        key = (env_id, self.revision())
        scene_changed = bool(update and self._last_sync != key)
        if scene_changed:
            with profile_phase("render.sync_env"):
                if self.sync_lights is not None:
                    self.sync_lights(self.render_scene)
                self.render_scene.sync_env(env_id, body_poses=self.body_poses)
                ek.synchronize(self.render_scene.device)
        with profile_phase("render.backend"):
            result = self.backend.render(
                camera_index=self._camera_indices[env_id, camera],
                scene_changed=scene_changed,
            )
        if scene_changed:
            self._last_sync = key
        return result

    def warmup(self, count: int | None = None) -> None:
        """Fill each camera's temporal history on its own ENV's initial pose."""
        if self._state != "prepared":
            raise RuntimeError("RenderSlot must be prepared before warmup")
        frames = int(count if count is not None else getattr(self.config, "warmup_frames", 0))
        if frames < 0:
            raise ValueError("warmup frame count must be non-negative")
        if not getattr(self.backend, "requires_temporal_warmup", True):
            frames = 0
        try:
            for env_id in self.env_ids:
                for camera in self.camera_names:
                    for frame in range(frames):
                        self._render(env_id, camera, update=frame == 0)
        except BaseException:
            self.close()
            raise
        self._state = "ready"

    def capture(self, *, env_id: int | None = None, camera: str | None = None) -> Any:
        """Return the selected camera's RGB pixels for the current scene revision."""
        if self._state != "ready":
            raise RuntimeError("RenderSlot is not warm")
        target_env = self.env_ids[0] if env_id is None else env_id
        target_camera = self.camera_names[0] if camera is None else camera
        return self._render(target_env, target_camera, update=True)["color"]

    def capture_outputs(self, *, env_id: int | None = None, camera: str | None = None) -> dict[str, Any]:
        """Return all configured outputs (for example color, depth, and segmentation)."""
        if self._state != "ready":
            raise RuntimeError("RenderSlot is not warm")
        target_env = self.env_ids[0] if env_id is None else env_id
        target_camera = self.camera_names[0] if camera is None else camera
        return self._render(target_env, target_camera, update=True)

    def close(self) -> None:
        """Release backend scene and framebuffer resources."""
        if self.backend is not None:
            backend = self.backend
            self.backend = None
            backend.close()
        self._state = "closed"


class RenderCache:
    """Bounded LRU pool of resident ``RenderSlot`` contexts across per-world asset groups.

    In large heterogeneous batches (for example ``64`` environments spanning ``16`` distinct
    asset compositions), keeping a ray-tracing context resident for every world exhausts
    VRAM. ``RenderCache`` bounds resident renderers to ``capacity`` entries: environments
    sharing identical ``RenderKey`` signatures share one slot, and evicted slots re-warm from
    live ``SimData`` poses on re-admission without caching stale images.
    """

    def __init__(self, *, keys, capacity: int, factory) -> None:
        """Initialize an LRU renderer pool over per-environment ``RenderKey`` signatures.

        Args:
            keys: Sequence of ``num_envs`` hashable ``RenderKey`` values grouping compatible worlds.
            capacity: Maximum number of simultaneously resident slots (``>= 1``).
            factory: Callable ``(key, env_rows) -> RenderSlot`` constructing a slot on cache miss.

        Raises:
            ValueError: If ``capacity`` is not a positive integer.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("renderer capacity must be a positive integer")
        self.keys = tuple(keys)
        self.capacity = capacity
        self.factory = factory
        self.groups: dict[Any, list[int]] = {}
        for env, key in enumerate(self.keys):
            self.groups.setdefault(key, []).append(env)
        self.resident: OrderedDict[Any, Any] = OrderedDict()
        self._env_id_set: frozenset[int] = frozenset(range(len(self.keys)))
        self.config: Any = None
        self.warmup_frames: int = 0
        self.created = 0
        self.evicted = 0
        self.hits = 0

    def prepare(self, *, config: Any = None) -> None:
        """Save the render settings used when admitting a new resident slot."""
        self.config = config
        self.warmup_frames = int(getattr(config, "warmup_frames", 0)) if config is not None else 0

    def warmup(self, count: int) -> None:
        """Set the warmup frame count applied to slots as they become resident."""
        if count < 0:
            raise ValueError("warmup frame count must be non-negative")
        self.warmup_frames = int(count)

    def _admit(self, env_id: int) -> Any:
        """Return a warm resident slot for ``env_id``, admitting on a cache miss."""
        if isinstance(env_id, bool) or not isinstance(env_id, int) or env_id not in self._env_id_set:
            raise ValueError(f"ENV {env_id} is outside render cache range [0, {len(self.keys)})")
        key = self.keys[env_id]
        if key in self.resident:
            self.hits += 1
            self.resident.move_to_end(key)
            return self.resident[key]
        if len(self.resident) == self.capacity:
            _, oldest = self.resident.popitem(last=False)
            oldest.close()
            self.evicted += 1
        rows = tuple(self.groups[key])
        slot = self.factory(key, rows)
        try:
            slot.prepare(config=self.config)
            slot.warmup(self.warmup_frames)
        except BaseException:
            slot.close()
            raise
        self.resident[key] = slot
        self.created += 1
        return slot

    def capture(self, *, env_id: int, camera: str) -> Any:
        """Capture one camera RGB frame, admitting the asset composition on a cache miss."""
        slot = self._admit(env_id)
        try:
            return slot.capture(env_id=env_id, camera=camera)
        except BaseException:
            key = self.keys[env_id]
            if self.resident.get(key) is slot:
                self.resident.pop(key, None)
            slot.close()
            raise

    def capture_outputs(self, *, env_id: int, camera: str) -> dict[str, Any]:
        """Capture all configured camera outputs, admitting the asset composition on a miss."""
        slot = self._admit(env_id)
        try:
            return slot.capture_outputs(env_id=env_id, camera=camera)
        except BaseException:
            key = self.keys[env_id]
            if self.resident.get(key) is slot:
                self.resident.pop(key, None)
            slot.close()
            raise

    def close(self) -> None:
        """Release resident slots and the scene template factory."""
        for slot in self.resident.values():
            slot.close()
        self.resident.clear()
        self.factory = None
