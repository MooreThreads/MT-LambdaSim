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

"""Per-viewport render task, camera source, and render-mode lifecycle for v0.7."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol
import weakref

from lambdasim.scene.scene import ViewportCameraPose

from ..ui.viewport_renderer import ViewportCamera, ViewportRenderSnapshot
from .viewport import SceneViewport
from .viewport_adapter import GeoDomainViewportAdapter
from .viewport_render_data import ViewportRenderDataBinding, ViewportRenderDataSource
from .viewport_render_session import (
    RenderSessionLease,
    RenderSessionRegistry,
    ViewportRenderMode,
)

ViewportViewKind = Literal["free", "scene_camera"]
RenderModeChangedCallback = Callable[[ViewportRenderMode], None]


@dataclass(frozen=True, slots=True)
class ViewportViewSource:
    """Free camera or Scene camera entry shown in the viewport View Select menu."""

    kind: ViewportViewKind
    camera_path: str | None
    display_name: str = field(compare=False)

    def __post_init__(self) -> None:
        if self.kind == "free":
            if self.camera_path is not None:
                raise ValueError("Free view source camera_path must be None")
            if self.display_name != "Free":
                raise ValueError("Free view source display_name must be 'Free'")
            return
        if self.kind != "scene_camera":
            raise ValueError(f"unsupported view source kind: {self.kind!r}")
        if not isinstance(self.camera_path, str) or not self.camera_path:
            raise ValueError("Scene Camera camera_path must be non-empty")
        if not isinstance(self.display_name, str) or not self.display_name:
            raise ValueError("Scene Camera display_name must be non-empty")

    @classmethod
    def free(cls) -> "ViewportViewSource":
        return cls("free", None, "Free")

    @classmethod
    def scene_camera(
        cls,
        camera_path: str,
        display_name: str,
    ) -> "ViewportViewSource":
        return cls("scene_camera", camera_path, display_name)


class ViewportRenderTarget(Protocol):
    def request_repaint(self) -> None:
        ...

    def backend_resource_scope(
        self,
        mode: ViewportRenderMode,
    ) -> str | None:
        ...


class _GeoDomainSnapshotProvider:
    """Adapt a standalone GeoDomain render source for SceneViewport."""

    def build_snapshot(
        self,
        *,
        camera: ViewportCamera,
        resolution: tuple[int, int],
        source: ViewportRenderDataSource,
        display_purposes: tuple[str, ...],
    ) -> ViewportRenderSnapshot:
        del camera, resolution
        return GeoDomainViewportAdapter.build_snapshot(
            source.payload,
            object_name=source.source_id,
            display_purposes=display_purposes,
            source_revision=source.source_revision,
        )


class ViewportRenderTask:
    """Manage one viewport's data source, active camera, render mode, and session."""

    def __init__(
        self,
        task_id: str,
        viewport: SceneViewport,
        render_data: ViewportRenderDataBinding,
        render_mode: ViewportRenderMode,
        session_registry: RenderSessionRegistry,
    ) -> None:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be non-empty")
        if not isinstance(viewport, SceneViewport):
            raise TypeError("viewport must be a SceneViewport")
        if not isinstance(render_data, ViewportRenderDataBinding):
            raise TypeError("render_data must be a ViewportRenderDataBinding")
        if not isinstance(session_registry, RenderSessionRegistry):
            raise TypeError("session_registry must be a RenderSessionRegistry")
        self._task_id = task_id
        self._viewport = viewport
        self._render_data = render_data
        self._session_registry = session_registry
        self._view_source = ViewportViewSource.free()
        self._resolved_camera: ViewportCamera | None = None
        self._render_mode: ViewportRenderMode = render_mode
        self._render_size = (1, 1)
        self._render_session: RenderSessionLease | None = None
        self._render_target_ref: weakref.ReferenceType[object] | None = None
        self._last_prepared_frame_token: int | None = None
        self._render_mode_callbacks: list[RenderModeChangedCallback] = []
        self._closed = False
        if render_data.source.source_kind == "geo_domain":
            viewport.set_snapshot_provider(_GeoDomainSnapshotProvider())
        if render_mode not in self.available_render_modes:
            raise ValueError(f"unsupported render mode for current viewport: {render_mode!r}")
        viewport.set_render_backend("opengl" if render_mode == "opengl" else "delegate")

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def viewport(self) -> SceneViewport:
        return self._viewport

    @property
    def render_data(self) -> ViewportRenderDataBinding:
        return self._render_data

    @property
    def available_view_sources(self) -> tuple[ViewportViewSource, ...]:
        source = self._render_data.source
        if source.source_kind != "scene":
            return (ViewportViewSource.free(),)
        return (ViewportViewSource.free(),) + tuple(
            ViewportViewSource.scene_camera(info.camera_path, info.display_name)
            for info in source.payload.list_viewport_cameras()
        )

    @property
    def view_source(self) -> ViewportViewSource:
        return self._view_source

    def set_view_source(self, source: ViewportViewSource) -> None:
        self._require_open()
        if not isinstance(source, ViewportViewSource):
            raise TypeError("source must be a ViewportViewSource")
        canonical = next(
            (candidate for candidate in self.available_view_sources if candidate == source),
            None,
        )
        if canonical is None:
            raise ValueError("source does not belong to the current RenderDataSource")
        self._view_source = canonical
        if canonical.kind == "scene_camera":
            self._resolve_scene_camera()
        else:
            self._resolved_camera = None
        self._last_prepared_frame_token = None

    @property
    def active_camera(self) -> ViewportCamera:
        if self._view_source.kind == "free":
            return self._viewport.camera
        if self._resolved_camera is None:
            raise RuntimeError("Scene Camera has not been resolved via prepare_frame()")
        return self._resolved_camera

    @property
    def available_render_modes(self) -> tuple[ViewportRenderMode, ...]:
        if self._viewport.render_callback_registered:
            return ("opengl", "lambda_render")
        return ("opengl",)

    @property
    def render_mode(self) -> ViewportRenderMode:
        return self._render_mode

    def set_render_mode(self, mode: ViewportRenderMode) -> None:
        """Switch render mode and notify subscribed widgets immediately (Fix-4)."""
        self._require_open()
        if mode not in self.available_render_modes:
            raise ValueError(f"unsupported render mode for current viewport: {mode!r}")
        if mode == self._render_mode:
            return
        self._release_session()
        self._render_mode = mode
        self._viewport.set_render_backend("opengl" if mode == "opengl" else "delegate")
        for callback in tuple(self._render_mode_callbacks):
            callback(mode)
        self.request_repaint()

    def subscribe_render_mode_changed(
        self,
        callback: RenderModeChangedCallback,
    ) -> None:
        self._require_open()
        if not callable(callback):
            raise TypeError("render mode callback must be callable")
        if callback in self._render_mode_callbacks:
            raise ValueError("render mode callback is already subscribed")
        self._render_mode_callbacks.append(callback)

    def unsubscribe_render_mode_changed(
        self,
        callback: RenderModeChangedCallback,
    ) -> None:
        if self._closed:
            return
        try:
            self._render_mode_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("render mode callback is not subscribed") from exc

    @property
    def render_size(self) -> tuple[int, int]:
        return self._render_size

    def set_render_size(self, width: int, height: int) -> None:
        self._require_open()
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            raise ValueError("render size must contain positive integers")
        self._render_size = (width, height)

    @property
    def render_session(self) -> RenderSessionLease | None:
        return self._render_session

    def prepare_frame(self, frame_token: int) -> None:
        self._require_open()
        if isinstance(frame_token, bool) or not isinstance(frame_token, int):
            raise TypeError("frame_token must be an integer")
        previous = self._last_prepared_frame_token
        if previous is not None and frame_token < previous:
            raise ValueError("frame_token cannot move backwards")
        if previous == frame_token:
            return
        if self._view_source.kind == "scene_camera":
            self._resolve_scene_camera()
        else:
            self._resolved_camera = None
        if self._render_data.source.source_kind == "geo_domain":
            self._viewport._sync_snapshot_provider(
                self._render_data.source,
                camera=self.active_camera,
                resolution=self._render_size,
            )
        self._last_prepared_frame_token = frame_token

    def set_render_data(self, binding: ViewportRenderDataBinding) -> None:
        self._rebind_scene_source(binding)

    def _rebind_scene_source(self, binding: ViewportRenderDataBinding) -> None:
        self._require_open()
        if not isinstance(binding, ViewportRenderDataBinding):
            raise TypeError("binding must be a ViewportRenderDataBinding")
        self._release_session()
        self._render_data = binding
        if binding.source.source_kind == "geo_domain":
            self._viewport.set_snapshot_provider(_GeoDomainSnapshotProvider())
        else:
            self._viewport.set_snapshot_provider(None)
        self._view_source = ViewportViewSource.free()
        self._resolved_camera = None
        self._last_prepared_frame_token = None

    def request_repaint(self) -> None:
        target = self._render_target()
        if target is not None:
            target.request_repaint()

    def attach_render_target(self, target: ViewportRenderTarget) -> None:
        self._require_open()
        if not callable(getattr(target, "request_repaint", None)) or not callable(
            getattr(target, "backend_resource_scope", None),
        ):
            raise TypeError("target must implement ViewportRenderTarget")
        current = self._render_target()
        if current is not None and current is not target:
            raise RuntimeError("ViewportRenderTask already has another RenderTarget")
        self._render_target_ref = weakref.ref(target)

    def detach_render_target(self, target: ViewportRenderTarget) -> None:
        current = self._render_target()
        if current is None:
            return
        if current is not target:
            raise ValueError("target is not the current RenderTarget")
        self._render_target_ref = None
        self._release_session()

    def _set_resolved_camera(self, descriptor: ViewportCameraPose) -> None:
        if not isinstance(descriptor, ViewportCameraPose):
            raise TypeError("descriptor must be a ViewportCameraPose")
        self._resolved_camera = ViewportCamera(
            position=descriptor.position,
            target=descriptor.target,
            up=descriptor.up,
            fov_y_degrees=descriptor.fov_y_degrees,
            near=descriptor.near,
            far=descriptor.far,
        )

    def _resolve_scene_camera(self) -> None:
        camera_path = self._view_source.camera_path
        if camera_path is None:
            raise RuntimeError("Scene Camera view source is missing camera_path")
        descriptor = self._render_data.source.payload.get_viewport_camera(
            camera_path,
            env_index=0,
        )
        self._set_resolved_camera(descriptor)

    def render_in_context(self) -> None:
        self._require_open()
        target = self._render_target()
        if target is None:
            raise RuntimeError("render_in_context() requires an attached RenderTarget")
        scope = target.backend_resource_scope(self._render_mode)
        if scope is None:
            raise RuntimeError("RenderTarget has no backend resource scope")
        if self._view_source.kind == "scene_camera":
            self._resolve_scene_camera()
        current = self._render_session
        if current is not None:
            key = current.key
            source = self._render_data.source
            expected_viewport_id = (
                None if self._render_data.share_mode == "shared" else self._task_id
            )
            if (
                key.source_id == source.source_id
                and key.source_revision == source.source_revision
                and key.backend == self._render_mode
                and key.backend_resource_scope == scope
                and key.viewport_id == expected_viewport_id
            ):
                return
            self._release_session()
        self._render_session = self._session_registry.acquire(
            self._render_data,
            backend=self._render_mode,
            viewport_id=self._task_id,
            backend_resource_scope=scope,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._release_session()
        self._render_target_ref = None
        self._render_mode_callbacks.clear()
        self._closed = True

    def _render_target(self) -> ViewportRenderTarget | None:
        if self._render_target_ref is None:
            return None
        return self._render_target_ref()  # type: ignore[return-value]

    def _release_session(self) -> None:
        lease, self._render_session = self._render_session, None
        if lease is not None:
            lease.release()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("ViewportRenderTask is closed")


__all__ = [
    "RenderModeChangedCallback",
    "ViewportRenderTarget",
    "ViewportRenderTask",
    "ViewportViewKind",
    "ViewportViewSource",
]
