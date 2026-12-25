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

"""Process-level ViewportManager and ViewportInstance lifecycle for LambdaEngine v0.7."""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import TYPE_CHECKING
from uuid import uuid4

import shiboken6
from PySide6.QtWidgets import QWidget

from lambdasim.scene.scene import Scene

from .log_service import LogService
from .ui.viewport_renderer import RenderCallback
from .editor.scene_viewport_controller import SceneViewportController
from .editor.viewport import SceneViewport
from .editor.viewport_render_data import (
    ViewportRenderDataBinding,
    ViewportRenderDataSource,
)
from .editor.viewport_render_session import (
    RenderSessionKey,
    RenderSessionRegistry,
    ViewportRenderMode,
)
from .editor.viewport_render_task import ViewportRenderTask

if TYPE_CHECKING:
    from .editor.qt_viewport import QtViewportWidget

_VIEWPORT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class ViewportInstance:
    """Lifecycle handle for one managed v0.7 viewport."""

    def __init__(
        self,
        *,
        viewport_id: str,
        viewport: SceneViewport,
        controller: SceneViewportController,
        scene: Scene | None,
        content_kind: str,
        render_data: ViewportRenderDataBinding,
        task: ViewportRenderTask,
    ) -> None:
        self._viewport_id = viewport_id
        self._viewport = viewport
        self._controller = controller
        self._scene = scene
        self._content_kind = content_kind
        self._render_data = render_data
        self._task = task
        self._qt_widget: QtViewportWidget | None = None
        self._closed = False

    @property
    def viewport_id(self) -> str:
        return self._viewport_id

    @property
    def viewport(self) -> SceneViewport:
        return self._viewport

    @property
    def controller(self) -> SceneViewportController:
        return self._controller

    @property
    def scene(self) -> Scene | None:
        return self._scene

    @property
    def render_mode(self) -> ViewportRenderMode:
        return self._task.render_mode

    @property
    def content_kind(self) -> str:
        return self._content_kind

    @property
    def render_data(self) -> ViewportRenderDataBinding:
        return self._render_data

    @property
    def render_session_key(self) -> RenderSessionKey | None:
        lease = self._task.render_session
        return None if lease is None else lease.key

    @property
    def task(self) -> ViewportRenderTask:
        return self._task

    @property
    def render_callback(self) -> RenderCallback | None:
        """Dynamically query the active render callback on SceneViewport (Fix-3)."""
        return self._viewport.active_render_callback

    @property
    def qt_widget(self) -> QtViewportWidget | None:
        return self._qt_widget

    @property
    def closed(self) -> bool:
        return self._closed


class ViewportManager:
    """Process-wide registry for creating, querying, and closing v0.7 viewports."""

    _instance: ViewportManager | None = None
    _constructing = False

    def __new__(cls) -> ViewportManager:
        if not cls._constructing:
            raise RuntimeError(
                "ViewportManager must be obtained via ViewportManager.get_instance()",
            )
        return super().__new__(cls)

    def __init__(self) -> None:
        self._instances: dict[str, ViewportInstance] = {}
        self._next_generated_id = 1
        self._session_registry = RenderSessionRegistry()
        self._viewport_scenes: dict[str, Scene | None] = {}
        self._scene_changed_calls: dict[str, Callable[[Scene | None], None]] = {}

    @classmethod
    def get_instance(cls) -> ViewportManager:
        if cls._instance is None:
            cls._constructing = True
            try:
                cls._instance = cls()
            finally:
                cls._constructing = False
        return cls._instance

    def create_viewport(
        self,
        *,
        viewport_id: str | None = None,
        scene: Scene | None = None,
        render_mode: ViewportRenderMode = "opengl",
        content_kind: str = "scene",
        render_callback: RenderCallback | None = None,
        render_data: ViewportRenderDataBinding | None = None,
    ) -> ViewportInstance:
        resolved_id = self._resolve_viewport_id(viewport_id)
        self._purge_deleted_qt_widget(resolved_id)
        if resolved_id in self._instances:
            raise ValueError(f"viewport_id already exists: {resolved_id}")
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("scene must be a lambdasim Scene or None")
        if render_data is not None and not isinstance(
            render_data,
            ViewportRenderDataBinding,
        ):
            raise TypeError("render_data must be a ViewportRenderDataBinding or None")
        if scene is not None and render_data is not None:
            raise ValueError("scene and render_data cannot both be provided")
        if not isinstance(content_kind, str) or not content_kind.strip():
            raise ValueError("content_kind must be non-empty")
        if render_mode not in {"opengl", "lambda_render"}:
            raise ValueError(f"unsupported render_mode: {render_mode!r}")
        if render_mode == "lambda_render" and render_callback is None:
            raise ValueError("lambda_render mode requires a render_callback")

        viewport_scene, binding = self._resolve_render_data(resolved_id, scene, render_data)
        viewport = SceneViewport(viewport_scene)
        if render_callback is not None:
            viewport.add_render_callback(render_callback, name="Lambda Render")
        controller = SceneViewportController(viewport)
        task = ViewportRenderTask(
            resolved_id,
            viewport,
            binding,
            render_mode,
            self._session_registry,
        )
        instance = ViewportInstance(
            viewport_id=resolved_id,
            viewport=viewport,
            controller=controller,
            scene=viewport_scene,
            content_kind=content_kind,
            render_data=binding,
            task=task,
        )
        self._instances[resolved_id] = instance
        scene_changed = lambda next_scene: self._bind_viewport_scene(resolved_id, next_scene)
        self._scene_changed_calls[resolved_id] = scene_changed
        viewport.subscribe_scene_changed(scene_changed)
        self._viewport_scenes[resolved_id] = viewport_scene
        return instance

    def _bind_viewport_scene(
        self,
        viewport_id: str,
        scene: Scene | None,
    ) -> None:
        if viewport_id not in self._instances:
            self._viewport_scenes.pop(viewport_id, None)
            return
        instance = self._instances[viewport_id]
        previous = self._viewport_scenes.get(viewport_id)
        if previous is scene:
            return
        self._viewport_scenes[viewport_id] = scene
        if scene is None:
            _, empty_binding = self._resolve_render_data(viewport_id, None, None)
            source = empty_binding.source
        else:
            source = ViewportRenderDataSource.from_scene(
                f"scene_{id(scene):x}",
                scene,
                source_revision=0,
            )
        binding = ViewportRenderDataBinding(
            source,
            share_mode=instance.render_data.share_mode,
        )
        instance.task._rebind_scene_source(binding)
        instance._scene = scene
        instance._render_data = binding
        instance.task.request_repaint()

    def get_viewport(self, viewport_id: str) -> ViewportInstance:
        self._purge_deleted_qt_widget(viewport_id)
        try:
            return self._instances[viewport_id]
        except KeyError as exc:
            raise KeyError(f"viewport_id not found: {viewport_id}") from exc

    def has_viewport(self, viewport_id: str) -> bool:
        self._purge_deleted_qt_widget(viewport_id)
        return viewport_id in self._instances

    @property
    def viewport_count(self) -> int:
        return len(self._instances)

    @property
    def viewport_ids(self) -> tuple[str, ...]:
        return tuple(self._instances)

    def render_tasks_snapshot(self) -> tuple[ViewportRenderTask, ...]:
        return tuple(instance.task for instance in self._instances.values())

    def prepare_frame(self, frame_token: int) -> None:
        for task in self.render_tasks_snapshot():
            task.prepare_frame(frame_token)
            task.request_repaint()

    def create_qt_widget(
        self,
        viewport_id: str,
        *,
        controller: SceneViewportController | None = None,
        log_service: LogService | None = None,
        parent: QWidget | None = None,
    ) -> QtViewportWidget:
        from .editor.qt_viewport import QtViewportWidget

        instance = self.get_viewport(viewport_id)
        if instance.closed:
            raise RuntimeError("ViewportInstance is closed")
        if instance._qt_widget is not None and shiboken6.isValid(instance._qt_widget):
            return instance._qt_widget
        active_controller = instance.controller if controller is None else controller
        widget = QtViewportWidget(
            task=instance.task,
            controller=active_controller,
            log_service=log_service,
            close_handler=lambda: self._on_qt_widget_closed(viewport_id),
            parent=parent,
        )
        widget.destroyed.connect(lambda: self._on_qt_widget_destroyed(viewport_id))
        instance._qt_widget = widget
        instance.task.attach_render_target(widget)
        return widget

    def close_viewport(self, viewport_id: str) -> None:
        instance = self._instances.pop(viewport_id, None)
        if instance is None:
            return
        widget, instance._qt_widget = instance._qt_widget, None
        if widget is not None:
            instance.task.detach_render_target(widget)
            if shiboken6.isValid(widget):
                widget.close()
        self._finish_close(instance)

    def close_all(self) -> None:
        for viewport_id in tuple(self._instances):
            self.close_viewport(viewport_id)

    def _on_qt_widget_closed(self, viewport_id: str) -> None:
        instance = self._instances.pop(viewport_id, None)
        if instance is None:
            return
        widget, instance._qt_widget = instance._qt_widget, None
        if widget is not None:
            instance.task.detach_render_target(widget)
        self._finish_close(instance)

    def _on_qt_widget_destroyed(self, viewport_id: str) -> None:
        instance = self._instances.pop(viewport_id, None)
        if instance is None:
            return
        instance._qt_widget = None
        self._finish_close(instance)

    def _purge_deleted_qt_widget(self, viewport_id: str) -> None:
        instance = self._instances.get(viewport_id)
        if instance is None or instance._qt_widget is None:
            return
        if shiboken6.isValid(instance._qt_widget):
            return
        self._instances.pop(viewport_id)
        instance._qt_widget = None
        self._finish_close(instance)

    def _finish_close(self, instance: ViewportInstance) -> None:
        callback = self._scene_changed_calls.pop(instance.viewport_id, None)
        if callback is not None and not instance.viewport._closed:
            try:
                instance.viewport.unsubscribe_scene_changed(callback)
            except ValueError:
                pass
        self._viewport_scenes.pop(instance.viewport_id, None)
        instance.task.close()
        instance.controller.close()
        instance.viewport.close()
        instance._closed = True

    def _resolve_viewport_id(self, viewport_id: str | None) -> str:
        if viewport_id is None:
            while True:
                candidate = f"viewport_{self._next_generated_id}"
                self._next_generated_id += 1
                if candidate not in self._instances:
                    return candidate
        if not isinstance(viewport_id, str) or not _VIEWPORT_ID_PATTERN.fullmatch(viewport_id):
            raise ValueError("viewport_id must be a snake_case identifier")
        return viewport_id

    @staticmethod
    def _resolve_render_data(
        viewport_id: str,
        scene: Scene | None,
        render_data: ViewportRenderDataBinding | None,
    ) -> tuple[Scene | None, ViewportRenderDataBinding]:
        if render_data is not None:
            source = render_data.source
            if source.source_kind == "scene":
                if not isinstance(source.payload, Scene):
                    raise TypeError("scene source payload must be a lambdasim Scene")
                return source.payload, render_data
            return None, render_data
        source_id = f"{viewport_id}_{uuid4().hex}"
        if scene is not None:
            source = ViewportRenderDataSource.from_scene(source_id, scene, source_revision=0)
            return scene, ViewportRenderDataBinding(source, share_mode="shared")
        source = ViewportRenderDataSource(source_id, "custom", object(), 0)
        return None, ViewportRenderDataBinding(source, share_mode="isolated")


__all__ = [
    "ViewportInstance",
    "ViewportManager",
    "ViewportRenderMode",
]
