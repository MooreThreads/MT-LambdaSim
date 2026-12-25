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

"""Application-scoped SystemModule context for LambdaEngine v0.7."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from lambdasim.scene.scene import Scene

from .log_service import LogService
from .ui.render_parameters import RenderParameterRegistry
from .ui.top_menu import TopMenuBar
from .editor.asset_library import AssetLibrary, FavouriteRoot
from .editor.asset_manager import AssetManager
from .editor.viewport import SceneViewport
from .viewport_manager import ViewportManager


@dataclass(frozen=True, slots=True)
class DocumentState:
    """Identity of the active USD document bound to the v0.7 editor."""

    path: Path | None = None

    def __post_init__(self) -> None:
        if self.path is None:
            return
        if not isinstance(self.path, Path):
            raise TypeError("DocumentState.path must be a Path or None")
        object.__setattr__(self, "path", self.path.expanduser().resolve())


class SystemModule:
    """Single process-level context aggregating v0.7 editor services."""

    _instance: ClassVar[SystemModule | None] = None

    def __init__(
        self,
        *,
        viewport_manager: ViewportManager,
        top_menu_bar: TopMenuBar,
        asset_manager: AssetManager,
        render_parameters: RenderParameterRegistry,
        document_state: DocumentState,
        log_service: LogService,
    ) -> None:
        self._viewport_manager: ViewportManager | None = viewport_manager
        self._primary_viewport_id: str | None = None
        self._top_menu_bar: TopMenuBar | None = top_menu_bar
        self._asset_manager: AssetManager | None = asset_manager
        self._render_parameters: RenderParameterRegistry | None = render_parameters
        self._document_state: DocumentState | None = document_state
        self._log_service: LogService | None = log_service
        self._closed = False

    @classmethod
    def initialize(
        cls,
        *,
        viewport_manager: ViewportManager | None = None,
        top_menu_bar: TopMenuBar | None = None,
        asset_manager: AssetManager | None = None,
        render_parameters: RenderParameterRegistry | None = None,
        document_state: DocumentState | None = None,
        log_service: LogService | None = None,
    ) -> SystemModule:
        if cls._instance is not None and not cls._instance._closed:
            raise RuntimeError("SystemModule is already initialized")
        manager = (
            ViewportManager.get_instance()
            if viewport_manager is None
            else viewport_manager
        )
        if not isinstance(manager, ViewportManager):
            raise TypeError("viewport_manager must be a ViewportManager")
        menu_bar = TopMenuBar() if top_menu_bar is None else top_menu_bar
        if not isinstance(menu_bar, TopMenuBar):
            raise TypeError("top_menu_bar must be a TopMenuBar")
        assets = (
            AssetManager(asset_library=AssetLibrary())
            if asset_manager is None
            else asset_manager
        )
        if not isinstance(assets, AssetManager):
            raise TypeError("asset_manager must be an AssetManager")
        render_params = (
            RenderParameterRegistry()
            if render_parameters is None
            else render_parameters
        )
        if not isinstance(render_params, RenderParameterRegistry):
            raise TypeError("render_parameters must be a RenderParameterRegistry")
        doc_state = DocumentState(None) if document_state is None else document_state
        if not isinstance(doc_state, DocumentState):
            raise TypeError("document_state must be a DocumentState")
        logs = LogService() if log_service is None else log_service
        if not isinstance(logs, LogService):
            raise TypeError("log_service must be a LogService")
        instance = cls(
            viewport_manager=manager,
            top_menu_bar=menu_bar,
            asset_manager=assets,
            render_parameters=render_params,
            document_state=doc_state,
            log_service=logs,
        )
        cls._instance = instance
        return instance

    @classmethod
    def instance(cls) -> SystemModule:
        instance = cls._instance
        if instance is None or instance._closed:
            raise RuntimeError("SystemModule is not initialized")
        return instance

    @classmethod
    def shutdown(cls) -> None:
        instance = cls._instance
        if instance is None:
            return
        instance._close()
        cls._instance = None

    @property
    def viewport_manager(self) -> ViewportManager:
        self._require_open()
        assert self._viewport_manager is not None
        return self._viewport_manager

    @property
    def primary_viewport_id(self) -> str | None:
        self._require_open()
        return self._primary_viewport_id

    def set_primary_viewport(self, viewport_id: str) -> None:
        self._require_open()
        if not self.viewport_manager.has_viewport(viewport_id):
            raise KeyError(f"viewport_id not found: {viewport_id}")
        self._primary_viewport_id = viewport_id

    @property
    def viewport(self) -> SceneViewport:
        self._require_open()
        viewport_id = self._primary_viewport_id
        if viewport_id is None:
            raise RuntimeError("SystemModule primary viewport has not been set")
        return self.viewport_manager.get_viewport(viewport_id).viewport

    @property
    def scene(self) -> Scene | None:
        return self.viewport.scene

    @property
    def top_menu_bar(self) -> TopMenuBar:
        self._require_open()
        assert self._top_menu_bar is not None
        return self._top_menu_bar

    @property
    def asset_manager(self) -> AssetManager:
        self._require_open()
        assert self._asset_manager is not None
        return self._asset_manager

    @property
    def render_parameters(self) -> RenderParameterRegistry:
        self._require_open()
        assert self._render_parameters is not None
        return self._render_parameters

    @property
    def document_state(self) -> DocumentState:
        self._require_open()
        assert self._document_state is not None
        return self._document_state

    @property
    def log_service(self) -> LogService:
        self._require_open()
        assert self._log_service is not None
        return self._log_service

    def add_favourite_asset_path(
        self,
        path: str | Path,
        *,
        name: str | None = None,
    ) -> FavouriteRoot:
        return self.asset_manager.add_favourite_asset_path(path, name=name)

    def _replace_document_state(self, path: Path | None) -> None:
        self._require_open()
        if path is not None and not isinstance(path, Path):
            raise TypeError("path must be a Path or None")
        if path is not None and self.scene is None:
            raise ValueError("a document path requires a current Scene")
        self._document_state = DocumentState(path)

    def _close(self) -> None:
        from .editor.material_preview_renderer import MaterialPreviewRenderer

        if self._closed:
            return
        try:
            if self._viewport_manager is not None:
                self._viewport_manager.close_all()
            MaterialPreviewRenderer.shutdown()
            if self._render_parameters is not None:
                self._render_parameters._close()
        finally:
            self._closed = True
            self._primary_viewport_id = None
            self._viewport_manager = None
            self._top_menu_bar = None
            self._asset_manager = None
            self._document_state = None
            self._render_parameters = None
            if self._log_service is not None:
                self._log_service.close()
            self._log_service = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SystemModule has been shut down")


__all__ = [
    "DocumentState",
    "SystemModule",
]
