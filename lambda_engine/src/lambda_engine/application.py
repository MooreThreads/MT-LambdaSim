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

"""Single host entry point for LambdaEngine v0.7 composing QApplication and MainWindow."""

from __future__ import annotations

from collections.abc import Callable
import math
import sys
from typing import Any

from PySide6.QtWidgets import QApplication

from lambdasim.scene.scene import Scene

from .log_service import LogService
from .ui.qt_file_dialog import QtFileDialogProvider
from .ui.theme import apply_dark_theme
from .ui.top_menu import TopMenuBar
from .ui.ui_scale import DEFAULT_UI_SCALE
from .editor.asset_library import AssetLibrary
from .editor.asset_manager import AssetManager
from .editor.file_menu import FileMenuController
from .editor.light_menu import LightMenuController
from .editor.main_window import MainWindow
from .render_delegate import LambdaRenderViewportDelegate
from .system_module import SystemModule
from .viewport_manager import ViewportManager

_DEFAULT_VIEWPORT_ID = "viewport"


class LambdaApplication:
    """Compose QApplication, SystemModule, and hidden MainWindow without QApplication subclassing."""

    def __init__(
        self,
        *,
        qt_app: QApplication,
        system_module: SystemModule,
        main_window: MainWindow,
        light_menu_controller: LightMenuController | None = None,
    ) -> None:
        if not isinstance(qt_app, QApplication):
            raise TypeError("qt_app must be a QApplication")
        if not isinstance(system_module, SystemModule):
            raise TypeError("system_module must be a SystemModule")
        if not isinstance(main_window, MainWindow):
            raise TypeError("main_window must be a MainWindow")
        if light_menu_controller is not None and not isinstance(
            light_menu_controller,
            LightMenuController,
        ):
            raise TypeError("light_menu_controller must be a LightMenuController or None")
        self._qt_app = qt_app
        self._system_module = system_module
        self._main_window = main_window
        self._light_menu_controller = light_menu_controller

    @property
    def qt_app(self) -> QApplication:
        return self._qt_app

    @property
    def system_module(self) -> SystemModule:
        return self._system_module

    @property
    def main_window(self) -> MainWindow:
        return self._main_window

    def exec(self) -> int:
        """Show MainWindow if hidden, then enter the Qt event loop."""
        if not self._main_window.isVisible():
            self._main_window.show()
        return int(self._qt_app.exec())


def _ensure_system_module(qt_app: QApplication) -> SystemModule:
    try:
        system = SystemModule.instance()
    except RuntimeError:
        system = SystemModule.initialize(
            viewport_manager=ViewportManager.get_instance(),
            top_menu_bar=TopMenuBar(),
            asset_manager=AssetManager(asset_library=AssetLibrary()),
            log_service=LogService(),
        )
    if not getattr(qt_app, "_lambda_v07_shutdown_connected", False):
        qt_app.aboutToQuit.connect(SystemModule.shutdown)
        qt_app._lambda_v07_shutdown_connected = True  # type: ignore[attr-defined]
    return system


def attach_render_delegate(
    application: LambdaApplication,
    delegate: LambdaRenderViewportDelegate | None = None,
    *,
    viewport_id: str | None = None,
    name: str = "Lambda Render",
    activate: bool = False,
    device: str = "vulkan:0",
    backend: str | Callable[[], Any] = "ektro",
    env_index: int = 0,
    spp: int = 4,
    max_bounce: int = 4,
    enable_denoising: bool = False,
    enable_taa: bool = False,
) -> LambdaRenderViewportDelegate:
    """Attach a v0.7 LambdaRenderViewportDelegate to a managed viewport and bind shutdown cleanup."""
    if not isinstance(application, LambdaApplication):
        raise TypeError("application must be a LambdaApplication")
    if type(activate) is not bool:
        raise TypeError("activate must be a bool")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    if viewport_id is not None and (not isinstance(viewport_id, str) or not viewport_id.strip()):
        raise ValueError("viewport_id must be a non-empty string or None")

    if delegate is None:
        resolved_delegate = LambdaRenderViewportDelegate(
            device=device,
            backend=backend,
            env_index=env_index,
            spp=spp,
            max_bounce=max_bounce,
            enable_denoising=enable_denoising,
            enable_taa=enable_taa,
        )
    elif isinstance(delegate, LambdaRenderViewportDelegate):
        resolved_delegate = delegate
    else:
        raise TypeError("delegate must be a LambdaRenderViewportDelegate or None")

    target_id = application.system_module.primary_viewport_id if viewport_id is None else viewport_id
    if target_id is None:
        raise RuntimeError("no primary viewport is registered on SystemModule")
    vp = ViewportManager.get_instance().get_viewport(target_id)
    vp.viewport.add_render_callback(resolved_delegate, name=name)
    if activate:
        vp.task.set_render_mode("lambda_render")
    else:
        vp.viewport.set_render_backend("opengl")
    application.qt_app.aboutToQuit.connect(resolved_delegate.close)
    return resolved_delegate


def create_application(
    scene: Scene | None = None,
    *,
    argv: list[str] | None = None,
    ui_scale: float = DEFAULT_UI_SCALE,
    render_delegate: LambdaRenderViewportDelegate | None = None,
    render_delegate_name: str = "Lambda Render",
    activate_render_delegate: bool = False,
) -> LambdaApplication:
    """Create or attach the v0.7 LambdaApplication with a hidden MainWindow and default 'viewport'."""
    if scene is not None and not isinstance(scene, Scene):
        raise TypeError("scene must be a lambdasim Scene or None")
    if render_delegate is not None and not isinstance(render_delegate, LambdaRenderViewportDelegate):
        raise TypeError("render_delegate must be a LambdaRenderViewportDelegate or None")
    if not isinstance(render_delegate_name, str) or not render_delegate_name.strip():
        raise ValueError("render_delegate_name must be a non-empty string")
    if type(activate_render_delegate) is not bool:
        raise TypeError("activate_render_delegate must be a bool")
    if render_delegate is None and activate_render_delegate:
        raise ValueError("activate_render_delegate requires render_delegate")
    if (
        isinstance(ui_scale, bool)
        or not isinstance(ui_scale, (int, float))
        or not math.isfinite(float(ui_scale))
        or float(ui_scale) <= 0.0
    ):
        raise ValueError("ui_scale must be a positive finite number")

    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        qt_app = existing
    elif existing is not None:
        raise TypeError("existing Qt application instance is not a QApplication")
    else:
        qt_app = QApplication(list(sys.argv if argv is None else argv))
    apply_dark_theme(qt_app)

    system_module = _ensure_system_module(qt_app)
    manager = ViewportManager.get_instance()
    if manager.has_viewport(_DEFAULT_VIEWPORT_ID):
        vp = manager.get_viewport(_DEFAULT_VIEWPORT_ID)
    else:
        vp = manager.create_viewport(viewport_id=_DEFAULT_VIEWPORT_ID)
    system_module.set_primary_viewport(_DEFAULT_VIEWPORT_ID)

    if scene is not None:
        vp.viewport.set_scene(scene)
        vp.viewport.frame_scene()

    main_window = MainWindow(
        viewport_id=_DEFAULT_VIEWPORT_ID,
        ui_scale=float(ui_scale),
    )
    FileMenuController(
        system_module,
        QtFileDialogProvider(main_window),
    ).install()
    light_menu_controller = LightMenuController(
        system_module,
        on_create_light=main_window.editor_layout.create_light,
    )
    light_menu_controller.install()

    app = LambdaApplication(
        qt_app=qt_app,
        system_module=system_module,
        main_window=main_window,
        light_menu_controller=light_menu_controller,
    )
    if render_delegate is not None:
        attach_render_delegate(
            app,
            render_delegate,
            name=render_delegate_name,
            activate=activate_render_delegate,
        )
    return app


__all__ = [
    "LambdaApplication",
    "attach_render_delegate",
    "create_application",
]
