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

from __future__ import annotations

import os
from typing import TYPE_CHECKING

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

    from lambda_engine.editor.layout import EditorLayout
    from lambdasim.scene.scene import Scene


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture(autouse=True)
def isolate_viewport_manager() -> None:
    """隔离进程级 ViewportManager 的测试状态。"""

    import shiboken6
    from PySide6.QtGui import QOpenGLContext
    from PySide6.QtWidgets import QApplication

    from lambda_engine import ViewportManager

    manager = ViewportManager.get_instance()
    manager.close_all()
    application = QApplication.instance()
    existing_widgets = set() if application is None else set(application.topLevelWidgets())
    yield
    application = QApplication.instance()
    if application is not None:
        context = QOpenGLContext.currentContext()
        if context is not None:
            context.doneCurrent()
        for widget in set(application.topLevelWidgets()) - existing_widgets:
            if shiboken6.isValid(widget) and widget.isVisible():
                widget.close()
        for viewport_id in manager.viewport_ids:
            if not manager.has_viewport(viewport_id):
                continue
            widget = manager.get_viewport(viewport_id).qt_widget
            if widget is None or not shiboken6.isValid(widget):
                continue
            owner = widget.window()
            if shiboken6.isValid(owner):
                owner.close()
        application.processEvents()
    manager.close_all()
    if application is not None:
        application.processEvents()


@pytest.fixture
def managed_editor_layout():
    """创建只由 ViewportManager 拥有 Viewport 的 EditorLayout。"""

    from lambda_engine import ViewportManager
    from lambda_engine.editor.layout import EditorLayout

    def create(scene: Scene | None = None) -> EditorLayout:
        instance = ViewportManager.get_instance().create_viewport(scene=scene)
        return EditorLayout(viewport_id=instance.viewport_id)

    return create
