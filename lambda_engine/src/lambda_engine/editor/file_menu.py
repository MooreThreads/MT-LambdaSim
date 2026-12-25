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

"""Semantic File menu actions for the LambdaEngine v0.7 editor."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from lambdasim.scene.scene import Scene

from ..ui.top_menu import (
    MenuAction,
    MenuActionContext,
    MenuContribution,
    MenuItem,
    TopMenu,
)
from ..system_module import SystemModule

FILE_OWNER_ID = "lambda_engine.core"
FILE_MENU_ID = "file"
FILE_NEW_ID = "file.new"
FILE_OPEN_ID = "file.open"
FILE_SAVE_ID = "file.save"
FILE_SAVE_AS_ID = "file.save_as"
FILE_CONTRIBUTION_ID = "lambda_engine.core.file.actions"


@runtime_checkable
class FileDialogProvider(Protocol):
    """UI boundary used by File actions without importing Qt."""

    def choose_open_path(self) -> Path | None:
        ...

    def choose_save_path(
        self,
        *,
        suggested_path: Path | None,
    ) -> Path | None:
        ...

    def show_error(self, title: str, message: str) -> None:
        ...


class FileMenuController:
    """Register and execute v0.7 File -> New / Open / Save / Save As actions."""

    def __init__(
        self,
        system: SystemModule,
        dialogs: FileDialogProvider,
    ) -> None:
        if not isinstance(system, SystemModule):
            raise TypeError("system must be a lambda_engine SystemModule")
        if not isinstance(dialogs, FileDialogProvider):
            raise TypeError("dialogs must implement FileDialogProvider")
        self._system = system
        self._dialogs = dialogs
        self._installed = False

    def install(self) -> str:
        if self._installed:
            return FILE_CONTRIBUTION_ID

        menu_bar = self._system.top_menu_bar
        snapshot = menu_bar.snapshot()
        try:
            file_menu = snapshot.find_menu(FILE_MENU_ID)
        except KeyError:
            menu_bar.register_menu(
                TopMenu(FILE_MENU_ID, "File", owner_id=FILE_OWNER_ID),
            )
        else:
            if file_menu.owner_id != FILE_OWNER_ID:
                raise PermissionError("File menu is owned by another contribution")

        snapshot = menu_bar.snapshot()
        try:
            existing_action = snapshot.find_item(FILE_SAVE_ID).action_node
        except KeyError:
            existing_action = None
        if existing_action is not None:
            if existing_action.owner_id != FILE_OWNER_ID:
                raise PermissionError("File actions are owned by another contribution")
            self._installed = True
            return FILE_CONTRIBUTION_ID

        menu_bar.register_contribution(
            MenuContribution(
                FILE_CONTRIBUTION_ID,
                FILE_OWNER_ID,
                target_menu_id=FILE_MENU_ID,
                entries=(
                    MenuItem.action(self._new_action()),
                    MenuItem.action(self._open_action()),
                    MenuItem.action(self._save_action()),
                    MenuItem.action(self._save_as_action()),
                ),
            ),
        )
        self._installed = True
        return FILE_CONTRIBUTION_ID

    def _new_action(self) -> MenuAction:
        return MenuAction(
            FILE_NEW_ID,
            "New",
            owner_id=FILE_OWNER_ID,
            command_id=FILE_NEW_ID,
            handler=self._new,
            shortcut="Ctrl+N",
        )

    def _open_action(self) -> MenuAction:
        return MenuAction(
            FILE_OPEN_ID,
            "Open...",
            owner_id=FILE_OWNER_ID,
            command_id=FILE_OPEN_ID,
            handler=self._open,
            shortcut="Ctrl+O",
        )

    def _save_action(self) -> MenuAction:
        return MenuAction(
            FILE_SAVE_ID,
            "Save",
            owner_id=FILE_OWNER_ID,
            command_id=FILE_SAVE_ID,
            handler=self._save,
            shortcut="Ctrl+S",
        )

    def _save_as_action(self) -> MenuAction:
        return MenuAction(
            FILE_SAVE_AS_ID,
            "Save As...",
            owner_id=FILE_OWNER_ID,
            command_id=FILE_SAVE_AS_ID,
            handler=self._save_as,
            shortcut="Ctrl+Shift+S",
        )

    def _new(self, _context: MenuActionContext) -> None:
        try:
            viewport = self._system.viewport
            candidate = Scene()
            viewport.set_scene(candidate)
            viewport.frame_scene()
        except RuntimeError as error:
            self._dialogs.show_error("New", str(error))
            return
        self._system._replace_document_state(None)

    def _open(self, _context: MenuActionContext) -> Path | None:
        path = self._dialogs.choose_open_path()
        if path is None:
            return None
        resolved_path = Path(path).expanduser().resolve()
        try:
            candidate = Scene.load_usd(resolved_path, device="cpu")
            viewport = self._system.viewport
            viewport.set_scene(candidate)
            viewport.frame_scene()
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, NotImplementedError) as error:
            self._system.log_service.error(
                "file open failed",
                operation="file_open",
                context={"path": str(resolved_path)},
                exception=error,
            )
            self._dialogs.show_error("Open", str(error))
            return None
        self._system._replace_document_state(resolved_path)
        return resolved_path

    def _save(self, _context: MenuActionContext) -> Path | None:
        scene = self._current_scene("Save")
        if scene is None:
            return None
        path = self._system.document_state.path
        if path is None:
            path = self._dialogs.choose_save_path(suggested_path=None)
            if path is None:
                return None
        return self._save_scene(scene, path, title="Save")

    def _save_as(self, _context: MenuActionContext) -> Path | None:
        scene = self._current_scene("Save As")
        if scene is None:
            return None
        path = self._dialogs.choose_save_path(
            suggested_path=self._system.document_state.path,
        )
        if path is None:
            return None
        return self._save_scene(scene, path, title="Save As")

    def _current_scene(self, title: str) -> Scene | None:
        try:
            scene = self._system.scene
        except RuntimeError as error:
            self._dialogs.show_error(title, str(error))
            return None
        if scene is None:
            self._dialogs.show_error(title, "当前 primary viewport 没有 Scene")
            return None
        return scene

    def _save_scene(
        self,
        scene: Scene,
        path: Path,
        *,
        title: str,
    ) -> Path | None:
        resolved_path = Path(path).expanduser().resolve()
        try:
            manager = self._system.viewport_manager
            for viewport_id in manager.viewport_ids:
                instance = manager.get_viewport(viewport_id)
                if instance.viewport.scene is not scene:
                    continue
                instance.viewport.end_gizmo_drag()
                if instance.qt_widget is None:
                    continue
                focus = instance.qt_widget.window().focusWidget()
                if focus is not None:
                    focus.clearFocus()
            saved_path = scene.save_usd(resolved_path, overwrite=True)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, NotImplementedError) as error:
            self._system.log_service.error(
                "file save failed",
                operation="file_save",
                context={"path": str(resolved_path)},
                exception=error,
            )
            self._dialogs.show_error(title, str(error))
            return None
        self._system._replace_document_state(saved_path)
        return saved_path


__all__ = [
    "FILE_CONTRIBUTION_ID",
    "FILE_MENU_ID",
    "FILE_NEW_ID",
    "FILE_OPEN_ID",
    "FILE_OWNER_ID",
    "FILE_SAVE_AS_ID",
    "FILE_SAVE_ID",
    "FileDialogProvider",
    "FileMenuController",
]
