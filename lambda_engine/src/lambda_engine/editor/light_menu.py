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

"""Semantic Create -> Light top menu controller for the LambdaEngine v0.7 editor."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from lambdasim.entities.base import Entity
from lambdasim.scene.scene import Scene

from ..ui.top_menu import (
    MenuAction,
    MenuActionContext,
    MenuContribution,
    MenuItem,
    Submenu,
    TopMenu,
)
from ..system_module import SystemModule
from .light_gizmo import LIGHT_KIND_LABELS, LightKind

CREATE_OWNER_ID = "lambda_engine.core"
CREATE_MENU_ID = "create"
CREATE_LIGHT_SUBMENU_ID = "create.light"
CREATE_LIGHT_CONTRIBUTION_ID = "lambda_engine.core.create.light.actions"


def light_action_id(kind: LightKind) -> str:
    """Return the stable TopMenuBar action identifier for one light kind."""
    return f"create.light.{kind}"


class LightMenuController:
    """Register and execute v0.7 Create -> Light actions on TopMenuBar."""

    def __init__(
        self,
        system: SystemModule,
        *,
        on_create_light: Callable[[LightKind], Entity | None] | None = None,
    ) -> None:
        if not isinstance(system, SystemModule):
            raise TypeError("system must be a lambda_engine SystemModule")
        if on_create_light is not None and not callable(on_create_light):
            raise TypeError("on_create_light must be callable or None")
        self._system = system
        self._on_create_light = on_create_light
        self._installed = False
        self._subscribed_viewport_id: str | None = None

    def set_create_callback(
        self,
        callback: Callable[[LightKind], Entity | None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None")
        self._on_create_light = callback

    def can_create_light(self) -> bool:
        """Return True when the primary viewport holds an unfinalized Scene."""
        try:
            scene = self._system.scene
        except (RuntimeError, KeyError):
            return False
        return scene is not None and not bool(scene.finalized)

    def install(self) -> str:
        if self._installed:
            self.sync_enabled()
            return CREATE_LIGHT_CONTRIBUTION_ID

        menu_bar = self._system.top_menu_bar
        snapshot = menu_bar.snapshot()
        try:
            create_menu = snapshot.find_menu(CREATE_MENU_ID)
        except KeyError:
            menu_bar.register_menu(
                TopMenu(CREATE_MENU_ID, "Create", owner_id=CREATE_OWNER_ID),
            )
        else:
            if create_menu.owner_id != CREATE_OWNER_ID:
                raise PermissionError("Create menu is owned by another contribution")

        try:
            menu_bar.unregister_contribution(
                CREATE_LIGHT_CONTRIBUTION_ID,
                owner_id=CREATE_OWNER_ID,
            )
        except KeyError:
            pass

        enabled = self.can_create_light()
        entries = tuple(
            MenuItem.action(
                MenuAction(
                    light_action_id(kind),
                    label,
                    owner_id=CREATE_OWNER_ID,
                    command_id=light_action_id(kind),
                    handler=partial(self._handle_create_light, kind),
                    enabled=enabled,
                ),
            )
            for kind, label in LIGHT_KIND_LABELS
        )
        submenu = Submenu(
            CREATE_LIGHT_SUBMENU_ID,
            "Light",
            owner_id=CREATE_OWNER_ID,
            items=entries,
        )
        menu_bar.register_contribution(
            MenuContribution(
                CREATE_LIGHT_CONTRIBUTION_ID,
                CREATE_OWNER_ID,
                target_menu_id=CREATE_MENU_ID,
                entries=(MenuItem.submenu(submenu),),
            ),
        )
        self._installed = True
        self._subscribe_primary_viewport()
        self.sync_enabled()
        return CREATE_LIGHT_CONTRIBUTION_ID

    def uninstall(self) -> None:
        self._unsubscribe_primary_viewport()
        if not self._installed:
            return
        try:
            self._system.top_menu_bar.unregister_contribution(
                CREATE_LIGHT_CONTRIBUTION_ID,
                owner_id=CREATE_OWNER_ID,
            )
        except KeyError:
            pass
        self._installed = False

    def sync_enabled(self) -> None:
        """Synchronize Create -> Light action enabled state with current Scene lifecycle."""
        if not self._installed:
            return
        enabled = self.can_create_light()
        menu_bar = self._system.top_menu_bar
        for kind, _ in LIGHT_KIND_LABELS:
            try:
                menu_bar.update_action(light_action_id(kind), enabled=enabled)
            except KeyError:
                return

    def _subscribe_primary_viewport(self) -> None:
        self._unsubscribe_primary_viewport()
        viewport_id = self._system.primary_viewport_id
        if viewport_id is None:
            return
        try:
            instance = self._system.viewport_manager.get_viewport(viewport_id)
        except KeyError:
            return
        if instance.viewport._closed:
            return
        instance.viewport.subscribe_scene_changed(self._on_primary_scene_changed)
        self._subscribed_viewport_id = viewport_id

    def _unsubscribe_primary_viewport(self) -> None:
        viewport_id = self._subscribed_viewport_id
        self._subscribed_viewport_id = None
        if viewport_id is None:
            return
        try:
            instance = self._system.viewport_manager.get_viewport(viewport_id)
        except KeyError:
            return
        if instance.viewport._closed:
            return
        try:
            instance.viewport.unsubscribe_scene_changed(self._on_primary_scene_changed)
        except ValueError:
            pass

    def _on_primary_scene_changed(self, _scene: Scene | None) -> None:
        self.sync_enabled()

    def _handle_create_light(
        self,
        kind: LightKind,
        _context: MenuActionContext,
    ) -> Entity | None:
        self.sync_enabled()
        if not self.can_create_light():
            return None
        if self._on_create_light is None:
            return None
        return self._on_create_light(kind)


__all__ = [
    "CREATE_LIGHT_CONTRIBUTION_ID",
    "CREATE_LIGHT_SUBMENU_ID",
    "CREATE_MENU_ID",
    "CREATE_OWNER_ID",
    "LightMenuController",
    "light_action_id",
]
