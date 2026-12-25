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

"""Qt projection for the LambdaEngine semantic top menu model."""

from __future__ import annotations

from functools import partial

import shiboken6
from PySide6.QtCore import QObject
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import QMainWindow, QMenu, QMenuBar

from .top_menu import (
    MenuAction,
    MenuItem,
    MenuItemKind,
    MenuSnapshot,
    Submenu,
    TopMenu,
    TopMenuBar,
)


_MENU_BAR_STYLE_SHEET = (
    "QMenuBar { border-bottom: 1px solid #303030; padding: 0px; }"
    "QMenuBar::item { padding: 10px 8px; }"
)


def _menu_font_from_tab_pane_font(tab_pane_font: QFont) -> QFont:
    """Return the menu font required by the File-menu visual contract."""

    font = QFont(tab_pane_font)
    if font.pixelSize() > 0:
        font.setPixelSize(font.pixelSize() + 2)
    elif font.pointSizeF() > 0.0:
        font.setPointSizeF(font.pointSizeF() + 2.0)
    else:
        raise ValueError("tab_pane_font must have a pixel or point size")
    return font


class QtMenuBarProjection(QObject):
    """Project one semantic TopMenuBar into a QMainWindow menu bar."""

    def __init__(
        self,
        model: TopMenuBar,
        parent: QMainWindow,
        *,
        tab_pane_font: QFont | None = None,
    ) -> None:
        if not isinstance(model, TopMenuBar):
            raise TypeError("model must be a TopMenuBar")
        if not isinstance(parent, QMainWindow):
            raise TypeError("parent must be a QMainWindow")
        super().__init__(parent)
        self._model: TopMenuBar | None = model
        self._menu_bar = QMenuBar(parent)
        self._menu_bar.setStyleSheet(_MENU_BAR_STYLE_SHEET)
        self._menus: list[QMenu] = []
        self._closed = False
        self._menu_font = _menu_font_from_tab_pane_font(
            parent.font() if tab_pane_font is None else tab_pane_font,
        )
        self._menu_bar.setFont(self._menu_font)
        parent.setMenuBar(self._menu_bar)
        model.subscribe(self._on_model_changed)
        self._rebuild(model.snapshot())

    @property
    def menu_bar(self) -> QMenuBar:
        if self._closed:
            raise RuntimeError("QtMenuBarProjection is closed")
        return self._menu_bar

    def set_tab_pane_font(self, tab_pane_font: QFont) -> None:
        """Keep the menu font two points/pixels larger than tab titles."""

        if self._closed:
            raise RuntimeError("QtMenuBarProjection is closed")
        if not isinstance(tab_pane_font, QFont):
            raise TypeError("tab_pane_font must be QFont")
        self._menu_font = _menu_font_from_tab_pane_font(tab_pane_font)
        self._menu_bar.setFont(self._menu_font)
        for menu in self._menus:
            menu.setFont(self._menu_font)

    def close(self) -> None:
        if self._closed:
            return
        model = self._model
        if model is not None:
            model.unsubscribe(self._on_model_changed)
        self._model = None
        self._closed = True
        self._clear_menus()

    def _on_model_changed(self, snapshot: MenuSnapshot) -> None:
        if self._closed:
            return
        self._rebuild(snapshot)

    def _rebuild(self, snapshot: MenuSnapshot) -> None:
        self._clear_menus()
        for menu in snapshot.menus:
            qt_menu = self._menu_bar.addMenu(menu.title)
            qt_menu.setFont(self._menu_font)
            qt_menu.setEnabled(menu.enabled)
            qt_menu.menuAction().setVisible(menu.visible)
            self._menus.append(qt_menu)
            self._populate_menu(qt_menu, menu.items)

    def _populate_menu(
        self,
        qt_menu: QMenu,
        items: tuple[MenuItem, ...],
    ) -> None:
        for item in items:
            if item.kind is MenuItemKind.ACTION:
                action = item.action_node
                assert action is not None
                self._add_action(qt_menu, action)
                continue
            if item.kind is MenuItemKind.SEPARATOR:
                qt_menu.addSeparator()
                continue
            nested = item.submenu_node
            if nested is None:
                nested = item.top_menu_node
            assert isinstance(nested, (Submenu, TopMenu))
            nested_menu = qt_menu.addMenu(nested.title)
            nested_menu.setFont(self._menu_font)
            nested_menu.setEnabled(nested.enabled if isinstance(nested, TopMenu) else True)
            nested_menu.menuAction().setVisible(
                nested.visible if isinstance(nested, TopMenu) else True,
            )
            self._menus.append(nested_menu)
            self._populate_menu(nested_menu, nested.items)

    def _add_action(self, qt_menu: QMenu, action: MenuAction) -> QAction:
        qt_action = QAction(action.title, qt_menu)
        qt_action.setEnabled(action.enabled)
        qt_action.setVisible(action.visible)
        qt_action.setCheckable(action.checkable)
        qt_action.setChecked(action.checked)
        if action.shortcut is not None:
            qt_action.setShortcut(QKeySequence(action.shortcut))
        qt_action.triggered.connect(
            partial(self._dispatch_action, action.item_id),
        )
        qt_menu.addAction(qt_action)
        return qt_action

    def _dispatch_action(
        self,
        item_id: str,
        _checked: bool = False,
    ) -> object:
        model = self._model
        if model is None:
            raise RuntimeError("QtMenuBarProjection is closed")
        return model.dispatch(item_id)

    def _clear_menus(self) -> None:
        if shiboken6.isValid(self._menu_bar):
            self._menu_bar.clear()
        for menu in self._menus:
            if shiboken6.isValid(menu):
                menu.deleteLater()
        self._menus.clear()


__all__ = ["QtMenuBarProjection"]
