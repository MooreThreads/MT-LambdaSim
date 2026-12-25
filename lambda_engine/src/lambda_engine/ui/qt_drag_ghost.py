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

"""Event-driven in-window drag feedback for the Wayland path."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QWidget


class QtDragGhostOverlay(QLabel):
    """Display a drag pixmap using native drag event coordinates."""

    def __init__(self, host: QWidget, *, enabled: bool) -> None:
        if not isinstance(host, QWidget):
            raise TypeError("host must be a QWidget")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be bool")
        super().__init__(host)
        self._host = host
        self._enabled = enabled
        self._application: QCoreApplication | None = None
        self._hot_spot = QPoint()
        self._viewport_widget: QWidget | None = None
        self._inside_viewport = False
        self._accepted = False
        self._status_badge = QLabel(self)
        self._status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_badge.setFixedSize(18, 18)
        self._status_badge.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
        )
        self._set_status_badge(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.hide()

    def begin(self, pixmap: QPixmap, hot_spot: QPoint) -> None:
        if not isinstance(pixmap, QPixmap):
            raise TypeError("pixmap must be a QPixmap")
        if pixmap.isNull():
            raise ValueError("pixmap must not be null")
        if not isinstance(hot_spot, QPoint):
            raise TypeError("hot_spot must be a QPoint")
        if not self._enabled:
            return
        application = QCoreApplication.instance()
        if application is None:
            raise RuntimeError("QtDragGhostOverlay requires a Qt application")
        self._application = application
        application.installEventFilter(self)
        self._hot_spot = QPoint(hot_spot)
        self._inside_viewport = False
        self.setPixmap(pixmap)
        self.adjustSize()
        self._position_status_badge()

    def end(self) -> None:
        application = self._application
        if application is not None:
            application.removeEventFilter(self)
            self._application = None
        self.hide()
        self.clear()
        self._hot_spot = QPoint()
        self._inside_viewport = False
        self._status_badge.hide()

    def set_viewport_widget(self, viewport_widget: QWidget | None) -> None:
        if viewport_widget is not None and not isinstance(viewport_widget, QWidget):
            raise TypeError("viewport_widget must be a QWidget or None")
        self._viewport_widget = viewport_widget
        self._refresh_status_visibility()

    def set_drop_action(self, action: Qt.DropAction) -> None:
        """Update the status badge from QDrag.actionChanged."""

        if not isinstance(action, Qt.DropAction):
            raise TypeError("action must be a Qt.DropAction")
        self._set_status_badge(action != Qt.DropAction.IgnoreAction)

    def _set_status_badge(self, accepted: bool) -> None:
        self._accepted = accepted
        if accepted:
            self._status_badge.setText("+")
            self._status_badge.setStyleSheet(
                "QLabel {"
                "background: transparent; color: #8c98a6;"
                "border: none;"
                "font: bold 15px sans-serif;"
                "}"
            )
        else:
            self._status_badge.setText("⊘")
            self._status_badge.setStyleSheet(
                "QLabel {"
                "background: transparent; color: #777f89;"
                "border: none;"
                "font: bold 13px sans-serif;"
                "}"
            )
        self._refresh_status_visibility()
        self._position_status_badge()

    def _refresh_status_visibility(self) -> None:
        self._status_badge.setVisible(self._inside_viewport)

    def _position_status_badge(self) -> None:
        x = min(
            max(0, self._hot_spot.x() + 8),
            max(0, self.width() - self._status_badge.width()),
        )
        y = min(
            max(0, self._hot_spot.y() + 8),
            max(0, self.height() - self._status_badge.height()),
        )
        self._status_badge.move(x, y)

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if not self._enabled:
            return False
        if event.type() not in {
            QEvent.Type.DragEnter,
            QEvent.Type.DragMove,
        }:
            return False
        position_method = getattr(event, "position", None)
        map_to_global = getattr(watched, "mapToGlobal", None)
        if not callable(position_method) or not callable(map_to_global):
            return False
        position = position_method()
        global_position = map_to_global(
            QPoint(round(position.x()), round(position.y())),
        )
        self._update_global_position(global_position)
        return False

    def _update_global_position(self, global_position: QPoint) -> None:
        local = self._host.mapFromGlobal(global_position)
        viewport = self._viewport_widget
        self._inside_viewport = bool(
            viewport is not None
            and viewport.rect().contains(
                viewport.mapFromGlobal(global_position),
            )
        )
        self.move(
            local.x() - self._hot_spot.x(),
            local.y() - self._hot_spot.y(),
        )
        self.raise_()
        self.show()
        self._refresh_status_visibility()


__all__ = ["QtDragGhostOverlay"]
