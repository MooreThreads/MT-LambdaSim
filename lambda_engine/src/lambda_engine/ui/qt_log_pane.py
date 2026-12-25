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

"""Qt projection of the LambdaEngine application log."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QColor, QPalette, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from ..log_service import LogRecord, LogService
from .ui_scale import UiScaleController, scaled_font


_LOG_BACKGROUND = "#242424"
_LOG_TEXT = "#B8B8B8"
_LOG_SELECTION_BACKGROUND = "#4A4A4A"
_LOG_SELECTION_TEXT = "#D0D0D0"


class QtLogTabPaneWidget(QWidget):
    """Read-only, copyable view of one :class:`LogService`."""

    _record_received = Signal(object)

    def __init__(
        self,
        log_service: LogService,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not isinstance(log_service, LogService):
            raise TypeError("log_service must be a LogService")
        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._log_service = log_service
        self._ui_scale = ui_scale
        self._disposed = False
        self._base_font = self.font()
        self.setObjectName("log_tab_pane")
        self._text_edit = QPlainTextEdit(self)
        self._text_edit.setObjectName("log_text")
        self._text_edit.setReadOnly(True)
        self._text_edit.setUndoRedoEnabled(False)
        self._text_edit.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.NoWrap,
        )
        self._apply_palette()
        layout = QVBoxLayout(self)
        margin = self._ui_scale.px(6)
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.addWidget(self._text_edit)
        self._record_received.connect(
            self._append_record, Qt.ConnectionType.QueuedConnection,
        )
        self._log_service.subscribe(self._on_record)
        self.destroyed.connect(self._on_destroyed)
        self._ui_scale.scale_changed.connect(self.set_ui_scale)
        self.set_ui_scale(self._ui_scale.scale)
        self._render_existing_records()

    @property
    def log_service(self) -> LogService:
        return self._log_service

    def clear_view(self) -> None:
        self._text_edit.clear()

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        self.setFont(scaled_font(self._base_font, self._ui_scale.scale))
        self._text_edit.setFont(
            scaled_font(self._base_font, self._ui_scale.scale),
        )

    def _apply_palette(self) -> None:
        palette = self._text_edit.palette()
        for group in (
            QPalette.ColorGroup.Active,
            QPalette.ColorGroup.Inactive,
        ):
            palette.setColor(
                group,
                QPalette.ColorRole.Base,
                QColor(_LOG_BACKGROUND),
            )
            palette.setColor(
                group,
                QPalette.ColorRole.Text,
                QColor(_LOG_TEXT),
            )
            palette.setColor(
                group,
                QPalette.ColorRole.Highlight,
                QColor(_LOG_SELECTION_BACKGROUND),
            )
            palette.setColor(
                group,
                QPalette.ColorRole.HighlightedText,
                QColor(_LOG_SELECTION_TEXT),
            )
        self._text_edit.setPalette(palette)

    def _render_existing_records(self) -> None:
        records = self._log_service.records()
        if records:
            self._text_edit.setPlainText(
                "\n\n".join(record.format_text() for record in records),
            )
            self._text_edit.moveCursor(
                QTextCursor.MoveOperation.End,
            )

    def _on_record(self, record: LogRecord) -> None:
        self._record_received.emit(record)

    @Slot(object)
    def _append_record(self, record: LogRecord) -> None:
        if self._disposed:
            return
        if self._text_edit.toPlainText():
            self._text_edit.appendPlainText("")
        self._text_edit.appendPlainText(record.format_text())
        self._text_edit.moveCursor(
            QTextCursor.MoveOperation.End,
        )

    def _on_destroyed(self, _object: object = None) -> None:
        self._dispose_subscription()

    def _dispose_subscription(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        try:
            self._log_service.unsubscribe(self._on_record)
        except ValueError:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._dispose_subscription()
        super().closeEvent(event)


__all__ = ["QtLogTabPaneWidget"]
