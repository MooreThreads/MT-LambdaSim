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

"""LambdaEngine UI pane primitives."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from .ui_scale import UiScaleController, scaled_font


_PANE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class Pane(QFrame):
    """A named UI region with an optional title and replaceable content area."""

    def __init__(
        self,
        pane_id: str,
        title: str,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not _PANE_ID_PATTERN.fullmatch(pane_id):
            raise ValueError(
                "pane_id must be a non-empty snake_case identifier "
                f"starting with a lowercase letter: {pane_id!r}"
            )

        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._pane_id = pane_id
        self._title = title
        self._ui_scale = ui_scale
        self.setObjectName(f"{pane_id}_pane")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setFrameShadow(QFrame.Shadow.Plain)

        layout = QVBoxLayout(self)
        self._layout = layout

        self._title_label: QLabel | None = None
        self._base_title_font: QFont | None = None
        if title:
            title_label = QLabel(title, self)
            self._title_label = title_label
            self._base_title_font = QFont(title_label.font())
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(title_label)

        self._content_widget = QWidget(self)
        self._content_layout = QVBoxLayout(self._content_widget)
        layout.addWidget(self._content_widget, 1)
        self.set_ui_scale(self._ui_scale.scale)

    @property
    def pane_id(self) -> str:
        return self._pane_id

    @property
    def title(self) -> str:
        return self._title

    def content_widget(self) -> QWidget:
        return self._content_widget

    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    @property
    def ui_scale(self) -> UiScaleController:
        return self._ui_scale

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        self._layout.setContentsMargins(
            self._ui_scale.px(8),
            self._ui_scale.px(8),
            self._ui_scale.px(8),
            self._ui_scale.px(8),
        )
        self._layout.setSpacing(self._ui_scale.px(6))
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(self._ui_scale.px(4))
        if self._title_label is not None and self._base_title_font is not None:
            self._title_label.setFont(
                scaled_font(self._base_title_font, self._ui_scale.scale),
            )

    def set_content(self, widget: QWidget) -> None:
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            old_widget = item.widget()
            if old_widget is not None:
                old_widget.setParent(None)
                old_widget.deleteLater()

        self._content_layout.addWidget(widget)
