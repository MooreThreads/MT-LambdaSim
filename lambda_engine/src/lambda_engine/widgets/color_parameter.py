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

"""Qt widgets for the LambdaEngine ColorEditor."""

from __future__ import annotations

from math import atan2, degrees, hypot, radians, sin, cos
import sys

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..ui.color import (
    ColorHSV,
    ColorRGB,
    ColorRGBA,
    hsv_to_rgb,
    rgb_to_hsv,
    validate_hsv,
    validate_rgb,
    validate_rgba,
)
from ..log_service import LogService
from ..ui.parameter_editor import ColorEditor


def _wheel_hsv(x: float, y: float, center_x: float, center_y: float, radius: float) -> ColorHSV:
    dx = x - center_x
    dy = y - center_y
    distance = hypot(dx, dy)
    saturation = min(1.0, distance / radius)
    hue = degrees(atan2(dx, -dy)) % 360.0
    return hue, saturation, 1.0


class _JumpToClickSlider(QSlider):
    """Slider whose track click jumps to that value and starts a drag."""

    def __init__(self, orientation: Qt.Orientation, parent: QWidget) -> None:
        super().__init__(orientation, parent)
        self._jump_dragging = False

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        hit = self.style().hitTestComplexControl(
            QStyle.ComplexControl.CC_Slider,
            option,
            event.position().toPoint(),
            self,
        )
        if hit == QStyle.SubControl.SC_SliderHandle:
            super().mousePressEvent(event)
            return
        self._jump_dragging = True
        self.setSliderPosition(self._value_from_position(event.position()))
        self.setSliderDown(True)
        self.grabMouse()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._jump_dragging:
            self.setSliderPosition(self._value_from_position(event.position()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._jump_dragging and event.button() == Qt.MouseButton.LeftButton:
            self.setSliderPosition(self._value_from_position(event.position()))
            self._jump_dragging = False
            self.setSliderDown(False)
            self.releaseMouse()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _value_from_position(self, position: QPoint) -> int:
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        handle_length = self.style().pixelMetric(
            QStyle.PixelMetric.PM_SliderLength,
            option,
            self,
        )
        if self.orientation() == Qt.Orientation.Horizontal:
            span = max(1, self.width() - handle_length)
            pixel = position.x() - handle_length // 2
        else:
            span = max(1, self.height() - handle_length)
            pixel = position.y() - handle_length // 2
        pixel = max(0, min(span, pixel))
        upside_down = option.upsideDown
        return QStyle.sliderValueFromPosition(
            self.minimum(),
            self.maximum(),
            pixel,
            span,
            upside_down,
        )


class ColorWheelWidget(QWidget):
    """Draw and interact with the H/S portion of a color wheel."""

    draft_hs_changed = Signal(float, float)
    interaction_finished = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._hue = 0.0
        self._saturation = 0.0
        self._value = 1.0
        self._dragging = False
        self.setMinimumSize(170, 170)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_hsv(
        self,
        hue: float,
        saturation: float,
        value: float | None = None,
        *,
        emit: bool = False,
    ) -> None:
        current_value = self._value if value is None else value
        normalized_hue, normalized_saturation, normalized_value = validate_hsv(
            (hue, saturation, current_value),
        )
        self._hue = normalized_hue
        self._saturation = normalized_saturation
        self._value = normalized_value
        self.update()
        if emit:
            self.draft_hs_changed.emit(self._hue, self._saturation)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self._dragging = True
        self._update_from_position(event.position().x(), event.position().y())
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self._dragging:
            event.ignore()
            return
        self._update_from_position(event.position().x(), event.position().y())
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._update_from_position(event.position().x(), event.position().y())
            self.interaction_finished.emit()
            event.accept()
            return
        event.ignore()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        diameter = min(self.width(), self.height()) - 12
        if diameter <= 0:
            return
        left = (self.width() - diameter) // 2
        top = (self.height() - diameter) // 2
        radius = diameter / 2.0
        image = QImage(
            diameter,
            diameter,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.transparent)
        for pixel_y in range(diameter):
            for pixel_x in range(diameter):
                dx = (pixel_x + 0.5 - radius) / radius
                dy = (pixel_y + 0.5 - radius) / radius
                distance = hypot(dx, dy)
                if distance > 1.0:
                    continue
                hue = degrees(atan2(dx, -dy)) % 360.0
                # QColor is only a raster preview. The draft keeps arbitrary
                # finite HSV values and never receives this display mapping.
                preview_value = min(1.0, max(0.0, self._value))
                color = QColor.fromHsvF(
                    hue / 360.0,
                    distance,
                    preview_value,
                    1.0,
                )
                image.setPixelColor(pixel_x, pixel_y, color)
        painter.drawImage(left, top, image)
        display_saturation = min(1.0, max(0.0, self._saturation))
        marker_x = left + radius + display_saturation * radius * sin(radians(self._hue))
        marker_y = top + radius - display_saturation * radius * cos(radians(self._hue))
        marker = QPen(Qt.GlobalColor.white, 2.0)
        painter.setPen(marker)
        painter.drawEllipse(QPoint(int(marker_x), int(marker_y)), 5, 5)
        painter.end()

    def _update_from_position(self, x: float, y: float) -> None:
        diameter = min(self.width(), self.height()) - 12
        radius = diameter / 2.0
        center_x = self.width() / 2.0
        center_y = self.height() / 2.0
        hue, saturation, _value = _wheel_hsv(
            x,
            y,
            center_x,
            center_y,
            radius,
        )
        self._hue = hue
        self._saturation = saturation
        self.update()
        self.draft_hs_changed.emit(hue, saturation)


class ColorFloatingPane(QFrame):
    """Floating RGB/HSV, optional Alpha and color-wheel editor."""

    closed = Signal()

    def __init__(
        self,
        editor: ColorEditor,
        anchor: QWidget,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        if not isinstance(editor, ColorEditor):
            raise TypeError("editor must be a ColorEditor")
        if not isinstance(anchor, QWidget):
            raise TypeError("anchor must be a QWidget")
        self._editor = editor
        self._anchor = anchor
        self._draft_color: ColorRGB | ColorRGBA = editor.value
        self._draft_hsv = rgb_to_hsv(self.draft_rgb)
        self._updating = False
        self._sliders: dict[str, QSlider] = {}
        self._spin_boxes: dict[str, QDoubleSpinBox] = {}
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._build_ui()
        self._sync_controls()

    @property
    def draft_color(self) -> ColorRGB | ColorRGBA:
        return self._draft_color

    @property
    def draft_rgb(self) -> ColorRGB:
        return self._draft_color[:3]

    @property
    def draft_hsv(self) -> ColorHSV:
        return self._draft_hsv

    def set_committed_color(
        self,
        color: ColorRGB | ColorRGBA,
    ) -> None:
        self._draft_color = (
            validate_rgba(color)
            if self._editor.parameter.has_alpha
            else validate_rgb(color)
        )
        self._draft_hsv = rgb_to_hsv(self.draft_rgb)
        self._sync_controls()

    def show_at_anchor(self) -> None:
        self.adjustSize()
        position = self._anchor.mapToGlobal(QPoint(0, self._anchor.height()))
        self.move(position)
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.closed.emit()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)
        self._wheel = ColorWheelWidget(self)
        root_layout.addWidget(self._wheel)
        controls = QVBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(3)
        channels = ("R", "G", "B")
        if self._editor.parameter.has_alpha:
            channels += ("A",)
        for channel in (*channels, "H", "S", "V"):
            controls.addLayout(self._make_control(channel))
        root_layout.addLayout(controls)
        self._wheel.draft_hs_changed.connect(self._on_wheel_changed)
        self._wheel.interaction_finished.connect(self._commit_draft)

    def _make_control(self, channel: str) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(channel, self)
        label.setFixedWidth(14)
        slider = _JumpToClickSlider(Qt.Orientation.Horizontal, self)
        spin_box = QDoubleSpinBox(self)
        if channel == "H":
            slider.setRange(0, 3600)
            spin_box.setRange(0.0, 360.0)
            spin_box.setSingleStep(1.0)
            spin_box.setDecimals(1)
        else:
            slider.setRange(0, 1000)
            spin_box.setRange(-sys.float_info.max, sys.float_info.max)
            spin_box.setSingleStep(0.01)
            spin_box.setDecimals(9)
        spin_box.setKeyboardTracking(False)
        slider.valueChanged.connect(
            lambda raw, name=channel: self._on_slider_changed(name, raw),
        )
        slider.sliderReleased.connect(self._commit_draft)
        spin_box.valueChanged.connect(
            lambda value, name=channel: self._on_spin_changed(name, value),
        )
        spin_box.editingFinished.connect(self._commit_draft)
        self._sliders[channel] = slider
        self._spin_boxes[channel] = spin_box
        layout.addWidget(label)
        layout.addWidget(slider)
        layout.addWidget(spin_box)
        return layout

    def _on_slider_changed(self, channel: str, raw: int) -> None:
        if self._updating:
            return
        value = raw / 10.0 if channel == "H" else raw / 1000.0
        self._set_channel(channel, value)

    def _on_spin_changed(self, channel: str, value: float) -> None:
        if self._updating:
            return
        self._set_channel(channel, float(value))

    def _set_channel(self, channel: str, value: float) -> None:
        if channel in {"R", "G", "B"}:
            rgb = list(self.draft_rgb)
            rgb[("R", "G", "B").index(channel)] = value
            self._set_draft_rgb(tuple(rgb))
            return
        if channel == "A":
            if not self._editor.parameter.has_alpha:
                raise ValueError("Alpha channel requires an RGBA parameter")
            self._draft_color = validate_rgba((*self.draft_rgb, value))
            self._sync_controls()
            return
        hsv = list(self._draft_hsv)
        hsv[("H", "S", "V").index(channel)] = value
        self._set_draft_hsv(tuple(hsv))

    def _on_wheel_changed(self, hue: float, saturation: float) -> None:
        value = self._draft_hsv[2]
        if value == 0.0:
            value = 1.0
        self._set_draft_hsv((hue, saturation, value))

    def _set_draft_rgb(self, rgb: object) -> None:
        validated = validate_rgb(rgb)
        self._draft_color = (*validated, *self._draft_color[3:])
        self._draft_hsv = rgb_to_hsv(validated)
        self._sync_controls()

    def _set_draft_hsv(self, hsv: object) -> None:
        self._draft_hsv = validate_hsv(hsv)
        rgb = hsv_to_rgb(self._draft_hsv)
        self._draft_color = (*rgb, *self._draft_color[3:])
        self._sync_controls()

    def _sync_controls(self) -> None:
        self._updating = True
        try:
            values = {
                "R": self._draft_color[0],
                "G": self._draft_color[1],
                "B": self._draft_color[2],
                "H": self._draft_hsv[0],
                "S": self._draft_hsv[1],
                "V": self._draft_hsv[2],
            }
            if self._editor.parameter.has_alpha:
                values["A"] = self._draft_color[3]
            for channel, value in values.items():
                slider = self._sliders[channel]
                spin_box = self._spin_boxes[channel]
                slider.blockSignals(True)
                spin_box.blockSignals(True)
                try:
                    slider.setValue(
                        round(value * 10.0)
                        if channel == "H"
                        else self._display_slider_value(value),
                    )
                    spin_box.setValue(value)
                finally:
                    slider.blockSignals(False)
                    spin_box.blockSignals(False)
            self._wheel.set_hsv(*self._draft_hsv, emit=False)
        finally:
            self._updating = False

    @staticmethod
    def _display_slider_value(value: float) -> int:
        """Map an arbitrary finite value to an SDR-only display position."""

        return round(min(1.0, max(0.0, value)) * 1000.0)

    def _commit_draft(self) -> None:
        if self._updating:
            return
        try:
            self._editor.commit_user_value(self.draft_color)
        except Exception:
            self.set_committed_color(self._editor.value)
            raise


class QtColorParameterWidget(QWidget):
    """Compact RGB/RGBA row with an on-demand floating pane."""

    def __init__(
        self,
        editor: ColorEditor,
        *,
        log_service: LogService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(editor, ColorEditor):
            raise TypeError("editor must be a ColorEditor")
        if log_service is not None and not isinstance(log_service, LogService):
            raise TypeError("log_service must be a LogService or None")
        self._editor = editor
        self._log_service = log_service
        if editor.parameter.has_alpha:
            # Let the field shrink before QFormLayout sacrifices its label.
            self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._pane: ColorFloatingPane | None = None
        self._editable = editor.parameter.editable
        self._enabled = editor.parameter.enabled
        self._spin_boxes: list[QDoubleSpinBox] = []
        self._swatch = QToolButton(self)
        self._swatch.setObjectName("color_swatch")
        self._swatch.setFixedWidth(28)
        self._swatch.clicked.connect(self._open_pane)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self._swatch)
        for component in range(4 if editor.parameter.has_alpha else 3):
            spin_box = QDoubleSpinBox(self)
            if editor.parameter.has_alpha:
                spin_box.setSizePolicy(
                    QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed,
                )
            spin_box.setRange(-sys.float_info.max, sys.float_info.max)
            spin_box.setSingleStep(0.01)
            spin_box.setDecimals(9)
            spin_box.setKeyboardTracking(False)
            if component == 3:
                spin_box.setObjectName("color_alpha")
                spin_box.setToolTip("A / Alpha")
            else:
                spin_box.setObjectName(f"color_rgb_{component}")
            spin_box.editingFinished.connect(
                lambda index=component: self._commit_compact(index),
            )
            layout.addWidget(spin_box)
            self._spin_boxes.append(spin_box)
        self._expand = QToolButton(self)
        self._expand.setText("…")
        self._expand.setObjectName("color_expand")
        self._expand.clicked.connect(self._open_pane)
        layout.addWidget(self._expand)
        self.set_color(editor.value)
        self.set_editor_state(editor.parameter.editable, editor.parameter.enabled)

    def set_color(
        self,
        color: ColorRGB | ColorRGBA,
    ) -> None:
        raw_color = (
            validate_rgba(color)
            if self._editor.parameter.has_alpha
            else validate_rgb(color)
        )
        for spin_box, value in zip(self._spin_boxes, raw_color):
            spin_box.blockSignals(True)
            try:
                spin_box.setValue(value)
            finally:
                spin_box.blockSignals(False)
        preview_rgb = tuple(
            min(1.0, max(0.0, component))
            for component in raw_color[:3]
        )
        red, green, blue = (
            round(component * 255.0)
            for component in preview_rgb
        )
        self._swatch.setStyleSheet(
            "QToolButton#color_swatch "
            f"{{ background-color: rgb({red}, {green}, {blue}); }}",
        )
        if self._pane is not None:
            self._pane.set_committed_color(raw_color)
        self._update_expand_state(raw_color)

    def set_editor_state(self, editable: bool, enabled: bool) -> None:
        self._editable = bool(editable)
        self._enabled = bool(enabled)
        for spin_box in self._spin_boxes:
            spin_box.setReadOnly(not self._editable)
            spin_box.setEnabled(self._enabled)
        self._swatch.setEnabled(self._enabled)
        self._update_expand_state(self._editor.value)

    def _commit_compact(self, component: int | None = None) -> None:
        if not self._editable or not self._enabled:
            self.set_color(self._editor.value)
            return
        if component is None:
            value = tuple(spin_box.value() for spin_box in self._spin_boxes)
        else:
            value_components = list(self._editor.value)
            value_components[component] = self._spin_boxes[component].value()
            value = tuple(value_components)
        try:
            self._editor.commit_user_value(value)
        except Exception:
            self.set_color(self._editor.value)
            raise

    def _open_pane(self) -> None:
        if not self._editable or not self._enabled:
            if self._log_service is not None:
                self._log_service.warning(
                    "color parameter click ignored",
                    operation="parameter_edit",
                    context={
                        "parameter": self._editor.parameter.name,
                        "editable": self._editable,
                        "enabled": self._enabled,
                        "tooltip": self._editor.parameter.tooltip,
                    },
                )
            return
        if self._pane is not None:
            self._pane.raise_()
            self._pane.activateWindow()
            return
        self._pane = ColorFloatingPane(self._editor, self, parent=self)
        self._pane.closed.connect(self._on_pane_closed)
        self._pane.show_at_anchor()

    def _on_pane_closed(self) -> None:
        self._pane = None

    def _update_expand_state(self, rgb: ColorRGB | ColorRGBA) -> None:
        self._expand.setEnabled(
            self._enabled and self._editable,
        )
        self._expand.setToolTip("")


__all__ = [
    "ColorFloatingPane",
    "ColorWheelWidget",
    "QtColorParameterWidget",
]
