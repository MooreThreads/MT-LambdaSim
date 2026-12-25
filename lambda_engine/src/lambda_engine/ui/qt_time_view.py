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

"""Private Qt adapter for the semantic :mod:`lambda_engine.ui.time_view`."""

from __future__ import annotations

from PySide6.QtCore import (
    QPointF,
    QRectF,
    QSignalBlocker,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QHBoxLayout,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .time_view import TimeView
from .time_view_controller import TimeViewState
from .ui_scale import UiScaleController


# Keep Timeline's neutral surfaces aligned with the existing Asset Manager.
_ASSET_INPUT = "#202020"
_ASSET_SURFACE = "#2A2A2A"
_ASSET_INPUT_BORDER = "#484848"
_ASSET_FOREGROUND = "#C8C8C8"
_ASSET_SECONDARY = "#858C96"
_ASSET_PREVIEW = "#30343B"
_TIME_AXIS_TICK_FONT_SIZE = 12
_TIME_AXIS_MARKER_FONT_SIZE = 13


def _lerp_frame(start: int, end: int, x: float, width: int) -> int:
    if width <= 1 or start == end:
        return start
    ratio = min(1.0, max(0.0, x / float(width - 1)))
    return round(start + ratio * (end - start))


def _frame_x(start: int, end: int, frame: int, width: int) -> float:
    if width <= 1 or start == end:
        return max(0.0, width - 1.0) * 0.5
    ratio = (frame - start) / float(end - start)
    return min(1.0, max(0.0, ratio)) * (width - 1)


def _major_step(time_range_start: int, time_range_end: int) -> int:
    """Return the target spacing for roughly ten labelled major ticks."""

    return max(1, round((time_range_end - time_range_start) / 10))


def _minor_divisions(interval_frames: int) -> int:
    """Split an interval into at most ten visible, integer-sized divisions."""

    return max(1, min(10, interval_frames))


class _TimeAxisWidget(QSlider):
    """Paint the ruler, cache strip, and current Frame Marker as one axis."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setObjectName("frame_marker")
        self.setMinimumHeight(41)
        self.setMouseTracking(True)
        self._tick_font_size = _TIME_AXIS_TICK_FONT_SIZE
        self._marker_font_size = _TIME_AXIS_MARKER_FONT_SIZE
        self._state: TimeViewState | None = None

    def set_ui_scale(self, scale: float) -> None:
        self._tick_font_size = max(
            10,
            round(_TIME_AXIS_TICK_FONT_SIZE * scale),
        )
        self._marker_font_size = max(
            11,
            round(_TIME_AXIS_MARKER_FONT_SIZE * scale),
        )
        self.update()

    def set_state(self, state: TimeViewState) -> None:
        self._state = state
        self.setRange(state.time_range_start, state.time_range_end)
        self.setValue(state.current_frame)
        self.update()

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(_ASSET_INPUT))
        state = self._state
        if state is None:
            painter.end()
            return

        left = 6.0
        width = max(1.0, self.width() - 12.0)
        ruler_y = 24.0
        visible_start = state.frame_range_start
        visible_end = state.frame_range_end
        painter.setPen(QPen(QColor(_ASSET_SECONDARY), 1.0))
        painter.drawLine(left, ruler_y, left + width, ruler_y)
        tick_font = QFont(painter.font())
        tick_font.setPixelSize(self._tick_font_size)
        painter.setFont(tick_font)
        step = _major_step(
            visible_start,
            visible_end,
        )
        tick_frames = list(range(visible_start, visible_end + 1, step))
        if tick_frames[-1] != visible_end:
            tick_frames.append(visible_end)
        for frame in tick_frames:
            x = left + _frame_x(
                visible_start,
                visible_end,
                frame,
                int(width),
            )
            painter.drawLine(x, ruler_y - 7, x, ruler_y + 7)
            painter.drawText(int(x) - 12, 13, str(frame))
            next_frame = min(frame + step, visible_end)
            interval_frames = next_frame - frame
            divisions = _minor_divisions(interval_frames)
            painter.setPen(QPen(QColor(_ASSET_INPUT_BORDER), 1.0))
            for division in range(1, divisions):
                minor_frame = frame + interval_frames * division / divisions
                minor_x = left + _frame_x(
                    visible_start,
                    visible_end,
                    minor_frame,
                    int(width),
                )
                painter.drawLine(minor_x, ruler_y - 3, minor_x, ruler_y + 3)
            painter.setPen(QPen(QColor(_ASSET_SECONDARY), 1.0))

        cache = state.sim_cache_range
        if cache is not None:
            cache_start = max(visible_start, cache[0])
            cache_end = min(visible_end, cache[1])
            if cache_start <= cache_end:
                cache_x = left + _frame_x(
                    visible_start,
                    visible_end,
                    cache_start,
                    int(width),
                )
                cache_end_x = left + _frame_x(
                    visible_start,
                    visible_end,
                    cache_end,
                    int(width),
                )
                painter.fillRect(
                    int(cache_x),
                    int(ruler_y + 8),
                    max(1, int(cache_end_x - cache_x)),
                    6,
                    QColor(_ASSET_INPUT_BORDER),
                )

        marker_x = left + _frame_x(
            visible_start,
            visible_end,
            state.current_frame,
            int(width),
        )
        marker_font = QFont(painter.font())
        marker_font.setPixelSize(self._marker_font_size)
        painter.setFont(marker_font)
        marker_text = str(state.current_frame)
        label_width = max(
            28,
            painter.fontMetrics().horizontalAdvance(marker_text) + 10,
        )
        label_height = 18.0
        label_left = min(
            max(0.0, marker_x - label_width * 0.5),
            max(0.0, self.width() - label_width),
        )
        label_rect = QRectF(
            label_left,
            0.0,
            float(label_width),
            label_height,
        )
        pointer_x = min(
            max(marker_x, label_rect.left() + 4.0),
            label_rect.right() - 4.0,
        )
        pointer_tip_y = min(ruler_y, label_rect.bottom() + 5.0)
        painter.setPen(QPen(QColor(_ASSET_FOREGROUND), 1.0))
        painter.drawLine(marker_x, pointer_tip_y, marker_x, self.height())
        painter.setBrush(QColor(_ASSET_INPUT))
        painter.drawRect(label_rect)
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(pointer_x - 4.0, label_rect.bottom()),
                    QPointF(pointer_x + 4.0, label_rect.bottom()),
                    QPointF(marker_x, pointer_tip_y),
                ],
            ),
        )
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignCenter,
            marker_text,
        )
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self.setValue(self._frame_from_event(event))
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.setValue(self._frame_from_event(event))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def _frame_from_event(self, event) -> int:
        state = self._state
        if state is None:
            return self.value()
        return _lerp_frame(
            state.frame_range_start,
            state.frame_range_end,
            event.position().x() - 6.0,
            max(1, self.width() - 12),
        )


class _FrameRangeSliderWidget(QWidget):
    """Paint one two-handle FrameRange track."""

    start_changed = Signal(int)
    end_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("frame_range_slider")
        self.setMinimumHeight(18)
        self.setMouseTracking(True)
        self._state: TimeViewState | None = None
        self._drag_handle: str | None = None

    def set_state(self, state: TimeViewState) -> None:
        self._state = state
        self.update()

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(_ASSET_INPUT))
        state = self._state
        if state is None:
            painter.end()
            return
        left = 5.0
        width = max(1.0, self.width() - 10.0)
        track_y = 5.0
        track_height = 8.0
        painter.fillRect(
            int(left),
            int(track_y),
            int(width),
            int(track_height),
            QColor(_ASSET_PREVIEW),
        )
        start_x = left + _frame_x(
            state.time_range_start,
            state.time_range_end,
            state.frame_range_start,
            int(width),
        )
        end_x = left + _frame_x(
            state.time_range_start,
            state.time_range_end,
            state.frame_range_end,
            int(width),
        )
        painter.fillRect(
            int(start_x),
            int(track_y),
            max(1, int(end_x - start_x)),
            int(track_height),
            QColor(_ASSET_SURFACE),
        )
        painter.setPen(QPen(QColor(_ASSET_INPUT_BORDER), 1.0))
        painter.setBrush(QColor(_ASSET_FOREGROUND))
        painter.drawRect(
            int(start_x) - 5,
            int(track_y),
            10,
            int(track_height),
        )
        painter.drawRect(
            int(end_x) - 5,
            int(track_y),
            10,
            int(track_height),
        )
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self._drag_handle = self._nearest_handle(event.position().x())
        self._set_drag_frame(event.position().x())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_handle is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._set_drag_frame(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_handle = None
        super().mouseReleaseEvent(event)

    def _nearest_handle(self, x: float) -> str:
        state = self._state
        if state is None:
            return "start"
        width = max(1, self.width() - 10)
        start_x = 5.0 + _frame_x(
            state.time_range_start,
            state.time_range_end,
            state.frame_range_start,
            width,
        )
        end_x = 5.0 + _frame_x(
            state.time_range_start,
            state.time_range_end,
            state.frame_range_end,
            width,
        )
        return "start" if abs(x - start_x) <= abs(x - end_x) else "end"

    def _set_drag_frame(self, x: float) -> None:
        state = self._state
        if state is None:
            return
        frame = _lerp_frame(
            state.time_range_start,
            state.time_range_end,
            x - 5.0,
            max(1, self.width() - 10),
        )
        if self._drag_handle == "start":
            self.start_changed.emit(min(frame, state.frame_range_end))
        else:
            self.end_changed.emit(max(frame, state.frame_range_start))


class _RoundPlayButton(QPushButton):
    """Paint the circular play/pause control from the timeline reference."""

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        radius = min(self.width(), self.height()) * 0.5 - 1.0
        center = QPointF(self.width() * 0.5, self.height() * 0.5)
        painter.setPen(QPen(QColor(_ASSET_FOREGROUND), 1.0))
        painter.setBrush(QColor(_ASSET_SURFACE))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(QPen(QColor(_ASSET_FOREGROUND), 1.0))
        painter.setBrush(QColor(_ASSET_FOREGROUND))
        triangle_half_width = radius * 0.42
        triangle_half_height = radius * 0.68
        if self.text() == "❚❚":
            bar_height = int(radius * 1.2)
            bar_width = max(3, int(radius * 0.22))
            painter.drawRect(
                int(center.x() - radius * 0.28),
                int(center.y() - bar_height * 0.5),
                bar_width,
                bar_height,
            )
            painter.drawRect(
                int(center.x() + radius * 0.08),
                int(center.y() - bar_height * 0.5),
                bar_width,
                bar_height,
            )
        else:
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(
                            center.x() - triangle_half_width,
                            center.y() - triangle_half_height,
                        ),
                        QPointF(
                            center.x() + triangle_half_width,
                            center.y(),
                        ),
                        QPointF(
                            center.x() - triangle_half_width,
                            center.y() + triangle_half_height,
                        ),
                    ],
                ),
            )
        painter.end()


class _TimeControlsWidget(QWidget):
    """Left-side play and current-frame controls from the reference layout."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("time_controls")
        self._play_button = _RoundPlayButton("▶", self)
        self._play_button.setObjectName("time_play_button")
        self._frame_number = QSpinBox(self)
        self._frame_number.setObjectName("time_frame_number")
        self._frame_number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_number.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons,
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(6)
        layout.addWidget(self._play_button)
        layout.addWidget(self._frame_number)
        self.setStyleSheet(
            "QPushButton#time_play_button { border: 1px solid #C8C8C8; "
            "border-radius: 25px; background: #2A2A2A; color: #C8C8C8; "
            "font-size: 17px; }"
            "QSpinBox#time_frame_number { background: #2A2A2A; "
            "color: #C8C8C8; border: 1px solid #484848; "
            "font-size: 14px; }"
        )

    @property
    def play_button(self) -> QPushButton:
        return self._play_button

    @property
    def frame_number(self) -> QSpinBox:
        return self._frame_number

    def set_ui_scale(self, scale: float) -> None:
        side = max(40, round(50 * scale))
        self._play_button.setFixedSize(side, side)
        self._frame_number.setFixedSize(
            max(56, round(56 * scale)),
            max(30, side - 8),
        )


class _QtTimeViewAdapter(QWidget):
    """Draw one :class:`TimeView` without exposing Qt in the semantic API."""

    def __init__(
        self,
        view: TimeView,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not isinstance(view, TimeView):
            raise TypeError("view must be a TimeView")
        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._view = view
        self._ui_scale = ui_scale
        self._timer = QTimer(self)
        self._timer.setObjectName("time_view_timer")
        self._timer.timeout.connect(self._on_timer_timeout)

        self.setObjectName("time_view")
        self._time_controls = _TimeControlsWidget(self)
        self._time_axis = _TimeAxisWidget(self)
        self._frame_range_slider = _FrameRangeSliderWidget(self)
        self._time_range_start = self._make_range_spinbox("time_range_start")
        self._frame_range_start = self._make_range_spinbox("frame_range_start")
        self._frame_range_end = self._make_range_spinbox("frame_range_end")
        self._time_range_end = self._make_range_spinbox("time_range_end")
        self._sim_cache_bar = QWidget(self._time_axis)
        self._sim_cache_bar.setObjectName("sim_cache_bar")
        self._sim_cache_bar.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
        )
        self._sim_cache_bar.hide()

        range_row = QHBoxLayout()
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.setSpacing(3)
        range_row.addWidget(self._time_range_start)
        range_row.addWidget(self._frame_range_start)
        range_row.addWidget(self._frame_range_slider, 1)
        range_row.addWidget(self._frame_range_end)
        range_row.addWidget(self._time_range_end)

        timeline_content = QWidget(self)
        timeline_content.setObjectName("timeline_content")
        timeline_layout = QVBoxLayout(timeline_content)
        timeline_layout.setContentsMargins(0, 0, 0, 0)
        timeline_layout.setSpacing(2)
        timeline_layout.addWidget(self._time_axis, 1)
        timeline_layout.addLayout(range_row)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)
        layout.addWidget(self._time_controls)
        layout.addWidget(timeline_content, 1)

        self._time_controls.play_button.clicked.connect(self._on_play_clicked)
        self._time_controls.frame_number.valueChanged.connect(
            self._on_frame_number_changed,
        )
        self._time_axis.valueChanged.connect(self._on_frame_marker_changed)
        self._frame_range_slider.start_changed.connect(
            self._on_frame_range_start_changed,
        )
        self._frame_range_slider.end_changed.connect(
            self._on_frame_range_end_changed,
        )
        self._time_range_start.valueChanged.connect(
            self._on_time_range_start_changed,
        )
        self._time_range_end.valueChanged.connect(
            self._on_time_range_end_changed,
        )
        self._frame_range_start.valueChanged.connect(
            self._on_frame_range_start_changed,
        )
        self._frame_range_end.valueChanged.connect(
            self._on_frame_range_end_changed,
        )
        self._view.subscribe(self.sync_from_state)
        self.set_ui_scale(self._ui_scale.scale)
        self.sync_from_state(self._view.state)
        self._install_timeline_shortcuts()

    def _install_timeline_shortcuts(self) -> None:
        self._timeline_shortcuts: list[QShortcut] = []
        for sequence, callback in (
            ("Space", self._on_play_clicked),
            ("R", self._on_return_to_first_frame),
        ):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self._timeline_shortcuts.append(shortcut)

    def _on_return_to_first_frame(self) -> None:
        self._view.set_current_frame(self._view.state.time_range_start)

    @property
    def view(self) -> TimeView:
        return self._view

    @property
    def frame_marker(self) -> QSlider:
        return self._time_axis

    @property
    def frame_number(self) -> QSpinBox:
        return self._time_controls.frame_number

    @property
    def frame_range_slider(self) -> QWidget:
        return self._frame_range_slider

    def _make_range_spinbox(self, object_name: str) -> QSpinBox:
        spinbox = QSpinBox(self)
        spinbox.setObjectName(object_name)
        spinbox.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spinbox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spinbox.setRange(-2_147_483_648, 2_147_483_647)
        spinbox.setFixedWidth(48)
        spinbox.setFixedHeight(18)
        return spinbox

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        margin = self._ui_scale.px(2)
        self.layout().setContentsMargins(margin, margin, margin, margin)
        self.layout().setSpacing(self._ui_scale.px(4))
        self._time_controls.setFixedWidth(self._ui_scale.px(140))
        self._time_axis.set_ui_scale(self._ui_scale.scale)
        self._time_controls.set_ui_scale(self._ui_scale.scale)

    def sync_from_state(self, state: TimeViewState) -> None:
        blockers = [
            QSignalBlocker(self._time_controls.frame_number),
            QSignalBlocker(self._time_axis),
            QSignalBlocker(self._time_range_start),
            QSignalBlocker(self._frame_range_start),
            QSignalBlocker(self._frame_range_end),
            QSignalBlocker(self._time_range_end),
        ]
        self._time_axis.set_state(state)
        self._time_controls.frame_number.setRange(
            state.time_range_start,
            state.time_range_end,
        )
        self._time_controls.frame_number.setValue(state.current_frame)
        self._time_range_start.setRange(
            -2_147_483_648,
            state.time_range_end,
        )
        self._time_range_end.setRange(
            state.time_range_start,
            2_147_483_647,
        )
        self._time_range_start.setValue(state.time_range_start)
        self._time_range_end.setValue(state.time_range_end)
        self._frame_range_start.setRange(
            state.time_range_start,
            state.frame_range_end,
        )
        self._frame_range_end.setRange(
            state.frame_range_start,
            state.time_range_end,
        )
        self._frame_range_start.setValue(state.frame_range_start)
        self._frame_range_end.setValue(state.frame_range_end)
        del blockers
        self._frame_range_slider.set_state(state)
        self._time_controls.play_button.setText(
            "❚❚" if state.is_playing else "▶",
        )
        interval = max(1, round(1000.0 / state.fps))
        if self._timer.interval() != interval:
            self._timer.setInterval(interval)
        if state.is_playing:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    def _on_play_clicked(self) -> None:
        if self._view.state.is_playing:
            self._view.pause()
        else:
            self._view.play()

    def _on_frame_number_changed(self, frame: int) -> None:
        self._view.set_current_frame(frame)

    def _on_frame_marker_changed(self, frame: int) -> None:
        self._view.set_current_frame(frame)

    def _on_frame_range_start_changed(self, frame: int) -> None:
        self._view.frame_range_slider.drag_start_to(frame)

    def _on_frame_range_end_changed(self, frame: int) -> None:
        self._view.frame_range_slider.drag_end_to(frame)

    def _on_time_range_start_changed(self, frame: int) -> None:
        self._view.controller.set_time_range_start(frame)

    def _on_time_range_end_changed(self, frame: int) -> None:
        self._view.controller.set_time_range_end(frame)

    def _on_timer_timeout(self) -> None:
        self._view.advance(1)


__all__ = ["_QtTimeViewAdapter"]
