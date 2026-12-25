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

"""Runtime UI density state for the LambdaEngine Qt editor."""

from __future__ import annotations

import math

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QFont


DEFAULT_UI_SCALE = 0.8
MIN_UI_SCALE = 0.6
MAX_UI_SCALE = 1.2
UI_SCALE_STEP = 0.1
_SCALE_EPSILON = 1.0e-6


def scaled_font(base_font: QFont, scale: float) -> QFont:
    """Return a font scaled from an immutable base font."""

    if not isinstance(base_font, QFont):
        raise TypeError("base_font must be QFont")
    result = QFont(base_font)
    if base_font.pixelSize() > 0:
        result.setPixelSize(max(1, round(base_font.pixelSize() * scale)))
    elif base_font.pointSizeF() > 0.0:
        result.setPointSizeF(max(1.0, base_font.pointSizeF() * scale))
    return result


def _validate_scale(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("ui scale must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("ui scale must be finite")
    if not MIN_UI_SCALE <= value <= MAX_UI_SCALE:
        raise ValueError(
            f"ui scale must be in [{MIN_UI_SCALE}, {MAX_UI_SCALE}]",
        )
    step_index = round((value - MIN_UI_SCALE) / UI_SCALE_STEP)
    snapped = MIN_UI_SCALE + step_index * UI_SCALE_STEP
    if abs(value - snapped) > _SCALE_EPSILON:
        raise ValueError(
            f"ui scale must use {UI_SCALE_STEP} increments from "
            f"{MIN_UI_SCALE}",
        )
    return round(snapped, 6)


class UiScaleController(QObject):
    """Own one QtGUI scale and notify all registered UI consumers."""

    scale_changed = Signal(float)

    def __init__(
        self,
        scale: float = DEFAULT_UI_SCALE,
        *,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._scale = _validate_scale(scale)

    @property
    def scale(self) -> float:
        return self._scale

    def set_scale(self, scale: float) -> None:
        normalized = _validate_scale(scale)
        if normalized == self._scale:
            return
        self._scale = normalized
        self.scale_changed.emit(normalized)

    def increase(self) -> None:
        self.set_scale(
            min(MAX_UI_SCALE, round(self._scale + UI_SCALE_STEP, 6)),
        )

    def decrease(self) -> None:
        self.set_scale(
            max(MIN_UI_SCALE, round(self._scale - UI_SCALE_STEP, 6)),
        )

    def reset(self) -> None:
        self.set_scale(DEFAULT_UI_SCALE)

    def px(self, base_metric: int) -> int:
        if isinstance(base_metric, bool) or not isinstance(base_metric, int):
            raise TypeError("base UI metric must be an integer")
        if base_metric < 0:
            raise ValueError("base UI metric must be non-negative")
        if base_metric == 0:
            return 0
        return max(1, round(base_metric * self._scale))


__all__ = [
    "DEFAULT_UI_SCALE",
    "MAX_UI_SCALE",
    "MIN_UI_SCALE",
    "UI_SCALE_STEP",
    "UiScaleController",
]
