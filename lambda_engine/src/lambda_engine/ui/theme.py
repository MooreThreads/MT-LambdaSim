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

"""Fixed application colors shared by every LambdaEngine Qt platform."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


_DARK_COLORS: tuple[tuple[QPalette.ColorRole, str, str], ...] = (
    (QPalette.ColorRole.Window, "#2a2a2a", "#2a2a2a"),
    (QPalette.ColorRole.Button, "#2a2a2a", "#2a2a2a"),
    (QPalette.ColorRole.Base, "#2a2a2a", "#2a2a2a"),
    (QPalette.ColorRole.AlternateBase, "#272727", "#272727"),
    (QPalette.ColorRole.WindowText, "#ffffff", "#949494"),
    (QPalette.ColorRole.Text, "#ffffff", "#949494"),
    (QPalette.ColorRole.ButtonText, "#ffffff", "#949494"),
    (QPalette.ColorRole.BrightText, "#ffffff", "#ffffff"),
    (QPalette.ColorRole.Highlight, "#e95420", "#e95420"),
    (QPalette.ColorRole.HighlightedText, "#ffffff", "#ffffff"),
    (QPalette.ColorRole.PlaceholderText, "#9b9b9b", "#9b9b9b"),
    (QPalette.ColorRole.Light, "#343434", "#343434"),
    (QPalette.ColorRole.Midlight, "#2f2f2f", "#2f2f2f"),
    (QPalette.ColorRole.Mid, "#2f2f2f", "#2f2f2f"),
    (QPalette.ColorRole.Dark, "#252525", "#252525"),
    (QPalette.ColorRole.Shadow, "#020202", "#020202"),
    (QPalette.ColorRole.ToolTipBase, "#ffffdc", "#ffffdc"),
    (QPalette.ColorRole.ToolTipText, "#000000", "#000000"),
    (QPalette.ColorRole.Link, "#308cc6", "#308cc6"),
    (QPalette.ColorRole.LinkVisited, "#ff00ff", "#ff00ff"),
)


def _build_dark_palette() -> QPalette:
    palette = QPalette()
    for role, normal, disabled in _DARK_COLORS:
        palette.setColor(QPalette.ColorGroup.Active, role, QColor(normal))
        palette.setColor(QPalette.ColorGroup.Inactive, role, QColor(normal))
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(disabled))
    if hasattr(QPalette.ColorRole, "Accent"):
        palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.Accent, QColor("#308cc6"))
        palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Accent, QColor("#308cc6"))
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Accent, QColor("#919191"))
    return palette


def apply_dark_theme(
    application: QApplication,
) -> None:
    """Apply the editor's fixed colors without changing local styles or fonts."""
    style = application.setStyle("Fusion")
    assert style is not None, "Qt Fusion style is required"
    application.setPalette(_build_dark_palette())
