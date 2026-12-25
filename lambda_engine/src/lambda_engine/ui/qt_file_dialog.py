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

"""Qt implementation of the File menu dialog boundary."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget


_USD_FILTER = "USD (*.usd *.usda)"


class QtFileDialogProvider:
    """Provide USD paths and error dialogs for semantic File actions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        if parent is not None and not isinstance(parent, QWidget):
            raise TypeError("parent must be a QWidget or None")
        self._parent = parent

    def choose_open_path(self) -> Path | None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self._parent,
            "Open USD",
            "",
            _USD_FILTER,
        )
        return Path(path) if path else None

    def choose_save_path(
        self,
        *,
        suggested_path: Path | None,
    ) -> Path | None:
        directory = ""
        if suggested_path is not None:
            directory = str(suggested_path.expanduser().resolve())
        path, _selected_filter = QFileDialog.getSaveFileName(
            self._parent,
            "Save USD",
            directory,
            _USD_FILTER,
        )
        if not path:
            return None
        selected_path = Path(path)
        if selected_path.exists():
            answer = QMessageBox.question(
                self._parent,
                "Confirm overwrite",
                f"Overwrite {selected_path}?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return None
        return selected_path

    def show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self._parent, title, message)


__all__ = ["QtFileDialogProvider"]
