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

"""Qt Asset and Material Manager widgets for LambdaEngine v0.7."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from uuid import uuid4

import ektro as ek
from PySide6.QtCore import (
    QAbstractItemModel,
    QEvent,
    QMimeData,
    QModelIndex,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDrag,
    QFont,
    QGuiApplication,
    QIcon,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStackedWidget,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from lambdasim.scene.material_asset import MaterialAsset

from ..ui.asset_manager_api import AssetRenameable
from ..ui.qt_drag_ghost import QtDragGhostOverlay
from ..ui.ui_scale import UiScaleController, scaled_font
from .asset_library import AssetDesc, FavouriteRoot
from .asset_manager import AssetCategory, AssetManager

ASSET_DRAG_MIME = "application/x-lambda-engine-asset-token"
_DRAG_ASSETS: dict[str, object] = {}
_TOOLBAR_BACKGROUND = "#2A2A2A"
_SEARCH_BACKGROUND = "#202020"
_SEARCH_BORDER = "#484848"
_SEARCH_BORDER_FOCUS = "#5A5A5A"
_SEARCH_PLACEHOLDER = "#909090"
_SEARCH_TEXT = "#C8C8C8"


def _make_search_icon() -> QIcon:
    pixmap = QPixmap(16, 16)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(
        QPen(
            QColor(_SEARCH_PLACEHOLDER),
            1.5,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        ),
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QRectF(2.0, 2.0, 7.0, 7.0))
    painter.drawLine(QPointF(8.4, 8.4), QPointF(12.5, 12.5))
    painter.end()
    return QIcon(pixmap)


def _register_drag_asset(asset: object) -> str:
    token = uuid4().hex
    _DRAG_ASSETS[token] = asset
    return token


def resolve_asset_drag_token(token: str) -> object | None:
    """Resolve an in-process v0.7 Asset Manager drag token."""
    return _DRAG_ASSETS.get(token)


def _release_drag_asset(token: str) -> None:
    _DRAG_ASSETS.pop(token, None)


class _AssetCardListWidget(QListWidget):
    rename_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self._drag_ghost: QtDragGhostOverlay | None = None
        self._drag_press_position: QPoint | None = None

    @staticmethod
    def _drag_pixmap(thumbnail: QPixmap) -> QPixmap:
        if thumbnail.isNull():
            raise ValueError("thumbnail must not be null")
        preview = QPixmap(thumbnail.size())
        preview.fill(Qt.GlobalColor.transparent)
        painter = QPainter(preview)
        try:
            painter.setOpacity(0.68)
            painter.drawPixmap(0, 0, thumbnail)
        finally:
            painter.end()
        return preview

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_F2:
            item = self.currentItem()
            if item is not None:
                asset = item.data(Qt.ItemDataRole.UserRole)
                if asset is not None:
                    self.rename_requested.emit(asset)
                    event.accept()
                    return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            position = event.position()
            self._drag_press_position = QPoint(round(position.x()), round(position.y()))
        super().mousePressEvent(event)

    @staticmethod
    def _drag_hot_spot(
        list_widget: QListWidget,
        card: QWidget | None,
        pixmap: QPixmap,
        press_position: QPoint | None,
    ) -> QPoint:
        if card is None or press_position is None:
            return QPoint(pixmap.width() // 2, pixmap.height() // 2)
        thumbnail = card.findChild(QLabel, "asset_card_thumbnail") or card.findChild(
            QLabel,
            "asset_file_tile_preview",
        )
        if thumbnail is None:
            return QPoint(pixmap.width() // 2, pixmap.height() // 2)
        pos = thumbnail.mapFrom(list_widget, press_position)
        return QPoint(
            max(0, min(pixmap.width() - 1, pos.x())),
            max(0, min(pixmap.height() - 1, pos.y())),
        )

    def startDrag(self, supported_actions) -> None:
        del supported_actions
        item = self.currentItem()
        if item is None:
            return
        asset = item.data(Qt.ItemDataRole.UserRole)
        if not self._can_drag_asset(asset):
            return
        token = _register_drag_asset(asset)
        drag = QDrag(self)
        card = self.itemWidget(item)
        drag_thumbnail = getattr(card, "drag_thumbnail", None)
        thumbnail = drag_thumbnail() if callable(drag_thumbnail) else QPixmap()
        if not thumbnail.isNull():
            drag_pixmap = self._drag_pixmap(thumbnail)
            hot_spot = self._drag_hot_spot(self, card, drag_pixmap, self._drag_press_position)
            drag.setPixmap(drag_pixmap)
            drag.setHotSpot(hot_spot)
        mime_data = QMimeData()
        mime_data.setData(ASSET_DRAG_MIME, token.encode("ascii"))
        drag.setMimeData(mime_data)
        drag_ghost: QtDragGhostOverlay | None = None
        try:
            if not thumbnail.isNull():
                drag_ghost = self._drag_ghost_for_window()
                drag.actionChanged.connect(drag_ghost.set_drop_action)
                drag_ghost.set_drop_action(Qt.DropAction.IgnoreAction)
                drag_ghost.begin(drag_pixmap, hot_spot)
            drag.exec(Qt.DropAction.CopyAction)
        finally:
            if drag_ghost is not None:
                drag_ghost.end()
            _release_drag_asset(token)

    def _drag_ghost_for_window(self) -> QtDragGhostOverlay:
        window = self.window()
        host = window.centralWidget() or window
        if self._drag_ghost is None or self._drag_ghost.parentWidget() is not host:
            self._drag_ghost = QtDragGhostOverlay(
                host,
                enabled=QGuiApplication.platformName() == "wayland",
            )
        viewport_widget = next(
            (
                candidate
                for candidate in window.findChildren(QWidget)
                if type(candidate).__name__ == "QtViewportWidget"
            ),
            None,
        )
        self._drag_ghost.set_viewport_widget(viewport_widget)
        return self._drag_ghost

    def _can_drag_asset(self, asset: object) -> bool:
        return asset is not None


class _AssetFileCardListWidget(_AssetCardListWidget):
    def _can_drag_asset(self, asset: object) -> bool:
        return isinstance(asset, AssetDesc)


class _InlineRenameEdit(QLineEdit):
    submitted = Signal()
    cancelled = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            self.submitted.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _AssetCardWidget(QWidget):
    rename_submitted = Signal(object, str)
    rename_cancelled = Signal(object)

    def __init__(
        self,
        asset: MaterialAsset,
        thumbnail: QPixmap,
        *,
        width: int,
        ui_scale: UiScaleController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._asset = asset
        self._thumbnail = QPixmap(thumbnail)
        self._rename_editor: _InlineRenameEdit | None = None
        self._rename_submit_emitted = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._layout = QVBoxLayout(self)
        pad = ui_scale.px(2)
        self._layout.setContentsMargins(pad, pad, pad, pad)
        self._layout.setSpacing(ui_scale.px(1))
        preview = QLabel(self)
        preview.setObjectName("asset_card_thumbnail")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setPixmap(thumbnail)
        preview.setFixedSize(thumbnail.size())
        self._layout.addWidget(preview, 0, Qt.AlignmentFlag.AlignHCenter)
        self._title = QLabel(self)
        self._title.setObjectName("asset_card_name")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(False)
        self._title.setFixedHeight(ui_scale.px(18))
        self._title.setToolTip(asset.name)
        self._title.setText(
            self._title.fontMetrics().elidedText(
                asset.name,
                Qt.TextElideMode.ElideRight,
                width - ui_scale.px(4),
            ),
        )
        self._layout.addWidget(self._title)
        usage = QLabel(f"Used by {asset.usage_count}", self)
        usage.setObjectName("asset_card_usage")
        usage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        usage.setFixedHeight(ui_scale.px(18))
        usage.setStyleSheet("color: #858c96;")
        self._layout.addWidget(usage)
        self.setFixedWidth(width)
        self.setFixedHeight(thumbnail.height() + ui_scale.px(4 + 18 * 2 + 2))

    def drag_thumbnail(self) -> QPixmap:
        return QPixmap(self._thumbnail)

    def begin_rename(self) -> None:
        if self._rename_editor is not None:
            self._rename_editor.setFocus()
            self._rename_editor.selectAll()
            return
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self._rename_submit_emitted = False
        self._title.hide()
        editor = _InlineRenameEdit(self)
        editor.setObjectName("asset_card_name_editor")
        editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        editor.setText(self._asset.name)
        editor.setToolTip(self._asset.name)
        editor.setFixedHeight(self._title.height())
        editor.submitted.connect(self._submit_rename)
        editor.cancelled.connect(self._cancel_rename)
        editor.editingFinished.connect(self._submit_rename)
        self._rename_editor = editor
        self._layout.insertWidget(1, editor)
        editor.show()
        editor.setFocus(Qt.FocusReason.OtherFocusReason)
        editor.selectAll()

    def show_rename_error(self, message: str) -> None:
        editor = self._rename_editor
        if editor is None:
            return
        editor.setStyleSheet("QLineEdit { border: 1px solid #d85c5c; }")
        editor.setToolTip(message)
        self._rename_submit_emitted = False
        editor.setFocus(Qt.FocusReason.OtherFocusReason)
        editor.selectAll()

    def finish_rename(self) -> None:
        editor = self._rename_editor
        if editor is None:
            return
        self._layout.removeWidget(editor)
        editor.deleteLater()
        self._rename_editor = None
        self._rename_submit_emitted = False
        self._title.show()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def _submit_rename(self) -> None:
        editor = self._rename_editor
        if editor is None or self._rename_submit_emitted:
            return
        self._rename_submit_emitted = True
        self.rename_submitted.emit(self._asset, editor.text())

    def _cancel_rename(self) -> None:
        if self._rename_editor is None:
            return
        self.rename_cancelled.emit(self._asset)


def _disconnect_preview_assets(subscriptions: dict[MaterialAsset, Callable]) -> None:
    for asset, callback in tuple(subscriptions.items()):
        try:
            asset.unsubscribe(callback)
        except ValueError:
            pass
    subscriptions.clear()


class QtMaterialAssetManagerWidget(QWidget):
    """Browse, create, duplicate, rename, and drag v0.7 MaterialAssets."""

    material_selected = Signal(object)
    material_create_requested = Signal()
    material_duplicate_requested = Signal(object)

    def __init__(
        self,
        assets: tuple[MaterialAsset, ...] = (),
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._ui_scale = ui_scale
        self._assets: tuple[MaterialAsset, ...] = ()
        self._thumbnail_base = 72
        self._base_font = QFont(self.font())
        self._preview_cache: dict[
            MaterialAsset,
            tuple[ek.MaterialDescription, QImage, str | None],
        ] = {}
        self._preview_subscriptions: dict[MaterialAsset, Callable] = {}
        self._preview_refresh_timer = QTimer(self)
        self._preview_refresh_timer.setSingleShot(True)
        self._preview_refresh_timer.timeout.connect(self.refresh)
        self.destroyed.connect(partial(_disconnect_preview_assets, self._preview_subscriptions))

        self.setObjectName("material_asset_manager")
        root_layout = QHBoxLayout(self)
        self._root_layout = root_layout
        root_layout.setContentsMargins(0, 0, 0, 0)

        self._category_list = QListWidget(self)
        self._category_list.setObjectName("material_asset_categories")
        self._category_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._category_list.customContextMenuRequested.connect(self._show_context_menu)
        self._category_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._category_list.setFixedWidth(self._ui_scale.px(96))
        category = QListWidgetItem("Material", self._category_list)
        category.setSelected(True)
        root_layout.addWidget(self._category_list)

        content = QWidget(self)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(self._ui_scale.px(4))
        root_layout.addWidget(content, 1)

        toolbar = QWidget(content)
        toolbar.setObjectName("material_asset_toolbar")
        toolbar.setStyleSheet(
            f"QWidget#material_asset_toolbar {{ background-color: {_TOOLBAR_BACKGROUND}; }}",
        )
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_layout.setSpacing(self._ui_scale.px(4))
        self._search = QLineEdit(toolbar)
        self._search.setObjectName("material_asset_search")
        self._search.addAction(_make_search_icon(), QLineEdit.ActionPosition.LeadingPosition)
        self._search.setStyleSheet(
            "QLineEdit#material_asset_search { "
            f"background-color: {_SEARCH_BACKGROUND}; "
            f"border: 1px solid {_SEARCH_BORDER}; "
            "border-radius: 2px; "
            f"color: {_SEARCH_TEXT}; "
            f"selection-background-color: {_SEARCH_BORDER_FOCUS}; "
            "} "
            "QLineEdit#material_asset_search:focus { "
            f"border: 1px solid {_SEARCH_BORDER_FOCUS}; "
            "}",
        )
        self._search.setPlaceholderText("Search materials")
        self._search.textChanged.connect(self.refresh)
        toolbar_layout.addWidget(self._search, 1)
        self._zoom_out = QPushButton("-", toolbar)
        self._zoom_out.setObjectName("material_asset_zoom_out")
        self._zoom_out.clicked.connect(self._decrease_thumbnail_size)
        toolbar_layout.addWidget(self._zoom_out)
        self._zoom_in = QPushButton("+", toolbar)
        self._zoom_in.setObjectName("material_asset_zoom_in")
        self._zoom_in.clicked.connect(self._increase_thumbnail_size)
        toolbar_layout.addWidget(self._zoom_in)
        content_layout.addWidget(toolbar)

        self._cards = _AssetCardListWidget(content)
        self._cards_pending = False
        self._cards.viewport().installEventFilter(self)
        self._cards.verticalScrollBar().valueChanged.connect(self._schedule_cards)
        self._cards.horizontalScrollBar().valueChanged.connect(self._schedule_cards)
        self._cards.setObjectName("material_asset_cards")
        self._cards.setViewMode(QListWidget.ViewMode.IconMode)
        self._cards.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._cards.setMovement(QListWidget.Movement.Static)
        self._cards.setDragEnabled(True)
        self._cards.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self._cards.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._cards.setWordWrap(True)
        self._cards.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._cards.customContextMenuRequested.connect(self._show_context_menu)
        self._cards.itemClicked.connect(self._on_item_clicked)
        self._cards.itemDoubleClicked.connect(self._on_item_double_clicked)
        self._cards.rename_requested.connect(self._begin_inline_rename)
        content_layout.addWidget(self._cards, 1)

        self._ui_scale.scale_changed.connect(self.set_ui_scale)
        self.set_assets(assets)
        self.set_ui_scale(self._ui_scale.scale)

    @property
    def assets(self) -> tuple[MaterialAsset, ...]:
        return self._assets

    @property
    def selected_asset(self) -> MaterialAsset | None:
        item = self._cards.currentItem()
        if item is None:
            return None
        asset = item.data(Qt.ItemDataRole.UserRole)
        return asset if isinstance(asset, MaterialAsset) else None

    def set_assets(self, assets: tuple[MaterialAsset, ...]) -> None:
        if not isinstance(assets, tuple):
            raise TypeError("assets must be a tuple")
        for asset in assets:
            if not isinstance(asset, MaterialAsset):
                raise TypeError("assets must contain MaterialAsset objects")
        current = set(assets)
        for asset, callback in tuple(self._preview_subscriptions.items()):
            if asset in current:
                continue
            try:
                asset.unsubscribe(callback)
            except ValueError:
                pass
            del self._preview_subscriptions[asset]
            self._preview_cache.pop(asset, None)
        for asset in assets:
            if asset not in self._preview_subscriptions:
                callback = self._on_preview_asset_changed
                asset.subscribe(callback)
                self._preview_subscriptions[asset] = callback
        self._preview_refresh_timer.stop()
        self._assets = assets
        self.refresh()

    def set_drag_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        self._cards.setDragEnabled(enabled)

    def select_asset(self, asset: MaterialAsset) -> None:
        if not isinstance(asset, MaterialAsset):
            raise TypeError("asset must be a MaterialAsset")
        for row in range(self._cards.count()):
            item = self._cards.item(row)
            if item.data(Qt.ItemDataRole.UserRole) is asset:
                self._cards.setCurrentItem(item)
                return
        raise KeyError("asset is not present in the current Asset Manager list")

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        self._root_layout.setSpacing(self._ui_scale.px(6))
        self._category_list.setFixedWidth(self._ui_scale.px(96))
        self._search.setFont(scaled_font(self._base_font, scale))
        self._cards.setFont(scaled_font(self._base_font, scale))
        self._cards.setIconSize(self._thumbnail_size())
        self._cards.setGridSize(
            QSize(
                self._ui_scale.px(self._thumbnail_base + 32),
                self._ui_scale.px(self._thumbnail_base + 48),
            ),
        )

    def refresh(self) -> None:
        query = self._search.text().strip().casefold()
        selected = self.selected_asset
        self._cards.clear()
        for asset in self._assets:
            search_text = " ".join((asset.name, asset.model_id, *asset.usage_paths)).casefold()
            if query and query not in search_text:
                continue
            item = QListWidgetItem(QIcon(), "")
            item.setData(Qt.ItemDataRole.UserRole, asset)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            item.setToolTip("\n".join(asset.usage_paths) or "Unused")
            self._cards.addItem(item)
            item.setSizeHint(
                QSize(
                    self._ui_scale.px(self._thumbnail_base + 32),
                    self._ui_scale.px(self._thumbnail_base + 48),
                ),
            )
            if asset is selected:
                self._cards.setCurrentItem(item)
        if self._cards.isVisible():
            self._realize_cards()
        else:
            self._schedule_cards()

    def _schedule_cards(self, *unused) -> None:
        del unused
        if not self._cards_pending:
            self._cards_pending = True
            QTimer.singleShot(0, self._realize_cards)

    def eventFilter(self, watched, event) -> bool:
        if (
            hasattr(self, "_cards")
            and watched is self._cards.viewport()
            and event.type() in (QEvent.Type.Resize, QEvent.Type.Show)
        ):
            self._schedule_cards()
        return super().eventFilter(watched, event)

    def _realize_cards(self) -> None:
        self._cards_pending = False
        if not self._cards.isVisible():
            return
        rect = self._cards.viewport().rect()
        from .material_preview_renderer import MaterialPreviewRenderer

        previous_renderer = MaterialPreviewRenderer._instance
        for row in range(self._cards.count()):
            item = self._cards.item(row)
            card = self._cards.itemWidget(item)
            visible = rect.intersects(self._cards.visualItemRect(item))
            if not visible:
                if card is not None:
                    self._cards.removeItemWidget(item)
                    card.deleteLater()
                continue
            if card is not None:
                continue
            asset = item.data(Qt.ItemDataRole.UserRole)
            card = _AssetCardWidget(
                asset,
                self._preview(asset),
                width=self._ui_scale.px(self._thumbnail_base + 32),
                ui_scale=self._ui_scale,
                parent=self._cards,
            )
            error = self._preview_cache[asset][2]
            if error is not None:
                item.setToolTip(item.toolTip() + "\n预览不可用：" + error)
                card.setToolTip(item.toolTip())
            self._cards.setItemWidget(item, card)
            card.rename_submitted.connect(self._commit_inline_rename)
            card.rename_cancelled.connect(self._cancel_inline_rename)
        if previous_renderer is None:
            MaterialPreviewRenderer.shutdown()

    def _show_context_menu(self, position: QPoint) -> None:
        widget = self.sender()
        asset: MaterialAsset | None = None
        if widget is self._cards:
            item = self._cards.itemAt(position)
            if item is not None:
                candidate = item.data(Qt.ItemDataRole.UserRole)
                if not isinstance(candidate, MaterialAsset):
                    raise TypeError("material card must contain a MaterialAsset")
                self._cards.setCurrentItem(item)
                asset = candidate
        menu = QMenu(self)
        if asset is None:
            add_material = menu.addAction("Add Material")
            add_material.triggered.connect(self.material_create_requested.emit)
        else:
            duplicate = menu.addAction("复制")
            duplicate.triggered.connect(
                lambda _checked=False, target=asset: self.material_duplicate_requested.emit(target),
            )
        if isinstance(widget, QWidget):
            menu.exec(widget.mapToGlobal(position))
        else:
            menu.exec(self.mapToGlobal(position))

    def _begin_inline_rename(self, asset: object) -> None:
        if not isinstance(asset, AssetRenameable):
            raise TypeError("asset does not implement AssetRenameable")
        card = self._card_for_asset(asset)
        if card is not None:
            card.begin_rename()

    def _commit_inline_rename(self, asset: object, name: str) -> None:
        if not isinstance(asset, AssetRenameable):
            raise TypeError("asset does not implement AssetRenameable")
        card = self._card_for_asset(asset)
        try:
            asset.rename(name)
        except (TypeError, ValueError) as exc:
            if card is not None:
                card.show_rename_error(str(exc))
            return
        if card is not None:
            card.finish_rename()
        self.refresh()
        self._cards.setFocus(Qt.FocusReason.OtherFocusReason)

    def _cancel_inline_rename(self, asset: object) -> None:
        card = self._card_for_asset(asset)
        if card is not None:
            card.finish_rename()

    def _card_for_asset(self, asset: object) -> _AssetCardWidget | None:
        for row in range(self._cards.count()):
            item = self._cards.item(row)
            if item.data(Qt.ItemDataRole.UserRole) is not asset:
                continue
            card = self._cards.itemWidget(item)
            return card if isinstance(card, _AssetCardWidget) else None
        return None

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        asset = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(asset, MaterialAsset):
            self.material_selected.emit(asset)

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        asset = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(asset, MaterialAsset):
            self.material_selected.emit(asset)

    def _preview(self, asset: MaterialAsset) -> QPixmap:
        from .material_preview_renderer import MaterialPreviewRenderer

        description = asset.description
        entry = self._preview_cache.get(asset)
        if entry is None or entry[0] is not description:
            error = None
            try:
                image = MaterialPreviewRenderer.get_instance().render(description)
            except (RuntimeError, ValueError, TypeError, OSError) as failure:
                error = str(failure)
                image = QImage(64, 64, QImage.Format.Format_RGBA8888)
                image.fill(QColor("#202020"))
                painter = QPainter(image)
                try:
                    painter.setPen(QColor("#e8945a"))
                    painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, "预览\n不可用")
                finally:
                    painter.end()
            entry = (description, image, error)
            self._preview_cache[asset] = entry
        size = self._thumbnail_size()
        sphere_size = (
            QSize(round(size.width() * 0.9), round(size.height() * 0.9))
            if entry[2] is None
            else size
        )
        sphere = QPixmap.fromImage(entry[1]).scaled(
            sphere_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        pixmap = QPixmap(size)
        pixmap.fill(QColor("#202020"))
        painter = QPainter(pixmap)
        try:
            painter.drawPixmap(
                (size.width() - sphere.width()) // 2,
                (size.height() - sphere.height()) // 2,
                sphere,
            )
        finally:
            painter.end()
        return pixmap

    def _on_preview_asset_changed(self, asset: MaterialAsset) -> None:
        self._preview_cache.pop(asset, None)
        self._preview_refresh_timer.start(0)

    def closeEvent(self, event) -> None:
        self._preview_refresh_timer.stop()
        _disconnect_preview_assets(self._preview_subscriptions)
        self._preview_cache.clear()
        super().closeEvent(event)

    def _thumbnail_size(self) -> QSize:
        size = self._ui_scale.px(self._thumbnail_base)
        return QSize(size, size)

    def _increase_thumbnail_size(self) -> None:
        self._thumbnail_base = min(160, self._thumbnail_base + 16)
        self.set_ui_scale(self._ui_scale.scale)
        self.refresh()

    def _decrease_thumbnail_size(self) -> None:
        self._thumbnail_base = max(48, self._thumbnail_base - 16)
        self.set_ui_scale(self._ui_scale.scale)
        self.refresh()


def _asset_tile_preview(kind: str, size: QSize) -> QPixmap:
    pixmap = QPixmap(size)
    pixmap.fill(QColor("#252a31"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if kind == "folder":
        painter.setBrush(QBrush(QColor("#C08A3E")))
        painter.setPen(QPen(QColor("#E0B467"), 1.0))
        painter.drawRoundedRect(QRectF(12, 28, size.width() - 24, 54), 5, 5)
        painter.drawRoundedRect(QRectF(18, 20, 34, 18), 4, 4)
    else:
        if kind == "usd":
            color_hex, badge = "#4A76A8", "USD"
        elif kind == "gaussian":
            color_hex, badge = "#8E57B5", "3DGS"
        else:
            color_hex, badge = "#4E9A64", "PY"
        color = QColor(color_hex)
        painter.setBrush(QBrush(color))
        painter.setPen(QPen(QColor("#D8E0EA"), 1.0))
        painter.drawRoundedRect(QRectF(16, 12, size.width() - 32, size.height() - 24), 6, 6)
        painter.setPen(QPen(QColor("#FFFFFF")))
        painter.drawText(
            QRectF(0, 0, size.width(), size.height()),
            Qt.AlignmentFlag.AlignCenter,
            badge,
        )
    painter.end()
    return pixmap


class _AssetFileTileWidget(QWidget):
    def __init__(
        self,
        asset: AssetDesc,
        *,
        width: int,
        ui_scale: UiScaleController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._asset = asset
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        base_font = QFont("Sans Serif")
        base_font.setPixelSize(13)
        layout = QVBoxLayout(self)
        pad = ui_scale.px(2)
        layout.setContentsMargins(pad, pad, pad, pad)
        layout.setSpacing(pad)
        thumbnail_size = QSize(ui_scale.px(88), ui_scale.px(88))
        preview = QLabel(self)
        preview.setObjectName("asset_file_tile_preview")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumbnail = _asset_tile_preview(asset.kind, thumbnail_size)
        preview.setPixmap(self._thumbnail)
        preview.setFixedSize(thumbnail_size)
        layout.addWidget(preview, 0, Qt.AlignmentFlag.AlignHCenter)
        title = QLabel(self)
        title.setObjectName("asset_file_tile_name")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(False)
        title.setToolTip(asset.path)
        title.setFixedHeight(ui_scale.px(18))
        title.setFont(scaled_font(base_font, ui_scale.scale))
        title.setText(
            title.fontMetrics().elidedText(
                asset.name,
                Qt.TextElideMode.ElideRight,
                width - ui_scale.px(4),
            ),
        )
        layout.addWidget(title)
        kind_label = QLabel(asset.kind.upper(), self)
        kind_label.setObjectName("asset_file_tile_kind")
        kind_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kind_label.setFixedHeight(ui_scale.px(16))
        kind_font = scaled_font(base_font, ui_scale.scale)
        kind_font.setPixelSize(max(10, round(kind_font.pixelSize() * 0.85)))
        kind_label.setFont(kind_font)
        kind_label.setStyleSheet("color: #858c96;")
        layout.addWidget(kind_label)
        self.setFixedWidth(width)
        self.setFixedHeight(ui_scale.px(88 + 4 + 18 + 16 + 4))

    def drag_thumbnail(self) -> QPixmap:
        return QPixmap(self._thumbnail)


@dataclass
class _AssetTreeNode:
    value: FavouriteRoot | AssetDesc | None
    parent: "_AssetTreeNode | None"
    node_kind: str = "root"
    children: list["_AssetTreeNode"] | None = None


class QtAssetNavigationModel(QAbstractItemModel):
    """Adapt v0.7 Asset/Favourite/FavouriteRoot navigation to a QTreeView."""

    def __init__(self, manager: AssetManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if not isinstance(manager, AssetManager):
            raise TypeError("manager must be an AssetManager")
        self._manager = manager
        self._root = _AssetTreeNode(None, None)
        self._manager.subscribe(self._on_manager_changed)

    @property
    def manager(self) -> AssetManager:
        return self._manager

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid() and parent.column() != 0:
            return 0
        return len(self._ensure_children(self._node_from_index(parent)))

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        del parent
        return 1

    def index(self, row: int, column: int, parent: QModelIndex = QModelIndex()) -> QModelIndex:
        if row < 0 or column != 0:
            return QModelIndex()
        children = self._ensure_children(self._node_from_index(parent))
        if row >= len(children):
            return QModelIndex()
        return self.createIndex(row, column, children[row])

    def parent(self, index: QModelIndex) -> QModelIndex:
        if not index.isValid():
            return QModelIndex()
        node = self._node_from_index(index)
        parent = node.parent
        if parent is None or parent is self._root:
            return QModelIndex()
        grandparent = parent.parent
        if grandparent is None:
            return QModelIndex()
        row = self._ensure_children(grandparent).index(parent)
        return self.createIndex(row, 0, parent)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if not index.isValid():
            return None
        node = self._node_from_index(index)
        value = node.value
        if role == Qt.ItemDataRole.DisplayRole:
            if node.node_kind in {"material", "asset", "favourite"}:
                return node.node_kind.capitalize()
            return None if value is None else value.name
        if role == Qt.ItemDataRole.ToolTipRole:
            if node.node_kind == "material":
                return "Scene materials"
            if node.node_kind == "asset":
                return "Registered asset locations"
            if node.node_kind == "favourite":
                return "Favourite asset roots"
            return None if value is None else value.path
        if role == Qt.ItemDataRole.UserRole:
            return value
        if role == Qt.ItemDataRole.UserRole + 1:
            return node.node_kind
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def refresh(self) -> None:
        self.beginResetModel()
        self._root.children = None
        self.endResetModel()

    def _node_from_index(self, index: QModelIndex) -> _AssetTreeNode:
        if not index.isValid():
            return self._root
        node = index.internalPointer()
        if not isinstance(node, _AssetTreeNode):
            raise TypeError("invalid Asset tree model index")
        return node

    def _ensure_children(self, node: _AssetTreeNode) -> list[_AssetTreeNode]:
        if node.children is not None:
            return node.children
        if node.node_kind == "root":
            node.children = [
                _AssetTreeNode(None, node, "material"),
                _AssetTreeNode(None, node, "asset"),
            ]
        elif node.node_kind == "asset":
            node.children = [_AssetTreeNode(None, node, "favourite")]
        elif node.node_kind == "favourite":
            node.children = [
                _AssetTreeNode(value, node, "favourite_root")
                for value in self._manager.asset_library.favourite_roots
            ]
        elif isinstance(node.value, (FavouriteRoot, AssetDesc)):
            node.children = [
                _AssetTreeNode(value, node, "directory")
                for value in self._manager.asset_library.list_children(node.value)
                if value.is_directory
            ]
        else:
            node.children = []
        return node.children

    def index_for_value(self, value: FavouriteRoot | AssetDesc) -> QModelIndex:
        def visit(parent: QModelIndex) -> QModelIndex:
            for row in range(self.rowCount(parent)):
                index = self.index(row, 0, parent)
                if index.data(Qt.ItemDataRole.UserRole) == value:
                    return index
                if self.hasChildren(index):
                    result = visit(index)
                    if result.isValid():
                        return result
            return QModelIndex()

        return visit(QModelIndex())

    def _on_manager_changed(self, _manager: AssetManager) -> None:
        self.refresh()


class QtAssetManagerWidget(QWidget):
    """Material/Asset category container backed by one v0.7 AssetManager."""

    material_selected = Signal(object)
    material_create_requested = Signal()
    material_duplicate_requested = Signal(object)
    asset_selected = Signal(object)

    def __init__(
        self,
        asset_manager: AssetManager,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(asset_manager, AssetManager):
            raise TypeError("asset_manager must be an AssetManager")
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._manager = asset_manager
        self._ui_scale = ui_scale
        self._asset_directory_chain: tuple[FavouriteRoot | AssetDesc, ...] = ()
        self.setObjectName("asset_manager")

        self._root_layout = QHBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)

        self._asset_model = QtAssetNavigationModel(asset_manager, self)
        self._asset_tree = QTreeView(self)
        self._asset_tree.setObjectName("asset_manager_navigation")
        self._asset_tree.setHeaderHidden(True)
        self._asset_tree.setUniformRowHeights(True)
        self._asset_tree.setMinimumWidth(self._ui_scale.px(150))
        self._asset_tree.setModel(self._asset_model)
        self._asset_tree.clicked.connect(self._on_asset_clicked)
        self._root_layout.addWidget(self._asset_tree)

        self._pages = QStackedWidget(self)
        self._pages.setObjectName("asset_manager_pages")
        self._material_widget = QtMaterialAssetManagerWidget(
            asset_manager.material_assets,
            ui_scale=ui_scale,
        )
        material_categories = self._material_widget.findChild(
            QListWidget,
            "material_asset_categories",
        )
        if material_categories is not None:
            material_categories.hide()
        self._material_widget.material_selected.connect(self._on_material_selected)
        self._material_widget.material_create_requested.connect(
            self.material_create_requested.emit,
        )
        self._material_widget.material_duplicate_requested.connect(
            self.material_duplicate_requested.emit,
        )
        self._pages.addWidget(self._material_widget)

        content = QWidget(self)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        self._asset_breadcrumb = QWidget(content)
        self._asset_breadcrumb.setObjectName("asset_manager_breadcrumb")
        self._asset_breadcrumb_layout = QHBoxLayout(self._asset_breadcrumb)
        self._asset_breadcrumb_layout.setContentsMargins(0, 0, 0, 0)
        self._asset_breadcrumb_layout.setSpacing(self._ui_scale.px(2))
        content_layout.addWidget(self._asset_breadcrumb)
        self._asset_cards = _AssetFileCardListWidget(content)
        self._asset_cards.setObjectName("asset_manager_cards")
        self._asset_cards.setViewMode(QListWidget.ViewMode.IconMode)
        self._asset_cards.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._asset_cards.setMovement(QListWidget.Movement.Static)
        self._asset_cards.setDragEnabled(True)
        self._asset_cards.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self._asset_cards.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._asset_cards.setWordWrap(True)
        self._asset_cards.itemClicked.connect(self._on_asset_card_clicked)
        self._asset_cards.itemDoubleClicked.connect(self._on_asset_card_double_clicked)
        content_layout.addWidget(self._asset_cards, 1)
        self._pages.addWidget(content)
        self._root_layout.addWidget(self._pages, 1)

        self._manager.subscribe(self._on_manager_changed)
        self._ui_scale.scale_changed.connect(self.set_ui_scale)
        self._pages.setCurrentIndex(0 if asset_manager.active_category == "materials" else 1)
        self._select_initial_navigation_node(asset_manager.active_category)
        self.set_ui_scale(self._ui_scale.scale)
        self._rebuild_asset_breadcrumb(())

    @property
    def manager(self) -> AssetManager:
        return self._manager

    @property
    def navigation_model(self) -> QtAssetNavigationModel:
        return self._asset_model

    @property
    def selected_asset(self) -> MaterialAsset | None:
        return self._material_widget.selected_asset

    def set_assets(self, assets: tuple[MaterialAsset, ...]) -> None:
        self._manager.set_material_assets(assets)

    def select_asset(self, asset: MaterialAsset) -> None:
        self._material_widget.select_asset(asset)

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        self._root_layout.setSpacing(self._ui_scale.px(6))
        navigation_font = QFont("Sans Serif")
        navigation_font.setPixelSize(13)
        navigation_font = scaled_font(navigation_font, scale)
        self._asset_tree.setFont(navigation_font)
        row_height = self._ui_scale.px(27)
        self._asset_tree.setStyleSheet(
            "QTreeView { color: #d0d0d0; } "
            f"QTreeView::item {{ height: {row_height}px; padding: 0px 4px; }}",
        )
        self._asset_tree.setIndentation(self._ui_scale.px(18))
        self._asset_cards.setFont(navigation_font)
        self._asset_breadcrumb_layout.setSpacing(self._ui_scale.px(2))
        self._asset_cards.setGridSize(QSize(self._ui_scale.px(120), self._ui_scale.px(132)))

    def _expand_favourite(self) -> None:
        asset_index = self._asset_model.index(1, 0)
        if not asset_index.isValid():
            return
        self._asset_tree.expand(asset_index)
        favourite_index = self._asset_model.index(0, 0, asset_index)
        if favourite_index.isValid():
            self._asset_tree.expand(favourite_index)

    def _select_initial_navigation_node(self, category: AssetCategory) -> None:
        row = 0 if category == "materials" else 1
        index = self._asset_model.index(row, 0)
        if index.isValid():
            self._asset_tree.setCurrentIndex(index)
        if category == "assets":
            self._expand_favourite()

    def _on_asset_clicked(self, index: QModelIndex) -> None:
        value = index.data(Qt.ItemDataRole.UserRole)
        node_kind = index.data(Qt.ItemDataRole.UserRole + 1)
        if node_kind == "material":
            self._manager.set_category("materials")
            self._pages.setCurrentIndex(0)
            return
        if node_kind == "asset":
            self._manager.set_category("assets")
            self._pages.setCurrentIndex(1)
            self._expand_favourite()
            return
        if node_kind == "favourite":
            self._manager.set_category("assets")
            self._pages.setCurrentIndex(1)
            return
        if node_kind == "favourite_root" and isinstance(value, FavouriteRoot):
            self._manager.set_category("assets")
            self._pages.setCurrentIndex(1)
            self._show_asset_directory(value)
            return
        if node_kind == "directory" and isinstance(value, AssetDesc) and value.is_directory:
            self._show_asset_directory(value)

    def _on_asset_card_clicked(self, item: QListWidgetItem) -> None:
        value = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(value, AssetDesc):
            raise TypeError("Asset tile must contain an AssetDesc")
        if value.is_directory:
            return
        self._select_asset(value)

    def _on_asset_card_double_clicked(self, item: QListWidgetItem) -> None:
        value = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(value, AssetDesc):
            raise TypeError("Asset tile must contain an AssetDesc")
        if value.is_directory:
            self._show_asset_directory(value)
            return
        self._select_asset(value)

    def _select_asset(self, asset: AssetDesc) -> None:
        self._manager.select_item(asset)
        self.asset_selected.emit(asset)

    def _show_asset_directory(self, parent: FavouriteRoot | AssetDesc) -> None:
        chain = (parent,) if isinstance(parent, FavouriteRoot) else self._directory_chain_for(parent)
        self._asset_directory_chain = chain
        self._rebuild_asset_breadcrumb(chain)
        self._reveal_navigation_value(parent)
        self._asset_cards.clear()
        for asset in self._manager.asset_library.list_children(parent):
            item = QListWidgetItem("")
            item.setData(Qt.ItemDataRole.UserRole, asset)
            item.setToolTip(asset.path)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            self._asset_cards.addItem(item)
            width = self._ui_scale.px(120)
            card = _AssetFileTileWidget(
                asset,
                width=width,
                ui_scale=self._ui_scale,
                parent=self._asset_cards,
            )
            item.setSizeHint(QSize(width, self._ui_scale.px(132)))
            self._asset_cards.setItemWidget(item, card)

    def _directory_chain_for(self, directory: AssetDesc) -> tuple[FavouriteRoot | AssetDesc, ...]:
        for index, value in enumerate(self._asset_directory_chain):
            if isinstance(value, AssetDesc) and value.asset_id == directory.asset_id:
                return self._asset_directory_chain[: index + 1]
        root = next(
            item
            for item in self._manager.asset_library.favourite_roots
            if item.root_id == directory.root_id
        )
        return self._asset_directory_chain_for_path(root, directory)

    def _asset_directory_chain_for_path(
        self,
        root: FavouriteRoot,
        directory: AssetDesc,
    ) -> tuple[FavouriteRoot | AssetDesc, ...]:
        if directory.parent_id is None:
            return (root, directory)
        parent = self._find_directory(root, directory.parent_id)
        if parent is None:
            return (root, directory)
        return (*self._asset_directory_chain_for_path(root, parent), directory)

    def _find_directory(self, root: FavouriteRoot | AssetDesc, asset_id: str) -> AssetDesc | None:
        for child in self._manager.asset_library.list_children(root):
            if child.asset_id == asset_id:
                return child
            if child.is_directory:
                result = self._find_directory(child, asset_id)
                if result is not None:
                    return result
        return None

    def _rebuild_asset_breadcrumb(self, chain: tuple[FavouriteRoot | AssetDesc, ...]) -> None:
        while self._asset_breadcrumb_layout.count():
            item = self._asset_breadcrumb_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        labels = ["Asset", "Favourite"]
        labels.extend(
            value.path if isinstance(value, FavouriteRoot) else value.name
            for value in chain
        )
        for index, label in enumerate(labels):
            if index:
                separator = QLabel("/", self._asset_breadcrumb)
                separator.setStyleSheet("color: #858c96;")
                self._asset_breadcrumb_layout.addWidget(separator)
            button = QPushButton(label, self._asset_breadcrumb)
            button.setFlat(True)
            button.setObjectName("asset_manager_breadcrumb_button")
            breadcrumb_font = QFont("Sans Serif")
            breadcrumb_font.setPixelSize(13)
            button.setFont(scaled_font(breadcrumb_font, self._ui_scale.scale))
            button.setToolTip(chain[index - 2].path if index >= 2 else label)
            button.clicked.connect(
                lambda _checked=False, target=index: self._on_breadcrumb_clicked(target),
            )
            self._asset_breadcrumb_layout.addWidget(button)
        self._asset_breadcrumb_layout.addStretch(1)

    def _on_breadcrumb_clicked(self, index: int) -> None:
        if index < 2:
            self._asset_cards.clear()
            self._asset_directory_chain = ()
            self._rebuild_asset_breadcrumb(())
            return
        self._show_asset_directory(self._asset_directory_chain[index - 2])

    def _reveal_navigation_value(self, value: FavouriteRoot | AssetDesc) -> None:
        index = self._asset_model.index_for_value(value)
        if not index.isValid():
            return
        parents: list[QModelIndex] = []
        parent = index.parent()
        while parent.isValid():
            parents.append(parent)
            parent = parent.parent()
        for ancestor in reversed(parents):
            self._asset_tree.expand(ancestor)
        self._asset_tree.setCurrentIndex(index)

    def _on_material_selected(self, asset: MaterialAsset) -> None:
        self._manager.select_item(asset)
        self.material_selected.emit(asset)

    def _on_manager_changed(self, manager: AssetManager) -> None:
        self._material_widget.set_assets(manager.material_assets)
        row = 0 if manager.active_category == "materials" else 1
        self._pages.setCurrentIndex(row)
        self._select_initial_navigation_node(manager.active_category)

    def closeEvent(self, event) -> None:
        self._material_widget.close()
        try:
            self._manager.unsubscribe(self._on_manager_changed)
        except ValueError:
            pass
        try:
            self._asset_model._manager.unsubscribe(self._asset_model._on_manager_changed)
        except ValueError:
            pass
        super().closeEvent(event)


__all__ = [
    "ASSET_DRAG_MIME",
    "QtAssetManagerWidget",
    "QtAssetNavigationModel",
    "QtMaterialAssetManagerWidget",
    "resolve_asset_drag_token",
]
