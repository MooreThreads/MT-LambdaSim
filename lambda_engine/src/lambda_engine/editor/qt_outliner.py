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

"""Qt adapter for the LambdaEngine v0.7 Scene/Entity Outliner."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import math

from PySide6.QtCore import (
    QAbstractItemModel,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QMenu,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ..ui.ui_scale import UiScaleController, scaled_font
from .light_gizmo import LIGHT_KIND_LABELS
from .outliner import (
    OutlinerNode,
    OutlinerSnapshot,
    PrimSelection,
    SceneOutliner,
)

_TREE_BACKGROUND = "#2d2d2d"
_ALTERNATE_ROW_BACKGROUND = "#343434"
_CATEGORY_BACKGROUND = "#292929"
_HEADER_BACKGROUND = "#3a3a3a"
_SELECTED_BACKGROUND = "#68552f"
_TEXT_COLOR = "#d0d0d0"
_BORDER_COLOR = "#111111"
_SEPARATOR_COLOR = "#666666"
_ROW_HEIGHT = 27
_ICON_SIZE = 22


def _tree_style(row_height: int, item_padding: int, header_padding: int) -> str:
    return f"""
QTreeView {{
    background-color: {_TREE_BACKGROUND};
    alternate-background-color: {_ALTERNATE_ROW_BACKGROUND};
    color: {_TEXT_COLOR};
    border: 1px solid {_BORDER_COLOR};
    selection-background-color: {_SELECTED_BACKGROUND};
    selection-color: {_TEXT_COLOR};
    show-decoration-selected: 1;
}}
QTreeView::item {{
    height: {row_height}px;
    padding: 0px {item_padding}px;
    border: 0px;
}}
QTreeView::item:selected {{
    background-color: {_SELECTED_BACKGROUND};
    color: {_TEXT_COLOR};
}}
QHeaderView::section {{
    background-color: {_HEADER_BACKGROUND};
    color: {_TEXT_COLOR};
    border: 0px;
    border-right: 1px solid {_SEPARATOR_COLOR};
    border-bottom: 1px solid {_BORDER_COLOR};
    padding: 0px {header_padding}px;
    height: {row_height}px;
}}
"""


class _OutlinerTreeView(QTreeView):
    """Tree view forwarding F-key framing requests."""

    frame_requested = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_F:
            self.frame_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _OutlinerItemDelegate(QStyledItemDelegate):
    """Apply category row backgrounds cleanly."""

    def paint(self, painter, option, index) -> None:
        styled_option = QStyleOptionViewItem(option)
        self.initStyleOption(styled_option, index)
        background = index.data(Qt.ItemDataRole.BackgroundRole)
        if isinstance(background, QColor):
            if option.state & QStyle.StateFlag.State_Selected:
                background = QColor(_SELECTED_BACKGROUND)
            painter.save()
            painter.fillRect(option.rect, QBrush(background))
            styled_option.backgroundBrush = QBrush()
            style = styled_option.widget.style()
            style.drawControl(
                QStyle.ControlElement.CE_ItemViewItem,
                styled_option,
                painter,
                styled_option.widget,
            )
            painter.restore()
            return
        super().paint(painter, styled_option, index)


def _make_node_icon(kind: str) -> QIcon:
    pixel_ratio = 2 if kind in ("scene", "camera", "xform", "mesh", "light") else 1
    pixmap = QPixmap(_ICON_SIZE * pixel_ratio, _ICON_SIZE * pixel_ratio)
    pixmap.setDevicePixelRatio(pixel_ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(_ICON_SIZE / 16.0, _ICON_SIZE / 16.0)

    if kind == "scene":
        painter.setPen(QPen(QColor("#e8b85a"), 1.25))
        painter.setBrush(QBrush(QColor(232, 184, 90, 48)))
        painter.drawEllipse(QRectF(2.0, 2.0, 12.0, 12.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QRectF(5.0, 2.0, 6.0, 12.0))
        painter.drawLine(QPointF(2.2, 8.0), QPointF(13.8, 8.0))
    elif kind == "light":
        painter.setPen(QPen(QColor("#f5c242"), 1.3))
        painter.setBrush(QBrush(QColor("#ffda66")))
        painter.drawEllipse(QRectF(5.2, 5.2, 5.6, 5.6))
        for step in range(8):
            angle = step * (math.pi / 4.0)
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            painter.drawLine(
                QPointF(8.0 + cos_a * 4.4, 8.0 + sin_a * 4.4),
                QPointF(8.0 + cos_a * 6.8, 8.0 + sin_a * 6.8),
            )
    elif kind == "camera":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#c2c2c2"))
        painter.drawPolygon(QPolygonF((QPointF(1, 6), QPointF(5, 4), QPointF(11, 6), QPointF(7, 8))))
        painter.setBrush(QColor("#777777"))
        painter.drawPolygon(QPolygonF((QPointF(1, 6), QPointF(7, 8), QPointF(7, 15), QPointF(1, 13))))
        painter.setBrush(QColor("#484848"))
        painter.drawPolygon(QPolygonF((QPointF(7, 8), QPointF(11, 6), QPointF(11, 13), QPointF(7, 15))))
        painter.setBrush(QColor("#919191"))
        painter.drawEllipse(QRectF(6.5, 6, 7, 8.2))
        painter.setBrush(QColor("#282828"))
        painter.drawEllipse(QRectF(9, 7.6, 5, 6.2))
    elif kind == "mesh":
        painter.setPen(QPen(QColor(181, 217, 255, 102), 1.0))
        painter.setBrush(QBrush(QColor("#4d83b8")))
        painter.drawPolygon(
            QPolygonF((QPointF(8, 3.5), QPointF(15, 8), QPointF(8, 12.5), QPointF(1, 8))),
        )
        painter.setPen(QPen(QColor(214, 233, 252, 102), 0.6))
        painter.drawLine(QPointF(4.5, 5.75), QPointF(11.5, 10.25))
        painter.drawLine(QPointF(11.5, 5.75), QPointF(4.5, 10.25))
    elif kind == "xform":
        origin = QPointF(8, 10)
        axes = (
            ("#f04b35", QPointF(12.3, 12.5), (QPointF(15, 14), QPointF(10.7, 13.7), QPointF(12.7, 10.4))),
            ("#61d947", QPointF(8, 3.2), (QPointF(8, 0.8), QPointF(6.3, 3.8), QPointF(9.7, 3.8))),
            ("#4ea5ed", QPointF(3.7, 12.5), (QPointF(1, 14), QPointF(3.3, 10.4), QPointF(5.3, 13.7))),
        )
        for color, shaft_end, arrowhead in axes:
            painter.setPen(QPen(QColor(color), 1.25))
            painter.drawLine(origin, shaft_end)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawPolygon(QPolygonF(arrowhead))
    elif kind == "entity":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#dedede")))
        painter.drawEllipse(QRectF(2, 2, 12, 12))
    else:
        painter.setPen(QPen(QColor("#b0b0b0"), 1.0))
        painter.setBrush(QBrush(QColor("#666666")))
        painter.drawRect(QRectF(3, 3, 10, 10))

    painter.end()
    icon = QIcon(pixmap)
    if kind in ("scene", "camera", "xform", "mesh", "light"):
        icon.addPixmap(pixmap, QIcon.Mode.Active)
        icon.addPixmap(pixmap, QIcon.Mode.Selected)
    return icon


class QtSceneOutlinerModel(QAbstractItemModel):
    """Expose a v0.7 OutlinerSnapshot through Qt's tree model API."""

    COLUMN_NAME = 0
    COLUMN_TYPE = 1
    NODE_KEY_ROLE = Qt.ItemDataRole.UserRole

    def __init__(
        self,
        snapshot: OutlinerSnapshot | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._snapshot = snapshot or OutlinerSnapshot(roots=(), nodes=())
        self._nodes = {node.key: node for node in self._snapshot.nodes}
        self._icons = {
            kind: _make_node_icon(kind)
            for kind in ("scene", "entity", "light", "xform", "mesh", "camera", "other")
        }

    @property
    def snapshot(self) -> OutlinerSnapshot:
        return self._snapshot

    def set_snapshot(self, snapshot: OutlinerSnapshot) -> None:
        if not isinstance(snapshot, OutlinerSnapshot):
            raise TypeError("snapshot must be an OutlinerSnapshot")
        self.beginResetModel()
        self._snapshot = snapshot
        self._nodes = {node.key: node for node in snapshot.nodes}
        self.endResetModel()

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        del parent
        return 2

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if not parent.isValid():
            return len(self._snapshot.roots)
        node = self._node_from_index(parent)
        return len(node.children)

    def index(
        self,
        row: int,
        column: int,
        parent: QModelIndex = QModelIndex(),
    ) -> QModelIndex:
        if row < 0 or column < 0 or column >= self.columnCount(parent):
            return QModelIndex()
        keys = (
            self._snapshot.roots
            if not parent.isValid()
            else self._node_from_index(parent).children
        )
        if row >= len(keys):
            return QModelIndex()
        return self.createIndex(row, column, keys[row])

    def parent(self, index: QModelIndex) -> QModelIndex:
        if not index.isValid():
            return QModelIndex()
        node = self._node_from_index(index)
        if node.parent_key is None:
            return QModelIndex()
        parent_node = self._nodes[node.parent_key]
        row = self._row_for_key(parent_node.key)
        return self.createIndex(row, 0, parent_node.key)

    def data(
        self,
        index: QModelIndex,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if not index.isValid():
            return None
        node = self._node_from_index(index)
        if role == int(Qt.ItemDataRole.DisplayRole):
            if index.column() == self.COLUMN_NAME:
                return node.name
            if index.column() == self.COLUMN_TYPE:
                return node.type_name
        if (
            role == int(Qt.ItemDataRole.DecorationRole)
            and index.column() == self.COLUMN_NAME
        ):
            if node.kind == "category":
                return None
            icon_kind = "camera" if node.type_name == "Camera" else node.kind
            return self._icons[icon_kind]
        if (
            role == int(Qt.ItemDataRole.BackgroundRole)
            and node.kind == "category"
        ):
            return QColor(_CATEGORY_BACKGROUND)
        if role == int(Qt.ItemDataRole.ToolTipRole):
            return f"{node.type_name}\n{node.path}"
        if role == int(self.NODE_KEY_ROLE):
            return node.key
        return None

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if (
            orientation != Qt.Orientation.Horizontal
            or role != int(Qt.ItemDataRole.DisplayRole)
        ):
            return None
        return ("Name", "Type")[section] if section in (0, 1) else None

    def hasChildren(self, parent: QModelIndex = QModelIndex()) -> bool:
        return self.rowCount(parent) > 0

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        flags = super().flags(index)
        if not index.isValid():
            return flags
        node = self._node_from_index(index)
        if node.kind == "category":
            return flags & ~Qt.ItemFlag.ItemIsSelectable
        return flags

    def node_for_index(self, index: QModelIndex) -> OutlinerNode:
        return self._node_from_index(index)

    def index_for_key(self, key: str) -> QModelIndex:
        node = self._nodes[key]
        row = self._row_for_key(key)
        if node.parent_key is None:
            return self.index(row, 0)
        parent_index = self.index_for_key(node.parent_key)
        return self.index(row, 0, parent_index)

    def _node_from_index(self, index: QModelIndex) -> OutlinerNode:
        key = index.internalPointer()
        if not isinstance(key, str) or key not in self._nodes:
            raise KeyError("QModelIndex does not reference an OutlinerNode")
        return self._nodes[key]

    def _row_for_key(self, key: str) -> int:
        node = self._nodes[key]
        siblings = (
            self._snapshot.roots
            if node.parent_key is None
            else self._nodes[node.parent_key].children
        )
        return siblings.index(key)


class QtSceneOutlinerWidget(QWidget):
    """Persistent Qt widget for the v0.7 Scene Outliner Pane."""

    selection_changed = Signal(object)
    prim_selected = Signal(object)
    frame_requested = Signal(object)
    add_light_requested = Signal(str)

    def __init__(
        self,
        outliner: SceneOutliner,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not isinstance(outliner, SceneOutliner):
            raise TypeError("outliner must be a SceneOutliner")
        super().__init__(parent)
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self.setObjectName("scene_outliner_widget")
        self._outliner = outliner
        self._ui_scale = ui_scale
        self._add_light_enabled_query: Callable[[], bool] | None = None
        self._model = QtSceneOutlinerModel(outliner.snapshot(), self)
        self._tree = _OutlinerTreeView(self)
        self._tree.setObjectName("scene_outliner_tree")
        self._tree.setModel(self._model)
        self._tree.setItemDelegate(_OutlinerItemDelegate(self._tree))
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tree.setUniformRowHeights(True)
        self._tree.setAlternatingRowColors(True)
        self._tree.setHeaderHidden(False)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._on_context_menu_requested)
        self._tree.header().setStretchLastSection(False)
        self._tree.header().setSectionResizeMode(
            QtSceneOutlinerModel.COLUMN_NAME,
            QHeaderView.ResizeMode.Stretch,
        )
        self._tree.header().setSectionResizeMode(
            QtSceneOutlinerModel.COLUMN_TYPE,
            QHeaderView.ResizeMode.ResizeToContents,
        )
        self._tree.selectionModel().selectionChanged.connect(
            self._on_selection_changed,
        )
        self._tree.frame_requested.connect(self._on_frame_requested)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._tree)
        self.set_ui_scale(self._ui_scale.scale)
        self._expand_default_roots()

    @staticmethod
    def _outliner_font(pixel_size: int = 13) -> QFont:
        font = QFont("Sans Serif")
        font.setPixelSize(pixel_size)
        return font

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        self._tree.setStyleSheet(
            _tree_style(
                self._ui_scale.px(_ROW_HEIGHT),
                self._ui_scale.px(4),
                self._ui_scale.px(8),
            ),
        )
        font = scaled_font(self._outliner_font(), self._ui_scale.scale)
        self._tree.setFont(font)
        self._tree.header().setFont(font)
        icon_size = self._ui_scale.px(_ICON_SIZE)
        self._tree.setIconSize(QSize(icon_size, icon_size))
        self._tree.setIndentation(self._ui_scale.px(18))
        self._tree.header().setFixedHeight(self._ui_scale.px(_ROW_HEIGHT))

    @property
    def model(self) -> QtSceneOutlinerModel:
        return self._model

    @property
    def tree(self) -> QTreeView:
        return self._tree

    def set_add_light_enabled_query(
        self,
        query: Callable[[], bool] | None,
    ) -> None:
        if query is not None and not callable(query):
            raise TypeError("query must be callable or None")
        self._add_light_enabled_query = query

    def build_context_menu(self, index: QModelIndex) -> QMenu | None:
        """Build the Outliner context menu for a given tree index, or None."""
        if not index.isValid():
            return None
        node = self._model.node_for_index(index)
        if node.key != "category:lights" and node.kind != "light":
            return None
        enabled = (
            True
            if self._add_light_enabled_query is None
            else bool(self._add_light_enabled_query())
        )
        menu = QMenu(self)
        menu.setFont(self._tree.font())
        add_menu = menu.addMenu("Add Light")
        add_menu.setFont(self._tree.font())
        for kind, label in LIGHT_KIND_LABELS:
            action = add_menu.addAction(label)
            action.setEnabled(enabled)
            action.triggered.connect(partial(self.add_light_requested.emit, kind))
        return menu

    def _on_context_menu_requested(self, pos: QPoint) -> None:
        menu = self.build_context_menu(self._tree.indexAt(pos))
        if menu is None:
            return
        try:
            menu.exec(self._tree.viewport().mapToGlobal(pos))
        finally:
            menu.deleteLater()

    def set_snapshot(self, snapshot: OutlinerSnapshot) -> None:
        self._model.set_snapshot(snapshot)
        self._expand_default_roots()

    def _expand_default_roots(self) -> None:
        node_keys = self._model.snapshot.node_keys
        for key in ("scene:root", "category:geometry", "category:lights"):
            if key in node_keys:
                self._tree.expand(self._model.index_for_key(key))

    def _find_node_for_selection(self, selection: PrimSelection) -> OutlinerNode | None:
        for node in self._model.snapshot.nodes:
            if node.kind == "category":
                continue
            if (
                node.entity is selection.entity
                and node.xform_node_id == selection.xform_node_id
            ):
                return node
        return None

    def set_selected(self, selection: PrimSelection | None) -> None:
        self.focus_selection(selection)

    def focus_selection(self, selection: PrimSelection | None) -> None:
        if selection is None:
            selection_model = self._tree.selectionModel()
            if selection_model is None:
                return
            blocker = QSignalBlocker(selection_model)
            try:
                self._tree.clearSelection()
                self._tree.setCurrentIndex(QModelIndex())
            finally:
                del blocker
            self._emit_selection(None)
            return
        node = self._find_node_for_selection(selection)
        if node is None:
            raise KeyError("selection is not present in the current OutlinerSnapshot")
        index = self._model.index_for_key(node.key)
        parent = index.parent()
        while parent.isValid():
            self._tree.expand(parent)
            parent = parent.parent()
        selection_model = self._tree.selectionModel()
        if selection_model is None:
            raise RuntimeError("Outliner tree has no selection model")
        blocker = QSignalBlocker(selection_model)
        try:
            self._tree.setCurrentIndex(index)
            self._tree.scrollTo(index)
        finally:
            del blocker
        self._emit_selection(selection)

    def _emit_selection(self, selection: PrimSelection | None) -> None:
        self.selection_changed.emit(selection)
        self.prim_selected.emit(selection)

    def _on_selection_changed(self, selected, deselected) -> None:
        del deselected
        self._emit_selection(self._selection_from_indexes(selected.indexes()))

    def _on_frame_requested(self) -> None:
        selection_model = self._tree.selectionModel()
        indexes = (
            () if selection_model is None else tuple(selection_model.selectedRows())
        )
        self.frame_requested.emit(self._selection_from_indexes(indexes))

    def _selection_from_indexes(self, indexes) -> PrimSelection | None:
        if not indexes:
            return None
        node = self._model.node_for_index(indexes[0])
        if node.kind == "category":
            return None
        return PrimSelection(
            entity=node.entity,
            xform_node_id=node.xform_node_id,
            prim_path=node.path,
            node_kind=node.kind,
            view_ids=node.view_ids,
            canonical_path=node.canonical_path,
        )


__all__ = [
    "QtSceneOutlinerModel",
    "QtSceneOutlinerWidget",
]
