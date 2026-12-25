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

"""Qt projection for the Qt-independent tab pane layout model."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QAction, QColor, QCursor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QMenu,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .tab_pane import (
    DropPreview,
    DropZone,
    SplitOrientation,
    TabPaneContainer,
    TabPaneDragSession,
    TabPaneLayout,
    TabPaneLayoutNode,
    TabPaneType,
)
from .ui_scale import UiScaleController, scaled_font


_TAB_PANE_CONTAINER_BACKGROUND = "#1e1e1e"
_TAB_PANE_CONTENT_BACKGROUND = "#2a2a2a"
_TAB_PANE_INACTIVE_BACKGROUND = "#242424"
_TAB_PANE_TOP_INSET_PIXELS = 3
_TAB_PANE_TAB_GAP_PIXELS = 3
_TAB_PANE_ADD_GLYPH_SCALE = 1.2
_TAB_PANE_ACTION_BUTTON_STYLE = (
    "QToolButton { border: 0px; background: transparent; color: #929292; "
    "padding: 0px 3px; margin: 0px; }"
    "QToolButton:hover { border: 0px; background: transparent; "
    "color: #d0d0d0; }"
    "QToolButton:pressed { border: 0px; background: transparent; "
    "color: #ffffff; }"
    "QToolButton:disabled { border: 0px; background: transparent; "
    "color: #555555; }"
    "QToolButton::menu-indicator { image: none; width: 0px; }"
)
_ROOT_EDGE_SNAP_FRACTION = 0.04
_ROOT_EDGE_SNAP_MIN_PIXELS = 32


class _TabStrip(QWidget):
    """绘制标题栏底色，并用内容区颜色连接标题栏与内容区。"""

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(_TAB_PANE_CONTAINER_BACKGROUND))
        if self.height() <= 0:
            return
        painter.fillRect(
            QRect(0, self.height() - 1, self.width(), 1),
            QColor(_TAB_PANE_CONTENT_BACKGROUND),
        )


class _TabBar(QTabBar):
    """Movable tab bar that also exposes the start of a cross-container drag."""

    drag_started = Signal(str, QPoint)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMovable(True)
        self.setExpanding(False)
        self.setUsesScrollButtons(True)
        self.setAcceptDrops(False)
        self.setDrawBase(False)
        self.setStyleSheet(
            "QTabBar { background: transparent; border: 0px; }"
            f"QTabBar::tab {{ background: {_TAB_PANE_INACTIVE_BACKGROUND}; "
            "color: #c8c8c8; "
            f"border: 0px; padding: 8px; "
            f"margin-left: {_TAB_PANE_TAB_GAP_PIXELS}px; }}"
            f"QTabBar::tab:selected {{ background: {_TAB_PANE_CONTENT_BACKGROUND}; "
            "border: 0px; }"
            "QTabBar::tab:!selected:hover { background: #353535; border: 0px; }"
            "QTabBar::tab:focus { outline: 0px; }"
        )
        self._press_position: QPoint | None = None
        self._press_pane_id: str | None = None
        self._drag_started = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            position = event.position().toPoint()
            tab_index = self.tabAt(position)
            pane_id = self.tabData(tab_index) if tab_index >= 0 else None
            self._press_position = position
            self._press_pane_id = pane_id
            self._drag_started = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._press_position is not None
            and self._press_pane_id is not None
            and not self._drag_started
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            distance = (
                event.position().toPoint() - self._press_position
            ).manhattanLength()
            if distance >= QApplication.startDragDistance():
                self._drag_started = True
                self.drag_started.emit(
                    self._press_pane_id,
                    self.mapToGlobal(event.position().toPoint()),
                )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_position = None
            self._press_pane_id = None
            self._drag_started = False


class QtDropPreviewOverlay(QWidget):
    """Semi-transparent workspace drop target preview."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("tab_pane_drop_preview_overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self._preview: DropPreview | None = None
        self.hide()

    @property
    def preview(self) -> DropPreview | None:
        return self._preview

    def show_preview(self, preview: DropPreview) -> None:
        self._preview = preview
        self.raise_()
        self.show()
        self.update()

    def clear_preview(self) -> None:
        self._preview = None
        self.hide()
        self.update()

    def paintEvent(self, event: object) -> None:
        del event
        preview = self._preview
        if preview is None or not preview.visible:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rectangle = QRect(
            round(preview.rect[0]),
            round(preview.rect[1]),
            round(preview.rect[2]),
            round(preview.rect[3]),
        )
        painter.fillRect(rectangle, QColor(150, 150, 150, 82))
        painter.setPen(QPen(QColor(190, 190, 190, 170), 1))
        painter.drawRect(rectangle.adjusted(0, 0, -1, -1))


class QtTabPaneContainerWidget(QFrame):
    """Render one semantic TabPaneContainer and reuse its content widgets."""

    tab_drag_started = Signal(str, QPoint)
    add_pane_requested = Signal(str, str)
    close_active_pane_requested = Signal(str)

    def __init__(
        self,
        container_id: str,
        *,
        ui_scale: UiScaleController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(f"tab_pane_container_{container_id}")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFrameShadow(QFrame.Shadow.Plain)
        self._base_font = QApplication.font()
        # Ancestor stylesheets reset descendant fonts to QApplication defaults.
        # Paint the surface without intercepting the existing font inheritance.
        palette = self.palette()
        palette.setColor(
            self.backgroundRole(), QColor(_TAB_PANE_CONTAINER_BACKGROUND),
        )
        self.setPalette(palette)
        self.setAutoFillBackground(True)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self._container_id = container_id
        self._ui_scale = ui_scale
        self._tab_strip = _TabStrip(self)
        self._tab_strip.setObjectName(f"tab_strip_{container_id}")
        tab_strip_layout = QHBoxLayout(self._tab_strip)
        tab_strip_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )
        tab_strip_layout.setSpacing(0)
        self._tab_bar = _TabBar(self._tab_strip)
        self._tab_bar.setObjectName(f"tab_bar_{container_id}")
        self._tab_bar.drag_started.connect(self.tab_drag_started.emit)
        self._tab_bar.currentChanged.connect(self._on_current_changed)
        self._tab_bar.tabMoved.connect(self._on_tab_moved)
        self._add_button = QToolButton(self._tab_strip)
        self._add_button.setObjectName(f"add_pane_button_{container_id}")
        self._add_button.setText("+")
        self._add_button.setAutoRaise(True)
        self._add_button.setStyleSheet(_TAB_PANE_ACTION_BUTTON_STYLE)
        self._add_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup,
        )
        self._add_menu = QMenu(self._add_button)
        self._add_button.setMenu(self._add_menu)
        self._options_button = QToolButton(self._tab_strip)
        self._options_button.setObjectName(f"pane_options_button_{container_id}")
        self._options_button.setText("⋯")
        self._options_button.setAutoRaise(True)
        self._options_button.setStyleSheet(_TAB_PANE_ACTION_BUTTON_STYLE)
        self._options_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup,
        )
        self._options_menu = QMenu(self._options_button)
        self._options_button.setMenu(self._options_menu)
        self._close_action = QAction("Close", self._options_menu)
        self._close_action.triggered.connect(
            self._on_close_active_pane_triggered,
        )
        self._options_menu.addAction(self._close_action)
        self._content_stack = QStackedWidget(self)
        self._content_stack.setObjectName(f"content_stack_{container_id}")
        self._content_stack.setFrameShape(QFrame.Shape.NoFrame)
        content_palette = self._content_stack.palette()
        content_palette.setColor(
            self._content_stack.backgroundRole(),
            QColor(_TAB_PANE_CONTENT_BACKGROUND),
        )
        self._content_stack.setPalette(content_palette)
        self._content_stack.setAutoFillBackground(True)
        self._content_widgets: dict[str, QWidget] = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, _TAB_PANE_TOP_INSET_PIXELS, 0, 0)
        self._layout.setSpacing(0)
        tab_strip_layout.addWidget(self._tab_bar)
        tab_strip_layout.addWidget(self._add_button)
        tab_strip_layout.addStretch(1)
        tab_strip_layout.addWidget(self._options_button)
        self._layout.addWidget(self._tab_strip)
        self._layout.addWidget(self._content_stack, 1)
        self.set_ui_scale(ui_scale.scale)

    @property
    def container_id(self) -> str:
        return self._container_id

    @property
    def tab_bar(self) -> QTabBar:
        return self._tab_bar

    @property
    def content_stack(self) -> QStackedWidget:
        return self._content_stack

    @property
    def add_button(self) -> QToolButton:
        return self._add_button

    @property
    def options_button(self) -> QToolButton:
        return self._options_button

    @property
    def close_action(self) -> QAction:
        return self._close_action

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        font = scaled_font(self._base_font, scale)
        add_font = scaled_font(
            self._base_font,
            scale * _TAB_PANE_ADD_GLYPH_SCALE,
        )
        self.setFont(font)
        self._tab_bar.setFont(font)
        self._add_button.setFont(add_font)
        self._options_button.setFont(font)
        self._layout.setSpacing(0)
        self._tab_bar.setIconSize(self._tab_bar.iconSize())

    def set_user_creatable_types(
        self,
        pane_types: tuple[TabPaneType, ...],
    ) -> None:
        self._add_menu.clear()
        for pane_type in pane_types:
            if not isinstance(pane_type, TabPaneType):
                raise TypeError("pane_types 必须包含 TabPaneType")
            action = self._add_menu.addAction(pane_type.title)
            action.setData(pane_type.pane_type)
            action.triggered.connect(
                lambda _checked=False, value=pane_type.pane_type: (
                    self._on_add_pane_triggered(value)
                ),
            )
        self._add_button.setEnabled(bool(pane_types))

    def sync_from_container(
        self,
        container: TabPaneContainer,
        content_widgets: Mapping[str, QWidget],
        *,
        can_close_active_pane: bool,
    ) -> None:
        if container.container_id != self._container_id:
            raise ValueError("container_id does not match Qt container widget")
        panes = container.panes
        for pane in panes:
            widget = content_widgets.get(pane.pane_id)
            if widget is None:
                raise KeyError(f"content widget not provided: {pane.pane_id}")
            if not isinstance(widget, QWidget):
                raise TypeError("content widgets must be QWidget instances")

        self._tab_bar.blockSignals(True)
        self._content_stack.blockSignals(True)
        try:
            while self._tab_bar.count():
                self._tab_bar.removeTab(self._tab_bar.count() - 1)
            for pane_id, widget in tuple(self._content_widgets.items()):
                del pane_id
                self._content_stack.removeWidget(widget)
            self._content_widgets = {}
            for pane in panes:
                widget = content_widgets[pane.pane_id]
                self._content_widgets[pane.pane_id] = widget
                self._content_stack.addWidget(widget)
                tab_index = self._tab_bar.addTab(pane.title)
                self._tab_bar.setTabData(tab_index, pane.pane_id)
                self._tab_bar.setTabToolTip(tab_index, pane.pane_type)
            if panes and container.active_pane_id is not None:
                active_index = next(
                    index
                    for index, pane in enumerate(panes)
                    if pane.pane_id == container.active_pane_id
                )
                self._tab_bar.setCurrentIndex(active_index)
                self._content_stack.setCurrentIndex(active_index)
        finally:
            self._content_stack.blockSignals(False)
            self._tab_bar.blockSignals(False)
        self._close_action.setEnabled(can_close_active_pane)

    def _on_add_pane_triggered(self, pane_type: str) -> None:
        self.add_pane_requested.emit(self._container_id, pane_type)

    def _on_close_active_pane_triggered(self) -> None:
        self.close_active_pane_requested.emit(self._container_id)

    def _on_current_changed(self, index: int) -> None:
        if index < 0:
            return
        pane_id = self._tab_bar.tabData(index)
        if isinstance(pane_id, str):
            self._content_stack.setCurrentIndex(index)
            self.current_pane_changed.emit(pane_id)

    def _on_tab_moved(self, _from: int, to: int) -> None:
        pane_id = self._tab_bar.tabData(to)
        if isinstance(pane_id, str):
            self.tab_reordered.emit(pane_id, to)

    current_pane_changed = Signal(str)
    tab_reordered = Signal(str, int)


class QtTabPaneLayoutAdapter(QWidget):
    """Project a :class:`TabPaneLayout` into Qt widgets."""

    add_pane_requested = Signal(str, str)
    close_active_pane_requested = Signal(str)

    def __init__(
        self,
        layout: TabPaneLayout,
        content_widgets: Mapping[str, QWidget],
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(layout, TabPaneLayout):
            raise TypeError("layout must be a TabPaneLayout")
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be a UiScaleController or None")
        self.setObjectName("tab_pane_layout_adapter")
        self._layout_model = layout
        self._content_widgets = dict(content_widgets)
        self._ui_scale = ui_scale
        self._container_widgets: dict[str, QtTabPaneContainerWidget] = {}
        self._root_widget: QWidget | None = None
        self._drag_session: TabPaneDragSession | None = None
        self._root_drop_zone: DropZone | None = None
        self._drop_preview_overlay = QtDropPreviewOverlay(self)
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)
        self._root_layout.setSpacing(0)
        self._layout_model.subscribe(self._on_layout_changed)
        application = QApplication.instance()
        if application is None:
            raise RuntimeError("QtTabPaneLayoutAdapter requires QApplication")
        application.installEventFilter(self)
        self.set_ui_scale(self._ui_scale.scale)
        self.reconcile()

    @property
    def layout_model(self) -> TabPaneLayout:
        return self._layout_model

    @property
    def drop_preview_overlay(self) -> QtDropPreviewOverlay:
        return self._drop_preview_overlay

    def container_widget(self, container_id: str) -> QtTabPaneContainerWidget:
        try:
            return self._container_widgets[container_id]
        except KeyError as exc:
            raise KeyError(f"container_id not found: {container_id}") from exc

    def content_widget(self, pane_id: str) -> QWidget:
        try:
            return self._content_widgets[pane_id]
        except KeyError as exc:
            raise KeyError(f"pane_id not found: {pane_id}") from exc

    def register_content_widget(
        self,
        pane_id: str,
        widget: QWidget,
    ) -> None:
        if pane_id in self._content_widgets:
            raise ValueError(f"pane_id already has a content widget: {pane_id}")
        if not isinstance(widget, QWidget):
            raise TypeError("widget must be a QWidget")
        self._content_widgets[pane_id] = widget

    def unregister_content_widget(self, pane_id: str) -> QWidget:
        try:
            return self._content_widgets.pop(pane_id)
        except KeyError as exc:
            raise KeyError(f"pane_id not found: {pane_id}") from exc

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        for widget in self._container_widgets.values():
            widget.set_ui_scale(scale)

    def reconcile(self) -> None:
        old_root = self._root_widget
        if old_root is not None and self._can_update_in_place(
            self._layout_model.root,
            old_root,
        ):
            self._sync_existing_node(self._layout_model.root, old_root)
            self._drop_preview_overlay.raise_()
            self._drop_preview_overlay.setGeometry(self.rect())
            self._drop_preview_overlay.raise_()
            return
        new_widgets: dict[str, QtTabPaneContainerWidget] = {}
        new_root = self._build_node(self._layout_model.root, new_widgets, "root")
        self._root_layout.addWidget(new_root)
        if old_root is not None:
            self._root_layout.removeWidget(old_root)
            old_root.deleteLater()
        self._root_widget = new_root
        self._container_widgets = new_widgets
        self._drop_preview_overlay.raise_()
        self._drop_preview_overlay.setGeometry(self.rect())
        self._drop_preview_overlay.raise_()

    def _can_update_in_place(
        self,
        node: TabPaneLayoutNode,
        widget: QWidget,
    ) -> bool:
        if isinstance(node, TabPaneContainer):
            return (
                isinstance(widget, QtTabPaneContainerWidget)
                and widget.container_id == node.container_id
            )
        if not isinstance(widget, QSplitter) or widget.count() != 2:
            return False
        expected_orientation = (
            Qt.Orientation.Horizontal
            if node.orientation is SplitOrientation.HORIZONTAL
            else Qt.Orientation.Vertical
        )
        return (
            widget.orientation() == expected_orientation
            and self._can_update_in_place(node.first, widget.widget(0))
            and self._can_update_in_place(node.second, widget.widget(1))
        )

    def _sync_existing_node(
        self,
        node: TabPaneLayoutNode,
        widget: QWidget,
    ) -> None:
        if isinstance(node, TabPaneContainer):
            container_widget = self._container_widgets[node.container_id]
            active = node.active_pane
            can_close = (
                False
                if active is None
                else self._layout_model.can_close_pane(active.pane_id)
            )
            container_widget.set_user_creatable_types(
                self._layout_model.user_creatable_types(),
            )
            container_widget.sync_from_container(
                node,
                self._content_widgets,
                can_close_active_pane=can_close,
            )
            return
        if not isinstance(widget, QSplitter):
            raise TypeError("in-place TabPane sync requires QSplitter")
        self._sync_existing_node(node.first, widget.widget(0))
        self._sync_existing_node(node.second, widget.widget(1))

    def _on_layout_changed(self, _layout: TabPaneLayout) -> None:
        self.reconcile()

    def eventFilter(self, watched: QWidget, event: QEvent) -> bool:
        del watched
        if self._drag_session is None:
            return False
        event_type = event.type()
        if event_type == QEvent.Type.MouseMove:
            self._update_drag_preview(_global_position(event))
        elif event_type == QEvent.Type.MouseButtonRelease:
            self._finish_drag(_global_position(event))
        elif (
            event_type == QEvent.Type.KeyPress
            and getattr(event, "key", lambda: None)() == Qt.Key.Key_Escape
        ):
            self._cancel_drag()
        return False

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._drop_preview_overlay.setGeometry(self.rect())

    def _build_node(
        self,
        node: TabPaneLayoutNode,
        widgets: dict[str, QtTabPaneContainerWidget],
        path: str,
    ) -> QWidget:
        if isinstance(node, TabPaneContainer):
            widget = self._container_widgets.get(node.container_id)
            if widget is None:
                widget = QtTabPaneContainerWidget(
                    node.container_id,
                    ui_scale=self._ui_scale,
                    parent=self,
                )
                widget.tab_drag_started.connect(self._begin_drag)
                widget.current_pane_changed.connect(
                    lambda pane_id, container_id=node.container_id: (
                        self._activate_pane(container_id, pane_id)
                    ),
                )
                widget.tab_reordered.connect(
                    lambda pane_id, index, container_id=node.container_id: (
                        self._reorder_pane(container_id, pane_id, index)
                    ),
                )
                widget.add_pane_requested.connect(
                    self.add_pane_requested.emit,
                )
                widget.close_active_pane_requested.connect(
                    self.close_active_pane_requested.emit,
                )
            widget.set_user_creatable_types(
                self._layout_model.user_creatable_types(),
            )
            active = node.active_pane
            can_close = (
                False
                if active is None
                else self._layout_model.can_close_pane(active.pane_id)
            )
            widget.sync_from_container(
                node,
                self._content_widgets,
                can_close_active_pane=can_close,
            )
            widgets[node.container_id] = widget
            return widget

        splitter = QSplitter(
            Qt.Orientation.Horizontal
            if node.orientation is SplitOrientation.HORIZONTAL
            else Qt.Orientation.Vertical,
            self,
        )
        splitter.setChildrenCollapsible(False)
        splitter.setObjectName(f"tab_pane_split_{path}")
        first = self._build_node(node.first, widgets, f"{path}_first")
        second = self._build_node(node.second, widgets, f"{path}_second")
        splitter.addWidget(first)
        splitter.addWidget(second)
        splitter.setSizes(
            [
                max(1, round(node.ratio * 1000)),
                max(1, round((1.0 - node.ratio) * 1000)),
            ],
        )
        return splitter

    def _activate_pane(self, container_id: str, pane_id: str) -> None:
        self._layout_model.find_container(container_id).activate(pane_id)

    def _reorder_pane(self, container_id: str, pane_id: str, index: int) -> None:
        self._layout_model.find_container(container_id).reorder(pane_id, index)

    def _begin_drag(self, pane_id: str, global_position: QPoint) -> None:
        if self._drag_session is not None:
            return
        source = self._layout_model.container_for(pane_id)
        self._drag_session = TabPaneDragSession(pane_id, source.container_id)
        self._update_drag_preview(global_position)

    def _update_drag_preview(self, global_position: QPoint) -> None:
        session = self._drag_session
        if session is None:
            return
        root_zone = self._root_edge_zone(global_position)
        if root_zone is not None:
            self._root_drop_zone = root_zone
            target_rect = (
                0.0,
                0.0,
                float(self.width()),
                float(self.height()),
            )
            preview = session.update_preview(
                None,
                root_zone,
                _preview_rect(target_rect, root_zone),
            )
            self._drop_preview_overlay.show_preview(preview)
            return

        self._root_drop_zone = None
        target_widget, _ = self._target_at(global_position)
        if target_widget is None:
            self._drop_preview_overlay.clear_preview()
            return
        zone = _drop_zone_for_global_position(target_widget, global_position)
        target_origin = target_widget.mapTo(self, QPoint(0, 0))
        target_rect = (
            float(target_origin.x()),
            float(target_origin.y()),
            float(target_widget.width()),
            float(target_widget.height()),
        )
        if (
            target_widget.container_id == session.source_container_id
            and zone is DropZone.CENTER
        ):
            self._drop_preview_overlay.clear_preview()
            return
        preview = session.update_preview(
            target_widget.container_id,
            zone,
            _preview_rect(target_rect, zone),
        )
        self._drop_preview_overlay.show_preview(preview)

    def _finish_drag(self, global_position: QPoint) -> None:
        session = self._drag_session
        if session is None:
            return
        target_widget, _ = self._target_at(global_position)
        preview = self._drop_preview_overlay.preview
        root_zone = self._root_edge_zone(global_position) or self._root_drop_zone
        try:
            if root_zone is not None and preview is not None:
                self._layout_model.move_pane_to_root_edge(
                    session.pane_id,
                    root_zone,
                )
            elif target_widget is not None and preview is not None:
                zone = _drop_zone_for_global_position(
                    target_widget,
                    global_position,
                )
                self._layout_model.move_pane(
                    session.pane_id,
                    target_widget.container_id,
                    zone,
                )
        finally:
            self._drop_preview_overlay.clear_preview()
            self._root_drop_zone = None
            self._drag_session = None

    def _cancel_drag(self) -> None:
        if self._drag_session is not None:
            self._drag_session.cancel()
        self._root_drop_zone = None
        self._drag_session = None
        self._drop_preview_overlay.clear_preview()

    def _root_edge_zone(self, global_position: QPoint) -> DropZone | None:
        local = self.mapFromGlobal(global_position)
        if not self.rect().contains(local):
            return None
        snap_band = max(
            self._ui_scale.px(_ROOT_EDGE_SNAP_MIN_PIXELS),
            round(self.width() * _ROOT_EDGE_SNAP_FRACTION),
        )
        if local.x() < snap_band:
            return DropZone.LEFT
        if local.x() >= self.width() - snap_band:
            return DropZone.RIGHT
        if local.y() < snap_band:
            return DropZone.TOP
        if local.y() >= self.height() - snap_band:
            return DropZone.BOTTOM
        return None

    def _target_at(
        self,
        global_position: QPoint,
    ) -> tuple[QtTabPaneContainerWidget | None, QPoint]:
        for widget in self._container_widgets.values():
            local = widget.mapFromGlobal(global_position)
            if widget.rect().contains(local):
                return widget, local
        return None, QPoint()


def _drop_zone_for_position(
    position: QPoint,
    size: object,
) -> DropZone:
    width = max(1, size.width())
    height = max(1, size.height())
    edge_width = width * 0.25
    edge_height = height * 0.25
    if position.x() < edge_width:
        return DropZone.LEFT
    if position.x() >= width - edge_width:
        return DropZone.RIGHT
    if position.y() < edge_height:
        return DropZone.TOP
    if position.y() >= height - edge_height:
        return DropZone.BOTTOM
    return DropZone.CENTER


def _drop_zone_for_global_position(
    target_widget: QtTabPaneContainerWidget,
    global_position: QPoint,
) -> DropZone:
    content_stack = target_widget.content_stack
    position = content_stack.mapFromGlobal(global_position)
    if not content_stack.rect().contains(position):
        return DropZone.CENTER
    return _drop_zone_for_position(position, content_stack.size())


def _global_position(event: QEvent) -> QPoint:
    position = getattr(event, "globalPosition", None)
    if callable(position):
        return position().toPoint()
    return QCursor.pos()


def _preview_rect(
    target_rect: tuple[float, float, float, float],
    zone: DropZone,
) -> tuple[float, float, float, float]:
    x, y, width, height = target_rect
    if zone is DropZone.CENTER:
        return target_rect
    if zone is DropZone.LEFT:
        return x, y, width * 0.5, height
    if zone is DropZone.RIGHT:
        return x + width * 0.5, y, width * 0.5, height
    if zone is DropZone.TOP:
        return x, y, width, height * 0.5
    return x, y + height * 0.5, width, height * 0.5


__all__ = [
    "QtDropPreviewOverlay",
    "QtTabPaneContainerWidget",
    "QtTabPaneLayoutAdapter",
]
