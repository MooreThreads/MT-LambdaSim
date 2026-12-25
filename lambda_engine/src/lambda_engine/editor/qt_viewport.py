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

"""Thin Qt OpenGL viewport widget for LambdaEngine v0.7."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import math

import ektro as ek
from PySide6.QtCore import QEvent, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QContextMenuEvent,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QOpenGLContext,
    QPainter,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QMenu, QWidget

from ..log_service import LogService
from ..ui.gizmo import Gizmo
from ..ui.qt_opengl_renderer import (
    PickIdCodec,
    QtColorPresenter,
    QtOpenGLRenderer,
    _CLICK_THRESHOLD_PIXELS,
    _camera_matrices,
)
from ..ui.ui_scale import UiScaleController
from ..ui.viewport_coordinate_gnomon import (
    ViewportCoordinateGnomon,
    ViewportCoordinateGnomonSnapshot,
)
from ..ui.viewport_renderer import (
    BoxFaceHandle,
    GizmoHandle,
    Vec3Tuple,
    ViewportCamera,
    ViewportGizmoSnapshot,
    ViewportRenderRequest,
)
from .guide import GuidePickResult, pick_guide_records
from .qt_viewport_toolbar import QtViewportToolbarOverlay
from .scene_viewport_controller import SceneViewportController
from .viewport import ScenePickResult, SceneViewport
from .viewport_render_session import ViewportRenderMode
from .viewport_render_task import ViewportRenderTask


def _logical_to_framebuffer_pixel(
    x: float,
    y: float,
    logical_width: int,
    logical_height: int,
    fb_width: int,
    fb_height: int,
) -> tuple[int, int]:
    px = int(round(x * (fb_width / max(1, logical_width))))
    py = int(round(y * (fb_height / max(1, logical_height))))
    return (
        max(0, min(fb_width - 1, px)),
        max(0, min(fb_height - 1, py)),
    )


def _gnomon_reference_world_point(
    snapshot: ViewportGizmoSnapshot,
) -> Vec3Tuple | None:
    for record in snapshot.records:
        if not record.visible or record.space != "world":
            continue
        return (record.world_xform[3], record.world_xform[7], record.world_xform[11])
    return None


class QtViewportWidget(QOpenGLWidget):
    """Qt OpenGL display widget borrowing a v0.7 SceneViewport and ViewportRenderTask."""

    _visual_update_requested = Signal()
    pick_result = Signal(object)
    guide_picked = Signal(object)
    light_picked = Signal(object)
    asset_drop_token_released = Signal(str, float, float)

    def __init__(
        self,
        viewport: SceneViewport | None = None,
        *,
        task: ViewportRenderTask | None = None,
        controller: SceneViewportController | None = None,
        log_service: LogService | None = None,
        close_handler: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if (viewport is None) == (task is None):
            raise ValueError("exactly one of viewport or task must be provided")
        if task is not None and not isinstance(task, ViewportRenderTask):
            raise TypeError("task must be a ViewportRenderTask or None")
        if viewport is not None and not isinstance(viewport, SceneViewport):
            raise TypeError("viewport must be a SceneViewport or None")
        resolved_viewport = task.viewport if task is not None else viewport
        assert resolved_viewport is not None
        if controller is not None and not isinstance(controller, SceneViewportController):
            raise TypeError("controller must be a SceneViewportController or None")
        if controller is not None and controller.viewport is not resolved_viewport:
            raise ValueError("controller must bind the same SceneViewport")
        if close_handler is not None and not callable(close_handler):
            raise TypeError("close_handler must be callable or None")
        if log_service is not None and not isinstance(log_service, LogService):
            raise TypeError("log_service must be a LogService or None")

        self._viewport = resolved_viewport
        self._task = task
        self._controller = controller
        self._log_service = log_service
        self._close_handler = close_handler
        self._close_notified = False
        self._visual_update_scheduled = False
        self._viewport_coordinate_gnomon = ViewportCoordinateGnomon()
        self._renderer = QtOpenGLRenderer(self._viewport.materials)
        self._color_presenter = QtColorPresenter()
        self._render_callback_error: str | None = None
        self._last_delegate_request: ViewportRenderRequest | None = None
        self._delegate_render_pending = True
        self._gl_initialized = False
        self._opengl_available = QGuiApplication.platformName() not in {
            "offscreen",
            "minimal",
            "minimalegl",
        }
        self._last_mouse_position: tuple[float, float] | None = None
        self._asset_drop_query: Callable[[str, float, float], bool] | None = None
        self._orbit_active = False
        self._pan_active = False
        self._gizmo_drag_active = False
        self._gizmo_hover_handle: GizmoHandle | BoxFaceHandle | str | None = None
        self._gizmo_hover_cursor: tuple[float, float] | None = None
        self._overlay_only_repaint_pending = False
        self._continuous_render_timer = QTimer(self)
        self._continuous_render_timer.setInterval(16)
        self._continuous_render_timer.timeout.connect(self._request_continuous_frame)
        self._left_press_position: tuple[float, float] | None = None
        self._left_press_depth_world_point: Vec3Tuple | None = None
        self._orbit_candidate = False

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumSize(1, 1)

        self._viewport_toolbar: QtViewportToolbarOverlay | None = None
        if task is not None:
            self._viewport_toolbar = QtViewportToolbarOverlay(
                task,
                ui_scale=UiScaleController(parent=self),
                parent=self,
            )
            self._viewport_toolbar.grid_visibility_requested.connect(self.set_grid_visible)
            self._viewport_toolbar.set_grid_visible(self._renderer._grid.visible)
            # Fix-4: synchronize toolbar immediately on programmatic set_render_mode().
            task.subscribe_render_mode_changed(self._on_render_mode_changed)

        self._visual_update_requested.connect(
            self._flush_visual_update,
            Qt.ConnectionType.QueuedConnection,
        )
        if controller is not None:
            controller.set_gizmo_changed_callback(self._schedule_visual_update)
            self._schedule_visual_update()
        self._viewport.subscribe_particles_updated(self._on_viewport_particles_updated)

    def _on_viewport_particles_updated(self, _entity: object) -> None:
        self._request_visual_update_from_thread()

    def _on_render_mode_changed(self, _mode: ViewportRenderMode) -> None:
        if self._viewport_toolbar is not None:
            self._viewport_toolbar.sync_from_task()
        self.request_render()

    def _schedule_visual_update(self) -> None:
        if self._close_notified or self._visual_update_scheduled:
            return
        self._visual_update_scheduled = True
        self._visual_update_requested.emit()

    def _flush_visual_update(self) -> None:
        self._visual_update_scheduled = False
        if self._close_notified or self._viewport._closed:
            return
        if self._controller is not None:
            self._controller.flush_visual_updates()
        self.update()

    @property
    def viewport_model(self) -> SceneViewport:
        return self._viewport

    @property
    def controller(self) -> SceneViewportController | None:
        return self._controller

    @property
    def viewport_toolbar(self) -> QtViewportToolbarOverlay | None:
        return self._viewport_toolbar

    @property
    def gl_initialized(self) -> bool:
        return self._gl_initialized

    @property
    def render_callback_error(self) -> str | None:
        return self._render_callback_error

    def request_repaint(self) -> None:
        self.request_render()

    def request_render(self) -> None:
        self._delegate_render_pending = True
        self._overlay_only_repaint_pending = False
        self.update()

    def set_grid_visible(self, visible: bool) -> None:
        if type(visible) is not bool:
            raise TypeError("grid visibility must be a bool")
        self._renderer._grid.visible = visible
        if self._viewport_toolbar is not None:
            self._viewport_toolbar.set_grid_visible(visible)
        self.request_render()

    def set_grid_opacity(self, opacity: float) -> None:
        if isinstance(opacity, bool) or not isinstance(opacity, (int, float)):
            raise TypeError("grid opacity must be a real number")
        if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
            raise ValueError("grid opacity must be finite and in [0, 1]")
        self._renderer._grid.opacity = float(opacity)
        self.request_render()

    def backend_resource_scope(self, mode: ViewportRenderMode) -> str | None:
        if mode == "lambda_render":
            return "lambda_process"
        if mode != "opengl":
            raise ValueError(f"unsupported render mode: {mode!r}")
        context = QOpenGLContext.currentContext()
        if context is None:
            return None
        share_group = context.shareGroup()
        scope = share_group if share_group is not None else context
        return f"qt_opengl_{id(scope)}"

    def _active_camera(self) -> ViewportCamera:
        if self._task is None:
            return self._viewport.camera
        return self._task.active_camera

    def _active_scene_camera_path(self) -> str | None:
        if self._task is None or self._task.view_source.kind != "scene_camera":
            return None
        return self._task.view_source.camera_path

    def _camera_navigation_enabled(self) -> bool:
        return self._task is None or self._task.view_source.kind == "free"

    def set_continuous_rendering(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("continuous rendering enabled must be a bool")
        if enabled:
            self._continuous_render_timer.start()
        else:
            self._continuous_render_timer.stop()

    def _request_continuous_frame(self) -> None:
        if not self.isVisible() or self.window().isMinimized():
            return
        if self._render_callback_error is not None:
            return
        if not self._viewport.render_callback_registered:
            return
        if self._viewport.render_backend != "delegate":
            return
        self.request_render()

    def sync_scene(self) -> None:
        self._overlay_only_repaint_pending = False
        self._viewport.sync_scene()
        self.update()

    def frame_scene(self) -> None:
        self._overlay_only_repaint_pending = False
        viewport_aspect = max(1, self.width()) / max(1, self.height())
        self._viewport.frame_scene(viewport_aspect=viewport_aspect)
        self.update()

    def pick_at(self, x: float, y: float) -> ScenePickResult | None:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise TypeError("pick x must be numeric")
        if isinstance(y, bool) or not isinstance(y, (int, float)):
            raise TypeError("pick y must be numeric")
        return self._read_object_id(float(x), float(y))

    def pick_guide_at(
        self,
        screen_x: float,
        screen_y: float,
    ) -> GuidePickResult | None:
        """Pick the nearest visible Visual Guide at a logical viewport coordinate."""
        if isinstance(screen_x, bool) or not isinstance(screen_x, (int, float)):
            raise TypeError("guide pick x must be numeric")
        if isinstance(screen_y, bool) or not isinstance(screen_y, (int, float)):
            raise TypeError("guide pick y must be numeric")
        if self._controller is None:
            return None
        records = self._controller.guide_records(
            exclude_camera_path=self._active_scene_camera_path(),
        )
        if not records or not self._opengl_available or self.context() is None:
            return None
        try:
            self.makeCurrent()
        except RuntimeError:
            return None
        try:
            restore_fbo = self.defaultFramebufferObject()
            if restore_fbo == 0:
                return None
            logical_w = max(1, self.width())
            logical_h = max(1, self.height())
            pos_x = float(screen_x)
            pos_y = float(screen_y)
            if not (
                math.isfinite(pos_x)
                and math.isfinite(pos_y)
                and 0.0 <= pos_x < logical_w
                and 0.0 <= pos_y < logical_h
            ):
                return None
            self._sync_surface_size()
            fb_w, fb_h = self._framebuffer_size()
            camera = self._active_camera()
            self._renderer.render_object_id(
                self._viewport.snapshot,
                camera,
                preview_xforms=self._controller.preview_xforms,
                restore_framebuffer=restore_fbo,
            )
            projection, view = _camera_matrices(camera, fb_w, fb_h)
            matrix = projection * view
            rows = [matrix.row(index) for index in range(4)]
            world_to_clip = ek.mat44d(
                [(row.x(), row.y(), row.z(), row.w()) for row in rows],
            )

            def read_depth(lx: int, ly: int) -> float:
                px, py = _logical_to_framebuffer_pixel(lx, ly, logical_w, logical_h, fb_w, fb_h)
                return self._renderer.read_scene_depth(px, py, restore_framebuffer=restore_fbo)

            return pick_guide_records(
                records,
                world_to_clip=world_to_clip,
                screen_position=(pos_x, pos_y),
                viewport_width=logical_w,
                viewport_height=logical_h,
                read_scene_depth=read_depth,
            )
        finally:
            self.doneCurrent()

    def world_position_at(
        self,
        screen_x: float,
        screen_y: float,
    ) -> tuple[float, float, float] | None:
        return self._read_depth_world_point(float(screen_x), float(screen_y))

    def set_asset_drop_query(
        self,
        query: Callable[[str, float, float], bool] | None,
    ) -> None:
        if query is not None and not callable(query):
            raise TypeError("asset drop query must be callable or None")
        self._asset_drop_query = query

    def _asset_drop_event_allowed(self, event: QDropEvent) -> bool:
        from .qt_asset_manager import ASSET_DRAG_MIME

        if not event.mimeData().hasFormat(ASSET_DRAG_MIME):
            return False
        if self._asset_drop_query is None:
            return True
        raw_token = bytes(event.mimeData().data(ASSET_DRAG_MIME))
        try:
            token = raw_token.decode("ascii")
        except UnicodeDecodeError:
            return False
        position = event.position()
        return bool(self._asset_drop_query(token, float(position.x()), float(position.y())))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        from .qt_asset_manager import ASSET_DRAG_MIME

        if event.mimeData().hasFormat(ASSET_DRAG_MIME):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        from .qt_asset_manager import ASSET_DRAG_MIME

        if not event.mimeData().hasFormat(ASSET_DRAG_MIME):
            super().dragMoveEvent(event)
            return
        if self._asset_drop_event_allowed(event):
            event.acceptProposedAction()
            return
        event.setDropAction(Qt.DropAction.IgnoreAction)
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        from .qt_asset_manager import ASSET_DRAG_MIME

        if not event.mimeData().hasFormat(ASSET_DRAG_MIME):
            super().dropEvent(event)
            return
        if not self._asset_drop_event_allowed(event):
            event.setDropAction(Qt.DropAction.IgnoreAction)
            event.ignore()
            return
        raw_token = bytes(event.mimeData().data(ASSET_DRAG_MIME))
        token = raw_token.decode("ascii")
        position = event.position()
        try:
            self.asset_drop_token_released.emit(token, float(position.x()), float(position.y()))
        finally:
            event.acceptProposedAction()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        if event.reason() != QContextMenuEvent.Reason.Mouse:
            super().contextMenuEvent(event)
            return
        menu = self._build_gizmo_context_menu((float(event.pos().x()), float(event.pos().y())))
        if menu is None:
            super().contextMenuEvent(event)
            return
        try:
            menu.exec(event.globalPos())
        finally:
            menu.deleteLater()
            if not self._close_notified and not self._viewport._closed:
                self._viewport.clear_gizmo_hover()
                self._gizmo_hover_handle = None
                self._gizmo_hover_cursor = None
                self._request_overlay_only_repaint()
        event.accept()

    def _build_gizmo_context_menu(self, position: tuple[float, float]) -> QMenu | None:
        if self._close_notified or self._viewport._closed:
            return None
        if (
            self._viewport.gizmo_drag_active
            or self._orbit_candidate
            or self._orbit_active
            or self._pan_active
        ):
            return None
        self._update_gizmo_hover(position)
        pick = self._viewport._pick_transform_gizmo_handle(
            *position,
            max(1, self.width()),
            max(1, self.height()),
        )
        if pick is None or pick.gizmo.hovered_handle != pick.handle:
            return None
        menu = QMenu(self)
        menu.setFont(self.font())
        action = menu.addAction("局部坐标轴（Local）")
        action.setCheckable(True)
        action.setChecked(pick.gizmo.space == "local")
        action.triggered[bool].connect(partial(self._set_gizmo_context_space, pick.gizmo))
        return menu

    def _set_gizmo_context_space(self, gizmo: Gizmo, local: bool) -> None:
        if self._close_notified or self._viewport._closed:
            return
        if not any(candidate is gizmo for candidate in self._viewport.gizmos):
            return
        if not gizmo.visible or self._viewport.gizmo_drag_active:
            return
        space = "local" if local else "world"
        if self._controller is None:
            gizmo.set_space(space)
        else:
            self._controller._set_gizmo_space(gizmo, space)
        self._request_overlay_only_repaint()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        position = event.position()
        current = (float(position.x()), float(position.y()))
        if event.button() == Qt.MouseButton.LeftButton:
            self._overlay_only_repaint_pending = False
            if self._viewport.begin_gizmo_drag(
                current[0],
                current[1],
                max(1, self.width()),
                max(1, self.height()),
            ):
                self._gizmo_drag_active = True
                if self._controller is not None:
                    self._controller.on_gizmo_drag_started()
                self._orbit_candidate = False
                self._orbit_active = False
                self._left_press_position = None
                self._left_press_depth_world_point = None
                self._last_mouse_position = current
                self._gizmo_hover_handle = None
                self._gizmo_hover_cursor = None
                self._request_overlay_only_repaint()
                self.setFocus()
                event.accept()
                return
            self._left_press_position = current
            self._gizmo_hover_handle = None
            self._gizmo_hover_cursor = None
            self._left_press_depth_world_point = self._read_depth_world_point(*current)
            self._orbit_candidate = True
            self._orbit_active = False
            self._last_mouse_position = current
            self._request_overlay_only_repaint()
            self.setFocus()
            event.accept()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            if not self._camera_navigation_enabled():
                event.accept()
                return
            self._overlay_only_repaint_pending = False
            self._viewport.clear_gizmo_hover()
            self._gizmo_hover_handle = None
            self._gizmo_hover_cursor = None
            self._pan_active = True
            self._last_mouse_position = current
            self._request_overlay_only_repaint()
            self.setFocus()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        position = event.position()
        current = (float(position.x()), float(position.y()))
        buttons = event.buttons()
        if buttons == Qt.MouseButton.NoButton:
            self._update_gizmo_hover(current)
            if self._gizmo_hover_handle is not None:
                event.accept()
                return
            super().mouseMoveEvent(event)
            return

        previous = self._last_mouse_position
        if previous is None:
            super().mouseMoveEvent(event)
            return
        dx = current[0] - previous[0]
        dy = current[1] - previous[1]

        if self._gizmo_drag_active and buttons & Qt.MouseButton.LeftButton:
            self._overlay_only_repaint_pending = False
            self._viewport.update_gizmo_drag(
                current[0],
                current[1],
                max(1, self.width()),
                max(1, self.height()),
            )
            self.update()
            self._last_mouse_position = current
            event.accept()
            return

        if self._orbit_candidate and buttons & Qt.MouseButton.LeftButton:
            if self._left_press_position is None:
                raise RuntimeError("orbit candidate missing press position")
            total_dx = current[0] - self._left_press_position[0]
            total_dy = current[1] - self._left_press_position[1]
            if self._distance_from_press(total_dx, total_dy) <= self._click_threshold_pixels():
                self._last_mouse_position = current
                event.accept()
                return
            if not self._camera_navigation_enabled():
                self._last_mouse_position = current
                event.accept()
                return
            self._start_orbit_from_press(current)
            self._overlay_only_repaint_pending = False
            self._last_mouse_position = current
            event.accept()
            return

        if self._orbit_active and buttons & Qt.MouseButton.LeftButton:
            self._viewport.orbit_by_pixels(dx, -dy)
            self._overlay_only_repaint_pending = False
            self.update()
            self._last_mouse_position = current
            event.accept()
            return

        if self._pan_active and buttons & Qt.MouseButton.MiddleButton:
            self._viewport.pan_by_pixels(dx, -dy, max(1, self.height()))
            self._overlay_only_repaint_pending = False
            self.update()
            self._last_mouse_position = current
            event.accept()
            return

        super().mouseMoveEvent(event)

    def finish_gizmo_drag(self) -> None:
        if self._close_notified:
            self._clear_left_state()
            return
        was_active = self._gizmo_drag_active
        if not self._viewport._closed:
            self._viewport.end_gizmo_drag()
        self._clear_left_state()
        if was_active and self._controller is not None:
            self._controller.on_gizmo_drag_ended()

    def focusOutEvent(self, event) -> None:
        self.finish_gizmo_drag()
        super().focusOutEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._controller is None:
            super().mouseDoubleClickEvent(event)
            return
        self.finish_gizmo_drag()
        position = event.position()
        pick = self._read_object_id(float(position.x()), float(position.y()))
        self._controller.on_viewport_double_click(pick)
        self.pick_result.emit(pick)
        self._overlay_only_repaint_pending = False
        self.update()
        self.setFocus()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._gizmo_drag_active:
                self.finish_gizmo_drag()
                position = event.position()
                hover_changed = self._update_gizmo_hover(
                    (float(position.x()), float(position.y())),
                )
                self._overlay_only_repaint_pending = False
                if not hover_changed:
                    self.update()
                event.accept()
                return

            if self._orbit_active:
                self._viewport.end_orbit()
                self._clear_left_state()
                event.accept()
                return

            if self._orbit_candidate:
                current = (float(event.position().x()), float(event.position().y()))
                press = self._left_press_position
                if press is None:
                    raise RuntimeError("orbit candidate missing press position")
                total_dx = current[0] - press[0]
                total_dy = current[1] - press[1]
                if self._distance_from_press(total_dx, total_dy) > self._click_threshold_pixels():
                    if self._camera_navigation_enabled():
                        self._start_orbit_from_press(current)
                        self._viewport.end_orbit()
                else:
                    self._handle_left_click(press)
                self._clear_left_state()
                event.accept()
                return

            self._clear_left_state()
            event.accept()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_active = False
            self._last_mouse_position = None
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._camera_navigation_enabled():
            event.accept()
            return
        scroll_steps = event.angleDelta().y() / 120.0
        if scroll_steps == 0.0:
            super().wheelEvent(event)
            return
        self._viewport.zoom_by_scroll(scroll_steps)
        self._overlay_only_repaint_pending = False
        self.update()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.finish_gizmo_drag()
            if self._controller is not None:
                self._controller.reset_gizmo_focus()
            self.update()
            event.accept()
            return
        if event.key() == Qt.Key.Key_G:
            if not self._camera_navigation_enabled():
                event.accept()
                return
            self._viewport.reset_camera()
            self._overlay_only_repaint_pending = False
            self.update()
            event.accept()
            return
        if event.key() == Qt.Key.Key_F:
            if not self._camera_navigation_enabled():
                event.accept()
                return
            self._overlay_only_repaint_pending = False
            viewport_aspect = max(1, self.width()) / max(1, self.height())
            if self._controller is not None and self._controller.selected_prim is not None:
                self._controller.frame_selection(viewport_aspect=viewport_aspect)
            else:
                self._viewport.frame_scene(viewport_aspect=viewport_aspect)
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def initializeGL(self) -> None:
        if not self._opengl_available:
            return
        if QOpenGLContext.currentContext() is None:
            self._opengl_available = False
            return
        self._renderer.initialize()
        self._renderer._gaussian_pass.set_on_sort_ready(self._request_visual_update_from_thread)
        self._color_presenter.initialize()
        self._gl_initialized = True

    def _request_visual_update_from_thread(self) -> None:
        if not self._close_notified and not self._viewport._closed:
            self._visual_update_requested.emit()

    def _framebuffer_size(self) -> tuple[int, int]:
        size = self.size() * self.devicePixelRatioF()
        return max(1, size.width()), max(1, size.height())

    def _sync_surface_size(self) -> None:
        physical = self._framebuffer_size()
        logical = (max(1, self.width()), max(1, self.height()))
        renderer = self._renderer
        if (
            physical == (renderer._width, renderer._height)
            and logical == (renderer._logical_width, renderer._logical_height)
        ):
            return
        renderer.resize(*physical, logical_size=logical)
        if self._task is not None:
            self._task.set_render_size(*physical)
        self.request_render()

    def event(self, event: QEvent) -> bool:
        result = super().event(event)
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self.request_render()
        return result

    def resizeGL(self, width: int, height: int) -> None:
        del width, height
        if self._task is not None:
            self._task.set_render_size(*self._framebuffer_size())
        if not self._opengl_available or self.defaultFramebufferObject() == 0:
            return
        self._overlay_only_repaint_pending = False
        self._sync_surface_size()

    def paintGL(self) -> None:
        if not self._opengl_available or self.defaultFramebufferObject() == 0:
            return
        self._sync_surface_size()
        if self._task is not None:
            self._task.render_in_context()
        self._overlay_only_repaint_pending = False
        self._sync_viewport_overlays()
        snapshot = self._viewport.snapshot
        camera = self._active_camera()
        preview_xforms = () if self._controller is None else self._controller.preview_xforms
        guide_records = (
            ()
            if self._controller is None
            else self._controller.guide_records(
                exclude_camera_path=self._active_scene_camera_path(),
            )
        )
        selected_object_id, selected_view_ids = self._selection_highlight_target()
        restore_framebuffer = self.defaultFramebufferObject()

        if (
            not self._viewport.render_callback_registered
            or self._viewport.render_backend == "opengl"
        ):
            self._render_callback_error = None
            self._last_delegate_request = None
            self._renderer.draw(
                snapshot,
                camera,
                gizmo_snapshot=self._viewport.gizmo_snapshot,
                preview_xforms=preview_xforms,
                guide_records=guide_records,
                selected_object_id=selected_object_id,
                selected_view_ids=selected_view_ids,
                restore_framebuffer=restore_framebuffer,
            )
            gnomon_snapshot = self._viewport_coordinate_gnomon.snapshot(
                camera,
                max(1, self.width()),
                max(1, self.height()),
                reference_world_point=_gnomon_reference_world_point(self._viewport.gizmo_snapshot),
            )
            self._draw_viewport_coordinate_gnomon(gnomon_snapshot)
            self._draw_gizmo_hover_badge()
            return

        self._renderer.clear_frame()
        request = self._viewport.build_render_request(
            *self._framebuffer_size(),
            camera=camera,
            preview_xforms=preview_xforms,
        )
        reuse_delegate_frame = (
            request == self._last_delegate_request
            and not self._delegate_render_pending
            and (self._color_presenter.has_frame or self._render_callback_error is not None)
        )
        if not reuse_delegate_frame:
            try:
                frame = self._viewport.invoke_render_callback(request)
                self._color_presenter.present(frame)
                self._render_callback_error = None
            except Exception as exc:
                self._render_callback_error = str(exc)
                if self._log_service is not None:
                    self._log_service.error(
                        "viewport render callback failed",
                        operation="viewport_render",
                        context={"backend": self._viewport.render_backend},
                        exception=exc,
                    )
            finally:
                self._last_delegate_request = request
                self._delegate_render_pending = False
        self._color_presenter.draw(self)
        if not reuse_delegate_frame:
            self._renderer.render_depth(
                snapshot,
                camera,
                preview_xforms=preview_xforms,
                restore_framebuffer=restore_framebuffer,
            )
            self._renderer.render_object_id(
                snapshot,
                camera,
                preview_xforms=preview_xforms,
                restore_framebuffer=restore_framebuffer,
            )
        self._renderer.render_selection_highlight(
            selected_object_id,
            selected_view_ids,
            restore_framebuffer=restore_framebuffer,
        )
        self._renderer.draw_guide_overlay(guide_records, camera)
        self._renderer.draw_gizmo_overlay(self._viewport.gizmo_snapshot, camera)
        self._sync_viewport_overlays()
        if self._render_callback_error is not None:
            self._draw_render_callback_error(self._render_callback_error)
        gnomon_snapshot = self._viewport_coordinate_gnomon.snapshot(
            camera,
            max(1, self.width()),
            max(1, self.height()),
            reference_world_point=_gnomon_reference_world_point(self._viewport.gizmo_snapshot),
        )
        self._draw_viewport_coordinate_gnomon(gnomon_snapshot)
        self._draw_gizmo_hover_badge()

    def leaveEvent(self, event: QEvent) -> None:
        if not self._viewport._closed:
            changed = self._viewport.clear_gizmo_hover()
        else:
            changed = False
        changed = changed or self._gizmo_hover_handle is not None
        self._gizmo_hover_handle = None
        self._gizmo_hover_cursor = None
        if changed:
            self._request_overlay_only_repaint()
        super().leaveEvent(event)

    def _update_gizmo_hover(self, position: tuple[float, float]) -> bool:
        if self._controller is not None:
            self._controller.flush_visual_updates()
        handle = self._viewport.update_gizmo_hover(
            position[0],
            position[1],
            max(1, self.width()),
            max(1, self.height()),
        )
        next_cursor = position if handle is not None else None
        changed = handle != self._gizmo_hover_handle or next_cursor != self._gizmo_hover_cursor
        self._gizmo_hover_handle = handle
        self._gizmo_hover_cursor = next_cursor
        if changed:
            self._request_overlay_only_repaint()
        return changed

    def _request_overlay_only_repaint(self) -> None:
        self._overlay_only_repaint_pending = True
        self.update()

    def _draw_gizmo_hover_badge(self) -> None:
        handle = self._gizmo_hover_handle
        cursor = self._gizmo_hover_cursor
        if handle is None or cursor is None or self._gizmo_drag_active:
            return
        label = handle.replace("_", " ").upper()
        painter = QPainter(self)
        try:
            metrics = painter.fontMetrics()
            width = float(metrics.horizontalAdvance(label)) + 12.0
            height = float(metrics.height()) + 6.0
            x = cursor[0] + 12.0
            y = cursor[1] + 16.0
            if x + width > float(self.width()):
                x = cursor[0] - width - 12.0
            if y + height > float(self.height()):
                y = cursor[1] - height - 12.0
            rect = QRectF(x, y, width, height)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(34, 34, 34, 235))
            painter.drawRoundedRect(rect, 3.0, 3.0)
            painter.setPen(QColor(225, 225, 225))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
        finally:
            painter.end()

    def _draw_viewport_coordinate_gnomon(
        self,
        snapshot: ViewportCoordinateGnomonSnapshot,
    ) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            origin = QPointF(*snapshot.origin)
            painter.setPen(QColor(210, 210, 210, 210))
            painter.drawEllipse(origin, 2.5, 2.5)
            for axis in snapshot.axes:
                if not axis.visible:
                    continue
                endpoint = QPointF(*axis.endpoint)
                color = QColor.fromRgbF(*axis.color, 1.0)
                pen = painter.pen()
                pen.setColor(color)
                pen.setWidthF(2.0)
                painter.setPen(pen)
                painter.drawLine(origin, endpoint)
                painter.drawText(
                    QPointF(endpoint.x() + 3.0, endpoint.y() - 3.0),
                    axis.name.upper(),
                )
        finally:
            painter.end()

    def _selection_highlight_target(self) -> tuple[int | None, tuple[int, ...]]:
        if self._controller is None:
            return None, ()
        selection = self._controller.selected_prim
        if selection is None or selection.entity is None or selection.node_kind == "light":
            return None, ()
        if getattr(selection.entity, "render_mode", None) == "gaussian":
            return None, ()
        return (self._viewport.object_id_for(selection.entity), selection.view_ids)

    def _sync_viewport_overlays(self) -> None:
        for child in self.findChildren(QWidget):
            sync_from_viewport = getattr(child, "sync_from_viewport", None)
            if callable(sync_from_viewport):
                sync_from_viewport()

    def _draw_render_callback_error(self, message: str) -> None:
        painter = QPainter(self)
        try:
            painter.setPen(Qt.GlobalColor.red)
            painter.drawText(12, 24, f"Render callback error: {message}")
        finally:
            painter.end()

    def _read_depth_world_point(
        self,
        screen_x: float,
        screen_y: float,
    ) -> tuple[float, float, float] | None:
        if not self._opengl_available or self.context() is None:
            return None
        try:
            self.makeCurrent()
        except RuntimeError:
            return None
        try:
            if self.defaultFramebufferObject() == 0:
                return None
            if not (
                math.isfinite(screen_x)
                and math.isfinite(screen_y)
                and 0 <= screen_x < self.width()
                and 0 <= screen_y < self.height()
            ):
                return None
            self._sync_surface_size()
            width, height = self._framebuffer_size()
            camera = self._active_camera()
            snapshot = self._viewport.snapshot
            preview_xforms = () if self._controller is None else self._controller.preview_xforms
            self._renderer.render_object_id(
                snapshot,
                camera,
                preview_xforms=preview_xforms,
                restore_framebuffer=self.defaultFramebufferObject(),
            )
            pixel_x, pixel_y = _logical_to_framebuffer_pixel(
                screen_x,
                screen_y,
                max(1, self.width()),
                max(1, self.height()),
                width,
                height,
            )
            return self._renderer.read_depth_world_point(
                pixel_x,
                pixel_y,
                width,
                height,
                camera,
                restore_framebuffer=self.defaultFramebufferObject(),
                snapshot=snapshot,
                preview_xforms=preview_xforms,
            )
        finally:
            self.doneCurrent()

    def _read_object_id(self, screen_x: float, screen_y: float) -> ScenePickResult | None:
        if not self._opengl_available or self.context() is None:
            raise RuntimeError("Entity picking requires a usable Qt OpenGL context")
        try:
            self.makeCurrent()
        except RuntimeError as exc:
            raise RuntimeError("failed to bind Qt OpenGL context for picking") from exc
        try:
            if self.defaultFramebufferObject() == 0:
                raise RuntimeError("Entity picking requires a valid Qt OpenGL framebuffer")
            self._sync_surface_size()
            camera = self._active_camera()
            snapshot = self._viewport.snapshot
            preview_xforms = () if self._controller is None else self._controller.preview_xforms
            self._renderer.render_object_id(
                snapshot,
                camera,
                preview_xforms=preview_xforms,
                restore_framebuffer=self.defaultFramebufferObject(),
            )
            x, y = _logical_to_framebuffer_pixel(
                screen_x,
                screen_y,
                max(1, self.width()),
                max(1, self.height()),
                *self._framebuffer_size(),
            )
            decoded = self._renderer.pick_scene_pixel(
                snapshot,
                camera,
                x,
                y,
                preview_xforms=preview_xforms,
                restore_framebuffer=self.defaultFramebufferObject(),
            )
            if decoded is None:
                return None
            return self._viewport.resolve_pick_id(*decoded)
        finally:
            self.doneCurrent()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._close_notified:
            event.accept()
            return
        self._visual_update_scheduled = False
        self.finish_gizmo_drag()
        if self._task is not None:
            try:
                self._task.unsubscribe_render_mode_changed(self._on_render_mode_changed)
            except ValueError:
                pass
        if not self._viewport._closed:
            try:
                self._viewport.unsubscribe_particles_updated(self._on_viewport_particles_updated)
            except ValueError:
                pass
        if self._controller is not None:
            self._controller.close()
        self._continuous_render_timer.stop()
        if self.context() is not None:
            self.makeCurrent()
            try:
                self._renderer.release()
            finally:
                self.doneCurrent()
        else:
            self._renderer.release()
        self._color_presenter.release()
        self._gizmo_drag_active = False
        self._clear_left_state()
        self._close_notified = True
        if self._close_handler is None:
            self._viewport.close()
        else:
            self._close_handler()
        super().closeEvent(event)

    def _click_threshold_pixels(self) -> float:
        if self._controller is None:
            return _CLICK_THRESHOLD_PIXELS
        return self._controller.click_threshold_pixels

    @staticmethod
    def _distance_from_press(dx: float, dy: float) -> float:
        return math.sqrt(dx * dx + dy * dy)

    def _start_orbit_from_press(self, current: tuple[float, float]) -> None:
        press = self._left_press_position
        if press is None:
            raise RuntimeError("orbit candidate missing press position")
        self._viewport.begin_orbit(
            press[0],
            press[1],
            max(1, self.width()),
            max(1, self.height()),
            depth_world_point=self._left_press_depth_world_point,
        )
        self._viewport.orbit_by_pixels(current[0] - press[0], -(current[1] - press[1]))
        self._orbit_candidate = False
        self._orbit_active = True

    def _handle_left_click(self, press: tuple[float, float]) -> None:
        if self._controller is None:
            self.pick_result.emit(self._read_object_id(press[0], press[1]))
            return
        if self._controller.guide_records(
            exclude_camera_path=self._active_scene_camera_path(),
        ):
            guide_pick = self.pick_guide_at(press[0], press[1])
            if guide_pick is not None:
                self._controller.on_guide_pick(guide_pick)
                self.guide_picked.emit(guide_pick)
                self.update()
                return
        light_entity = self._controller.pick_light_at(
            press[0],
            press[1],
            max(1, self.width()),
            max(1, self.height()),
        )
        if light_entity is not None:
            self._controller.on_light_pick(light_entity)
            self.light_picked.emit(light_entity)
            self.update()
            return
        pick = self._read_object_id(press[0], press[1])
        self._controller.on_pick_result(pick)
        self.pick_result.emit(pick)
        self.update()

    def _clear_left_state(self) -> None:
        self._gizmo_drag_active = False
        self._orbit_active = False
        self._orbit_candidate = False
        self._left_press_position = None
        self._left_press_depth_world_point = None
        self._last_mouse_position = None


__all__ = ["QtViewportWidget"]
