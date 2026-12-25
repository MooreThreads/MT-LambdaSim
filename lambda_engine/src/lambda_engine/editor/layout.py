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

"""Dockable workspace layout for the LambdaEngine v0.7 editor."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import ektro as ek
import shiboken6
from pxr import Tf
from PySide6.QtCore import QEvent, QSignalBlocker, Qt
from PySide6.QtWidgets import QFrame, QLabel, QScrollArea, QSplitter, QVBoxLayout, QWidget

from lambdasim.entities.base import Entity
from lambdasim.scene.material_asset import MaterialAsset
from lambdasim.scene.scene import Scene

from ..log_service import LogService
from ..ui.asset_manager_api import (
    AssetDropHandler,
    AssetDropRequest,
    AssetDropRouter,
)
from ..ui.pane import Pane
from ..ui.parameter_panel import ParameterPanel
from ..ui.qt_log_pane import QtLogTabPaneWidget
from ..ui.qt_tab_pane import QtTabPaneContainerWidget, QtTabPaneLayoutAdapter
from ..ui.qt_time_view import _QtTimeViewAdapter
from ..ui.render_parameters import RenderParameterRegistry
from ..ui.time_view import TimeView
from ..ui.time_view_controller import TimeViewController
from ..ui.tab_pane import (
    InstancePolicy,
    SplitOrientation,
    TabPane,
    TabPaneContainer,
    TabPaneLayout,
    TabPaneRegistry,
    TabPaneSplit,
    TabPaneType,
)
from ..ui.ui_scale import UiScaleController
from ..widgets.render_parameter_pane import QtRenderParameterPaneWidget
from ..viewport_manager import ViewportManager
from .asset_library import AssetDesc, AssetLibrary
from .asset_manager import AssetManager
from .guide import GuidePickResult
from .light_gizmo import LightKind, create_default_light
from .outliner import PrimSelection, SceneOutliner
from .qt_asset_manager import QtAssetManagerWidget, resolve_asset_drag_token
from .qt_outliner import QtSceneOutlinerWidget
from .qt_parameter_panel import QtParameterPanelWidget
from .qt_viewport import QtViewportWidget
from .scene_viewport_controller import SceneViewportController
from .timeline_scene_binding import TimelineSceneBinding
from .viewport import ScenePickResult, SceneViewport
from .viewport_render_task import ViewportViewSource

TAB_PANE_IDS = (
    "scene_outline",
    "viewport",
    "parameter_panel",
    "render_parameter",
    "asset_manager",
    "log",
)

_TIMELINE_HEIGHT = 76


def _set_timeline_height(
    timeline_pane: Pane,
    ui_scale: UiScaleController,
) -> None:
    height = ui_scale.px(_TIMELINE_HEIGHT)
    timeline_pane.setMinimumHeight(height)
    timeline_pane.setMaximumHeight(height)


def _resolve_asset_manager(asset_manager: AssetManager | None) -> AssetManager:
    if asset_manager is not None:
        if not isinstance(asset_manager, AssetManager):
            raise TypeError("asset_manager must be an AssetManager or None")
        return asset_manager
    try:
        from ..system_module import SystemModule

        return SystemModule.instance().asset_manager
    except RuntimeError:
        return AssetManager(asset_library=AssetLibrary())


def _resolve_render_parameters(
    render_parameters: RenderParameterRegistry | None,
) -> RenderParameterRegistry:
    if render_parameters is not None:
        if not isinstance(render_parameters, RenderParameterRegistry):
            raise TypeError("render_parameters must be a RenderParameterRegistry or None")
        return render_parameters
    try:
        from ..system_module import SystemModule

        return SystemModule.instance().render_parameters
    except RuntimeError:
        return RenderParameterRegistry()


def _resolve_log_service(log_service: LogService | None) -> LogService:
    if log_service is not None:
        if not isinstance(log_service, LogService):
            raise TypeError("log_service must be a LogService or None")
        return log_service
    try:
        from ..system_module import SystemModule

        return SystemModule.instance().log_service
    except RuntimeError:
        return LogService()


def _unique_entity_name(scene: Scene, base_name: str) -> str:
    names = {entity.name for entity in scene.entities}
    candidate = Tf.MakeValidIdentifier(base_name or "usd_asset")
    if candidate not in names:
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in names:
        suffix += 1
    return f"{candidate}_{suffix}"


class ViewportRenderDiagnosticsOverlay(QLabel):
    """Read-only diagnostics overlay for external viewport render callbacks."""

    def __init__(
        self,
        viewport: SceneViewport,
        *,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(viewport, SceneViewport):
            raise TypeError("viewport must be SceneViewport")
        if ui_scale is None:
            ui_scale = UiScaleController(parent=parent)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._viewport = viewport
        self._ui_scale = ui_scale
        self._fps_sample_time: float | None = None
        self._fps_sample_count = 0
        self._fps: float | None = None
        if isinstance(parent, QtViewportWidget):
            parent.frameSwapped.connect(self._record_presented_frame)
        self.setObjectName("viewport_render_diagnostics_overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        if parent is not None:
            parent.installEventFilter(self)
        self.set_ui_scale(self._ui_scale.scale)
        self.sync_from_viewport()

    def set_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        self.setStyleSheet(
            "QLabel { color: #d7d7d7; background: rgba(20, 24, 30, 210); "
            f"padding: {self._ui_scale.px(4)}px; "
            "font-family: monospace; "
            f"font-size: {self._ui_scale.px(10)}px; }}",
        )
        self._position_overlay()

    def eventFilter(self, watched: QWidget, event: QEvent) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._position_overlay()
        return super().eventFilter(watched, event)

    def _position_overlay(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        size = self.sizeHint()
        self.setGeometry(
            max(0, parent.width() - size.width() - 8),
            8 + 28,
            size.width(),
            size.height(),
        )

    def _record_presented_frame(self) -> None:
        now = perf_counter()
        if self._fps_sample_time is None:
            self._fps_sample_time = now
            return
        self._fps_sample_count += 1
        elapsed = now - self._fps_sample_time
        if elapsed < 0.5:
            return
        self._fps = self._fps_sample_count / elapsed
        self._fps_sample_time = now
        self._fps_sample_count = 0
        self.sync_from_viewport()

    def sync_from_viewport(self) -> None:
        if self._viewport._closed or not self._viewport.render_callback_registered:
            self.hide()
            return
        diagnostics = self._viewport.render_diagnostics()
        camera = self._viewport.camera
        self.setText(
            f"FPS: {'--' if self._fps is None else f'{self._fps:.1f}'}\n"
            f"ogl camera: ({camera.position[0]:.2f}, {camera.position[1]:.2f}, {camera.position[2]:.2f})\n"
            f"paint: {diagnostics['render_request_count']}  "
            f"callback: {diagnostics['render_callback_count']}",
        )
        self.adjustSize()
        self._position_overlay()
        self.show()


class _MaterialAssetDropHandler:
    """Assign a dragged MaterialAsset onto the picked Entity GeoView."""

    handler_id = "v07_material_to_geo_view"

    def __init__(
        self,
        viewport: SceneViewport,
        viewport_widget: QtViewportWidget,
    ) -> None:
        self._viewport = viewport
        self._viewport_widget = viewport_widget

    def accepts(self, request: AssetDropRequest) -> bool:
        return isinstance(request.asset, MaterialAsset)

    def resolve_target(self, request: AssetDropRequest) -> ScenePickResult | None:
        pick = self._viewport_widget.pick_at(*request.viewport_position)
        if pick is None or pick.view_id is None:
            return None
        return pick

    def handle(self, request: AssetDropRequest, target: object) -> bool:
        scene = self._viewport.scene
        if scene is None:
            raise RuntimeError("material drop requires an attached Scene")
        if not isinstance(request.asset, MaterialAsset):
            raise TypeError("material drop expects MaterialAsset")
        if not isinstance(target, ScenePickResult):
            raise TypeError("material drop target must be a ScenePickResult")
        if target.view_id is None:
            return False
        scene.assign_material(request.asset, target.entity, target.view_id)
        return True


class _UsdAssetDropHandler:
    """Mount a dragged USD AssetDesc via Scene.add_visual()."""

    handler_id = "v07_usd_asset_to_scene"

    def __init__(
        self,
        viewport: SceneViewport,
        viewport_widget: QtViewportWidget,
    ) -> None:
        self._viewport = viewport
        self._viewport_widget = viewport_widget

    def accepts(self, request: AssetDropRequest) -> bool:
        scene = self._viewport.scene
        if scene is not None and scene.finalized:
            return False
        return isinstance(request.asset, AssetDesc) and request.asset.kind == "usd"

    def resolve_target(self, request: AssetDropRequest) -> tuple[float, float, float]:
        target = self._viewport_widget.world_position_at(*request.viewport_position)
        if target is not None:
            return target
        camera = self._viewport_widget._active_camera()
        position = ek.vec3(*camera.position)
        forward = ek.math.normalize(ek.vec3(*camera.target) - position)
        point = position + forward * 1.0
        return (float(point[0]), float(point[1]), float(point[2]))

    def handle(self, request: AssetDropRequest, target: object) -> bool:
        scene = self._viewport.scene
        if scene is None:
            raise RuntimeError("USD drop requires an attached Scene")
        if scene.finalized:
            return False
        if not isinstance(request.asset, AssetDesc):
            raise TypeError("USD drop expects AssetDesc")
        if request.asset.kind != "usd":
            return False
        if not isinstance(target, tuple) or len(target) != 3:
            raise TypeError("USD drop target must be a 3-tuple")
        drop_xform = ek.transform(
            ek.vec3(float(target[0]), float(target[1]), float(target[2])),
            ek.quat(0.0, 0.0, 0.0, 1.0),
        )
        scene.add_visual(
            request.asset.path,
            name=_unique_entity_name(scene, Path(request.asset.path).stem),
            initial_transform=drop_xform,
            load_cameras=True,
        )
        return True


class _GaussianAssetDropHandler:
    """Mount a dragged 3DGS PLY AssetDesc via Scene.add_gaussian()."""

    handler_id = "v07_gaussian_asset_to_scene"

    def __init__(
        self,
        viewport: SceneViewport,
        viewport_widget: QtViewportWidget,
    ) -> None:
        self._viewport = viewport
        self._viewport_widget = viewport_widget

    def accepts(self, request: AssetDropRequest) -> bool:
        scene = self._viewport.scene
        if scene is not None and scene.finalized:
            return False
        return isinstance(request.asset, AssetDesc) and request.asset.kind == "gaussian"

    def resolve_target(self, request: AssetDropRequest) -> tuple[float, float, float]:
        target = self._viewport_widget.world_position_at(*request.viewport_position)
        if target is not None:
            return target
        return (0.0, 0.0, 0.0)

    def handle(self, request: AssetDropRequest, target: object) -> bool:
        scene = self._viewport.scene
        if scene is None:
            raise RuntimeError("3DGS drop requires an attached Scene")
        if scene.finalized:
            return False
        if not isinstance(request.asset, AssetDesc) or request.asset.kind != "gaussian":
            return False
        if not isinstance(target, tuple) or len(target) != 3:
            raise TypeError("3DGS drop target must be a 3-tuple")
        scene.add_gaussian(
            request.asset.path,
            name=_unique_entity_name(scene, Path(request.asset.path).stem),
            pos=(float(target[0]), float(target[1]), float(target[2])),
        )
        return True


class EditorLayout(QWidget):
    """Assemble v0.7 Outliner, Viewport, Parameter, Render Parameter, AssetManager, and Log panes."""

    def __init__(
        self,
        *,
        viewport_id: str | None = None,
        asset_manager: AssetManager | None = None,
        render_parameters: RenderParameterRegistry | None = None,
        log_service: LogService | None = None,
        ui_scale: UiScaleController | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._viewport_manager = ViewportManager.get_instance()
        if viewport_id is None:
            instance = self._viewport_manager.create_viewport()
            viewport_id = instance.viewport_id
        else:
            instance = self._viewport_manager.get_viewport(viewport_id)

        self._primary_viewport_id = viewport_id
        self._layout_viewport_ids = {viewport_id}
        self._viewport = instance.viewport
        self._controller = instance.controller
        self._next_viewport_serial = 2
        self._scene_changed_subscribed = False

        self._asset_manager = _resolve_asset_manager(asset_manager)
        self._log_service = _resolve_log_service(log_service)
        self._render_parameters = _resolve_render_parameters(render_parameters)
        self._asset_drop_router = AssetDropRouter()
        if ui_scale is None:
            ui_scale = UiScaleController(parent=self)
        if not isinstance(ui_scale, UiScaleController):
            raise TypeError("ui_scale must be UiScaleController or None")
        self._ui_scale = ui_scale

        self._outliner = self._controller.outliner
        self._parameter_panel = self._controller.parameter_panel
        self._tab_registry = TabPaneRegistry()
        self._register_builtin_tab_pane_types()

        self._viewport_widget = self._viewport_manager.create_qt_widget(
            viewport_id,
            log_service=self._log_service,
        )
        self._asset_drop_router.register(
            _MaterialAssetDropHandler(self._viewport, self._viewport_widget),
        )
        self._asset_drop_router.register(
            _UsdAssetDropHandler(self._viewport, self._viewport_widget),
        )
        self._asset_drop_router.register(
            _GaussianAssetDropHandler(self._viewport, self._viewport_widget),
        )
        self._viewport_widget.set_asset_drop_query(self.can_accept_asset_drop)
        self._viewport_widget.pick_result.connect(self._on_viewport_pick)
        self._viewport_widget.guide_picked.connect(self._on_viewport_guide_picked)
        self._viewport_widget.light_picked.connect(self._on_viewport_light_picked)
        self._viewport_widget.asset_drop_token_released.connect(
            self._on_asset_drop_token_released,
        )
        self._render_diagnostics_overlay = ViewportRenderDiagnosticsOverlay(
            self._viewport,
            ui_scale=self._ui_scale,
            parent=self._viewport_widget,
        )

        self._outliner_widget = QtSceneOutlinerWidget(
            self._outliner,
            ui_scale=self._ui_scale,
        )
        self._parameter_panel_widget = QtParameterPanelWidget(
            self._parameter_panel,
            log_service=self._log_service,
            ui_scale=self._ui_scale,
            on_list_components=self._controller.parameter_binding.component_add_entries,
            on_add_component=self._controller.parameter_binding.add_component,
        )
        self._render_parameter_pane_widget = QtRenderParameterPaneWidget(
            self._render_parameters,
            ui_scale=self._ui_scale,
        )
        self._asset_manager.set_material_assets(self._material_assets())
        self._asset_manager_widget = QtAssetManagerWidget(
            self._asset_manager,
            ui_scale=self._ui_scale,
        )
        self._log_tab_pane_widget = QtLogTabPaneWidget(
            self._log_service,
            ui_scale=self._ui_scale,
        )

        self._asset_manager_widget.material_selected.connect(self._on_material_asset_selected)
        self._asset_manager_widget.material_create_requested.connect(
            self._on_material_create_requested,
        )
        self._asset_manager_widget.material_duplicate_requested.connect(
            self._on_material_duplicate_requested,
        )
        self._controller.set_drag_finish_callback(self._viewport_widget.finish_gizmo_drag)
        self._controller.set_transform_changed_callback(self._on_transform_changed)
        self._controller.set_material_changed_callback(self._on_material_changed)
        self._controller.set_material_binding_changed_callback(
            self._on_material_binding_changed,
        )
        self._controller.set_component_changed_callback(self._on_component_changed)
        self._controller.set_light_changed_callback(self._on_light_changed)
        self._outliner_widget.prim_selected.connect(self._on_outliner_selection_changed)
        self._outliner_widget.frame_requested.connect(self._frame_outliner_selection)
        self._outliner_widget.add_light_requested.connect(self._on_outliner_add_light_requested)
        self._outliner_widget.set_add_light_enabled_query(self._can_create_light)

        self._workspace_layout = self._build_workspace_layout()
        self._workspace_widget = QtTabPaneLayoutAdapter(
            self._workspace_layout,
            {
                "scene_outline": self._outliner_widget,
                "viewport": self._viewport_widget,
                "parameter_panel": self._scrollable_parameter_content(
                    self._parameter_panel_widget,
                    "parameter_panel",
                ),
                "render_parameter": self._scrollable_parameter_content(
                    self._render_parameter_pane_widget,
                    "render_parameter",
                ),
                "asset_manager": self._asset_manager_widget,
                "log": self._log_tab_pane_widget,
            },
            ui_scale=self._ui_scale,
            parent=self,
        )
        self._workspace_widget.add_pane_requested.connect(self._create_tab_pane)
        self._workspace_widget.close_active_pane_requested.connect(self._close_active_tab_pane)

        self._time_view_controller = TimeViewController()
        self._time_view = TimeView(self._time_view_controller)
        self._timeline_scene_binding = TimelineSceneBinding(
            self._time_view_controller,
            on_scene_evaluated=self._on_timeline_scene_evaluated,
            on_error=self._on_timeline_error,
        )
        self._timeline_pane = Pane(
            "timeline",
            "",
            ui_scale=self._ui_scale,
            parent=self,
        )
        self._time_view_adapter = _QtTimeViewAdapter(
            self._time_view,
            ui_scale=self._ui_scale,
            parent=self._timeline_pane.content_widget(),
        )
        timeline_content_layout = self._timeline_pane.content_layout()
        timeline_content_layout.setContentsMargins(0, 0, 0, 0)
        timeline_content_layout.setSpacing(0)
        timeline_content_layout.addWidget(self._time_view_adapter)

        self._root_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._root_splitter.setObjectName("editor_root_splitter")
        self._root_splitter.setChildrenCollapsible(False)
        self._root_splitter.addWidget(self._workspace_widget)
        self._root_splitter.addWidget(self._timeline_pane)
        self._root_splitter.setStretchFactor(0, 1)
        self._root_splitter.setStretchFactor(1, 0)

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)
        self._root_layout.setSpacing(0)
        self._root_layout.addWidget(self._root_splitter)

        self._ui_scale.scale_changed.connect(self.apply_ui_scale)
        self.apply_ui_scale(self._ui_scale.scale)
        self._sync_timeline_scene(self._viewport.scene)
        # Fix-1: subscribe to primary viewport scene changes so Outliner, ParameterBinding,
        # and AssetManager.material_assets stay synchronized on set_scene() and File -> Open.
        self._viewport.subscribe_scene_changed(self._on_scene_changed)
        self._scene_changed_subscribed = True
        self.destroyed.connect(lambda: self._close_managed_viewports())

    @staticmethod
    def _scrollable_parameter_content(content: QWidget, pane_id: str) -> QScrollArea:
        area = QScrollArea()
        area.setObjectName(f"{pane_id}_scroll")
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(content)
        return area

    def _register_builtin_tab_pane_types(self) -> None:
        self._tab_registry.register(
            TabPaneType("scene_outline", "场景大纲视图", instance_policy=InstancePolicy.SINGLETON),
        )
        self._tab_registry.register(
            TabPaneType(
                "viewport",
                "3D Viewport",
                instance_policy=InstancePolicy.MULTIPLE,
                closable=True,
                user_creatable=True,
            ),
        )
        self._tab_registry.register(
            TabPaneType("parameter_panel", "参数面板", instance_policy=InstancePolicy.SINGLETON),
        )
        self._tab_registry.register(
            TabPaneType(
                "render_parameter",
                "Render Parameter",
                instance_policy=InstancePolicy.SINGLETON,
            ),
        )
        self._tab_registry.register(
            TabPaneType("asset_manager", "Asset Manager", instance_policy=InstancePolicy.SINGLETON),
        )
        self._tab_registry.register(
            TabPaneType("log", "Log", instance_policy=InstancePolicy.SINGLETON),
        )

    def _build_workspace_layout(self) -> TabPaneLayout:
        panes = {
            pane_type: self._tab_registry.create(
                pane_type,
                pane_id=pane_type,
                view_key=self._primary_viewport_id if pane_type == "viewport" else pane_type,
                closable=False if pane_type == "viewport" else None,
            )
            for pane_type in TAB_PANE_IDS
        }
        scene_outline = TabPaneContainer("scene_outline_container")
        scene_outline.add_pane(panes["scene_outline"])
        viewport = TabPaneContainer("viewport_container")
        viewport.add_pane(panes["viewport"])
        parameter_panel = TabPaneContainer("parameter_panel_container")
        parameter_panel.add_pane(panes["parameter_panel"])
        parameter_panel.add_pane(panes["render_parameter"], activate=False)
        asset_manager = TabPaneContainer("asset_manager_container")
        asset_manager.add_pane(panes["asset_manager"])
        asset_manager.add_pane(panes["log"], activate=False)
        viewport_parameters = TabPaneSplit(
            SplitOrientation.HORIZONTAL,
            viewport,
            parameter_panel,
            ratio=700.0 / (700.0 + 260.0),
        )
        top = TabPaneSplit(
            SplitOrientation.HORIZONTAL,
            scene_outline,
            viewport_parameters,
            ratio=220.0 / (220.0 + 880.0),
        )
        root = TabPaneSplit(
            SplitOrientation.VERTICAL,
            top,
            asset_manager,
            ratio=500.0 / (500.0 + 220.0),
        )
        return TabPaneLayout(root, registry=self._tab_registry)

    def _create_tab_pane(self, container_id: str, pane_type: str) -> None:
        """Create an extra Viewport tab using live primary viewport config (Fix-2)."""
        if pane_type != "viewport":
            raise ValueError("only viewport tabs can be created dynamically in MVP")
        self._workspace_layout.find_container(container_id)
        primary = self._viewport_manager.get_viewport(self._primary_viewport_id)
        viewport_id = self._next_viewport_id()
        self._viewport_manager.create_viewport(
            viewport_id=viewport_id,
            render_mode=primary.render_mode,
            content_kind=primary.content_kind,
            render_callback=primary.render_callback,
            render_data=primary.render_data,
        )
        try:
            widget = self._viewport_manager.create_qt_widget(
                viewport_id,
                log_service=self._log_service,
            )
            pane = self._tab_registry.create("viewport", pane_id=viewport_id, view_key=viewport_id)
            self._layout_viewport_ids.add(viewport_id)
            self._workspace_widget.register_content_widget(viewport_id, widget)
            self._workspace_layout.add_pane(pane, container_id)
        except Exception:
            self._layout_viewport_ids.discard(viewport_id)
            if self._content_widget_registered(viewport_id):
                self._workspace_widget.unregister_content_widget(viewport_id)
            self._viewport_manager.close_viewport(viewport_id)
            raise

    def _close_active_tab_pane(self, container_id: str) -> None:
        container = self._workspace_layout.find_container(container_id)
        active = container.active_pane
        if active is None:
            raise RuntimeError("TabPaneContainer has no active pane")
        if not self._workspace_layout.can_close_pane(active.pane_id):
            raise ValueError("active pane cannot be closed")
        closed = self._workspace_layout.close_pane(active.pane_id)
        widget = self._workspace_widget.unregister_content_widget(closed.pane_id)
        self._viewport_manager.close_viewport(closed.view_key)
        self._layout_viewport_ids.discard(closed.view_key)
        widget.deleteLater()

    def _close_managed_viewports(self) -> None:
        self._timeline_scene_binding.close()
        if self._scene_changed_subscribed and not self._viewport._closed:
            try:
                self._viewport.unsubscribe_scene_changed(self._on_scene_changed)
            except ValueError:
                pass
        self._scene_changed_subscribed = False
        if shiboken6.isValid(self._asset_manager_widget):
            self._asset_manager_widget.close()
        if shiboken6.isValid(self._parameter_panel_widget):
            self._parameter_panel_widget.close()
        for viewport_id in tuple(self._layout_viewport_ids):
            self._viewport_manager.close_viewport(viewport_id)
        self._layout_viewport_ids.clear()

    def _next_viewport_id(self) -> str:
        while True:
            viewport_id = f"viewport_{self._next_viewport_serial}"
            self._next_viewport_serial += 1
            if not self._viewport_manager.has_viewport(viewport_id):
                return viewport_id

    def _content_widget_registered(self, pane_id: str) -> bool:
        try:
            self._workspace_widget.content_widget(pane_id)
        except KeyError:
            return False
        return True

    def _sync_timeline_scene(self, scene: Scene | None) -> None:
        self._timeline_scene_binding.set_scene(scene)
        can_play = scene is not None and bool(scene.finalized)
        if not can_play:
            self._time_view_controller.pause()
        if shiboken6.isValid(self._time_view_adapter):
            self._time_view_adapter.setEnabled(can_play)

    def _on_timeline_scene_evaluated(self, scene: Scene) -> None:
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            instance.viewport.sync_simulation(env_index=self._timeline_scene_binding.env_index)
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    def _on_timeline_error(self, exc: Exception) -> None:
        self._log_service.error(
            "timeline simulation step failed",
            operation="timeline_step",
            exception=exc,
            traceback_object=exc.__traceback__,
        )

    def _on_scene_changed(self, scene: Scene | None) -> None:
        """Synchronize Outliner, ParameterBinding, AssetManager, and Timeline on scene change."""
        if self._viewport._closed:
            return
        self._outliner.set_scene(scene)
        self._outliner_widget.set_snapshot(self._outliner.snapshot())
        self._controller._sync_scene_binding()
        self._sync_timeline_scene(scene)
        self.sync_material_assets()
        self._viewport_widget.request_render()

    def _frame_outliner_selection(self, selection: PrimSelection | None) -> None:
        if not isinstance(selection, PrimSelection):
            return
        selected = self._controller.selected_prim
        same_node = (
            selected is not None
            and selected.node_kind == selection.node_kind
            and selected.entity is selection.entity
            and selected.xform_node_id == selection.xform_node_id
            and selected.view_ids == selection.view_ids
        )
        if not same_node:
            self._controller.on_prim_selected(selection)
        if self._controller.frame_selection(viewport_aspect=self._viewport_aspect()):
            self._viewport_widget.update()

    def _viewport_aspect(self) -> float:
        return max(1, self._viewport_widget.width()) / max(1, self._viewport_widget.height())

    def _on_outliner_selection_changed(self, selection: PrimSelection | None) -> None:
        self._viewport_widget.finish_gizmo_drag()
        if selection is None or isinstance(selection, PrimSelection):
            self._controller.on_prim_selected(selection)
        self._viewport_widget.update()

    def _on_transform_changed(self, _entity, _xform_node_id: int | None) -> None:
        scene = self._viewport.scene
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    def _on_material_changed(self, _asset: MaterialAsset) -> None:
        self.sync_material_assets()
        scene = self._viewport.scene
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    def _on_material_binding_changed(
        self,
        _entity,
        _xform_node_id: int | None,
    ) -> None:
        self.sync_material_assets()
        scene = self._viewport.scene
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            if instance.viewport is not self._viewport:
                instance.viewport.sync_scene()
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    def _can_create_light(self) -> bool:
        scene = self._viewport.scene
        return scene is not None and not bool(scene.finalized)

    def create_light(
        self,
        kind: LightKind,
        *,
        name: str | None = None,
    ) -> Entity | None:
        """Create a default v0.7 light in the active configuring Scene and select it."""
        scene = self._viewport.scene
        if scene is None or scene.finalized:
            return None
        light = create_default_light(kind)
        light_name = _unique_entity_name(scene, f"{kind}_light") if name is None else name
        entity = scene.add_light(light, name=light_name)
        self._notify_scene_lights_changed(scene)
        self._outliner_widget.set_snapshot(self._outliner.snapshot())
        selection = self._outliner.selection_for_entity(entity)
        self._outliner_widget.focus_selection(selection)
        return entity

    def _on_outliner_add_light_requested(self, kind: str) -> None:
        self.create_light(kind)  # type: ignore[arg-type]

    def _notify_scene_lights_changed(self, scene: Scene | None) -> None:
        if scene is None:
            return
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            instance.viewport.mark_light_changed()
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    def _on_light_changed(self, _entity: Entity) -> None:
        scene = self._viewport.scene
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            if instance.viewport is not self._viewport:
                instance.viewport.mark_light_changed()
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    def _on_component_changed(self, _entity, _xform_node_id: int | None) -> None:
        scene = self._viewport.scene
        for viewport_id in self._viewport_manager.viewport_ids:
            instance = self._viewport_manager.get_viewport(viewport_id)
            if instance.viewport.scene is not scene:
                continue
            task = instance.task
            if (
                task.view_source.kind == "scene_camera"
                and task.view_source not in task.available_view_sources
            ):
                task.set_view_source(ViewportViewSource.free())
            if instance.qt_widget is not None:
                instance.qt_widget.request_render()

    @property
    def asset_drop_router(self) -> AssetDropRouter:
        return self._asset_drop_router

    def register_asset_drop_handler(self, handler: AssetDropHandler) -> None:
        self._asset_drop_router.register(handler)

    def unregister_asset_drop_handler(self, handler_id: str) -> None:
        self._asset_drop_router.unregister(handler_id)

    def _on_material_create_requested(self) -> None:
        scene = self._viewport.scene
        if scene is None:
            raise RuntimeError("Add Material requires an attached Scene")
        asset = scene.create_material()
        self._viewport.sync_scene()
        self.sync_material_assets()
        self._asset_manager_widget.select_asset(asset)
        self._controller.select_material(asset)

    def _on_material_duplicate_requested(self, asset: MaterialAsset) -> None:
        if not isinstance(asset, MaterialAsset):
            raise TypeError("material asset must be a MaterialAsset")
        scene = self._viewport.scene
        if scene is None:
            raise RuntimeError("Duplicate Material requires an attached Scene")
        duplicate = scene.duplicate_material(asset)
        self._viewport.sync_scene()
        self.sync_material_assets()
        self._asset_manager_widget.select_asset(duplicate)
        self._controller.select_material(duplicate)

    def _on_material_asset_selected(self, asset: MaterialAsset) -> None:
        if not isinstance(asset, MaterialAsset):
            raise TypeError("material asset selection must be MaterialAsset")
        self._controller.select_material(asset)

    def _on_asset_drop_token_released(self, token: str, x: float, y: float) -> None:
        asset = resolve_asset_drag_token(token)
        if asset is None:
            return
        request = AssetDropRequest(asset=asset, viewport_position=(x, y))
        try:
            handled = self._asset_drop_router.dispatch(request)
            if not handled:
                return
            self._viewport_widget.sync_scene()
            if isinstance(asset, AssetDesc) and asset.kind in {"usd", "gaussian"}:
                self._outliner_widget.set_snapshot(self._outliner.snapshot())
            self.sync_material_assets()
            if (
                self._parameter_panel.source is not None
                and self._parameter_panel.selection is not None
            ):
                self._parameter_panel.refresh()
        except Exception as exc:
            self._log_service.error(
                "asset drop dispatch failed",
                operation="asset_drop",
                context={"screen_x": x, "screen_y": y},
                exception=exc,
                traceback_object=exc.__traceback__,
            )

    def can_accept_asset_drop(self, token: str, screen_x: float, screen_y: float) -> bool:
        asset = resolve_asset_drag_token(token)
        if asset is None:
            return False
        return self._asset_drop_router.can_dispatch(
            AssetDropRequest(asset=asset, viewport_position=(screen_x, screen_y)),
        )

    def _on_viewport_pick(self, pick: ScenePickResult | None) -> None:
        if pick is None:
            self._controller.on_pick_result(None)
            blocker = QSignalBlocker(self._outliner_widget)
            try:
                self._outliner_widget.focus_selection(None)
            finally:
                del blocker
            return
        if not isinstance(pick, ScenePickResult):
            raise TypeError("viewport pick must be a ScenePickResult or None")
        selection = (
            self._outliner.selection_for_entity(pick.entity)
            if pick.view_id is None
            else self._outliner.selection_for_view_id(pick.entity, pick.view_id)
        )
        selected = self._controller.selected_prim
        if (
            selected is None
            or selected.entity is not selection.entity
            or selected.xform_node_id != selection.xform_node_id
            or selected.view_ids != selection.view_ids
            or selected.prim_path != selection.prim_path
        ):
            self._controller.on_pick_result(pick)
        blocker = QSignalBlocker(self._outliner_widget)
        try:
            self._outliner_widget.focus_selection(selection)
        finally:
            del blocker

    def _on_viewport_light_picked(self, entity: Entity) -> None:
        if not isinstance(entity, Entity):
            raise TypeError("viewport light pick must be a lambdasim Entity")
        selection = self._outliner.selection_for_entity(entity)
        blocker = QSignalBlocker(self._outliner_widget)
        try:
            self._outliner_widget.focus_selection(selection)
        finally:
            del blocker

    def _on_viewport_guide_picked(self, guide_pick: GuidePickResult) -> None:
        if not isinstance(guide_pick, GuidePickResult):
            raise TypeError("viewport guide pick must be a GuidePickResult")
        selection = self._controller.selected_prim
        if (
            selection is None
            or selection.entity is not guide_pick.entity
            or selection.xform_node_id != guide_pick.xform_node_id
        ):
            if guide_pick.entity is None:
                selection = self._outliner.selection_for_scene()
            else:
                selection = self._outliner.selection_for_entity(
                    guide_pick.entity,
                    xform_node_id=guide_pick.xform_node_id,
                )
        blocker = QSignalBlocker(self._outliner_widget)
        try:
            self._outliner_widget.focus_selection(selection)
        finally:
            del blocker

    def apply_ui_scale(self, scale: float) -> None:
        if scale != self._ui_scale.scale:
            self._ui_scale.set_scale(scale)
        margin = self._ui_scale.px(6)
        self._root_layout.setContentsMargins(margin, margin, margin, margin)
        self._root_layout.setSpacing(0)
        self._workspace_widget.set_ui_scale(scale)
        self._outliner_widget.set_ui_scale(scale)
        self._parameter_panel_widget.set_ui_scale(scale)
        self._render_parameter_pane_widget.set_ui_scale(scale)
        self._asset_manager_widget.set_ui_scale(scale)
        self._render_diagnostics_overlay.set_ui_scale(scale)
        self._timeline_pane.set_ui_scale(scale)
        self._time_view_adapter.set_ui_scale(scale)
        _set_timeline_height(self._timeline_pane, self._ui_scale)
        self._root_layout.activate()

    def tab_pane(self, pane_id: str) -> TabPane:
        return self._workspace_layout.find_pane(pane_id)

    def tab_container(self, container_id: str) -> QtTabPaneContainerWidget:
        return self._workspace_widget.container_widget(container_id)

    def register_tab_pane_type(self, pane_type: TabPaneType) -> None:
        self._tab_registry.register(pane_type)

    @property
    def viewport(self) -> SceneViewport:
        return self._viewport

    @property
    def controller(self) -> SceneViewportController:
        return self._controller

    @property
    def viewport_widget(self) -> QtViewportWidget:
        return self._viewport_widget

    @property
    def outliner(self) -> SceneOutliner:
        return self._outliner

    @property
    def outliner_widget(self) -> QtSceneOutlinerWidget:
        return self._outliner_widget

    @property
    def parameter_panel(self) -> ParameterPanel:
        return self._parameter_panel

    @property
    def parameter_panel_widget(self) -> QtParameterPanelWidget:
        return self._parameter_panel_widget

    @property
    def render_parameters(self) -> RenderParameterRegistry:
        return self._render_parameters

    @property
    def render_parameter_pane_widget(self) -> QtRenderParameterPaneWidget:
        return self._render_parameter_pane_widget

    @property
    def asset_manager(self) -> AssetManager:
        return self._asset_manager

    @property
    def asset_manager_widget(self) -> QtAssetManagerWidget:
        return self._asset_manager_widget

    @property
    def render_diagnostics_overlay(self) -> ViewportRenderDiagnosticsOverlay:
        return self._render_diagnostics_overlay

    @property
    def workspace_layout(self) -> TabPaneLayout:
        return self._workspace_layout

    @property
    def workspace_widget(self) -> QtTabPaneLayoutAdapter:
        return self._workspace_widget

    @property
    def tab_registry(self) -> TabPaneRegistry:
        return self._tab_registry

    @property
    def time_view(self) -> TimeView:
        return self._time_view

    @property
    def time_view_controller(self) -> TimeViewController:
        return self._time_view_controller

    @property
    def timeline_scene_binding(self) -> TimelineSceneBinding:
        return self._timeline_scene_binding

    def sync_material_assets(self) -> None:
        self._asset_manager_widget.set_assets(self._material_assets())

    def _material_assets(self) -> tuple[MaterialAsset, ...]:
        scene = self._viewport.scene
        return () if scene is None else scene.material_assets


__all__ = [
    "EditorLayout",
    "TAB_PANE_IDS",
    "ViewportRenderDiagnosticsOverlay",
    "_MaterialAssetDropHandler",
    "_UsdAssetDropHandler",
]
