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

"""LambdaEngine v0.7 editor panels, controllers, and layout components."""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AssetDesc": (".asset_library", "AssetDesc"),
    "AssetLibrary": (".asset_library", "AssetLibrary"),
    "FavouriteRoot": (".asset_library", "FavouriteRoot"),
    "AssetManager": (".asset_manager", "AssetManager"),
    "MaterialPreviewRenderer": (".material_preview_renderer", "MaterialPreviewRenderer"),
    "ViewportRenderDataBinding": (".viewport_render_data", "ViewportRenderDataBinding"),
    "ViewportRenderDataSource": (".viewport_render_data", "ViewportRenderDataSource"),
    "RenderSessionRegistry": (".viewport_render_session", "RenderSessionRegistry"),
    "SceneViewportAdapter": (".viewport_adapter", "SceneViewportAdapter"),
    "SceneSimViewportSync": (".sim_viewport_sync", "SceneSimViewportSync"),
    "SimViewportFrame": (".sim_viewport_sync", "SimViewportFrame"),
    "TimelineSceneBinding": (".timeline_scene_binding", "TimelineSceneBinding"),
    "PickIdCodec": (".viewport", "PickIdCodec"),
    "ScenePickResult": (".viewport", "ScenePickResult"),
    "SceneViewport": (".viewport", "SceneViewport"),
    "ViewportRenderTask": (".viewport_render_task", "ViewportRenderTask"),
    "QtViewportToolbarOverlay": (".qt_viewport_toolbar", "QtViewportToolbarOverlay"),
    "OutlinerNode": (".outliner", "OutlinerNode"),
    "OutlinerSnapshot": (".outliner", "OutlinerSnapshot"),
    "PrimSelection": (".outliner", "PrimSelection"),
    "SceneOutliner": (".outliner", "SceneOutliner"),
    "QtSceneOutlinerWidget": (".qt_outliner", "QtSceneOutlinerWidget"),
    "MaterialSelection": (".parameter_binding", "MaterialSelection"),
    "MaterialSlotRow": (".parameter_binding", "MaterialSlotRow"),
    "ComponentEditorAdapter": (".component_adapter", "ComponentEditorAdapter"),
    "ComponentGroupSession": (".component_adapter", "ComponentGroupSession"),
    "ComponentGizmoTarget": (".component_adapter", "ComponentGizmoTarget"),
    "GripperSlotEditorAdapter": (".component_adapter", "GripperSlotEditorAdapter"),
    "GripperSlotGizmoTarget": (".component_adapter", "GripperSlotGizmoTarget"),
    "register_component_editor_adapter": (
        ".component_adapter",
        "register_component_editor_adapter",
    ),
    "get_component_editor_adapter": (".component_adapter", "get_component_editor_adapter"),
    "list_component_editor_adapters": (".component_adapter", "list_component_editor_adapters"),
    "build_fallback_component_session": (
        ".component_adapter",
        "build_fallback_component_session",
    ),
    "guide_bounds_from_records": (".guide", "guide_bounds_from_records"),
    "SceneParameterBinding": (".parameter_binding", "SceneParameterBinding"),
    "QtParameterPanelWidget": (".qt_parameter_panel", "QtParameterPanelWidget"),
    "SceneViewportController": (".scene_viewport_controller", "SceneViewportController"),
    "QtViewportWidget": (".qt_viewport", "QtViewportWidget"),
    "QtAssetManagerWidget": (".qt_asset_manager", "QtAssetManagerWidget"),
    "FileDialogProvider": (".file_menu", "FileDialogProvider"),
    "FileMenuController": (".file_menu", "FileMenuController"),
    "LightGizmoControllerV07": (".light_gizmo", "LightGizmoControllerV07"),
    "LightKind": (".light_gizmo", "LightKind"),
    "LightMenuController": (".light_menu", "LightMenuController"),
    "create_default_light": (".light_gizmo", "create_default_light"),
    "EditorLayout": (".layout", "EditorLayout"),
    "MainWindow": (".main_window", "MainWindow"),
}


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
