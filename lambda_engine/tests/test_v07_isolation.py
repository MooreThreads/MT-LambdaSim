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

"""L2 isolation gate tests for lambda_engine."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SRC = _REPO_ROOT / "src"
_V07_ENGINE_ROOT = _REPO_ROOT / "lambda_engine" / "src" / "lambda_engine"
_V07_ROOT_MODULES = (
    "__init__.py",
    "application.py",
    "render_delegate.py",
    "system_module.py",
    "viewport_manager.py",
)

_FORBIDDEN_IMPORT_PREFIXES = (
    "lambda_engine.components",
    "lambda_engine.app",
    "lambda_engine.debug_log",
    "lambda_engine.material_preview_renderer",
    "lambda_engine.integrations",
    "lambda_engine.ui.main_window",
    "lambda_engine.ui.layout",
    "lambda_engine.ui.file_menu",
    "lambda_engine.ui.outliner",
    "lambda_engine.ui.qt_outliner",
    "lambda_engine.ui.parameter_binding",
    "lambda_engine.ui.scene_viewport_controller",
    "lambda_engine.ui.viewport",
    "lambda_engine.ui.viewport_manager",
    "lambda_engine.ui.viewport_adapter",
    "lambda_engine.ui.viewport_transforms",
    "lambda_engine.ui.viewport_render_data",
    "lambda_engine.ui.viewport_render_session",
    "lambda_engine.ui.viewport_render_task",
    "lambda_engine.ui.qt_viewport",
    "lambda_engine.ui.qt_viewport_toolbar",
    "lambda_engine.ui.asset_manager",
    "lambda_engine.ui.qt_asset_manager",
    "lambda_engine.widgets.parameter_panel",
)

_ALLOWED_UI_MODULES = {
    "lambda_engine.ui.asset_manager_api",
    "lambda_engine.ui.box_srt_gizmo",
    "lambda_engine.ui.camera_controller",
    "lambda_engine.ui.color",
    "lambda_engine.ui.gizmo",
    "lambda_engine.ui.gizmo_controller",
    "lambda_engine.ui.gizmo_screen_geometry",
    "lambda_engine.ui.material_library",
    "lambda_engine.ui.ogl_material_library",
    "lambda_engine.ui.ogl_shader_library",
    "lambda_engine.ui.pane",
    "lambda_engine.ui.parameter",
    "lambda_engine.ui.parameter_editor",
    "lambda_engine.ui.parameter_panel",
    "lambda_engine.ui.parameter_schema",
    "lambda_engine.ui.qt_drag_ghost",
    "lambda_engine.ui.qt_file_dialog",
    "lambda_engine.ui.qt_log_pane",
    "lambda_engine.ui.qt_menu_bar",
    "lambda_engine.ui.qt_opengl_renderer",
    "lambda_engine.ui.qt_tab_pane",
    "lambda_engine.ui.render_parameters",
    "lambda_engine.ui.tab_pane",
    "lambda_engine.ui.theme",
    "lambda_engine.ui.top_menu",
    "lambda_engine.ui.ui_scale",
    "lambda_engine.ui.viewport_coordinate_gnomon",
    "lambda_engine.ui.viewport_grid",
    "lambda_engine.ui.viewport_opaque_batches",
    "lambda_engine.ui.viewport_renderer",
    "lambda_engine.ui.viewport_topology_staging",
    "lambda_engine.ui.viewport_transform_buffers",
    "lambda_engine.ui.viewport_vertex_compaction",
    "lambda_engine.ui.viewport_vertex_staging",
    "lambda_engine.ui.viewport_wire_batches",
}


def _resolve_relative_import(file_path: Path, level: int, module: str | None) -> str:
    rel_parts = file_path.relative_to(_REPO_ROOT / "lambda_engine" / "src").with_suffix("").parts
    pkg_parts = rel_parts[:-1] if rel_parts[-1] == "__init__" else rel_parts[:-1]
    base = pkg_parts[: len(pkg_parts) - (level - 1)]
    if module:
        return ".".join((*base, *module.split(".")))
    return ".".join(base)


def _is_forbidden_module(name: str) -> bool:
    if name in _ALLOWED_UI_MODULES:
        return False
    for prefix in _FORBIDDEN_IMPORT_PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            return True
    return False


def test_v07_public_exports_are_strict() -> None:
    import lambda_engine as lev07

    assert lev07.__all__ == [
        "LambdaApplication",
        "LambdaRenderViewportDelegate",
        "SystemModule",
        "ViewportManager",
        "attach_render_delegate",
        "create_application",
    ]
    assert not hasattr(lev07, "create_main_window")


def test_v07_clean_subprocess_import_has_zero_v06_leaks() -> None:
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(_V07_ENGINE_ROOT.parent)!r})\n"
        f"sys.path.insert(0, {str(_REPO_SRC)!r})\n"
        "import lambda_engine as lev07\n"
        "assert lev07.__all__ == ['LambdaApplication', 'LambdaRenderViewportDelegate', 'SystemModule', 'ViewportManager', 'attach_render_delegate', 'create_application']\n"
        "assert not hasattr(lev07, 'create_main_window')\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    loaded = json.loads(proc.stdout)
    # Python automatically registers parent package 'lambdasim' when importing 'lambdasim';
    # verify zero legacy non-v07 'lambdasim.*' submodules and zero legacy 'lambda_engine.*' modules.
    leaked = [name for name in loaded if name != "lambdasim" and _is_forbidden_module(name)]
    assert leaked == [], f"legacy v0.6 modules leaked into sys.modules: {leaked}"


def test_v07_ast_has_zero_legacy_imports() -> None:
    violations: list[str] = []
    root_files = [_V07_ENGINE_ROOT / name for name in _V07_ROOT_MODULES]
    py_files = sorted([*root_files, *(_V07_ENGINE_ROOT / "editor").rglob("*.py")])
    assert len(py_files) >= 24

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module(alias.name):
                        violations.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    resolved = _resolve_relative_import(path, node.level, node.module)
                    for alias in node.names:
                        candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                        if _is_forbidden_module(resolved) or _is_forbidden_module(candidate):
                            violations.append(
                                f"{path}:{node.lineno}: from {resolved} import {alias.name}",
                            )
                elif node.module is not None:
                    if _is_forbidden_module(node.module):
                        violations.append(f"{path}:{node.lineno}: from {node.module}")
                    for alias in node.names:
                        candidate = f"{node.module}.{alias.name}"
                        if _is_forbidden_module(candidate):
                            violations.append(
                                f"{path}:{node.lineno}: from {node.module} import {alias.name}",
                            )

    assert violations == [], "forbidden legacy imports found:\n" + "\n".join(violations)
