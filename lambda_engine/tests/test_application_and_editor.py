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

"""L6 Qt offscreen integration tests for lambda_engine application, editor, and Fix-1..4."""

from __future__ import annotations

from math import isclose
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
import pytest

import lambda_engine as lev07
from lambda_engine.ui.viewport_renderer import ViewportColorFrame
from lambda_engine.editor.asset_library import AssetDesc
from lambda_engine.editor.file_menu import (
    FILE_OPEN_ID,
    FILE_SAVE_ID,
    FileMenuController,
)
from lambda_engine.editor.qt_asset_manager import (
    _register_drag_asset,
    _release_drag_asset,
)
from lambda_engine.editor.viewport import ScenePickResult
from lambdasim import Scene

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _require_assetdock_asset(rel_path: str) -> Path:
    env_dir = os.environ.get("LAMBDA_ASSETDOCK_DIR")
    if env_dir:
        base = Path(env_dir).expanduser().resolve()
        asset_root = base / "asset" if (base / "asset").is_dir() else base
    else:
        asset_root = _REPO_ROOT / "assets" / "lambda-assetdock" / "asset"
    path = asset_root / rel_path
    if not path.exists():
        pytest.skip(
            f"MT-LambdaAssetDock asset not found at {path}; "
            "run 'python assets/download_assets.py' or set LAMBDA_ASSETDOCK_DIR."
        )
    return path


class _StubDialogs:
    def __init__(self, *, open_path: Path | None = None, save_path: Path | None = None) -> None:
        self.open_path = open_path
        self.save_path = save_path
        self.errors: list[tuple[str, str]] = []

    def choose_open_path(self) -> Path | None:
        return self.open_path

    def choose_save_path(self, *, suggested_path: Path | None) -> Path | None:
        del suggested_path
        return self.save_path

    def show_error(self, title: str, message: str) -> None:
        self.errors.append((title, message))


def _dummy_render_callback(request) -> ViewportColorFrame:
    w, h = request.resolution
    return ViewportColorFrame(width=w, height=h, data=bytes(w * h * 4), pixel_format="rgba8")


@pytest.fixture(autouse=True)
def _clean_v07_singletons():
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


def test_create_application_hidden_window_fixes_and_editor_workflow(tmp_path: Path) -> None:
    usd_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/usd/catl_a_314ah_lfp.usd"
    )
    texture_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/textures/CATL_A_314Ah_sticker.png"
    )

    scene = Scene()
    entity = scene.add_visual(usd_path, name="battery_0", load_cameras=True)
    app = lev07.create_application(scene, argv=["test_v07"])
    scene2: Scene | None = None
    try:
        # 1. Hidden window, no initializeGL, default viewport registered.
        assert not app.main_window.isVisible()
        assert not app.main_window.viewport_widget.gl_initialized
        assert app.system_module.primary_viewport_id == "viewport"
        vp = lev07.ViewportManager.get_instance().get_viewport("viewport")
        assert vp.scene is scene
        assert vp.viewport is app.main_window.viewport
        assert len(vp.viewport.snapshot.records) > 0
        for record in vp.viewport.snapshot.records:
            if record.material_binding is not None:
                resolved = vp.viewport.materials.resolve(record.material_binding.name)
                assert resolved.name == record.material_binding.name

        # 2. Fix-3: add_render_callback after create_application updates ViewportInstance.render_callback.
        assert vp.render_callback is None
        vp.viewport.add_render_callback(_dummy_render_callback, name="Lambda Render")
        assert vp.render_callback is _dummy_render_callback

        # 3. Fix-4: programmatic set_render_mode immediately syncs toolbar button label.
        toolbar = app.main_window.viewport_widget.viewport_toolbar
        assert toolbar is not None
        assert toolbar.render_button.text() == "OpenGL"
        vp.task.set_render_mode("lambda_render")
        assert toolbar.render_button.text() == "Lambda Render"
        vp.task.set_render_mode("opengl")
        assert toolbar.render_button.text() == "OpenGL"

        # 4. Fix-2: newly created extra Viewport tab dynamically picks up updated render_callback & render_data.
        layout = app.main_window.editor_layout
        layout._create_tab_pane("viewport_container", "viewport")
        extra_ids = [vid for vid in lev07.ViewportManager.get_instance().viewport_ids if vid != "viewport"]
        assert len(extra_ids) == 1
        extra_vp = lev07.ViewportManager.get_instance().get_viewport(extra_ids[0])
        assert extra_vp.render_callback is _dummy_render_callback
        assert extra_vp.render_data is vp.render_data

        # 5. Ctrl+D clone entity via MainWindow._duplicate_selected_entity.
        ent_sel = layout.outliner.selection_for_entity(entity)
        layout.outliner_widget.focus_selection(ent_sel)
        assert app.main_window.controller.selected_prim is not None
        assert app.main_window.controller.selected_prim.entity is entity
        app.main_window._duplicate_selected_entity()
        assert len(scene.entities) == 2
        clone = scene.get_entity("battery_0_copy")
        assert app.main_window.controller.selected_prim is not None
        assert app.main_window.controller.selected_prim.entity is clone

        # 6. F-key frame selection.
        assert app.main_window.controller.frame_selection() is True

        # 7. Parameter panel Xform edit -> updates Entity world_xform and Gizmo.
        panel = layout.parameter_panel
        translate_editor = next(e for e in panel.editors if e.parameter.name == "transform.translate")
        translate_editor.commit_user_value((1.5, -0.5, 0.75))
        moved = clone.get_world_xform()
        assert isclose(float(moved[0, 3]), 1.5, abs_tol=1e-4)
        assert isclose(float(moved[1, 3]), -0.5, abs_tol=1e-4)
        assert isclose(float(moved[2, 3]), 0.75, abs_tol=1e-4)

        # 8. Material create, select in panel, edit param/texture/rename, and drop-assign.
        layout._on_material_create_requested()
        created_mat = layout.asset_manager.material_assets[-1]
        roughness_editor = next(e for e in panel.editors if e.parameter.name == "material.param.roughness")
        roughness_editor.commit_user_value(0.31)
        tex_editor = next(e for e in panel.editors if e.parameter.name == "material.texture.diffuseColor")
        tex_editor.commit_user_value(str(texture_path))
        name_editor = next(e for e in panel.editors if e.parameter.name == "material.name")
        name_editor.commit_user_value("PanelEditedMat")
        assert created_mat.name == "PanelEditedMat"

        # Drop material onto clone view 0 (stub pick_at to avoid hardware GL readback in offscreen).
        orig_pick_at = app.main_window.viewport_widget.pick_at
        app.main_window.viewport_widget.pick_at = lambda x, y: ScenePickResult(
            object_id=vp.viewport.object_id_for(clone),
            entity=clone,
            view_id=0,
        )
        token = _register_drag_asset(created_mat)
        try:
            layout._on_asset_drop_token_released(token, 10.0, 10.0)
        finally:
            _release_drag_asset(token)
            app.main_window.viewport_widget.pick_at = orig_pick_at
        assert created_mat.usage_count == 1

        # Drop USD AssetDesc onto viewport -> mounts via Scene.add_visual.
        usd_desc = AssetDesc(
            asset_id="test_usd",
            name="catl_a_314ah_lfp.usd",
            path=str(usd_path),
            relative_path="catl_a_314ah_lfp.usd",
            root_id="root",
            parent_id=None,
            kind="usd",
            is_directory=False,
        )
        usd_token = _register_drag_asset(usd_desc)
        try:
            layout._on_asset_drop_token_released(usd_token, 20.0, 20.0)
        finally:
            _release_drag_asset(usd_token)
        assert len(scene.entities) == 3

        # 9. File -> Save & File -> Open (also verifies Fix-1 AssetManager material sync!).
        save_target = tmp_path / "editor_saved.usda"
        dialogs = _StubDialogs(open_path=save_target, save_path=save_target)
        file_ctrl = FileMenuController(app.system_module, dialogs)
        saved = file_ctrl._save(None)  # type: ignore[arg-type]
        assert saved == save_target.resolve(), dialogs.errors
        assert dialogs.errors == []
        assert app.system_module.document_state.path == save_target.resolve()

        # Fix-1 via set_scene()
        scene2 = Scene()
        extra_mat = scene2.create_material(name="SceneTwoOnlyMat")
        vp.viewport.set_scene(scene2)
        assert [m.name for m in app.system_module.asset_manager.material_assets] == ["SceneTwoOnlyMat"]
        assert app.system_module.asset_manager.material_assets[0] is extra_mat

        # Fix-1 via File -> Open
        opened = file_ctrl._open(None)  # type: ignore[arg-type]
        assert opened == save_target.resolve()
        assert dialogs.errors == []
        reloaded_scene = app.system_module.scene
        assert reloaded_scene is not None
        assert "PanelEditedMat" in {m.name for m in app.system_module.asset_manager.material_assets}
        assert len(reloaded_scene.entities) == 3

        # 10. Closing MainWindow unsubscribes all entities/materials and does NOT close Scene!
        reloaded_entity = reloaded_scene.get_entity("battery_0_copy")
        reloaded_mat = next(m for m in reloaded_scene.material_assets if m.name == "PanelEditedMat")
        assert len(reloaded_entity._pose_callbacks) > 0
        assert len(reloaded_mat._callbacks) > 0

        app.main_window.close()
        assert len(reloaded_entity._pose_callbacks) == 0
        assert len(reloaded_mat._callbacks) == 0
        # Caller's scene remains alive and usable (not closed by MainWindow)
        assert reloaded_scene._state != "closed"
        assert reloaded_entity.get_world_xform() is not None
        assert reloaded_scene.create_material(name="StillAliveAfterWindowClose").name == "StillAliveAfterWindowClose"
        reloaded_scene.close()
    finally:
        if scene2 is not None:
            scene2.close()
        scene.close()
