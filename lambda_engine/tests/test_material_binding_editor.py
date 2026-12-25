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

"""L6 Qt offscreen tests for MaterialSlotRow and multi-material Editor Inspector."""

from __future__ import annotations

from collections.abc import Iterator
from math import isclose
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QToolButton, QWidget
import pytest

import lambda_engine as lev07
from lambda_engine.editor import MaterialSlotRow
from lambdasim import Scene

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"
_S1_CHASSIS_VIEW_PATH = (
    "/galbot_s1_v1_1_0/omni_chassis_base_link/visuals/omni_chassis_base_link/World/mesh"
)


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


@pytest.fixture(autouse=True)
def _clean_v07_singletons() -> Iterator[None]:
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


def test_material_slot_row_validation_and_public_export() -> None:
    row = MaterialSlotRow(view_id=0, subset_name="surface", asset=None)
    assert row.view_id == 0
    assert row.subset_name == "surface"
    assert row.asset is None

    with pytest.raises(ValueError):
        MaterialSlotRow(view_id=-1, subset_name=None, asset=None)
    with pytest.raises(ValueError):
        MaterialSlotRow(view_id=True, subset_name=None, asset=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MaterialSlotRow(view_id=0, subset_name="  padded  ", asset=None)
    with pytest.raises(TypeError):
        MaterialSlotRow(view_id=0, subset_name=None, asset="invalid")  # type: ignore[arg-type]


def test_editor_multi_material_geomsubset_and_unbound_mesh_workflow() -> None:
    robot_usd = _require_assetdock_asset("robot/galbot/usd/galbot_s1_v1_1_0.usd")
    scene = Scene()
    robot = scene.add_visual(robot_usd, name="galbot_s1")
    box = scene.add_visual(_LX_RAW_USDA, name="box")

    app = lev07.create_application(scene, argv=["test_material_binding_editor"])
    try:
        layout = app.main_window.editor_layout
        controller = layout.controller
        panel = layout.parameter_panel
        panel_widget = layout.parameter_panel_widget
        binding = controller.parameter_binding

        # 1. Pure Entity root selection -> no Material Bindings or Material group; Add Component has no material entry.
        entity_sel = layout.outliner.selection_for_entity(robot)
        assert binding.material_slot_rows(entity_sel) == ()
        controller.on_prim_selected(entity_sel)
        root_group_names = [group.name for group in panel.groups]
        assert "material_bindings" not in root_group_names
        assert not any(name.startswith("material") for name in root_group_names)
        assert not any(
            "material" in entry.type_id.casefold() or "material" in entry.display_name.casefold()
            for entry in binding.component_add_entries(entity_sel)
        )

        # 2. Multi-material S1 chassis Mesh -> 6 MaterialSlotRows (0 COW), collapsible inline material groups.
        readonly_domain = robot.asset_for(0).geo_domain
        chassis_view = robot.geo_domain.find_view_by_path(_S1_CHASSIS_VIEW_PATH)
        assert chassis_view is not None
        chassis_sel = layout.outliner.selection_for_view_id(robot, chassis_view.view_id)

        rows = binding.material_slot_rows(chassis_sel)
        assert robot.geo_domain is readonly_domain
        assert len(rows) == 6
        assert all(isinstance(row, MaterialSlotRow) for row in rows)
        assert all(row.subset_name is not None and row.asset is not None for row in rows)

        controller.on_prim_selected(chassis_sel)
        bindings_group = next(g for g in panel.groups if g.name == "material_bindings")
        assert bindings_group.secondary_label == "6 Slots"
        assert len(bindings_group.editors) == 6

        inline_groups = [
            g for g in panel.groups if g.name.startswith("material_") and g.name != "material_bindings"
        ]
        assert len(inline_groups) == 6
        assert all(g.collapsible for g in inline_groups)

        # Collapsible Qt group defaults collapsed and expands on toggle click.
        toggle = panel_widget.findChild(QToolButton, "parameter_group_material_0_toggle")
        content = panel_widget.findChild(QWidget, "parameter_group_material_0_content")
        assert toggle is not None
        assert content is not None
        assert not toggle.isChecked()
        assert not content.isVisible()
        toggle.click()
        assert toggle.isChecked()
        assert not content.isHidden()

        # 3. Switch subset 1 dropdown to newly created GoldAccent & unbind subset 2 via dropdown.
        gold = scene.create_material(model_id="UsdPreviewSurface", name="GoldAccent")
        gold.set_parameter("metallic", value=0.95)
        controller.on_prim_selected(chassis_sel)

        slot_1_editor = next(e for e in panel.editors if e.parameter.name == "material.binding.1")
        gold_option = next(
            opt.value for opt in slot_1_editor.parameter.options if opt.label == "GoldAccent"
        )
        slot_1_editor.commit_user_value(gold_option)
        assert robot.get_material(_S1_CHASSIS_VIEW_PATH, subset_name="omni_chassis_base_link_high1") is gold
        assert gold.usage_count == 1
        assert any(a is gold and a.usage_count == 1 for a in layout.asset_manager.material_assets)

        slot_2_editor = next(e for e in panel.editors if e.parameter.name == "material.binding.2")
        original_subset_2_asset = robot.get_material(
            _S1_CHASSIS_VIEW_PATH,
            subset_name="omni_chassis_base_link_high2",
        )
        assert original_subset_2_asset is not None
        slot_2_editor.commit_user_value("__none__")
        assert robot.get_material(_S1_CHASSIS_VIEW_PATH, subset_name="omni_chassis_base_link_high2") is None
        assert original_subset_2_asset in scene.material_assets

        # 4. Edit parameter & rename inside collapsible inline material group 0 -> refreshes dropdown & header.
        roughness_0 = next(e for e in panel.editors if e.parameter.name == "material.0.param.roughness")
        roughness_0.commit_user_value(0.27)
        primary_asset = robot.get_material(_S1_CHASSIS_VIEW_PATH, subset_name="omni_chassis_base_link_high")
        assert primary_asset is not None
        assert isclose(float(primary_asset.get_parameter("roughness")), 0.27, abs_tol=1e-5)

        name_0 = next(e for e in panel.editors if e.parameter.name == "material.0.name")
        name_0.commit_user_value("ChassisShellEdited")
        assert primary_asset.name == "ChassisShellEdited"
        refreshed_inline_0 = next(g for g in panel.groups if g.name == "material_0")
        assert refreshed_inline_0.label == "Material · ChassisShellEdited"
        refreshed_slot_0 = next(e for e in panel.editors if e.parameter.name == "material.binding.0")
        assert any(opt.label == "ChassisShellEdited" for opt in refreshed_slot_0.parameter.options)

        # 5. Unbound Mesh (lx_raw.usda /Box/Mesh) -> 1 unbound MaterialSlotRow + "+ New Material" action.
        box_view = box.geo_domain.find_view_by_path("/Box/Mesh")
        assert box_view is not None
        box_sel = layout.outliner.selection_for_view_id(box, box_view.view_id)
        box_rows = binding.material_slot_rows(box_sel)
        assert box_rows == (MaterialSlotRow(view_id=box_view.view_id, subset_name=None, asset=None),)

        controller.on_prim_selected(box_sel)
        box_bindings_group = next(g for g in panel.groups if g.name == "material_bindings")
        assert not any(g.name.startswith("material") and g.name != "material_bindings" for g in panel.groups)
        create_and_bind = next(
            callback for label, callback in box_bindings_group.actions if label == "+ New Material"
        )
        create_and_bind()

        bound_box_mat = box.get_material("/Box/Mesh")
        assert bound_box_mat is not None
        assert bound_box_mat.usage_count == 1
        expanded_mat_group = next(g for g in panel.groups if g.name == "material")
        assert not expanded_mat_group.collapsible
        assert any(e.parameter.name == "material.param.roughness" for e in expanded_mat_group.editors)
    finally:
        app.main_window.close()
        scene.close()
