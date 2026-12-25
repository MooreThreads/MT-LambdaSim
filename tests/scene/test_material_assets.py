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

"""L4 headless tests for v0.7 Scene.material_assets and MaterialAsset COW semantics."""

from __future__ import annotations

from math import isclose
import os
from pathlib import Path

import pytest

from lambdasim import MaterialAsset, Scene
from lambdasim.assets.usd.material_projection import (
    material_parameter_is_connected,
    material_parameter_value,
    resolve_material_texture,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"
_CATL_BODY_VIEW_PATH = "/Asset/Geometry/SM_Body/Cube"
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


def test_material_create_duplicate_assign_and_rename() -> None:
    usd_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/usd/catl_a_314ah_lfp.usd"
    )
    texture_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/textures/CATL_A_314Ah_sticker.png"
    )

    scene = Scene()
    try:
        entity = scene.add_visual(usd_path, name="battery_0")
        clone = scene.clone_entity(entity, name="battery_0_copy")
        asset = entity.asset_for(0)
        assert asset is not None
        readonly_domain = asset.geo_domain
        initial_readonly_materials = [
            material_parameter_value(mat, ("roughness",), None)
            for mat in readonly_domain.materials()
        ]

        # Create & duplicate materials
        base_mat = scene.create_material(model_id="UsdPreviewSurface", name="CustomBase")
        assert isinstance(base_mat, MaterialAsset)
        assert base_mat.name == "CustomBase"
        assert base_mat.usage_count == 0
        assert base_mat in scene.material_assets

        dup_mat = scene.duplicate_material(base_mat, name="CustomDup")
        assert dup_mat.name == "CustomDup"
        assert dup_mat.description is not base_mat.description
        assert dup_mat in scene.material_assets

        # Duplicate name must raise ValueError
        with pytest.raises(ValueError):
            scene.create_material(name="CustomDup")
        with pytest.raises(ValueError):
            dup_mat.rename("CustomBase")

        # Subscriber notifications for parameter, texture, and rename
        notifications: list[MaterialAsset] = []
        dup_mat.subscribe(notifications.append)

        dup_mat.set_parameter("roughness", type_name="float", value=0.22)
        assert isclose(
            float(material_parameter_value(dup_mat.description, ("roughness",), 0.5)),
            0.22,
            abs_tol=1e-5,
        )
        dup_mat.set_parameter("diffuseColor", type_name="color3f", value=(0.9, 0.2, 0.1))
        dup_mat.set_texture(
            "diffuseColor",
            path=str(texture_path),
            color_space="srgb",
            uv_primvar="st",
            uv_scale=(2.0, 2.0),
        )
        assert material_parameter_is_connected(dup_mat.description, "diffuseColor")
        proj = resolve_material_texture(dup_mat.description, "diffuseColor")
        assert proj is not None
        assert proj.uv_primvar == "st"
        assert proj.uv_transform == ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0))

        dup_mat.rename("BatteryStickerMat")
        assert dup_mat.name == "BatteryStickerMat"
        assert len(notifications) == 4
        dup_mat.unsubscribe(notifications.append)

        # Assign to clone view 0 -> triggers COW on clone, updates usage_count / usage_paths
        scene.assign_material(dup_mat, clone, view_id=0)
        assert clone.geo_domain is not readonly_domain
        assert entity.geo_domain is readonly_domain
        assert dup_mat.usage_count == 1
        assert len(dup_mat.usage_paths) == 1
        assert dup_mat.usage_paths[0].startswith("battery_0_copy")

        # Edit an existing imported USD material -> must COW without mutating AssetRegistry!
        imported_mats = [m for m in scene.material_assets if m not in (base_mat, dup_mat)]
        assert imported_mats, "expected at least one imported USD material"
        shared_mat = imported_mats[0]
        shared_mat.set_parameter("roughness", type_name="float", value=0.77)

        after_readonly_materials = [
            material_parameter_value(mat, ("roughness",), None)
            for mat in readonly_domain.materials()
        ]
        assert after_readonly_materials == initial_readonly_materials
    finally:
        scene.close()


def test_entity_material_queries_parameter_symmetry_and_unbind() -> None:
    catl_usd = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/usd/catl_a_314ah_lfp.usd"
    )
    scene = Scene()
    try:
        battery = scene.add_visual(catl_usd, name="battery_0")
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        readonly_battery = battery.asset_for(0).geo_domain
        readonly_box = box.asset_for(0).geo_domain

        # Single-material entity queries keep 0 COW.
        mats = battery.get_materials()
        assert len(mats) == 5
        assert battery.geo_domain is readonly_battery
        body_mat = battery.get_material(_CATL_BODY_VIEW_PATH)
        assert body_mat is not None
        assert body_mat in mats
        assert battery.get_materials(view_path=_CATL_BODY_VIEW_PATH) == (body_mat,)
        assert battery.geo_domain is readonly_battery

        with pytest.raises(KeyError):
            battery.get_material("/nonexistent/mesh")
        with pytest.raises(KeyError):
            battery.get_materials(view_path="/nonexistent/mesh")
        assert battery.geo_domain is readonly_battery

        # MaterialAsset.get_parameter & set_parameter(type_name=None) symmetry.
        initial_r = body_mat.get_parameter("roughness")
        assert isinstance(initial_r, (int, float))
        body_mat.set_parameter("roughness", value=0.42)
        assert isclose(float(body_mat.get_parameter("roughness")), 0.42, abs_tol=1e-5)

        with pytest.raises(KeyError):
            body_mat.get_parameter("nonexistent_param")
        with pytest.raises(ValueError):
            body_mat.set_parameter("brand_new_custom_param", value=1.0)

        # Unbind whole-view material without deleting shared MaterialAsset.
        body_view = battery.geo_domain.find_view_by_path(_CATL_BODY_VIEW_PATH)
        assert body_view is not None
        scene.unbind_material(battery, body_view.view_id)
        assert battery.get_material(_CATL_BODY_VIEW_PATH) is None
        assert body_mat in scene.material_assets

        # Unbound lx_raw.usda: queries & idempotent unbind keep 0 COW; assign & unbind round-trip.
        assert box.get_materials() == ()
        assert box.get_material("/Box/Mesh") is None
        scene.unbind_material(box, view_id=0)
        assert box.geo_domain is readonly_box

        gold = scene.create_material(model_id="UsdPreviewSurface", name="GoldMat")
        scene.assign_material(gold, box, view_id=0)
        assert box.get_material("/Box/Mesh") is gold
        assert box.get_materials() == (gold,)
        scene.unbind_material(box, view_id=0)
        assert box.get_material("/Box/Mesh") is None
        assert gold in scene.material_assets
    finally:
        scene.close()


def test_geomsubset_queries_assign_unbind_and_inheritance_invariant() -> None:
    robot_usd = _require_assetdock_asset("robot/galbot/usd/galbot_s1_v1_1_0.usd")
    scene = Scene()
    try:
        robot = scene.add_visual(robot_usd, name="galbot_s1")
        readonly_domain = robot.asset_for(0).geo_domain
        chassis_view = robot.geo_domain.find_view_by_path(_S1_CHASSIS_VIEW_PATH)
        assert chassis_view is not None

        # Multi-material GeomSubset queries keep 0 COW and never guess default material.
        chassis_mats = robot.get_materials(view_path=_S1_CHASSIS_VIEW_PATH)
        assert len(chassis_mats) == 6
        assert robot.get_material(_S1_CHASSIS_VIEW_PATH) is None
        high_mat = robot.get_material(
            _S1_CHASSIS_VIEW_PATH,
            subset_name="omni_chassis_base_link_high",
        )
        assert high_mat is not None
        assert high_mat.usage_count >= 1
        assert any(path.endswith("/omni_chassis_base_link_high") for path in high_mat.usage_paths)
        assert robot.geo_domain is readonly_domain

        # Invalid subset_name fails fast with 0 COW.
        gold = scene.create_material(model_id="UsdPreviewSurface", name="GoldAccent")
        with pytest.raises(KeyError):
            robot.get_material(_S1_CHASSIS_VIEW_PATH, subset_name="no_such_subset")
        with pytest.raises(KeyError):
            scene.assign_material(
                gold,
                robot,
                view_id=chassis_view.view_id,
                subset_name="no_such_subset",
            )
        with pytest.raises(KeyError):
            scene.unbind_material(
                robot,
                view_id=chassis_view.view_id,
                subset_name="no_such_subset",
            )
        assert robot.geo_domain is readonly_domain

        # Assign replacement material onto one GeomSubset -> COW without mutating AssetRegistry.
        initial_readonly_subsets = tuple(
            s.material_id for s in readonly_domain.get_view(chassis_view.view_id).material_subsets
        )
        scene.assign_material(
            gold,
            robot,
            view_id=chassis_view.view_id,
            subset_name="omni_chassis_base_link_high1",
        )
        assert robot.geo_domain is not readonly_domain
        assert (
            tuple(s.material_id for s in readonly_domain.get_view(chassis_view.view_id).material_subsets)
            == initial_readonly_subsets
        )
        assert (
            robot.get_material(
                _S1_CHASSIS_VIEW_PATH,
                subset_name="omni_chassis_base_link_high1",
            )
            is gold
        )
        assert gold.usage_count == 1
        assert gold.usage_paths == (
            "galbot_s1/galbot_s1_v1_1_0/omni_chassis_base_link/visuals/"
            "omni_chassis_base_link/World/mesh/omni_chassis_base_link_high1",
        )

        # Unbind a second GeomSubset -> shared asset remains in scene.material_assets.
        high2_before = robot.get_material(
            _S1_CHASSIS_VIEW_PATH,
            subset_name="omni_chassis_base_link_high2",
        )
        assert high2_before is not None
        scene.unbind_material(
            robot,
            view_id=chassis_view.view_id,
            subset_name="omni_chassis_base_link_high2",
        )
        assert (
            robot.get_material(
                _S1_CHASSIS_VIEW_PATH,
                subset_name="omni_chassis_base_link_high2",
            )
            is None
        )
        assert high2_before in scene.material_assets

        # USD inheritance invariant: cannot unbind a GeomSubset while view default material_id is set.
        scene.assign_material(gold, robot, view_id=chassis_view.view_id)
        with pytest.raises(ValueError, match="default material"):
            scene.unbind_material(
                robot,
                view_id=chassis_view.view_id,
                subset_name="omni_chassis_base_link_high3",
            )
    finally:
        scene.close()
