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

"""L5 headless tests for v0.7 Scene.save_usd and Scene.load_usd bidirectional round-trip."""

from __future__ import annotations

from math import isclose
import os
from pathlib import Path

import ektro as ek
from pxr import Gf, Usd, UsdGeom
import pytest

from lambdasim import (
    DirectionalLight,
    DiskLight,
    DomeLight,
    PointLight,
    RectLight,
    Scene,
    SphereLight,
)
from lambdasim.assets.usd.material_projection import material_parameter_value
from lambdasim.components import Component, component
from lambdasim.components import registry as _component_registry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CABLE_USDA = _REPO_ROOT / "assets" / "objects" / "cable" / "Connect_the_data_cable.usda"
_USB_PLUG_VIEW_PATH = "/World/Objects/USB_Lines_1/USBPlug/Visual/USB"
_TYPEC_PLUG_VIEW_PATH = "/World/Objects/USB_Lines_1/TypeCPlug/Visual/Typec"
_COMPUTER_LINES_VIEW_PATH = "/World/Objects/Computer/Geometry/Visuals/VisualsMesh/Lines"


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


def _mat44_close(first: ek.mat44, second: ek.mat44, *, tol: float = 1.0e-3) -> bool:
    a = first.to_list()
    b = second.to_list()
    return all(
        isclose(float(a[r][c]), float(b[r][c]), rel_tol=tol, abs_tol=tol)
        for r in range(4)
        for c in range(4)
    )


def test_save_and_double_roundtrip_packaged_asset(tmp_path: Path) -> None:
    usd_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/usd/catl_a_314ah_lfp.usd"
    )
    texture_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/textures/CATL_A_314Ah_sticker.png"
    )

    scene = Scene()
    reloaded_1: Scene | None = None
    reloaded_2: Scene | None = None
    try:
        entity = scene.add_visual(usd_path, name="battery_0", load_cameras=True)
        clone = scene.clone_entity(entity, name="battery_0_copy")

        scaled_xform = ek.math.transform_compose(
            ek.vec3(0.45, -0.30, 0.80),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(1.25, 0.75, 1.50),
        )
        clone.set_world_xform(scaled_xform)

        # Edit internal node if multiple nodes exist
        internal_node_id = len(entity.geo_domain.xform_nodes) - 1
        orig_internal = entity.get_world_xform(xform_node_id=internal_node_id)
        shifted_internal = ek.mat44(orig_internal.to_list())
        shifted_internal[0, 3] = float(shifted_internal[0, 3]) + 0.15
        entity.set_world_xform(shifted_internal, xform_node_id=internal_node_id)

        # Create unbound material and bound material with texture + rename
        unbound_mat = scene.create_material(name="UnusedLibraryMat")
        unbound_mat.set_parameter("roughness", type_name="float", value=0.88)

        bound_mat = scene.create_material(name="EditedSurfaceMat")
        bound_mat.set_parameter("roughness", type_name="float", value=0.18)
        bound_mat.set_texture("diffuseColor", path=str(texture_path), uv_scale=(2.0, 2.0))
        bound_mat.rename("BatteryStickerMat")
        scene.assign_material(bound_mat, clone, view_id=0)

        paths = scene.resolve_entity_paths()
        assert paths == {
            "battery_0": "/root/obj/battery_0",
            "battery_0_copy": "/root/obj/battery_0_copy",
        }

        out_1 = tmp_path / "roundtrip_1.usda"
        saved_1 = scene.save_usd(out_1, overwrite=False)
        assert saved_1 == out_1.resolve()

        # overwrite=False must reject existing file
        with pytest.raises(FileExistsError):
            scene.save_usd(out_1, overwrite=False)

        # Verify canonical USD stage hierarchy
        stage_1 = Usd.Stage.Open(str(saved_1))
        assert stage_1.GetDefaultPrim().GetPath() == "/root"
        assert stage_1.GetPrimAtPath("/root/obj").IsValid()
        assert stage_1.GetPrimAtPath("/root/lights").IsValid()
        assert stage_1.GetPrimAtPath("/root/Looks").IsValid()
        obj_child_paths_1 = sorted(
            str(prim.GetPath()) for prim in stage_1.GetPrimAtPath("/root/obj").GetChildren()
        )
        assert obj_child_paths_1 == ["/root/obj/battery_0", "/root/obj/battery_0_copy"]
        battery_children_1 = sorted(
            str(prim.GetPath()) for prim in stage_1.GetPrimAtPath("/root/obj/battery_0").GetChildren()
        )

        # Reload #1 and verify transforms + bound/unbound materials
        reloaded_1 = Scene.load_usd(saved_1, device="cpu")
        r_ent = reloaded_1.get_entity("battery_0")
        r_clone = reloaded_1.get_entity("battery_0_copy")
        assert _mat44_close(r_clone.root_xform, scaled_xform)
        assert _mat44_close(r_clone.get_world_xform(), scaled_xform)
        assert _mat44_close(
            r_ent.get_world_xform(xform_node_id=internal_node_id),
            shifted_internal,
        )

        mat_by_name = {mat.name: mat for mat in reloaded_1.material_assets}
        assert "UnusedLibraryMat" in mat_by_name
        assert isclose(
            float(material_parameter_value(mat_by_name["UnusedLibraryMat"].description, ("roughness",), 0.0)),
            0.88,
            abs_tol=1e-3,
        )
        assert "BatteryStickerMat" in mat_by_name
        assert isclose(
            float(material_parameter_value(mat_by_name["BatteryStickerMat"].description, ("roughness",), 0.0)),
            0.18,
            abs_tol=1e-3,
        )

        # Double save + reload -> verify NO double shell nesting!
        out_2 = tmp_path / "roundtrip_2.usda"
        saved_2 = reloaded_1.save_usd(out_2, overwrite=True)
        stage_2 = Usd.Stage.Open(str(saved_2))
        battery_children_2 = sorted(
            str(prim.GetPath()) for prim in stage_2.GetPrimAtPath("/root/obj/battery_0").GetChildren()
        )
        assert battery_children_2 == battery_children_1

        reloaded_2 = Scene.load_usd(saved_2, device="cpu")
        assert _mat44_close(reloaded_2.get_entity("battery_0_copy").root_xform, scaled_xform)
        assert "UnusedLibraryMat" in {mat.name for mat in reloaded_2.material_assets}
    finally:
        if reloaded_2 is not None:
            reloaded_2.close()
        if reloaded_1 is not None:
            reloaded_1.close()
        scene.close()


def test_load_usd_direct_mesh_under_root_obj(tmp_path: Path) -> None:
    stage_path = tmp_path / "direct_mesh_scene.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    UsdGeom.Scope.Define(stage, "/root/obj")
    UsdGeom.Scope.Define(stage, "/root/lights")
    UsdGeom.Scope.Define(stage, "/root/Looks")

    mesh = UsdGeom.Mesh.Define(stage, "/root/obj/direct_tri")
    mesh.AddTranslateOp().Set(Gf.Vec3d(2.0, -3.0, 4.0))
    mesh.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 2.0))
    mesh.CreatePointsAttr(
        [Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0)],
    )
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.SetDefaultPrim(root.GetPrim())
    stage.GetRootLayer().Save()

    scene = Scene.load_usd(stage_path, device="cpu")
    resaved_scene: Scene | None = None
    try:
        entity = scene.get_entity("direct_tri")
        expected = ek.math.transform_compose(
            ek.vec3(2.0, -3.0, 4.0),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(2.0, 2.0, 2.0),
        )
        assert _mat44_close(entity.root_xform, expected)
        assert _mat44_close(entity.get_world_xform(xform_node_id=0), expected)

        saved = scene.save_usd(tmp_path / "direct_mesh_resaved.usda", overwrite=True)
        resaved_scene = Scene.load_usd(saved, device="cpu")
        entity2 = resaved_scene.get_entity("direct_tri")
        assert _mat44_close(entity2.root_xform, expected)
        assert _mat44_close(entity2.get_world_xform(xform_node_id=0), expected)
    finally:
        if resaved_scene is not None:
            resaved_scene.close()
        scene.close()


def test_save_and_load_geomsubset_multi_material_roundtrip(tmp_path: Path) -> None:
    scene = Scene()
    reloaded: Scene | None = None
    try:
        cable = scene.add_visual(_CABLE_USDA, name="cable_scene")
        usb_view = cable.geo_domain.find_view_by_path(_USB_PLUG_VIEW_PATH)
        typec_view = cable.geo_domain.find_view_by_path(_TYPEC_PLUG_VIEW_PATH)
        assert usb_view is not None
        assert typec_view is not None

        # 1. Edit parameter + rename one subset material (shared across USB and TypeC body subsets).
        body_mat = cable.get_material(_USB_PLUG_VIEW_PATH, subset_name="body")
        assert body_mat is not None
        body_mat.rename("CableBodyShell")
        body_mat.set_parameter("roughness", value=0.35)

        # 2. Replace USB head subset with a new material, unbind TypeC head subset, keep one unbound library material.
        gold = scene.create_material(model_id="UsdPreviewSurface", name="GoldAccent")
        gold.set_parameter("metallic", value=0.95)
        scene.assign_material(
            gold,
            cable,
            view_id=usb_view.view_id,
            subset_name="head",
        )
        scene.unbind_material(
            cable,
            view_id=typec_view.view_id,
            subset_name="head",
        )
        library_only = scene.create_material(model_id="UsdPreviewSurface", name="LibraryOnlyMat")
        assert library_only.usage_count == 0

        saved = scene.save_usd(tmp_path / "cable_geomsubsets.usda", overwrite=True)

        # Inspect raw USD stage: /root/Looks/Library must not duplicate bound subset materials,
        # and ektro:components must have zero material pollution.
        stage = Usd.Stage.Open(str(saved))
        library_prim = stage.GetPrimAtPath("/root/Looks/Library")
        assert library_prim.IsValid()
        library_names = {
            prim.GetCustomDataByKey("lambda_asset_name") or prim.GetName()
            for prim in library_prim.GetChildren()
        }
        assert "LibraryOnlyMat" in library_names
        assert "CableBodyShell" not in library_names
        assert "GoldAccent" not in library_names
        for prim in stage.Traverse():
            if prim.HasAttribute("ektro:components"):
                raw = str(prim.GetAttribute("ektro:components").Get() or "")
                assert "material" not in raw.casefold()

        # Reload and verify subset names, values, replacement, unbound state, and untouched subsets all round-trip.
        reloaded = Scene.load_usd(saved, device="cpu")
        r_cable = reloaded.get_entity("cable_scene")
        r_body = r_cable.get_material(_USB_PLUG_VIEW_PATH, subset_name="body")
        r_typec_body = r_cable.get_material(_TYPEC_PLUG_VIEW_PATH, subset_name="body")
        r_gold = r_cable.get_material(_USB_PLUG_VIEW_PATH, subset_name="head")
        assert r_body is not None
        assert r_body.name == "CableBodyShell"
        assert isclose(float(r_body.get_parameter("roughness")), 0.35, abs_tol=1e-4)
        assert r_typec_body is not None
        assert r_typec_body.name == "CableBodyShell"
        assert r_gold is not None
        assert r_gold.name == "GoldAccent"
        assert isclose(float(r_gold.get_parameter("metallic")), 0.95, abs_tol=1e-4)
        assert r_cable.get_material(_TYPEC_PLUG_VIEW_PATH, subset_name="head") is None
        assert r_cable.get_material(_COMPUTER_LINES_VIEW_PATH, subset_name="body") is not None
        assert r_cable.get_material(_COMPUTER_LINES_VIEW_PATH, subset_name="jiekou") is not None
    finally:
        if reloaded is not None:
            reloaded.close()
        scene.close()


def test_save_and_load_all_six_lights_roundtrip(tmp_path: Path) -> None:
    before_ids = dict(_component_registry._COMPONENTS_BY_ID)
    before_types = dict(_component_registry._COMPONENTS_BY_TYPE)
    scene = Scene()
    reloaded_1: Scene | None = None
    reloaded_2: Scene | None = None
    try:
        @component
        class _LightTagComponent(Component):
            type_id = "test.usd_io.light_tag"
            allow_multiple = False
            allowed_targets = ("entity",)

            def __init__(self, tag: str) -> None:
                super().__init__()
                self.tag = str(tag)

            def on_serialization(self) -> dict[str, str]:
                return {"tag": self.tag}

            @classmethod
            def on_deserialization(cls, payload: dict[str, str]) -> "_LightTagComponent":
                return cls(tag=str(payload["tag"]))

        env_hdr = tmp_path / "studio.hdr"
        env_hdr.write_bytes(b"placeholder")

        scene.add_box("prop_box", half_extents=(0.2, 0.2, 0.2), pos=(0.0, 0.0, 0.2), physics=False)
        rect_ent = scene.add_light(
            RectLight(
                center=(1.0, -2.0, 3.5),
                size=(2.5, 1.25),
                dir=(0.0, 0.0, -1.0),
                area_tangent=(0.0, 1.0, 0.0),
                color=(1.0, 0.9, 0.8),
                intensity=18.0,
                castShadow=True,
                enable_color_temperature=True,
                color_temperature=5200.0,
                range=12.5,
            ),
            name="key_rect",
        )
        rect_ent.add_component(_LightTagComponent("main_key"))
        scene.add_light(
            SphereLight(
                center=(-1.5, 0.75, 2.25),
                radius=0.35,
                color=(0.8, 0.9, 1.0),
                intensity=9.0,
                castShadow=True,
                range=8.0,
            ),
            name="fill_sphere",
        )
        scene.add_light(
            DiskLight(
                center=(0.5, 1.5, 4.0),
                radius=0.6,
                dir=(0.0, -0.6, -0.8),
                color=(0.95, 1.0, 0.9),
                intensity=14.0,
                range=15.0,
            ),
            name="rim_disk",
        )
        scene.add_light(
            PointLight(
                pos=(2.0, 2.0, 1.0),
                color=(1.0, 0.5, 0.25),
                intensity=6.5,
                enable=False,
                range=4.5,
            ),
            name="accent_point",
        )
        scene.add_light(
            DirectionalLight(
                dir=(0.0, 0.6, -0.8),
                angle=1.5,
                color=(1.0, 0.98, 0.92),
                intensity=3.2,
                castShadow=True,
            ),
            name="sun_dir",
        )
        scene.add_light(
            DomeLight(
                texture=str(env_hdr),
                pole_axis="Z",
                rotation=(0.0, 0.0, 0.70710678, 0.70710678),
                color=(0.9, 0.95, 1.0),
                intensity=1.4,
            ),
            name="sky_dome",
        )

        resolved = scene.resolve_entity_paths()
        assert resolved["prop_box"] == "/root/obj/prop_box"
        for light_name in ("key_rect", "fill_sphere", "rim_disk", "accent_point", "sun_dir", "sky_dome"):
            assert resolved[light_name] == f"/root/lights/{light_name}"

        saved_1 = scene.save_usd(tmp_path / "lights_roundtrip_1.usda", overwrite=True)
        stage_1 = Usd.Stage.Open(str(saved_1))
        assert [prim.GetName() for prim in stage_1.GetPrimAtPath("/root/obj").GetChildren()] == ["prop_box"]
        assert [prim.GetName() for prim in stage_1.GetPrimAtPath("/root/lights").GetChildren()] == [
            "key_rect",
            "fill_sphere",
            "rim_disk",
            "accent_point",
            "sun_dir",
            "sky_dome",
        ]

        reloaded_1 = Scene.load_usd(saved_1, device="cpu")
        non_lights = [entity for entity in reloaded_1.entities if entity.kind != "light"]
        light_entities = [entity for entity in reloaded_1.entities if entity.kind == "light"]
        assert [entity.name for entity in non_lights] == ["prop_box"]
        assert [entity.name for entity in light_entities] == [
            "key_rect",
            "fill_sphere",
            "rim_disk",
            "accent_point",
            "sun_dir",
            "sky_dome",
        ]
        assert len(reloaded_1.lights) == 6

        by_name = dict(zip((entity.name for entity in light_entities), reloaded_1.lights))
        r_rect = by_name["key_rect"]
        assert isinstance(r_rect, RectLight)
        assert r_rect.center == pytest.approx((1.0, -2.0, 3.5), abs=1e-4)
        assert r_rect.size == pytest.approx((2.5, 1.25), abs=1e-4)
        assert r_rect.dir == pytest.approx((0.0, 0.0, -1.0), abs=1e-4)
        assert r_rect.area_tangent == pytest.approx((0.0, 1.0, 0.0), abs=1e-4)
        assert r_rect.intensity == pytest.approx(18.0, abs=1e-4)
        assert r_rect.range == pytest.approx(12.5, abs=1e-4)
        assert r_rect.castShadow is True
        assert r_rect.enable_color_temperature is True
        assert r_rect.color_temperature == pytest.approx(5200.0, abs=1e-2)
        tag_comp = reloaded_1.get_entity("key_rect").get_component(_LightTagComponent)
        assert tag_comp is not None and tag_comp.tag == "main_key"

        r_sphere = by_name["fill_sphere"]
        assert isinstance(r_sphere, SphereLight)
        assert r_sphere.center == pytest.approx((-1.5, 0.75, 2.25), abs=1e-4)
        assert r_sphere.radius == pytest.approx(0.35, abs=1e-4)
        assert r_sphere.range == pytest.approx(8.0, abs=1e-4)

        r_disk = by_name["rim_disk"]
        assert isinstance(r_disk, DiskLight)
        assert r_disk.center == pytest.approx((0.5, 1.5, 4.0), abs=1e-4)
        assert r_disk.radius == pytest.approx(0.6, abs=1e-4)
        assert r_disk.dir == pytest.approx((0.0, -0.6, -0.8), abs=1e-4)
        assert r_disk.range == pytest.approx(15.0, abs=1e-4)

        r_point = by_name["accent_point"]
        assert isinstance(r_point, PointLight)
        assert r_point.pos == pytest.approx((2.0, 2.0, 1.0), abs=1e-4)
        assert r_point.enable is False
        assert r_point.range == pytest.approx(4.5, abs=1e-4)

        r_dir = by_name["sun_dir"]
        assert isinstance(r_dir, DirectionalLight)
        assert r_dir.dir == pytest.approx((0.0, 0.6, -0.8), abs=1e-4)
        assert r_dir.angle == pytest.approx(1.5, abs=1e-4)

        r_dome = by_name["sky_dome"]
        assert isinstance(r_dome, DomeLight)
        assert r_dome.texture is not None and Path(r_dome.texture).resolve() == env_hdr.resolve()
        assert r_dome.pole_axis == "Z"
        assert r_dome.rotation == pytest.approx((0.0, 0.0, 0.70710678, 0.70710678), abs=1e-4)
        assert r_dome.intensity == pytest.approx(1.4, abs=1e-4)

        # Second round-trip confirms zero duplication and stable names.
        saved_2 = reloaded_1.save_usd(tmp_path / "lights_roundtrip_2.usda", overwrite=True)
        reloaded_2 = Scene.load_usd(saved_2, device="cpu")
        assert [entity.name for entity in reloaded_2.entities if entity.kind == "light"] == [
            "key_rect",
            "fill_sphere",
            "rim_disk",
            "accent_point",
            "sun_dir",
            "sky_dome",
        ]
        assert [entity.name for entity in reloaded_2.entities if entity.kind != "light"] == ["prop_box"]
    finally:
        if reloaded_2 is not None:
            reloaded_2.close()
        if reloaded_1 is not None:
            reloaded_1.close()
        scene.close()
        _component_registry._COMPONENTS_BY_ID.clear()
        _component_registry._COMPONENTS_BY_ID.update(before_ids)
        _component_registry._COMPONENTS_BY_TYPE.clear()
        _component_registry._COMPONENTS_BY_TYPE.update(before_types)
