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

"""L2 contract tests for lambdasim.components lifecycle, 0-COW cloning, and USD persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping
from math import isclose
from pathlib import Path
from typing import Any

import ektro as ek
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

import lambdasim as ls
from lambdasim.components import (
    Component,
    GripperSlotComponent,
    get_component_type,
    list_component_types,
)
from lambdasim.components import registry as _component_registry
from lambdasim.robotics import GripperSlot


def _vec3_close(first: ek.vec3, second: ek.vec3, *, tol: float = 1.0e-5) -> bool:
    return all(isclose(float(first[i]), float(second[i]), abs_tol=tol, rel_tol=tol) for i in range(3))


def _mat44_close(first: ek.mat44, second: ek.mat44, *, tol: float = 1.0e-4) -> bool:
    a = first.to_list()
    b = second.to_list()
    return all(
        isclose(float(a[r][c]), float(b[r][c]), abs_tol=tol, rel_tol=tol)
        for r in range(4)
        for c in range(4)
    )


def _write_box_asset(
    path: Path,
    *,
    child_components: dict[str, Any] | None = None,
    extra_empty_xform: tuple[str, dict[str, Any] | None] | None = None,
) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/BoxRoot")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/BoxRoot/Body")
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 1.0, 0.0),
        ],
    )
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    if child_components is not None:
        mesh.GetPrim().CreateAttribute("ektro:components", Sdf.ValueTypeNames.String).Set(
            ek.usd.schema_data.encode_schema_data(child_components),
        )
    if extra_empty_xform is not None:
        anchor_name, anchor_components = extra_empty_xform
        anchor = UsdGeom.Xform.Define(stage, f"/BoxRoot/{anchor_name}")
        UsdGeom.Xformable(anchor.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.25, 0.5, 0.75))
        if anchor_components is not None:
            anchor.GetPrim().CreateAttribute("ektro:components", Sdf.ValueTypeNames.String).Set(
                ek.usd.schema_data.encode_schema_data(anchor_components),
            )
    stage.GetRootLayer().Save()
    return path


def _write_direct_gprim_scene(
    path: Path,
    *,
    shell_components: dict[str, Any],
) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/root/obj")
    UsdGeom.Scope.Define(stage, "/root/lights")
    UsdGeom.Scope.Define(stage, "/root/Looks")
    mesh = UsdGeom.Mesh.Define(stage, "/root/obj/direct_tri")
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 1.0, 0.0),
        ],
    )
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    mesh.GetPrim().CreateAttribute("ektro:components", Sdf.ValueTypeNames.String).Set(
        ek.usd.schema_data.encode_schema_data(shell_components),
    )
    stage.GetRootLayer().Save()
    return path


@pytest.fixture
def isolated_registry() -> Generator[None, None, None]:
    before_ids = dict(_component_registry._COMPONENTS_BY_ID)
    before_types = dict(_component_registry._COMPONENTS_BY_TYPE)
    try:
        yield
    finally:
        _component_registry._COMPONENTS_BY_ID.clear()
        _component_registry._COMPONENTS_BY_ID.update(before_ids)
        _component_registry._COMPONENTS_BY_TYPE.clear()
        _component_registry._COMPONENTS_BY_TYPE.update(before_types)


def test_top_level_exports_and_decorator_registration(isolated_registry: None) -> None:
    assert "component" in ls.__all__
    assert "components" in ls.__all__
    assert "robotics" in ls.__all__
    assert "GripperSlot" not in ls.__all__
    assert "GripperSlotComponent" not in ls.__all__
    assert "GripperSlot" not in ls.components.__all__
    assert not hasattr(ls.components, "GripperSlot")
    assert ls.component is ls.components.component
    assert ls.robotics.GripperSlot is GripperSlot
    assert get_component_type("lambdasim.gripper_slot") is GripperSlotComponent
    assert GripperSlotComponent in list_component_types()

    @ls.component
    class BareNoteComponent(Component):
        type_id = "test.bare_note"
        allow_multiple = False
        allowed_targets = ("scene",)

        def __init__(self, note: str) -> None:
            super().__init__()
            self.note = note

        def clone(self) -> BareNoteComponent:
            return BareNoteComponent(self.note)

        @classmethod
        def on_deserialization(cls, payload: Mapping[str, Any]) -> BareNoteComponent:
            return cls(str(payload["data"]["note"]))

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"note": self.note}}

    @ls.component(
        type_id="test.tag_multi",
        allow_multiple=True,
        allowed_targets=("entity", "node"),
    )
    class ParamTagComponent(Component):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag

        def clone(self) -> ParamTagComponent:
            return ParamTagComponent(self.tag)

        @classmethod
        def on_deserialization(cls, payload: Mapping[str, Any]) -> ParamTagComponent:
            return cls(str(payload["data"]["tag"]))

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"tag": self.tag}}

    assert get_component_type("test.bare_note") is BareNoteComponent
    assert get_component_type("test.tag_multi") is ParamTagComponent
    assert ParamTagComponent.type_id == "test.tag_multi"
    assert ParamTagComponent.allow_multiple is True
    assert ParamTagComponent.allowed_targets == ("entity", "node")
    assert BareNoteComponent in list_component_types()
    assert ParamTagComponent in list_component_types()
    assert get_component_type("test.missing") is None

    with pytest.raises(TypeError):
        get_component_type(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        @ls.component
        class DuplicateIdComponent(Component):
            type_id = "test.bare_note"

    with pytest.raises(ValueError):
        ls.component(BareNoteComponent)

    with pytest.raises(ValueError):
        @ls.component(type_id="test.conflict_b")
        class ConflictIdComponent(Component):
            type_id = "test.conflict_a"

    with pytest.raises(ValueError):
        @ls.component
        class EmptyIdComponent(Component):
            type_id = "   "

    with pytest.raises(TypeError):
        @ls.component
        class AbstractComponent(Component, ABC):
            type_id = "test.abstract"

            @abstractmethod
            def required_hook(self) -> None:
                pass

    with pytest.raises(TypeError):
        @ls.component
        class NotAComponent:  # type: ignore[type-var]
            type_id = "test.not_comp"

    with pytest.raises(TypeError):
        ls.component(Component)

    with pytest.raises(TypeError):
        @ls.component(type_id="test.bad_multi", allow_multiple=1)  # type: ignore[arg-type]
        class BadMultiComponent(Component):
            pass

    with pytest.raises(ValueError):
        @ls.component(type_id="test.bad_targets", allowed_targets=("bogus",))  # type: ignore[arg-type]
        class BadTargetsComponent(Component):
            pass

    with pytest.raises(ValueError):
        @ls.component(type_id="test.dup_targets", allowed_targets=("scene", "scene"))
        class DupTargetsComponent(Component):
            pass


def test_three_level_mounting_constraints_and_events(
    tmp_path: Path,
    isolated_registry: None,
) -> None:
    @ls.component(type_id="test.scene_only", allow_multiple=False, allowed_targets=("scene",))
    class SceneNote(Component):
        def __init__(self, text: str) -> None:
            super().__init__()
            self._text = text

        @property
        def text(self) -> str:
            return self._text

        @text.setter
        def text(self, value: str) -> None:
            self._text = value
            self._notify_changed()

        def clone(self) -> SceneNote:
            return SceneNote(self._text)

        @classmethod
        def on_deserialization(cls, payload: Mapping[str, Any]) -> SceneNote:
            return cls(str(payload["data"]["text"]))

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"text": self._text}}

    @ls.component(type_id="test.multi_tag", allow_multiple=True, allowed_targets=("entity", "node"))
    class MultiTag(Component):
        def __init__(self, label: str) -> None:
            super().__init__()
            self._label = label

        @property
        def label(self) -> str:
            return self._label

        @label.setter
        def label(self, value: str) -> None:
            self._label = value
            self._notify_changed()

        def clone(self) -> MultiTag:
            return MultiTag(self._label)

        @classmethod
        def on_deserialization(cls, payload: Mapping[str, Any]) -> MultiTag:
            return cls(str(payload["data"]["label"]))

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"label": self._label}}

    class UnregisteredComponent(Component):
        type_id = "test.unregistered"

    box_path = _write_box_asset(tmp_path / "box.usda")
    scene = ls.Scene()
    other_scene = ls.Scene()
    try:
        box = scene.add_visual(box_path, name="box")
        other_box = other_scene.add_visual(box_path, name="other_box")

        scene_events: list[tuple[str, Any, int | None, Component]] = []
        comp_events: list[Component] = []
        scene.subscribe_component_changed(
            lambda event, ent, nid, comp: scene_events.append((event, ent, nid, comp)),
        )
        with pytest.raises(ValueError):
            scene.subscribe_component_changed(lambda *_: None)
            scene.unsubscribe_component_changed(lambda *_: None)

        note = SceneNote("initial")
        with pytest.raises(RuntimeError):
            note.resolve_world_xform()

        note.subscribe_changed(comp_events.append)
        scene.add_component(note)
        assert note.attached is True
        assert note.scene is scene
        assert note.entity is None
        assert note.xform_node_id is None
        assert _mat44_close(note.resolve_world_xform(), ek.math.identity(ek.mat44))
        assert scene.get_component(SceneNote) is note

        # allow_multiple=False rejects a second instance on the same key
        with pytest.raises(ValueError):
            scene.add_component(SceneNote("second"))

        # Re-attaching the same instance fails
        with pytest.raises(RuntimeError):
            scene.add_component(note)

        # Target kind violation
        with pytest.raises(ValueError):
            box.add_component(SceneNote("wrong_target"))
        with pytest.raises(ValueError):
            scene.add_component(MultiTag("wrong_scene_target"))

        # Illegal (None, int) combination
        with pytest.raises(ValueError, match="xform_node_id requires an Entity"):
            scene.add_component(MultiTag("bad"), entity=None, xform_node_id=0)
        with pytest.raises(ValueError, match="xform_node_id requires an Entity"):
            scene.get_components(entity=None, xform_node_id=0)

        # Foreign entity and unregistered component
        with pytest.raises(ValueError):
            scene.add_component(MultiTag("foreign"), entity=other_box)
        with pytest.raises(KeyError):
            scene.add_component(UnregisteredComponent())

        # Entity root + internal node multi-instance mounting
        tag_root = MultiTag("root_tag")
        tag_node_a = MultiTag("node_a")
        tag_node_b = MultiTag("node_b")
        box.add_component(tag_root)
        box.add_component(tag_node_a, xform_node_id=0)
        box.add_component(tag_node_b, xform_node_id=0)

        assert box.get_component(MultiTag) is tag_root
        assert box.get_components(xform_node_id=0, component_type=MultiTag) == (tag_node_a, tag_node_b)
        assert box.get_components(component_type=MultiTag, include_nodes=True) == (
            tag_root,
            tag_node_a,
            tag_node_b,
        )
        assert scene.find_components(MultiTag) == (tag_root, tag_node_a, tag_node_b)
        with pytest.raises(RuntimeError):
            box.get_component(MultiTag, xform_node_id=0)

        # World transform resolution on Entity root and internal node
        shifted = ek.math.transform_from_euler(ek.vec3(1.5, -0.5, 0.25), ek.vec3(0.0, 0.0, 0.0))
        box.set_world_xform(shifted)
        assert _mat44_close(tag_root.resolve_world_xform(), box.world_xform)
        assert _mat44_close(tag_node_a.resolve_world_xform(), box.get_world_xform(xform_node_id=0))

        # Mutations fire Component and Scene listeners
        note.text = "updated"
        assert note.revision == 1
        assert comp_events == [note]
        assert scene_events[-1] == ("changed", None, None, note)

        # Remove mismatch on Entity
        with pytest.raises(ValueError):
            box.remove_component(note)

        # Unsubscribe and remove
        note.unsubscribe_changed(comp_events.append)
        box.remove_component(tag_node_a)
        assert tag_node_a.attached is False
        assert tag_node_a.scene is None
        assert tag_node_a.entity is None
        assert tag_node_a.xform_node_id is None
        assert scene_events[-1] == ("removed", box, 0, tag_node_a)

        # Round-trip all 3 levels through save_usd / load_usd
        saved_path = scene.save_usd(tmp_path / "three_level.usda", overwrite=True)
        reloaded = ls.Scene.load_usd(saved_path)
        try:
            r_note = reloaded.get_component(SceneNote)
            assert r_note is not None and r_note.text == "updated"
            r_box = reloaded.get_entity("box")
            r_root = r_box.get_component(MultiTag)
            assert r_root is not None and r_root.label == "root_tag"
            r_node = r_box.get_components(xform_node_id=0, component_type=MultiTag)
            assert len(r_node) == 1 and r_node[0].label == "node_b"
        finally:
            reloaded.close()
    finally:
        scene.close()
        other_scene.close()

    # After close(), all components are detached and dictionaries cleared
    assert note.attached is False
    assert scene._components == {}
    assert scene._unknown_components == {}
    assert scene._component_callbacks == []


def test_zero_cow_edit_clone_and_delete_anti_resurrection(tmp_path: Path) -> None:
    asset_path = _write_box_asset(tmp_path / "calibrated_box.usda")
    scene_build = ls.Scene()
    try:
        box = scene_build.add_visual(asset_path, name="box")
        slot_0 = GripperSlot(center=ek.vec3(0.1, 0.0, 0.0), LR=0, GroupName="g0")
        slot_1 = GripperSlot(center=ek.vec3(-0.1, 0.0, 0.0), LR=1, GroupName="g0")
        comp = GripperSlotComponent([slot_0, slot_1])
        box.add_component(comp, xform_node_id=0)
        assert box._owned_geo_domain is None
        assert box.geo_domain is box.asset_for(0).geo_domain

        # Editing component parameters keeps 0 COW
        comp.set_slot(0, slot_0.replace(center=ek.vec3(0.2, 0.0, 0.0)))
        assert box._owned_geo_domain is None
        assert box.geo_domain is box.asset_for(0).geo_domain

        saved_with_slots = scene_build.save_usd(tmp_path / "with_slots.usda", overwrite=True)
    finally:
        scene_build.close()

    # Load, clone with 0 COW, mutate clone independently, remove component on clone, save, reload
    scene_edit = ls.Scene.load_usd(saved_with_slots)
    try:
        box_a = scene_edit.get_entity("box")
        assert box_a._owned_geo_domain is None
        comp_a = box_a.get_component(GripperSlotComponent, xform_node_id=0)
        assert comp_a is not None and len(comp_a) == 2

        box_b = scene_edit.clone_entity(box_a, name="box_b")
        assert box_b._owned_geo_domain is None
        assert box_b.geo_domain is box_a.geo_domain

        comp_b = box_b.get_component(GripperSlotComponent, xform_node_id=0)
        assert comp_b is not None and comp_b is not comp_a and len(comp_b) == 2

        # Delete component on box_b and edit slot 0 on box_a
        box_b.remove_component(comp_b)
        comp_a.set_slot(0, comp_a.get_slot(0).replace(GroupName="edited_a"))
        assert box_a.get_component(GripperSlotComponent, xform_node_id=0) is comp_a
        assert box_b.get_component(GripperSlotComponent, xform_node_id=0) is None
        assert box_a._owned_geo_domain is None
        assert box_b._owned_geo_domain is None

        saved_after_delete = scene_edit.save_usd(tmp_path / "after_delete.usda", overwrite=True)
    finally:
        scene_edit.close()

    # Verify deleted component on box_b did NOT resurrect
    reloaded = ls.Scene.load_usd(saved_after_delete)
    try:
        r_a = reloaded.get_entity("box")
        r_b = reloaded.get_entity("box_b")
        r_a_comp = r_a.get_component(GripperSlotComponent, xform_node_id=0)
        r_b_comp = r_b.get_component(GripperSlotComponent, xform_node_id=0)
        assert r_a_comp is not None and len(r_a_comp) == 2
        assert r_a_comp.slots[0].GroupName == "edited_a"
        assert r_b_comp is None
    finally:
        reloaded.close()

    # Verify deleted prim no longer carries ektro:components attribute
    stage_check = Usd.Stage.Open(str(saved_after_delete))
    body_b = stage_check.GetPrimAtPath("/root/obj/box_b/BoxRoot")
    assert body_b.IsValid()
    assert not body_b.HasAttribute("ektro:components")


def test_unknown_type_id_and_unregistered_old_key_passthrough(tmp_path: Path) -> None:
    raw_unknown_payload = {
        "third_party.sensor_tag": {"version": 2, "data": {"channel": "rgb", "hz": 30}},
        "lambda_engine.make_gripper_slot": {
            "version": 1,
            "data": {"slots": [{"center": [0.0, 0.0, 0.0]}]},
        },
    }
    asset_path = _write_box_asset(tmp_path / "unknown_asset.usda", child_components=raw_unknown_payload)

    scene = ls.Scene()
    try:
        box = scene.add_visual(asset_path, name="box")
        # Old key must NOT restore as GripperSlotComponent
        assert box.get_components(component_type=GripperSlotComponent, include_nodes=True) == ()
        assert scene.find_components(GripperSlotComponent) == ()

        # Clone must preserve unknown records too
        box_copy = scene.clone_entity(box, name="box_copy")
        assert box_copy.geo_domain is box.geo_domain
        saved_path = scene.save_usd(tmp_path / "unknown_saved.usda", overwrite=True)
    finally:
        scene.close()

    # Reload and inspect raw USD stage attributes to confirm lossless passthrough
    reloaded = ls.Scene.load_usd(saved_path)
    try:
        assert reloaded.find_components(GripperSlotComponent) == ()
        r_box = reloaded.get_entity("box")
        r_copy = reloaded.get_entity("box_copy")
        assert any(key[0] is r_box for key in reloaded._unknown_components)
        assert any(key[0] is r_copy for key in reloaded._unknown_components)
        resaved = reloaded.save_usd(tmp_path / "unknown_resaved.usda", overwrite=True)
    finally:
        reloaded.close()

    stage = Usd.Stage.Open(str(resaved))
    for name in ("box", "box_copy"):
        body_prim = stage.GetPrimAtPath(f"/root/obj/{name}/BoxRoot/Body")
        assert body_prim.IsValid()
        assert body_prim.HasAttribute("ektro:components")
        decoded = ek.usd.schema_data.decode_schema_data(body_prim.GetAttribute("ektro:components").Get())
        assert decoded == raw_unknown_payload


def test_direct_gprim_shell_components_restore_once(tmp_path: Path) -> None:
    comp = GripperSlotComponent([GripperSlot(center=ek.vec3(0.05, 0.0, 0.0), LR=1, GroupName="direct")])
    shell_payload = {
        "lambdasim.gripper_slot": comp.on_serialization(),
    }
    stage_path = _write_direct_gprim_scene(tmp_path / "direct_gprim.usda", shell_components=shell_payload)

    scene = ls.Scene.load_usd(stage_path)
    try:
        entity = scene.get_entity("direct_tri")
        root_comps = entity.get_components(component_type=GripperSlotComponent)
        all_comps = entity.get_components(component_type=GripperSlotComponent, include_nodes=True)
        assert len(root_comps) == 1
        assert len(all_comps) == 1
        assert root_comps[0].entity is entity
        assert root_comps[0].xform_node_id is None
        assert root_comps[0].slots[0].GroupName == "direct"
    finally:
        scene.close()


def test_standalone_empty_xform_node_components_roundtrip(tmp_path: Path) -> None:
    slot = GripperSlot(
        center=ek.vec3(0.02, -0.03, 0.04),
        forward=ek.vec3(0.0, 0.0, -1.0),
        span_axis=ek.vec3(1.0, 0.0, 0.0),
        up_range=0.25,
        slot_input_angle=30.0,
        LR=0,
        GroupName="anchor_slot",
    )
    anchor_payload = {
        "lambdasim.gripper_slot": GripperSlotComponent([slot]).on_serialization(),
    }
    asset_path = _write_box_asset(
        tmp_path / "with_empty_anchor.usda",
        extra_empty_xform=("GraspAnchor", anchor_payload),
    )

    # First place into a scene via save_usd -> load_usd so _materialize_standalone_xforms executes
    stage_scene = Usd.Stage.CreateNew(str(tmp_path / "scene_empty_anchor.usda"))
    UsdGeom.SetStageUpAxis(stage_scene, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage_scene, 1.0)
    root = UsdGeom.Xform.Define(stage_scene, "/root")
    stage_scene.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage_scene, "/root/obj")
    UsdGeom.Scope.Define(stage_scene, "/root/lights")
    UsdGeom.Scope.Define(stage_scene, "/root/Looks")
    UsdGeom.Xform.Define(stage_scene, "/root/obj/box")
    src_stage = Usd.Stage.Open(str(asset_path))
    assert Sdf.CopySpec(
        src_stage.GetRootLayer(),
        Sdf.Path("/BoxRoot"),
        stage_scene.GetRootLayer(),
        Sdf.Path("/root/obj/box/BoxRoot"),
    )
    stage_scene.GetRootLayer().Save()

    loaded_1 = ls.Scene.load_usd(tmp_path / "scene_empty_anchor.usda")
    try:
        box_1 = loaded_1.get_entity("box")
        comps_1 = box_1.get_components(component_type=GripperSlotComponent, include_nodes=True)
        assert len(comps_1) == 1
        assert comps_1[0].xform_node_id is not None
        anchor_node = box_1.geo_domain.xform_nodes[comps_1[0].xform_node_id]
        assert anchor_node.name == "GraspAnchor"
        assert _vec3_close(comps_1[0].slots[0].center, ek.vec3(0.02, -0.03, 0.04))
        resaved = loaded_1.save_usd(tmp_path / "scene_empty_anchor_resaved.usda", overwrite=True)
    finally:
        loaded_1.close()

    loaded_2 = ls.Scene.load_usd(resaved)
    try:
        box_2 = loaded_2.get_entity("box")
        comps_2 = box_2.get_components(component_type=GripperSlotComponent, include_nodes=True)
        assert len(comps_2) == 1
        assert comps_2[0].slots[0].GroupName == "anchor_slot"
        assert _vec3_close(comps_2[0].slots[0].center, ek.vec3(0.02, -0.03, 0.04))
    finally:
        loaded_2.close()


def test_per_env_variant_components_fail_fast_and_rollback(tmp_path: Path) -> None:
    plain_a = _write_box_asset(tmp_path / "plain_a.usda")
    plain_b = _write_box_asset(tmp_path / "plain_b.usda")
    with_comp = _write_box_asset(
        tmp_path / "with_comp.usda",
        child_components={
            "lambdasim.gripper_slot": GripperSlotComponent([GripperSlot()]).on_serialization(),
        },
    )

    scene_ok = ls.Scene(num_envs=2)
    try:
        entity = scene_ok.add_rigid(variants=[plain_a, plain_b], name="box")
        assert entity.has_per_env_assets is True
        assert scene_ok.find_components() == ()
    finally:
        scene_ok.close()

    scene_fail = ls.Scene(num_envs=2)
    try:
        with pytest.raises(NotImplementedError, match="per-env variant components are not supported"):
            scene_fail.add_rigid(variants=[plain_a, with_comp], name="box")
        assert scene_fail.entities == ()
        assert scene_fail._components == {}
    finally:
        scene_fail.close()


def test_corrupt_embedded_payload_rolls_back_entity_and_components(
    tmp_path: Path,
    isolated_registry: None,
) -> None:
    @ls.component(type_id="test.rollback_multi", allow_multiple=True, allowed_targets=("entity", "node"))
    class RollbackMulti(Component):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag

        def clone(self) -> RollbackMulti:
            return RollbackMulti(self.tag)

        @classmethod
        def on_deserialization(cls, payload: Mapping[str, Any]) -> RollbackMulti:
            if payload.get("version") != 1:
                raise ValueError("unsupported schema version")
            return cls(str(payload["data"]["tag"]))

        def on_serialization(self) -> dict[str, Any]:
            return {"version": 1, "data": {"tag": self.tag}}

    bad_single_asset = _write_box_asset(
        tmp_path / "corrupt_single_asset.usda",
        child_components={
            "third_party.good_unknown": {"version": 1, "data": {"ok": True}},
            "lambdasim.gripper_slot": {"version": 999, "data": {"slots": []}},
        },
    )
    bad_multi_asset = _write_box_asset(
        tmp_path / "corrupt_multi_asset.usda",
        child_components={
            "third_party.good_unknown": {"version": 1, "data": {"ok": True}},
            "test.rollback_multi": {
                "items": [
                    RollbackMulti("ok").on_serialization(),
                    {"version": 999, "data": {}},
                ],
            },
        },
    )
    scene = ls.Scene()
    try:
        for asset in (bad_single_asset, bad_multi_asset):
            with pytest.raises(ValueError, match="schema version"):
                scene.add_visual(asset, name="bad_box")
            assert scene.entities == ()
            assert scene._components == {}
            assert scene._unknown_components == {}
    finally:
        scene.close()
