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

"""L3 tests for immutable GripperSlot value objects and ordered GripperSlotComponent containers."""

from __future__ import annotations

import ast
from math import isclose
from pathlib import Path

import ektro as ek
import pytest
from pxr import Gf, Usd, UsdGeom

import lambdasim as ls
from lambdasim.components import GripperSlotComponent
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


def _write_box_asset(path: Path) -> Path:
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
    stage.GetRootLayer().Save()
    return path


def test_robotics_package_has_zero_upward_dependencies() -> None:
    robotics_root = Path(__file__).resolve().parents[2] / "src/lambdasim/robotics"
    forbidden_prefixes = (
        "lambdasim.components",
        "lambdasim.entities",
        "lambdasim.scene",
        "lambdasim.ui",
        "lambda_engine",
    )
    py_files = sorted(robotics_root.rglob("*.py"))
    assert len(py_files) >= 2
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            else:
                continue
            for name in names:
                assert not any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in forbidden_prefixes
                ), f"forbidden upward dependency in {path}: {name}"


def test_gripper_slot_validation_immutability_and_serialization() -> None:
    default_slot = GripperSlot()
    assert _vec3_close(default_slot.center, ek.vec3(0.0, 0.0, 0.0))
    assert _vec3_close(default_slot.forward, ek.vec3(0.0, 0.0, 1.0))
    assert _vec3_close(default_slot.span_axis, ek.vec3(1.0, 0.0, 0.0))
    assert _vec3_close(default_slot.up_axis, ek.vec3(0.0, 1.0, 0.0))
    assert default_slot.up_range == 2.0
    assert default_slot.slot_input_angle == 0.0
    assert default_slot.LR == 0
    assert default_slot.GroupName == ""
    assert default_slot == GripperSlot()
    assert "GripperSlot(" in repr(default_slot)

    # Read-only attributes enforce value immutability
    with pytest.raises(AttributeError):
        default_slot.center = ek.vec3(1.0, 0.0, 0.0)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        default_slot.up_range = 0.5  # type: ignore[misc]

    # Immutable replace() and with_pose() return validated new instances
    replaced = default_slot.replace(
        center=ek.vec3(0.2, 0.3, 0.4),
        up_range=0.5,
        slot_input_angle=90.0,
        LR=1,
        GroupName="rim",
    )
    assert default_slot.up_range == 2.0
    assert _vec3_close(replaced.center, ek.vec3(0.2, 0.3, 0.4))
    assert replaced.up_range == 0.5
    assert replaced.slot_input_angle == 90.0
    assert replaced.LR == 1
    assert replaced.GroupName == "rim"
    assert replaced != default_slot

    posed = replaced.with_pose(
        center=ek.vec3(-0.1, 0.05, 0.15),
        forward=ek.vec3(0.0, 1.0, 0.0),
        span_axis=ek.vec3(0.0, 0.0, 1.0),
    )
    assert _vec3_close(posed.center, ek.vec3(-0.1, 0.05, 0.15))
    assert _vec3_close(posed.up_axis, ek.vec3(1.0, 0.0, 0.0))
    assert posed.up_range == 0.5 and posed.GroupName == "rim"

    # Explicit invalid values in replace / with_pose / constructor fail fast
    with pytest.raises(TypeError, match="GroupName"):
        default_slot.replace(GroupName=None)
    with pytest.raises(ValueError, match="unit vector"):
        GripperSlot(forward=ek.vec3(0.0, 0.0, 2.0))
    with pytest.raises(ValueError, match="unit vector"):
        GripperSlot(span_axis=ek.vec3(0.5, 0.0, 0.0))
    with pytest.raises(ValueError, match="orthogonal"):
        GripperSlot(forward=ek.vec3(1.0, 0.0, 0.0), span_axis=ek.vec3(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        GripperSlot(center=ek.vec3(float("nan"), 0.0, 0.0))
    with pytest.raises(ValueError, match="positive"):
        GripperSlot(up_range=0.0)
    with pytest.raises(ValueError, match="positive"):
        GripperSlot(up_range=-0.5)
    with pytest.raises(ValueError, match="finite"):
        GripperSlot(slot_input_angle=float("inf"))
    with pytest.raises(ValueError, match="LR must be 0 or 1"):
        GripperSlot(LR=2)
    with pytest.raises(ValueError, match="LR must be 0 or 1"):
        GripperSlot(LR=True)
    with pytest.raises(TypeError, match="GroupName"):
        GripperSlot(GroupName=123)  # type: ignore[arg-type]

    # Strict schema rejection: old "up" vector key, extra keys, bad JSON type
    valid_data = posed.to_dict()
    old_up_data = dict(valid_data)
    old_up_data.pop("up_range")
    old_up_data["up"] = [0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        GripperSlot.from_dict(old_up_data)

    extra_key_data = dict(valid_data)
    extra_key_data["unexpected"] = 1
    with pytest.raises(ValueError):
        GripperSlot.from_dict(extra_key_data)

    six_field_data = dict(valid_data)
    six_field_data.pop("GroupName")
    restored_six = GripperSlot.from_dict(six_field_data)
    assert restored_six.GroupName == ""

    json_text = posed.to_json()
    assert GripperSlot.from_json(json_text) == posed
    with pytest.raises(TypeError):
        GripperSlot.from_json(123)  # type: ignore[arg-type]


def test_gripper_slot_local_and_world_evaluation() -> None:
    slot = GripperSlot(
        center=ek.vec3(0.1, 0.2, 0.3),
        forward=ek.vec3(0.0, 0.0, 1.0),
        span_axis=ek.vec3(1.0, 0.0, 0.0),
        up_range=0.4,
        slot_input_angle=180.0,
        LR=0,
        GroupName="eval",
    )

    local_mat = slot.eval_local_xform()
    assert _vec3_close(ek.math.transform_point(local_mat, ek.vec3(0.0, 0.0, 0.0)), slot.center)
    assert _vec3_close(ek.math.transform_vector(local_mat, ek.vec3(1.0, 0.0, 0.0)), slot.span_axis)
    assert _vec3_close(ek.math.transform_vector(local_mat, ek.vec3(0.0, 1.0, 0.0)), slot.up_axis)
    assert _vec3_close(ek.math.transform_vector(local_mat, ek.vec3(0.0, 0.0, 1.0)), slot.forward)

    # Local evaluation clamps up_offset to [-1, 1] and backs off along -forward
    local_p = slot.eval_grasp_position(up_offset=5.0, forward_distance=0.05)
    assert _vec3_close(local_p, ek.vec3(0.1, 0.2 + 0.2, 0.3 - 0.05))

    # input_angle_factor=1.0 with slot_input_angle=180 -> +90 deg rotation
    up_r, fwd_r, span_r = slot.eval_world_grasp_frame(input_angle_factor=1.0)
    assert _vec3_close(fwd_r, ek.vec3(0.0, 1.0, 0.0))
    assert _vec3_close(up_r, ek.vec3(0.0, 0.0, -1.0))
    assert _vec3_close(span_r, ek.vec3(1.0, 0.0, 0.0))

    # Explicit parent_world_xform (90 deg around Z + translation)
    parent_rot_z_90 = ek.mat44(
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    world_mat = slot.eval_world_xform(parent_world_xform=parent_rot_z_90)
    assert _mat44_close(world_mat, parent_rot_z_90 @ local_mat)

    world_pos = slot.eval_grasp_position(
        up_offset=0.5,
        forward_distance=0.1,
        parent_world_xform=parent_rot_z_90,
    )
    assert _vec3_close(world_pos, ek.math.transform_point(parent_rot_z_90, ek.vec3(0.1, 0.3, 0.2)))

    up_w, fwd_w, span_w = slot.eval_world_grasp_frame(
        input_angle_factor=0.0,
        parent_world_xform=parent_rot_z_90,
    )
    assert _vec3_close(span_w, ek.vec3(0.0, 1.0, 0.0))
    assert _vec3_close(up_w, ek.vec3(-1.0, 0.0, 0.0))
    assert _vec3_close(fwd_w, ek.vec3(0.0, 0.0, 1.0))

    scaled = ek.mat44(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    reflected = ek.mat44(
        [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    for bad_mat in (scaled, reflected):
        with pytest.raises(ValueError):
            slot.eval_world_xform(parent_world_xform=bad_mat)
        with pytest.raises(ValueError):
            slot.eval_world_grasp_frame(parent_world_xform=bad_mat)
        with pytest.raises(ValueError):
            slot.eval_grasp_position(parent_world_xform=bad_mat)


def test_gripper_slot_component_list_ops_revisions_and_delegated_eval(tmp_path: Path) -> None:
    assert GripperSlotComponent.allow_multiple is False
    assert GripperSlotComponent.allowed_targets == ("entity", "node")

    # Invalid constructor arguments fail fast
    with pytest.raises(TypeError):
        GripperSlotComponent("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GripperSlotComponent([object()])  # type: ignore[list-item]

    slot_a = GripperSlot(center=ek.vec3(0.1, 0.2, 0.3), up_range=0.4, slot_input_angle=180.0, LR=0, GroupName="a")
    slot_b = GripperSlot(center=ek.vec3(-0.1, 0.0, 0.2), up_range=0.2, slot_input_angle=30.0, LR=1, GroupName="b")
    slot_c = GripperSlot(center=ek.vec3(0.0, 0.3, 0.1), up_range=0.5, slot_input_angle=60.0, LR=0, GroupName="c")

    comp = GripperSlotComponent()
    assert len(comp) == 0 and comp.slots == ()
    events: list[int] = []
    comp.subscribe_changed(lambda c: events.append(c.revision))

    # Clearing an already empty list does not emit spurious notifications
    comp.clear_slots()
    assert comp.revision == 0 and events == []

    comp.add_slot(slot_a)
    comp.add_slot(slot_c)
    comp.add_slot(slot_b, index=1)
    assert comp.slots == (slot_a, slot_b, slot_c)
    assert len(comp) == 3
    assert comp.get_slot(1) == slot_b
    assert comp.revision == 3 and events == [1, 2, 3]

    # Failed list operations must not mutate state or increment revision
    with pytest.raises(IndexError):
        comp.get_slot(-1)
    with pytest.raises(IndexError):
        comp.get_slot(3)
    with pytest.raises(TypeError):
        comp.get_slot(True)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        comp.add_slot(slot_a, index=4)
    with pytest.raises(TypeError):
        comp.set_slot(0, "not_a_slot")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        comp.set_slots([slot_a, "bad"])  # type: ignore[list-item]
    assert comp.slots == (slot_a, slot_b, slot_c)
    assert comp.revision == 3

    updated_b = slot_b.replace(GroupName="b_updated")
    comp.set_slot(1, updated_b)
    assert comp.get_slot(1) == updated_b
    removed = comp.remove_slot(2)
    assert removed == slot_c and comp.slots == (slot_a, updated_b)
    comp.set_slots([slot_a])
    assert comp.slots == (slot_a,)
    comp.clear_slots()
    assert len(comp) == 0
    assert comp.revision == 7 and events == [1, 2, 3, 4, 5, 6, 7]

    # Strict payload schema validation on deserialization
    valid_payload = GripperSlotComponent([slot_a]).on_serialization()
    with pytest.raises(ValueError, match="schema version"):
        GripperSlotComponent.on_deserialization({"version": 2, "data": valid_payload["data"]})
    with pytest.raises(ValueError, match="schema version"):
        GripperSlotComponent.on_deserialization({"version": True, "data": valid_payload["data"]})
    with pytest.raises(ValueError, match="version"):
        GripperSlotComponent.on_deserialization({"version": 1, "data": valid_payload["data"], "extra": 0})
    with pytest.raises(ValueError, match="slots"):
        GripperSlotComponent.on_deserialization({"version": 1, "data": {}})
    with pytest.raises(TypeError, match="list"):
        GripperSlotComponent.on_deserialization({"version": 1, "data": {"slots": {}}})

    # Delegated evaluation: unattached local vs explicit parent_world_xform vs attached node world_xform
    comp.set_slots([slot_a])
    assert _mat44_close(comp.eval_slot_local_xform(0), slot_a.eval_local_xform())
    with pytest.raises(RuntimeError):
        comp.eval_slot_world_xform(0)
    assert _vec3_close(
        comp.eval_slot_grasp_position(0, up_offset=0.5, forward_distance=0.05),
        slot_a.eval_grasp_position(up_offset=0.5, forward_distance=0.05),
    )

    parent_rot_z_90 = ek.mat44(
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    scaled = ek.mat44(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    expected_world = slot_a.eval_world_xform(parent_world_xform=parent_rot_z_90)
    expected_pos = slot_a.eval_grasp_position(
        up_offset=0.5,
        forward_distance=0.1,
        parent_world_xform=parent_rot_z_90,
    )
    expected_frame = slot_a.eval_world_grasp_frame(
        input_angle_factor=0.5,
        parent_world_xform=parent_rot_z_90,
    )

    assert _mat44_close(comp.eval_slot_world_xform(0, parent_world_xform=parent_rot_z_90), expected_world)

    asset_path = _write_box_asset(tmp_path / "box.usda")
    scene = ls.Scene()
    try:
        with pytest.raises(ValueError, match="cannot attach to target kind"):
            scene.add_component(comp)
        box = scene.add_visual(asset_path, name="box")
        box.set_world_xform(parent_rot_z_90)
        box.add_component(comp, xform_node_id=0)

        # allow_multiple=False rejects a second GripperSlotComponent on the same mount key
        with pytest.raises(ValueError, match="does not allow multiple instances"):
            box.add_component(GripperSlotComponent(), xform_node_id=0)

        assert _mat44_close(comp.eval_slot_world_xform(0), expected_world)
        assert _vec3_close(comp.eval_slot_grasp_position(0, up_offset=0.5, forward_distance=0.1), expected_pos)
        got_frame = comp.eval_slot_world_grasp_frame(0, input_angle_factor=0.5)
        for got_vec, exp_vec in zip(got_frame, expected_frame):
            assert _vec3_close(got_vec, exp_vec)

        box.set_world_xform(scaled)
        with pytest.raises(ValueError, match="scaling"):
            comp.eval_slot_world_xform(0)
    finally:
        scene.close()


def test_usd_roundtrip_multi_slot_empty_list_and_delete_anti_resurrection(tmp_path: Path) -> None:
    asset_path = _write_box_asset(tmp_path / "box.usda")
    scene = ls.Scene()
    try:
        box = scene.add_visual(asset_path, name="box")
        empty_box = scene.add_visual(asset_path, name="empty_box")

        slot_root = GripperSlot(
            center=ek.vec3(0.0, 0.0, 0.2),
            forward=ek.vec3(0.0, 0.0, -1.0),
            span_axis=ek.vec3(1.0, 0.0, 0.0),
            up_range=0.15,
            slot_input_angle=20.0,
            LR=0,
            GroupName="top",
        )
        slot_left = GripperSlot(
            center=ek.vec3(0.138, 0.0, 0.13),
            forward=ek.vec3(0.0, 0.0, -1.0),
            span_axis=ek.vec3(-1.0, 0.0, 0.0),
            up_range=0.30,
            slot_input_angle=60.0,
            LR=0,
            GroupName="pair_a",
        )
        slot_right = GripperSlot(
            center=ek.vec3(-0.147, 0.0, 0.129),
            forward=ek.vec3(0.0, 0.0, -1.0),
            span_axis=ek.vec3(-1.0, 0.0, 0.0),
            up_range=0.30,
            slot_input_angle=60.0,
            LR=1,
            GroupName="pair_a",
        )

        box.add_component(GripperSlotComponent([slot_root]))
        box.add_component(GripperSlotComponent([slot_left, slot_right]), xform_node_id=0)
        empty_box.add_component(GripperSlotComponent(), xform_node_id=0)

        saved_1 = scene.save_usd(tmp_path / "slots_1.usda", overwrite=True)
    finally:
        scene.close()

    # Verify raw USD single-instance schema: {"version": 1, "data": {"slots": [...]}}
    stage_1 = Usd.Stage.Open(str(saved_1))
    shell_decoded = ek.usd.schema_data.decode_schema_data(
        stage_1.GetPrimAtPath("/root/obj/box").GetAttribute("ektro:components").Get(),
    )
    assert list(shell_decoded.keys()) == ["lambdasim.gripper_slot"]
    assert shell_decoded["lambdasim.gripper_slot"]["version"] == 1
    assert len(shell_decoded["lambdasim.gripper_slot"]["data"]["slots"]) == 1

    node_decoded = ek.usd.schema_data.decode_schema_data(
        stage_1.GetPrimAtPath("/root/obj/box/BoxRoot").GetAttribute("ektro:components").Get(),
    )
    assert list(node_decoded.keys()) == ["lambdasim.gripper_slot"]
    assert node_decoded["lambdasim.gripper_slot"]["version"] == 1
    assert len(node_decoded["lambdasim.gripper_slot"]["data"]["slots"]) == 2

    empty_decoded = ek.usd.schema_data.decode_schema_data(
        stage_1.GetPrimAtPath("/root/obj/empty_box/BoxRoot").GetAttribute("ektro:components").Get(),
    )
    assert empty_decoded["lambdasim.gripper_slot"] == {"version": 1, "data": {"slots": []}}

    # Reload -> mutate slot list -> remove empty component -> save -> reload
    reloaded_1 = ls.Scene.load_usd(saved_1)
    try:
        r_box_1 = reloaded_1.get_entity("box")
        r_empty_1 = reloaded_1.get_entity("empty_box")

        root_comp_1 = r_box_1.get_component(GripperSlotComponent)
        node_comp_1 = r_box_1.get_component(GripperSlotComponent, xform_node_id=0)
        empty_comp_1 = r_empty_1.get_component(GripperSlotComponent, xform_node_id=0)
        assert root_comp_1 is not None and root_comp_1.slots == (slot_root,)
        assert node_comp_1 is not None and node_comp_1.slots == (slot_left, slot_right)
        assert empty_comp_1 is not None and empty_comp_1.slots == ()

        # Remove slot_left from node component and detach empty_box's component entirely
        node_comp_1.remove_slot(0)
        r_empty_1.remove_component(empty_comp_1)
        saved_2 = reloaded_1.save_usd(tmp_path / "slots_2.usda", overwrite=True)
    finally:
        reloaded_1.close()

    reloaded_2 = ls.Scene.load_usd(saved_2)
    try:
        r_box_2 = reloaded_2.get_entity("box")
        r_empty_2 = reloaded_2.get_entity("empty_box")
        root_comp_2 = r_box_2.get_component(GripperSlotComponent)
        node_comp_2 = r_box_2.get_component(GripperSlotComponent, xform_node_id=0)
        assert root_comp_2 is not None and root_comp_2.slots == (slot_root,)
        assert node_comp_2 is not None and node_comp_2.slots == (slot_right,)
        assert r_empty_2.get_component(GripperSlotComponent, xform_node_id=0) is None
    finally:
        reloaded_2.close()

    # Verify direct add_visual of saved_2 restores embedded GripperSlotComponent records
    scene_direct = ls.Scene()
    try:
        imported = scene_direct.add_visual(saved_2, name="imported_box")
        restored_comps = imported.get_components(
            component_type=GripperSlotComponent,
            include_nodes=True,
        )
        assert len(restored_comps) == 2
        assert sum(len(comp) for comp in restored_comps) == 2
    finally:
        scene_direct.close()
