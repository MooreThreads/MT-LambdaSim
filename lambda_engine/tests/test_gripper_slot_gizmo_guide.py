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

"""L3/L4 tests for Visual Guide geometry, depth picking, RT Gizmo calibration, and USD E2E."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from math import isclose
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
from pxr import Gf, Usd, UsdGeom
import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication

import lambda_engine as lev07
from lambda_engine.ui.qt_opengl_renderer import _camera_matrices
from lambda_engine.ui.viewport_renderer import GizmoMode, GizmoSpace, Mat44Tuple, ViewportCamera
from lambda_engine.editor import (
    ComponentEditorAdapter,
    ComponentGizmoTarget,
    ComponentGroupSession,
    GripperSlotEditorAdapter,
    GripperSlotGizmoTarget,
    build_fallback_component_session,
    get_component_editor_adapter,
    guide_bounds_from_records,
    list_component_editor_adapters,
    register_component_editor_adapter,
)
from lambda_engine.editor import component_adapter as _component_adapter_mod
from lambda_engine.editor.component_adapter import require_rigid_world_xform
from lambda_engine.editor.file_menu import FileMenuController
from lambda_engine.editor.guide import (
    GuideDrawRecord,
    GuidePickResult,
    PolyLineGuide,
    TriangleGuide,
    pick_guide_records,
)
from lambda_engine.widgets.list_parameter import QtListParameterWidget
import lambdasim as ls
from lambdasim.components import Component, GripperSlotComponent
from lambdasim.components import registry as _component_registry_mod
from lambdasim.robotics import GripperSlot

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"


class _StubDialogs:
    def __init__(
        self,
        *,
        open_path: Path | None = None,
        save_path: Path | None = None,
    ) -> None:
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


def _mat44_to_tuple(mat: ek.mat44) -> Mat44Tuple:
    rows = mat.to_list()
    return (
        float(rows[0][0]), float(rows[0][1]), float(rows[0][2]), float(rows[0][3]),
        float(rows[1][0]), float(rows[1][1]), float(rows[1][2]), float(rows[1][3]),
        float(rows[2][0]), float(rows[2][1]), float(rows[2][2]), float(rows[2][3]),
        float(rows[3][0]), float(rows[3][1]), float(rows[3][2]), float(rows[3][3]),
    )


def _tuple_to_mat44(values: Mat44Tuple) -> ek.mat44:
    return ek.mat44(
        [
            [values[0], values[1], values[2], values[3]],
            [values[4], values[5], values[6], values[7]],
            [values[8], values[9], values[10], values[11]],
            [values[12], values[13], values[14], values[15]],
        ],
    )


def _world_to_clip(
    camera: ViewportCamera,
    width: int,
    height: int,
) -> ek.mat44d:
    projection, view = _camera_matrices(camera, width, height)
    matrix = projection * view
    rows = [matrix.row(index) for index in range(4)]
    return ek.mat44d([(row.x(), row.y(), row.z(), row.w()) for row in rows])


def _project_point(
    world_to_clip: ek.mat44d,
    point: tuple[float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float]:
    clip = world_to_clip @ ek.vec4d(point[0], point[1], point[2], 1.0)
    ndc_x = float(clip[0]) / float(clip[3])
    ndc_y = float(clip[1]) / float(clip[3])
    ndc_z = float(clip[2]) / float(clip[3])
    return (
        (ndc_x + 1.0) * 0.5 * width,
        (1.0 - ndc_y) * 0.5 * height,
        ndc_z * 0.5 + 0.5,
    )


@pytest.fixture(autouse=True)
def _clean_v07_singletons() -> Iterator[None]:
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


def test_gripper_slot_adapter_guides_and_rigid_validation() -> None:
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        box.set_world_xform(
            ek.math.transform_from_euler(ek.vec3(1.0, 2.0, -0.5), ek.vec3(0.0, 0.0, 90.0)),
        )
        slot0 = GripperSlot(
            center=ek.vec3(0.1, 0.0, 0.05),
            forward=ek.vec3(0.0, 0.0, 1.0),
            span_axis=ek.vec3(1.0, 0.0, 0.0),
            up_range=0.2,
            slot_input_angle=0.0,
        )
        slot1 = GripperSlot(
            center=ek.vec3(-0.1, 0.0, 0.05),
            forward=ek.vec3(0.0, 0.0, -1.0),
            span_axis=ek.vec3(-1.0, 0.0, 0.0),
            up_range=0.16,
            slot_input_angle=60.0,
        )
        comp = GripperSlotComponent([slot0, slot1])
        box.add_component(comp, xform_node_id=0)

        adapter = get_component_editor_adapter(GripperSlotComponent)
        assert adapter is not None

        # Slot 0 has 0 deg angle -> 4 guides; Slot 1 has 60 deg angle -> 6 guides.
        records = adapter.build_guides(comp, active_token=1)
        assert len(records) == 10
        by_name = {record.guide.name: record for record in records}
        rev = comp.revision

        assert set(by_name) == {
            f"gripper_slots/{rev}/0/surface",
            f"gripper_slots/{rev}/0/outline",
            f"gripper_slots/{rev}/0/forward",
            f"gripper_slots/{rev}/0/range",
            f"gripper_slots/{rev}/1/surface",
            f"gripper_slots/{rev}/1/outline",
            f"gripper_slots/{rev}/1/forward",
            f"gripper_slots/{rev}/1/range",
            f"gripper_slots/{rev}/1/angle_surface",
            f"gripper_slots/{rev}/1/angle_outline",
        }
        assert by_name[f"gripper_slots/{rev}/0/surface"].selected is False
        assert by_name[f"gripper_slots/{rev}/0/surface"].color_override == (0.65, 0.65, 0.65)
        assert isclose(by_name[f"gripper_slots/{rev}/0/surface"].opacity, 0.18, abs_tol=1e-6)
        assert by_name[f"gripper_slots/{rev}/1/surface"].selected is True
        assert by_name[f"gripper_slots/{rev}/1/surface"].color_override == (0.9, 0.65, 0.2)
        assert isclose(by_name[f"gripper_slots/{rev}/1/surface"].opacity, 0.30, abs_tol=1e-6)
        assert by_name[f"gripper_slots/{rev}/1/forward"].color_override == (0.2, 0.5, 1.0)
        assert by_name[f"gripper_slots/{rev}/1/range"].color_override == (0.2, 0.9, 0.35)
        assert isclose(by_name[f"gripper_slots/{rev}/1/angle_surface"].opacity, 0.16, abs_tol=1e-6)
        assert isclose(by_name[f"gripper_slots/{rev}/1/angle_outline"].opacity, 0.9, abs_tol=1e-6)

        # Verify world-space range endpoints match transformed local endpoints.
        parent_world = comp.resolve_world_xform()
        expected_low = ek.math.transform_point(
            parent_world,
            slot0.center - slot0.up_axis * (slot0.up_range * 0.5),
        )
        actual_low = by_name[f"gripper_slots/{rev}/0/range"].world_points[0]
        for axis in range(3):
            assert isclose(actual_low[axis], float(expected_low[axis]), abs_tol=1e-5)

        # require_rigid_world_xform rejects scaling and reflection.
        scaled = ek.math.transform_compose(
            ek.vec3(0.0, 0.0, 0.0),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(1.0, 2.0, 1.0),
        )
        with pytest.raises(ValueError, match="without scaling"):
            require_rigid_world_xform(scaled, label="scaled")

        reflected = ek.mat44(
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        with pytest.raises(ValueError, match="det == \\+1"):
            require_rigid_world_xform(reflected, label="reflected")
    finally:
        scene.close()


def test_pick_guide_records_segment_priority_triangle_fallback_and_depth_occlusion() -> None:
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        comp = GripperSlotComponent([GripperSlot()])
        box.add_component(comp, xform_node_id=0)

        quad_points = (
            (-0.5, -0.5, 0.0),
            (0.5, -0.5, 0.0),
            (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0),
        )
        tri_record = GuideDrawRecord(
            entity=box,
            xform_node_id=0,
            component=comp,
            guide=TriangleGuide(
                name="gripper_slots/0/0/surface",
                points=quad_points,
                triangles=((0, 1, 2), (0, 2, 3)),
            ),
            world_points=quad_points,
        )
        line_points = ((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0))
        line_record = GuideDrawRecord(
            entity=box,
            xform_node_id=0,
            component=comp,
            guide=PolyLineGuide(
                name="gripper_slots/0/0/forward",
                points=line_points,
                edges=((0, 1),),
            ),
            world_points=line_points,
        )
        records = (tri_record, line_record)

        camera = ViewportCamera(
            position=(0.0, 0.0, 3.0),
            target=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            fov_y_degrees=45.0,
            near=0.1,
            far=100.0,
        )
        width, height = 400, 400
        w2c = _world_to_clip(camera, width, height)

        # Clicking on the shared center hits the segment before the overlapping triangle.
        cx, cy, center_depth = _project_point(w2c, (0.0, 0.0, 0.0), width, height)
        hit_line = pick_guide_records(
            records,
            world_to_clip=w2c,
            screen_position=(cx, cy),
            viewport_width=width,
            viewport_height=height,
            read_scene_depth=lambda _x, _y: 1.0,
        )
        assert hit_line == GuidePickResult(box, 0, comp, "gripper_slots/0/0/forward")

        # Clicking away from the segment but inside the triangle hits the triangle surface.
        tx, ty, tri_depth = _project_point(w2c, (0.0, 0.35, 0.0), width, height)
        hit_tri = pick_guide_records(
            records,
            world_to_clip=w2c,
            screen_position=(tx, ty),
            viewport_width=width,
            viewport_height=height,
            read_scene_depth=lambda _x, _y: 1.0,
        )
        assert hit_tri == GuidePickResult(box, 0, comp, "gripper_slots/0/0/surface")

        # Occluded by a closer opaque surface in the scene depth buffer -> both return None.
        assert (
            pick_guide_records(
                records,
                world_to_clip=w2c,
                screen_position=(cx, cy),
                viewport_width=width,
                viewport_height=height,
                read_scene_depth=lambda _x, _y: center_depth - 0.05,
            )
            is None
        )
        assert (
            pick_guide_records(
                records,
                world_to_clip=w2c,
                screen_position=(tx, ty),
                viewport_width=width,
                viewport_height=height,
                read_scene_depth=lambda _x, _y: tri_depth - 0.05,
            )
            is None
        )
    finally:
        scene.close()


def test_subtree_guides_pick_focus_rt_gizmo_drag_parent_follow_and_esc() -> None:
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        other = scene.add_visual(_LX_RAW_USDA, name="other")
        other.set_world_xform(
            ek.math.transform_from_euler(ek.vec3(2.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)),
        )
        slot0 = GripperSlot(
            center=ek.vec3(0.10, 0.0, 0.12),
            forward=ek.vec3(0.0, 0.0, -1.0),
            span_axis=ek.vec3(-1.0, 0.0, 0.0),
            up_range=0.15,
            slot_input_angle=60.0,
            LR=0,
            GroupName="g0",
        )
        slot1 = GripperSlot(
            center=ek.vec3(-0.10, 0.0, 0.12),
            forward=ek.vec3(0.0, 0.0, -1.0),
            span_axis=ek.vec3(-1.0, 0.0, 0.0),
            up_range=0.15,
            slot_input_angle=0.0,
            LR=1,
            GroupName="g1",
        )
        comp = GripperSlotComponent([slot0, slot1])
        box.add_component(comp, xform_node_id=0)
        other.add_component(GripperSlotComponent([slot0]), xform_node_id=0)

        app = lev07.create_application(scene, argv=["test_gizmo_guide"])
        try:
            layout = app.main_window.editor_layout
            controller = layout.controller

            # Nothing selected -> no guides.
            assert controller.guide_records() == ()

            # Selecting child Mesh node (node_id=1) still displays /Box (node_id=0) guides,
            # while unselected 'other' entity's guides stay hidden.
            mesh_sel = controller.outliner.selection_for_entity(box, xform_node_id=1)
            controller.on_prim_selected(mesh_sel)
            records = controller.guide_records()
            assert len(records) == 10
            assert all(record.entity is box for record in records)

            # Picking slot 1 guide auto-focuses selection & Outliner to /Box (node_id=0)
            # and activates the local RT slot gizmo while hiding the object gizmo.
            pick = GuidePickResult(
                entity=box,
                xform_node_id=0,
                component=comp,
                guide_name=f"gripper_slots/{comp.revision}/1/surface",
            )
            focused = controller.on_guide_pick(pick)
            layout._on_viewport_guide_picked(pick)
            assert focused.entity is box and focused.xform_node_id == 0
            assert controller.selected_prim == focused
            assert controller.focused_guide_component is comp
            active_target = controller.component_gizmo_target
            assert isinstance(active_target, GripperSlotGizmoTarget)
            assert active_target.component is comp
            assert active_target.slot_index == 1
            assert active_target.highlight_token == 1
            assert controller.selected_object_gizmo.visible is False
            assert controller.component_gizmo.visible is True
            assert controller.component_gizmo.mode == "rt"
            assert controller.component_gizmo.space == "local"
            assert isclose(controller.component_gizmo.size_world or 0.0, 0.05, abs_tol=1e-6)
            expected_world = _mat44_to_tuple(comp.eval_slot_world_xform(1))
            for a, b in zip(controller.component_gizmo.world_xform, expected_world):
                assert isclose(a, b, abs_tol=1e-5)

            # Simulate local RT Gizmo translation drag on slot 1.
            slot_gizmo = controller.component_gizmo
            slot_gizmo.begin_drag("x")
            controller.on_gizmo_drag_started()
            start_mat = _tuple_to_mat44(slot_gizmo.world_xform)
            delta_t = ek.math.transform_from_euler(ek.vec3(0.05, -0.02, 0.03), ek.vec3(0.0, 0.0, 0.0))
            moved_mat = delta_t @ start_mat
            slot_gizmo.set_world_xform(_mat44_to_tuple(moved_mat))
            slot_gizmo.notify_change()
            slot_gizmo.end_drag()
            controller.on_gizmo_drag_ended()

            moved_slot = comp.get_slot(1)
            assert isclose(float(moved_slot.center[0]), -0.05, abs_tol=1e-5)
            assert isclose(float(moved_slot.center[1]), -0.02, abs_tol=1e-5)
            assert isclose(float(moved_slot.center[2]), 0.15, abs_tol=1e-5)
            assert isclose(float(moved_slot.forward[2]), -1.0, abs_tol=1e-5)
            assert isclose(float(moved_slot.span_axis[0]), -1.0, abs_tol=1e-5)

            # ParameterPanel Slots editor synced in place with updated center.
            slots_editor = next(
                e for e in controller.parameter_panel.editors if e.parameter.name.endswith(".slots")
            )
            assert isclose(float(slots_editor.value[1].center[0]), -0.05, abs_tol=1e-5)

            # Simulate local RT Gizmo rotation drag (+30 deg around Y) on slot 1.
            slot_gizmo.begin_drag("ry")
            controller.on_gizmo_drag_started()
            pre_rot = _tuple_to_mat44(slot_gizmo.world_xform)
            rot_y = ek.math.transform_from_euler(ek.vec3(0.0, 0.0, 0.0), ek.vec3(0.0, 30.0, 0.0))
            rotated_mat = pre_rot @ rot_y
            slot_gizmo.set_world_xform(_mat44_to_tuple(rotated_mat))
            slot_gizmo.notify_change()
            slot_gizmo.end_drag()
            controller.on_gizmo_drag_ended()

            rotated_slot = comp.get_slot(1)
            # Center unchanged by rotation; axes remain unit orthonormal and rotated.
            assert isclose(float(rotated_slot.center[0]), -0.05, abs_tol=1e-5)
            assert isclose(float(rotated_slot.center[1]), -0.02, abs_tol=1e-5)
            assert isclose(float(rotated_slot.center[2]), 0.15, abs_tol=1e-5)
            assert isclose(float(ek.math.length(rotated_slot.forward)), 1.0, abs_tol=1e-5)
            assert isclose(float(ek.math.length(rotated_slot.span_axis)), 1.0, abs_tol=1e-5)
            assert isclose(float(ek.math.dot(rotated_slot.forward, rotated_slot.span_axis)), 0.0, abs_tol=1e-5)
            assert abs(float(rotated_slot.forward[0])) > 0.45

            # Moving parent /Box via ParameterPanel makes slot Gizmo & Guide follow while local slot stays fixed.
            translate_editor = next(
                e for e in controller.parameter_panel.editors if e.parameter.name == "transform.translate"
            )
            translate_editor.commit_user_value((0.5, 0.25, -0.4))
            assert isclose(float(comp.get_slot(1).center[0]), -0.05, abs_tol=1e-5)
            expected_followed = _mat44_to_tuple(comp.eval_slot_world_xform(1))
            for a, b in zip(controller.component_gizmo.world_xform, expected_followed):
                assert isclose(a, b, abs_tol=1e-5)

            # Esc (reset_gizmo_focus) exits slot editing and restores selected_object_gizmo.
            controller.reset_gizmo_focus()
            assert controller.component_gizmo_target is None
            assert controller.focused_guide_component is None
            assert controller.component_gizmo.visible is False
            assert controller.selected_object_gizmo.visible is True

            # Adding a slot while slot 0 is selected auto-exits slot editing because slot_count changed.
            pick0 = GuidePickResult(
                entity=box,
                xform_node_id=0,
                component=comp,
                guide_name=f"gripper_slots/{comp.revision}/0/surface",
            )
            controller.on_guide_pick(pick0)
            assert isinstance(controller.component_gizmo_target, GripperSlotGizmoTarget)
            assert controller.component_gizmo_target.component is comp
            assert controller.component_gizmo_target.slot_index == 0
            comp.add_slot(GripperSlot(center=ek.vec3(0.0, 0.1, 0.0)))
            assert controller.component_gizmo_target is None
            assert controller.focused_guide_component is None
            assert controller.component_gizmo.visible is False
            assert controller.selected_object_gizmo.visible is True
        finally:
            app.main_window.close()
    finally:
        scene.close()


def test_end_to_end_load_add_calibrate_gizmo_save_and_reload_usd(tmp_path: Path) -> None:
    scene = ls.Scene()
    reloaded: ls.Scene | None = None
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        orig_domain = box.geo_domain
        assert box._owned_geo_domain is None
        app = lev07.create_application(scene, argv=["test_e2e_gripper_slot"])
        try:
            layout = app.main_window.editor_layout
            controller = layout.controller
            panel_widget = layout.parameter_panel_widget

            # 1. Select /Box (xform_node_id=0) and add GripperSlotComponent via Add Component UI.
            box_node = controller.outliner.selection_for_entity(box, xform_node_id=0)
            controller.on_prim_selected(box_node)
            add_btn = panel_widget.findChild(object, "component_add_button")
            assert add_btn is not None
            add_btn.click()
            panel_widget._submit_component("lambdasim.gripper_slot")

            comp = box.get_component(GripperSlotComponent, xform_node_id=0)
            assert comp is not None

            # 2. Add two slots via QtListParameterWidget "+" and calibrate slot 0 in ParameterPanel.
            slots_widget = panel_widget.findChildren(QtListParameterWidget)[0]
            slots_widget._append.click()
            slots_widget._append.click()
            assert len(comp) == 2

            rows = slots_widget.editor.value
            rows[0].center = ek.vec3(0.138, 0.0, 0.130)
            rows[0].euler = ek.vec3(0.0, 180.0, 0.0)
            rows[0].up_range = 0.15
            rows[0].slot_input_angle = 60.0
            rows[0].LR = 0
            rows[0].GroupName = "bin_a"
            slots_widget.editor.set_item(0, rows[0])

            rows = slots_widget.editor.value
            rows[1].center = ek.vec3(-0.100, 0.0, 0.120)
            rows[1].up_range = 0.15
            rows[1].slot_input_angle = 45.0
            rows[1].LR = 1
            rows[1].GroupName = "bin_a"
            slots_widget.editor.set_item(1, rows[1])

            # 3. Pick slot 1 guide and refine its center via local RT Gizmo.
            pick1 = GuidePickResult(
                entity=box,
                xform_node_id=0,
                component=comp,
                guide_name=f"gripper_slots/{comp.revision}/1/outline",
            )
            controller.on_guide_pick(pick1)
            slot_gizmo = controller.component_gizmo
            slot_gizmo.begin_drag("x")
            controller.on_gizmo_drag_started()
            shifted = (
                ek.math.transform_from_euler(ek.vec3(-0.047, 0.0, 0.009), ek.vec3(0.0, 0.0, 0.0))
                @ _tuple_to_mat44(slot_gizmo.world_xform)
            )
            slot_gizmo.set_world_xform(_mat44_to_tuple(shifted))
            slot_gizmo.notify_change()
            slot_gizmo.end_drag()
            controller.on_gizmo_drag_ended()

            expected_slots = comp.slots
            assert box._owned_geo_domain is None
            assert box.geo_domain is orig_domain

            # 4. Save via FileMenuController and reload both headless and via File -> Open.
            save_path = tmp_path / "lx_calibrated_e2e.usda"
            dialogs = _StubDialogs(open_path=save_path, save_path=save_path)
            file_ctrl = FileMenuController(app.system_module, dialogs)
            saved = file_ctrl._save(None)  # type: ignore[arg-type]
            assert saved == save_path.resolve()
            assert dialogs.errors == []

            reloaded = ls.Scene.load_usd(saved)
            restored = reloaded.get_entity("box").get_component(
                GripperSlotComponent,
                xform_node_id=0,
            )
            assert restored is not None
            assert len(restored) == 2
            for expected, actual in zip(expected_slots, restored.slots):
                for axis in range(3):
                    assert isclose(float(actual.center[axis]), float(expected.center[axis]), abs_tol=1e-5)
                    assert isclose(float(actual.forward[axis]), float(expected.forward[axis]), abs_tol=1e-5)
                    assert isclose(float(actual.span_axis[axis]), float(expected.span_axis[axis]), abs_tol=1e-5)
                assert isclose(actual.up_range, expected.up_range, abs_tol=1e-5)
                assert isclose(actual.slot_input_angle, expected.slot_input_angle, abs_tol=1e-5)
                assert actual.LR == expected.LR
                assert actual.GroupName == expected.GroupName

            # 5. Reopen into editor and verify panel + guides reconstruct and window close unsubscribes.
            opened = file_ctrl._open(None)  # type: ignore[arg-type]
            assert opened == save_path.resolve()
            editor_reloaded_scene = app.system_module.scene
            assert editor_reloaded_scene is not None
            reloaded_box = editor_reloaded_scene.get_entity("box")
            reloaded_node = controller.outliner.selection_for_entity(reloaded_box, xform_node_id=0)
            controller.on_prim_selected(reloaded_node)
            assert len(controller.guide_records()) == 12
            assert len(editor_reloaded_scene._component_callbacks) > 0

            app.main_window.close()
            assert len(editor_reloaded_scene._component_callbacks) == 0
            editor_reloaded_scene.close()
        finally:
            if app.main_window.isVisible():
                app.main_window.close()
    finally:
        if reloaded is not None:
            reloaded.close()
        scene.close()


def test_real_opengl_guide_draw_and_pick_smoke() -> None:
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        # Slot 0 sits above the Z-up box (unoccluded); slot 1 sits behind the box (occluded).
        comp = GripperSlotComponent(
            [
                GripperSlot(
                    center=ek.vec3(0.0, 0.0, 0.22),
                    forward=ek.vec3(0.0, 0.0, 1.0),
                    span_axis=ek.vec3(1.0, 0.0, 0.0),
                    up_range=0.2,
                    slot_input_angle=60.0,
                ),
                GripperSlot(
                    center=ek.vec3(0.0, 0.35, 0.0),
                    forward=ek.vec3(0.0, 0.0, 1.0),
                    span_axis=ek.vec3(1.0, 0.0, 0.0),
                    up_range=0.2,
                    slot_input_angle=0.0,
                ),
            ],
        )
        box.add_component(comp, xform_node_id=0)
        app = lev07.create_application(scene, argv=["test_gl_guide_smoke"])
        try:
            if QGuiApplication.platformName() in {"offscreen", "minimal", "minimalegl"}:
                pytest.skip("real OpenGL framebuffer smoke requires a windowed platform")
            widget = app.main_window.viewport_widget
            controller = app.main_window.controller
            node_sel = controller.outliner.selection_for_entity(box, xform_node_id=0)
            controller.on_prim_selected(node_sel)
            app.main_window.resize(640, 480)
            app.main_window.show()
            QCoreApplication.processEvents()
            frame = widget.grabFramebuffer()
            assert widget.gl_initialized
            assert not frame.isNull()

            camera = widget._active_camera()
            logical_w = max(1, widget.width())
            logical_h = max(1, widget.height())
            w2c = _world_to_clip(camera, *widget._framebuffer_size())

            visible_pt = ek.math.transform_point(comp.resolve_world_xform(), comp.get_slot(0).center)
            vx, vy, _ = _project_point(
                w2c,
                (float(visible_pt[0]), float(visible_pt[1]), float(visible_pt[2])),
                logical_w,
                logical_h,
            )
            picked = widget.pick_guide_at(vx, vy)
            assert picked is not None
            assert picked.entity is box
            assert picked.xform_node_id == 0
            assert picked.component is comp
            assert picked.guide_name.startswith(f"gripper_slots/{comp.revision}/0/")

            # Slot 1 behind the opaque box is occluded by the real OpenGL depth buffer.
            hidden_pt = ek.math.transform_point(comp.resolve_world_xform(), comp.get_slot(1).center)
            hx, hy, _ = _project_point(
                w2c,
                (float(hidden_pt[0]), float(hidden_pt[1]), float(hidden_pt[2])),
                logical_w,
                logical_h,
            )
            assert widget.pick_guide_at(hx, hy) is None
        finally:
            app.main_window.close()
    finally:
        scene.close()


def test_scene_viewport_controller_has_zero_concrete_component_imports() -> None:
    controller_path = (
        _REPO_ROOT
        / "lambda_engine"
        / "src"
        / "lambda_engine"
        / "editor"
        / "scene_viewport_controller.py"
    )
    tree = ast.parse(controller_path.read_text(encoding="utf-8"), filename=str(controller_path))
    forbidden_names = {"GripperSlotComponent", "apply_gripper_slot_gizmo_world_xform"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "lambdasim.components.gripper_slot"
            for alias in node.names:
                assert alias.name not in forbidden_names
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "gripper_slot" not in alias.name

    assert ComponentEditorAdapter is not None
    assert ComponentGizmoTarget is not None
    assert ComponentGroupSession is not None
    assert GripperSlotEditorAdapter is not None
    assert GripperSlotGizmoTarget is not None
    assert callable(register_component_editor_adapter)
    assert callable(get_component_editor_adapter)
    assert callable(list_component_editor_adapters)
    assert callable(build_fallback_component_session)
    assert callable(guide_bounds_from_records)


def test_generic_component_gizmo_target_protocol_and_stale_pick_safety() -> None:
    @ls.component(type_id="test_101_1.display_guide", allowed_targets=("entity", "node"))
    class _DisplayGuideComponent(Component):
        def clone(self) -> "_DisplayGuideComponent":
            return _DisplayGuideComponent()

        def on_serialization(self) -> dict[str, object]:
            return {}

        @classmethod
        def on_deserialization(cls, payload: dict[str, object]) -> "_DisplayGuideComponent":
            del payload
            return cls()

    @ls.component(type_id="test_101_1.translate_anchor", allowed_targets=("entity", "node"))
    class _TranslateAnchorComponent(Component):
        def __init__(self, offset: ek.vec3 | None = None) -> None:
            super().__init__()
            self._offset = ek.vec3(0.0, 0.0, 0.0) if offset is None else offset

        @property
        def offset(self) -> ek.vec3:
            return self._offset

        def set_offset(self, offset: ek.vec3) -> None:
            self._offset = offset
            self._notify_changed()

        def clone(self) -> "_TranslateAnchorComponent":
            return _TranslateAnchorComponent(self._offset)

        def on_serialization(self) -> dict[str, object]:
            return {
                "offset": [
                    float(self._offset[0]),
                    float(self._offset[1]),
                    float(self._offset[2]),
                ],
            }

        @classmethod
        def on_deserialization(cls, payload: dict[str, object]) -> "_TranslateAnchorComponent":
            raw = payload["offset"]
            return cls(ek.vec3(float(raw[0]), float(raw[1]), float(raw[2])))

    class _DisplayGuideAdapter:
        component_type = _DisplayGuideComponent
        display_name = "DisplayGuide"

        def add_reason(self, scene, entity, xform_node_id) -> str | None:
            del scene, entity, xform_node_id
            return None

        def create_component(self, scene, entity, xform_node_id) -> _DisplayGuideComponent:
            del scene, entity, xform_node_id
            return _DisplayGuideComponent()

        def create_session(self, component, *, group_name, on_remove) -> ComponentGroupSession:
            return build_fallback_component_session(
                component,
                group_name=group_name,
                on_remove=on_remove,
            )

        def build_guides(self, component, *, active_token: object = None) -> tuple[GuideDrawRecord, ...]:
            del active_token
            parent = component.resolve_world_xform()
            p0 = ek.math.transform_point(parent, ek.vec3(1.0, 2.0, 3.0))
            p1 = ek.math.transform_point(parent, ek.vec3(1.0, 2.0, 4.0))
            return (
                GuideDrawRecord(
                    entity=component.entity,
                    xform_node_id=component.xform_node_id,
                    component=component,
                    guide=PolyLineGuide(
                        name="display/ray",
                        points=((1.0, 2.0, 3.0), (1.0, 2.0, 4.0)),
                        edges=((0, 1),),
                    ),
                    world_points=(
                        (float(p0[0]), float(p0[1]), float(p0[2])),
                        (float(p1[0]), float(p1[1]), float(p1[2])),
                    ),
                ),
            )

        def create_gizmo_target(self, pick: GuidePickResult) -> None:
            del pick
            return None

    class _TranslateAnchorTarget:
        def __init__(self, comp: _TranslateAnchorComponent) -> None:
            self._comp = comp
            self._drag_parent: tuple[float, ...] | None = None
            self._drag_revision: int | None = None

        @property
        def component(self) -> _TranslateAnchorComponent:
            return self._comp

        @property
        def highlight_token(self) -> str:
            return "anchor"

        @property
        def gizmo_mode(self) -> GizmoMode:
            return "translate"

        @property
        def gizmo_space(self) -> GizmoSpace:
            return "world"

        @property
        def gizmo_size_world(self) -> float | None:
            return 0.08

        def sync(self, scene, selection, *, dragging: bool) -> bool:
            del dragging
            return (
                self._comp.scene is scene
                and selection is not None
                and selection.entity is self._comp.entity
                and selection.xform_node_id == self._comp.xform_node_id
            )

        def gizmo_world_xform(self) -> ek.mat44:
            parent = self._comp.resolve_world_xform()
            world_pos = ek.math.transform_point(parent, self._comp.offset)
            return ek.math.transform_from_euler(world_pos, ek.vec3(0.0, 0.0, 0.0))

        def begin_drag(self) -> None:
            rows = self._comp.resolve_world_xform().to_list()
            self._drag_parent = tuple(float(v) for row in rows for v in row)
            self._drag_revision = self._comp.revision

        def apply_drag(self, world_xform: ek.mat44, *, operation: str) -> bool:
            if operation != "translate":
                raise RuntimeError("translate anchor rejects rotation")
            rows = self._comp.resolve_world_xform().to_list()
            parent_now = tuple(float(v) for row in rows for v in row)
            if self._drag_parent is not None and parent_now != self._drag_parent:
                raise RuntimeError("anchor parent drifted during drag")
            if self._drag_revision is not None and self._comp.revision != self._drag_revision:
                raise RuntimeError("anchor revision drifted during drag")
            parent = self._comp.resolve_world_xform()
            world_pos = ek.vec3(
                float(world_xform[0, 3]),
                float(world_xform[1, 3]),
                float(world_xform[2, 3]),
            )
            local_pos = ek.math.transform_point(ek.math.inverse(parent), world_pos)
            self._comp.set_offset(local_pos)
            self._drag_revision = self._comp.revision
            return True

        def end_drag(self) -> None:
            self._drag_parent = None
            self._drag_revision = None

    class _TranslateAnchorAdapter:
        component_type = _TranslateAnchorComponent
        display_name = "TranslateAnchor"

        def add_reason(self, scene, entity, xform_node_id) -> str | None:
            del scene, entity, xform_node_id
            return None

        def create_component(self, scene, entity, xform_node_id) -> _TranslateAnchorComponent:
            del scene, entity, xform_node_id
            return _TranslateAnchorComponent()

        def create_session(self, component, *, group_name, on_remove) -> ComponentGroupSession:
            return build_fallback_component_session(
                component,
                group_name=group_name,
                on_remove=on_remove,
            )

        def build_guides(self, component, *, active_token: object = None) -> tuple[GuideDrawRecord, ...]:
            parent = component.resolve_world_xform()
            p0 = ek.math.transform_point(parent, component.offset)
            p1 = ek.math.transform_point(parent, component.offset + ek.vec3(0.0, 0.0, 0.2))
            return (
                GuideDrawRecord(
                    entity=component.entity,
                    xform_node_id=component.xform_node_id,
                    component=component,
                    guide=PolyLineGuide(
                        name=f"anchor/{component.revision}",
                        points=((0.0, 0.0, 0.0), (0.0, 0.0, 0.2)),
                        edges=((0, 1),),
                    ),
                    world_points=(
                        (float(p0[0]), float(p0[1]), float(p0[2])),
                        (float(p1[0]), float(p1[1]), float(p1[2])),
                    ),
                    selected=(active_token == "anchor"),
                ),
            )

        def create_gizmo_target(self, pick: GuidePickResult) -> _TranslateAnchorTarget:
            if pick.guide_name != f"anchor/{pick.component.revision}":
                raise RuntimeError("stale anchor guide pick")
            return _TranslateAnchorTarget(pick.component)  # type: ignore[arg-type]

    register_component_editor_adapter(_DisplayGuideAdapter())
    register_component_editor_adapter(_TranslateAnchorAdapter())
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        display_comp = _DisplayGuideComponent()
        anchor_comp = _TranslateAnchorComponent(ek.vec3(0.2, 0.1, 0.3))
        box.add_component(display_comp, xform_node_id=0)
        box.add_component(anchor_comp, xform_node_id=0)

        app = lev07.create_application(scene, argv=["test_generic_gizmo_target"])
        try:
            controller = app.main_window.controller

            # 1. Display-only Guide (create_gizmo_target -> None): focuses node without sub-Gizmo,
            #    and F-key frames the Guide AABB center (1.0, 2.0, 3.5).
            display_pick = GuidePickResult(box, 0, display_comp, "display/ray")
            focused = controller.on_guide_pick(display_pick)
            assert focused.entity is box and focused.xform_node_id == 0
            assert controller.focused_guide_component is display_comp
            assert controller.component_gizmo_target is None
            assert controller.component_gizmo.visible is False
            assert controller.selected_object_gizmo.visible is True
            assert controller.frame_selection() is True
            cam_target = controller.viewport.camera.target
            assert isclose(cam_target[0], 1.0, abs_tol=1e-4)
            assert isclose(cam_target[1], 2.0, abs_tol=1e-4)
            assert isclose(cam_target[2], 3.5, abs_tol=1e-4)

            # 2. Translate-only target configures shared component_gizmo dynamically.
            anchor_pick = GuidePickResult(box, 0, anchor_comp, f"anchor/{anchor_comp.revision}")
            controller.on_guide_pick(anchor_pick)
            assert controller.focused_guide_component is anchor_comp
            assert isinstance(controller.component_gizmo_target, _TranslateAnchorTarget)
            assert controller.component_gizmo.visible is True
            assert controller.component_gizmo.mode == "translate"
            assert controller.component_gizmo.space == "world"
            assert isclose(controller.component_gizmo.size_world or 0.0, 0.08, abs_tol=1e-6)
            assert controller.selected_object_gizmo.visible is False

            # Highlight token flows to adapter.build_guides().
            anchor_records = [
                r for r in controller.guide_records() if r.component is anchor_comp
            ]
            assert len(anchor_records) == 1
            assert anchor_records[0].selected is True

            # Stale GuidePickResult fails fast without disturbing active selection or Gizmo target.
            stale_pick = GuidePickResult(box, 0, anchor_comp, "anchor/9999")
            with pytest.raises(RuntimeError, match="stale"):
                controller.on_guide_pick(stale_pick)
            assert controller.focused_guide_component is anchor_comp
            assert isinstance(controller.component_gizmo_target, _TranslateAnchorTarget)
            assert controller.component_gizmo.visible is True

            # Translate drag writes updated offset back to AnchorComponent.
            gizmo = controller.component_gizmo
            gizmo.begin_drag("x")
            controller.on_gizmo_drag_started()
            moved = ek.math.transform_from_euler(ek.vec3(0.45, 0.1, 0.3), ek.vec3(0.0, 0.0, 0.0))
            gizmo.set_world_xform(_mat44_to_tuple(moved))
            gizmo.notify_change()
            gizmo.end_drag()
            controller.on_gizmo_drag_ended()
            assert isclose(float(anchor_comp.offset[0]), 0.45, abs_tol=1e-5)

            # Parent drift during drag raises RuntimeError and cleans up target + restores object Gizmo.
            gizmo.begin_drag("x")
            controller.on_gizmo_drag_started()
            box.set_world_xform(
                ek.math.transform_from_euler(ek.vec3(3.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)),
            )
            gizmo.set_world_xform(
                _mat44_to_tuple(
                    ek.math.transform_from_euler(ek.vec3(0.6, 0.1, 0.3), ek.vec3(0.0, 0.0, 0.0)),
                ),
            )
            with pytest.raises(RuntimeError, match="drifted"):
                gizmo.notify_change()
            assert controller.component_gizmo_target is None
            assert controller.focused_guide_component is None
            assert controller.component_gizmo.visible is False
            assert controller.selected_object_gizmo.visible is True

            # Removing display_comp while focused clears focused_guide_component cleanly.
            controller.on_guide_pick(display_pick)
            assert controller.focused_guide_component is display_comp
            scene.remove_component(display_comp)
            assert controller.focused_guide_component is None
        finally:
            app.main_window.close()
    finally:
        scene.close()
        _component_adapter_mod._ADAPTERS_BY_TYPE.pop(_DisplayGuideComponent, None)
        _component_adapter_mod._ADAPTERS_BY_TYPE.pop(_TranslateAnchorComponent, None)
        _component_registry_mod._COMPONENTS_BY_ID.pop("test_101_1.display_guide", None)
        _component_registry_mod._COMPONENTS_BY_ID.pop("test_101_1.translate_anchor", None)
        _component_registry_mod._COMPONENTS_BY_TYPE.pop(_DisplayGuideComponent, None)
        _component_registry_mod._COMPONENTS_BY_TYPE.pop(_TranslateAnchorComponent, None)


def test_frame_selection_three_tier_guide_and_empty_xform_bounds(tmp_path: Path) -> None:
    # Build a USD asset with one Mesh node at origin and two meshless XformNodes far away.
    usd_path = tmp_path / "mesh_and_empty_nodes.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, "/Root/MeshNode")
    mesh.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])

    empty_guide = UsdGeom.Camera.Define(stage, "/Root/CamWithGuide")
    empty_guide.AddTranslateOp().Set(Gf.Vec3d(5.0, 6.0, 7.0))

    empty_plain = UsdGeom.Camera.Define(stage, "/Root/CamPlain")
    empty_plain.AddTranslateOp().Set(Gf.Vec3d(-5.0, -6.0, -7.0))
    stage.GetRootLayer().Save()

    scene = ls.Scene()
    try:
        entity = scene.add_visual(usd_path, name="rig")
        domain = entity.geo_domain
        node_ids = {node.path: index for index, node in enumerate(domain.xform_nodes)}
        guide_node_id = node_ids["/Root/CamWithGuide"]
        plain_node_id = node_ids["/Root/CamPlain"]
        mesh_node_id = node_ids["/Root/MeshNode"]
        assert entity.world_bounds_for_node(guide_node_id) is None
        assert entity.world_bounds_for_node(plain_node_id) is None

        comp = GripperSlotComponent(
            [
                GripperSlot(
                    center=ek.vec3(0.0, 0.0, 0.0),
                    forward=ek.vec3(0.0, 0.0, 1.0),
                    span_axis=ek.vec3(1.0, 0.0, 0.0),
                    up_range=0.2,
                ),
            ],
        )
        entity.add_component(comp, xform_node_id=guide_node_id)

        app = lev07.create_application(scene, argv=["test_frame_three_tier"])
        try:
            controller = app.main_window.controller

            # Priority 2: Mesh node without Guide pick frames Mesh bounds near (0.5, 0.5, 0.0).
            mesh_sel = controller.outliner.selection_for_entity(entity, xform_node_id=mesh_node_id)
            controller.on_prim_selected(mesh_sel)
            assert controller.frame_selection() is True
            mesh_target = controller.viewport.camera.target
            assert isclose(mesh_target[0], 0.5, abs_tol=1e-4)
            assert isclose(mesh_target[1], 0.5, abs_tol=1e-4)
            assert isclose(mesh_target[2], 0.0, abs_tol=1e-4)

            # Priority 3: Pure meshless XformNode carrying a Guide frames the node's Guide AABB near (5, 6, 7).
            empty_guide_sel = controller.outliner.selection_for_entity(
                entity,
                xform_node_id=guide_node_id,
            )
            controller.on_prim_selected(empty_guide_sel)
            assert controller.focused_guide_component is None
            assert controller.frame_selection() is True
            guide_target = controller.viewport.camera.target
            assert isclose(guide_target[0], 5.0, abs_tol=0.1)
            assert isclose(guide_target[1], 6.0, abs_tol=0.1)
            assert isclose(guide_target[2], 7.0, abs_tol=0.1)

            # Priority 1: Picking the Guide explicitly also frames its Guide AABB even when moved.
            pick = GuidePickResult(
                entity=entity,
                xform_node_id=guide_node_id,
                component=comp,
                guide_name=f"gripper_slots/{comp.revision}/0/surface",
            )
            controller.on_guide_pick(pick)
            assert controller.focused_guide_component is comp
            expected_bounds = guide_bounds_from_records(
                tuple(r for r in controller.guide_records() if r.component is comp),
            )
            assert expected_bounds is not None
            assert controller.frame_selection() is True
            picked_target = controller.viewport.camera.target
            for axis in range(3):
                mid = 0.5 * (float(expected_bounds.min[axis]) + float(expected_bounds.max[axis]))
                assert isclose(picked_target[axis], mid, abs_tol=1e-4)

            # Empty meshless XformNode without any Guide returns False.
            empty_plain_sel = controller.outliner.selection_for_entity(
                entity,
                xform_node_id=plain_node_id,
            )
            controller.on_prim_selected(empty_plain_sel)
            assert controller.frame_selection() is False
        finally:
            app.main_window.close()
    finally:
        scene.close()
