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

"""L2/L3 editor tests for CameraSensorComponent adapter, Guides, RT Gizmo, and View -> Camera."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from math import isclose
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
import pytest

import lambda_engine as lev07
from lambda_engine.editor.guide import GuidePickResult
from lambda_engine.editor.viewport_render_task import ViewportViewSource
import lambdasim as ls
from lambdasim.components import CameraSensorComponent

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"


@pytest.fixture(autouse=True)
def _clean_v07_singletons() -> Iterator[None]:
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


def _find_editor(controller, suffix: str):
    return next(
        editor
        for editor in controller.parameter_panel.editors
        if editor.parameter.name.endswith(suffix)
    )


def _mat44_to_tuple(mat: ek.mat44):
    rows = mat.to_list()
    return tuple(float(rows[r][c]) for r in range(4) for c in range(4))


def _tuple_to_mat44(values) -> ek.mat44:
    return ek.mat44([[values[r * 4 + c] for c in range(4)] for r in range(4)])


def test_camera_sensor_add_component_three_tiers_panel_and_fov_focal_sync() -> None:
    with ExitStack() as stack:
        scene = ls.Scene()
        stack.callback(scene.close)
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        assert box._owned_geo_domain is None
        app = lev07.create_application(scene, argv=["test_cam_panel"])
        stack.callback(app.main_window.close)
        controller = app.main_window.controller
        binding = controller.parameter_binding

        scene_sel = controller.outliner.selection_for_scene()
        entity_sel = controller.outliner.selection_for_entity(box)
        node_sel = controller.outliner.selection_for_entity(box, xform_node_id=0)

        # CameraSensorComponent is addable across /root, Entity root, and internal node (allow_multiple=True).
        assert binding.component_add_reason("lambdasim.camera_sensor", scene_sel) is None
        assert binding.component_add_reason("lambdasim.camera_sensor", entity_sel) is None
        assert binding.component_add_reason("lambdasim.camera_sensor", node_sel) is None

        controller.on_prim_selected(scene_sel)
        cam1 = binding.add_component("lambdasim.camera_sensor", scene_sel)
        cam2 = binding.add_component("lambdasim.camera_sensor", scene_sel)
        assert isinstance(cam1, CameraSensorComponent)
        assert isinstance(cam2, CameraSensorComponent)
        assert binding.component_add_reason("lambdasim.camera_sensor", scene_sel) is None
        assert [g.label for g in controller.parameter_panel.groups] == [
            "CameraSensor #1",
            "CameraSensor #2",
        ]

        # Edit fields on cam1 (component_0) and verify FOV <-> Focal Length exclusivity & sync.
        mode_ed = _find_editor(controller, "component_0.adjustment_mode")
        fov_ed = _find_editor(controller, "component_0.fov_y")
        focal_ed = _find_editor(controller, "component_0.focal_length")
        depth_ed = _find_editor(controller, "component_0.enable_depth")
        width_ed = _find_editor(controller, "component_0.width")
        name_ed = _find_editor(controller, "component_0.name")

        assert mode_ed.value == "fov"
        assert fov_ed.parameter.editable is True
        assert focal_ed.parameter.editable is False

        with pytest.raises(PermissionError, match="not editable"):
            focal_ed.commit_user_value(35.0)
        with pytest.raises(PermissionError, match="Focal Length is read-only"):
            binding.commit(scene_sel, focal_ed.parameter, 35.0)

        fov_ed.commit_user_value(90.0)
        assert isclose(cam1.fov_y, 90.0, abs_tol=1e-5)
        assert isclose(focal_ed.value, 12.0, abs_tol=1e-4)

        mode_ed.commit_user_value("focal_length")
        assert fov_ed.parameter.editable is False
        assert focal_ed.parameter.editable is True
        with pytest.raises(PermissionError, match="not editable"):
            fov_ed.commit_user_value(45.0)
        with pytest.raises(PermissionError, match="FOV is read-only"):
            binding.commit(scene_sel, fov_ed.parameter, 45.0)

        focal_ed.commit_user_value(24.0)
        assert isclose(cam1.focal_length_mm(), 24.0, abs_tol=1e-4)
        assert isclose(fov_ed.value, 53.130102, abs_tol=1e-3)

        name_ed.commit_user_value("overhead_rgbd")
        depth_ed.commit_user_value(True)
        width_ed.commit_user_value(1280)
        assert cam1.name == "overhead_rgbd"
        assert cam1.enable_depth is True
        assert cam1.width == 1280
        assert box._owned_geo_domain is None

        # Remove cam2 cleanly.
        binding.remove_component(cam2)
        assert scene.get_components(entity=None, component_type=CameraSensorComponent) == (cam1,)


def test_camera_sensor_global_guide_fov_width_rt_gizmo_drag_frame_and_esc() -> None:
    with ExitStack() as stack:
        scene = ls.Scene()
        stack.callback(scene.close)
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        other = scene.add_visual(_LX_RAW_USDA, name="other")
        other.set_world_xform(
            ek.math.transform_from_euler(ek.vec3(3.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)),
        )
        cam = scene.add_component(
            CameraSensorComponent(
                name="fixed_cam",
                local_position=(0.0, -2.0, 1.0),
                fov_y=45.0,
                width=640,
                height=480,
            ),
        )
        app = lev07.create_application(scene, argv=["test_cam_guide_gizmo"])
        stack.callback(app.main_window.close)
        controller = app.main_window.controller

        # Always-visible Guide appears even when another entity or nothing is selected.
        assert len(controller.guide_records()) == 1
        controller.on_prim_selected(controller.outliner.selection_for_entity(other))
        records_narrow = controller.guide_records()
        assert len(records_narrow) == 1
        assert records_narrow[0].component is cam
        narrow_span_x = abs(records_narrow[0].world_points[2][0] - records_narrow[0].world_points[1][0])

        # Widening FOV visibly widens the frustum Guide base.
        cam.set_fov_y(90.0)
        records_wide = controller.guide_records()
        wide_span_x = abs(records_wide[0].world_points[2][0] - records_wide[0].world_points[1][0])
        assert wide_span_x > narrow_span_x * 1.5

        # Clicking the camera frustum focuses /root and activates the local RT sub-Gizmo.
        pick = GuidePickResult(
            entity=None,
            xform_node_id=None,
            component=cam,
            guide_name=records_wide[0].guide.name,
        )
        focused = controller.on_guide_pick(pick)
        assert focused == controller.outliner.selection_for_scene()
        assert controller.component_gizmo.visible is True
        assert controller.component_gizmo.mode == "rt"
        assert controller.component_gizmo.space == "local"
        assert controller.selected_object_gizmo.visible is False

        # Translate drag on component_gizmo updates local_position; rotate drag updates local_rotation.
        gizmo = controller.component_gizmo
        gizmo.begin_drag("x")
        controller.on_gizmo_drag_started()
        moved = ek.math.transform_from_euler(ek.vec3(0.5, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)) @ _tuple_to_mat44(
            gizmo.world_xform,
        )
        gizmo.set_world_xform(_mat44_to_tuple(moved))
        gizmo.notify_change()
        gizmo.end_drag()
        controller.on_gizmo_drag_ended()
        assert isclose(float(cam.local_position[0]), 0.5, abs_tol=1e-5)
        assert isclose(float(cam.local_position[1]), -2.0, abs_tol=1e-5)

        gizmo.begin_drag("ry")
        controller.on_gizmo_drag_started()
        rotated = _tuple_to_mat44(gizmo.world_xform) @ ek.math.transform_from_euler(
            ek.vec3(0.0, 0.0, 0.0),
            ek.vec3(0.0, 25.0, 0.0),
        )
        gizmo.set_world_xform(_mat44_to_tuple(rotated))
        gizmo.notify_change()
        gizmo.end_drag()
        controller.on_gizmo_drag_ended()
        assert isclose(float(cam.local_rotation[1]), 25.0, abs_tol=1e-3)

        # F-key frames the focused camera frustum near (0.5, -2.0, 1.0).
        assert controller.frame_selection(viewport_aspect=1.0) is True
        target = controller.viewport.camera.target
        assert isclose(target[0], 0.5, abs_tol=0.25)
        assert isclose(target[1], -2.0, abs_tol=0.25)
        assert isclose(target[2], 1.0, abs_tol=0.25)

        # Esc exits camera sub-Gizmo while keeping /root selected with object Gizmo hidden.
        controller.reset_gizmo_focus()
        assert controller.component_gizmo_target is None
        assert controller.component_gizmo.visible is False
        assert controller.selected_object_gizmo.visible is False
        assert box._owned_geo_domain is None


def test_camera_sensor_view_source_self_hide_live_sync_and_removal_fallback() -> None:
    with ExitStack() as stack:
        scene = ls.Scene()
        stack.callback(scene.close)
        scene.add_visual(_LX_RAW_USDA, name="box")
        cam_a = scene.add_component(
            CameraSensorComponent(name="cam_a", local_position=(0.0, 0.0, 2.5), fov_y=55.0),
        )
        cam_b = scene.add_component(
            CameraSensorComponent(name="cam_b", local_position=(2.0, 0.0, 2.5), fov_y=65.0),
        )
        app = lev07.create_application(scene, argv=["test_cam_view_source"])
        stack.callback(app.main_window.close)
        controller = app.main_window.controller
        viewport_widget = app.main_window.viewport_widget
        task = lev07.ViewportManager.get_instance().get_viewport("viewport").task

        path_a = scene.viewport_camera_path_for(cam_a)
        path_b = scene.viewport_camera_path_for(cam_b)
        assert path_a == "/root/cam_a"
        assert path_b == "/root/cam_b"

        # Switch viewport to cam_a: self-frustum is excluded while cam_b frustum remains visible.
        task.set_view_source(ViewportViewSource.scene_camera(path_a, "cam_a"))
        assert viewport_widget._active_scene_camera_path() == path_a
        visible_in_a = controller.guide_records(exclude_camera_path=viewport_widget._active_scene_camera_path())
        assert [rec.component for rec in visible_in_a] == [cam_b]
        assert isclose(task.active_camera.fov_y_degrees, 55.0, abs_tol=1e-5)

        # Editing cam_a updates active_camera immediately on prepare_frame().
        cam_a.set_fov_y(75.0)
        task.prepare_frame(1)
        assert isclose(task.active_camera.fov_y_degrees, 75.0, abs_tol=1e-5)

        # Disabling active cam_a triggers layout fallback to Free view without raising.
        cam_a.set_enabled(False)
        assert task.view_source == ViewportViewSource.free()

        # Switch to cam_b and remove it -> also falls back cleanly to Free view.
        task.set_view_source(ViewportViewSource.scene_camera(path_b, "cam_b"))
        assert task.view_source.kind == "scene_camera"
        scene.remove_component(cam_b)
        assert task.view_source == ViewportViewSource.free()
