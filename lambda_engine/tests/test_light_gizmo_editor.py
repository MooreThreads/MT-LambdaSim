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

"""L2/L6 offscreen tests for Design 104: v0.7 Light Gizmo, Outliner /root/lights, Create menu, and panel."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from math import isclose
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
import pytest

import lambda_engine as lev07
from lambda_engine.editor import (
    LightGizmoControllerV07,
    LightMenuController,
    SceneViewport,
    SceneViewportController,
    create_default_light,
)
from lambda_engine.editor.light_gizmo import (
    LIGHT_KIND_LABELS,
    apply_light_world_xform,
    light_bounds,
    light_gizmo_mode,
    light_world_xform,
    scene_light_entities,
    scene_light_for_entity,
)
from lambda_engine.editor.light_menu import (
    CREATE_LIGHT_SUBMENU_ID,
    CREATE_MENU_ID,
    light_action_id,
)
from lambdasim import (
    DirectionalLight,
    DiskLight,
    DomeLight,
    PointLight,
    RectLight,
    Scene,
    SphereLight,
)


@pytest.fixture(autouse=True)
def _clean_v07_singletons() -> Iterator[None]:
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


def _editor_by_name(panel, name: str):
    return next(editor for editor in panel.editors if editor.parameter.name == name)


def test_outliner_lights_branch_context_menu_and_create_menu() -> None:
    scene = Scene(num_envs=1)
    scene.add_plane("ground", width=8.0, length=8.0, physics=False)
    app = lev07.create_application(scene, argv=["test_104_lights"])
    try:
        layout = app.main_window.editor_layout
        outliner = layout.outliner
        outliner_widget = layout.outliner_widget

        snapshot = outliner.snapshot()
        assert snapshot.node("scene:root").children == ("category:geometry", "category:lights")
        lights_cat = snapshot.node("category:lights")
        assert lights_cat.name == "Lights"
        assert lights_cat.canonical_path == "/root/lights"
        assert lights_cat.children == ()

        lights_index = outliner_widget.model.index_for_key("category:lights")
        assert outliner_widget.tree.isExpanded(lights_index)
        ctx_menu = outliner_widget.build_context_menu(lights_index)
        assert ctx_menu is not None
        submenus = [action.menu() for action in ctx_menu.actions() if action.menu() is not None]
        assert len(submenus) == 1
        assert submenus[0].title() == "Add Light"
        add_actions = submenus[0].actions()
        assert len(add_actions) == 6
        assert all(action.isEnabled() for action in add_actions)
        ctx_menu.deleteLater()

        # Verify TopMenuBar Create -> Light submenu registers all 6 lights and creates them.
        menu_bar = app.system_module.top_menu_bar
        menu_snapshot = menu_bar.snapshot()
        assert menu_snapshot.find_menu(CREATE_MENU_ID).title == "Create"
        assert menu_snapshot.find_menu(CREATE_LIGHT_SUBMENU_ID).title == "Light"

        created_entities = []
        for kind, _ in LIGHT_KIND_LABELS:
            action_id = light_action_id(kind)
            assert menu_snapshot.find_item(action_id).action_node.enabled is True  # type: ignore[union-attr]
            entity = menu_bar.dispatch(action_id)
            assert entity is not None
            created_entities.append(entity)

        assert len(scene.lights) == 6
        assert len(scene_light_entities(scene)) == 6

        updated_snapshot = outliner.snapshot()
        geom_children = updated_snapshot.node("category:geometry").children
        light_children = updated_snapshot.node("category:lights").children
        assert len(geom_children) == 1
        assert len(light_children) == 6
        for child_key in light_children:
            node = updated_snapshot.node(child_key)
            assert node.kind == "light"
            assert node.path.startswith("/root/lights/")

        # Ctrl+D duplicates the selected light via Scene.add_light (preserves 1:1 mapping).
        rect_entity = created_entities[0]
        rect_sel = outliner.selection_for_entity(rect_entity)
        outliner_widget.focus_selection(rect_sel)
        assert app.main_window.controller.selected_prim == rect_sel
        app.main_window._duplicate_selected_entity()
        assert len(scene.lights) == 7
        assert len(scene_light_entities(scene)) == 7
        selected_after = app.main_window.controller.selected_prim
        assert selected_after is not None
        assert selected_after.node_kind == "light"
        assert selected_after.entity is not rect_entity

        # QtViewportWidget selection highlight skips light entities cleanly.
        assert app.main_window.viewport_widget._selection_highlight_target() == (None, ())
    finally:
        app.main_window.close()
        scene.close()


def test_six_light_parameter_panel_editing_and_finalized_policy() -> None:
    scene = Scene(num_envs=1)
    mesh_entity = scene.add_box("box", pos=(0.0, 0.0, 0.5), half_extents=(0.5, 0.5, 0.5), physics=False)
    rect_ent = scene.add_light(create_default_light("rect"), name="rect_l")
    sphere_ent = scene.add_light(create_default_light("sphere"), name="sphere_l")
    disk_ent = scene.add_light(create_default_light("disk"), name="disk_l")
    point_ent = scene.add_light(create_default_light("point"), name="point_l")
    dir_ent = scene.add_light(create_default_light("directional"), name="dir_l")
    dome_ent = scene.add_light(create_default_light("dome"), name="dome_l")

    app = lev07.create_application(scene, argv=["test_104_params"])
    try:
        layout = app.main_window.editor_layout
        controller = layout.controller
        panel = layout.parameter_panel
        outliner = layout.outliner

        # 1. RectLight edit
        rect_sel = outliner.selection_for_entity(rect_ent)
        controller.on_prim_selected(rect_sel)
        assert controller.selected_object_gizmo.visible is True
        assert controller.selected_object_gizmo.mode == "rt"
        _editor_by_name(panel, "light.intensity").commit_user_value(25.0)
        _editor_by_name(panel, "light.width").commit_user_value(3.0)
        _editor_by_name(panel, "light.height").commit_user_value(2.0)
        _editor_by_name(panel, "light.enable").commit_user_value(False)
        rect_light = scene_light_for_entity(scene, rect_ent)[1]  # type: ignore[index]
        assert isclose(rect_light.intensity, 25.0)
        assert rect_light.size == (3.0, 2.0)
        assert rect_light.enable is False
        assert layout.viewport._pending_scene_change_kind == "light"

        # 2. SphereLight edit -> gizmo switches to translate
        sphere_sel = outliner.selection_for_entity(sphere_ent)
        controller.on_prim_selected(sphere_sel)
        assert controller.selected_object_gizmo.visible is True
        assert controller.selected_object_gizmo.mode == "translate"
        _editor_by_name(panel, "light.radius").commit_user_value(0.85)
        assert isclose(scene_light_for_entity(scene, sphere_ent)[1].radius, 0.85)  # type: ignore[index]

        # 3. DiskLight edit -> gizmo switches to rt
        disk_sel = outliner.selection_for_entity(disk_ent)
        controller.on_prim_selected(disk_sel)
        assert controller.selected_object_gizmo.visible is True
        assert controller.selected_object_gizmo.mode == "rt"
        _editor_by_name(panel, "light.radius").commit_user_value(1.2)
        assert isclose(scene_light_for_entity(scene, disk_ent)[1].radius, 1.2)  # type: ignore[index]

        # 4. PointLight edit -> gizmo switches to translate
        point_sel = outliner.selection_for_entity(point_ent)
        controller.on_prim_selected(point_sel)
        assert controller.selected_object_gizmo.visible is True
        assert controller.selected_object_gizmo.mode == "translate"
        _editor_by_name(panel, "light.pos").commit_user_value((1.0, 2.0, 3.0))
        assert scene_light_for_entity(scene, point_ent)[1].pos == (1.0, 2.0, 3.0)  # type: ignore[index]

        # 5. DirectionalLight edit -> gizmo switches to rotate
        dir_sel = outliner.selection_for_entity(dir_ent)
        controller.on_prim_selected(dir_sel)
        assert controller.selected_object_gizmo.visible is True
        assert controller.selected_object_gizmo.mode == "rotate"
        _editor_by_name(panel, "light.angle").commit_user_value(4.5)
        assert isclose(scene_light_for_entity(scene, dir_ent)[1].angle, 4.5)  # type: ignore[index]

        # 6. DomeLight edit -> no RT gizmo, supports texture/pole_axis/rotation
        dome_sel = outliner.selection_for_entity(dome_ent)
        controller.on_prim_selected(dome_sel)
        assert controller.selected_object_gizmo.visible is False
        _editor_by_name(panel, "light.pole_axis").commit_user_value("Z")
        _editor_by_name(panel, "light.texture").commit_user_value("/tmp/sky.hdr")
        _editor_by_name(panel, "light.rotation").commit_user_value((0.0, 0.0, 90.0))
        dome_light = scene_light_for_entity(scene, dome_ent)[1]  # type: ignore[index]
        assert dome_light.pole_axis == "Z"
        assert dome_light.texture == "/tmp/sky.hdr"
        assert isclose(dome_light.rotation[2], 0.70710678, abs_tol=1e-4)
        assert isclose(dome_light.rotation[3], 0.70710678, abs_tol=1e-4)

        # Selecting a mesh restores RT Gizmo mode to "rt".
        mesh_sel = outliner.selection_for_entity(mesh_entity)
        controller.on_prim_selected(mesh_sel)
        assert controller.selected_object_gizmo.mode == "rt"
        assert controller.selected_object_gizmo.visible is True

        # Finalize scene: forbid creating new lights, lock mesh transform, ALLOW editing lights & light gizmos!
        scene.finalize(device="cpu")
        controller.sync()
        assert layout.create_light("rect") is None
        assert app._light_menu_controller is not None
        app._light_menu_controller.sync_enabled()
        for kind, _ in LIGHT_KIND_LABELS:
            action = app.system_module.top_menu_bar.snapshot().find_item(light_action_id(kind)).action_node
            assert action is not None and action.enabled is False

        # Context menu Add Light actions are disabled after finalize.
        lights_index = layout.outliner_widget.model.index_for_key("category:lights")
        ctx_menu = layout.outliner_widget.build_context_menu(lights_index)
        assert ctx_menu is not None
        add_submenu = next(a.menu() for a in ctx_menu.actions() if a.menu() is not None)
        assert all(not a.isEnabled() for a in add_submenu.actions())
        ctx_menu.deleteLater()

        # Mesh gizmo stays hidden in finalized state.
        controller.on_prim_selected(mesh_sel)
        assert controller.selected_object_gizmo.visible is False

        # Light gizmo and parameter edits remain ACTIVE in finalized state!
        controller.on_prim_selected(rect_sel)
        assert controller.selected_object_gizmo.visible is True
        rev_before = scene.light_revision
        _editor_by_name(panel, "light.intensity").commit_user_value(42.0)
        assert scene.light_revision == rev_before + 1
        assert isclose(scene_light_for_entity(scene, rect_ent)[1].intensity, 42.0)  # type: ignore[index]

        # RT Gizmo drag on light works even in finalized state.
        next_xform = (
            1.0, 0.0, 0.0, 1.25,
            0.0, 1.0, 0.0, -0.75,
            0.0, 0.0, 1.0, 3.5,
            0.0, 0.0, 0.0, 1.0,
        )
        controller.selected_object_gizmo.set_world_xform(next_xform)
        controller.selected_object_gizmo.notify_change()
        moved_rect = scene_light_for_entity(scene, rect_ent)[1]  # type: ignore[index]
        assert tuple(round(v, 4) for v in moved_rect.center) == (1.25, -0.75, 3.5)
        assert layout.viewport._pending_scene_change_kind == "light"
    finally:
        app.main_window.close()
        scene.close()


def test_light_wireframe_picking_shape_handle_drags_framing_and_external_sync() -> None:
    scene = Scene(num_envs=1)
    rect_ent = scene.add_light(
        RectLight(center=(0.0, 0.0, 1.0), size=(2.0, 1.0), dir=(0.0, 0.0, -1.0), intensity=10.0),
        name="rect_key",
    )
    sphere_ent = scene.add_light(
        SphereLight(center=(3.0, 0.0, 1.0), radius=0.5, intensity=8.0),
        name="sphere_fill",
    )
    disk_ent = scene.add_light(
        DiskLight(center=(-3.0, 0.0, 1.0), radius=0.6, dir=(0.0, 0.0, -1.0), intensity=8.0),
        name="disk_rim",
    )
    scene.add_light(PointLight(pos=(0.0, 3.0, 1.0), intensity=5.0), name="point_accent")
    scene.add_light(DirectionalLight(dir=(0.0, 0.0, -1.0), intensity=2.0), name="sun")
    scene.add_light(DomeLight(intensity=1.0), name="sky")

    viewport = SceneViewport(scene)
    controller = SceneViewportController(viewport)
    try:
        viewport.camera.position = (0.0, -6.0, 2.5)
        viewport.camera.target = (0.0, 0.0, 1.0)
        viewport.camera.up = (0.0, 0.0, 1.0)
        viewport.camera_controller.sync_from_camera()

        # 5 spatial lights appear in gizmo_snapshot.light_records; DomeLight has no wireframe.
        gizmo_snap = viewport.gizmo_snapshot
        assert len(gizmo_snap.light_records) == 5
        assert {rec.light_id for rec in gizmo_snap.light_records} == {
            "rect_key",
            "sphere_fill",
            "disk_rim",
            "point_accent",
            "sun",
        }
        assert all(rec.handles == () for rec in gizmo_snap.light_records)

        # Pick RectLight wireframe by projecting a point on its rectangle edge.
        width, height = 800, 600
        edge_screen = viewport.camera_controller.project_world_to_screen((1.0, 0.0, 1.0), width, height)
        assert edge_screen is not None
        picked = controller.pick_light_at(edge_screen[0], edge_screen[1], width, height)
        assert picked is rect_ent

        sel = controller.on_light_pick(picked)
        assert sel.node_kind == "light"
        assert sel.entity is rect_ent

        # Selected RectLight exposes 4 shape handles.
        rect_record = next(rec for rec in viewport.gizmo_snapshot.light_records if rec.light_id == "rect_key")
        assert {h.handle_id for h in rect_record.handles} == {
            "width_minus",
            "width_plus",
            "height_minus",
            "height_plus",
        }

        # Drag width_plus handle outward along +X and verify RectLight width increases.
        wp_handle = next(h for h in rect_record.handles if h.handle_id == "width_plus")
        start_pt = viewport.camera_controller.project_world_to_screen(wp_handle.world_position, width, height)
        end_pt = viewport.camera_controller.project_world_to_screen((1.6, 0.0, 1.0), width, height)
        assert start_pt is not None and end_pt is not None
        assert viewport.update_gizmo_hover(start_pt[0], start_pt[1], width, height) == "width_plus"
        assert viewport.begin_gizmo_drag(start_pt[0], start_pt[1], width, height) is True
        assert viewport.gizmo_drag_active is True
        assert viewport.update_gizmo_drag(end_pt[0], end_pt[1], width, height) is True
        viewport.end_gizmo_drag()
        assert viewport.gizmo_drag_active is False
        updated_rect = scene_light_for_entity(scene, rect_ent)[1]  # type: ignore[index]
        assert updated_rect.size[0] > 2.8
        assert isclose(updated_rect.size[1], 1.0, abs_tol=1e-4)
        assert viewport._pending_scene_change_kind == "light"

        # Drag SphereLight radius_x_plus handle.
        controller.on_light_pick(sphere_ent)
        sphere_record = next(rec for rec in viewport.gizmo_snapshot.light_records if rec.light_id == "sphere_fill")
        assert len(sphere_record.handles) == 6
        sx_handle = next(h for h in sphere_record.handles if h.handle_id == "radius_x_plus")
        s_start = viewport.camera_controller.project_world_to_screen(sx_handle.world_position, width, height)
        s_end = viewport.camera_controller.project_world_to_screen((4.0, 0.0, 1.0), width, height)
        assert s_start is not None and s_end is not None
        assert viewport.begin_gizmo_drag(s_start[0], s_start[1], width, height) is True
        viewport.update_gizmo_drag(s_end[0], s_end[1], width, height)
        viewport.end_gizmo_drag()
        assert scene_light_for_entity(scene, sphere_ent)[1].radius > 0.85  # type: ignore[index]

        # Drag DiskLight radius_u_plus handle.
        controller.on_light_pick(disk_ent)
        disk_record = next(rec for rec in viewport.gizmo_snapshot.light_records if rec.light_id == "disk_rim")
        assert len(disk_record.handles) == 4
        du_handle = next(h for h in disk_record.handles if h.handle_id == "radius_u_plus")
        d_start = viewport.camera_controller.project_world_to_screen(du_handle.world_position, width, height)
        d_target = (du_handle.world_position[0] + 0.5, du_handle.world_position[1], du_handle.world_position[2])
        d_end = viewport.camera_controller.project_world_to_screen(d_target, width, height)
        assert d_start is not None and d_end is not None
        assert viewport.begin_gizmo_drag(d_start[0], d_start[1], width, height) is True
        viewport.update_gizmo_drag(d_end[0], d_end[1], width, height)
        viewport.end_gizmo_drag()
        assert scene_light_for_entity(scene, disk_ent)[1].radius > 0.9  # type: ignore[index]

        # F-key framing works on selected lights and light-only scenes.
        assert controller.frame_selection(viewport_aspect=width / height) is True
        viewport.frame_scene(viewport_aspect=width / height)

        # External scene.update_light() is picked up by controller.sync() -> panel & light change kind.
        disk_index, current_disk = scene_light_for_entity(scene, disk_ent)  # type: ignore[misc]
        viewport._rendered_scene_revision = viewport._source_revision
        viewport._mark_scene_changed("transform")
        viewport._rendered_scene_revision = viewport._source_revision
        scene.update_light(disk_index, DiskLight(center=current_disk.center, radius=1.75, dir=current_disk.dir, intensity=33.0))
        controller.sync()
        assert viewport._pending_scene_change_kind == "light"
        assert isclose(_editor_by_name(controller.parameter_panel, "light.intensity").parameter.value, 33.0)
        assert isclose(_editor_by_name(controller.parameter_panel, "light.radius").parameter.value, 1.75)
    finally:
        controller.close()
        viewport.close()
        scene.close()


def test_light_transform_roundtrip_and_zero_numpy_contract() -> None:
    rect = RectLight(center=(1.0, -2.0, 3.0), size=(2.0, 1.0), dir=(0.0, 1.0, 0.0), area_tangent=(1.0, 0.0, 0.0))
    mat = light_world_xform(rect)
    assert mat is not None
    updated = apply_light_world_xform(rect, mat)
    assert tuple(round(v, 5) for v in updated.center) == (1.0, -2.0, 3.0)
    assert tuple(round(v, 5) for v in updated.dir) == (0.0, 1.0, 0.0)
    assert tuple(round(v, 5) for v in updated.area_tangent) == (1.0, 0.0, 0.0)
    assert light_bounds(DomeLight()) is None
    assert light_gizmo_mode(DomeLight()) is None
    assert light_world_xform(DomeLight()) is None
    assert LightGizmoControllerV07 is not None
    assert LightMenuController is not None

    # Verify zero numpy imports in new 104 modules.
    editor_dir = Path(__file__).resolve().parents[2] / "lambda_engine" / "src" / "lambda_engine" / "editor"
    for filename in ("light_gizmo.py", "light_menu.py"):
        tree = ast.parse((editor_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "numpy" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "numpy"
