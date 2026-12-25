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

"""Headless core tests for SensorComponent base class and CameraSensorComponent (101.3)."""

from __future__ import annotations

from math import isclose
from pathlib import Path

import ektro as ek
import pytest

import lambdasim as ls
from lambdasim.components import (
    CameraSensorComponent,
    SensorComponent,
    get_component_type,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"


def test_sensor_component_base_validation_three_tier_pose_and_polymorphic_discovery() -> None:
    assert issubclass(CameraSensorComponent, SensorComponent)
    assert get_component_type("lambdasim.camera_sensor") is CameraSensorComponent

    # Invalid base fields fail fast.
    with pytest.raises(TypeError, match="name"):
        CameraSensorComponent(name=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="enabled"):
        CameraSensorComponent(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="update_rate_hz"):
        CameraSensorComponent(update_rate_hz=-1.0)
    with pytest.raises(ValueError, match="local_position"):
        CameraSensorComponent(local_position=(1.0, 2.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="local_rotation"):
        CameraSensorComponent(local_rotation=(float("nan"), 0.0, 0.0))

    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        box.set_world_xform(
            ek.math.transform_from_euler(ek.vec3(1.0, 2.0, 3.0), ek.vec3(0.0, 0.0, 90.0)),
        )

        # Mount across all three tiers: /root, Entity root, and internal XformNode.
        root_cam = scene.add_component(
            CameraSensorComponent(
                name="overhead",
                local_position=(0.5, -1.0, 2.0),
                local_rotation=(30.0, 0.0, 0.0),
            ),
        )
        entity_cam = box.add_component(
            CameraSensorComponent(
                name="chassis_cam",
                local_position=(0.2, 0.0, 0.1),
            ),
        )
        node_cam = box.add_component(
            CameraSensorComponent(
                name="wrist_cam",
                local_position=(0.0, 0.3, 0.0),
            ),
            xform_node_id=0,
        )

        # Polymorphic discovery via SensorComponent finds all three instances.
        found = scene.find_components(SensorComponent)
        assert found == (root_cam, entity_cam, node_cam)

        # Scene-root sensor world xform equals its local xform.
        root_world = root_cam.resolve_sensor_world_xform()
        assert isclose(float(root_world[0, 3]), 0.5, abs_tol=1e-5)
        assert isclose(float(root_world[1, 3]), -1.0, abs_tol=1e-5)
        assert isclose(float(root_world[2, 3]), 2.0, abs_tol=1e-5)

        # Entity-root sensor world xform composes parent rotation (+90 deg Z maps +X to +Y).
        ent_world = entity_cam.resolve_sensor_world_xform()
        assert isclose(float(ent_world[0, 3]), 1.0, abs_tol=1e-5)
        assert isclose(float(ent_world[1, 3]), 2.2, abs_tol=1e-5)
        assert isclose(float(ent_world[2, 3]), 3.1, abs_tol=1e-5)

        # Idempotent setters do not bump revision; actual mutations bump revision once.
        rev_before = root_cam.revision
        root_cam.set_name("overhead")
        root_cam.set_enabled(True)
        root_cam.set_local_position((0.5, -1.0, 2.0))
        assert root_cam.revision == rev_before
        root_cam.set_local_pose((0.6, -1.0, 2.0), (45.0, 0.0, 0.0))
        assert root_cam.revision == rev_before + 1
    finally:
        scene.close()


def test_camera_sensor_contract_optics_clone_zero_cow_and_usd_roundtrip(
    tmp_path: Path,
) -> None:
    # Optical and resolution validation.
    with pytest.raises(ValueError, match="fov_y"):
        CameraSensorComponent(fov_y=0.0)
    with pytest.raises(ValueError, match="fov_y"):
        CameraSensorComponent(fov_y=180.0)
    with pytest.raises(ValueError, match="far"):
        CameraSensorComponent(near=1.0, far=1.0)
    with pytest.raises(ValueError, match="width"):
        CameraSensorComponent(width=0)
    with pytest.raises(TypeError, match="enable_depth"):
        CameraSensorComponent(enable_depth="yes")  # type: ignore[arg-type]

    cam = CameraSensorComponent(
        name="rgbd_main",
        update_rate_hz=30.0,
        local_position=(0.1, 0.2, 0.3),
        local_rotation=(10.0, 20.0, 30.0),
        fov_y=60.0,
        near=0.05,
        far=50.0,
        width=1280,
        height=720,
        enable_rgb=True,
        enable_depth=True,
        enable_segmentation=True,
    )
    focal_60 = cam.focal_length_mm()
    assert isclose(focal_60, 20.78460969, abs_tol=1e-4)
    cam.set_focal_length_mm(35.0)
    assert isclose(cam.focal_length_mm(), 35.0, abs_tol=1e-4)
    assert isclose(cam.fov_y, 37.8492888, abs_tol=1e-3)
    cam.set_fov_y(60.0)

    scene = ls.Scene()
    reloaded: ls.Scene | None = None
    reloaded_removed: ls.Scene | None = None
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        assert box._owned_geo_domain is None

        # allow_multiple=True permits multiple CameraSensorComponents on the same target.
        scene_cam = scene.add_component(cam)
        stereo_left = box.add_component(
            CameraSensorComponent(name="stereo_l", local_position=(-0.05, 0.0, 0.1), enable_depth=True),
            xform_node_id=0,
        )
        stereo_right = box.add_component(
            CameraSensorComponent(name="stereo_r", local_position=(0.05, 0.0, 0.1), enable_depth=False),
            xform_node_id=0,
        )
        assert box._owned_geo_domain is None

        # to_camera_spec() bridges cleanly to rendering CameraSpec.
        spec = stereo_left.to_camera_spec()
        assert spec.name == "stereo_l"
        assert spec.width == 640
        assert spec.height == 480
        assert spec.follow_entity == "box"
        assert isclose(spec.pose.vfov, 60.0, abs_tol=1e-5)

        # clone_entity() creates independent component copies with 0 COW.
        box_copy = scene.clone_entity(box, name="box_copy")
        assert box._owned_geo_domain is None
        assert box_copy._owned_geo_domain is None
        cloned_cams = box_copy.get_components(xform_node_id=0, component_type=CameraSensorComponent)
        assert len(cloned_cams) == 2
        cloned_cams[0].set_fov_y(45.0)
        assert isclose(stereo_left.fov_y, 60.0, abs_tol=1e-6)

        # USD save_usd / load_usd round-trip preserves all fields across /root and node mounts.
        usd_path = tmp_path / "camera_sensors.usda"
        scene.save_usd(usd_path)
        assert box._owned_geo_domain is None
        reloaded = ls.Scene.load_usd(usd_path)
        root_restored = reloaded.get_components(entity=None, component_type=CameraSensorComponent)
        assert len(root_restored) == 1
        r0 = root_restored[0]
        assert r0.name == "rgbd_main"
        assert isclose(r0.update_rate_hz, 30.0, abs_tol=1e-6)
        assert isclose(r0.fov_y, 60.0, abs_tol=1e-6)
        assert isclose(r0.near, 0.05, abs_tol=1e-6)
        assert isclose(r0.far, 50.0, abs_tol=1e-6)
        assert (r0.width, r0.height) == (1280, 720)
        assert (r0.enable_rgb, r0.enable_depth, r0.enable_segmentation) == (True, True, True)
        assert isclose(float(r0.local_position[2]), 0.3, abs_tol=1e-5)
        assert isclose(float(r0.local_rotation[1]), 20.0, abs_tol=1e-4)

        box_reloaded = reloaded.get_entity("box")
        node_restored = box_reloaded.get_components(xform_node_id=0, component_type=CameraSensorComponent)
        assert [item.name for item in node_restored] == ["stereo_l", "stereo_r"]
        assert [item.enable_depth for item in node_restored] == [True, False]

        # Removal anti-resurrection check.
        scene.remove_component(scene_cam)
        box.remove_component(stereo_right)
        usd_removed = tmp_path / "camera_sensors_removed.usda"
        scene.save_usd(usd_removed)
        reloaded_removed = ls.Scene.load_usd(usd_removed)
        assert reloaded_removed.get_components(entity=None, component_type=CameraSensorComponent) == ()
        box_rem = reloaded_removed.get_entity("box")
        assert [
            item.name
            for item in box_rem.get_components(xform_node_id=0, component_type=CameraSensorComponent)
        ] == ["stereo_l"]
    finally:
        if reloaded_removed is not None:
            reloaded_removed.close()
        if reloaded is not None:
            reloaded.close()
        scene.close()


def test_scene_viewport_camera_aggregation_live_pose_and_disabled_exclusion() -> None:
    scene = ls.Scene()
    try:
        box = scene.add_visual(_LX_RAW_USDA, name="box")
        c1 = scene.add_component(
            CameraSensorComponent(name="top_cam", local_position=(0.0, 0.0, 2.0), fov_y=50.0),
        )
        c2 = box.add_component(
            CameraSensorComponent(name="", local_position=(0.0, 0.0, 0.5), fov_y=70.0),
        )
        c3 = box.add_component(
            CameraSensorComponent(name="", local_position=(0.2, 0.0, 0.5), enabled=False),
        )

        p1 = scene.viewport_camera_path_for(c1)
        p2 = scene.viewport_camera_path_for(c2)
        p3 = scene.viewport_camera_path_for(c3)
        assert p1 == "/root/top_cam"
        assert p2 == "/root/obj/box/CameraSensor_1"
        assert p3 is None

        listed = {info.camera_path: info.display_name for info in scene.list_viewport_cameras()}
        assert p1 in listed and listed[p1] == "top_cam"
        assert p2 in listed and listed[p2] == "CameraSensor_1"

        pose1 = scene.get_viewport_camera(p1)
        assert isclose(pose1.position[2], 2.0, abs_tol=1e-5)
        assert isclose(pose1.target[2], 1.0, abs_tol=1e-5)
        assert isclose(pose1.fov_y_degrees, 50.0, abs_tol=1e-5)

        # Live updates to parent transform and sensor fields reflect immediately.
        box.set_world_xform(
            ek.math.transform_from_euler(ek.vec3(3.0, 0.0, 0.0), ek.vec3(0.0, 0.0, 0.0)),
        )
        c2.set_fov_y(80.0)
        pose2 = scene.get_viewport_camera(p2)
        assert isclose(pose2.position[0], 3.0, abs_tol=1e-5)
        assert isclose(pose2.position[2], 0.5, abs_tol=1e-5)
        assert isclose(pose2.fov_y_degrees, 80.0, abs_tol=1e-5)

        # Disabling c1 removes it from list_viewport_cameras() and get_viewport_camera().
        c1.set_enabled(False)
        assert scene.viewport_camera_path_for(c1) is None
        with pytest.raises(KeyError):
            scene.get_viewport_camera(p1)
    finally:
        scene.close()
