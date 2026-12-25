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

"""Tests for Scene primitive APIs, internal PrimitiveSpec compilation, rendering, and USD export."""

from __future__ import annotations

import math
from pathlib import Path

import ektro as ek
import numpy as np
import pytest
from ektro.tests.devices import get_devices

import lambdasim as v07
from lambdasim import (
    Camera,
    CameraSpec,
    Entity,
    LambdaRender,
    RectLight,
    RenderConfig,
    RigidEntity,
    Scene,
    procedural_content,
)
from lambdasim.assets.rigid.primitives import PrimitiveSpec, RigidImporter
from lambdasim.rendering.template import RenderTemplate


def test_top_level_exports_and_internal_primitive_spec() -> None:
    assert hasattr(v07, "procedural_content")
    assert hasattr(v07, "Camera")
    assert not hasattr(v07, "PrimitiveSpec")
    assert "PrimitiveSpec" not in v07.__all__


def test_primitive_spec_validation_for_all_four_kinds() -> None:
    plane = PrimitiveSpec(
        path="ground",
        kind="plane",
        position=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        size=(6.0, 6.0, 1.0),
        static=True,
    )
    assert plane.kind == "plane"

    cyl = PrimitiveSpec(
        path="pillar",
        kind="cylinder",
        position=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        size=(0.2, 0.4),
        static=False,
    )
    assert cyl.kind == "cylinder"

    with pytest.raises(ValueError, match="static"):
        PrimitiveSpec(
            path="bad_plane",
            kind="plane",
            position=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(6.0, 6.0, 1.0),
            static=False,
        )
    with pytest.raises(ValueError, match="2 size values"):
        PrimitiveSpec(
            path="bad_cyl",
            kind="cylinder",
            position=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(0.2,),
            static=False,
        )


def test_visual_primitives_and_physics_arg_rejection() -> None:
    scene = Scene(num_envs=1)
    ground = scene.add_plane("ground", width=12.0, length=8.0, color=(0.38, 0.43, 0.50), physics=False)
    box = scene.add_box("box", pos=(1.0, 0.0, 0.5), half_extents=(0.2, 0.3, 0.4), physics=False)
    sphere = scene.add_sphere("sphere", pos=(0.0, 0.0, 0.75), radius=0.75, segments=48, rings=24, physics=False)
    cyl = scene.add_cylinder("cyl", pos=(-1.0, 0.0, 0.5), radius=0.2, height=0.8, segments=24, physics=False)

    for entity in (ground, box, sphere, cyl):
        assert type(entity) is Entity
        assert entity.kind == "visual"
        assert entity.geo_domain is not None
        assert len(entity.geo_domain.materials()) == 1

    with pytest.raises(ValueError, match="physics=False"):
        scene.add_plane("p_bad", friction=(0.8,), physics=False)
    with pytest.raises(ValueError, match="physics=False"):
        scene.add_box("b_bad", static=True, physics=False)
    with pytest.raises(ValueError, match="physics=False"):
        scene.add_sphere("s_bad", mass=1.0, physics=False)
    with pytest.raises(ValueError, match="physics=False"):
        scene.add_cylinder("c_bad", density=500.0, physics=False)
    scene.close()


def test_add_visual_accepts_geo_domain_and_add_rigid_rejects_bare_geo_domain() -> None:
    scene = Scene(num_envs=1)
    domain = procedural_content.create_box((0.2, 0.2, 0.2), color=(0.2, 0.6, 0.8))
    visual = scene.add_visual(domain, name="custom_box", pos=(1.5, -0.5, 0.2))
    assert visual.kind == "visual"
    assert visual.geo_domain is domain
    xform = visual.get_world_xform().to_list()
    assert pytest.approx([xform[0][3], xform[1][3], xform[2][3]]) == [1.5, -0.5, 0.2]

    with pytest.raises(ValueError, match="not both"):
        scene.add_visual(domain, name="dup_xform", initial_transform=(0, 0, 0, 0, 0, 0, 1), pos=(1.0, 0.0, 0.0))

    with pytest.raises(TypeError, match="bare GeoDomain"):
        scene.add_rigid(domain, name="bad_rigid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not both"):
        scene.add_rigid(
            visual._spec.asset,
            name="bad_rigid_xform",
            initial_transform=(0, 0, 0, 0, 0, 0, 1),
            pos=(1.0, 0.0, 0.0),
        )
    scene.close()


def test_physical_primitives_compile_single_transform_and_analytic_colliders() -> None:
    scene = Scene(num_envs=1)
    ground = scene.add_plane("ground", width=10.0, length=10.0, pos=(0.0, 0.0, -0.1), friction=(0.9,), physics=True)
    crate = scene.add_box("crate", pos=(1.0, 2.0, 0.5), half_extents=(0.2, 0.3, 0.4), mass=2.0, physics=True)
    ball = scene.add_sphere("ball", pos=(-1.0, 0.5, 1.25), radius=0.25, mass=1.5, physics=True)
    pillar = scene.add_cylinder(
        "pillar",
        pos=(0.0, -1.5, 0.8),
        radius=0.15,
        height=0.6,
        mass=3.0,
        physics=True,
    )
    static_post = scene.add_cylinder(
        "static_post",
        pos=(2.0, 0.0, 0.3),
        radius=0.1,
        height=0.6,
        static=True,
        physics=True,
    )

    for entity in (ground, crate, ball, pillar, static_post):
        assert isinstance(entity, RigidEntity)
        assert entity.geo_domain is not None
        assert "primitive" in entity._spec.asset.metadata
        assert entity._spec.asset.metadata["primitive"].position == (0.0, 0.0, 0.0)

    compiled = RigidImporter().compile_scene(scene, env_id=0)
    desc = compiled.description
    geoms_by_path = {geom.path: geom for geom in desc.geoms}
    bodies_by_path = {body.path: body for body in desc.bodies}

    assert geoms_by_path["ground/Collision"].geom_type == "plane"
    assert geoms_by_path["ground/Collision"].body_path is None
    assert pytest.approx(geoms_by_path["ground/Collision"].local_pose[0]) == (0.0, 0.0, -0.1)
    assert geoms_by_path["ground/Collision"].size == (5.0, 5.0, 1.0)

    assert geoms_by_path["static_post/Collision"].geom_type == "cylinder"
    assert geoms_by_path["static_post/Collision"].body_path is None
    assert pytest.approx(geoms_by_path["static_post/Collision"].local_pose[0]) == (2.0, 0.0, 0.3)
    assert geoms_by_path["static_post/Collision"].size == (0.1, 0.3)

    assert pytest.approx(bodies_by_path["crate"].pose[0]) == (1.0, 2.0, 0.5)
    assert pytest.approx(bodies_by_path["ball"].pose[0]) == (-1.0, 0.5, 1.25)
    assert pytest.approx(bodies_by_path["pillar"].pose[0]) == (0.0, -1.5, 0.8)
    assert pytest.approx(bodies_by_path["pillar"].mass, rel=1e-6) == 3.0
    expected_izz = 0.5 * 3.0 * (0.15**2)
    expected_ixx = (1.0 / 12.0) * 3.0 * (3.0 * (0.15**2) + (0.6**2))
    assert pytest.approx(bodies_by_path["pillar"].inertia[0][0], rel=1e-5) == expected_ixx
    assert pytest.approx(bodies_by_path["pillar"].inertia[2][2], rel=1e-5) == expected_izz

    joints_by_child = {joint.child_body_path: joint for joint in desc.joints}
    assert pytest.approx(joints_by_child["pillar"].initial_position[:3]) == (0.0, -1.5, 0.8)
    assert pytest.approx(joints_by_child["ball"].initial_position[:3]) == (-1.0, 0.5, 1.25)

    template = RenderTemplate.from_scene(
        scene,
        desc,
        lambda _env_id: (),
        device="cpu",
        env_ids=(0,),
        names=(),
    )
    assert len(template.base_geoms) == 5
    for geom in template.base_geoms:
        assert geom.normals is not None
    # Unfinalized (configuring) scenes drive dynamic primitives through configuring pose
    # bindings; rigid slots are only assigned once the scene is finalized.
    assert template.geom_slots == [0] * len(template.base_geoms)
    assert {binding[1].name for binding in template.configuring_pose_bindings} == {"ground", "crate", "ball", "pillar", "static_post"}
    scene.close()


def test_scene_primitives_usd_export(tmp_path: Path) -> None:
    scene = Scene(num_envs=1)
    scene.add_plane("ground", width=6.0, length=6.0, color=(0.4, 0.4, 0.4), physics=False)
    scene.add_sphere("ball", pos=(0.0, 0.0, 0.5), radius=0.5, color=(0.8, 0.2, 0.1), physics=False)
    scene.add_cylinder("pillar", pos=(1.0, 0.0, 0.4), radius=0.15, height=0.8, physics=False)
    out = tmp_path / "primitives.usda"
    scene.save_usd(out, overwrite=True)
    assert out.is_file()
    reloaded = Scene.load_usd(out, device="cpu")
    assert set(reloaded._entities.keys()) == {"ground", "ball", "pillar"}
    reloaded.close()
    scene.close()


def test_visual_primitives_render_with_ektro_backend() -> None:
    gpu_devices = [str(dev) for dev in get_devices() if str(dev) != "cpu"]
    if not gpu_devices:
        pytest.skip("no GPU device available for Ektro path tracing test")
    device = gpu_devices[0]
    scene = Scene(num_envs=1)
    scene.add_plane("ground", width=12.0, length=12.0, color=(0.38, 0.43, 0.50), physics=False)
    scene.add_sphere(
        "sphere",
        pos=(0.0, 0.0, 0.75),
        radius=0.75,
        segments=48,
        rings=24,
        color=(0.85, 0.22, 0.07),
        physics=False,
    )
    scene.add_light(
        RectLight(
            center=(-3.0, -4.0, 6.0),
            size=(2.5, 2.5),
            dir=(0.0, 0.0, -1.0),
            intensity=20.0,
            castShadow=True,
        ),
        name="key",
    )
    scene.add_camera(
        CameraSpec(
            name="main",
            pose=Camera(
                pos=(0.0, -6.0, 3.5),
                lookat=(0.0, 0.0, 0.75),
                up=(0.0, 0.0, 1.0),
                vfov=40.0,
            ),
            width=160,
            height=120,
        )
    )
    scene.finalize(device=device)
    renderer = LambdaRender(
        scene=scene,
        device=device,
        config=RenderConfig(width=160, height=120, spp=8),
        backend="ektro",
    )
    try:
        renderer.prepare()
        frame = renderer.capture(env_id=0, camera="main")
        assert frame.shape == (120, 160, 3)
        assert frame.dtype == np.uint8
        assert int(frame.max()) > 20
        assert float(frame.mean()) > 5.0
    finally:
        renderer.close()
        scene.close()
