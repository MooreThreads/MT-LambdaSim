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

"""Geometry contract of the procedural table, as seen by the rigid compiler."""

from math import sqrt

import pytest

from lambdasim import Scene


def test_rotated_table_uses_top_center_and_five_static_boxes():
    scene = Scene()
    # A quarter turn about X makes a mistaken world-space Z offset visible.
    quat = (sqrt(0.5), 0.0, 0.0, sqrt(0.5))
    table = scene.add_table(
        "bench",
        pos=(1.0, 2.0, 3.0),
        quat=quat,
        length=1.2,
        width=0.8,
        height=0.7,
        thickness=0.06,
        leg_spacing=0.2,
    )
    description = scene.compile_rigid().description
    assert table._spec.static
    assert not description.joints and not description.bodies
    shapes = {geom.path: geom for geom in description.geoms}
    assert len(shapes) == 5
    for geom in shapes.values():
        assert geom.geom_type == "box" and geom.body_path is None and geom.collision_enabled
        assert geom.local_pose[1] == pytest.approx(quat)
    top = shapes["bench/Top/Collision"]
    assert top.size == pytest.approx((0.6, 0.4, 0.03))
    assert top.local_pose[0] == pytest.approx((1.0, 2.03, 3.0))
    for index, (x, z) in enumerate(((0.5, 2.7), (0.5, 3.3), (1.5, 2.7), (1.5, 3.3))):
        leg = shapes[f"bench/Leg{index}/Collision"]
        assert leg.size == pytest.approx((0.03, 0.03, 0.348))
        assert leg.local_pose[0] == pytest.approx((x, 2.352, z))


def test_failed_table_declaration_does_not_leave_collision_parts():
    scene = Scene()
    scene.add_box("existing", static=True)
    with pytest.raises(ValueError, match="duplicate"):
        scene.add_table("existing")
    description = scene.compile_rigid().description
    assert [geom.path for geom in description.geoms] == ["existing/Collision"]
