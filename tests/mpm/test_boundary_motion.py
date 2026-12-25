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

"""Rigid-to-particle handoff tests, independent of the MPM candidate dependency."""

import math
from pathlib import Path

import ektro as ek
import pytest
from ektro.tests.devices import get_devices

from lambdasim import MujocoEktroSolver, Scene
from lambdasim.solvers.couplers.rigid_continuum import _write_boundary_motion


@pytest.mark.parametrize("device", get_devices())
def test_com_endpoint_row_body_and_slot_mapping(device):
    origin = [1, 2, 3, 0, 0, math.sqrt(0.5), math.sqrt(0.5)]
    other = [0, 0, 0, 0, 0, 0, 1]
    q = ek.array([[other, other], [other, origin]], dtype=ek.float32, device=device)
    v = [1, 2, 3, 0, 0, 2]
    still = [0, 0, 0, 0, 0, 0]
    qd = ek.array([[still, still], [still, v]], dtype=ek.float32, device=device)

    def ints(values):
        return ek.array(values, dtype=ek.int32, device=device)

    rows = ints([1, 0])
    columns = ints([1, -1, 1, 0, 0, 0])
    offsets = ek.full(6, ek.vec3(0.5, 0, 0), dtype=ek.vec3, device=device)
    ids = ints([0, 0, -1, 0, 0, 0])
    mask = ints([1, 0])
    outputs = [ek.full(6, dtype(9), dtype=dtype, device=device) for dtype in (ek.vec3, ek.vec4, ek.vec3, ek.vec3)]
    ek.launch(
        _write_boundary_motion, dim=(2, 3), args=[q, qd, rows, columns, offsets, ids, mask, 3, *outputs], device=device
    )

    # Rotated offset=(0, 0.5, 0); omega x offset=(-1, 0, 0). No other slot can change.
    for array, end in zip(outputs, ((1, 2.5, 3), origin[3:], (0, 2, 3), (0, 0, 2)), strict=True):
        first, *rest = array.to_list()
        assert first == pytest.approx(end, abs=1e-6)
        assert all(all(value == 9 for value in slot) for slot in rest)


@pytest.mark.parametrize("device", get_devices())
def test_real_press_publishes_integrated_free_fall_motion(device):
    scene = Scene(gravity=(0, 0, -9.81))
    press = scene.add_rigid(Path(__file__).with_name("fixtures") / "press.usda", name="press")
    scene.add_solver(MujocoEktroSolver())
    scene.finalize(device=device)
    try:
        data = scene.sim_data
        pose, twist = (data.binding(press.path, key) for key in ("body_q", "body_qd"))
        col = pose.offsets[press.link_paths.index("/Press/Platen")]
        assert pose.offsets == twist.offsets
        z0 = data.storage(pose).to_list()[0][col][2]
        dt = 5e-5
        scene.step(dt=dt)
        z = data.storage(pose).to_list()[0][col][2]
        assert z == pytest.approx(z0 - 9.81 * dt**2, abs=1e-9, rel=0)
        assert data.storage(twist).to_list()[0][col][:3] == pytest.approx((0, 0, -9.81 * dt), abs=1e-7)
    finally:
        scene.close()
