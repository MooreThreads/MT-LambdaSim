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

"""Native fields are owned by one solver and exposed per entity, including selected rows."""

import ektro as ek
import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import MujocoBuildConfig, MujocoEktroSolver, Scene
from lambdasim.solvers.mujoco.kernels import _write_body_state_kernel


@pytest.mark.parametrize(
    ("device", "reset_row"),
    [("cpu", 0)] + [(d, r) for d in get_devices() if d != "cpu" for r in (0, 1)],
)
def test_native_slices_and_selected_reset(device, reset_row):
    scene = Scene(num_envs=2)
    scene.add_table(pos=(0, 0, 0.5), height=0.5)
    a = scene.add_sphere("a", radius=0.04, pos=(-0.12, 0, 0.543))
    b = scene.add_sphere("b", radius=0.04, pos=(0.12, 0, 0.543))
    solver = scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=30, njmax=90)))
    scene.finalize(device=device)
    try:
        scene.reset()
        survivor_row = 1 - reset_row
        before = b.get_qpos().numpy().copy()
        assert scene.sim_data.storage(scene.sim_data.binding("b", "qpos")) is solver.ektro_data.qpos
        assert a.get_qpos().shape == (2, 7) and b.get_qvel().shape == (2, 6)
        solver.set_free_joint_pose("a", ek.array([[-0.16, 0, 0.54, 0, 0, 0, 1]], dtype=ek.float32, device=device), env_ids=[1])
        np.testing.assert_array_equal(before, b.get_qpos().numpy())
        np.testing.assert_allclose(a.get_qpos(env_ids=[1]).numpy()[0, 0], -0.16)
        for _ in range(20):
            scene.step(dt=0.01)
        data = solver.ektro_data

        def contacts():
            n = data.nacon.numpy()[0]
            return sorted(
                tuple(p)
                for p, w in zip(data.contact.geom.numpy()[:n], data.contact.worldid.numpy()[:n])
                if w == survivor_row
            )

        survivor = contacts()
        assert survivor
        state = data.qpos.numpy()[survivor_row].copy()
        vel = data.qvel.numpy()[survivor_row].copy()
        t = data.time.numpy()[survivor_row].copy()
        scene.reset(env_ids=[reset_row])
        assert contacts() == survivor
        np.testing.assert_array_equal(state, data.qpos.numpy()[survivor_row])
        np.testing.assert_array_equal(vel, data.qvel.numpy()[survivor_row])
        np.testing.assert_array_equal(t, data.time.numpy()[survivor_row])
        assert not np.any(data.contact.worldid.numpy()[: data.nacon.numpy()[0]] == reset_row)
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices())
def test_body_velocity_is_measured_at_body_origin(device):
    mapping = ek.array([-1, 0], dtype=ek.int32, device=device)
    root = ek.array([0, 1], dtype=ek.int32, device=device)

    def device_array(host, dtype):
        return ek.array(host, dtype=dtype, device=device)

    xpos = device_array(np.array([[[0, 0, 0], [1, 0, 0]]]), ek.vec3)
    com = device_array(np.zeros((1, 2, 3)), ek.vec3)
    quats = device_array(np.tile([1, 0, 0, 0], (1, 2, 1)), ek.quat)
    cvel = device_array(np.array([[[0] * 6, [0, 0, 2, 0, 0, 0]]]), ek.spatial_vector)
    body = ek.zeros((1, 1, 7), device=device, dtype=ek.float32)
    vel = ek.zeros((1, 1, 6), device=device, dtype=ek.float32)
    ek.launch(
        _write_body_state_kernel, dim=(1, 2), args=[mapping, xpos, quats, cvel, com, root, body, vel], device=device
    )
    np.testing.assert_allclose(vel.numpy()[0, 0], [0, 2, 0, 0, 0, 2], atol=1e-6)
