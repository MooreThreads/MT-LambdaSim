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

"""SimData storage ownership, LRU caching, and batched scatter/gather isolation."""

import ektro as ek
import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import MujocoBuildConfig, MujocoEktroSolver, Scene, SimData


def test_simdata_is_single_authoritative_buffer():
    data = SimData(device="cpu", num_envs=2)
    storage = np.zeros((2, 3), dtype=np.float32)
    binding = data.register_field("robot", "qpos", storage)
    data.write("robot", "qpos", np.ones((1, 3), dtype=np.float32), env_ids=[1])
    assert storage.tolist() == [[0, 0, 0], [1, 1, 1]]
    assert data.storage(binding) is storage
    assert data.view("robot", "qpos", env_ids=[1]).shape == (1, 3)
    with pytest.raises(ValueError):
        data.write("robot", "qpos", np.ones((1, 2), dtype=np.float32), env_ids=[0])


def test_simdata_indices_lru_bounded_and_derived_view_reused():
    data = SimData(device="cpu", num_envs=128)
    storage = ek.zeros((128, 4), dtype=ek.float32, device="cpu")
    data.bind_group("a", "physics", "qpos", storage, (0, 1))
    data.bind_group("b", "physics", "qpos", storage, (2, 3))

    for i in range(100):
        data._index((i,))
    assert len(data._indices) <= data._max_cached_indices

    v1 = data.view("a", "qpos")
    v2 = data.view("a", "qpos")
    assert v1 is v2
    assert v1.array.ptr == v2.array.ptr

    data.write("a", "qpos", np.ones((128, 2), dtype=np.float32))
    v3 = data.view("a", "qpos")
    assert v3 is v1
    np.testing.assert_array_equal(v3.numpy(), np.ones((128, 2), dtype=np.float32))


@pytest.mark.parametrize("device", get_devices())
def test_4096_rows_scatter_preserves_other_entity_and_siblings(device):
    n = 4096
    scene = Scene(num_envs=n)
    a = scene.add_sphere("a", radius=0.04, pos=(-0.2, 0, 0.5))
    b = scene.add_sphere("b", radius=0.04, pos=(0.2, 0, 0.5))
    scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=1, njmax=2)))
    try:
        scene.finalize(device=device)
        rows = tuple(range(1, n, 113))
        zeros = ek.zeros((len(rows), 6), dtype=ek.float32, device=device)
        ones = ek.array(np.ones((len(rows), 6), np.float32), dtype=ek.float32, device=device)
        scene.sim_data.write("a", "qvel", ones, env_ids=rows)
        np.testing.assert_array_equal(a.get_qvel(env_ids=rows).numpy(), ones.numpy())
        assert not np.any(b.get_qvel().numpy())
        assert not np.any(a.get_qvel(env_ids=[0, 2, 112]).numpy())
        scene.sim_data.write("a", "qvel", zeros, env_ids=rows)
        assert not np.any(a.get_qvel().numpy())
    finally:
        scene.close()


def test_direct_field_view_assign_bumps_revision_and_refreshes_derived_view():
    data = SimData(device="cpu", num_envs=3)
    buf = np.zeros((3, 2), dtype=np.float32)
    data.bind_group("a", "physics", "qpos", buf, (0, 1))
    direct = data.view("a", "qpos")
    subset = data.view("a", "qpos", env_ids=(2, 0))
    assert not direct.derived
    assert subset.derived
    rev_before = data.revision
    updated = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    direct.assign(updated)
    assert data.revision > rev_before
    np.testing.assert_array_equal(subset.numpy(), np.array([[5.0, 6.0], [1.0, 2.0]], dtype=np.float32))
