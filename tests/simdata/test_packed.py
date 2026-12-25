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

"""Packed-span field storage contract for deformable and particle solvers."""

import numpy as np
import pytest

from lambdasim import SimData


def test_packed_field_does_not_fake_env_dimension():
    data = SimData(device="cpu", num_envs=1)
    particles = np.zeros((12, 3), dtype=np.float32)
    data.register_field("fluid", "particle_position", particles, mode="packed_span", owner="dfsph")
    assert data.view("fluid", "particle_position").shape == (12, 3)
    data.write("fluid", "particle_position", np.ones((12, 3), dtype=np.float32))
    assert particles[0, 0] == 1


def test_packed_span_rejects_subset_env_ids():
    data = SimData(device="cpu", num_envs=2)
    particles = np.zeros((10, 3), dtype=np.float32)
    data.register_field("fluid", "positions", particles, mode="packed_span", owner="dfsph")
    with pytest.raises(NotImplementedError):
        data.view("fluid", "positions", env_ids=[0])
    with pytest.raises(NotImplementedError):
        data.write("fluid", "positions", np.ones((10, 3), dtype=np.float32), env_ids=[0])
