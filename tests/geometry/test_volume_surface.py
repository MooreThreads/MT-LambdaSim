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

"""Verify the raw-face extraction contract for volume boundaries."""

from math import pi

import ektro as ek
import pytest
from ektro.tests.devices import get_devices

from lambdasim.geometry import ParticleSurface


@pytest.mark.parametrize("device", get_devices())
def test_sparse_volume_retains_slivers(device):
    # A single Poly6 peak cut just below its maximum produces triangles below the area threshold.
    support = 0.008
    position = ek.array([(0, 0, 0)], dtype=ek.vec3, device=device)
    options = {
        "bounds": ((-0.032,) * 3, (0.032,) * 3),
        "voxel_size": 0.002,
        "support_radius": support,
        "method": "poly6",
        "iso_threshold": (1 - 1e-5) * 315 / (64 * pi),
    }
    surface = ParticleSurface(**options, sparse=True, max_blocks=64)
    assert surface.extract(position, support**3).indices.size == 0
    volume = surface.extract(position, support**3, preserve_topology=True)
    assert volume.vertices.size == 6 and volume.indices.size == 8
    mesh = surface.extract(
        position, support**3, active=ek.zeros(1, dtype=ek.int32, device=device), preserve_topology=True
    )
    assert mesh.vertices.size == mesh.indices.size == 0
    with pytest.raises(ValueError, match="single sparse surface"):
        ParticleSurface(**options).extract(position, support**3, preserve_topology=True)
