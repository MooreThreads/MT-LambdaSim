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

"""Check occupied cells and conserved rest volume for a polygonal solid with a hole."""

import numpy as np
import pytest

from lambdasim import SolidParticleSource


def test_extruded_polygon_hole_volume_offset_and_slot():
    outline = ((-2, -2), (2, -2), (2, 2), (-2, 2))
    hole = ((-1, -1), (-1, 1), (1, 1), (1, -1))
    source = SolidParticleSource.from_extruded_polygon(
        (outline, hole), depth=2, unit=0.25, pitch=0.25, offset=(2, 3, 4), material_slot=5, density=700
    )
    points = source.positions
    assert points.dtype == np.float32 and points.shape == (24, 3)
    assert points.min(axis=0) == pytest.approx((1.625, 2.875, 3.625))
    assert points.max(axis=0) == pytest.approx((2.375, 3.125, 4.375))
    assert not ((abs(points[:, 0] - 2) < 0.25) & (abs(points[:, 2] - 4) < 0.25)).any()
    volume = (16 - 4) * 2 * 0.25**3
    assert len(points) * source.rest_volumes == pytest.approx(volume)
    assert len(points) * source.masses == pytest.approx(700 * volume)
    assert source.material_slots == 5


def test_extruded_polygon_rejects_empty_sample():
    with pytest.raises(ValueError, match="sampled interior"):
        SolidParticleSource.from_extruded_polygon(
            (((0, 0), (1, 1), (2, 2)),), depth=1, unit=1, pitch=1, offset=(0, 0, 0)
        )
