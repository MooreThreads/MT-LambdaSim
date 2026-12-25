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

"""Check deterministic lattice occupancy, per-grain mass and solver dispatch."""

from dataclasses import replace

import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import HeapSampling, MPMLiteConfig, MPMLiteSolver, Scene, elastic_material

RECIPE = HeapSampling(
    heaps=((-1, 1, 5, 4, 3), (3, -1, 4, 3, 4)),
    origin=(0.03, 0.03, 0.02),
    spacing=0.002,
    jitter=0.2,
    seed=73,
    density=850,
    material_slot=1,
)


def test_heap_lattice_occupancy_mass_and_jitter():
    positions, velocities, volume, mass = RECIPE.sample()
    duplicates = replace(RECIPE, heaps=RECIPE.heaps * 2).sample()[0]
    np.testing.assert_array_equal(positions, duplicates)
    np.testing.assert_array_equal(positions, RECIPE.sample()[0])
    assert not np.array_equal(positions, replace(RECIPE, seed=81).sample()[0])
    cells = (positions - RECIPE.origin) / RECIPE.spacing - (0, 0, 0.5)
    assert np.abs(cells - np.rint(cells)).max() <= RECIPE.jitter + 1e-5
    assert len(np.unique(np.rint(cells), axis=0)) == len(positions)
    assert not velocities.any()
    assert mass == pytest.approx(850 * volume) and volume == pytest.approx(0.002**3)


@pytest.mark.parametrize("device", get_devices())
def test_heap_binds_as_mpm_source(device):
    material = elastic_material(youngs_modulus=1e4, poissons_ratio=0.3, density=850)
    config = MPMLiteConfig(
        grid_spacing=0.005, grid_resolution=(16, 16, 16), materials=(material, material), grid_origin=(0, 0, 0)
    )
    with Scene(num_envs=2) as scene:
        solid = scene.add_solver(MPMLiteSolver(config))
        grains = scene.add_particles(RECIPE, solver=solid)
        scene.finalize(device=device)
        points, _, volume, _ = RECIPE.sample()
        np.testing.assert_array_equal(grains.get_positions().numpy().reshape(2, -1, 3)[1], points)
        np.testing.assert_allclose(grains.read("rest_volume").numpy(), volume)


class TwoGrains:
    material_slot = 1

    def sample(self):
        points = np.array([(0.03, 0.02, 0.01), (0.04, 0.02, 0.01)], dtype=np.float32)
        velocities = np.array([(0.0, 0.2, 0.0), (0.0, -0.1, 0.0)], dtype=np.float32)
        volumes = np.array([1e-7, 2e-7], dtype=np.float32)
        return points, velocities, volumes, 850 * volumes


@pytest.mark.parametrize("device", get_devices())
def test_custom_sampler_binds_as_mpm_source(device):
    material = elastic_material(youngs_modulus=1e4, poissons_ratio=0.3, density=850)
    recipe = TwoGrains()
    points, velocities, volumes, _ = recipe.sample()
    with Scene(num_envs=1) as scene:
        solid = scene.add_solver(MPMLiteSolver(MPMLiteConfig(grid_spacing=0.005, materials=(material, material))))
        grains = scene.add_particles(recipe, solver=solid)
        scene.finalize(device=device)
        np.testing.assert_array_equal(grains.get_positions().numpy().reshape(-1, 3), points)
        np.testing.assert_array_equal(grains.get_velocities().numpy().reshape(-1, 3), velocities)
        np.testing.assert_array_equal(grains.read("rest_volume").numpy().reshape(-1), volumes)


@pytest.mark.parametrize(
    "args", [{"jitter": 0.5}, {"density": 0}, {"heaps": ()}, {"heaps": ((0, 0, -1, 1, 2),)}, {"spacing": float("nan")}]
)
def test_invalid_heap(args):
    with pytest.raises(ValueError):
        replace(RECIPE, **args)
