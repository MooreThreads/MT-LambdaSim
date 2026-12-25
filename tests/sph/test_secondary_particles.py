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

"""Exercise the one-way DFSPH secondary binding through public scene operations."""

from dataclasses import replace

import numpy as np
import pytest
from ektro.tests.devices import get_devices
from alphacore_ektro.fluid_dynamics.sph import secondary
from alphacore_ektro.fluid_dynamics.sph.secondary import DissolvedGasParams, SecondaryParams

from lambdasim import BoxSampling, CameraSpec, DFSPHConfig, DFSPHSolver, LambdaRender, Scene, SecondaryDisplay
from lambdasim.core.types import StepContext
from lambdasim.geometry import ParticleSurface
from lambdasim.rendering.continuum import build_particle_render_geometries
from lambdasim.rendering.types import Camera


def _config():
    return DFSPHConfig(
        particle_radius=0.005,
        world_min=(-0.05, -0.05, -0.05),
        world_max=(0.05, 0.05, 0.05),
        secondary=SecondaryParams(
            capacity=128,
            radius=0.001,
            trapped_air_limits=(0.02, 0.6),
            wave_crest_limits=(0.01, 0.5),
            kinetic_energy_limits=(1e-7, 1e-5),
            trapped_air_rate=0.0,
            wave_crest_rate=0.0,
            dissolved_gas=DissolvedGasParams(
                nucleation_rate=2e6, initial_concentration=5.2, threshold=3.0, gas_density=1.9
            ),
        ),
    )


def _add(scene, config, *, secondary_display=None):
    solver = scene.add_solver(DFSPHSolver(config=config))
    fluid = scene.add_particles(
        name="beer",
        solver=solver,
        source=BoxSampling((-0.018,) * 3, (0.018,) * 3, 0.009),
        render_mode="surface",
        secondary_display=secondary_display,
        surface=ParticleSurface(bounds=((-0.05,) * 3, (0.05,) * 3), voxel_size=0.004, support_radius=0.02),
    )
    return solver, fluid


@pytest.mark.parametrize("device", get_devices())
def test_secondary_observation_render_and_selected_reset(device):
    with Scene(num_envs=2, gravity=(0, 0, 0)) as scene:
        solver, fluid = _add(scene, _config())
        scene.finalize(device=device)
        scene.step(dt=0.001, env_ids=(1,))
        assert solver.get_secondary_particles(env_id=0).positions.shape == (0, 3)
        bubbles = solver.get_secondary_particles(env_id=1)
        assert 0 < len(bubbles.radii) <= 128
        assert (bubbles.kind == 2).all()
        assert np.isfinite(bubbles.positions).all()
        np.testing.assert_allclose(bubbles.radii, 0.001)
        geoms, materials = build_particle_render_geometries((fluid,), env_id=1, device=device, material_offset=7)
        assert len(geoms) == len(materials) == 2
        assert geoms[1].material_id == 8
        assert geoms[1].positions.shape == (6 * len(bubbles.radii), 3)
        with pytest.raises(NotImplementedError, match="outer graph"):
            solver.emit_step_stages(StepContext(dt=0.001, env_ids=(0, 1)))
        scene.reset(env_ids=(0,))
        np.testing.assert_array_equal(solver.get_secondary_particles(env_id=1).positions, bubbles.positions)
        scene.reset(env_ids=(1,))
        scene.reset(env_ids=(1,))
        assert solver.get_secondary_particles(env_id=1).radii.size == 0
    solver.close()
    assert not solver.secondary_enabled


def test_explicit_empty_display_hides_active_secondary_pool():
    with Scene(num_envs=1, gravity=(0, 0, 0)) as scene:
        solver, fluid = _add(scene, _config(), secondary_display=SecondaryDisplay())
        scene.finalize(device="cpu")
        scene.step(dt=0.001)
        assert solver.get_secondary_particles(env_id=0).radii.size > 0
        geoms, materials = build_particle_render_geometries((fluid,), env_id=0, device="cpu", material_offset=7)
        assert len(materials) == 1 and [geom.material_id for geom in geoms] == [7]


@pytest.mark.parametrize(
    "bad", [0, (), (0,), ((0, 1), (1, 2)), (0, 1, float("inf")), ((float("nan"), 0, 0),), (0, 0, 1e50)]
)
def test_invalid_roi_rejected_at_declaration(bad):
    with pytest.raises(ValueError, match="secondary_roi_origin"):
        DFSPHConfig(secondary_roi_origin=bad)


def test_per_env_roi_cannot_broadcast_a_single_row():
    with Scene(num_envs=2) as scene:
        _add(scene, replace(_config(), secondary_roi_origin=((0, 0, 0),)))
        with pytest.raises(ValueError, match="2 environment rows"):
            scene.finalize(device="cpu")


@pytest.mark.parametrize("device", get_devices())
def test_disabled_secondary_never_creates_advances_or_releases_pool(device, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("disabled secondary entered an ACE secondary operation")

    for op in ("create_sim_data", "initialize", "step", "reset", "release"):
        monkeypatch.setattr(secondary, op, forbidden)
    with Scene(num_envs=2) as scene:
        solver, _ = _add(scene, replace(_config(), secondary=None))
        scene.finalize(device=device)
        assert not solver.secondary_enabled
        scene.step(dt=0.001, env_ids=(1,))
        scene.reset()
        with pytest.raises(RuntimeError, match="secondary enabled"):
            solver.get_secondary_particles(env_id=1)
    solver.close()


@pytest.mark.parametrize("enabled,owners,error", [(False, 1, "secondary-enabled"), (True, 2, "unique owner")])
def test_prepare_rejects_invalid_secondary_owner(enabled, owners, error):
    with Scene(num_envs=1) as scene:
        config = _config() if enabled else DFSPHConfig()
        solver = scene.add_solver(DFSPHSolver(config=config))
        for i in range(owners):
            scene.add_particles(
                BoxSampling((0.0,) * 3, (0.0,) * 3, 0.01),
                name=f"fluid{i}",
                solver=solver,
                secondary_display=SecondaryDisplay(),
            )
        scene.add_camera(CameraSpec("gas", Camera()))
        scene.finalize(device="cpu")
        with LambdaRender(scene=scene, device="cpu") as renderer, pytest.raises(ValueError, match=error):
            renderer.prepare()


@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.01), ((0.0, 0.0, 0.01), (0.0, 0.01, 0.0))])
def test_impact_observes_incoming_velocities_each_liquid_substep(origin, monkeypatch):
    config = _config()
    params = replace(config.secondary, impact_rate=1.0, impact_speed_limits=(0.01, 0.5))
    with Scene(num_envs=2) as scene:
        solver, liquid = _add(scene, replace(config, secondary=params, secondary_roi_origin=origin, substeps=2))
        solver.bind_box_boundary((-0.04,) * 3, (0.04,) * 3, open_top=True)
        scene.finalize(device="cpu")
        observed = [liquid.get_velocities().numpy().reshape(-1, 3).copy()]
        step = secondary.step

        def record(sim, dt, *, execution_mask):
            np.testing.assert_allclose(sim.roi_origin.to_numpy(), np.broadcast_to(origin, (2, 3)))
            np.testing.assert_array_equal(sim.pre_collision_velocities.to_numpy(), observed[-1])
            observed.append(sim.particles.velocities.to_numpy().copy())
            step(sim, dt, execution_mask=execution_mask)

        monkeypatch.setattr(secondary, "step", record)
        scene.step(dt=0.001, env_ids=(1,))
        assert len(observed) == 3
        assert not np.array_equal(observed[0], observed[1])


def test_secondary_rejects_reordering_material_slots():
    with Scene(num_envs=1) as scene:
        _add(scene, replace(_config(), spatial_reorder_interval=1))
        with pytest.raises(ValueError, match="spatial_reorder_interval"):
            scene.finalize(device="cpu")
