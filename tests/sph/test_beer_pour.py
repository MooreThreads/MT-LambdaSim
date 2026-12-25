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

"""Exercise the complete headless beer pour trajectory on a graph-capable device."""

import math
from pathlib import Path

import pytest
from ektro.tests.devices import get_devices
from alphacore_ektro.fluid_dynamics.sph.secondary import DissolvedGasParams, FoamCarrierParams, FoamHeadParams, SecondaryParams
from scipy.spatial.transform import Rotation

from examples._common.aloha import AlohaTabletop
from lambdasim import (
    CylinderSampling,
    DFSPHConfig,
    DFSPHSolver,
    MujocoPhysicsOptions,
    Scene,
)
from lambdasim.kinematics import ToolPath, Waypoint

pytestmark = [pytest.mark.slow, pytest.mark.integration]

TABLE = 0.84
SOURCE = (0.55, 0.335, TABLE + 0.0003)
RECEIVER = (0.55, 0.226, TABLE + 0.0003)


def _local_positions(source, liquid):
    p = liquid.get_positions().numpy().reshape(-1, 3)
    pose = source.get_link_poses().numpy()[0, 0]
    return Rotation.from_quat(pose[3:]).inv().apply(p - pose[:3]), p - RECEIVER


def _floor_crossings(old, new):
    # Test the XY intersection with the interior floor disk, not just endpoint occupancy.
    crossing = (old[:, 2] >= 0.004) & (new[:, 2] < 0.004)
    start, end = old[crossing], new[crossing]
    u = (0.004 - start[:, 2]) / (end[:, 2] - start[:, 2])
    xy = start[:, :2] + u[:, None] * (end - start)[:, :2]
    return int(((xy**2).sum(axis=1) < 0.022**2).sum())


def _sample(source, liquid, sph, local_positions):
    pose = source.get_link_poses().numpy()[0, 0]
    up = Rotation.from_quat(pose[3:]).apply((0, 0, 1))
    tilt = math.degrees(math.acos(min(1.0, max(-1.0, up[2]))))
    local, rec = local_positions
    active = liquid.get_active().numpy()
    assert active.all()
    v = liquid.get_velocities().numpy()
    assert all(map(math.isfinite, (rec.min(), rec.max(), local.min(), local.max(), v.min(), v.max())))
    in_target = (rec[:, :2] ** 2).sum(1) < 0.022**2
    in_source = (local[:, :2] ** 2).sum(1) < 0.022**2
    captured = in_target & (rec[:, 2] >= 0.005) & (rec[:, 2] <= 0.091)
    held = in_source & (local[:, 2] >= 0.005) & (local[:, 2] <= 0.091)
    table = ~held & ~captured & (rec[:, 2] + RECEIVER[2] < TABLE + 0.004)
    foam = sph.get_secondary_particles(env_id=0)
    if foam.kind.size:
        assert all(map(math.isfinite, (foam.positions.min(), foam.positions.max(), foam.radii.min(), foam.radii.max())))
        assert foam.radii.min() > 0 and 0 <= foam.kind.min() <= foam.kind.max() <= 3
    head = foam.positions[foam.kind == 3] - RECEIVER
    return {
        "active": int(active.sum()),
        "tilt_deg": tilt,
        "receiver_fraction": float(captured.mean()),
        "table_fraction": float(table.mean()),
        "source": int(held.sum()),
        "receiver": int(captured.sum()),
        "table": int(table.sum()),
        "inside_source_floor": int((in_source & (local[:, 2] >= 0) & (local[:, 2] < 0.004)).sum()),
        "below_target_floor": int((in_target & (rec[:, 2] < 0.004)).sum()),
        "wet": int((foam.kind == 0).sum()),
        "spray": int((foam.kind == 1).sum()),
        "bubble": int((foam.kind == 2).sum()),
        "carriers": len(head),
        "head": int((((head[:, :2] ** 2).sum(1) < 0.022**2) & (head[:, 2] >= 0.005) & (head[:, 2] <= 0.091)).sum()),
    }


@pytest.mark.parametrize("device", [d for d in get_devices() if d != "cpu"])
def test_beer_pour(device):
    with Scene(num_envs=1) as scene:
        rig = AlohaTabletop.declare(
            scene,
            substeps=8,
            dynamics=MujocoPhysicsOptions(
                solver="newton",
                integrator="implicitfast",
                cone="elliptic",
                impratio=1000,
                iterations=15,
                ls_iterations=100,
                multiccd=True,
            ),
        )
        glass = Path("assets/fluid/beer_glass.usda")
        source = scene.add_rigid(glass, name="source", initial_transform=(*SOURCE, 0, 0, 0, 1))
        target = scene.add_rigid(
            glass.with_name("beer_glass_receiver.usda"),
            name="receiver",
            static=True,
            initial_transform=(*RECEIVER, 0, 0, 0, 1),
        )
        r = 0.00103
        bounds = ((0.455, 0.125, TABLE), (0.66, 0.43, TABLE + 0.30))
        params = SecondaryParams(
            capacity=4096,
            radius=0.0007,
            trapped_air_limits=(0.0, 1.0),
            wave_crest_limits=(0.0, 1.0),
            kinetic_energy_limits=(0.0, 0.0001),
            seed=17,
            foamscale=1.0,
            trapped_air_rate=80.0,
            wave_crest_rate=80.0,
            impact_rate=68.0,
            impact_speed_limits=(0.05, 1.0),
            lifetime=(10.0, 18.0),
            drag_rate=80.0,
            execution="device" if device == "cpu" else "graph",
            dissolved_gas=DissolvedGasParams(
                nucleation_rate=27000.0, initial_concentration=5.2, threshold=3.0, gas_density=1.9
            ),
            foam_head=FoamHeadParams(
                nx=14,
                ny=14,
                cell_size=0.004,
                z_range=(0.004, 0.091),
                receiver_slot=0,
                spread_rate=4.0,
                max_height=0.025,
                initial_gas_fraction=0.40,
                drainage_rate=0.001,
                rupture_rate=0.0002,
            ),
            carriers=FoamCarrierParams(capacity=10240, spacing=0.0013, contact_iterations=2, density_iterations=2),
        )
        sph = scene.add_solver(
            DFSPHSolver(
                config=DFSPHConfig(
                    particle_radius=r,
                    viscosity=6.0e-6,
                    boundary_viscosity=3.0e-6,
                    surface_tension=0.048,
                    surface_tension_boundary=0.012,
                    xsph_coefficient=0.10,
                    xsph_boundary_coefficient=0.006,
                    substeps=8,
                    max_neighbors=128,
                    max_density_iterations=12,
                    max_divergence_iterations=8,
                    boundary_collision_mode="segment_sweep",
                    world_min=bounds[0],
                    world_max=bounds[1],
                    secondary=params,
                    secondary_roi_origin=(RECEIVER[0] - 0.028, RECEIVER[1] - 0.028, RECEIVER[2]),
                )
            )
        )
        sph.bind_boundary(target)
        sph.bind_boundary(source)
        liquid = scene.add_particles(
            name="beer",
            solver=sph,
            particle_radius=r,
            source=CylinderSampling(
                center=(SOURCE[0], SOURCE[1], SOURCE[2] + 0.035), radius=0.0195, height=0.052, spacing=2 * r
            ),
        )
        scene.finalize(device=device)

        # Interpolate the lip in world space; rotate the wrist about that edge. / 以世界坐标插值杯唇，腕部绕出液边缘转动。
        x, y = SOURCE[:2]
        path = ToolPath(
            (
                Waypoint(0, (x, y - 0.022, TABLE + 0.0913), 0.032, (0,)),
                Waypoint(0.6, (x, y - 0.022, TABLE + 0.0913), 0.032, (0,)),
                Waypoint(1.4, (x, y - 0.022, TABLE + 0.193), 0.032, (0,)),
                Waypoint(2.3, (x, 0.238, TABLE + 0.144), 0.032, (32,)),
                Waypoint(3.25, (x, 0.24, TABLE + 0.103), 0.032, (75,)),
                Waypoint(4.75, (x, 0.238, TABLE + 0.103), 0.032, (125,)),
                Waypoint(5.15, (x, 0.238, TABLE + 0.103), 0.032, (125,)),
                Waypoint(6.1, (x, 0.301, TABLE + 0.207), 0.032, (0,)),
                Waypoint(6.6, (x, 0.301, TABLE + 0.207), 0.032, (0,)),
            ),
            reference=(0, -0.022, 0.091 - 0.052),
            easing="quintic",
            euler_axes="x",
            degrees=True,
        )
        hand = rig.bind_gripper(tolerances=(0.002, 0.025))
        scene.reset(initial=hand.initial_state(*path.sample(0)))
        hand = rig.bind_gripper(tolerances=(0.003, 0.04))

        previous = _local_positions(source, liquid)
        peaks = [0, 0, 0, 0]
        peak_gas = 0
        for tick in range(1, 397):
            # Hold each 30 Hz drive command for two 60 Hz physics ticks. / 每条 30 Hz 指令维持两个 60 Hz 物理步。
            if tick % 2:
                t = (tick + 1) / 60
                pose, open_gap = path.sample(t)
                # Close the fingers linearly while the lip is stationary. / 杯唇静止时线性合爪。
                hand.track(pose, open_gap - 0.014 * min(1.0, max(0.0, (t - 0.12) / 0.36)))
            scene.step(dt=1 / 60)
            current = _local_positions(source, liquid)
            for old_frame, new_frame in zip(previous, current, strict=True):
                assert _floor_crossings(old_frame, new_frame) == 0, f"floor crossing at tick {tick}"
            previous = current
            row = _sample(source, liquid, sph, current)
            assert row["active"] == 6578
            assert row["inside_source_floor"] == row["below_target_floor"] == 0
            counts = row["wet"], row["spray"], row["bubble"], row["carriers"]
            peaks = list(map(max, peaks, counts))
            peak_gas = max(peak_gas, sum(counts[:3]))
            if tick in (212, 302, 396):
                print(f"tick={tick} {row}")
            if tick == 212:
                assert abs(row["tilt_deg"] - 75) < 4
            if tick == 302:
                assert abs(row["tilt_deg"] - 125) < 4

        print(f"peak wet/spray/bubble/carrier={peaks} simultaneous gas={peak_gas} floor crossings=0/0")
        assert all(peaks) and peak_gas < params.capacity and peaks[3] < params.carriers.capacity
        assert row["head"] >= 0.95 * row["carriers"] and row["head"] > 1000
        assert row["receiver_fraction"] >= 0.99 and row["table_fraction"] < 0.01
        assert row["source"] == 0
