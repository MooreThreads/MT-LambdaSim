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

"""Exercise the complete headless stamp recovery trajectory on a graph-capable device."""

from dataclasses import dataclass
from math import isfinite

import pytest
from ektro.tests.devices import get_devices
from scipy.spatial.transform import Rotation

from examples._common.aloha import AlohaTabletop
from lambdasim import (
    BoxSampling,
    MPMLiteConfig,
    MPMLiteSolver,
    ParticleEntity,
    Scene,
    elastic_material,
    von_mises_material,
)
from lambdasim.kinematics import ToolPath, Waypoint

pytestmark = [pytest.mark.slow, pytest.mark.integration]

FLOOR = 0.84 + 0.012


def _surface_z(p, y):
    # Measure the upper envelope inside the central half-footprint, in world coordinates.
    # 在世界坐标中测量压头中心区域的表面高度，不跟踪已被挤离的粒子。
    center = (abs(p[:, 0] - 0.55) <= 0.007) & (abs(p[:, 1] - y) <= 0.004)
    return float(p[center, 2].max())


def particle_health(entity):
    p = entity.get_positions().numpy()
    v = entity.get_velocities().numpy()
    finite = all(map(isfinite, (p.min(), p.max(), v.min(), v.max())))
    active = int(entity.get_active().numpy().sum())
    print(f"{entity.path}: active={active}/{len(p)} nonfinite={not finite} min_z={p[:, 2].min():.6f}")
    # Reject lost or nonfinite particles. / 不接受消失或非有限粒子。
    if not finite or active != len(p):
        raise RuntimeError(f"Invalid particle state: {entity.path}")
    return p


@dataclass
class StampGauge:
    """Measure the face stroke and surface height relative to the settled specimen."""

    block: ParticleEntity
    center_y: float
    baseline: float = 0.0
    lowest_face: float = float("inf")
    loaded_z: float = 0.0
    recovered_z: float = 0.0
    max_below: int = 0

    def sample(self, phase, face_z):
        p = self.block.get_positions().numpy()
        self.max_below = max(self.max_below, int((p[:, 2] < FLOOR).sum()))
        # Use the physical face minimum, including actuator lag during reversal.
        # 用实测压头最低点计算压深，涵盖执行器在换向时的滞后。
        if phase == 0:
            self.baseline = _surface_z(p, self.center_y)
        if 0 <= phase <= 168 and face_z < self.lowest_face:
            self.lowest_face = face_z
            self.loaded_z = _surface_z(p, self.center_y)
        # Sample both materials after the same withdrawal and rest time.
        # 两块材料都在相同的撤离、静置时间后测量。
        if phase == 168:
            self.recovered_z = _surface_z(p, self.center_y)

    def report(self):
        particle_health(self.block)
        stroke = 1000 * (self.baseline - self.lowest_face)
        loaded = 1000 * (self.baseline - self.loaded_z)
        residual = 1000 * (self.baseline - self.recovered_z)
        print(
            f"{self.block.path}: press={stroke:.2f} mm loaded_dent={loaded:.2f} mm residual={residual:.2f} mm "
            f"max_below_plate_top={self.max_below}"
        )
        # Reject floor penetration and a missed indentation. / 检查穿底和未有效压入。
        if self.max_below or loaded < 8:
            raise RuntimeError(f"Invalid indentation of {self.block.path}")
        return stroke, residual


@pytest.mark.parametrize("device", [d for d in get_devices() if d != "cpu"])
def test_stamp_recovery(device):
    a, b = (0.222, 0.307)
    park = (0.594, 0.264, FLOOR + 0.0002)
    high, low, ap = FLOOR + 0.059, FLOOR + 0.0175, 0.003
    props = {"youngs_modulus": 3.75e4, "poissons_ratio": 0.25, "density": 1000.0}
    with Scene(num_envs=1) as scene:
        rig = AlohaTabletop.declare(scene)
        floor = scene.add_box(
            "anvil",
            pos=(0.557, 0.264, FLOOR - 0.006),
            half_extents=(0.073, 0.084, 0.006),
            static=True,
            color=(0.09, 0.13, 0.18),
        )
        stamp = scene.add_box(
            "stamp",
            pos=(park[0], park[1], park[2] + 0.032),
            half_extents=(0.014, 0.009, 0.032),
            mass=0.038,
            color=(0.78, 0.81, 0.87),
        )
        config = MPMLiteConfig(
            grid_spacing=0.005,
            grid_origin=(0.4725, 0.1545, FLOOR - 0.024),
            grid_resolution=(36, 44, 40),
            materials=(elastic_material(**props), von_mises_material(**props, yield_stress=1.5e3)),
            max_substep_dt=0.00014,
            max_substeps=64,
            sdf_voxel_size=0.0025,
            execution="graph",
        )
        solid = scene.add_solver(MPMLiteSolver(config))
        solid.bind_boundary(floor, mode=2, friction=0.55, thickness=0.0015)
        solid.bind_boundary(stamp, mode=2, friction=0.30, thickness=0.005)
        blocks = []
        for y, name, slot in ((a, "elastic", 0), (b, "von_mises", 1)):
            block = scene.add_particles(
                name=name,
                solver=solid,
                source=BoxSampling(
                    lower=(0.526, y - 0.021, FLOOR + 0.0015),
                    upper=(0.574, y + 0.021, FLOOR + 0.0315),
                    spacing=0.003,
                    density=1000.0,
                    material_slot=slot,
                ),
            )
            blocks.append(StampGauge(block, y))
        scene.finalize(device=device)

        hold = (*park[:2], high)
        hover_a = (0.55, a, high)
        press_a = (0.55, a, low)
        hover_b = (0.55, b, high)
        press_b = (0.55, b, low)
        clear = (0.507, 0.264, high)
        path = ToolPath(
            (
                Waypoint(0, park, 0.025),
                Waypoint(36, park, ap),
                Waypoint(90, hold, ap),
                Waypoint(156, hover_a, ap),
                Waypoint(192, hover_a, ap),
                Waypoint(252, press_a, ap),
                Waypoint(276, press_a, ap),
                Waypoint(336, hover_a, ap),
                Waypoint(360, hover_a, ap),
                Waypoint(432, hover_b, ap),
                Waypoint(468, hover_b, ap),
                Waypoint(528, press_b, ap),
                Waypoint(552, press_b, ap),
                Waypoint(612, hover_b, ap),
                Waypoint(636, hover_b, ap),
                Waypoint(690, clear, ap),
                Waypoint(720, clear, ap),
            ),
            reference=(0, 0, -0.049),
            wrist_rotation=Rotation.from_euler("y", 90, degrees=True),
        )
        hand = rig.bind_gripper()
        # Only reset the open hand; contacts carry the free tool. / 仅初始化张开的手爪，之后由接触搬运自由工具。
        scene.reset(initial=hand.initial_state(*path.sample(0)))

        for tick in range(1, 721):
            hand.track(*path.sample(tick))
            scene.step(dt=1 / 120)
            pose = stamp.get_link_poses().numpy()[0, 0]
            face_z = pose[2] + Rotation.from_quat(pose[3:]).apply((0, 0, -0.032))[2]
            blocks[0].sample(tick - 192, face_z)
            blocks[1].sample(tick - 468, face_z)

        (press_a, dent_a), (press_b, dent_b) = map(StampGauge.report, blocks)
        # Require a matched stroke and an observable difference greater than one grid cell.
        # 实际行程须匹配，塑性残余凹深要比弹性块多一个网格以上。
        if min(press_a, press_b) < 9 or abs(press_a - press_b) > 1 or abs(dent_a) > 2.5 or dent_b - dent_a < 6:
            raise RuntimeError("Matched-stroke recovery comparison failed")
