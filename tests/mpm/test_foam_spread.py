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

"""Exercise the complete headless foam spread trajectory on a graph-capable device."""

from math import isfinite
from statistics import median, quantiles

import pytest
from ektro.tests.devices import get_devices
from scipy.spatial.transform import Rotation
from scipy.stats import binned_statistic_2d

from examples._common.aloha import AlohaTabletop
from lambdasim import (
    CylinderSampling,
    MPMLiteConfig,
    MPMLiteSolver,
    Scene,
    foam_material,
)
from lambdasim.kinematics import ToolPath, Waypoint

pytestmark = [pytest.mark.slow, pytest.mark.integration]

FLOOR = 0.84 + 0.012
TARGET = ((0.518, 0.582), (0.220, 0.308))
PITCH = 0.002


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


def _film(p):
    x, y, z = p.T
    top = 1000 * (z - FLOOR + PITCH / 2)
    envelope = binned_statistic_2d(x, y, top, statistic="max", bins=(16, 22), range=TARGET).statistic
    # Measure the film interior, away from its feathered start, sides and terminal bead.
    # 取固定的料带中段，避开起始薄边、侧边及末端料脊；厚度为每格粒子顶面距板面高度。
    interior = envelope[5:11, 4:15]
    occupied = interior[interior > 0].tolist()
    q1, p50, q3 = quantiles(occupied, n=4, method="inclusive")
    coverage = float((envelope > 0).mean())
    length = 1000 * float(y.max() - y.min() + PITCH)
    print(f"length_mm={length:.2f} coverage={coverage:.2%} interior_p50_mm={p50:.2f} Q1..Q3_mm={q1:.2f}..{q3:.2f}")
    return length, coverage, p50, q3 - q1, len(occupied) / interior.size, envelope


def _observe(tick, *, paste, blade, samples):
    # Check the bottom throughout the motion; read the full velocity and activity only at checkpoints.
    # 逐步检查是否穿板，几个计分时刻再检查全部速度与活动标志。
    p = paste.get_positions().numpy()
    if p[:, 2].min() < FLOOR:
        raise RuntimeError(f"Paste penetrated the plate at tick {tick}: min_z={p[:, 2].min():.6f}")
    # Score the settled puck and the unloaded film. / 比较沉降料坯与撤刀后料带。
    if tick in (144, 528):
        particle_health(paste)
        print(f"tick={tick} ", end="")
        samples[tick] = _film(p)
    # Measure actual gap along the stroke, including servo lag. / 取整个推程的实测刮口间隙，含伺服滞后。
    if 234 <= tick <= 372:
        pose = blade.get_link_poses().numpy()[0, 0]
        tip = pose[:3] + Rotation.from_quat(pose[3:]).apply((0, 0, -0.032))
        samples["gap"].append(1000 * (tip[2] - FLOOR))
        samples["stroke"].append(1000 * tip[1])
    # Start the drift gauge after vertical withdrawal. / 垂直撤刀后开始测量静置漂移。
    if tick == 454:
        samples["lifted"] = p.copy()


@pytest.mark.parametrize("device", [d for d in get_devices() if d != "cpu"])
def test_foam_spread(device):
    x = 0.55
    park = (x, 0.200, FLOOR + 0.0002)
    with Scene(num_envs=1) as scene:
        rig = AlohaTabletop.declare(scene)
        mat = foam_material(youngs_modulus=3.75e4, poissons_ratio=0.25, density=1000.0, power=1.0, viscosity=180.0)
        solid = scene.add_solver(
            MPMLiteSolver(
                MPMLiteConfig(
                    grid_spacing=0.004,
                    grid_origin=(0.470, 0.150, FLOOR - 0.018),
                    grid_resolution=(40, 52, 40),
                    materials=(mat,),
                    max_substep_dt=0.00014,
                    max_substeps=64,
                    sdf_voxel_size=0.002,
                    execution="graph",
                )
            )
        )
        board = scene.add_box(
            "board",
            pos=(x, 0.260, FLOOR - 0.006),
            half_extents=(0.068, 0.088, 0.006),
            static=True,
            color=(0.045, 0.063, 0.080),
        )
        # No-slip substrate and separate blade: deposited paste can stay behind on withdrawal.
        # 底板采用无滑移边界，刮片采用分离边界，使已涂料带留在板上。
        solid.bind_boundary(board, mode=1, thickness=0.0024)
        (xmin, xmax), (ymin, ymax) = TARGET
        strip = scene.add_box(
            "coating_target",
            pos=(x, (ymin + ymax) / 2, FLOOR + 0.00004),
            half_extents=((xmax - xmin) / 2, (ymax - ymin) / 2, 0.00004),
            static=True,
            color=(0.041, 0.20, 0.22),
        )
        strip.set_contact_properties(collision_enabled=False)
        blade = scene.add_box(
            "blade",
            pos=(*park[:2], park[2] + 0.032),
            half_extents=(0.032, 0.009, 0.032),
            mass=0.040,
            color=(0.43, 0.57, 0.64),
        )
        solid.bind_boundary(blade, mode=2, friction=0.10, thickness=0.0020)
        source = CylinderSampling(
            center=(x, 0.244, FLOOR + 0.012), radius=0.022, height=0.020, spacing=PITCH, density=1000.0
        )
        paste = scene.add_particles(name="paste", solver=solid, source=source)
        scene.finalize(device=device)

        high, low, ap = FLOOR + 0.056, FLOOR + 0.009, 0.003
        y0, y1 = 0.209, 0.287
        clear = (*park[:2], high)
        start = (x, y0, low)
        end = (x, y1, low)
        path = ToolPath(
            (
                Waypoint(0, park, 0.025),
                Waypoint(36, park, ap),
                Waypoint(96, clear, ap),
                Waypoint(144, (x, y0, high), ap),
                Waypoint(198, start, ap),
                Waypoint(234, start, ap),
                Waypoint(372, end, ap),
                Waypoint(390, end, ap),
                Waypoint(454, (x, y1, high), ap),
                Waypoint(504, clear, ap),
                Waypoint(528, clear, ap),
            ),
            reference=(0, 0, -0.049),
            wrist_rotation=Rotation.from_euler("y", 90, degrees=True),
        )
        hand = rig.bind_gripper()
        # Only reset the open hand; contacts carry the free tool. / 仅初始化张开的手爪，之后由接触搬运自由工具。
        scene.reset(initial=hand.initial_state(*path.sample(0)))

        samples = {"gap": [], "stroke": []}
        for tick in range(1, 529):
            hand.track(*path.sample(tick))
            scene.step(dt=1 / 120)
            _observe(tick, paste=paste, blade=blade, samples=samples)

        p = paste.get_positions().numpy()
        spill = ((abs(p[:, 0] - x) > 0.068) | (abs(p[:, 1] - 0.260) > 0.088)).mean()
        drift = 1000 * (((p - samples["lifted"]) ** 2).sum(axis=1).mean() ** 0.5)
        gap = samples["gap"]
        before, after = samples[144], samples[528]
        length, coverage, p50, iqr, continuity, envelope = after
        ridge = envelope[5:11, 18:21]
        ridge_p50 = median(ridge[ridge > 0].tolist())
        overspread = ((p[:, 0] < xmin) | (p[:, 0] > xmax) | (p[:, 1] < ymin) | (p[:, 1] > ymax)).mean()
        stroke = samples["stroke"][-1] - samples["stroke"][0]
        print(
            f"actual_stroke_mm={stroke:.2f} blade_gap_mm={min(gap):.2f}..{max(gap):.2f} median={median(gap):.2f} "
            f"interior_coverage={continuity:.2%} terminal_ridge_p50_mm={ridge_p50:.2f} "
            f"off_strip={overspread:.2%} below_plate=0 off_board={spill:.2%} rest_rms_mm={drift:.2f}"
        )
        # Require transport, continuous deposition, a raised terminal bead and stability after withdrawal.
        # 须实际输运并连续铺展，末端有高于料带的料脊，撤刀后漂移小于一个粒距。
        if length < before[0] + 20 or coverage < before[1] + 0.20 or continuity < 1.0 or spill >= 0.01:
            raise RuntimeError("Foam coverage failed acceptance")
        # Three particle layers must fit in the film, and the IQR must stay within one MPM cell.
        # 料带须容纳三层粒子，厚度四分位距须在一个 MPM 网格以内。
        if not 6 <= p50 <= 12 or iqr >= 4 or ridge_p50 < p50 + 2 or drift >= 1000 * PITCH:
            raise RuntimeError("Foam profile failed acceptance")
        # Validate the motion of the grasped body, not just its Cartesian command. / 验收夹持刚体的实测运动。
        if min(gap) < 7 or max(gap) > 10 or stroke < 72:
            raise RuntimeError("Blade did not traverse the strip at the required gap")
