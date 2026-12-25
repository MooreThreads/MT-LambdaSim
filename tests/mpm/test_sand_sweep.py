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

"""Exercise the complete headless sand sweep trajectory on a graph-capable device."""

from math import isfinite

import pytest
from ektro.tests.devices import get_devices
from scipy.spatial.transform import Rotation

from examples._common.aloha import AlohaTabletop
from lambdasim import (
    HeapSampling,
    MPMLiteConfig,
    MPMLiteSolver,
    Scene,
    sand_material,
)
from lambdasim.kinematics import ToolPath, Waypoint

pytestmark = [pytest.mark.slow, pytest.mark.integration]

FLOOR = 0.84 + 0.012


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


def _score(p, bounds):
    xmin, xmax, ymin, ymax, target = bounds
    in_tray = (xmin <= p[:, 0]) & (p[:, 0] <= xmax) & (ymin <= p[:, 1]) & (p[:, 1] <= ymax) & (p[:, 2] >= FLOOR)
    # Count all seeded grains in the denominator, including any that leave the tray.
    # 分母始终是全部初始颗粒数，逃逸颗粒不能抬高成功率。
    return (
        float((in_tray & (p[:, 1] < target)).mean()),
        float((in_tray & (p[:, 1] >= target)).mean()),
        float((~in_tray).mean()),
    )


def _observe_sweep(tick, *, scores, sand, bounds, paddle):
    # Score the entire dark floor at the same three unloaded checkpoints, not just the tool footprint.
    # 三次均在卸载状态统计整片深色盘底，不只看推板正下方。
    if tick in (132, 396, 768):
        cleared_zone, target, outside = _score(particle_health(sand), bounds)
        scores[tick] = cleared_zone, target, outside
        print(
            f"tick={tick} cleared_zone={cleared_zone:.2%} clearance={1 - cleared_zone / scores[132][0]:.2%} "
            f"target={target:.2%} outside={outside:.2%}",
            flush=True,
        )
    # Read the free rigid tool, not its commanded IK target. / 读取自由刚体实测位置，而非 IK 指令。
    if tick in (204, 336, 516, 648):
        pose = paddle.get_link_poses().numpy()[0, 0]
        tip = pose[:3] + Rotation.from_quat(pose[3:]).apply((0, 0, -0.032))
        scores[tick] = tip[1]
        print(f"tick={tick} paddle_y={tip[1]:.5f} gap_mm={1000 * (tip[2] - FLOOR):.2f}", flush=True)


@pytest.mark.parametrize("device", [d for d in get_devices() if d != "cpu"])
def test_sand_sweep(device):
    with Scene(num_envs=1) as scene:
        rig = AlohaTabletop.declare(scene)
        mat = sand_material(youngs_modulus=3.75e4, poissons_ratio=0.25, friction_angle_deg=32, density=1000.0)
        config = MPMLiteConfig(
            grid_spacing=0.006,
            grid_origin=(0.466, 0.154, FLOOR - 0.021),
            grid_resolution=(28, 38, 32),
            materials=(mat,),
            max_substep_dt=0.0002,
            max_substeps=48,
            sdf_voxel_size=0.003,
            execution="graph",
        )
        solid = scene.add_solver(MPMLiteSolver(config))
        cx, cy = 0.55, 0.266
        # Interior edges define both the physical tray and the scoring rectangle.
        # 用盘壁内沿统一定义物理范围与目标色带的计分范围。
        hx, hy = 0.060, 0.082
        wall, lip = 0.006, 0.009
        tray = {"static": True, "color": (0.050, 0.085, 0.12)}
        wall_contact = {"mode": 2, "friction": 0.30, "thickness": 0.0035}
        base = scene.add_box(
            "base", pos=(cx, cy, FLOOR - wall), half_extents=(hx + 2 * wall, hy + 2 * wall, wall), **tray
        )
        solid.bind_boundary(base, **wall_contact)
        left = scene.add_box(
            "left", pos=(cx - hx - wall, cy, FLOOR + lip), half_extents=(wall, hy + 2 * wall, lip), **tray
        )
        solid.bind_boundary(left, **wall_contact)
        right = scene.add_box(
            "right", pos=(cx + hx + wall, cy, FLOOR + lip), half_extents=(wall, hy + 2 * wall, lip), **tray
        )
        solid.bind_boundary(right, **wall_contact)
        near = scene.add_box("near", pos=(cx, cy - hy - wall, FLOOR + lip), half_extents=(hx, wall, lip), **tray)
        solid.bind_boundary(near, **wall_contact)
        far = scene.add_box("far", pos=(cx, cy + hy + wall, FLOOR + lip), half_extents=(hx, wall, lip), **tray)
        solid.bind_boundary(far, **wall_contact)
        start = 0.277
        band = scene.add_box(
            "target",
            pos=(cx, 0.5 * (start + cy + hy), FLOOR + 0.0001),
            half_extents=(hx, 0.5 * (cy + hy - start), 0.0001),
            static=True,
            color=(0.04, 0.48, 0.45),
        )
        band.set_contact_properties(collision_enabled=False)
        x, y0, y1 = 0.55, 0.206, 0.295
        park = (x - 0.012, 0.202, FLOOR + 0.0002)
        paddle = scene.add_box(
            "paddle",
            pos=(*park[:2], park[2] + 0.032),
            half_extents=(0.030, 0.007, 0.032),
            mass=0.041,
            color=(0.80, 0.84, 0.92),
        )
        solid.bind_boundary(paddle, mode=2, friction=0.40, thickness=0.0040)
        # Overlapping heaps share one jittered lattice. / 多撮沙共用一张抖动格点，不重复播种。
        sand = scene.add_particles(
            name="sand",
            solver=solid,
            render_mode="particles",
            particle_radius=0.00122,
            source=HeapSampling(
                heaps=((-5, -2, 7, 6, 10), (3, 3, 6, 5, 8), (9, -3, 4, 4, 5), (-11, 4, 3, 4, 4)),
                spacing=0.0025,
                origin=(x, 0.249, FLOOR + 0.15 * 0.0025),
                jitter=0.12,
                seed=73,
                density=1000.0,
            ),
        )
        bounds = cx - hx, cx + hx, cy - hy, cy + hy, start
        scene.finalize(device=device)

        high, low, ap = FLOOR + 0.062, FLOOR + 0.0012, 0.0025
        # Offset the return stroke towards the outlying heaps on the right.
        # 第一遍清主体，抬板回位后向右偏移，第二遍收拢边缘小撮。
        a, b = park[0], x + 0.008
        raised = (*park[:2], high)
        start_a = (a, y0, low)
        end_a = (a, y1, low)
        start_b = (b, y0, low)
        end_b = (b, y1, low)
        path = ToolPath(
            (
                Waypoint(0, park, 0.025),
                Waypoint(36, park, ap),
                Waypoint(96, raised, ap),
                Waypoint(132, (a, y0, high), ap),
                Waypoint(192, start_a, ap),
                Waypoint(204, start_a, ap),
                Waypoint(324, end_a, ap),
                Waypoint(336, end_a, ap),
                Waypoint(396, (a, y1, high), ap),
                Waypoint(450, (b, y0, high), ap),
                Waypoint(504, start_b, ap),
                Waypoint(516, start_b, ap),
                Waypoint(636, end_b, ap),
                Waypoint(648, end_b, ap),
                Waypoint(708, (b, y1, high), ap),
                Waypoint(744, raised, ap),
                Waypoint(768, raised, ap),
            ),
            reference=(0, 0, -0.049),
            wrist_rotation=Rotation.from_euler("y", 90, degrees=True),
        )
        hand = rig.bind_gripper()
        # Only reset the open hand; contacts carry the free tool. / 仅初始化张开的手爪，之后由接触搬运自由工具。
        scene.reset(initial=hand.initial_state(*path.sample(0)))

        scores = {}
        initial_top = sand.get_positions().numpy()[:, 2].max()
        for tick in range(1, 769):
            hand.track(*path.sample(tick))
            scene.step(dt=1 / 120)
            p = sand.get_positions().numpy()
            assert not _score(p, bounds)[2], f"grains outside tray at tick {tick}"
            if tick == 132:
                assert p[:, 2].max() < initial_top
            _observe_sweep(tick, scores=scores, sand=sand, bounds=bounds, paddle=paddle)

        strokes = (scores[336] - scores[204], scores[648] - scores[516])
        print(f"measured_strokes_mm=({1000 * strokes[0]:.2f}, {1000 * strokes[1]:.2f})")
        # Both strokes must transport sand; the final dark area must be substantially clear.
        # 两遍均须实际输送沙粒，最终深色区域须明显清空。
        assert min(strokes) >= 0.080
        assert scores[132][1] < scores[396][1] <= scores[768][1]
        # Vulkan rounding leaves slightly less clearance and the second pass can plateau.
        minimum_clearance = 0.80 if str(device).startswith("vulkan") else 0.85
        assert scores[768][1] >= minimum_clearance
        assert 1 - scores[768][0] / scores[132][0] >= minimum_clearance
