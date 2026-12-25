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

"""Exercise the complete headless powder transfer trajectory on a graph-capable device."""

from math import isfinite

import pytest
from ektro.tests.devices import get_devices
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from examples._common.aloha import AlohaTabletop
from lambdasim import (
    AssetFilter,
    CylinderSampling,
    MPMLiteConfig,
    MPMLiteSolver,
    Scene,
    sand_material,
)
from lambdasim.kinematics import ToolPath, Waypoint

pytestmark = [pytest.mark.slow, pytest.mark.integration]

BENCH = 0.84 + 0.012
JAR = (0.562, 0.246)
CUP = (0.647, 0.266)
PARK = (0.604, 0.162)


def _inside(p, center, radius, low, high):
    return (
        ((p[:, 0] - center[0]) ** 2 + (p[:, 1] - center[1]) ** 2 <= radius**2)
        & (p[:, 2] >= BENCH + low)
        & (p[:, 2] <= BENCH + high)
    )


class Sample:
    """Measure transport in the moving spoon frame and retention in the stationary vessel frames."""

    def __init__(self, powder, spoon):
        self.powder, self.spoon = powder, spoon
        initial = powder.get_positions().numpy()
        self.count = len(initial)
        self.volumes = powder.read("rest_volume").numpy().reshape(-1)
        self.settled = self.peak = self.max_below = 0
        self.min_z = float("inf")
        self.carried = None
        self.in_transit = None
        self.persistent_bottom = None
        self.entered = _inside(initial, CUP, 0.029, 0.0083, 0.088)
        self.cup_escape_peak = self.glass_base_peak = self.jar_base_peak = 0
        # Interior loft stations (axial coordinate, width, centre height and lateral rise, in mm).
        # 从实物网格的截面参数重建勺斗有效内表面，薄钢片背面下方的粒子不算入勺内。
        self.section = interp1d(
            (-18.5, -16.5, -13.5, -10, -6, -2, 2, 6, 10, 13.5, 16.4, 18.7, 20.3, 21.2),
            (
                (3.75, 5.25, 7.5, 9.85, 11.6, 12.6, 12.95, 12.8, 12.04, 10.7, 8.95, 6.7, 4.42, 2.2),
                (12.15, 9.35, 6.1, 3.2, 1.55, 0.88, 0.68, 0.85, 1.45, 2.65, 4.15, 5.84, 7.15, 8.08),
                (1.1, 2.2, 3.8, 5.6, 6.85, 7.45, 7.55, 7.25, 6.45, 5.3, 3.9, 2.4, 1.14, 0.35),
            ),
        )

    def measure(self, tick):
        p = self.powder.get_positions().numpy()
        v = self.powder.get_velocities().numpy()
        active = int(self.powder.get_active().numpy().sum())
        # Check every physics tick, even when this tick is not rendered. / 每个物理步都检查，包括未渲染的步。
        assert active == self.count, f"lost particles at tick {tick}"
        assert all(map(isfinite, (p.min(), p.max(), v.min(), v.max()))), f"nonfinite powder at tick {tick}"
        self.min_z = min(self.min_z, float(p[:, 2].min()))
        self.max_below = max(self.max_below, int((p[:, 2] < BENCH).sum()))
        jar = _inside(p, JAR, 0.038, 0.0053, 0.0523)
        # Record the unloaded bed before entry. / 入罐前记录沉降后的粉床。
        if tick == 120:
            self.settled = int(jar.sum())
        pose = self.spoon.get_link_poses().numpy()[0, 0]
        local = Rotation.from_quat(pose[3:]).inv().apply(p - pose[:3])
        # Restrict the load to grains over the bowl, after its sole clears the jar lip.
        # 仅在勺底越过罐沿后，统计勺斗轮廓上方的颗粒。
        axial, lateral, height = local.T * 1000
        width, center, rise = self.section(axial.clip(-18.5, 21.2))
        y2 = (lateral / (1.055 * width)) ** 2
        toe_rise = (axial - 7).clip(0, 14.2) / 7
        surface = center + toe_rise + 1.32 * rise * (0.3 * y2 + 0.7 * y2**2) + 0.55 * (1 - y2).clip(0, 1) ** 0.5
        bowl = (axial >= -18.5) & (axial <= 21.2) & (y2 <= 1) & (height >= surface) & (height <= 23)
        if 318 <= tick <= 520 and pose[2] > BENCH + 0.059:
            self.peak = max(self.peak, int(bowl.sum()))
        # Slot order is fixed (no particle reordering). Trace this airborne payload to the receiver.
        # 粒子未重新排序，离罐时记录的粒子可与最终杯内粒子逐个匹配。
        if tick == 430:
            self.in_transit = bowl.copy()
        # The same grains must reach the receiver in the bowl and land during the pour.
        # 追踪同一批粒子，必须随勺到达杯口，并在侧翻后留在杯底。
        if tick == 520:
            self.carried = self.in_transit & bowl
        cup = _inside(p, CUP, 0.029, 0.0041, 0.0953) | _inside(p, CUP, 0.0324, 0.0083, 0.0953)
        bottom = cup & (p[:, 2] <= BENCH + 0.026)
        # Require a settled deposit throughout the last quarter second. / 要求最后四分之一秒粉末持续留在杯底。
        if tick == 774:
            self.persistent_bottom = bottom.copy()
        elif tick > 774:
            self.persistent_bottom &= bottom
        self.entered |= _inside(p, CUP, 0.029, 0.0083, 0.088)
        escaped = self.entered & ~_inside(p, CUP, 0.0358, 0.0, 0.096)
        self.cup_escape_peak = max(self.cup_escape_peak, int(escaped.sum()))
        self.glass_base_peak = max(self.glass_base_peak, int(_inside(p, CUP, 0.029, 0.0, 0.0041).sum()))
        self.jar_base_peak = max(self.jar_base_peak, int(_inside(p, JAR, 0.036, 0.0, 0.0053).sum()))
        # Reading the spoon body exposes grasp slip and arm lag. / 读取自由勺体可查出滑脱和跟踪误差。
        if tick in (40, 120, 216, 276, 308, 372, 430, 520, 590, 638, 804):
            print(
                f"tick={tick} spoon_xyz={pose[:3].round(4)} jar={jar.sum()} "
                f"bowl={bowl.sum()} cup_bottom={bottom.sum()}",
                flush=True,
            )
        # Count table spills separately from airborne or unaccounted grains. / 台面洒粉与悬空及未归类粒子分开统计。
        if tick == 804:
            self.check_deposit(p, v, active, jar, cup, bottom)

    def check_deposit(self, p, v, active, jar, cup, bottom):
        # Separate the mound above the lip and grains on the mat from the submerged glass/ceramic solids.
        # 罐沿上方的粉堆、台垫洒粉和钻入容器底壁的粒子分别统计。
        mound = _inside(p, JAR, 0.044, 0.0523, 0.064) & ~jar
        jar_floor = _inside(p, JAR, 0.036, 0, 0.0053)
        cup_floor = _inside(p, CUP, 0.029, 0, 0.0041)
        outer_jar = _inside(p, JAR, 0.044, 0, 0.064)
        outer_cup = _inside(p, CUP, 0.0358, 0, 0.096)
        spill = ~outer_jar & ~outer_cup & (p[:, 2] >= BENCH) & (p[:, 2] <= BENCH + 0.012)
        other = self.count - int((jar | cup | mound | spill | jar_floor | cup_floor).sum())
        traced = int((self.persistent_bottom & self.carried).sum())
        stable_ml = 1e6 * self.volumes[self.persistent_bottom].sum()
        # A stalled solver can leave finite but fast grains apparently suspended at the destination.
        # 求解停滞时粒子即便有限，也可能悬停在目标上方，因此另测杯底均方根速度。
        rms = (float((v[bottom] ** 2).sum()) / max(1, int(bottom.sum()))) ** 0.5
        print(
            f"active={active}/{self.count} nonfinite=False below_bench_peak={self.max_below} min_z={self.min_z:.6f} "
            f"settled_jar={self.settled} lifted_spoon_peak={self.peak} final_jar={jar.sum()} "
            f"cup={cup.sum()} ({cup.mean():.2%}) cup_bottom={bottom.sum()} "
            f"stable_bottom={self.persistent_bottom.sum()} "
            f"stable_rest_ml={stable_ml:.3f} transferred_at_430={self.in_transit.sum()} "
            f"arrived_with_spoon={self.carried.sum()} poured_to_bottom={traced} cup_rms_speed_m_s={rms:.5f} "
            f"deposit_rest_ml={1e6 * self.volumes[bottom].sum():.3f} "
            f"table_spill={spill.sum()} ({spill.mean():.2%}) jar_mound_above_lip={mound.sum()} "
            f"jar_base_peak={self.jar_base_peak} glass_base_peak={self.glass_base_peak} "
            f"escaped_cup_peak={self.cup_escape_peak} other={other}",
            flush=True,
        )
        # Check transport and pouring separately so a spill during approach cannot pass for a pour.
        # 分开检验转运和倾倒，防止提前流下的颗粒被误报为成功倾倒。
        # This analytical spoon targets a half-millilitre dose, not the large scoop's 2 mL dose.
        # 本取样勺验收线为稳定留样 0.5 mL，与大勺的 2 mL 指标分开。
        assert self.max_below == self.jar_base_peak == self.cup_escape_peak == 0
        # Allow one transient grain inside the glass base band on numerically different backends.
        assert self.glass_base_peak <= 1
        assert self.settled >= 0.99 * self.count
        assert self.peak >= 60
        assert self.carried.sum() >= 0.65 * self.in_transit.sum()
        assert traced >= max(45, 0.75 * self.carried.sum())
        assert rms <= 0.025 and stable_ml >= 0.5
        assert spill.mean() <= 0.01 and other <= 0.005 * self.count


@pytest.mark.parametrize("device", [d for d in get_devices() if d != "cpu"])
def test_powder_transfer(device):
    if str(device).startswith("vulkan"):
        pytest.skip("Vulkan eager backend has up to 4 transient cup-escape grains (0.03% of 12312)")
    with Scene(num_envs=1) as scene:
        rig = AlohaTabletop.declare(scene, table={"pos": (0.81, 0.29, 0.84), "length": 0.82}, substeps=16)
        bench = scene.add_box(
            "bench_mat",
            pos=(0.552, 0.255, BENCH - 0.006),
            half_extents=(0.132, 0.161, 0.006),
            static=True,
            color=(0.077, 0.10, 0.14),
        )
        jar = scene.add_rigid(
            "assets/mpm/powder_jar.usda",
            name="jar",
            static=True,
            initial_transform=(*JAR, BENCH + 0.0003, 0, 0, 0, 1),
        )
        cup = scene.add_rigid(
            "assets/fluid/beaker_250ml.usda",
            name="beaker",
            static=True,
            initial_transform=(*CUP, BENCH + 0.0003, 0, 0, 0, 1),
        )
        # A narrow saddle supports the shank while leaving the flat tail free for the jaws.
        # 窄支座托住细杆，尾铲两侧留给夹爪。
        scene.add_box(
            "rest",
            pos=(PARK[0] - 0.078, PARK[1], BENCH + 0.0182),
            half_extents=(0.002, 0.009, 0.0182),
            static=True,
            color=(0.17, 0.22, 0.24),
        )
        spoon = scene.add_rigid(
            "assets/mpm/lab_spoon.usda", name="spoon", initial_transform=(*PARK, BENCH + 0.0004, 0, 0, 0, 1)
        )
        material = sand_material(youngs_modulus=3.75e4, poissons_ratio=0.25, friction_angle_deg=35, density=1000)
        config = MPMLiteConfig(
            grid_spacing=0.0032,
            grid_origin=(0.402, 0.073, BENCH - 0.026),
            grid_resolution=(94, 110, 104),
            materials=(material,),
            max_substep_dt=0.00009,
            max_substeps=96,
            sdf_voxel_size=0.0016,
            execution="graph",
        )
        solid = scene.add_solver(MPMLiteSolver(config))
        solid.bind_boundary(bench, mode=2, friction=0.42, thickness=0.0030)
        # The bowl cavity and the glass interior must stay open; MuJoCo convex hulls are for rigid contact only.
        # 勺斗和杯口必须保持开放；MuJoCo 凸包只用于刚体接触。
        solid.bind_boundary(jar, filter=AssetFilter(root="/Jar/shell"), mode=2, friction=0.40, thickness=0.0030)
        solid.bind_boundary(
            spoon, filter=AssetFilter(root="/Spoon/fluid_collision"), mode=2, friction=0.40, thickness=0.0040
        )
        solid.bind_boundary(
            cup, filter=AssetFilter(root="/Vessel/fluid_collision"), mode=2, friction=0.38, thickness=0.0030
        )
        powder = scene.add_particles(
            name="powder",
            solver=solid,
            render_mode="particles",
            particle_radius=0.00098,
            source=CylinderSampling(
                center=(JAR[0] + 0.003, JAR[1], BENCH + 0.027),
                radius=0.027,
                height=0.034,
                spacing=0.00185,
                density=1000,
            ),
        )
        scene.finalize(device=device)

        # Knots specify bowl position [m], pitch and shaft roll [deg], and finger opening [m].
        # 轨迹点指定勺斗位置、俯仰角、绕杆侧翻角，以及指爪开度。
        a, b = JAR
        c, d = CUP
        x, y = PARK
        path = ToolPath(
            (
                Waypoint(-60, (x, y, BENCH + 0.043), 0.024, (22, 0, -22)),
                Waypoint(-38, (x, y, BENCH + 0.043), 0.024, (22, 0, -22)),
                Waypoint(0, (x, y, BENCH + 0.0004), 0.024, (22, 0, -22)),
                Waypoint(40, (x, y, BENCH + 0.0004), 0.003, (22, 0, -22)),
                Waypoint(88, (x, y, BENCH + 0.076), 0.003, (22, 0, -22)),
                Waypoint(160, (a - 0.01, b, BENCH + 0.073), 0.003, (68, 0, -22)),
                Waypoint(216, (a - 0.01, b, BENCH + 0.027), 0.003, (68, 0, -22)),
                Waypoint(276, (a + 0.01, b, BENCH + 0.022), 0.003, (50, 0, -22)),
                Waypoint(308, (a + 0.013, b, BENCH + 0.032), 0.003, (32, 0, -22)),
                Waypoint(372, (a + 0.009, b, BENCH + 0.081), 0.003, (18, 0, -22)),
                Waypoint(430, (a, b, BENCH + 0.109), 0.003, (19, 0, -22)),
                Waypoint(520, (c - 0.003, d + 0.005, BENCH + 0.116), 0.003, (24, 1, -22)),
                Waypoint(598, (c - 0.003, d + 0.005, BENCH + 0.124), 0.003, (22, 90, -22)),
                Waypoint(638, (c - 0.003, d + 0.005, BENCH + 0.124), 0.003, (22, 90, -22)),
                Waypoint(706, (c - 0.003, d + 0.005, BENCH + 0.127), 0.003, (22, 0, -22)),
                Waypoint(772, (a, b, BENCH + 0.101), 0.003, (22, 0, -22)),
                Waypoint(804, (a, b, BENCH + 0.101), 0.003, (22, 0, -22)),
            ),
            # Roll about the inclined shank to avoid the rim. / 沿斜杆轴侧翻，避免腕部碰撞杯沿。
            euler_axes="YXY",
            degrees=True,
            reference=(0.113, 0, -0.05267),
            wrist_rotation=Rotation.from_euler("y", 45, degrees=True),
        )
        hand = rig.bind_gripper()
        scene.reset(initial=hand.initial_state(*path.sample(-60)))

        sample = Sample(powder, spoon)
        for tick in range(-59, 805):
            hand.track(*path.sample(tick))
            scene.step(dt=1 / 120)
            sample.measure(tick)
