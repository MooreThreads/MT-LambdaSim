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

"""Transfer a powder sample with a double-ended stainless spoon. / 用双头不锈钢药勺取样并转移入杯。"""

import argparse
from pathlib import Path

# Run the scene only from the CLI. / 仅从命令行运行场景。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=216, help="Video samples across the complete motion")
    parser.add_argument("--output", type=Path, default=Path("output/aloha_mpm_powder_scoop.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    # Load the simulation and native renderer only for a run. / 执行时才加载仿真与渲染库。
    from scipy.spatial.transform import Rotation

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
        AssetFilter,
        CameraSpec,
        CylinderSampling,
        RectLight,
        DomeLight,
        FrameSchedule,
        LambdaRender,
        MPMLiteConfig,
        MPMLiteSolver,
        PBRMaterial,
        RenderConfig,
        Scene,
        VideoSink,
        resolve_asset_path,
        sand_material,
    )
    from lambdasim.kinematics import ToolPath, Waypoint
    from lambdasim.rendering.types import Camera

    root = resolve_asset_path(".").parent
    # Preserve the reference movie even if addressed through a symlink. / 即使通过符号链接也不能覆盖验收视频。
    if args.output.resolve() == (root / "output_v07_videos/aloha_mpm_powder_scoop.mp4").resolve():
        parser.error("the reference video is read-only")
    BENCH = 0.84 + 0.012
    JAR = (0.562, 0.246)
    CUP = (0.647, 0.266)
    PARK = (0.604, 0.162)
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
            resolve_asset_path("mpm/powder_jar.usda"),
            name="jar",
            static=True,
            initial_transform=(*JAR, BENCH + 0.0003, 0, 0, 0, 1),
        )
        cup = scene.add_rigid(
            resolve_asset_path("fluid/beaker_250ml.usda"),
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
            resolve_asset_path("mpm/lab_spoon.usda"),
            name="spoon",
            initial_transform=(*PARK, BENCH + 0.0004, 0, 0, 0, 1),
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
        scene.add_particles(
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
            material=PBRMaterial(albedo=(0.48, 0.88, 1.00), roughness=0.82),
        )
        lebombo_hdr = resolve_asset_path("lighting/lebombo_4k.hdr")
        # The windows in the HDR panorama give the polished steel a legible reflection.
        # 室内 HDR 的窗光在抛光钢面上形成可辨认的反射。
        scene.add_light(DomeLight(intensity=0.60, texture=str(lebombo_hdr), pole_axis="Y"))
        # A downward fill light reaches the sample through the mouth of the tall beaker.
        # 顶部补光穿过高烧杯的开口，照亮杯底浅色粉样。
        scene.add_light(
            RectLight(
                center=(0.57, 0.13, 1.28),
                size=(0.6, 0.6),
                dir=(-0.05, 0.08, -0.996),
                intensity=5.0,
                castShadow=True,
            )
        )
        scene.add_light(
            RectLight(
                center=(0.81, -0.04, 1.11),
                size=(0.5, 0.5),
                dir=(-0.65, 0.50, -0.57),
                intensity=5.0,
                castShadow=True,
            )
        )
        # Keep the camera up-vector perpendicular to its steep optical axis to preserve the full field of view.
        # 相机俯角较大，使用与光轴正交的上方向，使罐、杯口和取勺位同时入画。
        scene.add_camera(
            CameraSpec(
                "pickup",
                Camera(pos=(0.55, -0.064, 1.095), lookat=(0.544, 0.162, 0.886), up=(0, 0.68, 0.74), vfov=34),
            )
        )
        scene.add_camera(
            CameraSpec(
                "main",
                Camera(
                    pos=(0.770, 0.093, 1.236), lookat=(0.579, 0.236, BENCH + 0.057), up=(-0.646, 0.484, 0.592), vfov=36
                ),
            )
        )
        # From the second angle the line of sight to the deposit passes through the open mouth.
        # 第二机位从杯口直接看向落粉点，无需隔着前后两层玻璃观察。
        scene.add_camera(
            CameraSpec(
                "receiver",
                Camera(
                    pos=(CUP[0] + 0.071, CUP[1] + 0.012, 1.167),
                    lookat=(*CUP, BENCH + 0.049),
                    up=(-0.952, -0.162, 0.261),
                    vfov=34,
                ),
            )
        )
        scene.finalize(device=args.device)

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

        # The wide shot covers approach; cut to the rim for the pour and settled deposit. / 转运用全景，倾倒和留样切杯口近景。
        schedule = FrameSchedule(
            start_tick=-60,
            total_ticks=864,
            total_frames=args.frames,
            camera_switches=((-60, "pickup"), (80, "main"), (540, "receiver"), (689, "main"), (772, "receiver")),
        )
        config = RenderConfig(
            width=512, height=384, spp=64, max_bounce=4, enable_denoising=False, enable_taa=False, warmup_frames=0
        )

        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=30) as video,
        ):
            renderer.prepare()
            for tick in range(schedule.start_tick + 1, schedule.start_tick + schedule.total_ticks + 1):
                hand.track(*path.sample(tick))
                scene.step(dt=1 / 120)
                schedule.capture_due(tick, renderer, video, camera="main")
    print(f"Saved {args.output}")
