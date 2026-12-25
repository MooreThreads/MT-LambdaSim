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

"""Press two specimens with the same stamp. / 用同一压头对比弹性回弹与 von Mises 塑性压痕。"""

import argparse
from pathlib import Path

# Run the scene only from the CLI. / 仅从命令行运行场景。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=180, help="Video samples across the complete motion")
    parser.add_argument("--output", type=Path, default=Path("output/aloha_mpm_stamp_recovery.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    # Load the simulation and native renderer only for a run. / 执行时才加载仿真与渲染库。
    from scipy.spatial.transform import Rotation

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
        BoxSampling,
        CameraSpec,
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
        elastic_material,
        von_mises_material,
    )
    from lambdasim.geometry import ParticleSurface
    from lambdasim.kinematics import ToolPath, Waypoint
    from lambdasim.rendering.types import Camera

    FLOOR = 0.84 + 0.012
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
        # The two specimens differ only in constitutive law and display color. / 两块试样仅本构模型和显示颜色不同。
        sampling = {"spacing": 0.003, "density": 1000.0}
        meshing = {"voxel_size": 0.0014, "support_radius": 0.0065, "iso_threshold": 0.45, "smoothing_iterations": 1}
        scene.add_particles(
            name="elastic",
            solver=solid,
            render_mode="surface",
            particle_radius=0.0015,
            source=BoxSampling(
                lower=(0.526, a - 0.021, FLOOR + 0.0015),
                upper=(0.574, a + 0.021, FLOOR + 0.0315),
                material_slot=0,
                **sampling,
            ),
            surface=ParticleSurface(
                bounds=((0.491, a - 0.052, FLOOR - 0.018), (0.609, a + 0.052, FLOOR + 0.068)), **meshing
            ),
            material=PBRMaterial(albedo=(0.07, 0.58, 0.76), roughness=0.38),
        )
        scene.add_particles(
            name="von_mises",
            solver=solid,
            render_mode="surface",
            particle_radius=0.0015,
            source=BoxSampling(
                lower=(0.526, b - 0.021, FLOOR + 0.0015),
                upper=(0.574, b + 0.021, FLOOR + 0.0315),
                material_slot=1,
                **sampling,
            ),
            surface=ParticleSurface(
                bounds=((0.491, b - 0.052, FLOOR - 0.018), (0.609, b + 0.052, FLOOR + 0.068)), **meshing
            ),
            material=PBRMaterial(albedo=(0.90, 0.33, 0.09), roughness=0.38),
        )
        # Raking light reveals the lip and the floor of the unloaded impression.
        # 斜射光区分残余凹坑的边缘和坑底。
        scene.add_light(DomeLight(intensity=0.45))
        scene.add_light(
            RectLight(
                center=(0.55 + 0.224, 0.264 - 0.264, FLOOR + 0.035 + 0.2),
                size=(0.5, 0.5),
                dir=(-0.56, 0.66, -0.50),
                intensity=5.0,
                castShadow=True,
            )
        )
        scene.add_camera(
            CameraSpec(
                "main", Camera(pos=(0.80, 0.24, 1.05), lookat=(0.55, 0.264, FLOOR + 0.035), up=(0, 0, 1), vfov=30)
            )
        )
        scene.finalize(device=args.device)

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

        schedule = FrameSchedule(total_ticks=720, total_frames=args.frames)
        config = RenderConfig(width=512, height=384, spp=64, max_bounce=6, enable_taa=False, warmup_frames=0)

        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=30) as video,
        ):
            renderer.prepare()
            for tick in range(1, schedule.total_ticks + 1):
                hand.track(*path.sample(tick))
                scene.step(dt=1 / 120)
                schedule.capture_due(tick, renderer, video, camera="main")
    print(f"Saved {args.output}")
