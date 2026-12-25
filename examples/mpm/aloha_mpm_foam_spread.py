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

"""Doctor-blade a viscoplastic foam puck into a film. / 夹持刮片，把黏塑性泡沫料坯铺成薄膜。"""

import argparse
from pathlib import Path

# Run the scene only from the CLI. / 仅从命令行运行场景。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=132, help="Video samples across the complete motion")
    parser.add_argument("--output", type=Path, default=Path("output/aloha_mpm_foam_spread.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    # Load the simulation and native renderer only for a run. / 执行时才加载仿真与渲染库。
    from scipy.spatial.transform import Rotation

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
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
        foam_material,
    )
    from lambdasim.geometry import ParticleSurface
    from lambdasim.kinematics import ToolPath, Waypoint
    from lambdasim.rendering.types import Camera

    FLOOR = 0.84 + 0.012
    TARGET = ((0.518, 0.582), (0.220, 0.308))
    PITCH = 0.002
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
        surface = ParticleSurface(
            bounds=((0.477, 0.166, FLOOR - 0.012), (0.623, 0.354, FLOOR + 0.090)),
            voxel_size=0.00125,
            support_radius=0.0050,
            iso_threshold=0.46,
            smoothing_iterations=1,
        )
        scene.add_particles(
            name="paste",
            solver=solid,
            source=source,
            render_mode="surface",
            surface=surface,
            particle_radius=PITCH / 2,
            material=PBRMaterial(albedo=(0.95, 0.94, 0.91), roughness=0.35),
        )
        scene.add_light(DomeLight(intensity=0.52))
        scene.add_light(
            RectLight(
                center=(x + 0.20, 0.258 - 0.272, FLOOR + 0.02 + 0.212),
                size=(0.5, 0.5),
                dir=(-0.5, 0.68, -0.53),
                intensity=5.0,
                castShadow=True,
            )
        )
        scene.add_camera(
            CameraSpec(
                "main",
                Camera(pos=(0.783, 0.223, FLOOR + 0.126), lookat=(x, 0.258, FLOOR + 0.026), up=(0, 0, 1), vfov=30),
            )
        )
        scene.finalize(device=args.device)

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

        schedule = FrameSchedule(total_ticks=528, total_frames=args.frames)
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
