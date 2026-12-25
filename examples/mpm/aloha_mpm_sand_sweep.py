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

"""Sweep scattered Drucker-Prager sand in two passes. / 夹持推板分两遍将多撮沙推入目标区。"""

import argparse
from pathlib import Path

# Run the scene only from the CLI. / 仅从命令行运行场景。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=192, help="Video samples across the complete motion")
    parser.add_argument("--output", type=Path, default=Path("output/aloha_mpm_sand_sweep.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    # Load the simulation and native renderer only for a run. / 执行时才加载仿真与渲染库。
    from scipy.spatial.transform import Rotation

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
        CameraSpec,
        FrameSchedule,
        HeapSampling,
        LambdaRender,
        MPMLiteConfig,
        MPMLiteSolver,
        PBRMaterial,
        RenderConfig,
        Scene,
        VideoSink,
        sand_material,
    )
    from lambdasim.kinematics import ToolPath, Waypoint
    from lambdasim.rendering.types import Camera

    FLOOR = 0.84 + 0.012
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
        # The target band ends at the inner tray walls. / 目标色带边缘与浅盘内沿对齐。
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
        scene.add_particles(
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
            material=PBRMaterial(albedo=(0.91, 0.61, 0.20), roughness=0.88),
        )
        scene.add_camera(
            CameraSpec(
                "main", Camera(pos=(0.77, 0.236, 1.115), lookat=(x, 0.267, FLOOR + 0.026), up=(0, 0, 1), vfov=36)
            )
        )
        scene.finalize(device=args.device)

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

        schedule = FrameSchedule(total_ticks=768, total_frames=args.frames)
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
