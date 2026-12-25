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

"""Stir water in a 250 mL beaker with a freely grasped rod. / 用夹持的搅拌棒搅动烧杯中的水。"""

import argparse
import math
from pathlib import Path

# Importing this module does not start a simulation. / 仅从命令行启动仿真。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("output/aloha_sph_beaker_stir.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    import numpy as np
    from scipy.spatial.transform import Rotation

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
        AssetFilter,
        CameraSpec,
        CylinderSampling,
        DFSPHConfig,
        DFSPHSolver,
        DomeLight,
        FrameSchedule,
        LambdaRender,
        MujocoPhysicsOptions,
        PBRMaterial,
        RenderConfig,
        Scene,
        VideoSink,
        resolve_asset_path,
    )
    from lambdasim.geometry import ParticleSurface
    from lambdasim.kinematics import ToolPose
    from lambdasim.rendering.types import Camera

    hdr = resolve_asset_path("lighting/lebombo_4k.hdr")
    particle_only = str(args.device).startswith("vulkan")
    cx, cy, cz = 0.55, 0.26, 0.84
    beaker_z = cz + 0.0003
    stir_radius = 0.014
    rx, ry, rz = cx + stir_radius, cy, cz + 0.0908
    radius = 0.0015
    with Scene(num_envs=1, gravity=(0, 0, -9.81)) as scene:
        rig = AlohaTabletop.declare(
            scene,
            substeps=5,
            use_graph=False,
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
        beaker = scene.add_rigid(
            resolve_asset_path("fluid/beaker_250ml.usda"),
            name="beaker",
            static=True,
            initial_transform=(cx, cy, beaker_z, 0, 0, 0, 1),
        )
        rod = scene.add_box(
            "stirring_rod", half_extents=(0.005, 0.005, 0.085), pos=(rx, ry, rz), color=(0.75, 0.88, 0.96)
        )
        # Change only mass; keep the rod's shape-derived inertia. / 只覆盖质量，保留按棒体几何计算的惯量。
        rod.set_body_properties(mass=0.03)
        sph = scene.add_solver(
            DFSPHSolver(
                config=DFSPHConfig(
                    rest_density=1000,
                    particle_radius=radius,
                    viscosity=1e-6,
                    viscosity_model="explicit",
                    surface_tension=0.0728,
                    surface_tension_boundary=0.0728,
                    substeps=8,
                    max_neighbors=64,
                    world_min=(cx - 0.12, cy - 0.12, cz - 0.04),
                    world_max=(cx + 0.12, cy + 0.12, cz + 0.20),
                )
            )
        )
        sph.bind_boundary(rod)
        sph.bind_boundary(beaker, filter=AssetFilter("/Vessel/fluid_collision"))
        water_material = {
            "albedo": (0.913, 0.913, 0.913),
            "roughness": 0,
            "metalness": 0,
            "ior": 1.333,
            "opacity": 0.085,
            "opacity_mode": "transparent",
        }
        scene.add_particles(
            name="water",
            solver=sph,
            particle_radius=radius,
            render_mode="particles" if particle_only else "surface",
            source=CylinderSampling(center=(cx, cy, beaker_z + 0.032), radius=0.029, height=0.048, spacing=2 * radius),
            surface=None
            if particle_only
            else ParticleSurface(
                bounds=((cx - 0.06, cy - 0.06, cz - 0.01), (cx + 0.06, cy + 0.06, cz + 0.13)),
                voxel_size=0.0015,
                support_radius=4 * radius,
                iso_threshold=0.25,
                smoothing_iterations=1,
                field_smoothing_iterations=1,
                min_neighbors=2,
                sparse_fade_neighbors=6,
                sparse=True,
                max_blocks=16384,
                ignore_out_of_bounds=True,
            ),
            material=PBRMaterial(**water_material),
        )
        # Use the authored environment when available. / 如有环境贴图，使用原场景光照。
        if hdr.is_file():
            scene.add_light(DomeLight(texture=str(hdr), pole_axis="Y"))
        scene.add_camera(
            CameraSpec(
                "main", Camera(pos=(cx + 0.22, cy - 0.30, cz + 0.24), lookat=(cx, cy, cz + 0.06), up=(0, 0, 1), vfov=42)
            )
        )
        scene.finalize(device=args.device)
        hand = rig.bind_gripper()
        wrist = Rotation.from_euler("y", 90, degrees=True)
        scene.reset(initial=hand.initial_state(ToolPose((rx, ry, rz + 0.060), wrist), 0.015))
        rod.set_root_pose(np.array([[rx, ry, rz, 0, 0, 0, 1]], dtype=np.float32))
        grasp = min(15, args.frames)
        lift = min(15, args.frames - grasp)
        schedule = FrameSchedule.prefix(stride=1, total_frames=args.frames)
        config = RenderConfig(
            width=480,
            height=368,
            spp=512,
            max_bounce=16,
            enable_denoising=False,
            enable_oidn_denoising=False,
            enable_taa=False,
            domelight=not hdr.is_file(),
            warmup_frames=0,
        )
        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=30) as video,
        ):
            renderer.prepare()
            for tick in range(1, schedule.total_ticks + 1):
                # Close around the rod without moving the wrist. / 保持腕部不动，合爪夹持搅拌棒。
                if tick <= grasp:
                    hand.set_aperture(0.015 + (0.002 - 0.015) * tick / grasp)
                # Lift by contact before starting the circle. / 靠接触提棒后再开始绕圈。
                elif tick <= grasp + lift:
                    hand.track(ToolPose((rx, ry, rz + 0.060 + 0.012 * (tick - grasp) / lift), wrist), 0.002)
                # The first circular target is directly above the initial grasp. / 圆周首点位于初始夹持点正上方。
                else:
                    theta = math.tau * 0.75 * (tick - 1 - grasp - lift) / 60
                    hand.track(
                        ToolPose(
                            (cx + stir_radius * math.cos(theta), cy + stir_radius * math.sin(theta), rz + 0.072), wrist
                        ),
                        0.002,
                    )
                scene.step(dt=1 / 60)
                schedule.capture_due(tick, renderer, video, camera="main")
    print(f"Saved {args.output}")
