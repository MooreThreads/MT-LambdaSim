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

"""Drop six material specimens spelling LAMBDA. / 让六种材质的 LAMBDA 字母自由落体。"""

import argparse
from pathlib import Path

# Importing this module does not start a simulation. / 仅从命令行启动仿真。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--output", type=Path, default=Path("output/mpm_lambda_letters.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    from dataclasses import replace
    from functools import partial

    from lambdasim import (
        CameraSpec,
        FrameSchedule,
        LambdaRender,
        MPMLiteConfig,
        MPMLiteSolver,
        MujocoEktroSolver,
        PBRMaterial,
        RenderConfig,
        Scene,
        SolidParticleSource,
        VideoSink,
        elastic_material,
        foam_material,
        nacc_material,
        sand_material,
        snow_material,
        von_mises_material,
    )
    from lambdasim.rendering.types import Camera

    # Draw an exterior ring followed by the holes in each glyph. / 每个字母先列外轮廓，再列内孔。
    ell = (((0, 0), (6, 0), (6, 1.4), (1.4, 1.4), (1.4, 8), (0, 8)),)
    a = (
        ((0, 0), (2.3, 8), (3.7, 8), (6, 0), (4.5, 0), (4, 1.9), (2, 1.9), (1.5, 0)),
        ((2.1, 3.2), (3, 6.3), (3.9, 3.2)),
    )
    m = (
        (
            (0, 0),
            (0, 8),
            (1.4, 8),
            (3, 4.8),
            (4.6, 8),
            (6, 8),
            (6, 0),
            (4.6, 0),
            (4.6, 5.1),
            (3.3, 2.5),
            (2.7, 2.5),
            (1.4, 5.1),
            (1.4, 0),
        ),
    )
    b = (
        (
            (0, 0),
            (3.9, 0),
            (5.2, 0.4),
            (6, 1.5),
            (6, 2.8),
            (5.5, 3.7),
            (4.7, 4.1),
            (5.5, 4.8),
            (5.7, 6),
            (5.3, 7.2),
            (4.1, 8),
            (0, 8),
        ),
        ((1.4, 1.3), (3.7, 1.3), (4.5, 1.8), (4.5, 2.8), (3.7, 3.4), (1.4, 3.4)),
        ((1.4, 4.7), (3.5, 4.7), (4.2, 5.2), (4.2, 6.2), (3.5, 6.7), (1.4, 6.7)),
    )
    d = (
        ((0, 0), (3.2, 0), (4.8, 0.6), (5.7, 1.9), (6, 3.2), (6, 4.8), (5.7, 6.1), (4.8, 7.4), (3.2, 8), (0, 8)),
        ((1.4, 1.4), (3.1, 1.4), (4.1, 1.9), (4.6, 3.2), (4.6, 4.8), (4.1, 6.1), (3.1, 6.6), (1.4, 6.6)),
    )
    pitch = 0.012
    extrude = partial(SolidParticleSource.from_extruded_polygon, pitch=pitch, depth=3, unit=0.015)
    elastic = {"youngs_modulus": 3.75e4, "poissons_ratio": 0.25}
    materials = (
        elastic_material(**elastic),
        von_mises_material(**elastic, yield_stress=1.5e3),
        sand_material(**elastic, friction_angle_deg=32),
        nacc_material(**elastic, nacc_M=1.2, nacc_beta=0.5, nacc_xi=0.5),
        replace(snow_material(**elastic, hardening=5), wave_speed_bound=7.38 * 8),
        foam_material(**elastic, power=1, viscosity=180),
    )
    with Scene(num_envs=1, gravity=(0, 0, -9.81)) as scene:
        scene.add_solver(MujocoEktroSolver(use_graph=False))
        floor = scene.add_box("floor", half_extents=(0.8, 0.4, 0.02), pos=(0, 0, -0.02), static=True)
        solid = scene.add_solver(
            MPMLiteSolver(
                config=MPMLiteConfig(
                    grid_spacing=0.015,
                    materials=materials,
                    max_substep_dt=8e-5,
                    max_substeps=250,
                    boundary_mode=1,
                    sdf_voxel_size=0.015,
                    execution="graph",
                    grid_origin=(-0.75, -0.35, -0.05),
                    grid_resolution=(100, 48, 34),
                )
            )
        )
        solid.bind_boundary(floor)
        display = {"solver": solid, "render_mode": "particles", "particle_radius": pitch / 2}
        scene.add_particles(
            name="L_elastic",
            source=extrude(ell, offset=(-0.395, 0, 0.24), material_slot=0),
            material=PBRMaterial(albedo=(0.24, 0.64, 0.99), roughness=0.25, metalness=0),
            **display,
        )
        scene.add_particles(
            name="A_von_mises",
            source=extrude(a, offset=(-0.255, 0, 0.24), material_slot=1),
            material=PBRMaterial(albedo=(0.98, 0.48, 0.23), roughness=0.35, metalness=0),
            **display,
        )
        scene.add_particles(
            name="M_sand",
            source=extrude(m, offset=(-0.115, 0, 0.24), material_slot=2),
            material=PBRMaterial(albedo=(0.96, 0.76, 0.32), roughness=0.85, metalness=0),
            **display,
        )
        scene.add_particles(
            name="B_nacc",
            source=extrude(b, offset=(0.025, 0, 0.24), material_slot=3),
            material=PBRMaterial(albedo=(0.76, 0.46, 0.94), roughness=0.75, metalness=0),
            **display,
        )
        scene.add_particles(
            name="D_snow",
            source=extrude(d, offset=(0.165, 0, 0.24), material_slot=4),
            material=PBRMaterial(albedo=(0.88, 0.94, 1), roughness=0.70, metalness=0),
            **display,
        )
        scene.add_particles(
            name="A_foam",
            source=extrude(a, offset=(0.305, 0, 0.24), material_slot=5),
            material=PBRMaterial(albedo=(0.27, 0.82, 0.68), roughness=0.45, metalness=0),
            **display,
        )
        scene.add_camera(CameraSpec("main", Camera(pos=(0, -1.05, 0.34), lookat=(0, 0, 0.16), up=(0, 0, 1), vfov=45)))
        scene.finalize(device=args.device)
        schedule = FrameSchedule.prefix(stride=1, total_frames=args.frames)
        config = RenderConfig(width=480, height=368, spp=64, warmup_frames=0)
        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=30) as video,
        ):
            renderer.prepare()
            for tick in range(1, schedule.total_ticks + 1):
                scene.step(dt=1 / 60)
                schedule.capture_due(tick, renderer, video, camera="main")
    print(f"Saved {args.output}")
