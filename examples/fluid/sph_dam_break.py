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

"""Compare three DFSPH dam breaks with different initial water columns. / 三环境并行溃坝仿真。"""

import argparse
from pathlib import Path

# Importing this module does not start a simulation. / 仅从命令行启动仿真。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("output/sph_dam_break.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    import numpy as np

    from lambdasim import (
        BoxSampling,
        CameraSpec,
        DFSPHConfig,
        DFSPHSolver,
        DirectionalLight,
        DomeLight,
        FluidParticleSource,
        LambdaRender,
        PBRMaterial,
        RenderConfig,
        Scene,
        VideoSink,
        resolve_asset_path,
    )
    from lambdasim.geometry import ParticleSurface
    from lambdasim.rendering.types import Camera

    radius = 0.015
    spacing = 2 * radius
    hdr = resolve_asset_path("lighting/lebombo_4k.hdr")
    particle_only = str(args.device).startswith("vulkan")

    # Release the same water column from the left, above the center, and from the right.
    points, _, _, _ = BoxSampling(
        lower=(-2 + spacing, -0.5 + spacing, spacing),
        upper=(-0.5 * spacing, 0.5 - spacing, 1),
        spacing=spacing,
    ).sample()
    initial = np.stack((points, points + (1.0, 0.0, 0.5), points * (-1.0, 1.0, 1.0))).astype(np.float32)
    with Scene(num_envs=len(initial)) as scene:
        sph = scene.add_solver(
            DFSPHSolver(
                config=DFSPHConfig(
                    rest_density=1000,
                    particle_radius=radius,
                    viscosity=1e-6,
                    viscosity_model="explicit",
                    substeps=4,
                    max_neighbors=64,
                    world_min=(-2.2, -0.7, -0.1),
                    world_max=(2.2, 0.7, 4.2),
                )
            )
        )
        sph.bind_box_boundary(lower=(-2, -0.5, 0), upper=(2, 0.5, 4), wall_thickness=0.15, open_top=True)
        scene.add_particles(
            name="water",
            solver=sph,
            particle_radius=radius,
            render_mode="particles" if particle_only else "surface",
            source=FluidParticleSource(positions=initial),
            surface=None
            if particle_only
            else ParticleSurface(
                bounds=((-2.3, -0.8, -0.2), (2.3, 0.8, 4.3)),
                voxel_size=0.02,
                support_radius=4 * radius,
                smoothing_iterations=1,
                field_smoothing_iterations=1,
                min_neighbors=2,
                sparse_fade_neighbors=6,
                sparse=True,
                max_blocks=16384,
                ignore_out_of_bounds=True,
            ),
            material=PBRMaterial(
                albedo=(0.913, 0.913, 0.913), roughness=0, ior=1.333, opacity=0.085, opacity_mode="transparent"
            ),
        )

        # A matte floor makes the refraction and shadows visible through the clear water.
        scene.add_plane("floor", pos=(0, 0, -0.03), width=50, length=50, physics=False, color=(0.068, 0.088, 0.112))
        scene.add_light(DirectionalLight(dir=(-0.6, 0.25, -0.8), intensity=2.4, angle=12))
        scene.add_light(DomeLight(texture=str(hdr), pole_axis="Z"))
        view = Camera(pos=(0.4, -6, 21), lookat=(0, 0, 1.0), up=(0, 0, 1), vfov=5.2)
        width, height = 640, 160
        scene.add_camera(CameraSpec("main", view, width=width, height=height))
        scene.finalize(device=args.device)
        config = RenderConfig(
            width=width,
            height=height,
            spp=256,
            max_bounce=16,
            enable_taa=False,
            enable_denoising=False,
            enable_oidn_denoising=False,
            warmup_frames=0,
        )
        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=60) as video,
        ):
            renderer.prepare()
            for _ in range(args.frames):
                scene.step(dt=1 / 60)
                # Each row shows the same simulation tick in an independent environment.
                left = renderer.capture(env_id=0, camera="main")
                center = renderer.capture(env_id=1, camera="main")
                right = renderer.capture(env_id=2, camera="main")
                video.append(np.vstack((left, center, right)))
    print(f"Saved {args.output}")
