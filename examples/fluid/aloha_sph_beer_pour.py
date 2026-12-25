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

"""Pour beer with an ALOHA wrist and a physically grasped glass. / ALOHA 夹持玻璃杯倒啤酒。"""

import argparse
from pathlib import Path

# Run the scene only from the CLI. / 仅从命令行运行场景。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=198, help="Frames from the start at 30 Hz")
    parser.add_argument("--output", type=Path, default=Path("output/aloha_sph_beer_pour.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    # Load the simulation and native renderer only for a run. / 执行时才加载仿真与渲染库。
    from alphacore_ektro.fluid_dynamics.sph.secondary import DissolvedGasParams, FoamCarrierParams, FoamHeadParams, SecondaryParams

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
        SECONDARY_BUBBLE,
        CameraSpec,
        CylinderSampling,
        DFSPHConfig,
        DFSPHSolver,
        DomeLight,
        FoamMaterial,
        FoamSurfaceLayer,
        FrameSchedule,
        LambdaRender,
        MujocoPhysicsOptions,
        PBRMaterial,
        RenderConfig,
        Scene,
        SecondaryDisplay,
        SecondaryParticleLayer,
        VideoSink,
        resolve_asset_path,
    )
    from lambdasim.geometry import ParticleSurface
    from lambdasim.kinematics import ToolPath, Waypoint
    from lambdasim.rendering.types import Camera

    TABLE = 0.84
    particle_only = str(args.device).startswith("vulkan")
    SOURCE = (0.55, 0.335, TABLE + 0.0003)
    RECEIVER = (0.55, 0.226, TABLE + 0.0003)
    with Scene(num_envs=1) as scene:
        rig = AlohaTabletop.declare(
            scene,
            substeps=12,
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
        glass = resolve_asset_path("fluid/beer_glass.usda")
        source = scene.add_rigid(glass, name="source", initial_transform=(*SOURCE, 0, 0, 0, 1))
        target = scene.add_rigid(
            glass.with_name("beer_glass_receiver.usda"),
            name="receiver",
            static=True,
            initial_transform=(*RECEIVER, 0, 0, 0, 1),
        )
        r = 0.00103
        bounds = ((0.455, 0.125, TABLE), (0.66, 0.43, TABLE + 0.30))
        params = SecondaryParams(
            capacity=4096,
            radius=0.0007,
            trapped_air_limits=(0.0, 1.0),
            wave_crest_limits=(0.0, 1.0),
            kinetic_energy_limits=(0.0, 0.0001),
            seed=17,
            foamscale=1.0,
            trapped_air_rate=80.0,
            wave_crest_rate=80.0,
            impact_rate=68.0,
            impact_speed_limits=(0.05, 1.0),
            lifetime=(10.0, 18.0),
            drag_rate=80.0,
            # GPU replays captured substeps; CPU runs them directly. / GPU 重放子步图，CPU 直接执行。
            execution="device" if args.device == "cpu" else "graph",
            dissolved_gas=DissolvedGasParams(
                nucleation_rate=27000.0, initial_concentration=5.2, threshold=3.0, gas_density=1.9
            ),
            foam_head=FoamHeadParams(
                nx=14,
                ny=14,
                cell_size=0.004,
                z_range=(0.004, 0.091),
                receiver_slot=0,
                spread_rate=4.0,
                max_height=0.025,
                initial_gas_fraction=0.40,
                drainage_rate=0.001,
                rupture_rate=0.0002,
            ),
            carriers=FoamCarrierParams(capacity=10240, spacing=0.0013, contact_iterations=2, density_iterations=2),
        )
        sph = scene.add_solver(
            DFSPHSolver(
                config=DFSPHConfig(
                    particle_radius=r,
                    viscosity=6.0e-6,
                    boundary_viscosity=3.0e-6,
                    surface_tension=0.048,
                    surface_tension_boundary=0.012,
                    xsph_coefficient=0.10,
                    xsph_boundary_coefficient=0.006,
                    substeps=8,
                    max_neighbors=128,
                    max_density_iterations=12,
                    max_divergence_iterations=8,
                    boundary_collision_mode="segment_sweep",
                    world_min=bounds[0],
                    world_max=bounds[1],
                    secondary=params,
                    secondary_roi_origin=(RECEIVER[0] - 0.028, RECEIVER[1] - 0.028, RECEIVER[2]),
                )
            )
        )
        sph.bind_boundary(target)
        sph.bind_boundary(source)
        surface = ParticleSurface(
            bounds=bounds,
            voxel_size=0.0009,
            support_radius=7 * r,
            iso_threshold=0.36,
            smoothing_iterations=2,
            normal_smoothing_iterations=2,
            sparse_fade_neighbors=6,
            field_smoothing_iterations=3,
            sparse=True,
            max_blocks=3072,
            ignore_out_of_bounds=True,
        )
        # Use the USD Preview Surface for the Ektro backend, which has no volume foam shader.
        # Ektro 后端暂不支持体积泡沫，使用原资产提供的预览表面。
        preview = FoamMaterial.from_usd(glass.with_name("beer_foam.usda"))
        foam = PBRMaterial(
            albedo=preview.albedo,
            roughness=preview.roughness,
            metalness=preview.metalness,
            opacity=preview.opacity,
        )
        scene.add_particles(
            name="beer",
            solver=sph,
            particle_radius=r,
            render_mode="particles" if particle_only else "surface",
            surface=None if particle_only else surface,
            secondary_display=None
            if particle_only
            else SecondaryDisplay(
                surface=FoamSurfaceLayer(
                    material=foam,
                    surface=ParticleSurface(
                        bounds=((0.510, 0.186, TABLE - 0.005), (0.590, 0.266, TABLE + 0.135)),
                        voxel_size=0.0009,
                        support_radius=0.00325,
                        iso_threshold=0.23,
                        field_smoothing_iterations=1,
                        sparse=True,
                        max_blocks=768,
                        ignore_out_of_bounds=True,
                        use_graph=False,
                    ),
                ),
                discrete=SecondaryParticleLayer(
                    kinds=(SECONDARY_BUBBLE,),
                    radius_scale=0.70,
                    material=PBRMaterial(
                        albedo=(0.995, 0.99, 0.98),
                        roughness=0.035,
                        ior=1.00045,
                        opacity=0.07,
                        opacity_mode="transparent",
                    ),
                ),
            ),
            source=CylinderSampling(
                center=(SOURCE[0], SOURCE[1], SOURCE[2] + 0.035), radius=0.0195, height=0.052, spacing=2 * r
            ),
            material=PBRMaterial(
                albedo=(1.0, 0.56, 0.12), roughness=0.025, ior=1.34, opacity=0.18, opacity_mode="transparent"
            ),
        )
        lebombo_hdr = resolve_asset_path("lighting/lebombo_4k.hdr")
        scene.add_light(DomeLight(texture=str(lebombo_hdr), pole_axis="Y"))
        scene.add_camera(
            CameraSpec("pour", Camera(pos=(0.89, 0.20, 1.06), lookat=(0.55, 0.264, 0.948), up=(0, 0, 1), vfov=40))
        )
        scene.finalize(device=args.device)

        # Interpolate the lip in world space; rotate the wrist about that edge. / 以世界坐标插值杯唇，腕部绕出液边缘转动。
        x, y = SOURCE[:2]
        path = ToolPath(
            (
                Waypoint(0, (x, y - 0.022, TABLE + 0.0913), 0.032, (0,)),
                Waypoint(0.6, (x, y - 0.022, TABLE + 0.0913), 0.032, (0,)),
                Waypoint(1.4, (x, y - 0.022, TABLE + 0.193), 0.032, (0,)),
                Waypoint(2.3, (x, 0.238, TABLE + 0.144), 0.032, (32,)),
                Waypoint(3.25, (x, 0.24, TABLE + 0.103), 0.032, (75,)),
                Waypoint(4.75, (x, 0.238, TABLE + 0.103), 0.032, (125,)),
                Waypoint(5.15, (x, 0.238, TABLE + 0.103), 0.032, (125,)),
                Waypoint(6.1, (x, 0.301, TABLE + 0.207), 0.032, (0,)),
                Waypoint(6.6, (x, 0.301, TABLE + 0.207), 0.032, (0,)),
            ),
            reference=(0, -0.022, 0.091 - 0.052),
            easing="quintic",
            euler_axes="x",
            degrees=True,
        )
        hand = rig.bind_gripper(tolerances=(0.002, 0.025))
        scene.reset(initial=hand.initial_state(*path.sample(0)))
        hand = rig.bind_gripper(tolerances=(0.003, 0.04))

        schedule = FrameSchedule.prefix(stride=2, total_frames=args.frames)
        config = RenderConfig(
            width=512,
            height=384,
            spp=256,
            max_bounce=32,
            domelight=True,
            enable_taa=False,
            enable_denoising=False,
            enable_oidn_denoising=False,
            max_volume_bounces=None,
            warmup_frames=0,
        )

        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=30) as video,
        ):
            renderer.prepare()
            for tick in range(1, schedule.total_ticks + 1):
                # Hold each 30 Hz drive command for two 60 Hz physics ticks. / 每条 30 Hz 指令维持两个 60 Hz 物理步。
                if tick % 2:
                    t = (tick + 1) / 60
                    pose, open_gap = path.sample(t)
                    # Close the fingers linearly while the lip is stationary. / 杯唇静止时线性合爪。
                    hand.track(pose, open_gap - 0.014 * min(1.0, max(0.0, (t - 0.12) / 0.36)))
                scene.step(dt=1 / 60)
                schedule.capture_due(tick, renderer, video, camera="pour")
    print(f"Saved {args.output}")
