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

"""Slice an elastic loaf, park the blade and pick up the slice. / 切开弹性面包，放下刀片再夹起切片。"""

import argparse
import math
from pathlib import Path

# Importing this module does not start a simulation. / 仅从命令行启动仿真。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--frames", type=int, default=255)
    parser.add_argument("--output", type=Path, default=Path("output/aloha_mpm_slice_block.mp4"))
    args = parser.parse_args()
    # A video needs at least one frame. / 视频至少需要一帧。
    if args.frames < 1:
        parser.error("--frames must be positive")

    import numpy as np
    from scipy.spatial.transform import Rotation

    from examples._common.aloha import AlohaTabletop
    from lambdasim import (
        BoxSampling,
        CameraSpec,
        CuttingConfig,
        FrameSchedule,
        LambdaRender,
        MPMCuttingSolver,
        MujocoPhysicsOptions,
        PBRMaterial,
        RenderConfig,
        Scene,
        SolidParticleSource,
        VideoSink,
        elastic_material,
        resolve_asset_path,
    )
    from lambdasim.kinematics import ToolPath, ToolPose, Waypoint
    from lambdasim.rendering.types import Camera

    cx, cy, cz = 0.55, 0.26, 0.84
    pitch = 0.0035
    nx, ny, nz = 24, 14, 10
    lo = np.array([cx - 0.5 * nx * pitch, cy - 0.5 * ny * pitch, cz], dtype=np.float32)
    hi = lo + pitch * np.array([nx, ny, nz], dtype=np.float32)
    points, velocities, volume, mass = BoxSampling(
        lower=tuple(lo + 0.5 * pitch), upper=tuple(hi - 0.5 * pitch - 1e-5), spacing=pitch, density=700
    ).sample()
    cut_x = float(hi[0]) - 4 * pitch
    slice_mask = points[:, 0] > cut_x
    edge = (0.0007, 0.048, 0.025)
    pad_half = (0.022, 0.004, 0.024)
    with Scene(num_envs=1, gravity=(0, 0, -9.81)) as scene:
        rig = AlohaTabletop.declare(
            scene,
            substeps=10,
            finger_gains=(500, 55),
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
        # A thicker spine supports the rigid grasp; only the thin edge cuts. / 加厚的刀背用于夹持，薄刃用于切割。
        start_z = cz + 0.088
        blade = scene.add_rigid(
            resolve_asset_path("mpm/slicing_blade.usda"),
            name="slicing_blade",
            initial_transform=(cut_x, cy, start_z, 0, 0, 0, 1),
        )
        parked = (0, 0, 2)
        pads = {"half_extents": pad_half, "pos": parked, "visible": False}
        left = scene.add_box("grip_pad_l", **pads)
        right = scene.add_box("grip_pad_r", **pads)
        left.set_contact_properties(collision_enabled=False)
        right.set_contact_properties(collision_enabled=False)
        left.set_body_properties(gravcomp=1)
        right.set_body_properties(gravcomp=1)
        solid = scene.add_solver(
            MPMCuttingSolver(
                config=CuttingConfig(
                    grid_spacing=2 * pitch,
                    node_anchor=tuple(lo),
                    materials=(elastic_material(youngs_modulus=5.5e4, poissons_ratio=0.25, density=700),),
                    max_substep_dt=(1 / 60) / 100,
                    max_substeps=256,
                    max_cuts=2,
                    max_active_codes=6,
                    max_neighbors=128,
                    friction_static=1.35,
                    friction_dynamic=1.10,
                    band_width_cells=2.5,
                    rear_cells=1.5,
                    contact_speed_bound=8,
                    reference_contact_pitch=0.00375,
                    particle_contact_pitch=pitch,
                    boundary_mode=0,
                    boundary_friction=0.18,
                    execution="graph",
                )
            )
        )
        solid.bind_boundary(rig.table, mode=0, friction=0.18)
        knife = solid.bind_cutting_tool(blade, half_extents=edge, cut_index=0, cutting_energy=0.12, sharpness=0.92)
        solid.bind_cutting_tool(left, cut_index=-1)
        solid.bind_cutting_tool(right, cut_index=-1)
        loaf = scene.add_particles(
            name="mpm_block",
            solver=solid,
            render_mode="particles",
            particle_radius=pitch * 0.49,
            source=SolidParticleSource(positions=points, velocities=velocities, rest_volumes=volume, masses=mass),
            material=PBRMaterial(albedo=(0.91, 0.68, 0.40), roughness=0.72, metalness=0, clearcoat=0),
        )
        scene.add_camera(
            CameraSpec(
                "main",
                Camera(
                    pos=(cx + 0.25, cy - 0.34, cz + 0.20), lookat=(cx + 0.02, cy, cz + 0.045), up=(0, 0, 1), vfov=40
                ),
            )
        )
        scene.finalize(device=args.device)

        hand = rig.bind_gripper()
        wrist = Rotation.from_euler("ZY", (90, 90), degrees=True)
        ap = 0.0005
        clear_z = cz + 0.130
        end = (cut_x, cy, cz + 0.020 + 0.015)
        pushed = (cut_x + 0.034, cy, cz + 0.0245 + 0.015)
        above = (*pushed[:2], clear_z)
        park = (cx + 0.01, cy + 0.15, clear_z)
        cut = ToolPath((Waypoint(10, (cut_x, cy, start_z + 0.015), ap), Waypoint(60, end, ap)), wrist_rotation=wrist)
        push = ToolPath(
            (
                Waypoint(60, end, ap),
                Waypoint(65, (cut_x, cy, pushed[2]), ap),
                Waypoint(85, pushed, ap),
                Waypoint(105, above, ap),
            ),
            easing="linear",
            wrist_rotation=wrist,
        )
        carry = ToolPath((Waypoint(105, above, ap), Waypoint(120, park, ap)), wrist_rotation=wrist)
        release = ToolPath(
            (Waypoint(120, park, ap), Waypoint(135, (*park[:2], cz + 0.048), ap), Waypoint(145, park, ap)),
            easing="linear",
            wrist_rotation=wrist,
        )
        scene.reset(initial=hand.initial_state(*cut.sample(0)))
        blade.set_root_pose(np.array([[cut_x, cy, start_z, 0, 0, 0, 1]], dtype=np.float32))
        link_root = hand.link_path.rsplit("/", 1)[0]
        fingers = [
            rig.robot.link_paths.index(link_root + "/fl_link7"),
            rig.robot.link_paths.index(link_root + "/fl_link8"),
        ]
        offsets = ((0.0535, -0.018, -0.0029), (0.0535, 0.018, -0.0029))
        pad_poses = np.array([[*parked, 0, 0, 0, 1]] * 2, dtype=np.float32)
        pad_twists = np.zeros((2, 6), dtype=np.float32)
        schedule = FrameSchedule.prefix(stride=1, total_frames=args.frames)
        config = RenderConfig(width=480, height=368, spp=128, warmup_frames=0)
        with (
            LambdaRender(scene=scene, device=args.device, config=config) as renderer,
            VideoSink(args.output, fps=30) as video,
        ):
            renderer.prepare()
            for tick in range(1, schedule.total_ticks + 1):
                # Stop cutting after the downward stroke. / 下切结束后关闭切割。
                if tick == 61:
                    solid.set_tool_cut_index(knife, -1)
                # Saw laterally while descending on the eased path. / 平滑下压时横向往复锯切。
                if 10 < tick <= 60:
                    pose, _ = cut.sample(tick)
                    by = cy + 0.008 * math.sin(math.tau * (tick - 10) / 50)
                    hand.track(ToolPose((cut_x, by, pose.position[2]), wrist), ap)
                # Push the slice away and lift the blade. / 推开切片并提刀。
                elif 60 < tick <= 105:
                    hand.track(*push.sample(tick))
                # Carry the blade to the parking position. / 搬运刀片至停放位。
                elif 105 < tick <= 120:
                    hand.track(*carry.sample(tick))
                # Open the fingers during the final descent. / 下降末段松爪，再抬起空手。
                elif 120 < tick <= 145:
                    hand.track(release.sample(tick)[0], ap if tick <= 130 else 0.024)
                # Measure the deformed slice before selecting the grasp. / 先测量已变形切片，再确定夹持目标。
                elif tick == 146:
                    positions = loaf.read("positions").numpy()
                    piece = positions[slice_mask]
                    xmin, xmax = float(piece[:, 0].min()), float(piece[:, 0].max())
                    x, y = 0.5 * (xmin + xmax), float(piece[:, 1].mean())
                    half_width = 0.5 * (xmax - xmin)
                    inner = 0.0065 - pad_half[1]
                    limit = max(0.010, x - float(positions[~slice_mask, 0].max()) - (0.0065 + pad_half[1]) - 0.002)
                    opened = float(np.clip(half_width + 0.007 - inner, 0.010, limit))
                    closed = float(np.clip(half_width - 0.0065 - inner, 0.0005, 0.011))
                    hover, grasp = (x, y, clear_z), (x, y, cz + 0.016)
                    approach = ToolPath(
                        (Waypoint(145, park, opened), Waypoint(165, hover, opened)), wrist_rotation=wrist
                    )
                    lower = ToolPath(
                        (Waypoint(165, hover, opened), Waypoint(185, grasp, opened)),
                        easing="linear",
                        wrist_rotation=wrist,
                    )
                    lift = ToolPath(
                        (
                            Waypoint(215, grasp, closed),
                            Waypoint(max(216, args.frames), (x + 0.010, y, clear_z), closed),
                        ),
                        wrist_rotation=wrist,
                    )
                # Approach from above and lower the open fingers. / 从正上方接近并降下打开的夹爪。
                elif 146 < tick <= 165:
                    hand.track(*approach.sample(tick))
                # Hold at grasp height for the last five ticks. / 在夹持高度额外停留五步。
                elif 165 < tick <= 190:
                    hand.track(*lower.sample(tick))
                # Clamp without moving the wrist. / 夹紧时保持腕部位置。
                elif 190 < tick <= 215:
                    hand.set_aperture(opened + (closed - opened) * min(1, (tick - 190) / 16))
                # Lift using contact only. / 仅靠接触提起切片。
                elif tick > 215:
                    hand.track(*lift.sample(tick))

                # Keep the pads parked until pickup, then follow the offset link points and their velocities.
                # 拾取前夹垫停在场外；拾取时跟随指节偏移点的位置、朝向与速度。
                if tick > 146:
                    links = rig.robot.get_link_poses().numpy()[0, fingers]
                    twists = rig.robot.read("body_qd").numpy()[0, fingers]
                    delta = Rotation.from_quat(links[:, 3:]).apply(offsets)
                    pad_poses = np.column_stack((links[:, :3] + delta, links[:, 3:])).astype(np.float32)
                    pad_twists = np.column_stack(
                        (twists[:, :3] + np.cross(twists[:, 3:], delta), twists[:, 3:])
                    ).astype(np.float32)
                left.write("qpos", pad_poses[:1])
                right.write("qpos", pad_poses[1:])
                left.write("qvel", pad_twists[:1])
                right.write("qvel", pad_twists[1:])
                scene.forward()
                scene.step(dt=1 / 60)
                schedule.capture_due(tick, renderer, video, camera="main")

        positions = loaf.read("positions").numpy()
        piece = positions[slice_mask]
        displacement = np.linalg.norm(positions[~slice_mask] - points[~slice_mask], axis=1).max()
        print(
            f"Slice lifted={np.count_nonzero(piece[:, 2] > cz + 0.06)}/{len(piece)}, main_max_disp={displacement:.5f}"
        )
    print(f"Saved {args.output}")
