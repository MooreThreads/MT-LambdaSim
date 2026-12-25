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

"""Render cloth interacting with MuJoCo-driven Franka FR3 collision proxies."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np

import lambdasim.solvers.ipc.compiler as ipc_compiler
from lambdasim import (
    CameraSpec,
    DomeLight,
    IPCCollisionProxy,
    IPCConfig,
    IPCContact,
    IPCNativeOptions,
    IPCSolver,
    IPCTriangleFEM,
    LambdaRender,
    MujocoEktroSolver,
    RectLight,
    RenderConfig,
    Scene,
    VideoSink,
    resolve_asset_path,
)
from lambdasim.rendering.types import Camera

DT = 1.0 / 120.0
STEPS = 120
FRAME_STRIDE = 4

FR3_USD = "robots/fr3/fr3_franka_hand.usda"
FR3_BODIES = (
    "/World/Embodies/fr3_franka_hand/Links/fr3_link0",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link1",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link2",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link3",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link4",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link5",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link6",
    "/World/Embodies/fr3_franka_hand/Links/fr3_link7",
    "/World/Embodies/fr3_franka_hand/Links/fr3_hand",
    "/World/Embodies/fr3_franka_hand/Links/fr3_leftfinger",
    "/World/Embodies/fr3_franka_hand/Links/fr3_rightfinger",
)
ARM_JOINTS = tuple(
    f"/World/Embodies/fr3_franka_hand/Joints/fr3_joint{i}" for i in range(1, 8)
)
FINGER_JOINTS = tuple(
    f"/World/Embodies/fr3_franka_hand/Joints/fr3_finger_joint{i}" for i in (1, 2)
)
FR3_HOME = (0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.039, 0.039)


def _install_fr3_collider_winding_fix() -> None:
    """Flip the inward-facing finger collision meshes in the FR3 asset."""
    original = ipc_compiler._mesh_collider_surface

    def outward(geom):
        surface = original(geom)
        try:
            ipc_compiler._surface_volume(surface)
        except ValueError:
            surface = replace(
                surface,
                triangles=tuple((i, k, j) for i, j, k in surface.triangles),
            )
            ipc_compiler._surface_volume(surface)
        return surface

    ipc_compiler._mesh_collider_surface = outward


def main() -> None:
    """Run cloth against Franka FR3 collision proxies and render an MP4."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, default=Path("outputs/ipc_cloth_robot.mp4"))
    args = parser.parse_args()

    _install_fr3_collider_winding_fix()

    with ExitStack() as resources:
        scene = Scene()
        resources.callback(scene.close)
        scene.add_plane("ground", width=8.0, length=8.0, color=(0.055, 0.065, 0.085), physics=False)
        scene.add_light(DomeLight(color=(0.07, 0.08, 0.11), intensity=0.6), name="dome")
        scene.add_light(
            RectLight(
                center=(1.6, 1.4, 2.0),
                size=(1.8, 1.8),
                dir=(-0.55, -0.48, -0.68),
                intensity=18.0,
                castShadow=True,
            ),
            name="key",
        )
        robot = scene.add_rigid(resolve_asset_path(FR3_USD), name="arm")
        robot.set_body_properties(gravcomp=1.0)
        robot.set_joint_properties(joints=ARM_JOINTS, velocity_limit=1.2)
        robot.set_joint_properties(joints=ARM_JOINTS[1], initial_position=-0.4)
        robot.set_joint_properties(joints=ARM_JOINTS[3], initial_position=-2.0)
        robot.set_joint_properties(joints=ARM_JOINTS[5], initial_position=1.6)
        robot.set_joint_properties(joints=ARM_JOINTS[6], initial_position=0.785)
        robot.set_joint_properties(joints=FINGER_JOINTS, initial_position=0.039)
        robot.set_actuator_properties(
            joints=ARM_JOINTS,
            mode="position",
            stiffness=1000.0,
            damping=100.0,
            effort_limit=87.0,
        )
        cloth = scene.add_soft(
            resolve_asset_path("cloth/go2_cloth/geometry.usdc"),
            constraints=resolve_asset_path("cloth/go2_cloth/constraints.usdc"),
            simulation_mesh="/Deformable/SimMesh",
            name="cloth",
            initial_transform=((0.0137, 0.0, 1.1149 + 0.22 - 0.5), (0.0, 0.0, 0.0, 1.0)),
        )
        scene.add_camera(
            CameraSpec(
                "head",
                Camera(
                    pos=(1.10, 2.20, 1.35),
                    lookat=(0.14, 0.0, 0.80),
                    up=(0.0, 0.0, 1.0),
                    vfov=40.0,
                ),
            )
        )
        scene.add_solver(MujocoEktroSolver())
        solver = IPCSolver(
            IPCConfig(
                cloths={
                    "cloth": IPCTriangleFEM(
                        contact_material="cloth",
                        collision_group="cloth",
                    )
                },
                collision_proxies={
                    "arm": IPCCollisionProxy(
                        body_paths=FR3_BODIES,
                        contact_material="arm",
                        collision_group="arm",
                    )
                },
                contact=IPCContact(
                    default_friction=0.8,
                    enabled_group_pairs=(("cloth", "arm"),),
                ),
                native_options=IPCNativeOptions(max_newton_iters=2, max_cg_iters=20),
            )
        )
        scene.add_solver(solver)
        scene.finalize(device=args.device)
        scene.reset()
        hold = np.array([FR3_HOME], dtype=np.float32)
        robot.set_joint_targets(hold)

        def hold_home(ctx):
            robot.set_joint_targets(hold, env_ids=ctx.env_ids)

        scene.subscribe_pre_step(hold_home)
        renderer = resources.enter_context(
            LambdaRender(
                scene=scene,
                device=args.device,
                config=RenderConfig(width=640, height=480, spp=8),
                max_resident=1,
            )
        )
        renderer.prepare()

        sink = resources.enter_context(VideoSink(args.output, fps=max(1, round(1.0 / (DT * FRAME_STRIDE)))))
        sink.append(renderer.capture(env_id=0, camera="head"))
        step_index = 0
        # One loop is required because every video frame follows one physics step and one capture.
        while step_index < args.steps:
            scene.step(dt=DT)
            step_index += 1
            # Capture only at the configured video stride and always capture the final frame.
            if step_index % FRAME_STRIDE == 0 or step_index == args.steps:
                sink.append(renderer.capture(env_id=0, camera="head"))

        print(args.output)
        print(cloth.get_positions().numpy()[0])


# Run only when invoked directly.
if __name__ == "__main__":
    main()
