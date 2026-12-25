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

"""Render a cloth-only v0.7 IPC free-fall example."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from lambdasim import (
    CameraSpec,
    IPCCollisionProxy,
    IPCConfig,
    IPCContact,
    IPCSolver,
    IPCTriangleFEM,
    LambdaRender,
    RenderConfig,
    Scene,
    VideoSink,
    resolve_asset_path,
)
from lambdasim.rendering.types import Camera

DT = 1.0 / 60.0
STEPS = 120
FRAME_STRIDE = 4


def main() -> None:
    """Run IPC cloth free fall and render a head-camera MP4."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, default=Path("outputs/ipc_cloth_fall.mp4"))
    args = parser.parse_args()

    with ExitStack() as resources:
        scene = Scene()
        resources.callback(scene.close)
        cloth = scene.add_soft(
            resolve_asset_path("cloth/twisted_curtain/geometry.usdc"),
            constraints=resolve_asset_path("cloth/twisted_curtain/constraints.usdc"),
            initial_transform=(0.0, 0.0, 0.0, 0.7071067811865476, 0.0, 0.0, 0.7071067811865476),
            simulation_mesh="/Curtain/SimMesh",
            name="cloth",
        )
        scene.add_box(
            "box",
            pos=(0.0, 0.0, -3.55),
            quat=(0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
            half_extents=(0.45, 0.2, 0.05),
            static=True,
            color=(0.15, 0.45, 0.85),
        )
        scene.add_box(
            "ground",
            pos=(0.0, 0.0, -4.65),
            half_extents=(4.0, 4.0, 0.05),
            static=True,
            color=(0.05, 0.05, 0.06),
        )
        scene.add_camera(
            CameraSpec(
                "head",
                Camera(
                    pos=(2.6, -3.3, 2.0),
                    lookat=(0.0, 0.0, -1.8),
                    up=(0.0, 0.0, 1.0),
                    vfov=60.0,
                ),
            )
        )
        solver = IPCSolver(
            IPCConfig(
                cloths={
                    "cloth": IPCTriangleFEM(
                        contact_material="cloth",
                        collision_group="cloth",
                    )
                },
                collision_proxies={
                    "box": IPCCollisionProxy(
                        world_geom_paths=("box/Collision",),
                        contact_material="box",
                        collision_group="box",
                    )
                },
                contact=IPCContact(
                    default_friction=0.5,
                    enabled_group_pairs=(("cloth", "cloth"), ("cloth", "box")),
                ),
            )
        )
        scene.add_solver(solver)
        scene.finalize(device=args.device)
        scene.reset()
        renderer = resources.enter_context(
            LambdaRender(
                scene=scene,
                device=args.device,
                config=RenderConfig(width=640, height=480, spp=16),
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
