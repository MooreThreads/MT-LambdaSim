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

"""Drop a high-resolution sweater onto a static sphere with IPC and record a video."""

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

DT = 1.0 / 120.0
FRAME_STRIDE = 2


def main() -> None:
    """Run the high-low deformer IPC example and write one MP4."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("outputs/ipc_sweater_sphere"))
    args = parser.parse_args()
    with ExitStack() as resources:
        scene = Scene()
        resources.callback(scene.close)
        scene.add_sphere(
            "sphere",
            radius=0.28,
            pos=(0.0, 0.0, 0.25),
            color=(0.18, 0.42, 0.82),
            static=True,
        )
        scene.add_soft(
            resolve_asset_path("cloth/sweater_highlow/sweater_8_bound.usdc"),
            constraints=resolve_asset_path("cloth/sweater_highlow/constraint.usda"),
            simulation_mesh="/Asset/Geometry/SimMesh",
            initial_transform=(0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.0),
            name="sweater",
        )
        scene.add_camera(
            CameraSpec(
                "front",
                Camera(
                    pos=(1.15, -1.40, 1.10),
                    lookat=(0.0, 0.0, 0.65),
                    up=(0.0, 0.0, 1.0),
                    vfov=60.0,
                ),
            )
        )
        scene.add_solver(
            IPCSolver(
                IPCConfig(
                    cloths={
                        "sweater": IPCTriangleFEM(
                            contact_material="fabric",
                            collision_group="cloth",
                            contact_thickness_from="pscale",
                        )
                    },
                    collision_proxies={
                        "sphere": IPCCollisionProxy(
                            contact_material="sphere",
                            collision_group="sphere",
                            world_geom_paths=("sphere/Collision",),
                        )
                    },
                    contact=IPCContact(
                        default_friction=0.7,
                        enabled_group_pairs=(("cloth", "sphere"),),
                    ),
                    substep_count=1,
                )
            )
        )
        scene.finalize(device=args.device)
        scene.reset()
        renderer = resources.enter_context(
            LambdaRender(
                scene=scene,
                device=args.device,
                config=RenderConfig(width=640, height=480, spp=4, warmup_frames=0),
                max_resident=1,
            )
        )
        renderer.prepare()
        fps = max(1, round(1.0 / (DT * FRAME_STRIDE)))
        sink = resources.enter_context(VideoSink(args.output / "sweater_sphere.mp4", fps=fps))
        sink.append(renderer.capture(env_id=0, camera="front"))
        step = 0
        # One loop is required because each video frame follows one physics step.
        while step < args.steps:
            scene.step(dt=DT)
            step += 1
            if step % FRAME_STRIDE == 0 or step == args.steps:
                sink.append(renderer.capture(env_id=0, camera="front"))
        print(args.output / "sweater_sphere.mp4")


# Python module entry point.
if __name__ == "__main__":
    main()
