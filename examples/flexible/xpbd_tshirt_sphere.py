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

"""Drop three differently textured T-shirts onto independent spheres."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from lambdasim import (
    CameraSpec,
    LambdaRender,
    RenderConfig,
    RigidCollisionProxy,
    Scene,
    VideoSink,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
    resolve_asset_path,
)
from lambdasim.rendering.types import Camera

DT = 1.0 / 60.0
STEPS = 120
FRAME_STRIDE = 2


def main() -> None:
    """Run three T-shirt variants on spheres and write one video per environment."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, default=Path("outputs/xpbd_tshirt_sphere"))
    args = parser.parse_args()
    shirt_paths = (
        resolve_asset_path("cloth/tshirt/0/tshirt_0.usda"),
        resolve_asset_path("cloth/tshirt/1/tshirt_0.usda"),
        resolve_asset_path("cloth/tshirt/2/tshirt_0.usda"),
    )
    with ExitStack() as resources:
        scene = Scene(num_envs=3)
        resources.callback(scene.close)
        scene.add_sphere(
            "sphere",
            radius=0.28,
            pos=(0.0, 0.0, 0.24),
            color=(0.2, 0.55, 0.85),
            static=True,
        )
        cloth = scene.add_soft(
            variants=shirt_paths,
            variant_ids=(0, 1, 2),
            constraints=resolve_asset_path("cloth/tshirt/0/constraint.usda"),
            simulation_mesh="/Geometry/SimMesh/SimMesh",
            initial_transform=(0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0),
            name="tshirt",
        )
        scene.add_camera(
            CameraSpec(
                "front",
                Camera(
                    pos=(0.95, -1.05, 0.95),
                    lookat=(0.0, 0.0, 0.25),
                    up=(0.0, 0.0, 1.0),
                    vfov=50.0,
                ),
            )
        )
        solver = XPBDSolver(
            XPBDConfig(
                cloths={
                    "tshirt": XPBDCloth(
                        "fabric",
                        "cloth",
                        distance_stiffness_scale=30.0,
                    )
                },
                rigid_colliders={
                    "sphere": RigidCollisionProxy(
                        contact_material="sphere",
                        collision_group="sphere",
                        world_geom_paths=("sphere/Collision",),
                    )
                },
                contact=XPBDContact(
                    default_friction=0.7,
                    enabled_group_pairs=(("cloth", "sphere"),),
                ),
                substep_count=2,
                constraint_iterations=50,
                collision_passes=4,
                post_collision_passes=2,
                pair_capacity=2_000_000,
                contact_capacity=2_000_000,
            )
        )
        scene.add_solver(solver)
        scene.finalize(device=args.device)
        scene.reset()
        renderer = resources.enter_context(
            LambdaRender(
                scene=scene,
                device=args.device,
                config=RenderConfig(
                    width=640,
                    height=480,
                    spp=4,
                    warmup_frames=0,
                ),
                max_resident=3,
            )
        )
        renderer.prepare()
        fps = max(1, round(1.0 / (DT * FRAME_STRIDE)))
        sink_0 = resources.enter_context(VideoSink(args.output / "env_00.mp4", fps=fps))
        sink_1 = resources.enter_context(VideoSink(args.output / "env_01.mp4", fps=fps))
        sink_2 = resources.enter_context(VideoSink(args.output / "env_02.mp4", fps=fps))
        sink_0.append(renderer.capture(env_id=0, camera="front"))
        sink_1.append(renderer.capture(env_id=1, camera="front"))
        sink_2.append(renderer.capture(env_id=2, camera="front"))
        step = 0
        # One loop is required because each video frame follows one physics step.
        while step < args.steps:
            scene.step(dt=DT)
            step += 1
            if step % FRAME_STRIDE == 0 or step == args.steps:
                sink_0.append(renderer.capture(env_id=0, camera="front"))
                sink_1.append(renderer.capture(env_id=1, camera="front"))
                sink_2.append(renderer.capture(env_id=2, camera="front"))
        print(args.output)
        print(cloth.get_positions().numpy()[:, :, 2].min(axis=1))


# Python module entry point.
if __name__ == "__main__":
    main()
