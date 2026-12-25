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

"""
Multi-ENV Bottle Settle Example
===============================

Drop and settle rigid bottle assets onto a tabletop across 8 parallel environments.

This example demonstrates the core LambdaSim multi-ENV ``Scene`` API in two modes:
    1. ``shared-world``: All 8 environments share ``001_bottle_0.usda``
       (1 PhysicsGroup with a broadcast model, 1 RenderGroup).
    2. ``per-world``: Each environment ``i`` simulates its own bottle asset
       ``001_bottle_{i}.usda`` via ``scene.add_rigid(variants=..., name="bottle")``
       (1 PhysicsGroup with aligned collision slots, 8 RenderGroups).

Usage:
    python -m examples.rigid.multi_env_bottle_settle --mode per-world
    python -m examples.rigid.multi_env_bottle_settle --mode shared-world --output /tmp/bottle_videos
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ektro as ek
import numpy as np
from scipy.spatial.transform import Rotation

from lambdasim import (
    CameraSpec,
    LambdaRender,
    MujocoBuildConfig,
    RenderConfig,
    Scene,
    SolverMuJoCo,
    VideoSink,
    resolve_asset_path,
)
from lambdasim.rendering.types import Camera

NUM_ENVS = 8
TABLE_TOP = 0.84
DT = 1.0 / 60.0
STEPS = 300
FRAME_STRIDE = 5


def main() -> None:
    """Run the 8-ENV bottle settling example in shared-world or per-world mode."""
    parser = argparse.ArgumentParser(description="Drop and settle 8 rigid bottles onto a tabletop.")
    parser.add_argument(
        "--mode",
        choices=("shared-world", "per-world"),
        default="per-world",
        help="Use one shared bottle across all ENVs or one distinct bottle per ENV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional directory to record head-camera MP4 videos for all 8 ENVs.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device (for example 'vulkan:0', 'musa:0' or 'cpu'); default: musa:0 when available, else cpu.",
    )
    args = parser.parse_args()

    device = args.device or ("musa:0" if ek.is_device_available("musa") else "cpu")
    bottle_root = resolve_asset_path("objects/001_bottle")
    bottle_paths = [bottle_root / str(i) / f"001_bottle_{i}.usda" for i in range(NUM_ENVS)]

    # 1. Create an 8-ENV scene and add the tabletop + bottle entity.
    scene = Scene(num_envs=NUM_ENVS)
    scene.add_table(pos=(0.0, 0.0, TABLE_TOP), height=TABLE_TOP)
    if args.mode == "per-world":
        bottle = scene.add_rigid(variants=bottle_paths, name="bottle")
    else:
        bottle = scene.add_rigid(bottle_paths[0], name="bottle")

    # 2. Configure and register the MuJoCo rigid solver.
    solref = (2.0 / 500.0, 500.0 / (2.0 * np.sqrt(50000.0)))
    contact = {
        "condim": 6,
        "friction": (2.0, 0.04, 0.0001),
        "solref": solref,
    }
    physics_options = {
        "integrator": "implicitfast",
        "solver": "newton",
        "cone": "elliptic",
        "impratio": 1000.0,
        "iterations": 15,
        "ls_iterations": 100,
        "multiccd": True,
    }
    build_config = MujocoBuildConfig(nconmax=512, njmax=2048)
    solver = SolverMuJoCo(
        substep_count=5,
        use_graph=device.startswith("musa"),
        contact=contact,
        physics_options=physics_options,
        build_config=build_config,
    )
    scene.add_solver(solver)

    # 3. Compile onto the target device, reset, and place every bottle 3 cm above the table.
    sinks: dict[int, VideoSink] = {}
    renderer: LambdaRender | None = None
    try:
        scene.finalize(device=device)
        scene.reset()

        upright_quat = Rotation.from_euler("x", 90.0, degrees=True).as_quat()
        poses = np.zeros((NUM_ENVS, 7), dtype=np.float32)
        poses[:, 2] = TABLE_TOP + 0.03
        poses[:, 3:] = upright_quat
        bottle.set_root_pose(poses)

        # 4. Optionally attach one head camera and open MP4 writers when --output is given.
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            head_camera = Camera(
                pos=(0.38, -1.25, 1.55),
                lookat=(0.0, 0.0, TABLE_TOP + 0.03),
                up=(0.0, 0.0, 1.0),
                vfov=48.0,
            )
            scene.add_camera(CameraSpec("head", head_camera))
            renderer = LambdaRender(scene=scene, device=device, config=RenderConfig(), max_resident=NUM_ENVS)
            renderer.prepare()

            fps = max(1, round(1.0 / (DT * FRAME_STRIDE)))
            for env in range(NUM_ENVS):
                sink = VideoSink(args.output / f"env_{env:02d}_head.mp4", fps=fps)
                sink.open()
                sinks[env] = sink

        # 5. Step physics and capture frames.
        for step in range(STEPS + 1):
            if step > 0:
                scene.step(dt=DT)
            if sinks and (step % FRAME_STRIDE == 0 or step == STEPS):
                for env, sink in sinks.items():
                    assert renderer is not None
                    sink.append(renderer.capture(env_id=env, camera="head"))
    finally:
        for sink in sinks.values():
            sink.close()
        if renderer is not None:
            renderer.close()
        scene.close()


if __name__ == "__main__":
    main()
