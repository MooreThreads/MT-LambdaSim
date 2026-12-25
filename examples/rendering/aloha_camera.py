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

"""Capture aligned RGB, depth, and geometry IDs from an HDR-lit ALOHA tabletop scene.

Run from the repository root:
    python -m examples.rendering.aloha_camera --device musa:0 --output outputs/aloha_camera

Use --spp 1024 to reproduce the README image without denoising.
The PNGs visualize each channel. The NumPy archive preserves the original depth
in meters and the integer segmentation labels.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def save_outputs(frame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rgb, depth, segmentation = frame["color"], frame["depth"], frame["segmentation"]
    np.savez_compressed(output / "camera.npz", color=rgb, depth=depth, segmentation=segmentation)
    Image.fromarray(rgb).save(output / "color.png")

    # Inverse depth emphasizes nearby surfaces. Rays that miss the scene stay black.
    inverse = np.divide(1.0, depth, out=np.zeros_like(depth), where=depth > 0)
    ramp = np.array([[0, 0, 0], [58, 48, 111], [43, 92, 154], [31, 147, 162], [96, 213, 166], [255, 230, 106]])
    stops = [0, 1 / 1.3, 1 / 0.95, 1 / 0.74, 1 / 0.59, 1 / 0.42]
    colors = np.stack([np.interp(inverse, stops, channel) for channel in ramp.T], axis=-1)
    Image.fromarray(colors.astype(np.uint8)).save(output / "depth.png")

    # The first segmentation channel holds the geometry ID; negative IDs denote background.
    ids = segmentation[..., 0]
    palette = np.random.default_rng(7).integers(60, 240, size=(256, 3), dtype=np.uint8)
    labels = palette[ids % len(palette)]
    labels[ids < 0] = 0
    Image.fromarray(labels).save(output / "segmentation.png")


def add_tabletop(scene) -> None:
    """Place the marble worktop under the arm bases and rest the two blocks on it."""
    from lambdasim import resolve_asset_path

    top = 0.7785
    thickness = 0.022
    scene.add_visual(resolve_asset_path("objects/marble_table/tabletop.usda"), name="table", pos=(0.38, 0.0, top))
    leg_height = top - thickness
    for i, (x, y) in enumerate(((0.065, 0.425), (0.065, -0.425), (0.695, 0.425), (0.695, -0.425))):
        scene.add_box(
            f"leg{i}",
            pos=(x, y, leg_height / 2),
            half_extents=(0.02, 0.02, leg_height / 2),
            color=(0.095, 0.083, 0.066),
            physics=False,
        )

    half_extents = (0.020, 0.018, 0.019)
    blocks = (
        ("blue", 0.520, 0.310, (0.25, 0.57, 0.83)),
        ("orange", 0.510, 0.200, (0.85, 0.35, 0.18)),
    )
    for name, x, y, color in blocks:
        scene.add_box(name, pos=(x, y, top + half_extents[2]), half_extents=half_extents, color=color, physics=False)


def capture(device: str, spp: int):
    """Capture all three channels without temporal accumulation or denoising."""
    from lambdasim import Camera, CameraSpec, DirectionalLight, DomeLight, LambdaRender, RenderConfig, Scene
    from lambdasim import resolve_asset_path

    with Scene() as scene:
        robot = resolve_asset_path("robots/aloha-agilex/aloha_with_cameras.usdc")
        scene.add_visual(robot, name="robot", load_cameras=False)
        add_tabletop(scene)

        # Rotate the environment 200 degrees around the vertical axis to align the room with the table.
        hdr = resolve_asset_path("lighting/lebombo_4k.hdr")
        scene.add_light(DirectionalLight(dir=(-0.50, 0.52, -1), intensity=2.15, angle=14.0, castShadow=True))
        scene.add_light(
            DomeLight(
                texture=str(hdr),
                pole_axis="Z",
                rotation=(0, 0, 0.984807753012208, -0.1736481776669303),
                intensity=1.08,
            )
        )
        view = Camera(pos=(0.98, -0.13, 1.13), lookat=(0.36, 0.255, 0.876), up=(0, 0, 1), vfov=36)
        scene.add_camera(CameraSpec("overview", view))
        scene.finalize(device=device)

        config = RenderConfig(
            width=1280,
            height=960,
            spp=spp,
            max_bounce=5,
            enable_denoising=False,
            enable_oidn_denoising=False,
            enable_taa=False,
            warmup_frames=0,
            enable_depth=True,
            enable_segmentation=True,
        )
        with LambdaRender(scene=scene, device=device, config=config) as renderer:
            renderer.prepare()
            return renderer.capture_outputs(env_id=0, camera="overview")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="musa:0", help="Ektro device, e.g. musa:0 or vulkan:0")
    parser.add_argument("--output", type=Path, default=Path("outputs/aloha_camera"))
    parser.add_argument("--spp", type=int, default=64, help="Path samples per pixel")
    args = parser.parse_args()
    if args.spp < 1:
        parser.error("--spp must be positive")

    save_outputs(capture(args.device, args.spp), args.output)
    print(f"Saved camera outputs to {args.output}")


if __name__ == "__main__":
    main()
