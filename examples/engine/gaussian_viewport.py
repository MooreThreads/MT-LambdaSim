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

"""加载 3DGS PLY 并在 Lambda Engine OpenGL 视口中交互显示（可选叠加刚体与机器人验证深度遮挡）。
Load a 3DGS PLY file and display it in the Lambda Engine OpenGL viewport with optional rigid/robot overlay.

运行方式 / Usage（默认使用 assets/objects/point_cloud_table/point_cloud_table.ply）:
    python -m examples.engine.gaussian_viewport \
        --coord opencv_to_zup \
        --sh-degree 3 \
        --with-cube

可用 `--ply` 指定其他 3DGS PLY 文件。 / Use `--ply` to override the default 3DGS PLY file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lambda_engine
import lambdasim as ls

FR3_USD = "robots/fr3/fr3_franka_hand.usda"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PLY = _REPO_ROOT / "assets" / "objects" / "point_cloud_table" / "point_cloud_table.ply"


def build_scene(
    ply_path: Path,
    *,
    sh_degree: int = 3,
    mode: str = "splat",
    scale_modifier: float = 1.0,
    opacity_modifier: float = 1.0,
    min_opacity: float = 1.0 / 255.0,
    coord: str = "none",
    with_cube: bool = False,
    with_robot: bool = False,
) -> tuple[ls.Scene, ls.ParticleEntity]:
    """Assemble a Scene containing a 3DGS ParticleEntity and optional foreground geometry."""
    scene = ls.Scene(num_envs=1)
    gs = scene.add_gaussian(
        ply_path,
        name=ply_path.stem,
        coordinate_convention=coord,  # type: ignore[arg-type]
        max_sh_degree=sh_degree,
        min_opacity=min_opacity,
        display=ls.gaussian.GaussianDisplayConfig(
            display_mode=mode,  # type: ignore[arg-type]
            sh_degree=sh_degree,
            scale_modifier=scale_modifier,
            opacity_modifier=opacity_modifier,
        ),
        tags=("background", "3dgs"),
    )

    if with_cube:
        scene.add_box(
            half_extents=(0.15, 0.15, 0.15),
            name="reference_cube",
            pos=(0.0, 0.0, 0.15),
            color=(0.85, 0.35, 0.2),
            physics=False,
        )

    if with_robot:
        robot = scene.add_rigid(
            ls.resolve_asset_path(FR3_USD), name="fr3", pos=(0.5, 0.0, 0.0), kinematic=True
        )
        scene.finalize(device="cpu")
        robot.set_qpos(((0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.785, 0.04, 0.04),))

    return scene, gs


def main() -> int:
    """Launch the Lambda Engine desktop editor viewing a 3DGS PLY scene."""
    parser = argparse.ArgumentParser(description="Lambda Engine 3DGS viewport viewer.")
    parser.add_argument(
        "--ply",
        type=Path,
        default=_DEFAULT_PLY,
        help="Path to a 3DGS .ply file (default: assets/objects/point_cloud_table/point_cloud_table.ply).",
    )
    parser.add_argument("--sh-degree", type=int, default=3, choices=(0, 1, 2, 3))
    parser.add_argument("--mode", default="splat", choices=("splat", "point"))
    parser.add_argument("--scale-modifier", type=float, default=1.0)
    parser.add_argument("--opacity-modifier", type=float, default=1.0)
    parser.add_argument("--min-opacity", type=float, default=1.0 / 255.0)
    parser.add_argument(
        "--coord",
        default="none",
        choices=("none", "opencv_to_zup", "yup_to_zup"),
        help="Optional coordinate alignment preset for the 3DGS root transform.",
    )
    parser.add_argument("--with-cube", action="store_true", help="Overlay a reference cube to verify depth occlusion.")
    parser.add_argument("--with-robot", action="store_true", help="Overlay a kinematic FR3 robot.")
    args = parser.parse_args()

    scene, gs = build_scene(
        args.ply,
        sh_degree=args.sh_degree,
        mode=args.mode,
        scale_modifier=args.scale_modifier,
        opacity_modifier=args.opacity_modifier,
        min_opacity=args.min_opacity,
        coord=args.coord,
        with_cube=args.with_cube,
        with_robot=args.with_robot,
    )
    splat = gs.splat_data
    assert splat is not None

    app = lambda_engine.create_application(scene)
    app.main_window.setWindowTitle(
        f"Lambda Engine · 3DGS ({splat.count:,} splats, SH{splat.sh_degree})"
    )
    exit_code = app.exec()
    scene.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
