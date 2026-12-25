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

"""程序化创建地面和球并用 Ektro 光追渲染。Create a procedural ground and sphere, then render with Ektro.

从仓库根目录运行。Run from the repository root:
PYTHONPATH=src .venv/bin/python examples/engine/lambda_render.py
"""

from pathlib import Path
from PIL import Image

from lambdasim import (
    Camera,
    CameraSpec,
    LambdaRender,
    RectLight,
    RenderConfig,
    Scene,
)


def main() -> None:
    """渲染地面上的球和阴影。Render a sphere resting on the ground with shadows."""
    # 创建纯视觉场景、程序化地面和球，球心高度等于半径。Create a visual scene with a procedural ground and resting sphere.
    scene = Scene(num_envs=1)
    scene.add_plane(
        "ground",
        width=12.0,
        length=12.0,
        color=(0.38, 0.43, 0.50),
        physics=False,
    )
    scene.add_sphere(
        "sphere",
        pos=(0.0, 0.0, 0.75),
        radius=0.75,
        segments=64,
        rings=32,
        color=(0.85, 0.22, 0.07),
        physics=False,
    )

    # 添加场景主面光源。Add the scene key area light.
    scene.add_light(
        RectLight(
            center=(-3.0, -4.0, 6.0),
            size=(2.5, 2.5),
            dir=(0.0, 0.0, -1.0),
            intensity=20.0,
            castShadow=True,
        ),
        name="key",
    )

    # 注册主相机并完成场景编译。Register the main camera and finalize the scene.
    scene.add_camera(
        CameraSpec(
            name="main",
            pose=Camera(
                pos=(0.0, -6.0, 3.5),
                lookat=(0.0, 0.0, 0.75),
                up=(0.0, 0.0, 1.0),
                vfov=40.0,
            ),
            width=960,
            height=640,
        )
    )
    scene.finalize(device="musa:0")

    # 使用 Ektro 渲染后端采集图像。Capture an image with the Ektro rendering backend.
    renderer = LambdaRender(
        scene=scene,
        device="musa:0",
        config=RenderConfig(width=960, height=640, spp=32),
        backend="ektro",
    )
    renderer.prepare()
    frame = renderer.capture(env_id=0, camera="main")
    renderer.close()

    # 将渲染帧保存为 PNG 文件。Save the rendered frame to a PNG file.
    output_path = Path("tmp/sphere_ground.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(output_path)


# 直接运行示例。Run the example directly.
if __name__ == "__main__":
    main()
