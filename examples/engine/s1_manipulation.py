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

import os
from pathlib import Path

import lambda_engine
from lambdasim import DomeLight, Scene

# 从本地按需下载的 MT-LambdaAssetDock 目录解析 S1 路径。
# Resolve the S1 USD path from the local MT-LambdaAssetDock checkout.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_env_dir = os.environ.get("LAMBDA_ASSETDOCK_DIR")
if _env_dir:
    _base = Path(_env_dir).expanduser().resolve()
    _asset_root = _base / "asset" if (_base / "asset").is_dir() else _base
else:
    _asset_root = _REPO_ROOT / "assets" / "lambda-assetdock" / "asset"
usd_path = _asset_root / "robot/galbot/usd/galbot_s1_v1_1_0.usd"
if not usd_path.is_file():
    raise FileNotFoundError(
        f"MT-LambdaAssetDock asset not found at {usd_path}. "
        "Run 'python assets/download_assets.py' or set LAMBDA_ASSETDOCK_DIR."
    )

# 创建场景、加载 S1 与穹顶光并完成编译。Create the scene, mount S1 with a dome light, and finalize it.
scene = Scene()
scene.add_visual(usd_path, name="galbot_s1")
scene.add_light(DomeLight(intensity=1.0), name="dome")
scene.finalize(device="musa:0")

# 创建编辑器应用、挂载并激活 Ektro 光追代理，然后启动交互窗口。
# Create the editor application, attach and activate the Ektro ray-tracing delegate, and launch the window.
application = lambda_engine.create_application(scene)
lambda_engine.attach_render_delegate(application, activate=True)
application.exec()
