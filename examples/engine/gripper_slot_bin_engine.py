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

"""读取干净的原始料箱 USD 并打开 LambdaEngine v0.7 交互编辑器，用于手工添加并标定 GripperSlotComponent。
Load a clean raw bin USD and open the LambdaEngine v0.7 editor to add and calibrate GripperSlotComponent interactively.
"""

from __future__ import annotations

import lambda_engine
import lambdasim as ls

# 干净的原始料箱 USD 资产路径。
# Clean raw bin USD asset path.
RAW_BIN_USD = "demo/factory/lx_raw.usda"


def main() -> None:
    """加载原始料箱并启动 LambdaEngine v0.7 编辑器窗口。Load the raw bin and launch the LambdaEngine v0.7 editor."""
    # 创建场景并挂载干净的原始料箱视觉实体（节点 0 为 /Box）。
    # Create the scene and mount the clean raw bin visual entity (node 0 is /Box).
    scene = ls.Scene()
    scene.add_visual(ls.resolve_asset_path(RAW_BIN_USD), name="box")

    # 创建编辑器应用（自动绑定默认视口并对准料箱）并进入 Qt 主事件循环。
    # Create the editor application (auto-binding and framing the default viewport) and enter the Qt event loop.
    application = lambda_engine.create_application(scene)
    application.exec()
    scene.close()


# 仅作为脚本直接运行时启动编辑器。Launch the editor only when executed directly as a script.
if __name__ == "__main__":
    main()
