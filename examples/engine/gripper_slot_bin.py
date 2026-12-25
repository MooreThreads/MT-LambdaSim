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

"""读取干净的原始料箱 USD 资产，挂载 1 个包含 2 条 GripperSlot 的 GripperSlotComponent 并保存为新 USD。
Load a clean raw bin USD asset, attach one GripperSlotComponent with two GripperSlot records, and save to USD.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ektro as ek
import lambdasim as ls

# 干净的原始料箱资产路径与默认保存路径。
# Clean raw bin asset path and default output USD path.
RAW_BIN_USD = "demo/factory/lx_raw.usda"
DEFAULT_OUTPUT_USD = Path("outputs/lx_with_gripper_slots_v07.usda")


def main() -> None:
    """加载原始料箱、挂载单个抓取槽列表组件并保存为 USD。Load raw bin, attach one slot-list component, and save USD."""
    # 解析可选输出路径参数并确保父目录存在。
    # Parse the optional output path argument and ensure its parent directory exists.
    parser = argparse.ArgumentParser(
        description="Attach one GripperSlotComponent with two GripperSlot records to the raw bin USD and save.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_USD,
        help="Output USD path (default: outputs/lx_with_gripper_slots_v07.usda).",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # 创建无头场景并读取干净的原始料箱资产（节点 0 为 /Box）。
    # Create a headless scene and load the clean raw bin asset (node 0 is /Box).
    scene = ls.Scene()
    box = scene.add_visual(ls.resolve_asset_path(RAW_BIN_USD), name="box")

    # 构造 +X 与 -X 两侧料箱边缘的两条 GripperSlot（同组 group_a，左右标识分别为 0 和 1）。
    # Construct two GripperSlot records on the +X and -X bin rims (group group_a, LR 0 and 1).
    slot_left = ls.robotics.GripperSlot(
        center=ek.vec3(0.13769099, 0.0, 0.13016716),
        forward=ek.vec3(0.0, 0.0, -1.0),
        span_axis=ek.vec3(-1.0, 0.0, 0.0),
        up_range=0.15,
        slot_input_angle=60.0,
        LR=0,
        GroupName="group_a",
    )
    slot_right = ls.robotics.GripperSlot(
        center=ek.vec3(-0.14723656, 0.0, 0.12868328),
        forward=ek.vec3(0.0, 0.0, -1.0),
        span_axis=ek.vec3(-1.0, 0.0, 0.0),
        up_range=0.15,
        slot_input_angle=60.0,
        LR=1,
        GroupName="group_a",
    )

    # 将包含两条抓取槽的单个 GripperSlotComponent 挂载到料箱 /Box 节点（xform_node_id=0），全程 0 COW 共享几何资产。
    # Attach one GripperSlotComponent holding both slots to the bin /Box node (xform_node_id=0) with zero GeoDomain COW.
    gripper_slots = ls.components.GripperSlotComponent([slot_left, slot_right])
    box.add_component(gripper_slots, xform_node_id=0)

    # 保存带组件的新 USD 文件并关闭场景。
    # Save the calibrated USD file with the component and close the scene.
    saved_path = scene.save_usd(args.output, overwrite=True)
    scene.close()
    print(f"Saved calibrated bin USD with 1 GripperSlotComponent (2 slots): {saved_path}")


# 仅作为脚本直接运行时执行主流程。Run main only when executed directly as a script.
if __name__ == "__main__":
    main()
