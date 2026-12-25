# Unitree G1-D

G1-D 双臂移动机器人，带 DEX1.1 夹爪。提供固定底座和移动底座两份 URDF。

```python
from lambdasim import resolve_asset_path

urdf_path = resolve_asset_path("robots/g1_d/g1_d_with_dex1_1.urdf")
mobile_urdf_path = resolve_asset_path("robots/g1_d/g1_d_mobile_with_dex1_1.urdf")
```

资产复制自 `mobile-robot-sim2real/unitree_ros/robots/g1_d_description/`，
夹爪 mesh 来自相邻的 `dexterous_hand_description/dex1_1/meshes/`。
保留来源目录的原始 `LICENSE`。

两份 URDF 共用 32 个 STL；没有改动 mesh 内容、关节、惯量、变换或限位。
唯一的 URDF 修改是将外部夹爪 mesh 路径改为本目录下的 `meshes/dex1_1/`。
所有资源均通过相对路径加载，无需外部仓库或个人机器的绝对路径。

资产中原有文件名大小写保持不变，包括 `RIght_Wheel_Link.STL`。
