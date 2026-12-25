# MT LambdaSim

[English](README.md) · 简体中文 | [安装](#安装) · [示例](#示例) · [更新日志](CHANGELOG.md)

**MT LambdaSim** 是基于 [Moore Threads ektro LANG](https://github.com/MooreThreads/ektro-LANG) 构建的开源 **GPU 加速多物理场仿真与渲染框架**。

通过统一的 Python [`Scene`](src/lambdasim/scene/scene.py) 接口，可以独立运行单个物理求解器，也可以在同一场景中耦合多个求解器。

## 核心特性

- **[物理求解器](#物理求解器)**：MuJoCo Ektro 求解刚体与关节动力学，XPBD 和 IPC 模拟布料，DFSPH 模拟流体，MPM 模拟颗粒流动、固体变形与切割。
- **[高吞吐多环境仿真](#多环境并行仿真)**：刚体、XPBD 布料和 DFSPH 流体支持批量求解。各环境可设置不同的初始条件，也可单独重置。
- **[GPU 路径追踪](#路径追踪渲染)**：从多个视角渲染反射、折射和阴影。每台相机均可输出 RGB 图像，以及与其逐像素对齐的深度图和几何分割图。
- **[交互式场景编辑](#lambda-engine)**：在 Lambda Engine 中搭建 USD 场景，调整材质与灯光，并通过时间轴回放仿真过程。
- **[机器人仿真](#机器人与刚体)**：导入 USD 和 URDF 格式的机器人模型，求解逆运动学，协调夹爪、机械臂和移动底盘的运动。

## 物理求解器

[MuJoCo Ektro](https://github.com/MooreThreads/MuJoCo-Ektro) 提供刚体与关节动力学求解器，[AlphaCore Ektro](https://github.com/MooreThreads/MT-Alphacore-Ektro) 提供布料、流体和固体力学求解器。

| 求解器 | 数值方法 | 模拟对象与物理现象 |
| :-- | :-- | :-- |
| [`SolverMuJoCo`](src/lambdasim/solvers/mujoco/solver.py) | MuJoCo Ektro 约束多体动力学 | 刚体与关节系统的运动、关节驱动与限位、摩擦接触 |
| [`DFSPHSolver`](src/lambdasim/solvers/dfsph/solver.py) | 无散度光滑粒子流体动力学（DFSPH） | 不可压缩自由液面流动、黏性效应、表面张力与运动边界作用 |
| [`XPBDSolver`](src/lambdasim/solvers/xpbd/solver.py) | 扩展位置动力学（XPBD） | 批量布料仿真中的拉伸、弯曲、自碰撞与附着约束 |
| [`IPCSolver`](src/lambdasim/solvers/ipc/solver.py) | 三角形有限元与增量势接触法（IPC） | 单环境下的布料变形、自接触及布料与刚体表面的摩擦接触 |
| [`MPMLiteSolver`](src/lambdasim/solvers/mpm/solver.py) | 物质点法（MPM） | 弹塑性固体的大变形、颗粒流动与压实 |
| [`MPMCuttingSolver`](src/lambdasim/solvers/mpm/cutting_solver.py) | 全拉格朗日物质点法（TLMPM） | 弹性固体切割、切口两侧的分离与再接触 |

## 多环境并行仿真

MT LambdaSim 可在单张 GPU 上并行运行多个仿真环境。各环境可设置不同的初始状态，也可单独重置，互不影响。

| 仿真对象 | 各环境可独立设置的内容 |
| :-- | :-- |
| [刚体与关节系统](src/lambdasim/solvers/mujoco/variants.py) | 在关节连接关系相同的前提下，使用不同的物体网格和碰撞形状 |
| [DFSPH 流体](tests/sph/test_dfsph_solver_scene.py) | 流体的初始分布、流速和边界形状 |
| [XPBD 布料](tests/xpbd/test_multi_env.py) | 在网格连接关系和约束相同的前提下，设置不同的初始形态和速度 |
| [MPM 固体](tests/mpm/test_mpm_solver_scene.py)与[切割](tests/mpm/test_cutting_solver_scene.py) | 粒子的位置、速度、质量和材料分配 |

## 示例

### 机器人与刚体

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/aloha-grasp.gif"><img src="assets/readme/aloha-grasp.gif" width="304" alt="ALOHA · 方块堆叠"></a><br>
      <a href="examples/rigid/aloha_grasp_box.py"><strong>ALOHA · 方块堆叠</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/g1-transport.gif"><img src="assets/readme/g1-transport.gif" width="304" alt="G1-D · 双臂搬运"></a><br>
      <a href="examples/rigid/g1_d_dual_arm_mobile_manipulation.py"><strong>G1-D · 双臂搬运</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/bottles.gif"><img src="assets/readme/bottles.gif" width="304" alt="八环境落瓶"></a><br>
      <a href="examples/rigid/multi_env_bottle_settle.py"><strong>八环境落瓶</strong></a>
    </td>
  </tr>
</table>

### 流体

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/fluid-batch.gif"><img src="assets/readme/fluid-batch.gif" width="304" alt="DFSPH · 三环境溃坝"></a><br>
      <a href="examples/fluid/sph_dam_break.py"><strong>DFSPH · 三环境溃坝</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/stir.gif"><img src="assets/readme/stir.gif" width="304" alt="烧杯搅拌"></a><br>
      <a href="examples/fluid/aloha_sph_beaker_stir.py"><strong>烧杯搅拌</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/pour.gif"><img src="assets/readme/pour.gif" width="304" alt="双杯倾倒"></a><br>
      <a href="examples/fluid/aloha_sph_beer_pour.py"><strong>双杯倾倒</strong></a>
    </td>
  </tr>
</table>

### 布料与接触

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/ipc-sweater.gif"><img src="assets/readme/ipc-sweater.gif" width="304" alt="IPC · 毛衣垂落"></a><br>
      <a href="examples/flexible/ipc_sweater_sphere.py"><strong>IPC · 毛衣垂落</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/sweater.gif"><img src="assets/readme/sweater.gif" width="304" alt="XPBD · 毛衣垂落"></a><br>
      <a href="examples/flexible/xpbd_sweater_sphere.py"><strong>XPBD · 毛衣垂落</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/curtain.gif"><img src="assets/readme/curtain.gif" width="304" alt="IPC · 扭转布料"></a><br>
      <a href="examples/flexible/ipc_cloth_fall.py"><strong>IPC · 扭转布料</strong></a>
    </td>
  </tr>
  <tr>
    <td colspan="3" align="center" valign="top">
      <a href="assets/readme/shirts.gif"><img src="assets/readme/shirts.gif" width="912" alt="XPBD · 三个并行环境中的 T 恤垂落"></a><br>
      <a href="examples/flexible/xpbd_tshirt_sphere.py"><strong>XPBD · 三个并行环境中的 T 恤垂落</strong></a>
    </td>
  </tr>
</table>

### 颗粒、变形与切割

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/sand-sweep.gif"><img src="assets/readme/sand-sweep.gif" width="304" alt="推板扫沙"></a><br>
      <a href="examples/mpm/aloha_mpm_sand_sweep.py"><strong>推板扫沙</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/powder-scoop.gif"><img src="assets/readme/powder-scoop.gif" width="304" alt="药勺取粉"></a><br>
      <a href="examples/mpm/aloha_mpm_powder_scoop.py"><strong>药勺取粉</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/foam-spread.gif"><img src="assets/readme/foam-spread.gif" width="304" alt="泡沫铺展"></a><br>
      <a href="examples/mpm/aloha_mpm_foam_spread.py"><strong>泡沫铺展</strong></a>
    </td>
  </tr>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/stamp.gif"><img src="assets/readme/stamp.gif" width="304" alt="压印与回弹"></a><br>
      <a href="examples/mpm/aloha_mpm_stamp_recovery.py"><strong>压印与回弹</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/cutting.gif"><img src="assets/readme/cutting.gif" width="304" alt="切割与夹取"></a><br>
      <a href="examples/mpm/aloha_mpm_slice_block.py"><strong>切割与夹取</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/materials.gif"><img src="assets/readme/materials.gif" width="304" alt="六种本构模型"></a><br>
      <a href="examples/mpm/mpm_lambda_letters.py"><strong>六种本构模型</strong></a>
    </td>
  </tr>
</table>

<details>
<summary><strong>运行示例</strong></summary>

按[安装说明](#安装)准备环境后，在仓库根目录执行下列命令。MTT S5000 用户请在官方 MUSA 容器内执行；NVIDIA GPU 用户请将 `--device musa:0` 替换为 `--device vulkan:0`。

**机器人与刚体**

```bash
python -m examples.rigid.aloha_grasp_box --device musa:0 --output outputs/stack
python -m examples.rigid.multi_env_bottle_settle --device musa:0 --mode per-world --output outputs/bottles
```

**流体**

```bash
python -m examples.fluid.sph_dam_break --device musa:0 --frames 120 --output outputs/dam.mp4
python -m examples.fluid.aloha_sph_beaker_stir --device musa:0 --output outputs/stir.mp4
```

**布料与接触**

```bash
python -m examples.flexible.xpbd_tshirt_sphere --device musa:0 --output outputs/shirts
python -m examples.flexible.ipc_cloth_fall --device musa:0 --output outputs/cloth_fall.mp4
```

**颗粒、变形与切割**

```bash
python -m examples.mpm.aloha_mpm_stamp_recovery --device musa:0 --frames 60 --output outputs/stamp.mp4
python -m examples.mpm.aloha_mpm_slice_block --device musa:0 --output outputs/cut.mp4
```

</details>

## 路径追踪渲染

[LambdaRender](src/lambdasim/rendering/) 使用 [MT LambdaRender Ektro](https://github.com/MooreThreads/MT-LambdaRender-Ektro) 的 **GPU 波前路径追踪器（Wavefront Path Tracer）**。它追踪光线在场景表面的多次反弹，模拟阴影、反射与折射。渲染无需图形桌面，连续切换相机时不会推进物理仿真。

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/color.png"><img src="assets/readme/color.png" width="304" alt="RGB 颜色"></a><br>
      <strong>RGB 颜色</strong>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/depth.png"><img src="assets/readme/depth.png" width="304" alt="深度图（伪彩色）"></a><br>
      <strong>深度图（伪彩色）</strong>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/segmentation.png"><img src="assets/readme/segmentation.png" width="304" alt="几何分割"></a><br>
      <strong>几何分割</strong>
    </td>
  </tr>
</table>

[ALOHA 相机示例](examples/rendering/aloha_camera.py)通过同一相机输出逐像素对齐的 RGB 图像、深度图和几何分割图。上方 RGB 图像使用 HDR 环境光渲染，未开启降噪。

- **材质与光照**：基于物理的材质支持反照率、粗糙度、金属度、法线贴图和折射。可组合使用 HDR 环境贴图、方向光和矩形面光源。
- **动态场景**：随仿真更新刚体位姿、变形网格顶点、相机和灯光。通过 [`max_resident`](src/lambdasim/rendering/render.py) 限制多环境渲染时同时驻留在内存中的渲染上下文数量。
- **降噪与抗锯齿**：LambdaRender 支持 ReLAX 时空降噪、时序抗锯齿（TAA）和 OIDN 单帧降噪。

## Lambda Engine

[Lambda Engine](lambda_engine/) 是可选的桌面编辑器，直接使用 Python 脚本中的 `Scene`。搭建场景时可在 OpenGL 视口中交互操作，切换到 LambdaRender 后查看路径追踪下的材质与光照。完成场景编译后，使用时间轴播放、暂停、单步推进或重置仿真。

| 工作流程 | 功能与示例 |
| :-- | :-- |
| 场景编辑 | 在场景树中选择对象，通过操纵器调整位姿，编辑材质绑定和灯光参数，将场景保存为 USD。使用可选资产库[加载 Galbot S1](examples/engine/s1_manipulation.py)。 |
| 机器人运动 | [拖动 Franka FR3 末端](examples/engine/ik_gizmo.py) 求解六自由度逆运动学，再用 MuJoCo Ektro [跟踪带关节速度限制的轨迹](examples/engine/ik_mujoco_trajectory.py)。 |
| 抓取标定 | 在视口中[交互标定料箱两侧的抓取槽](examples/engine/gripper_slot_bin_engine.py)，或通过 Python [将抓取组件写入 USD](examples/engine/gripper_slot_bin.py)。 |
| 传感器与可视化 | 将相机挂到机器人连杆上，调整灯光操纵器，或在 [3D 高斯场景中叠加机器人](examples/engine/gaussian_viewport.py)检查深度遮挡。 |
| 渲染工具 | 用面光源[渲染程序化场景](examples/engine/lambda_render.py)，或将[导出的碰撞网格](examples/engine/render_collision_mesh.py)渲染为 PNG 以检查几何形状。 |

## 安装

> **MTT S5000 仅支持摩尔线程提供的官方 MUSA Docker 镜像，宿主机驱动必须为 Linux DDK 5.2.0。**

MT LambdaSim 支持 **Linux x86-64** 和 **Python 3.10–3.12**。

| 硬件 | 安装方式 | 宿主机要求 | 设备参数 |
| :-- | :-- | :-- | :-- |
| 摩尔线程 MTT S5000 | **仅限官方 MUSA 镜像** | Linux DDK 5.2.0，Docker | `musa:0` |
| NVIDIA GPU | `pip`（wheel）或 `uv`（源码） | [Vulkan 1.4+ 加载器及兼容驱动](https://github.com/MooreThreads/ektro-LANG) | `vulkan:0` |
| CPU | `pip`（wheel）或 `uv`（源码） | — | `cpu` |

Vulkan 后端仅在 NVIDIA GPU 上验证过。

**MTT S5000：仅限官方 MUSA 镜像**

在宿主机上配置 [MT Container Toolkit](https://docs.mthreads.com/cloud-native/cloud-native-doc-online/install_guide/container_install/)，将 `mthreads` 设为 Docker 的默认运行时。

```bash
docker pull registry.mthreads.com/public/lambdax/mt_lambdasim:1.0.0-s5000-musa5.2.0-torch2.9.1.post1-py310-ubuntu22.04-20261225

docker run -it --name mt_lambdasim \
  --shm-size=16g \
  -e MTHREADS_VISIBLE_DEVICES=all \
  -w /workspace/MT-LambdaSim \
  registry.mthreads.com/public/lambdax/mt_lambdasim:1.0.0-s5000-musa5.2.0-torch2.9.1.post1-py310-ubuntu22.04-20261225 bash
```

退出后，执行 `docker start -ai mt_lambdasim` 可重新进入同一容器。

**NVIDIA GPU 或 CPU：安装预编译 wheel**

安装或升级到最新的兼容版本：

```bash
pip install --upgrade --extra-index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple/ mt_lambdasim
```

安装包名为 `mt_lambdasim`，在 Python 中使用 `lambdasim` 导入：

```python
import lambdasim as ls

with ls.Scene(num_envs=4) as scene:
    print(scene.num_envs)  # 4
```

**NVIDIA GPU 或 CPU：使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 从源码安装**

wheel 不包含[示例](#示例)及其配套资产。运行示例或进行源码开发时，请使用以下命令：

```bash
git clone https://github.com/MooreThreads/MT-LambdaSim.git
cd MT-LambdaSim
uv sync
source .venv/bin/activate
```

## 资产与扩展

**USD 资产库**：如果示例需要 [MT LambdaAssetDock](https://github.com/MooreThreads/MT-LambdaAssetDock)，请先安装 Git LFS，然后运行：

```bash
python assets/download_assets.py
```

[下载脚本](assets/download_assets.py) 默认将资产仓库放在 `assets/lambda-assetdock/`。如用 `--dest` 指定其他目录，请将 `LAMBDA_ASSETDOCK_DIR` 设为该目录。

**桌面编辑器**：[Lambda Engine](lambda_engine/) 可运行 [Franka 逆运动学](examples/engine/ik_gizmo.py)和 [G1-D 移动操作](examples/rigid/g1_d_dual_arm_mobile_manipulation.py)等交互示例。以下命令仅适用于有图形桌面的 NVIDIA GPU 和 CPU 环境：

```bash
uv sync --extra gui
uv run --extra gui python -m lambda_engine
```

**高斯渲染**：可选的 [LiteGS 扩展](src/lambdasim/gaussian/)（`gs`）依赖兼容的 MUSA 版 PyTorch 和 `torch_musa`，与桌面编辑器相互独立。

## 源码导航

源码入口：[场景与 USD](src/lambdasim/scene/) · [求解器](src/lambdasim/solvers/) · [运动学](src/lambdasim/kinematics/) · [导航](src/lambdasim/navigation/) · [渲染](src/lambdasim/rendering/) · [性能分析](src/lambdasim/profiling/)

## 参与贡献

[贡献指南](CONTRIBUTING.md) 介绍了开发环境配置、测试方法和提交规范。请通过 [GitHub Issues](https://github.com/MooreThreads/MT-LambdaSim/issues) 反馈问题或提出功能建议。

## 许可证

MT LambdaSim 采用 [Apache License 2.0](LICENSE.txt)。另请参阅[第三方声明](THIRD_PARTY_NOTICE.md)和 [Unitree G1-D 资产许可](assets/robots/g1_d/LICENSE)。
