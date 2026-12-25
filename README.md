# MT LambdaSim

English · [简体中文](README_zh.md) | [Installation](#installation) · [Examples](#examples) · [Changelog](CHANGELOG.md)

**MT LambdaSim** is an open-source, GPU-accelerated **multiphysics simulation and rendering framework** built on [Moore Threads ektro LANG](https://github.com/MooreThreads/ektro-LANG).

Use the Python [`Scene`](src/lambdasim/scene/scene.py) API to run individual physics solvers or couple multiple solvers in a single simulation.

## Key features

- **[Physics solvers](#physics-solvers).** Use MuJoCo Ektro for rigid and articulated dynamics, XPBD and IPC for cloth, DFSPH for fluids, and MPM for granular flow, solid deformation, and cutting.
- **[High-throughput simulation](#multi-environment-simulation).** Run rigid-body, XPBD cloth, and DFSPH fluid simulations in batches. Vary initial conditions and reset individual environments.
- **[GPU path tracing](#path-tracing).** Render reflections, refraction, and shadows from multiple viewpoints. Each camera can capture RGB images with pixel-aligned depth and geometry segmentation maps.
- **[Interactive editing](#lambda-engine).** Build USD scenes in Lambda Engine, edit materials and lighting, and inspect simulation playback.
- **[Robotics](#robotics-and-rigid-bodies).** Import robot models in USD and URDF formats, solve inverse kinematics, and coordinate grippers, articulated arms, and mobile bases.

## Physics solvers

[MuJoCo Ektro](https://github.com/MooreThreads/MuJoCo-Ektro) provides rigid and articulated dynamics. [AlphaCore Ektro](https://github.com/MooreThreads/MT-Alphacore-Ektro) provides cloth, fluid, and solid mechanics solvers.

| Solver | Numerical method | Supported physics |
| :-- | :-- | :-- |
| [`SolverMuJoCo`](src/lambdasim/solvers/mujoco/solver.py) | Constrained multibody dynamics with MuJoCo Ektro | Rigid bodies and articulated systems with actuators, joint limits, and frictional contact |
| [`DFSPHSolver`](src/lambdasim/solvers/dfsph/solver.py) | Divergence-Free Smoothed Particle Hydrodynamics (DFSPH) | Incompressible free-surface flow with viscosity, surface tension, and moving boundaries |
| [`XPBDSolver`](src/lambdasim/solvers/xpbd/solver.py) | Extended Position-Based Dynamics (XPBD) | Cloth stretching, bending, self-collision, and attachment constraints in batched simulations |
| [`IPCSolver`](src/lambdasim/solvers/ipc/solver.py) | Triangular finite elements with Incremental Potential Contact (IPC) | Cloth deformation, self-contact, and frictional contact with rigid surfaces in a single environment |
| [`MPMLiteSolver`](src/lambdasim/solvers/mpm/solver.py) | Material Point Method (MPM) | Large deformations in elastoplastic solids, granular flow, and compaction |
| [`MPMCuttingSolver`](src/lambdasim/solvers/mpm/cutting_solver.py) | Total Lagrangian Material Point Method (TLMPM) | Cutting of elastic solids, separation along the cut, and subsequent recontact |

## Multi-environment simulation

MT LambdaSim runs multiple simulation environments in parallel on a single GPU. Each environment can start from a different initial state and be reset independently.

| Simulation | What can vary across environments |
| :-- | :-- |
| [Rigid bodies](src/lambdasim/solvers/mujoco/variants.py) | Object meshes and collision shapes, provided the joint structure stays the same |
| [DFSPH fluids](tests/sph/test_dfsph_solver_scene.py) | Initial fluid distribution, flow velocity, and boundary geometry |
| [XPBD cloth](tests/xpbd/test_multi_env.py) | Initial cloth shape and velocity, with the same mesh connectivity and constraints |
| [MPM solids](tests/mpm/test_mpm_solver_scene.py) and [cutting](tests/mpm/test_cutting_solver_scene.py) | Particle positions, velocities, masses, and material assignments |

## Examples

### Robotics and rigid bodies

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/aloha-grasp.gif"><img src="assets/readme/aloha-grasp.gif" width="304" alt="ALOHA · Box stacking"></a><br>
      <a href="examples/rigid/aloha_grasp_box.py"><strong>ALOHA · Box stacking</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/g1-transport.gif"><img src="assets/readme/g1-transport.gif" width="304" alt="G1-D · Bin transfer"></a><br>
      <a href="examples/rigid/g1_d_dual_arm_mobile_manipulation.py"><strong>G1-D · Bin transfer</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/bottles.gif"><img src="assets/readme/bottles.gif" width="304" alt="Eight bottle variants"></a><br>
      <a href="examples/rigid/multi_env_bottle_settle.py"><strong>Eight bottle variants</strong></a>
    </td>
  </tr>
</table>

### Fluids

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/fluid-batch.gif"><img src="assets/readme/fluid-batch.gif" width="304" alt="DFSPH · Dam break (3 envs)"></a><br>
      <a href="examples/fluid/sph_dam_break.py"><strong>DFSPH · Dam break (3 envs)</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/stir.gif"><img src="assets/readme/stir.gif" width="304" alt="Beaker stirring"></a><br>
      <a href="examples/fluid/aloha_sph_beaker_stir.py"><strong>Beaker stirring</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/pour.gif"><img src="assets/readme/pour.gif" width="304" alt="Liquid transfer"></a><br>
      <a href="examples/fluid/aloha_sph_beer_pour.py"><strong>Liquid transfer</strong></a>
    </td>
  </tr>
</table>

### Cloth and contact

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/ipc-sweater.gif"><img src="assets/readme/ipc-sweater.gif" width="304" alt="IPC · Sweater"></a><br>
      <a href="examples/flexible/ipc_sweater_sphere.py"><strong>IPC · Sweater</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/sweater.gif"><img src="assets/readme/sweater.gif" width="304" alt="XPBD · Sweater"></a><br>
      <a href="examples/flexible/xpbd_sweater_sphere.py"><strong>XPBD · Sweater</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/curtain.gif"><img src="assets/readme/curtain.gif" width="304" alt="IPC · Curtain"></a><br>
      <a href="examples/flexible/ipc_cloth_fall.py"><strong>IPC · Curtain</strong></a>
    </td>
  </tr>
  <tr>
    <td colspan="3" align="center" valign="top">
      <a href="assets/readme/shirts.gif"><img src="assets/readme/shirts.gif" width="912" alt="XPBD · T-shirt draping in 3 parallel environments"></a><br>
      <a href="examples/flexible/xpbd_tshirt_sphere.py"><strong>XPBD · T-shirt draping in 3 parallel environments</strong></a>
    </td>
  </tr>
</table>

### Granular media, deformation, and cutting

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/sand-sweep.gif"><img src="assets/readme/sand-sweep.gif" width="304" alt="Sand sweeping"></a><br>
      <a href="examples/mpm/aloha_mpm_sand_sweep.py"><strong>Sand sweeping</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/powder-scoop.gif"><img src="assets/readme/powder-scoop.gif" width="304" alt="Powder transfer"></a><br>
      <a href="examples/mpm/aloha_mpm_powder_scoop.py"><strong>Powder transfer</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/foam-spread.gif"><img src="assets/readme/foam-spread.gif" width="304" alt="Foam spreading"></a><br>
      <a href="examples/mpm/aloha_mpm_foam_spread.py"><strong>Foam spreading</strong></a>
    </td>
  </tr>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/stamp.gif"><img src="assets/readme/stamp.gif" width="304" alt="Stamp recovery"></a><br>
      <a href="examples/mpm/aloha_mpm_stamp_recovery.py"><strong>Stamp recovery</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/cutting.gif"><img src="assets/readme/cutting.gif" width="304" alt="Cutting and pickup"></a><br>
      <a href="examples/mpm/aloha_mpm_slice_block.py"><strong>Cutting and pickup</strong></a>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/materials.gif"><img src="assets/readme/materials.gif" width="304" alt="Six material models"></a><br>
      <a href="examples/mpm/mpm_lambda_letters.py"><strong>Six material models</strong></a>
    </td>
  </tr>
</table>

<details>
<summary><strong>Run the examples</strong></summary>

Run the commands from the repository root in the [environment for your hardware](#installation). On the MTT S5000, use the official MUSA container. On NVIDIA GPUs, replace `--device musa:0` with `--device vulkan:0`.

**Robotics and rigid bodies**

```bash
python -m examples.rigid.aloha_grasp_box --device musa:0 --output outputs/stack
python -m examples.rigid.multi_env_bottle_settle --device musa:0 --mode per-world --output outputs/bottles
```

**Fluids**

```bash
python -m examples.fluid.sph_dam_break --device musa:0 --frames 120 --output outputs/dam.mp4
python -m examples.fluid.aloha_sph_beaker_stir --device musa:0 --output outputs/stir.mp4
```

**Cloth and contact**

```bash
python -m examples.flexible.xpbd_tshirt_sphere --device musa:0 --output outputs/shirts
python -m examples.flexible.ipc_cloth_fall --device musa:0 --output outputs/cloth_fall.mp4
```

**Granular media, deformation, and cutting**

```bash
python -m examples.mpm.aloha_mpm_stamp_recovery --device musa:0 --frames 60 --output outputs/stamp.mp4
python -m examples.mpm.aloha_mpm_slice_block --device musa:0 --output outputs/cut.mp4
```

</details>

## Path tracing

[LambdaRender](src/lambdasim/rendering/) uses the [MT LambdaRender Ektro](https://github.com/MooreThreads/MT-LambdaRender-Ektro) **GPU wavefront path tracer**. It follows light through multiple surface interactions to render shadows, reflections, and refraction. Camera rendering runs headlessly and uses the current simulation state without advancing physics.

<table>
  <tr>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/color.png"><img src="assets/readme/color.png" width="304" alt="RGB"></a><br>
      <strong>RGB</strong>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/depth.png"><img src="assets/readme/depth.png" width="304" alt="Depth (colorized)"></a><br>
      <strong>Depth (colorized)</strong>
    </td>
    <td width="33.33%" align="center" valign="top">
      <a href="assets/readme/segmentation.png"><img src="assets/readme/segmentation.png" width="304" alt="Geometry segmentation"></a><br>
      <strong>Geometry segmentation</strong>
    </td>
  </tr>
</table>

The [ALOHA camera example](examples/rendering/aloha_camera.py) captures aligned RGB, depth, and geometry segmentation from one camera. The RGB image above was rendered with HDR lighting and no denoising.

- **Materials and illumination.** Use physically based materials with albedo, roughness, metalness, normal maps, and refraction. Combine HDR environment maps, directional lights, and rectangular area lights.
- **Dynamic scenes.** Update rigid transforms, deforming mesh vertices, lights, and cameras. Use [`max_resident`](src/lambdasim/rendering/render.py) to limit the number of renderer contexts kept in memory across environments.
- **Denoising and anti-aliasing.** LambdaRender supports ReLAX spatiotemporal denoising, temporal anti-aliasing (TAA), and OIDN for single-frame denoising.

## Lambda Engine

[Lambda Engine](lambda_engine/) is the optional desktop editor for the same `Scene` used by Python scripts. Assemble a scene, inspect it in the OpenGL viewport, and switch to the LambdaRender delegate to check path-traced materials and lighting. Once the scene is finalized, use the timeline to play, pause, step, and reset the simulation.

| Workflow | What to try |
| :-- | :-- |
| Scene authoring | Browse the scene hierarchy, transform objects with gizmos, edit material bindings and light parameters, and save scene changes to USD. [Load a Galbot S1 scene](examples/engine/s1_manipulation.py) with the optional asset library. |
| Robot motion | [Drag a Franka FR3 end effector](examples/engine/ik_gizmo.py) to solve six-axis IK, then [track a rate-limited joint trajectory](examples/engine/ik_mujoco_trajectory.py) with MuJoCo Ektro. |
| Grasp authoring | [Calibrate grasp slots on a bin](examples/engine/gripper_slot_bin_engine.py) in the viewport or [write the same component to USD](examples/engine/gripper_slot_bin.py) from Python. |
| Sensors and visualization | Attach cameras to robot links, inspect light gizmos, and [overlay a robot on a 3D Gaussian scene](examples/engine/gaussian_viewport.py) to examine occlusion. |
| Rendering utilities | [Render a procedural scene](examples/engine/lambda_render.py) with an area light or [inspect an exported collision mesh](examples/engine/render_collision_mesh.py) as a PNG. |

## Installation

> **MTT S5000 requires the official MUSA Docker image from Moore Threads and Linux DDK 5.2.0 on the host.**

MT LambdaSim supports **Linux x86-64** and **Python 3.10–3.12**.

| Hardware | Installation method | Host requirements | Device |
| :-- | :-- | :-- | :-- |
| Moore Threads MTT S5000 | **Official MUSA image only** | Linux DDK 5.2.0, Docker | `musa:0` |
| NVIDIA GPU | `pip` (wheel) or `uv` (source) | [Vulkan 1.4+ loader and compatible driver](https://github.com/MooreThreads/ektro-LANG) | `vulkan:0` |
| CPU | `pip` (wheel) or `uv` (source) | — | `cpu` |

The Vulkan backend has been tested only on NVIDIA GPUs.

**MTT S5000 — official MUSA image only**

Configure [MT Container Toolkit](https://docs.mthreads.com/cloud-native/cloud-native-doc-online/install_guide/container_install/) on the host with `mthreads` as Docker’s default runtime.

```bash
docker pull registry.mthreads.com/public/lambdax/mt_lambdasim:1.0.0-s5000-musa5.2.0-torch2.9.1.post1-py310-ubuntu22.04-20261225

docker run -it --name mt_lambdasim \
  --shm-size=16g \
  -e MTHREADS_VISIBLE_DEVICES=all \
  -w /workspace/MT-LambdaSim \
  registry.mthreads.com/public/lambdax/mt_lambdasim:1.0.0-s5000-musa5.2.0-torch2.9.1.post1-py310-ubuntu22.04-20261225 bash
```

After exiting, run `docker start -ai mt_lambdasim` to reopen the same container.

**NVIDIA GPU or CPU — prebuilt wheel**

Install or upgrade to the latest compatible release:

```bash
pip install --upgrade --extra-index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple/ mt_lambdasim
```

The distribution name is `mt_lambdasim`. In Python, import `lambdasim`:

```python
import lambdasim as ls

with ls.Scene(num_envs=4) as scene:
    print(scene.num_envs)  # 4
```

**NVIDIA GPU or CPU — source installation with [uv](https://docs.astral.sh/uv/getting-started/installation/)**

The wheel does not include the [examples](#examples) or their assets. To run the examples or develop from source, use the repository checkout:

```bash
git clone https://github.com/MooreThreads/MT-LambdaSim.git
cd MT-LambdaSim
uv sync
source .venv/bin/activate
```

## Assets and extensions

**USD assets.** For examples that require [MT LambdaAssetDock](https://github.com/MooreThreads/MT-LambdaAssetDock), install Git LFS and run:

```bash
python assets/download_assets.py
```

The [downloader](assets/download_assets.py) checks out the assets under `assets/lambda-assetdock/`. If you use `--dest`, set `LAMBDA_ASSETDOCK_DIR` to that checkout.

**Desktop editor.** [Lambda Engine](lambda_engine/) runs the interactive [Franka IK](examples/engine/ik_gizmo.py) and [G1-D mobile manipulation](examples/rigid/g1_d_dual_arm_mobile_manipulation.py) examples. The following commands apply only to NVIDIA GPU and CPU installations with a graphical desktop:

```bash
uv sync --extra gui
uv run --extra gui python -m lambda_engine
```

**Gaussian rendering.** The optional [LiteGS integration](src/lambdasim/gaussian/) (`gs` extra) requires a compatible MUSA build of PyTorch and `torch_musa`. It is separate from the desktop editor.

## Source guide

Explore the source: [Scene and USD](src/lambdasim/scene/) · [Solvers](src/lambdasim/solvers/) · [Kinematics](src/lambdasim/kinematics/) · [Navigation](src/lambdasim/navigation/) · [Rendering](src/lambdasim/rendering/) · [Profiling](src/lambdasim/profiling/)

## Contributing

See the [contribution guide](CONTRIBUTING.md) for development setup, tests, and pull requests. Use [GitHub Issues](https://github.com/MooreThreads/MT-LambdaSim/issues) for bug reports and feature requests.

## License

MT LambdaSim is released under the [Apache License 2.0](LICENSE.txt). See the [third-party notices](THIRD_PARTY_NOTICE.md) and the [Unitree G1-D asset license](assets/robots/g1_d/LICENSE).
