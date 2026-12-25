# Changelog

## 1.0.0

Initial open-source release of MT LambdaSim, a GPU-accelerated multiphysics simulation and rendering framework built on Moore Threads ektro LANG.

- **Scene API.** Run individual solvers or couple them in a single Python `Scene`. Import URDF models and load or save USD scenes.
- **Physics.** MuJoCo Ektro provides rigid and articulated dynamics. AlphaCore Ektro provides DFSPH for fluids, XPBD and IPC for cloth, and MPM for granular flow, solid deformation, and cutting.
- **Parallel simulation.** Run independent environments in a single GPU batch with different initial conditions and selective resets for rigid bodies, DFSPH fluids, XPBD cloth, and MPM solids.
- **Rendering.** LambdaRender uses GPU wavefront path tracing to render multiple camera views with aligned RGB, depth, and geometry segmentation.
- **Robotics.** Solve inverse kinematics, plan joint trajectories, and control grippers and mobile bases.
- **Interactive editing.** Lambda Engine provides a desktop editor for scene authoring, material and lighting adjustments, and simulation playback.

See [Installation](README.md#installation) for platform requirements and [Examples](README.md#examples) for runnable simulations.
