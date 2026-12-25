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

"""Execute a two-box IK stacking trajectory with ALOHA across single or multi-ENV batches."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import ektro as ek
import numpy as np
from scipy.spatial.transform import Rotation

from lambdasim import (
    CameraSpec,
    LambdaRender,
    MujocoBuildConfig,
    MujocoPhysicsOptions,
    RenderConfig,
    RigidEntity,
    Scene,
    SolverMuJoCo,
    VideoSink,
    resolve_asset_path,
)
from lambdasim.assets.registry import Asset
from lambdasim.assets.rigid.primitives import PrimitiveSpec
from lambdasim.kinematics import IKSolver
from lambdasim.rendering.types import Camera

# Upper tabletop Z coordinate in world frame [m].
TABLE_TOP = 0.84
# Five 0.5 ms physics substeps per position-control sample [s].
CONTROL_DT = 0.0025
FRAME_STRIDE = 10
CAMERA_VIEWS = (
    # "head",
    "closeup",
)
# Darker tabletop and floor to improve contrast with the robot and boxes.
TABLE_COLOR = (0.12, 0.07, 0.04)
GROUND_COLOR = (0.06, 0.07, 0.09)

# Default ALOHA joint stabilization and position-drive gains.
ARM_JOINT_ARMATURE = (0.03, 0.03, 0.02, 0.01, 0.008, 0.008)
ARM_PASSIVE_DAMPING = (0.2, 0.2, 0.15, 0.1, 0.08, 0.08)
ARM_STIFFNESS = 1000.0
ARM_DAMPING = 100.0
ARM_MAX_FORCE = 1000.0
GRIPPER_STIFFNESS = 1000.0
GRIPPER_DAMPING = 100.0
GRIPPER_MAX_FORCE = 1000.0

# Default MuJoCo contact and solver configuration.
CONTACT_KE = 50000.0
CONTACT_KD = 500.0
CONTACT_CONDIM = 6
CONTACT_FRICTION = (2.0, 0.04, 0.0001)
BOX_FRICTION = (1.0, 0.005, 0.0001)
ALOHA_FALLBACK_SEEDS = (
    (0.0, 0.9, -1.4, 0.0, 0.6, 0.0),
    (0.0, 1.4, -0.5, 0.0, -0.8, 0.0),
    (0.0, 0.1, -2.2, 0.0, 0.8, 0.0),
)


@dataclass
class AlohaGraspWorld:
    """Bundle a finalized ALOHA tabletop scene with two per-ENV box targets."""

    # Finalized simulation scene owning the robot, table, and target box.
    scene: Scene
    # Rigid MuJoCo solver driving batched physics across all environments.
    solver: SolverMuJoCo
    # Articulated ALOHA dual-arm robot handle.
    robot: RigidEntity
    # Dynamic target box handle (shared or heterogeneous across environments).
    box: RigidEntity
    # Second dynamic box handle used for stacking.
    box_top: RigidEntity
    # Initial world root poses of the box across environments [m, xyzw], shape (W, 7).
    poses: np.ndarray
    # Box half-extents along local XYZ for each environment [m], shape (W, 3).
    sizes: np.ndarray
    # BoxTop half-extents along local XYZ for each environment [m], shape (W, 3).
    top_sizes: np.ndarray
    # RGB base color of each environment's box in [0, 1], shape (W, 3).
    colors: np.ndarray
    # RGB base color of each environment's BoxTop in [0, 1], shape (W, 3).
    top_colors: np.ndarray
    # Variant identifier assigned to each environment, length W.
    variants: tuple[int, ...]
    # Initial world root poses of the second box across environments [m, xyzw].
    top_poses: np.ndarray

    def reset(self) -> None:
        """Restore initial robot configuration and place every environment's box on the table."""
        self.scene.reset()
        self.box.set_root_pose(self.poses)
        self.box_top.set_root_pose(self.top_poses)


def _normalize_mode(mode: str) -> str:
    aliases = {
        "shared": "shared-world",
        "shared-world": "shared-world",
        "mixed": "per-world",
        "per-world": "per-world",
    }
    if mode not in aliases:
        raise ValueError(f"unsupported mode {mode!r}; expected 'shared-world' or 'per-world'")
    return aliases[mode]


def _apply_contact_profile(geom: Any) -> Any:
    solref = (2.0 / CONTACT_KD, CONTACT_KD / (2.0 * np.sqrt(CONTACT_KE)))
    return replace(
        geom,
        condim=CONTACT_CONDIM,
        friction=CONTACT_FRICTION,
        solref=solref,
    )


def _configure_aloha_dynamics(desc: Any) -> Any:
    base_link_collision_prefixes = (
        "/World/Embodies/aloha_agilex/Links/fl_base_link/Collisions/",
        "/World/Embodies/aloha_agilex/Links/fr_base_link/Collisions/",
    )
    joints = []
    for joint in desc.joints:
        short = joint.path.rsplit("/", 1)[-1]
        idx = int(short[-1]) - 1 if short.startswith(("fl_joint", "fr_joint")) and short[-1].isdigit() else -1
        if 0 <= idx < 6:
            joint = replace(
                joint,
                armature=(ARM_JOINT_ARMATURE[idx],),
                passive_damping=(ARM_PASSIVE_DAMPING[idx],),
            )
        joints.append(joint)

    actuators = []
    for actuator in desc.actuators:
        is_gripper = int(actuator.joint_path[-1]) > 6
        actuators.append(
            replace(
                actuator,
                mode="position",
                stiffness=GRIPPER_STIFFNESS if is_gripper else ARM_STIFFNESS,
                damping=GRIPPER_DAMPING if is_gripper else ARM_DAMPING,
                effort_limit=(GRIPPER_MAX_FORCE if is_gripper else ARM_MAX_FORCE,),
            )
        )

    bodies = tuple(replace(body, gravcomp=1.0) if "/Links/" in body.path else body for body in desc.bodies)
    geoms = tuple(
        _apply_contact_profile(geom)
        for geom in desc.geoms
        if (
            geom.collision_enabled
            and "/Visuals/" not in geom.path
            and not geom.path.startswith(base_link_collision_prefixes)
        )
    )
    return replace(
        desc,
        bodies=bodies,
        joints=tuple(joints),
        actuators=tuple(actuators),
        geoms=geoms,
    )


def build_aloha_grasp_world(
    *,
    num_envs: int = 1,
    mode: str = "shared-world",
    device: str = "musa:0",
    seed: int = 7,
) -> AlohaGraspWorld:
    """Build and finalize a single-Scene ALOHA box-grasp world for 1 or N environments.

    Args:
        num_envs: Number of parallel environments (``1`` for single-ENV).
        mode: Either ``"shared-world"`` (identical box dimensions across ENVs) or
            ``"per-world"`` (per-ENV box sizes and colors compiled into one batch).
        device: Target compute device such as ``"musa:0"``, ``"vulkan:0"`` or ``"cpu"``.
        seed: Random seed for per-world box geometry and color.

    Returns:
        Finalized ``AlohaGraspWorld`` ready for ``reset()`` and ``scene.step()``.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be positive, got {num_envs}")
    resolved_mode = _normalize_mode(mode)
    is_per_world = resolved_mode == "per-world" and num_envs > 1

    rng = np.random.default_rng(seed)
    aloha_usd = resolve_asset_path("robots/aloha-agilex/aloha-agilex.usda")

    box_name = "box"
    top_box_name = "box_top"
    variant_ids = np.arange(num_envs, dtype=int) if is_per_world else np.zeros(num_envs, dtype=int)

    scene = Scene(num_envs=num_envs)
    robot = scene.add_rigid(aloha_usd, name="robot", load_cameras=False)
    scene.add_plane("ground", width=12.0, length=12.0, color=GROUND_COLOR, physics=False)
    scene.add_table(
        "table",
        pos=(0.84, 0.29, TABLE_TOP),
        length=0.72,
        width=0.60,
        height=TABLE_TOP,
        color=TABLE_COLOR,
    )

    variant_specs: dict[int, tuple[np.ndarray, tuple[float, float, float], float]] = {}
    top_variant_specs: dict[int, tuple[np.ndarray, tuple[float, float, float], float]] = {}
    for key in map(int, variant_ids):
        if key not in variant_specs:
            half = (
                rng.uniform((0.016, 0.014, 0.015), (0.022, 0.021, 0.023))
                if is_per_world
                else np.array([0.020, 0.018, 0.019])
            )
            rgb = rng.uniform(0.12, 0.90, 3)
            color = (float(rgb[0]), float(rgb[1]), float(rgb[2])) if is_per_world else (0.25, 0.57, 0.83)
            z_init = float(TABLE_TOP + half[2] + 0.0005)
            variant_specs[key] = (np.asarray(half, dtype=np.float64), color, z_init)
            top_half = (
                rng.uniform((0.016, 0.014, 0.015), (0.022, 0.021, 0.023))
                if is_per_world
                else np.array([0.020, 0.018, 0.019])
            )
            top_rgb = rng.uniform(0.12, 0.90, 3)
            top_color = (
                (float(top_rgb[0]), float(top_rgb[1]), float(top_rgb[2])) if is_per_world else (0.85, 0.35, 0.18)
            )
            top_z_init = float(TABLE_TOP + top_half[2] + 0.0005)
            top_variant_specs[key] = (np.asarray(top_half, dtype=np.float64), top_color, top_z_init)

    variant_assets_list: list[Asset] = []
    top_variant_assets_list: list[Asset] = []
    for key in range(len(variant_specs)):
        half, color, z_init = variant_specs[key]
        spec = PrimitiveSpec(
            path=box_name,
            kind="box",
            position=(0.546, 0.29, z_init),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(float(half[0]), float(half[1]), float(half[2])),
            static=False,
            mass=0.045,
            friction=BOX_FRICTION,
        )
        variant_assets_list.append(
            Asset.from_geo_domain(
                None,
                source_uri=f"primitive://{box_name}/{key}",
                import_options={"primitive": spec, "color": color},
            )
        )
        top_half, top_color, top_z_init = top_variant_specs[key]
        top_spec = PrimitiveSpec(
            path=top_box_name,
            kind="box",
            position=(0.546, 0.20, top_z_init),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(float(top_half[0]), float(top_half[1]), float(top_half[2])),
            static=False,
            mass=0.045,
            friction=BOX_FRICTION,
        )
        top_variant_assets_list.append(
            Asset.from_geo_domain(
                None,
                source_uri=f"primitive://{top_box_name}/{key}",
                import_options={"primitive": top_spec, "color": top_color},
            )
        )

    if is_per_world:
        mapped_ids = [int(k) for k in variant_ids]
        box = scene.add_rigid(variants=variant_assets_list, variant_ids=mapped_ids, name=box_name)
        box_top = scene.add_rigid(variants=top_variant_assets_list, variant_ids=mapped_ids, name=top_box_name)
    else:
        box = scene.add_rigid(variant_assets_list[0], name=box_name)
        box_top = scene.add_rigid(top_variant_assets_list[0], name=top_box_name)

    poses = []
    sizes = []
    colors = []
    top_poses = []
    top_sizes = []
    top_colors = []
    for key in map(int, variant_ids):
        half, color, z_init = variant_specs[key]
        top_half, top_color, top_z_init = top_variant_specs[key]
        poses.append((0.546, 0.290, z_init, 0.0, 0.0, 0.0, 1.0))
        sizes.append(half)
        colors.append(np.asarray(color, dtype=np.float64))
        top_poses.append((0.546, 0.200, top_z_init, 0.0, 0.0, 0.0, 1.0))
        top_sizes.append(top_half)
        top_colors.append(np.asarray(top_color, dtype=np.float64))

    physics_options = MujocoPhysicsOptions(
        solver="newton",
        integrator="implicitfast",
        cone="elliptic",
        impratio=1000.0,
        iterations=15,
        ls_iterations=100,
        multiccd=True,
    )
    solver = scene.add_solver(
        SolverMuJoCo(
            physics_options=physics_options,
            configure_dynamics=_configure_aloha_dynamics,
            build_config=MujocoBuildConfig(nconmax=512, njmax=2048),
            substep_count=5,
            use_graph=str(device).startswith("musa"),
        )
    )

    scene.finalize(device=device)

    return AlohaGraspWorld(
        scene=scene,
        solver=solver,
        robot=robot,
        box=box,
        box_top=box_top,
        poses=np.asarray(poses, dtype=np.float32),
        sizes=np.asarray(sizes, dtype=np.float64),
        top_sizes=np.asarray(top_sizes, dtype=np.float64),
        colors=np.asarray(colors, dtype=np.float64),
        top_colors=np.asarray(top_colors, dtype=np.float64),
        variants=tuple(map(int, variant_ids)),
        top_poses=np.asarray(top_poses, dtype=np.float32),
    )


def _solve_batched_arm_ik(
    world: AlohaGraspWorld,
    ik: IKSolver,
    arm_q_cols: tuple[int, ...],
    arm_q: np.ndarray,
    goal_positions: np.ndarray,
    orientation: np.ndarray,
    stage_index: int,
) -> np.ndarray:
    """Solve all ENV arm targets in one batched IKSolver launch with singularity fallback."""
    num_envs = int(goal_positions.shape[0])
    device = ik.device
    q_rows = world.robot.get_qpos().refresh().to_list()
    seed_rows: list[list[float]] = []
    targets: list[ek.mat44] = []
    for row in range(num_envs):
        q_row = list(q_rows[row])
        for col, val in zip(arm_q_cols, arm_q[row], strict=True):
            q_row[col] = float(val)
        seed_rows.append(q_row)
        pos = goal_positions[row]
        targets.append(
            ek.mat44(
                [
                    [float(orientation[0, 0]), float(orientation[0, 1]), float(orientation[0, 2]), float(pos[0])],
                    [float(orientation[1, 0]), float(orientation[1, 1]), float(orientation[1, 2]), float(pos[1])],
                    [float(orientation[2, 0]), float(orientation[2, 1]), float(orientation[2, 2]), float(pos[2])],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
        )

    res = ik.solve(targets, qpos=ek.array(seed_rows, dtype=ek.float32, device=device))
    solved_q = res.joint_positions.to_list()
    pos_errs = res.position_error.to_list()
    rot_errs = res.rotation_error.to_list()
    updated = arm_q.copy()

    for row in range(num_envs):
        dp = float(pos_errs[row])
        dr = float(rot_errs[row])
        row_q = solved_q[row]
        if dp > 0.004 or dr > 0.04:
            fallback_rows = [seed_rows[row]]
            for preset in ALOHA_FALLBACK_SEEDS:
                cand = list(q_rows[row])
                for col, val in zip(arm_q_cols, preset, strict=True):
                    cand[col] = float(val)
                fallback_rows.append(cand)
            retry = ik.solve(targets[row], qpos=ek.array(fallback_rows, dtype=ek.float32, device=device))
            chosen = retry.best_index
            if chosen is None:
                costs = retry.cost.to_list()
                chosen = min(range(len(costs)), key=lambda idx: float(costs[idx]))
            dp = float(retry.position_error.to_list()[chosen])
            dr = float(retry.rotation_error.to_list()[chosen])
            row_q = retry.joint_positions.to_list()[chosen]
        if dp > 0.004 or dr > 0.04:
            raise ValueError(f"box stage {stage_index} ENV {row}: unreachable IK goal ({dp:.4f} m, {dr:.4f} rad)")
        updated[row] = [float(row_q[col]) for col in arm_q_cols]
    return updated


def _run_box_sequence(
    world: AlohaGraspWorld,
    box: RigidEntity,
    initial_poses: np.ndarray,
    box_sizes: np.ndarray,
    place_xy: tuple[float, float],
    support_box: RigidEntity | None,
    support_sizes: np.ndarray | None,
    ik: IKSolver,
    arm_q_cols: tuple[int, ...],
    target: np.ndarray,
    arm_q: np.ndarray,
    cols: list[int],
    stage_scale: float,
    sinks: dict[tuple[int, str], VideoSink],
    global_tick: int,
    renderer: LambdaRender | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run one box from its table pose to its stack pose."""

    half_heights = box_sizes[:, 2]
    stack_positions = np.column_stack(
        (
            np.full(initial_poses.shape[0], place_xy[0], dtype=np.float32),
            np.full(initial_poses.shape[0], place_xy[1], dtype=np.float32),
            TABLE_TOP + half_heights + 0.0005,
        )
    )
    orientation = Rotation.from_euler("y", 65.0, degrees=True).as_matrix()
    stages = (
        ("current", 0.0, False, 40),
        ("source", 0.085, False, 130),
        ("source", 0.002, False, 110),
        ("grasp", 0.002, True, 120),
        ("source", 0.125, True, 130),
        ("transfer", 0.125, True, 150),
        ("stack", 0.002, True, 100),
        ("stack", 0.002, False, 100),
        ("stack", 0.125, False, 100),
    )
    wait_ticks = 0
    stage_index = 0
    while stage_index < len(stages):
        stage_name, z_offset, closed, base_duration = stages[stage_index]
        # Sample the support center after lifting the payload.
        if stage_name == "transfer" and support_box is not None:
            assert support_sizes is not None
            stack_positions = support_box.get_link_poses().numpy()[:, 0, :3].copy()
            stack_positions[:, 2] += support_sizes[:, 2] + half_heights
        duration = max(1, round(base_duration * stage_scale))
        previous = target.copy()
        goal = previous.copy()
        source_positions = initial_poses[:, :3]
        waiting = False
        if stage_name == "grasp" and box.path == world.box_top.path:
            ee_poses = ik.compute_ee_poses().to_list()
            tcp = np.asarray([[row[0][0][3], row[0][1][3], row[0][2][3]] for row in ee_poses], dtype=np.float64)
            grasp = source_positions + (0.0, 0.0, z_offset)
            errors = np.linalg.norm(tcp - grasp, axis=1)
            waiting = not (errors <= 0.004).all()
            if waiting and wait_ticks >= round(1.0 / CONTROL_DT):
                row = int(errors.argmax())
                raise RuntimeError(f"{box.path} ENV {row}: gripper still open; TCP={tcp[row]}, grasp={grasp[row]}")
            if waiting:
                duration = 1
                closed = False
                wait_ticks += 1
        if stage_name != "current":
            base_positions = stack_positions if stage_name in ("transfer", "stack") else source_positions
            goal_positions = base_positions + np.asarray((0.0, 0.0, z_offset))
            arm_q = _solve_batched_arm_ik(
                world,
                ik,
                arm_q_cols,
                arm_q,
                goal_positions,
                orientation,
                stage_index,
            )
            goal[:, cols[:6]] = arm_q
        aperture = np.maximum(box_sizes[:, 1] - 0.003, 0.001) if closed else np.full(initial_poses.shape[0], 0.032)
        goal[:, cols[6:]] = np.column_stack((aperture, -aperture))
        tick = 1
        while tick <= duration:
            global_tick += 1
            alpha = tick / duration
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            target = ((1.0 - alpha) * previous + alpha * goal).astype(np.float32)
            world.robot.set_joint_targets(target)
            world.scene.step(dt=CONTROL_DT)
            if sinks and global_tick % FRAME_STRIDE == 0:
                sink_items = tuple(sinks.items())
                sink_index = 0
                while sink_index < len(sink_items):
                    (env, camera), sink = sink_items[sink_index]
                    sink.append(renderer.capture(env_id=env, camera=camera))
                    sink_index += 1
            tick += 1
        target = goal
        if not waiting:
            stage_index += 1
    return target, arm_q, global_tick


def run_aloha_grasp_box(
    *,
    num_envs: int = 1,
    mode: str = "shared-world",
    device: str = "musa:0",
    seed: int = 7,
    stage_scale: float = 2.0,
    output: str | Path | None = "outputs/aloha_grasp_box",
    record: bool = True,
    max_resident: int | None = None,
) -> None:
    """Track two sequential IK trajectories to stack two dynamic boxes with ALOHA.

    Args:
        num_envs: Number of parallel simulation environments (``1`` for single-ENV).
        mode: Batching mode, ``"shared-world"`` or ``"per-world"``.
        device: Target compute device such as ``"musa:0"``, ``"vulkan:0"`` or ``"cpu"``.
        seed: Random seed controlling tabletop XY positions and per-world box geometry.
        stage_scale: Multiplier applied to base stage durations (default ``2.0`` for full lift).
        output: Optional output directory for MP4 videos.
        record: When ``True``, ray-trace ``head`` and ``closeup`` MP4 videos for every ENV.
        max_resident: Maximum simultaneous resident renderer contexts when ``record=True``.

    """
    if stage_scale <= 0.0:
        raise ValueError(f"stage_scale must be positive, got {stage_scale}")
    resolved_mode = _normalize_mode(mode)
    if record and output is None:
        raise ValueError("output directory is required when record=True")

    out_dir = None if output is None else Path(output)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    world = build_aloha_grasp_world(
        num_envs=num_envs,
        mode=resolved_mode,
        device=device,
        seed=seed,
    )

    with ExitStack() as stack:
        stack.callback(world.scene.close)
        scene = world.scene
        world.reset()

        ee_link = next(p for p in world.robot.link_paths if p.endswith("/fl_link6"))
        arm_joints = [
            next(p for p in world.robot.actuated_joint_paths if p.endswith(f"/fl_joint{i}")) for i in range(1, 9)
        ]
        actuated_index = {path: idx for idx, path in enumerate(world.robot.actuated_joint_paths)}
        cols = [actuated_index[path] for path in arm_joints]
        arm_q_cols = tuple(world.robot.joint_paths.index(path) for path in arm_joints[:6])

        tcp_local = ek.math.transform_to_matrix(ek.transform(ek.vec3(0.14, 0.0, 0.0), ek.math.quat_identity()))
        ik = IKSolver(
            world.robot,
            ee_links=ee_link,
            active_joints=arm_joints[:6],
            ee_local_xforms=tcp_local,
            max_iters=64,
            position_tol=0.002,
            rotation_tol=0.02,
        )
        stack.callback(ik.close)
        target = world.robot.read("joint_target_pos").numpy().copy()

        renderer: LambdaRender | None = None
        sinks: dict[tuple[int, str], VideoSink] = {}
        if record and out_dir is not None:

            def cameras(env_id: int) -> tuple[Camera, Camera]:
                bx, by, bz = world.poses[env_id, :3]
                return (
                    Camera(
                        pos=(1.25, -0.55, 1.38),
                        lookat=(0.62, 0.29, TABLE_TOP + 0.06),
                        up=(0.0, 0.0, 1.0),
                        vfov=45.0,
                    ),
                    Camera(
                        pos=(float(bx + 0.28), float(by - 0.36), float(bz + 0.20)),
                        lookat=(float(bx), float(by), float(bz + 0.04)),
                        up=(0.0, 0.0, 1.0),
                        vfov=34.0,
                    ),
                )

            for view_index, cam_name in enumerate(CAMERA_VIEWS):
                scene.add_camera(CameraSpec(cam_name, lambda env, idx=view_index: cameras(env)[idx]))

            resident_cap = min(num_envs, 16) if max_resident is None else max_resident
            renderer = stack.enter_context(
                LambdaRender(
                    scene=scene,
                    device=device,
                    config=RenderConfig(spp=16),
                    max_resident=resident_cap,
                    backend="ektro",
                )
            )
            renderer.prepare()
            fps = max(1, round(1.0 / (CONTROL_DT * FRAME_STRIDE)))
            sinks = {
                (env, cam_name): stack.enter_context(VideoSink(out_dir / f"env_{env:02d}" / f"{cam_name}.mp4", fps=fps))
                for env in range(num_envs)
                for cam_name in CAMERA_VIEWS
            }

        target[:, cols[6:]] = [0.032, -0.032]
        global_tick = 0
        arm_q = np.zeros((num_envs, 6), dtype=np.float64)
        place_xy = (0.600, 0.290)
        target, arm_q, global_tick = _run_box_sequence(
            world,
            world.box,
            world.poses,
            world.sizes,
            place_xy,
            None,
            None,
            ik,
            arm_q_cols,
            target,
            arm_q,
            cols,
            stage_scale,
            sinks,
            global_tick,
            renderer=renderer,
        )
        target, arm_q, global_tick = _run_box_sequence(
            world,
            world.box_top,
            world.top_poses.copy(),
            world.top_sizes,
            place_xy,
            world.box,
            world.sizes,
            ik,
            arm_q_cols,
            target,
            arm_q,
            cols,
            stage_scale,
            sinks,
            global_tick,
            renderer=renderer,
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of parallel environments (1 for single-ENV, >1 for batched multi-ENV).",
    )
    parser.add_argument(
        "--mode",
        choices=("shared-world", "per-world"),
        default="shared-world",
        help="Compile shared or per-world heterogeneous box dimensions across ENVs.",
    )
    parser.add_argument(
        "--device",
        default="musa:0",
        help="Compute device for physics and rendering (e.g. 'musa:0', 'vulkan:0' or 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for tabletop XY positions and per-world box dimensions/colors.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/aloha_grasp_box"),
        help="Directory for recorded MP4 videos.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        default=True,
        help="Record live ray-traced head and closeup MP4 videos into --output (default).",
    )
    parser.add_argument(
        "--max-resident",
        type=int,
        default=None,
        help="Maximum resident native renderer contexts when --record is active.",
    )
    return parser.parse_args()


def main() -> None:
    """Parse CLI flags and run the ALOHA box-grasp trajectory."""
    args = _parse_args()
    run_aloha_grasp_box(
        num_envs=args.num_envs,
        mode=args.mode,
        device=args.device,
        seed=args.seed,
        output=args.output,
        record=args.record,
        max_resident=args.max_resident,
    )


if __name__ == "__main__":
    main()
