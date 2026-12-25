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

"""Native MuJoCo-Ektro solver and the lifetime of its borrowed device fields."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any

import ektro as ek
import mujoco
import mujoco_ektro
import numpy as np
from mujoco_ektro._src import derivative as mujoco_ektro_derivative
from mujoco_ektro._src import forward as mujoco_ektro_forward

from lambdasim.assets.rigid.kinematics import body_owners_by_entity, joint_si_limits
from lambdasim.assets.rigid.primitives import CompiledEntity
from lambdasim.assets.rigid.selection import select_rigid_description
from lambdasim.core.group_signature import CaptureSignature
from lambdasim.core.types import SolverFieldSpec, StepContext
from lambdasim.solvers.mujoco.compiler import (
    _actuator_control_source,
    _build_mujoco_spec,
    _find_name_id,
    _initial_control_targets,
    _initial_joint_state,
)
from lambdasim.solvers.mujoco.kernels import (
    _CONTROL_JOINT_TARGET_POS,
    _CONTROL_JOINT_TARGET_VEL,
    _interpolate_mocap_target_kernel,
    _limit_actuator_control_kernel,
    _mark_reset_rows,
    _reset_position_targets_kernel,
    _restore_inactive_act_kernel,
    _restore_inactive_state_kernel,
    _restore_rows2,
    _restore_rows3,
    _upload_actuator_control_kernel,
    _write_body_state_kernel,
    scatter_free_pose,
)
from lambdasim.solvers.mujoco.option_bits import backend_flags
from lambdasim.solvers.mujoco.options import (
    MujocoBuildConfig,
    MujocoPhysicsOptions,
)
from lambdasim.solvers.mujoco.runtime import MujocoEktroRuntime
from lambdasim.solvers.mujoco.variants import bind_variant_rows, compile_variant_models
from lambdasim.solvers.protocol import BaseSolver

if TYPE_CHECKING:
    from lambdasim.core.simdata import SimData
    from lambdasim.scene.scene import Scene


class SolverMuJoCo(BaseSolver):
    """Batched native MuJoCo-Ektro rigid and articulated dynamics solver.

    ``SolverMuJoCo`` compiles all ``"rigid"`` entities declared on a ``Scene`` into a GPU-resident
    MuJoCo-Ektro batch and publishes per-entity ``qpos``, ``qvel``, ``ctrl``, ``joint_target_pos``,
    ``joint_target_vel``, ``body_q``, and ``body_qd`` slices into ``SimData``.

    Multi-ENV execution modes:
        - **Shared-world**: When every environment mounts identical assets, one broadcast ``Model``
          is paired with ``num_envs`` independent ``Data`` rows.
        - **Per-world variants**: When environments mount different object assets sharing the same
          kinematic tree (for example random bottle meshes with differing collider counts),
          ``variants.py`` builds a pooled mesh bank with pre-baked convex hulls, aligns canonical
          collider slots masked by per-world ``geom_active[W, ngeom]``, and expands differing
          per-world model parameters along dimension ``0`` without splitting into separate solvers.
        - **Graph capture & masked stepping**: When ``use_graph=True``, the substep pipeline
          (actuator rate limiting, ``mujoco_ektro.step``, and inactive-world state restoration via
          fixed-address ``active_mask[W]``) is captured once and replayed across full and selected
          ``env_ids`` steps and in-place resets without graph recapture.
    """

    name = "mujoco_ektro"
    entity_kinds = frozenset({"rigid"})

    def __init__(
        self,
        *,
        contact: Mapping[str, Any] | None = None,
        configure_dynamics=None,
        model_extension=None,
        physics_options: MujocoPhysicsOptions | Mapping[str, Any] | None = None,
        build_config: MujocoBuildConfig | None = None,
        substep_count: int = 1,
        use_graph: bool = False,
    ) -> None:
        """Configure the MuJoCo-Ektro rigid solver before ``Scene.finalize``.

        Args:
            contact: Optional global geom contact overrides (``condim``, ``friction``, ``solref``,
                ``solimp``) applied across compiled collision geometries.
            configure_dynamics: Optional callback ``(RigidEntityDesc) -> RigidEntityDesc`` invoked
                once per unique environment asset composition to tune joint armature, damping, or
                actuator gains before building ``MjSpec``.
            model_extension: Optional per-solver edit_spec and bind hooks for native contacts.
            physics_options: ``MujocoPhysicsOptions`` instance or mapping configuring integrator,
                constraint solver, tolerances, iterations, and ``multiccd``.
            build_config: ``MujocoBuildConfig`` setting ``nconmax``, ``njmax``, convex hull vertex
                cap ``mesh_maxhullvert``, group collision filtering, and ``mocap_body_paths``.
            substep_count: Positive number of MuJoCo integration substeps per ``Scene.step`` call.
            use_graph: Capture the per-substep GPU execution graph at ``finalize`` and replay it across
                steps and in-place resets to eliminate Python launch overhead and MUSA graph churn.
        """
        if physics_options is None:
            options = MujocoPhysicsOptions()
        elif isinstance(physics_options, MujocoPhysicsOptions):
            options = physics_options
        elif isinstance(physics_options, Mapping):
            allowed = {item.name for item in fields(MujocoPhysicsOptions)}
            unknown = sorted(set(physics_options) - allowed)
            if unknown:
                raise ValueError(f"unknown MuJoCo options: {unknown}")
            options = MujocoPhysicsOptions(**dict(physics_options))
        else:
            raise TypeError("physics_options must be MujocoPhysicsOptions, mapping, or None")
        if build_config is None:
            build_config = MujocoBuildConfig()
        if isinstance(substep_count, bool) or not isinstance(substep_count, int) or substep_count <= 0:
            raise ValueError("substep_count must be a positive integer")
        self.physics_options = options
        self.build_config = build_config
        self.substep_count = substep_count

        self.use_graph = use_graph
        self.rigid_entity = None
        self.variants = ()

        self.configure_dynamics = configure_dynamics
        self.model_extension = model_extension
        self.descriptions = ()
        self.contact = dict(contact or {})
        self.runtime: MujocoEktroRuntime | None = None
        self.sim_data = None
        self._body_q = None
        self._body_qd = None
        self._field_values: dict[str, Any] = {}

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def body_q(self):
        """Return the published link poses as XYZ [m] and XYZW rotations."""
        return self._body_q

    @property
    def body_qd(self):
        """Return link-origin world velocities in [m/s] and [rad/s]."""
        return self._body_qd

    @property
    def mujoco_model(self):
        """Return the compiled host MuJoCo model, or ``None`` before finalize."""
        return None if self.runtime is None else self.runtime.host_model

    @property
    def mujoco_data(self):
        """Return the host MuJoCo initialization data, or ``None`` before finalize."""
        return None if self.runtime is None else self.runtime.host_data

    @property
    def ektro_model(self):
        """Return the native device MuJoCo model, or ``None`` before finalize."""
        return None if self.runtime is None else self.runtime.ektro_model

    @property
    def ektro_data(self):
        """Return the native device MuJoCo state, or ``None`` before finalize."""
        return None if self.runtime is None else self.runtime.ektro_data

    # ------------------------------------------------------------------------------------
    # ------------------------------ compilation & binding -------------------------------
    # ------------------------------------------------------------------------------------

    def _writeback_body_state(self) -> None:
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("MuJoCo Ektro runtime is not initialized")
        if self._body_q is not None:
            ek.launch(
                _write_body_state_kernel,
                args=[
                    runtime.body_mapping,
                    runtime.ektro_data.xpos,
                    runtime.ektro_data.xquat,
                    runtime.ektro_data.cvel,
                    runtime.ektro_data.subtree_com,
                    runtime.ektro_model.body_rootid,
                    self._body_q,
                    self._body_qd,
                ],
                dim=(runtime.num_envs, int(runtime.ektro_model.nbody)),
                device=runtime.device,
            )

    def _writeback(self) -> None:
        self._writeback_body_state()

    def finalize(
        self,
        scene: Scene,
        sim_data: SimData,
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
    ) -> None:
        """Consume Scene-compiled rigid compositions and publish device fields."""
        self._sim_data = sim_data
        self._scene = scene
        device, num_envs = sim_data.device, sim_data.num_envs
        if self.use_graph and not ek.graph_capabilities(device).capture_replay:
            self.use_graph = False

        if len(compiled_rigid_by_env) != num_envs:
            raise ValueError(
                "compiled_rigid_by_env must contain one CompiledEntity per ENV; "
                f"got {len(compiled_rigid_by_env)} for {num_envs}"
            )
        if not compiled_rigid_by_env:
            raise ValueError("SolverMuJoCo requires at least one rigid entity")

        unique_compiled_count = len({id(item) for item in compiled_rigid_by_env})
        transformed = {}
        for compiled in compiled_rigid_by_env:
            identity = id(compiled)
            if identity in transformed:
                continue
            desc = compiled.description
            if self.contact:
                desc = replace(desc, geoms=tuple(replace(geom, **self.contact) for geom in desc.geoms))
            transformed[identity] = self.configure_dynamics(desc) if self.configure_dynamics is not None else desc
        rows = [transformed[id(item)] for item in compiled_rigid_by_env]
        rigid_entity = self.rigid_entity = rows[0]
        self.descriptions = tuple(rows)
        self.variants = self.descriptions if unique_compiled_count > 1 else ()

        selection = select_rigid_description(rigid_entity)
        if self.variants:
            if len(self.variants) != num_envs or self.variants[0] is not rigid_entity:
                raise ValueError("variants must contain one description per ENV, including row zero as base")
            host_models = compile_variant_models(
                self.variants,
                selection,
                self.physics_options,
                self.build_config,
                extension=self.model_extension,
            )
            # Retain source geom names after the padded carrier replaces them with slot IDs.
            names_by_model = {}
            for original, slots in zip(host_models.originals, host_models.slots, strict=True):
                if id(original) not in names_by_model:
                    names_by_model[id(original)] = {int(slot): original.geom(i).name for i, slot in enumerate(slots)}
            self._variant_geom_names = tuple(names_by_model[id(model)] for model in host_models.originals)
            host_model = host_models.carrier
        else:
            spec = _build_mujoco_spec(
                rigid_entity,
                selection,
                self.physics_options,
                self.build_config,
            )
            if self.model_extension is not None:
                self.model_extension.edit_spec(spec, {g.path: g.path for g in rigid_entity.geoms})
            host_model = spec.compile()

        host_data = mujoco.MjData(host_model)
        joint_by_path = {joint.path: joint for joint in rigid_entity.joints}
        actuator_by_path = {actuator.path: actuator for actuator in rigid_entity.actuators}
        if self.variants:
            states = [
                _initial_joint_state(
                    desc,
                    select_rigid_description(desc),
                    model,
                )
                for desc, model in zip(self.variants, host_models.originals)
            ]
        else:
            states = [_initial_joint_state(rigid_entity, selection, host_model)] * num_envs
        initial_qpos, initial_qvel = zip(*states)
        qpos_initial, qvel_initial = states[0]
        host_data.qpos[:] = qpos_initial
        host_data.qvel[:] = qvel_initial

        # The native model owns contacts and constraints. Import only initial
        # kinematics, then evaluate dynamics with the bound device model.
        mujoco.mj_kinematics(host_model, host_data)

        # Translate host MuJoCo option flags to MuJoCo-Ektro masks on import only.
        host_flags = host_model.opt.enableflags, host_model.opt.disableflags
        try:
            host_model.opt.enableflags, host_model.opt.disableflags = backend_flags(*host_flags)
            mask = host_models.collision_mask() if self.variants else None
            ektro_model = mujoco_ektro.put_model(host_model, device=device, geom_active=mask)
        finally:
            host_model.opt.enableflags, host_model.opt.disableflags = host_flags
        if self.variants:
            bind_variant_rows(ektro_model, host_models, device)
        if self.model_extension is not None:
            self.model_extension.bind(host_model, ektro_model, device)

        # Ektro data capacity is not inherited from the host model; without explicit
        # values put_data estimates it and silently truncates overflowing constraints.
        ektro_data = mujoco_ektro.put_data(
            ektro_model,
            host_data,
            nworld=num_envs,
            nconmax=self.build_config.nconmax,
            njmax=self.build_config.njmax,
            device=device,
        )
        if self.variants:
            host_models.initialize_geom_poses(ektro_data, host_data)
            ektro_data.qpos.assign(initial_qpos)
            ektro_data.qvel.assign(initial_qvel)

        selected_body_paths = selection.body_paths
        body_mapping = [-1] * int(host_model.nbody)
        for body_path in selected_body_paths:
            body_id = _find_name_id(host_model, mujoco.mjtObj.mjOBJ_BODY, body_path)
            body_mapping[body_id] = selected_body_paths.index(body_path)

        joint_qpos_addresses = []
        joint_qvel_addresses = []
        q_starts = []
        qd_starts = []
        q_total = 0
        qd_total = 0
        for joint_path in selection.joint_paths:
            joint = joint_by_path[joint_path]
            joint_id = _find_name_id(host_model, mujoco.mjtObj.mjOBJ_JOINT, joint_path)
            joint_qpos_addresses.append(int(host_model.jnt_qposadr[joint_id]))
            joint_qvel_addresses.append(int(host_model.jnt_dofadr[joint_id]))
            q_starts.append(q_total)
            qd_starts.append(qd_total)
            q_total += {"free": 7, "ball": 4, "hinge": 1, "slide": 1, "fixed": 0}[joint.joint_type]
            qd_total += {"free": 6, "ball": 3, "hinge": 1, "slide": 1, "fixed": 0}[joint.joint_type]

        joint_index_by_path = {joint_path: index for index, joint_path in enumerate(selection.joint_paths)}
        actuator_control_sources = []
        actuator_velocity_limits = []
        actuator_q_target_indices = []
        actuator_qd_target_indices = []
        actuator_qpos_addresses = []
        for actuator_path in selection.actuator_paths:
            actuator = actuator_by_path[actuator_path]
            joint_index = joint_index_by_path[actuator.joint_path]
            actuator_control_sources.append(_actuator_control_source(actuator.mode))
            actuator_q_target_indices.append(q_starts[joint_index])
            actuator_qd_target_indices.append(qd_starts[joint_index])
            actuator_qpos_addresses.append(joint_qpos_addresses[joint_index])
            limit = joint_by_path[actuator.joint_path].velocity_limit
            actuator_velocity_limits.append(float("inf") if limit is None else float(limit))

        initial_q_targets, initial_qd_targets = _initial_control_targets(
            rigid_entity,
            selection,
            num_envs=num_envs,
            q_total=q_total,
            qd_total=qd_total,
            q_starts=q_starts,
            qd_starts=qd_starts,
            joint_index_by_path=joint_index_by_path,
        )
        initial_ctrl_row = np.zeros((1, len(selection.actuator_paths)), dtype=np.float32)
        for actuator_index, source in enumerate(actuator_control_sources):
            if source == _CONTROL_JOINT_TARGET_POS:
                initial_ctrl_row[0, actuator_index] = initial_q_targets[0, actuator_q_target_indices[actuator_index]]
            elif source == _CONTROL_JOINT_TARGET_VEL:
                initial_ctrl_row[0, actuator_index] = initial_qd_targets[0, actuator_qd_target_indices[actuator_index]]
        body_mapping_array = ek.array(body_mapping, device=device, dtype=ek.int32)
        self._body_q = ek.zeros((num_envs, len(selected_body_paths), 7), dtype=ek.float32, device=device)
        self._body_qd = ek.zeros((num_envs, len(selected_body_paths), 6), dtype=ek.float32, device=device)
        self._field_values = {
            "qpos": ektro_data.qpos,
            "qvel": ektro_data.qvel,
            "body_q": self._body_q,
            "body_qd": self._body_qd,
            "ctrl": ek.zeros((num_envs, len(selection.actuator_paths)), dtype=ek.float32, device=device),
            "joint_target_pos": ek.array(initial_q_targets, dtype=ek.float32, device=device),
            "joint_target_vel": ek.array(initial_qd_targets, dtype=ek.float32, device=device),
        }
        owners = body_owners_by_entity(rigid_entity, tuple(scene._entities))
        joints = {j.path: j for j in rigid_entity.joints}
        acts = {a.path: a for a in rigid_entity.actuators}
        self.free_qadr = {}
        for entity in scene.entities:
            if entity.kind != "rigid":
                continue
            path = entity.path
            bodies = [i for i, p in enumerate(selected_body_paths) if owners.get(p) == path]
            qs = []
            vs = []
            pt = []
            vt = []
            entity_joint_paths = []
            entity_actuated_joint_paths = []
            entity_dof_limits = []
            entity_actuated_dof_limits = []

            for i, jp in enumerate(selection.joint_paths):
                j = joints[jp]
                if owners.get(j.child_body_path) != path or j.joint_type == "fixed":
                    continue
                nq, nv = {"free": (7, 6), "ball": (4, 3)}.get(j.joint_type, (1, 1))
                address = joint_qpos_addresses[i]
                # Expose quaternion components in public XYZW order on both reads and writes.
                order = {"free": (0, 1, 2, 4, 5, 6, 3), "ball": (1, 2, 3, 0)}.get(j.joint_type, (0,))
                qs.extend(address + offset for offset in order)
                vs.extend(range(joint_qvel_addresses[i], joint_qvel_addresses[i] + nv))
                entity_joint_paths.append(jp)
                joint_limits = joint_si_limits(j)
                entity_dof_limits.extend(joint_limits)

                if j.joint_type == "free":
                    self.free_qadr[path] = joint_qpos_addresses[i]
                if any(act.joint_path == jp for act in acts.values()):
                    pt.extend(range(q_starts[i], q_starts[i] + nq))
                    vt.extend(range(qd_starts[i], qd_starts[i] + nv))
                    entity_actuated_joint_paths.append(jp)
                    entity_actuated_dof_limits.extend(joint_limits)

            ctrl = [
                i
                for i, ap in enumerate(selection.actuator_paths)
                if owners.get(joints[acts[ap].joint_path].child_body_path) == path
            ]
            entity._bind_topology_metadata(
                link_paths=tuple(selected_body_paths[i] for i in bodies),
                joint_paths=tuple(entity_joint_paths),
                actuated_joint_paths=tuple(entity_actuated_joint_paths),
                actuator_paths=tuple(selection.actuator_paths[i] for i in ctrl),
                dof_limits=tuple(entity_dof_limits),
                actuated_dof_limits=tuple(entity_actuated_dof_limits),
            )
            for field, array, cols in [
                ("qpos", ektro_data.qpos, qs),
                ("qvel", ektro_data.qvel, vs),
                ("body_q", self._body_q, bodies),
                ("body_qd", self._body_qd, bodies),
                ("ctrl", self._field_values["ctrl"], ctrl),
                ("joint_target_pos", self._field_values["joint_target_pos"], pt),
                ("joint_target_vel", self._field_values["joint_target_vel"], vt),
            ]:
                sim_data.bind_group(path, entity._spec.group_id, field, array, cols, owner=self.name)

        shared_initial = not self.variants
        initial_qpos_snapshot = (
            ek.array(np.asarray(host_data.qpos, dtype=np.float32).reshape(1, -1), dtype=ek.float32, device=device)
            if shared_initial
            else ek.clone(ektro_data.qpos)
        )
        initial_qvel_snapshot = (
            ek.array(np.asarray(host_data.qvel, dtype=np.float32).reshape(1, -1), dtype=ek.float32, device=device)
            if shared_initial
            else ek.clone(ektro_data.qvel)
        )
        initial_target_pos_snapshot = ek.array(initial_q_targets[:1], dtype=ek.float32, device=device)
        initial_target_vel_snapshot = ek.array(initial_qd_targets[:1], dtype=ek.float32, device=device)

        self.runtime = MujocoEktroRuntime(
            host_model=host_model,
            host_data=host_data,
            ektro_model=ektro_model,
            ektro_data=ektro_data,
            selection=selection,
            device=device,
            num_envs=num_envs,
            body_mapping=body_mapping_array,
            actuator_qpos_addresses=ek.array(actuator_qpos_addresses, dtype=ek.int32, device=device),
            actuator_control_source=ek.array(
                actuator_control_sources,
                device=device,
                dtype=ek.int32,
            ),
            actuator_q_target_indices=ek.array(
                actuator_q_target_indices,
                device=device,
                dtype=ek.int32,
            ),
            actuator_qd_target_indices=ek.array(
                actuator_qd_target_indices,
                device=device,
                dtype=ek.int32,
            ),
            actuator_velocity_limits=ek.array(
                actuator_velocity_limits,
                dtype=ek.float32,
                device=device,
            ),
            requested_actuator_ctrl=ek.array(
                np.repeat(initial_ctrl_row, num_envs, axis=0),
                dtype=ek.float32,
                device=device,
            ),
            applied_position_targets=ek.zeros(
                (num_envs, len(selection.actuator_paths)),
                dtype=ek.float32,
                device=device,
            ),
            initial_qpos=initial_qpos_snapshot,
            initial_qvel=initial_qvel_snapshot,
            initial_target_pos=initial_target_pos_snapshot,
            initial_target_vel=initial_target_vel_snapshot,
            all_rows=sim_data._index(tuple(range(num_envs)), pin=True),
            reset_mask=ek.zeros(num_envs, dtype=bool, device=device),
            active_mask=ek.ones(num_envs, dtype=bool, device=device),
            has_velocity_limits=any(math.isfinite(limit) for limit in actuator_velocity_limits),
            last_substep_dt=float(host_model.opt.timestep),
        )
        if self.build_config.mocap_body_paths:
            mocap_ids = [
                int(host_model.body_mocapid[host_model.body("/__lambdasim_mocap__" + path).id])
                for path in self.build_config.mocap_body_paths
            ]
            initial_poses = np.asarray(
                [
                    [
                        *map(float, host_data.mocap_pos[index]),
                        *map(float, host_data.mocap_quat[index, 1:]),
                        float(host_data.mocap_quat[index, 0]),
                    ]
                    for index in mocap_ids
                ],
                dtype=np.float32,
            )
            targets = ek.array(
                np.repeat(initial_poses[np.newaxis, :, :], num_envs, axis=0),
                dtype=ek.float32,
                device=device,
            )
            self._field_values["body_target_pose_xyzw"] = targets
            columns_by_owner: dict[str, list[int]] = {}
            target_paths_by_owner: dict[str, list[str]] = {}
            for column, path in enumerate(self.build_config.mocap_body_paths):
                owner_path = owners[path]
                columns_by_owner.setdefault(owner_path, []).append(column)
                target_paths_by_owner.setdefault(owner_path, []).append(path)
            for owner_path, columns in columns_by_owner.items():
                entity = scene._entities[owner_path]
                sim_data.bind_group(
                    owner_path,
                    entity._spec.group_id,
                    "body_target_pose_xyzw",
                    targets,
                    columns,
                    owner=self.name,
                )
                entity._body_target_paths = tuple(target_paths_by_owner[owner_path])
            self.runtime.mocap_indices = ek.array(mocap_ids, dtype=ek.int32, device=device)
            self.runtime.body_target_pose = ek.clone(targets)
            self.runtime.previous_body_target_pose = ek.clone(targets)
            self.runtime.initial_body_target_pose = ek.array(
                initial_poses[np.newaxis, :, :], dtype=ek.float32, device=device
            )
        self.sim_data = sim_data
        self.upload_control(env_ids=tuple(range(num_envs)))
        self._seed_position_targets(self.runtime.all_rows)
        mujoco_ektro.forward(ektro_model, ektro_data)
        self._writeback()
        if self.use_graph:
            self._capture_step_graph()

    def _ensure_frozen_buffers(self) -> None:
        runtime = self.runtime
        if runtime.frozen_time is not None:
            return
        device = runtime.device
        num_envs = runtime.num_envs
        host_model = runtime.host_model
        na = int(host_model.na)
        runtime.frozen_time = ek.zeros(num_envs, dtype=ek.float32, device=device)
        runtime.frozen_qpos = ek.zeros((num_envs, int(host_model.nq)), dtype=ek.float32, device=device)
        runtime.frozen_qvel = ek.zeros((num_envs, int(host_model.nv)), dtype=ek.float32, device=device)
        runtime.frozen_qacc_warmstart = ek.zeros((num_envs, int(host_model.nv)), dtype=ek.float32, device=device)
        runtime.frozen_qacc = ek.zeros((num_envs, int(host_model.nv)), dtype=ek.float32, device=device)
        runtime.frozen_act = ek.zeros((num_envs, na), dtype=ek.float32, device=device) if na > 0 else None
        runtime.frozen_act_dot = ek.zeros((num_envs, na), dtype=ek.float32, device=device) if na > 0 else None

    def _graph_signature(self, dt):
        runtime = self.runtime
        arrays = (
            runtime.ektro_data.qpos,
            runtime.ektro_data.qvel,
            runtime.ektro_data.ctrl,
            runtime.active_mask,
            runtime.body_mapping,
            runtime.ektro_model.geom_active,
            self._body_q,
            self._body_qd,
            self._field_values["joint_target_pos"],
            self._field_values["joint_target_vel"],
        )
        bindings = tuple((a.ptr, tuple(a.shape), tuple(a.strides), str(a.dtype), str(a.device)) for a in arrays)
        return CaptureSignature(
            self.name,
            self._sim_data.generation,
            self._sim_data.generation,
            bindings,
            (),
            (float(dt), self.substep_count, self.physics_options),
        )

    def invalidate_graph(self):
        """Release captured graphs before replacing a bound device array."""
        if self.runtime is not None:
            # Integrator workspaces first allocated during capture belong to that
            # graph. Drop this Data's cached references before destroying it so
            # recapture allocates live arrays without disturbing other scenes.
            for cache in (
                mujoco_ektro_forward._EULER_WORKSPACE_CACHE,
                mujoco_ektro_forward._IMPLICIT_WORKSPACE_CACHE,
                mujoco_ektro_derivative._RNE_VEL_WORKSPACE_CACHE,
                mujoco_ektro_derivative._SMOOTH_VEL_WORKSPACE_CACHE,
            ):
                for key, (owner, _) in tuple(cache.items()):
                    if owner() is self.runtime.ektro_data:
                        del cache[key]
            for attr in ("step_graph", "kinematics_writeback_graph"):
                graph = getattr(self.runtime, attr, None)
                if graph is not None:
                    graph.close()
                    setattr(self.runtime, attr, None)
            self.runtime.graph_signature = None

    def _capture_step_graph(self) -> None:
        """Capture one MuJoCo Ektro step and post-step kinematics writeback graph."""

        if self.runtime is None:
            raise RuntimeError("call finalize() before graph capture")
        device = self.runtime.device
        if not ek.is_graph_supported(device):
            raise NotImplementedError(f"Ektro graph capture is unavailable on device {device!r}")
        integrator = int(self.runtime.ektro_model.opt.integrator)
        if integrator == int(mujoco.mjtIntegrator.mjINT_RK4):
            raise NotImplementedError("Ektro graph capture does not support RK4")

        from mujoco_ektro._src import solver as mujoco_ektro_solver

        # MuJoCo's warm-start caches may hold arrays allocated by a previously
        # destroyed capture graph. Rebuild every reusable workspace before the
        # replacement graph is captured.
        for cache in (mujoco_ektro_solver._DENSE_CTX_CACHE, mujoco_ektro_solver._ISLAND_CTX_CACHE):
            for key, (owner, _) in tuple(cache.items()):
                if owner() is self.runtime.ektro_data:
                    del cache[key]
        route = mujoco_ektro_solver._solver_workspace_route(
            self.runtime.ektro_model,
            self.runtime.ektro_data,
        )
        if route == "dense":
            mujoco_ektro_solver._new_dense_newton_context(
                self.runtime.ektro_model,
                self.runtime.ektro_data,
            )
        elif route == "island":
            mujoco_ektro_solver._new_island_context(
                self.runtime.ektro_model,
                self.runtime.ektro_data,
            )
        else:
            raise NotImplementedError(f"unsupported Ektro solver workspace route {route!r}")

        # Clear all mujoco_ektro workspace caches bound to this Data (or device) before
        # graph capture so lazily allocated scratch arrays are never owned by a destroyed Graph.
        _d_id = id(self.runtime.ektro_data)
        for _mod_name, _cache_names in (
            ("mujoco_ektro._src.forward", ("_EULER_WORKSPACE_CACHE", "_IMPLICIT_WORKSPACE_CACHE")),
            ("mujoco_ektro._src.derivative", ("_RNE_VEL_WORKSPACE_CACHE", "_SMOOTH_VEL_WORKSPACE_CACHE")),
            (
                "mujoco_ektro._src.collision_driver",
                ("_COLLISION_CONTEXT_CACHE", "_COLLISION_SKIP_CACHE", "_SAP_SCRATCH_CACHE"),
            ),
            ("mujoco_ektro._src.collision_convex", ("_CONVEX_SCRATCH_CACHE",)),
            ("mujoco_ektro._src.constraint", ("_EFC_NNZ_CACHE",)),
            ("mujoco_ektro._src.smooth", ("_TRANSMISSION_MOMENT_NNZ_CACHE",)),
            ("mujoco_ektro._src.solver", ("_DENSE_CTX_CACHE", "_ISLAND_CTX_CACHE")),
            (
                "mujoco_ektro._src.sensor",
                (
                    "_SENSOR_POS_WORKSPACE_CACHE",
                    "_SENSOR_VEL_WORKSPACE_CACHE",
                    "_SENSOR_ACC_WORKSPACE_CACHE",
                ),
            ),
            ("mujoco_ektro._src.support", ("_EMPTY_SKIP_CACHE",)),
        ):
            try:
                _mod = __import__(_mod_name, fromlist=_cache_names)
            except Exception:
                continue
            for _cname in _cache_names:
                _cache = getattr(_mod, _cname, None)
                if not isinstance(_cache, dict):
                    continue
                if _cname == "_EMPTY_SKIP_CACHE":
                    _cache.pop(str(device), None)
                else:
                    for _k in [k for k in list(_cache) if isinstance(k, tuple) and k and k[0] == _d_id]:
                        _cache.pop(_k, None)

        with ek.ScopedCapture(device=device) as capture:
            self._step_with_control_limits()
        if capture.graph is None:
            raise RuntimeError("Ektro graph capture returned no graph")
        self.runtime.step_graph = capture.graph
        with ek.ScopedCapture(device=device) as kw_capture:
            self._run_kinematics_and_writeback_kernels()
        self.runtime.kinematics_writeback_graph = kw_capture.graph
        self.runtime.graph_signature = self._graph_signature(0.0)

    def upload_control(self, *, env_ids: tuple[int, ...]) -> None:
        """Apply actuator and mocap commands for the requested world rows."""
        if not env_ids:
            return
        runtime = self.runtime
        rows = self._device_rows(env_ids)
        if runtime.body_target_pose is not None:
            self._restore_rows(self._field_values["body_target_pose_xyzw"], runtime.body_target_pose, rows)
        actuator_count = len(runtime.selection.actuator_paths)
        if actuator_count == 0:
            return
        ek.launch(
            _upload_actuator_control_kernel,
            args=[
                runtime.actuator_control_source,
                runtime.actuator_q_target_indices,
                runtime.actuator_qd_target_indices,
                self._field_values["ctrl"],
                self._field_values["joint_target_pos"],
                self._field_values["joint_target_vel"],
                runtime.requested_actuator_ctrl,
                runtime.ektro_data.ctrl,
                rows,
            ],
            dim=(len(env_ids), actuator_count),
            device=runtime.device,
        )

    def export_collision_mesh(self, entity, path, *, env_id):
        """Snapshot one entity from the live MuJoCo-Ektro collision buffers."""
        from lambdasim.solvers.mujoco.collision_export import write_collision_obj

        names = self._variant_geom_names[env_id] if self.variants else {}
        return write_collision_obj(self.runtime, entity.link_paths, names, env_id, path)

    def _device_rows(self, env_ids):
        rows = tuple(env_ids)
        if rows == self._sim_data._all_rows:
            return self.runtime.all_rows
        return self._sim_data._index(rows)

    def _restore_rows(self, source, target, rows):
        if not target.shape[1]:
            return
        if rows is self.runtime.all_rows and source.shape[0] == target.shape[0]:
            ek.copy(target, source)
            return
        ek.launch(
            _restore_rows2 if len(target.shape) == 2 else _restore_rows3,
            dim=(rows.shape[0], *target.shape[1:]),
            args=[source, target, rows],
            device=self.runtime.device,
        )

    def _seed_position_targets(self, rows):
        runtime = self.runtime
        count = len(runtime.selection.actuator_paths)
        if count:
            ek.launch(
                _reset_position_targets_kernel,
                dim=(rows.shape[0], count),
                args=[
                    runtime.actuator_control_source,
                    runtime.actuator_qpos_addresses,
                    runtime.ektro_data.qpos,
                    runtime.applied_position_targets,
                    rows,
                ],
                device=runtime.device,
            )

    def _update_mocap(self, fraction, rows):
        runtime = self.runtime
        ek.launch(
            _interpolate_mocap_target_kernel,
            args=[
                runtime.previous_body_target_pose,
                runtime.body_target_pose,
                runtime.mocap_indices,
                fraction,
                runtime.ektro_data.mocap_pos,
                runtime.ektro_data.mocap_quat,
                rows,
            ],
            dim=(rows.shape[0], len(self.build_config.mocap_body_paths)),
            device=runtime.device,
        )

    def _step_with_control_limits(self) -> None:
        runtime = self.runtime
        data = runtime.ektro_data
        model = runtime.ektro_model
        # Per-substep slew-rate / velocity limiter for authored joint velocity_limit values
        # (MuJoCo only clamps control magnitude via ctrlrange, not target change rate).
        # For position drives, clamps each substep's target change to +/- vmax * dt and records
        # applied_position_targets; for velocity drives, clamps target speed to +/- vmax.
        # Launched only when at least one actuator has a finite velocity_limit; otherwise
        # upload_control() has already written the final controls directly into data.ctrl.
        if runtime.selection.actuator_paths and runtime.has_velocity_limits:
            ek.launch(
                _limit_actuator_control_kernel,
                args=[
                    runtime.active_mask,
                    runtime.actuator_control_source,
                    runtime.actuator_velocity_limits,
                    runtime.requested_actuator_ctrl,
                    runtime.applied_position_targets,
                    model.opt.timestep,
                    data.ctrl,
                ],
                dim=(runtime.num_envs, len(runtime.selection.actuator_paths)),
                device=runtime.device,
            )
        mujoco_ektro.step(model, data)

    def _restore_inactive_state(self) -> None:
        runtime = self.runtime
        data = runtime.ektro_data
        model = runtime.ektro_model
        ek.launch(
            _restore_inactive_state_kernel,
            args=[
                runtime.active_mask,
                runtime.frozen_time,
                runtime.frozen_qpos,
                runtime.frozen_qvel,
                runtime.frozen_qacc_warmstart,
                runtime.frozen_qacc,
                int(model.nq),
                int(model.nv),
                data.time,
                data.qpos,
                data.qvel,
                data.qacc_warmstart,
                data.qacc,
            ],
            dim=runtime.num_envs,
            device=runtime.device,
        )
        if runtime.frozen_act is not None:
            ek.launch(
                _restore_inactive_act_kernel,
                args=[
                    runtime.active_mask,
                    runtime.frozen_act,
                    runtime.frozen_act_dot,
                    int(model.na),
                    data.act,
                    data.act_dot,
                ],
                dim=runtime.num_envs,
                device=runtime.device,
            )

    def step(self, ctx: StepContext) -> None:
        """Advance the selected worlds and keep inactive worlds frozen in place."""
        dt, env_ids = ctx.dt, ctx.env_ids
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("call finalize() before step()")
        if not env_ids:
            return
        value = float(dt)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("dt must be a positive finite number")

        rows = self._device_rows(env_ids)
        full_step = rows is runtime.all_rows
        if not full_step:
            if int(runtime.host_model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_SLEEP):
                raise NotImplementedError("selected-world step is not supported when island sleeping is enabled")
            if int(runtime.ektro_model.nhistory) > 0:
                raise NotImplementedError("selected-world step is not supported with actuator delay history")
            self._ensure_frozen_buffers()
            data = runtime.ektro_data
            ek.fill(runtime.active_mask, False)
            ek.launch(_mark_reset_rows, args=[runtime.active_mask, rows], dim=rows.shape[0], device=runtime.device)
            runtime.all_active = False
            ek.copy(runtime.frozen_time, data.time)
            if data.qpos.shape[1]:
                ek.copy(runtime.frozen_qpos, data.qpos)
            if data.qvel.shape[1]:
                ek.copy(runtime.frozen_qvel, data.qvel)
                ek.copy(runtime.frozen_qacc_warmstart, data.qacc_warmstart)
                ek.copy(runtime.frozen_qacc, data.qacc)
            if runtime.frozen_act is not None:
                ek.copy(runtime.frozen_act, data.act)
                ek.copy(runtime.frozen_act_dot, data.act_dot)
        elif not runtime.all_active:
            ek.fill(runtime.active_mask, True)
            runtime.all_active = True

        substep = value / self.substep_count
        if self.use_graph and runtime.graph_signature != self._graph_signature(0.0):
            self.invalidate_graph()
            self._capture_step_graph()
        # TODO: Capture multi-substep + kinematics writeback into one fused graph when mocap is unused.
        if runtime.last_substep_dt != substep:
            ek.fill(runtime.ektro_model.opt.timestep, substep)
            runtime.last_substep_dt = substep

        for substep_index in range(self.substep_count):
            if runtime.body_target_pose is not None:
                self._update_mocap((substep_index + 1) / self.substep_count, rows)
            if runtime.step_graph is None:
                self._step_with_control_limits()
            else:
                ek.capture_launch(runtime.step_graph)
            if not full_step:
                self._restore_inactive_state()

        if runtime.body_target_pose is not None:
            self._restore_rows(runtime.body_target_pose, runtime.previous_body_target_pose, rows)
        self._refresh_writeback_kinematics()

    def _run_kinematics_and_writeback_kernels(self) -> None:
        """Run kinematics, com_pos, com_vel and body-state writeback kernels."""
        model = self.runtime.ektro_model
        data = self.runtime.ektro_data
        mujoco_ektro.kinematics(model, data)
        mujoco_ektro.com_pos(model, data)
        mujoco_ektro.com_vel(model, data)
        self._writeback_body_state()

    def _refresh_writeback_kinematics(self) -> None:
        """Refresh derived kinematics and publish body poses/velocities for the integrated state.

        ``mujoco_ektro.step`` returns with ``xpos``/``xquat``/``subtree_com``/``cdof``/``cvel``
        describing the start of the substep while ``qpos``/``qvel`` are integrated. Running
        ``kinematics -> com_pos -> com_vel -> _writeback_body_state`` (captured as one device
        graph when enabled) aligns published link poses and velocities without redoing
        collision detection or constraint solves.
        """
        # TODO: Split body_q (kinematics only) and body_qd (com_pos + com_vel) into lazy,
        # demand-driven refresh graphs triggered by SimData/render reads so multi-step rollouts
        # that do not inspect poses or velocities skip redundant post-step kinematics work.
        runtime = self.runtime
        if runtime.kinematics_writeback_graph is not None:
            ek.capture_launch(runtime.kinematics_writeback_graph)
        else:
            self._run_kinematics_and_writeback_kernels()

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Restore physical state, commands and rate limits for the selected worlds."""
        if not env_ids:
            return
        runtime = self.runtime
        rows = self._device_rows(env_ids)
        data, model = runtime.ektro_data, runtime.ektro_model
        full_reset = rows is runtime.all_rows
        mask = None
        if not full_reset:
            mask = runtime.reset_mask
            ek.fill(mask, False)
            ek.launch(_mark_reset_rows, args=[mask, rows], dim=rows.shape[0], device=runtime.device)
        mujoco_ektro.reset_data(model, data, reset=mask)
        self._restore_rows(runtime.initial_qpos, data.qpos, rows)
        self._restore_rows(runtime.initial_qvel, data.qvel, rows)
        ctrl_field = self._field_values["ctrl"]
        if ctrl_field.shape[1]:
            if full_reset:
                ek.fill(ctrl_field, 0.0)
            else:
                zero_ctrl = ek.zeros((1, ctrl_field.shape[1]), dtype=ek.float32, device=runtime.device)
                self._restore_rows(zero_ctrl, ctrl_field, rows)
        self._restore_rows(runtime.initial_target_pos, self._field_values["joint_target_pos"], rows)
        self._restore_rows(runtime.initial_target_vel, self._field_values["joint_target_vel"], rows)
        self.upload_control(env_ids=env_ids)
        self._seed_position_targets(rows)

        if runtime.body_target_pose is not None:
            self._restore_rows(runtime.initial_body_target_pose, self._field_values["body_target_pose_xyzw"], rows)
            self._restore_rows(runtime.initial_body_target_pose, runtime.body_target_pose, rows)
            self._restore_rows(runtime.initial_body_target_pose, runtime.previous_body_target_pose, rows)
            self._update_mocap(1.0, rows)

        # Reset publishes restored coordinates without solving contacts. Callers may
        # still restore an episode snapshot after this initial-state reset; solving
        # here would evaluate transient, potentially overlapping asset poses.
        # The next physics step rebuilds contacts from the complete restored state.
        self._refresh_writeback_kinematics()

    def forward(self, *, env_ids):
        """Refresh body positions and spatial velocities from native generalized coordinates."""
        if not env_ids:
            return
        self._sim_data.revision += 1
        self._refresh_writeback_kinematics()

    def set_free_joint_pose(self, path, values, env_ids, *, defer_forward: bool = False):
        """Scatter only this free joint in selected rows; public XYZW becomes MuJoCo WXYZ."""
        if path not in self.free_qadr:
            raise ValueError(f"{path} does not have a free joint")
        rows = tuple(range(self.runtime.num_envs)) if env_ids is None else self._scene._normalize_env_ids(env_ids)
        source = values if hasattr(values, "ptr") else ek.array(values, device=self.runtime.device, dtype=ek.float32)
        if (
            source.shape != (len(rows), 7)
            or source.dtype != ek.float32
            or str(source.device) != str(self.runtime.device)
        ):
            raise ValueError("free joint pose must be [selected ENV,7] float32 on the solver device")
        if rows:
            ek.launch(
                scatter_free_pose,
                dim=len(rows),
                args=[source, self.ektro_data.qpos, self._sim_data._index(rows), self.free_qadr[path]],
                device=self.runtime.device,
            )
            self._sim_data.revision += 1
            if not defer_forward:
                self._refresh_writeback_kinematics()

    def close(self) -> None:
        """Release the captured graphs and native buffers."""
        if self.runtime is not None:
            has_graph = self.runtime.step_graph is not None or self.runtime.kinematics_writeback_graph is not None
            if has_graph:
                ek.synchronize(self.runtime.device)
            self.invalidate_graph()
        self.runtime = None
        self.sim_data = None
        self._body_q = None
        self._body_qd = None
        self._field_values.clear()

    def validate(self, *, num_envs: int) -> None:
        """Check that the rigid batch has at least one environment."""
        if num_envs < 1:
            raise ValueError("num_envs must be positive")

    def field_specs(self, scene=None):
        """Declare the published joint, actuator and link fields."""
        return tuple(
            SolverFieldSpec(k, (), dtype=ek.float32, role="control" if k == "ctrl" else "state")
            for k in ("qpos", "qvel", "body_q", "body_qd", "ctrl", "joint_target_pos", "joint_target_vel")
        )

    def observe(self, *, env_ids) -> dict:
        """List the fields currently published by the rigid runtime."""
        return {"fields": tuple(self._field_values)}


MujocoEktroSolver = SolverMuJoCo
