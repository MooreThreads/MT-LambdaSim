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

"""Runnable AlphaCore IPC runtime for one v0.7 environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import ektro as ek
from alphacore_ektro.solid_dynamics.ipc import (
    AffineBodySet,
    AffineSurface,
    DistanceSpringNetwork,
    IPCProblemBuilder,
    IPCSolver,
    IPCSolverConfig,
    TriangleFEM,
)

from lambdasim.core.simdata import SimData
from lambdasim.solvers.ipc.description import (
    IPCCollisionBodyBinding,
    IPCCollisionBodyIndex,
    IPCCollisionProxySpec,
    IPCSceneDesc,
)
from lambdasim.solvers.ipc.kernels import gather_collision_proxy_targets


@dataclass(slots=True)
class _ProxyRuntime:
    spec: IPCCollisionProxySpec
    handle: Any
    control_handle: Any | None
    target_q: ek.EkArray | None


@dataclass(slots=True)
class _RigidTargetRuntime:
    """Borrowed body_q storage and indices for one rigid producer."""

    body_solver: str
    body_q: ek.EkArray
    body_columns: ek.EkArray
    body_from_proxy: ek.EkArray
    active: ek.EkArray
    target_indices: ek.EkArray
    status: ek.EkArray


class AlphaCoreIPCRuntime:
    """Own one compiled AlphaCore problem and its private device state."""

    def __init__(self) -> None:
        self.desc: IPCSceneDesc | None = None
        self.builder: IPCProblemBuilder | None = None
        self.problem: Any = None
        self.state: Any = None
        self.controls: Any = None
        self.solver: IPCSolver | None = None
        self.cloth_handles: dict[str, Any] = {}
        self.cloth_arrays: dict[str, tuple[ek.EkArray, ek.EkArray]] = {}
        self.proxy_runtimes: tuple[_ProxyRuntime, ...] = ()
        self.collision_bindings: tuple[IPCCollisionBodyBinding, ...] = ()
        self.rigid_targets: tuple[_RigidTargetRuntime, ...] = ()
        self.all_targets: ek.EkArray | None = None
        self.status: ek.EkArray | None = None
        self.poison: BaseException | None = None

    @classmethod
    def build(
        cls,
        *,
        desc: IPCSceneDesc,
        sim_data: SimData,
    ) -> AlphaCoreIPCRuntime:
        """Build the AlphaCore problem and borrow configured rigid producers' body_q."""

        runtime = cls()
        runtime.desc = desc
        builder = runtime.builder = IPCProblemBuilder(device=desc.device)
        materials = _register_materials(builder, desc)
        groups = _register_groups(builder, desc)
        runtime._register_cloths(builder, materials, groups)
        runtime._register_proxies(builder, materials, groups, sim_data)
        _register_contact(builder, desc, materials, groups)
        runtime.problem = builder.build()
        runtime.state = runtime.problem.create_state()
        runtime.controls = runtime.problem.create_controls()
        runtime.solver = IPCSolver(
            runtime.problem,
            runtime.state,
            _native_config(desc),
        )
        return runtime

    def _register_cloths(self, builder, materials, groups) -> None:
        assert self.desc is not None
        for spec in self.desc.cloths:
            descriptor = TriangleFEM(
                rest_positions=spec.rest_positions,
                initial_positions=spec.initial_positions,
                initial_velocities=spec.initial_velocities,
                triangles=spec.triangles,
                masses=spec.masses,
                contact_thickness=spec.contact_thickness,
                elasticity=DistanceSpringNetwork(
                    edges=spec.edges,
                    stiffness=spec.stiffness,
                    rest_lengths=spec.rest_lengths,
                ),
                contact_material=materials[spec.contact_material],
                collision_group=groups[spec.collision_group],
            )
            handle = builder.add_triangle_fem(spec.entity_path, descriptor)
            self.cloth_handles[spec.entity_path] = handle
            if spec.pin_indices:
                indices = ek.array(spec.pin_indices, dtype=ek.int32, device=self.desc.device)
                builder.add_dirichlet_vertex_constraint(
                    name=f"{spec.entity_path}:pins",
                    domain=handle,
                    node_indices=indices,
                    initial_targets=spec.pin_initial_targets,
                )

    def _register_proxies(self, builder, materials, groups, sim_data: SimData) -> None:
        assert self.desc is not None
        resolved = resolve_ipc_collision_columns(
            self.desc.collision_bodies,
            self.desc.rigid_body_paths,
            sim_data,
        )
        self.collision_bindings = resolved
        if resolved:
            count = len(resolved)
            self.all_targets = ek.zeros((count, 4), dtype=ek.vec3, device=self.desc.device)
            self.status = ek.zeros((count,), dtype=ek.int32, device=self.desc.device)
            rigid_targets = []
            for body_solver in dict.fromkeys(item.body_solver for item in resolved):
                bindings = tuple(item for item in resolved if item.body_solver == body_solver)
                target_indices = tuple(index for index, item in enumerate(resolved) if item.body_solver == body_solver)
                body_q = sim_data.group_storage("physics", "body_q", owner=body_solver)
                _validate_body_q(body_q, self.desc.rigid_body_paths, self.desc.device, body_solver)
                rigid_targets.append(
                    _RigidTargetRuntime(
                        body_solver=body_solver,
                        body_q=body_q,
                        body_columns=ek.array(
                            [item.body_column for item in bindings],
                            dtype=ek.int32,
                            device=self.desc.device,
                        ),
                        body_from_proxy=ek.array(
                            [item.body_from_proxy for item in bindings],
                            dtype=ek.mat44,
                            device=self.desc.device,
                        ),
                        active=ek.array([1] * len(bindings), dtype=ek.int32, device=self.desc.device),
                        target_indices=ek.array(
                            target_indices,
                            dtype=ek.int32,
                            device=self.desc.device,
                        ),
                        status=ek.zeros((len(bindings),), dtype=ek.int32, device=self.desc.device),
                    )
                )
            self.rigid_targets = tuple(rigid_targets)
            self._gather_targets()

        proxy_runtimes = []
        offset = 0
        for spec in self.desc.collision_proxies:
            target = None
            if spec.motion_type == "dynamic":
                count = len(spec.body_paths)
                target = self.all_targets[offset : offset + count]
                offset += count
                q = target
            else:
                assert spec.fixed_initial_q is not None
                q = spec.fixed_initial_q
            surface = AffineSurface(
                local_positions=spec.surface_local_positions,
                triangles=spec.surface_triangles,
                body_ids=spec.surface_body_ids,
                contact_thickness=spec.surface_contact_thickness,
            )
            descriptor = AffineBodySet(
                surface=surface,
                motion_type=spec.motion_type,
                initial_q=q,
                initial_velocity=ek.zeros(q.shape, dtype=ek.vec3, device=self.desc.device),
                mass_properties=spec.mass_properties,
                volume=spec.volume,
                shape_stiffness=spec.shape_stiffness,
                contact_material=materials[spec.contact_material],
                collision_group=groups[spec.collision_group],
            )
            handle = builder.add_affine_bodies(spec.name, descriptor)
            control_handle = None
            if spec.motion_type == "dynamic":
                control_handle = builder.add_soft_transform_constraint(
                    name=f"{spec.name}:proxy",
                    bodies=handle,
                    translation_strength=spec.translation_strength,
                    rotation_strength=spec.rotation_strength,
                    initial_target_q=target,
                )
            proxy_runtimes.append(
                _ProxyRuntime(
                    spec=spec,
                    handle=handle,
                    control_handle=control_handle,
                    target_q=target,
                )
            )
        self.proxy_runtimes = tuple(proxy_runtimes)

    def _gather_targets(self) -> None:
        if not self.rigid_targets:
            return
        assert self.all_targets is not None
        assert self.status is not None
        for target in self.rigid_targets:
            ek.launch(
                gather_collision_proxy_targets,
                dim=int(target.body_columns.shape[0]),
                args=[
                    target.body_q,
                    target.body_columns,
                    target.body_from_proxy,
                    target.active,
                    target.target_indices,
                    self.all_targets,
                    self.status,
                ],
                device=target.body_q.device,
            )
            ek.synchronize(device=target.body_q.device)
            if any(int(value) != 0 for value in target.status.to_list()):
                raise ValueError(f"{target.body_solver} body_q contains an invalid collision proxy pose")

    def register_cloth_fields(self, sim_data: SimData) -> None:
        """Expose accepted cloth arrays through packed entity fields without copying."""

        if self.state is None:
            raise RuntimeError("IPC runtime is not initialized")
        for spec in self.desc.cloths if self.desc is not None else ():
            view = self.state.fem(self.cloth_handles[spec.entity_path])
            positions_array = view.positions.view(
                ek.float32,
                shape=(int(view.positions.shape[0]), 3),
            )
            velocities_array = view.velocity.view(
                ek.float32,
                shape=(int(view.velocity.shape[0]), 3),
            )
            sim_data.register_field(
                spec.entity_path,
                "positions",
                positions_array,
                mode="packed_span",
                owner="ipc",
            )
            sim_data.register_field(
                spec.entity_path,
                "velocities",
                velocities_array,
                mode="packed_span",
                owner="ipc",
            )
            self.cloth_arrays[spec.entity_path] = (positions_array, velocities_array)

    def upload_collision_targets(self) -> None:
        """Read one current body_q snapshot and update all soft-transform targets."""

        if self.poison is not None:
            raise RuntimeError("IPC runtime is poisoned")
        if not self.collision_bindings:
            return
        try:
            self._gather_targets()
            offset = 0
            for proxy in self.proxy_runtimes:
                if proxy.control_handle is None:
                    continue
                count = int(proxy.target_q.shape[0])
                target = self.all_targets[offset : offset + count]
                self.controls.soft_transform(proxy.control_handle).set_target_q(target)
                offset += count
        except BaseException as exc:
            self.poison = exc
            raise

    def step(self, *, dt: float) -> None:
        """Advance every configured IPC substep and reject uncommitted state."""

        if self.solver is None or self.controls is None:
            raise RuntimeError("IPC runtime is not initialized")
        if self.poison is not None:
            raise RuntimeError("IPC runtime is poisoned") from self.poison
        try:
            for substep in range(self.desc.substep_count):
                report = self.solver.step(
                    dt=dt / self.desc.substep_count,
                    controls=self.controls,
                )
                if not report.state_committed:
                    raise RuntimeError(f"IPC substep {substep + 1} was not committed: {report.termination_reason}")
        except BaseException as exc:
            self.poison = exc
            raise

    def reset(self) -> None:
        """Restore problem initial state and refresh collision targets."""

        if self.solver is None or self.problem is None:
            raise RuntimeError("IPC runtime is not initialized")
        if self.poison is not None:
            raise RuntimeError("IPC runtime is poisoned") from self.poison
        self.solver.restore_initial()
        self.controls = self.problem.create_controls()
        self.upload_collision_targets()

    def close(self) -> None:
        """Release the AlphaCore solver and all borrowed runtime references."""

        try:
            if self.solver is not None:
                self.solver.close()
        finally:
            self.solver = None
            self.controls = None
            self.state = None
            self.problem = None
            self.builder = None
            self.rigid_targets = ()
            self.all_targets = None
            self.status = None


def resolve_ipc_collision_columns(
    collision_bodies: tuple[IPCCollisionBodyIndex, ...],
    rigid_body_paths: tuple[str, ...],
    sim_data: SimData,
) -> tuple[IPCCollisionBodyBinding, ...]:
    """Resolve stable body paths to producer body_q columns using shared path order."""

    if not collision_bodies:
        return ()
    by_path = {path: index for index, path in enumerate(rigid_body_paths)}
    result = []
    for item in collision_bodies:
        try:
            column = by_path[item.body_path]
        except KeyError as exc:
            raise ValueError(f"body {item.body_path!r} is not published in body_q") from exc
        result.append(
            IPCCollisionBodyBinding(
                proxy_index=item.proxy_index,
                proxy_body_index=item.proxy_body_index,
                body_solver=item.body_solver,
                body_column=column,
                body_from_proxy=item.body_from_proxy,
            )
        )
    return tuple(result)


def _validate_body_q(
    body_q: ek.EkArray,
    body_paths: tuple[str, ...],
    device: str,
    body_solver: str,
) -> None:
    if not isinstance(body_q, ek.EkArray) or body_q.dtype is not ek.float32:
        raise TypeError(f"{body_solver} body_q must be an Ektro float32 array")
    if tuple(body_q.shape) != (1, len(body_paths), 7) or str(body_q.device) != device:
        raise ValueError(
            f"{body_solver} body_q must have shape "
            f"(1, {len(body_paths)}, 7) on {device}; got {tuple(body_q.shape)} on {body_q.device}"
        )


def _register_materials(builder, desc: IPCSceneDesc):
    names = {spec.contact_material for spec in desc.cloths} | {spec.contact_material for spec in desc.collision_proxies}
    return {name: builder.contact_materials.create(name) for name in sorted(names)}


def _register_groups(builder, desc: IPCSceneDesc):
    names = {spec.collision_group for spec in desc.cloths} | {spec.collision_group for spec in desc.collision_proxies}
    return {name: builder.collision_groups.create(name) for name in sorted(names)}


def _register_contact(builder, desc: IPCSceneDesc, materials, groups) -> None:
    builder.contact_pairs.set_default(
        friction_coefficient=desc.contact.default_friction,
    )
    if desc.contact.collision_policy == "all":
        values = tuple(groups.values())
        for index, left in enumerate(values):
            for right in values[index:]:
                builder.collision_filter.enable(left, right)
        for left, right in desc.contact.disabled_group_pairs:
            builder.collision_filter.disable(groups[left], groups[right])
        return
    for left, right in desc.contact.enabled_group_pairs:
        builder.collision_filter.enable(groups[left], groups[right])


def _native_config(desc: IPCSceneDesc) -> IPCSolverConfig:
    options = desc.native_options
    return IPCSolverConfig(
        gravity=desc.gravity,
        hessian_mode=options.hessian_mode,
        newton_dx_tol=options.newton_dx_tol,
        newton_energy_tol=options.newton_energy_tol,
        cg_tol=options.cg_tol,
        max_newton_iters=options.max_newton_iters,
        max_cg_iters=options.max_cg_iters,
        cg_check_every=options.cg_check_every,
        collect_cg_stats=options.collect_cg_stats,
        collect_solver_stats=options.collect_solver_stats,
        contact_pair_diagnostics=options.contact_pair_diagnostics,
        collect_stage_timings=options.collect_stage_timings,
        contact_energy_enabled=options.contact_energy_enabled,
        ccd_line_search_enabled=options.ccd_line_search_enabled,
        friction_enabled=options.friction_enabled,
        contact_dhat=options.contact_dhat,
        friction_eps_velocity=options.friction_eps_velocity,
        contact_barrier_model=options.contact_barrier_model,
        contact_kappa=options.contact_kappa,
        contact_kappa_min=options.contact_kappa_min,
        contact_kappa_init=options.contact_kappa_init,
        contact_kappa_max=options.contact_kappa_max,
        ccd_slackness=options.ccd_slackness,
        accd_pair_capacity_scale=options.accd_pair_capacity_scale,
        collect_accd_source_pair_stats=options.collect_accd_source_pair_stats,
        accd_safety_ratio=options.accd_safety_ratio,
        accd_max_iterations=options.accd_max_iterations,
        contact_hessian_capacity=options.contact_hessian_capacity,
    )


def bind_runtime_fields(runtime: AlphaCoreIPCRuntime, sim_data: SimData) -> None:
    """Publish runtime-owned cloth accepted state as packed SimData fields."""

    runtime.register_cloth_fields(sim_data)


__all__ = ["AlphaCoreIPCRuntime", "bind_runtime_fields", "resolve_ipc_collision_columns"]
