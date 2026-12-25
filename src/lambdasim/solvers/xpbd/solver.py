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

"""Integrate packed VeraFiber XPBD with the v0.7 solver lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lambdasim.assets.rigid.selection import select_rigid_description
from lambdasim.core.types import SolverFieldSpec, StepContext
from lambdasim.deformers import AffineLocalOffsetRuntime, compile_affine_local_offset
from lambdasim.solvers.protocol import BaseSolver
from lambdasim.solvers.xpbd.compiler import (
    compile_xpbd_scene,
    validate_xpbd_collider_variants,
    xpbd_colliders_have_dynamic_geometry,
)
from lambdasim.solvers.xpbd.options import XPBDConfig
from lambdasim.solvers.xpbd.runtime import XPBDRuntime, bind_runtime_fields

if TYPE_CHECKING:
    from lambdasim.core.simdata import SimData
    from lambdasim.scene.scene import Scene


class XPBDSolver(BaseSolver):
    """Run one packed single-topology XPBD batch across all Scene environments."""

    name = "xpbd"
    entity_kinds = frozenset({"soft"})
    supports_selected_step = False

    def __init__(self, config: XPBDConfig) -> None:
        """Store validated packed XPBD configuration."""

        if not isinstance(config, XPBDConfig):
            raise TypeError("config must be XPBDConfig")
        self.config = config
        self.runtime: XPBDRuntime | None = None
        self._sim_data: SimData | None = None
        self._resolved_body_solver: str | None = None
        self.deformer: AffineLocalOffsetRuntime | None = None
        self.descriptions = ()

    def field_specs(self, scene: Scene) -> tuple[SolverFieldSpec, ...]:
        """Declare gathered cloth positions and velocities."""

        del scene
        return (
            SolverFieldSpec("positions", (3,), storage_mode="packed_span"),
            SolverFieldSpec("velocities", (3,), storage_mode="packed_span"),
        )

    def finalize(
        self,
        scene: Scene,
        sim_data: SimData,
        compiled_rigid_by_env: tuple[Any, ...],
    ) -> None:
        """Compile and initialize one packed XPBD runtime."""

        if len(compiled_rigid_by_env) not in {0, sim_data.num_envs}:
            raise ValueError(
                "compiled_rigid_by_env must contain no rows or one row per ENV; "
                f"got {len(compiled_rigid_by_env)} for {sim_data.num_envs}"
            )
        compiled_rigid = None
        selection = None
        body_solver = None
        if self.config.rigid_colliders:
            if not compiled_rigid_by_env:
                raise ValueError("XPBD rigid colliders require a compiled rigid entity")
            compiled_rigid = compiled_rigid_by_env[0]
            selection = select_rigid_description(
                compiled_rigid.description,
                src_paths=self.config.src_paths,
                src_tags=self.config.src_tags,
            )
            validate_xpbd_collider_variants(
                config=self.config,
                compiled_rigid_by_env=compiled_rigid_by_env,
            )
            self.descriptions = tuple(compiled.description for compiled in compiled_rigid_by_env)
        has_dynamic_geometry = bool(
            compiled_rigid is not None
            and selection is not None
            and xpbd_colliders_have_dynamic_geometry(
                self.config,
                compiled_rigid.description,
                selection,
            )
        )
        if has_dynamic_geometry:
            try:
                body_solver = sim_data.group_storage_owner("physics", "body_q")
            except ValueError as exc:
                raise NotImplementedError("XPBDSolver requires exactly one body_q producer") from exc
        try:
            desc = compile_xpbd_scene(
                config=self.config,
                scene=scene,
                device=sim_data.device,
                rigid_description=None if compiled_rigid is None else compiled_rigid.description,
                rigid_selection=selection,
                body_solver=body_solver,
            )
            runtime = XPBDRuntime.build(desc=desc, sim_data=sim_data)
            bind_runtime_fields(runtime, sim_data)
            deformer = compile_affine_local_offset(
                scene.get_entity(desc.cloths[0].entity_path),
                sim_data=sim_data,
                low_positions=sim_data.storage(sim_data.binding(desc.cloths[0].entity_path, "positions")),
            )
            if deformer is not None:
                sim_data.register_field(
                    desc.cloths[0].entity_path,
                    "deform_positions",
                    deformer.deform_positions,
                    mode="packed_span",
                    owner=self.name,
                )
                sim_data.register_field(
                    desc.cloths[0].entity_path,
                    "deform_normals",
                    deformer.deform_normals,
                    mode="packed_span",
                    owner=self.name,
                )
        except BaseException:
            runtime = locals().get("runtime")
            if runtime is not None:
                runtime.close()
            deformer = locals().get("deformer")
            if deformer is not None:
                deformer.close()
            raise
        self._resolved_body_solver = body_solver
        self.runtime = runtime
        self.deformer = deformer
        self._sim_data = sim_data

    def pre_simulate(self, ctx: StepContext) -> None:
        """Upload latest rigid collider poses before advancing cloth."""

        if not isinstance(ctx, StepContext):
            raise TypeError("ctx must be StepContext")
        runtime = self._require_runtime()
        if self._resolved_body_solver is not None:
            runtime.upload_collider_poses()

    def step(self, ctx: StepContext) -> None:
        """Advance all packed ENV rows by one Scene timestep."""

        runtime = self._require_runtime()
        if ctx.env_ids != tuple(range(self._sim_data.num_envs)):
            raise NotImplementedError("VeraFiber packed XPBD step advances all ENV")
        self.pre_simulate(ctx)
        runtime.step(dt=ctx.dt)
        self.post_simulate(ctx)

    def post_simulate(self, ctx: StepContext) -> None:
        """Publish deformed high-model positions and normals after XPBD advances."""

        del ctx
        runtime = self._require_runtime()
        if self.deformer is not None:
            self.deformer.evaluate(low_positions=runtime.positions)

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Reset selected ENV rows through Vera's packed reset mask."""

        if not env_ids:
            return
        runtime = self._require_runtime()
        runtime.reset(env_ids=env_ids)
        if self.deformer is not None:
            self.deformer.evaluate(low_positions=runtime.positions)

    def set_episode_state(
        self,
        *,
        env_ids,
        positions,
        velocities=None,
        entity_path: str | None = None,
    ) -> None:
        """Stage particle state used by the next selected reset."""

        self._require_runtime().set_episode_state(
            env_ids=tuple(int(env_id) for env_id in env_ids),
            positions=positions,
            velocities=velocities,
            entity_path=entity_path,
        )

    def set_attachment(
        self,
        *,
        env_ids,
        particle_ids_by_env,
        parent_links_by_env=None,
    ) -> None:
        """Install explicit particle attachments for selected environments."""

        selected = tuple(int(env_id) for env_id in env_ids)
        self._require_runtime().set_attachment(
            env_ids=selected,
            particle_ids_by_env={
                int(env_id): tuple(int(index) for index in ids)
                for env_id, ids in particle_ids_by_env.items()
            },
            parent_links_by_env=(
                None
                if parent_links_by_env is None
                else {
                    int(env_id): tuple(str(path) for path in paths)
                    for env_id, paths in parent_links_by_env.items()
                }
            ),
        )

    def release_attachment(self, *, env_ids) -> None:
        """Release the original Vera attachment group for selected environments."""

        selected = tuple(int(env_id) for env_id in env_ids)
        self._require_runtime().release_attachment(env_ids=selected)

    def upload_control(self, *, env_ids: tuple[int, ...]) -> None:
        """Retain the current original-Vera attachment control state."""

        del env_ids
        self._require_runtime()

    def status(self) -> int:
        """Return explicit packed XPBD and collider status."""

        return self._require_runtime().status()

    def close(self) -> None:
        """Release packed graph, solver and borrowed SimData state."""

        if self.runtime is not None:
            self.runtime.close()
        if self.deformer is not None:
            self.deformer.close()
        self.runtime = None
        self.deformer = None
        self._sim_data = None
        self._resolved_body_solver = None
        self.descriptions = ()

    def _require_runtime(self) -> XPBDRuntime:
        if self.runtime is None:
            raise RuntimeError("XPBDSolver is not finalized")
        return self.runtime


__all__ = ["XPBDSolver"]
