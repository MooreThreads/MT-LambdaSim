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

"""Cloth-only IPC solver integrated with the v0.7 scene lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lambdasim.assets.rigid.selection import select_rigid_description
from lambdasim.core.types import SolverFieldSpec, StepContext
from lambdasim.deformers import AffineLocalOffsetRuntime, compile_affine_local_offset
from lambdasim.solvers.ipc.compiler import compile_ipc_scene
from lambdasim.solvers.ipc.options import IPCConfig
from lambdasim.solvers.ipc.runtime import (
    AlphaCoreIPCRuntime,
    bind_runtime_fields,
)
from lambdasim.solvers.protocol import BaseSolver

if TYPE_CHECKING:
    from lambdasim.core.simdata import SimData
    from lambdasim.scene.scene import Scene


class IPCSolver(BaseSolver):
    """Run a single-environment TriangleFEM cloth problem with rigid collision proxies."""

    name = "ipc"
    entity_kinds = frozenset({"soft"})
    supports_batch = False

    def __init__(self, config: IPCConfig) -> None:
        """Validate configuration and establish MuJoCo dependency requirements."""

        if not isinstance(config, IPCConfig):
            raise TypeError("config must be IPCConfig")
        self.config = config
        self._resolved_body_solver: str | None = None
        self.runtime: AlphaCoreIPCRuntime | None = None
        self.deformers: dict[str, AffineLocalOffsetRuntime] = {}
        self.descriptions = ()
        self._sim_data: SimData | None = None

    def field_specs(self, scene: Scene) -> tuple[SolverFieldSpec, ...]:
        """Declare cloth accepted-state fields published through packed spans."""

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
        """Consume Scene rigid products and build the AlphaCore problem."""

        if sim_data.num_envs != 1:
            raise NotImplementedError(f"IPCSolver supports num_envs=1, got {sim_data.num_envs}")
        compiled_rigid = None
        selection = None
        body_solver = None
        has_dynamic_proxy = any(proxy.body_paths for proxy in self.config.collision_proxies.values())
        if self.config.collision_proxies:
            if not compiled_rigid_by_env:
                raise ValueError("IPC collision proxies require a compiled rigid entity")
            compiled_rigid = compiled_rigid_by_env[0]
            selection = select_rigid_description(
                compiled_rigid.description,
                src_paths=self.config.src_paths,
                src_tags=self.config.src_tags,
            )
            self.descriptions = (compiled_rigid.description,)
        if has_dynamic_proxy:
            try:
                body_solver = sim_data.group_storage_owner("physics", "body_q")
            except ValueError as exc:
                raise NotImplementedError("IPCSolver requires exactly one body_q producer") from exc
        try:
            desc = compile_ipc_scene(
                config=self.config,
                scene=scene,
                device=sim_data.device,
                rigid_description=None if compiled_rigid is None else compiled_rigid.description,
                rigid_selection=selection,
                body_solver=body_solver,
            )
            runtime = AlphaCoreIPCRuntime.build(
                desc=desc,
                sim_data=sim_data,
            )
            bind_runtime_fields(runtime, sim_data)
            deformers = {}
            for cloth in desc.cloths:
                deformer = compile_affine_local_offset(
                    scene.get_entity(cloth.entity_path),
                    sim_data=sim_data,
                    low_positions=sim_data.storage(sim_data.binding(cloth.entity_path, "positions")),
                )
                if deformer is None:
                    continue
                sim_data.register_field(
                    cloth.entity_path,
                    "deform_positions",
                    deformer.deform_positions,
                    mode="packed_span",
                    owner=self.name,
                )
                sim_data.register_field(
                    cloth.entity_path,
                    "deform_normals",
                    deformer.deform_normals,
                    mode="packed_span",
                    owner=self.name,
                )
                deformers[cloth.entity_path] = deformer
        except BaseException:
            runtime = locals().get("runtime")
            if runtime is not None:
                runtime.close()
            for deformer in locals().get("deformers", {}).values():
                deformer.close()
            raise
        self._resolved_body_solver = body_solver
        self.runtime = runtime
        self.deformers = deformers
        self._sim_data = sim_data

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Restore the initial cloth state and synchronize collision targets."""

        if env_ids != (0,):
            raise NotImplementedError("IPC reset supports env_ids=(0,)")
        runtime = self._require_runtime()
        runtime.reset()
        self._evaluate_deformers()

    def upload_control(self, *, env_ids: tuple[int, ...]) -> None:
        """Leave static pin targets unchanged during the Scene upload phase."""

        if env_ids != (0,):
            raise ValueError("IPC supports ENV 0 only")
        self._require_runtime()

    def pre_simulate(self, ctx: StepContext) -> None:
        """Update IPC rigid proxy targets from the latest MuJoCo body state."""

        if not isinstance(ctx, StepContext):
            raise TypeError("ctx must be StepContext")
        if ctx.env_ids != (0,):
            raise ValueError("IPC supports ENV 0 only")
        runtime = self._require_runtime()
        if self._resolved_body_solver is not None:
            runtime.upload_collision_targets()

    def step(self, ctx: StepContext) -> None:
        """Run the pre-simulation target update, then advance all IPC substeps."""

        self.pre_simulate(ctx)
        runtime = self._require_runtime()
        runtime.step(dt=ctx.dt)
        self.post_simulate(ctx)

    def post_simulate(self, ctx: StepContext) -> None:
        """Publish deformed high-model positions and normals after IPC advances."""

        del ctx
        self._require_runtime()
        self._evaluate_deformers()

    def close(self) -> None:
        """Close the AlphaCore solver and invalidate borrowed views."""

        if self.runtime is not None:
            self.runtime.close()
        for deformer in self.deformers.values():
            deformer.close()
        self.runtime = None
        self.deformers = {}
        self._resolved_body_solver = None
        self._sim_data = None
        self.descriptions = ()

    def _require_runtime(self) -> AlphaCoreIPCRuntime:
        if self.runtime is None:
            raise RuntimeError("IPCSolver is not finalized")
        return self.runtime

    def _evaluate_deformers(self) -> None:
        assert self._sim_data is not None
        for entity_path, deformer in self.deformers.items():
            low_positions = self._sim_data.storage(self._sim_data.binding(entity_path, "positions"))
            deformer.evaluate(low_positions=low_positions)


__all__ = ["IPCSolver"]
