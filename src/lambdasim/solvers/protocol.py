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

"""Define the solver lifecycle called by Scene."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from lambdasim.core.types import SolverFieldSpec, StepContext

if TYPE_CHECKING:
    from lambdasim.assets.rigid.primitives import CompiledEntity
    from lambdasim.core.simdata import SimData
    from lambdasim.scene.scene import Scene


class Solver(Protocol):
    """Protocol driven by Scene; a backend owns its numerical buffers."""

    name: str
    entity_kinds: frozenset[str]
    supports_batch: bool
    supports_selected_reset: bool
    supports_selected_step: bool

    def field_specs(self, scene: Scene) -> tuple[SolverFieldSpec, ...]:
        """Describe solver-owned device fields."""
        ...

    def finalize(
        self,
        scene: Scene,
        sim_data: SimData,
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
    ) -> None:
        """Bind the solver to shared rigid products and its device fields."""
        ...

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Restore the selected environment states."""
        ...

    def upload_control(self, *, env_ids: tuple[int, ...]) -> None:
        """Commit the selected inputs to the runtime."""
        ...

    def step(self, ctx: StepContext) -> None:
        """Advance the simulation according to the supplied context."""
        ...

    def close(self) -> None:
        """Release the native runtime."""
        ...


class BaseSolver:
    """Convenient no-op base for small backends and integration tests."""

    name = "solver"
    entity_kinds: frozenset[str] = frozenset()
    supports_batch: bool = True
    supports_selected_reset: bool = True
    supports_selected_step: bool = True

    @property
    def boundary_declarations(self) -> tuple:
        """Return declared one-way rigid boundary bindings attached to this solver."""
        return tuple(getattr(self, "_boundary_declarations", ()))

    def bind_boundary(
        self,
        rigid_entity,
        *,
        filter=None,
        mode: int | None = None,
        friction: float | None = None,
        thickness: float | None = None,
    ) -> None:
        """Bind a rigid entity as a one-way kinematic boundary before finalize."""
        from lambdasim.assets.continuum.boundary import BoundaryDeclaration

        decls = getattr(self, "_boundary_declarations", None)
        if decls is None:
            decls = []
            self._boundary_declarations = decls
        decls.append(
            BoundaryDeclaration(
                rigid_entity=rigid_entity,
                filter=filter,
                mode=mode,
                friction=friction,
                thickness=thickness,
            )
        )

    def field_specs(self, scene: Scene) -> tuple[SolverFieldSpec, ...]:
        """Return the empty field declaration for a solver with no published arrays."""
        return ()

    def finalize(
        self,
        scene: Scene,
        sim_data: SimData,
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
    ) -> None:
        """Provide the initialization hook for a solver with no native storage."""
        del scene, sim_data, compiled_rigid_by_env

    def reset(self, *, env_ids: tuple[int, ...]) -> None:
        """Provide the reset hook for a solver with no mutable state."""
        return

    def upload_control(self, *, env_ids: tuple[int, ...]) -> None:
        """Provide the upload hook for a solver with no controls."""
        return

    def step(self, ctx: StepContext) -> None:
        """Provide the step hook for a solver with no integration work."""
        return

    def close(self) -> None:
        """Provide the teardown hook for a solver with no owned resources."""
        return
