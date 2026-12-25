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

"""Describe an assembled batch using immutable host metadata."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FieldReport:
    """Describe a field exposed by an entity and its native owner."""

    entity: str
    """Absolute entity path."""
    name: str
    """Public name of the field."""
    shape_tail: tuple[int, ...]
    """Per-environment or per-element field dimensions."""
    owner: str
    """Solver responsible for the storage."""


@dataclass(frozen=True, slots=True)
class CompilePlan:
    """List the entities, solver order and physics group membership."""

    entities: tuple[str, ...]
    """Entity paths in declaration order."""
    solvers: tuple[str, ...]
    """Solver names in execution order."""
    groups: tuple[tuple[str, tuple[int, ...]], ...]
    """Physics group names paired with their external environment IDs."""


@dataclass(frozen=True, slots=True)
class SceneReady:
    """Immutable compilation audit report returned by ``Scene.finalize``.

    ``SceneReady`` records the compiled ``PhysicsGroup`` assignments, solver execution order,
    and published ``SimData`` field shapes without acting as a second mutable scene handle.
    """

    device: str
    """Device on which the scene compiled its buffers."""
    num_envs: int
    """Number of declared environments across the scene."""
    plan: CompilePlan
    """Compiled group membership and execution order."""
    fields: tuple[FieldReport, ...]
    """Metadata for each published entity field."""

    @classmethod
    def from_scene(cls, scene, sim_data):
        """Snapshot the current scene metadata and field registrations."""
        entities = tuple(entity.path for entity in scene.entities)
        solvers = tuple(solver.name for solver in scene._solvers)
        groups = tuple((group.group_id, group.env_ids) for group in scene.physics_groups)
        fields = tuple(FieldReport(path, name, b.shape_tail, b.owner) for (path, name), b in sim_data._bindings.items())
        return cls(sim_data.device, sim_data.num_envs, CompilePlan(entities, solvers, groups), fields)
