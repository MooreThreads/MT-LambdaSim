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

"""Access the packed vertex fields of deformable entities."""

from __future__ import annotations

from collections.abc import Iterable

from lambdasim.assets.registry import Asset
from lambdasim.entities.base import Entity


class SoftEntity(Entity):
    """Semantic handle for a deformable surface, tetrahedral solid, or cable across environments.

    Deformable solvers store nodal state in packed buffers addressed by ``FieldBinding`` in
    ``packed_span`` mode, avoiding rigid fixed-column assumptions when vertex counts vary across
    compiled groups.
    """

    kind = "soft"

    def __init__(
        self,
        scene,
        spec,
        *,
        constraint_asset: Asset,
        simulation_mesh_path: str,
        render_mesh_paths: tuple[str, ...],
        render_binding_path: str | None,
    ) -> None:
        """Bind a deformable entity and its solver-neutral constraint asset."""

        super().__init__(scene, spec)
        if not isinstance(constraint_asset, Asset):
            raise TypeError("constraint_asset must be an Asset")
        if not simulation_mesh_path or not render_mesh_paths:
            raise ValueError("soft entity mesh paths must not be empty")
        if any(not isinstance(path, str) or not path for path in render_mesh_paths):
            raise ValueError("render mesh paths must be non-empty strings")
        if render_binding_path is not None and not render_binding_path:
            raise ValueError("render_binding_path must be non-empty when provided")
        self._constraint_asset = constraint_asset
        self._simulation_mesh_path = simulation_mesh_path
        self._render_mesh_paths = tuple(render_mesh_paths)
        self._render_binding_path = render_binding_path

    @property
    def constraint_asset(self) -> Asset:
        """Return the constraint asset associated with this deformable entity."""

        return self._constraint_asset

    @property
    def simulation_mesh_path(self) -> str:
        """Return the exact SimMesh view path consumed by soft solvers."""

        return self._simulation_mesh_path

    @property
    def render_mesh_paths(self) -> tuple[str, ...]:
        """Return the ordered high-resolution mesh views consumed by the renderer."""

        return self._render_mesh_paths

    @property
    def render_binding_path(self) -> str | None:
        """Return the embedded render binding prim path, or ``None`` for direct rendering."""

        return self._render_binding_path

    def get_positions(self, *, env_ids: Iterable[int] | None = None):
        """Read the deformable vertices in world coordinates [m].

        Args:
            env_ids: External ENV IDs; ``None`` requests all environments.

        Returns:
            Packed XYZ position field and its span metadata.
        """
        return self.read("positions", env_ids=env_ids)

    def get_velocities(self, *, env_ids: Iterable[int] | None = None):
        """Read the deformable vertex velocities in world coordinates [m/s].

        Args:
            env_ids: External ENV IDs; ``None`` requests all environments.

        Returns:
            Packed XYZ velocity field and its span metadata.
        """
        return self.read("velocities", env_ids=env_ids)

    def get_deform_positions(self, *, env_ids: Iterable[int] | None = None):
        """Read derived high-resolution vertex positions in world coordinates [m]."""

        return self.read("deform_positions", env_ids=env_ids)

    def get_deform_normals(self, *, env_ids: Iterable[int] | None = None):
        """Read derived high-resolution vertex normals in world coordinates."""

        return self.read("deform_normals", env_ids=env_ids)
