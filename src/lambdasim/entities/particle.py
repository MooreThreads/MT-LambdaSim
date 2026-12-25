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

"""Access the packed particle fields of continuum entities."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import ektro as ek

from lambdasim.entities.base import Entity
from lambdasim.gaussian.data import (
    GaussianDisplayConfig,
    GaussianSplatBuffer,
    GaussianSplatData,
    ParticleEditView,
)


class ParticleEntity(Entity):
    """Semantic handle for a Lagrangian particle group (continuum solver or static 3DGS).

    When bound to a continuum solver (such as ``DFSPHSolver`` or ``MPMLiteSolver``), a
    ``ParticleEntity`` reads committed canonical device columns (``positions``, ``velocities``,
    ``active``, ``count``) without duplicating particle buffers. When declared with
    ``render_mode="gaussian"`` and ``solver=None``, it holds a shared read-only
    ``GaussianSplatData`` asset for viewport rendering and future 3DGS dynamics coupling.
    """

    kind = "particle"

    def __init__(
        self,
        scene: Any,
        spec: Any,
        *,
        solver: Any | None = None,
        gaussian_display: GaussianDisplayConfig | None = None,
        gaussian_buffer: GaussianSplatBuffer | None = None,
    ) -> None:
        """Bind a particle entity handle to its owning scene and optional continuum solver."""
        super().__init__(scene, spec)
        self._solver = solver
        self._surface_cache: dict[tuple[Any, ...], Any] = {}
        self._surface_offsets_cache: dict[tuple[Any, ...], Any] = {}
        if gaussian_display is not None and not isinstance(gaussian_display, GaussianDisplayConfig):
            raise TypeError("gaussian_display must be a GaussianDisplayConfig or None")
        if gaussian_buffer is not None and not isinstance(gaussian_buffer, GaussianSplatBuffer):
            raise TypeError("gaussian_buffer must be a GaussianSplatBuffer or None")
        self._gaussian_display: GaussianDisplayConfig = (
            GaussianDisplayConfig() if gaussian_display is None else gaussian_display
        )
        self._gaussian_buffer: GaussianSplatBuffer | None = gaussian_buffer
        self._transform_revision: int = 0
        self._display_revision: int = 0
        self._particles_callbacks: list[Callable[[ParticleEntity], None]] = []

    @property
    def solver(self) -> Any | None:
        """Return the owning particle solver declared for this entity, if any."""
        return self._solver

    @property
    def render_mode(self) -> str:
        """Return the declared particle render mode (e.g. ``"particles"``, ``"surface"``, ``"gaussian"``)."""
        display = getattr(self, "_display", None)
        if isinstance(display, dict) and "render_mode" in display:
            return str(display["render_mode"])
        return "particles"

    @property
    def splat_data(self) -> GaussianSplatData | GaussianSplatBuffer | None:
        """Return the 3DGS SOA payload bound to this entity (mutable buffer or read-only asset)."""
        if self._gaussian_buffer is not None:
            return self._gaussian_buffer
        asset = self.asset_for(0)
        if asset is None:
            return None
        data = getattr(asset, "gaussian_splat", None)
        return data if isinstance(data, GaussianSplatData) else None

    @property
    def splat_buffer(self) -> GaussianSplatBuffer | None:
        """Return the mutable ``GaussianSplatBuffer`` if allocated for this entity, else ``None``."""
        return self._gaussian_buffer

    @property
    def particle_capacity(self) -> int:
        """Return allocated particle capacity for dynamic 3DGS entities (or active count for static)."""
        if self._gaussian_buffer is not None:
            return self._gaussian_buffer.capacity
        splat = self.splat_data
        return 0 if splat is None else splat.count

    @property
    def data_revision(self) -> int:
        """Return monotonically increasing revision incremented on every particle data update."""
        if self._gaussian_buffer is not None:
            return self._gaussian_buffer.data_revision
        return 0

    def _require_editable_gaussian(self, method_name: str) -> None:
        if self._solver is not None:
            raise RuntimeError(
                f"cannot call {method_name}() on solver-managed ParticleEntity {self.name!r}; "
                "update solver-owned particles through SimData / write() instead"
            )
        if self.render_mode != "gaussian":
            raise NotImplementedError(
                f"{method_name}() is currently supported only for render_mode='gaussian' ParticleEntity instances"
            )

    def _ensure_gaussian_buffer(self) -> GaussianSplatBuffer:
        if self._gaussian_buffer is not None:
            return self._gaussian_buffer
        asset = self.asset_for(0)
        initial = getattr(asset, "gaussian_splat", None) if asset is not None else None
        if isinstance(initial, GaussianSplatData):
            self._gaussian_buffer = GaussianSplatBuffer(initial_data=initial)
        else:
            self._gaussian_buffer = GaussianSplatBuffer(capacity=0, sh_degree=0)
        return self._gaussian_buffer

    def subscribe_particles_changed(
        self,
        callback: Callable[[ParticleEntity], None],
    ) -> None:
        """Register a listener invoked whenever in-memory particle data changes."""
        if not callable(callback):
            raise TypeError("particles callback must be callable")
        if callback in self._particles_callbacks:
            raise ValueError("particles callback is already subscribed")
        self._particles_callbacks.append(callback)

    def unsubscribe_particles_changed(
        self,
        callback: Callable[[ParticleEntity], None],
    ) -> None:
        """Remove a previously registered particle data change listener."""
        try:
            self._particles_callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("particles callback is not subscribed") from exc

    def _notify_particles_changed(self) -> None:
        for callback in tuple(self._particles_callbacks):
            callback(self)

    @contextmanager
    def edit_particles(
        self,
        *,
        count: int | None = None,
        sh_degree: int | None = None,
        update_bounds: bool = False,
    ) -> Iterator[ParticleEditView]:
        """Yield a zero-copy ``ParticleEditView`` over ``[:count]`` and notify listeners on exit.

        Backing columns are reused whenever ``count <= capacity`` and grown by 2x otherwise.
        """
        self._require_editable_gaussian("edit_particles")
        buf = self._ensure_gaussian_buffer()
        with buf.edit(count=count, sh_degree=sh_degree, update_bounds=update_bounds) as view:
            yield view
        self._notify_particles_changed()

    def update_particles(
        self,
        *,
        data: GaussianSplatData | None = None,
        positions: Any = None,
        scales: Any = None,
        rotations: Any = None,
        opacities: Any = None,
        sh_dc: Any = None,
        sh_rest: Any = None,
        count: int | None = None,
        update_bounds: bool = False,
    ) -> None:
        """Update active particles from a ``GaussianSplatData`` frame or explicit SOA columns."""
        self._require_editable_gaussian("update_particles")
        buf = self._ensure_gaussian_buffer()
        buf.update(
            data=data,
            positions=positions,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
            sh_dc=sh_dc,
            sh_rest=sh_rest,
            count=count,
            update_bounds=update_bounds,
        )
        self._notify_particles_changed()

    @property
    def gaussian_display(self) -> GaussianDisplayConfig:
        """Return the 3DGS viewport display configuration for this particle entity."""
        return self._gaussian_display

    @gaussian_display.setter
    def gaussian_display(self, value: GaussianDisplayConfig) -> None:
        """Update the 3DGS viewport display configuration and bump display_revision."""
        if not isinstance(value, GaussianDisplayConfig):
            raise TypeError("gaussian_display must be a GaussianDisplayConfig")
        if value != self._gaussian_display:
            self._gaussian_display = value
            self._display_revision += 1

    @property
    def transform_revision(self) -> int:
        """Return monotonically increasing revision incremented on root transform updates."""
        return self._transform_revision

    @property
    def display_revision(self) -> int:
        """Return monotonically increasing revision incremented on gaussian_display updates."""
        return self._display_revision

    @property
    def world_bounds(self) -> ek.AABB | None:
        """Return the world-space AABB covering this particle entity (robust ``core_aabb`` for 3DGS)."""
        if not self._visualization.visible:
            return None
        splat = self.splat_data
        if splat is not None and self._owned_geo_domain is None:
            if splat.core_aabb is None:
                return None
            from lambdasim.scene.bounds import transform_aabb

            return transform_aabb(splat.core_aabb, self.world_xform)
        return super().world_bounds

    @property
    def exact_world_bounds(self) -> ek.AABB | None:
        """Return the exact world-space AABB over all splat centers for 3DGS particle entities."""
        if not self._visualization.visible:
            return None
        splat = self.splat_data
        if splat is not None and self._owned_geo_domain is None:
            if splat.local_aabb is None:
                return None
            from lambdasim.scene.bounds import transform_aabb

            return transform_aabb(splat.local_aabb, self.world_xform)
        return self.world_bounds

    def _refresh_geo_pose(self) -> None:
        self._transform_revision += 1
        super()._refresh_geo_pose()

    def _set_root_xform_direct(self, xform: ek.mat44) -> None:
        super()._set_root_xform_direct(xform)
        self._transform_revision += 1

    def get_positions(self, *, env_ids: Iterable[int] | None = None):
        """Read particle positions in world/local coordinates [m].

        For static 3DGS particle entities (``solver is None``), returns the static SOA
        ``splat_data.positions`` array directly. For solver-driven particle entities,
        returns a read-only ``FieldView`` over packed XYZ particle positions from ``SimData``.
        """
        if self._solver is None and self.splat_data is not None:
            if env_ids is not None:
                self._scene._normalize_env_ids(env_ids)
            return self.splat_data.positions
        return self.read("positions", env_ids=env_ids)

    def get_velocities(self, *, env_ids: Iterable[int] | None = None):
        """Read particle velocities in world coordinates [m/s].

        Args:
            env_ids: External ENV IDs; ``None`` requests all environments.

        Returns:
            Read-only ``FieldView`` over packed XYZ particle velocities.
        """
        return self.read("velocities", env_ids=env_ids)

    def get_active(self, *, env_ids: Iterable[int] | None = None):
        """Read per-slot particle activity flags (int32, 0 or 1)."""
        return self.read("active", env_ids=env_ids)

    def get_counts(self, *, env_ids: Iterable[int] | None = None):
        """Read per-environment active particle counts belonging to this entity."""
        return self.read("count", env_ids=env_ids)

    def extract_surface(
        self,
        surface: Any,
        *,
        volumes: float | Any | None = None,
        env_ids: Iterable[int] | None = None,
        env_active: Any | None = None,
    ):
        """Extract a ``SurfaceMesh`` (1 ENV) or ``SurfaceMeshBatch`` (multi-ENV) from committed particles.

        Automatically resolves particle volumes from ``rest_volume`` (MPM) or ``(2*particle_radius)**3``
        (DFSPH) when ``volumes`` is omitted, and caches results per ``(surface, env_ids, generation, revision)``
        so multiple cameras share one reconstruction per committed simulation frame.
        """
        import ektro as ek

        sim_data = self._scene.sim_data
        env_key = None if env_ids is None else tuple(int(e) for e in env_ids)
        pos_view = self.read("positions", env_ids=env_key)
        act_view = self.read("active", env_ids=env_key)
        binding = pos_view.binding

        cache_key = (id(surface), env_key, id(env_active), pos_view.generation, sim_data.revision)
        cached = self._surface_cache.get(cache_key)
        if cached is not None:
            return cached

        pos_arr = pos_view.refresh()
        act_arr = act_view.refresh()

        if volumes is not None:
            vol_arg = volumes
        else:
            try:
                vol_arg = self.read("rest_volume", env_ids=env_key).refresh()
            except KeyError:
                cfg = getattr(self._solver, "config", None)
                radius = getattr(cfg, "particle_radius", None)
                if radius is None:
                    raise ValueError(
                        f"cannot infer particle volumes for {self.path!r}; pass volumes=... explicitly"
                    ) from None
                vol_arg = (2.0 * float(radius)) ** 3

        counts = binding.counts
        num_rows = len(counts) if isinstance(counts, tuple) else 1
        if num_rows == 1:
            result = surface.extract(pos_arr, vol_arg, active=act_arr)
        else:
            # Build cumulative particle_offsets [B+1] for multi-env SurfaceMeshBatch
            offsets_key = (pos_view.generation, counts, pos_view.device)
            offsets_arr = self._surface_offsets_cache.get(offsets_key)
            if offsets_arr is None:
                cum = [0]
                for c in counts:
                    cum.append(cum[-1] + int(c))
                offsets_arr = ek.array(cum, dtype=ek.int32, device=pos_view.device)
                self._surface_offsets_cache[offsets_key] = offsets_arr
            result = surface.extract(
                pos_arr,
                vol_arg,
                active=act_arr,
                env_active=env_active,
                particle_offsets=offsets_arr,
            )

        # Keep cache bounded to current generation/revision
        if len(self._surface_cache) > 16:
            self._surface_cache.clear()
        self._surface_cache[cache_key] = result
        return result


class FluidEntity(ParticleEntity):
    """Backward-compatible handle for a Lagrangian fluid entity."""

    kind = "fluid"
