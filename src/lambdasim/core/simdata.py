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

"""Publish solver storage through entity-local field bindings."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import ektro as ek
import numpy as np

from lambdasim.core.field_kernels import copy2, copy3
from lambdasim.core.layout import FieldBinding


@dataclass(frozen=True, slots=True)
class FieldView:
    """Expose a live view into solver storage or a lazily refreshed entity slice.

    Direct full-batch bindings share the solver's array in place. Sliced or reordered
    views reuse a single device buffer and refresh it automatically whenever the scene
    revision advances. Both expire when the runtime layout generation changes.
    """

    array: Any
    """Device array holding the selected field data."""
    binding: FieldBinding
    """Source storage and its entity-local addressing metadata."""
    generation: int
    """Runtime generation captured when the view was created."""
    current_generation: Callable[[], int] | None = None
    """Live generation query when the view is owned by a scene."""
    derived: bool = False
    """True when the view gathers selected rows or columns into a dedicated buffer."""
    read_only: bool = False
    """True when the view forbids write-back to canonical solver storage."""
    _refresh_into: Callable[[Any], None] | None = None
    _scatter_back: Callable[[Any], None] | None = None
    _on_write: Callable[[], None] | None = None

    def _check(self) -> None:
        current = self.current_generation() if self.current_generation is not None else self.binding.generation
        if self.generation != current:
            raise RuntimeError(f"stale field generation for {self.binding.name!r}")

    def refresh(self) -> Any:
        """Synchronize derived buffers to the latest scene revision and return the array."""
        self._check()
        if self._refresh_into is not None:
            self._refresh_into(self.array)
        return self.array

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the selected array dimensions."""
        self._check()
        return tuple(self.array.shape)

    @property
    def dtype(self) -> Any:
        """Return the array element type."""
        self._check()
        return self.array.dtype

    @property
    def device(self) -> str:
        """Return the device that owns the array."""
        return self.binding.device

    def numpy(self) -> Any:
        """Copy or expose the latest field values on the host."""
        value = self.refresh()
        if hasattr(value, "numpy"):
            return value.numpy()
        return value

    def __array__(self, dtype: Any = None) -> Any:
        return np.asarray(self.numpy(), dtype=dtype)

    def __getitem__(self, key: Any) -> Any:
        return self.refresh()[key]

    def assign(self, values: Any) -> None:
        """Write values through to canonical solver storage."""
        self._check()
        if self.read_only or (self.derived and self._scatter_back is None):
            raise PermissionError(f"field view {self.binding.name!r} is read-only")
        if self._scatter_back is not None:
            self._scatter_back(values)
            return
        if hasattr(self.array, "assign"):
            self.array.assign(values)
        else:
            self.array[...] = values
        if self._on_write is not None:
            self._on_write()


class SimData:
    """Authoritative directory of device-resident simulation fields across all environments.

    ``SimData`` acts as the single exchange bus between physics solvers, ``Entity`` handles,
    couplers, and renderers without duplicating numerical buffers:
        - Each solver allocates or binds its native group arrays once at ``finalize`` (for
          example ``qpos [W, total_nq]`` or packed particle ``positions``) and registers
          non-owning ``FieldBinding`` descriptors for each logical ``Entity``.
        - ``view`` returns zero-copy ``FieldView`` handles for full-batch aligned reads, or
          lazily refreshed gathered slices for entity sub-columns and reordered ``env_ids``.
        - ``generation`` increments only when storage layout or buffer addresses change (such
          as ``invalidate`` or ``close``), expiring stale views immediately, while ``revision``
          tracks numerical updates across ``step``, ``reset``, ``forward``, and ``write``.
    """

    def __init__(self, *, device: str, num_envs: int) -> None:
        """Create an empty field directory for a scene batch.

        Args:
            device: Compute device owning all registered buffers, such as ``"cpu"`` or ``"musa:0"``.
            num_envs: Total number of external environments ``W`` managed by the owning ``Scene``.

        Raises:
            ValueError: If ``device`` is empty or ``num_envs`` is not a positive integer.
        """
        if not device:
            raise ValueError("device must not be empty")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        self.device = str(device)
        self.num_envs = num_envs
        self.generation = 0
        self.revision = 0
        self._all_rows = tuple(range(num_envs))
        self._fixed_indices: dict[tuple[int, ...], Any] = {}
        self._indices: OrderedDict[tuple[int, ...], Any] = OrderedDict()
        self._max_cached_indices = 64
        self._derived_views: OrderedDict[tuple[str, str, tuple[int, ...]], FieldView] = OrderedDict()
        self._max_cached_views = 128
        self._storage: dict[tuple[str, ...], Any] = {}
        self._bindings: dict[tuple[str, str], FieldBinding] = {}
        self._consumer_leases: list[tuple[str, Any]] = []

    def _bump_revision(self) -> None:
        self.revision += 1

    def record_consumer_done(self, consumer: str, event: Any) -> None:
        """Record a completion event for an asynchronous read consumer without overwriting earlier leases."""
        if not isinstance(consumer, str) or not consumer.strip():
            raise ValueError("consumer name must be a non-empty string")
        if event is None or not callable(getattr(event, "wait", None)):
            raise TypeError("consumer completion event must provide a callable wait() method")
        self._consumer_leases.append((consumer, event))

    def wait_consumers(self) -> None:
        """Wait for every pending consumer lease event and clear completed leases."""
        leases = self._consumer_leases
        self._consumer_leases = []
        for _consumer, event in leases:
            event.wait()

    def register_field(
        self,
        entity_path: str,
        name: str,
        value: Any,
        *,
        mode: str = "row_slice",
        shape_tail: tuple[int, ...] | None = None,
        dtype: Any = None,
        owner: str = "solver",
        offsets: Any = None,
        counts: Any = None,
    ) -> FieldBinding:
        """Publish one solver-owned field; ``value`` remains the only buffer."""
        if not isinstance(entity_path, str) or not entity_path.strip() or not name:
            raise ValueError("entity_path and name must be non-empty strings")
        key = ("entity", entity_path, name)
        if key in self._storage:
            raise ValueError(f"field already registered: {entity_path}:{name}")
        shape = tuple(getattr(value, "shape", ()))
        if not shape:
            raise ValueError(f"field {entity_path}:{name} must have a non-empty shape")
        if mode == "row_slice" and shape[0] != self.num_envs:
            raise ValueError(
                f"row_slice field {entity_path}:{name} must have first dimension num_envs={self.num_envs}, got {shape}"
            )
        binding = FieldBinding(
            name=name,
            storage_key=key,
            mode=mode,
            offsets=offsets,
            counts=counts if counts is not None else tuple(1 for _ in range(self.num_envs)),
            shape_tail=tuple(shape[1:] if shape_tail is None else shape_tail),
            dtype=dtype if dtype is not None else getattr(value, "dtype", None),
            device=self.device,
            owner=owner,
            generation=self.generation,
        )
        self._storage[key] = value
        self._bindings[(entity_path, name)] = binding
        self.revision += 1
        return binding

    def bind_group(self, path, group, field, array, columns, *, owner: str = "rigid"):
        """Expose columns belonging to one entity, sharing the group's native array."""
        if not owner:
            raise ValueError("owner must not be empty")
        key = (owner, group, field)
        if columns is None:
            raise ValueError("field binding requires explicit columns")
        array_device = "cpu" if isinstance(array, np.ndarray) else str(array.device)
        if array.shape[0] != self.num_envs or array_device != str(self.device):
            raise ValueError(f"{path}.{field}: native row count/device does not match SimData")
        existing = self._storage.setdefault(key, array)
        if existing is not array:
            raise ValueError(f"inconsistent group storage for {key}")
        columns = tuple(columns)
        binding = FieldBinding(
            name=field,
            storage_key=key,
            mode="row_slice",
            offsets=columns,
            counts=len(columns),
            shape_tail=(len(columns), *array.shape[2:]),
            dtype=array.dtype,
            device=self.device,
            owner=owner,
            generation=self.generation,
        )
        self._bindings[path, field] = binding
        self.revision += 1
        return binding

    def group_storage(self, group, field, *, owner: str = "rigid", strict: bool = False):
        """Return the runtime array underlying a group field."""
        key = (owner, group, field)
        if key in self._storage:
            return self._storage[key]
        if strict:
            raise KeyError(key)
        matches = [
            array
            for (_storage_owner, storage_group, storage_field), array in self._storage.items()
            if storage_group == group and storage_field == field
        ]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(key)

    def group_storage_owner(self, group: str, field: str) -> str:
        """Return the unique solver that published one group field.

        Args:
            group: Physics group name.
            field: Group field name.

        Raises:
            KeyError: If no solver has published the requested field.
            ValueError: If more than one solver has published the requested field.
        """
        owners = tuple(
            storage_owner
            for storage_owner, storage_group, storage_field in self._storage
            if storage_group == group and storage_field == field
        )
        if len(owners) == 1:
            return owners[0]
        if not owners:
            raise KeyError(f"group {group!r} field {field!r} has no storage owner")
        raise ValueError(f"group {group!r} field {field!r} has multiple storage owners: {owners}")

    def _index(self, indices, *, pin: bool = False):
        key = tuple(indices)
        cached = self._fixed_indices.get(key)
        if cached is not None:
            return cached
        if key in self._indices:
            self._indices.move_to_end(key)
            if pin:
                array = self._indices.pop(key)
                self._fixed_indices[key] = array
                return array
            return self._indices[key]
        array = ek.array(key, dtype=ek.int32, device=self.device)
        if pin or key == self._all_rows:
            self._fixed_indices[key] = array
            return array
        if len(self._indices) >= self._max_cached_indices:
            self._indices.popitem(last=False)
        self._indices[key] = array
        return array

    def _subset(self, rows, value, columns, data=None, *, out=None):
        if columns is None:
            columns = tuple(range(value.shape[1]))
        shape = (len(rows), len(columns), *value.shape[2:])
        if isinstance(value, np.ndarray):
            if data is None:
                gathered = value[np.ix_(rows, columns)]
                if out is not None:
                    out[...] = gathered
                    return out
                return gathered
            value[np.ix_(rows, columns)] = data
            return
        if value.dtype != ek.float32 or len(value.shape) not in (2, 3):
            raise TypeError(f"unsupported selected field type: {value.dtype}, {value.shape}")
        if data is not None and not hasattr(data, "ptr"):
            data = ek.array(data, device=self.device, dtype=value.dtype)
        if data is not None and (data.dtype != value.dtype or str(data.device) != str(value.device)):
            raise ValueError(f"expected device={value.device}, dtype={value.dtype}")
        if data is not None and data.shape != shape:
            raise ValueError(f"expected {shape}, received {data.shape}")
        if data is None:
            output = out if out is not None else ek.empty(shape, dtype=value.dtype, device=self.device)
        else:
            output = data
        if all(shape):
            args = (value, output) if data is None else (output, value)
            ek.launch(
                copy2 if len(shape) == 2 else copy3,
                dim=shape,
                args=[*args, self._index(rows), self._index(columns, pin=True), data is not None],
                device=self.device,
            )
        return output

    def binding(self, entity_path: str, name: str) -> FieldBinding:
        """Look up the current binding for one entity field."""
        try:
            return self._bindings[(entity_path, name)]
        except KeyError as exc:
            raise KeyError(f"field not found: {entity_path}:{name}") from exc

    def view(self, entity_path: str, name: str, *, env_ids: Iterable[int] | None = None) -> FieldView:
        """Return a live view over the selected entity field and environment rows."""
        binding = self.binding(entity_path, name)
        value = self._storage[binding.storage_key]
        rows = self._rows(env_ids)
        full = rows == self._all_rows
        cols = binding.offsets
        if binding.mode == "packed_span":
            if full and (
                binding.offsets is None
                or binding.counts is None
                or (binding.offsets[0] == 0 and sum(int(c) for c in binding.counts) == int(value.shape[0]))
            ):
                return FieldView(
                    value,
                    binding,
                    self.generation,
                    lambda: self.generation,
                    derived=False,
                    read_only=True,
                    _on_write=self._bump_revision,
                )
            if binding.offsets is None or binding.counts is None:
                raise NotImplementedError(
                    f"packed_span field {entity_path}:{name} requires offsets and counts for subset env_ids reads"
                )
            sub_counts = tuple(int(binding.counts[r]) for r in rows)
            sub_offsets: list[int] = []
            running = 0
            for cnt in sub_counts:
                sub_offsets.append(running)
                running += cnt
            total = running
            if isinstance(value, np.ndarray):
                if len(rows) == 1:
                    r0 = rows[0]
                    start = int(binding.offsets[r0])
                    cnt = int(binding.counts[r0])
                    sliced = value[start : start + cnt].copy()
                else:
                    parts = [
                        value[int(binding.offsets[r]) : int(binding.offsets[r]) + int(binding.counts[r])] for r in rows
                    ]
                    tail = tuple(value.shape[1:])
                    sliced = np.concatenate(parts, axis=0) if total > 0 else np.empty((0, *tail), dtype=value.dtype)
            elif len(rows) == 1:
                r0 = rows[0]
                start = int(binding.offsets[r0])
                cnt = int(binding.counts[r0])
                sliced = value[start : start + cnt]
            else:
                tail = tuple(value.shape[1:])
                sliced = ek.empty((total, *tail), dtype=value.dtype, device=str(value.device))
                dst_offset = 0
                for r in rows:
                    start = int(binding.offsets[r])
                    cnt = int(binding.counts[r])
                    if cnt > 0:
                        ek.copy(sliced[dst_offset : dst_offset + cnt], value[start : start + cnt])
                        dst_offset += cnt
            sub_binding = replace(binding, offsets=tuple(sub_offsets), counts=sub_counts)
            return FieldView(
                sliced,
                sub_binding,
                self.generation,
                lambda: self.generation,
                derived=True,
                read_only=True,
                _on_write=self._bump_revision,
            )
        if full and (cols is None or cols == tuple(range(value.shape[1]))):
            return FieldView(
                value,
                binding,
                self.generation,
                lambda: self.generation,
                derived=False,
                _on_write=self._bump_revision,
            )

        cache_key = (entity_path, name, rows)
        cached_view = self._derived_views.get(cache_key)
        if cached_view is not None and cached_view.generation == self.generation:
            self._derived_views.move_to_end(cache_key)
            cached_view.refresh()
            return cached_view

        selected = self._subset(rows, value, cols)
        synced_rev = [self.revision]

        def refresh_into(buf: Any) -> None:
            if synced_rev[0] != self.revision:
                self._subset(rows, self._storage[binding.storage_key], cols, out=buf)
                synced_rev[0] = self.revision

        def scatter_back(incoming: Any) -> None:
            self.write(entity_path, name, incoming, env_ids=rows)

        result = FieldView(
            selected,
            binding,
            self.generation,
            lambda: self.generation,
            derived=True,
            _refresh_into=refresh_into,
            _scatter_back=scatter_back,
        )
        if len(self._derived_views) >= self._max_cached_views:
            self._derived_views.popitem(last=False)
        self._derived_views[cache_key] = result
        return result

    def write(self, entity_path: str, name: str, values: Any, *, env_ids: Iterable[int] | None = None) -> None:
        """Write into canonical storage after validating selected ENV shape."""
        binding = self.binding(entity_path, name)
        target = self._storage[binding.storage_key]
        rows = self._rows(env_ids)
        incoming_shape = tuple(getattr(values, "shape", ()))
        if binding.mode == "packed_span":
            if rows != self._all_rows:
                raise NotImplementedError(
                    f"packed_span field {entity_path}:{name} does not support subset env_ids writes"
                )
            if incoming_shape != tuple(target.shape):
                raise ValueError(
                    f"packed write shape {incoming_shape} does not match {tuple(target.shape)} for {entity_path}:{name}"
                )
            target[...] = values
            self.revision += 1
            return
        cols = binding.offsets
        expected = (len(rows), *binding.shape_tail)
        if incoming_shape != expected:
            raise ValueError(f"expected {expected}, received {incoming_shape}")
        if rows == self._all_rows and (cols is None or cols == tuple(range(target.shape[1]))):
            if isinstance(target, np.ndarray):
                target[...] = values
            else:
                target.assign(values)
        else:
            self._subset(rows, target, cols, values)
        self.revision += 1

    def invalidate(self) -> None:
        """Expire borrowed views while retaining the registered storage and column maps."""
        self._fixed_indices.clear()
        self._indices.clear()
        self._derived_views.clear()
        self.generation += 1
        self._bindings = {key: replace(binding, generation=self.generation) for key, binding in self._bindings.items()}
        self.revision += 1

    def storage(self, binding: FieldBinding) -> Any:
        """Resolve a current binding to its owner array."""
        if binding.generation != self.generation:
            raise RuntimeError(f"stale field binding generation {binding.generation}; current is {self.generation}")
        return self._storage[binding.storage_key]

    def _rows(self, env_ids: Iterable[int] | None) -> tuple[int, ...]:
        if env_ids is None:
            return self._all_rows
        values = tuple(env_ids)
        if values == self._all_rows:
            return self._all_rows
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 or v >= self.num_envs for v in values):
            raise ValueError(f"env_ids must be within [0, {self.num_envs})")
        if len(set(values)) != len(values):
            raise ValueError("env_ids must not contain duplicates")
        return values
