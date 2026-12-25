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

"""CPU-owned entity transform table and dependency-driven updates for v0.7 viewports."""

from __future__ import annotations

from array import array
from bisect import bisect_right
from collections.abc import Mapping, Sequence
import ctypes
from itertools import groupby
import math
import struct
from typing import TYPE_CHECKING

import ektro as ek

from ..ui.viewport_renderer import (
    Mat44Tuple,
    ViewportMeshRecord,
    ViewportRenderSnapshot,
)

if TYPE_CHECKING:
    from lambdasim.entities.base import Entity


class _PackedMatrixPalette(Sequence):
    __slots__ = ("data", "count", "format", "itemsize")

    def __init__(self, values: ek.EkArray) -> None:
        if values.dtype not in (ek.mat44, ek.mat44d) or values.ndim != 1:
            raise ValueError("palette requires a one-dimensional mat44 array")
        host = (
            values
            if str(values.device) == "cpu" and values.is_contiguous
            else ek.clone(values, device="cpu")
        )
        self.data = ctypes.string_at(host.ptr, host.nbytes)
        self.count = int(values.shape[0])
        self.format = "16f" if values.dtype == ek.mat44 else "16d"
        self.itemsize = struct.calcsize(self.format)
        if not self.count:
            raise ValueError("palette cannot be empty")
        if not all(
            math.isfinite(x)
            for row in struct.iter_unpack(self.format, self.data)
            for x in row
        ):
            raise ValueError("palette contains non-finite values")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(self.count)))
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        return struct.unpack_from(self.format, self.data, index * self.itemsize)


class CompactNodeIds:
    """Compact mapping from ``(id(entity), xform_node_id)`` to linear transform slot."""

    def __init__(self, owners: Sequence[Entity]) -> None:
        self.ranges: dict[int, tuple[int, int]] = {}
        offset = 0
        for owner in owners:
            count = len(owner.geo_domain.xform_nodes)
            self.ranges[id(owner)] = (offset, count)
            offset += count

    def __getitem__(self, key: tuple[int, int]) -> int:
        owner_id, node_id = key
        base, count = self.ranges[owner_id]
        if not 0 <= node_id < count:
            raise KeyError(key)
        return base + node_id


class CompactSlots(Sequence):
    """Compact indexable table mapping linear transform slot to ``(entity, node_id)``."""

    def __init__(self, owners: Sequence[Entity]) -> None:
        self.owners = tuple(owners)
        self.begins: list[int] = []
        self.count = 0
        for owner in self.owners:
            self.begins.append(self.count)
            self.count += len(owner.geo_domain.xform_nodes)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int | slice):
        if isinstance(i, slice):
            return tuple(self[j] for j in range(*i.indices(len(self))))
        if i < 0:
            i += self.count
        if not 0 <= i < self.count:
            raise IndexError(i)
        pos = bisect_right(self.begins, i) - 1
        return self.owners[pos], i - self.begins[pos]


class CompactSpans(Sequence):
    """Compact Euler DFS span table for O(1) subtree invalidation."""

    def __init__(self, values: dict[int, tuple[int, int]]) -> None:
        self.data = array("I", (x for i in range(len(values)) for x in values[i]))

    def __len__(self) -> int:
        return len(self.data) // 2

    def __getitem__(self, i: int | slice):
        if isinstance(i, slice):
            return tuple(self[j] for j in range(*i.indices(len(self))))
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self.data[i * 2], self.data[i * 2 + 1]


class _ViewportTransformState:
    """CPU-owned incremental rigid transform buffer for v0.7 entities."""

    def __init__(
        self,
        owners: dict[int, Entity],
        snapshot: ViewportRenderSnapshot,
    ) -> None:
        self._owners = dict(owners)
        pending = list(owners.values())
        while pending:
            owner = pending.pop()
            if owner.parent is not None and id(owner.parent) not in self._owners:
                self._owners[id(owner.parent)] = owner.parent
                pending.append(owner.parent)

        ordered_owners = tuple(self._owners.values())
        self._node_ids = CompactNodeIds(ordered_owners)
        self._slots = CompactSlots(ordered_owners)
        self._layout_parents = {
            identity: owner.parent for identity, owner in self._owners.items()
        }
        self._top_root_nodes: dict[int, tuple[int, ...]] = {}
        children: list[list[int]] = [[] for _ in range(len(self._slots))]

        for owner in ordered_owners:
            nodes = owner.geo_domain.xform_nodes
            roots = tuple(
                node_id for node_id, node in enumerate(nodes) if int(node.parent_id) < 0
            )
            self._top_root_nodes[id(owner)] = roots

        for slot in range(len(self._slots)):
            owner, node_id = self._slots[slot]
            node = owner.geo_domain.xform_nodes[node_id]
            parent_id = int(node.parent_id)
            if parent_id >= 0:
                children[self._node_ids[id(owner), parent_id]].append(slot)
            elif owner.parent is not None:
                parent_roots = self._top_root_nodes.get(id(owner.parent), ())
                if parent_roots:
                    children[self._node_ids[id(owner.parent), parent_roots[0]]].append(slot)

        roots_set = set(range(len(self._slots)))
        for child_list in children:
            roots_set.difference_update(child_list)

        dfs_order: list[int] = []
        subtree_spans: dict[int, tuple[int, int]] = {}
        stack: list[tuple[int, bool]] = [(slot, False) for slot in sorted(roots_set)]
        while stack:
            slot, closing = stack.pop()
            if closing:
                begin, _ = subtree_spans[slot]
                subtree_spans[slot] = (begin, len(dfs_order))
                continue
            subtree_spans[slot] = (len(dfs_order), -1)
            dfs_order.append(slot)
            stack.append((slot, True))
            stack.extend((child, False) for child in reversed(children[slot]))

        self._subtree_spans = CompactSpans(subtree_spans)
        self._dfs_order = array("I", dfs_order)

        by_name = {owner.name: owner for owner in ordered_owners}
        self._record_owners = {
            record.object_id: by_name[record.object_name]
            for record in snapshot.records
            if record.object_name in by_name
        }
        self.MatrixCount = self.MatrixLength = len(self._slots)
        self.ChangedLength = self.MatrixLength
        self.ChangedCount = 0
        self.canonical_matrices = array("f", [0.0]) * (16 * self.MatrixLength)
        self.effective_matrices = array("f", self.canonical_matrices)
        self.changed_ids = array("I", [0]) * self.ChangedLength
        if self.changed_ids.itemsize != 4:
            raise RuntimeError("transform IDs require a 4-byte unsigned buffer")
        self.changed_matrices = array("f", self.canonical_matrices)
        self._dirty_roots = set(range(self.MatrixCount))
        self._pending_owners = set(self._owners)
        self._previews: dict[str, ek.mat44] = {}
        self._runtime_matrices: dict[int, tuple[float, ...]] = {}
        self._prepared_revision = -1
        self.revision = 1
        self._frame_revision = self.revision
        self._consumer = None

    def mark_changed(
        self,
        owner: Entity,
        changed_node_ids: tuple[int, ...] | None,
    ) -> None:
        if id(owner) not in self._owners:
            raise ValueError("pose owner is outside the transform layout; call sync_scene()")
        nodes = (
            self._top_root_nodes[id(owner)]
            if changed_node_ids is None
            else changed_node_ids
        )
        if not nodes:
            return
        self._dirty_roots.update(self._node_ids[id(owner), node_id] for node_id in nodes)
        self._pending_owners.add(id(owner))
        self.revision += 1

    def set_previews(
        self,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...],
    ) -> None:
        by_name = {owner.name: owner for owner in self._record_owners.values()}
        previews: dict[str, ek.mat44] = {}
        for name, values in preview_xforms:
            if name in previews:
                raise ValueError(f"duplicate preview: {name}")
            if name not in by_name:
                raise ValueError(f"unknown preview entity: {name}")
            previews[name] = ek.mat44([values[i : i + 4] for i in range(0, 16, 4)])
        for name in self._previews.keys() | previews.keys():
            owner = by_name[name]
            for root_id in self._top_root_nodes.get(id(owner), ()):
                self._dirty_roots.add(self._node_ids[id(owner), root_id])
        self._previews = previews
        self.revision += 1

    def set_runtime_matrices(
        self,
        overrides: Mapping[tuple[int, int], Mat44Tuple],
    ) -> None:
        """Install world-space runtime rigid matrices without mutating Entity.geo_pose."""
        next_overrides: dict[int, tuple[float, ...]] = {}
        for key, matrix in overrides.items():
            if key not in self._node_ids.ranges and not self._has_node_key(key):
                continue
            slot = self._node_ids[key]
            values = tuple(float(component) for component in matrix)
            if len(values) != 16 or not all(math.isfinite(component) for component in values):
                raise ValueError("runtime matrix must contain 16 finite floats")
            next_overrides[slot] = values
        changed_slots = self._runtime_matrices.keys() | next_overrides.keys()
        if not changed_slots:
            return
        self._runtime_matrices = next_overrides
        self._dirty_roots.update(changed_slots)
        self.revision += 1

    def clear_runtime_matrices(self) -> None:
        """Remove all runtime overrides and restore canonical Entity.geo_pose matrices."""
        if not self._runtime_matrices:
            return
        self._dirty_roots.update(self._runtime_matrices.keys())
        self._runtime_matrices.clear()
        self.revision += 1

    def _has_node_key(self, key: tuple[int, int]) -> bool:
        owner_id, node_id = key
        span = self._node_ids.ranges.get(owner_id)
        return span is not None and 0 <= node_id < span[1]

    def _write_slot_matrix(
        self,
        position: int,
        slot: int,
        chunk: array,
        preview: ek.mat44 | None,
    ) -> None:
        start = 16 * slot
        packed = 16 * position
        self.changed_ids[position] = slot
        self.canonical_matrices[start : start + 16] = chunk
        if preview is None:
            self.effective_matrices[start : start + 16] = chunk
            self.changed_matrices[packed : packed + 16] = chunk
            return
        world = preview @ ek.mat44([chunk[i : i + 4] for i in range(0, 16, 4)])
        effective = array("f", (float(world[row, col]) for row in range(4) for col in range(4)))
        self.effective_matrices[start : start + 16] = effective
        self.changed_matrices[packed : packed + 16] = effective

    def prepare_updates(self) -> None:
        if self._prepared_revision == self.revision:
            return
        affected: set[int] = set()
        for root in sorted(self._dirty_roots, key=lambda slot: self._subtree_spans[slot][0]):
            if root in affected:
                continue
            begin, end = self._subtree_spans[root]
            affected.update(self._dfs_order[begin:end])

        groups = groupby(
            enumerate(sorted(affected)),
            key=lambda pair: (id(self._slots[pair[1]][0]), pair[1] - pair[0]),
        )
        for _, entries_iter in groups:
            entries = tuple(entries_iter)
            position, slot = entries[0]
            count = len(entries)
            owner, node_id = self._slots[slot]
            if owner.parent is not self._layout_parents[id(owner)]:
                raise RuntimeError("transform parent changed; call sync_scene() to rebuild layout")
            # Entity.geo_pose.world_xforms already includes entity.world_xform (and parent chain).
            matrices = owner.geo_pose.world_xforms
            if str(matrices.device) != "cpu" or matrices.dtype != ek.mat44 or not matrices.is_contiguous:
                raise ValueError("incremental Qt transforms require contiguous CPU float32 GeoPose")
            values = array("f", ctypes.string_at(matrices.ptr + 64 * node_id, 64 * count))
            preview = self._previews.get(owner.name)
            has_runtime = any((slot + offset) in self._runtime_matrices for offset in range(count))
            if preview is None and not has_runtime:
                self.changed_ids[position : position + count] = array("I", range(slot, slot + count))
                self.canonical_matrices[16 * slot : 16 * (slot + count)] = values
                self.effective_matrices[16 * slot : 16 * (slot + count)] = values
                self.changed_matrices[16 * position : 16 * (position + count)] = values
                continue
            for offset in range(count):
                cur_slot = slot + offset
                runtime = self._runtime_matrices.get(cur_slot)
                chunk = array("f", runtime) if runtime is not None else values[16 * offset : 16 * offset + 16]
                self._write_slot_matrix(position + offset, cur_slot, chunk, preview)

        self.ChangedCount = len(affected)
        stop = 16 * self.ChangedCount
        if not all(map(math.isfinite, memoryview(self.changed_matrices)[:stop])):
            raise ValueError("rigid world matrices must be finite float32")
        for row in range(4):
            for col in range(row):
                a, b = 4 * row + col, 4 * col + row
                self.changed_matrices[a:stop:16], self.changed_matrices[b:stop:16] = (
                    self.changed_matrices[b:stop:16],
                    self.changed_matrices[a:stop:16],
                )
        self._prepared_revision = self.revision

    def acknowledge_updates(self) -> None:
        if self._prepared_revision != self.revision:
            raise RuntimeError("cannot acknowledge an unprepared transform revision")
        self._dirty_roots.clear()
        self._pending_owners.clear()
        self.ChangedCount = 0

    def matrix_id_for(self, record: ViewportMeshRecord) -> int:
        owner = self._record_owners[record.object_id]
        node_id = None if record.source.view is None else record.source.view.get_xform_node_id()
        node_id = 0 if node_id is None else int(node_id)
        return self._node_ids[id(owner), node_id]

    def model_for(self, record: ViewportMeshRecord) -> Mat44Tuple:
        self.prepare_updates()
        start = 16 * self.matrix_id_for(record)
        return tuple(self.effective_matrices[start : start + 16])


__all__ = [
    "CompactNodeIds",
    "CompactSlots",
    "CompactSpans",
    "_PackedMatrixPalette",
    "_ViewportTransformState",
]
