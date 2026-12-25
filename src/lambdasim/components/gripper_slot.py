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

"""Ordered GripperSlotComponent container built on robotics.GripperSlot."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from random import Random
from typing import Any

import ektro as ek

from lambdasim.components.base import Component
from lambdasim.components.registry import component
from lambdasim.robotics.gripper_slot import GripperSlot

_SCHEMA_VERSION = 1


def _require_slot(
    value: Any,
) -> GripperSlot:
    if not isinstance(value, GripperSlot):
        raise TypeError("slot must be a GripperSlot instance")
    return value


def _validate_slot_sequence(
    slots: Sequence[GripperSlot],
) -> list[GripperSlot]:
    if isinstance(slots, (str, bytes)) or not isinstance(slots, Sequence):
        raise TypeError("slots must be a sequence of GripperSlot instances")
    return [_require_slot(item) for item in slots]


def _require_slot_index(
    index: Any,
    *,
    upper_bound: int,
    allow_end: bool = False,
) -> int:
    if type(index) is not int:
        raise TypeError("slot index must be an int")
    limit = upper_bound if allow_end else upper_bound - 1
    if index < 0 or index > limit:
        raise IndexError(f"slot index {index} out of range for {upper_bound} slot(s)")
    return index


def _group_slots_by_name(
    slots: Sequence[GripperSlot],
) -> tuple[tuple[str, tuple[GripperSlot, ...], float, float], ...]:
    if not slots:
        raise ValueError("GripperSlotComponent contains no slots to sample")
    grouped: dict[str, list[GripperSlot]] = {}
    for slot in slots:
        grouped.setdefault(slot.GroupName, []).append(slot)

    expected_width: int | None = None
    sources: list[tuple[str, tuple[GripperSlot, ...], float, float]] = []
    for name, members in grouped.items():
        if expected_width is None:
            expected_width = len(members)
        elif len(members) != expected_width:
            raise ValueError(
                f"GripperSlot group {name!r} has {len(members)} slot(s), expected {expected_width}",
            )
        slot_tuple = tuple(members)
        half_range = min(slot.up_range for slot in slot_tuple) * 0.5
        half_angle = min(abs(slot.slot_input_angle) * 0.5 for slot in slot_tuple)
        sources.append((name, slot_tuple, half_range, half_angle))
    return tuple(sources)


def _eval_sampled_slot_mat44(
    slot: GripperSlot,
    *,
    distance: float,
    angle: float,
    parent_world_xform: ek.mat44 | None,
) -> ek.mat44:
    up_offset = distance / (0.5 * slot.up_range)
    position = slot.eval_grasp_position(
        up_offset=up_offset,
        forward_distance=0.0,
        parent_world_xform=parent_world_xform,
    )
    angle_factor = 0.0 if slot.slot_input_angle == 0.0 else 2.0 * angle / slot.slot_input_angle
    up_axis, forward_axis, span_axis = slot.eval_world_grasp_frame(
        input_angle_factor=angle_factor,
        parent_world_xform=parent_world_xform,
    )
    return ek.mat44(
        [
            [float(span_axis[0]), float(up_axis[0]), float(forward_axis[0]), float(position[0])],
            [float(span_axis[1]), float(up_axis[1]), float(forward_axis[1]), float(position[1])],
            [float(span_axis[2]), float(up_axis[2]), float(forward_axis[2]), float(position[2])],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def _flip_span_mat44(
    matrix: ek.mat44,
) -> ek.mat44:
    rows = matrix.to_list()
    return ek.mat44(
        [
            [-float(rows[0][0]), -float(rows[0][1]), float(rows[0][2]), float(rows[0][3])],
            [-float(rows[1][0]), -float(rows[1][1]), float(rows[1][2]), float(rows[1][3])],
            [-float(rows[2][0]), -float(rows[2][1]), float(rows[2][2]), float(rows[2][3])],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def _sample_source_group(
    name: str,
    slots: tuple[GripperSlot, ...],
    half_range: float,
    half_angle: float,
    *,
    rng: Random,
    parent_world_xform: ek.mat44 | None,
) -> tuple[ek.mat44, ...]:
    if name:
        shared_distance = rng.uniform(-half_range, half_range)
        shared_angle = rng.uniform(-half_angle, half_angle)
        return tuple(
            _eval_sampled_slot_mat44(
                slot,
                distance=shared_distance,
                angle=shared_angle,
                parent_world_xform=parent_world_xform,
            )
            for slot in slots
        )
    sampled: list[ek.mat44] = []
    for slot in slots:
        slot_half_range = 0.5 * slot.up_range
        slot_half_angle = 0.5 * abs(slot.slot_input_angle)
        sampled.append(
            _eval_sampled_slot_mat44(
                slot,
                distance=rng.uniform(-slot_half_range, slot_half_range),
                angle=rng.uniform(-slot_half_angle, slot_half_angle),
                parent_world_xform=parent_world_xform,
            ),
        )
    return tuple(sampled)


@component
class GripperSlotComponent(Component):
    """Component holding an ordered list of GripperSlot records on an Entity root or XformNode."""

    type_id = "lambdasim.gripper_slot"
    allow_multiple = False
    allowed_targets = ("entity", "node")

    def __init__(
        self,
        slots: Sequence[GripperSlot] = (),
    ) -> None:
        """Initialize the component with an optional sequence of GripperSlot values."""
        super().__init__()
        self._slots: list[GripperSlot] = _validate_slot_sequence(slots)

    @property
    def slots(self) -> tuple[GripperSlot, ...]:
        """Return an immutable snapshot tuple of the ordered GripperSlot records."""
        return tuple(self._slots)

    def __len__(self) -> int:
        return len(self._slots)

    def get_slot(
        self,
        index: int,
    ) -> GripperSlot:
        """Return the GripperSlot at a validated non-negative integer index."""
        slot_index = _require_slot_index(index, upper_bound=len(self._slots))
        return self._slots[slot_index]

    def add_slot(
        self,
        slot: GripperSlot,
        *,
        index: int | None = None,
    ) -> GripperSlot:
        """Append or insert a GripperSlot and emit a single change notification."""
        validated = _require_slot(slot)
        if index is None:
            self._slots.append(validated)
        else:
            insert_at = _require_slot_index(
                index,
                upper_bound=len(self._slots),
                allow_end=True,
            )
            self._slots.insert(insert_at, validated)
        self._notify_changed()
        return validated

    def set_slot(
        self,
        index: int,
        slot: GripperSlot,
    ) -> GripperSlot:
        """Replace the GripperSlot at index and emit a single change notification."""
        slot_index = _require_slot_index(index, upper_bound=len(self._slots))
        validated = _require_slot(slot)
        self._slots[slot_index] = validated
        self._notify_changed()
        return validated

    def set_slots(
        self,
        slots: Sequence[GripperSlot],
    ) -> tuple[GripperSlot, ...]:
        """Atomically validate and replace all stored slots with one change notification."""
        self._slots = _validate_slot_sequence(slots)
        self._notify_changed()
        return tuple(self._slots)

    def remove_slot(
        self,
        index: int,
    ) -> GripperSlot:
        """Remove and return the GripperSlot at index with a single change notification."""
        slot_index = _require_slot_index(index, upper_bound=len(self._slots))
        removed = self._slots.pop(slot_index)
        self._notify_changed()
        return removed

    def clear_slots(self) -> None:
        """Remove all stored slots and notify listeners when the list was non-empty."""
        if not self._slots:
            return
        self._slots.clear()
        self._notify_changed()

    def _optional_parent_world_xform(
        self,
        parent_world_xform: ek.mat44 | None,
    ) -> ek.mat44 | None:
        if parent_world_xform is not None:
            return parent_world_xform
        if self.attached:
            return self.resolve_world_xform()
        return None

    def eval_slot_local_xform(
        self,
        index: int,
    ) -> ek.mat44:
        """Evaluate the local rigid transform of the slot at index."""
        return self.get_slot(index).eval_local_xform()

    def eval_slot_world_xform(
        self,
        index: int,
        *,
        parent_world_xform: ek.mat44 | None = None,
    ) -> ek.mat44:
        """Evaluate the rigid world transform of the slot at index."""
        slot = self.get_slot(index)
        parent = self.resolve_world_xform() if parent_world_xform is None else parent_world_xform
        return slot.eval_world_xform(parent_world_xform=parent)

    def eval_slot_world_grasp_frame(
        self,
        index: int,
        *,
        input_angle_factor: float = 0.0,
        parent_world_xform: ek.mat44 | None = None,
    ) -> tuple[ek.vec3, ek.vec3, ek.vec3]:
        """Evaluate the (up, forward, span_axis) unit basis for the slot at index."""
        slot = self.get_slot(index)
        parent = self._optional_parent_world_xform(parent_world_xform)
        return slot.eval_world_grasp_frame(
            input_angle_factor=input_angle_factor,
            parent_world_xform=parent,
        )

    def eval_slot_grasp_position(
        self,
        index: int,
        *,
        up_offset: float = 0.0,
        forward_distance: float = 0.0,
        parent_world_xform: ek.mat44 | None = None,
    ) -> ek.vec3:
        """Evaluate a grasp sample point for the slot at index."""
        slot = self.get_slot(index)
        parent = self._optional_parent_world_xform(parent_world_xform)
        return slot.eval_grasp_position(
            up_offset=up_offset,
            forward_distance=forward_distance,
            parent_world_xform=parent,
        )

    def sample_pose_groups(
        self,
        *,
        count: int = 50,
        seed: int | None = None,
        parent_world_xform: ek.mat44 | None = None,
    ) -> tuple[tuple[ek.mat44, ...], ...]:
        """Sample paired rigid world-space pose groups across all slots in this component.

        Slots are partitioned in first-seen ``GroupName`` order. Non-empty groups share one
        random displacement [m] along ``up_axis`` and approach angle [deg] within the common
        slot intersection; empty-name slots sample independently. Each group alternates a
        positive sample with its 180-degree ``+Z`` partner (reversing ``span`` and ``up`` while
        keeping ``forward`` and position fixed) so every returned matrix stays right-handed
        with columns ``(span, up, forward, position)``.

        Args:
            count: Total number of pose groups to emit (positive integer).
            seed: Optional local random seed for deterministic sampling.
            parent_world_xform: Optional rigid world transform of the owning node [m].
                When ``None``, attached components resolve their world transform and
                unattached components evaluate in slot-local coordinates.

        Returns:
            Tuple of length ``count``, where each entry holds one ``ek.mat44`` per slot
            in the sampled group.

        Raises:
            TypeError: If ``seed`` is neither ``None`` nor an integer.
            ValueError: If ``count <= 0``, the component has no slots, group widths differ,
                or ``parent_world_xform`` is not a rigid transform.
        """
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise TypeError("seed must be an int or None")

        sources = _group_slots_by_name(self._slots)
        parent = self._optional_parent_world_xform(parent_world_xform)
        rng = Random(seed)
        positive_groups: dict[int, tuple[ek.mat44, ...]] = {}
        pose_groups: list[tuple[ek.mat44, ...]] = []
        source_count = len(sources)

        for index in range(count):
            source_index = index % source_count
            if (index // source_count) % 2 == 1:
                pose_groups.append(tuple(_flip_span_mat44(mat) for mat in positive_groups[source_index]))
                continue
            name, slots, half_range, half_angle = sources[source_index]
            group_mats = _sample_source_group(
                name,
                slots,
                half_range,
                half_angle,
                rng=rng,
                parent_world_xform=parent,
            )
            positive_groups[source_index] = group_mats
            pose_groups.append(group_mats)
        return tuple(pose_groups)

    def clone(self) -> GripperSlotComponent:
        """Return an unattached independent copy of this GripperSlotComponent."""
        return GripperSlotComponent(self._slots)

    @classmethod
    def on_deserialization(
        cls,
        payload: Mapping[str, Any],
    ) -> GripperSlotComponent:
        """Deserialize one version-1 USD component record into an unattached GripperSlotComponent."""
        if not isinstance(payload, Mapping):
            raise TypeError("GripperSlotComponent payload must be a dict")
        if set(payload.keys()) != {"version", "data"}:
            raise ValueError("GripperSlotComponent payload must contain exactly 'version' and 'data'")
        version = payload["version"]
        if isinstance(version, bool) or not isinstance(version, int) or version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported GripperSlotComponent schema version: {version!r}")
        data = payload["data"]
        if not isinstance(data, Mapping):
            raise TypeError("GripperSlotComponent payload['data'] must be a dict")
        if set(data.keys()) != {"slots"}:
            raise ValueError("GripperSlotComponent payload['data'] must contain exactly 'slots'")
        raw_slots = data["slots"]
        if not isinstance(raw_slots, list):
            raise TypeError("GripperSlotComponent payload['data']['slots'] must be a list")
        return cls([GripperSlot.from_dict(item) for item in raw_slots])

    def on_serialization(self) -> dict[str, Any]:
        """Serialize all stored slots into one version-1 USD component record."""
        return {
            "version": _SCHEMA_VERSION,
            "data": {
                "slots": [slot.to_dict() for slot in self._slots],
            },
        }
