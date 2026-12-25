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

"""Map logical entity fields to solver-owned device storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class FieldBinding:
    """Non-owning address descriptor locating one entity's field inside solver-owned storage.

    ``FieldBinding`` unifies multi-environment field addressing across rigid, deformable,
    particle fluid, and grid solvers using two storage modes:
        - ``"row_slice"``: fixed-width columns per environment row (for example rigid ``qpos``,
          ``ctrl``, and ``body_q``), where ``offsets`` selects this entity's columns along axis 1.
        - ``"packed_span"``: variable-capacity contiguous spans for mesh vertices or particles
          (for example XPBD, IPC, DFSPH, and MPM).
    """

    name: str
    """Public field name, such as ``qpos`` or ``positions``."""
    storage_key: tuple[str, ...]
    """Key that identifies the underlying buffer and its owner."""
    mode: StorageMode
    """Fixed columns per environment or packed spans for variable-size data."""
    offsets: Any
    """Ordered column indices or packed starts; ``None`` selects the whole row."""
    counts: Any
    """Number of columns or elements covered by the binding."""
    shape_tail: tuple[int, ...]
    """Shape of a single row; the empty tuple represents a scalar."""
    dtype: Any
    """Element type of the backing array."""
    device: str
    """Device where the backing array lives."""
    owner: str
    """Name of the solver that owns the storage."""
    generation: int
    """Version of the storage layout that makes this binding valid."""

    def __post_init__(self) -> None:
        if not self.name or not self.storage_key or not self.owner:
            raise ValueError("FieldBinding name, storage_key and owner are required")
        if self.mode not in ("row_slice", "packed_span"):
            raise ValueError(f"unsupported field binding mode: {self.mode!r}")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.shape_tail):
            raise ValueError("shape_tail must contain non-negative integers")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")


StorageMode = Literal["row_slice", "packed_span"]
