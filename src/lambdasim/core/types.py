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

"""Describe solver field requirements and step inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SolverFieldSpec:
    """One field a solver requires or publishes in canonical storage."""

    name: str
    """Public name in the producer's field namespace."""
    shape_tail: tuple[int, ...]
    """Element dimensions, excluding the environment or packed element axis."""
    storage_mode: str = "row_slice"
    """Address fields by fixed columns or by packed element spans."""
    dtype: Any = None
    """Required element type, or ``None`` to accept the producer's type."""
    required: bool = True
    """Whether compilation requires the field to be present."""
    role: str = "state"
    """Usage of the field, for example ``state`` or ``control``."""

    def __post_init__(self) -> None:
        if not self.name or self.storage_mode not in ("row_slice", "packed_span"):
            raise ValueError("invalid SolverFieldSpec")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.shape_tail):
            raise ValueError("shape_tail must contain non-negative integers")


@dataclass(frozen=True, slots=True)
class StepContext:
    """Schedule of one Scene step as seen by a solver."""

    dt: float
    """Total simulation time to advance [s]."""
    env_ids: tuple[int, ...]
    """External IDs selected to advance."""
    substep_index: int = 0
    """Zero-based index when the schedule is divided into substeps."""
    substep_count: int = 1
    """Number of subdivisions in the schedule."""
    step_index: int = 1
    """One-based step index since the last full Scene reset."""
    time: float = 0.0
    """Scene timestamp passed to the solver [s]."""
