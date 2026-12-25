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

"""Group environments that share a compiled physics batch."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PhysicsGroup:
    """Batch of environments sharing one compiled physics group.

    Records the group identifier, assigned external environment IDs, and compiled static
    rigid compositions referenced by rendering and scene diagnostics.
    """

    group_id: str
    """Unique identifier of the group within the owning ``Scene``."""
    env_ids: tuple[int, ...]
    """External ``Scene`` environment IDs assigned to this group in row order."""
    compositions: tuple = ()
    """Compiled static description per group row, deduplicated across identical asset sets."""

    def __post_init__(self) -> None:
        if not self.group_id or not self.env_ids:
            raise ValueError("PhysicsGroup requires group_id and at least one ENV")
        if len(set(self.env_ids)) != len(self.env_ids):
            raise ValueError("PhysicsGroup env_ids must be unique")
