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

"""Typed IPC collision-body recipes keep UI selections independent of the native problem builder."""

from dataclasses import dataclass
from enum import Enum


class CollisionType(Enum):
    """Identify the input elements used by IPC contact."""

    TRIANGLE = "TRIANGLE_OBJ"
    TETRAHEDRON = "TETRA_OBJ"


class BodyType(Enum):
    """Distinguish integrated IPC bodies from externally driven bodies."""

    DEFORMABLE = "DEFORMABLE"
    KINEMATIC = "KINEMATIC"


@dataclass(frozen=True, slots=True)
class IPCBodyRecipe:
    """Configure the representation and contact response of an IPC body."""

    body_type: BodyType
    """Choose integrated or externally driven motion."""
    collision_type: CollisionType
    """Choose surface triangles or volume tetrahedra for IPC."""
    friction: float
    """Unitless coefficient of friction."""
    stiffness: float
    """Native IPC stiffness parameter for the selected problem recipe."""
