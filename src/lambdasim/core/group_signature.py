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

"""Identify the state and storage a captured operation depends on."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CaptureSignature:
    """Record the identities needed to reuse a device capture safely."""

    group: str
    """Physics or render group using the capture."""
    topology_generation: int
    """Generation of the compiled layout."""
    state_epoch: int
    """Revision of the state observed by the operation."""
    buffers: tuple
    """Buffer addresses, devices, element types, shapes and strides."""
    cameras: tuple
    """Camera identities when the capture is a render operation."""
    options: object
    """Configuration values that affect the captured work."""
    light_revision: int = 0
    """Revision counter of scene light declarations."""


@dataclass(frozen=True, slots=True)
class RenderKey:
    """A renderer is shareable only by identical meshes, runtime layout, camera set and options."""

    assets: tuple
    """Source asset keys in composition order."""
    render_mesh_paths: tuple
    """Selected RenderMesh paths in composition order."""
    buffers: tuple
    """Identity and layout of live transform buffers."""
    cameras: tuple
    """Ordered camera names for each environment."""
    options: object
    """Hashable quality and temporal rendering configuration."""
    generation: int

    """Generation of the backing simulation layout."""
