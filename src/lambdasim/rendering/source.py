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

"""Declare the asset views, cameras and lights that a scene can render."""

from __future__ import annotations

from dataclasses import dataclass

from lambdasim.assets.registry import Asset
from lambdasim.core.selection import AssetFilter


@dataclass(frozen=True, slots=True)
class RenderSource:
    """Select the visible parts of an imported asset for scene compilation."""

    path: str
    """Logical entity name of the visual mount in the scene."""
    asset: Asset
    """Source geometry and materials."""
    filter: AssetFilter | None = None
    """Optional USD source path filter; ``None`` selects visual views and auto-excludes colliders."""
    visual_role: str = "visual"
    """Role used to identify display views."""
    cameras: tuple[str, ...] = ()
    """Declared source camera paths."""
    lights: tuple[str, ...] = ()
    """Declared source light paths."""

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("render source path must be a non-empty string")
        if not isinstance(self.asset, Asset):
            raise TypeError("asset must be an Asset")


@dataclass(frozen=True, slots=True)
class UVConventionSpec:
    """Texture coordinate origin expected by an offline consumer."""

    origin: str = "upper_left"
    """Image corner corresponding to the UV origin."""


@dataclass(frozen=True, slots=True)
class CameraSpec:
    """Named camera whose pose can depend on the external ENV index."""

    name: str
    """Scene-local camera name."""
    pose: object
    """Camera value or callable from ENV ID to a camera value."""
    width: int = 640
    """Declared sensor width [px]."""
    height: int = 480
    """Declared sensor height [px]."""
    uv: UVConventionSpec = UVConventionSpec()
    """Texture-coordinate convention declared for the consumer."""
    follow_entity: str | None = None
    """Optional path of the entity associated with this camera."""

    def for_env(self, env_id):
        """Resolve a fixed or environment-dependent camera declaration."""
        return self.pose(env_id) if callable(self.pose) else self.pose


@dataclass(frozen=True, slots=True)
class HeadlessSensorSet:
    """Keep the ordered camera declarations used by headless capture."""

    cameras: tuple[CameraSpec, ...]
    """Camera declarations in sensor output order."""

    def for_env(self, env_id):
        """Resolve cameras for one environment in registration order."""
        return tuple(spec.for_env(env_id) for spec in self.cameras)


__all__ = ["CameraSpec", "HeadlessSensorSet", "RenderSource", "UVConventionSpec"]
