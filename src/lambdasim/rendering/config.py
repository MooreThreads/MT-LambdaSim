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

"""Configure image quality, lighting and temporal accumulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Set image quality and temporal history for camera captures across render backends."""

    width: int = 640
    """Output image width [px]."""
    height: int = 480
    """Output image height [px]."""
    spp: int = 16
    """Samples per pixel; larger counts reduce noise at higher render cost."""
    enable_path_tracing: bool = True
    """Enable the path-tracing integrator."""
    enable_denoising: bool = True
    """Enable the denoiser to reduce sampling noise."""
    enable_oidn_denoising: bool = False
    """Denoise spatially with OIDN. Disable both ReLAX and TAA when using this option."""
    enable_taa: bool = True
    """Accumulate samples across frames from the same camera."""
    warmup_frames: int = 5
    """Frames rendered per view to initialize temporal history before delivery."""
    domelight: bool = True
    """Use environment illumination in the renderer."""
    enable_depth: bool = False
    """Allocate and render the depth output channel alongside RGB color."""
    enable_segmentation: bool = False
    """Allocate and render the segmentation ID output channel alongside RGB color."""
    max_bounce: int = 12
    """Maximum total path bounces for wavefront path-tracing backends."""
    seed: int = 0
    """Deterministic RNG seed for stochastic path-tracing backends."""
    pixel_filter: str = "blackman_harris"
    """Pixel reconstruction filter for wavefront path-tracing backends."""

    max_volume_bounces: int | None = None
    """Optional volume continuation limit; zero keeps first-event lighting only."""

    def __post_init__(self) -> None:
        if self.max_volume_bounces is not None and (
            type(self.max_volume_bounces) is not int or self.max_volume_bounces < 0
        ):
            raise ValueError("max_volume_bounces must be a non-negative integer or None")
        if self.width <= 0 or self.height <= 0 or self.spp <= 0:
            raise ValueError("render dimensions and spp must be positive")
        if self.warmup_frames < 0:
            raise ValueError("warmup_frames must be non-negative")
        if self.max_bounce < 0:
            raise ValueError("max_bounce must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.pixel_filter not in ("box", "blackman_harris"):
            raise ValueError(f"unsupported pixel_filter: {self.pixel_filter!r}")

    def to_ektro(self):
        """Create lambdarenderer settings for requested outputs."""
        from lambdasim.rendering.backend import EktroRenderBackend

        return EktroRenderBackend.map_config(self)


__all__ = ["RenderConfig"]
