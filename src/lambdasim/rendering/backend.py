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

"""Pluggable rendering backends decoupled from Scene and SimData ownership."""

from __future__ import annotations

import importlib

import numpy as np
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

import ektro as ek

from lambdasim.rendering.config import RenderConfig
from lambdasim.profiling import profile_phase
from lambdasim.rendering.foam import FoamMaterial
from lambdasim.rendering.types import RenderGeometry, RenderScene

__all__ = [
    "EktroRenderBackend",
    "LambdaRenderBackend",
    "RenderBackend",
    "create_render_backend",
    "list_render_backends",
    "register_render_backend",
]


@runtime_checkable
class RenderBackend(Protocol):
    """Minimal rendering engine contract consuming only RenderScene and RenderConfig."""

    def prepare(
        self,
        scene: RenderScene,
        *,
        config: RenderConfig,
        device: str,
    ) -> None:
        """Bind a RenderScene, render settings, and target compute device."""

    def set_config(self, config: RenderConfig) -> None:
        """Update render quality settings without rebuilding the scene geometry."""

    def render(
        self,
        *,
        camera_index: int,
        scene_changed: bool,
    ) -> dict[str, Any]:
        """Synchronize scene changes when requested and render one camera view."""

    def close(self) -> None:
        """Release all backend-owned GPU and renderer contexts."""


def _ektro_scene_view(scene: RenderScene) -> RenderScene:
    """Adapt LambdaSim scene values to the Ektro renderer protocol."""
    adapted_materials = []
    material_changed = False
    for material in scene.materials:
        opacity = material.opacity
        if isinstance(opacity, ek.EkArray):
            values = np.asarray(opacity.numpy())
            if values.size == 0 or not np.all(values == values.reshape(-1)[0]):
                raise NotImplementedError("Ektro renderer does not support non-constant opacity textures")
            opacity = float(values.reshape(-1)[0])
            if opacity > 1.0:
                opacity /= 255.0
            adapted_materials.append(replace(material, opacity=opacity))
            material_changed = True
        else:
            adapted_materials.append(material)
    adapted_geoms: list[RenderGeometry] = []
    geom_changed = False
    for geom in scene.base_geoms:
        if type(geom.geo_flag) is bool:
            adapted_geoms.append(geom)
        else:
            adapted_geoms.append(replace(geom, geo_flag=bool(geom.geo_flag)))
            geom_changed = True
    updates: dict[str, Any] = {}
    if geom_changed:
        updates["base_geoms"] = adapted_geoms
    if material_changed:
        updates["materials"] = adapted_materials
    # Ektro renders one environment per call from the synced geometry scratch buffers and
    # validates packed per-environment arrays as single-environment. Drop unused packed fields.
    for field_name in ("rigid_transforms", "soft_positions", "soft_normals"):
        if getattr(scene, field_name, None) is not None:
            updates[field_name] = None
    if not updates:
        return scene
    return replace(scene, **updates)


class EktroRenderBackend:
    """Thin adapter around the lambdarenderer Ektro wavefront renderer (``lambdarenderer.Renderer``)."""

    @property
    def requires_temporal_warmup(self) -> bool:
        """Return whether temporal denoising or TAA warmup frames are enabled."""
        return self._config is not None and (self._config.enable_denoising or self._config.enable_taa)

    def __init__(
        self,
        *,
        debug: bool = False,
        return_device_arrays: bool = False,
    ) -> None:
        """Create an uninitialized lambdarenderer backend.

        Args:
            debug: Enable Ektro renderer kernel diagnostics and finite-value checks.
            return_device_arrays: When ``True``, return GPU ``EkArray`` outputs directly instead
                of copying them to host NumPy arrays.
        """
        if type(debug) is not bool:
            raise TypeError("debug must be a bool")
        if type(return_device_arrays) is not bool:
            raise TypeError("return_device_arrays must be a bool")
        self._debug = debug
        self._return_device_arrays = return_device_arrays
        self._renderer: Any | None = None
        self._scene: RenderScene | None = None
        self._config: RenderConfig | None = None
        self._device: str = "musa:0"

    @staticmethod
    def _import_module() -> Any:
        """Import the optional ``lambdarenderer`` package on demand."""
        try:
            return importlib.import_module("lambdarenderer")
        except ImportError as exc:
            raise ImportError(
                "EktroRenderBackend requires the 'lambdarenderer' package (lambdarenderer-ektro); "
                "install project dependencies with 'uv sync'"
            ) from exc

    def prepare(
        self,
        scene: RenderScene,
        *,
        config: RenderConfig,
        device: str,
    ) -> None:
        """Initialize the Ektro wavefront renderer for one compiled RenderScene."""
        self._validate_materials(scene)
        ek_config = self.map_config(config)
        module = self._import_module()
        self.close()
        device = str(device)
        ek.synchronize(device)
        self._renderer = module.Renderer(_ektro_scene_view(scene), config=ek_config, device=device, debug=self._debug)
        self._scene = scene
        self._config = config
        self._device = device

    @classmethod
    def map_config(cls, config: RenderConfig):
        """Translate settings supported by the Ektro wavefront renderer."""
        if config.max_volume_bounces is not None:
            raise NotImplementedError("max_volume_bounces is not supported by the lambdarenderer backend")
        module = cls._import_module()
        output = module.RenderOutput.COLOR
        if config.enable_depth:
            output |= module.RenderOutput.DEPTH
        if config.enable_segmentation:
            output |= module.RenderOutput.SEGMENTATION
        return module.RenderConfig(
            width=config.width,
            height=config.height,
            spp=config.spp,
            seed=config.seed,
            max_bounce=config.max_bounce,
            pixel_filter=config.pixel_filter,
            output_mask=output,
            enable_denoising=bool(config.enable_denoising),
            enable_taa=bool(config.enable_taa),
            enable_oidn_denoising=bool(config.enable_oidn_denoising),
            native_light_transport=True,
        )

    @staticmethod
    def _validate_materials(scene: RenderScene) -> None:
        if any(isinstance(mat, FoamMaterial) for mat in scene.materials):
            raise NotImplementedError("FoamMaterial is not supported by the lambdarenderer backend")

    def set_config(self, config: RenderConfig) -> None:
        """Apply updated RenderConfig options to the active Ektro renderer."""
        if self._renderer is None:
            raise RuntimeError("EktroRenderBackend is not prepared")
        self._renderer.set_render_config(self.map_config(config))
        self._config = config

    def update_scene(
        self,
        scene: RenderScene | None = None,
        *,
        light_indices: Sequence[int] | None = None,
    ) -> None:
        """Submit modified transforms, soft vertices, cameras, or lights to the Ektro renderer."""
        del light_indices
        if self._renderer is None:
            raise RuntimeError("EktroRenderBackend is not prepared")
        target = self._scene if scene is None else scene
        self._validate_materials(target)
        ek.synchronize(self._device)
        self._renderer.update_scene(_ektro_scene_view(target))
        self._scene = target

    def reset_accumulation(self, camera_index: int | None = None) -> None:
        """Clear accumulated progressive samples for one or all cameras."""
        if self._renderer is None:
            raise RuntimeError("EktroRenderBackend is not prepared")
        self._renderer.reset_accumulation(camera_index)

    def render(
        self,
        *,
        camera_index: int,
        scene_changed: bool,
    ) -> dict[str, Any]:
        """Render the selected camera index and normalize outputs into the standard dict."""
        if self._renderer is None or self._scene is None:
            raise RuntimeError("EktroRenderBackend is not prepared")
        if scene_changed:
            self.update_scene(self._scene)
        self._renderer.set_camera_index(int(camera_index))
        result = self._renderer.render()
        outputs: dict[str, Any] = {}
        if result.display_rgb is not None:
            outputs["color"] = result.display_rgb if self._return_device_arrays else result.display_rgb.to_numpy()
        if result.linear_rgb is not None:
            outputs["linear_color"] = result.linear_rgb if self._return_device_arrays else result.linear_rgb.to_numpy()
        if result.depth is not None:
            outputs["depth"] = result.depth if self._return_device_arrays else result.depth.to_numpy()
        if result.segmentation is not None:
            outputs["segmentation"] = (
                result.segmentation if self._return_device_arrays else result.segmentation.to_numpy()
            )
        outputs["sample_count"] = int(result.sample_count)
        return outputs

    def close(self) -> None:
        """Release Ektro renderer buffers and scene references."""
        if self._renderer is not None:
            renderer = self._renderer
            self._renderer = None
            renderer.close()
        self._scene = None
        self._config = None


LambdaRenderBackend = EktroRenderBackend


_BACKEND_FACTORIES: dict[str, Callable[[], Any]] = {
    "ektro": EktroRenderBackend,
}


def register_render_backend(
    name: str,
    factory: Callable[[], Any],
) -> None:
    """Register a named RenderBackend factory for string-based selection."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("backend name must be a non-empty string")
    if not callable(factory):
        raise TypeError("backend factory must be callable")
    _BACKEND_FACTORIES[name.strip().lower()] = factory


def list_render_backends() -> tuple[str, ...]:
    """Return the registered render backend names."""
    return tuple(_BACKEND_FACTORIES)


def create_render_backend(
    backend: str | Callable[[], Any] = "ektro",
) -> Any:
    """Resolve a backend name or factory into a fresh RenderBackend instance."""
    if isinstance(backend, str):
        key = backend.strip().lower()
        if key not in _BACKEND_FACTORIES:
            available = ", ".join(sorted(_BACKEND_FACTORIES))
            raise ValueError(f"unknown render backend {backend!r}; expected one of: {available}")
        return _BACKEND_FACTORIES[key]()
    if callable(backend):
        return backend()
    raise TypeError(f"backend must be a backend name or factory, got {type(backend).__name__}")
