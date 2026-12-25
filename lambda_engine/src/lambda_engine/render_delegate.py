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

"""Viewport ray-tracing render delegate bridging lambda_engine to lambdasim."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ektro as ek
from PySide6.QtGui import QImage, QPixmap

from lambdasim.rendering import Camera, InteractiveRenderSync, RenderConfig
from lambdasim.scene.scene import Scene

from .ui.viewport_renderer import (
    Mat44Tuple,
    ViewportCamera,
    ViewportColorFrame,
    ViewportRenderRequest,
)

_PIXEL_FILTERS = frozenset(("box", "blackman_harris"))


def _validate_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool")
    return value


def _validate_backend(value: object) -> str | Callable[[], Any]:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("backend must be a non-empty string or callable factory")
        return value
    if callable(value):
        return value
    raise TypeError("backend must be a backend name or callable factory")


def _validate_pixel_filter(value: object) -> str:
    if not isinstance(value, str) or value not in _PIXEL_FILTERS:
        raise ValueError(f"unsupported pixel_filter: {value!r}")
    return value


def _to_render_camera(camera: ViewportCamera) -> Camera:
    """Convert ViewportCamera into an orthonormal-up render Camera matching Qt lookAt()."""
    pos = ek.vec3(*camera.position)
    target = ek.vec3(*camera.target)
    raw_up = ek.vec3(*camera.up)
    forward = ek.math.normalize(target - pos)
    right = ek.math.normalize(ek.math.cross(forward, raw_up))
    ortho_up = ek.math.normalize(ek.math.cross(right, forward))
    return Camera(
        pos=camera.position,
        lookat=camera.target,
        up=(float(ortho_up[0]), float(ortho_up[1]), float(ortho_up[2])),
        vfov=camera.fov_y_degrees,
        near=camera.near,
        far=camera.far,
    )


def _mat44_to_transform(value: Mat44Tuple) -> ek.transform:
    """Convert a row-major rigid 4x4 matrix tuple into an Ektro transform."""
    rotation = ek.mat33(
        [
            [value[0], value[1], value[2]],
            [value[4], value[5], value[6]],
            [value[8], value[9], value[10]],
        ]
    )
    return ek.transform(
        ek.vec3(value[3], value[7], value[11]),
        ek.math.quat_from_matrix(rotation),
    )


def _image_from_array(color: Any, *, width: int, height: int) -> QImage:
    """Copy an HxWx3 or HxWx4 uint8 buffer-protocol array into an owned QImage."""
    shape = getattr(color, "shape", None)
    if shape is None:
        raise TypeError("render color must be QImage, QPixmap, to_qimage(), or an HxWx3/HxWx4 uint8 array")
    dims = tuple(int(value) for value in shape)
    if len(dims) != 3 or dims[:2] != (height, width) or dims[2] not in (3, 4):
        raise ValueError(f"render color must have shape ({height}, {width}, 3) or ({height}, {width}, 4); got {dims}")

    dtype = getattr(color, "dtype", None)
    dtype_name = getattr(dtype, "name", str(dtype))
    if dtype_name != "uint8":
        raise TypeError(f"render color must use uint8 samples, got {dtype_name!r}")

    tobytes = getattr(color, "tobytes", None)
    if not callable(tobytes):
        raise TypeError("render color array must provide tobytes()")
    try:
        raw = tobytes(order="C")
    except TypeError:
        raw = tobytes()

    image_format = QImage.Format.Format_RGB888 if dims[2] == 3 else QImage.Format.Format_RGBA8888
    image = QImage(raw, width, height, width * dims[2], image_format)
    if image.isNull():
        raise ValueError("failed to construct QImage from render color")
    return image.copy()


def _to_qt_color(color: Any, resolution: tuple[int, int]) -> QImage | QPixmap:
    """Normalize backend color output to an owned QImage or QPixmap matching resolution."""
    width, height = resolution
    if isinstance(color, (QImage, QPixmap)):
        if color.width() != width or color.height() != height:
            raise ValueError(f"Qt color dimensions do not match request resolution {(width, height)}")
        return color
    to_qimage = getattr(color, "to_qimage", None)
    if callable(to_qimage):
        image = to_qimage()
        if not isinstance(image, QImage):
            raise TypeError("color.to_qimage() must return QImage")
        if image.width() != width or image.height() != height:
            raise ValueError(f"Qt color dimensions do not match request resolution {(width, height)}")
        return image
    return _image_from_array(color, width=width, height=height)


class LambdaRenderViewportDelegate:
    """Viewport render callback bridging lambda_engine to lambdasim.InteractiveRenderSync."""

    def __init__(
        self,
        *,
        device: str = "vulkan:0",
        backend: str | Callable[[], Any] = "ektro",
        env_index: int = 0,
        spp: int = 4,
        max_bounce: int = 4,
        enable_denoising: bool = False,
        enable_taa: bool = False,
        domelight: bool = True,
        pixel_filter: str = "blackman_harris",
    ) -> None:
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        self._device = device
        self._backend: str | Callable[[], Any] = _validate_backend(backend)
        self._env_index = _validate_non_negative_int(env_index, name="env_index")
        self._spp = _validate_positive_int(spp, name="spp")
        self._max_bounce = _validate_non_negative_int(max_bounce, name="max_bounce")
        self._enable_denoising = _validate_bool(enable_denoising, name="enable_denoising")
        self._enable_taa = _validate_bool(enable_taa, name="enable_taa")
        self._domelight = _validate_bool(domelight, name="domelight")
        self._pixel_filter = _validate_pixel_filter(pixel_filter)

        self._sync: InteractiveRenderSync | None = None
        self._scene: Scene | None = None
        self._built_finalized: bool | None = None
        self._scene_revision: int | None = None
        self._display_purposes: tuple[str, ...] | None = None
        self._resolution: tuple[int, int] | None = None
        self._applied_preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = ()
        self._last_render_camera: Camera | None = None
        self._config_dirty = False
        self._closed = False
        self._build_count = 0
        self._render_count = 0

    @property
    def device(self) -> str:
        """Return the explicit target device bound to this delegate."""
        return self._device

    @property
    def backend(self) -> str | Callable[[], Any]:
        """Return the active render backend selector or factory."""
        return self._backend

    @property
    def closed(self) -> bool:
        """Return whether this delegate has been closed."""
        return self._closed

    def set_backend(self, backend: str | Callable[[], Any]) -> None:
        """Hot-switch render backend ('ektro' <-> 'native') on active InteractiveRenderSync."""
        self._require_open()
        validated = _validate_backend(backend)
        self._backend = validated
        if self._sync is not None:
            self._sync.set_backend(validated)

    def set_quality(
        self,
        *,
        spp: int | None = None,
        max_bounce: int | None = None,
        enable_denoising: bool | None = None,
        enable_taa: bool | None = None,
        domelight: bool | None = None,
        pixel_filter: str | None = None,
    ) -> None:
        """Update render quality parameters in place without rebuilding scene geometry."""
        self._require_open()
        if spp is not None:
            self._spp = _validate_positive_int(spp, name="spp")
        if max_bounce is not None:
            self._max_bounce = _validate_non_negative_int(max_bounce, name="max_bounce")
        if enable_denoising is not None:
            self._enable_denoising = _validate_bool(enable_denoising, name="enable_denoising")
        if enable_taa is not None:
            self._enable_taa = _validate_bool(enable_taa, name="enable_taa")
        if domelight is not None:
            self._domelight = _validate_bool(domelight, name="domelight")
        if pixel_filter is not None:
            self._pixel_filter = _validate_pixel_filter(pixel_filter)
        self._config_dirty = True
        if self._sync is not None and self._resolution is not None:
            self._sync.set_config(self._build_render_config(self._resolution))
            self._config_dirty = False

    def render_diagnostics(self) -> dict[str, object]:
        """Return structured diagnostics consumed by SceneViewport.render_diagnostics()."""
        return {
            "device": self._device,
            "backend": self._backend if isinstance(self._backend, str) else type(self._backend).__name__,
            "env_index": self._env_index,
            "resolution": self._resolution,
            "spp": self._spp,
            "max_bounce": self._max_bounce,
            "enable_denoising": self._enable_denoising,
            "enable_taa": self._enable_taa,
            "build_count": self._build_count,
            "render_count": self._render_count,
            "closed": self._closed,
        }

    def __call__(self, request: ViewportRenderRequest) -> ViewportColorFrame:
        """Execute one viewport color-render request and return an sRGB QImage frame."""
        self._require_open()
        if not isinstance(request, ViewportRenderRequest):
            raise TypeError("request must be ViewportRenderRequest")
        if not isinstance(request.scene, Scene):
            raise TypeError("request.scene must be a lambdasim Scene")

        render_camera = _to_render_camera(request.camera)
        if self._needs_rebuild(request):
            self._rebuild(request, render_camera)
        else:
            self._sync_incremental(request, render_camera)

        assert self._sync is not None
        outputs = self._sync.render()
        self._render_count += 1
        width, height = request.resolution
        image = _to_qt_color(outputs["color"], request.resolution)
        return ViewportColorFrame(color=image, width=width, height=height, color_space="srgb")

    def close(self) -> None:
        """Idempotently release InteractiveRenderSync and underlying GPU resources."""
        if self._closed:
            return
        sync = self._sync
        self._sync = None
        self._scene = None
        self._built_finalized = None
        self._scene_revision = None
        self._display_purposes = None
        self._resolution = None
        self._applied_preview_xforms = ()
        self._last_render_camera = None
        self._config_dirty = False
        self._closed = True
        if sync is not None:
            sync.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LambdaRenderViewportDelegate is closed")

    def _build_render_config(self, resolution: tuple[int, int]) -> RenderConfig:
        width, height = resolution
        return RenderConfig(
            width=width,
            height=height,
            spp=self._spp,
            max_bounce=self._max_bounce,
            enable_denoising=self._enable_denoising,
            enable_taa=self._enable_taa,
            domelight=self._domelight,
            pixel_filter=self._pixel_filter,
            warmup_frames=0,
        )

    def _needs_rebuild(self, request: ViewportRenderRequest) -> bool:
        if self._sync is None or self._scene is not request.scene:
            return True
        if bool(request.scene.finalized) != self._built_finalized:
            return True
        if request.display_purposes != self._display_purposes:
            return True
        return request.scene_revision != self._scene_revision and request.scene_change_kind == "structure"

    def _rebuild(self, request: ViewportRenderRequest, render_camera: Camera) -> None:
        config = self._build_render_config(request.resolution)
        if (
            self._sync is None
            or self._scene is not request.scene
            or (self._built_finalized and not request.scene.finalized)
        ):
            if self._sync is not None:
                self._sync.close()
            self._sync = InteractiveRenderSync(
                scene=request.scene,
                device=self._device,
                config=config,
                env_index=self._env_index,
                backend=self._backend,
            )
            self._scene = request.scene
        else:
            self._sync.config = config

        self._sync.build(
            env_index=self._env_index,
            display_purposes=request.display_purposes,
            camera=render_camera,
            prepare_backend=True,
        )
        self._build_count += 1
        self._built_finalized = bool(request.scene.finalized)
        self._scene_revision = request.scene_revision
        self._display_purposes = request.display_purposes
        self._resolution = request.resolution
        self._config_dirty = False
        self._last_render_camera = render_camera
        self._applied_preview_xforms = ()
        self._apply_previews_if_changed(request.preview_xforms)

    def _sync_incremental(self, request: ViewportRenderRequest, render_camera: Camera) -> None:
        assert self._sync is not None
        if request.resolution != self._resolution or self._config_dirty:
            self._sync.set_config(self._build_render_config(request.resolution))
            self._resolution = request.resolution
            self._config_dirty = False

        if request.scene_revision != self._scene_revision:
            if not self._dispatch_revision_change(request):
                self._rebuild(request, render_camera)
                return
            self._scene_revision = request.scene_revision

        self._apply_previews_if_changed(request.preview_xforms)
        if render_camera != self._last_render_camera:
            self._sync.set_camera(render_camera)
            self._last_render_camera = render_camera

    def _dispatch_revision_change(self, request: ViewportRenderRequest) -> bool:
        assert self._sync is not None
        if request.scene_change_kind == "transform":
            self._sync.sync_transforms(env_index=self._env_index)
            self._applied_preview_xforms = ()
            if not request.scene.finalized and getattr(self._sync, "transform_sync_needs_rebuild", False):
                return False
            return True
        if request.scene_change_kind == "material":
            self._sync.sync_materials()
            return True
        if request.scene_change_kind == "light":
            self._sync.sync_lights()
            return True
        if request.scene_change_kind == "soft_geometry":
            self._sync.sync_soft_geometry(env_index=self._env_index)
        return True

    def _apply_previews_if_changed(self, preview_xforms: tuple[tuple[str, Mat44Tuple], ...]) -> None:
        if preview_xforms == self._applied_preview_xforms:
            return
        assert self._sync is not None
        previews = tuple((name, _mat44_to_transform(delta)) for name, delta in preview_xforms)
        self._sync.sync_transform_previews(previews)
        self._applied_preview_xforms = preview_xforms


__all__ = ["LambdaRenderViewportDelegate"]
