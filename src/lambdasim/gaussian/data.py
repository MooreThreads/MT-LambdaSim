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

"""Immutable Columnar-SOA data containers and display settings for 3D Gaussian Splatting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Iterator, Literal

import ektro as ek
import numpy as np

GaussianDisplayMode = Literal["splat", "point"]
CoordinateConvention = Literal["none", "opencv_to_zup", "yup_to_zup"]

GAUSSIAN_COLUMNS: tuple[str, ...] = (
    "positions",
    "scales",
    "rotations",
    "opacities",
    "sh_dc",
    "sh_rest",
)
_GAUSSIAN_COLUMN_SET = frozenset(GAUSSIAN_COLUMNS)
_VALID_SH_DEGREES = (0, 1, 2, 3)
_SH_REST_COUNT_BY_DEGREE = {0: 0, 1: 3, 2: 8, 3: 15}
_SH_DEGREE_BY_REST_COUNT = {0: 0, 3: 1, 8: 2, 15: 3}
_VALID_DISPLAY_MODES = frozenset({"splat", "point"})
_VALID_COORDINATE_CONVENTIONS = frozenset({"none", "opencv_to_zup", "yup_to_zup"})


def sh_rest_count_for_degree(sh_degree: int) -> int:
    """Return the number of higher-order SH basis terms per color channel for ``sh_degree``."""
    if isinstance(sh_degree, bool) or not isinstance(sh_degree, int) or sh_degree not in _SH_REST_COUNT_BY_DEGREE:
        raise ValueError(f"sh_degree must be one of {_VALID_SH_DEGREES}, got {sh_degree!r}")
    return _SH_REST_COUNT_BY_DEGREE[sh_degree]


def coordinate_convention_mat44(convention: CoordinateConvention = "none") -> ek.mat44:
    """Return a proper SO(3) rigid alignment transform from source convention to LambdaSim Z-up."""
    if convention not in _VALID_COORDINATE_CONVENTIONS:
        raise ValueError(
            f"unsupported coordinate_convention {convention!r}; "
            f"expected one of {sorted(_VALID_COORDINATE_CONVENTIONS)}"
        )
    if convention == "none":
        return ek.math.identity(ek.mat44)
    if convention == "opencv_to_zup":
        # OpenCV RDF (+X right, +Y down, +Z forward) -> LambdaSim (+X right, +Y forward, +Z up)
        return ek.mat44(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    # Y-up RUB (+X right, +Y up, -Z forward) -> LambdaSim (+X right, +Y forward, +Z up)
    return ek.mat44(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def compute_gaussian_aabbs(positions: np.ndarray) -> tuple[ek.AABB, ek.AABB]:
    """Compute exact center ``local_aabb`` and robust p1-p99 ``core_aabb`` from ``(N, 3)`` positions."""
    pts = np.asarray(positions, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"positions must be a non-empty (N, 3) array, got shape {pts.shape}")
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    local_aabb = ek.AABB(
        min=ek.vec3(float(lo[0]), float(lo[1]), float(lo[2])),
        max=ek.vec3(float(hi[0]), float(hi[1]), float(hi[2])),
    )
    if pts.shape[0] < 32:
        return local_aabb, local_aabb
    p_lo, p_hi = np.percentile(pts, (1.0, 99.0), axis=0)
    if np.all(np.isfinite(p_lo)) and np.all(np.isfinite(p_hi)) and np.all(p_hi >= p_lo):
        core_aabb = ek.AABB(
            min=ek.vec3(float(p_lo[0]), float(p_lo[1]), float(p_lo[2])),
            max=ek.vec3(float(p_hi[0]), float(p_hi[1]), float(p_hi[2])),
        )
        return local_aabb, core_aabb
    return local_aabb, local_aabb


def _check_ek_column(
    arr: Any,
    *,
    name: str,
    expected_dtype: Any,
    expected_shape: tuple[int, ...],
    expected_device: str,
) -> None:
    if not isinstance(arr, ek.EkArray):
        raise TypeError(f"GaussianSplatData.{name} must be an ek.EkArray, got {type(arr).__name__}")
    if arr.dtype != expected_dtype:
        raise TypeError(f"GaussianSplatData.{name} must have dtype {expected_dtype}, got {arr.dtype}")
    if tuple(int(dim) for dim in arr.shape) != expected_shape:
        raise ValueError(
            f"GaussianSplatData.{name} must have shape {expected_shape}, got {tuple(int(d) for d in arr.shape)}"
        )
    if str(arr.device) != expected_device:
        raise ValueError(
            f"GaussianSplatData.{name} resides on device {str(arr.device)!r}, expected {expected_device!r}"
        )


@dataclass(frozen=True, slots=True)
class GaussianDisplayConfig:
    """Viewport display overrides for a ``ParticleEntity`` rendered in ``gaussian`` mode."""

    display_mode: GaussianDisplayMode = "splat"
    """Render mode in OpenGL viewport: ``"splat"`` (2D EWA gaussians) or ``"point"`` (debug point cloud)."""
    sh_degree: int | None = None
    """Optional upper bound on evaluated SH degree (``0..3``); ``None`` uses the asset's full degree."""
    scale_modifier: float = 1.0
    """Positive runtime multiplier applied to splat scales."""
    opacity_modifier: float = 1.0
    """Non-negative runtime multiplier applied to splat opacities."""

    def __post_init__(self) -> None:
        if self.display_mode not in _VALID_DISPLAY_MODES:
            raise ValueError(f"unsupported gaussian display_mode: {self.display_mode!r}")
        if self.sh_degree is not None:
            if (
                isinstance(self.sh_degree, bool)
                or not isinstance(self.sh_degree, int)
                or self.sh_degree not in _VALID_SH_DEGREES
            ):
                raise ValueError(f"sh_degree must be None or one of {_VALID_SH_DEGREES}, got {self.sh_degree!r}")
        if isinstance(self.scale_modifier, bool) or not isinstance(self.scale_modifier, (int, float)):
            raise TypeError("scale_modifier must be a real scalar")
        scale_mod = float(self.scale_modifier)
        if not math.isfinite(scale_mod) or scale_mod <= 0.0:
            raise ValueError("scale_modifier must be positive and finite")
        if isinstance(self.opacity_modifier, bool) or not isinstance(self.opacity_modifier, (int, float)):
            raise TypeError("opacity_modifier must be a real scalar")
        opacity_mod = float(self.opacity_modifier)
        if not math.isfinite(opacity_mod) or opacity_mod < 0.0:
            raise ValueError("opacity_modifier must be non-negative and finite")
        object.__setattr__(self, "scale_modifier", scale_mod)
        object.__setattr__(self, "opacity_modifier", opacity_mod)


@dataclass(frozen=True, slots=True)
class GaussianSplatData:
    """Immutable Columnar-SOA container for 3D Gaussian Splatting assets in canonical activated space.

    Conventions:
        - ``positions``: local coordinates ``(x, y, z)`` in meters (``ek.vec3f``).
        - ``scales``: activated positive standard deviations ``exp(scale_raw)`` in meters (``ek.vec3f``).
        - ``rotations``: unit quaternions in **XYZW** order (``ek.quatf``), matching LambdaSim/Ektro.
        - ``opacities``: activated opacities ``sigmoid(opacity_raw)`` in ``[0, 1]`` (``ek.float32``).
        - ``sh_dc``: degree-0 SH coefficients ``(f_dc_0, f_dc_1, f_dc_2)`` (``ek.vec3f``).
        - ``sh_rest``: higher-order SH coefficients in basis-major ``(N, K, 3)`` layout (``ek.float32``),
          where ``K in {3, 8, 15}`` for ``sh_degree in {1, 2, 3}``, or ``None`` when ``sh_degree == 0``.
    """

    positions: ek.EkArray
    """Local splat centers (x, y, z) in meters, shape (N,), dtype ek.vec3f."""
    scales: ek.EkArray
    """Activated positive standard deviations exp(scale_raw) in meters, shape (N,), dtype ek.vec3f."""
    rotations: ek.EkArray
    """Normalized unit quaternions in XYZW order, shape (N,), dtype ek.quatf."""
    opacities: ek.EkArray
    """Activated opacities sigmoid(opacity_raw) in [0, 1], shape (N,), dtype ek.float32."""
    sh_dc: ek.EkArray
    """Degree-0 spherical harmonics coefficients (f_dc_0..2), shape (N,), dtype ek.vec3f."""
    sh_rest: ek.EkArray | None
    """Higher-order SH coefficients in basis-major (N, K, 3) layout (ek.float32), or None for SH0."""
    sh_degree: int
    """Effective spherical harmonics degree in {0, 1, 2, 3}."""
    local_aabb: ek.AABB
    """Exact local-space AABB covering all splat centers."""
    core_aabb: ek.AABB
    """Robust 1st-99th percentile local-space AABB excluding distant floaters for camera framing."""
    device: str = "cpu"
    """Ektro device string where all columnar arrays reside."""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    """Immutable provenance and loader statistics (format, source path, filtered counts)."""

    def __post_init__(self) -> None:
        if not isinstance(self.positions, ek.EkArray):
            raise TypeError(f"GaussianSplatData.positions must be an ek.EkArray, got {type(self.positions).__name__}")
        if self.positions.dtype != ek.vec3f or len(self.positions.shape) != 1:
            raise ValueError(
                f"GaussianSplatData.positions must be a 1D ek.vec3f array, "
                f"got dtype={self.positions.dtype}, shape={self.positions.shape}"
            )
        count = int(self.positions.shape[0])
        if count <= 0:
            raise ValueError("GaussianSplatData must contain at least one splat")

        expected_device = str(self.device)
        if str(self.positions.device) != expected_device:
            raise ValueError(
                f"GaussianSplatData.positions resides on device {str(self.positions.device)!r}, "
                f"expected {expected_device!r}"
            )
        expected_rest = sh_rest_count_for_degree(self.sh_degree)

        _check_ek_column(
            self.scales,
            name="scales",
            expected_dtype=ek.vec3f,
            expected_shape=(count,),
            expected_device=expected_device,
        )
        _check_ek_column(
            self.rotations,
            name="rotations",
            expected_dtype=ek.quatf,
            expected_shape=(count,),
            expected_device=expected_device,
        )
        _check_ek_column(
            self.opacities,
            name="opacities",
            expected_dtype=ek.float32,
            expected_shape=(count,),
            expected_device=expected_device,
        )
        _check_ek_column(
            self.sh_dc,
            name="sh_dc",
            expected_dtype=ek.vec3f,
            expected_shape=(count,),
            expected_device=expected_device,
        )
        if expected_rest == 0:
            if self.sh_rest is not None:
                raise ValueError("GaussianSplatData.sh_rest must be None when sh_degree == 0")
        else:
            if self.sh_rest is None:
                raise ValueError(f"GaussianSplatData.sh_rest is required when sh_degree == {self.sh_degree}")
            _check_ek_column(
                self.sh_rest,
                name="sh_rest",
                expected_dtype=ek.float32,
                expected_shape=(count, expected_rest, 3),
                expected_device=expected_device,
            )

        if not isinstance(self.local_aabb, ek.AABB):
            raise TypeError("GaussianSplatData.local_aabb must be an ek.AABB")
        if not isinstance(self.core_aabb, ek.AABB):
            raise TypeError("GaussianSplatData.core_aabb must be an ek.AABB")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("GaussianSplatData.metadata must be a mapping")

        object.__setattr__(self, "device", expected_device)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def count(self) -> int:
        """Return the number of Gaussian splats ``N``."""
        return int(self.positions.shape[0])

    @property
    def sh_rest_count(self) -> int:
        """Return the number of higher-order SH basis terms per channel (``0, 3, 8, or 15``)."""
        return _SH_REST_COUNT_BY_DEGREE[self.sh_degree]

    @property
    def memory_bytes(self) -> int:
        """Return the aggregate raw payload size in bytes across all SOA columns."""
        n = self.count
        base = n * (12 + 12 + 16 + 4 + 12)
        rest = n * self.sh_rest_count * 12
        return base + rest

    def to(self, device: str) -> GaussianSplatData:
        """Return a copy with all SOA columns resident on ``device`` (no-op if already there)."""
        target = str(device)
        if target == self.device:
            return self
        return GaussianSplatData(
            positions=ek.clone(self.positions, device=target),
            scales=ek.clone(self.scales, device=target),
            rotations=ek.clone(self.rotations, device=target),
            opacities=ek.clone(self.opacities, device=target),
            sh_dc=ek.clone(self.sh_dc, device=target),
            sh_rest=None if self.sh_rest is None else ek.clone(self.sh_rest, device=target),
            sh_degree=self.sh_degree,
            local_aabb=self.local_aabb,
            core_aabb=self.core_aabb,
            device=target,
            metadata=dict(self.metadata),
        )


def _ek_cpu_numpy_view(arr: ek.EkArray, shape: tuple[int, ...]) -> np.ndarray:
    """Return a zero-copy float32 NumPy view over a contiguous CPU-resident ``ek.EkArray``."""
    if str(arr.device) != "cpu":
        raise ValueError(
            f"zero-copy NumPy view requires a CPU-resident EkArray, got device={str(arr.device)!r}"
        )
    if shape[0] == 0:
        return np.empty(shape, dtype=np.float32)
    total = int(math.prod(shape))
    buf = (ctypes.c_float * total).from_address(int(arr.ptr))
    return np.ctypeslib.as_array(buf).reshape(shape)


def _infer_column_count(value: Any, *, name: str) -> int:
    if isinstance(value, ek.EkArray):
        if len(value.shape) < 1:
            raise ValueError(f"{name} must have at least 1 dimension, got shape={value.shape}")
        return int(value.shape[0])
    arr = np.asarray(value)
    if arr.ndim < 1:
        raise ValueError(f"{name} must have at least 1 dimension, got shape={arr.shape}")
    return int(arr.shape[0])


def _copy_into_ek_column(
    dest: ek.EkArray,
    src: Any,
    *,
    name: str,
    expected_dtype: Any,
    count: int,
    trailing_float_shape: tuple[int, ...],
    device: str,
) -> None:
    """Copy ``src`` (EkArray or array-like) into ``dest[:count]`` without reallocating ``dest``."""
    if count == 0:
        return
    target = dest[:count]
    if isinstance(src, ek.EkArray):
        expected_ek_shape = (
            (count,) if expected_dtype in (ek.vec3f, ek.quatf) or not trailing_float_shape
            else (count, *trailing_float_shape)
        )
        if src.dtype != expected_dtype:
            raise TypeError(f"{name} must have dtype {expected_dtype}, got {src.dtype}")
        actual_shape = tuple(int(d) for d in src.shape)
        if actual_shape != expected_ek_shape:
            raise ValueError(f"{name} must have shape {expected_ek_shape}, got {actual_shape}")
        if str(src.device) != device:
            src = ek.clone(src, device=device)
        target.assign(src)
        return

    expected_np_shape = (count, *trailing_float_shape)
    arr = np.ascontiguousarray(src, dtype=np.float32)
    if arr.shape != expected_np_shape:
        raise ValueError(f"{name} must have shape {expected_np_shape}, got {arr.shape}")
    if device == "cpu":
        _ek_cpu_numpy_view(target, expected_np_shape)[...] = arr
    else:
        target.assign(ek.array(arr, dtype=expected_dtype, device=device))


class ParticleEditView:
    """Zero-copy ``[:count]`` Columnar-SOA view yielded by ``ParticleEntity.edit_particles()``.

    Every EkArray property (``positions``, ``scales``, ``rotations``, ``opacities``, ``sh_dc``,
    ``sh_rest``) is a zero-copy slice of the underlying ``GaussianSplatBuffer`` backing arrays
    (``is_view == True``). On CPU, ``*_np`` properties expose zero-copy NumPy memory views over
    the same backing storage. Accessed columns are recorded automatically so GPU synchronization
    only transfers modified SSBOs.
    """

    __slots__ = (
        "_buffer",
        "_count",
        "_touched",
        "_closed",
        "_ek_refs",
        "_np_cache",
    )

    def __init__(self, buffer: GaussianSplatBuffer, count: int) -> None:
        """Bind a scoped zero-copy edit view to ``buffer`` for the first ``count`` particles."""
        self._buffer = buffer
        self._count = int(count)
        self._touched: set[str] = set()
        self._closed = False
        self._ek_refs: dict[str, ek.EkArray] = {}
        self._np_cache: dict[str, np.ndarray] = {}

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("ParticleEditView cannot be accessed after exiting edit_particles()")

    def _close(self) -> None:
        self._closed = True
        self._np_cache.clear()
        self._ek_refs.clear()

    def _slice(self, name: str, backing: ek.EkArray) -> ek.EkArray:
        self._require_open()
        self._touched.add(name)
        ref = self._ek_refs.get(name)
        if ref is None:
            ref = backing[: self._count]
            self._ek_refs[name] = ref
        return ref

    def _np_view(self, name: str, backing: ek.EkArray, shape: tuple[int, ...]) -> np.ndarray:
        self._require_open()
        self._touched.add(name)
        cached = self._np_cache.get(name)
        if cached is not None:
            return cached
        ref = self._slice(name, backing)
        arr = _ek_cpu_numpy_view(ref, shape)
        self._np_cache[name] = arr
        return arr

    @property
    def count(self) -> int:
        """Return the active edited particle count."""
        return self._count

    @property
    def capacity(self) -> int:
        """Return the allocated backing buffer capacity."""
        self._require_open()
        return self._buffer.capacity

    @property
    def sh_degree(self) -> int:
        """Return the active SH degree in ``{0, 1, 2, 3}``."""
        self._require_open()
        return self._buffer.sh_degree

    @property
    def device(self) -> str:
        """Return the Ektro device hosting the backing columns."""
        self._require_open()
        return self._buffer.device

    @property
    def positions(self) -> ek.EkArray:
        """Return the zero-copy ``[:count]`` EkArray view over splat positions (``vec3f``)."""
        return self._slice("positions", self._buffer._positions)

    @property
    def scales(self) -> ek.EkArray:
        """Return the zero-copy ``[:count]`` EkArray view over activated scales (``vec3f``)."""
        return self._slice("scales", self._buffer._scales)

    @property
    def rotations(self) -> ek.EkArray:
        """Return the zero-copy ``[:count]`` EkArray view over XYZW quaternions (``quatf``)."""
        return self._slice("rotations", self._buffer._rotations)

    @property
    def opacities(self) -> ek.EkArray:
        """Return the zero-copy ``[:count]`` EkArray view over activated opacities (``float32``)."""
        return self._slice("opacities", self._buffer._opacities)

    @property
    def sh_dc(self) -> ek.EkArray:
        """Return the zero-copy ``[:count]`` EkArray view over degree-0 SH coefficients (``vec3f``)."""
        return self._slice("sh_dc", self._buffer._sh_dc)

    @property
    def sh_rest(self) -> ek.EkArray | None:
        """Return the zero-copy ``[:count]`` EkArray view over higher-order SH coefficients, or ``None``."""
        self._require_open()
        if self._buffer._sh_rest is None:
            return None
        return self._slice("sh_rest", self._buffer._sh_rest)

    @property
    def positions_np(self) -> np.ndarray:
        """Return a zero-copy ``(count, 3)`` float32 NumPy view over CPU backing positions."""
        return self._np_view("positions", self._buffer._positions, (self._count, 3))

    @property
    def scales_np(self) -> np.ndarray:
        """Return a zero-copy ``(count, 3)`` float32 NumPy view over CPU backing scales."""
        return self._np_view("scales", self._buffer._scales, (self._count, 3))

    @property
    def rotations_np(self) -> np.ndarray:
        """Return a zero-copy ``(count, 4)`` float32 NumPy view over CPU backing XYZW rotations."""
        return self._np_view("rotations", self._buffer._rotations, (self._count, 4))

    @property
    def opacities_np(self) -> np.ndarray:
        """Return a zero-copy ``(count,)`` float32 NumPy view over CPU backing opacities."""
        return self._np_view("opacities", self._buffer._opacities, (self._count,))

    @property
    def sh_dc_np(self) -> np.ndarray:
        """Return a zero-copy ``(count, 3)`` float32 NumPy view over CPU backing degree-0 SH."""
        return self._np_view("sh_dc", self._buffer._sh_dc, (self._count, 3))

    @property
    def sh_rest_np(self) -> np.ndarray | None:
        """Return a zero-copy ``(count, K, 3)`` float32 NumPy view over CPU higher-order SH, or ``None``."""
        self._require_open()
        if self._buffer._sh_rest is None:
            return None
        k = self._buffer.sh_rest_count
        return self._np_view("sh_rest", self._buffer._sh_rest, (self._count, k, 3))

    def mark_dirty(self, *columns: str) -> None:
        """Explicitly mark one or more SOA columns as modified during this edit scope."""
        self._require_open()
        for col in columns:
            if col not in _GAUSSIAN_COLUMN_SET:
                raise ValueError(f"unknown gaussian column {col!r}; expected one of {GAUSSIAN_COLUMNS}")
            self._touched.add(col)


class GaussianSplatBuffer:
    """Capacity-reusing mutable Columnar-SOA buffer with ``[:count]`` ArrayViews and 2x growth.

    Designed for in-memory dynamic 3DGS updates (e.g. online reconstruction, SLAM, variable-length
    frame sequences). Backing ``ek.EkArray`` columns are allocated once at ``capacity`` and only
    reallocated to ``max(required, capacity * 2)`` when ``count`` exceeds ``capacity``.
    """

    def __init__(
        self,
        *,
        capacity: int = 0,
        sh_degree: int | None = None,
        device: str = "cpu",
        initial_data: GaussianSplatData | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Allocate a reusable Columnar-SOA 3DGS buffer with optional initial data and capacity."""
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise ValueError(f"capacity must be a non-negative int, got {capacity!r}")
        if initial_data is not None and not isinstance(initial_data, GaussianSplatData):
            raise TypeError(f"initial_data must be GaussianSplatData or None, got {type(initial_data).__name__}")

        if sh_degree is None:
            resolved_sh = 0 if initial_data is None else initial_data.sh_degree
        else:
            sh_rest_count_for_degree(sh_degree)
            resolved_sh = int(sh_degree)
            if initial_data is not None and resolved_sh < initial_data.sh_degree:
                raise ValueError(
                    f"GaussianSplatBuffer sh_degree ({resolved_sh}) cannot be smaller than "
                    f"initial_data.sh_degree ({initial_data.sh_degree})"
                )

        resolved_device = str(initial_data.device if initial_data is not None and device == "cpu" else device)
        initial_count = 0 if initial_data is None else initial_data.count
        resolved_cap = max(int(capacity), initial_count)

        self._device: str = resolved_device
        self._sh_degree: int = resolved_sh
        self._capacity: int = resolved_cap
        self._count: int = initial_count
        self._data_revision: int = 0
        self._column_revisions: dict[str, int] = {col: 0 for col in GAUSSIAN_COLUMNS}
        self._last_dirty_columns: frozenset[str] = frozenset(GAUSSIAN_COLUMNS) if initial_count > 0 else frozenset()
        self._local_aabb: ek.AABB | None = None
        self._core_aabb: ek.AABB | None = None
        merged_meta: dict[str, Any] = {}
        if initial_data is not None:
            merged_meta.update(initial_data.metadata)
        if metadata is not None:
            merged_meta.update(metadata)
        self._metadata: dict[str, Any] = merged_meta
        self._editing: bool = False

        self._positions, self._scales, self._rotations, self._opacities, self._sh_dc, self._sh_rest = (
            self._allocate_columns(resolved_cap, resolved_sh, resolved_device)
        )

        if initial_data is not None:
            src = initial_data.to(resolved_device)
            n = src.count
            self._positions[:n].assign(src.positions)
            self._scales[:n].assign(src.scales)
            self._rotations[:n].assign(src.rotations)
            self._opacities[:n].assign(src.opacities)
            self._sh_dc[:n].assign(src.sh_dc)
            if self._sh_rest is not None and src.sh_rest is not None:
                src_k = src.sh_rest_count
                if src_k == self.sh_rest_count:
                    self._sh_rest[:n].assign(src.sh_rest)
                else:
                    self._sh_rest[:n, :src_k, :].assign(src.sh_rest)
            self._local_aabb = src.local_aabb
            self._core_aabb = src.core_aabb

    @staticmethod
    def _allocate_columns(
        capacity: int,
        sh_degree: int,
        device: str,
    ) -> tuple[ek.EkArray, ek.EkArray, ek.EkArray, ek.EkArray, ek.EkArray, ek.EkArray | None]:
        rest_k = _SH_REST_COUNT_BY_DEGREE[sh_degree]
        positions = ek.zeros(capacity, dtype=ek.vec3f, device=device)
        scales = ek.zeros(capacity, dtype=ek.vec3f, device=device)
        rotations = ek.zeros(capacity, dtype=ek.quatf, device=device)
        opacities = ek.zeros(capacity, dtype=ek.float32, device=device)
        sh_dc = ek.zeros(capacity, dtype=ek.vec3f, device=device)
        sh_rest = (
            None
            if rest_k == 0
            else ek.zeros((capacity, rest_k, 3), dtype=ek.float32, device=device)
        )
        return positions, scales, rotations, opacities, sh_dc, sh_rest

    @property
    def count(self) -> int:
        """Return the active splat count ``N`` (``0 <= count <= capacity``)."""
        return self._count

    @property
    def capacity(self) -> int:
        """Return the allocated backing buffer capacity in splats."""
        return self._capacity

    @property
    def sh_degree(self) -> int:
        """Return the active SH degree in ``{0, 1, 2, 3}``."""
        return self._sh_degree

    @property
    def sh_rest_count(self) -> int:
        """Return the number of higher-order SH basis terms per channel (``0, 3, 8, or 15``)."""
        return _SH_REST_COUNT_BY_DEGREE[self._sh_degree]

    @property
    def device(self) -> str:
        """Return the Ektro device hosting all backing columns."""
        return self._device

    @property
    def positions(self) -> ek.EkArray:
        """Return the active ``[:count]`` view of splat center positions (``vec3f``)."""
        return self._positions[: self._count]

    @property
    def scales(self) -> ek.EkArray:
        """Return the active ``[:count]`` view of activated splat scales (``vec3f``)."""
        return self._scales[: self._count]

    @property
    def rotations(self) -> ek.EkArray:
        """Return the active ``[:count]`` view of XYZW splat quaternions (``quatf``)."""
        return self._rotations[: self._count]

    @property
    def opacities(self) -> ek.EkArray:
        """Return the active ``[:count]`` view of activated splat opacities (``float32``)."""
        return self._opacities[: self._count]

    @property
    def sh_dc(self) -> ek.EkArray:
        """Return the active ``[:count]`` view of degree-0 SH coefficients (``vec3f``)."""
        return self._sh_dc[: self._count]

    @property
    def sh_rest(self) -> ek.EkArray | None:
        """Return the active ``[:count]`` view of higher-order SH coefficients, or ``None``."""
        if self._sh_rest is None:
            return None
        return self._sh_rest[: self._count]

    @property
    def local_aabb(self) -> ek.AABB | None:
        """Return the cached exact local AABB over active centers, or ``None`` when empty."""
        return self._local_aabb

    @property
    def core_aabb(self) -> ek.AABB | None:
        """Return the cached robust p1-p99 local AABB over active centers, or ``None`` when empty."""
        return self._core_aabb

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Return read-only metadata associated with this buffer."""
        return MappingProxyType(self._metadata)

    @property
    def data_revision(self) -> int:
        """Return monotonically increasing revision incremented on every committed update."""
        return self._data_revision

    @property
    def column_revisions(self) -> Mapping[str, int]:
        """Return per-column revision numbers for incremental GPU H2D synchronization."""
        return MappingProxyType(self._column_revisions)

    @property
    def dirty_columns(self) -> frozenset[str]:
        """Return the set of columns modified by the most recent commit."""
        return self._last_dirty_columns

    @property
    def memory_bytes(self) -> int:
        """Return the active payload size in bytes for ``[:count]``."""
        n = self._count
        return n * (12 + 12 + 16 + 4 + 12) + n * self.sh_rest_count * 12

    @property
    def allocated_bytes(self) -> int:
        """Return the total allocated backing buffer size in bytes for ``capacity``."""
        c = self._capacity
        return c * (12 + 12 + 16 + 4 + 12) + c * self.sh_rest_count * 12

    def reserve(
        self,
        required_capacity: int,
        *,
        sh_degree: int | None = None,
        preserve_existing: bool = True,
    ) -> bool:
        """Ensure backing capacity >= ``required_capacity`` using 2x geometric growth.

        Returns ``True`` if any backing storage was reallocated, ``False`` if reused in place.
        """
        if isinstance(required_capacity, bool) or not isinstance(required_capacity, int) or required_capacity < 0:
            raise ValueError(f"required_capacity must be a non-negative int, got {required_capacity!r}")
        target_sh = self._sh_degree if sh_degree is None else int(sh_degree)
        sh_rest_count_for_degree(target_sh)

        need_grow = required_capacity > self._capacity
        need_sh_change = target_sh != self._sh_degree
        if not need_grow and not need_sh_change:
            return False

        keep = self._count if preserve_existing else 0
        if need_grow:
            new_cap = max(required_capacity, self._capacity * 2, 1)
            new_pos, new_scale, new_rot, new_opa, new_dc, new_rest = self._allocate_columns(
                new_cap, target_sh, self._device,
            )
            if keep > 0:
                new_pos[:keep].assign(self._positions[:keep])
                new_scale[:keep].assign(self._scales[:keep])
                new_rot[:keep].assign(self._rotations[:keep])
                new_opa[:keep].assign(self._opacities[:keep])
                new_dc[:keep].assign(self._sh_dc[:keep])
                if new_rest is not None and self._sh_rest is not None:
                    copy_k = min(self.sh_rest_count, _SH_REST_COUNT_BY_DEGREE[target_sh])
                    if copy_k == self.sh_rest_count == _SH_REST_COUNT_BY_DEGREE[target_sh]:
                        new_rest[:keep].assign(self._sh_rest[:keep])
                    elif copy_k > 0:
                        new_rest[:keep, :copy_k, :].assign(self._sh_rest[:keep, :copy_k, :])
            self._positions = new_pos
            self._scales = new_scale
            self._rotations = new_rot
            self._opacities = new_opa
            self._sh_dc = new_dc
            self._sh_rest = new_rest
            self._capacity = new_cap
            self._sh_degree = target_sh
            return True

        # Only sh_degree changed while capacity is sufficient: reallocate sh_rest only.
        rest_k = _SH_REST_COUNT_BY_DEGREE[target_sh]
        if rest_k == 0:
            self._sh_rest = None
        else:
            new_rest = ek.zeros((self._capacity, rest_k, 3), dtype=ek.float32, device=self._device)
            if keep > 0 and self._sh_rest is not None:
                copy_k = min(self.sh_rest_count, rest_k)
                if copy_k > 0:
                    new_rest[:keep, :copy_k, :].assign(self._sh_rest[:keep, :copy_k, :])
            self._sh_rest = new_rest
        self._sh_degree = target_sh
        return True

    def recompute_bounds(self) -> tuple[ek.AABB | None, ek.AABB | None]:
        """Explicitly recompute ``local_aabb`` and p1-p99 ``core_aabb`` from active ``[:count]``."""
        if self._count == 0:
            self._local_aabb = None
            self._core_aabb = None
            return None, None
        pos_view = self._positions[: self._count]
        if self._device == "cpu":
            pts = _ek_cpu_numpy_view(pos_view, (self._count, 3))
        else:
            pts = ek.clone(pos_view, device="cpu").numpy()
        self._local_aabb, self._core_aabb = compute_gaussian_aabbs(pts)
        return self._local_aabb, self._core_aabb

    def _commit(
        self,
        *,
        new_count: int,
        dirty: set[str],
        update_bounds: bool,
        bounds_override: tuple[ek.AABB, ek.AABB] | None = None,
    ) -> None:
        self._count = int(new_count)
        self._data_revision += 1
        rev = self._data_revision
        for col in dirty:
            self._column_revisions[col] = rev
        self._last_dirty_columns = frozenset(dirty)
        if self._count == 0:
            self._local_aabb = None
            self._core_aabb = None
        elif bounds_override is not None:
            self._local_aabb, self._core_aabb = bounds_override
        elif update_bounds or self._local_aabb is None:
            self.recompute_bounds()

    @contextmanager
    def edit(
        self,
        *,
        count: int | None = None,
        sh_degree: int | None = None,
        update_bounds: bool = False,
    ) -> Iterator[ParticleEditView]:
        """Yield a zero-copy ``ParticleEditView`` over ``[:count]`` and commit on exit."""
        if self._editing:
            raise RuntimeError("nested edit_particles() calls on the same GaussianSplatBuffer are not allowed")
        target_count = self._count if count is None else int(count)
        if isinstance(count, bool) or target_count < 0:
            raise ValueError(f"count must be a non-negative int, got {count!r}")
        old_count = self._count
        old_sh_degree = self._sh_degree
        self.reserve(target_count, sh_degree=sh_degree, preserve_existing=True)

        view = ParticleEditView(self, target_count)
        self._editing = True
        try:
            yield view
        except BaseException:
            view._close()
            self._editing = False
            raise
        else:
            touched = set(view._touched)
            view._close()
            self._editing = False
            if target_count > old_count or (sh_degree is not None and self._sh_degree != old_sh_degree):
                touched.update(col for col in GAUSSIAN_COLUMNS if col != "sh_rest" or self._sh_rest is not None)
            elif target_count != old_count and not touched:
                touched.add("positions")
            self._commit(
                new_count=target_count,
                dirty=touched,
                update_bounds=update_bounds,
            )

    def update(
        self,
        *,
        data: GaussianSplatData | None = None,
        positions: Any = None,
        scales: Any = None,
        rotations: Any = None,
        opacities: Any = None,
        sh_dc: Any = None,
        sh_rest: Any = None,
        count: int | None = None,
        update_bounds: bool = False,
    ) -> None:
        """Update active particles from a ``GaussianSplatData`` frame or explicit column arrays."""
        if self._editing:
            raise RuntimeError("cannot call update_particles() while inside edit_particles()")

        column_inputs = {
            "positions": positions,
            "scales": scales,
            "rotations": rotations,
            "opacities": opacities,
            "sh_dc": sh_dc,
            "sh_rest": sh_rest,
        }
        provided = {name: val for name, val in column_inputs.items() if val is not None}

        if data is not None:
            if provided:
                raise ValueError("pass either data=GaussianSplatData or explicit column arrays, not both")
            if not isinstance(data, GaussianSplatData):
                raise TypeError(f"data must be GaussianSplatData, got {type(data).__name__}")
            src = data.to(self._device)
            n = src.count
            self.reserve(n, sh_degree=src.sh_degree, preserve_existing=False)
            self._positions[:n].assign(src.positions)
            self._scales[:n].assign(src.scales)
            self._rotations[:n].assign(src.rotations)
            self._opacities[:n].assign(src.opacities)
            self._sh_dc[:n].assign(src.sh_dc)
            dirty = {"positions", "scales", "rotations", "opacities", "sh_dc"}
            if self._sh_rest is not None and src.sh_rest is not None:
                self._sh_rest[:n].assign(src.sh_rest)
                dirty.add("sh_rest")
            bounds_override = (
                (src.local_aabb, src.core_aabb)
                if (update_bounds or self._local_aabb is None)
                else None
            )
            self._commit(
                new_count=n,
                dirty=dirty,
                update_bounds=update_bounds,
                bounds_override=bounds_override,
            )
            return

        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError(f"count must be a non-negative int, got {count!r}")

        inferred_counts = {name: _infer_column_count(val, name=name) for name, val in provided.items()}
        if inferred_counts:
            unique_counts = set(inferred_counts.values())
            if len(unique_counts) != 1:
                raise ValueError(f"mismatched column lengths in update_particles(): {inferred_counts}")
            col_count = next(iter(unique_counts))
            if count is not None and count != col_count:
                raise ValueError(f"count={count} does not match provided column length {col_count}")
            target_count = col_count
        else:
            if count is None:
                raise ValueError("update_particles() requires data=, at least one column, or count=")
            target_count = count

        old_count = self._count
        if target_count > old_count:
            required_base = {"positions", "scales", "rotations", "opacities", "sh_dc"}
            missing = required_base - set(provided)
            if missing:
                raise ValueError(
                    f"growing active particle count from {old_count} to {target_count} via update_particles() "
                    f"requires all base columns; missing {sorted(missing)}"
                )

        target_sh_degree = self._sh_degree
        if "sh_rest" in provided:
            sh_val = provided["sh_rest"]
            sh_shape = (
                tuple(int(d) for d in sh_val.shape)
                if isinstance(sh_val, ek.EkArray)
                else np.asarray(sh_val).shape
            )
            if len(sh_shape) != 3 or sh_shape[2] != 3 or sh_shape[1] not in _SH_DEGREE_BY_REST_COUNT:
                raise ValueError(f"sh_rest must have shape (N, K, 3) with K in (3, 8, 15), got {sh_shape}")
            target_sh_degree = _SH_DEGREE_BY_REST_COUNT[sh_shape[1]]

        self.reserve(target_count, sh_degree=target_sh_degree, preserve_existing=True)

        if "positions" in provided:
            _copy_into_ek_column(
                self._positions, provided["positions"],
                name="positions", expected_dtype=ek.vec3f, count=target_count,
                trailing_float_shape=(3,), device=self._device,
            )
        if "scales" in provided:
            _copy_into_ek_column(
                self._scales, provided["scales"],
                name="scales", expected_dtype=ek.vec3f, count=target_count,
                trailing_float_shape=(3,), device=self._device,
            )
        if "rotations" in provided:
            _copy_into_ek_column(
                self._rotations, provided["rotations"],
                name="rotations", expected_dtype=ek.quatf, count=target_count,
                trailing_float_shape=(4,), device=self._device,
            )
        if "opacities" in provided:
            _copy_into_ek_column(
                self._opacities, provided["opacities"],
                name="opacities", expected_dtype=ek.float32, count=target_count,
                trailing_float_shape=(), device=self._device,
            )
        if "sh_dc" in provided:
            _copy_into_ek_column(
                self._sh_dc, provided["sh_dc"],
                name="sh_dc", expected_dtype=ek.vec3f, count=target_count,
                trailing_float_shape=(3,), device=self._device,
            )
        if "sh_rest" in provided and self._sh_rest is not None:
            _copy_into_ek_column(
                self._sh_rest, provided["sh_rest"],
                name="sh_rest", expected_dtype=ek.float32, count=target_count,
                trailing_float_shape=(self.sh_rest_count, 3), device=self._device,
            )

        dirty = set(provided)
        if target_count != old_count and not dirty:
            dirty.add("positions")
        self._commit(new_count=target_count, dirty=dirty, update_bounds=update_bounds)

    def snapshot(self) -> GaussianSplatData:
        """Materialize an immutable ``GaussianSplatData`` copy of the active ``[:count]`` splats."""
        if self._count == 0:
            raise ValueError("cannot snapshot an empty GaussianSplatBuffer (count == 0)")
        local_aabb = self._local_aabb
        core_aabb = self._core_aabb
        if local_aabb is None or core_aabb is None:
            local_aabb, core_aabb = self.recompute_bounds()
        assert local_aabb is not None and core_aabb is not None
        return GaussianSplatData(
            positions=ek.clone(self.positions),
            scales=ek.clone(self.scales),
            rotations=ek.clone(self.rotations),
            opacities=ek.clone(self.opacities),
            sh_dc=ek.clone(self.sh_dc),
            sh_rest=None if self.sh_rest is None else ek.clone(self.sh_rest),
            sh_degree=self._sh_degree,
            local_aabb=local_aabb,
            core_aabb=core_aabb,
            device=self._device,
            metadata=dict(self._metadata),
        )


__all__ = [
    "CoordinateConvention",
    "GAUSSIAN_COLUMNS",
    "GaussianDisplayConfig",
    "GaussianDisplayMode",
    "GaussianSplatBuffer",
    "GaussianSplatData",
    "ParticleEditView",
    "compute_gaussian_aabbs",
    "coordinate_convention_mat44",
    "sh_rest_count_for_degree",
]
