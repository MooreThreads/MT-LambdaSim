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

"""OpenGL 4.3+ SSBO / Compute Shader 3D Gaussian Splatting viewport pass."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import threading

import ektro as ek
import numpy as np
import shiboken6
from PySide6.QtGui import (
    QMatrix4x4,
    QOpenGLContext,
    QOpenGLExtraFunctions,
    QOpenGLFunctions,
    QVector3D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)

from .viewport_renderer import Mat44Tuple, ViewportCamera, ViewportGaussianSplat

_GL_SHADER_STORAGE_BUFFER = 0x90D2
_GL_BUFFER_UPDATE_BARRIER_BIT = 0x0200
_GL_SHADER_STORAGE_BARRIER_BIT = 0x2000
_GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS = 0x90DD
_GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS = 0x90EB
_GL_FLOAT = 0x1406
_GL_POINTS = 0x0000
_GL_TRIANGLE_STRIP = 0x0005
_GL_DEPTH_TEST = 0x0B71
_GL_DEPTH_WRITEMASK = 0x0B72
_GL_DEPTH_FUNC = 0x0B74
_GL_LESS = 0x0201
_GL_BLEND = 0x0BE2
_GL_FUNC_ADD = 0x8006
_GL_ONE = 1
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_PROGRAM_POINT_SIZE = 0x8642

_DEFAULT_MAX_SCREEN_RADIUS_PX = 512.0
_DEFAULT_POINT_SIZE_PX = 3.0
_DEFAULT_MEDIAN_TRANSMITTANCE = 0.5
_SCREEN_SPLAT_BYTES = 64  # 4 x vec4 per splat
_MAX_PICK_HITS = 8192
_PICK_HEADER_BYTES = 16
_PICK_HIT_BYTES = 16
_PICK_HEADER_ZERO = b"\x00" * _PICK_HEADER_BYTES
_SYNC_SORT_THRESHOLD = 8192
_SORT_COS_THRESHOLD = math.cos(math.radians(0.25))


@dataclass(frozen=True, slots=True)
class GaussianPixelPick:
    """Result of single-pixel median-depth (T <= 0.5) picking across 3DGS entities."""

    depth01: float
    object_id: int
    transmittance: float
    hit_count: int


_SH_REST_COUNT_BY_DEGREE = {0: 0, 1: 3, 2: 8, 3: 15}


def _sh_rest_stride_u32_for_degree(sh_degree: int) -> int:
    k = _SH_REST_COUNT_BY_DEGREE.get(int(sh_degree), 0)
    if k == 0:
        return 0
    return ((k * 3 + 1) & ~1) // 2


def _ek_to_cpu_numpy(arr: ek.EkArray) -> np.ndarray:
    if str(arr.device) != "cpu":
        arr = ek.clone(arr, device="cpu")
    return np.ascontiguousarray(arr.numpy())


def _pack_sh_rest_f16_u32(sh_rest: ek.EkArray | None) -> tuple[bytes, int]:
    """Pack ``(N, K, 3)`` float32 SH coefficients into ``uint32`` pairs of fp16 for GLSL ``unpackHalf2x16``."""
    if sh_rest is None:
        return b"\x00\x00\x00\x00", 0
    arr = _ek_to_cpu_numpy(sh_rest)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected sh_rest shape (N, K, 3), got {arr.shape}")
    n = int(arr.shape[0])
    elems = int(arr.shape[1]) * 3
    padded_f16 = (elems + 1) & ~1
    stride_u32 = padded_f16 // 2
    if n == 0:
        return b"", stride_u32
    f16 = np.zeros((n, padded_f16), dtype=np.float16)
    f16[:, :elems] = arr.reshape(n, elems).astype(np.float16)
    return f16.view(np.uint32).tobytes(), stride_u32


def _write_ssbo(buf: QOpenGLBuffer, payload: bytes) -> None:
    if not payload:
        return
    buf.bind()
    buf.write(0, payload, len(payload))
    buf.release()


def _reallocate_ssbo(buf: QOpenGLBuffer, size_bytes: int) -> None:
    buf.bind()
    buf.allocate(max(4, int(size_bytes)))
    buf.release()


def _build_vec4_buffer(xyz: np.ndarray, w_col: np.ndarray | None = None) -> bytes:
    n = int(xyz.shape[0])
    packed = np.zeros((n, 4), dtype=np.float32)
    packed[:, :3] = xyz
    if w_col is not None:
        packed[:, 3] = w_col
    return packed.tobytes()


def _create_ssbo(payload: bytes | None, size_bytes: int, *, dynamic: bool = False) -> QOpenGLBuffer:
    buf = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
    if not buf.create():
        raise RuntimeError("Failed to create OpenGL buffer for 3DGS pass")
    buf.setUsagePattern(
        QOpenGLBuffer.UsagePattern.DynamicDraw if dynamic else QOpenGLBuffer.UsagePattern.StaticDraw
    )
    buf.bind()
    if payload is None:
        buf.allocate(size_bytes)
    else:
        buf.allocate(payload, len(payload))
    buf.release()
    return buf


def _mat44_mul_row_major(left: Mat44Tuple, right: Mat44Tuple) -> Mat44Tuple:
    a = np.asarray(left, dtype=np.float64).reshape(4, 4)
    b = np.asarray(right, dtype=np.float64).reshape(4, 4)
    c = a @ b
    return tuple(float(v) for v in c.reshape(-1))


def _qmatrix4x4_from_row_major(values: Mat44Tuple) -> QMatrix4x4:
    return QMatrix4x4(*values)


class _AsyncDepthSorter:
    """Double-buffered back-to-front depth sorter supporting in-place geometry updates."""

    def __init__(
        self,
        positions_xyz: np.ndarray,
        *,
        on_ready: Callable[[], None] | None = None,
        geometry_revision: int = 0,
    ) -> None:
        self._positions = np.ascontiguousarray(positions_xyz, dtype=np.float32).reshape(-1, 3)
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._geometry_revision: int = int(geometry_revision)
        self._last_sorted_geom_rev: int = -1
        self._last_submitted_dir: np.ndarray | None = None
        self._pending_dir: np.ndarray | None = None
        self._latest_order: np.ndarray | None = None
        self._order_version: int = 0
        self._closed: bool = False
        self._thread: threading.Thread | None = None

    @staticmethod
    def _compute_order(positions: np.ndarray, view_z_dir: np.ndarray) -> np.ndarray:
        if positions.shape[0] == 0:
            return np.empty(0, dtype=np.uint32)
        # Back-to-front in OpenGL view space (-Z forward): most negative view_z first.
        keys = positions @ view_z_dir
        return np.argsort(keys, kind="quicksort").astype(np.uint32, copy=False)

    def update_positions(self, positions_xyz: np.ndarray, *, geometry_revision: int) -> None:
        """Replace sorter positions and force a re-sort even when camera orientation is unchanged."""
        new_pos = np.ascontiguousarray(positions_xyz, dtype=np.float32).reshape(-1, 3)
        with self._cond:
            old_count = self._positions.shape[0]
            self._positions = new_pos
            self._geometry_revision = int(geometry_revision)
            self._last_submitted_dir = None
            self._pending_dir = None
            if new_pos.shape[0] != old_count:
                # Old permutation length no longer matches active count -> require synchronous refresh.
                self._latest_order = None

    def _ensure_worker(self) -> None:
        if self._thread is not None or self._closed:
            return
        thread = threading.Thread(target=self._worker_loop, name="lambda-gs-sort", daemon=True)
        self._thread = thread
        thread.start()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending_dir is None and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                target_dir = self._pending_dir
                snapshot_positions = self._positions
                target_geom_rev = self._geometry_revision
                self._pending_dir = None
            order = self._compute_order(snapshot_positions, target_dir)
            callback: Callable[[], None] | None = None
            with self._cond:
                if self._closed:
                    return
                if target_geom_rev != self._geometry_revision:
                    continue
                self._latest_order = order
                self._last_sorted_geom_rev = target_geom_rev
                self._order_version += 1
                callback = self._on_ready
            if callback is not None:
                try:
                    callback()
                except Exception:
                    pass

    def request_order(
        self,
        vm_row2: np.ndarray,
        *,
        synchronous: bool,
    ) -> tuple[np.ndarray, int]:
        norm = float(np.linalg.norm(vm_row2))
        if norm > 1.0e-12:
            unit_dir = (vm_row2 / norm).astype(np.float32, copy=False)
        else:
            unit_dir = np.array((0.0, 0.0, 1.0), dtype=np.float32)

        with self._cond:
            if self._positions.shape[0] == 0:
                return np.empty(0, dtype=np.uint32), self._order_version
            need_sort = (
                self._last_submitted_dir is None
                or self._last_sorted_geom_rev != self._geometry_revision
                or float(np.dot(unit_dir, self._last_submitted_dir)) < _SORT_COS_THRESHOLD
            )
            must_sync = (
                synchronous
                or self._latest_order is None
                or self._latest_order.shape[0] != self._positions.shape[0]
                or self._positions.shape[0] <= _SYNC_SORT_THRESHOLD
            )

            if need_sort and must_sync:
                self._last_submitted_dir = unit_dir
                self._pending_dir = None
                snapshot_positions = self._positions
                target_geom_rev = self._geometry_revision
            elif need_sort:
                self._last_submitted_dir = unit_dir
                self._pending_dir = unit_dir
                self._ensure_worker()
                self._cond.notify()
                assert self._latest_order is not None
                return self._latest_order, self._order_version
            else:
                assert self._latest_order is not None
                return self._latest_order, self._order_version

        order = self._compute_order(snapshot_positions, unit_dir)
        with self._cond:
            if target_geom_rev == self._geometry_revision:
                self._latest_order = order
                self._last_sorted_geom_rev = target_geom_rev
                self._order_version += 1
            assert self._latest_order is not None
            return self._latest_order, self._order_version

    def close(self) -> None:
        thread: threading.Thread | None
        with self._cond:
            self._closed = True
            self._pending_dir = None
            self._cond.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)


@dataclass
class _GaussianGpuResource:
    """Context-local capacity-reusing GPU buffers for one 3DGS entity."""

    data_ref: object
    data_revision: int
    capacity: int
    count: int
    sh_degree: int
    sh_rest_stride_u32: int
    sh_rest_capacity_bytes: int
    pos_opa_buf: QOpenGLBuffer
    rot_buf: QOpenGLBuffer
    scale_buf: QOpenGLBuffer
    sh_dc_buf: QOpenGLBuffer
    sh_rest_buf: QOpenGLBuffer
    screen_buf: QOpenGLBuffer
    sorted_idx_buf: QOpenGLBuffer
    point_vao: QOpenGLVertexArrayObject
    sorter: _AsyncDepthSorter
    uploaded_col_revs: dict[str, int]
    uploaded_order_version: int = -1
    last_preprocess_geom_key: tuple[object, ...] | None = None
    reallocation_count: int = 0
    sh_rest_upload_count: int = 0

    def destroy(self) -> None:
        self.sorter.close()
        for buf in (
            self.pos_opa_buf,
            self.rot_buf,
            self.scale_buf,
            self.sh_dc_buf,
            self.sh_rest_buf,
            self.screen_buf,
            self.sorted_idx_buf,
        ):
            if shiboken6.isValid(buf):
                buf.destroy()
        if shiboken6.isValid(self.point_vao):
            self.point_vao.destroy()


def _compile_program(
    shader_root: Path,
    *,
    vertex: str | None = None,
    fragment: str | None = None,
    compute: str | None = None,
) -> QOpenGLShaderProgram:
    program = QOpenGLShaderProgram()
    if compute is not None:
        src = (shader_root / compute).read_text(encoding="utf-8")
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Compute, src):
            raise RuntimeError(f"3DGS compute shader compile failed ({compute}): {program.log()}")
    if vertex is not None:
        src = (shader_root / vertex).read_text(encoding="utf-8")
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, src):
            raise RuntimeError(f"3DGS vertex shader compile failed ({vertex}): {program.log()}")
    if fragment is not None:
        src = (shader_root / fragment).read_text(encoding="utf-8")
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, src):
            raise RuntimeError(f"3DGS fragment shader compile failed ({fragment}): {program.log()}")
    if not program.link():
        raise RuntimeError(f"3DGS shader program link failed: {program.log()}")
    return program


class _QtGaussianSplatPass:
    """OpenGL 4.3+ Compute + Instanced Quad 3DGS pass (with GL 3.3 point-cloud debug fallback)."""

    def __init__(
        self,
        *,
        max_screen_radius_px: float = _DEFAULT_MAX_SCREEN_RADIUS_PX,
        synchronous_sort: bool | None = None,
    ) -> None:
        self._max_screen_radius_px = float(max_screen_radius_px)
        self._synchronous_sort = synchronous_sort
        self._context: QOpenGLContext | None = None
        self._functions: QOpenGLFunctions | None = None
        self._extra: QOpenGLExtraFunctions | None = None
        self._compute_available: bool = False
        self._preprocess_program: QOpenGLShaderProgram | None = None
        self._pick_program: QOpenGLShaderProgram | None = None
        self._splat_program: QOpenGLShaderProgram | None = None
        self._point_program: QOpenGLShaderProgram | None = None
        self._splat_vao: QOpenGLVertexArrayObject | None = None
        self._pick_buf: QOpenGLBuffer | None = None
        self._resources: dict[str, _GaussianGpuResource] = {}
        self._on_sort_ready: Callable[[], None] | None = None

    @property
    def compute_available(self) -> bool:
        return self._compute_available

    def set_on_sort_ready(self, callback: Callable[[], None] | None) -> None:
        self._on_sort_ready = callback
        for res in self._resources.values():
            res.sorter._on_ready = callback

    def initialize(self) -> None:
        if self._point_program is not None:
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            raise RuntimeError("_QtGaussianSplatPass.initialize requires a current OpenGL context")
        functions = context.functions()
        functions.initializeOpenGLFunctions()
        shader_root = (
            Path(__file__).resolve().parent.parent
            / "engine_asset"
            / "ogl"
            / "shader"
        )
        point_program = _compile_program(
            shader_root,
            vertex="gs_point.vert.glsl",
            fragment="gs_point.frag.glsl",
        )
        self._context = context
        self._functions = functions
        self._point_program = point_program
        self._compute_available = False

        if context.format().version() >= (4, 3):
            extra = context.extraFunctions()
            extra.initializeOpenGLFunctions()
            max_ssbos = int(extra.glGetIntegerv(_GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS))
            max_invoc = int(extra.glGetIntegerv(_GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS))
            if max_ssbos >= 7 and max_invoc >= 256:
                preprocess_program = _compile_program(shader_root, compute="gs_preprocess.comp.glsl")
                pick_program = _compile_program(shader_root, compute="gs_pick_pixel.comp.glsl")
                splat_program = _compile_program(
                    shader_root,
                    vertex="gs_splat.vert.glsl",
                    fragment="gs_splat.frag.glsl",
                )
                splat_vao = QOpenGLVertexArrayObject()
                if not splat_vao.create():
                    raise RuntimeError("Failed to create VAO for 3DGS instanced splat pass")
                pick_buf = _create_ssbo(
                    None,
                    _PICK_HEADER_BYTES + _MAX_PICK_HITS * _PICK_HIT_BYTES,
                    dynamic=True,
                )
                self._extra = extra
                self._preprocess_program = preprocess_program
                self._pick_program = pick_program
                self._splat_program = splat_program
                self._splat_vao = splat_vao
                self._pick_buf = pick_buf
                self._compute_available = True

    def _use_synchronous_sort(self) -> bool:
        if self._synchronous_sort is not None:
            return self._synchronous_sort
        return os.environ.get("QT_QPA_PLATFORM", "").casefold() == "offscreen"

    def _bind_point_vao_attributes(
        self,
        point_vao: QOpenGLVertexArrayObject,
        pos_opa_buf: QOpenGLBuffer,
        sh_dc_buf: QOpenGLBuffer,
    ) -> None:
        assert self._functions is not None
        point_vao.bind()
        pos_opa_buf.bind()
        self._functions.glEnableVertexAttribArray(0)
        self._functions.glVertexAttribPointer(0, 4, _GL_FLOAT, False, 16, shiboken6.VoidPtr(0))
        pos_opa_buf.release()
        sh_dc_buf.bind()
        self._functions.glEnableVertexAttribArray(1)
        self._functions.glVertexAttribPointer(1, 4, _GL_FLOAT, False, 16, shiboken6.VoidPtr(0))
        sh_dc_buf.release()
        point_vao.release()

    def _ensure_resource(self, splat: ViewportGaussianSplat) -> _GaussianGpuResource:
        existing = self._resources.get(splat.splat_id)
        if (
            existing is not None
            and existing.data_ref is splat.data
            and existing.data_revision == splat.data_revision
        ):
            return existing

        assert self._functions is not None
        data = splat.data
        count = int(data.count)  # type: ignore[attr-defined]
        sh_degree = int(data.sh_degree)  # type: ignore[attr-defined]
        sh_rest_stride_u32 = _sh_rest_stride_u32_for_degree(sh_degree)
        col_revs_in = dict(splat.column_revisions)

        if existing is None:
            capacity = max(1, int(splat.capacity), count)
            sh_rest_cap_bytes = max(4, capacity * sh_rest_stride_u32 * 4)
            is_dynamic = int(splat.capacity) > count or bool(col_revs_in) or count == 0

            pos_opa_buf = _create_ssbo(None, capacity * 16, dynamic=is_dynamic)
            rot_buf = _create_ssbo(None, capacity * 16, dynamic=is_dynamic)
            scale_buf = _create_ssbo(None, capacity * 16, dynamic=is_dynamic)
            sh_dc_buf = _create_ssbo(None, capacity * 16, dynamic=is_dynamic)
            sh_rest_buf = _create_ssbo(None, sh_rest_cap_bytes, dynamic=is_dynamic)
            screen_buf = _create_ssbo(None, capacity * _SCREEN_SPLAT_BYTES, dynamic=True)
            sorted_idx_buf = _create_ssbo(None, capacity * 4, dynamic=True)

            point_vao = QOpenGLVertexArrayObject()
            if not point_vao.create():
                raise RuntimeError("Failed to create point-debug VAO for 3DGS")
            self._bind_point_vao_attributes(point_vao, pos_opa_buf, sh_dc_buf)

            sh_rest_uploads = 0
            if count > 0:
                positions_np = _ek_to_cpu_numpy(data.positions).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                scales_np = _ek_to_cpu_numpy(data.scales).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                rotations_np = _ek_to_cpu_numpy(data.rotations).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                opacities_np = _ek_to_cpu_numpy(data.opacities).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                sh_dc_np = _ek_to_cpu_numpy(data.sh_dc).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                _write_ssbo(pos_opa_buf, _build_vec4_buffer(positions_np, opacities_np))
                _write_ssbo(rot_buf, np.ascontiguousarray(rotations_np, dtype=np.float32).tobytes())
                _write_ssbo(scale_buf, _build_vec4_buffer(scales_np))
                _write_ssbo(sh_dc_buf, _build_vec4_buffer(sh_dc_np))
                if sh_rest_stride_u32 > 0 and data.sh_rest is not None:  # type: ignore[attr-defined]
                    sh_rest_bytes, _ = _pack_sh_rest_f16_u32(data.sh_rest)  # type: ignore[attr-defined]
                    _write_ssbo(sh_rest_buf, sh_rest_bytes)
                    sh_rest_uploads = 1
            else:
                positions_np = np.empty((0, 3), dtype=np.float32)

            uploaded_revs = {
                col: col_revs_in.get(col, splat.data_revision)
                for col in ("positions", "scales", "rotations", "opacities", "sh_dc", "sh_rest")
            }
            sorter = _AsyncDepthSorter(
                positions_np,
                on_ready=self._on_sort_ready,
                geometry_revision=splat.data_revision,
            )
            resource = _GaussianGpuResource(
                data_ref=data,
                data_revision=splat.data_revision,
                capacity=capacity,
                count=count,
                sh_degree=sh_degree,
                sh_rest_stride_u32=sh_rest_stride_u32,
                sh_rest_capacity_bytes=sh_rest_cap_bytes,
                pos_opa_buf=pos_opa_buf,
                rot_buf=rot_buf,
                scale_buf=scale_buf,
                sh_dc_buf=sh_dc_buf,
                sh_rest_buf=sh_rest_buf,
                screen_buf=screen_buf,
                sorted_idx_buf=sorted_idx_buf,
                point_vao=point_vao,
                sorter=sorter,
                uploaded_col_revs=uploaded_revs,
                sh_rest_upload_count=sh_rest_uploads,
            )
            self._resources[splat.splat_id] = resource
            return resource

        # Existing GPU resource found: reuse buffers if count <= capacity, else 2x grow.
        grew_main = False
        grew_sh_rest = False
        if count > existing.capacity:
            new_capacity = max(count, existing.capacity * 2, int(splat.capacity), 1)
            _reallocate_ssbo(existing.pos_opa_buf, new_capacity * 16)
            _reallocate_ssbo(existing.rot_buf, new_capacity * 16)
            _reallocate_ssbo(existing.scale_buf, new_capacity * 16)
            _reallocate_ssbo(existing.sh_dc_buf, new_capacity * 16)
            _reallocate_ssbo(existing.screen_buf, new_capacity * _SCREEN_SPLAT_BYTES)
            _reallocate_ssbo(existing.sorted_idx_buf, new_capacity * 4)
            self._bind_point_vao_attributes(existing.point_vao, existing.pos_opa_buf, existing.sh_dc_buf)
            existing.capacity = new_capacity
            existing.uploaded_order_version = -1
            existing.reallocation_count += 1
            grew_main = True

        needed_sh_rest_bytes = max(4, count * sh_rest_stride_u32 * 4)
        if needed_sh_rest_bytes > existing.sh_rest_capacity_bytes:
            new_sh_bytes = max(
                needed_sh_rest_bytes,
                existing.capacity * sh_rest_stride_u32 * 4,
                existing.sh_rest_capacity_bytes * 2,
                4,
            )
            _reallocate_ssbo(existing.sh_rest_buf, new_sh_bytes)
            existing.sh_rest_capacity_bytes = new_sh_bytes
            if not grew_main:
                existing.reallocation_count += 1
            grew_sh_rest = True

        full_upload = grew_main or (existing.data_ref is not data) or (not col_revs_in)

        def _col_dirty(col: str) -> bool:
            if full_upload:
                return True
            return col_revs_in.get(col, splat.data_revision) > existing.uploaded_col_revs.get(col, -1)

        pos_dirty = _col_dirty("positions")
        opa_dirty = _col_dirty("opacities")
        rot_dirty = _col_dirty("rotations")
        scale_dirty = _col_dirty("scales")
        sh_dc_dirty = _col_dirty("sh_dc")
        sh_rest_dirty = (
            sh_rest_stride_u32 > 0
            and data.sh_rest is not None  # type: ignore[attr-defined]
            and (grew_sh_rest or sh_degree != existing.sh_degree or _col_dirty("sh_rest"))
        )

        positions_np: np.ndarray | None = None
        if count > 0:
            if pos_dirty or opa_dirty:
                positions_np = _ek_to_cpu_numpy(data.positions).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                opacities_np = _ek_to_cpu_numpy(data.opacities).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                _write_ssbo(existing.pos_opa_buf, _build_vec4_buffer(positions_np, opacities_np))
            if rot_dirty:
                rotations_np = _ek_to_cpu_numpy(data.rotations).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                _write_ssbo(existing.rot_buf, np.ascontiguousarray(rotations_np, dtype=np.float32).tobytes())
            if scale_dirty:
                scales_np = _ek_to_cpu_numpy(data.scales).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                _write_ssbo(existing.scale_buf, _build_vec4_buffer(scales_np))
            if sh_dc_dirty:
                sh_dc_np = _ek_to_cpu_numpy(data.sh_dc).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                _write_ssbo(existing.sh_dc_buf, _build_vec4_buffer(sh_dc_np))
            if sh_rest_dirty:
                sh_rest_bytes, _ = _pack_sh_rest_f16_u32(data.sh_rest)  # type: ignore[attr-defined]
                _write_ssbo(existing.sh_rest_buf, sh_rest_bytes)
                existing.sh_rest_upload_count += 1
        else:
            positions_np = np.empty((0, 3), dtype=np.float32)

        if pos_dirty or count != existing.count:
            if positions_np is None:
                positions_np = (
                    _ek_to_cpu_numpy(data.positions).astype(np.float32, copy=False)  # type: ignore[attr-defined]
                    if count > 0
                    else np.empty((0, 3), dtype=np.float32)
                )
            existing.sorter.update_positions(positions_np, geometry_revision=splat.data_revision)
            existing.uploaded_order_version = -1

        existing.data_ref = data
        existing.data_revision = splat.data_revision
        existing.count = count
        existing.sh_degree = sh_degree
        existing.sh_rest_stride_u32 = sh_rest_stride_u32
        existing.last_preprocess_geom_key = None
        for col in ("positions", "scales", "rotations", "opacities", "sh_dc", "sh_rest"):
            existing.uploaded_col_revs[col] = col_revs_in.get(col, splat.data_revision)
        return existing

    def _prune_stale(self, active_ids: set[str]) -> None:
        stale = [key for key in self._resources if key not in active_ids]
        for key in stale:
            self._resources.pop(key).destroy()

    def _draw_point_mode(
        self,
        res: _GaussianGpuResource,
        splat: ViewportGaussianSplat,
        *,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        model_qmat: QMatrix4x4,
    ) -> None:
        assert self._functions is not None and self._point_program is not None
        if res.count <= 0:
            return
        self._functions.glDisable(_GL_BLEND)
        self._functions.glEnable(_GL_DEPTH_TEST)
        self._functions.glDepthFunc(_GL_LESS)
        self._functions.glDepthMask(True)
        self._functions.glEnable(_GL_PROGRAM_POINT_SIZE)
        self._point_program.bind()
        self._point_program.setUniformValue("projection", projection)
        self._point_program.setUniformValue("view", view)
        self._point_program.setUniformValue("model", model_qmat)
        self._functions.glUniform1f(
            self._point_program.uniformLocation("point_size_px"),
            _DEFAULT_POINT_SIZE_PX,
        )
        self._functions.glUniform1f(
            self._point_program.uniformLocation("opacity_modifier"),
            float(splat.opacity_modifier),
        )
        res.point_vao.bind()
        try:
            self._functions.glDrawArrays(_GL_POINTS, 0, res.count)
        finally:
            res.point_vao.release()
            self._point_program.release()
            self._functions.glDisable(_GL_PROGRAM_POINT_SIZE)

    @staticmethod
    def _preprocess_geom_key(
        splat: ViewportGaussianSplat,
        *,
        model_tuple: Mat44Tuple,
        camera: ViewportCamera,
        viewport_size: tuple[int, int],
    ) -> tuple[object, ...]:
        return (
            model_tuple,
            camera.position,
            camera.target,
            camera.up,
            float(camera.fov_y_degrees),
            float(camera.near),
            float(camera.far),
            (max(1, int(viewport_size[0])), max(1, int(viewport_size[1]))),
            float(splat.scale_modifier),
            float(splat.opacity_modifier),
        )

    def _dispatch_preprocess(
        self,
        res: _GaussianGpuResource,
        splat: ViewportGaussianSplat,
        *,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        model_tuple: Mat44Tuple,
        model_qmat: QMatrix4x4,
        camera: ViewportCamera,
        viewport_size: tuple[int, int],
        active_sh_degree: int,
    ) -> None:
        assert self._extra is not None and self._preprocess_program is not None
        if res.count <= 0:
            return
        width, height = max(1, int(viewport_size[0])), max(1, int(viewport_size[1]))
        aspect = float(width) / float(height)
        tan_fov_y = math.tan(math.radians(float(camera.fov_y_degrees)) * 0.5)
        tan_fov_x = tan_fov_y * aspect
        focal_y = float(height) / max(1.0e-6, 2.0 * tan_fov_y)
        focal_x = focal_y

        model_np = np.asarray(model_tuple, dtype=np.float32).reshape(4, 4)
        # Transform camera world position into asset-local space for rotation-correct SH evaluation.
        try:
            inv_model = np.linalg.inv(model_np.astype(np.float64))
            cam_w = np.array([camera.position[0], camera.position[1], camera.position[2], 1.0], dtype=np.float64)
            cam_local = (inv_model @ cam_w)[:3]
        except np.linalg.LinAlgError:
            cam_local = np.array(camera.position, dtype=np.float64)

        extra = self._extra
        for binding, buf in (
            (0, res.pos_opa_buf),
            (1, res.rot_buf),
            (2, res.scale_buf),
            (3, res.sh_dc_buf),
            (4, res.sh_rest_buf),
            (5, res.screen_buf),
        ):
            extra.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, binding, buf.bufferId())

        pre = self._preprocess_program
        pre.bind()
        extra.glUniform1ui(pre.uniformLocation("splat_count"), res.count)
        pre.setUniformValue("model", model_qmat)
        pre.setUniformValue("view", view)
        pre.setUniformValue("projection", projection)
        pre.setUniformValue(
            "cam_pos_local",
            QVector3D(float(cam_local[0]), float(cam_local[1]), float(cam_local[2])),
        )
        extra.glUniform1f(pre.uniformLocation("focal_x"), float(focal_x))
        extra.glUniform1f(pre.uniformLocation("focal_y"), float(focal_y))
        extra.glUniform1f(pre.uniformLocation("tan_fov_x"), float(tan_fov_x))
        extra.glUniform1f(pre.uniformLocation("tan_fov_y"), float(tan_fov_y))
        extra.glUniform1f(pre.uniformLocation("cam_near"), float(camera.near))
        extra.glUniform1f(pre.uniformLocation("cam_far"), float(camera.far))
        extra.glUniform1f(pre.uniformLocation("scale_modifier"), float(splat.scale_modifier))
        extra.glUniform1f(pre.uniformLocation("opacity_modifier"), float(splat.opacity_modifier))
        extra.glUniform1f(pre.uniformLocation("max_screen_radius"), float(self._max_screen_radius_px))
        extra.glUniform1i(pre.uniformLocation("active_sh_degree"), int(active_sh_degree))
        extra.glUniform1ui(pre.uniformLocation("sh_rest_stride_u32"), int(res.sh_rest_stride_u32))
        extra.glDispatchCompute((res.count + 255) // 256, 1, 1)
        extra.glMemoryBarrier(_GL_SHADER_STORAGE_BARRIER_BIT)
        pre.release()
        res.last_preprocess_geom_key = self._preprocess_geom_key(
            splat,
            model_tuple=model_tuple,
            camera=camera,
            viewport_size=(width, height),
        )

    def _draw_splat_mode(
        self,
        res: _GaussianGpuResource,
        splat: ViewportGaussianSplat,
        *,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        view_np: np.ndarray,
        model_tuple: Mat44Tuple,
        model_qmat: QMatrix4x4,
        camera: ViewportCamera,
        viewport_size: tuple[int, int],
    ) -> None:
        assert (
            self._extra is not None
            and self._preprocess_program is not None
            and self._splat_program is not None
            and self._splat_vao is not None
        )
        if res.count <= 0:
            return
        width, height = max(1, int(viewport_size[0])), max(1, int(viewport_size[1]))

        model_np = np.asarray(model_tuple, dtype=np.float32).reshape(4, 4)
        vm_np = view_np @ model_np
        vm_row2 = vm_np[2, :3]

        order, order_version = res.sorter.request_order(
            vm_row2,
            synchronous=self._use_synchronous_sort(),
        )
        if order_version != res.uploaded_order_version:
            order_bytes = order.tobytes()
            res.sorted_idx_buf.bind()
            res.sorted_idx_buf.write(0, order_bytes, len(order_bytes))
            res.sorted_idx_buf.release()
            res.uploaded_order_version = order_version

        # Stage 1: Compute preprocess (frustum culling + EWA 2D covariance + SH evaluation)
        self._dispatch_preprocess(
            res,
            splat,
            projection=projection,
            view=view,
            model_tuple=model_tuple,
            model_qmat=model_qmat,
            camera=camera,
            viewport_size=(width, height),
            active_sh_degree=int(min(splat.sh_degree, res.sh_degree)),
        )

        # Stage 2: Depth-tested, premultiplied-alpha back-to-front instanced screen quads
        extra = self._extra
        extra.glEnable(_GL_DEPTH_TEST)
        extra.glDepthFunc(_GL_LESS)
        extra.glDepthMask(False)
        extra.glEnable(_GL_BLEND)
        extra.glBlendEquation(_GL_FUNC_ADD)
        extra.glBlendFuncSeparate(_GL_ONE, _GL_ONE_MINUS_SRC_ALPHA, _GL_ONE, _GL_ONE_MINUS_SRC_ALPHA)

        extra.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 5, res.screen_buf.bufferId())
        extra.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 6, res.sorted_idx_buf.bufferId())

        prog = self._splat_program
        prog.bind()
        extra.glUniform2f(
            prog.uniformLocation("inv_viewport_half"),
            2.0 / float(width),
            2.0 / float(height),
        )
        self._splat_vao.bind()
        try:
            extra.glDrawArraysInstanced(_GL_TRIANGLE_STRIP, 0, 4, res.count)
        finally:
            self._splat_vao.release()
            prog.release()

    def pick_pixel(
        self,
        splats: tuple[ViewportGaussianSplat, ...],
        *,
        pixel_x: int,
        pixel_y: int,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        camera: ViewportCamera,
        viewport_size: tuple[int, int],
        preview_by_object: Mapping[str, Mat44Tuple] = (),  # type: ignore[assignment]
        max_depth01: float = 1.0,
        transmittance_threshold: float = _DEFAULT_MEDIAN_TRANSMITTANCE,
    ) -> GaussianPixelPick | None:
        """Compute exact single-pixel median depth (T <= threshold) across all visible 3DGS entities.

        ``(pixel_x, pixel_y)`` are Qt top-left framebuffer coordinates. Returns ``None`` if no
        splats accumulate transmittance ``<= transmittance_threshold`` in front of ``max_depth01``.
        """
        if (
            not self._compute_available
            or self._extra is None
            or self._pick_program is None
            or self._pick_buf is None
        ):
            return None
        width, height = max(1, int(viewport_size[0])), max(1, int(viewport_size[1]))
        if pixel_x < 0 or pixel_x >= width or pixel_y < 0 or pixel_y >= height:
            return None
        if not math.isfinite(max_depth01) or max_depth01 <= 0.0:
            return None

        active_ids = {splat.splat_id for splat in splats}
        self._prune_stale(active_ids)
        visible_splats = [splat for splat in splats if splat.visible]
        if not visible_splats:
            return None

        # Convert Qt top-left framebuffer pixel to OpenGL bottom-left pixel center.
        gl_x = max(0, min(width - 1, int(pixel_x)))
        gl_y = max(0, min(height - 1, height - 1 - int(pixel_y)))
        query_px_x = float(gl_x) + 0.5
        query_px_y = float(gl_y) + 0.5

        self._pick_buf.bind()
        self._pick_buf.write(0, _PICK_HEADER_ZERO, _PICK_HEADER_BYTES)
        self._pick_buf.release()

        extra = self._extra
        pick_prog = self._pick_program
        pv_qmat = projection * view

        for splat in visible_splats:
            res = self._ensure_resource(splat)
            if res.count <= 0:
                continue
            model_tuple = splat.model_xform
            preview = preview_by_object.get(splat.object_name) if preview_by_object else None
            if preview is not None:
                model_tuple = _mat44_mul_row_major(preview, model_tuple)
            model_qmat = _qmatrix4x4_from_row_major(model_tuple)

            point_mode = splat.display_mode == "point"
            if not point_mode:
                geom_key = self._preprocess_geom_key(
                    splat,
                    model_tuple=model_tuple,
                    camera=camera,
                    viewport_size=(width, height),
                )
                if res.last_preprocess_geom_key != geom_key:
                    self._dispatch_preprocess(
                        res,
                        splat,
                        projection=projection,
                        view=view,
                        model_tuple=model_tuple,
                        model_qmat=model_qmat,
                        camera=camera,
                        viewport_size=(width, height),
                        active_sh_degree=0,
                    )

            extra.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 0, res.pos_opa_buf.bufferId())
            extra.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 5, res.screen_buf.bufferId())
            extra.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 6, self._pick_buf.bufferId())

            pick_prog.bind()
            extra.glUniform1ui(pick_prog.uniformLocation("splat_count"), res.count)
            extra.glUniform1ui(pick_prog.uniformLocation("object_id"), int(splat.object_id))
            extra.glUniform1ui(pick_prog.uniformLocation("max_hits"), _MAX_PICK_HITS)
            extra.glUniform1i(pick_prog.uniformLocation("pick_mode"), 1 if point_mode else 0)
            extra.glUniform2f(pick_prog.uniformLocation("viewport_size"), float(width), float(height))
            extra.glUniform2f(pick_prog.uniformLocation("query_px"), query_px_x, query_px_y)
            extra.glUniform1f(pick_prog.uniformLocation("max_depth01"), float(max_depth01))
            extra.glUniform1f(pick_prog.uniformLocation("opacity_modifier"), float(splat.opacity_modifier))
            extra.glUniform1f(
                pick_prog.uniformLocation("point_radius_px"),
                _DEFAULT_POINT_SIZE_PX * 0.5,
            )
            if point_mode:
                pick_prog.setUniformValue("mvp", pv_qmat * model_qmat)
            extra.glDispatchCompute((res.count + 255) // 256, 1, 1)
            extra.glMemoryBarrier(_GL_SHADER_STORAGE_BARRIER_BIT)
            pick_prog.release()

        extra.glMemoryBarrier(_GL_BUFFER_UPDATE_BARRIER_BIT | _GL_SHADER_STORAGE_BARRIER_BIT)

        header_raw = (ctypes.c_ubyte * _PICK_HEADER_BYTES)()
        self._pick_buf.bind()
        try:
            ok = self._pick_buf.read(
                0,
                shiboken6.VoidPtr(ctypes.addressof(header_raw), _PICK_HEADER_BYTES, True),
                _PICK_HEADER_BYTES,
            )
            if not ok:
                return None
            hit_count, _overflow_count, _, _ = struct.unpack("<4I", bytes(header_raw))
            if hit_count == 0:
                return None
            stored = min(int(hit_count), _MAX_PICK_HITS)
            nbytes = stored * _PICK_HIT_BYTES
            hits_raw = (ctypes.c_ubyte * nbytes)()
            ok = self._pick_buf.read(
                _PICK_HEADER_BYTES,
                shiboken6.VoidPtr(ctypes.addressof(hits_raw), nbytes, True),
                nbytes,
            )
            if not ok:
                return None
        finally:
            self._pick_buf.release()

        hits_u8 = np.frombuffer(hits_raw, dtype=np.uint8).reshape(stored, _PICK_HIT_BYTES)
        depths = hits_u8[:, 0:4].view(np.float32).reshape(stored)
        alphas = hits_u8[:, 4:8].view(np.float32).reshape(stored)
        obj_ids = hits_u8[:, 8:12].view(np.uint32).reshape(stored)

        order = np.argsort(depths, kind="mergesort")
        depths_s = depths[order]
        alphas_s = np.clip(alphas[order].astype(np.float64, copy=False), 0.0, 1.0)
        obj_ids_s = obj_ids[order]

        trans = np.cumprod(1.0 - alphas_s)
        crossing = np.flatnonzero(trans <= float(transmittance_threshold))
        if crossing.size == 0:
            return None
        idx = int(crossing[0])
        return GaussianPixelPick(
            depth01=float(depths_s[idx]),
            object_id=int(obj_ids_s[idx]),
            transmittance=float(trans[idx]),
            hit_count=int(hit_count),
        )

    def draw(
        self,
        splats: tuple[ViewportGaussianSplat, ...],
        *,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        camera: ViewportCamera,
        viewport_size: tuple[int, int],
        preview_by_object: Mapping[str, Mat44Tuple] = (),  # type: ignore[assignment]
    ) -> None:
        active_ids = {splat.splat_id for splat in splats}
        self._prune_stale(active_ids)
        visible_splats = [splat for splat in splats if splat.visible]
        if not visible_splats or self._functions is None:
            return

        # QMatrix4x4.data() returns 16 column-major floats; transpose to row-major mathematical matrix.
        view_np = np.asarray(view.data(), dtype=np.float32).reshape(4, 4).T

        # Order multiple 3DGS entities back-to-front by world bounding center depth.
        ordered: list[tuple[float, ViewportGaussianSplat, Mat44Tuple]] = []
        for splat in visible_splats:
            model_tuple = splat.model_xform
            preview = preview_by_object.get(splat.object_name) if preview_by_object else None
            if preview is not None:
                model_tuple = _mat44_mul_row_major(preview, model_tuple)
            aabb = getattr(splat.data, "core_aabb", None)
            if aabb is not None:
                c_local = np.array(
                    [
                        0.5 * (float(aabb.min[0]) + float(aabb.max[0])),
                        0.5 * (float(aabb.min[1]) + float(aabb.max[1])),
                        0.5 * (float(aabb.min[2]) + float(aabb.max[2])),
                        1.0,
                    ],
                    dtype=np.float32,
                )
            else:
                c_local = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            model_np = np.asarray(model_tuple, dtype=np.float32).reshape(4, 4)
            c_view = view_np @ (model_np @ c_local)
            ordered.append((float(c_view[2]), splat, model_tuple))
        ordered.sort(key=lambda item: item[0])

        for _, splat, model_tuple in ordered:
            res = self._ensure_resource(splat)
            model_qmat = _qmatrix4x4_from_row_major(model_tuple)
            if splat.display_mode == "point" or not self._compute_available:
                self._draw_point_mode(
                    res,
                    splat,
                    projection=projection,
                    view=view,
                    model_qmat=model_qmat,
                )
            else:
                self._draw_splat_mode(
                    res,
                    splat,
                    projection=projection,
                    view=view,
                    view_np=view_np,
                    model_tuple=model_tuple,
                    model_qmat=model_qmat,
                    camera=camera,
                    viewport_size=viewport_size,
                )

    def release(self) -> None:
        self._on_sort_ready = None
        for res in self._resources.values():
            res.destroy()
        self._resources.clear()
        if self._splat_vao is not None and shiboken6.isValid(self._splat_vao):
            self._splat_vao.destroy()
        if self._pick_buf is not None and shiboken6.isValid(self._pick_buf):
            self._pick_buf.destroy()
        for prog in (
            self._preprocess_program,
            self._pick_program,
            self._splat_program,
            self._point_program,
        ):
            if prog is not None and shiboken6.isValid(prog):
                prog.removeAllShaders()
        self._splat_vao = None
        self._pick_buf = None
        self._preprocess_program = None
        self._pick_program = None
        self._splat_program = None
        self._point_program = None
        self._extra = None
        self._functions = None
        self._context = None
        self._compute_available = False


__all__ = ["GaussianPixelPick", "_QtGaussianSplatPass"]
