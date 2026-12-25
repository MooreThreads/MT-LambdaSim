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

"""Scene-independent OpenGL renderer and color presenter for LambdaEngine viewports."""

from __future__ import annotations

import ctypes
import math
import struct
import sys
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Literal

import ektro as ek
import shiboken6
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QMatrix4x4,
    QOpenGLContext,
    QOpenGLExtraFunctions,
    QOpenGLFunctions,
    QPainter,
    QPixmap,
    QVector3D,
    QVector4D,
)
from PySide6.QtWidgets import QWidget
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)

from .box_srt_gizmo import _BOX_FACES, _box_face_quad, _box_wire_segments
from .gizmo import Gizmo
from .gizmo_screen_geometry import (
    _camera_basis,
    project_world_to_screen,
    resolve_gizmo_world_layout,
    visible_rotate_ring_segments,
    world_length_for_screen_pixels,
)
from .material_library import ViewportMaterial, ViewportMaterialLibrary
from .ogl_material_library import OpenGLMaterialRuntime
from .ogl_shader_library import OpenGLShaderLibrary
from .viewport_coordinate_gnomon import (
    ViewportCoordinateGnomon,
    ViewportCoordinateGnomonSnapshot,
)
from .viewport_grid import QtViewportGrid
from .viewport_opaque_batches import _OpaqueBatch
from .viewport_renderer import (
    EMPTY_GIZMO_SNAPSHOT,
    BoxFaceHandle,
    GizmoHandle,
    Mat44Tuple,
    PositionUploadPolicy,
    Vec3Tuple,
    ViewportCamera,
    ViewportColorFrame,
    ViewportGizmoRecord,
    ViewportGizmoSnapshot,
    ViewportLightGizmoRecord,
    ViewportMeshRecord,
    ViewportMeshSource,
    ViewportMeshTransform,
    ViewportParticleCloud,
    ViewportRenderSnapshot,
    _gizmo_axes,
    _identity_mat44,
)
from .viewport_vertex_staging import stage_vertex_positions


class PickIdCodec:
    """Encode and decode integer object/view pick tokens in RGBA8 pixels."""

    _MAX_OBJECT_ID = 0xFF
    _MAX_VIEW_CODE = 0xFFFFFF

    @classmethod
    def encode(
        cls,
        object_id: int,
        view_id: int | None,
    ) -> tuple[int, int, int, int]:
        object_value = cls._require_byte(object_id, "object_id")
        if object_value == 0:
            raise ValueError("object_id must be within 1..255")
        if view_id is None:
            view_code = 0
        else:
            if isinstance(view_id, bool) or not isinstance(view_id, int):
                raise TypeError("view_id must be an integer or None")
            if view_id < 0 or view_id >= cls._MAX_VIEW_CODE:
                raise ValueError("view_id must be within 0..16777214")
            view_code = view_id + 1
        return (
            (view_code >> 16) & 0xFF,
            (view_code >> 8) & 0xFF,
            view_code & 0xFF,
            object_value,
        )

    @classmethod
    def decode(
        cls,
        red: int,
        green: int,
        blue: int,
        alpha: int,
    ) -> tuple[int, int | None] | None:
        channels = tuple(
            cls._require_byte(value, name)
            for value, name in zip(
                (red, green, blue, alpha),
                ("red", "green", "blue", "alpha"),
                strict=True,
            )
        )
        red_value, green_value, blue_value, object_id = channels
        view_code = (red_value << 16) | (green_value << 8) | blue_value
        if object_id == 0 and view_code == 0:
            return None
        if object_id == 0:
            raise ValueError("Pick ID alpha=0 is reserved for background")
        return (
            object_id,
            None if view_code == 0 else view_code - 1,
        )

    @staticmethod
    def _require_byte(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if not 0 <= value <= 0xFF:
            raise ValueError(f"{name} must be within 0..255")
        return value


_GL_COLOR_BUFFER_BIT = 0x00004000
_GL_COLOR = 0x1800
_GL_COLOR_ATTACHMENT0 = 0x8CE0
_GL_DEPTH = 0x1801
_GL_DEPTH_COMPONENT = 0x00001902
_GL_DEPTH_BUFFER_BIT = 0x00000100
_GL_DEPTH_ATTACHMENT = 0x8D00
_GL_DEPTH_TEST = 0x0B71
_GL_DEPTH_WRITEMASK = 0x0B72
_GL_DEPTH_FUNC = 0x0B74
_GL_LEQUAL = 0x0203
_GL_LINE_WIDTH = 0x0B21
_GL_CURRENT_PROGRAM = 0x8B8D
_GL_ARRAY_BUFFER = 0x8892
_GL_ARRAY_BUFFER_BINDING = 0x8894
_GL_VERTEX_ARRAY_BINDING = 0x85B5
_GL_DITHER = 0x0BD0
_GL_BLEND = 0x0BE2
_GL_FUNC_ADD = 0x8006
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_BLEND_SRC_RGB = 0x80C9
_GL_BLEND_DST_RGB = 0x80C8
_GL_BLEND_SRC_ALPHA = 0x80CB
_GL_BLEND_DST_ALPHA = 0x80CA
_GL_ZERO = 0
_GL_ONE = 1
_GL_ACTIVE_TEXTURE = 0x84E0
_GL_DRAW_FRAMEBUFFER_BINDING = 0x8CA6
_GL_FRAMEBUFFER = 0x8D40
_GL_FRAMEBUFFER_COMPLETE = 0x8CD5
_GL_FRAMEBUFFER_SRGB = 0x8DB9
_GL_FLOAT = 0x1406
_GL_VIEWPORT = 0x0BA2
_GL_LINES = 0x0001
_GL_POINTS = 0x0000
_GL_PROGRAM_POINT_SIZE = 0x8642
_GL_NEAREST = 0x2600
_GL_CLAMP_TO_EDGE = 0x812F
_GL_R8UI = 0x8232
_GL_RED_INTEGER = 0x8D94
_GL_RGBA_INTEGER = 0x8D99
_GL_TEXTURE_2D = 0x0DE1
_GL_TEXTURE0 = 0x84C0
_GL_TEXTURE_BINDING_2D = 0x8069
_GL_TEXTURE_MAG_FILTER = 0x2800
_GL_TEXTURE_MIN_FILTER = 0x2801
_GL_TEXTURE_WRAP_S = 0x2802
_GL_TEXTURE_WRAP_T = 0x2803
_GL_TRIANGLES = 0x0004
_GL_UNSIGNED_BYTE = 0x1401
_GL_UNSIGNED_INT = 0x1405
_GL_LESS = 0x0201
_GL_EQUAL = 0x0202
_GL_SCISSOR_TEST = 0x0C11
_GL_COLOR_WRITEMASK = 0x0C23
_GL_R32UI = 0x8236
_GL_RGBA8UI = 0x8D7C
_GL_READ_ONLY = 0x88B8
_GL_WRITE_ONLY = 0x88B9
_GL_READ_WRITE = 0x88BA
_GL_SAMPLER_BINDING = 0x8919
_GL_IMAGE_BINDING_NAME = 0x8F3A
_GL_IMAGE_BINDING_LEVEL = 0x8F3B
_GL_IMAGE_BINDING_LAYERED = 0x8F3C
_GL_IMAGE_BINDING_LAYER = 0x8F3D
_GL_IMAGE_BINDING_ACCESS = 0x8F3E
_GL_IMAGE_BINDING_FORMAT = 0x906E
_GL_SHADER_IMAGE_ACCESS_BARRIER_BIT = 0x0020
_GL_TEXTURE_FETCH_BARRIER_BIT = 0x0008
_GL_FRAMEBUFFER_BARRIER_BIT = 0x0400
_LAMBERT_LIGHT_DIRECTION = (-0.35, 0.65, 0.68)
_CLICK_THRESHOLD_PIXELS = 4.0


def _gl_scalar(value: object) -> int:
    if isinstance(value, (tuple, list)):
        if not value:
            raise RuntimeError("OpenGL integer query returned no values")
        return int(value[0])
    return int(value)


@dataclass
class _QtTexturedMeshGpuResource:
    """一个 Geometry 共享的 vertex-domain 纹理 OpenGL 资源。"""

    position_buffer: QOpenGLBuffer
    triangle_index_buffer: QOpenGLBuffer
    uv_buffer: QOpenGLBuffer
    vertex_array: QOpenGLVertexArrayObject
    triangle_index_count: int
    uv_attribute: str
    vertex_position_count: int
    # 每帧 staging 复用的 vertex Position scratch；该资源独占，创建后尺寸固定。
    staged_positions: object | None = None


@dataclass
class _QtMeshGpuResource:
    """Qt 所有的静态 indexed mesh GPU 资源。"""

    key: tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]]
    position_buffer: QOpenGLBuffer
    triangle_index_buffer: QOpenGLBuffer
    edge_index_buffer: QOpenGLBuffer
    vertex_array: QOpenGLVertexArrayObject
    position_count: int
    triangle_index_count: int
    edge_index_count: int
    textured: _QtTexturedMeshGpuResource | None = None
    triangle_primitive_offsets: tuple[int, ...] = ()
    edge_primitive_offsets: tuple[int, ...] = ()
    piece_transform_id_buffer: QOpenGLBuffer | None = None
    borrowed_mesh_buffers: bool = False
    instance_count: int = 0
    first_index: int = 0
    first_edge_index: int = 0
    compacted: bool = False


_PickDrawInfo = tuple[int, ViewportMeshRecord, _QtMeshGpuResource, int, int, int]


class _QtObjectIdPass:
    """管理 Qt OpenGL Object-ID FBO、渲染和单像素读取。"""

    def __init__(self) -> None:
        self._functions: QOpenGLExtraFunctions | None = None
        self._program: QOpenGLShaderProgram | None = None
        self._framebuffer: QOpenGLFramebufferObject | None = None
        self._color_texture: QOpenGLTexture | None = None
        self._depth_texture: QOpenGLTexture | None = None
        self._width = 1
        self._height = 1
        self._initialized = False
        self._auxiliary_key: tuple[object, ...] | None = None
        self._shader_library: OpenGLShaderLibrary | None = None
        self._ordered_program: QOpenGLShaderProgram | None = None
        self._ordered_rigid_program: QOpenGLShaderProgram | None = None
        self._resolve_program: QOpenGLShaderProgram | None = None
        self._ordered_context: QOpenGLContext | None = None
        self._get_booleanv: Callable[[int, object], None] | None = None
        self._coverage_texture: QOpenGLTexture | None = None
        self._winner_rank_texture: QOpenGLTexture | None = None
        self._coverage_framebuffer: QOpenGLFramebufferObject | None = None
        self._rank_clear_framebuffer: QOpenGLFramebufferObject | None = None
        self._pick_tokens_texture: QOpenGLTexture | None = None
        self._token_width: int = 0
        self._token_count: int = 0
        self._token_length: int = 0
        self._ordered_records: tuple[ViewportMeshRecord, ...] | None = None
        self._ordered_batches: tuple[_OpaqueBatch, ...] = ()
        self._ordered_plan_key: tuple[object, ...] | None = None
        self._ordered_remaining: tuple[_PickDrawInfo, ...] = ()
        self._drawable_indices: tuple[int, ...] = ()
        self._tokens_dirty: bool = True

    def initialize(
        self,
        program: QOpenGLShaderProgram,
        *,
        rigid_program: QOpenGLShaderProgram,
        shader_library: OpenGLShaderLibrary,
    ) -> None:
        if self._initialized:
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            raise RuntimeError("Object-ID Pass 需要当前 Qt OpenGL context")

        functions = context.extraFunctions()
        functions.initializeOpenGLFunctions()
        self._functions = functions
        self._program = program
        self._rigid_program = rigid_program
        self._shader_library = shader_library
        self._ordered_context = context
        self._initialized = True
        self.resize(self._width, self._height)

    def resize(self, width: int, height: int) -> None:
        """按实际像素尺寸重建整数颜色附件和深度附件。"""

        if not self._initialized:
            return
        self._width = max(1, int(width))
        self._height = max(1, int(height))
        self._destroy_framebuffer()
        self._create_framebuffer()

    def render(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        resources: dict[
            tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]],
            _QtMeshGpuResource,
        ],
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        restore_framebuffer: int = 0,
        batches: tuple[_OpaqueBatch, ...] = (),
        covered: frozenset[int] = frozenset(),
    ) -> None:
        """Select the explicitly supported ordered path, otherwise retain legacy draws."""
        self._require_ready()
        context = QOpenGLContext.currentContext()
        if not batches or context.format().version() < (4, 3):
            return self._render_legacy(snapshot, camera, resources,
                preview_xforms=preview_xforms, restore_framebuffer=restore_framebuffer)
        if context is not self._ordered_context:
            raise RuntimeError("Object-ID resources require their owning GL context")
        functions = self._functions
        pick_batches, remaining, drawable_indices = self._prepare_ordered_plan(
            snapshot, resources, batches, covered)
        count = len(snapshot.records)
        maximum = int(functions.glGetIntegerv(0x0D33))  # GL_MAX_TEXTURE_SIZE
        width = min(1024, maximum, count)
        height = (count + width - 1) // width
        limits = ((0x8F38, 3), (0x90CE, 1), (0x91BD, 3), (0x91BC, 1), (0x90EB, 64))
        supported = all(int(functions.glGetIntegerv(token)) >= minimum for token, minimum in limits)
        supported = supported and all(int(functions.glGetIntegeri_v(0x91BF, axis)) >= 8 for axis in (0, 1))
        supported = supported and all(int(functions.glGetIntegeri_v(0x91BE, axis)) >= groups
                                     for axis, groups in enumerate(((self._width + 7) // 8, (self._height + 7) // 8)))
        if (not pick_batches or 2 * (len(pick_batches) + len(remaining)) + 1 >= len(drawable_indices)
                or not supported or count > 0xFFFFFFFF or height > maximum
                or max(self._width, self._height) > maximum):
            return self._render_legacy(snapshot, camera, resources,
                preview_xforms=preview_xforms, restore_framebuffer=restore_framebuffer)
        state = self._capture_ordered_state()
        if (state["depth_func"] != _GL_LESS or functions.glIsEnabled(_GL_SCISSOR_TEST)
                or not all(state["color_mask"])):
            return self._render_legacy(snapshot, camera, resources,
                preview_xforms=preview_xforms, restore_framebuffer=restore_framebuffer)
        try:
            functions.glActiveTexture(_GL_TEXTURE0)
            self._ensure_ordered_programs()
            self._ensure_ordered_targets()
            self._prepare_pick_tokens(snapshot, drawable_indices)
            functions.glDisable(_GL_BLEND)
            functions.glDisable(_GL_DITHER)
            functions.glDisable(_GL_FRAMEBUFFER_SRGB)
            functions.glEnable(_GL_DEPTH_TEST)
            functions.glDepthMask(True)
            functions.glViewport(0, 0, self._width, self._height)
            functions.glBindFramebuffer(_GL_FRAMEBUFFER, self._rank_clear_framebuffer.handle())
            functions.glDrawBuffers(1, [_GL_COLOR_ATTACHMENT0])
            functions.glClearBufferuiv(_GL_COLOR, 0, [0xFFFFFFFF, 0, 0, 0])
            functions.glBindFramebuffer(_GL_FRAMEBUFFER, self._coverage_framebuffer.handle())
            functions.glDrawBuffers(1, [_GL_COLOR_ATTACHMENT0])
            functions.glClearBufferuiv(_GL_COLOR, 0, [0, 0, 0, 0])
            functions.glClearBufferfv(_GL_DEPTH, 0, [1.0])
            functions.glBindImageTexture(0, self._winner_rank_texture.textureId(), 0, False, 0, _GL_READ_WRITE, _GL_R32UI)
            self._draw_pick_phase(snapshot, camera, pick_batches, remaining, preview_xforms=preview_xforms, stage=0)
            self._draw_pick_phase(snapshot, camera, pick_batches, remaining, preview_xforms=preview_xforms, stage=1)
            self._resolve_pick_ids()
            error = functions.glGetError()
            if error:
                raise RuntimeError(f"ordered Object-ID rendering failed with GL error {error:#x}")
        finally:
            self._restore_ordered_state(state, restore_framebuffer=restore_framebuffer)

    def _prepare_ordered_plan(
        self,
        snapshot: ViewportRenderSnapshot,
        resources: dict[
            tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]],
            _QtMeshGpuResource,
        ],
        batches: tuple[_OpaqueBatch, ...],
        covered: frozenset[int],
    ) -> tuple[tuple[_OpaqueBatch, ...], tuple[_PickDrawInfo, ...], tuple[int, ...]]:
        pick_batches = tuple(batch for batch in batches if batch.records[0].object_id != 0)
        layout = tuple((id(batch), batch.pick_record_indices) for batch in pick_batches)
        if self._ordered_records is snapshot.records:
            live = tuple((rank, id(resources[_source_cache_key(record.source)]),
                          *_source_draw_range(record.source, resources[_source_cache_key(record.source)],
                                              primitive_size=3, label="triangle"))
                         for rank, record, *_ in self._ordered_remaining)
            if self._ordered_plan_key == (layout, live):
                return self._ordered_batches, self._ordered_remaining, self._drawable_indices
        remaining = []
        for rank, record in enumerate(snapshot.records):
            if rank in covered or not record.visible or record.object_id == 0:
                continue
            resource = resources[_source_cache_key(record.source)]
            node, first, count = _source_draw_range(record.source, resource, primitive_size=3, label="triangle")
            if count > 0:
                remaining.append((rank, record, resource, node, first, count))
        self._ordered_remaining = tuple(remaining)
        self._drawable_indices = tuple(sorted(
            [index for batch in pick_batches for index in batch.pick_record_indices]
            + [item[0] for item in remaining]))
        live = tuple((rank, id(resource), node, first, count) for rank, _, resource, node, first, count in remaining)
        self._ordered_plan_key = (layout, live)
        self._ordered_records = snapshot.records
        self._ordered_batches = pick_batches
        self._tokens_dirty = True
        return pick_batches, self._ordered_remaining, self._drawable_indices

    def _ensure_ordered_programs(
        self,
    ) -> None:
        if self._resolve_program is not None:
            return
        self._ordered_program = self._shader_library.get_program("object_id_instanced")
        self._ordered_rigid_program = self._shader_library.get_program("object_id_instanced_rigid")
        source = Path(__file__).resolve().parent.parent / "engine_asset/ogl/shader/object_id_resolve.comp.glsl"
        program = QOpenGLShaderProgram()
        if not program.addShaderFromSourceCode(QOpenGLShader.Compute, source.read_text()):
            raise RuntimeError(f"Object-ID compute compile failed: path={source} {program.log()}")
        if not program.link():
            raise RuntimeError(f"Object-ID compute link failed: path={source} {program.log()}")
        self._resolve_program = program

    def _ensure_ordered_targets(
        self,
    ) -> None:
        if self._coverage_framebuffer is not None and self._rank_clear_framebuffer is not None:
            return
        self._destroy_ordered_targets()
        functions = self._functions
        for name, format_, type_ in (
            ("_coverage_texture", QOpenGLTexture.TextureFormat.R8U, QOpenGLTexture.PixelType.UInt8),
            ("_winner_rank_texture", QOpenGLTexture.TextureFormat.R32U, QOpenGLTexture.PixelType.UInt32),
        ):
            texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            setattr(self, name, texture)
            texture.setFormat(format_)
            texture.setSize(self._width, self._height)
            texture.setMipLevels(1)
            texture.allocateStorage(QOpenGLTexture.PixelFormat.Red_Integer, type_)
            texture.setMinMagFilters(QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest)
        for name, texture, depth in (
            ("_coverage_framebuffer", self._coverage_texture, self._depth_texture),
            ("_rank_clear_framebuffer", self._winner_rank_texture, None),
        ):
            format_ = QOpenGLFramebufferObjectFormat()
            format_.setAttachment(QOpenGLFramebufferObject.Attachment.NoAttachment)
            format_.setSamples(0)
            framebuffer = QOpenGLFramebufferObject(QSize(self._width, self._height), format_)
            setattr(self, name, framebuffer)
            if not framebuffer.isValid():
                self._destroy_ordered_targets()
                raise RuntimeError(f"could not create Object-ID {name}")
            default_texture = framebuffer.takeTexture()
            if default_texture:
                functions.glDeleteTextures(1, [default_texture])
            functions.glBindFramebuffer(_GL_FRAMEBUFFER, framebuffer.handle())
            functions.glFramebufferTexture2D(_GL_FRAMEBUFFER, _GL_COLOR_ATTACHMENT0, _GL_TEXTURE_2D, texture.textureId(), 0)
            if depth is not None:
                functions.glFramebufferTexture2D(_GL_FRAMEBUFFER, _GL_DEPTH_ATTACHMENT, _GL_TEXTURE_2D, depth.textureId(), 0)
            functions.glDrawBuffers(1, [_GL_COLOR_ATTACHMENT0])
            status = functions.glCheckFramebufferStatus(_GL_FRAMEBUFFER)
            if status != _GL_FRAMEBUFFER_COMPLETE:
                self._destroy_ordered_targets()
                raise RuntimeError(f"Object-ID {name} incomplete: {status:#x}")

    def _prepare_pick_tokens(
        self,
        snapshot: ViewportRenderSnapshot,
        drawable_indices: tuple[int, ...],
    ) -> None:
        if not self._tokens_dirty:
            return
        count = len(snapshot.records)
        width = min(1024, int(self._functions.glGetIntegerv(0x0D33)), count)
        height = (count + width - 1) // width
        length = width * height
        if self._pick_tokens_texture is not None and (width != self._token_width or length != self._token_length):
            self._pick_tokens_texture.destroy()
            shiboken6.delete(self._pick_tokens_texture)
            self._pick_tokens_texture = None
        if self._pick_tokens_texture is None:
            texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            self._pick_tokens_texture = texture
            texture.setFormat(QOpenGLTexture.TextureFormat.RGBA8U)
            texture.setSize(width, height)
            texture.setMipLevels(1)
            texture.allocateStorage(QOpenGLTexture.PixelFormat.RGBA_Integer, QOpenGLTexture.PixelType.UInt8)
            texture.setMinMagFilters(QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest)
        payload = bytearray(length * 4)
        for ordinal in drawable_indices:
            record = snapshot.records[ordinal]
            payload[ordinal * 4:ordinal * 4 + 4] = bytes(PickIdCodec.encode(record.object_id, record.view_id))
        self._pick_tokens_texture.bind()
        data = (ctypes.c_ubyte * len(payload)).from_buffer(payload)
        self._functions.glTexSubImage2D(_GL_TEXTURE_2D, 0, 0, 0, width, height,
            _GL_RGBA_INTEGER, _GL_UNSIGNED_BYTE, shiboken6.VoidPtr(ctypes.addressof(data)))
        self._token_width, self._token_count, self._token_length = width, count, length
        self._tokens_dirty = False

    def _draw_pick_phase(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        batches: tuple[_OpaqueBatch, ...],
        remaining: tuple[_PickDrawInfo, ...],
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...],
        stage: int,
    ) -> None:
        assert stage in (0, 1)
        functions = self._functions
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, self._coverage_framebuffer.handle())
        functions.glDrawBuffers(1, [_GL_COLOR_ATTACHMENT0 if stage == 0 else 0])
        functions.glDepthFunc(_GL_LESS if stage == 0 else _GL_EQUAL)
        functions.glDepthMask(stage == 0)
        projection, view = _camera_matrices(camera, self._width, self._height)
        program = self._ordered_rigid_program
        program.bind()
        program.setUniformValue("projection", projection)
        program.setUniformValue("view", view)
        functions.glUniform1i(program.uniformLocation("pick_stage"), stage)
        functions.glUniform1i(program.uniformLocation("use_piece_transform_id"), 1)
        for batch in batches:
            batch.pick_vertex_array.bind()
            functions.glDrawElementsInstanced(_GL_TRIANGLES, batch.resource.triangle_index_count,
                _GL_UNSIGNED_INT, shiboken6.VoidPtr(batch.resource.first_index * 4), batch.resource.instance_count)
        state = snapshot.transform_state
        transforms = (_resolve_compat_callable("_transform_map", _transform_map)(snapshot) if any(
            state is None or record.object_id not in state._record_owners for _, record, *_ in remaining) else {})
        previews = dict(preview_xforms)
        for rank, record, resource, node_id, first, count in remaining:
            rigid = state is not None and record.object_id in state._record_owners
            program = self._ordered_rigid_program if rigid else self._ordered_program
            program.bind()
            program.setUniformValue("projection", projection)
            program.setUniformValue("view", view)
            functions.glUniform1i(program.uniformLocation("pick_stage"), stage)
            functions.glUniform1ui(program.uniformLocation("draw_pick_rank"), rank)
            if rigid:
                functions.glUniform1i(program.uniformLocation("use_piece_transform_id"), 0)
                functions.glUniform1ui(program.uniformLocation("draw_transform_id"), state.matrix_id_for(record))
            else:
                transform = transforms.get((record.object_id, record.geometry_id, record.view_id))
                if transform is None:
                    transform = ViewportMeshTransform(object_id=record.object_id, geometry_id=record.geometry_id,
                        view_id=record.view_id, parent_xform=record.parent_xform)
                parent = transform.parent_xform
                if record.object_name in previews:
                    parent = _mat44_multiply(previews[record.object_name], parent)
                if node_id >= len(transform.xform_palette):
                    raise ValueError("PointXformNodeId is outside the xform palette length")
                program.setUniformValue("model", _qmatrix4x4(_mat44_multiply(parent, transform.xform_palette[node_id])))
            resource.vertex_array.bind()
            resource.triangle_index_buffer.bind()
            functions.glDrawElements(_GL_TRIANGLES, count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(first * 4))

    def _resolve_pick_ids(
        self,
    ) -> None:
        functions = self._functions
        functions.glMemoryBarrier(_GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)
        functions.glBindImageTexture(0, self._winner_rank_texture.textureId(), 0, False, 0, _GL_READ_ONLY, _GL_R32UI)
        functions.glBindImageTexture(1, self._coverage_texture.textureId(), 0, False, 0, _GL_READ_ONLY, _GL_R8UI)
        functions.glBindImageTexture(2, self._color_texture.textureId(), 0, False, 0, _GL_WRITE_ONLY, _GL_RGBA8UI)
        functions.glActiveTexture(_GL_TEXTURE0)
        functions.glBindSampler(0, 0)
        self._pick_tokens_texture.bind()
        self._resolve_program.bind()
        functions.glUniform1i(self._resolve_program.uniformLocation("pick_tokens"), 0)
        functions.glUniform1ui(self._resolve_program.uniformLocation("token_width"), self._token_width)
        functions.glDispatchCompute((self._width + 7) // 8, (self._height + 7) // 8, 1)
        functions.glMemoryBarrier(_GL_TEXTURE_FETCH_BARRIER_BIT | _GL_FRAMEBUFFER_BARRIER_BIT
                                 | _GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)

    def _capture_ordered_state(
        self,
    ) -> dict[str, object]:
        functions = self._functions
        if self._get_booleanv is None:
            prototype = ctypes.WINFUNCTYPE if sys.platform == "win32" else ctypes.CFUNCTYPE
            self._get_booleanv = prototype(None, ctypes.c_uint, ctypes.POINTER(ctypes.c_ubyte))(
                int(self._ordered_context.getProcAddress("glGetBooleanv")))
        mask = (ctypes.c_ubyte * 4)()
        self._get_booleanv(_GL_COLOR_WRITEMASK, mask)
        active = int(functions.glGetIntegerv(_GL_ACTIVE_TEXTURE))
        functions.glActiveTexture(_GL_TEXTURE0)
        texture = int(functions.glGetIntegerv(_GL_TEXTURE_BINDING_2D))
        functions.glActiveTexture(active)
        return {
            "capabilities": tuple((token, bool(functions.glIsEnabled(token))) for token in
                                  (_GL_DEPTH_TEST, _GL_BLEND, _GL_DITHER, _GL_FRAMEBUFFER_SRGB)),
            "depth_func": int(functions.glGetIntegerv(_GL_DEPTH_FUNC)),
            "depth_mask": bool(functions.glGetBooleanv(_GL_DEPTH_WRITEMASK)),
            "color_mask": tuple(bool(value) for value in mask),
            "program": int(functions.glGetIntegerv(_GL_CURRENT_PROGRAM)),
            "vao": int(functions.glGetIntegerv(_GL_VERTEX_ARRAY_BINDING)),
            "active": active, "texture": texture,
            "sampler": int(functions.glGetIntegeri_v(_GL_SAMPLER_BINDING, 0)),
            "images": tuple(tuple(int(functions.glGetIntegeri_v(token, unit)) for token in (
                _GL_IMAGE_BINDING_NAME, _GL_IMAGE_BINDING_LEVEL, _GL_IMAGE_BINDING_LAYERED,
                _GL_IMAGE_BINDING_LAYER, _GL_IMAGE_BINDING_ACCESS, _GL_IMAGE_BINDING_FORMAT)) for unit in range(3)),
        }

    def _restore_ordered_state(
        self,
        state: dict[str, object],
        *,
        restore_framebuffer: int,
    ) -> None:
        functions = self._functions
        for unit, (name, level, layered, layer, access, format_) in enumerate(state["images"]):
            functions.glBindImageTexture(unit, name, level, bool(layered), layer, access, format_)
        functions.glActiveTexture(_GL_TEXTURE0)
        functions.glBindTexture(_GL_TEXTURE_2D, state["texture"])
        functions.glBindSampler(0, state["sampler"])
        functions.glActiveTexture(state["active"])
        functions.glUseProgram(state["program"])
        functions.glBindVertexArray(state["vao"])
        functions.glDepthFunc(state["depth_func"])
        functions.glDepthMask(state["depth_mask"])
        for token, enabled in state["capabilities"]:
            self._restore_capability(functions, token, enabled)
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, int(restore_framebuffer))
        functions.glViewport(0, 0, self._width, self._height)

    def _destroy_ordered_targets(
        self,
    ) -> None:
        functions = self._functions
        previous = int(functions.glGetIntegerv(_GL_DRAW_FRAMEBUFFER_BINDING))
        for name in ("_coverage_framebuffer", "_rank_clear_framebuffer"):
            framebuffer = getattr(self, name)
            if framebuffer is None:
                continue
            if framebuffer.isValid():
                functions.glBindFramebuffer(_GL_FRAMEBUFFER, framebuffer.handle())
                functions.glFramebufferTexture2D(_GL_FRAMEBUFFER, _GL_COLOR_ATTACHMENT0, _GL_TEXTURE_2D, 0, 0)
                functions.glFramebufferTexture2D(_GL_FRAMEBUFFER, _GL_DEPTH_ATTACHMENT, _GL_TEXTURE_2D, 0, 0)
            if previous == framebuffer.handle():
                previous = 0
            shiboken6.delete(framebuffer)
            setattr(self, name, None)
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, previous)
        for name in ("_coverage_texture", "_winner_rank_texture"):
            texture = getattr(self, name)
            if texture is not None:
                texture.destroy()
                shiboken6.delete(texture)
                setattr(self, name, None)

    def _render_legacy(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        resources: dict[
            tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]],
            _QtMeshGpuResource,
        ],
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        restore_framebuffer: int = 0,
    ) -> None:
        """使用当前快照和相机渲染整张 Object-ID FBO。"""

        self._require_ready()
        assert self._functions is not None
        assert self._program is not None

        functions = self._functions
        previous_depth_test = functions.glIsEnabled(_GL_DEPTH_TEST)
        previous_blend = functions.glIsEnabled(_GL_BLEND)
        previous_dither = functions.glIsEnabled(_GL_DITHER)
        previous_srgb = functions.glIsEnabled(_GL_FRAMEBUFFER_SRGB)

        projection, view = _camera_matrices(
            camera,
            self._width,
            self._height,
        )
        preview_by_object = dict(preview_xforms)
        try:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                self._framebuffer.handle(),
            )
            functions.glViewport(0, 0, self._width, self._height)
            functions.glDisable(_GL_BLEND)
            functions.glDisable(_GL_DITHER)
            functions.glDisable(_GL_FRAMEBUFFER_SRGB)
            functions.glEnable(_GL_DEPTH_TEST)
            functions.glDepthMask(True)
            functions.glClearBufferuiv(
                _GL_COLOR,
                0,
                [0, 0, 0, 0],
            )
            functions.glClearBufferfv(
                _GL_DEPTH,
                0,
                [1.0],
            )

            transforms = _resolve_compat_callable("_transform_map", _transform_map)(snapshot)
            current_program = None
            for record in snapshot.records:
                if not record.visible:
                    continue
                if record.object_id == 0:
                    continue
                key = _source_cache_key(record.source)
                resource = resources[key]
                node_id, first_index, index_count = _source_draw_range(
                    record.source,
                    resource,
                    primitive_size=3,
                    label="triangle",
                )
                if index_count <= 0:
                    continue
                state = snapshot.transform_state
                rigid = state is not None and record.object_id in state._record_owners
                program = self._rigid_program if rigid else self._program
                if program is not current_program:
                    program.bind()
                    program.setUniformValue("projection", projection)
                    program.setUniformValue("view", view)
                    current_program = program
                object_id_location = program.uniformLocation("object_id")
                view_code_location = program.uniformLocation("view_code")
                if rigid:
                    functions.glUniform1i(program.uniformLocation("use_piece_transform_id"), 0)
                    functions.glUniform1ui(
                        program.uniformLocation("draw_transform_id"), state.matrix_id_for(record),
                    )
                else:
                    transform = transforms.get((record.object_id, record.geometry_id, record.view_id))
                    if transform is None:
                        transform = ViewportMeshTransform(
                            object_id=record.object_id, geometry_id=record.geometry_id,
                            view_id=record.view_id, parent_xform=record.parent_xform,
                        )
                    parent = transform.parent_xform
                    preview = preview_by_object.get(record.object_name)
                    if preview is not None:
                        parent = _mat44_multiply(preview, parent)
                    if node_id >= len(transform.xform_palette):
                        raise ValueError("PointXformNodeId is outside the xform palette length")
                    model = _mat44_multiply(parent, transform.xform_palette[node_id])
                    program.setUniformValue("model", _qmatrix4x4(model))
                functions.glUniform1ui(
                    object_id_location,
                    record.object_id,
                )
                view_code = (
                    0
                    if record.view_id is None
                    else record.view_id + 1
                )
                functions.glUniform1ui(
                    view_code_location,
                    view_code,
                )
                resource.vertex_array.bind()
                resource.triangle_index_buffer.bind()
                functions.glDrawElements(
                    _GL_TRIANGLES,
                    index_count,
                    _GL_UNSIGNED_INT,
                    shiboken6.VoidPtr(
                        first_index * ctypes.sizeof(ctypes.c_uint32),
                    ),
                )
                resource.triangle_index_buffer.release()
                resource.vertex_array.release()
            if current_program is not None:
                current_program.release()
        finally:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                int(restore_framebuffer),
            )
            functions.glViewport(0, 0, self._width, self._height)
            self._restore_capability(
                functions,
                _GL_DEPTH_TEST,
                bool(previous_depth_test),
            )
            self._restore_capability(
                functions,
                _GL_BLEND,
                bool(previous_blend),
            )
            self._restore_capability(
                functions,
                _GL_DITHER,
                bool(previous_dither),
            )
            self._restore_capability(
                functions,
                _GL_FRAMEBUFFER_SRGB,
                bool(previous_srgb),
            )

    def read_object_id(
        self,
        x: int,
        y: int,
        *,
        restore_framebuffer: int = 0,
    ) -> int:
        """读取 Qt 左上角像素坐标对应的 SceneObject ID。"""

        return self.read_pick_id(
            x,
            y,
            restore_framebuffer=restore_framebuffer,
        )[3]

    @property
    def color_texture_id(self) -> int:
        """返回全分辨率 RGBA8UI Object-ID texture。"""

        self._require_ready()
        assert self._color_texture is not None
        return int(self._color_texture.textureId())

    @property
    def size(self) -> tuple[int, int]:
        """返回 Object-ID texture 的全分辨率尺寸。"""

        self._require_ready()
        return self._width, self._height

    def read_pick_id(
        self,
        x: int,
        y: int,
        *,
        restore_framebuffer: int = 0,
    ) -> tuple[int, int, int, int]:
        """读取 Qt 左上角像素坐标对应的 RGBA Pick ID。"""

        self._require_ready()
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError("像素 x 必须是整数")
        if isinstance(y, bool) or not isinstance(y, int):
            raise TypeError("像素 y 必须是整数")
        assert self._functions is not None

        functions = self._functions
        gl_x, gl_y = _qt_to_gl_pixel(
            x,
            y,
            self._width,
            self._height,
        )
        value = (ctypes.c_ubyte * 4)()
        try:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                self._framebuffer.handle(),
            )
            functions.glReadPixels(
                gl_x,
                gl_y,
                1,
                1,
                _GL_RGBA_INTEGER,
                _GL_UNSIGNED_BYTE,
                shiboken6.VoidPtr(
                    ctypes.addressof(value),
                    ctypes.sizeof(value),
                    True,
                ),
            )
        finally:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                int(restore_framebuffer),
            )
        return tuple(int(channel) for channel in value)

    def read_depth(
        self,
        x: int,
        y: int,
        *,
        restore_framebuffer: int = 0,
    ) -> float:
        """读取当前 Object-ID FBO 共享 depth attachment 的一个像素。"""

        self._require_ready()
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError("像素 x 必须是整数")
        if isinstance(y, bool) or not isinstance(y, int):
            raise TypeError("像素 y 必须是整数")
        assert self._functions is not None

        gl_x, gl_y = _qt_to_gl_pixel(
            x,
            y,
            self._width,
            self._height,
        )
        value = ctypes.c_float()
        functions = self._functions
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, self._framebuffer.handle())
        try:
            functions.glReadPixels(
                gl_x,
                gl_y,
                1,
                1,
                _GL_DEPTH_COMPONENT,
                _GL_FLOAT,
                shiboken6.VoidPtr(
                    ctypes.addressof(value),
                    ctypes.sizeof(value),
                    True,
                ),
            )
        finally:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                int(restore_framebuffer),
            )
        return float(value.value)

    def release(self) -> None:
        """在当前 Qt OpenGL context 中释放 Object-ID 资源。"""

        if self._functions is not None:
            self._destroy_framebuffer()
        if self._pick_tokens_texture is not None:
            self._pick_tokens_texture.destroy()
            shiboken6.delete(self._pick_tokens_texture)
        if self._resolve_program is not None:
            self._resolve_program.removeAllShaders()
        self._pick_tokens_texture = self._resolve_program = None
        self._ordered_program = self._ordered_rigid_program = None
        self._shader_library = self._ordered_context = self._get_booleanv = None
        self._ordered_records = self._ordered_plan_key = None
        self._ordered_batches = self._ordered_remaining = self._drawable_indices = ()
        self._token_width = self._token_count = self._token_length = 0
        self._tokens_dirty = True
        self._program = None
        self._rigid_program = None
        self._functions = None
        self._initialized = False

    def _create_framebuffer(self) -> None:
        assert self._functions is not None
        functions = self._functions
        format_ = QOpenGLFramebufferObjectFormat()
        format_.setAttachment(
            QOpenGLFramebufferObject.Attachment.NoAttachment,
        )
        format_.setSamples(0)
        framebuffer = QOpenGLFramebufferObject(
            QSize(self._width, self._height),
            format_,
        )
        if not framebuffer.isValid():
            raise RuntimeError(
                "无法创建 Object-ID framebuffer: "
                f"size={self._width}x{self._height}",
            )
        default_texture = framebuffer.takeTexture()
        if default_texture:
            functions.glDeleteTextures(
                1,
                [default_texture],
            )
        color_texture = QOpenGLTexture(
            QOpenGLTexture.Target.Target2D,
        )
        color_texture.setFormat(QOpenGLTexture.TextureFormat.RGBA8U)
        color_texture.setSize(self._width, self._height)
        color_texture.setMipLevels(1)
        color_texture.allocateStorage(
            QOpenGLTexture.PixelFormat.RGBA_Integer,
            QOpenGLTexture.PixelType.UInt8,
        )
        color_texture.setMinMagFilters(
            QOpenGLTexture.Filter.Nearest,
            QOpenGLTexture.Filter.Nearest,
        )
        color_texture.setWrapMode(
            QOpenGLTexture.DirectionS,
            QOpenGLTexture.WrapMode.ClampToEdge,
        )
        color_texture.setWrapMode(
            QOpenGLTexture.DirectionT,
            QOpenGLTexture.WrapMode.ClampToEdge,
        )
        depth_texture = QOpenGLTexture(
            QOpenGLTexture.Target.Target2D,
        )
        depth_texture.setFormat(QOpenGLTexture.TextureFormat.D24)
        depth_texture.setSize(self._width, self._height)
        depth_texture.setMipLevels(1)
        depth_texture.allocateStorage(
            QOpenGLTexture.PixelFormat.Depth,
            QOpenGLTexture.PixelType.UInt32,
        )
        depth_texture.setMinMagFilters(
            QOpenGLTexture.Filter.Nearest,
            QOpenGLTexture.Filter.Nearest,
        )
        depth_texture.setWrapMode(
            QOpenGLTexture.DirectionS,
            QOpenGLTexture.WrapMode.ClampToEdge,
        )
        depth_texture.setWrapMode(
            QOpenGLTexture.DirectionT,
            QOpenGLTexture.WrapMode.ClampToEdge,
        )
        self._framebuffer = framebuffer
        self._color_texture = color_texture
        self._depth_texture = depth_texture
        previous_framebuffer = functions.glGetIntegerv(
            _GL_DRAW_FRAMEBUFFER_BINDING,
        )
        functions.glBindFramebuffer(
            _GL_FRAMEBUFFER,
            framebuffer.handle(),
        )
        functions.glFramebufferTexture2D(
            _GL_FRAMEBUFFER,
            _GL_COLOR_ATTACHMENT0,
            _GL_TEXTURE_2D,
            color_texture.textureId(),
            0,
        )
        functions.glFramebufferTexture2D(
            _GL_FRAMEBUFFER,
            _GL_DEPTH_ATTACHMENT,
            _GL_TEXTURE_2D,
            depth_texture.textureId(),
            0,
        )
        functions.glDrawBuffers(
            1,
            [_GL_COLOR_ATTACHMENT0],
        )
        status = functions.glCheckFramebufferStatus(_GL_FRAMEBUFFER)
        functions.glBindFramebuffer(
            _GL_FRAMEBUFFER,
            int(previous_framebuffer),
        )
        if status != _GL_FRAMEBUFFER_COMPLETE:
            self._destroy_framebuffer()
            raise RuntimeError(
                "Object-ID FBO 不完整: "
                f"status=0x{int(status):04x}, "
                f"size={self._width}x{self._height}",
            )

    def _destroy_framebuffer(self) -> None:
        assert self._functions is not None
        self._destroy_ordered_targets()
        functions = self._functions
        previous_framebuffer = functions.glGetIntegerv(
            _GL_DRAW_FRAMEBUFFER_BINDING,
        )
        if self._framebuffer is not None:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                self._framebuffer.handle(),
            )
            functions.glFramebufferTexture2D(
                _GL_FRAMEBUFFER,
                _GL_COLOR_ATTACHMENT0,
                _GL_TEXTURE_2D,
                0,
                0,
            )
            functions.glFramebufferTexture2D(
                _GL_FRAMEBUFFER,
                _GL_DEPTH_ATTACHMENT,
                _GL_TEXTURE_2D,
                0,
                0,
            )
            default_texture = self._framebuffer.takeTexture()
            if default_texture:
                functions.glDeleteTextures(
                    1,
                    [default_texture],
                )
        functions.glBindFramebuffer(
            _GL_FRAMEBUFFER,
            int(previous_framebuffer),
        )
        color_texture = self._color_texture
        depth_texture = self._depth_texture
        framebuffer = self._framebuffer
        if color_texture is not None:
            color_texture.destroy()
            shiboken6.delete(color_texture)
        if depth_texture is not None:
            depth_texture.destroy()
            shiboken6.delete(depth_texture)
        if framebuffer is not None:
            shiboken6.delete(framebuffer)
        self._color_texture = None
        self._depth_texture = None
        self._framebuffer = None

    @staticmethod
    def _restore_capability(
        functions: QOpenGLExtraFunctions,
        capability: int,
        enabled: bool,
    ) -> None:
        if enabled:
            functions.glEnable(capability)
        else:
            functions.glDisable(capability)

    def _require_ready(self) -> None:
        if (
            not self._initialized
            or self._functions is None
            or self._program is None
            or self._framebuffer is None
            or not self._framebuffer.isValid()
            or self._color_texture is None
            or self._depth_texture is None
        ):
            raise RuntimeError("Object-ID Pass 尚未初始化")


class _QtSelectionHighlightPass:
    """从全分辨率 Object-ID 生成低分辨率边界并合成高亮。"""

    _FACTORS = (2, 3, 4)

    def __init__(self) -> None:
        self._functions: QOpenGLExtraFunctions | None = None
        self._mask_program: QOpenGLShaderProgram | None = None
        self._composite_program: QOpenGLShaderProgram | None = None
        self._framebuffer: QOpenGLFramebufferObject | None = None
        self._mask_texture: QOpenGLTexture | None = None
        self._vertex_array: QOpenGLVertexArrayObject | None = None
        self._width = 1
        self._height = 1
        self._downsample_factor = 2
        self._initialized = False

    def initialize(
        self,
        mask_program: QOpenGLShaderProgram,
        composite_program: QOpenGLShaderProgram,
    ) -> None:
        if self._initialized:
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            raise RuntimeError("Selection Highlight Pass 需要当前 Qt OpenGL context")
        functions = context.extraFunctions()
        functions.initializeOpenGLFunctions()
        vertex_array = QOpenGLVertexArrayObject()
        if not vertex_array.create():
            raise RuntimeError("无法创建 Selection Highlight vertex array")
        self._functions = functions
        self._mask_program = mask_program
        self._composite_program = composite_program
        self._vertex_array = vertex_array
        self._initialized = True
        self.resize(self._width, self._height, self._downsample_factor)

    def resize(
        self,
        width: int,
        height: int,
        downsample_factor: int,
    ) -> None:
        self._validate_factor(downsample_factor)
        self._width = max(1, int(width))
        self._height = max(1, int(height))
        self._downsample_factor = int(downsample_factor)
        if not self._initialized:
            return
        self._destroy_framebuffer()
        self._create_framebuffer()

    def render_mask(
        self,
        object_id_texture: int,
        width: int,
        height: int,
        selected_object_id: int,
        selected_view_code: int,
        downsample_factor: int,
        restore_framebuffer: int = 0,
    ) -> None:
        """将全分辨率 Object-ID block 统计成低分辨率边界 mask。"""

        self._require_ready()
        self._validate_factor(downsample_factor)
        if (int(width), int(height)) != (self._width, self._height):
            self.resize(width, height, downsample_factor)
        elif self._downsample_factor != int(downsample_factor):
            self.resize(self._width, self._height, downsample_factor)
        assert self._functions is not None
        assert self._mask_program is not None
        assert self._framebuffer is not None
        assert self._vertex_array is not None
        assert self._mask_texture is not None

        functions = self._functions
        state = self._capture_state()
        mask_width, mask_height = self.mask_size
        try:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                self._framebuffer.handle(),
            )
            functions.glViewport(0, 0, mask_width, mask_height)
            functions.glDisable(_GL_DEPTH_TEST)
            functions.glDepthMask(False)
            functions.glDisable(_GL_BLEND)
            functions.glDisable(_GL_DITHER)
            functions.glDisable(_GL_FRAMEBUFFER_SRGB)
            functions.glClearBufferfv(_GL_COLOR, 0, [0.0, 0.0, 0.0, 0.0])

            self._bind_texture_unit_zero(object_id_texture)
            self._mask_program.bind()
            self._set_uniform_1i(
                self._mask_program,
                "object_id_texture",
                0,
            )
            self._set_uniform_1ui(
                self._mask_program,
                "selected_object_id",
                selected_object_id,
            )
            self._set_uniform_1ui(
                self._mask_program,
                "selected_view_code",
                selected_view_code,
            )
            self._set_uniform_2i(
                self._mask_program,
                "object_id_size",
                self._width,
                self._height,
            )
            self._set_uniform_2i(
                self._mask_program,
                "highlight_size",
                mask_width,
                mask_height,
            )
            self._set_uniform_1ui(
                self._mask_program,
                "downsample_factor",
                downsample_factor,
            )
            self._vertex_array.bind()
            functions.glDrawArrays(_GL_TRIANGLES, 0, 3)
            self._vertex_array.release()
            self._mask_program.release()
        finally:
            if self._mask_program.isLinked():
                self._mask_program.release()
            self._restore_state(
                state,
                restore_framebuffer=int(restore_framebuffer),
            )

    def composite(
        self,
        width: int,
        height: int,
        restore_framebuffer: int = 0,
    ) -> None:
        """将低分辨率 mask 以最近邻方式覆盖到当前颜色 framebuffer。"""

        self._require_ready()
        if (int(width), int(height)) != (self._width, self._height):
            raise ValueError(
                "Selection Highlight composite 尺寸必须匹配 Object-ID texture",
            )
        assert self._functions is not None
        assert self._composite_program is not None
        assert self._mask_texture is not None
        assert self._vertex_array is not None

        functions = self._functions
        state = self._capture_state()
        try:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                int(restore_framebuffer),
            )
            functions.glViewport(0, 0, self._width, self._height)
            functions.glDisable(_GL_DEPTH_TEST)
            functions.glDepthMask(False)
            functions.glDisable(_GL_BLEND)
            functions.glDisable(_GL_DITHER)
            functions.glDisable(_GL_FRAMEBUFFER_SRGB)

            self._bind_texture_unit_zero(self._mask_texture.textureId())
            self._composite_program.bind()
            self._set_uniform_1i(
                self._composite_program,
                "highlight_mask",
                0,
            )
            self._set_uniform_2i(
                self._composite_program,
                "highlight_size",
                *self.mask_size,
            )
            self._set_uniform_1ui(
                self._composite_program,
                "downsample_factor",
                self._downsample_factor,
            )
            functions.glUniform3f(
                self._composite_program.uniformLocation("highlight_color"),
                1.0,
                0.65,
                0.05,
            )
            self._vertex_array.bind()
            functions.glDrawArrays(_GL_TRIANGLES, 0, 3)
            self._vertex_array.release()
            self._composite_program.release()
        finally:
            if self._composite_program.isLinked():
                self._composite_program.release()
            self._restore_state(
                state,
                restore_framebuffer=int(restore_framebuffer),
            )

    @property
    def mask_size(self) -> tuple[int, int]:
        factor = self._downsample_factor
        return (
            (self._width + factor - 1) // factor,
            (self._height + factor - 1) // factor,
        )

    def release(self) -> None:
        if not self._initialized:
            return
        self._destroy_framebuffer()
        if self._vertex_array is not None and shiboken6.isValid(self._vertex_array):
            self._vertex_array.destroy()
        self._vertex_array = None
        self._mask_program = None
        self._composite_program = None
        self._functions = None
        self._initialized = False

    def _create_framebuffer(self) -> None:
        assert self._functions is not None
        functions = self._functions
        mask_width, mask_height = self.mask_size
        format_ = QOpenGLFramebufferObjectFormat()
        format_.setAttachment(
            QOpenGLFramebufferObject.Attachment.NoAttachment,
        )
        format_.setSamples(0)
        framebuffer = QOpenGLFramebufferObject(
            QSize(mask_width, mask_height),
            format_,
        )
        if not framebuffer.isValid():
            raise RuntimeError(
                "无法创建 Selection Highlight framebuffer: "
                f"size={mask_width}x{mask_height}",
            )
        default_texture = framebuffer.takeTexture()
        if default_texture:
            functions.glDeleteTextures(1, [default_texture])
        mask_texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        mask_texture.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
        mask_texture.setSize(mask_width, mask_height)
        mask_texture.setMipLevels(1)
        mask_texture.allocateStorage(
            QOpenGLTexture.PixelFormat.Red,
            QOpenGLTexture.PixelType.UInt8,
        )
        mask_texture.setMinMagFilters(
            QOpenGLTexture.Filter.Nearest,
            QOpenGLTexture.Filter.Nearest,
        )
        mask_texture.setWrapMode(
            QOpenGLTexture.DirectionS,
            QOpenGLTexture.WrapMode.ClampToEdge,
        )
        mask_texture.setWrapMode(
            QOpenGLTexture.DirectionT,
            QOpenGLTexture.WrapMode.ClampToEdge,
        )
        previous_framebuffer = _gl_scalar(
            functions.glGetIntegerv(_GL_DRAW_FRAMEBUFFER_BINDING),
        )
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, framebuffer.handle())
        functions.glFramebufferTexture2D(
            _GL_FRAMEBUFFER,
            _GL_COLOR_ATTACHMENT0,
            _GL_TEXTURE_2D,
            mask_texture.textureId(),
            0,
        )
        functions.glDrawBuffers(1, [_GL_COLOR_ATTACHMENT0])
        status = functions.glCheckFramebufferStatus(_GL_FRAMEBUFFER)
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, previous_framebuffer)
        if status != _GL_FRAMEBUFFER_COMPLETE:
            mask_texture.destroy()
            shiboken6.delete(mask_texture)
            shiboken6.delete(framebuffer)
            raise RuntimeError(
                "Selection Highlight FBO 不完整: "
                f"status=0x{int(status):04x}, "
                f"size={mask_width}x{mask_height}",
            )
        self._framebuffer = framebuffer
        self._mask_texture = mask_texture

    def _destroy_framebuffer(self) -> None:
        if self._functions is None:
            return
        functions = self._functions
        previous_framebuffer = _gl_scalar(
            functions.glGetIntegerv(_GL_DRAW_FRAMEBUFFER_BINDING),
        )
        if self._framebuffer is not None:
            functions.glBindFramebuffer(
                _GL_FRAMEBUFFER,
                self._framebuffer.handle(),
            )
            functions.glFramebufferTexture2D(
                _GL_FRAMEBUFFER,
                _GL_COLOR_ATTACHMENT0,
                _GL_TEXTURE_2D,
                0,
                0,
            )
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, previous_framebuffer)
        if self._mask_texture is not None:
            self._mask_texture.destroy()
            shiboken6.delete(self._mask_texture)
        if self._framebuffer is not None:
            shiboken6.delete(self._framebuffer)
        self._mask_texture = None
        self._framebuffer = None

    def _capture_state(self) -> tuple[object, ...]:
        assert self._functions is not None
        functions = self._functions
        active_texture = _gl_scalar(
            functions.glGetIntegerv(_GL_ACTIVE_TEXTURE),
        )
        functions.glActiveTexture(_GL_TEXTURE0)
        unit_zero_binding = _gl_scalar(
            functions.glGetIntegerv(_GL_TEXTURE_BINDING_2D),
        )
        functions.glActiveTexture(active_texture)
        active_binding = _gl_scalar(
            functions.glGetIntegerv(_GL_TEXTURE_BINDING_2D),
        )
        return (
            bool(functions.glIsEnabled(_GL_DEPTH_TEST)),
            bool(functions.glIsEnabled(_GL_BLEND)),
            bool(functions.glIsEnabled(_GL_DITHER)),
            bool(functions.glIsEnabled(_GL_FRAMEBUFFER_SRGB)),
            bool(_gl_scalar(functions.glGetIntegerv(_GL_DEPTH_WRITEMASK))),
            active_texture,
            unit_zero_binding,
            active_binding,
        )

    def _restore_state(
        self,
        state: tuple[object, ...],
        *,
        restore_framebuffer: int,
    ) -> None:
        assert self._functions is not None
        functions = self._functions
        (
            depth_test,
            blend,
            dither,
            srgb,
            depth_mask,
            active_texture,
            unit_zero_binding,
            active_binding,
        ) = state
        functions.glBindFramebuffer(_GL_FRAMEBUFFER, restore_framebuffer)
        functions.glViewport(0, 0, self._width, self._height)
        _QtObjectIdPass._restore_capability(
            functions,
            _GL_DEPTH_TEST,
            bool(depth_test),
        )
        _QtObjectIdPass._restore_capability(
            functions,
            _GL_BLEND,
            bool(blend),
        )
        _QtObjectIdPass._restore_capability(
            functions,
            _GL_DITHER,
            bool(dither),
        )
        _QtObjectIdPass._restore_capability(
            functions,
            _GL_FRAMEBUFFER_SRGB,
            bool(srgb),
        )
        functions.glDepthMask(bool(depth_mask))
        functions.glActiveTexture(_GL_TEXTURE0)
        functions.glBindTexture(_GL_TEXTURE_2D, int(unit_zero_binding))
        if int(active_texture) != _GL_TEXTURE0:
            functions.glActiveTexture(int(active_texture))
            functions.glBindTexture(_GL_TEXTURE_2D, int(active_binding))
        functions.glActiveTexture(int(active_texture))

    def _bind_texture_unit_zero(self, texture_id: int) -> None:
        assert self._functions is not None
        self._functions.glActiveTexture(_GL_TEXTURE0)
        self._functions.glBindTexture(_GL_TEXTURE_2D, int(texture_id))

    def _set_uniform_1i(
        self,
        program: QOpenGLShaderProgram,
        name: str,
        value: int,
    ) -> None:
        assert self._functions is not None
        self._functions.glUniform1i(program.uniformLocation(name), int(value))

    def _set_uniform_1ui(
        self,
        program: QOpenGLShaderProgram,
        name: str,
        value: int,
    ) -> None:
        assert self._functions is not None
        self._functions.glUniform1ui(program.uniformLocation(name), int(value))

    def _set_uniform_2i(
        self,
        program: QOpenGLShaderProgram,
        name: str,
        first: int,
        second: int,
    ) -> None:
        assert self._functions is not None
        self._functions.glUniform2i(
            program.uniformLocation(name),
            int(first),
            int(second),
        )

    @classmethod
    def _validate_factor(cls, factor: int) -> None:
        if (
            isinstance(factor, bool)
            or not isinstance(factor, int)
            or factor not in cls._FACTORS
        ):
            raise ValueError(
                "Selection Highlight downsample_factor 必须是 2、3 或 4",
            )

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("Selection Highlight Pass 尚未初始化")

    def _require_ready(self) -> None:
        self._require_initialized()
        if (
            self._functions is None
            or self._mask_program is None
            or self._composite_program is None
            or self._framebuffer is None
            or self._mask_texture is None
            or self._vertex_array is None
        ):
            raise RuntimeError("Selection Highlight Pass 资源尚未准备好")


_PARTICLE_POINT_VERT_GLSL = """#version 330 core
layout(location = 0) in vec3 position;
uniform mat4 projection;
uniform mat4 view;
uniform float point_radius;
uniform float focal_pixels;
void main() {
    vec4 view_pos = view * vec4(position, 1.0);
    gl_Position = projection * view_pos;
    float depth = max(0.05, -view_pos.z);
    gl_PointSize = clamp((point_radius * 2.0 * focal_pixels) / depth, 2.0, 48.0);
}
"""

_PARTICLE_POINT_FRAG_GLSL = """#version 330 core
uniform vec3 particle_color;
out vec4 frag_color;
void main() {
    vec2 uv = gl_PointCoord * 2.0 - vec2(1.0);
    float r2 = dot(uv, uv);
    if (r2 > 1.0) {
        discard;
    }
    vec3 normal = vec3(uv.x, -uv.y, sqrt(max(0.0, 1.0 - r2)));
    float lambert = max(0.28, dot(normal, normalize(vec3(0.35, 0.45, 0.82))));
    frag_color = vec4(particle_color * lambert, 1.0);
}
"""


class _QtParticlePointPass:
    """OpenGL 3.3 Core GL_POINTS sphere-impostor pass for ViewportParticleCloud records."""

    def __init__(self) -> None:
        self._program: QOpenGLShaderProgram | None = None
        # cloud_id -> (vao, vbo, allocated_bytes, uploaded_revision)
        self._buffers: dict[str, tuple[QOpenGLVertexArrayObject, QOpenGLBuffer, int, int]] = {}

    def initialize(self) -> None:
        if self._program is not None:
            return
        program = QOpenGLShaderProgram()
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _PARTICLE_POINT_VERT_GLSL):
            raise RuntimeError(f"Particle vertex shader compile failed: {program.log()}")
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _PARTICLE_POINT_FRAG_GLSL):
            raise RuntimeError(f"Particle fragment shader compile failed: {program.log()}")
        if not program.link():
            raise RuntimeError(f"Particle shader link failed: {program.log()}")
        self._program = program

    def _ensure_buffer(
        self,
        functions: QOpenGLFunctions,
        cloud: ViewportParticleCloud,
    ) -> tuple[QOpenGLVertexArrayObject, QOpenGLBuffer, int]:
        entry = self._buffers.get(cloud.cloud_id)
        if entry is not None and entry[3] == cloud.revision:
            return entry[0], entry[1], entry[2]
        raw = _ek_array_bytes(cloud.positions, f"particle_cloud[{cloud.cloud_id!r}]")
        expected = cloud.point_count * 12
        if len(raw) < expected:
            raise ValueError(
                f"particle_cloud[{cloud.cloud_id!r}] buffer shorter than point_count*12: "
                f"bytes={len(raw)}, expected={expected}",
            )
        payload = raw if len(raw) == expected else raw[:expected]
        if entry is None:
            vao = QOpenGLVertexArrayObject()
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            if not vao.create() or not vbo.create():
                raise RuntimeError("Failed to allocate OpenGL buffers for particle cloud")
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            vao.bind()
            vbo.bind()
            vbo.allocate(payload, len(payload))
            functions.glEnableVertexAttribArray(0)
            functions.glVertexAttribPointer(0, 3, _GL_FLOAT, False, 12, shiboken6.VoidPtr(0))
            vbo.release()
            vao.release()
            self._buffers[cloud.cloud_id] = (vao, vbo, len(payload), cloud.revision)
            return vao, vbo, len(payload)
        vao, vbo, allocated, _ = entry
        vbo.bind()
        if len(payload) > allocated:
            vbo.allocate(payload, len(payload))
            allocated = len(payload)
        elif payload:
            vbo.write(0, payload, len(payload))
        vbo.release()
        self._buffers[cloud.cloud_id] = (vao, vbo, allocated, cloud.revision)
        return vao, vbo, allocated

    def _prune_stale(self, active_ids: set[str]) -> None:
        stale = [key for key in self._buffers if key not in active_ids]
        for key in stale:
            vao, vbo, _, _ = self._buffers.pop(key)
            if shiboken6.isValid(vao):
                vao.destroy()
            if shiboken6.isValid(vbo):
                vbo.destroy()

    def draw(
        self,
        functions: QOpenGLFunctions,
        clouds: tuple[ViewportParticleCloud, ...],
        projection: QMatrix4x4,
        view: QMatrix4x4,
        camera: ViewportCamera,
        viewport_height: int,
    ) -> None:
        active_ids = {cloud.cloud_id for cloud in clouds}
        self._prune_stale(active_ids)
        if not clouds or self._program is None:
            return
        tan_half = math.tan(math.radians(camera.fov_y_degrees) * 0.5)
        focal_pixels = max(1.0, float(viewport_height) / max(1.0e-6, 2.0 * tan_half))
        functions.glEnable(_GL_PROGRAM_POINT_SIZE)
        self._program.bind()
        self._program.setUniformValue("projection", projection)
        self._program.setUniformValue("view", view)
        self._program.setUniformValue("focal_pixels", float(focal_pixels))
        try:
            for cloud in clouds:
                if not cloud.visible or cloud.point_count <= 0:
                    continue
                vao, _, _ = self._ensure_buffer(functions, cloud)
                self._program.setUniformValue("point_radius", float(cloud.point_radius))
                self._program.setUniformValue("particle_color", QVector3D(*cloud.color))
                vao.bind()
                functions.glDrawArrays(_GL_POINTS, 0, cloud.point_count)
                vao.release()
        finally:
            self._program.release()
            functions.glDisable(_GL_PROGRAM_POINT_SIZE)

    def release(self) -> None:
        for vao, vbo, _, _ in self._buffers.values():
            if shiboken6.isValid(vao):
                vao.destroy()
            if shiboken6.isValid(vbo):
                vbo.destroy()
        self._buffers.clear()
        self._program = None


class QtOpenGLRenderer:
    """Render immutable snapshots with the viewport shader/material registry."""

    def __init__(self, viewport_materials: ViewportMaterialLibrary) -> None:
        if not isinstance(viewport_materials, ViewportMaterialLibrary):
            raise TypeError("viewport_materials must be ViewportMaterialLibrary")
        self._viewport_materials = viewport_materials
        self._shader_library = OpenGLShaderLibrary()
        self._material_runtime = OpenGLMaterialRuntime()
        self._functions: QOpenGLFunctions | None = None
        self._programs: dict[str, QOpenGLShaderProgram] = {}
        self._gizmo_program: QOpenGLShaderProgram | None = None
        self._object_id_pass = _QtObjectIdPass()
        self._selection_highlight_pass = _QtSelectionHighlightPass()
        self._particle_pass = _QtParticlePointPass()
        from .viewport_gaussian_pass import _QtGaussianSplatPass
        self._gaussian_pass = _QtGaussianSplatPass()
        self._grid = QtViewportGrid()
        self._gizmo_vertex_buffer: QOpenGLBuffer | None = None
        self._gizmo_vertex_array: QOpenGLVertexArrayObject | None = None
        from .viewport_opaque_batches import _OpaqueBatchCache
        from .viewport_wire_batches import _WireBatchCache
        self._opaque_batches = _OpaqueBatchCache()
        self._wire_batches = _WireBatchCache()
        from .viewport_transform_buffers import _QtTransformBuffers
        self._transform_buffers = _QtTransformBuffers()
        self._resource_records = None
        self._planned_sources = {}
        self._remaining_records = None
        self._remaining_key = None
        self._remaining = ()
        self._compaction_keys = set()
        self._compaction_registry_key = None
        self._auxiliary_key = None
        self._auxiliary_snapshot = None
        self._auxiliary_preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = ()
        self._resources: dict[
            tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]],
            _QtMeshGpuResource,
        ] = {}
        self._topology_cache: dict[
            tuple[int, int | str | None],
            object,
        ] = {}
        self._width = 1
        self._height = 1
        self._logical_width = 1
        self._logical_height = 1
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            raise RuntimeError("QtOpenGLRenderer.initialize requires a current context")

        self._functions = context.functions()
        self._shader_library.register_materials(self._viewport_materials)
        shader_root = (
            Path(__file__).resolve().parent.parent
            / "engine_asset"
            / "ogl"
            / "shader"
        )
        self._shader_library.register_program(
            "selection_highlight",
            vertex_shader=shader_root / "selection_highlight.vert.glsl",
            fragment_shader=shader_root / "selection_highlight.frag.glsl",
            attribute_locations=(),
        )
        self._transform_buffers.initialize()
        for name in ("surface", "usd_surface", "object_id"):
            self._shader_library.register_program(
                "rigid_" + name,
                vertex_shader=shader_root / ("rigid_" + name + ".vert.glsl"),
                fragment_shader=shader_root / ("rigid_" + name + ".frag.glsl"),
                attribute_locations=(("position", 0), ("uv", 1), ("piece_transform_id", 3)),
            )
        for name, locations in (
            ("object_id_instanced", (("position", 0),)),
            ("object_id_instanced_rigid", (("position", 0), ("piece_transform_id", 3), ("piece_pick_rank", 4))),
        ):
            self._shader_library.register_program(
                name,
                vertex_shader=shader_root / (name + ".vert.glsl"),
                fragment_shader=shader_root / "object_id_ordered.frag.glsl",
                attribute_locations=locations,
            )
        self._shader_library.register_program(
            "selection_highlight_composite",
            vertex_shader=shader_root / "selection_highlight.vert.glsl",
            fragment_shader=(
                shader_root / "selection_highlight_composite.frag.glsl"
            ),
            attribute_locations=(),
        )
        self._programs = {
            material.shader_program: self._shader_library.get_program(
                material.shader_program,
            )
            for material in self._viewport_materials.values()
        }
        for name in ("rigid_surface", "rigid_usd_surface", "rigid_object_id"):
            self._programs[name] = self._shader_library.get_program(name)
        self._programs["selection_highlight"] = (
            self._shader_library.get_program("selection_highlight")
        )
        self._programs["selection_highlight_composite"] = (
            self._shader_library.get_program(
                "selection_highlight_composite",
            )
        )
        gizmo_program = self._programs["gizmo"]

        gizmo_vertex_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        if not gizmo_vertex_buffer.create():
            raise RuntimeError("无法创建 Gizmo OpenGL 顶点缓冲")
        gizmo_vertex_buffer.setUsagePattern(
            QOpenGLBuffer.UsagePattern.DynamicDraw,
        )
        gizmo_vertex_array = QOpenGLVertexArrayObject()
        if not gizmo_vertex_array.create():
            gizmo_vertex_buffer.destroy()
            raise RuntimeError("无法创建 Gizmo OpenGL 顶点数组")

        self._gizmo_program = gizmo_program
        self._gizmo_vertex_buffer = gizmo_vertex_buffer
        self._gizmo_vertex_array = gizmo_vertex_array
        self._object_id_pass.initialize(
            self._programs["object_id"], rigid_program=self._programs["rigid_object_id"],
            shader_library=self._shader_library,
        )
        self._particle_pass.initialize()
        self._gaussian_pass.initialize()
        self._selection_highlight_pass.initialize(
            self._programs["selection_highlight"],
            self._programs["selection_highlight_composite"],
        )
        self._functions.glEnable(_GL_DEPTH_TEST)
        self._functions.glClearColor(0.08, 0.10, 0.13, 1.0)
        self._grid.initialize(self._shader_library)
        self._initialized = True

    def resize(
        self,
        width: int,
        height: int,
        *,
        logical_size: tuple[int, int] | None = None,
    ) -> None:
        self._width = max(1, int(width))
        self._height = max(1, int(height))
        self._logical_width, self._logical_height = (
            (self._width, self._height) if logical_size is None else logical_size
        )
        if self._functions is not None:
            self._functions.glViewport(0, 0, self._width, self._height)
        self._object_id_pass.resize(self._width, self._height)
        self._selection_highlight_pass.resize(
            self._width,
            self._height,
            2,
        )
        self._auxiliary_key = None
        self._auxiliary_snapshot = None
        self._auxiliary_preview_xforms = ()

    def clear_frame(self) -> None:
        """清除 callback color presenter 即将覆盖的主 framebuffer。"""

        self._require_initialized()
        assert self._functions is not None
        self._functions.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)

    def pick_gaussian_pixel(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        pixel_x: int,
        pixel_y: int,
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        max_depth01: float = 1.0,
        transmittance_threshold: float = 0.5,
        viewport_size: tuple[int, int] | None = None,
    ):
        """Query single-pixel median depth (T <= threshold) across visible 3DGS entities."""

        if not self._initialized or not snapshot.gaussian_splats:
            return None
        width, height = (
            (self._width, self._height)
            if viewport_size is None
            else (max(1, int(viewport_size[0])), max(1, int(viewport_size[1])))
        )
        projection, view = _camera_matrices(camera, width, height)
        preview_by_object = dict(preview_xforms)
        try:
            return self._gaussian_pass.pick_pixel(
                snapshot.gaussian_splats,
                pixel_x=int(pixel_x),
                pixel_y=int(pixel_y),
                projection=projection,
                view=view,
                camera=camera,
                viewport_size=(width, height),
                preview_by_object=preview_by_object,
                max_depth01=float(max_depth01),
                transmittance_threshold=float(transmittance_threshold),
            )
        finally:
            self._transform_buffers.bind()

    def read_depth_world_point(
        self,
        screen_x: float,
        screen_y: float,
        width: int,
        height: int,
        camera: ViewportCamera,
        *,
        restore_framebuffer: int = 0,
        snapshot: ViewportRenderSnapshot | None = None,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] | None = None,
    ) -> tuple[float, float, float] | None:
        """Read and unproject one framebuffer depth sample (arbitrating Mesh vs 3DGS median depth)."""

        if not self._initialized or self._functions is None:
            return None
        if width <= 0 or height <= 0:
            return None
        if not (
            math.isfinite(float(screen_x))
            and math.isfinite(float(screen_y))
        ):
            return None
        if not (
            0.0 <= float(screen_x) < float(width)
            and 0.0 <= float(screen_y) < float(height)
        ):
            return None

        top_x = max(0, min(width - 1, int(round(float(screen_x)))))
        top_y = max(0, min(height - 1, int(round(float(screen_y)))))
        pixel_x = top_x
        pixel_y = max(0, min(height - 1, height - 1 - top_y))

        best_depth: float | None = None
        try:
            mesh_depth = self._object_id_pass.read_depth(
                int(screen_x),
                int(screen_y),
                restore_framebuffer=restore_framebuffer,
            )
        except (RuntimeError, TypeError, ValueError, OSError):
            mesh_depth = 1.0
        if math.isfinite(mesh_depth) and 0.0 <= mesh_depth < 1.0 - 1.0e-6:
            best_depth = float(mesh_depth)

        gs_snapshot = snapshot if snapshot is not None else self._auxiliary_snapshot
        gs_previews = (
            preview_xforms
            if preview_xforms is not None
            else self._auxiliary_preview_xforms
        )
        if gs_snapshot is not None and gs_snapshot.gaussian_splats:
            max_depth01 = 1.0 if best_depth is None else best_depth
            try:
                gs_hit = self.pick_gaussian_pixel(
                    gs_snapshot,
                    camera,
                    top_x,
                    top_y,
                    preview_xforms=gs_previews,
                    max_depth01=max_depth01,
                    viewport_size=(width, height),
                )
            except (RuntimeError, TypeError, ValueError, OSError):
                gs_hit = None
            if (
                gs_hit is not None
                and math.isfinite(gs_hit.depth01)
                and 0.0 <= gs_hit.depth01 < 1.0 - 1.0e-6
                and (best_depth is None or gs_hit.depth01 < best_depth)
            ):
                best_depth = float(gs_hit.depth01)

        if best_depth is None:
            return None

        projection = QMatrix4x4()
        projection.perspective(
            camera.fov_y_degrees,
            float(width) / float(height),
            camera.near,
            camera.far,
        )
        view = QMatrix4x4()
        view.lookAt(
            QVector3D(*camera.position),
            QVector3D(*camera.target),
            QVector3D(*camera.up),
        )
        inverse, invertible = (projection * view).inverted()
        if not invertible:
            return None

        framebuffer_x = float(pixel_x)
        framebuffer_y = float(pixel_y)
        ndc = QVector4D(
            framebuffer_x / float(width) * 2.0 - 1.0,
            framebuffer_y / float(height) * 2.0 - 1.0,
            best_depth * 2.0 - 1.0,
            1.0,
        )
        world = inverse.map(ndc)
        world_w = float(world.w())
        if abs(world_w) <= 1.0e-12 or not math.isfinite(world_w):
            return None
        result = (
            float(world.x()) / world_w,
            float(world.y()) / world_w,
            float(world.z()) / world_w,
        )
        if not all(math.isfinite(component) for component in result):
            return None
        return result

    def draw(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        *,
        gizmo_snapshot: ViewportGizmoSnapshot = EMPTY_GIZMO_SNAPSHOT,
        guide_records: tuple[Any, ...] = (),
        trajectory_points: tuple[Any, ...] = (),
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        selected_object_id: int | None = None,
        selected_view_ids: tuple[int, ...] = (),
        highlight_downsample_factor: int = 2,
        restore_framebuffer: int = 0,
    ) -> None:
        self._require_initialized()
        assert self._functions is not None

        if snapshot.transform_state is not None and preview_xforms:
            raise ValueError("publish rigid previews with transform_state.set_previews()")
        self._sync_transforms(snapshot)

        self._set_color_pass(transparent=False)
        self._functions.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)
        self._sync_resources(snapshot)
        self._sync_dynamic_positions(snapshot)
        projection = QMatrix4x4()
        projection.perspective(
            camera.fov_y_degrees,
            self._width / self._height,
            camera.near,
            camera.far,
        )
        view = QMatrix4x4()
        view.lookAt(
            QVector3D(*camera.position),
            QVector3D(*camera.target),
            QVector3D(*camera.up),
        )
        self._grid.draw(
            camera,
            projection,
            view,
            (self._width, self._height),
            (self._logical_width, self._logical_height),
        )
        preview_by_object = dict(preview_xforms)
        self._functions.glLineWidth(1.0)

        resource_sources = self._resource_sources(snapshot)
        batches, covered = self._opaque_batches.sync(
            self, snapshot, preview_xforms, resource_sources)
        has_wire = (self._remaining_key[2] if self._remaining_records is snapshot.records
                    else any(r.visible and r.mode in {"wire", "wire_surface"} for r in snapshot.records))
        if has_wire:
            wire_batches, wire_covered = self._wire_batches.sync(
                self, snapshot, preview_xforms, resource_sources)
        else:
            wire_batches, wire_covered = (), frozenset()
            if self._wire_batches._records is not None:
                self._wire_batches.release()
        for batch in batches:
            self._draw_mesh_record(batch.records[0], _identity_mat44(), projection, view,
                                   opacity=(1. if batch.records[0].material_binding is None else
                                            batch.records[0].material_binding.opacity), resource=batch.resource,
                                   primitive_pass="surface")
        if (self._remaining_records is not snapshot.records
                or self._remaining_key[0] is not covered or self._remaining_key[1] != wire_covered):
            self._remaining = tuple(
                (index, record) for index, record in enumerate(snapshot.records)
                if record.visible and not (
                    (record.mode == "surface" and index in covered)
                    or (record.mode == "wire" and index in wire_covered)
                    or (index in covered and index in wire_covered)))
            self._remaining_records = snapshot.records
            self._remaining_key = covered, wire_covered, has_wire
        state = snapshot.transform_state
        transforms = (_resolve_compat_callable("_transform_map", _transform_map)(snapshot) if any(
            state is None or record.object_id not in state._record_owners
            for _, record in self._remaining
        ) else {})
        runtime_position_keys = frozenset(key for key, _ in snapshot.runtime_positions)
        opaque, transparent, wire_records = [], [], []
        for index, record in self._remaining:
            opacity = (
                1.0 if record.material_binding is None
                else record.material_binding.opacity
            )
            binding = record.material_binding
            cutout = record.mode != "wire" and binding is not None and binding.opacity_threshold > 0.0
            textured_alpha = record.mode != "wire" and binding is not None and binding.opacity_texture is not None
            if opacity == 0.0 and not cutout:
                continue
            model = self._record_model_xform(
                record,
                transforms,
                preview_by_object,
                transform_state=snapshot.transform_state,
                runtime_position_keys=runtime_position_keys,
            )
            if cutout or (opacity == 1.0 and not textured_alpha):
                split_wire = (record.mode in {"wire", "wire_surface"} and opacity == 1.0
                              and self._wire_batches._material_state(self, record) is not None)
                if not split_wire:
                    opaque.append((record, model, opacity, "all"))
                    continue
                if record.mode == "wire_surface" and index not in covered:
                    opaque.append((record, model, opacity, "surface"))
                if index not in wire_covered:
                    wire_records.append((record, model))
            else:
                depth = _resolve_compat_callable(
                    "_transparent_sort_depth",
                    _transparent_sort_depth,
                )(record, model, camera)
                transparent.append((depth, record, model, opacity))

        for record, model, opacity, primitive_pass in opaque:
            matrix_id = None
            state = snapshot.transform_state
            if state is not None and record.object_id in state._record_owners:
                matrix_id = state.matrix_id_for(record)
            self._draw_mesh_record(record, model, projection, view, opacity=opacity,
                                   matrix_id=matrix_id, primitive_pass=primitive_pass)
        self._particle_pass.draw(
            self._functions,
            snapshot.particle_clouds,
            projection,
            view,
            camera,
            self._height,
        )
        try:
            for mode in (("wire", "wire_surface") if has_wire else ()):
                self._functions.glDepthFunc(_GL_LESS if mode == "wire" else _GL_LEQUAL)
                self._functions.glDepthMask(mode == "wire")
                for batch in (b for b in wire_batches if b.records[0].mode == mode):
                    self._draw_mesh_record(batch.records[0], _identity_mat44(), projection, view,
                                           opacity=1., resource=batch.resource, primitive_pass="wire")
                for record, model in (item for item in wire_records if item[0].mode == mode):
                    matrix_id = (state.matrix_id_for(record) if state is not None
                                 and record.object_id in state._record_owners else None)
                    self._draw_mesh_record(record, model, projection, view, opacity=1.,
                                           matrix_id=matrix_id, primitive_pass="wire")
        finally:
            if has_wire:
                self._functions.glDepthFunc(_GL_LESS)
                self._set_color_pass(transparent=False)
        if snapshot.gaussian_splats:
            try:
                self._gaussian_pass.draw(
                    snapshot.gaussian_splats,
                    projection=projection,
                    view=view,
                    camera=camera,
                    viewport_size=(self._width, self._height),
                    preview_by_object=preview_by_object,
                )
            finally:
                self._transform_buffers.bind()
                self._set_color_pass(transparent=False)
        try:
            self._set_color_pass(transparent=True)
            for depth, record, model, opacity in sorted(
                transparent, key=lambda item: item[0], reverse=True,
            ):
                matrix_id = None
                state = snapshot.transform_state
                if state is not None and record.object_id in state._record_owners:
                    matrix_id = state.matrix_id_for(record)
                self._draw_mesh_record(record, model, projection, view, opacity=opacity, matrix_id=matrix_id)
        finally:
            self._set_color_pass(transparent=False)
        eager_auxiliary = any(_source_position_upload(source) == "once_per_paint"
                              for source in resource_sources.values())
        if eager_auxiliary or selected_object_id is not None:
            self._update_object_id(
                snapshot, camera, batches, covered, preview_xforms=preview_xforms,
                restore_framebuffer=restore_framebuffer, force=eager_auxiliary,
            )
            self.render_selection_highlight(selected_object_id, selected_view_ids,
                downsample_factor=highlight_downsample_factor,
                restore_framebuffer=restore_framebuffer)
        self.draw_guide_overlay(guide_records, camera)
        self.draw_trajectory_points(trajectory_points, camera)
        self._draw_gizmo_snapshot(gizmo_snapshot, projection, view, camera)

    def _sync_transforms(self, snapshot: ViewportRenderSnapshot) -> None:
        state = snapshot.transform_state
        if state is not None:
            state.prepare_updates()
            self._transform_buffers.sync(state)
            self._transform_buffers.bind()

    def _record_model_xform(
        self,
        record: ViewportMeshRecord,
        transforms: dict[tuple[int, int, int | None], ViewportMeshTransform],
        preview_by_object: dict[str, Mat44Tuple],
        *,
        transform_state=None,
        runtime_position_keys: frozenset[object] = frozenset(),
    ) -> Mat44Tuple:
        if runtime_position_keys and _source_cache_key(record.source) in runtime_position_keys:
            return _identity_mat44()
        if transform_state is not None and record.object_id in transform_state._record_owners:
            return transform_state.model_for(record)
        transform = transforms.get(
            (record.object_id, record.geometry_id, record.view_id),
        )
        if transform is None:
            transform = ViewportMeshTransform(
                object_id=record.object_id,
                geometry_id=record.geometry_id,
                view_id=record.view_id,
                parent_xform=record.parent_xform,
            )
        parent = transform.parent_xform
        preview = preview_by_object.get(record.object_name)
        if preview is not None:
            parent = _mat44_multiply(preview, parent)
        node_id = _source_node_id(record.source)
        if node_id >= len(transform.xform_palette):
            raise ValueError("PointXformNodeId is outside the xform palette length")
        return _mat44_multiply(parent, transform.xform_palette[node_id])

    def _set_color_pass(self, *, transparent: bool) -> None:
        self._functions.glEnable(_GL_BLEND)
        self._functions.glEnable(_GL_DEPTH_TEST)
        self._functions.glDepthMask(not transparent)
        self._functions.glBlendEquation(_GL_FUNC_ADD)
        self._functions.glBlendFuncSeparate(
            _GL_SRC_ALPHA if transparent else _GL_ONE,
            _GL_ONE_MINUS_SRC_ALPHA if transparent else _GL_ZERO,
            _GL_ONE,
            _GL_ONE_MINUS_SRC_ALPHA if transparent else _GL_ZERO,
        )

    def _draw_mesh_record(
        self,
        record: ViewportMeshRecord,
        model: Mat44Tuple,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        *,
        opacity: float,
        resource: _QtMeshGpuResource | None = None,
        matrix_id: int | None = None,
        primitive_pass: Literal["all", "surface", "wire"] = "all",
    ) -> None:
        if primitive_pass not in {"all", "surface", "wire"}:
            raise ValueError(f"unsupported primitive pass: {primitive_pass!r}")
        draw_surface = primitive_pass != "wire" and record.mode in {"surface", "wire_surface"}
        draw_wire = primitive_pass != "surface" and record.mode in {"wire", "wire_surface"}
        batch_resource = resource is not None
        if batch_resource:
            binding = record.material_binding
            cutout = binding is not None and binding.opacity_threshold > 0.0
            if primitive_pass == "wire":
                if not draw_wire or opacity != 1.0:
                    raise ValueError("batch resource requires opaque wire")
            elif not draw_surface or draw_wire or (not cutout and (
                    opacity != 1.0 or (binding is not None and binding.opacity_texture is not None))):
                raise ValueError("batch resource requires an opaque or cutout surface")
        else:
            resource = self._resources[_source_cache_key(record.source)]
        material_name = (
            "surface_flat_lambert"
            if record.shading == "flat_lambert"
            else "surface_unlit"
        )
        material_binding = record.material_binding
        draw_color = record.color
        has_texture = (
            record.material_binding is not None
            and record.material_binding.base_color_texture_path is not None
        )
        if record.material_binding is not None:
            material_name = record.material_binding.name
        if has_texture and record.mode == "wire":
            # 纯 wire 不绘制面；edge path 使用 Point resource 和 surface
            # shader，不能把纹理 sampler 绑定到不声明该 sampler 的 shader。
            material_name = (
                "surface_flat_lambert"
                if record.shading == "flat_lambert"
                else "surface_unlit"
            )
            draw_color = record.color
            material_binding = None
        if draw_surface and has_texture and resource.textured is None:
            raise RuntimeError(
                "纹理 record 缺少 Textured OpenGL resource",
            )
        material = self._viewport_materials.resolve(material_name)
        program = self._programs[material.shader_program]
        piece_ids = resource.piece_transform_id_buffer is not None
        rigid = (matrix_id is not None or piece_ids) and material.shader_program in {"surface", "usd_surface"}
        if rigid:
            from .material_library import _shader_path
            name = material.shader_program
            rigid = (material.vertex_shader == _shader_path(name + ".vert.glsl")
                     and material.fragment_shader == _shader_path(name + ".frag.glsl"))
        if rigid:
            program = self._programs["rigid_" + material.shader_program]
        program.bind()
        if rigid:
            self._functions.glUniform1i(program.uniformLocation("use_piece_transform_id"), int(piece_ids))
            self._transform_buffers._functions.glUniform1ui(
                program.uniformLocation("draw_transform_id"), 0 if matrix_id is None else matrix_id,
            )
        self._set_uniform_if_present(program, "projection", projection)
        self._set_uniform_if_present(program, "view", view)
        self._set_uniform_if_present(
            program,
            "light_dir",
            QVector3D(*_LAMBERT_LIGHT_DIRECTION),
        )
        self._set_uniform_if_present(
            program,
            "color",
            QVector3D(*draw_color),
        )
        if (
            program.uniformLocation("material_base_color") >= 0
            and (
                material_binding is None
                or material_binding.base_color is None
            )
        ):
            self._set_uniform_if_present(
                program,
                "material_base_color",
                QVector3D(*draw_color),
            )
        self._material_runtime.bind(
            material,
            program,
            binding=material_binding,
        )
        opacity_location = program.uniformLocation("material_opacity")
        if opacity < 1.0 and opacity_location < 0:
            raise ValueError(
                f"transparent material {material_name!r} requires material_opacity",
            )
        if opacity_location >= 0:
            self._functions.glUniform1f(opacity_location, opacity)
        alpha_from_texture = material_binding is not None and material_binding.opacity_texture is not None
        threshold = 0.0 if material_binding is None or record.mode == "wire" else material_binding.opacity_threshold
        alpha_location = program.uniformLocation("opacity_from_base_color_alpha")
        threshold_location = program.uniformLocation("material_opacity_threshold")
        if alpha_from_texture and alpha_location < 0:
            raise ValueError(f"material {material_name!r} requires opacity_from_base_color_alpha")
        if threshold > 0.0 and threshold_location < 0:
            raise ValueError(f"material {material_name!r} requires material_opacity_threshold")
        if alpha_location >= 0:
            program.setUniformValue(alpha_location, int(alpha_from_texture))
        if threshold_location >= 0:
            self._functions.glUniform1f(threshold_location, threshold)
        shading_location = program.uniformLocation("shading_mode")
        if shading_location >= 0:
            program.setUniformValue(
                shading_location,
                1 if record.shading == "flat_lambert" else 0,
            )
        if draw_surface:
            draw_resource = (
                resource.textured
                if has_texture
                else resource
            )
            assert draw_resource is not None
            draw_resource.vertex_array.bind()
            if batch_resource:
                first, count = resource.first_index, resource.triangle_index_count
            else:
                node_id, first, count = _source_draw_range(
                    record.source, resource, primitive_size=3, label="triangle")
            self._set_uniform_if_present(
                program,
                "model",
                _qmatrix4x4(model),
            )
            if resource.instance_count:
                draw_resource.triangle_index_buffer.bind()
                self._transform_buffers._functions.glDrawElementsInstanced(
                    _GL_TRIANGLES, count, 0x1405, shiboken6.VoidPtr(first * 4), resource.instance_count)
            else:
                self._draw_index_range(
                    draw_resource.triangle_index_buffer,
                    _GL_TRIANGLES,
                    first_index=first,
                    count=count,
                )
            draw_resource.vertex_array.release()
        if draw_wire:
            if has_texture and record.mode == "wire_surface":
                program.release()
                material_name = (
                    "surface_flat_lambert"
                    if record.shading == "flat_lambert"
                    else "surface_unlit"
                )
                material = self._viewport_materials.resolve(material_name)
                program = self._programs[material.shader_program]
                if rigid:
                    program = self._programs["rigid_" + material.shader_program]
                program.bind()
                if rigid:
                    self._functions.glUniform1i(program.uniformLocation("use_piece_transform_id"), int(piece_ids))
                    self._transform_buffers._functions.glUniform1ui(
                        program.uniformLocation("draw_transform_id"), 0 if matrix_id is None else matrix_id,
                    )
                self._set_uniform_if_present(
                    program,
                    "projection",
                    projection,
                )
                self._set_uniform_if_present(
                    program,
                    "view",
                    view,
                )
                self._set_uniform_if_present(
                    program,
                    "light_dir",
                    QVector3D(*_LAMBERT_LIGHT_DIRECTION),
                )
                self._set_uniform_if_present(
                    program,
                    "color",
                    QVector3D(*record.color),
                )
                self._functions.glUniform1f(
                    program.uniformLocation("material_opacity"), opacity,
                )
                shading_location = program.uniformLocation(
                    "shading_mode",
                )
            wire_threshold_location = program.uniformLocation("material_opacity_threshold")
            if wire_threshold_location >= 0:
                self._functions.glUniform1f(wire_threshold_location, 0.0)
            self._set_uniform_if_present(program, "opacity_from_base_color_alpha", 0)
            if shading_location >= 0:
                program.setUniformValue(shading_location, 0)
            if batch_resource:
                first, count = resource.first_edge_index, resource.edge_index_count
            else:
                node_id, first, count = _source_draw_range(
                    record.source, resource, primitive_size=2, label="edge",
                )
            self._set_uniform_if_present(
                program,
                "model",
                _qmatrix4x4(model),
            )
            resource.vertex_array.bind()
            if resource.instance_count:
                resource.edge_index_buffer.bind()
                self._transform_buffers._functions.glDrawElementsInstanced(
                    _GL_LINES, count, 0x1405, shiboken6.VoidPtr(first * 4), resource.instance_count)
            else:
                self._draw_index_range(
                    resource.edge_index_buffer, _GL_LINES, first_index=first, count=count,
                )
            resource.vertex_array.release()
        program.release()

    def render_depth(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        restore_framebuffer: int = 0,
    ) -> None:
        """更新辅助 depth attachment；与 Object-ID 共享一次几何遍历。"""

        self._require_initialized()
        batches, covered = self._sync_pick_state(snapshot, preview_xforms)
        self._update_object_id(
            snapshot, camera, batches, covered, preview_xforms=preview_xforms,
            restore_framebuffer=restore_framebuffer, force=True,
        )

    def draw_guide_overlay(self, records: tuple[Any, ...], camera: ViewportCamera) -> None:
        self._require_initialized()
        if not records:
            return
        projection, view = _camera_matrices(camera, self._width, self._height)
        batches = {}
        faces = []
        for record in records:
            color = record.color_override if record.color_override is not None else (
                (1.0, 0.55, 0.0) if record.selected else (1.0, 1.0, 1.0))
            if hasattr(record.guide, "triangles"):
                color = record.color_override if record.color_override is not None else record.guide.color
                opacity = record.guide.opacity if record.opacity == 1.0 else record.opacity
                for triangle in record.guide.triangles:
                    vertices = [(record.world_points[i], color) for i in triangle]
                    depth = sum(view.map(QVector3D(*p)).z() for p, _color in vertices) / 3
                    faces.append((depth, opacity, vertices))
                continue
            vertices = batches.setdefault(record.opacity, [])
            vertices.extend((record.world_points[index], color) for edge in record.guide.edges for index in edge)
        for _depth, opacity, vertices in sorted(faces, key=lambda item: item[0]):
            self._draw_gizmo_vertex_batch([], vertices, projection, view, depth_test=True,
                                          opacity=opacity, two_sided=True)
        for opacity, vertices in batches.items():
            self._draw_gizmo_vertex_batch(vertices, [], projection, view, depth_test=True,
                                          line_width=1.0, opacity=opacity)

    def draw_trajectory_points(
        self,
        records: tuple[Any, ...],
        camera: ViewportCamera,
    ) -> None:
        if not records:
            return
        projection, view = _camera_matrices(camera, self._width, self._height)
        vertices = _build_trajectory_point_vertices(records, camera, self._logical_width, self._logical_height)
        self._draw_gizmo_vertex_batch([], vertices, projection, view, depth_test=True)

    def read_scene_depth(self, x: int, y: int, *, restore_framebuffer: int = 0) -> float:
        self._require_initialized()
        return self._object_id_pass.read_depth(x, y, restore_framebuffer=restore_framebuffer)

    def draw_gizmo_overlay(
        self,
        gizmo_snapshot: ViewportGizmoSnapshot,
        camera: ViewportCamera,
    ) -> None:
        """在当前主 framebuffer 上绘制 Qt Gizmo overlay。"""

        self._require_initialized()
        projection = QMatrix4x4()
        projection.perspective(
            camera.fov_y_degrees,
            self._width / self._height,
            camera.near,
            camera.far,
        )
        view = QMatrix4x4()
        view.lookAt(
            QVector3D(*camera.position),
            QVector3D(*camera.target),
            QVector3D(*camera.up),
        )
        self._draw_gizmo_snapshot(gizmo_snapshot, projection, view, camera)

    def render_object_id(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        restore_framebuffer: int = 0,
    ) -> None:
        """只更新一次 Object-ID Pass，不执行颜色和 Gizmo 绘制。"""

        self._require_initialized()
        batches, covered = self._sync_pick_state(snapshot, preview_xforms)
        self._update_object_id(
            snapshot, camera, batches, covered, preview_xforms=preview_xforms,
            restore_framebuffer=restore_framebuffer, force=False,
        )

    def _sync_pick_state(
        self,
        snapshot: ViewportRenderSnapshot,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...],
    ) -> tuple[tuple[_OpaqueBatch, ...], frozenset[int]]:
        self._sync_transforms(snapshot)
        self._sync_resources(snapshot)
        return self._opaque_batches.sync(self, snapshot, preview_xforms, self._resource_sources(snapshot))

    def _update_object_id(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        batches: tuple[_OpaqueBatch, ...],
        covered: frozenset[int],
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...],
        restore_framebuffer: int,
        force: bool,
    ) -> None:
        key = self._auxiliary_state_key(snapshot, camera, preview_xforms)
        if not force and self._auxiliary_key == key:
            return
        self._auxiliary_key = None
        self._auxiliary_snapshot = None
        self._auxiliary_preview_xforms = ()
        self._opaque_batches.prepare_pick(self)
        self._object_id_pass.render(
            snapshot, camera, self._resources,
            preview_xforms=preview_xforms,
            restore_framebuffer=restore_framebuffer,
            batches=batches, covered=covered,
        )
        self._auxiliary_key = key
        self._auxiliary_snapshot = snapshot
        self._auxiliary_preview_xforms = tuple(preview_xforms)

    def render_selection_highlight(
        self,
        selected_object_id: int | None,
        selected_view_ids: tuple[int, ...],
        *,
        downsample_factor: int = 2,
        restore_framebuffer: int = 0,
    ) -> None:
        """从当前 Object-ID texture 生成并合成选中高亮。"""

        self._require_initialized()
        self._selection_highlight_pass._validate_factor(downsample_factor)
        if selected_object_id is None:
            return
        if isinstance(selected_object_id, bool) or not isinstance(
            selected_object_id,
            int,
        ):
            raise TypeError("selected_object_id 必须是整数或 None")
        if not 0 <= selected_object_id <= 255:
            raise ValueError("selected_object_id 必须位于 0..255")
        view_ids = tuple(selected_view_ids)
        for view_id in view_ids:
            if isinstance(view_id, bool) or not isinstance(view_id, int):
                raise TypeError("selected_view_ids 必须包含整数")
            if view_id < 0 or view_id >= PickIdCodec._MAX_VIEW_CODE:
                raise ValueError("selected_view_ids 包含超出 24-bit 范围的 ID")
        tokens = view_ids or (None,)
        object_id_texture = self._object_id_pass.color_texture_id
        width, height = self._object_id_pass.size
        for view_id in tokens:
            selected_view_code = 0 if view_id is None else view_id + 1
            self._selection_highlight_pass.render_mask(
                object_id_texture,
                width,
                height,
                selected_object_id,
                selected_view_code,
                downsample_factor,
                restore_framebuffer=restore_framebuffer,
            )
            self._selection_highlight_pass.composite(
                width,
                height,
                restore_framebuffer=restore_framebuffer,
            )

    def read_object_id(
        self,
        x: int,
        y: int,
        *,
        restore_framebuffer: int = 0,
    ) -> int:
        """读取当前 Object-ID FBO 的一个像素。"""

        self._require_initialized()
        return self._object_id_pass.read_object_id(
            x,
            y,
            restore_framebuffer=restore_framebuffer,
        )

    def read_pick_id(
        self,
        x: int,
        y: int,
        *,
        restore_framebuffer: int = 0,
    ) -> tuple[int, int, int, int]:
        """读取当前 Object-ID FBO 的 RGBA 整数像素。"""

        self._require_initialized()
        return self._object_id_pass.read_pick_id(
            x,
            y,
            restore_framebuffer=restore_framebuffer,
        )

    def pick_scene_pixel(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        x: int,
        y: int,
        *,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = (),
        restore_framebuffer: int = 0,
    ) -> tuple[int, int | None] | None:
        """Pick nearest scene entity at framebuffer pixel ``(x, y)`` across Mesh and 3DGS."""

        self._require_initialized()
        rgba = self._object_id_pass.read_pick_id(
            x,
            y,
            restore_framebuffer=restore_framebuffer,
        )
        mesh_decoded = PickIdCodec.decode(*rgba)
        if not snapshot.gaussian_splats:
            return mesh_decoded

        try:
            mesh_depth = self._object_id_pass.read_depth(
                x,
                y,
                restore_framebuffer=restore_framebuffer,
            )
        except (RuntimeError, TypeError, ValueError, OSError):
            mesh_depth = 1.0
        max_depth01 = (
            float(mesh_depth)
            if math.isfinite(mesh_depth) and 0.0 <= mesh_depth < 1.0 - 1.0e-6
            else 1.0
        )
        gs_hit = self.pick_gaussian_pixel(
            snapshot,
            camera,
            x,
            y,
            preview_xforms=preview_xforms,
            max_depth01=max_depth01,
        )
        if gs_hit is not None and gs_hit.object_id != 0:
            return (int(gs_hit.object_id), None)
        return mesh_decoded

    def release(self) -> None:
        if not self._initialized:
            return
        self._opaque_batches.release()
        self._wire_batches.release()
        self._transform_buffers.release()
        self._resource_records = None
        self._planned_sources = {}
        self._remaining_records = None
        self._remaining_key = None
        self._remaining = ()
        self._compaction_keys.clear()
        self._compaction_registry_key = None
        for resource in self._resources.values():
            _call_destroy_resource(resource)
        self._resources.clear()
        self._topology_cache.clear()
        if self._gizmo_vertex_array is not None and shiboken6.isValid(self._gizmo_vertex_array):
            self._gizmo_vertex_array.destroy()
        if self._gizmo_vertex_buffer is not None and shiboken6.isValid(self._gizmo_vertex_buffer):
            self._gizmo_vertex_buffer.destroy()
        self._gizmo_vertex_array = None
        self._gizmo_vertex_buffer = None
        self._gizmo_program = None
        self._object_id_pass.release()
        self._selection_highlight_pass.release()
        self._particle_pass.release()
        self._gaussian_pass.release()
        self._grid.release()
        self._material_runtime.clear()
        self._shader_library.clear()
        self._programs.clear()
        self._functions = None
        self._auxiliary_key = None
        self._auxiliary_snapshot = None
        self._auxiliary_preview_xforms = ()
        self._initialized = False

    def _auxiliary_state_key(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        preview_xforms: tuple[tuple[str, Mat44Tuple], ...],
    ) -> tuple[object, ...]:
        return (
            id(snapshot),
            None if snapshot.transform_state is None else snapshot.transform_state.revision,
            self._opaque_batches.generation,
            tuple(_source_node_id(record.source) for record in snapshot.records if record.visible),
            camera.position,
            camera.target,
            camera.up,
            camera.fov_y_degrees,
            camera.near,
            camera.far,
            preview_xforms,
        )

    @staticmethod
    def _set_uniform_if_present(
        program: QOpenGLShaderProgram,
        name: str,
        value: object,
    ) -> None:
        location = program.uniformLocation(name)
        if location >= 0:
            program.setUniformValue(location, value)  # type: ignore[arg-type]

    def _draw_gizmo_snapshot(
        self,
        gizmo_snapshot: ViewportGizmoSnapshot,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        camera: ViewportCamera,
    ) -> None:
        """在 Scene 绘制完成后绘制 Gizmo overlay。"""

        if not gizmo_snapshot.records and not gizmo_snapshot.light_records:
            return
        if gizmo_snapshot.light_records:
            self._draw_light_gizmo_records(
                gizmo_snapshot.light_records,
                projection,
                view,
            )
        if not gizmo_snapshot.records:
            return
        line_vertices, triangle_vertices = _build_gizmo_vertices(
            gizmo_snapshot.records,
            camera,
            self._logical_width,
            self._logical_height,
        )
        self._draw_gizmo_vertex_batch(
            line_vertices,
            triangle_vertices,
            projection,
            view,
        )

    def _draw_light_gizmo_records(
        self,
        records: tuple[ViewportLightGizmoRecord, ...],
        projection: QMatrix4x4,
        view: QMatrix4x4,
    ) -> None:
        """绘制通用灯光折线和屏幕等尺寸操作柄。"""

        line_vertices, triangle_vertices = _build_light_gizmo_vertices(
            records,
            projection,
            view,
            self._logical_width,
            self._logical_height,
        )
        self._draw_gizmo_vertex_batch(
            line_vertices,
            triangle_vertices,
            projection,
            view,
        )

    def _draw_gizmo_vertex_batch(
        self,
        line_vertices: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
        triangle_vertices: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
        projection: QMatrix4x4,
        view: QMatrix4x4,
        *,
        depth_test: bool = False,
        line_width: float = 2.0,
        opacity: float = 1.0,
        two_sided: bool = False,
    ) -> None:
        """绘制一批带颜色的 Gizmo 线段和三角形顶点。"""

        if not line_vertices and not triangle_vertices:
            return
        assert self._functions is not None
        assert self._gizmo_program is not None
        assert self._gizmo_vertex_buffer is not None
        assert self._gizmo_vertex_array is not None
        vertices = line_vertices + triangle_vertices
        vertex_bytes = struct.pack(
            "<" + "f" * (len(vertices) * 6),
            *(
                component
                for point, color in vertices
                for component in (*point, *color)
            ),
        )

        context = QOpenGLContext.currentContext()
        assert context is not None
        functions = context.extraFunctions()
        previous_width = functions.glGetFloatv(_GL_LINE_WIDTH)
        previous_width = float(previous_width[0] if isinstance(previous_width, (tuple, list)) else previous_width)
        previous = (
            bool(functions.glIsEnabled(_GL_DEPTH_TEST)),
            bool(_gl_scalar(functions.glGetIntegerv(_GL_DEPTH_WRITEMASK))),
            _gl_scalar(functions.glGetIntegerv(_GL_DEPTH_FUNC)),
            _gl_scalar(functions.glGetIntegerv(_GL_CURRENT_PROGRAM)),
            _gl_scalar(functions.glGetIntegerv(_GL_VERTEX_ARRAY_BINDING)),
            _gl_scalar(functions.glGetIntegerv(_GL_ARRAY_BUFFER_BINDING)),
        )
        previous_blend = bool(functions.glIsEnabled(_GL_BLEND))
        previous_cull = bool(functions.glIsEnabled(0x0B44)) if two_sided else None  # GL_CULL_FACE
        blend_factors = tuple(_gl_scalar(functions.glGetIntegerv(token)) for token in (
            _GL_BLEND_SRC_RGB, _GL_BLEND_DST_RGB, _GL_BLEND_SRC_ALPHA, _GL_BLEND_DST_ALPHA,
        ))
        try:
            if two_sided:
                functions.glDisable(0x0B44)
            self._gizmo_program.bind()
            self._functions.glUniform1f(self._gizmo_program.uniformLocation("opacity"), opacity)
            if opacity < 1.0:
                functions.glEnable(_GL_BLEND)
                functions.glBlendFuncSeparate(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA,
                                             _GL_ONE, _GL_ONE_MINUS_SRC_ALPHA)
            self._gizmo_program.setUniformValue("projection", projection)
            self._gizmo_program.setUniformValue("view", view)
            self._gizmo_vertex_array.bind()
            self._gizmo_vertex_buffer.bind()
            self._gizmo_vertex_buffer.allocate(vertex_bytes, len(vertex_bytes))
            self._gizmo_program.enableAttributeArray("position")
            self._gizmo_program.setAttributeBuffer(
                "position",
                _GL_FLOAT,
                0,
                3,
                6 * 4,
            )
            self._gizmo_program.enableAttributeArray("color")
            self._gizmo_program.setAttributeBuffer(
                "color",
                _GL_FLOAT,
                3 * 4,
                3,
                6 * 4,
            )

            if depth_test:
                functions.glEnable(_GL_DEPTH_TEST)
                functions.glDepthFunc(_GL_LEQUAL)
            else:
                functions.glDisable(_GL_DEPTH_TEST)
            self._functions.glDepthMask(False)
            line_count = len(line_vertices)
            triangle_count = len(triangle_vertices)
            if line_count:
                functions.glLineWidth(line_width * self._height / self._logical_height)
                self._functions.glDrawArrays(_GL_LINES, 0, line_count)
            if triangle_count:
                self._functions.glDrawArrays(
                    _GL_TRIANGLES,
                    line_count,
                    triangle_count,
                )
        finally:
            if two_sided and previous_cull:
                functions.glEnable(0x0B44)
            functions.glBlendFuncSeparate(*blend_factors)
            if previous_blend:
                functions.glEnable(_GL_BLEND)
            else:
                functions.glDisable(_GL_BLEND)
            if previous[0]:
                functions.glEnable(_GL_DEPTH_TEST)
            else:
                functions.glDisable(_GL_DEPTH_TEST)
            functions.glDepthMask(previous[1])
            functions.glDepthFunc(previous[2])
            functions.glLineWidth(previous_width)
            functions.glUseProgram(previous[3])
            functions.glBindVertexArray(previous[4])
            functions.glBindBuffer(_GL_ARRAY_BUFFER, previous[5])

    def _resource_sources(
        self,
        snapshot: ViewportRenderSnapshot,
    ) -> dict[object, ViewportMeshSource]:
        """Select one upload policy per Geometry-level GPU resource."""

        if self._resource_records is snapshot.records:
            return self._planned_sources
        sources: dict[object, ViewportMeshSource] = {}
        for record in snapshot.records:
            if not record.visible or not record.source.point_count:
                continue
            key = _source_cache_key(record.source)
            current = sources.get(key)
            position_upload = _source_position_upload(record.source)
            if (
                current is None
                or position_upload == "once_per_paint"
            ):
                sources[key] = record.source
        return sources

    def _compaction_keys_for_snapshot(
        self,
        snapshot: ViewportRenderSnapshot,
    ) -> set:
        from .material_library import _shader_path

        shader_paths = {
            name: (_shader_path(name + ".vert.glsl"), _shader_path(name + ".frag.glsl"))
            for name in ("surface", "usd_surface")
        }
        keys = {
            _source_cache_key(record.source)
            for record in snapshot.records
            if record.visible and record.source.point_count
        }
        for record in snapshot.records:
            binding = record.material_binding
            name = (binding.name if binding is not None else
                    "surface_flat_lambert" if record.shading == "flat_lambert" else "surface_unlit")
            material = self._viewport_materials.resolve(name)
            if (_source_position_upload(record.source) != "once_per_resource"
                    or (material.vertex_shader, material.fragment_shader)
                    != shader_paths.get(material.shader_program)):
                keys.discard(_source_cache_key(record.source))
        return keys

    def _sync_resources(self, snapshot: ViewportRenderSnapshot) -> None:
        registry_key = tuple(
            (material.name, material.shader_program,
             material.vertex_shader, material.fragment_shader)
            for material in self._viewport_materials.values()
        )
        if (self._resource_records is snapshot.records
                and self._compaction_registry_key == registry_key):
            return
        self._compaction_keys = self._compaction_keys_for_snapshot(snapshot)
        active_keys = {
            _source_cache_key(record.source)
            for record in snapshot.records
            if record.visible and record.source.point_count
        }
        textured_sources: dict[
            tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]],
            ViewportMeshSource,
        ] = {}
        textured_attributes: dict[
            tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]],
            str,
        ] = {}
        for record in snapshot.records:
            if not record.visible or not record.source.point_count:
                continue
            binding = record.material_binding
            if binding is None or binding.base_color_texture_path is None:
                continue
            key = _source_cache_key(record.source)
            attribute = record.source.uv_attribute
            previous_attribute = textured_attributes.get(key)
            if previous_attribute is not None and previous_attribute != attribute:
                raise ValueError(
                    "同一 Geometry 的 textured View 使用了多个 UV attribute: "
                    f"{previous_attribute!r} 与 {attribute!r}",
                )
            textured_attributes[key] = attribute
            textured_sources.setdefault(key, record.source)
        for key in tuple(self._resources):
            if key not in active_keys:
                _call_destroy_resource(self._resources.pop(key))

        resource_sources = self._resource_sources(snapshot)
        for key, source in resource_sources.items():
            current = self._resources.get(key)
            texture_source = textured_sources.get(key)
            if current is not None and current.compacted == (key in self._compaction_keys) and (
                texture_source is None
                or (
                    current.textured is not None
                    and current.textured.uv_attribute == texture_source.uv_attribute
                )
            ):
                continue
            if current is not None:
                _call_destroy_resource(self._resources.pop(key))
            self._resources[key] = self._create_resource_from_source(
                source,
                texture_source=texture_source,
            )
        self._planned_sources = resource_sources
        self._resource_records = snapshot.records
        self._compaction_registry_key = registry_key
        self._auxiliary_key = None
        self._auxiliary_snapshot = None

    def _sync_dynamic_positions(self, snapshot: ViewportRenderSnapshot) -> None:
        """把当前 CPU 点位置写进已创建的 GPU buffer，不重建 snapshot。

        Solver examples update the existing Geometry point buffer every frame.
        Rebuilding the whole Scene snapshot for that change needlessly walks the
        editor outliner and is unsafe with PySide6's Wayland bindings.

        buffer 尺寸固定，因此逐帧校验字节数，避免 geometry 数量变化时越界写入。
        """
        paint_sources: dict[object, ViewportMeshSource] = {}
        for record in snapshot.records:
            if not record.visible or record.source.point_count == 0:
                continue
            if _source_position_upload(record.source) != "once_per_paint":
                continue
            key = _source_cache_key(record.source)
            paint_sources.setdefault(key, record.source)

        runtime_map = dict(snapshot.runtime_positions)
        for key, source in paint_sources.items():
            resource = self._resources.get(key)
            if resource is None:
                continue
            positions = runtime_map.get(key)
            if positions is None:
                positions = source.geometry.point_attribs["__ektro_origin_P"]
            position_bytes = _ek_array_bytes(positions, "origin_positions")
            if len(position_bytes) != resource.position_count * 12:
                raise ValueError(
                    "origin_positions 数量与已分配的 Qt position buffer 不一致: "
                    f"positions={len(position_bytes) // 12}, "
                    f"buffer={resource.position_count}",
                )
            resource.position_buffer.bind()
            resource.position_buffer.write(0, position_bytes, len(position_bytes))
            resource.position_buffer.release()
            textured = resource.textured
            if textured is None:
                continue
            vertex_indices = source.geometry.vertex_point_indices()
            if int(vertex_indices.shape[0]) != textured.vertex_position_count:
                raise ValueError(
                    "vertex 数量与已分配的 Qt textured position buffer 不一致: "
                    f"vertices={int(vertex_indices.shape[0])}, "
                    f"buffer={textured.vertex_position_count}",
                )
            # 复用 scratch；不要每帧重新分配（CPU ek.zeros 是逐元素 Python 循环）。
            textured.staged_positions = stage_vertex_positions(
                positions,
                vertex_indices,
                out=textured.staged_positions,
            )
            vertex_bytes = _ek_array_bytes(
                textured.staged_positions,
                "vertex_positions",
            )
            textured.position_buffer.bind()
            textured.position_buffer.write(0, vertex_bytes, len(vertex_bytes))
            textured.position_buffer.release()

    def _create_resource_from_source(
        self,
        source: ViewportMeshSource,
        *,
        texture_source: ViewportMeshSource | None,
    ) -> _QtMeshGpuResource:
        """只在 source cache miss 时上传一次静态 Geometry。"""

        return self._create_indexed_resource_from_source(
            source,
            texture_source=texture_source,
        )

    def _create_indexed_resource_from_source(
        self,
        source: ViewportMeshSource,
        *,
        texture_source: ViewportMeshSource | None,
    ) -> _QtMeshGpuResource:
        """从 Ektro source 直接创建 Qt indexed buffer。"""

        topology = self._topology_for_source(source)
        geometry = source.geometry
        positions = geometry.point_attribs["__ektro_origin_P"]
        triangles = topology.triangle_point_indices()
        from .viewport_topology_staging import stage_draw_topology

        triangle_offsets, edge_offsets, generated_edges = stage_draw_topology(topology)
        triangle_offsets, edge_offsets = _format_draw_offsets(triangle_offsets, edge_offsets)

        edges = (
            source.edge_indices
            if source.edge_indices is not None
            else generated_edges
        )
        position_count = _array_count(positions, "origin_positions")

        position_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        triangle_index_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        edge_index_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        position_usage = (
            QOpenGLBuffer.UsagePattern.DynamicDraw
            if source.position_upload == "once_per_paint"
            else QOpenGLBuffer.UsagePattern.StaticDraw
        )
        for buffer, label in (
            (position_buffer, "position"),
            (triangle_index_buffer, "triangle index"),
            (edge_index_buffer, "edge index"),
        ):
            if not buffer.create():
                raise RuntimeError(f"无法创建 Qt OpenGL {label} buffer")
            buffer.setUsagePattern(
                position_usage
                if buffer is position_buffer
                else QOpenGLBuffer.UsagePattern.StaticDraw,
            )

        position_bytes = _ek_array_bytes(positions, "origin_positions")
        triangle_bytes = _ek_array_bytes(triangles, "triangle_indices")
        edge_bytes = _ek_array_bytes(edges, "edge_indices")
        compacted = _source_cache_key(source) in self._compaction_keys
        if compacted:
            from .viewport_vertex_compaction import _compact_streams

            position_bytes, (triangle_bytes, edge_bytes), _ = _compact_streams(
                position_bytes, (triangle_bytes, edge_bytes),
            )
        position_buffer.bind()
        position_buffer.allocate(position_bytes, len(position_bytes))
        position_buffer.release()
        triangle_index_buffer.bind()
        triangle_index_buffer.allocate(triangle_bytes, len(triangle_bytes))
        triangle_index_buffer.release()
        edge_index_buffer.bind()
        edge_index_buffer.allocate(edge_bytes, len(edge_bytes))
        edge_index_buffer.release()

        vertex_array = QOpenGLVertexArrayObject()
        if not vertex_array.create():
            position_buffer.destroy()
            triangle_index_buffer.destroy()
            edge_index_buffer.destroy()
            raise RuntimeError("无法创建 Qt OpenGL vertex array")
        vertex_array.bind()
        position_buffer.bind()
        for program_name in ("surface", "usd_surface", "object_id"):
            program = self._programs[program_name]
            program.bind()
            program.enableAttributeArray("position")
            program.setAttributeBuffer(
                "position",
                _GL_FLOAT,
                0,
                3,
                3 * 4,
            )
            program.release()
        triangle_index_buffer.bind()
        position_buffer.release()
        triangle_index_buffer.release()
        vertex_array.release()

        textured = None
        if texture_source is not None:
            uv_attribute = texture_source.uv_attribute
            uv_values = geometry.vertex_attribs.get(uv_attribute)
            if uv_values is None:
                raise ValueError(
                    "纹理 Geometry 缺少 canonical UV attribute: "
                    f"{uv_attribute!r}",
                )
            vertex_point_indices = geometry.vertex_point_indices()
            vertex_positions = stage_vertex_positions(
                positions,
                vertex_point_indices,
            )
            vertex_triangles = (
                texture_source.triangle_vertex_indices
                if texture_source.triangle_vertex_indices is not None
                else topology.triangle_vertex_indices()
            )
            if vertex_triangles.shape != triangles.shape:
                raise ValueError(
                    "point 与 vertex triangle topology 的 shape 不一致",
                )
            vertex_count = _array_count(
                vertex_positions,
                "vertex_positions",
            )
            uv_count = _array_count(uv_values, "uv_values")
            if vertex_count != uv_count:
                raise ValueError(
                    "vertex Position 与 vertex UV 数量不一致: "
                    f"positions={vertex_count}, uv={uv_count}",
                )

            textured_position_buffer = QOpenGLBuffer(
                QOpenGLBuffer.Type.VertexBuffer,
            )
            textured_triangle_index_buffer = QOpenGLBuffer(
                QOpenGLBuffer.Type.IndexBuffer,
            )
            textured_uv_buffer = QOpenGLBuffer(
                QOpenGLBuffer.Type.VertexBuffer,
            )
            textured_position_usage = (
                QOpenGLBuffer.UsagePattern.DynamicDraw
                if source.position_upload == "once_per_paint"
                else QOpenGLBuffer.UsagePattern.StaticDraw
            )
            for buffer, label in (
                (textured_position_buffer, "textured position"),
                (textured_triangle_index_buffer, "textured triangle index"),
                (textured_uv_buffer, "textured UV"),
            ):
                if not buffer.create():
                    raise RuntimeError(f"无法创建 Qt OpenGL {label} buffer")
                buffer.setUsagePattern(
                    textured_position_usage
                    if buffer is textured_position_buffer
                    else QOpenGLBuffer.UsagePattern.StaticDraw,
                )

            vertex_position_bytes = _ek_array_bytes(
                vertex_positions,
                "vertex_positions",
            )
            vertex_triangle_bytes = _ek_array_bytes(
                vertex_triangles,
                "vertex_triangle_indices",
            )
            uv_bytes = _ek_array_bytes(uv_values, "uv_values")
            if compacted:
                vertex_position_bytes, (vertex_triangle_bytes,), uv_bytes = _compact_streams(
                    vertex_position_bytes, (vertex_triangle_bytes,), uv_bytes,
                )
            textured_position_buffer.bind()
            textured_position_buffer.allocate(vertex_position_bytes, len(vertex_position_bytes))
            textured_position_buffer.release()
            textured_triangle_index_buffer.bind()
            textured_triangle_index_buffer.allocate(vertex_triangle_bytes, len(vertex_triangle_bytes))
            textured_triangle_index_buffer.release()
            textured_uv_buffer.bind()
            textured_uv_buffer.allocate(uv_bytes, len(uv_bytes))
            textured_uv_buffer.release()

            textured_vertex_array = QOpenGLVertexArrayObject()
            if not textured_vertex_array.create():
                textured_position_buffer.destroy()
                textured_triangle_index_buffer.destroy()
                textured_uv_buffer.destroy()
                raise RuntimeError("无法创建 Qt OpenGL textured vertex array")
            textured_vertex_array.bind()
            textured_position_buffer.bind()
            usd_program = self._programs["usd_surface"]
            usd_program.bind()
            usd_program.enableAttributeArray("position")
            usd_program.setAttributeBuffer(
                "position",
                _GL_FLOAT,
                0,
                3,
                3 * 4,
            )
            usd_program.release()
            textured_uv_buffer.bind()
            usd_program.bind()
            usd_program.enableAttributeArray("uv")
            usd_program.setAttributeBuffer(
                "uv",
                _GL_FLOAT,
                0,
                2,
                2 * 4,
            )
            usd_program.release()
            textured_triangle_index_buffer.bind()
            textured_position_buffer.release()
            textured_uv_buffer.release()
            textured_triangle_index_buffer.release()
            textured_vertex_array.release()
            textured = _QtTexturedMeshGpuResource(
                position_buffer=textured_position_buffer,
                triangle_index_buffer=textured_triangle_index_buffer,
                uv_buffer=textured_uv_buffer,
                vertex_array=textured_vertex_array,
                triangle_index_count=(
                    _array_count(vertex_triangles, "vertex_triangle_indices")
                    * 3
                ),
                uv_attribute=uv_attribute,
                vertex_position_count=vertex_count,
            )

        return _QtMeshGpuResource(
            key=_source_cache_key(source),
            position_buffer=position_buffer,
            triangle_index_buffer=triangle_index_buffer,
            edge_index_buffer=edge_index_buffer,
            vertex_array=vertex_array,
            position_count=position_count,
            triangle_index_count=_array_count(triangles, "triangle_indices") * 3,
            edge_index_count=_array_count(edges, "edge_indices") * 2,
            textured=textured,
            triangle_primitive_offsets=triangle_offsets,
            edge_primitive_offsets=edge_offsets,
            compacted=compacted,
        )

    def _topology_for_source(self, source: ViewportMeshSource) -> object:
        """返回 Ektro topology 对象，不在 Qt 层 materialize primitive。"""

        if source.render_topology is not None:
            return source.render_topology
        geometry_key = (id(source.geometry), source.source_revision)
        cached = self._topology_cache.get(geometry_key)
        if cached is not None:
            return cached
        topology = source.geometry.mesh(
            position_attr="__ektro_origin_P",
        ).topology
        self._topology_cache[geometry_key] = topology
        return topology

    def _draw_index_range(
        self,
        index_buffer: QOpenGLBuffer,
        primitive: int,
        *,
        first_index: int,
        count: int,
    ) -> None:
        """绘制一次 indexed range。"""

        if count <= 0:
            return
        assert self._functions is not None
        index_buffer.bind()
        self._functions.glDrawElements(
            primitive,
            int(count),
            _GL_UNSIGNED_INT,
            shiboken6.VoidPtr(
                int(first_index) * ctypes.sizeof(ctypes.c_uint32),
            ),
        )
        index_buffer.release()

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("QtOpenGLRenderer is not initialized")


class QtColorPresenter:
    """Present callback color frames above the current OpenGL framebuffer."""

    def __init__(self) -> None:
        self._image: QImage | None = None

    def initialize(self) -> None:
        """Reserve the presentation boundary; resources are lazy for QImage output."""

    @property
    def has_frame(self) -> bool:
        """返回当前是否已经缓存可重复绘制的颜色帧。"""

        return self._image is not None

    def present(self, frame: ViewportColorFrame) -> None:
        if not isinstance(frame, ViewportColorFrame):
            raise TypeError("frame must be ViewportColorFrame")
        color = frame.color
        if isinstance(color, QImage):
            image = color
        elif isinstance(color, QPixmap):
            image = color.toImage()
        else:
            to_qimage = getattr(color, "to_qimage", None)
            if not callable(to_qimage):
                raise TypeError(
                    "ViewportColorFrame.color must be QImage, QPixmap, "
                    "or expose to_qimage()"
                )
            image = to_qimage()
            if not isinstance(image, QImage):
                raise TypeError("color.to_qimage() must return QImage")
        if image.isNull():
            raise ValueError("ViewportColorFrame.color must not be a null image")
        self._image = image.convertToFormat(QImage.Format.Format_RGBA8888)

    def draw(self, widget: QWidget) -> None:
        if self._image is None:
            return
        painter = QPainter(widget)
        try:
            painter.drawImage(widget.rect(), self._image)
        finally:
            painter.end()

    def release(self) -> None:
        self._image = None


def _build_light_gizmo_vertices(
    records: tuple[ViewportLightGizmoRecord, ...],
    projection: QMatrix4x4,
    view: QMatrix4x4,
    viewport_width: int,
    viewport_height: int,
) -> tuple[
    list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    list[tuple[tuple[float, float, float], tuple[float, float, float]]],
]:
    """把灯光折线和屏幕像素操作柄转换为 OpenGL 顶点。"""

    lines: list[
        tuple[tuple[float, float, float], tuple[float, float, float]]
    ] = []
    triangles: list[
        tuple[tuple[float, float, float], tuple[float, float, float]]
    ] = []
    inverse_view, invertible = view.inverted()
    if not invertible:
        return lines, triangles
    inverse_right = inverse_view.mapVector(QVector3D(1.0, 0.0, 0.0)).normalized()
    inverse_up = inverse_view.mapVector(QVector3D(0.0, 1.0, 0.0)).normalized()
    projection_values = tuple(float(value) for value in projection.data())
    projection_x = projection_values[0]
    projection_y = projection_values[5]
    if abs(projection_x) <= 1.0e-12 or abs(projection_y) <= 1.0e-12:
        return lines, triangles

    for record in records:
        if not record.visible:
            continue
        for line in record.lines:
            for index, start in enumerate(line.points[:-1]):
                lines.extend(_line_vertices(start, line.points[index + 1], line.color))
            if line.closed:
                lines.extend(_line_vertices(line.points[-1], line.points[0], line.color))
        for handle in record.handles:
            view_point = view.map(QVector3D(*handle.world_position))
            depth = max(1.0e-6, -float(view_point.z()))
            half_x = handle.size_pixels * depth / (
                float(viewport_width) * abs(projection_x)
            )
            half_y = handle.size_pixels * depth / (
                float(viewport_height) * abs(projection_y)
            )
            center = handle.world_position
            right = tuple(float(value) for value in inverse_right.toTuple())
            up = tuple(float(value) for value in inverse_up.toTuple())
            color = _light_handle_color(handle.color, handle.hovered, handle.active)
            corners = (
                _add_point(
                    center,
                    _add_point(
                        _scale_point(right, -half_x),
                        _scale_point(up, -half_y),
                    ),
                ),
                _add_point(
                    center,
                    _add_point(
                        _scale_point(right, half_x),
                        _scale_point(up, -half_y),
                    ),
                ),
                _add_point(
                    center,
                    _add_point(
                        _scale_point(right, half_x),
                        _scale_point(up, half_y),
                    ),
                ),
                _add_point(
                    center,
                    _add_point(
                        _scale_point(right, -half_x),
                        _scale_point(up, half_y),
                    ),
                ),
            )
            triangles.extend(
                (
                    (corners[0], color),
                    (corners[1], color),
                    (corners[2], color),
                    (corners[0], color),
                    (corners[2], color),
                    (corners[3], color),
                ),
            )
    return lines, triangles


def _gnomon_reference_world_point(
    snapshot: ViewportGizmoSnapshot,
) -> Vec3Tuple | None:
    """Return the visible world-space Gizmo origin for this frame."""

    for record in snapshot.records:
        if not record.visible or record.space != "world":
            continue
        return (
            record.world_xform[3],
            record.world_xform[7],
            record.world_xform[11],
        )
    return None


def _light_handle_color(
    color: tuple[float, float, float],
    hovered: bool,
    active: bool,
) -> tuple[float, float, float]:
    factor = 1.0
    if hovered:
        factor = 1.3
    if active:
        factor = 1.6
    return tuple(min(1.0, component * factor) for component in color)


def _build_trajectory_point_vertices(
    records: tuple[Any, ...],
    camera: ViewportCamera,
    viewport_width: int,
    viewport_height: int,
) -> list[tuple[Vec3Tuple, Vec3Tuple]]:
    _forward, right, up = _camera_basis(camera)
    vertices = []
    for record in records:
        radius = world_length_for_screen_pixels(camera, record.world_position, viewport_height, 4.0)
        if radius is None:
            continue
        origin = ek.vec3d(*record.world_position)
        corners = [tuple(origin + ek.vec3d(*axis) * radius * sign)
                   for axis, sign in ((up, 1), (right, 1), (up, -1), (right, -1))]
        vertices.extend((corners[index], record.color) for index in (0, 1, 2, 0, 2, 3))
    return vertices


def _build_gizmo_vertices(
    records: tuple[ViewportGizmoRecord, ...],
    camera: ViewportCamera,
    viewport_width: int,
    viewport_height: int,
) -> tuple[
    list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    list[tuple[tuple[float, float, float], tuple[float, float, float]]],
]:
    """根据 Gizmo 快照生成线段和三角形顶点流。"""

    lines: list[
        tuple[tuple[float, float, float], tuple[float, float, float]]
    ] = []
    triangles: list[
        tuple[tuple[float, float, float], tuple[float, float, float]]
    ] = []
    for record in (item for item in records if item.visible and item.box_size is not None):
        for start, end in _box_wire_segments(record):
            lines.extend(_line_vertices(start, end, (0.7, 0.7, 0.7)))
        for face, (axis, sign) in _BOX_FACES.items():
            quad = _box_face_quad(
                record, face, viewport_height,
                world_length_for_pixels=lambda point, height, pixels: world_length_for_screen_pixels(
                    camera, point, height, pixels),
            )
            if quad is None:
                continue
            color = ((1.0, 0.18, 0.12), (0.18, 0.82, 0.28), (0.18, 0.42, 1.0))[axis]
            if face in (record.hovered_box_face, record.active_box_face):
                color = (1.0, 0.86, 0.1)
            triangles.extend((quad[index], color) for index in (0, 1, 2, 0, 2, 3))
            lines.extend((quad[index], color) for index in (0, 1, 1, 2, 2, 3, 3, 0))
    for record in records:
        if not record.visible:
            continue
        origin = (
            record.world_xform[3],
            record.world_xform[7],
            record.world_xform[11],
        )
        axis_x, axis_y, axis_z = _gizmo_axes(
            record.world_xform,
            record.space,
        )
        layout = resolve_gizmo_world_layout(
            size_pixels=record.size_pixels, size_world=record.size_world,
            world_origin=origin, viewport_height=viewport_height,
            world_length_for_pixels=lambda point, height, pixels: world_length_for_screen_pixels(
                camera, point, height, pixels),
        )
        if layout is None:
            continue
        axis_length = layout.translate_axis_length
        plane_center = layout.plane_center
        plane_half_size = layout.plane_half_size
        ring_radius = layout.rotate_ring_radius
        origin_screen = project_world_to_screen(
            camera,
            origin,
            viewport_width,
            viewport_height,
        )
        if (
            axis_length is None
            or plane_center is None
            or plane_half_size is None
            or ring_radius is None
            or origin_screen is None
        ):
            continue
        if record.mode in {"translate", "rt"}:
            for handle, direction, color in (
                ("x", axis_x, (1.0, 0.18, 0.12)),
                ("y", axis_y, (0.18, 0.82, 0.28)),
                ("z", axis_z, (0.18, 0.48, 1.0)),
            ):
                point = _add_point(
                    origin,
                    _scale_point(direction, axis_length),
                )
                lines.extend(
                    _line_vertices(
                        origin,
                        point,
                        _gizmo_color(record, handle, color),
                    ),
                )
            for handle, axis_u, axis_v, color in (
                (
                    "xy",
                    axis_x,
                    axis_y,
                    (1.0, 0.96, 0.84),
                ),
                (
                    "yz",
                    axis_y,
                    axis_z,
                    (0.88, 1.0, 0.92),
                ),
                (
                    "xz",
                    axis_x,
                    axis_z,
                    (0.90, 0.94, 1.0),
                ),
            ):
                triangles.extend(
                    _plane_vertices(
                        origin,
                        axis_u,
                        axis_v,
                        plane_center,
                        plane_half_size,
                        _gizmo_color(record, handle, color),
                    ),
                )
        if record.mode in {"rotate", "rt"}:
            for handle, axis_u, axis_v, color in (
                (
                    "rx",
                    axis_y,
                    axis_z,
                    (1.0, 0.18, 0.12),
                ),
                (
                    "ry",
                    axis_z,
                    axis_x,
                    (0.18, 0.82, 0.28),
                ),
                (
                    "rz",
                    axis_x,
                    axis_y,
                    (0.18, 0.48, 1.0),
                ),
            ):
                segments = visible_rotate_ring_segments(
                    origin,
                    axis_u,
                    axis_v,
                    ring_radius,
                    origin_screen,
                    layout.rotate_inner_guard_pixels,
                    lambda point: project_world_to_screen(
                        camera,
                        point,
                        viewport_width,
                        viewport_height,
                    ),
                )
                for start, end in segments:
                    lines.extend(
                        _line_vertices(
                            start,
                            end,
                            _gizmo_color(record, handle, color),
                        ),
                    )
    return lines, triangles


def _line_vertices(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    color: tuple[float, float, float],
) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    """构造一条带颜色的线段顶点。"""

    return ((start, color), (end, color))


def _plane_vertices(
    origin: tuple[float, float, float],
    axis_u: tuple[float, float, float],
    axis_v: tuple[float, float, float],
    center_offset: float,
    half_size: float,
    color: tuple[float, float, float],
) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]],
    ...,
]:
    """构造一个平移平面的三角形顶点。"""

    center = _add_point(
        origin,
        _add_point(
            _scale_point(axis_u, center_offset),
            _scale_point(axis_v, center_offset),
        ),
    )
    corners = (
        _add_point(
            center,
            _add_point(
                _scale_point(axis_u, -half_size),
                _scale_point(axis_v, -half_size),
            ),
        ),
        _add_point(
            center,
            _add_point(
                _scale_point(axis_u, half_size),
                _scale_point(axis_v, -half_size),
            ),
        ),
        _add_point(
            center,
            _add_point(
                _scale_point(axis_u, half_size),
                _scale_point(axis_v, half_size),
            ),
        ),
        _add_point(
            center,
            _add_point(
                _scale_point(axis_u, -half_size),
                _scale_point(axis_v, half_size),
            ),
        ),
    )
    return (
        (corners[0], color),
        (corners[1], color),
        (corners[2], color),
        (corners[0], color),
        (corners[2], color),
        (corners[3], color),
    )


def _gizmo_color(
    record: ViewportGizmoRecord,
    handle: GizmoHandle,
    color: tuple[float, float, float],
) -> tuple[float, float, float]:
    """根据 hover 和 active 状态增强操作柄颜色。"""

    blend = 0.0
    if record.hovered_handle == handle:
        blend = 0.55
    if record.active_handle == handle:
        blend = 0.75
    return tuple(
        component + (1.0 - component) * blend
        for component in color
    )


def _add_point(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> tuple[float, float, float]:
    """计算两个三维点或向量的和。"""

    return (
        first[0] + second[0],
        first[1] + second[1],
        first[2] + second[2],
    )


def _scale_point(
    value: tuple[float, float, float],
    factor: float,
) -> tuple[float, float, float]:
    """计算三维向量和标量的乘积。"""

    return (
        value[0] * factor,
        value[1] * factor,
        value[2] * factor,
    )


def _camera_matrices(
    camera: ViewportCamera,
    width: int,
    height: int,
) -> tuple[QMatrix4x4, QMatrix4x4]:
    """根据 viewport camera 构造 projection 和 view 矩阵。"""

    projection = QMatrix4x4()
    projection.perspective(
        camera.fov_y_degrees,
        float(width) / float(height),
        camera.near,
        camera.far,
    )
    view = QMatrix4x4()
    view.lookAt(
        QVector3D(*camera.position),
        QVector3D(*camera.target),
        QVector3D(*camera.up),
    )
    return projection, view


def _logical_to_framebuffer_pixel(
    x: float,
    y: float,
    logical_width: int,
    logical_height: int,
    framebuffer_width: int,
    framebuffer_height: int,
) -> tuple[int, int]:
    """Map a logical point to a top-left framebuffer pixel; Y is not flipped."""
    return (
        math.floor(x * framebuffer_width / logical_width),
        math.floor(y * framebuffer_height / logical_height),
    )


def _qt_to_gl_pixel(
    x: int,
    y: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    """把 Qt 左上角像素坐标转换为 OpenGL 左下角像素坐标。"""

    if not 0 <= x < width:
        raise IndexError(f"像素 x 超出 viewport 范围: {x}")
    if not 0 <= y < height:
        raise IndexError(f"像素 y 超出 viewport 范围: {y}")
    return x, height - 1 - y


def _qmatrix4x4(values: tuple[float, ...]) -> QMatrix4x4:
    matrix = QMatrix4x4()
    for row in range(4):
        start = row * 4
        matrix.setRow(
            row,
            QVector4D(*values[start : start + 4]),
        )
    return matrix


@lru_cache(maxsize=8192)
def _mat44_multiply(
    first: Mat44Tuple,
    second: Mat44Tuple,
) -> Mat44Tuple:
    """计算两个 row-major 4x4 矩阵的乘积。"""

    return tuple(
        sum(
            first[row * 4 + inner]
            * second[inner * 4 + column]
            for inner in range(4)
        )
        for row in range(4)
        for column in range(4)
    )


def _source_cache_key(
    source: ViewportMeshSource,
) -> tuple[int, int | str | None] | tuple[tuple[int, int | None], int | str | None, tuple[int, ...]]:
    """返回 Geometry 级 Qt resource cache key。"""

    material_batch_key = getattr(source, "material_batch_key", None)
    if material_batch_key is not None:
        return source.source_key, source.source_revision, material_batch_key
    return source.source_key[0], source.source_revision


def _source_position_upload(source: ViewportMeshSource) -> PositionUploadPolicy:
    """Return the source policy; direct test doubles retain prior behavior."""

    if isinstance(source, ViewportMeshSource):
        return source.position_upload
    return "once_per_paint"


def _array_count(value: object, label: str) -> int:
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) != 1:
        raise ValueError(f"{label} 必须是一维 Ektro array")
    return int(shape[0])


def _ek_array_bytes(value: object, label: str) -> bytes:
    """以一次 C-level copy 读取 CPU contiguous Ektro array。"""

    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    is_contiguous = getattr(value, "is_contiguous", None)
    if is_contiguous is not True:
        raise ValueError(f"{label} 必须是 contiguous Ektro array")
    device = str(getattr(value, "device", ""))
    if device != "cpu":
        raise ValueError(
            f"{label} 必须位于 CPU；Qt indexed upload 不支持 device={device!r}",
        )
    pointer = getattr(value, "ptr", None)
    nbytes = getattr(value, "nbytes", None)
    if pointer is None or nbytes is None:
        raise TypeError(f"{label} 必须提供 ptr 和 nbytes")
    byte_count = int(nbytes)
    if byte_count <= 0:
        return b""
    return ctypes.string_at(int(pointer), byte_count)


def _transparent_sort_depth(
    record: ViewportMeshRecord,
    model: Mat44Tuple,
    camera: ViewportCamera,
) -> float:
    """Sort record centers along the camera forward axis, using the draw matrix."""

    if record.source.origin_aabb is None:
        raise ValueError("transparent record requires source.origin_aabb")
    center = record.source.origin_aabb.center
    matrix = ek.mat44d([model[row * 4:row * 4 + 4] for row in range(4)])
    world = matrix @ ek.vec4d(center[0], center[1], center[2], 1.0)
    position = ek.vec3d(*camera.position)
    forward = ek.math.normalize(ek.vec3d(*camera.target) - position)
    offset = ek.vec3d(world[0], world[1], world[2]) - position
    return float(ek.math.dot(offset, forward))


def _source_node_id(source: ViewportMeshSource) -> int:
    """读取 GeoView 声明的单节点 xform id；无声明时使用零节点。"""

    if source.view is None:
        return 0
    getter = getattr(source.view, "get_xform_node_id", None)
    value = getter() if callable(getter) else None
    return 0 if value is None else int(value)


class _TopologyOffsets(array):
    """Packed scalar offsets with the original tuple value comparison."""

    __slots__ = ()

    def __eq__(self, other):
        if isinstance(other, tuple):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return super().__eq__(other)

    def __ne__(self, other):
        equal = self.__eq__(other)
        return NotImplemented if equal is NotImplemented else not equal


def _topology_draw_offsets(
    topology: object,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Cache scalar EBO offsets from Ektro's primitive-domain topology maps."""
    from .viewport_topology_staging import stage_draw_offsets

    triangle_offsets, edge_offsets = stage_draw_offsets(topology)
    return _format_draw_offsets(triangle_offsets, edge_offsets)


def _format_draw_offsets(triangle_offsets, edge_offsets):
    width = "I" if max(triangle_offsets[-1], edge_offsets[-1]) <= 0xffffffff else "Q"
    return _TopologyOffsets(width, triangle_offsets), _TopologyOffsets(width, edge_offsets)


def _source_draw_range(
    source: ViewportMeshSource,
    resource: _QtMeshGpuResource,
    *,
    primitive_size: int,
    label: str,
) -> tuple[int, int, int]:
    """把连续 GeoView primitive range 映射为 EBO index range。"""

    primitive_count = int(source.primitive_count)
    if primitive_count <= 0:
        return _source_node_id(source), 0, 0
    total_indices = (
        resource.triangle_index_count
        if primitive_size == 3
        else resource.edge_index_count
    )
    if source.material_batch_key is not None:
        return _source_node_id(source), 0, total_indices
    offsets = (
        resource.triangle_primitive_offsets
        if primitive_size == 3
        else resource.edge_primitive_offsets
    )
    if len(offsets) != primitive_count + 1 or offsets[-1] != total_indices:
        raise ValueError(f"GeoView {label} topology offsets do not match the source/EBO")
    begin, end = source.primitive_range
    if begin < 0 or end < begin or end > primitive_count:
        raise ValueError(f"GeoView {label} primitive_range 越界")
    return (
        _source_node_id(source),
        offsets[begin],
        offsets[end] - offsets[begin],
    )


def _transform_map(
    snapshot: ViewportRenderSnapshot,
) -> dict[tuple[int, int, int | None], ViewportMeshTransform]:
    return {
        (transform.object_id, transform.geometry_id, transform.view_id): transform
        for transform in snapshot.transforms
    }


def _resolve_compat_callable(
    name: str,
    default: Callable[..., Any],
) -> Callable[..., Any]:
    qt_vp = sys.modules.get("lambda_engine.ui.qt_viewport")
    if qt_vp is None:
        return default
    override = getattr(qt_vp, name, default)
    return override if callable(override) and override is not default else default


def _call_destroy_resource(resource: _QtMeshGpuResource) -> None:
    _resolve_compat_callable("_destroy_resource", _destroy_resource)(resource)


def _destroy_resource(resource: _QtMeshGpuResource) -> None:
    # Qt can delete C++ GL objects before failed-window teardown reaches this cache.
    objects = (resource.vertex_array,)
    if not resource.borrowed_mesh_buffers:
        objects += (resource.position_buffer, resource.triangle_index_buffer, resource.edge_index_buffer)
    if resource.piece_transform_id_buffer is not None:
        objects += (resource.piece_transform_id_buffer,)
    if resource.textured is not None and not resource.borrowed_mesh_buffers:
        objects += (resource.textured.vertex_array, resource.textured.position_buffer,
                    resource.textured.triangle_index_buffer, resource.textured.uv_buffer)
    for obj in {id(obj): obj for obj in objects}.values():
        if shiboken6.isValid(obj):
            obj.destroy()
