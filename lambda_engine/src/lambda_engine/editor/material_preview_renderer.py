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

"""Shared offscreen material-sphere renderer for v0.7 Qt asset thumbnails."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path
from typing import ClassVar

import ektro as ek
import shiboken6
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import (
    QImage,
    QMatrix4x4,
    QOffscreenSurface,
    QOpenGLContext,
    QSurfaceFormat,
    QVector3D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLVertexArrayObject,
)
from PySide6.QtWidgets import QApplication

from lambdasim.assets.usd.material_projection import (
    material_parameter_is_connected,
    material_parameter_value,
    resolve_material_texture,
)

from ..material_preview_geometry import _build_preview_sphere
from ..ui.material_library import TextureSlot, ViewportMaterial
from ..ui.ogl_material_library import OpenGLMaterialRuntime
from ..ui.ogl_shader_library import OpenGLShaderLibrary
from ..ui.qt_opengl_renderer import _ek_array_bytes
from ..ui.viewport_renderer import ViewportMaterialBinding
from .viewport_adapter import _material_coverage


class UnsupportedMaterialPreviewError(ValueError):
    """The material requires shading outside the preview's supported subset."""


class MaterialPreviewRenderer:
    """Offscreen OpenGL 3.3 material-sphere thumbnail renderer for v0.7."""

    _instance: ClassVar[MaterialPreviewRenderer | None] = None

    @classmethod
    def get_instance(cls) -> MaterialPreviewRenderer:
        if cls._instance is None:
            cls._instance = cls()
        cls._instance._require_gui_thread()
        return cls._instance

    def __init__(self) -> None:
        self._require_gui_thread()
        self._closed = False
        self._rendering = False
        self._geometry = None
        self._context = None
        self._surface = None
        self._fbo = None
        self._position_buffer = None
        self._normal_buffer = None
        self._uv_buffer = None
        self._index_buffer = None
        self._vertex_array = None
        self._program = None
        self._shader_library = OpenGLShaderLibrary()
        self._material_runtime = OpenGLMaterialRuntime()
        shader_root = Path(__file__).resolve().parents[1] / "engine_asset" / "ogl" / "shader"
        self._material = ViewportMaterial(
            name="material_preview",
            shader_program="material_preview",
            vertex_shader=shader_root / "material_preview.vert.glsl",
            fragment_shader=shader_root / "material_preview.frag.glsl",
            attribute_locations=(("position", 0), ("normal", 1), ("uv", 2)),
        )
        try:
            self._geometry = _build_preview_sphere(device="cpu")
            self._initialize_gl()
        except BaseException:
            if (
                self._context is not None
                and self._context.isValid()
                and self._surface is not None
                and self._surface.isValid()
            ):
                with self._current_context():
                    self._destroy_resources()
            if self._surface is not None:
                self._surface.destroy()
                shiboken6.delete(self._surface)
            if self._context is not None:
                shiboken6.delete(self._context)
            self._geometry = None
            self._closed = True
            raise

    def _require_gui_thread(self) -> None:
        application = QApplication.instance()
        if not isinstance(application, QApplication):
            raise RuntimeError("material preview requires an existing QApplication")
        if QThread.currentThread() != application.thread():
            raise RuntimeError("material preview requires the Qt GUI thread")

    def _initialize_gl(self) -> None:
        requested = QSurfaceFormat()
        requested.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        requested.setVersion(3, 3)
        requested.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        requested.setDepthBufferSize(24)
        requested.setStencilBufferSize(8)
        self._context = QOpenGLContext()
        self._context.setFormat(requested)
        if not self._context.create():
            raise RuntimeError("material preview OpenGL context creation failed")
        actual = self._context.format()
        if self._context.isOpenGLES() or (actual.majorVersion(), actual.minorVersion()) < (3, 3):
            raise RuntimeError("material preview requires Desktop OpenGL 3.3")
        self._surface = QOffscreenSurface()
        self._surface.setFormat(actual)
        self._surface.create()
        if not self._surface.isValid():
            raise RuntimeError("material preview offscreen surface creation failed")
        with self._current_context():
            framebuffer_format = QOpenGLFramebufferObjectFormat()
            framebuffer_format.setInternalTextureFormat(0x8058)  # GL_RGBA8
            framebuffer_format.setAttachment(
                QOpenGLFramebufferObject.Attachment.CombinedDepthStencil,
            )
            framebuffer_format.setSamples(0)
            self._fbo = QOpenGLFramebufferObject(64, 64, framebuffer_format)
            if not self._fbo.isValid():
                raise RuntimeError("material preview framebuffer creation failed")
            self._shader_library.register_program(
                "material_preview",
                vertex_shader=self._material.vertex_shader,
                fragment_shader=self._material.fragment_shader,
                attribute_locations=self._material.attribute_locations,
            )
            self._program = self._shader_library.get_program("material_preview")
            self._vertex_array = QOpenGLVertexArrayObject()
            if not self._vertex_array.create():
                raise RuntimeError("material preview vertex array creation failed")
            self._vertex_array.bind()
            self._program.bind()
            for field, name, location, width in (
                ("_position_buffer", "P", 0, 3),
                ("_normal_buffer", "N", 1, 3),
                ("_uv_buffer", "uv", 2, 2),
            ):
                buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                setattr(self, field, buffer)
                if not buffer.create() or not buffer.bind():
                    raise RuntimeError(f"material preview {name} buffer creation failed")
                buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                data = _ek_array_bytes(self._geometry.point_attribs[name], name)
                buffer.allocate(data, len(data))
                self._program.enableAttributeArray(location)
                self._program.setAttributeBuffer(location, 0x1406, 0, width, width * 4)
            self._index_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            if not self._index_buffer.create() or not self._index_buffer.bind():
                raise RuntimeError("material preview index buffer creation failed")
            self._index_buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            data = _ek_array_bytes(
                self._geometry.intrinsic_attribs["vertex_point_indices"],
                "indices",
            )
            self._index_buffer.allocate(data, len(data))
            self._program.release()
            self._vertex_array.release()

    @contextmanager
    def _current_context(self):
        previous = QOpenGLContext.currentContext()
        surface = None if previous is None else previous.surface()
        if not self._context.makeCurrent(self._surface):
            if previous is not None and not previous.makeCurrent(surface):
                raise RuntimeError("material preview failed to restore caller context")
            raise RuntimeError("material preview could not make its context current")
        try:
            yield
        finally:
            self._context.doneCurrent()
            if previous is not None and not previous.makeCurrent(surface):
                raise RuntimeError("material preview failed to restore caller context")

    def _material_parameters(
        self,
        material: ek.MaterialDescription,
    ) -> tuple[ViewportMaterialBinding, TextureSlot | None]:
        if not isinstance(material, ek.MaterialDescription):
            raise TypeError("material must be an Ektro MaterialDescription")
        if material.model_id not in {"UsdPreviewSurface", "UsdPreviewSurfaceShader"}:
            raise UnsupportedMaterialPreviewError(
                f"unsupported material preview model: {material.model_id}",
            )

        def number(value: object, name: str) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"material preview {name} must be a finite scalar")
            return float(value)

        def color(value: object, name: str) -> tuple[float, float, float]:
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                raise ValueError(f"material preview {name} must contain three scalars")
            result = tuple(number(item, name) for item in value)
            if name != "base color" and any(item < 0 for item in result):
                raise ValueError(f"material preview {name} must be nonnegative")
            return result  # type: ignore[return-value]

        aliases = {
            "diffuseColor",
            "baseColor",
            "base_color",
            "roughness",
            "metallic",
            "metalness",
            "emissiveColor",
            "emission",
            "ior",
            "opacity",
            "opacityMode",
            "opacityThreshold",
            "specularColor",
        }
        defaults = {
            "useSpecularWorkflow": 0,
            "clearcoat": 0,
            "clearcoatRoughness": 0.01,
            "normal": (0, 0, 1),
            "displacement": 0,
            "occlusion": 1,
        }
        for name in material.parameters:
            if name not in aliases and name not in defaults:
                raise UnsupportedMaterialPreviewError(
                    f"unsupported material preview parameter: {name}",
                )
            if material_parameter_is_connected(material, name) and name not in {
                "diffuseColor",
                "opacity",
            }:
                raise UnsupportedMaterialPreviewError(
                    f"unsupported material preview connection: {name}",
                )
            if name not in defaults:
                continue
            value = material_parameter_value(material, (name,), None)
            expected = defaults[name]
            values = color(value, name) if isinstance(expected, tuple) else (number(value, name),)
            expected_values = expected if isinstance(expected, tuple) else (expected,)
            if not all(
                isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
                for a, b in zip(values, expected_values)
            ):
                raise UnsupportedMaterialPreviewError(
                    f"unsupported material preview value: {name}={value!r}",
                )
        color(
            material_parameter_value(material, ("specularColor",), (0, 0, 0)),
            "specularColor",
        )
        terminal = material.get_terminal("surface")
        if terminal is not None:
            unsupported = [
                edge.target_input
                for edge in material.connections
                if edge.target_node_id == terminal.source_node_id
                and edge.target_input not in {"diffuseColor", "opacity"}
            ]
            if unsupported:
                raise UnsupportedMaterialPreviewError(
                    f"unsupported material preview connections: {unsupported}",
                )

        texture = resolve_material_texture(material, "diffuseColor")
        slot = None
        if texture is not None:
            if texture.channel is not None or texture.uv_primvar not in {"uv", "st"}:
                raise UnsupportedMaterialPreviewError(
                    "material preview requires RGB texture with uv/st coordinates",
                )
            if texture.wrap_s not in {"repeat", "clamp"} or texture.wrap_t not in {
                "repeat",
                "clamp",
            }:
                raise UnsupportedMaterialPreviewError(
                    "material preview requires repeat/clamp texture wrapping",
                )
            if terminal is not None:
                connection = material.get_connection(terminal.source_node_id, "diffuseColor")
                if connection is not None:
                    node = material.get_node(connection.source_node_id)
                    if node is not None:
                        if node.model_id == "UsdUVTexture" and connection.source_output != "rgb":
                            raise UnsupportedMaterialPreviewError(
                                "material preview requires the texture rgb output",
                            )
                        for name, expected in (("scale", (1, 1, 1, 1)), ("bias", (0, 0, 0, 0))):
                            parameter = node.parameters.get(name)
                            if parameter is None:
                                continue
                            value = (
                                parameter.value
                                if parameter.value is not None
                                else parameter.default_value
                            )
                            if not isinstance(value, (tuple, list)) or tuple(value) != expected:
                                raise UnsupportedMaterialPreviewError(
                                    f"unsupported texture {name}: {value!r}",
                                )
            slot = TextureSlot(
                "base_color_texture",
                Path(texture.path),
                color_space=texture.color_space,
                wrap_u=texture.wrap_s,
                wrap_v=texture.wrap_t,
                uv_attribute="uv",
            )

        base = (
            (1.0, 1.0, 1.0)
            if slot is not None
            else color(
                material_parameter_value(
                    material,
                    ("diffuseColor", "baseColor", "base_color"),
                    (0.8, 0.8, 0.8),
                ),
                "base color",
            )
        )
        roughness = number(material_parameter_value(material, ("roughness",), 0.5), "roughness")
        metallic = number(
            material_parameter_value(material, ("metallic", "metalness"), 0.0),
            "metallic",
        )
        if not 0 <= roughness <= 1 or not 0 <= metallic <= 1:
            raise ValueError("material preview roughness and metallic must be in [0,1]")
        emission = color(
            material_parameter_value(material, ("emissiveColor", "emission"), (0, 0, 0)),
            "emission",
        )
        ior = number(material_parameter_value(material, ("ior",), 1.5), "ior")
        if ior < 0:
            raise ValueError("material preview ior must be nonnegative")
        mode = material_parameter_value(material, ("opacityMode",), "transparent")
        if mode not in {"transparent", "presence"}:
            raise UnsupportedMaterialPreviewError(
                f"unsupported material preview opacityMode: {mode!r}",
            )
        opacity, alpha_texture, threshold = _material_coverage(
            material,
            base_color_texture=texture,
        )
        if alpha_texture is not None:
            alpha_texture = replace(alpha_texture, uv_primvar="uv")
        return (
            ViewportMaterialBinding(
                name="material_preview",
                base_color=base,
                base_color_texture_path=None if alpha_texture is None else texture.path,
                color_space="srgb" if texture is None else texture.color_space,
                opacity=opacity,
                opacity_texture=alpha_texture,
                opacity_threshold=threshold,
                base_color_uv_transform=(
                    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
                    if texture is None
                    else texture.uv_transform
                ),
                uniform_values=(
                    ("material_roughness", roughness),
                    ("material_metallic", metallic),
                    ("material_emissive_color", emission),
                    ("material_ior", ior),
                    ("material_opacity", opacity),
                    ("opacity_mode", int(mode == "presence")),
                    ("opacity_from_base_color_alpha", int(alpha_texture is not None)),
                    ("material_opacity_threshold", threshold),
                    ("texture_is_srgb", int(slot is not None and slot.color_space == "srgb")),
                ),
            ),
            slot,
        )

    def render(
        self,
        material: ek.MaterialDescription,
    ) -> QImage:
        self._require_gui_thread()
        if self._closed:
            raise RuntimeError("material preview renderer is closed")
        if self._rendering:
            raise RuntimeError("material preview render cannot be reentered")
        binding, slot = self._material_parameters(material)
        self._rendering = True
        try:
            with self._current_context():
                try:
                    return self._render_image(binding, slot)
                finally:
                    self._material_runtime.clear()
                    self._material.texture_slots.clear()
        finally:
            self._rendering = False

    def render_preview(
        self,
        description: ek.MaterialDescription,
        *,
        size: int = 96,
    ) -> QImage:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("size must be a positive integer")
        image = self.render(description)
        if size == image.width() and size == image.height():
            return image
        return image.scaled(
            size,
            size,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def _render_image(
        self,
        binding: ViewportMaterialBinding,
        texture_slot: TextureSlot | None,
    ) -> QImage:
        functions = self._context.extraFunctions()
        if not self._fbo.bind():
            raise RuntimeError("material preview could not bind its framebuffer")
        functions.glViewport(0, 0, 64, 64)
        functions.glEnable(0x0B71)  # GL_DEPTH_TEST
        functions.glEnable(0x0B44)  # GL_CULL_FACE
        functions.glCullFace(0x0405)  # GL_BACK
        functions.glFrontFace(0x0901)  # GL_CCW
        functions.glDisable(0x0BE2)  # GL_BLEND
        functions.glDisable(0x8DB9)  # GL_FRAMEBUFFER_SRGB
        functions.glClearColor(0.0, 0.0, 0.0, 0.0)
        functions.glClear(0x00004000 | 0x00000100)
        projection = QMatrix4x4()
        projection.ortho(-1.15, 1.15, -1.15, 1.15, 0.1, 10.0)
        view = QMatrix4x4()
        view.lookAt(QVector3D(0, 0, 3), QVector3D(0, 0, 0), QVector3D(0, 1, 0))
        self._program.bind()
        self._program.setUniformValue("projection", projection)
        self._program.setUniformValue("view", view)
        self._program.setUniformValue("camera_position", QVector3D(0, 0, 3))
        self._program.setUniformValue("light_dir", QVector3D(-0.5, 0.70710678, 0.5))
        self._program.setUniformValue("light_color", QVector3D(3, 3, 3))
        self._material.texture_slots.clear()
        if texture_slot is not None:
            self._material.texture_slots["base_color_texture"] = texture_slot
        self._material_runtime.bind(self._material, self._program, binding=binding)
        self._vertex_array.bind()
        try:
            functions.glDrawElements(0x0004, 2280, 0x1405, shiboken6.VoidPtr(0))
            image = (
                self._fbo.toImage(True)
                .convertToFormat(QImage.Format.Format_RGBA8888)
                .copy()
            )
            if image.isNull() or image.width() != 64 or image.height() != 64:
                raise RuntimeError("material preview framebuffer readback failed")
            image.setDevicePixelRatio(1.0)
            return image
        finally:
            self._vertex_array.release()
            self._program.release()
            self._fbo.release()

    def _destroy_resources(self) -> None:
        self._material_runtime.clear()
        for buffer in (
            self._position_buffer,
            self._normal_buffer,
            self._uv_buffer,
            self._index_buffer,
        ):
            if buffer is not None:
                buffer.destroy()
        if self._vertex_array is not None:
            self._vertex_array.destroy()
        if self._fbo is not None:
            shiboken6.delete(self._fbo)
        self._shader_library.clear()
        self._position_buffer = self._normal_buffer = self._uv_buffer = self._index_buffer = None
        self._vertex_array = self._fbo = self._program = None
        self._geometry = None
        self._closed = True

    @classmethod
    def shutdown(cls) -> None:
        instance = cls._instance
        if instance is None:
            return
        instance._require_gui_thread()
        if instance._rendering:
            raise RuntimeError("cannot shut down material preview during render")
        with instance._current_context():
            instance._destroy_resources()
        instance._surface.destroy()
        shiboken6.delete(instance._surface)
        shiboken6.delete(instance._context)
        instance._surface = instance._context = None
        cls._instance = None


__all__ = [
    "MaterialPreviewRenderer",
    "UnsupportedMaterialPreviewError",
]
