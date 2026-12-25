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

"""Current-context OpenGL resource binding for viewport materials."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QImage, QOpenGLContext, QVector3D
from PySide6.QtOpenGL import QOpenGLShaderProgram, QOpenGLTexture

from .material_library import TextureSlot, ViewportMaterial
from .viewport_renderer import ViewportMaterialBinding


class OpenGLMaterialRuntime:
    """Bind context-free materials to Qt OpenGL programs and textures."""

    def __init__(self) -> None:
        self._textures: dict[tuple[Path, str, str, str], QOpenGLTexture] = {}
        self._texture_requests = {}

    def bind(
        self,
        material: ViewportMaterial,
        program: QOpenGLShaderProgram,
        *,
        binding: ViewportMaterialBinding | None = None,
    ) -> None:
        if not program.isLinked():
            raise RuntimeError("material runtime requires a linked shader program")

        for uniform_name, value in material.uniform_values.items():
            self._set_uniform(program, uniform_name, value)

        if binding is not None:
            for uniform_name, value in binding.uniform_values:
                self._set_uniform(program, uniform_name, value)

        uv_transform = (
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
            if binding is None else binding.base_color_uv_transform
        )
        for name, row in zip(
            ("base_color_uv_transform_u", "base_color_uv_transform_v"),
            uv_transform,
        ):
            if program.uniformLocation(name) >= 0:
                self._set_uniform(program, name, row)

        texture_slots = dict(material.texture_slots)
        if binding is not None and binding.base_color_texture_path is not None:
            alpha_texture = binding.opacity_texture
            texture_slots["base_color_texture"] = TextureSlot(
                uniform_name="base_color_texture",
                path=Path(binding.base_color_texture_path),
                color_space=binding.color_space,
                uv_attribute=binding.uv_attribute,
                wrap_u="repeat" if alpha_texture is None else alpha_texture.wrap_s,
                wrap_v="repeat" if alpha_texture is None else alpha_texture.wrap_t,
            )
        if binding is not None and binding.base_color is not None:
            self._set_uniform(
                program,
                "material_base_color",
                binding.base_color,
            )

        for texture_unit, slot in enumerate(texture_slots.values()):
            texture = self._texture_for(slot)
            texture_location = program.uniformLocation(slot.uniform_name)
            if texture_location < 0:
                raise RuntimeError(
                    f"material={material.name!r} has unknown texture uniform "
                    f"{slot.uniform_name!r}",
                )
            texture.bind(texture_unit)
            program.setUniformValue(texture_location, texture_unit)

        has_texture_location = program.uniformLocation("has_base_color_texture")
        if has_texture_location >= 0:
            program.setUniformValue(
                has_texture_location,
                1 if "base_color_texture" in texture_slots else 0,
            )

    def clear(self) -> None:
        for texture in self._textures.values():
            texture.destroy()
        self._textures.clear()
        self._texture_requests.clear()

    def _texture_for(self, slot: TextureSlot) -> QOpenGLTexture:
        path = Path(slot.path)
        if not path.is_file():
            raise FileNotFoundError(path)
        file_info = path.stat()
        signature = (file_info.st_dev, file_info.st_ino, file_info.st_size,
                     file_info.st_mtime_ns, file_info.st_ctime_ns)
        request_path = path if path.is_absolute() else Path.cwd() / path
        request = request_path, slot.color_space, slot.wrap_u, slot.wrap_v
        requested = self._texture_requests.get(request)
        if requested is not None and requested[0] == signature:
            return requested[1]
        key = (
            path.resolve(),
            slot.color_space,
            slot.wrap_u,
            slot.wrap_v,
        )
        cached = self._textures.get(key)
        if cached is not None:
            self._texture_requests[request] = signature, cached
            return cached

        image = QImage(str(path))
        if image.isNull():
            raise RuntimeError(f"failed to load texture image: {path}")
        texture = QOpenGLTexture(image)
        if not texture.isCreated():
            raise RuntimeError(f"failed to create OpenGL texture: {path}")
        texture.setMinMagFilters(
            QOpenGLTexture.Filter.Linear,
            QOpenGLTexture.Filter.Linear,
        )
        texture.setWrapMode(
            QOpenGLTexture.DirectionS,
            self._wrap_mode(slot.wrap_u),
        )
        texture.setWrapMode(
            QOpenGLTexture.DirectionT,
            self._wrap_mode(slot.wrap_v),
        )
        self._textures[key] = texture
        self._texture_requests[request] = signature, texture
        return texture

    @staticmethod
    def _wrap_mode(value: str) -> QOpenGLTexture.WrapMode:
        if value == "repeat":
            return QOpenGLTexture.WrapMode.Repeat
        if value == "clamp":
            return QOpenGLTexture.WrapMode.ClampToEdge
        raise ValueError(f"unsupported texture wrap mode: {value!r}")

    @staticmethod
    def _set_uniform(
        program: QOpenGLShaderProgram,
        name: str,
        value: float | int | tuple[float, ...],
    ) -> None:
        location = program.uniformLocation(name)
        if location < 0:
            raise RuntimeError(f"unknown material uniform: {name!r}")
        if isinstance(value, tuple):
            if len(value) == 3:
                program.setUniformValue(location, QVector3D(*value))
                return
            raise ValueError(
                f"unsupported tuple uniform {name!r} with length {len(value)}",
            )
        if isinstance(value, int):
            program.setUniformValue(location, value)
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            raise RuntimeError("material float uniform requires a current OpenGL context")
        context.functions().glUniform1f(location, float(value))
