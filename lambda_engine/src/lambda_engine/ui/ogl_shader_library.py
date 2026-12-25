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

"""Shader source registry and context-local Qt OpenGL program cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

from .material_library import ViewportMaterialLibrary


ShaderProgramName = str


@dataclass(frozen=True, slots=True)
class ShaderProgramSpec:
    name: ShaderProgramName
    vertex_source: Path
    fragment_source: Path
    attribute_locations: tuple[tuple[str, int], ...]


class OpenGLShaderLibrary:
    """Compile and cache shader programs for one current OpenGL context."""

    def __init__(self) -> None:
        self._specs: dict[str, ShaderProgramSpec] = {}
        self._programs: dict[str, QOpenGLShaderProgram] = {}

    def register_program(
        self,
        name: str,
        *,
        vertex_shader: str | Path,
        fragment_shader: str | Path,
        attribute_locations: tuple[tuple[str, int], ...],
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("shader program name must be non-empty")
        if name in self._specs:
            raise ValueError(f"duplicate shader program: {name!r}")
        vertex_path = Path(vertex_shader)
        fragment_path = Path(fragment_shader)
        if not vertex_path.is_file():
            raise FileNotFoundError(vertex_path)
        if not fragment_path.is_file():
            raise FileNotFoundError(fragment_path)
        locations = tuple(
            (attribute_name, int(location))
            for attribute_name, location in attribute_locations
        )
        if len({location for _, location in locations}) != len(locations):
            raise ValueError("shader attribute locations must be unique")
        self._specs[name] = ShaderProgramSpec(
            name=name,
            vertex_source=vertex_path,
            fragment_source=fragment_path,
            attribute_locations=locations,
        )

    def register_materials(self, materials: ViewportMaterialLibrary) -> None:
        """Register all shader specs used by a material registry."""

        registered_programs: set[str] = set()
        for material in materials.values():
            if material.shader_program in registered_programs:
                continue
            self.register_program(
                material.shader_program,
                vertex_shader=material.vertex_shader,
                fragment_shader=material.fragment_shader,
                attribute_locations=material.attribute_locations,
            )
            registered_programs.add(material.shader_program)

    def get_program(
        self,
        name: ShaderProgramName,
    ) -> QOpenGLShaderProgram:
        cached = self._programs.get(name)
        if cached is not None:
            return cached
        try:
            spec = self._specs[name]
        except KeyError as exc:
            raise ValueError(f"unknown shader program: {name!r}") from exc

        program = QOpenGLShaderProgram()
        vertex_source = spec.vertex_source.read_text(encoding="utf-8")
        if not program.addShaderFromSourceCode(
            QOpenGLShader.Vertex,
            vertex_source,
        ):
            raise RuntimeError(
                f"program={name!r} stage=vertex path={spec.vertex_source} "
                f"compile failed: {program.log()}",
            )
        fragment_source = spec.fragment_source.read_text(encoding="utf-8")
        if not program.addShaderFromSourceCode(
            QOpenGLShader.Fragment,
            fragment_source,
        ):
            raise RuntimeError(
                f"program={name!r} stage=fragment path={spec.fragment_source} "
                f"compile failed: {program.log()}",
            )
        for attribute_name, location in spec.attribute_locations:
            program.bindAttributeLocation(attribute_name, location)
        if not program.link():
            raise RuntimeError(
                f"program={name!r} stage=link "
                f"vertex={spec.vertex_source} fragment={spec.fragment_source} "
                f"link failed: {program.log()}",
            )
        self._programs[name] = program
        return program

    def clear(self) -> None:
        for program in self._programs.values():
            program.removeAllShaders()
        self._programs.clear()
        self._specs.clear()
