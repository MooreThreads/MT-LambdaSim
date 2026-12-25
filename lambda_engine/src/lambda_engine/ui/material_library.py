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

"""Qt-independent material data objects for the LambdaEngine viewport."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal


ViewportMaterialName = str
UniformValue = float | int | tuple[float, ...]
ColorSpace = Literal["srgb", "linear"]
WrapMode = Literal["repeat", "clamp"]

_DEFAULT_ATTRIBUTES = {
    "position": 0,
    "normal": 1,
    "uv": 2,
}
_BUILTIN_PROGRAM_NAMES = {"surface", "usd_surface", "gizmo", "object_id"}


@lru_cache(maxsize=1)
def _shader_root() -> Path:
    return (
        Path(__file__).resolve().parent.parent
        / "engine_asset"
        / "ogl"
        / "shader"
    )


@lru_cache(maxsize=32)
def _shader_path(name: str) -> Path:
    return _shader_root() / name


@dataclass(frozen=True, slots=True)
class TextureSlot:
    """A texture file assigned to one sampler uniform."""

    uniform_name: str
    path: Path
    color_space: ColorSpace = "srgb"
    wrap_u: WrapMode = "repeat"
    wrap_v: WrapMode = "repeat"
    uv_attribute: str = "uv"


@dataclass(slots=True)
class ViewportMaterial:
    """Context-free material description consumed by a viewport backend."""

    name: ViewportMaterialName
    shader_program: str
    vertex_shader: Path
    fragment_shader: Path
    attribute_locations: tuple[tuple[str, int], ...]
    uniform_values: dict[str, UniformValue] = field(default_factory=dict)
    texture_slots: dict[str, TextureSlot] = field(default_factory=dict)

    def set_float(self, name: str, value: float) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("uniform name must be non-empty")
        if isinstance(value, bool):
            raise TypeError("float uniform cannot be bool")
        normalized = float(value)
        if not normalized == normalized or normalized in {
            float("inf"),
            float("-inf"),
        }:
            raise ValueError("float uniform must be finite")
        self.uniform_values[name] = normalized

    def set_int(self, name: str, value: int) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("uniform name must be non-empty")
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("int uniform must be an integer")
        self.uniform_values[name] = int(value)

    def set_vec3(
        self,
        name: str,
        value: tuple[float, float, float],
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("uniform name must be non-empty")
        components = tuple(float(component) for component in value)
        if len(components) != 3:
            raise ValueError("vec3 uniform must contain three components")
        if any(not component == component for component in components):
            raise ValueError("vec3 uniform must be finite")
        if any(component in {float("inf"), float("-inf")} for component in components):
            raise ValueError("vec3 uniform must be finite")
        self.uniform_values[name] = components

    def set_texture(
        self,
        uniform_name: str,
        path: str | Path,
        *,
        color_space: ColorSpace = "srgb",
    ) -> None:
        if not isinstance(uniform_name, str) or not uniform_name:
            raise ValueError("texture uniform name must be non-empty")
        if color_space not in {"srgb", "linear"}:
            raise ValueError(f"unsupported color_space: {color_space!r}")
        texture_path = Path(path)
        if not texture_path.is_file():
            raise FileNotFoundError(texture_path)
        self.texture_slots[uniform_name] = TextureSlot(
            uniform_name=uniform_name,
            path=texture_path,
            color_space=color_space,
        )


def _builtin_materials() -> tuple[ViewportMaterial, ...]:
    return (
        ViewportMaterial(
            name="surface_unlit",
            shader_program="surface",
            vertex_shader=_shader_path("surface.vert.glsl"),
            fragment_shader=_shader_path("surface.frag.glsl"),
            attribute_locations=(("position", 0),),
            uniform_values={"shading_mode": 0},
        ),
        ViewportMaterial(
            name="surface_flat_lambert",
            shader_program="surface",
            vertex_shader=_shader_path("surface.vert.glsl"),
            fragment_shader=_shader_path("surface.frag.glsl"),
            attribute_locations=(("position", 0),),
            uniform_values={"shading_mode": 1},
        ),
        ViewportMaterial(
            name="usd_surface_default",
            shader_program="usd_surface",
            vertex_shader=_shader_path("usd_surface.vert.glsl"),
            fragment_shader=_shader_path("usd_surface.frag.glsl"),
            attribute_locations=(
                ("position", 0),
                ("uv", 1),
            ),
            uniform_values={"material_base_color": (0.8, 0.8, 0.8)},
        ),
        ViewportMaterial(
            name="gizmo",
            shader_program="gizmo",
            vertex_shader=_shader_path("gizmo.vert.glsl"),
            fragment_shader=_shader_path("gizmo.frag.glsl"),
            attribute_locations=(("position", 0), ("color", 1)),
        ),
        ViewportMaterial(
            name="object_id",
            shader_program="object_id",
            vertex_shader=_shader_path("object_id.vert.glsl"),
            fragment_shader=_shader_path("object_id.frag.glsl"),
            attribute_locations=(("position", 0),),
        ),
    )


class ViewportMaterialLibrary:
    """Registry of context-free viewport material descriptions."""

    def __init__(self) -> None:
        self._materials = {
            material.name: material
            for material in _builtin_materials()
        }

    def register(
        self,
        *,
        name: str,
        vertex_shader: str | Path,
        fragment_shader: str | Path,
        attributes: Mapping[str, int] | None = None,
    ) -> ViewportMaterial:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("material name must be non-empty")
        if name in self._materials:
            raise ValueError(f"duplicate viewport material: {name!r}")
        if name in _BUILTIN_PROGRAM_NAMES:
            raise ValueError(f"material name is reserved: {name!r}")

        vertex_path = Path(vertex_shader)
        fragment_path = Path(fragment_shader)
        if not vertex_path.is_file():
            raise FileNotFoundError(vertex_path)
        if not fragment_path.is_file():
            raise FileNotFoundError(fragment_path)

        attribute_map = dict(_DEFAULT_ATTRIBUTES if attributes is None else attributes)
        locations = tuple(
            (attribute_name, int(location))
            for attribute_name, location in attribute_map.items()
        )
        if len({location for _, location in locations}) != len(locations):
            raise ValueError("attribute locations must be unique")
        material = ViewportMaterial(
            name=name,
            shader_program=name,
            vertex_shader=vertex_path,
            fragment_shader=fragment_path,
            attribute_locations=locations,
        )
        self._materials[name] = material
        return material

    def resolve(self, name: ViewportMaterialName) -> ViewportMaterial:
        try:
            return self._materials[name]
        except KeyError as exc:
            raise ValueError(f"unknown viewport material: {name!r}") from exc

    def values(self) -> tuple[ViewportMaterial, ...]:
        return tuple(self._materials.values())
