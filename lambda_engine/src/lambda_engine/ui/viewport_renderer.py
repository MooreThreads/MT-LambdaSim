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

"""Backend-neutral data contracts for the LambdaEngine 3D viewport."""

from __future__ import annotations

import math
from numbers import Real
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, TYPE_CHECKING, get_args, runtime_checkable

import ektro as ek

from .material_library import UniformValue

_USD_DISPLAY_PURPOSES: tuple[str, ...] = ("default", "render", "proxy", "guide")
_RIGID_EDIT_TRANSFORM_TOLERANCE: float = 1.0e-5


@runtime_checkable
class TextureProjectionLike(Protocol):
    """Structural contract matching material texture projections across versions."""

    path: str
    channel: int | None
    color_space: str
    uv_primvar: str
    uv_transform: tuple[tuple[float, float, float], tuple[float, float, float]]
    wrap_s: str
    wrap_t: str


@runtime_checkable
class TransformStateLike(Protocol):
    """Structural contract matching incremental viewport transform states across versions."""

    def mark_changed(self, owner: Any, changed_node_ids: Any) -> None: ...
    def prepare_updates(self) -> None: ...
    def acknowledge_updates(self) -> None: ...


def _normalize_display_purposes(
    purposes: tuple[str, ...],
) -> tuple[str, ...]:
    if not isinstance(purposes, tuple):
        raise TypeError("display_purposes must be a tuple of USD purpose tokens")
    if any(not isinstance(value, str) for value in purposes):
        raise TypeError("display_purposes must contain strings")
    if len(set(purposes)) != len(purposes):
        raise ValueError("display_purposes contains duplicate tokens")
    if any(value not in _USD_DISPLAY_PURPOSES for value in purposes):
        raise ValueError(f"unknown USD display purpose: {purposes!r}")
    return tuple(value for value in _USD_DISPLAY_PURPOSES if value == "default" or value in purposes)


def _require_rigid_edit_transform(
    xform: ek.mat44,
    *,
    label: str,
) -> None:
    if not isinstance(xform, ek.mat44):
        raise TypeError(f"{label} must be an ek.mat44")
    if not all(math.isfinite(float(xform[r, c])) for r in range(4) for c in range(4)):
        raise ValueError(f"{label} must contain finite values")
    tolerance = _RIGID_EDIT_TRANSFORM_TOLERANCE
    if any(abs(float(xform[3, c]) - float(c == 3)) > tolerance for c in range(4)):
        raise ValueError(f"{label} must have homogeneous last row [0, 0, 0, 1]")
    rotation = ek.mat33([[xform[r, c] for c in range(3)] for r in range(3)])
    gram = ek.math.transpose(rotation) @ rotation
    if any(abs(float(gram[r, c]) - float(r == c)) > tolerance for r in range(3) for c in range(3)):
        raise ValueError(f"{label}: rigid transform required without scale/shear")
    if abs(float(ek.math.determinant(rotation)) - 1.0) > tolerance:
        raise ValueError(f"{label}: rigid transform requires a proper rotation")


ViewportMode = Literal["surface", "wire", "wire_surface"]
ViewportShading = Literal["unlit", "flat_lambert"]
GaussianDisplayMode = Literal["splat", "point"]
RenderBackend = Literal["opengl", "delegate"]
PositionUploadPolicy = Literal["once_per_resource", "once_per_paint"]
GizmoMode = Literal["translate", "rotate", "rt"]
GizmoSpace = Literal["world", "local"]
GizmoHandle = Literal[
    "x",
    "y",
    "z",
    "xy",
    "yz",
    "xz",
    "rx",
    "ry",
    "rz",
]
BoxFaceHandle = Literal[
    "box_x_minus", "box_x_plus", "box_y_minus", "box_y_plus", "box_z_minus", "box_z_plus",
]
Vec3Tuple = tuple[float, float, float]
Vec2Tuple = tuple[float, float]
Mat44Tuple = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ViewportRenderRequest:
    """One color-render request passed to the registered render callback."""

    scene: Any
    camera: "ViewportCamera"
    resolution: tuple[int, int]
    scene_revision: int
    scene_change_kind: Literal[
        "structure",
        "transform",
        "material",
        "light",
        "soft_geometry",
    ] = "structure"
    preview_xforms: tuple[tuple[str, Mat44Tuple], ...] = ()
    display_purposes: tuple[str, ...] = ("default", "render")

    def __post_init__(self) -> None:
        object.__setattr__(self, "display_purposes", _normalize_display_purposes(self.display_purposes))
        if not isinstance(self.camera, ViewportCamera):
            raise TypeError("ViewportRenderRequest.camera must be ViewportCamera")
        width, height = self.resolution
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            raise ValueError("ViewportRenderRequest.resolution must be positive")
        if (
            isinstance(self.scene_revision, bool)
            or not isinstance(self.scene_revision, int)
            or self.scene_revision < 0
        ):
            raise ValueError("ViewportRenderRequest.scene_revision must be non-negative")
        if self.scene_change_kind not in {
            "structure",
            "transform",
            "material",
            "light",
            "soft_geometry",
        }:
            raise ValueError(
                "ViewportRenderRequest.scene_change_kind must be "
                "'structure', 'transform', 'material', 'light' or 'soft_geometry'",
            )
        if not isinstance(self.preview_xforms, tuple):
            raise TypeError("ViewportRenderRequest.preview_xforms must be a tuple")
        normalized_previews: list[tuple[str, Mat44Tuple]] = []
        preview_names: set[str] = set()
        for item in self.preview_xforms:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "ViewportRenderRequest.preview_xforms items must be "
                    "(object_name, world_delta) tuples",
                )
            object_name, world_delta = item
            if not isinstance(object_name, str) or not object_name.strip():
                raise ValueError("preview object name must be non-empty")
            if object_name in preview_names:
                raise ValueError(f"duplicate preview object name: {object_name!r}")
            preview_names.add(object_name)
            normalized_previews.append(
                (
                    object_name,
                    _validate_gizmo_world_xform(
                        world_delta,
                        f"preview_xforms[{object_name!r}]",
                    ),
                ),
            )
        object.__setattr__(self, "preview_xforms", tuple(normalized_previews))


@dataclass(frozen=True, slots=True)
class ViewportColorFrame:
    """Color result owned by a render callback and presented by Qt."""

    color: object
    width: int
    height: int
    color_space: Literal["srgb", "linear"] = "srgb"

    def __post_init__(self) -> None:
        if self.color is None:
            raise ValueError("ViewportColorFrame.color must not be None")
        if (
            isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or not isinstance(self.width, int)
            or not isinstance(self.height, int)
            or self.width <= 0
            or self.height <= 0
        ):
            raise ValueError("ViewportColorFrame dimensions must be positive")
        if self.color_space not in {"srgb", "linear"}:
            raise ValueError(f"unsupported color space: {self.color_space!r}")


RenderCallback = Callable[[ViewportRenderRequest], ViewportColorFrame]


def _identity_mat44() -> Mat44Tuple:
    return (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )


def gizmo_handles_for_mode(
    mode: GizmoMode,
) -> tuple[GizmoHandle, ...]:
    """返回指定 Gizmo 模式下可见的操作柄。"""

    if mode == "translate":
        return ("x", "y", "z", "xy", "yz", "xz")
    if mode == "rotate":
        return ("rx", "ry", "rz")
    if mode == "rt":
        return (
            "x",
            "y",
            "z",
            "xy",
            "yz",
            "xz",
            "rx",
            "ry",
            "rz",
        )
    raise ValueError(f"不支持的 Gizmo 模式: {mode!r}")


def _finite_vec3(value: object, label: str) -> Vec3Tuple:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must contain exactly three finite scalars")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            f"{label} must contain exactly three finite scalars"
        ) from exc
    if len(components) != 3:
        raise ValueError(f"{label} must contain exactly three finite scalars")

    result = components if all(type(component) is float for component in components) else tuple(float(component) for component in components)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{label} must contain exactly three finite scalars")
    return result  # type: ignore[return-value]


_FINITE_MATRIX_CACHE = OrderedDict()


def _finite_mat44(value: object, label: str) -> Mat44Tuple:
    if type(value) is tuple and len(value)==16 and all(type(x) is float and math.isfinite(x) for x in value):
        _FINITE_MATRIX_CACHE[id(value)] = (value, value)
        _FINITE_MATRIX_CACHE.move_to_end(id(value))
        if len(_FINITE_MATRIX_CACHE) > 1024:
            _FINITE_MATRIX_CACHE.popitem(last=False)
        return value
    key = id(value)
    entry = _FINITE_MATRIX_CACHE.get(key)
    if entry is not None and entry[0] is value:
        _FINITE_MATRIX_CACHE.move_to_end(key)
        return entry[1]
    try:
        values = tuple(float(component) for component in value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{label} must contain sixteen finite scalars") from exc
    if len(values) != 16:
        raise ValueError(f"{label} must contain sixteen finite scalars")
    if not all(math.isfinite(component) for component in values):
        raise ValueError(f"{label} must contain sixteen finite scalars")
    if type(value) is tuple and all(type(item) is float for item in value):
        _FINITE_MATRIX_CACHE[key] = (value, values)
        if len(_FINITE_MATRIX_CACHE) > 1024:
            _FINITE_MATRIX_CACHE.popitem(last=False)
    return values


@dataclass
class ViewportCamera:
    """Mutable camera state owned by :class:`SceneViewport`."""

    position: Vec3Tuple = (3.0, -3.0, 2.5)
    target: Vec3Tuple = (0.0, 0.0, 0.0)
    up: Vec3Tuple = (0.0, 0.0, 1.0)
    fov_y_degrees: float = 45.0
    near: float = 0.01
    far: float = 10000.0

    def __post_init__(self) -> None:
        self.position = _finite_vec3(self.position, "camera.position")
        self.target = _finite_vec3(self.target, "camera.target")
        self.up = _finite_vec3(self.up, "camera.up")
        self.fov_y_degrees = float(self.fov_y_degrees)
        self.near = float(self.near)
        self.far = float(self.far)
        if not math.isfinite(self.fov_y_degrees) or not (
            0.0 < self.fov_y_degrees < 180.0
        ):
            raise ValueError("camera.fov_y_degrees must be in (0, 180)")
        if not math.isfinite(self.near) or self.near <= 0.0:
            raise ValueError("camera.near must be positive")
        if not math.isfinite(self.far) or self.far <= self.near:
            raise ValueError("camera.far must be greater than camera.near")


@dataclass(frozen=True, slots=True)
class ViewportMaterialBinding:
    """Host-side material source and per-view overrides."""

    name: str
    uniform_values: tuple[tuple[str, UniformValue], ...] = ()
    base_color: Vec3Tuple | None = None
    base_color_texture_path: str | None = None
    color_space: Literal["srgb", "linear"] = "srgb"
    uv_attribute: str = "uv"
    opacity: float = 1.0
    opacity_texture: TextureProjectionLike | None = None
    opacity_threshold: float = 0.0
    base_color_uv_transform: tuple[Vec3Tuple, Vec3Tuple] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ViewportMaterialBinding.name must be non-empty")
        if not isinstance(self.uniform_values, tuple):
            raise TypeError("uniform_values must be a tuple")
        normalized_uniforms: list[tuple[str, UniformValue]] = []
        uniform_names: set[str] = set()
        for item in self.uniform_values:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "uniform_values items must be (name, value) tuples",
                )
            uniform_name, value = item
            if not isinstance(uniform_name, str) or not uniform_name:
                raise ValueError("uniform name must be non-empty")
            if uniform_name in uniform_names:
                raise ValueError(f"duplicate uniform name: {uniform_name!r}")
            uniform_names.add(uniform_name)
            normalized_uniforms.append(
                (uniform_name, _normalize_uniform_value(value, uniform_name)),
            )
        object.__setattr__(self, "uniform_values", tuple(normalized_uniforms))
        if self.base_color is not None:
            object.__setattr__(
                self,
                "base_color",
                _finite_vec3(self.base_color, "base_color"),
            )
        if self.base_color_texture_path is not None:
            if not isinstance(self.base_color_texture_path, str):
                raise TypeError("base_color_texture_path must be a string")
            if not self.base_color_texture_path:
                raise ValueError("base_color_texture_path must be non-empty")
        if self.color_space not in {"srgb", "linear"}:
            raise ValueError(f"unsupported color_space: {self.color_space!r}")
        if not isinstance(self.uv_attribute, str) or not self.uv_attribute:
            raise ValueError("uv_attribute must be non-empty")
        transform = self.base_color_uv_transform
        if not isinstance(transform, (tuple, list)) or len(transform) != 2:
            raise ValueError("base_color_uv_transform must contain two vec3 rows")
        rows = []
        for row in transform:
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise ValueError("base_color_uv_transform must contain two vec3 rows")
            if any(isinstance(value, bool) or not isinstance(value, Real) for value in row):
                raise TypeError("base_color_uv_transform must contain real scalars")
            if not all(math.isfinite(value) for value in row):
                raise ValueError("base_color_uv_transform must contain finite scalars")
            rows.append(tuple(float(value) for value in row))
        object.__setattr__(self, "base_color_uv_transform", tuple(rows))
        if isinstance(self.opacity, bool) or not isinstance(self.opacity, Real):
            raise TypeError("opacity must be a real scalar")
        if not 0.0 <= self.opacity <= 1.0 or not math.isfinite(self.opacity):
            raise ValueError("opacity must be finite and within [0, 1]")
        object.__setattr__(self, "opacity", float(self.opacity))
        if isinstance(self.opacity_threshold, bool) or not isinstance(self.opacity_threshold, Real):
            raise TypeError("opacity_threshold must be a real scalar")
        if not 0.0 <= self.opacity_threshold <= 1.0 or not math.isfinite(self.opacity_threshold):
            raise ValueError("opacity_threshold must be finite and within [0, 1]")
        object.__setattr__(self, "opacity_threshold", float(self.opacity_threshold))
        texture = self.opacity_texture
        if texture is None:
            return
        if not isinstance(texture, TextureProjectionLike):
            raise TypeError("opacity_texture must be a MaterialTextureProjection")
        if texture.channel != 3:
            raise ValueError("opacity_texture must use the alpha channel")
        if self.base_color_texture_path is None or texture.path != self.base_color_texture_path:
            raise ValueError("opacity_texture must share the base color texture path")
        if texture.uv_primvar != self.uv_attribute:
            raise ValueError("opacity_texture must share the base color UV attribute")
        if texture.uv_transform != self.base_color_uv_transform:
            raise ValueError("opacity_texture must share the base color UV transform")
        if texture.wrap_s not in {"repeat", "clamp"} or texture.wrap_t not in {"repeat", "clamp"}:
            raise ValueError("opacity_texture wrap must be repeat or clamp")
        if self.opacity != 1.0:
            raise ValueError("connected opacity requires scalar opacity=1")


def _normalize_uniform_value(value: object, label: str) -> UniformValue:
    if isinstance(value, bool):
        raise TypeError(f"uniform {label!r} cannot use bool")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"uniform {label!r} must be finite")
        return float(value)
    if isinstance(value, (tuple, list)):
        components = tuple(float(component) for component in value)
        if len(components) != 3:
            raise ValueError(
                f"uniform {label!r} vector must contain three components",
            )
        if not all(math.isfinite(component) for component in components):
            raise ValueError(f"uniform {label!r} must be finite")
        return components
    raise TypeError(
        f"uniform {label!r} must be an int, float, or vec3 value",
    )


@dataclass(frozen=True, slots=True)
class ViewportMeshSource:
    """保存 Ektro Geometry 的非 owning 静态渲染源引用。"""

    source_key: tuple[int, int | None]
    geometry_id: int
    geometry: object
    view: object | None
    origin_positions: object
    point_xform_node_ids: object
    point_range: tuple[int, int]
    primitive_range: tuple[int, int]
    vertex_range: tuple[int, int]
    point_count: int
    primitive_count: int
    vertex_count: int
    origin_aabb: object | None
    position_upload: PositionUploadPolicy = "once_per_paint"
    render_topology: object | None = None
    triangle_vertex_indices: object | None = None
    edge_indices: object | None = None
    uv_values: object | None = None
    uv_attribute: str = "uv"
    source_revision: int | str | None = None

    material_id: int | None = None
    material_uv_primvar: str | None = None
    material_batch_key: tuple[int, ...] | None = None
    subset_point_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.material_batch_key is not None and (
            not isinstance(self.material_batch_key, tuple)
            or not self.material_batch_key
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in self.material_batch_key
            )
        ):
            raise ValueError("material_batch_key must be a nonempty integer tuple")
        if self.material_id is not None and (
            isinstance(self.material_id, bool)
            or not isinstance(self.material_id, int)
            or self.material_id < 0
        ):
            raise ValueError("material_id must be a nonnegative integer or None")
        if self.material_uv_primvar is not None and (
            not isinstance(self.material_uv_primvar, str) or not self.material_uv_primvar
        ):
            raise ValueError("material_uv_primvar must be a nonempty string or None")
        if self.subset_point_indices is not None and (
            not isinstance(self.subset_point_indices, tuple)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in self.subset_point_indices
            )
        ):
            raise ValueError("subset_point_indices must be a tuple of non-negative ints or None")
        if (
            not isinstance(self.source_key, tuple)
            or len(self.source_key) != 2
        ):
            raise ValueError("ViewportMeshSource.source_key 必须是 (geometry, view)")
        if self.position_upload not in {
            "once_per_resource",
            "once_per_paint",
        }:
            raise ValueError(
                "ViewportMeshSource.position_upload must be "
                "'once_per_resource' or 'once_per_paint'",
            )
        geometry_key, view_key = self.source_key
        if isinstance(geometry_key, bool) or not isinstance(geometry_key, int):
            raise TypeError("ViewportMeshSource.source_key[0] 必须是整数")
        if view_key is not None and (
            isinstance(view_key, bool) or not isinstance(view_key, int)
        ):
            raise TypeError("ViewportMeshSource.source_key[1] 必须是整数或 None")
        if (
            isinstance(self.geometry_id, bool)
            or not isinstance(self.geometry_id, int)
            or self.geometry_id < 0
        ):
            raise ValueError("ViewportMeshSource.geometry_id 必须是非负整数")
        if self.view is not None:
            actual_view_id = getattr(self.view, "view_id", view_key)
            if view_key != actual_view_id:
                raise ValueError(
                    "ViewportMeshSource.source_key 与 view.view_id 不一致",
                )
        for label, value in (
            ("point_count", self.point_count),
            ("primitive_count", self.primitive_count),
            ("vertex_count", self.vertex_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"ViewportMeshSource.{label} 必须是非负整数")
        for label, value, count in (
            ("point_range", self.point_range, self.point_count),
            ("primitive_range", self.primitive_range, self.primitive_count),
            ("vertex_range", self.vertex_range, self.vertex_count),
        ):
            if (
                not isinstance(value, tuple)
                or len(value) != 2
                or any(isinstance(item, bool) for item in value)
            ):
                raise ValueError(f"ViewportMeshSource.{label} 必须是(begin, end)")
            begin, end = int(value[0]), int(value[1])
            if begin < 0 or end < begin or end > count:
                raise ValueError(
                    f"ViewportMeshSource.{label} 超出 Geometry 范围",
                )
            object.__setattr__(self, label, value if all(type(item) is int for item in value) else (begin, end))
        if self.origin_positions is None:
            raise ValueError("ViewportMeshSource.origin_positions 不能为空")
        if self.point_xform_node_ids is None:
            raise ValueError(
                "ViewportMeshSource.point_xform_node_ids 不能为空",
            )
        if not isinstance(self.uv_attribute, str) or not self.uv_attribute:
            raise ValueError("ViewportMeshSource.uv_attribute 不能为空")
        object.__setattr__(
            self,
            "source_key",
            (int(geometry_key), view_key),
        )
        object.__setattr__(self, "geometry_id", int(self.geometry_id))


@dataclass(frozen=True, slots=True)
class ViewportMeshRecord:
    """一个 SceneObject Geometry 的静态 source 和渲染元数据。"""

    object_name: str
    geometry_id: int
    source: ViewportMeshSource
    parent_xform: Mat44Tuple
    color: Vec3Tuple
    mode: ViewportMode
    visible: bool
    object_id: int
    shading: ViewportShading = "unlit"
    view_id: int | None = None
    material_binding: ViewportMaterialBinding | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.object_name, str) or not self.object_name.strip():
            raise ValueError("ViewportMeshRecord.object_name must be non-empty")
        if isinstance(self.geometry_id, bool) or int(self.geometry_id) < 0:
            raise ValueError("ViewportMeshRecord.geometry_id must be non-negative")
        if not isinstance(self.source, ViewportMeshSource):
            raise TypeError("ViewportMeshRecord.source 必须是 ViewportMeshSource")
        if self.source.geometry_id != int(self.geometry_id):
            raise ValueError(
                "ViewportMeshRecord.geometry_id 必须与 source.geometry_id 一致",
            )
        if self.view_id is not None:
            if isinstance(self.view_id, bool) or not isinstance(self.view_id, int):
                raise TypeError("ViewportMeshRecord.view_id must be int or None")
            if self.view_id < 0:
                raise ValueError("ViewportMeshRecord.view_id must be non-negative")
        if self.view_id != self.source.source_key[1]:
            raise ValueError(
                "ViewportMeshRecord.view_id 必须与 source_key[1] 一致",
            )
        parent_xform = _finite_mat44(self.parent_xform, "parent_xform")
        color = _finite_vec3(self.color, "color")
        if self.mode not in {"surface", "wire", "wire_surface"}:
            raise ValueError(f"unsupported viewport mode: {self.mode!r}")
        if not isinstance(self.visible, bool):
            raise TypeError("ViewportMeshRecord.visible must be bool")
        if isinstance(self.object_id, bool) or not isinstance(
            self.object_id,
            int,
        ):
            raise TypeError("ViewportMeshRecord.object_id must be int")
        if not 0 <= self.object_id <= 255:
            raise ValueError(
                "ViewportMeshRecord.object_id must be in the range 0..255",
            )
        if self.shading not in {"unlit", "flat_lambert"}:
            raise ValueError(f"unsupported viewport shading: {self.shading!r}")

        object.__setattr__(self, "geometry_id", int(self.geometry_id))
        object.__setattr__(self, "object_id", int(self.object_id))
        object.__setattr__(self, "view_id", self.view_id)
        object.__setattr__(self, "parent_xform", parent_xform)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "material_binding", self.material_binding)


_FINITE_PALETTE_CACHE = OrderedDict()


def _finite_xform_palette(
    value: object,
) -> tuple[Mat44Tuple, ...]:
    if type(value).__name__ == "_PackedMatrixPalette" and hasattr(value, "data") and hasattr(value, "itemsize"):
        return value
    entry = _FINITE_PALETTE_CACHE.get(id(value))
    if entry is not None and entry[0] is value:
        _FINITE_PALETTE_CACHE.move_to_end(id(value))
        return entry[1]
    palette = tuple(
        _finite_mat44(matrix, f"xform_palette[{index}]")
        for index, matrix in enumerate(value)
    )
    if not palette:
        palette = (_identity_mat44(),)
    immutable = type(value) is tuple and all(
        type(matrix) is tuple and all(type(component) is float for component in matrix)
        for matrix in value
    )
    if immutable:
        _FINITE_PALETTE_CACHE[id(value)] = (value, palette)
        if len(_FINITE_PALETTE_CACHE) > 16:
            _FINITE_PALETTE_CACHE.popitem(last=False)
    return palette


@dataclass(frozen=True, slots=True)
class ViewportMeshTransform:
    """一个 Geometry 的动态 parent 与 xform palette。"""

    object_id: int
    geometry_id: int
    parent_xform: Mat44Tuple
    view_id: int | None = None
    xform_palette: tuple[Mat44Tuple, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.object_id, bool) or not isinstance(
            self.object_id,
            int,
        ):
            raise TypeError("ViewportMeshTransform.object_id must be int")
        if not 0 <= self.object_id <= 255:
            raise ValueError(
                "ViewportMeshTransform.object_id must be in the range 0..255",
            )
        if isinstance(self.geometry_id, bool) or int(self.geometry_id) < 0:
            raise ValueError(
                "ViewportMeshTransform.geometry_id must be non-negative",
            )
        if self.view_id is not None:
            if isinstance(self.view_id, bool) or not isinstance(self.view_id, int):
                raise TypeError("ViewportMeshTransform.view_id must be int or None")
            if self.view_id < 0:
                raise ValueError("ViewportMeshTransform.view_id must be non-negative")
        parent_xform = _finite_mat44(self.parent_xform, "parent_xform")
        palette = _finite_xform_palette(self.xform_palette)
        object.__setattr__(self, "object_id", int(self.object_id))
        object.__setattr__(self, "geometry_id", int(self.geometry_id))
        object.__setattr__(self, "view_id", self.view_id)
        object.__setattr__(self, "parent_xform", parent_xform)
        object.__setattr__(self, "xform_palette", palette)


@dataclass(frozen=True, slots=True)
class ViewportParticleCloud:
    """Backend-neutral read-only particle cloud payload for OpenGL point rendering."""

    cloud_id: str
    positions: object
    point_count: int
    point_radius: float = 0.01
    color: Vec3Tuple = (0.22, 0.58, 0.92)
    visible: bool = True
    revision: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.cloud_id, str) or not self.cloud_id.strip():
            raise ValueError("ViewportParticleCloud.cloud_id must be non-empty")
        if isinstance(self.point_count, bool) or not isinstance(self.point_count, int) or self.point_count < 0:
            raise ValueError("ViewportParticleCloud.point_count must be a non-negative int")
        if isinstance(self.point_radius, bool) or not isinstance(self.point_radius, Real):
            raise TypeError("ViewportParticleCloud.point_radius must be a real scalar")
        radius = float(self.point_radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("ViewportParticleCloud.point_radius must be positive finite")
        if not isinstance(self.visible, bool):
            raise TypeError("ViewportParticleCloud.visible must be a bool")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError("ViewportParticleCloud.revision must be a non-negative int")
        object.__setattr__(self, "point_radius", radius)
        object.__setattr__(self, "color", _finite_vec3(self.color, "particle_cloud.color"))


@dataclass(frozen=True, slots=True)
class ViewportGaussianSplat:
    """Backend-neutral read-only 3DGS payload consumed by viewport renderers."""

    splat_id: str
    object_name: str
    object_id: int
    data: object
    model_xform: Mat44Tuple
    visible: bool = True
    display_mode: GaussianDisplayMode = "splat"
    sh_degree: int = 3
    scale_modifier: float = 1.0
    opacity_modifier: float = 1.0
    data_revision: int = 0
    transform_revision: int = 0
    capacity: int = 0
    column_revisions: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.splat_id, str) or not self.splat_id.strip():
            raise ValueError("ViewportGaussianSplat.splat_id must be non-empty")
        if not isinstance(self.object_name, str) or not self.object_name.strip():
            raise ValueError("ViewportGaussianSplat.object_name must be non-empty")
        if isinstance(self.object_id, bool) or not isinstance(self.object_id, int):
            raise TypeError("ViewportGaussianSplat.object_id must be int")
        if not 0 <= self.object_id <= 255:
            raise ValueError("ViewportGaussianSplat.object_id must be in the range 0..255")
        if self.data is None:
            raise ValueError("ViewportGaussianSplat.data must not be None")
        model_xform = _finite_mat44(self.model_xform, "ViewportGaussianSplat.model_xform")
        if not isinstance(self.visible, bool):
            raise TypeError("ViewportGaussianSplat.visible must be a bool")
        if self.display_mode not in {"splat", "point"}:
            raise ValueError(f"unsupported ViewportGaussianSplat.display_mode: {self.display_mode!r}")
        if isinstance(self.sh_degree, bool) or not isinstance(self.sh_degree, int) or not 0 <= self.sh_degree <= 3:
            raise ValueError(f"ViewportGaussianSplat.sh_degree must be in 0..3, got {self.sh_degree!r}")
        if isinstance(self.scale_modifier, bool) or not isinstance(self.scale_modifier, Real):
            raise TypeError("ViewportGaussianSplat.scale_modifier must be a real scalar")
        scale_mod = float(self.scale_modifier)
        if not math.isfinite(scale_mod) or scale_mod <= 0.0:
            raise ValueError("ViewportGaussianSplat.scale_modifier must be positive finite")
        if isinstance(self.opacity_modifier, bool) or not isinstance(self.opacity_modifier, Real):
            raise TypeError("ViewportGaussianSplat.opacity_modifier must be a real scalar")
        opacity_mod = float(self.opacity_modifier)
        if not math.isfinite(opacity_mod) or opacity_mod < 0.0:
            raise ValueError("ViewportGaussianSplat.opacity_modifier must be non-negative finite")
        if isinstance(self.data_revision, bool) or not isinstance(self.data_revision, int) or self.data_revision < 0:
            raise ValueError("ViewportGaussianSplat.data_revision must be a non-negative int")
        if (
            isinstance(self.transform_revision, bool)
            or not isinstance(self.transform_revision, int)
            or self.transform_revision < 0
        ):
            raise ValueError("ViewportGaussianSplat.transform_revision must be a non-negative int")
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int) or self.capacity < 0:
            raise ValueError("ViewportGaussianSplat.capacity must be a non-negative int")
        object.__setattr__(self, "model_xform", model_xform)
        object.__setattr__(self, "scale_modifier", scale_mod)
        object.__setattr__(self, "opacity_modifier", opacity_mod)
        object.__setattr__(
            self,
            "column_revisions",
            tuple((str(k), int(v)) for k, v in self.column_revisions),
        )


@dataclass(frozen=True, slots=True)
class ViewportRenderSnapshot:
    """Immutable render snapshot consumed by a concrete viewport renderer."""

    records: tuple[ViewportMeshRecord, ...] = ()
    transforms: tuple[ViewportMeshTransform, ...] = ()
    bounds_min: Vec3Tuple | None = None
    bounds_max: Vec3Tuple | None = None
    # Borrowed live state; transforms above remain the full structure-time baseline.
    transform_state: _ViewportTransformState | None = None
    runtime_positions: tuple[tuple[object, object], ...] = ()
    particle_clouds: tuple[ViewportParticleCloud, ...] = ()
    gaussian_splats: tuple[ViewportGaussianSplat, ...] = ()

    def __post_init__(self) -> None:
        records = tuple(self.records)
        transforms = tuple(self.transforms)
        runtime_positions = tuple(self.runtime_positions)
        particle_clouds = tuple(self.particle_clouds)
        gaussian_splats = tuple(self.gaussian_splats)
        if self.transform_state is not None:
            if not isinstance(self.transform_state, TransformStateLike):
                raise TypeError("transform_state must be _ViewportTransformState or None")
        for item in runtime_positions:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("ViewportRenderSnapshot.runtime_positions items must be (key, positions) tuples")
        for cloud in particle_clouds:
            if not isinstance(cloud, ViewportParticleCloud):
                raise TypeError("ViewportRenderSnapshot.particle_clouds must contain ViewportParticleCloud")
        for splat in gaussian_splats:
            if not isinstance(splat, ViewportGaussianSplat):
                raise TypeError("ViewportRenderSnapshot.gaussian_splats must contain ViewportGaussianSplat")
        transform_keys: set[tuple[int, int, int | None]] = set()
        for transform in transforms:
            if not isinstance(transform, ViewportMeshTransform):
                raise TypeError(
                    "ViewportRenderSnapshot.transforms must contain "
                    "ViewportMeshTransform",
                )
            key = (
                transform.object_id,
                transform.geometry_id,
                transform.view_id,
            )
            if key in transform_keys:
                raise ValueError(
                    "ViewportRenderSnapshot.transforms contains duplicate key",
                )
            transform_keys.add(key)
        bounds_min = (
            None
            if self.bounds_min is None
            else _finite_vec3(self.bounds_min, "bounds_min")
        )
        bounds_max = (
            None
            if self.bounds_max is None
            else _finite_vec3(self.bounds_max, "bounds_max")
        )
        if (bounds_min is None) != (bounds_max is None):
            raise ValueError("bounds_min and bounds_max must be provided together")
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "transforms", transforms)
        object.__setattr__(self, "bounds_min", bounds_min)
        object.__setattr__(self, "bounds_max", bounds_max)
        object.__setattr__(self, "runtime_positions", runtime_positions)
        object.__setattr__(self, "particle_clouds", particle_clouds)
        object.__setattr__(self, "gaussian_splats", gaussian_splats)


def _validate_gizmo_world_xform(
    value: object,
    label: str,
) -> Mat44Tuple:
    """校验 Gizmo 使用的刚体 world transform。"""

    values = _finite_mat44(value, label)
    # Validate the representation written by the component binding, while
    # preserving the original tuple for Gizmo storage and callbacks.
    matrix = ek.mat44([values[i:i + 4] for i in range(0, 16, 4)])
    _require_rigid_edit_transform(matrix, label=label)
    return values


def _gizmo_axes(
    world_xform: Mat44Tuple,
    space: GizmoSpace,
) -> tuple[Vec3Tuple, Vec3Tuple, Vec3Tuple]:
    """返回 Gizmo 在指定坐标空间中的三根世界空间单位轴。"""

    values = _validate_gizmo_world_xform(
        world_xform,
        "Gizmo.world_xform",
    )
    if space == "world":
        return (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    if space == "local":
        return (
            (values[0], values[4], values[8]),
            (values[1], values[5], values[9]),
            (values[2], values[6], values[10]),
        )
    raise ValueError(f"不支持的 Gizmo 空间: {space!r}")


@dataclass(frozen=True, slots=True)
class ViewportGizmoRecord:
    """一个 Gizmo 的不可变渲染记录。"""

    name: str
    world_xform: Mat44Tuple
    mode: GizmoMode
    space: GizmoSpace
    size_pixels: float
    visible: bool
    hovered_handle: GizmoHandle | None = None
    active_handle: GizmoHandle | None = None
    dragging: bool = False
    size_world: float | None = None
    box_size: Vec3Tuple | None = None
    hovered_box_face: BoxFaceHandle | None = None
    active_box_face: BoxFaceHandle | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ViewportGizmoRecord.name 不能为空")
        world_xform = _validate_gizmo_world_xform(
            self.world_xform,
            "world_xform",
        )
        if self.mode not in {"translate", "rotate", "rt"}:
            raise ValueError(f"不支持的 Gizmo 模式: {self.mode!r}")
        if self.space not in {"world", "local"}:
            raise ValueError(f"不支持的 Gizmo 空间: {self.space!r}")
        if isinstance(self.size_pixels, bool):
            raise TypeError("ViewportGizmoRecord.size_pixels 必须为正的有限数")
        size_pixels = float(self.size_pixels)
        if not math.isfinite(size_pixels) or size_pixels <= 0.0:
            raise ValueError(
                "ViewportGizmoRecord.size_pixels 必须为正的有限数",
            )
        if not isinstance(self.visible, bool):
            raise TypeError("ViewportGizmoRecord.visible 必须是 bool")
        if not isinstance(self.dragging, bool):
            raise TypeError("ViewportGizmoRecord.dragging 必须是 bool")

        handles = gizmo_handles_for_mode(self.mode)
        for label, handle in (
            ("hovered_handle", self.hovered_handle),
            ("active_handle", self.active_handle),
        ):
            if handle is not None and handle not in handles:
                raise ValueError(f"{label} 不属于当前 Gizmo 模式")
        if self.dragging and self.active_handle is None:
            raise ValueError("dragging 为 True 时 active_handle 不能为空")
        if not self.dragging and self.active_handle is not None:
            raise ValueError("dragging 为 False 时 active_handle 必须为空")

        object.__setattr__(self, "world_xform", world_xform)
        object.__setattr__(self, "size_pixels", size_pixels)
        if self.size_world is not None:
            if isinstance(self.size_world, bool) or not math.isfinite(float(self.size_world)) or self.size_world <= 0:
                raise ValueError("size_world must be finite and positive")
            object.__setattr__(self, "size_world", float(self.size_world))

        if self.box_size is not None:
            values = tuple(self.box_size)
            if len(values) != 3:
                raise ValueError("box_size must contain three lengths")
            if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
                raise TypeError("box_size must contain real scalars")
            try:
                size = _finite_vec3(values, "box_size")
            except OverflowError as exc:
                raise ValueError("box_size must be finite") from exc
            if min(size) < 1.0e-4:
                raise ValueError("box_size must be at least 1e-4")
            object.__setattr__(self, "box_size", size)
        for face in (self.hovered_box_face, self.active_box_face):
            if face is not None and (self.box_size is None or face not in get_args(BoxFaceHandle)):
                raise ValueError("Box face requires box_size and a valid face handle")
        if self.active_box_face is not None and (self.dragging or self.active_handle is not None):
            raise ValueError("Box face and RT drags are mutually exclusive")


@dataclass(frozen=True, slots=True)
class ViewportLightLineRecord:
    """灯光形状的一条世界空间折线。"""

    points: tuple[Vec3Tuple, ...]
    color: Vec3Tuple
    width_pixels: float
    closed: bool = False

    def __post_init__(self) -> None:
        points = tuple(_finite_vec3(point, "light line point") for point in self.points)
        if len(points) < 2:
            raise ValueError("ViewportLightLineRecord 至少需要两个点")
        color = _finite_vec3(self.color, "light line color")
        width_pixels = float(self.width_pixels)
        if not math.isfinite(width_pixels) or width_pixels <= 0.0:
            raise ValueError("ViewportLightLineRecord.width_pixels 必须为正数")
        if not isinstance(self.closed, bool):
            raise TypeError("ViewportLightLineRecord.closed 必须是 bool")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "width_pixels", width_pixels)


@dataclass(frozen=True, slots=True)
class ViewportLightHandleRecord:
    """一个可拾取的屏幕等尺寸方块操作柄。"""

    handle_id: str
    world_position: Vec3Tuple
    color: Vec3Tuple
    size_pixels: float
    hovered: bool = False
    active: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.handle_id, str) or not self.handle_id.strip():
            raise ValueError("ViewportLightHandleRecord.handle_id 不能为空")
        world_position = _finite_vec3(
            self.world_position,
            "light handle world_position",
        )
        color = _finite_vec3(self.color, "light handle color")
        size_pixels = float(self.size_pixels)
        if not math.isfinite(size_pixels) or size_pixels <= 0.0:
            raise ValueError("ViewportLightHandleRecord.size_pixels 必须为正数")
        if not isinstance(self.hovered, bool):
            raise TypeError("ViewportLightHandleRecord.hovered 必须是 bool")
        if not isinstance(self.active, bool):
            raise TypeError("ViewportLightHandleRecord.active 必须是 bool")
        object.__setattr__(self, "world_position", world_position)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "size_pixels", size_pixels)


@dataclass(frozen=True, slots=True)
class ViewportLightGizmoRecord:
    """一个 LightGizmo 的不可变绘制快照。"""

    name: str
    light_id: str
    lines: tuple[ViewportLightLineRecord, ...] = ()
    handles: tuple[ViewportLightHandleRecord, ...] = ()
    visible: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ViewportLightGizmoRecord.name 不能为空")
        if not isinstance(self.light_id, str) or not self.light_id.strip():
            raise ValueError("ViewportLightGizmoRecord.light_id 不能为空")
        lines = tuple(self.lines)
        handles = tuple(self.handles)
        if not all(isinstance(line, ViewportLightLineRecord) for line in lines):
            raise TypeError("ViewportLightGizmoRecord.lines 类型错误")
        if not all(isinstance(handle, ViewportLightHandleRecord) for handle in handles):
            raise TypeError("ViewportLightGizmoRecord.handles 类型错误")
        handle_ids = tuple(handle.handle_id for handle in handles)
        if len(set(handle_ids)) != len(handle_ids):
            raise ValueError("ViewportLightGizmoRecord 不能有重复操作柄")
        if not isinstance(self.visible, bool):
            raise TypeError("ViewportLightGizmoRecord.visible 必须是 bool")
        object.__setattr__(self, "lines", lines)
        object.__setattr__(self, "handles", handles)


@dataclass(frozen=True, slots=True)
class ViewportGizmoSnapshot:
    """一帧 Gizmo overlay 使用的不可变快照。"""

    records: tuple[ViewportGizmoRecord, ...] = ()
    light_records: tuple[ViewportLightGizmoRecord, ...] = ()

    def __post_init__(self) -> None:
        records = tuple(self.records)
        light_records = tuple(self.light_records)
        names: set[str] = set()
        for record in records:
            if not isinstance(record, ViewportGizmoRecord):
                raise TypeError("ViewportGizmoSnapshot.records 必须是 Gizmo record")
            if record.name in names:
                raise ValueError(f"重复的 Gizmo name: {record.name!r}")
            names.add(record.name)
        light_names: set[str] = set()
        light_ids: set[str] = set()
        for record in light_records:
            if not isinstance(record, ViewportLightGizmoRecord):
                raise TypeError(
                    "ViewportGizmoSnapshot.light_records 必须是 light record",
                )
            if record.name in names or record.name in light_names:
                raise ValueError(f"重复的 LightGizmo name: {record.name!r}")
            if record.light_id in light_ids:
                raise ValueError(f"重复的 LightGizmo light_id: {record.light_id!r}")
            light_names.add(record.name)
            light_ids.add(record.light_id)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "light_records", light_records)


EMPTY_GIZMO_SNAPSHOT = ViewportGizmoSnapshot()


class ViewportRenderer(Protocol):
    """Internal renderer boundary shared by Qt and future display backends."""

    def initialize(self) -> None:
        ...

    def resize(self, width: int, height: int) -> None:
        ...

    def draw(
        self,
        snapshot: ViewportRenderSnapshot,
        camera: ViewportCamera,
        *,
        gizmo_snapshot: ViewportGizmoSnapshot = EMPTY_GIZMO_SNAPSHOT,
    ) -> None:
        ...

    def release(self) -> None:
        ...
