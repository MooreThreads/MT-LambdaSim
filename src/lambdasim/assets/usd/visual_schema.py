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

"""Renderer-neutral queries for Ektro material descriptions."""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from math import cos, isfinite, radians, sin
from numbers import Real
from typing import Literal

import ektro as ek
import numpy as np

ColorSpace = Literal["srgb", "linear"]
WrapMode = Literal["black", "clamp", "repeat", "mirror"]

_COLOR_INPUTS = {"diffuseColor", "emissiveColor"}
_CHANNELS = {"r": 0, "g": 1, "b": 2, "a": 3}
_WRAP_MODES = {"black", "clamp", "repeat", "mirror"}
_IDENTITY_UV_TRANSFORM = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


@dataclass(frozen=True, slots=True)
class MaterialTextureProjection:
    """One renderer-consumable texture connected to a surface input."""

    path: str
    """Resolved source texture path."""
    color_space: ColorSpace
    """Encoding of the texture channels."""
    uv_primvar: str
    """Source attribute carrying the texture coordinates."""
    wrap_s: WrapMode
    """Wrapping along the first texture axis."""
    wrap_t: WrapMode
    """Wrapping along the second texture axis."""
    channel: int | None
    """Scalar channel index, or None for the full sampled color."""
    uv_transform: tuple[tuple[float, float, float], tuple[float, float, float]] = _IDENTITY_UV_TRANSFORM
    """Two affine rows mapping (u, v, 1) to the transformed UV."""
    scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """RGBA multipliers applied to the texture sample."""
    bias: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """RGBA offsets added after scaling."""


def material_parameter_value(
    description: ek.MaterialDescription,
    names: tuple[str, ...],
    default: object,
) -> object:
    """Return the first literal/default surface parameter value."""

    _require_description(description)
    for name in names:
        parameter = description.get_parameter(name)
        if parameter is None:
            continue
        if parameter.value is not None:
            return parameter.value
        if parameter.default_value is not None:
            return parameter.default_value
        continue
    return default


def material_parameter_is_connected(
    description: ek.MaterialDescription,
    name: str,
) -> bool:
    """Return whether one surface input is driven by a network connection."""

    _require_description(description)
    return _surface_connection(description, name) is not None


def resolve_material_texture(
    description: ek.MaterialDescription,
    input_name: str,
) -> MaterialTextureProjection | None:
    """Lower one connected surface input to a supported texture source."""

    _require_description(description)
    connection = _surface_connection(description, input_name)
    if connection is None:
        if description.model_id == "usd:Shader":
            return _omnipbr_texture_projection(description, input_name)
        return None
    source_node = description.get_node(connection.source_node_id)
    if source_node is None:
        raise ValueError(f"material connection references missing node {connection.source_node_id!r}")
    if source_node.model_id == "UsdUVTexture":
        return _usd_uv_texture_projection(
            description,
            source_node,
            source_output=connection.source_output,
            input_name=input_name,
        )
    if source_node.model_id == "usd:Shader" and connection.source_output == "clr":
        return _auto_promote_texture_projection(source_node, input_name=input_name)
    return None


def _omnipbr_texture_projection(
    description: ek.MaterialDescription,
    input_name: str,
) -> MaterialTextureProjection | None:
    # Ektro preserves the MDL parameters but represents the surface as usd:Shader.
    parameter_name = {
        "diffuseColor": "diffuse_texture",
        "roughness": "reflectionroughness_texture",
        "normal": "normalmap_texture",
    }.get(input_name)
    if parameter_name is None:
        return None
    texture = description.get_parameter(parameter_name)
    if texture is None or texture.type_name != "asset" or not isinstance(texture.value, str) or not texture.value:
        return None
    if material_parameter_value(description, ("project_uvw",), False):
        return None
    if material_parameter_value(description, ("uv_space_index",), 0) != 0:
        return None
    scale = _float_tuple(
        material_parameter_value(description, ("texture_scale",), (1., 1.)), 2, "OmniPBR.texture_scale"
    )
    translation = _float_tuple(
        material_parameter_value(description, ("texture_translate",), (0., 0.)), 2, "OmniPBR.texture_translate"
    )
    (rotation,) = _float_tuple(
        (material_parameter_value(description, ("texture_rotate",), 0.),), 1, "OmniPBR.texture_rotate"
    )
    channel = None
    bias = (0., 0., 0., 0.)
    if input_name == "diffuseColor":
        tint = _float_tuple(
            material_parameter_value(description, ("diffuse_tint",), (1., 1., 1.)), 3, "OmniPBR.diffuse_tint"
        )
        sample_scale = (*tint, 1.0)
    elif input_name == "normal":
        strength = float(material_parameter_value(description, ("bump_factor",), 1.))
        if strength == 0.:
            return None
        # Native normals use signed tangent-space components. OmniPBR's default
        # DirectX map flips V relative to the normal basis used by this sampler.
        u_sign = -1. if material_parameter_value(description, ("flip_tangent_u",), False) else 1.
        v_sign = -1. if material_parameter_value(description, ("flip_tangent_v",), True) else 1.
        sample_scale = (2. * strength * u_sign, 2. * strength * v_sign, 2., 1.)
        bias = (-strength * u_sign, -strength * v_sign, -1., 0.)
    else:
        influence = float(material_parameter_value(description, ("reflection_roughness_texture_influence",), 0.))
        if influence == 0.:
            return None
        roughness = float(material_parameter_value(description, ("reflection_roughness_constant",), .5))
        channel = 0
        sample_scale = (influence,) * 4
        bias = (roughness * (1. - influence),) * 4
    return MaterialTextureProjection(
        path=texture.value,
        color_space=_normalize_color_space(texture.metadata.get("colorSpace"), input_name=input_name),
        uv_primvar="uv",
        wrap_s="repeat",
        wrap_t="repeat",
        channel=channel,
        uv_transform=_uv_affine(scale, translation, rotation),
        scale=sample_scale,
        bias=bias,
    )


def _require_description(description: object) -> None:
    if not isinstance(description, ek.MaterialDescription):
        raise TypeError("description must be an Ektro MaterialDescription")


def _surface_connection(
    description: ek.MaterialDescription,
    input_name: str,
) -> ek.MaterialConnection | None:
    terminal = description.get_terminal("surface")
    if terminal is None:
        return None
    return description.get_connection(terminal.source_node_id, input_name)


def _node_parameter_value(node: ek.MaterialNode, name: str) -> object | None:
    parameter = node.parameters.get(name)
    if parameter is None:
        return None
    if parameter.value is not None:
        return parameter.value
    return parameter.default_value


def _usd_uv_texture_projection(
    description: ek.MaterialDescription,
    node: ek.MaterialNode,
    *,
    source_output: str,
    input_name: str,
) -> MaterialTextureProjection:
    path = _node_parameter_value(node, "file")
    if not isinstance(path, str) or not path:
        raise ValueError(f"UsdUVTexture node {node.node_id!r} has no texture file")
    color_space = _normalize_color_space(
        _node_parameter_value(node, "sourceColorSpace"),
        input_name=input_name,
    )
    channel = _CHANNELS.get(source_output)
    scale = _float_tuple(
        _node_parameter_value(node, "scale"),
        4,
        "UsdUVTexture.scale",
        default=(1.0, 1.0, 1.0, 1.0),
    )
    bias = _float_tuple(
        _node_parameter_value(node, "bias"),
        4,
        "UsdUVTexture.bias",
        default=(0.0, 0.0, 0.0, 0.0),
    )
    if channel is not None:
        scale = (scale[channel],) * 4
        bias = (bias[channel],) * 4
    uv_primvar, uv_transform = _texture_uv_source(description, node.node_id)
    return MaterialTextureProjection(
        path=path,
        color_space=color_space,
        uv_primvar=uv_primvar,
        wrap_s=_normalize_wrap(_node_parameter_value(node, "wrapS"), "wrapS"),
        wrap_t=_normalize_wrap(_node_parameter_value(node, "wrapT"), "wrapT"),
        channel=channel,
        uv_transform=uv_transform,
        scale=scale,
        bias=bias,
    )


def _auto_promote_texture_projection(
    node: ek.MaterialNode,
    *,
    input_name: str,
) -> MaterialTextureProjection:
    assets = tuple(
        parameter.value
        for parameter in node.parameters.values()
        if parameter.type_name == "asset"
        and parameter.authored
        and isinstance(parameter.value, str)
        and parameter.value
    )
    if len(assets) != 1:
        raise ValueError(
            f"auto-promote texture node {node.node_id!r} must contain exactly one authored asset parameter"
        )
    return MaterialTextureProjection(
        path=assets[0],
        color_space="srgb" if input_name in _COLOR_INPUTS else "linear",
        uv_primvar="uv",
        wrap_s="repeat",
        wrap_t="repeat",
        channel=None,
        scale=(1.0, 1.0, 1.0, 1.0),
        bias=(0.0, 0.0, 0.0, 0.0),
    )


def _texture_uv_source(
    description: ek.MaterialDescription,
    texture_node_id: str,
) -> tuple[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    connection = description.get_connection(texture_node_id, "st")
    if connection is None:
        return "uv", _IDENTITY_UV_TRANSFORM
    transform = _IDENTITY_UV_TRANSFORM
    visited: set[str] = set()
    while True:
        node_id = connection.source_node_id
        if node_id in visited:
            raise ValueError(f"texture UV connection cycle at node {node_id!r}")
        visited.add(node_id)
        source_node = description.get_node(node_id)
        if source_node is None:
            raise ValueError(f"texture UV connection references missing node {node_id!r}")
        if source_node.model_id not in {"UsdPrimvarReader_float2", "UsdTransform2d"}:
            raise ValueError(f"unsupported texture coordinate source: model_id={source_node.model_id!r}")
        if connection.source_output != "result":
            raise ValueError(f"texture UV node {node_id!r} requires output 'result'")
        if source_node.model_id == "UsdPrimvarReader_float2":
            varname = _node_parameter_value(source_node, "varname")
            if not isinstance(varname, str) or not varname:
                raise ValueError(f"UsdPrimvarReader_float2 node {node_id!r} has no varname")
            return varname, transform
        for name in ("scale", "rotation", "translation"):
            if description.get_connection(node_id, name) is not None:
                raise ValueError(f"UsdTransform2d node {node_id!r} has connected {name}")
        transform = _compose_uv_transform(transform, _transform2d_matrix(source_node))
        connection = description.get_connection(node_id, "in")
        if connection is None:
            raise ValueError(f"UsdTransform2d node {node_id!r} has no connected input 'in'")


def _uv_numeric_parameter(
    node: ek.MaterialNode,
    name: str,
    default: tuple[float, float] | float,
) -> tuple[float, float] | float:
    value = _node_parameter_value(node, name)
    if value is None:
        return default
    is_vector = isinstance(default, tuple)
    if is_vector and (not isinstance(value, (tuple, list)) or len(value) != 2):
        raise ValueError(f"UsdTransform2d {name} must contain two finite numbers")
    values = value if is_vector else (value,)
    converted = []
    for component in values:
        if isinstance(component, bool) or not isinstance(component, Real):
            raise TypeError(f"UsdTransform2d {name} must contain finite numbers")
        try:
            number = float(component)
        except OverflowError as error:
            raise ValueError(f"UsdTransform2d {name} must contain finite numbers") from error
        if not isfinite(number):
            raise ValueError(f"UsdTransform2d {name} must contain finite numbers")
        converted.append(number)
    return tuple(converted) if is_vector else converted[0]


def _transform2d_matrix(
    node: ek.MaterialNode,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return _uv_affine(
        _uv_numeric_parameter(node, "scale", (1.0, 1.0)),
        _uv_numeric_parameter(node, "translation", (0.0, 0.0)),
        _uv_numeric_parameter(node, "rotation", 0.0),
    )


def _uv_affine(scale, translation, rotation) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    sx, sy = scale
    tx, ty = translation
    angle = rotation % 360.0
    # Exact cardinal values preserve diagonal transforms for scale/bias samplers.
    cardinal = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}
    cosine, sine = cardinal[angle] if angle in cardinal else (cos(radians(angle)), sin(radians(angle)))
    return ((cosine * sx, -sine * sy, tx), (sine * sx, cosine * sy, ty))


def _compose_uv_transform(
    outer: tuple[tuple[float, float, float], tuple[float, float, float]],
    inner: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    a, b, tx = outer[0]
    c, d, ty = outer[1]
    e, f, ux = inner[0]
    g, h, uy = inner[1]
    result = (
        (a * e + b * g, a * f + b * h, a * ux + b * uy + tx),
        (c * e + d * g, c * f + d * h, c * ux + d * uy + ty),
    )
    if not all(isfinite(value) for row in result for value in row):
        raise ValueError("UsdTransform2d composed UV transform must contain finite numbers")
    return result


def _float_tuple(
    value: object,
    count: int,
    label: str,
    *,
    default: tuple[float, ...] | None = None,
) -> tuple[float, ...]:
    if value is None:
        if default is None:
            raise ValueError(f"{label} is not authored")
        return default
    try:
        components = tuple(float(component) for component in value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain {count} numeric values") from exc
    if len(components) != count:
        raise ValueError(f"{label} must contain {count} values, got {len(components)}")
    if not all(math.isfinite(component) for component in components):
        raise ValueError(f"{label} must contain only finite values")
    return components


def _normalize_color_space(value: object, *, input_name: str) -> ColorSpace:
    token = "auto" if value is None else str(value).strip().lower()
    if token in {"srgb", "s-rgb"}:
        return "srgb"
    if token in {"raw", "linear"}:
        return "linear"
    if token == "auto":
        return "srgb" if input_name in _COLOR_INPUTS else "linear"
    raise ValueError(f"unsupported texture color space: {value!r}")


def _normalize_wrap(value: object, label: str) -> WrapMode:
    token = "usemetadata" if value is None else str(value).strip().lower()
    if token == "usemetadata":
        return "repeat"
    if token not in _WRAP_MODES:
        raise ValueError(f"unsupported texture {label}: {value!r}")
    return token  # type: ignore[return-value]


__all__ = [
    "MaterialTextureProjection",
    "material_parameter_is_connected",
    "material_parameter_value",
    "resolve_material_texture",
]


def _load_texture_to_ek_array(
    texture: str | os.PathLike[str] | np.ndarray | ek.array | None,
    device: str,
    *,
    single_channel: bool = False,
    color_space: str | None = None,
    channel: int | None = None,
):
    """Convert a texture path/array into an ek.array suitable for renderer bindings."""
    if texture is None:
        return None
    if isinstance(texture, ek.array):
        if not single_channel or (len(texture.shape) == 3 and texture.shape[2] == 1):
            return texture
        texture = texture.numpy()

    texture_np: np.ndarray | None = None
    if isinstance(texture, (str, os.PathLike)):
        texture_path = os.fspath(texture)
        if not os.path.isfile(texture_path):
            raise FileNotFoundError(texture_path)
        try:
            import imageio.v3 as iio

            texture_np = np.asarray(iio.imread(texture_path))
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot decode {texture_path}") from exc
    else:
        texture_np = np.asarray(texture)

    if texture_np is None:
        return None
    if texture_np.ndim == 2:
        texture_np = texture_np[..., np.newaxis]
    if texture_np.ndim != 3:
        warnings.warn(f"Unsupported texture shape {texture_np.shape}; expected HxWxC.", stacklevel=2)
        return None

    if not single_channel:
        if texture_np.shape[2] in (1, 2, 3):
            if texture_np.shape[2] == 1:
                rgb = np.repeat(texture_np, 3, axis=2)
                alpha = None
            elif texture_np.shape[2] == 2:
                rgb = np.repeat(texture_np[..., :1], 3, axis=2)
                alpha = texture_np[..., 1:2]
            else:
                rgb = texture_np
                alpha = None
            if alpha is None:
                if np.issubdtype(texture_np.dtype, np.integer):
                    alpha_value = np.iinfo(texture_np.dtype).max
                else:
                    alpha_value = 1.0
                alpha = np.full(texture_np.shape[:2] + (1,), alpha_value, dtype=texture_np.dtype)
            texture_np = np.concatenate([rgb, alpha], axis=2)
        elif texture_np.shape[2] != 4:
            warnings.warn(
                f"Unsupported color texture shape {texture_np.shape}; expected HxWx3 or HxWx4.",
                stacklevel=2,
            )
            return None

    if channel is not None and channel not in (0, 1, 2, 3):
        raise ValueError(f"Texture channel must be one of 0, 1, 2, or 3; got {channel}.")

    # A one-channel array can already be a scalar map. A grayscale file still
    # needs UsdUVTexture.outputs:a resolved independently of its luminance.
    read_file_alpha = channel == 3 and isinstance(texture, (str, os.PathLike))
    if single_channel and (texture_np.shape[2] != 1 or read_file_alpha):
        if channel is not None and channel < texture_np.shape[2]:
            texture_np = texture_np[..., channel : channel + 1]
        elif channel == 3 and texture_np.shape[2] == 2:
            texture_np = texture_np[..., 1:2]  # Luminance + alpha.
        elif channel == 3 and texture_np.shape[2] in (1, 3):
            # Grayscale and RGB images have no alpha channel and are opaque.
            alpha_value = np.iinfo(texture_np.dtype).max if np.issubdtype(texture_np.dtype, np.integer) else 1.0
            texture_np = np.full(texture_np.shape[:2] + (1,), alpha_value, dtype=texture_np.dtype)
        elif channel is not None:
            warnings.warn(
                f"Texture with {texture_np.shape[2]} channel(s) cannot provide channel {channel}.",
                stacklevel=2,
            )
            return None
        elif texture_np.shape[2] >= 3:
            # USD roughness/metallic maps are often authored as RGB images with
            # identical channels; convert them to a single-channel texture for the renderer.
            if np.issubdtype(texture_np.dtype, np.integer):
                texture_np = texture_np[..., :1]
            else:
                texture_np = texture_np[..., :3].mean(axis=2, keepdims=True).astype(np.float32, copy=False)
        else:
            warnings.warn(
                f"Unsupported single-channel texture shape {texture_np.shape}; expected HxWx1 or HxWx3/4.",
                stacklevel=2,
            )
            return None

    normalized_color_space = str(color_space or "").strip().lower()
    if not single_channel and normalized_color_space in {"srgb", "s-rgb"}:
        # Base-color/emissive images are commonly authored as 8-bit sRGB PNGs.
        # The path tracer expects sampled albedo in linear space, so decode RGB
        # here while keeping data textures (normal/roughness/metallic) untouched.
        source = texture_np.astype(np.float32, copy=False)
        if np.issubdtype(texture_np.dtype, np.integer):
            source = source / float(np.iinfo(texture_np.dtype).max)
        else:
            source_max = float(np.nanmax(source)) if source.size > 0 else 0.0
            if source_max > 1.0:
                source = source / 255.0
        rgb = source[..., :3]
        rgb = np.where(
            rgb <= 0.04045,
            rgb / 12.92,
            np.power(np.maximum(rgb + 0.055, 0.0) / 1.055, 2.4),
        )
        if source.shape[2] == 4:
            texture_np = np.concatenate([rgb, source[..., 3:4]], axis=2).astype(np.float32, copy=False)
        else:
            texture_np = rgb.astype(np.float32, copy=False)

    if np.issubdtype(texture_np.dtype, np.floating):
        max_value = float(np.nanmax(texture_np)) if texture_np.size > 0 else 0.0
        if max_value <= 1.0:
            texture_np = np.clip(texture_np, 0.0, 1.0) * 255.0
        else:
            texture_np = np.clip(texture_np, 0.0, 255.0)
        texture_np = np.rint(texture_np).astype(np.uint8, copy=False)

    texture_np = np.ascontiguousarray(texture_np)
    return ek.array(texture_np, device=device)


@dataclass
class TextureSampler:
    """Describe how the renderer transforms and samples texture coordinates."""

    uv_row0: tuple[float, float] = (1.0, 0.0)
    """Linear transform row for the output U coordinate."""
    uv_row1: tuple[float, float] = (0.0, 1.0)
    """Linear transform row for the output V coordinate."""
    uv_offset: tuple[float, float] = (0.0, 0.0)
    """UV translation applied after the linear transform."""
    scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """RGBA multipliers applied to the texture sample."""
    bias: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """RGBA offsets added after scaling."""
    wrapS: Literal["black", "clamp", "repeat", "mirror"] = "repeat"
    """Native wrapping mode for U."""
    wrapT: Literal["black", "clamp", "repeat", "mirror"] = "repeat"
    """Native wrapping mode for V."""
