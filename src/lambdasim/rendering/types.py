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

"""Camera, light, material and geometry values consumed by the renderer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
from typing import Any


@dataclass
class PBRMaterial:
    """Describe the surface inputs consumed by the path tracer."""

    albedo: Any = (0.8, 0.8, 0.8)
    """Base color in linear RGB, or a texture array."""
    albedo_sampler: Any = None
    """UV and channel settings for the base-color texture."""
    roughness: Any = 0.5
    """Unitless roughness value or texture."""
    roughness_sampler: Any = None
    """Sampling settings for the roughness texture."""
    metalness: Any = 0.0
    """Unitless metallic fraction or texture."""
    metalness_sampler: Any = None
    """Sampling settings for the metallic texture."""
    normal: Any = None
    """Optional tangent-space normal map."""
    normal_sampler: Any = None
    """Sampling settings for the normal map."""
    specular: Any = (0.0, 0.0, 0.0)
    """Specular reflectance color or texture."""
    specular_sampler: Any = None
    """Sampling settings for the specular texture."""
    ior: float = 1.5
    """Index of refraction."""
    emissive_color: Any = (0.0, 0.0, 0.0)
    """Emitted radiance color or texture."""
    emissive_color_sampler: Any = None
    """Sampling settings for the emission texture."""
    clearcoat: Any = 0.0
    """Unitless strength of the clear coat."""
    clearcoat_sampler: Any = None
    """Sampling settings for the clear-coat texture."""
    clearcoat_roughness: Any = 0.0
    """Unitless roughness of the clear coat."""
    clearcoat_roughness_sampler: Any = None
    """Sampling settings for the clear-coat roughness texture."""
    opacity: Any = 1.0
    """Visible coverage in [0, 1], or a scalar texture array."""
    opacity_sampler: Any = None
    """UV and channel settings for opacity textures."""
    opacity_mode: str = "presence"
    """Interpretation of alpha by the renderer."""
    use_specular_workflow: bool = False
    """Use authored specular color instead of the metallic workflow."""


@dataclass
class Camera:
    """Frame a view using an eye position, target and lens parameters."""

    pos: tuple[float, float, float] = (0, 0, 0)
    """Eye position [m]."""
    lookat: tuple[float, float, float] = (0, 0, -1)
    """Point on the optical axis [m]."""
    up: tuple[float, float, float] = (0, 1, 0)
    """Up direction in the camera parent frame."""
    vfov: float = 60.0
    """Vertical field of view [degrees]."""
    focal_length: float = 35.0
    """Lens focal length [mm]."""
    near: float = 0.1
    """Near clipping distance [m]."""
    far: float = 1000.0
    """Far clipping distance [m]."""


@dataclass
class DomeLight:
    """Illuminate the scene from the surrounding environment."""

    enable: bool = True
    """Whether the dome contributes illumination."""
    castShadow: bool = False
    """Whether the native light casts shadows."""
    color: tuple[float, float, float] = (1, 1, 1)
    """Linear RGB multiplier for environment illumination."""
    intensity: float = 1.0
    """Unitless intensity multiplier."""
    color_temperature: float = 6500.0
    """Color temperature [K]."""
    enable_color_temperature: bool = False
    """Apply the color temperature to the light."""
    texture: Any = None
    """Environment texture; None uses the configured constant color."""
    pole_axis: str = "Y"
    """Source latlong pole axis (``'Y'`` or ``'Z'``) for HDR environment rotation."""
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Optional world orientation quaternion ``(x, y, z, w)``."""


@dataclass
class PointLight:
    """Illuminate the scene isotropically from one point in space."""

    enable: bool = True
    """Whether the point light contributes illumination."""
    castShadow: bool = False
    """Whether the native light casts shadows."""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Linear RGB color multiplier."""
    intensity: float = 1.0
    """Radiant intensity multiplier."""
    color_temperature: float = 6500.0
    """Color temperature [K]."""
    enable_color_temperature: bool = False
    """Apply the color temperature to the light."""
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Light position in world coordinates [m]."""
    range: float = 0.0
    """Maximum illumination distance [m]; zero means unbounded."""


@dataclass
class DirectionalLight:
    """Illuminate the scene with parallel rays along one direction."""

    enable: bool = True
    """Whether the directional light contributes illumination."""
    castShadow: bool = False
    """Whether the native light casts shadows."""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Linear RGB color multiplier."""
    intensity: float = 1.0
    """Irradiance multiplier."""
    color_temperature: float = 6500.0
    """Color temperature [K]."""
    enable_color_temperature: bool = False
    """Apply the color temperature to the light."""
    dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    """Light propagation direction in world coordinates."""
    angle: float = 0.0
    """Angular diameter of the light source [degrees]."""


@dataclass
class RectLight:
    """Illuminate the scene from a rectangular area emitter."""

    enable: bool = True
    """Whether the rectangular light contributes illumination."""
    castShadow: bool = False
    """Whether the native light casts shadows."""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Linear RGB color multiplier."""
    intensity: float = 1.0
    """Radiance multiplier."""
    color_temperature: float = 6500.0
    """Color temperature [K]."""
    enable_color_temperature: bool = False
    """Apply the color temperature to the light."""
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Center of the rectangle in world coordinates [m]."""
    size: tuple[float, float] = (1.0, 1.0)
    """Width and height of the emitting rectangle [m]."""
    dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    """Surface emission normal in world coordinates."""
    area_tangent: tuple[float, float, float] = (1.0, 0.0, 0.0)
    """In-plane tangent defining the rectangle width axis."""
    range: float = 0.0
    """Maximum illumination distance [m]; zero means unbounded."""


@dataclass
class DiskLight:
    """Illuminate the scene from a circular disk emitter."""

    enable: bool = True
    """Whether the disk light contributes illumination."""
    castShadow: bool = False
    """Whether the native light casts shadows."""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Linear RGB color multiplier."""
    intensity: float = 1.0
    """Radiance multiplier."""
    color_temperature: float = 6500.0
    """Color temperature [K]."""
    enable_color_temperature: bool = False
    """Apply the color temperature to the light."""
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Center of the disk in world coordinates [m]."""
    radius: float = 0.5
    """Radius of the emitting disk [m]."""
    dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    """Surface emission normal in world coordinates."""
    range: float = 0.0
    """Maximum illumination distance [m]; zero means unbounded."""


@dataclass
class SphereLight:
    """Illuminate the scene from a spherical emitter."""

    enable: bool = True
    """Whether the sphere light contributes illumination."""
    castShadow: bool = False
    """Whether the light casts shadows."""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Linear RGB color multiplier."""
    intensity: float = 1.0
    """Radiance multiplier."""
    color_temperature: float = 6500.0
    """Color temperature [K]."""
    enable_color_temperature: bool = False
    """Apply the color temperature to the light."""
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Center of the sphere in world coordinates [m]."""
    radius: float = 0.5
    """Radius of the emitting sphere [m]; must be positive."""
    range: float = 0.0
    """Maximum illumination distance [m]; zero means unbounded."""

    def __post_init__(self) -> None:
        if float(self.radius) <= 0.0:
            raise ValueError("SphereLight radius must be positive")


SupportedLight = (DomeLight, PointLight, DirectionalLight, RectLight, DiskLight, SphereLight)


@dataclass(frozen=True, slots=True)
class ViewportCameraInfo:
    """Summary metadata for one camera discoverable in a Scene."""

    camera_path: str
    """Canonical scene-local camera path or declared camera name."""
    display_name: str
    """Short human-readable camera label."""


@dataclass(frozen=True, slots=True)
class ViewportCameraPose:
    """World-space pinhole camera snapshot resolved for one environment."""

    camera_path: str
    """Canonical scene-local camera path or declared camera name."""
    display_name: str
    """Short human-readable camera label."""
    position: tuple[float, float, float]
    """Camera eye position in world coordinates [m]."""
    target: tuple[float, float, float]
    """Look-at target position in world coordinates [m]."""
    up: tuple[float, float, float]
    """Camera up direction in world coordinates."""
    fov_y_degrees: float
    """Vertical field of view [deg]."""
    near: float
    """Near clipping distance [m]."""
    far: float
    """Far clipping distance [m]."""


def project_light_for_backend(light: Any) -> Any:
    """Lower scene light declarations into backend-supported light primitives."""
    if isinstance(light, SphereLight):
        return PointLight(
            enable=light.enable,
            castShadow=light.castShadow,
            color=light.color,
            intensity=light.intensity,
            color_temperature=light.color_temperature,
            enable_color_temperature=light.enable_color_temperature,
            pos=light.center,
            range=light.range,
        )
    return light


def project_lights_for_backend(lights: tuple[Any, ...] | list[Any]) -> list[Any]:
    """Project a sequence of scene lights for render backends, supplying a default dome light."""
    if not lights:
        return [DomeLight()]
    return [project_light_for_backend(light) for light in lights]


class GeoFlag(IntFlag):
    """Mark visible, colliding and rigid geometry in a render scene."""

    NONE = 0
    VISIBLE = 1
    COLLIDE = 2
    IS_RIGID = 4


@dataclass
class RenderGeometry:
    """Describe a triangulated mesh and the material used to draw it."""

    positions: Any = None
    """Mesh-local vertex coordinates [m] with shape [vertex, 3]."""
    indices: Any = None
    """Vertex indices with shape [triangle, 3]."""
    normals: Any = None
    """Optional vertex normals in mesh-local space."""
    uv: Any = None
    """Optional per-vertex UV coordinates with shape [vertex, 2]."""
    material_id: Any = 0
    """Index into the scene material list."""
    geo_flag: GeoFlag = GeoFlag.VISIBLE
    """Visibility and geometry classification flags."""


@dataclass
class RenderRigidBodyGeometry:
    """Instance scene meshes at rigid transforms."""

    geoms_id: Any = None
    """Indices into the scene geometry table."""
    transforms: Any = None
    """One pose per index: position [m] followed by XYZW quaternion."""


@dataclass
class RenderSoftBodyGeometry:
    """Describe one environment's indexed deformable geometry."""

    positions: Any = None
    """Mutable world-space vertices [m] with shape [vertex, 3]."""
    offset_positions: Any = None
    """Vertex offset table accepted by the native soft-geometry contract."""
    indices: Any = None
    """Triangle vertex indices with shape [triangle, 3]."""
    offset_indices: Any = None
    """Monotonic triangle offset table for material chunks."""
    uv: Any = None
    """Optional per-vertex texture coordinates with shape [vertex, 2]."""
    normals: Any = None
    """Optional per-vertex normals with shape [vertex, 3]."""
    offset_uv: Any = None
    """Optional UV offset table."""
    offset_normals: Any = None
    """Optional normal offset table."""
    copy_vertex_index: Any = None
    """Optional source-to-render vertex remapping."""
    material_ids: Any = None
    """One material index per triangle chunk."""


@dataclass
class RenderScene:
    """Provide the mesh, surface, light and camera arrays for native rendering."""

    materials: list[Any] = field(default_factory=list)
    """Materials indexed by geometry."""
    cameras_free: list[Any] = field(default_factory=list)
    """Free-view camera declarations."""
    cameras_sensor: list[Any] = field(default_factory=list)
    """Sensor declarations in native camera order."""
    cameras_trans: Any = None
    """Sensor parent poses [ENV, camera, 7], position [m] plus XYZW."""
    lights: list[Any] = field(default_factory=list)
    """Light declarations."""
    light_trans: Any = None
    """Light poses [ENV, light, 7], position [m] plus XYZW."""
    base_geoms: list[Any] = field(default_factory=list)
    """Mesh table shared by instances."""
    rigid_geoms: list[Any] = field(default_factory=list)
    """Rigid mesh indices and transforms for each native world."""
    rigid_transforms: Any = None
    """Mutable rigid pose buffer shared with the instance table."""
    soft_geoms: list[Any] = field(default_factory=list)
    """Mesh topology for deformable instances."""
    soft_positions: Any = None
    """Deformed vertex coordinates [m]."""
    soft_normals: Any = None
    """Deformed per-vertex unit normals."""
