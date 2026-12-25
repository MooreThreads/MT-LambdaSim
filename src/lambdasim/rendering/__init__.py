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

"""Build visual templates and capture cameras from scene state via pluggable backends."""

from lambdasim.rendering.backend import (
    EktroRenderBackend,
    LambdaRenderBackend,
    RenderBackend,
    create_render_backend,
    list_render_backends,
    register_render_backend,
)
from lambdasim.rendering.config import RenderConfig
from lambdasim.rendering.continuum import (
    SECONDARY_BUBBLE,
    SECONDARY_FOAM_CARRIER,
    SECONDARY_SPRAY,
    SECONDARY_WET_FOAM,
    FoamSurfaceLayer,
    SecondaryDisplay,
    SecondaryParticleLayer,
)
from lambdasim.rendering.foam import FoamMaterial
from lambdasim.rendering.interactive import InteractiveRenderSync
from lambdasim.rendering.render import LambdaRender
from lambdasim.rendering.source import CameraSpec, HeadlessSensorSet, RenderSource, UVConventionSpec
from lambdasim.rendering.types import (
    Camera,
    DirectionalLight,
    DiskLight,
    DomeLight,
    GeoFlag,
    PBRMaterial,
    PointLight,
    RectLight,
    RenderGeometry,
    RenderRigidBodyGeometry,
    RenderScene,
    RenderSoftBodyGeometry,
    SphereLight,
    SupportedLight,
    ViewportCameraInfo,
    ViewportCameraPose,
)

__all__ = [
    "SECONDARY_BUBBLE",
    "SECONDARY_FOAM_CARRIER",
    "SECONDARY_SPRAY",
    "SECONDARY_WET_FOAM",
    "Camera",
    "CameraSpec",
    "DirectionalLight",
    "DiskLight",
    "DomeLight",
    "EktroRenderBackend",
    "FoamMaterial",
    "FoamSurfaceLayer",
    "GeoFlag",
    "HeadlessSensorSet",
    "InteractiveRenderSync",
    "LambdaRender",
    "LambdaRenderBackend",
    "PBRMaterial",
    "PointLight",
    "RectLight",
    "RenderBackend",
    "RenderConfig",
    "RenderGeometry",
    "RenderRigidBodyGeometry",
    "RenderScene",
    "RenderSoftBodyGeometry",
    "RenderSource",
    "SecondaryDisplay",
    "SecondaryParticleLayer",
    "SphereLight",
    "SupportedLight",
    "UVConventionSpec",
    "ViewportCameraInfo",
    "ViewportCameraPose",
    "create_render_backend",
    "list_render_backends",
    "register_render_backend",
]
