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

"""Build simulation scenes, query entity state, and capture camera observations."""

from lambdasim import components, gaussian, kinematics, navigation, procedural_content, robotics
from lambdasim.assets.continuum import (
    BoxSampling,
    CylinderSampling,
    HeapSampling,
    RigidBoundaryMeshBinding,
    SphereSampling,
    VolumeSampling,
)
from lambdasim.assets.registry import resolve_asset_path
from lambdasim.components import component
from lambdasim.core.sampler import SceneSampler
from lambdasim.core.selection import AssetFilter
from lambdasim.core.simdata import FieldView, SimData
from lambdasim.entities.base import Entity, VisualizationSetting
from lambdasim.entities.deformable import SoftEntity
from lambdasim.entities.particle import FluidEntity, ParticleEntity
from lambdasim.entities.rigid import RigidEntity
from lambdasim.profiling import (
    PhaseStats,
    ProfilingConfig,
    StepProfiler,
    profile_phase,
    profiling_session,
    record_phase,
)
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
from lambdasim.rendering.source import CameraSpec, HeadlessSensorSet, UVConventionSpec
from lambdasim.rendering.types import (
    Camera,
    DirectionalLight,
    DiskLight,
    DomeLight,
    PBRMaterial,
    PointLight,
    RectLight,
    SphereLight,
    ViewportCameraInfo,
    ViewportCameraPose,
)
from lambdasim.scene.material_asset import MaterialAsset
from lambdasim.scene.observation import ObservationRequest
from lambdasim.scene.plan import SceneReady
from lambdasim.scene.scene import Scene
from lambdasim.solvers import (
    BaseSolver,
    CuttingConfig,
    CuttingToolDeclaration,
    DFSPHConfig,
    DFSPHSolver,
    FluidParticleSource,
    IPCCollisionProxy,
    IPCConfig,
    IPCContact,
    IPCNativeOptions,
    IPCSolver,
    IPCTriangleFEM,
    MPMCuttingSolver,
    MPMLiteConfig,
    MPMLiteSolver,
    MujocoEktroSolver,
    RigidCollisionProxy,
    SolidParticleSource,
    Solver,
    SyntheticBoxCollider,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
    elastic_material,
    foam_material,
    nacc_material,
    sand_material,
    snow_material,
    von_mises_material,
)
from lambdasim.solvers.mujoco.options import MujocoBuildConfig, MujocoPhysicsOptions
from lambdasim.solvers.mujoco.solver import SolverMuJoCo
from lambdasim.utils.video import FrameSchedule, VideoSink

__all__ = [
    "SECONDARY_BUBBLE",
    "SECONDARY_FOAM_CARRIER",
    "SECONDARY_SPRAY",
    "SECONDARY_WET_FOAM",
    "AssetFilter",
    "BaseSolver",
    "BoxSampling",
    "Camera",
    "CameraSpec",
    "CuttingConfig",
    "CuttingToolDeclaration",
    "CylinderSampling",
    "DFSPHConfig",
    "DFSPHSolver",
    "DirectionalLight",
    "DiskLight",
    "DomeLight",
    "EktroRenderBackend",
    "Entity",
    "FieldView",
    "FluidEntity",
    "FluidParticleSource",
    "FoamMaterial",
    "FoamSurfaceLayer",
    "FrameSchedule",
    "HeadlessSensorSet",
    "HeapSampling",
    "IPCCollisionProxy",
    "IPCConfig",
    "IPCContact",
    "IPCNativeOptions",
    "IPCSolver",
    "IPCTriangleFEM",
    "InteractiveRenderSync",
    "LambdaRender",
    "LambdaRenderBackend",
    "MPMCuttingSolver",
    "MPMLiteConfig",
    "MPMLiteSolver",
    "MaterialAsset",
    "MujocoBuildConfig",
    "MujocoEktroSolver",
    "MujocoPhysicsOptions",
    "ObservationRequest",
    "PBRMaterial",
    "ParticleEntity",
    "PhaseStats",
    "PointLight",
    "ProfilingConfig",
    "RectLight",
    "RenderBackend",
    "RenderConfig",
    "RigidBoundaryMeshBinding",
    "RigidCollisionProxy",
    "RigidEntity",
    "Scene",
    "SceneReady",
    "SceneSampler",
    "SecondaryDisplay",
    "SecondaryParticleLayer",
    "SimData",
    "SoftEntity",
    "SolidParticleSource",
    "Solver",
    "SolverMuJoCo",
    "SphereLight",
    "SphereSampling",
    "StepProfiler",
    "SyntheticBoxCollider",
    "UVConventionSpec",
    "VideoSink",
    "ViewportCameraInfo",
    "ViewportCameraPose",
    "VisualizationSetting",
    "VolumeSampling",
    "XPBDCloth",
    "XPBDConfig",
    "XPBDContact",
    "XPBDSolver",
    "component",
    "components",
    "create_render_backend",
    "elastic_material",
    "foam_material",
    "gaussian",
    "kinematics",
    "list_render_backends",
    "nacc_material",
    "navigation",
    "procedural_content",
    "profile_phase",
    "profiling_session",
    "record_phase",
    "register_render_backend",
    "resolve_asset_path",
    "robotics",
    "sand_material",
    "snow_material",
    "von_mises_material",
]
