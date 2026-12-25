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

"""Provide the solver protocol and concrete simulation engines."""

from lambdasim.core.types import SolverFieldSpec
from lambdasim.solvers.dfsph.options import DFSPHConfig, FluidParticleSource
from lambdasim.solvers.dfsph.solver import DFSPHSolver
from lambdasim.solvers.ipc import (
    IPCCollisionProxy,
    IPCConfig,
    IPCContact,
    IPCNativeOptions,
    IPCSolver,
    IPCTriangleFEM,
)
from lambdasim.solvers.mpm import (
    CuttingConfig,
    CuttingToolDeclaration,
    MPMCuttingSolver,
    MPMLiteConfig,
    MPMLiteSolver,
    SolidParticleSource,
    elastic_material,
    foam_material,
    nacc_material,
    sand_material,
    snow_material,
    von_mises_material,
)
from lambdasim.solvers.mujoco.solver import MujocoEktroSolver
from lambdasim.solvers.protocol import BaseSolver, Solver
from lambdasim.solvers.xpbd import (
    RigidCollisionProxy,
    SyntheticBoxCollider,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
    XPBDSolver,
    constraint_template_signature,
)

__all__ = [
    "BaseSolver",
    "CuttingConfig",
    "CuttingToolDeclaration",
    "DFSPHConfig",
    "DFSPHSolver",
    "FluidParticleSource",
    "IPCCollisionProxy",
    "IPCConfig",
    "IPCContact",
    "IPCNativeOptions",
    "IPCSolver",
    "IPCTriangleFEM",
    "MPMCuttingSolver",
    "MPMLiteConfig",
    "MPMLiteSolver",
    "MujocoEktroSolver",
    "RigidCollisionProxy",
    "SolidParticleSource",
    "Solver",
    "SolverFieldSpec",
    "SyntheticBoxCollider",
    "XPBDCloth",
    "XPBDConfig",
    "XPBDContact",
    "XPBDSolver",
    "constraint_template_signature",
    "elastic_material",
    "foam_material",
    "nacc_material",
    "sand_material",
    "snow_material",
    "von_mises_material",
]
