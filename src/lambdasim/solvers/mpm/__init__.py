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

"""ACE explicit solid MPM-Lite and TLMPM-Lite cutting solver adapters for LambdaSim v0.7."""

from lambdasim.solvers.mpm.cutting_options import CuttingConfig, CuttingToolDeclaration
from lambdasim.solvers.mpm.cutting_solver import MPMCuttingSolver
from lambdasim.solvers.mpm.options import (
    MPMLiteConfig,
    SolidParticleSource,
    elastic_material,
    foam_material,
    nacc_material,
    sand_material,
    snow_material,
    von_mises_material,
)
from lambdasim.solvers.mpm.solver import MPMLiteSolver

__all__ = [
    "CuttingConfig",
    "CuttingToolDeclaration",
    "MPMCuttingSolver",
    "MPMLiteConfig",
    "MPMLiteSolver",
    "SolidParticleSource",
    "elastic_material",
    "foam_material",
    "nacc_material",
    "sand_material",
    "snow_material",
    "von_mises_material",
]
