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

"""Provide the v0.7 packed VeraFiber XPBD integration."""

from lambdasim.solvers.xpbd.compiler import constraint_template_signature
from lambdasim.solvers.xpbd.options import (
    RigidCollisionProxy,
    SyntheticBoxCollider,
    XPBDCloth,
    XPBDConfig,
    XPBDContact,
)
from lambdasim.solvers.xpbd.solver import XPBDSolver

__all__ = [
    "RigidCollisionProxy",
    "SyntheticBoxCollider",
    "XPBDCloth",
    "XPBDConfig",
    "XPBDContact",
    "XPBDSolver",
    "constraint_template_signature",
]
