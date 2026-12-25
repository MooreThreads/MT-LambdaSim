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

"""3D Gaussian Splatting (3DGS) SOA containers and PLY loaders."""

from lambdasim.gaussian.data import (
    CoordinateConvention,
    GAUSSIAN_COLUMNS,
    GaussianDisplayConfig,
    GaussianDisplayMode,
    GaussianSplatBuffer,
    GaussianSplatData,
    ParticleEditView,
    compute_gaussian_aabbs,
    coordinate_convention_mat44,
    sh_rest_count_for_degree,
)
from lambdasim.gaussian.ply_io import is_gaussian_ply, load_ply

__all__ = [
    "CoordinateConvention",
    "GAUSSIAN_COLUMNS",
    "GaussianDisplayConfig",
    "GaussianDisplayMode",
    "GaussianSplatBuffer",
    "GaussianSplatData",
    "ParticleEditView",
    "compute_gaussian_aabbs",
    "coordinate_convention_mat44",
    "is_gaussian_ply",
    "load_ply",
    "sh_rest_count_for_degree",
]
