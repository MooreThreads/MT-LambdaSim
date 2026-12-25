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

"""Read USD stage data and translate its physics, purpose and material attributes."""

from lambdasim.assets.usd.material_projection import (
    ColorSpace,
    MaterialTextureProjection,
    WrapMode,
    material_parameter_is_connected,
    material_parameter_value,
    resolve_material_texture,
)
from lambdasim.assets.usd.material_schema import material_description_from_sdr
from lambdasim.assets.usd.purpose import (
    USD_DISPLAY_PURPOSES,
    effective_view_purposes,
    normalize_display_purposes,
)

__all__ = [
    "USD_DISPLAY_PURPOSES",
    "ColorSpace",
    "MaterialTextureProjection",
    "WrapMode",
    "effective_view_purposes",
    "material_description_from_sdr",
    "material_parameter_is_connected",
    "material_parameter_value",
    "normalize_display_purposes",
    "resolve_material_texture",
]
