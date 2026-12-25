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

"""Normalize URDF GeoDomain materials and XformNode metadata to USD conventions."""

from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real

import ektro as ek

from lambdasim.assets.usd.material_schema import material_description_from_sdr

__all__ = [
    "convert_urdf_material_to_usd_preview_surface",
    "convert_urdf_xform_to_usd",
]

_URDF_KIND_TO_USD_TYPE: dict[str, str] = {
    "link": "Xform",
    "visual": "Mesh",
    "collision": "Mesh",
}


def _validate_rgba(value: object) -> tuple[float, float, float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError("URDF material 'rgba' must contain four components")
    components: list[float] = []
    for index, component in enumerate(value):
        if isinstance(component, bool) or not isinstance(component, Real):
            raise ValueError(f"URDF material 'rgba' component {index} must be a finite numeric value")
        component_value = float(component)
        if not math.isfinite(component_value) or not 0.0 <= component_value <= 1.0:
            raise ValueError(f"URDF material 'rgba' component {index} must be finite and in [0, 1]")
        components.append(component_value)
    return components[0], components[1], components[2], components[3]


def _overlay_urdf_material(
    default_description: ek.MaterialDescription,
    source: ek.MaterialDescription,
) -> ek.MaterialDescription:
    if not isinstance(source, ek.MaterialDescription):
        raise TypeError("source must be an ektro.MaterialDescription")
    if source.model_id != "urdf_visual_material":
        raise ValueError(f"expected an URDF visual material, got {source.model_id!r}")

    source_rgba = source.get_parameter("rgba")
    if source_rgba is None:
        raise ValueError("URDF material is missing the 'rgba' parameter")
    rgba = _validate_rgba(source_rgba.value)

    result = deepcopy(default_description)
    diffuse = result.get_parameter("diffuseColor")
    opacity = result.get_parameter("opacity")
    if diffuse is None or opacity is None:
        raise RuntimeError("UsdPreviewSurface SDK definition is missing required inputs")

    result.set_parameter(
        "diffuseColor",
        type_name=diffuse.type_name,
        value=rgba[:3],
        default_value=diffuse.default_value,
        authored=True,
        metadata={**diffuse.metadata, "source_parameter": "color@rgba[0:3]"},
    )
    result.set_parameter(
        "opacity",
        type_name=opacity.type_name,
        value=rgba[3],
        default_value=opacity.default_value,
        authored=True,
        metadata={**opacity.metadata, "source_parameter": "color@rgba[3]"},
    )

    result.provenance.update(source.provenance)
    result.provenance.update(
        {
            "source_format": "urdf",
            "source_material_model": "urdf_visual_material",
            "normalization_target": "UsdPreviewSurface",
        }
    )
    result.metadata.update(source.metadata)
    result.metadata["urdf_rgba"] = rgba
    return result


def convert_urdf_material_to_usd_preview_surface(
    geo_domain: ek.GeoDomain,
) -> ek.GeoDomain:
    """Convert URDF visual materials in place to UsdPreviewSurface MaterialDescriptions."""
    if not isinstance(geo_domain, ek.GeoDomain):
        raise TypeError("geo_domain must be an ektro.GeoDomain")

    sources = geo_domain.materials()
    default_description = material_description_from_sdr("UsdPreviewSurface")
    for material_id, source in enumerate(sources):
        if source.model_id == "UsdPreviewSurface":
            continue
        if source.model_id != "urdf_visual_material":
            raise ValueError(f"unsupported URDF material model: {source.model_id!r}")
        geo_domain.set_material(
            material_id,
            _overlay_urdf_material(default_description, source),
        )
    return geo_domain


def convert_urdf_xform_to_usd(
    geo_domain: ek.GeoDomain,
) -> ek.GeoDomain:
    """Populate USD node type metadata on URDF XformNodes in place."""
    if not isinstance(geo_domain, ek.GeoDomain):
        raise TypeError("geo_domain must be an ektro.GeoDomain")
    if geo_domain.source_format != "urdf":
        raise ValueError(
            f"convert_urdf_xform_to_usd expects source_format='urdf', got {geo_domain.source_format!r}",
        )

    for node_id, node in enumerate(geo_domain.xform_nodes):
        metadata = node.metadata
        if "urdf_kind" not in metadata:
            raise ValueError(f"URDF XformNode metadata is missing 'urdf_kind': node_id={node_id}")
        urdf_kind = metadata["urdf_kind"]
        if urdf_kind not in _URDF_KIND_TO_USD_TYPE:
            raise ValueError(f"unsupported URDF XformNode kind: node_id={node_id}, urdf_kind={urdf_kind!r}")
        usd_type_name = _URDF_KIND_TO_USD_TYPE[urdf_kind]
        existing_type_name = metadata.get("usd_type_name")
        if existing_type_name is not None and existing_type_name != usd_type_name:
            raise ValueError(
                f"conflicting USD type metadata for URDF XformNode: node_id={node_id}, "
                f"expected={usd_type_name!r}, actual={existing_type_name!r}",
            )
        metadata["usd_type_name"] = usd_type_name
        if "usd_applied_schemas" not in metadata:
            metadata["usd_applied_schemas"] = []
    return geo_domain
