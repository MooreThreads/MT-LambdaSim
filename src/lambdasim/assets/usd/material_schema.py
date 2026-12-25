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

"""Build Ektro material descriptions from USD Sdr shader schemas."""

from __future__ import annotations

import ektro as ek
from pxr import Sdr

__all__ = ["material_description_from_sdr"]


def material_description_from_sdr(
    model_id: str,
) -> ek.MaterialDescription:
    """Read one USD shader definition and construct a default material description."""
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("model_id must be a non-empty string")

    node = Sdr.Registry().GetShaderNodeByIdentifier(model_id)
    if node is None:
        raise ValueError(f"USD shader schema is unavailable: {model_id!r}")

    parameters: dict[str, ek.MaterialParameter] = {}
    for raw_name in node.GetShaderInputNames():
        name = str(raw_name)
        shader_input = node.GetShaderInput(name)
        default_value = _normalize_sdr_value(shader_input.GetDefaultValue())
        metadata: dict[str, object] = {}
        options = shader_input.GetOptions()
        if options:
            allowed_tokens = tuple(
                str(option[0])
                for option in options
                if isinstance(option, (tuple, list)) and option
            )
            if allowed_tokens:
                metadata["usd_allowed_tokens"] = allowed_tokens
        parameters[name] = ek.MaterialParameter(
            name=name,
            type_name=str(shader_input.GetTypeAsSdfType().GetSdfType()) or "unknown",
            value=default_value,
            default_value=default_value,
            authored=False,
            metadata=metadata,
        )

    return ek.MaterialDescription(
        kind="surface_shader",
        model_id=model_id,
        parameters=parameters,
    )


def _normalize_sdr_value(
    value: object,
) -> object:
    """Convert a PXR shader default value into a Python value accepted by Ektro."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    resolved_path = getattr(value, "resolvedPath", None)
    authored_path = getattr(value, "path", None)
    if resolved_path is not None or authored_path is not None:
        return str(resolved_path or authored_path or "")

    if isinstance(value, (tuple, list)):
        return tuple(_normalize_sdr_value(item) for item in value)

    try:
        return tuple(_normalize_sdr_value(item) for item in value)
    except TypeError as exc:
        raise TypeError(
            f"unsupported material schema value type {type(value).__name__}",
        ) from exc
