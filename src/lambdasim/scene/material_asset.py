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

"""Scene-owned editable material assets backed by Ektro MaterialDescription."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from math import isfinite
from numbers import Real
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

import ektro as ek
from pxr import Sdr

from lambdasim.assets.usd.material_projection import resolve_material_texture
from lambdasim.assets.usd.material_schema import material_description_from_sdr

if TYPE_CHECKING:
    from lambdasim.entities.base import Entity
    from lambdasim.scene.scene import Scene

__all__ = [
    "MaterialAsset",
    "MaterialAssetChanged",
    "clone_material_description",
]

MaterialAssetChanged = Callable[["MaterialAsset"], None]


def _texture_shader_node(
    node_id: str,
    model_id: str,
    **values: object,
) -> ek.MaterialNode:
    """Build a shader node from the USD Sdr schema including declared output ports."""
    description = material_description_from_sdr(model_id)
    schema = Sdr.Registry().GetShaderNodeByIdentifier(model_id)
    for name, value in values.items():
        parameter = description.parameters[name]
        description.set_parameter(
            name,
            type_name=parameter.type_name,
            value=value,
            default_value=parameter.default_value,
        )
    outputs = {
        str(name): ek.MaterialPort(
            str(name),
            str(schema.GetShaderOutput(name).GetTypeAsSdfType().GetSdfType()),
        )
        for name in schema.GetShaderOutputNames()
    }
    return ek.MaterialNode(
        node_id,
        model_id,
        parameters=description.parameters,
        outputs=outputs,
    )


def _texture_scale(
    value: object,
) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("uv_scale must contain two finite real numbers")
    if any(isinstance(item, bool) or not isinstance(item, Real) for item in value):
        raise TypeError("uv_scale must contain two finite real numbers")
    if not all(isfinite(float(item)) for item in value):
        raise ValueError("uv_scale must contain two finite real numbers")
    return float(value[0]), float(value[1])


def clone_material_description(
    description: ek.MaterialDescription,
) -> ek.MaterialDescription:
    """Deep-copy an Ektro MaterialDescription without sharing mutable state."""
    if not isinstance(description, ek.MaterialDescription):
        raise TypeError("description must be an ektro.MaterialDescription")

    parameter_clones: dict[int, ek.MaterialParameter] = {}

    def clone_parameter(
        parameter: ek.MaterialParameter,
    ) -> ek.MaterialParameter:
        cached = parameter_clones.get(id(parameter))
        if cached is not None:
            return cached
        cloned = ek.MaterialParameter(
            name=parameter.name,
            type_name=parameter.type_name,
            value=deepcopy(parameter.value),
            metadata=deepcopy(parameter.metadata),
            default_value=deepcopy(parameter.default_value),
            authored=parameter.authored,
        )
        parameter_clones[id(parameter)] = cloned
        return cloned

    def clone_node(
        node: ek.MaterialNode,
    ) -> ek.MaterialNode:
        return ek.MaterialNode(
            node_id=node.node_id,
            model_id=node.model_id,
            parameters={
                name: clone_parameter(parameter)
                for name, parameter in node.parameters.items()
            },
            outputs={
                name: ek.MaterialPort(
                    name=port.name,
                    type_name=port.type_name,
                    metadata=deepcopy(port.metadata),
                )
                for name, port in node.outputs.items()
            },
            metadata=deepcopy(node.metadata),
        )

    return ek.MaterialDescription(
        kind=description.kind,
        model_id=description.model_id,
        parameters={
            name: clone_parameter(parameter)
            for name, parameter in description.parameters.items()
        },
        provenance=deepcopy(description.provenance),
        metadata=deepcopy(description.metadata),
        nodes={
            node_id: clone_node(node)
            for node_id, node in description.nodes.items()
        },
        connections=tuple(
            ek.MaterialConnection(
                source_node_id=connection.source_node_id,
                source_output=connection.source_output,
                target_node_id=connection.target_node_id,
                target_input=connection.target_input,
                metadata=deepcopy(connection.metadata),
            )
            for connection in description.connections
        ),
        terminals={
            name: ek.MaterialTerminal(
                name=terminal.name,
                source_node_id=terminal.source_node_id,
                source_output=terminal.source_output,
                metadata=deepcopy(terminal.metadata),
            )
            for name, terminal in description.terminals.items()
        },
    )


class MaterialAsset:
    """Stable handle for reading and editing one material description within a Scene."""

    def __init__(
        self,
        domain: ek.GeoDomain,
        material_id: int,
        *,
        owner: Scene | None = None,
    ) -> None:
        """Bind a material handle to a source ``GeoDomain`` slot and optional owning ``Scene``."""
        if not isinstance(domain, ek.GeoDomain):
            raise TypeError("domain must be an ektro.GeoDomain")
        if isinstance(material_id, bool) or not isinstance(material_id, int):
            raise TypeError("material_id must be an integer")
        description = domain.get_material(material_id)
        self._domain = domain
        self._material_id = material_id
        self._description = description
        self._owner = owner
        self._bindings: list[tuple[ek.GeoDomain, int]] = [(domain, material_id)]
        self._usages: tuple[tuple[Entity, int, str | None], ...] = ()
        self._callbacks: list[MaterialAssetChanged] = []

    @property
    def domain(self) -> ek.GeoDomain:
        """Return the primary GeoDomain storing this material description."""
        return self._domain

    @property
    def material_id(self) -> int:
        """Return the local material index inside ``self.domain``."""
        return self._material_id

    @property
    def description(self) -> ek.MaterialDescription:
        """Return the live Ektro MaterialDescription referenced by this asset."""
        return self._description

    @property
    def name(self) -> str:
        """Return the display name of this material asset."""
        description = self._description
        explicit_name = description.metadata.get("lambda_asset_name")
        if isinstance(explicit_name, str) and explicit_name.strip():
            return explicit_name
        material_path = description.provenance.get("material_path")
        if isinstance(material_path, str) and material_path.strip():
            return PurePosixPath(material_path).name or material_path
        metadata_name = description.metadata.get("name")
        if isinstance(metadata_name, str) and metadata_name.strip():
            return metadata_name
        return f"{description.model_id}_{self._material_id}"

    @property
    def model_id(self) -> str:
        """Return the underlying shader model identifier."""
        return self._description.model_id

    @property
    def bindings(self) -> tuple[tuple[ek.GeoDomain, int], ...]:
        """Return all ``(GeoDomain, material_id)`` slots referencing this description."""
        return tuple(self._bindings)

    @property
    def usage_count(self) -> int:
        """Return the number of entity GeoViews currently bound to this material."""
        return len(self._usages)

    @property
    def usage_paths(self) -> tuple[str, ...]:
        """Return human-readable entity/view/subset paths referencing this material."""
        return tuple(
            self._usage_path(entity, view_id, subset_name)
            for entity, view_id, subset_name in self._usages
        )

    def rename(
        self,
        name: str,
    ) -> None:
        """Rename this material asset while enforcing scene-wide uniqueness."""
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        if not name.strip():
            raise ValueError("name must not be empty or whitespace")
        if self._owner is not None:
            self._owner._validate_material_asset_name(self, name)
        if self.name == name:
            return
        if self._owner is not None:
            self._owner._ensure_writable_material(self)
        self._description.metadata["lambda_asset_name"] = name
        self._notify()

    def get_parameter(
        self,
        name: str,
    ) -> object:
        """Return the current authored value or schema default of one surface parameter."""
        if not isinstance(name, str) or not name:
            raise ValueError("parameter name must be a non-empty string")
        parameter = self._description.get_parameter(name)
        if parameter is None:
            raise KeyError(f"unknown material parameter: {name!r}")
        if parameter.value is not None:
            return deepcopy(parameter.value)
        return deepcopy(parameter.default_value)

    def set_parameter(
        self,
        name: str,
        *,
        type_name: str | None = None,
        value: object,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Update one surface parameter value and notify subscribers."""
        if not isinstance(name, str) or not name:
            raise ValueError("parameter name must be a non-empty string")
        existing = self._description.get_parameter(name)
        resolved_type_name = type_name
        if resolved_type_name is None:
            if existing is None:
                raise ValueError(
                    f"type_name is required when creating new material parameter {name!r}",
                )
            resolved_type_name = existing.type_name
        parameter = ek.MaterialParameter(
            name=name,
            type_name=resolved_type_name,
            value=value,
            metadata=(
                existing.metadata
                if metadata is None and existing is not None
                else ({} if metadata is None else metadata)
            ),
            default_value=None if existing is None else existing.default_value,
            authored=True,
        )
        if existing == parameter:
            return
        if self._owner is not None:
            self._owner._ensure_writable_material(self)
        description = self._description
        description.set_parameter(
            parameter.name,
            type_name=parameter.type_name,
            value=parameter.value,
            default_value=parameter.default_value,
            authored=parameter.authored,
            metadata=parameter.metadata,
        )
        self._sync_surface_node_parameter(parameter.name)
        self._notify()

    def set_texture(
        self,
        name: str,
        *,
        path: str,
        color_space: Literal["srgb", "linear"] | None = None,
        uv_primvar: str = "st",
        uv_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """Connect a local texture graph to an existing color3f or float surface input."""
        if not isinstance(name, str) or not name:
            raise ValueError("texture input name must be a non-empty string")
        description = self._description
        parameter = description.get_parameter(name)
        if parameter is None:
            raise ValueError(f"unknown material input: {name!r}")
        if parameter.type_name not in {"color3f", "float"}:
            raise TypeError(f"texture input {name!r} must have type color3f or float")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("texture path must be a non-empty local file path")
        texture_path = Path(path).expanduser().resolve(strict=True)
        if not texture_path.is_file():
            raise ValueError(f"texture path is not a file: {texture_path}")
        if color_space is None:
            color_space = "srgb" if parameter.type_name == "color3f" else "linear"
        if color_space not in {"srgb", "linear"}:
            raise ValueError("color_space must be srgb or linear")
        if not isinstance(uv_primvar, str) or not uv_primvar.strip():
            raise ValueError("uv_primvar must be a non-empty string")
        scale = _texture_scale(uv_scale)
        output = "rgb" if parameter.type_name == "color3f" else "r"
        projection = resolve_material_texture(description, name)
        transform = ((scale[0], 0.0, 0.0), (0.0, scale[1], 0.0))
        if projection is not None and (
            projection.path == str(texture_path)
            and projection.color_space == color_space
            and projection.uv_primvar == uv_primvar
            and projection.uv_transform == transform
            and projection.wrap_s == projection.wrap_t == "repeat"
            and projection.channel == (None if output == "rgb" else 0)
        ):
            return

        if self._owner is not None:
            self._owner._ensure_writable_material(self)
        description = self._description
        parameter = description.get_parameter(name)
        assert parameter is not None

        nodes = dict(description.nodes)
        terminals = dict(description.terminals)
        surface = description.get_terminal("surface")
        if surface is None:
            surface_id = "surface"
            while surface_id in nodes:
                surface_id += "_"
            surface_node = _texture_shader_node(surface_id, description.model_id)
            terminals["surface"] = ek.MaterialTerminal("surface", surface_id, "surface")
        else:
            surface_id = surface.source_node_id
            surface_node = nodes[surface_id]

        prefix = f"texture_{name}"
        while any(f"{prefix}_{part}" in nodes for part in ("uv", "transform", "sample")):
            prefix += "_"
        reader_id = f"{prefix}_uv"
        transform_id = f"{prefix}_transform"
        texture_id = f"{prefix}_sample"
        nodes[reader_id] = _texture_shader_node(
            reader_id,
            "UsdPrimvarReader_float2",
            varname=uv_primvar,
        )
        nodes[transform_id] = _texture_shader_node(
            transform_id,
            "UsdTransform2d",
            scale=scale,
            **{"in": None},
        )
        nodes[texture_id] = _texture_shader_node(
            texture_id,
            "UsdUVTexture",
            file=str(texture_path),
            st=None,
            sourceColorSpace=color_space,
            wrapS="repeat",
            wrapT="repeat",
        )
        parameters = dict(description.parameters)
        parameters[name] = replace(
            parameter,
            value=None,
            authored=True,
            default_value=(
                parameter.default_value
                if parameter.default_value is not None
                else parameter.value
            ),
        )
        nodes[surface_id] = replace(surface_node, parameters=parameters)
        connections = tuple(
            edge
            for edge in description.connections
            if (edge.target_node_id, edge.target_input) != (surface_id, name)
        ) + (
            ek.MaterialConnection(reader_id, "result", transform_id, "in"),
            ek.MaterialConnection(transform_id, "result", texture_id, "st"),
            ek.MaterialConnection(texture_id, output, surface_id, name),
        )
        candidate = ek.MaterialDescription(
            description.kind,
            description.model_id,
            parameters=parameters,
            nodes=nodes,
            connections=connections,
            terminals=terminals,
        )
        description.parameters = candidate.parameters
        description.nodes = candidate.nodes
        description.connections = candidate.connections
        description.terminals = candidate.terminals
        self._notify()

    def subscribe(
        self,
        callback: MaterialAssetChanged,
    ) -> None:
        """Register a listener invoked after any parameter, texture, or name edit."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(
        self,
        callback: MaterialAssetChanged,
    ) -> None:
        """Remove a previously registered change listener."""
        try:
            self._callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def _register_binding(
        self,
        domain: ek.GeoDomain,
        material_id: int,
    ) -> None:
        if not isinstance(domain, ek.GeoDomain):
            raise TypeError("domain must be an ektro.GeoDomain")
        if isinstance(material_id, bool) or not isinstance(material_id, int):
            raise TypeError("material_id must be an integer")
        if domain.get_material(material_id) is not self._description:
            raise ValueError("material binding must reference this asset description")
        binding = (domain, material_id)
        if binding not in self._bindings:
            self._bindings.append(binding)

    def _replace_source_description(
        self,
        domain: ek.GeoDomain,
        material_id: int,
        description: ek.MaterialDescription,
    ) -> None:
        if not isinstance(description, ek.MaterialDescription):
            raise TypeError("description must be an ektro.MaterialDescription")
        self._domain = domain
        self._material_id = material_id
        self._description = description
        self._bindings = [(domain, material_id)]

    def _set_usages(
        self,
        usages: tuple[tuple[Entity, int, str | None], ...],
    ) -> None:
        from lambdasim.entities.base import Entity

        if not isinstance(usages, tuple):
            raise TypeError("usages must be a tuple")
        for entity, view_id, subset_name in usages:
            if not isinstance(entity, Entity):
                raise TypeError("usage entity must be an Entity")
            if isinstance(view_id, bool) or not isinstance(view_id, int):
                raise TypeError("usage view_id must be an integer")
            domain = entity.geo_domain
            if view_id < 0 or view_id >= domain.num_geo_views():
                raise IndexError(f"usage view_id out of range: {view_id}")
            if subset_name is not None:
                if not isinstance(subset_name, str) or not subset_name:
                    raise ValueError("usage subset_name must be a non-empty string or None")
                view = domain.get_view(view_id)
                if not any(subset.name == subset_name for subset in view.material_subsets):
                    raise KeyError(
                        f"unknown usage material subset {subset_name!r} on view {view_id}",
                    )
        self._usages = usages

    def _sync_surface_node_parameter(
        self,
        name: str,
    ) -> None:
        description = self._description
        terminal = description.get_terminal("surface")
        if terminal is None:
            return
        surface_node = description.get_node(terminal.source_node_id)
        if surface_node is None:
            raise RuntimeError("surface terminal references a missing material node")
        surface_node.parameters[name] = description.parameters[name]

    def _notify(self) -> None:
        for callback in tuple(self._callbacks):
            callback(self)

    @staticmethod
    def _usage_path(
        entity: Entity,
        view_id: int,
        subset_name: str | None = None,
    ) -> str:
        view = entity.geo_domain.get_view(view_id)
        view_path = str(view.path).strip("/")
        base = entity.name if not view_path else f"{entity.name}/{view_path}"
        if subset_name is None:
            return base
        return f"{base}/{subset_name}"
