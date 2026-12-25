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

"""Read embedded high-resolution softbody bindings from GeoDomain metadata."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import ektro as ek

from lambdasim.assets.registry import Asset
from lambdasim.assets.rigid.reader import record_value


@dataclass(frozen=True, slots=True)
class SoftRenderBinding:
    """Describe one affine high-render-mesh binding in a solver-ready device layout."""

    path: str
    """USD path identifying this soft render binding prim."""
    method: str
    """Binding method recorded on the prim."""
    version: int
    """Binding schema version."""
    entity_path: str
    """Scene entity path that owns the bound soft body."""
    simulation_mesh_path: str
    """USD path of the low-resolution simulation mesh."""
    render_mesh_paths: tuple[str, ...]
    """Ordered USD paths of the high-resolution render meshes."""
    high_mesh_vertex_offsets: tuple[int, ...]
    """Prefix offsets into the packed high-vertex array per render mesh."""
    high_point_count: int
    """Total number of high-resolution render vertices."""
    low_point_count: int
    """Number of low-resolution simulation vertices."""
    low_triangle_count: int
    """Number of low-resolution simulation triangles."""
    high_triangle_count: int
    """Number of high-resolution render triangles."""
    bind_triangle_vertices: ek.EkArray
    """Packed low-mesh triangle vertex indices."""
    bind_weights: ek.EkArray
    """Packed affine binding weights per triangle vertex."""
    bind_triangle_ids: ek.EkArray
    """Low-mesh triangle ids associated with each binding entry."""
    local_offsets: ek.EkArray
    """High-vertex offsets relative to the affine bind frame [m]."""
    low_triangle_vertices: ek.EkArray
    """Packed low-mesh vertex positions used for binding."""
    rest_basis_inverse: ek.EkArray
    """Inverse rest affine basis per low-mesh triangle."""
    high_triangle_vertices: ek.EkArray
    """Packed high-mesh vertex positions used for binding."""
    rest_high_normals: ek.EkArray
    """Rest high-mesh vertex normals."""


@dataclass(frozen=True, slots=True)
class SoftRenderBindingLocation:
    """Identify the binding prim and its ordered high-mesh targets."""

    path: str
    """USD path of the binding prim location."""
    high_mesh_paths: tuple[str, ...]
    """Ordered USD paths of the high-resolution render meshes."""


def find_soft_render_binding(
    asset: Asset,
    *,
    simulation_mesh_path: str,
) -> SoftRenderBindingLocation | None:
    """Return the unique binding for ``simulation_mesh_path`` or fail on ambiguity."""

    domain = asset.geo_domain
    if domain is None:
        return None
    metadata = getattr(domain, "metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    physics = metadata.get("usd_physics")
    if not isinstance(physics, Mapping):
        return None
    prims = physics.get("prims")
    if not isinstance(prims, Mapping):
        return None

    matches: list[SoftRenderBindingLocation] = []
    for path, record in prims.items():
        if not isinstance(record, Mapping):
            continue
        low_targets = _relationship_targets(record, "lowResMesh")
        high_targets = _relationship_targets(record, "highResMeshes")
        if low_targets == (simulation_mesh_path,) and high_targets:
            matches.append(SoftRenderBindingLocation(str(path), high_targets))
    if len(matches) > 1:
        paths = ", ".join(item.path for item in matches)
        raise ValueError(f"{asset.source_uri}: multiple soft render bindings target {simulation_mesh_path}: {paths}")
    return matches[0] if matches else None


def read_soft_render_binding(
    asset: Asset,
    *,
    entity_path: str,
    simulation_mesh_path: str,
    render_mesh_paths: tuple[str, ...],
    device: str,
) -> SoftRenderBinding | None:
    """Read and validate one embedded affine-local-offset-v2 binding."""

    location = find_soft_render_binding(asset, simulation_mesh_path=simulation_mesh_path)
    if location is None:
        return None
    if tuple(render_mesh_paths) != location.high_mesh_paths:
        raise ValueError(
            f"{entity_path}: render_mesh_paths must match binding {location.path}.highResMeshes "
            f"exactly; expected {location.high_mesh_paths}, got {tuple(render_mesh_paths)}"
        )

    domain = asset.geo_domain
    if domain is None:
        raise ValueError(f"{entity_path}: binding requires a GeoDomain")
    record = domain.metadata["usd_physics"]["prims"].get(location.path)
    if not isinstance(record, Mapping):
        raise ValueError(f"{entity_path}: binding record {location.path!r} is missing")

    version = _as_int(record_value(record, "bindingVersion"), label=f"{location.path}.bindingVersion")
    method = _as_string(record_value(record, "bindingMethod"), label=f"{location.path}.bindingMethod")
    status = _as_string(record_value(record, "bindingStatus"), label=f"{location.path}.bindingStatus")
    if version != 2 or method != "affine-local-offset-v2" or status != "bound":
        raise ValueError(
            f"{entity_path}: unsupported binding {location.path} "
            f"(version={version}, method={method!r}, status={status!r})"
        )

    authored_high_paths = _as_string_tuple(
        record_value(record, "highMeshPaths"),
        label=f"{location.path}.highMeshPaths",
    )
    if authored_high_paths and authored_high_paths != location.high_mesh_paths:
        raise ValueError(
            f"{entity_path}: binding highMeshPaths disagree with highResMeshes: "
            f"{authored_high_paths} != {location.high_mesh_paths}"
        )

    low_view, low_handle = _exact_mesh_view(domain, simulation_mesh_path, label=f"{entity_path}:SimMesh")
    high_views = tuple(
        _exact_mesh_view(domain, path, label=f"{entity_path}:RenderMesh") for path in location.high_mesh_paths
    )
    low_point_count = int(low_handle.num_points())
    low_point_start = _range_start(low_view.point_range)
    actual_offsets = [0]
    high_triangles: list[tuple[int, int, int]] = []
    for _, handle in high_views:
        vertex_offset = actual_offsets[-1]
        actual_offsets.append(vertex_offset + int(handle.num_points()))
        high_triangles.extend(_mesh_triangles(handle, vertex_offset=vertex_offset))
    high_point_count = actual_offsets[-1]

    authored_offsets = _as_int_tuple(
        record_value(record, "highMeshVertexOffsets"),
        label=f"{location.path}.highMeshVertexOffsets",
    )
    if authored_offsets != tuple(actual_offsets):
        raise ValueError(
            f"{entity_path}: highMeshVertexOffsets do not match target point counts: "
            f"{authored_offsets} != {tuple(actual_offsets)}"
        )

    bind_triangle_vertices = _int_rows(
        record_value(record, "bindTriangleIndices"),
        width=3,
        count=high_point_count,
        label=f"{location.path}.bindTriangleIndices",
        offset=-low_point_start,
    )
    bind_weights = _float_rows(
        record_value(record, "bindingWeights"),
        width=3,
        count=high_point_count,
        label=f"{location.path}.bindingWeights",
    )
    bind_triangle_ids = _int_flat(
        record_value(record, "bindTriangleIds"),
        count=high_point_count,
        label=f"{location.path}.bindTriangleIds",
    )
    local_offsets = _float_rows(
        record_value(record, "localOffsets"),
        width=3,
        count=high_point_count,
        label=f"{location.path}.localOffsets",
    )
    low_triangle_vertices = _int_rows(
        record_value(record, "lowTriangleIndices"),
        width=3,
        count=None,
        label=f"{location.path}.lowTriangleIndices",
        offset=-low_point_start,
    )
    low_triangle_count = len(low_triangle_vertices)
    rest_basis = _float_matrices(
        record_value(record, "restBasisInverse"),
        count=low_triangle_count,
        label=f"{location.path}.restBasisInverse",
    )

    _validate_binding_values(
        bind_triangle_vertices=bind_triangle_vertices,
        bind_weights=bind_weights,
        bind_triangle_ids=bind_triangle_ids,
        local_offsets=local_offsets,
        low_triangle_vertices=low_triangle_vertices,
        rest_basis=rest_basis,
        high_triangles=high_triangles,
        low_point_count=low_point_count,
        high_point_count=high_point_count,
        label=entity_path,
    )

    return SoftRenderBinding(
        path=location.path,
        method=method,
        version=version,
        entity_path=entity_path,
        simulation_mesh_path=simulation_mesh_path,
        render_mesh_paths=location.high_mesh_paths,
        high_mesh_vertex_offsets=tuple(actual_offsets),
        high_point_count=high_point_count,
        low_point_count=low_point_count,
        low_triangle_count=low_triangle_count,
        high_triangle_count=len(high_triangles),
        bind_triangle_vertices=ek.array(bind_triangle_vertices, dtype=ek.int32, device=device),
        bind_weights=ek.array(bind_weights, dtype=ek.float32, device=device),
        bind_triangle_ids=ek.array(bind_triangle_ids, dtype=ek.int32, device=device),
        local_offsets=ek.array(local_offsets, dtype=ek.float32, device=device),
        low_triangle_vertices=ek.array(low_triangle_vertices, dtype=ek.int32, device=device),
        rest_basis_inverse=ek.array(rest_basis, dtype=ek.float32, device=device).view(
            ek.float32,
            shape=(low_triangle_count, 3, 3),
        ),
        high_triangle_vertices=ek.array(high_triangles, dtype=ek.int32, device=device),
        rest_high_normals=ek.zeros((high_point_count,), dtype=ek.vec3, device=device),
    )


def replace_binding_rest_data(
    binding: SoftRenderBinding,
    *,
    local_offsets: ek.EkArray,
    rest_basis_inverse: ek.EkArray,
    rest_high_normals: ek.EkArray,
) -> SoftRenderBinding:
    """Return a binding with rest-frame data recomputed by the deformer compiler."""

    return replace(
        binding,
        local_offsets=local_offsets,
        rest_basis_inverse=rest_basis_inverse,
        rest_high_normals=rest_high_normals,
    )


def _relationship_targets(record: Mapping[str, Any], name: str) -> tuple[str, ...]:
    relationships = record.get("relationships", {})
    if not isinstance(relationships, Mapping):
        raise TypeError(f"{record.get('path', '<binding>')}: relationships must be a mapping")
    relationship = relationships.get(name)
    if relationship is None:
        return ()
    if isinstance(relationship, Mapping):
        targets = relationship.get("targets", ())
    else:
        targets = relationship
    if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):
        raise TypeError(f"{record.get('path', '<binding>')}.{name}.targets must be a sequence")
    result = tuple(str(target) for target in targets)
    if any(not target.startswith("/") for target in result):
        raise ValueError(f"{record.get('path', '<binding>')}.{name} contains a non-absolute target")
    return result


def _exact_mesh_view(domain: Any, path: str, *, label: str) -> tuple[Any, ek.GeoViewHandle]:
    matches = [
        view_id
        for view_id in range(domain.num_geo_views())
        if domain.get_view(view_id).path == path
    ]
    if len(matches) != 1:
        raise ValueError(f"{label}: expected one view at {path!r}, found {len(matches)}")
    view_id = matches[0]
    view = domain.get_view(view_id)
    if view.attributes.get("usd_geometry_type") != "Mesh":
        raise ValueError(f"{label}: {path!r} is not a Mesh")
    return view, domain.get_view_handle(view_id)


def _mesh_triangles(handle: ek.GeoViewHandle, *, vertex_offset: int) -> list[tuple[int, int, int]]:
    topology = handle.geometry.mesh(position_attr="__ektro_origin_P").topology.loop_triangles()
    point_start = _range_start(handle.desc.point_range)
    point_end = point_start + int(handle.num_points())
    result: list[tuple[int, int, int]] = []
    for triangle in topology.point_indices.to_list():
        global_indices = tuple(int(component) for component in triangle)
        if any(component < point_start or component >= point_end for component in global_indices):
            continue
        local = tuple(component - point_start for component in global_indices)
        if len(local) != 3 or any(component < 0 or component >= point_end - point_start for component in local):
            raise ValueError(f"{handle.desc.path}: triangle index is outside its point range")
        result.append(tuple(component + vertex_offset for component in local))
    return result


def _range_start(value: tuple[int, int] | None) -> int:
    return 0 if value is None else int(value[0])


def _flatten(value: Any) -> list[Any]:
    if hasattr(value, "to_list"):
        value = value.to_list()
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, Sequence):
        result: list[Any] = []
        for item in value:
            result.extend(_flatten(item))
        return result
    return [value]


def _as_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer") from exc
    return result


def _as_string(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _as_string_tuple(value: Any, *, label: str) -> tuple[str, ...]:
    values = tuple(_flatten(value))
    if any(not isinstance(item, str) or not item.startswith("/") for item in values):
        raise ValueError(f"{label} must contain absolute prim paths")
    return values


def _as_int_tuple(value: Any, *, label: str) -> tuple[int, ...]:
    return tuple(_as_int(item, label=label) for item in _flatten(value))


def _int_flat(value: Any, *, count: int, label: str) -> tuple[int, ...]:
    result = _as_int_tuple(value, label=label)
    if len(result) != count:
        raise ValueError(f"{label} must contain {count} values, got {len(result)}")
    return result


def _int_rows(
    value: Any,
    *,
    width: int,
    count: int | None,
    label: str,
    offset: int = 0,
) -> tuple[tuple[int, ...], ...]:
    values = _as_int_tuple(value, label=label)
    if len(values) % width:
        raise ValueError(f"{label} size must be divisible by {width}")
    rows = tuple(
        tuple(component + offset for component in values[start : start + width])
        for start in range(0, len(values), width)
    )
    if count is not None and len(rows) != count:
        raise ValueError(f"{label} must contain {count} rows, got {len(rows)}")
    return rows


def _float_rows(value: Any, *, width: int, count: int, label: str) -> tuple[tuple[float, ...], ...]:
    values = tuple(float(item) for item in _flatten(value))
    if len(values) % width:
        raise ValueError(f"{label} size must be divisible by {width}")
    rows = tuple(tuple(values[start : start + width]) for start in range(0, len(values), width))
    if len(rows) != count:
        raise ValueError(f"{label} must contain {count} rows, got {len(rows)}")
    return rows


def _float_matrices(value: Any, *, count: int, label: str) -> tuple[tuple[float, ...], ...]:
    values = tuple(float(item) for item in _flatten(value))
    if len(values) % 9:
        raise ValueError(f"{label} size must be divisible by 9")
    rows = tuple(tuple(values[start : start + 9]) for start in range(0, len(values), 9))
    if len(rows) != count:
        raise ValueError(f"{label} must contain {count} matrices, got {len(rows)}")
    return rows


def _validate_binding_values(
    *,
    bind_triangle_vertices: tuple[tuple[int, ...], ...],
    bind_weights: tuple[tuple[float, ...], ...],
    bind_triangle_ids: tuple[int, ...],
    local_offsets: tuple[tuple[float, ...], ...],
    low_triangle_vertices: tuple[tuple[int, ...], ...],
    rest_basis: tuple[tuple[float, ...], ...],
    high_triangles: list[tuple[int, int, int]],
    low_point_count: int,
    high_point_count: int,
    label: str,
) -> None:
    if not high_triangles:
        raise ValueError(f"{label}: high meshes contain no renderable triangles")
    if any(component < 0 or component >= low_point_count for row in bind_triangle_vertices for component in row):
        raise ValueError(f"{label}: bindTriangleIndices reference a point outside the SimMesh")
    if any(component < 0 or component >= low_point_count for row in low_triangle_vertices for component in row):
        raise ValueError(f"{label}: lowTriangleIndices reference a point outside the SimMesh")
    if any(index < 0 or index >= len(low_triangle_vertices) for index in bind_triangle_ids):
        raise ValueError(f"{label}: bindTriangleIds reference a missing low triangle")
    if any(
        not math.isfinite(value) or value < 0.0
        for row in bind_weights
        for value in row
    ):
        raise ValueError(f"{label}: binding weights must be finite and non-negative")
    if any(abs(sum(row) - 1.0) > 1.0e-5 for row in bind_weights):
        raise ValueError(f"{label}: binding weights must sum to one")
    if any(not math.isfinite(value) for row in local_offsets for value in row):
        raise ValueError(f"{label}: local offsets must be finite")
    if any(not math.isfinite(value) for row in rest_basis for value in row):
        raise ValueError(f"{label}: rest basis inverses must be finite")
    if any(
        component < 0 or component >= high_point_count
        for row in high_triangles
        for component in row
    ):
        raise ValueError(f"{label}: high triangle references a point outside the combined RenderMesh")


__all__ = [
    "SoftRenderBinding",
    "SoftRenderBindingLocation",
    "find_soft_render_binding",
    "read_soft_render_binding",
    "replace_binding_rest_data",
]
