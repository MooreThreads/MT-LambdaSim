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

"""Triangulate source faces for the CPU MuJoCo compiler without device scratch."""

from __future__ import annotations

import itertools

import numpy as np

from lambdasim.assets.rigid.reader import record_value


def build_collision_mesh(
    record,
    *,
    label: str,
    meters: float,
    transform: object | None = None,
    scales: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Triangulate source collision polygons for the host model compiler.

    Args:
        record: Source mesh vertices and polygon topology.
        label: Asset or collider path to include in import errors.
        meters: Scale from source length units to meters.
        transform: Optional transform into the collider frame.
        scales: Additional scale along the collider frame axes.

    Returns:
        Flat vertex coordinates [m] and flat triangle vertex indices.
    """
    raw_points = record_value(record, "points", "mesh_vertices", decode_sequences=False)

    def host(value):
        return value.numpy() if hasattr(value, "numpy") else np.asarray(value)

    points = host(raw_points).astype(np.float64).reshape(-1, 3)
    point_start = int(record.get("point_start", 0))
    vertex_start = int(record.get("vertex_start", 0))
    raw_indices = record_value(record, "faceVertexIndices", "face_vertex_indices", decode_sequences=False)
    idx = host(raw_indices).astype(np.int64).ravel() - int(point_start)
    raw_offsets = record_value(record, "faceVertexOffsets", "face_vertex_offsets", decode_sequences=False)
    if raw_offsets is None:
        counts = host(record_value(record, "faceVertexCounts", "face_vertex_counts", decode_sequences=False)).ravel()
        offsets = vertex_start + np.r_[0, np.cumsum(counts)].astype(np.int64)
    else:
        offsets = host(raw_offsets).astype(np.int64).ravel()
    if (
        not len(offsets)
        or offsets[0] != vertex_start
        or offsets[-1] != len(idx) + vertex_start
        or np.any(np.diff(offsets) < 3)
    ):
        raise ValueError(f"{label}: invalid face offsets")
    if not len(idx) or idx.min() < 0 or idx.max() >= len(points):
        raise ValueError(f"{label}: invalid vertex index")
    matrix = np.eye(4) if transform is None else np.array([[transform[i, j] for j in range(4)] for i in range(4)])
    homogeneous = np.column_stack((points * meters, np.ones(len(points)))) @ matrix.T
    if not np.isfinite(homogeneous).all() or np.any(abs(homogeneous[:, 3]) < 1e-12):
        raise ValueError(f"{label}: invalid vertex transform")
    xyz = homogeneous[:, :3] / homogeneous[:, 3:] * np.asarray(scales)
    offsets = offsets - vertex_start
    triangles = [
        (idx[start], idx[i], idx[i + 1])
        for start, end in itertools.pairwise(offsets)
        for i in range(start + 1, end - 1)
    ]
    return tuple(xyz.ravel().tolist()), tuple(np.asarray(triangles).ravel().tolist())
