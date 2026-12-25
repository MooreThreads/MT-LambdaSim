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

"""Read-only OBJ snapshots of the convex support shapes used by MuJoCo-Ektro."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def _exhaustive_surface(vertices):
    """Triangulate the support vertices, orienting each face outwards."""
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    reverse = (normals * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    used, indices = np.unique(faces, return_inverse=True)
    return vertices[used], indices.reshape(-1, 3)


def write_collision_obj(runtime, link_paths, variant_names, row: int, path: Path) -> Path:
    """Export each convex support set separately, using the native geom transform."""
    if path.suffix.lower() != ".obj":
        raise ValueError("collision mesh output must be an .obj file")
    model, data = runtime.ektro_model, runtime.ektro_data
    host = runtime.host_model
    body_ids = [host.body(name).id for name in link_paths]

    def read_row(array):
        start = 0 if array.shape[0] == 1 else row
        return array[start:start + 1].numpy()[0]

    selected = (
        read_row(model.geom_active)
        & np.isin(host.geom_bodyid, body_ids)
        & (host.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH))
        & ((host.geom_contype != 0) | (host.geom_conaffinity != 0))
    )
    if not np.any(selected):
        raise ValueError("entity has no active mesh colliders in the requested environment")
    mesh_ids = read_row(model.geom_dataid)
    positions, rotations = read_row(data.geom_xpos), read_row(data.geom_xmat)
    points = model.mesh_vert.numpy()
    addresses, counts = model.mesh_vertadr.numpy(), model.mesh_vertnum.numpy()
    graph, graph_addresses = model.mesh_graph.numpy(), model.mesh_graphadr.numpy()
    surfaces = {}
    lines = ["# MuJoCo-Ektro convex mesh colliders; world coordinates, meters, Z up"]
    offset = 1
    for slot in np.flatnonzero(selected):
        mesh = mesh_ids[slot]
        if mesh not in surfaces:
            start, count = addresses[mesh], counts[mesh]
            vertices = points[start:start + count]
            address = graph_addresses[mesh]
            # Graph layout: counts, edge addresses, vertex IDs, adjacency
            # (three edges per triangular face plus one terminator per vertex),
            # then the compiler's triangle indices into mesh_vert.
            if address >= 0 and count >= 10:
                nvert, nface = map(int, graph[address:address + 2])
                first_face = address + 2 + 3 * nvert + 3 * nface
                triangles = graph[first_face:first_face + 3 * nface].reshape(-1, 3)
                used, indices = np.unique(triangles, return_inverse=True)
                surfaces[mesh] = vertices[used], indices.reshape(-1, 3)
            else:
                # The native support search scans every vertex in this branch.
                surfaces[mesh] = _exhaustive_surface(vertices)
        local, faces = surfaces[mesh]
        world = local @ rotations[slot].reshape(3, 3).T + positions[slot]
        name = variant_names[slot] if variant_names else host.geom(int(slot)).name
        lines.extend((f"# geom_slot {slot} mesh_id {mesh}", f"o {name}"))
        lines.extend(f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in world)
        lines.extend(f"f {a} {b} {c}" for a, b, c in faces + offset)
        offset += len(local)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
