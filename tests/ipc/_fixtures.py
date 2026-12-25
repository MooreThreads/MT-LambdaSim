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

from __future__ import annotations

import ektro as ek

from lambdasim import Scene
from lambdasim.assets.registry import Asset

DEFAULT_POINTS = (
    (-0.2, -0.2, 1.2),
    (0.2, -0.2, 1.2),
    (0.2, 0.2, 1.2),
    (-0.2, 0.2, 1.2),
)


def cloth_asset(*, device: str = "cpu") -> Asset:
    geometry = ek.Geometry(device=device)
    geometry.point_attribs["P"] = ek.array(DEFAULT_POINTS, dtype=ek.vec3, device=device)
    geometry.point_attribs["__ektro_origin_P"] = ek.array(DEFAULT_POINTS, dtype=ek.vec3, device=device)
    geometry.point_attribs["PointXformNodeId"] = ek.array([0] * 4, dtype=ek.int32, device=device)
    geometry.point_attribs["mass"] = ek.array([0.25] * 4, dtype=ek.float32, device=device)
    geometry.point_attribs["contact_thickness"] = ek.array([0.002] * 4, dtype=ek.float32, device=device)
    geometry.point_attribs["v"] = ek.zeros((4,), dtype=ek.vec3, device=device)
    geometry.intrinsic_attribs["vertex_point_indices"] = ek.array(
        [0, 1, 2, 0, 2, 3],
        dtype=ek.int32,
        device=device,
    )
    geometry.intrinsic_attribs["primitive_vertex_offsets"] = ek.array(
        [0, 3, 6],
        dtype=ek.int32,
        device=device,
    )
    geometry.intrinsic_attribs["primitive_type"] = ek.array(
        [ek.Topology.MESH, ek.Topology.MESH],
        dtype=ek.uint8,
        device=device,
    )
    geometry.intrinsic_attribs["primitive_closed"] = ek.array([1, 1], dtype=ek.uint8, device=device)
    domain = ek.GeoDomain(
        source_format="test",
        metadata={"usd_stage": {"meters_per_unit": 1.0}},
    )
    geometry_id = domain.add_geometry(geometry)
    xform_id = domain.add_xform_node(path="/Cloth")
    domain.add_view(
        geometry_id,
        path="/Cloth/SimMesh",
        xform_node_id=xform_id,
        attributes={"usd_geometry_type": "Mesh"},
    )
    return Asset.from_geo_domain(domain, source_uri="test://cloth")


def constraint_asset(*, device: str = "cpu") -> Asset:
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
    indices = [index for edge in edges for index in edge]
    offsets = [0]
    for edge in edges:
        offsets.append(offsets[-1] + len(edge))
    rest = []
    stiffness = []
    for left, right in edges:
        dx = DEFAULT_POINTS[left][0] - DEFAULT_POINTS[right][0]
        dy = DEFAULT_POINTS[left][1] - DEFAULT_POINTS[right][1]
        dz = DEFAULT_POINTS[left][2] - DEFAULT_POINTS[right][2]
        rest.append((dx * dx + dy * dy + dz * dz) ** 0.5)
        stiffness.append(1000.0)
    geometry = ek.Geometry(device=device)
    geometry.point_attribs["P"] = ek.array(
        [DEFAULT_POINTS[index] for index in indices],
        dtype=ek.vec3,
        device=device,
    )
    geometry.point_attribs["__ektro_origin_P"] = ek.array(
        [DEFAULT_POINTS[index] for index in indices],
        dtype=ek.vec3,
        device=device,
    )
    geometry.point_attribs["PointXformNodeId"] = ek.array(
        [0] * len(indices),
        dtype=ek.int32,
        device=device,
    )
    geometry.intrinsic_attribs["vertex_point_indices"] = ek.array(
        list(range(len(indices))),
        dtype=ek.int32,
        device=device,
    )
    geometry.intrinsic_attribs["primitive_vertex_offsets"] = ek.array(
        offsets,
        dtype=ek.int32,
        device=device,
    )
    geometry.intrinsic_attribs["primitive_type"] = ek.array(
        [ek.Topology.MESH] * len(edges),
        dtype=ek.uint8,
        device=device,
    )
    geometry.intrinsic_attribs["primitive_closed"] = ek.array([0] * len(edges), dtype=ek.uint8, device=device)
    geometry.primitive_attribs["axSolidConstraintType"] = ek.array(
        [1] * len(edges),
        dtype=ek.int32,
        device=device,
    )
    geometry.primitive_attribs["stiffness"] = ek.array(stiffness, dtype=ek.float32, device=device)
    geometry.primitive_attribs["restlength"] = ek.array(rest, dtype=ek.float32, device=device)
    domain = ek.GeoDomain(
        source_format="test",
        metadata={"usd_stage": {"meters_per_unit": 1.0}},
    )
    geometry_id = domain.add_geometry(geometry)
    xform_id = domain.add_xform_node(path="/Constraints")
    domain.add_view(
        geometry_id,
        path="/Constraints/Curves",
        xform_node_id=xform_id,
        attributes={
            "usd_geometry_type": "BasisCurves",
            "usd_schema_attribs": {
                "type": {"value": "linear"},
                "wrap": {"value": "nonperiodic"},
            },
        },
    )
    return Asset.from_geo_domain(domain, source_uri="test://constraints")


def cloth_scene(*, device: str = "cpu") -> tuple[Scene, object]:
    scene = Scene()
    cloth = scene.add_soft(
        cloth_asset(device=device),
        constraints=constraint_asset(device=device),
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    return scene, cloth
