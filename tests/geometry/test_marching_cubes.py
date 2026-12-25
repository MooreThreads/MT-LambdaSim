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

"""Exercise single and batched indexed extraction on real Ektro arrays."""

from collections import Counter
from itertools import product

import ektro as ek
import pytest
from ektro.tests.devices import get_devices

from lambdasim.geometry import MarchingCubes, SurfaceMeshBatch, marching_cubes

DEVICES = get_devices()
GPU_DEVICES = [device for device in DEVICES if device.startswith(("vulkan:", "musa:"))]


def _field(device, resolution, origin, spacing, value_at):
    nx, ny, nz = resolution
    h = tuple(n * d * 0.5 for n, d in zip(resolution, spacing))
    center = tuple(o + (n - 1) * d * 0.5 for o, n, d in zip(origin, resolution, spacing))
    xform = ek.mat44([[h[0], 0, 0, center[0]], [0, h[1], 0, center[1]], [0, 0, h[2], center[2]], [0, 0, 0, 1]])
    values = [value_at(x, y, z) for z, y, x in product(range(nz), range(ny), range(nx))]
    return ek.Field(
        name="test",
        values=ek.array(values, dtype=ek.float32, device=device),
        resolution=ek.vec3i(*resolution),
        xform=xform,
        voxel_size=ek.vec3(*spacing),
        dtype=ek.float32,
    )


def _cross(a, b, c):
    x, y, z = (q - p for p, q in zip(a, b))
    u, v, w = (q - p for p, q in zip(a, c))
    return y * w - z * v, z * u - x * w, x * v - y * u


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("inside, sign", [("high", -1), ("low", 1)])
def test_translated_anisotropic_plane_shared_vertices_and_orientation(device, inside, sign):
    field = _field(device, (3, 3, 2), (4, -3, 7), (0.25, 0.5, 2), lambda x, y, z: 0.25 * x - 0.125)
    grad = ek.array([(1, 0, 0)] * 18, dtype=ek.vec3, device=device)
    mc = MarchingCubes()
    assert mc.extract(field, level=0, inside=inside).normals is None
    mesh = mc.extract(field, level=0, inside=inside, gradients=grad)
    vertices = mesh.vertices.to_list()
    faces = mesh.indices.to_list()
    assert mesh.vertices.device == device
    assert len(vertices) == 6 and len(faces) == 4
    assert {tuple(p) for p in vertices} == set(product([4.125], [-3.0, -2.5, -2.0], [7.0, 9.0]))
    assert mesh.normals.to_list() == [[sign, 0, 0]] * 6
    for tri in faces:
        assert sign * _cross(*(vertices[i] for i in tri))[0] > 0.0
    counts = Counter(tuple(sorted((a, b))) for tri in faces for a, b in zip(tri, tri[1:] + tri[:1]))
    assert sum(count == 2 for count in counts.values()) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_exhaustive_cube_boundary_and_winding(device):
    # Independent face oracle. Pair segments around high corners of each saddle face.
    cube = tuple(product((0, 1), repeat=3))
    slots = {point: bit for bit, point in enumerate(cube)}
    mc = MarchingCubes()

    def midpoint(a, b):
        return tuple(0.5 * (x + y) for x, y in zip(a, b))

    for code in range(256):
        high = {p for p, bit in slots.items() if code & 1 << bit}
        field = _field(
            device, (2, 2, 2), (0, 0, 0), (1, 1, 1), lambda x, y, z, high=high: 1 if (x, y, z) in high else -1
        )
        mesh = mc.extract(field, level=0.0)
        vertices = [tuple(p) for p in mesh.vertices.to_list()]
        faces = mesh.indices.to_list()
        counts = Counter()
        directions = Counter()
        for tri in faces:
            assert len(set(tri)) == 3 and min(tri) >= 0 and max(tri) < len(vertices)
            for a, b in zip(tri, tri[1:] + tri[:1]):
                edge = tuple(sorted((vertices[a], vertices[b])))
                counts[edge] += 1
                directions[edge] += 1 if vertices[a] < vertices[b] else -1
        assert all(n in (1, 2) and (n == 1 or directions[edge] == 0) for edge, n in counts.items()), code
        expected = set()
        for axis, side in product(range(3), (0, 1)):
            face = [p for p in cube if p[axis] == side]
            crossings = {
                p: [midpoint(p, q) for q in face if q not in high and sum(x != y for x, y in zip(p, q)) == 1]
                for p in face
                if p in high
            }
            boundary = [m for mids in crossings.values() for m in mids]
            if len(boundary) == 2:
                expected.add(tuple(sorted(boundary)))
            if len(boundary) == 4:
                expected.update(tuple(sorted(v)) for v in crossings.values())
        assert {edge for edge, n in counts.items() if n == 1} == expected, code
        assert len(vertices) == len(set(vertices)), code
        if len(high) == 1:
            assert len(faces) == 1
            p, q, r = [vertices[i] for i in faces[0]]
            hi = next(iter(high))
            assert sum(s * (x - y) for s, x, y in zip(_cross(p, q, r), p, hi)) > 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_capacity_empty_reuse_degeneracy_and_invalid_inputs(device):
    plane = _field(device, (2, 2, 2), (0, 0, 0), (1, 1, 1), lambda x, y, z: x - 0.5)
    corner = _field(device, (2, 2, 2), (0, 0, 0), (1, 1, 1), lambda x, y, z: 1 - x - y - z)
    equal = _field(device, (2, 2, 2), (0, 0, 0), (1, 1, 1), lambda x, y, z: 0)
    mc = MarchingCubes(triangle_capacity=1)
    assert mc.extract(equal, level=0).indices.size == 0
    with pytest.raises(BufferError, match=r"requires 2.*capacity=1"):
        mc.extract(plane, level=0)
    first = mc.extract(corner, level=0.5)
    assert first.vertices.size == 3 and first.indices.size == 1
    # Three crossings coincide at the one corner exactly on the isovalue.
    empty = mc.extract(corner, level=1)
    assert empty.vertices.size == empty.indices.size == 0
    assert mc.extract(corner, level=2).indices.size == 0
    assert mc.extract(corner, level=0.5).indices.ptr == first.indices.ptr
    with pytest.raises(ValueError, match="finite"):
        mc.extract(corner, level=float("nan"))
    bad = _field(device, (2, 2, 2), (0, 0, 0), (1, 1, 1), lambda x, y, z: float("inf") if x else -1)
    with pytest.raises(ValueError, match="finite"):
        mc.extract(bad, level=0)
    corner.xform = ek.mat44([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    with pytest.raises(ValueError, match="axis-aligned"):
        mc.extract(corner, level=0)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_gradient_falls_back_to_signed_crossing(device):
    field = _field(device, (2, 2, 2), (0, 0, 0), (1, 1, 1), lambda x, y, z: x - 0.5)
    gradients = ek.zeros((8,), dtype=ek.vec3, device=device)
    m = MarchingCubes().extract(field, level=0, gradients=gradients)
    assert m.normals.to_list() == [[-1, 0, 0]] * 4


def _batch_field(rows, device):
    return ek.array([[[row[0:2], row[2:4]], [row[4:6], row[6:8]]] for row in rows], dtype=ek.float32, device=device)


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_field_rows_keep_order_orientation_and_isolation(device):
    plane = [-1, 1] * 4
    empty = [-1] * 8
    nan = [float("nan")] * 8
    field = _batch_field([plane, nan, empty, nan, plane], device)
    mask = ek.array([1, 0, 1, 1, 1], dtype=ek.int32, device=device)
    gradients = ek.array([[(1, 0, 0)] * 8] * 5, dtype=ek.vec3, device=device).view(ek.vec3, shape=field.shape)
    mc = MarchingCubes(triangle_capacity=6)
    m = mc.extract(
        field, origin=(4, 0, 1), spacing=(2, 1, 1), level=0.0, inside="low", env_active=mask, gradients=gradients
    )
    assert isinstance(m, SurfaceMeshBatch)
    assert m.status.to_list() == [0, 8, 4, 4]
    assert m.env_status.to_list() == [0, 1, 0, 2, 0]
    assert m.vertex_ranges.to_list() == [[0, 4], [0, 0], [0, 0], [0, 0], [4, 8]]
    assert m.triangle_ranges.to_list() == [[0, 2], [0, 0], [0, 0], [0, 0], [2, 4]]
    assert m.vertices[:8].to_list() == [[5, 0, 1], [5, 1, 1], [5, 0, 2], [5, 1, 2]] * 2
    assert m.normals[:8].to_list() == [[1, 0, 0]] * 8
    faces = m.indices[:4].to_list()
    assert all(0 <= i < 4 for face in faces[:2] for i in face)
    assert faces[:2] == [[i - 4 for i in face] for face in faces[2:]]
    verts = m.vertices[:4].to_list()
    for tri in faces[:2]:
        assert _cross(*(verts[i] for i in tri))[0] > 0
    with pytest.raises(ValueError, match="row 3"):
        m.check()


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_late_failure_leaves_other_row_in_place_and_recovers(device):
    plane = [-1, 1] * 4
    tiny = [1] + [-1e12] * 7
    mc = MarchingCubes(triangle_capacity=8)
    m = mc.extract(_batch_field([plane, tiny], device), origin=(0, 0, 0), spacing=(1e12,) * 3, level=0.0)
    assert m.env_status.to_list() == [3, 0]
    assert m.vertex_ranges.to_list() == [[0, 0], [4, 7]]
    assert m.triangle_ranges.to_list() == [[0, 0], [0, 1]]
    assert sorted(m.indices[:1].to_list()[0]) == [4, 5, 6]
    with pytest.raises(FloatingPointError, match="row 0"):
        m.check()
    recovered = mc.extract(_batch_field([tiny, tiny], device), origin=(0, 0, 0), spacing=(1e12,) * 3, level=0.0)
    assert recovered is m
    assert recovered.env_status.to_list() == [0, 0]
    assert recovered.triangle_ranges.to_list() == [[0, 1], [1, 2]]
    recovered.check()


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_batch_capacity_and_first_frame_autosize(device):
    plane = [-1, 1] * 4
    field = _batch_field([plane], device)
    args = {"origin": (0, 0, 0), "spacing": (1, 1, 1), "level": 0.0}
    automatic = MarchingCubes()
    m = automatic.extract(field, **args)
    assert isinstance(m, SurfaceMeshBatch) and m.indices.size == 3
    assert m.triangle_ranges.to_list() == [[0, 2]]
    assert automatic.extract(field, **args) is m
    mc = MarchingCubes(triangle_capacity=1)
    small = mc.extract(field, **args)
    assert small.vertex_ranges.to_list() == small.triangle_ranges.to_list() == [[0, 0]]
    with pytest.raises(BufferError, match="requires 4 vertices and 2"):
        small.check()
    empty = mc.extract(_batch_field([[-1] * 8], device), **args)
    assert empty is small and empty.env_status.to_list() == [0]
    empty.check()


@pytest.mark.parametrize("device", GPU_DEVICES)
@pytest.mark.parametrize("scan_threshold", [1, 1 << 20])
def test_batch_edge_ranks_match_single_extraction_for_all_cube_cases(device, scan_threshold, monkeypatch):
    monkeypatch.setattr(marching_cubes, "_MUSA_MC_SCAN_MIN", scan_threshold)
    codes = [*range(256), 1]
    rows = [[1 if code & (1 << i) else -1 for i in range(8)] for code in codes]
    mc = MarchingCubes(triangle_capacity=5 * len(rows))
    values = _batch_field(rows, device)
    options = {"origin": (0, 0, 0), "spacing": (1, 1, 1), "level": 0.0}
    mesh = mc.extract(values, **options)
    mesh.check()
    split = device.startswith("musa:") and scan_threshold == 1
    if split:

        def unexpected(*args, **kwargs):
            raise AssertionError("segmented scan allocated, synchronized, or read back")

        with monkeypatch.context() as patch:
            patch.setattr(ek, "empty", unexpected)
            patch.setattr(ek, "synchronize", unexpected)
            patch.setattr(ek.EkArray, "to_list", unexpected)
            assert mc.extract(values, **options) is mesh
        mesh.check()
    for prefix in (mc._batch.edge_prefix, mc._batch.cell_prefix, mc._batch.prefix):
        assert prefix.bases.size == ((prefix.local.size + 31) // 32 if split else 0)
    vertex_ranges = mesh.vertex_ranges.to_list()
    triangle_ranges = mesh.triangle_ranges.to_list()
    v_count, t_count = mesh.status.to_list()[1::2]
    vertices = mesh.vertices[:v_count].to_list()
    triangles = mesh.indices[:t_count].to_list()
    field = ek.Field(
        name="cube_cases",
        values=ek.empty((8,), dtype=ek.float32, device=device),
        resolution=ek.vec3i(2, 2, 2),
        voxel_size=ek.vec3(1, 1, 1),
        dtype=ek.float32,
        xform=ek.mat44([[1, 0, 0, 0.5], [0, 1, 0, 0.5], [0, 0, 1, 0.5], [0, 0, 0, 1]]),
    )
    for code, values in enumerate(rows):
        ek.copy(field.values, ek.array(values, dtype=ek.float32, device=device))
        single = mc.extract(field, level=0.0)
        v0, v1 = vertex_ranges[code]
        t0, t1 = triangle_ranges[code]
        assert vertices[v0:v1] == single.vertices.to_list(), code
        assert sorted(tuple(i - v0 for i in tri) for tri in triangles[t0:t1]) == sorted(
            tuple(tri) for tri in single.indices.to_list()
        ), code


def test_cpu_batch_is_explicitly_unsupported():
    field = _batch_field([[-1, 1] * 4], "cpu")
    with pytest.raises(NotImplementedError, match="Vulkan or MUSA"):
        MarchingCubes().extract(field, level=0.0, origin=(0, 0, 0), spacing=(1, 1, 1))
