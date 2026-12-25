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

"""Verify particle fields, mesh smoothing, and multi-environment extraction."""

import math
from itertools import product

import ektro as ek
import pytest
from ektro.tests.devices import get_devices

from lambdasim.geometry import ParticleSurface, SurfaceMesh, SurfaceMeshBatch

DEVICES = get_devices()
GPU_DEVICES = [device for device in DEVICES if device.startswith(("vulkan:", "musa:"))]
OPTIONS = {"bounds": ((-0.02,) * 3, (0.02,) * 3), "voxel_size": 0.0025, "support_radius": 0.01}
POS = [(-0.002, 0.0, 0.0), (0.002, 0.001, 0.0), (0.0, -0.002, 0.001)]
OTHER = [(0.001, -0.001, 0.001), (0.002, 0.003, 0.002), (-0.002, 0.001, -0.001)]
VOL = [0.7e-6, 1e-6, 1.4e-6]


def _input(device):
    return ek.array(POS, dtype=ek.vec3, device=device), ek.array(VOL, dtype=ek.float32, device=device)


def _weight(method, distance):
    h = OPTIONS["support_radius"]
    t = distance / h
    if t >= 1.0:
        return 0.0
    if method == "poly6":
        return 315 / (64 * math.pi * h**3) * (1 - t * t) ** 3
    polynomial = 1 - 6 * t**2 + 6 * t**3 if t <= 0.5 else 2 * (1 - t) ** 3
    return 8 / (math.pi * h**3) * polynomial


def _effective_volumes(method):
    if method == "poly6":
        return VOL
    return [v / sum(q * _weight(method, math.dist(x, y)) for q, y in zip(VOL, POS)) for v, x in zip(VOL, POS)]


def _cross(a, b, c):
    x, y, z = (q - p for p, q in zip(a, b))
    u, v, w = (q - p for p, q in zip(a, c))
    return y * w - z * v, z * u - x * w, x * v - y * u


def _unit(a, fallback):
    length = math.sqrt(sum(x * x for x in a))
    return tuple(x / length for x in a) if length > 1e-20 else tuple(fallback)


def _assert_vectors(actual, expected, *, tolerance):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a == pytest.approx(b, abs=tolerance)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["poly6", "weighted_cubic"])
def test_field_values_and_gradients_match_analytic_oracle(device, method):
    pos, vol = _input(device)
    surface = ParticleSurface(**OPTIONS, method=method)
    mesh = surface.extract(pos, vol)
    assert mesh.vertices.size and mesh.indices.size and mesh.normals.device == device
    veff = _effective_volumes(method)
    if method == "weighted_cubic":
        assert surface._veff[: len(POS)].to_list() == pytest.approx(veff, rel=1e-5, abs=1e-10)

    def phi(p):
        return sum(v * _weight(method, math.dist(p, x)) for v, x in zip(veff, POS))

    nx, ny, nz = surface._shape
    spacing = tuple(0.04 / (n - 1) for n in (nx, ny, nz))
    sample_points = [
        tuple(-0.02 + i * d for i, d in zip((x, y, z), spacing)) for z, y, x in product(range(nz), range(ny), range(nx))
    ]
    assert surface._field.values.to_list() == pytest.approx([phi(p) for p in sample_points], rel=1e-4, abs=1e-5)
    samples = [nx * (ny * 7 + 8) + 9, nx * (ny * 8 + 7) + 6, nx * (ny * 8 + 8) + 8]
    gradients = surface._gradients.to_list()
    eps = 1e-6
    for i in samples:
        p = sample_points[i]
        expected = []
        for axis in range(3):
            a = [x + (eps if k == axis else 0) for k, x in enumerate(p)]
            b = [x - (eps if k == axis else 0) for k, x in enumerate(p)]
            expected.append((phi(a) - phi(b)) / (2 * eps))
        assert gradients[i] == pytest.approx(expected, rel=1e-4, abs=4e-4)
    _assert_vectors(pos.to_list(), POS, tolerance=1e-9)
    assert vol.to_list() == pytest.approx(VOL, rel=1e-6, abs=0)


@pytest.mark.parametrize("device", DEVICES)
def test_default_cubic_scalar_volume_mask_and_rebinding(device):
    x = ek.array([(0, 0, 0), (50, 50, 50)], dtype=ek.vec3, device=device)
    mask = ek.array([1, 0], dtype=ek.int32, device=device)
    s = ParticleSurface(**OPTIONS)
    first = s.extract(x, 1e-6, active=mask)
    assert first.indices.size > 0
    verts = first.vertices.to_list()
    compact = ek.array([(0, 0, 0)], dtype=ek.vec3, device=device)
    written = ek.array([2e-6], dtype=ek.float32, device=device)
    # Cubic normalization cancels a common volume multiplier.
    second = s.extract(compact, written)
    assert second.vertices.ptr == first.vertices.ptr
    _assert_vectors(second.vertices.to_list(), verts, tolerance=1e-8)
    poly = ParticleSurface(**OPTIONS, method="poly6").extract(compact, 1e-6)
    assert poly.vertices.to_list() != verts
    empty = s.extract(ek.empty((0,), dtype=ek.vec3, device=device), 1e-6)
    assert empty.vertices.size == empty.indices.size == empty.normals.size == 0
    _assert_vectors(s.extract(compact, 1e-6).vertices.to_list(), verts, tolerance=1e-8)
    assert mask.to_list() == [1, 0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("iterations", [0, 1, 2])
def test_weighted_position_and_normal_jacobi(device, iterations):
    pos, vol = _input(device)
    base = ParticleSurface(**OPTIONS).extract(pos, vol)
    vertices = [tuple(v) for v in base.vertices.to_list()]
    faces = base.indices.to_list()
    neighbors = [set() for _ in vertices]
    for face in faces:
        for i in face:
            neighbors[i].update(j for j in face if j != i)
    veff = _effective_volumes("weighted_cubic")
    h = OPTIONS["support_radius"]
    strength = [
        sum(max(1 - (math.dist(x, y) / h) ** 2, 0) for j, y in enumerate(POS) if j != i) for i, x in enumerate(POS)
    ]

    def weight(x):
        a = [v * _weight("weighted_cubic", math.dist(x, p)) for v, p in zip(veff, POS)]
        q = min(1.0, sum(w * s for w, s in zip(a, strength)) / (13 * sum(a))) if sum(a) else 0.0
        return q**3 * (10 - 15 * q + 6 * q * q)

    weights = [weight(x) for x in vertices]
    points = vertices
    for _ in range(iterations):
        points = [
            tuple(x[axis] * (1 - w) + w * sum(points[j][axis] for j in ns) / len(ns) for axis in range(3)) if ns else x
            for x, w, ns in zip(points, weights, neighbors)
        ]
    acc = [[0.0, 0.0, 0.0] for _ in points]
    for a, b, c in faces:
        for i in (a, b, c):
            for axis, value in enumerate(_cross(points[a], points[b], points[c])):
                acc[i][axis] += value
    normal = [_unit(a, f) for a, f in zip(acc, base.normals.to_list())]
    for _ in range(iterations):
        normal = [
            _unit(tuple(sum(normal[j][axis] for j in ns) for axis in range(3)), n) for n, ns in zip(normal, neighbors)
        ]
    result = ParticleSurface(
        **OPTIONS, smoothing_iterations=iterations, normal_smoothing_iterations=iterations
    ).extract(pos, vol)
    _assert_vectors(result.vertices.to_list(), points, tolerance=2e-8)
    _assert_vectors(result.normals.to_list(), normal, tolerance=1e-5)
    assert all(abs(math.sqrt(sum(x * x for x in n)) - 1.0) <= 1e-5 for n in result.normals.to_list())


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_inputs_and_capacity_do_not_publish_partial_mesh(device):
    local = ek.array([(0.0, 0.0, 0.0)], dtype=ek.vec3, device=device)
    invalid = ek.array([(float("nan"), 0, 0)], dtype=ek.vec3, device=device)
    boundary = ek.array([(0.018, 0, 0)], dtype=ek.vec3, device=device)
    mask = ek.array([2], dtype=ek.int32, device=device)
    bad_volume = ek.array([-1], dtype=ek.float32, device=device)
    s = ParticleSurface(**OPTIONS)
    with pytest.raises(ValueError, match="particle"):
        s.extract(invalid, 1e-6)
    with pytest.raises(ValueError, match="particle"):
        s.extract(boundary, 1e-6)
    with pytest.raises(ValueError, match="activity"):
        s.extract(local, 1e-6, active=mask)
    with pytest.raises(ValueError, match="volume"):
        s.extract(local, bad_volume)
    with pytest.raises(TypeError, match="positions"):
        s.extract(bad_volume, 1e-6)
    assert s.extract(local, 1e-6).indices.size > 0
    limited = ParticleSurface(**OPTIONS, triangle_capacity=1)
    with pytest.raises(BufferError, match="candidate triangles"):
        limited.extract(local, 1e-6)
    assert limited.extract(local, 1e-6, active=ek.array([0], dtype=ek.int32, device=device)).indices.size == 0


def _array(values, dtype, device):
    return ek.array(values, dtype=dtype, device=device)


@pytest.mark.parametrize(("dims", "factor", "expected"), [
    ((200, 200, 200), 1, (200, 200, 200)),
    ((512, 512, 512), 4, (128, 128, 128)),
    ((100_001, 11, 11), 2, (50_001, 6, 6)),
])
def test_sparse_bin_budget(dims, factor, expected):
    # The constructor adds a one-cell halo at each end of every axis.
    bounds = ((0., 0., 0.), tuple(n - 2 for n in dims))
    surface = ParticleSurface(bounds=bounds, support_radius=1., voxel_size=1., sparse=True)
    assert surface._bin_size == factor
    assert surface._bin_dims == expected


@pytest.mark.parametrize('device', GPU_DEVICES)
def test_large_sparse_domain_keeps_surface_outside_old_crop(device):
    import numpy as np

    opts = dict(OPTIONS, sparse=True, max_blocks=128, triangle_capacity=2000)
    centers = np.asarray(POS) + [1., 0., 0.]
    pts = _array([centers.tolist()], ek.vec3, device)
    # Identical sample lattice near the cluster; only the bin width changes.
    small = ParticleSurface(**dict(opts, bounds=((.96, -.04, -.04), (1.04, .04, .04))))
    large = ParticleSurface(**dict(opts, bounds=((-1.28,)*3, (1.28,)*3)))
    assert large._bin_size > large._h == small._bin_size
    surfaces = [s.extract(pts, 1.e-6) for s in (small, large)]
    a, b = [m.vertex_ranges.to_list()[0] for m in surfaces]
    assert a == b and a[1] > a[0]
    assert surfaces[0].triangle_ranges.to_list() == surfaces[1].triangle_ranges.to_list()
    v, w = [m.vertices[a[0]:a[1]].to_numpy() for m in surfaces]
    from scipy.spatial import cKDTree
    assert max(cKDTree(v).query(w)[0].max(), cKDTree(w).query(v)[0].max()) < 2.e-5


def _compare(batch, row, single):
    a, b = batch.vertex_ranges.to_list()[row]
    c, d = batch.triangle_ranges.to_list()[row]
    assert b - a == single.vertices.size and d - c == single.indices.size
    _assert_vectors(batch.vertices[a:b].to_list(), single.vertices.to_list(), tolerance=2e-7)
    _assert_vectors(batch.normals[a:b].to_list(), single.normals.to_list(), tolerance=2e-5)
    result = {tuple(sorted(i - a for i in tri)) for tri in batch.indices[c:d].to_list()}
    assert result == {tuple(sorted(tri)) for tri in single.indices.to_list()}


@pytest.mark.parametrize("device", GPU_DEVICES)
@pytest.mark.parametrize(
    "method, iterations", [("poly6", 0), ("weighted_cubic", 0), ("weighted_cubic", 1), ("weighted_cubic", 2)]
)
def test_same_extract_matches_isolated_single_envs(device, method, iterations):
    opt = dict(OPTIONS, method=method, smoothing_iterations=iterations, normal_smoothing_iterations=iterations)
    positions = _array([POS, OTHER], ek.vec3, device)
    volumes = _array([VOL, VOL[::-1]], ek.float32, device)
    extractor = ParticleSurface(**opt, triangle_capacity=1000)
    batch = extractor.extract(positions, volumes)
    batch.check()
    nodes = extractor._batch.g
    batch_values = extractor._batch.values.to_list()
    batch_gradients = extractor._batch.grad.to_list()
    for row, (points, vol) in enumerate(((POS, VOL), (OTHER, VOL[::-1]))):
        single = extractor.extract(_array(points, ek.vec3, device), _array(vol, ek.float32, device))
        assert isinstance(single, SurfaceMesh)
        _compare(batch, row, single)
        span = slice(row * nodes, (row + 1) * nodes)
        assert batch_values[span] == pytest.approx(extractor._field.values.to_list(), abs=1e-5, rel=1e-4)
        for actual, expected in zip(batch_gradients[span], extractor._gradients.to_list()):
            assert actual == pytest.approx(expected, abs=4e-4, rel=1e-4)
    assert batch.env_status.to_list() == [0, 0]
    assert positions.to_list()[0][0] == pytest.approx(POS[0])


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_disabled_invalid_and_empty_envs_are_distinct(device):
    nan = (float("nan"), 0, 0)
    p = _array([[(0, 0, 0), nan], [nan, nan], [nan, nan], [nan, nan], [nan, nan], [(0, 0, 0), nan]], ek.vec3, device)
    active = _array([[1, 0], [0, 0], [1, 1], [1, 0], [99, 99], [1, 0]], ek.int32, device)
    env_active = _array([1, 1, 0, 1, 0, 9], ek.int32, device)
    extractor = ParticleSurface(**OPTIONS, triangle_capacity=500)
    m = extractor.extract(p, 1e-6, active=active, env_active=env_active)
    assert m.env_status.to_list() == [0, 0, 1, 2, 1, 2]
    assert m.triangle_ranges.to_list() == [[0, 104], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]
    with pytest.raises(ValueError, match="row 3"):
        m.check()
    skipped = extractor.extract(p, 1e-6, active=active, env_active=ek.zeros((6,), dtype=ek.int32, device=device))
    assert skipped is m
    assert m.env_status.to_list() == [1] * 6
    assert m.triangle_ranges.to_list() == [[0, 0]] * 6
    m.check()


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_packed_offsets_preserve_empty_rows_and_match_dense(device):
    dense = _array([[(0, 0, 0), (10, 10, 10)], [(10, 10, 10)] * 2, OTHER[:2]], ek.vec3, device)
    active = _array([[1, 0], [0, 0], [1, 1]], ek.int32, device)
    packed = _array([(0, 0, 0), *OTHER[:2]], ek.vec3, device)
    offsets = _array([0, 1, 1, 3], ek.int32, device)
    a = ParticleSurface(**OPTIONS, triangle_capacity=500).extract(dense, 1e-6, active=active)
    surface = ParticleSurface(**OPTIONS, triangle_capacity=500)
    b = surface.extract(packed, 1e-6, particle_offsets=offsets)
    assert isinstance(b, SurfaceMeshBatch) and b.env_status.to_list() == [0, 0, 0]
    assert a.vertex_ranges.to_list() == b.vertex_ranges.to_list()
    assert a.triangle_ranges.to_list() == b.triangle_ranges.to_list()
    assert a.triangle_ranges.to_list()[1] == [0, 0]
    for begin, end in a.vertex_ranges.to_list():
        for lhs, rhs in zip(a.vertices[begin:end].to_list(), b.vertices[begin:end].to_list()):
            assert lhs == pytest.approx(rhs, abs=1e-7)
    with pytest.raises(ValueError, match="layout changed"):
        surface.extract(packed, 1e-6, particle_offsets=ek.clone(offsets))
    with pytest.raises(ValueError, match="monotonic"):
        ParticleSurface(**OPTIONS).extract(packed, 1e-6, particle_offsets=_array([0, 2, 1, 3], ek.int32, device))
    empty = ek.empty((0,), dtype=ek.vec3, device=device)
    off = _array([0, 0, 0], ek.int32, device)
    fully_empty = ParticleSurface(**OPTIONS).extract(empty, 1e-6, particle_offsets=off)
    assert fully_empty.env_status.to_list() == [0, 0] and fully_empty.triangle_ranges.to_list() == [[0, 0]] * 2
    fully_empty.check()


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_capacity_failure_is_whole_batch_and_steady_state_has_no_host_readback(device, monkeypatch):
    positions = _array([[(0, 0, 0)], [(0, 0, 0)]], ek.vec3, device)
    one = _array([1, 0], ek.int32, device)
    both = _array([1, 1], ek.int32, device)
    surface = ParticleSurface(**OPTIONS, triangle_capacity=150)
    first = surface.extract(positions, 1e-6, env_active=one)
    first.check()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected readback, device allocation, or synchronization")

    with monkeypatch.context() as patch:
        patch.setattr(ek.EkArray, "to_list", fail)
        patch.setattr(ek.EkArray, "to_numpy", fail)
        patch.setattr(ek, "synchronize", fail)
        patch.setattr(ek, "array", fail)
        patch.setattr(ek, "empty", fail)
        assert surface.extract(positions, 1e-6, env_active=both) is first
    assert first.triangle_ranges.to_list() == [[0, 0], [0, 0]]
    with pytest.raises(BufferError, match="208 candidate"):
        first.check()
    assert surface.extract(positions, 1e-6, env_active=one) is first
    first.check()


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_cubic_rebuild_clears_old_support_and_keeps_neighbor_bins(device):
    options = dict(OPTIONS, bounds=((-0.04,) * 3, (0.04,) * 3))
    surface = ParticleSurface(**options, triangle_capacity=500)
    before = [[(-0.02, 0, 0), (-0.018, 0, 0)], [(0, 0, 0), (0.002, 0, 0)]]
    after = [[(0.02, 0, 0), (0.022, 0, 0)], [(0, 0, 0), (0.002, 0, 0)]]
    p = _array(before, ek.vec3, device)
    first = surface.extract(p, 1e-6)
    first.check()
    workspace = surface._batch
    old_peak = max(range(workspace.g), key=workspace.values[: workspace.g].to_list().__getitem__)
    assert workspace.values[old_peak : old_peak + 1].to_list()[0] > 0.5

    moved = _array(after, ek.vec3, device)
    assert surface.extract(moved, 1e-6) is first
    first.check()
    assert workspace.values[old_peak : old_peak + 1].to_list() == [0.0]
    assert workspace.grad[old_peak : old_peak + 1].to_list() == [[0.0, 0.0, 0.0]]
    for row, points in enumerate(after):
        reference = surface.extract(_array(points, ek.vec3, device), 1e-6)
        _compare(first, row, reference)
        a, b = row * workspace.g, (row + 1) * workspace.g
        assert workspace.values[a:b].to_list() == pytest.approx(surface._field.values.to_list(), abs=1e-5)


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_cubic_sorted_statistics_rebind_volume_mode_and_active_tail(device):
    options = dict(
        OPTIONS,
        bounds=((-0.04,) * 3, (0.04,) * 3),
        smoothing_iterations=1,
        normal_smoothing_iterations=1,
        triangle_capacity=1200,
    )
    points = [[(x + dx, y, z) for dx in (-0.014, 0.014) for x, y, z in row] for row in (POS, OTHER)]
    order = (5, 0, 3, 2, 1, 4)
    shuffled = [[row[i] for i in order] for row in points]
    volumes = [[(0.5 + i / 5) * 1e-6 for i in order], [(1.8 - i / 7) * 1e-6 for i in order]]
    surface = ParticleSurface(**options)
    p = _array(shuffled, ek.vec3, device)
    batch = surface.extract(p, _array(volumes, ek.float32, device))
    batch.check()
    for row, (v, x) in enumerate(zip(volumes, shuffled)):
        single = surface.extract(_array(x, ek.vec3, device), _array(v, ek.float32, device))
        _compare(batch, row, single)

    mask_values = [[0, 1, 0, 0, 1, 0], [1, 0, 1, 0, 0, 0]]
    active = _array(mask_values, ek.int32, device)
    assert surface.extract(p, 1e-6, active=active) is batch
    batch.check()
    for row, values in enumerate(shuffled):
        compact = [x for x, flag in zip(values, mask_values[row]) if flag]
        single = surface.extract(_array(compact, ek.vec3, device), 1e-6)
        _compare(batch, row, single)


def test_single_env_mask_argument_does_not_silently_change_rank():
    positions = _array([(0, 0, 0)], ek.vec3, "cpu")
    with pytest.raises(ValueError, match="env_active"):
        ParticleSurface(**OPTIONS).extract(positions, 1e-6, env_active=_array([1], ek.int32, "cpu"))


def test_min_neighbors_filters_isolated_particles():
    cluster = [
        (0.0, 0.0, 0.0),
        (0.004, 0.0, 0.0),
        (0.0, 0.004, 0.0),
        (0.0, 0.0, 0.004),
    ]
    isolated = [(0.025, 0.025, 0.025)]
    bounds = ((-0.04, -0.04, -0.04), (0.04, 0.04, 0.04))
    ref_surface = ParticleSurface(bounds=bounds, voxel_size=0.004, support_radius=0.01)
    filtered_surface = ParticleSurface(bounds=bounds, voxel_size=0.004, support_radius=0.01, min_neighbors=3)
    ref_mesh = ref_surface.extract(_array(cluster, ek.vec3, "cpu"), 1e-6)
    filtered_mesh = filtered_surface.extract(_array(cluster + isolated, ek.vec3, "cpu"), 1e-6)
    assert filtered_mesh.vertices.size == ref_mesh.vertices.size > 0
    assert filtered_mesh.indices.size == ref_mesh.indices.size > 0
    verts = filtered_mesh.vertices.to_numpy()
    assert verts[:, 0].max() < 0.015


def test_ignore_out_of_bounds_skips_oob_but_rejects_nan():
    bounds = ((-0.03, -0.03, -0.03), (0.03, 0.03, 0.03))
    pts = _array([(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)], ek.vec3, "cpu")
    surface = ParticleSurface(bounds=bounds, voxel_size=0.004, support_radius=0.01, ignore_out_of_bounds=True)
    mesh = surface.extract(pts, 1e-6)
    assert mesh.vertices.size > 0 and mesh.indices.size > 0
    nan_pts = _array([(0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0)], ek.vec3, "cpu")
    with pytest.raises(ValueError):
        surface.extract(nan_pts, 1e-6)


@pytest.mark.parametrize("device", [d for d in ek.get_devices() if d == "cpu" or d.startswith("vulkan")])
def test_sparse_blockfield_matches_dense_surface(device):
    import numpy as np

    cluster = [
        (0.0, 0.0, 0.0),
        (0.005, 0.0, 0.0),
        (0.0, 0.005, 0.0),
        (0.0, 0.0, 0.005),
        (0.005, 0.005, 0.0),
        (0.005, 0.0, 0.005),
        (0.0, 0.005, 0.005),
        (0.005, 0.005, 0.005),
    ]
    bounds = ((-0.04, -0.04, -0.04), (0.04, 0.04, 0.04))
    pts = _array(cluster, ek.vec3, device)
    dense = ParticleSurface(bounds=bounds, voxel_size=0.004, support_radius=0.01, smoothing_iterations=1)
    sparse = ParticleSurface(
        bounds=bounds,
        voxel_size=0.004,
        support_radius=0.01,
        smoothing_iterations=1,
        sparse=True,
        max_blocks=256,
    )
    m_dense = dense.extract(pts, 1e-6)
    m_sparse = sparse.extract(pts, 1e-6)
    assert m_sparse.vertices.size == m_dense.vertices.size > 0
    assert m_sparse.indices.size == m_dense.indices.size > 0
    vd = m_dense.vertices.to_numpy()
    vs = m_sparse.vertices.to_numpy()
    assert np.allclose(vs.min(axis=0), vd.min(axis=0), atol=1e-4)
    assert np.allclose(vs.max(axis=0), vd.max(axis=0), atol=1e-4)
    # Also verify 3D field smoothing on sparse BlockField
    sparse_smooth = ParticleSurface(
        bounds=bounds,
        voxel_size=0.004,
        support_radius=0.01,
        smoothing_iterations=1,
        field_smoothing_iterations=1,
        sparse=True,
        max_blocks=256,
    )
    m_smooth = sparse_smooth.extract(pts, 1e-6)
    assert m_smooth.vertices.size > 0 and m_smooth.indices.size > 0


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_field_smoothing_is_independent_of_block_seams(device):
    surface = ParticleSurface(
        bounds=((-0.016,) * 3, (0.016,) * 3),
        voxel_size=0.001,
        support_radius=0.005,
        iso_threshold=0.25,
        field_smoothing_iterations=2,
        sparse=True,
        max_blocks=128,
    )
    # A whole-voxel translation moves the iso-surface across block faces without changing its shape.
    extents = []
    for center in (0.0, 0.004):
        points = ek.array([(center,) * 3], dtype=ek.vec3, device=device)
        mesh = surface.extract(points, 1e-8)
        extents.append([max(axis) - min(axis) for axis in zip(*mesh.vertices.to_list())])
    assert len(extents[0]) == len(extents[1]) == 3
    assert extents[0] == pytest.approx(extents[1], abs=1e-7)


@pytest.mark.parametrize("device", GPU_DEVICES)
@pytest.mark.parametrize(
    "method, iterations, field_smooth",
    [("poly6", 0, 0), ("weighted_cubic", 0, 1), ("weighted_cubic", 1, 1), ("weighted_cubic", 2, 0)],
)
def test_sparse_batch_matches_single_envs_and_has_no_steady_state_d2h(
    device, method, iterations, field_smooth, monkeypatch
):
    opt = dict(
        OPTIONS,
        bounds=((-0.04,) * 3, (0.04,) * 3),
        voxel_size=0.004,
        support_radius=0.01,
        method=method,
        smoothing_iterations=iterations,
        normal_smoothing_iterations=iterations,
        field_smoothing_iterations=field_smooth,
        sparse=True,
        max_blocks=256,
    )
    positions = _array([POS, OTHER], ek.vec3, device)
    volumes = _array([VOL, VOL[::-1]], ek.float32, device)
    extractor = ParticleSurface(**opt, triangle_capacity=2000)

    def fail(*args, **kwargs):
        raise AssertionError("unexpected D2H readback, device allocation, or synchronization")

    # First call reserves buffers (still no D2H when triangle_capacity is specified!)
    with monkeypatch.context() as patch:
        patch.setattr(ek.EkArray, "to_list", fail)
        patch.setattr(ek.EkArray, "to_numpy", fail)
        patch.setattr(ek, "synchronize", fail)
        batch = extractor.extract(positions, volumes)
    assert isinstance(batch, SurfaceMeshBatch)
    # Steady-state calls must also do zero allocations!
    with monkeypatch.context() as patch:
        patch.setattr(ek.EkArray, "to_list", fail)
        patch.setattr(ek.EkArray, "to_numpy", fail)
        patch.setattr(ek, "synchronize", fail)
        patch.setattr(ek, "array", fail)
        patch.setattr(ek, "empty", fail)
        assert extractor.extract(positions, volumes) is batch
    batch.check()
    assert batch.env_status.to_list() == [0, 0]
    for row, (points, vol) in enumerate(((POS, VOL), (OTHER, VOL[::-1]))):
        single = extractor.extract(_array(points, ek.vec3, device), _array(vol, ek.float32, device))
        _compare(batch, row, single)


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_sparse_batch_filter_oob_packed_and_overflow_isolation(device, monkeypatch):
    cluster_a = [(0.0, 0.0, 0.0), (0.004, 0.0, 0.0), (0.0, 0.004, 0.0), (0.0, 0.0, 0.004)]
    cluster_b = [(0.002, 0.0, 0.0), (0.006, 0.0, 0.0), (0.002, 0.004, 0.0), (0.002, 0.0, 0.004)]
    outlier = [(0.025, 0.025, 0.025), (0.5, 0.5, 0.5)]
    packed = _array(cluster_a + outlier + cluster_b, ek.vec3, device)
    offsets = _array([0, 6, 6, 10], ek.int32, device)
    env_active = _array([1, 1, 1], ek.int32, device)
    surface = ParticleSurface(
        bounds=((-0.04,) * 3, (0.04,) * 3),
        voxel_size=0.004,
        support_radius=0.01,
        smoothing_iterations=1,
        field_smoothing_iterations=1,
        min_neighbors=2,
        sparse_fade_neighbors=0,
        ignore_out_of_bounds=True,
        sparse=True,
        max_blocks=256,
        triangle_capacity=2000,
    )
    batch = surface.extract(packed, 1e-6, env_active=env_active, particle_offsets=offsets)
    batch.check()
    assert batch.env_status.to_list() == [0, 0, 0]
    v_ranges = batch.vertex_ranges.to_list()
    t_ranges = batch.triangle_ranges.to_list()
    assert v_ranges[0][1] > v_ranges[0][0]
    assert t_ranges[0][1] > t_ranges[0][0]
    assert v_ranges[1] == [0, 0] and t_ranges[1] == [0, 0]
    assert v_ranges[2][1] > v_ranges[2][0] and t_ranges[2][1] > t_ranges[2][0]
    # Filtered outlier + OOB must not inflate bounding box beyond cluster_a
    verts0 = batch.vertices[v_ranges[0][0] : v_ranges[0][1]].to_numpy()
    assert verts0[:, 0].max() < 0.015

    # Steady state with monkeypatch fail
    def fail(*args, **kwargs):
        raise AssertionError("unexpected readback, allocation, or sync")

    with monkeypatch.context() as patch:
        patch.setattr(ek.EkArray, "to_list", fail)
        patch.setattr(ek.EkArray, "to_numpy", fail)
        patch.setattr(ek, "synchronize", fail)
        patch.setattr(ek, "array", fail)
        patch.setattr(ek, "empty", fail)
        assert surface.extract(packed, 1e-6, env_active=env_active, particle_offsets=offsets) is batch
    batch.check()

    # Pool overflow triggers BufferError on check() cleanly
    tiny_pool = ParticleSurface(
        bounds=((-0.04,) * 3, (0.04,) * 3),
        voxel_size=0.004,
        support_radius=0.01,
        sparse=True,
        max_blocks=2,
        triangle_capacity=500,
    )
    overflow_batch = tiny_pool.extract(_array([cluster_a, cluster_b], ek.vec3, device), 1e-6)
    with pytest.raises(BufferError):
        overflow_batch.check()
