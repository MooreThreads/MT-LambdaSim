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

"""Unit and integration tests for lambdasim.gaussian SOA data, PLY loading, and ParticleEntity."""

from __future__ import annotations

import math
from pathlib import Path
import struct

import ektro as ek
import numpy as np
import pytest

import lambdasim as ls
from lambdasim.gaussian import (
    GaussianDisplayConfig,
    GaussianSplatData,
    coordinate_convention_mat44,
    is_gaussian_ply,
    load_ply,
)

_DESKTOP_PLY = Path("/home/user/Desktop/point_cloud.ply")


def _write_standard_gs_ply(
    path: Path,
    *,
    positions: np.ndarray,
    log_scales: np.ndarray,
    quats_wxyz: np.ndarray,
    logit_opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest_channel_major: np.ndarray | None = None,
) -> Path:
    n = int(positions.shape[0])
    props = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
    ]
    cols = [
        positions.astype(np.float32),
        np.zeros((n, 3), dtype=np.float32),
        sh_dc.astype(np.float32),
    ]
    if sh_rest_channel_major is not None:
        rest_flat = sh_rest_channel_major.reshape(n, -1).astype(np.float32)
        props.extend(f"f_rest_{i}" for i in range(rest_flat.shape[1]))
        cols.append(rest_flat)
    props.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    cols.extend(
        [
            logit_opacities.reshape(n, 1).astype(np.float32),
            log_scales.astype(np.float32),
            quats_wxyz.astype(np.float32),
        ]
    )
    table = np.ascontiguousarray(np.concatenate(cols, axis=1), dtype="<f4")
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *(f"property float {p}" for p in props),
        "end_header",
    ]
    with path.open("wb") as fp:
        fp.write(("\n".join(header_lines) + "\n").encode("ascii"))
        fp.write(table.tobytes())
    return path


def _pack_11_10_11(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> np.ndarray:
    ix = np.clip(np.round(nx * 2047.0), 0, 2047).astype(np.uint32)
    iy = np.clip(np.round(ny * 1023.0), 0, 1023).astype(np.uint32)
    iz = np.clip(np.round(nz * 2047.0), 0, 2047).astype(np.uint32)
    return (ix << 21) | (iy << 11) | iz


def _pack_playcanvas_quat_wxyz(wxyz: np.ndarray) -> np.ndarray:
    q = wxyz / np.linalg.norm(wxyz, axis=-1, keepdims=True)
    largest = np.argmax(np.abs(q), axis=-1)
    # Ensure largest component is positive
    signs = np.where(q[np.arange(len(q)), largest] < 0, -1.0, 1.0)
    q = q * signs[:, None]
    norm = math.sqrt(2.0) * 0.5
    packed = np.zeros(len(q), dtype=np.uint32)
    for i in range(len(q)):
        li = int(largest[i])
        rem = [q[i, j] for j in range(4) if j != li]
        c0 = int(np.clip(round((rem[0] / (2.0 * norm) + 0.5) * 1023.0), 0, 1023))
        c1 = int(np.clip(round((rem[1] / (2.0 * norm) + 0.5) * 1023.0), 0, 1023))
        c2 = int(np.clip(round((rem[2] / (2.0 * norm) + 0.5) * 1023.0), 0, 1023))
        packed[i] = (li << 30) | (c0 << 20) | (c1 << 10) | c2
    return packed


def _write_playcanvas_compressed_ply(path: Path, n_verts: int = 300) -> Path:
    n_chunks = (n_verts + 255) // 256
    chunk_dtype = np.dtype(
        [
            ("min_x", "<f4"), ("min_y", "<f4"), ("min_z", "<f4"),
            ("max_x", "<f4"), ("max_y", "<f4"), ("max_z", "<f4"),
            ("min_scale_x", "<f4"), ("min_scale_y", "<f4"), ("min_scale_z", "<f4"),
            ("max_scale_x", "<f4"), ("max_scale_y", "<f4"), ("max_scale_z", "<f4"),
            ("min_r", "<f4"), ("min_g", "<f4"), ("min_b", "<f4"),
            ("max_r", "<f4"), ("max_g", "<f4"), ("max_b", "<f4"),
        ]
    )
    chunks = np.zeros(n_chunks, dtype=chunk_dtype)
    chunks["min_x"], chunks["max_x"] = -1.0, 1.0
    chunks["min_y"], chunks["max_y"] = -2.0, 2.0
    chunks["min_z"], chunks["max_z"] = 0.0, 4.0
    chunks["min_scale_x"], chunks["max_scale_x"] = -3.0, -1.0
    chunks["min_scale_y"], chunks["max_scale_y"] = -3.0, -1.0
    chunks["min_scale_z"], chunks["max_scale_z"] = -3.0, -1.0
    chunks["min_r"], chunks["max_r"] = 0.0, 1.0
    chunks["min_g"], chunks["max_g"] = 0.0, 1.0
    chunks["min_b"], chunks["max_b"] = 0.0, 1.0

    v_dtype = np.dtype(
        [
            ("packed_position", "<u4"),
            ("packed_rotation", "<u4"),
            ("packed_scale", "<u4"),
            ("packed_color", "<u4"),
        ]
    )
    verts = np.zeros(n_verts, dtype=v_dtype)
    t = np.linspace(0.0, 1.0, n_verts, dtype=np.float32)
    verts["packed_position"] = _pack_11_10_11(t, 1.0 - t, np.full_like(t, 0.5))
    verts["packed_scale"] = _pack_11_10_11(
        np.full_like(t, 0.5), np.full_like(t, 0.5), np.full_like(t, 0.5)
    )
    # 90 deg rotation about +Z in WXYZ: (cos 45, 0, 0, sin 45)
    c45 = math.cos(math.pi / 4.0)
    s45 = math.sin(math.pi / 4.0)
    wxyz = np.tile(np.array([c45, 0.0, 0.0, s45], dtype=np.float32), (n_verts, 1))
    verts["packed_rotation"] = _pack_playcanvas_quat_wxyz(wxyz)
    verts["packed_color"] = np.full(n_verts, (255 << 24) | (128 << 16) | (0 << 8) | 204, dtype=np.uint32)

    sh_dtype = np.dtype([(f"f_rest_{i}", "u1") for i in range(9)])  # SH degree 1
    sh = np.full(n_verts, 128, dtype=sh_dtype)

    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element chunk {n_chunks}",
            *(f"property float {name}" for name in chunk_dtype.names),
            f"element vertex {n_verts}",
            *(f"property uint {name}" for name in v_dtype.names),
            f"element sh {n_verts}",
            *(f"property uchar {name}" for name in sh_dtype.names),
            "end_header",
            "",
        ]
    )
    with path.open("wb") as fp:
        fp.write(header.encode("ascii"))
        fp.write(chunks.tobytes())
        fp.write(verts.tobytes())
        fp.write(sh.tobytes())
    return path


def test_standard_ply_loading_sh_transpose_and_quaternion_xyzw(tmp_path: Path) -> None:
    n = 4
    positions = np.array(
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0], [0.0, 0.0, 0.0], [2.5, -1.5, 0.25]],
        dtype=np.float32,
    )
    log_scales = np.log(np.array([[0.1, 0.2, 0.3]] * n, dtype=np.float32))
    # Unnormalized WXYZ: w=2, x=0, y=0, z=2 -> normalized XYZW = (0, 0, sqrt(2)/2, sqrt(2)/2)
    quats_wxyz = np.array([[2.0, 0.0, 0.0, 2.0]] * n, dtype=np.float32)
    logit_opacities = np.array([0.0, 2.0, -2.0, 5.0], dtype=np.float32)
    sh_dc = np.array([[0.5, -0.25, 0.1]] * n, dtype=np.float32)

    # Channel-major (N, 3, 15): encode unique values channel*100 + basis_k
    sh_rest_cm = np.zeros((n, 3, 15), dtype=np.float32)
    for ch in range(3):
        for k in range(15):
            sh_rest_cm[:, ch, k] = float(ch * 100 + k)

    ply_path = _write_standard_gs_ply(
        tmp_path / "synthetic_sh3.ply",
        positions=positions,
        log_scales=log_scales,
        quats_wxyz=quats_wxyz,
        logit_opacities=logit_opacities,
        sh_dc=sh_dc,
        sh_rest_channel_major=sh_rest_cm,
    )

    assert is_gaussian_ply(ply_path)
    splat = load_ply(ply_path)
    assert isinstance(splat, GaussianSplatData)
    assert splat.count == n
    assert splat.sh_degree == 3
    assert splat.sh_rest_count == 15
    assert splat.device == "cpu"

    np.testing.assert_allclose(splat.positions.numpy(), positions, atol=1e-6)
    np.testing.assert_allclose(splat.scales.numpy(), np.exp(log_scales), atol=1e-6)
    expected_xyzw = np.array([[0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]] * n, dtype=np.float32)
    np.testing.assert_allclose(splat.rotations.numpy(), expected_xyzw, atol=1e-6)
    expected_opa = 1.0 / (1.0 + np.exp(-logit_opacities))
    np.testing.assert_allclose(splat.opacities.numpy(), expected_opa, atol=1e-6)
    np.testing.assert_allclose(splat.sh_dc.numpy(), sh_dc, atol=1e-6)

    # Basis-major (N, 15, 3): sh_rest[i, k, ch] == ch*100 + k
    assert splat.sh_rest is not None
    sh_rest_np = splat.sh_rest.numpy()
    assert sh_rest_np.shape == (n, 15, 3)
    for ch in range(3):
        for k in range(15):
            assert sh_rest_np[0, k, ch] == pytest.approx(float(ch * 100 + k))

    # Truncating SH3 -> SH1 must keep first 3 bases of EACH channel (R, G, B), not 9 of R!
    splat_sh1 = load_ply(ply_path, max_sh_degree=1)
    assert splat_sh1.sh_degree == 1
    assert splat_sh1.sh_rest is not None
    sh1_np = splat_sh1.sh_rest.numpy()
    assert sh1_np.shape == (n, 3, 3)
    for ch in range(3):
        for k in range(3):
            assert sh1_np[0, k, ch] == pytest.approx(float(ch * 100 + k))

    # Truncating to SH0 drops sh_rest cleanly
    splat_sh0 = load_ply(ply_path, max_sh_degree=0)
    assert splat_sh0.sh_degree == 0
    assert splat_sh0.sh_rest is None


def test_playcanvas_compressed_ply_loading(tmp_path: Path) -> None:
    ply_path = _write_playcanvas_compressed_ply(tmp_path / "compressed.ply", n_verts=300)
    assert is_gaussian_ply(ply_path)

    splat = load_ply(ply_path)
    assert splat.count == 300
    assert splat.sh_degree == 1
    assert splat.sh_rest is not None and tuple(splat.sh_rest.shape) == (300, 3, 3)
    pos = splat.positions.numpy()
    assert pos[0] == pytest.approx([-1.0, 2.0, 2.0], abs=2e-3)
    assert pos[-1] == pytest.approx([1.0, -2.0, 2.0], abs=2e-3)
    # 90 deg about Z -> XYZW = (0, 0, sin 45, cos 45)
    rot = splat.rotations.numpy()
    expected = np.array([0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)], dtype=np.float32)
    np.testing.assert_allclose(np.abs(rot[0]), expected, atol=3e-3)
    np.testing.assert_allclose(splat.opacities.numpy(), 204.0 / 255.0, atol=1e-4)


def test_non_finite_and_min_opacity_filtering_and_invalid_ply(tmp_path: Path) -> None:
    positions = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    log_scales = np.zeros((3, 3), dtype=np.float32)
    quats_wxyz = np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)
    logit_opa = np.array([-10.0, 0.0, 4.0], dtype=np.float32)
    sh_dc = np.zeros((3, 3), dtype=np.float32)

    ply_path = _write_standard_gs_ply(
        tmp_path / "dirty.ply",
        positions=positions,
        log_scales=log_scales,
        quats_wxyz=quats_wxyz,
        logit_opacities=logit_opa,
        sh_dc=sh_dc,
    )

    with pytest.raises(ValueError, match="non-finite"):
        load_ply(ply_path, drop_non_finite=False)

    filtered = load_ply(ply_path, min_opacity=0.1, drop_non_finite=True)
    assert filtered.count == 1
    assert filtered.metadata["dropped_non_finite"] == 1
    assert filtered.metadata["dropped_opacity"] == 1
    np.testing.assert_allclose(filtered.positions.numpy(), [[1.0, 0.0, 0.0]])

    # Ordinary point-cloud PLY must be rejected clearly
    plain_ply = tmp_path / "plain_points.ply"
    plain_ply.write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        b"property float x\nproperty float y\nproperty float z\nend_header\n"
        + struct.pack("<3f", 1.0, 2.0, 3.0)
    )
    assert not is_gaussian_ply(plain_ply)
    with pytest.raises(ValueError, match="not a supported 3DGS layout"):
        load_ply(plain_ply)


def test_scene_add_particles_gaussian_finalize_and_save_usd_guard(tmp_path: Path) -> None:
    ply_path = _write_standard_gs_ply(
        tmp_path / "room.ply",
        positions=np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]], dtype=np.float32),
        log_scales=np.full((2, 3), -2.0, dtype=np.float32),
        quats_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=np.float32),
        logit_opacities=np.array([3.0, 3.0], dtype=np.float32),
        sh_dc=np.zeros((2, 3), dtype=np.float32),
    )

    scene = ls.Scene(num_envs=1)
    # 1. Both add_particles(..., solver=None, render_mode="gaussian") and add_gaussian return ParticleEntity
    gs1 = scene.add_particles(ply_path, solver=None, name="gs_one", render_mode="gaussian")
    gs2 = scene.add_gaussian(ply_path, name="gs_two", pos=(1.0, 0.0, 0.0), scale=2.0)
    assert isinstance(gs1, ls.ParticleEntity)
    assert isinstance(gs2, ls.ParticleEntity)
    assert gs1.render_mode == "gaussian"
    # Cached through AssetRegistry -> shared identical GaussianSplatData
    assert gs1.splat_data is gs2.splat_data

    # Non-gaussian particles without solver must still raise
    with pytest.raises(ValueError, match="requires solver"):
        scene.add_particles(object(), solver=None, render_mode="particles")

    # Coordinate convention transforms are proper SO(3) rotations
    for conv in ("none", "opencv_to_zup", "yup_to_zup"):
        mat = coordinate_convention_mat44(conv)
        rot = ek.mat33([[mat[r, c] for c in range(3)] for r in range(3)])
        assert float(ek.math.determinant(rot)) == pytest.approx(1.0, abs=1e-6)

    # Zero-COW root transform updates world_bounds and notifies subscribers
    pose_events: list[tuple[object, object]] = []
    gs1.subscribe_pose_changed(lambda ent, nodes: pose_events.append((ent, nodes)))
    prev_rev = gs1.transform_revision
    gs1.set_world_xform(
        ek.math.transform_compose(ek.vec3(10.0, 0.0, 0.0), ek.quat(0.0, 0.0, 0.0, 1.0), ek.vec3(1.0, 1.0, 1.0))
    )
    assert gs1.transform_revision == prev_rev + 1
    assert len(pose_events) == 1
    bounds = gs1.world_bounds
    assert bounds is not None
    assert float(bounds.min[0]) == pytest.approx(10.0)
    assert float(bounds.max[0]) == pytest.approx(12.0)

    # Static get_positions works without finalize
    pos_arr = gs1.get_positions()
    assert pos_arr is gs1.splat_data.positions

    # save_usd explicitly fails fast with NotImplementedError
    with pytest.raises(NotImplementedError, match="3DGS"):
        scene.save_usd(tmp_path / "scene.usda")

    # Mixed scene with kinematic rigid box finalizes cleanly without complaining about missing particle solver
    scene.add_box(half_extents=(0.1, 0.1, 0.1), name="cube", pos=(0.0, 0.0, 0.1), physics=False)
    scene.finalize(device="cpu")
    scene.close()


@pytest.mark.skipif(not _DESKTOP_PLY.is_file(), reason="Desktop point_cloud.ply not present")
def test_real_desktop_point_cloud_ply() -> None:
    assert ls.gaussian.is_gaussian_ply(_DESKTOP_PLY)
    splat = ls.gaussian.load_ply(_DESKTOP_PLY)
    assert splat.count == 722432
    assert splat.sh_degree == 3
    assert splat.sh_rest is not None and tuple(splat.sh_rest.shape) == (722432, 15, 3)
    # Robust core_aabb must be significantly tighter than full local_aabb containing floaters
    full_span = float(splat.local_aabb.max[0] - splat.local_aabb.min[0])
    core_span = float(splat.core_aabb.max[0] - splat.core_aabb.min[0])
    assert core_span < full_span * 0.5

    splat_sh0 = ls.gaussian.load_ply(_DESKTOP_PLY, max_sh_degree=0, min_opacity=1.0 / 255.0)
    assert splat_sh0.sh_degree == 0
    assert splat_sh0.sh_rest is None
    assert splat_sh0.count < splat.count


def test_dynamic_gaussian_buffer_reuse_2x_growth_and_zero_copy_edit_particles(tmp_path: Path) -> None:
    scene = ls.Scene(num_envs=1)
    particles = scene.add_particles(
        None,
        solver=None,
        render_mode="gaussian",
        capacity=8,
        sh_degree=1,
        name="live_gs",
    )
    assert particles.splat_buffer is not None
    assert particles.splat_data is particles.splat_buffer
    assert particles.splat_data.count == 0
    assert particles.particle_capacity == 8
    assert particles.world_bounds is None

    events: list[int] = []
    particles.subscribe_particles_changed(lambda ent: events.append(ent.data_revision))
    buf = particles.splat_buffer
    orig_pos_ptr = int(buf._positions.ptr)
    orig_rot_ptr = int(buf._rotations.ptr)
    orig_sh_rest_ptr = int(buf._sh_rest.ptr)

    # 1. Zero-copy edit_particles within pre-allocated capacity (0 -> 5)
    with particles.edit_particles(count=5) as view:
        assert view.count == 5
        assert view.capacity == 8
        assert view.positions.is_view
        assert int(view.positions.ptr) == orig_pos_ptr
        view.positions_np[:] = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 2, 3]], dtype=np.float32,
        )
        view.scales_np[:] = 0.1
        view.rotations_np[:] = np.array([0, 0, 0, 1], dtype=np.float32)
        view.opacities_np[:] = 0.9
        view.sh_dc_np[:] = 0.0
        assert view.sh_rest_np is not None and view.sh_rest_np.shape == (5, 3, 3)
        view.sh_rest_np[:] = 0.25

    # Closed view cannot be accessed after exiting context
    with pytest.raises(RuntimeError, match="exiting"):
        _ = view.positions

    assert particles.data_revision == 1
    assert events == [1]
    assert particles.splat_data.count == 5
    assert int(buf._positions.ptr) == orig_pos_ptr
    assert particles.world_bounds is not None
    assert float(particles.world_bounds.max[2]) == pytest.approx(3.0)

    # 2. Partial column update (count unchanged): only positions revision advances, sh_rest untouched
    sh_rest_rev_before = buf.column_revisions["sh_rest"]
    new_pos = np.full((5, 3), 2.0, dtype=np.float32)
    particles.update_particles(positions=new_pos)
    assert particles.data_revision == 2
    assert buf.column_revisions["positions"] == 2
    assert buf.column_revisions["sh_rest"] == sh_rest_rev_before
    assert buf.dirty_columns == frozenset({"positions"})
    assert int(buf._positions.ptr) == orig_pos_ptr
    assert int(buf._rotations.ptr) == orig_rot_ptr
    assert int(buf._sh_rest.ptr) == orig_sh_rest_ptr
    # update_bounds defaulted to False -> bounds unchanged until explicitly requested
    assert float(particles.world_bounds.max[2]) == pytest.approx(3.0)
    particles.update_particles(positions=new_pos, update_bounds=True)
    assert float(particles.world_bounds.min[0]) == pytest.approx(2.0)

    # 3. Shrink (5 -> 3) and grow up to capacity (3 -> 8): still zero reallocation
    with particles.edit_particles(count=3) as view:
        assert int(view.positions.ptr) == orig_pos_ptr
    assert particles.splat_data.count == 3
    assert particles.particle_capacity == 8

    with particles.edit_particles(count=8) as view:
        assert int(view.positions.ptr) == orig_pos_ptr
        view.positions_np[3:] = 4.0
        view.scales_np[3:] = 0.2
        view.rotations_np[3:] = np.array([0, 0, 0, 1], dtype=np.float32)
        view.opacities_np[3:] = 0.8
        view.sh_dc_np[3:] = 0.0
    assert particles.splat_data.count == 8
    assert particles.particle_capacity == 8
    assert int(buf._positions.ptr) == orig_pos_ptr

    # 4. Exceeding capacity (8 -> 9) triggers exact 2x growth (capacity == 16) preserving existing prefix
    with particles.edit_particles(count=9) as view:
        assert view.capacity == 16
        assert np.allclose(view.positions_np[:3], 2.0)
        view.positions_np[8] = np.array([9.0, 9.0, 9.0], dtype=np.float32)
        view.scales_np[8] = np.array([0.1, 0.1, 0.1], dtype=np.float32)
        view.rotations_np[8] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        view.opacities_np[8] = 0.95
        view.sh_dc_np[8] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    assert particles.splat_data.count == 9
    assert particles.particle_capacity == 16
    assert np.allclose(particles.get_positions().numpy()[8], [9.0, 9.0, 9.0])

    # 5. Static shared Asset lazily promotes to private buffer without mutating sibling entity
    ply_path = _write_standard_gs_ply(
        tmp_path / "shared.ply",
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        log_scales=np.full((2, 3), -2.0, dtype=np.float32),
        quats_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=np.float32),
        logit_opacities=np.array([2.0, 2.0], dtype=np.float32),
        sh_dc=np.zeros((2, 3), dtype=np.float32),
    )
    gs_a = scene.add_gaussian(ply_path, name="shared_a")
    gs_b = scene.add_gaussian(ply_path, name="shared_b")
    assert gs_a.splat_data is gs_b.splat_data
    gs_a.update_particles(positions=np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=np.float32))
    assert gs_a.splat_data is not gs_b.splat_data
    assert np.allclose(gs_a.get_positions().numpy()[0], [5.0, 0.0, 0.0])
    assert np.allclose(gs_b.get_positions().numpy()[0], [0.0, 0.0, 0.0])

    # 6. Solver-managed ParticleEntity refuses edit_particles / update_particles
    fake_solver = object()
    solver_particles = scene.add_particles(object(), solver=fake_solver, name="solver_pts")
    with pytest.raises(RuntimeError, match="solver-managed"):
        with solver_particles.edit_particles(count=1):
            pass
    with pytest.raises(RuntimeError, match="solver-managed"):
        solver_particles.update_particles(positions=np.zeros((1, 3), dtype=np.float32))

    # 7. Dynamic empty gaussian entity still fails fast on save_usd
    with pytest.raises(NotImplementedError, match="3DGS"):
        scene.save_usd(tmp_path / "dynamic.usda")
    scene.close()
