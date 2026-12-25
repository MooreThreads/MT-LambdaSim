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

"""Fast, zero-GPL-dependency PLY reader for standard and PlayCanvas-compressed 3DGS files."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import BinaryIO

import ektro as ek
import numpy as np

from lambdasim.gaussian.data import (
    GaussianSplatData,
    compute_gaussian_aabbs,
    sh_rest_count_for_degree,
)

_SH_C0 = 0.28209479177387814
_PLAYCANVAS_CHUNK_SIZE = 256
_MAX_HEADER_BYTES = 1024 * 1024  # 1 MiB safety limit for ASCII PLY headers

_PLY_TYPE_TO_NP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

_REQUIRED_STANDARD_FIELDS = (
    "x",
    "y",
    "z",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
    "opacity",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
)

_REQUIRED_COMPRESSED_CHUNK_FIELDS = (
    "min_x",
    "min_y",
    "min_z",
    "max_x",
    "max_y",
    "max_z",
    "min_scale_x",
    "min_scale_y",
    "min_scale_z",
    "max_scale_x",
    "max_scale_y",
    "max_scale_z",
)

_REQUIRED_COMPRESSED_VERTEX_FIELDS = (
    "packed_position",
    "packed_rotation",
    "packed_scale",
    "packed_color",
)

_SH_DEGREE_BY_REST_CHANNELS = {0: 0, 9: 1, 24: 2, 45: 3}


@dataclass(frozen=True, slots=True)
class _PlyElement:
    name: str
    count: int
    properties: tuple[tuple[str, str], ...]  # (prop_name, ply_type)

    @property
    def prop_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.properties)


@dataclass(frozen=True, slots=True)
class _PlyHeader:
    fmt: str  # "binary_little_endian", "binary_big_endian", "ascii"
    elements: tuple[_PlyElement, ...]
    data_offset: int

    def element(self, name: str) -> _PlyElement | None:
        for elem in self.elements:
            if elem.name == name:
                return elem
        return None


def _parse_ply_header(stream: BinaryIO, path: Path) -> _PlyHeader:
    first_line = stream.readline(64)
    if first_line.strip() != b"ply":
        raise ValueError(f"not a PLY file (missing 'ply' magic): {path}")

    fmt: str | None = None
    elements: list[tuple[str, int, list[tuple[str, str]]]] = []
    read_bytes = len(first_line)

    while True:
        raw_line = stream.readline(4096)
        if not raw_line:
            raise ValueError(f"truncated PLY header (missing 'end_header'): {path}")
        read_bytes += len(raw_line)
        if read_bytes > _MAX_HEADER_BYTES:
            raise ValueError(f"PLY header exceeds {_MAX_HEADER_BYTES} bytes: {path}")

        line = raw_line.decode("ascii", errors="strict").strip()
        if not line or line.startswith("comment") or line.startswith("obj_info"):
            continue
        if line == "end_header":
            break

        tokens = line.split()
        keyword = tokens[0]
        if keyword == "format":
            if len(tokens) < 3:
                raise ValueError(f"malformed PLY format line {line!r}: {path}")
            fmt = tokens[1]
            if fmt not in ("binary_little_endian", "binary_big_endian", "ascii"):
                raise ValueError(f"unsupported PLY format {fmt!r}: {path}")
        elif keyword == "element":
            if len(tokens) != 3:
                raise ValueError(f"malformed PLY element line {line!r}: {path}")
            count = int(tokens[2])
            if count < 0:
                raise ValueError(f"negative element count in PLY header: {line!r}")
            elements.append((tokens[1], count, []))
        elif keyword == "property":
            if not elements:
                raise ValueError(f"PLY property declared before any element: {line!r}")
            if len(tokens) >= 2 and tokens[1] == "list":
                raise ValueError(f"list properties are not supported in 3DGS PLY files: {line!r}")
            if len(tokens) != 3:
                raise ValueError(f"malformed PLY property line {line!r}: {path}")
            ply_type, prop_name = tokens[1], tokens[2]
            if ply_type not in _PLY_TYPE_TO_NP:
                raise ValueError(f"unsupported PLY property type {ply_type!r}: {path}")
            elements[-1][2].append((prop_name, ply_type))
        else:
            raise ValueError(f"unknown PLY header directive {line!r}: {path}")

    if fmt is None:
        raise ValueError(f"PLY header missing 'format' declaration: {path}")
    return _PlyHeader(
        fmt=fmt,
        elements=tuple(_PlyElement(name, count, tuple(props)) for name, count, props in elements),
        data_offset=stream.tell(),
    )


def _detect_layout(header: _PlyHeader) -> str | None:
    vertex = header.element("vertex")
    if vertex is None:
        return None
    v_names = set(vertex.prop_names)
    if all(field in v_names for field in _REQUIRED_STANDARD_FIELDS):
        return "standard"
    chunk = header.element("chunk")
    if (
        chunk is not None
        and all(field in v_names for field in _REQUIRED_COMPRESSED_VERTEX_FIELDS)
        and all(field in set(chunk.prop_names) for field in _REQUIRED_COMPRESSED_CHUNK_FIELDS)
    ):
        return "playcanvas_compressed"
    return None


def is_gaussian_ply(path: str | Path) -> bool:
    """Sniff only the ASCII PLY header to test whether ``path`` is a supported 3DGS PLY file."""
    file_path = Path(path).expanduser()
    if not file_path.is_file() or file_path.suffix.casefold() != ".ply":
        return False
    try:
        with file_path.open("rb") as stream:
            header = _parse_ply_header(stream, file_path)
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return _detect_layout(header) is not None


def _endian_prefix(fmt: str) -> str:
    if fmt == "binary_little_endian":
        return "<"
    if fmt == "binary_big_endian":
        return ">"
    raise ValueError(f"expected binary PLY format, got {fmt!r}")


def _infer_sh_degree_from_rest_names(prop_names: tuple[str, ...]) -> tuple[int, tuple[int, ...]]:
    rest_indices: list[tuple[int, int]] = []
    for idx, name in enumerate(prop_names):
        if name.startswith("f_rest_"):
            suffix = name[7:]
            if suffix.isdigit():
                rest_indices.append((int(suffix), idx))
    if not rest_indices:
        return 0, ()
    rest_indices.sort(key=lambda item: item[0])
    expected_ids = list(range(len(rest_indices)))
    if [item[0] for item in rest_indices] != expected_ids:
        raise ValueError(f"non-contiguous f_rest_* properties in 3DGS PLY (found {len(rest_indices)} fields)")
    degree = _SH_DEGREE_BY_REST_CHANNELS.get(len(rest_indices))
    if degree is None:
        raise ValueError(
            f"unsupported f_rest_* count {len(rest_indices)}; expected one of {sorted(_SH_DEGREE_BY_REST_CHANNELS)}"
        )
    return degree, tuple(item[1] for item in rest_indices)


def _read_element_structured(
    stream: BinaryIO,
    elem: _PlyElement,
    fmt: str,
    path: Path,
) -> np.ndarray:
    if fmt == "ascii":
        rows = []
        n_cols = len(elem.properties)
        for _ in range(elem.count):
            line = stream.readline()
            if not line:
                raise ValueError(f"truncated ASCII PLY element {elem.name!r}: {path}")
            parts = line.decode("ascii").split()
            if len(parts) < n_cols:
                raise ValueError(f"short ASCII PLY row in element {elem.name!r}: {path}")
            rows.append(tuple(float(parts[i]) for i in range(n_cols)))
        dtype = np.dtype([(name, "<" + _PLY_TYPE_TO_NP[ptype]) for name, ptype in elem.properties])
        return np.array(rows, dtype=dtype)

    prefix = _endian_prefix(fmt)
    dtype = np.dtype([(name, prefix + _PLY_TYPE_TO_NP[ptype]) for name, ptype in elem.properties])
    data = np.fromfile(stream, dtype=dtype, count=elem.count)
    if data.shape[0] != elem.count:
        raise ValueError(
            f"truncated PLY element {elem.name!r} in {path}: expected {elem.count} records, read {data.shape[0]}"
        )
    return data


def _skip_element_bytes(stream: BinaryIO, elem: _PlyElement, fmt: str, path: Path) -> None:
    if fmt == "ascii":
        for _ in range(elem.count):
            if not stream.readline():
                raise ValueError(f"truncated ASCII PLY element {elem.name!r}: {path}")
        return
    prefix = _endian_prefix(fmt)
    dtype = np.dtype([(name, prefix + _PLY_TYPE_TO_NP[ptype]) for name, ptype in elem.properties])
    stream.seek(dtype.itemsize * elem.count, 1)


def _finalize_soa(
    *,
    positions: np.ndarray,
    scales: np.ndarray,
    rotations_xyzw: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray | None,
    sh_degree: int,
    min_opacity: float,
    drop_non_finite: bool,
    device: str,
    source_path: Path,
    source_layout: str,
) -> GaussianSplatData:
    n_raw = int(positions.shape[0])
    if n_raw == 0:
        raise ValueError(f"3DGS PLY contains zero vertices: {source_path}")

    quat_norms = np.linalg.norm(rotations_xyzw, axis=-1)
    finite_mask = (
        np.all(np.isfinite(positions), axis=-1)
        & np.all(np.isfinite(scales), axis=-1)
        & np.all(scales > 0.0, axis=-1)
        & np.all(np.isfinite(rotations_xyzw), axis=-1)
        & np.isfinite(quat_norms)
        & (quat_norms > 1.0e-12)
        & np.isfinite(opacities)
        & np.all(np.isfinite(sh_dc), axis=-1)
    )
    if sh_rest is not None:
        finite_mask &= np.all(np.isfinite(sh_rest), axis=(1, 2))

    dropped_non_finite = int(n_raw - np.count_nonzero(finite_mask))
    if dropped_non_finite > 0 and not drop_non_finite:
        raise ValueError(f"3DGS PLY contains {dropped_non_finite} non-finite or degenerate splats: {source_path}")

    keep_mask = finite_mask
    if min_opacity > 0.0:
        opacity_mask = opacities >= float(min_opacity)
        dropped_opacity = int(np.count_nonzero(finite_mask & ~opacity_mask))
        keep_mask = finite_mask & opacity_mask
    else:
        dropped_opacity = 0

    kept = int(np.count_nonzero(keep_mask))
    if kept == 0:
        raise ValueError(
            f"no valid splats remain after filtering {source_path} "
            f"(raw={n_raw}, dropped_non_finite={dropped_non_finite}, dropped_opacity={dropped_opacity})"
        )

    if kept != n_raw:
        positions = np.ascontiguousarray(positions[keep_mask], dtype=np.float32)
        scales = np.ascontiguousarray(scales[keep_mask], dtype=np.float32)
        rotations_xyzw = np.ascontiguousarray(rotations_xyzw[keep_mask], dtype=np.float32)
        quat_norms = quat_norms[keep_mask]
        opacities = np.ascontiguousarray(opacities[keep_mask], dtype=np.float32)
        sh_dc = np.ascontiguousarray(sh_dc[keep_mask], dtype=np.float32)
        if sh_rest is not None:
            sh_rest = np.ascontiguousarray(sh_rest[keep_mask], dtype=np.float32)
    else:
        positions = np.ascontiguousarray(positions, dtype=np.float32)
        scales = np.ascontiguousarray(scales, dtype=np.float32)
        rotations_xyzw = np.ascontiguousarray(rotations_xyzw, dtype=np.float32)
        opacities = np.ascontiguousarray(opacities, dtype=np.float32)
        sh_dc = np.ascontiguousarray(sh_dc, dtype=np.float32)
        if sh_rest is not None:
            sh_rest = np.ascontiguousarray(sh_rest, dtype=np.float32)

    rotations_xyzw = np.ascontiguousarray(rotations_xyzw / quat_norms[:, None], dtype=np.float32)
    local_aabb, core_aabb = compute_gaussian_aabbs(positions)

    return GaussianSplatData(
        positions=ek.array(positions, dtype=ek.vec3f, device=device),
        scales=ek.array(scales, dtype=ek.vec3f, device=device),
        rotations=ek.array(rotations_xyzw, dtype=ek.quatf, device=device),
        opacities=ek.array(opacities, dtype=ek.float32, device=device),
        sh_dc=ek.array(sh_dc, dtype=ek.vec3f, device=device),
        sh_rest=None if sh_rest is None else ek.array(sh_rest, dtype=ek.float32, device=device),
        sh_degree=sh_degree,
        local_aabb=local_aabb,
        core_aabb=core_aabb,
        device=device,
        metadata={
            "source_path": str(source_path),
            "source_layout": source_layout,
            "raw_count": n_raw,
            "dropped_non_finite": dropped_non_finite,
            "dropped_opacity": dropped_opacity,
            "min_opacity": float(min_opacity),
        },
    )


def _load_standard_ply(
    stream: BinaryIO,
    header: _PlyHeader,
    path: Path,
    *,
    max_sh_degree: int | None,
    min_opacity: float,
    drop_non_finite: bool,
    device: str,
) -> GaussianSplatData:
    vertex = header.element("vertex")
    assert vertex is not None
    for elem in header.elements:
        if elem.name == "vertex":
            break
        _skip_element_bytes(stream, elem, header.fmt, path)

    prop_names = vertex.prop_names
    file_sh_degree, rest_col_indices = _infer_sh_degree_from_rest_names(prop_names)
    target_sh_degree = file_sh_degree if max_sh_degree is None else min(file_sh_degree, max_sh_degree)
    target_k = sh_rest_count_for_degree(target_sh_degree)
    file_k = sh_rest_count_for_degree(file_sh_degree)

    all_f32_le = header.fmt == "binary_little_endian" and all(
        _PLY_TYPE_TO_NP[ptype] == "f4" for _, ptype in vertex.properties
    )

    if all_f32_le:
        n_cols = len(vertex.properties)
        raw_flat = np.fromfile(stream, dtype="<f4", count=vertex.count * n_cols)
        if raw_flat.size != vertex.count * n_cols:
            raise ValueError(
                f"truncated PLY vertex payload in {path}: expected {vertex.count} vertices"
            )
        mat = raw_flat.reshape(vertex.count, n_cols)
        col = {name: idx for idx, name in enumerate(prop_names)}

        positions = np.ascontiguousarray(mat[:, (col["x"], col["y"], col["z"])], dtype=np.float32)
        raw_scales = mat[:, (col["scale_0"], col["scale_1"], col["scale_2"])]
        scales = np.exp(raw_scales, dtype=np.float32)
        # Inria 3DGS PLY stores rot_0..3 as WXYZ; LambdaSim/Ektro contract is XYZW.
        rotations_xyzw = np.ascontiguousarray(
            mat[:, (col["rot_1"], col["rot_2"], col["rot_3"], col["rot_0"])],
            dtype=np.float32,
        )
        raw_opacity = mat[:, col["opacity"]].astype(np.float32, copy=False)
        opacities = np.empty_like(raw_opacity)
        finite_opa = np.isfinite(raw_opacity)
        opacities[~finite_opa] = np.nan
        clipped = np.clip(raw_opacity[finite_opa], -88.0, 88.0)
        opacities[finite_opa] = 1.0 / (1.0 + np.exp(-clipped))

        sh_dc = np.ascontiguousarray(
            mat[:, (col["f_dc_0"], col["f_dc_1"], col["f_dc_2"])],
            dtype=np.float32,
        )
        if target_k == 0:
            sh_rest = None
        else:
            start = rest_col_indices[0]
            contiguous = rest_col_indices == tuple(range(start, start + len(rest_col_indices)))
            raw_rest = mat[:, start : start + len(rest_col_indices)] if contiguous else mat[:, rest_col_indices]
            # Channel-major (N, 3, K_file) -> slice to K_target -> basis-major (N, K_target, 3)
            sh_rest = np.ascontiguousarray(
                raw_rest.reshape(vertex.count, 3, file_k)[:, :, :target_k].transpose(0, 2, 1),
                dtype=np.float32,
            )
    else:
        raw = _read_element_structured(stream, vertex, header.fmt, path)
        positions = np.stack([raw["x"], raw["y"], raw["z"]], axis=-1).astype(np.float32, copy=False)
        raw_scales = np.stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]], axis=-1).astype(
            np.float32, copy=False
        )
        scales = np.exp(raw_scales, dtype=np.float32)
        rotations_xyzw = np.stack([raw["rot_1"], raw["rot_2"], raw["rot_3"], raw["rot_0"]], axis=-1).astype(
            np.float32, copy=False
        )
        raw_opacity = raw["opacity"].astype(np.float32, copy=False)
        opacities = np.empty_like(raw_opacity)
        finite_opa = np.isfinite(raw_opacity)
        opacities[~finite_opa] = np.nan
        clipped = np.clip(raw_opacity[finite_opa], -88.0, 88.0)
        opacities[finite_opa] = 1.0 / (1.0 + np.exp(-clipped))
        sh_dc = np.stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]], axis=-1).astype(np.float32, copy=False)
        if target_k == 0:
            sh_rest = None
        else:
            rest_names = [prop_names[idx] for idx in rest_col_indices]
            raw_rest = np.stack([raw[name] for name in rest_names], axis=-1).astype(np.float32, copy=False)
            sh_rest = np.ascontiguousarray(
                raw_rest.reshape(vertex.count, 3, file_k)[:, :, :target_k].transpose(0, 2, 1),
                dtype=np.float32,
            )

    return _finalize_soa(
        positions=positions,
        scales=scales,
        rotations_xyzw=rotations_xyzw,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        sh_degree=target_sh_degree,
        min_opacity=min_opacity,
        drop_non_finite=drop_non_finite,
        device=device,
        source_path=path,
        source_layout="standard_ply",
    )


def _unpack_11_10_11(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = ((packed >> 21) & 0x7FF).astype(np.float32) / 2047.0
    y = ((packed >> 11) & 0x3FF).astype(np.float32) / 1023.0
    z = (packed & 0x7FF).astype(np.float32) / 2047.0
    return x, y, z


def _unpack_playcanvas_quaternions_xyzw(packed: np.ndarray) -> np.ndarray:
    """Decode PlayCanvas smallest-three packed uint32 quaternions into unit XYZW float32 (N, 4)."""
    n = packed.shape[0]
    largest = (packed >> 30) & 0x3
    norm = math.sqrt(2.0) * 0.5  # 1 / sqrt(2)
    c0 = (((packed >> 20) & 0x3FF).astype(np.float32) / 1023.0 - 0.5) * (2.0 * norm)
    c1 = (((packed >> 10) & 0x3FF).astype(np.float32) / 1023.0 - 0.5) * (2.0 * norm)
    c2 = ((packed & 0x3FF).astype(np.float32) / 1023.0 - 0.5) * (2.0 * norm)
    missing = np.sqrt(np.clip(1.0 - (c0 * c0 + c1 * c1 + c2 * c2), 0.0, 1.0))

    # PlayCanvas component index order is (w, x, y, z) = (0, 1, 2, 3)
    wxyz = np.empty((n, 4), dtype=np.float32)
    m0 = largest == 0
    m1 = largest == 1
    m2 = largest == 2
    m3 = largest == 3

    wxyz[m0, 0], wxyz[m0, 1], wxyz[m0, 2], wxyz[m0, 3] = missing[m0], c0[m0], c1[m0], c2[m0]
    wxyz[m1, 0], wxyz[m1, 1], wxyz[m1, 2], wxyz[m1, 3] = c0[m1], missing[m1], c1[m1], c2[m1]
    wxyz[m2, 0], wxyz[m2, 1], wxyz[m2, 2], wxyz[m2, 3] = c0[m2], c1[m2], missing[m2], c2[m2]
    wxyz[m3, 0], wxyz[m3, 1], wxyz[m3, 2], wxyz[m3, 3] = c0[m3], c1[m3], c2[m3], missing[m3]

    return np.ascontiguousarray(wxyz[:, (1, 2, 3, 0)], dtype=np.float32)


def _load_playcanvas_compressed_ply(
    stream: BinaryIO,
    header: _PlyHeader,
    path: Path,
    *,
    max_sh_degree: int | None,
    min_opacity: float,
    drop_non_finite: bool,
    device: str,
) -> GaussianSplatData:
    elements_data: dict[str, np.ndarray] = {}
    for elem in header.elements:
        if elem.name in ("chunk", "vertex", "sh"):
            elements_data[elem.name] = _read_element_structured(stream, elem, header.fmt, path)
        else:
            _skip_element_bytes(stream, elem, header.fmt, path)

    chunks = elements_data["chunk"]
    verts = elements_data["vertex"]
    n_verts = int(verts.shape[0])
    n_chunks = int(chunks.shape[0])
    expected_chunks = (n_verts + _PLAYCANVAS_CHUNK_SIZE - 1) // _PLAYCANVAS_CHUNK_SIZE
    if n_chunks < expected_chunks:
        raise ValueError(
            f"PlayCanvas compressed PLY has {n_chunks} chunks, need at least {expected_chunks} for {n_verts} vertices"
        )
    chunk_ids = np.arange(n_verts, dtype=np.int64) // _PLAYCANVAS_CHUNK_SIZE

    px, py, pz = _unpack_11_10_11(verts["packed_position"].astype(np.uint32, copy=False))
    positions = np.stack(
        [
            chunks["min_x"][chunk_ids] + px * (chunks["max_x"][chunk_ids] - chunks["min_x"][chunk_ids]),
            chunks["min_y"][chunk_ids] + py * (chunks["max_y"][chunk_ids] - chunks["min_y"][chunk_ids]),
            chunks["min_z"][chunk_ids] + pz * (chunks["max_z"][chunk_ids] - chunks["min_z"][chunk_ids]),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)

    sx, sy, sz = _unpack_11_10_11(verts["packed_scale"].astype(np.uint32, copy=False))
    log_scales = np.stack(
        [
            chunks["min_scale_x"][chunk_ids]
            + sx * (chunks["max_scale_x"][chunk_ids] - chunks["min_scale_x"][chunk_ids]),
            chunks["min_scale_y"][chunk_ids]
            + sy * (chunks["max_scale_y"][chunk_ids] - chunks["min_scale_y"][chunk_ids]),
            chunks["min_scale_z"][chunk_ids]
            + sz * (chunks["max_scale_z"][chunk_ids] - chunks["min_scale_z"][chunk_ids]),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)
    scales = np.exp(log_scales, dtype=np.float32)

    rotations_xyzw = _unpack_playcanvas_quaternions_xyzw(verts["packed_rotation"].astype(np.uint32, copy=False))

    packed_color = verts["packed_color"].astype(np.uint32, copy=False)
    r_u = ((packed_color >> 24) & 0xFF).astype(np.float32) / 255.0
    g_u = ((packed_color >> 16) & 0xFF).astype(np.float32) / 255.0
    b_u = ((packed_color >> 8) & 0xFF).astype(np.float32) / 255.0
    opacities = (packed_color & 0xFF).astype(np.float32) / 255.0

    chunk_fields = set(chunks.dtype.names or ())
    if {"min_r", "max_r", "min_g", "max_g", "min_b", "max_b"} <= chunk_fields:
        r_lin = chunks["min_r"][chunk_ids] + r_u * (chunks["max_r"][chunk_ids] - chunks["min_r"][chunk_ids])
        g_lin = chunks["min_g"][chunk_ids] + g_u * (chunks["max_g"][chunk_ids] - chunks["min_g"][chunk_ids])
        b_lin = chunks["min_b"][chunk_ids] + b_u * (chunks["max_b"][chunk_ids] - chunks["min_b"][chunk_ids])
        rgb = np.stack([r_lin, g_lin, b_lin], axis=-1).astype(np.float32, copy=False)
    else:
        rgb = np.stack([r_u, g_u, b_u], axis=-1).astype(np.float32, copy=False)
    sh_dc = np.ascontiguousarray((rgb - 0.5) / _SH_C0, dtype=np.float32)

    sh_elem = header.element("sh")
    if sh_elem is not None and "sh" in elements_data:
        sh_arr = elements_data["sh"]
        if sh_arr.shape[0] != n_verts:
            raise ValueError(f"PlayCanvas 'sh' element count {sh_arr.shape[0]} != vertex count {n_verts}")
        file_sh_degree, rest_col_indices = _infer_sh_degree_from_rest_names(sh_elem.prop_names)
        target_sh_degree = file_sh_degree if max_sh_degree is None else min(file_sh_degree, max_sh_degree)
        target_k = sh_rest_count_for_degree(target_sh_degree)
        file_k = sh_rest_count_for_degree(file_sh_degree)
        if target_k == 0:
            sh_rest = None
        else:
            rest_names = [sh_elem.prop_names[idx] for idx in rest_col_indices]
            raw_u8 = np.stack([sh_arr[name] for name in rest_names], axis=-1).astype(np.float32, copy=False)
            # PlayCanvas SH quantization maps [0, 255] -> [-4, 4] via (v / 255 - 0.5) * 8 (with 0 -> -4)
            decoded = ((raw_u8 + 0.5) / 256.0 - 0.5) * 8.0
            sh_rest = np.ascontiguousarray(
                decoded.reshape(n_verts, 3, file_k)[:, :, :target_k].transpose(0, 2, 1),
                dtype=np.float32,
            )
    else:
        target_sh_degree = 0
        sh_rest = None

    return _finalize_soa(
        positions=positions,
        scales=scales,
        rotations_xyzw=rotations_xyzw,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        sh_degree=target_sh_degree,
        min_opacity=min_opacity,
        drop_non_finite=drop_non_finite,
        device=device,
        source_path=path,
        source_layout="playcanvas_compressed_ply",
    )


def load_ply(
    path: str | Path,
    *,
    max_sh_degree: int | None = None,
    min_opacity: float = 0.0,
    drop_non_finite: bool = True,
    device: str = "cpu",
) -> GaussianSplatData:
    """Load a standard or PlayCanvas-compressed 3DGS ``.ply`` file into canonical SOA ``GaussianSplatData``.

    Args:
        path: Filesystem path to a 3DGS ``.ply`` file.
        max_sh_degree: Optional cap on loaded SH degree (``0..3``). ``None`` preserves file degree.
        min_opacity: Drop splats whose activated opacity is strictly below this threshold (``[0, 1]``).
        drop_non_finite: When ``True``, discard non-finite or degenerate splats; when ``False``, raise.
        device: Target Ektro device for the returned SOA columns (default ``"cpu"``).

    Returns:
        Immutable ``GaussianSplatData`` containing activated scales/opacities, unit XYZW quaternions,
        and basis-major ``(N, K, 3)`` higher-order SH coefficients.
    """
    if max_sh_degree is not None:
        sh_rest_count_for_degree(max_sh_degree)
    if isinstance(min_opacity, bool) or not isinstance(min_opacity, (int, float)):
        raise TypeError("min_opacity must be a real scalar")
    min_opacity_f = float(min_opacity)
    if not math.isfinite(min_opacity_f) or not (0.0 <= min_opacity_f <= 1.0):
        raise ValueError(f"min_opacity must be in [0.0, 1.0], got {min_opacity!r}")
    if type(drop_non_finite) is not bool:
        raise TypeError("drop_non_finite must be a bool")

    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"3DGS PLY file not found: {file_path}")

    with file_path.open("rb") as stream:
        header = _parse_ply_header(stream, file_path)
        layout = _detect_layout(header)
        if layout is None:
            vertex = header.element("vertex")
            present = () if vertex is None else vertex.prop_names
            missing = [f for f in _REQUIRED_STANDARD_FIELDS if f not in set(present)]
            raise ValueError(
                f"PLY file is not a supported 3DGS layout (missing standard fields {missing}): {file_path}"
            )
        if layout == "standard":
            return _load_standard_ply(
                stream,
                header,
                file_path,
                max_sh_degree=max_sh_degree,
                min_opacity=min_opacity_f,
                drop_non_finite=drop_non_finite,
                device=str(device),
            )
        return _load_playcanvas_compressed_ply(
            stream,
            header,
            file_path,
            max_sh_degree=max_sh_degree,
            min_opacity=min_opacity_f,
            drop_non_finite=drop_non_finite,
            device=str(device),
        )


__all__ = [
    "is_gaussian_ply",
    "load_ply",
]
