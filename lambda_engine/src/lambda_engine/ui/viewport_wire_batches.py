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

"""Context-local line batches sharing the existing rigid matrix palette."""

from array import array
import ctypes

import ektro as ek
import shiboken6
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLVertexArrayObject

from .material_library import _shader_path
from .viewport_opaque_batches import _OpaqueBatch, _OpaqueBatchCache
from .viewport_renderer import _normalize_uniform_value
from .viewport_vertex_compaction import _words


@ek.kernel
def _gather_wire_vertices_kernel(
    source_positions: ek.array[ek.uint32],
    source_indices: ek.array[ek.uint32],
    stamps: ek.array[ek.uint32],
    point_remap: ek.array[ek.uint32],
    packed_positions: ek.array[ek.uint32],
    packed_indices: ek.array[ek.uint32],
    packed_count: ek.array[ek.uint32],
    first_index: ek.int64,
    index_count: ek.int64,
    generation: ek.uint32,
):
    used = ek.uint32(0)
    for occurrence in range(index_count):
        vertex = ek.cast(ek.int64, source_indices[first_index + occurrence])
        if stamps[vertex] != generation:
            stamps[vertex] = generation
            point_remap[vertex] = used
            destination = ek.cast(ek.int64, used) * 3
            packed_positions[destination] = source_positions[vertex * 3]
            packed_positions[destination + 1] = source_positions[vertex * 3 + 1]
            packed_positions[destination + 2] = source_positions[vertex * 3 + 2]
            used += ek.uint32(1)
        packed_indices[occurrence] = point_remap[vertex]
    packed_count[0] = used


@ek.kernel
def _offset_wire_indices_kernel(
    source_indices: ek.array[ek.uint32],
    record_ranges: ek.array[ek.int64, 2],
    vertex_bases: ek.array[ek.uint32],
    output_indices: ek.array[ek.uint32],
):
    record = ek.tid()
    for index in range(record_ranges[record, 0], record_ranges[record, 1]):
        output_indices[index] = source_indices[index] + vertex_bases[record]


def _gather_wire_vertices(
    source_positions,
    source_indices,
    stamps,
    point_remap,
    first_index: int,
    index_count: int,
    generation: int,
) -> tuple[bytes, bytes]:
    point_count = source_positions.size // 3
    if source_positions.size % 3 or point_count > 0xffffffff:
        raise ValueError("wire positions must contain uint32-representable float32 vec3 points")
    if stamps.shape != (point_count,) or point_remap.shape != (point_count,):
        raise ValueError("wire gather scratch must have one element per source point")
    if (first_index < 0 or index_count < 0 or first_index % 2 or index_count % 2
            or first_index + index_count > source_indices.size):
        raise ValueError("wire gather range must contain valid endpoint-pair intervals")
    if not 1 <= generation <= 0xffffffff:
        raise ValueError("wire gather generation must be a nonzero uint32")
    if index_count == 0:
        return b"", b""
    packed_length = min(point_count, index_count)
    packed_positions = ek.empty((packed_length * 3,), dtype=ek.uint32, device="cpu")
    packed_indices = ek.empty((index_count,), dtype=ek.uint32, device="cpu")
    packed_count = ek.empty((1,), dtype=ek.uint32, device="cpu")
    ek.launch(
        _gather_wire_vertices_kernel,
        args=[source_positions, source_indices, stamps, point_remap, packed_positions,
              packed_indices, packed_count, first_index, index_count, generation],
        dim=1, device="cpu",
    )
    return (ctypes.string_at(packed_positions.ptr, int(packed_count[0]) * 12),
            ctypes.string_at(packed_indices.ptr, index_count * 4))


def _offset_wire_indices(
    source_indices: bytes,
    record_ranges: tuple[tuple[int, int], ...],
    vertex_bases: tuple[int, ...],
) -> bytes:
    if len(source_indices) % 8:
        raise ValueError("wire indices must contain uint32 endpoint pairs")
    if len(record_ranges) != len(vertex_bases):
        raise ValueError("wire ranges and vertex bases must have equal lengths")
    end = 0
    for (begin, stop), base in zip(record_ranges, vertex_bases):
        if begin != end or stop < begin or (stop - begin) % 2:
            raise ValueError("wire ranges must be contiguous endpoint-pair intervals")
        if not 0 <= base <= 0xffffffff:
            raise ValueError("wire vertex base exceeds uint32 representation")
        end = stop
    if end * 4 != len(source_indices):
        raise ValueError("wire ranges must cover all source indices")
    if not source_indices:
        return b""
    source = _words(source_indices)
    ranges = ek.empty((len(record_ranges), 2), dtype=ek.int64, device="cpu")
    data = array("q", (value for interval in record_ranges for value in interval)).tobytes()
    ctypes.memmove(ranges.ptr, data, len(data))
    bases = _words(array("I", vertex_bases).tobytes())
    output = ek.empty(source.shape, dtype=ek.uint32, device="cpu")
    ek.launch(
        _offset_wire_indices_kernel,
        args=[source, ranges, bases, output],
        dim=len(record_ranges), device="cpu",
    )
    return ctypes.string_at(output.ptr, len(source_indices))


class _WireBatchCache(_OpaqueBatchCache):
    def _material_state(self, renderer, record) -> tuple | None:
        """None denotes a shader outside the built-in split-pass contract."""
        binding = record.material_binding
        name = (binding.name if binding is not None else
                "surface_flat_lambert" if record.shading == "flat_lambert" else "surface_unlit")
        if name not in {"surface_unlit", "surface_flat_lambert", "usd_surface_default"}:
            return None
        material = renderer._viewport_materials.resolve(name)
        shader = "usd_surface" if name == "usd_surface_default" else "surface"
        if (material.texture_slots or material.shader_program != shader
                or material.vertex_shader != _shader_path(shader + ".vert.glsl")
                or material.fragment_shader != _shader_path(shader + ".frag.glsl")):
            return None
        textured = binding is not None and binding.base_color_texture_path is not None
        if textured:
            shader = "surface"
            name = "surface_flat_lambert" if record.shading == "flat_lambert" else "surface_unlit"
            material = renderer._viewport_materials.resolve(name)
            if (material.texture_slots or material.shader_program != shader
                    or material.vertex_shader != _shader_path("surface.vert.glsl")
                    or material.fragment_shader != _shader_path("surface.frag.glsl")):
                return None
        uniforms = {"color": record.color, "material_base_color": record.color,
                    "material_emissive_color": (0., 0., 0.)}
        # The old textured wire_surface branch sets color directly after switching
        # programs; pure wire instead binds the plain material's uniforms.
        if not (textured and record.mode == "wire_surface"):
            uniforms.update(material.uniform_values)
        if binding is not None and not textured:
            uniforms.update(binding.uniform_values)
            if binding.base_color is not None:
                uniforms["material_base_color"] = binding.base_color
        names = ("color",) if shader == "surface" else ("material_base_color", "material_emissive_color")
        values = tuple((key, _normalize_uniform_value(uniforms[key], key)) for key in names)
        # Preserve runtime errors for unknown user uniforms: an invalid later
        # record must not disappear behind a valid representative of the batch.
        requested = {}
        if not (textured and record.mode == "wire_surface"):
            requested.update(material.uniform_values)
        if binding is not None and not textured:
            requested.update(binding.uniform_values)
        known = set(names) | {"light_dir", "shading_mode", "material_opacity"}
        if shader == "usd_surface":
            known.update({"material_roughness", "material_metallic", "base_color_texture",
                          "material_opacity_threshold", "opacity_from_base_color_alpha",
                          "has_base_color_texture", "base_color_uv_transform_u", "base_color_uv_transform_v"})
        invalid_uniforms = tuple((key, type(value), _normalize_uniform_value(value, key))
                                for key, value in sorted(requested.items()) if key not in known)
        return record.mode, shader, values, invalid_uniforms

    def _eligible(self, renderer, record, resource_sources) -> bool:
        from .qt_opengl_renderer import _source_cache_key, _source_draw_range, _source_position_upload

        if not record.visible or record.mode not in {"wire", "wire_surface"} or not record.source.point_count:
            return False
        binding = record.material_binding
        if binding is not None and (binding.opacity != 1.0 or (
                record.mode == "wire_surface" and binding.opacity_texture is not None
                and binding.opacity_threshold == 0.0)):
            return False
        source = resource_sources[_source_cache_key(record.source)]
        if _source_position_upload(source) != "once_per_resource" or self._material_state(renderer, record) is None:
            return False
        resource = renderer._resources[_source_cache_key(record.source)]
        return _source_draw_range(record.source, resource, primitive_size=2, label="edge")[2] > 0

    def _collect_groups(self, renderer, snapshot, resource_sources) -> dict:
        from .qt_opengl_renderer import _source_cache_key, _source_draw_range

        states = super()._collect_groups(renderer, snapshot, resource_sources)
        groups = {}
        for state, (indices, _, _) in states.items():
            meshes = {}
            for index in indices:
                source = snapshot.records[index].source
                resource = renderer._resources[_source_cache_key(source)]
                _, first, count = _source_draw_range(source, resource, primitive_size=2, label="edge")
                meshes.setdefault((id(resource), first, count), []).append(index)
            unique = []
            for mesh, members in meshes.items():
                if len(members) > 1:
                    groups[(state, "instances", mesh)] = (tuple(members), None, ())
                else:
                    unique.extend(members)
            if unique:
                groups[(state, "merged")] = (tuple(sorted(unique)), None, ())
        return dict(sorted(groups.items(), key=lambda item: item[1][0][0]))

    def _build_batch(self, renderer, records, matrix_ids, payloads) -> _OpaqueBatch:
        from .qt_opengl_renderer import (
            _QtMeshGpuResource,
            _call_destroy_resource as _destroy_resource,
            _source_cache_key,
            _source_draw_range,
        )

        sources = tuple(renderer._resources[_source_cache_key(r.source)] for r in records)
        ranges = tuple(_source_draw_range(r.source, source, primitive_size=2, label="edge")[1:]
                       for r, source in zip(records, sources))
        if any(source is not sources[0] or interval != ranges[0] for source, interval in zip(sources, ranges)):
            return self._build_merged_batch(renderer, records, matrix_ids, payloads)
        source = sources[0]
        first, count = ranges[0]
        source.position_buffer.bind()
        position_bytes = source.position_buffer.size()
        if position_bytes % 12:
            raise ValueError("wire point bytes must contain float32 vec3 positions")
        vao = QOpenGLVertexArrayObject()
        piece = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        resource = _QtMeshGpuResource(
            key=("wire_instances", id(vao)), position_buffer=source.position_buffer,
            triangle_index_buffer=source.triangle_index_buffer, edge_index_buffer=source.edge_index_buffer,
            vertex_array=vao, position_count=position_bytes // 12, triangle_index_count=0,
            edge_index_count=count, piece_transform_id_buffer=piece, borrowed_mesh_buffers=True,
            instance_count=len(records), first_edge_index=first,
        )
        try:
            if not vao.create() or not piece.create():
                raise RuntimeError("could not create wire batch GL objects")
            vao.bind()
            functions = renderer._transform_buffers._functions
            source.position_buffer.bind()
            functions.glEnableVertexAttribArray(0)
            functions.glVertexAttribPointer(0, 3, 0x1406, False, 12, shiboken6.VoidPtr(0))
            piece.bind()
            data = array("I", matrix_ids).tobytes()
            piece.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            piece.allocate(data, len(data))
            functions.glEnableVertexAttribArray(3)
            functions.glVertexAttribIPointer(3, 1, 0x1405, 4, shiboken6.VoidPtr(0))
            functions.glVertexAttribDivisor(3, 1)
            source.edge_index_buffer.bind()
            vao.release()
        except BaseException:
            vao.release()
            _destroy_resource(resource)
            raise
        return _OpaqueBatch(records, matrix_ids, sources, resource)

    def _build_merged_batch(self, renderer, records, matrix_ids, payloads) -> _OpaqueBatch:
        from .qt_opengl_renderer import (
            _QtMeshGpuResource,
            _call_destroy_resource as _destroy_resource,
            _source_cache_key,
            _source_draw_range,
        )

        sources = tuple(renderer._resources[_source_cache_key(r.source)] for r in records)
        positions, edges = bytearray(), bytearray()
        pieces = array("I")
        ranges, bases = [], []
        for record, matrix_id, source in zip(records, matrix_ids, sources):
            key = "wire", id(source)
            if key not in payloads:
                source.vertex_array.bind()
                try:
                    points = self._read_buffer(source.position_buffer).tobytes()
                    indices = self._read_buffer(source.edge_index_buffer).tobytes()
                finally:
                    source.vertex_array.release()
                if len(points) % 12 or len(indices) % 8:
                    raise ValueError("wire source must contain float32 vec3 points and uint32 endpoint pairs")
                point_count = len(points) // 12
                stamps = ek.empty((point_count,), dtype=ek.uint32, device="cpu")
                stamps.memset_zero()
                payloads[key] = dict(positions=_words(points), indices=_words(indices), stamps=stamps,
                                     remap=ek.empty((point_count,), dtype=ek.uint32, device="cpu"), generation=0)
            payload = payloads[key]
            _, first, count = _source_draw_range(record.source, source, primitive_size=2, label="edge")
            payload["generation"] += 1
            points, indices = _gather_wire_vertices(
                payload["positions"], payload["indices"], payload["stamps"], payload["remap"],
                first, count, payload["generation"],
            )
            point_count = len(points) // 12
            if len(pieces) + point_count > 0xffffffff:
                raise ValueError("wire vertex count exceeds uint32 representation")
            bases.append(len(pieces))
            ranges.append((len(edges) // 4, len(edges) // 4 + count))
            positions.extend(points)
            edges.extend(indices)
            pieces.extend(array("I", [matrix_id]) * point_count)
        mapped = _offset_wire_indices(bytes(edges), tuple(ranges), tuple(bases))
        position = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        triangle = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        edge = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        piece = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        vao = QOpenGLVertexArrayObject()
        resource = _QtMeshGpuResource(
            key=("wire_merged", id(vao)), position_buffer=position, triangle_index_buffer=triangle,
            edge_index_buffer=edge, vertex_array=vao, position_count=len(pieces),
            triangle_index_count=0, edge_index_count=len(mapped) // 4,
            piece_transform_id_buffer=piece,
        )
        try:
            if not vao.create():
                raise RuntimeError("could not create wire batch GL objects")
            vao.bind()
            for buffer, data in ((position, positions), (triangle, b""), (edge, mapped), (piece, pieces.tobytes())):
                if not buffer.create():
                    raise RuntimeError("could not create wire batch GL objects")
                buffer.bind()
                buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                buffer.allocate(bytes(data), len(data))
            functions = renderer._transform_buffers._functions
            position.bind()
            functions.glEnableVertexAttribArray(0)
            functions.glVertexAttribPointer(0, 3, 0x1406, False, 12, shiboken6.VoidPtr(0))
            piece.bind()
            functions.glEnableVertexAttribArray(3)
            functions.glVertexAttribIPointer(3, 1, 0x1405, 4, shiboken6.VoidPtr(0))
            functions.glVertexAttribDivisor(3, 0)
            edge.bind()
            vao.release()
        except BaseException:
            vao.release()
            _destroy_resource(resource)
            raise
        return _OpaqueBatch(records, matrix_ids, sources, resource)
