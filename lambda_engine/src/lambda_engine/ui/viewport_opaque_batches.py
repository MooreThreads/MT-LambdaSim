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

"""Context-local opaque color batches; original View resources remain pickable."""
from __future__ import annotations

from array import array
from dataclasses import dataclass, replace
from operator import attrgetter
import math
from typing import TYPE_CHECKING

import ektro as ek
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLVertexArrayObject

from .viewport_renderer import (
    Mat44Tuple, ViewportMeshRecord, ViewportRenderSnapshot, _normalize_uniform_value,
)

if TYPE_CHECKING:
    from .qt_opengl_renderer import QtOpenGLRenderer, _QtMeshGpuResource


@dataclass
class _OpaqueBatch:
    records: tuple[ViewportMeshRecord, ...]
    matrix_ids: tuple[int, ...]
    source_resources: tuple[_QtMeshGpuResource, ...]
    resource: _QtMeshGpuResource
    pick_vertex_array: QOpenGLVertexArrayObject | None = None
    pick_rank_buffer: QOpenGLBuffer | None = None
    pick_record_indices: tuple[int, ...] | None = None
    vertex_record_ids: array | None = None


class _OpaqueBatchCache:
    def __init__(self) -> None:
        self._records = None
        self._groups = {}
        self._batches = {}
        self._layout_key = None
        self.generation = 0
        self._ready = None
        self._watch_records = None
        self._watch_domains = ()
        self._watch_other = ()
        self._watch_keys = ()
        self._watch_value = None

    def _material_state(self, renderer, record) -> tuple:
        from .qt_opengl_renderer import _LAMBERT_LIGHT_DIRECTION
        binding = record.material_binding
        name = (binding.name if binding is not None else
                "surface_flat_lambert" if record.shading == "flat_lambert" else "surface_unlit")
        material = renderer._viewport_materials.resolve(name)
        uniforms = {"color": record.color, "light_dir": _LAMBERT_LIGHT_DIRECTION,
                    "material_base_color": record.color}
        uniforms.update(material.uniform_values)
        if binding is not None:
            uniforms.update(binding.uniform_values)
            if binding.base_color is not None:
                uniforms["material_base_color"] = binding.base_color
        uniforms["material_opacity"] = 1.
        uniforms["shading_mode"] = 1 if record.shading == "flat_lambert" else 0
        values = tuple((key, type(value), _normalize_uniform_value(value, key))
                       for key, value in sorted(uniforms.items()))
        return (record.object_id, name, material.shader_program,
                material.vertex_shader, material.fragment_shader,
                material.attribute_locations, values, record.color, record.shading, binding)

    def _eligible(self, renderer, record, resource_sources) -> bool:
        from .qt_opengl_renderer import _source_cache_key, _source_position_upload
        source = record.source
        if (not record.visible or not source.point_count or not source.primitive_count
                or record.mode not in {"surface", "wire_surface"} or source.material_batch_key is not None):
            return False
        if _source_position_upload(resource_sources[_source_cache_key(source)]) != "once_per_resource":
            return False
        binding = record.material_binding
        if record.mode == "wire_surface" and binding is not None and binding.opacity != 1.0:
            return False
        if (binding is not None and binding.opacity_threshold == 0.0
                and (binding.opacity != 1.0 or binding.opacity_texture is not None)):
            return False
        name = (binding.name if binding is not None else
                "surface_flat_lambert" if record.shading == "flat_lambert" else "surface_unlit")
        material = renderer._viewport_materials.resolve(name)
        if name not in {"surface_unlit", "surface_flat_lambert", "usd_surface_default"}:
            return False
        from .material_library import _shader_path
        from .qt_opengl_renderer import _source_draw_range
        program = "usd_surface" if name == "usd_surface_default" else "surface"
        if (material.texture_slots or material.shader_program != program
                or material.vertex_shader != _shader_path(program + ".vert.glsl")
                or material.fragment_shader != _shader_path(program + ".frag.glsl")):
            return False
        _, _, count = _source_draw_range(source, renderer._resources[_source_cache_key(source)],
                                         primitive_size=3, label="triangle")
        return count > 0

    def _collect_groups(
        self,
        renderer,
        snapshot,
        resource_sources,
    ) -> dict:
        groups = {}
        for index, record in enumerate(snapshot.records):
            if (record.object_id not in snapshot.transform_state._record_owners
                    or not self._eligible(renderer, record, resource_sources)):
                continue
            groups.setdefault(self._material_state(renderer, record), []).append(index)
        return {key: (tuple(indices), None, ()) for key, indices in groups.items()}

    def sync(self, renderer, snapshot, preview_xforms, resource_sources):
        from .qt_opengl_renderer import _source_cache_key
        state = snapshot.transform_state
        if state is None:
            return (), frozenset()
        registry = tuple(
            (material.name, material.shader_program, material.vertex_shader,
             material.fragment_shader, material.attribute_locations,
             tuple((key, type(value), _normalize_uniform_value(value, key))
                   for key, value in sorted(material.uniform_values.items())),
             tuple(sorted(material.texture_slots.items())))
            for material in renderer._viewport_materials.values())
        if (self._ready is not None and self._records is snapshot.records
                and registry == self._layout_key and self._ready[0] is state
                and self._bindings_and_resources(renderer, snapshot) == self._watch_value):
            return self._ready[1]
        self._ready = None
        if self._records is not snapshot.records or registry != self._layout_key:
            self.generation += 1
            self._groups = self._collect_groups(renderer, snapshot, resource_sources)
            self._records = snapshot.records
            self._layout_key = registry
        batches, covered, active = [], set(), set()
        payloads = {}
        for key, (indices, _, _) in tuple(self._groups.items()):
            records = tuple(snapshot.records[i] for i in indices)
            matrix_ids = tuple(state.matrix_id_for(record) for record in records)
            sources = tuple(renderer._resources[_source_cache_key(r.source)] for r in records)
            previous = self._batches.get(key)
            same_sources = (previous is not None and len(sources) == len(previous.source_resources)
                            and all(a is b for a, b in zip(sources, previous.source_resources)))
            same_records = (previous is not None and len(records) == len(previous.records)
                            and all(a is b for a, b in zip(records, previous.records)))
            if not (same_sources and same_records and matrix_ids == previous.matrix_ids):
                replacement = self._build_batch(renderer, records, matrix_ids, payloads)
                if previous is not None:
                    self._destroy_batch(previous)
                self._batches[key] = replacement
                self.generation += 1
            batch = self._batches[key]
            active.add(key)
            batches.append(batch)
            covered.update(indices)
        for obsolete in tuple(self._batches):
            if obsolete not in active:
                self._destroy_batch(self._batches.pop(obsolete))
                self.generation += 1
        self._watch_keys = tuple(dict.fromkeys(
            _source_cache_key(record.source)
            for batch in batches for record in batch.records
        ))
        self._watch_value = self._bindings_and_resources(renderer, snapshot)
        self._ready = state, (tuple(batches), frozenset(covered))
        return self._ready[1]

    def _bindings_and_resources(
        self,
        renderer: QtOpenGLRenderer,
        snapshot: ViewportRenderSnapshot,
    ) -> tuple:
        from ektro._src.domain.geo_domain import GeoViewHandle

        if self._watch_records is not snapshot.records:
            domains, other = {}, {}
            for record in snapshot.records:
                if not record.visible or not record.source.point_count:
                    continue
                view = record.source.view
                # Subclasses can override the getter; preserve their live semantics.
                if type(view) is GeoViewHandle:
                    domains[id(view._domain)] = view._domain
                elif view is not None:
                    other[id(view)] = record.source
            self._watch_domains = tuple(domains.values())
            self._watch_other = tuple(other.values())
            self._watch_records = snapshot.records
        nodes = tuple(tuple(map(attrgetter("xform_node_id"), domain.views))
                      for domain in self._watch_domains)
        from .qt_opengl_renderer import _source_node_id
        bindings = tuple(_source_node_id(source) for source in self._watch_other)
        resources = tuple(id(renderer._resources[key]) for key in self._watch_keys)
        return nodes, bindings, resources

    def prepare_pick(
        self,
        renderer: QtOpenGLRenderer,
    ) -> None:
        """Borrow original topology and attach stable record ordinals to each batch."""
        import shiboken6

        if not self._batches:
            return
        functions = renderer._transform_buffers._functions
        previous_vao = functions.glGetIntegerv(0x85B5)
        previous_buffer = functions.glGetIntegerv(0x8894)
        try:
            for key, batch in self._batches.items():
                indices = self._groups[key][0]
                if batch.pick_record_indices == indices:
                    continue
                ranks = (indices if batch.vertex_record_ids is None else
                         (indices[local] for local in batch.vertex_record_ids))
                data = array("I", ranks).tobytes()
                if batch.pick_vertex_array is not None:
                    batch.pick_rank_buffer.bind()
                    assert batch.pick_rank_buffer.size() == len(data)
                    batch.pick_rank_buffer.write(0, data, len(data))
                    batch.pick_record_indices = indices
                    continue
                vao = QOpenGLVertexArrayObject()
                ranks = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                # Keep allocation cleanup inside the saved-binding scope: a failed
                # upload must release both objects without destroying borrowed color data.
                try:
                    if not vao.create() or not ranks.create():
                        raise RuntimeError("could not create instance picking GL objects")
                    vao.bind()
                    source = batch.resource
                    source.position_buffer.bind()
                    functions.glEnableVertexAttribArray(0)
                    functions.glVertexAttribPointer(0, 3, 0x1406, False, 12, shiboken6.VoidPtr(0))
                    batch.resource.piece_transform_id_buffer.bind()
                    functions.glEnableVertexAttribArray(3)
                    functions.glVertexAttribIPointer(3, 1, 0x1405, 4, shiboken6.VoidPtr(0))
                    divisor = int(source.borrowed_mesh_buffers)
                    functions.glVertexAttribDivisor(3, divisor)
                    ranks.bind()
                    ranks.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                    ranks.allocate(data, len(data))
                    functions.glEnableVertexAttribArray(4)
                    functions.glVertexAttribIPointer(4, 1, 0x1405, 4, shiboken6.VoidPtr(0))
                    functions.glVertexAttribDivisor(4, divisor)
                    source.triangle_index_buffer.bind()
                except BaseException:
                    vao.destroy()
                    ranks.destroy()
                    raise
                batch.pick_vertex_array = vao
                batch.pick_rank_buffer = ranks
                batch.pick_record_indices = indices
        finally:
            functions.glBindVertexArray(int(previous_vao))
            functions.glBindBuffer(0x8892, int(previous_buffer))

    @staticmethod
    def _destroy_batch(
        batch: _OpaqueBatch,
    ) -> None:
        import shiboken6
        from .qt_opengl_renderer import _call_destroy_resource as _destroy_resource

        for obj in (batch.pick_vertex_array, batch.pick_rank_buffer):
            if obj is not None and shiboken6.isValid(obj):
                obj.destroy()
        batch.pick_vertex_array = None
        batch.pick_rank_buffer = None
        batch.pick_record_indices = None
        _destroy_resource(batch.resource)

    def _build_batch(
        self,
        renderer,
        records,
        matrix_ids,
        payloads,
    ) -> _OpaqueBatch:
        from .qt_opengl_renderer import (
            _QtMeshGpuResource,
            _call_destroy_resource as _destroy_resource,
            _source_cache_key,
            _source_draw_range,
        )
        import shiboken6
        first_source = records[0].source
        mesh_key = (_source_cache_key(first_source), first_source.primitive_range)
        if any((_source_cache_key(r.source), r.source.primitive_range) != mesh_key for r in records):
            return self._build_merged_batch(renderer, records, matrix_ids, payloads)
        source = renderer._resources[_source_cache_key(records[0].source)]
        _, first, count = _source_draw_range(records[0].source, source, primitive_size=3, label="triangle")
        has_texture = (records[0].material_binding is not None
                       and records[0].material_binding.base_color_texture_path is not None)
        mesh = source.textured if has_texture else source
        if mesh is None:
            raise RuntimeError("textured batch requires uploaded UV resource")
        vao = QOpenGLVertexArrayObject()
        piece_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        resource = _QtMeshGpuResource(
            key=("instanced", id(vao)), position_buffer=mesh.position_buffer,
            triangle_index_buffer=mesh.triangle_index_buffer, edge_index_buffer=source.edge_index_buffer,
            vertex_array=vao, position_count=source.position_count, triangle_index_count=count,
            edge_index_count=0, piece_transform_id_buffer=piece_buffer,
            borrowed_mesh_buffers=True, instance_count=len(records), first_index=first,
            textured=replace(mesh, vertex_array=vao) if has_texture else None)
        try:
            if not piece_buffer.create() or not vao.create():
                raise RuntimeError("could not create instanced batch GL objects")
            vao.bind()
            mesh.position_buffer.bind()
            program = renderer._programs["usd_surface" if has_texture else "surface"]
            program.bind()
            program.enableAttributeArray("position")
            program.setAttributeBuffer("position", 0x1406, 0, 3, 12)
            if has_texture:
                mesh.uv_buffer.bind()
                program.enableAttributeArray("uv")
                program.setAttributeBuffer("uv", 0x1406, 0, 2, 8)
            program.release()
            piece_buffer.bind()
            data = array("I", matrix_ids).tobytes()
            piece_buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            piece_buffer.allocate(data, len(data))
            functions = renderer._transform_buffers._functions
            functions.glEnableVertexAttribArray(3)
            functions.glVertexAttribIPointer(3, 1, 0x1405, 4, shiboken6.VoidPtr(0))
            functions.glVertexAttribDivisor(3, 1)
            mesh.triangle_index_buffer.bind()
            vao.release()
        except BaseException:
            vao.release();_destroy_resource(resource);raise
        return _OpaqueBatch(records, matrix_ids, tuple(renderer._resources[_source_cache_key(r.source)] for r in records), resource)

    @staticmethod
    def _read_buffer(
        buffer: QOpenGLBuffer,
    ) -> memoryview:
        import shiboken6

        if not buffer.bind():
            raise RuntimeError("could not bind merged batch source buffer")
        data = bytearray(buffer.size())
        if not buffer.read(0, shiboken6.VoidPtr(data), len(data)):
            raise RuntimeError("could not read merged batch source buffer")
        return memoryview(data)

    def _mesh_payload(
        self,
        source,
        has_texture,
        payloads,
    ):
        """Read the uploaded layout once per rebuild, including vertex compaction."""
        key = source.key, has_texture
        if key in payloads:
            return payloads[key]
        mesh = source.textured if has_texture else source
        if mesh is None:
            raise RuntimeError("textured batch requires uploaded UV resource")
        mesh.vertex_array.bind()
        try:
            positions = self._read_buffer(mesh.position_buffer)
            triangles = self._read_buffer(mesh.triangle_index_buffer).cast("I")
            uv = self._read_buffer(mesh.uv_buffer) if has_texture else None
        finally:
            mesh.vertex_array.release()
        payloads[key] = positions, triangles, uv
        return payloads[key]

    def _build_merged_batch(
        self,
        renderer,
        records,
        matrix_ids,
        payloads,
    ) -> _OpaqueBatch:
        import shiboken6
        from .qt_opengl_renderer import (
            _QtMeshGpuResource, _QtTexturedMeshGpuResource,
            _call_destroy_resource as _destroy_resource,
            _source_cache_key, _source_draw_range,
        )

        has_texture = (records[0].material_binding is not None
                       and records[0].material_binding.base_color_texture_path is not None)
        positions, uv_values = bytearray(), bytearray()
        triangles, pieces, owners = array("I"), array("I"), array("I")
        sources = tuple(renderer._resources[_source_cache_key(r.source)] for r in records)
        for local, (record, matrix_id, source) in enumerate(zip(records, matrix_ids, sources)):
            points, indices, uv = self._mesh_payload(source, has_texture, payloads)
            _, first, count = _source_draw_range(record.source, source, primitive_size=3, label="triangle")
            remap = {}
            for index in indices[first:first + count]:
                if index in remap:
                    triangles.append(remap[index])
                    continue
                target = len(pieces)
                # Keep separate View ownership even when two records share a node.
                remap[index] = target
                positions.extend(points[index * 12:index * 12 + 12])
                pieces.append(matrix_id)
                owners.append(local)
                if has_texture:
                    uv_values.extend(uv[index * 8:index * 8 + 8])
                triangles.append(target)
        position = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        index = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        edge = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        piece = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        vao = QOpenGLVertexArrayObject()
        resource = _QtMeshGpuResource(
            key=("merged", id(vao)), position_buffer=position, triangle_index_buffer=index,
            edge_index_buffer=edge, vertex_array=vao, position_count=len(pieces),
            triangle_index_count=len(triangles), edge_index_count=0,
            piece_transform_id_buffer=piece, instance_count=1,
        )
        if has_texture:
            resource.textured = _QtTexturedMeshGpuResource(
                position, index, QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer), vao,
                len(triangles), sources[0].textured.uv_attribute, len(pieces),
            )
        try:
            if not vao.create():
                raise RuntimeError("could not create merged batch GL objects")
            vao.bind()
            uploads = [(position, positions), (index, triangles.tobytes()),
                       (edge, b""), (piece, pieces.tobytes())]
            if has_texture:
                uploads.append((resource.textured.uv_buffer, uv_values))
            for buffer, data in uploads:
                if not buffer.create():
                    raise RuntimeError("could not create merged batch GL objects")
                buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                buffer.bind()
                buffer.allocate(bytes(data), len(data))
            position.bind()
            functions = renderer._transform_buffers._functions
            functions.glEnableVertexAttribArray(0)
            functions.glVertexAttribPointer(0, 3, 0x1406, False, 12, shiboken6.VoidPtr(0))
            if has_texture:
                resource.textured.uv_buffer.bind()
                functions.glEnableVertexAttribArray(1)
                functions.glVertexAttribPointer(1, 2, 0x1406, False, 8, shiboken6.VoidPtr(0))
            piece.bind()
            functions.glEnableVertexAttribArray(3)
            functions.glVertexAttribIPointer(3, 1, 0x1405, 4, shiboken6.VoidPtr(0))
            functions.glVertexAttribDivisor(3, 0)
            index.bind()
            vao.release()
        except BaseException:
            vao.release()
            _destroy_resource(resource)
            raise
        return _OpaqueBatch(records, matrix_ids, sources, resource, vertex_record_ids=owners)

    def release(self) -> None:
        for batch in self._batches.values():
            self._destroy_batch(batch)
        self._batches.clear()
        self._groups.clear()
        self._records = None
        self._layout_key = None
        self._ready = None
        self._watch_records = None
        self._watch_domains = ()
        self._watch_other = ()
        self._watch_keys = ()
        self._watch_value = None
        self.generation += 1
