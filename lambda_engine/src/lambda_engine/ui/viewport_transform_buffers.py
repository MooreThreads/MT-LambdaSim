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

"""Context-local GL transform scatter resources (102.12)."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import weakref

import shiboken6
from PySide6.QtGui import QOpenGLContext
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram

_SSBO = 0x90D2
_STORAGE_BARRIER = 0x2000


class _QtTransformBuffers:
    def __init__(self) -> None:
        self._context = None
        self._functions = None
        self._program = None
        self._buffers = ()
        self._state = None
        self._revision = -1
        self.upload_bytes = 0
        self.dispatch_count = 0

    def initialize(self) -> None:
        context = QOpenGLContext.currentContext()
        if context is None or context.format().version() < (4, 3):
            raise RuntimeError("Qt rigid transform updates require a current OpenGL 4.3+ context")
        functions = context.extraFunctions()
        functions.initializeOpenGLFunctions()
        if (int(functions.glGetIntegerv(0x90DD)) < 3
                or int(functions.glGetIntegerv(0x90EB)) < 64):
            raise RuntimeError("OpenGL context lacks the required SSBO/compute limits")
        source = Path(__file__).resolve().parent.parent / "engine_asset/ogl/shader/transform_scatter.comp.glsl"
        program = QOpenGLShaderProgram()
        if not program.addShaderFromSourceCode(QOpenGLShader.Compute, source.read_text()):
            raise RuntimeError(f"transform scatter compile failed: {program.log()}")
        if not program.link():
            raise RuntimeError(f"transform scatter link failed: {program.log()}")
        self._context, self._functions, self._program = context, functions, program

    def sync(self, state: _ViewportTransformState) -> None:
        if QOpenGLContext.currentContext() is not self._context:
            raise RuntimeError("transform buffers require their owning GL context")
        previous = None if state._consumer is None else state._consumer()
        if previous is not None and previous is not self:
            raise RuntimeError("a transform state cannot be consumed by two renderers")
        if state is not self._state:
            if state.MatrixCount * 64 > int(self._functions.glGetIntegerv(0x90DE)):
                raise ValueError("rigid transform table exceeds GL_MAX_SHADER_STORAGE_BLOCK_SIZE")
            if self._state is not None:
                self._state._consumer = None
            for buffer in self._buffers:
                buffer.destroy()
            self._buffers = tuple(QOpenGLBuffer(QOpenGLBuffer.VertexBuffer) for _ in range(3))
            for buffer, width in zip(self._buffers, (4, 64, 64)):
                if not buffer.create():
                    raise RuntimeError("could not create transform SSBO")
                buffer.setUsagePattern(QOpenGLBuffer.DynamicDraw)
                buffer.bind()
                buffer.allocate(state.MatrixLength * width)
                buffer.release()
            self._state = state
            state._consumer = weakref.ref(self)
            # A new/context-recreated GPU table needs every slot, including static ones.
            state._dirty_roots.update(range(state.MatrixCount))
            state._prepared_revision = -1
            state.prepare_updates()
            self._revision = -1
        if self._revision == state.revision:
            return
        count = state.ChangedCount
        if count:
            for buffer, values, length in zip(
                self._buffers[:2], (state.changed_ids, state.changed_matrices), (count, 16 * count),
            ):
                payload = memoryview(values)[:length].tobytes()
                buffer.bind()
                buffer.write(0, payload, len(payload))
                buffer.release()
                self.upload_bytes += len(payload)
            for binding, buffer in enumerate(self._buffers):
                self._functions.glBindBufferBase(_SSBO, binding, buffer.bufferId())
            self._functions.glMemoryBarrier(_STORAGE_BARRIER)
            self._program.bind()
            self._functions.glUniform1ui(self._program.uniformLocation("ChangedCount"), count)
            self._functions.glDispatchCompute((count + 63) // 64, 1, 1)
            self._functions.glMemoryBarrier(_STORAGE_BARRIER)
            self._program.release()
            error = self._functions.glGetError()
            if error:
                raise RuntimeError(f"rigid transform upload/scatter failed with GL error {error:#x}")
            self.dispatch_count += 1
        self._revision = state.revision
        state.acknowledge_updates()

    def bind(self) -> None:
        if self._state is not None:
            self._functions.glBindBufferBase(_SSBO, 2, self._buffers[2].bufferId())

    def release(self) -> None:
        if self._state is not None:
            self._state._consumer = None
        for buffer in self._buffers:
            if shiboken6.isValid(buffer):
                buffer.destroy()
        if self._program is not None and shiboken6.isValid(self._program):
            self._program.removeAllShaders()
        self._buffers = ()
        self._state = self._program = self._context = self._functions = None
        self._revision = -1
