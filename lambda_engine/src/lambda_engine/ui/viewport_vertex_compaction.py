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

"""Stable, bit-exact GL vertex compaction in compiled Ektro stages."""

import ctypes

import ektro as ek


@ek.func
def _vertex_hash(
    positions: ek.array[ek.uint32],
    uv: ek.array[ek.uint32],
    vertex: ek.int64,
    with_uv: bool,
) -> ek.uint32:
    h = ek.uint32(2166136261)
    h = (h ^ positions[vertex * 3]) * ek.uint32(16777619)
    h = (h ^ positions[vertex * 3 + 1]) * ek.uint32(16777619)
    h = (h ^ positions[vertex * 3 + 2]) * ek.uint32(16777619)
    if with_uv:
        h = (h ^ uv[vertex * 2]) * ek.uint32(16777619)
        h = (h ^ uv[vertex * 2 + 1]) * ek.uint32(16777619)
    h = (h ^ (h >> 16)) * ek.uint32(0x7feb352d)
    h = (h ^ (h >> 15)) * ek.uint32(0x846ca68b)
    return h ^ (h >> 16)


@ek.func
def _vertex_equal(
    positions: ek.array[ek.uint32],
    uv: ek.array[ek.uint32],
    a: ek.int64,
    b: ek.int64,
    with_uv: bool,
) -> bool:
    if positions[3*a] != positions[3*b] or positions[3*a+1] != positions[3*b+1] or positions[3*a+2] != positions[3*b+2]:
        return False
    if with_uv:
        return uv[2*a] == uv[2*b] and uv[2*a+1] == uv[2*b+1]
    return True


@ek.kernel
def _compact_vertex_streams_kernel(
    positions: ek.array[ek.uint32],
    uv: ek.array[ek.uint32],
    indices: ek.array[ek.uint32],
    slots: ek.array[ek.uint32],
    remap: ek.array[ek.uint32],
    packed: ek.array[ek.uint32],
    packed_uv: ek.array[ek.uint32],
    mapped: ek.array[ek.uint32],
    count: ek.array[ek.uint32],
    error: ek.array[ek.uint32],
    vertex_count: ek.int64,
    index_count: ek.int64,
    slot_mask: ek.uint32,
    with_uv: bool,
):
    used = ek.uint32(0)
    error[0] = ek.uint32(0)
    for vertex in range(vertex_count):
        slot = _vertex_hash(positions, uv, vertex, with_uv) & slot_mask
        while True:
            previous = slots[slot]
            if previous == ek.uint32(0):
                slots[slot] = ek.cast(ek.uint32, vertex) + ek.uint32(1)
                remap[vertex] = used
                destination = ek.cast(ek.int64, used)
                packed[3*destination] = positions[3*vertex]
                packed[3*destination+1] = positions[3*vertex+1]
                packed[3*destination+2] = positions[3*vertex+2]
                used += ek.uint32(1)
                break
            original = ek.cast(ek.int64, previous - ek.uint32(1))
            if _vertex_equal(positions, uv, vertex, original, with_uv):
                remap[vertex] = remap[original]
                break
            slot = (slot + ek.uint32(1)) & slot_mask
        # Same value writes for duplicate keys are deterministic, without deeper nesting.
        if with_uv:
            destination = ek.cast(ek.int64, remap[vertex])
            packed_uv[2*destination] = uv[2*vertex]
            packed_uv[2*destination+1] = uv[2*vertex+1]
    count[0] = used
    for occurrence in range(index_count):
        index = indices[occurrence]
        if ek.cast(ek.int64, index) >= vertex_count:
            error[0] = ek.uint32(1)
            return
        mapped[occurrence] = remap[index]


def _words(data: bytes):
    words = ek.empty((len(data)//4,), dtype=ek.uint32, device="cpu")
    if data:
        ctypes.memmove(words.ptr, data, len(data))
    return words


def _compact_streams(
    positions: bytes,
    indices: tuple[bytes, ...],
    uv: bytes | None = None,
) -> tuple[bytes, tuple[bytes, ...], bytes | None]:
    if len(positions) % 12:
        raise ValueError("positions must contain float32 vec3 bytes")
    count = len(positions) // 12
    if uv is not None and len(uv) != count * 8:
        raise ValueError("UV bytes must contain one float32 vec2 per position")
    if any(len(stream) % 4 for stream in indices):
        raise ValueError("indices must contain uint32 bytes")
    if count == 0:
        if any(indices):
            raise ValueError("index is outside the position count")
        return positions, indices, uv
    if count > 0xffffffff:
        raise ValueError("vertex count exceeds uint32 remap representation")
    position_words, uv_words = _words(positions), _words(b"" if uv is None else uv)
    source = _words(b"".join(indices))
    length = 1 << (2*count-1).bit_length()
    slots = ek.empty((length,), dtype=ek.uint32, device="cpu")
    slots.memset_zero()
    remap = ek.empty((count,), dtype=ek.uint32, device="cpu")
    used = ek.empty((1,), dtype=ek.uint32, device="cpu")
    error = ek.empty((1,), dtype=ek.uint32, device="cpu")
    packed = ek.empty((3*count,), dtype=ek.uint32, device="cpu")
    packed_uv = ek.empty((0 if uv is None else 2*count,), dtype=ek.uint32, device="cpu")
    mapped = ek.empty(source.shape, dtype=ek.uint32, device="cpu")
    ek.launch(
        _compact_vertex_streams_kernel,
        args=[position_words, uv_words, source, slots, remap, packed, packed_uv,
              mapped, used, error, count, source.size, length-1, uv is not None],
        dim=1, device="cpu",
    )
    if int(error[0]):
        raise ValueError("index is outside the position count")
    unique_count = int(used[0])
    mapped_streams = []
    offset = 0
    for stream in indices:
        mapped_streams.append(ctypes.string_at(mapped.ptr + offset, len(stream)))
        offset += len(stream)
    return (
        ctypes.string_at(packed.ptr, 12*unique_count), tuple(mapped_streams),
        None if uv is None else ctypes.string_at(packed_uv.ptr, 8*unique_count),
    )
