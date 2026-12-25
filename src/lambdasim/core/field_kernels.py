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

"""Copy selected rows and columns between device fields."""

from __future__ import annotations

import ektro as ek


@ek.kernel
def copy2(
    source: ek.array2d[ek.float32],
    target: ek.array2d[ek.float32],
    rows: ek.array[ek.int32],
    cols: ek.array[ek.int32],
    scatter: bool,
):
    i, j = ek.tid()
    if scatter:
        target[rows[i], cols[j]] = source[i, j]
    else:
        target[i, j] = source[rows[i], cols[j]]


@ek.kernel
def copy3(
    source: ek.array3d[ek.float32],
    target: ek.array3d[ek.float32],
    rows: ek.array[ek.int32],
    cols: ek.array[ek.int32],
    scatter: bool,
):
    i, j, k = ek.tid()
    if scatter:
        target[rows[i], cols[j], k] = source[i, j, k]
    else:
        target[i, j, k] = source[rows[i], cols[j], k]
