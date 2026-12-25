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

import pytest

from lambdasim.core.layout import FieldBinding


def test_field_binding_validates_mode_and_metadata():
    binding = FieldBinding("qpos", ("rigid", "physics", "qpos"), "row_slice", (0, 1), 2, (2,), None, "cpu", "solver", 0)
    assert binding.mode == "row_slice"
    with pytest.raises(ValueError):
        FieldBinding("qpos", ("qpos",), "bad", (), (), (2,), None, "cpu", "solver", 0)
    with pytest.raises(ValueError):
        FieldBinding("", ("qpos",), "row_slice", (), (), (2,), None, "cpu", "solver", 0)
