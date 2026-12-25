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
from lambdasim.solvers.mujoco.options import MujocoPhysicsOptions

def test_zero_noslip_iterations_preserves_disabled_native_option():
    import mujoco
    model = mujoco.MjModel.from_xml_string('<mujoco/>')
    assert model.opt.noslip_iterations == 0
    assert MujocoPhysicsOptions(noslip_iterations=0).noslip_iterations == 0

@pytest.mark.parametrize('value', [-1, True, False, 0.5, '0'])
def test_noslip_iterations_rejects_invalid_values(value):
    with pytest.raises(ValueError, match='noslip_iterations'):
        MujocoPhysicsOptions(noslip_iterations=value)

@pytest.mark.parametrize('value', [None, 1, 10])
def test_noslip_iterations_accepts_existing_values(value):
    assert MujocoPhysicsOptions(noslip_iterations=value).noslip_iterations == value
