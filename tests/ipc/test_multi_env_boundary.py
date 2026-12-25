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

from lambdasim import IPCConfig, IPCContact, IPCSolver, IPCTriangleFEM, Scene


def test_ipc_rejects_multi_env_before_runtime_allocation():
    scene = Scene(num_envs=2)
    scene.add_solver(
        IPCSolver(
            IPCConfig(
                cloths={
                    "cloth": IPCTriangleFEM(
                        contact_material="cloth",
                        collision_group="cloth",
                    )
                },
                collision_proxies={},
                contact=IPCContact(default_friction=0.5),
            )
        )
    )
    with pytest.raises(NotImplementedError, match="num_envs=1"):
        scene.finalize(device="cpu")
