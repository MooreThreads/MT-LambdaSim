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

import sys

import pytest

import numpy as np

from examples.flexible import xpbd_tshirt_sphere
from examples.rigid import multi_env_bottle_settle
from examples.rigid.aloha_grasp_box import build_aloha_grasp_world


@pytest.mark.parametrize("mode", ["shared-world", "per-world"])
def test_multi_env_bottle_settle_smoke(monkeypatch: pytest.MonkeyPatch, mode: str):
    monkeypatch.setattr(multi_env_bottle_settle, "STEPS", 2)
    monkeypatch.setattr(sys, "argv", ["multi_env_bottle_settle.py", "--mode", mode])
    multi_env_bottle_settle.main()


@pytest.mark.parametrize(
    ("num_envs", "mode"),
    [
        (1, "shared-world"),
        (2, "per-world"),
    ],
)
def test_aloha_grasp_world_cpu_smoke(num_envs: int, mode: str):
    world = build_aloha_grasp_world(
        num_envs=num_envs,
        mode=mode,
        device="cpu",
        seed=7,
    )
    try:
        world.reset()
        world.scene.step(dt=0.0025)
        poses = world.box.get_link_poses().numpy()
        assert poses.shape == (num_envs, 1, 7)
    finally:
        world.scene.close()


def test_xpbd_tshirt_example_cpu_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path):
    class _FakeRender:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def prepare(self):
            pass

        def capture(self, **kwargs):
            return np.zeros((8, 8, 3), dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(xpbd_tshirt_sphere, "LambdaRender", _FakeRender)
    monkeypatch.setattr(
        sys,
        "argv",
        ["xpbd_tshirt_sphere.py", "--device", "cpu", "--steps", "1", "--output", str(tmp_path)],
    )
    xpbd_tshirt_sphere.main()
