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

"""Unit tests for Scene.subscribe_pre_step / unsubscribe_pre_step (Design 103)."""

from __future__ import annotations

import ektro as ek
import pytest

from lambdasim.scene.scene import Scene


class _RecordingSolver:
    """Minimal solver recording pre_step -> upload_control -> step -> step_completed order."""

    name = "recording"
    entity_kinds = frozenset({"rigid"})
    supports_selected_step = True
    supports_selected_reset = True

    def __init__(self, *, fail_on_step: int | None = None) -> None:
        self.events: list[tuple[str, object]] = []
        self.uploaded_ctrl_history: list[float] = []
        self._ctrl_buf: ek.EkArray | None = None
        self._fail_on_step = fail_on_step
        self._step_calls = 0

    def finalize(self, scene, sim_data, compiled_rigid_by_env) -> None:
        del compiled_rigid_by_env
        self._ctrl_buf = ek.zeros((scene.num_envs, 1), dtype=ek.float32, device=sim_data.device)
        for entity in scene.entities:
            if entity.kind == "rigid":
                sim_data.bind_group(entity.name, entity._spec.group_id, "ctrl", self._ctrl_buf, (0,), owner=self.name)

    def reset(self, *, env_ids) -> None:
        self.events.append(("reset", tuple(env_ids)))
        self._step_calls = 0

    def upload_control(self, *, env_ids) -> None:
        del env_ids
        assert self._ctrl_buf is not None
        val = float(self._ctrl_buf.to_list()[0][0])
        self.uploaded_ctrl_history.append(val)
        self.events.append(("upload_control", val))

    def step(self, step_ctx) -> None:
        self._step_calls += 1
        self.events.append(("solver_step", step_ctx.step_index))
        if self._fail_on_step is not None and self._step_calls == self._fail_on_step:
            raise RuntimeError("solver boom")

    def close(self) -> None:
        self._ctrl_buf = None


def test_pre_step_runs_before_upload_control_and_takes_effect_same_frame() -> None:
    scene = Scene(num_envs=1)
    box = scene.add_box("box", pos=(0.0, 0.0, 1.0), half_extents=(0.1, 0.1, 0.1), mass=1.0, physics=True)
    solver = _RecordingSolver()
    scene.add_solver(solver)
    scene.finalize(device="cpu")

    def pre_first(ctx) -> None:
        solver.events.append(("pre_1", ctx.step_index))
        box.write("ctrl", ek.array([[float(ctx.step_index) * 2.5]], dtype=ek.float32, device="cpu"))

    def pre_second(ctx) -> None:
        solver.events.append(("pre_2", ctx.step_index))

    def post(ctx) -> None:
        solver.events.append(("post", ctx.step_index))

    # Duplicate registration must be deduplicated while preserving order.
    assert scene.subscribe_pre_step(pre_first) is pre_first
    scene.subscribe_pre_step(pre_first)
    scene.subscribe_pre_step(pre_second)
    scene.subscribe_step_completed(post)

    scene.step(dt=1.0 / 24.0)
    assert solver.uploaded_ctrl_history == [2.5]
    assert solver.events == [
        ("pre_1", 1),
        ("pre_2", 1),
        ("upload_control", 2.5),
        ("solver_step", 1),
        ("post", 1),
    ]

    scene.unsubscribe_pre_step(pre_second)
    scene.unsubscribe_pre_step(pre_second)  # idempotent
    solver.events.clear()
    scene.step(dt=1.0 / 24.0)
    assert solver.uploaded_ctrl_history == [2.5, 5.0]
    assert solver.events == [
        ("pre_1", 2),
        ("upload_control", 5.0),
        ("solver_step", 2),
        ("post", 2),
    ]
    scene.close()


def test_pre_step_exception_does_not_seal_scene() -> None:
    scene = Scene(num_envs=1)
    scene.add_box("box", pos=(0.0, 0.0, 1.0), half_extents=(0.1, 0.1, 0.1), mass=1.0, physics=True)
    solver = _RecordingSolver()
    scene.add_solver(solver)
    scene.finalize(device="cpu")

    should_fail = {"flag": True}

    def flaky_pre(ctx) -> None:
        del ctx
        if should_fail["flag"]:
            raise ValueError("pre-step failed before solver")

    scene.subscribe_pre_step(flaky_pre)
    with pytest.raises(ValueError, match="pre-step failed"):
        scene.step(dt=0.05)

    # Scene must remain unsealed and at step_index == 0.
    assert scene._sealed_error is None
    assert scene._step_index == 0

    should_fail["flag"] = False
    scene.step(dt=0.05)
    assert scene._step_index == 1
    scene.close()


def test_subscribe_pre_step_validates_callable() -> None:
    scene = Scene(num_envs=1)
    with pytest.raises(TypeError, match="callable"):
        scene.subscribe_pre_step("not_callable")  # type: ignore[arg-type]
    scene.close()
