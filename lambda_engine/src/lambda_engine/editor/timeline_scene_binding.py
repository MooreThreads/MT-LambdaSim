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

"""Drive a finalized lambdasim Scene from the shared LambdaEngine TimeViewController."""

from __future__ import annotations

from collections.abc import Callable
from weakref import WeakValueDictionary

from lambdasim.scene.scene import Scene

from ..ui.time_view_controller import TimeViewController, TimeViewState


class TimelineSceneBinding:
    """Own the single timeline evaluator for one lambdasim Scene."""

    _scene_owners: WeakValueDictionary[int, TimelineSceneBinding] = WeakValueDictionary()

    def __init__(
        self,
        controller: TimeViewController,
        *,
        on_scene_evaluated: Callable[[Scene], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        env_index: int = 0,
    ) -> None:
        if not isinstance(controller, TimeViewController):
            raise TypeError("controller must be a TimeViewController")
        if on_scene_evaluated is not None and not callable(on_scene_evaluated):
            raise TypeError("on_scene_evaluated must be callable or None")
        if on_error is not None and not callable(on_error):
            raise TypeError("on_error must be callable or None")
        if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
            raise ValueError("env_index must be a non-negative int")
        self._controller = controller
        self._on_scene_evaluated = on_scene_evaluated
        self._on_error = on_error
        self._env_index = env_index
        self._scene: Scene | None = None
        self._sim_step_index: int = 0
        self._closed = False
        controller.set_time_evaluator(self._evaluate_state)

    @property
    def scene(self) -> Scene | None:
        """Return the currently bound lambdasim Scene, or None."""
        return self._scene

    @property
    def sim_step_index(self) -> int:
        """Return the integer simulation step index matching current Scene state."""
        return self._sim_step_index

    @property
    def env_index(self) -> int:
        """Return the observed environment index."""
        return self._env_index

    def set_scene(
        self,
        scene: Scene | None,
    ) -> None:
        """Bind a new lambdasim Scene and pause active playback."""
        if self._closed:
            raise RuntimeError("timeline scene binding is closed")
        if scene is not None and not isinstance(scene, Scene):
            raise TypeError("scene must be a lambdasim Scene or None")
        if scene is self._scene:
            return
        if self._controller._evaluating_time:
            raise RuntimeError("cannot switch Scene during time evaluation")
        owner = None if scene is None else self._scene_owners.get(id(scene))
        if owner is not None and owner is not self:
            raise RuntimeError("Scene is already driven by another timeline")

        self._controller.pause()
        if self._scene is not None:
            self._scene_owners.pop(id(self._scene), None)
        self._scene = scene
        self._sim_step_index = 0
        if scene is None:
            return
        self._scene_owners[id(scene)] = self
        self._sim_step_index = int(getattr(scene, "_step_index", 0))
        if scene.finalized and self._on_scene_evaluated is not None:
            self._on_scene_evaluated(scene)

    def close(self) -> None:
        """Pause playback, detach from TimeViewController, and release Scene ownership."""
        if self._closed:
            return
        if self._controller._evaluating_time:
            raise RuntimeError("cannot close timeline binding during time evaluation")
        self._controller.pause()
        self._controller.set_time_evaluator(None)
        if self._scene is not None:
            self._scene_owners.pop(id(self._scene), None)
        self._scene = None
        self._sim_step_index = 0
        self._closed = True

    def _evaluate_state(
        self,
        state: TimeViewState,
    ) -> None:
        if self._closed:
            raise RuntimeError("timeline scene binding is closed")
        scene = self._scene
        if scene is None or not scene.finalized:
            return
        target_step = max(0, int(state.current_frame) - int(state.time_range_start))
        if target_step == 0:
            if self._sim_step_index == 0:
                return
            self._run_guarded(self._reset_scene, scene)
            return
        if target_step <= self._sim_step_index:
            return
        dt = 1.0 / float(state.fps)
        steps_to_run = target_step - self._sim_step_index
        self._run_guarded(self._advance_scene, scene, steps_to_run, dt)

    def _reset_scene(self, scene: Scene) -> None:
        scene.reset()
        self._sim_step_index = 0
        if self._on_scene_evaluated is not None:
            self._on_scene_evaluated(scene)

    def _advance_scene(
        self,
        scene: Scene,
        steps_to_run: int,
        dt: float,
    ) -> None:
        for _ in range(steps_to_run):
            scene.step(dt=dt)
            self._sim_step_index += 1
        if self._on_scene_evaluated is not None:
            self._on_scene_evaluated(scene)

    def _run_guarded(self, fn: Callable[..., None], *args: object) -> None:
        try:
            fn(*args)
        except Exception as exc:
            if self._on_error is not None:
                self._on_error(exc)
            raise


__all__ = ["TimelineSceneBinding"]
