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

"""Qt-independent time state controller for the LambdaEngine timeline."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class TimeViewState:
    """Immutable snapshot consumed by Timeline, IK, or Simulation adapters."""

    time_range_start: int
    time_range_end: int
    frame_range_start: int
    frame_range_end: int
    current_frame: int
    fps: float
    is_playing: bool
    loop_enabled: bool
    sim_cache_range: tuple[int, int] | None


TimeStateCallback = Callable[[TimeViewState], None]


def _validate_frame(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer frame")
    return value


def _validate_ordered_range(
    start: object,
    end: object,
    *,
    name: str,
) -> tuple[int, int]:
    start_frame = _validate_frame(start, f"{name}_start")
    end_frame = _validate_frame(end, f"{name}_end")
    if start_frame > end_frame:
        raise ValueError(f"{name}_start must not exceed {name}_end")
    return start_frame, end_frame


def _validate_fps(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("fps must be a finite positive number")
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be a finite positive number")
    return fps


class TimeViewController:
    """Own timeline state without depending on Qt or a simulation backend."""

    def __init__(
        self,
        *,
        time_range_start: int = 1,
        time_range_end: int = 240,
        frame_range_start: int = 1,
        frame_range_end: int = 240,
        current_frame: int = 1,
        fps: float = 24.0,
    ) -> None:
        time_start, time_end = _validate_ordered_range(
            time_range_start,
            time_range_end,
            name="time_range",
        )
        frame_start, frame_end = _validate_ordered_range(
            frame_range_start,
            frame_range_end,
            name="frame_range",
        )
        current = _validate_frame(current_frame, "current_frame")
        if frame_start < time_start or frame_end > time_end:
            raise ValueError("frame_range must be inside time_range")
        if current < time_start or current > time_end:
            raise ValueError("current_frame must be inside time_range")

        self._state = TimeViewState(
            time_range_start=time_start,
            time_range_end=time_end,
            frame_range_start=frame_start,
            frame_range_end=frame_end,
            current_frame=current,
            fps=_validate_fps(fps),
            is_playing=False,
            loop_enabled=True,
            sim_cache_range=None,
        )
        self._callbacks: list[TimeStateCallback] = []
        self._time_evaluator: Callable[[TimeViewState], None] | None = None
        self._evaluating_time = False

    @property
    def state(self) -> TimeViewState:
        """Return the latest immutable timeline state snapshot."""

        return self._state

    @property
    def current_frame(self) -> int:
        return self._state.current_frame

    @property
    def is_playing(self) -> bool:
        return self._state.is_playing

    @property
    def time_range(self) -> tuple[int, int]:
        return (
            self._state.time_range_start,
            self._state.time_range_end,
        )

    @property
    def frame_range(self) -> tuple[int, int]:
        return (
            self._state.frame_range_start,
            self._state.frame_range_end,
        )

    def set_time_range(
        self,
        start: int,
        end: int,
    ) -> None:
        """Set the outer range and clamp dependent ranges in one transaction."""

        time_start, time_end = _validate_ordered_range(
            start,
            end,
            name="time_range",
        )
        state = self._state
        frame_start = _clamp_frame(
            state.frame_range_start,
            time_start,
            time_end,
        )
        frame_end = _clamp_frame(
            state.frame_range_end,
            time_start,
            time_end,
        )
        current = _clamp_frame(
            state.current_frame,
            time_start,
            time_end,
        )
        cache = _clamp_cache_range(
            state.sim_cache_range,
            time_start,
            time_end,
        )
        self._commit(
            time_range_start=time_start,
            time_range_end=time_end,
            frame_range_start=frame_start,
            frame_range_end=frame_end,
            current_frame=current,
            sim_cache_range=cache,
        )

    def set_time_range_start(
        self,
        start: int,
    ) -> None:
        self.set_time_range(start, self._state.time_range_end)

    def set_time_range_end(
        self,
        end: int,
    ) -> None:
        self.set_time_range(self._state.time_range_start, end)

    def set_frame_range(
        self,
        start: int,
        end: int,
    ) -> None:
        """Set the playback range without changing current_frame."""

        frame_start, frame_end = _validate_ordered_range(
            start,
            end,
            name="frame_range",
        )
        state = self._state
        if (
            frame_start < state.time_range_start
            or frame_end > state.time_range_end
        ):
            raise ValueError("frame_range must be inside time_range")
        self._commit(
            frame_range_start=frame_start,
            frame_range_end=frame_end,
        )

    def set_frame_range_start(
        self,
        start: int,
    ) -> None:
        self.set_frame_range(start, self._state.frame_range_end)

    def set_frame_range_end(
        self,
        end: int,
    ) -> None:
        self.set_frame_range(self._state.frame_range_start, end)

    def set_current_frame(
        self,
        frame: int,
    ) -> None:
        current = _validate_frame(frame, "current_frame")
        state = self._state
        if current < state.time_range_start or current > state.time_range_end:
            raise ValueError("current_frame must be inside time_range")
        self._commit(current_frame=current)

    def play(self) -> None:
        """Start or resume playback without changing the current frame."""

        self._commit(is_playing=True)

    def pause(self) -> None:
        self._commit(is_playing=False)

    def toggle_play(self) -> None:
        if self._state.is_playing:
            self.pause()
            return
        self.play()

    def stop(self) -> None:
        self._commit(
            current_frame=self._state.frame_range_start,
            is_playing=False,
        )

    def advance(
        self,
        frames: int = 1,
    ) -> None:
        """Advance while playing; the external clock owns invocation timing."""

        step = _validate_frame(frames, "frames")
        if step <= 0:
            raise ValueError("frames must be a positive integer")
        state = self._state
        if not state.is_playing:
            return

        current = state.current_frame
        if current < state.frame_range_start or current > state.frame_range_end:
            current = state.frame_range_start
        candidate = current + step
        if candidate <= state.frame_range_end:
            self._commit(current_frame=candidate)
            return
        if state.loop_enabled:
            span = state.frame_range_end - state.frame_range_start + 1
            wrapped = state.frame_range_start + (
                candidate - state.frame_range_start
            ) % span
            self._commit(current_frame=wrapped)
            return
        self._commit(
            current_frame=state.frame_range_end,
            is_playing=False,
        )

    def set_fps(
        self,
        fps: float,
    ) -> None:
        self._commit(fps=_validate_fps(fps))

    def set_loop_enabled(
        self,
        enabled: bool,
    ) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        self._commit(loop_enabled=enabled)

    def set_sim_cache_range(
        self,
        start: int,
        end: int,
    ) -> None:
        cache_start, cache_end = _validate_ordered_range(
            start,
            end,
            name="sim_cache_range",
        )
        state = self._state
        if (
            cache_start < state.time_range_start
            or cache_end > state.time_range_end
        ):
            raise ValueError("sim_cache_range must be inside time_range")
        self._commit(sim_cache_range=(cache_start, cache_end))

    def clear_sim_cache_range(self) -> None:
        self._commit(sim_cache_range=None)

    def subscribe(
        self,
        callback: TimeStateCallback,
    ) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(
        self,
        callback: TimeStateCallback,
    ) -> None:
        try:
            self._callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def set_time_evaluator(
        self,
        callback: Callable[[TimeViewState], None] | None,
    ) -> None:
        """Install the single optional evaluator called before time is published."""
        if self._evaluating_time:
            raise RuntimeError("cannot replace evaluator during time evaluation")
        if callback is not None and not callable(callback):
            raise TypeError("time evaluator must be callable or None")
        if (callback is not None and self._time_evaluator is not None
                and callback != self._time_evaluator):
            raise RuntimeError("a time evaluator is already installed")
        self._time_evaluator = callback

    def _evaluate_time_change(self, candidate: TimeViewState) -> None:
        if self._time_evaluator is None:
            return
        self._evaluating_time = True
        try:
            self._time_evaluator(candidate)
        except Exception as error:
            self._state = replace(self._state, is_playing=False)
            try:
                # Also restore edited controls when playback was already paused.
                for callback in tuple(self._callbacks):
                    callback(self._state)
            finally:
                raise error
        finally:
            self._evaluating_time = False

    def _commit(self, **changes: object) -> None:
        if self._evaluating_time:
            raise RuntimeError("cannot change timeline state during time evaluation")
        next_state = replace(self._state, **changes)
        _validate_state(next_state)
        if next_state == self._state:
            return
        starting_at_zero = (not self._state.is_playing and next_state.is_playing
                            and next_state.current_frame == 1)
        if starting_at_zero or (next_state.current_frame, next_state.fps) != (
            self._state.current_frame, self._state.fps,
        ):
            self._evaluate_time_change(next_state)
        self._state = next_state
        for callback in tuple(self._callbacks):
            callback(next_state)


def _clamp_frame(
    frame: int,
    start: int,
    end: int,
) -> int:
    return min(max(frame, start), end)


def _clamp_cache_range(
    cache: tuple[int, int] | None,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    if cache is None:
        return None
    cache_start, cache_end = cache
    if cache_end < start or cache_start > end:
        return None
    return (
        _clamp_frame(cache_start, start, end),
        _clamp_frame(cache_end, start, end),
    )


def _validate_state(state: TimeViewState) -> None:
    time_start, time_end = _validate_ordered_range(
        state.time_range_start,
        state.time_range_end,
        name="time_range",
    )
    frame_start, frame_end = _validate_ordered_range(
        state.frame_range_start,
        state.frame_range_end,
        name="frame_range",
    )
    current = _validate_frame(state.current_frame, "current_frame")
    _validate_fps(state.fps)
    if not isinstance(state.is_playing, bool):
        raise TypeError("is_playing must be a bool")
    if not isinstance(state.loop_enabled, bool):
        raise TypeError("loop_enabled must be a bool")
    if frame_start < time_start or frame_end > time_end:
        raise ValueError("frame_range must be inside time_range")
    if current < time_start or current > time_end:
        raise ValueError("current_frame must be inside time_range")
    cache = state.sim_cache_range
    if cache is None:
        return
    if not isinstance(cache, tuple) or len(cache) != 2:
        raise TypeError("sim_cache_range must be a 2-item tuple or None")
    cache_start, cache_end = _validate_ordered_range(
        cache[0],
        cache[1],
        name="sim_cache_range",
    )
    if cache_start < time_start or cache_end > time_end:
        raise ValueError("sim_cache_range must be inside time_range")


__all__ = [
    "TimeStateCallback",
    "TimeViewController",
    "TimeViewState",
]
