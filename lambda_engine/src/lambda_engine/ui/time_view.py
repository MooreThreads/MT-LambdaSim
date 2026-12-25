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

"""Qt-independent timeline view semantics."""

from __future__ import annotations

from .time_view_controller import (
    TimeStateCallback,
    TimeViewController,
    TimeViewState,
)


class FrameRangeSlider:
    """Project and edit the Controller playback range without Qt types."""

    def __init__(self, controller: TimeViewController) -> None:
        if not isinstance(controller, TimeViewController):
            raise TypeError("controller must be a TimeViewController")
        self._controller = controller
        self._time_range = controller.time_range
        self._range = controller.frame_range

    @property
    def range_start(self) -> int:
        return self._range[0]

    @property
    def range_end(self) -> int:
        return self._range[1]

    @property
    def time_range(self) -> tuple[int, int]:
        return self._time_range

    def sync_from_state(self, state: TimeViewState) -> None:
        self._time_range = (
            state.time_range_start,
            state.time_range_end,
        )
        self._range = (
            state.frame_range_start,
            state.frame_range_end,
        )

    def drag_start_to(self, frame: int) -> None:
        self._controller.set_frame_range_start(frame)

    def drag_end_to(self, frame: int) -> None:
        self._controller.set_frame_range_end(frame)


class SimCacheView:
    """Read-only projection of the Controller simulation cache range."""

    def __init__(self) -> None:
        self._cache_range: tuple[int, int] | None = None

    @property
    def cache_range(self) -> tuple[int, int] | None:
        return self._cache_range

    def sync_from_state(self, state: TimeViewState) -> None:
        self._cache_range = state.sim_cache_range


class TimeView:
    """Qt-independent semantic View over one :class:`TimeViewController`."""

    def __init__(self, controller: TimeViewController) -> None:
        if not isinstance(controller, TimeViewController):
            raise TypeError("controller must be a TimeViewController")
        self._controller = controller
        self._frame_range_slider = FrameRangeSlider(controller)
        self._sim_cache_view = SimCacheView()
        self._callbacks: list[TimeStateCallback] = []
        self._controller.subscribe(self._on_controller_state)
        self._on_controller_state(controller.state)

    @property
    def controller(self) -> TimeViewController:
        return self._controller

    @property
    def state(self) -> TimeViewState:
        return self._controller.state

    @property
    def frame_range_slider(self) -> FrameRangeSlider:
        return self._frame_range_slider

    @property
    def current_frame(self) -> int:
        return self._controller.current_frame

    @property
    def frame_range(self) -> tuple[int, int]:
        return self._controller.frame_range

    @property
    def time_range(self) -> tuple[int, int]:
        return self._controller.time_range

    @property
    def sim_cache_view(self) -> SimCacheView:
        return self._sim_cache_view

    def set_current_frame(self, frame: int) -> None:
        self._controller.set_current_frame(frame)

    def play(self) -> None:
        self._controller.play()

    def pause(self) -> None:
        self._controller.pause()

    def advance(self, frames: int = 1) -> None:
        self._controller.advance(frames)

    def subscribe(self, callback: TimeStateCallback) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(self, callback: TimeStateCallback) -> None:
        if callback not in self._callbacks:
            raise ValueError("callback is not subscribed")
        self._callbacks.remove(callback)

    def _on_controller_state(self, state: TimeViewState) -> None:
        self._frame_range_slider.sync_from_state(state)
        self._sim_cache_view.sync_from_state(state)
        for callback in tuple(self._callbacks):
            callback(state)


__all__ = [
    "FrameRangeSlider",
    "SimCacheView",
    "TimeView",
]
