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

"""Encode RGB image streams to MP4 files."""

from __future__ import annotations

import itertools
from bisect import bisect_right
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from typing import Any

__all__ = ["FrameSchedule", "VideoSink"]


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameSchedule:
    """Resample completed physics ticks onto integer video frame boundaries."""

    total_ticks: int
    """Duration of the sampled interval in physics ticks."""
    total_frames: int
    """Number of frames to write over the interval."""
    start_tick: int = 0
    """Exclusive first boundary; the last frame samples start_tick + total_ticks."""
    camera_switches: tuple[tuple[int, str], ...] = ()
    """Ordered (absolute tick, camera name) cuts effective on and after the given tick."""

    def __post_init__(self):
        if type(self.start_tick) is not int or any(
            type(n) is not int or n <= 0 for n in (self.total_ticks, self.total_frames)
        ):
            raise ValueError("FrameSchedule requires an integer start and positive integer tick and frame counts")
        cuts = tuple((tick, name) for tick, name in self.camera_switches)
        if any(type(tick) is not int or not isinstance(name, str) or not name for tick, name in cuts) or any(
            a[0] >= b[0] for a, b in itertools.pairwise(cuts)
        ):
            raise ValueError("camera_switches requires increasing integer ticks and camera names")
        object.__setattr__(self, "camera_switches", cuts)

    @classmethod
    def prefix(cls, *, stride: int, total_frames: int, start_tick: int = 0, camera_switches=()) -> FrameSchedule:
        """Capture once every stride ticks, stopping after the requested frame count."""
        if type(stride) is not int or stride <= 0:
            raise ValueError("stride must be a positive integer")
        return cls(
            total_ticks=stride * total_frames,
            total_frames=total_frames,
            start_tick=start_tick,
            camera_switches=camera_switches,
        )

    def capture_due(self, tick: int, renderer, video: VideoSink, *, camera: str | None = None, env_id: int = 0) -> int:
        """Append frames due at this completed tick and return how many were written.

        Use one initially empty sink per schedule. A missed capture is an error:
        the renderer only has access to the current physical state.
        """
        if type(tick) is not int:
            raise TypeError("tick must be an integer")
        elapsed = tick - self.start_tick
        if not 0 < elapsed <= self.total_ticks:
            return 0
        previous = (elapsed - 1) * self.total_frames // self.total_ticks
        end = elapsed * self.total_frames // self.total_ticks
        if video.frames < previous:
            raise ValueError(f"missed scheduled frames before tick {tick}")
        count = end - video.frames
        if count <= 0:
            return 0
        index = bisect_right(self.camera_switches, tick, key=itemgetter(0))
        camera = self.camera_switches[index - 1][1] if index else camera
        frame = renderer.capture(env_id=env_id, camera=camera)
        for _ in range(count):
            video.append(frame)
        return count


class VideoSink:
    """Stream RGB frames into an H.264 MP4 container."""

    def __init__(self, path: str | Path, *, fps: int = 30) -> None:
        """Configure the output file path and playback frame rate before ``open()``.

        Args:
            path: Destination ``.mp4`` file path; parent directories are created on ``open()``.
            fps: Output playback rate in frames per second ``[Hz]``.
        """
        self.path = Path(path)
        self.fps = int(fps)
        self._writer = None
        self.frames = 0

    def open(self) -> None:
        """Open the encoder for this output path and playback rate."""
        if self._writer is not None:
            raise RuntimeError("VideoSink already open")
        import imageio.v2 as imageio

        self.path.parent.mkdir(exist_ok=True, parents=True)
        self._writer = imageio.get_writer(
            str(self.path), fps=self.fps, codec="libx264", output_params=["-threads", "1"]
        )

    def append(self, frame: Any) -> None:
        """Encode one RGB image at the configured playback rate."""
        if self._writer is None:
            raise RuntimeError("VideoSink must be opened")
        raw = frame.numpy() if hasattr(frame, "numpy") else frame
        self._writer.append_data(raw)
        self.frames += 1

    def close(self) -> None:
        """Flush the encoder and finish the output container."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
