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

"""Check read-only capture timing and camera cuts independently of encoding."""

import pytest

from lambdasim import FrameSchedule


class Recorder:
    def __init__(self):
        self.images = []
        self.calls = []

    @property
    def frames(self):
        return len(self.images)

    def capture(self, *, env_id, camera):
        self.calls.append((env_id, camera))
        return len(self.calls)

    def append(self, frame):
        self.images.append(frame)


def test_whole_motion_oversampling_uses_one_capture_per_tick():
    schedule = FrameSchedule(total_ticks=3, total_frames=8, start_tick=-2, camera_switches=((0, "near"), (1, "wide")))
    recorder = Recorder()
    counts = [schedule.capture_due(t, recorder, recorder, camera="pickup", env_id=2) for t in range(-2, 3)]
    assert counts == [0, 2, 3, 3, 0]
    assert recorder.images == [1, 1, 2, 2, 2, 3, 3, 3]
    assert recorder.calls == [(2, "pickup"), (2, "near"), (2, "wide")]
    assert schedule.capture_due(1, recorder, recorder) == 0


def test_prefix_stops_at_frame_limit_and_rejects_missed_captures():
    capture = FrameSchedule.prefix(stride=2, total_frames=2).capture_due
    recorder = Recorder()
    with pytest.raises(ValueError, match="missed"):
        capture(4, recorder, recorder)
    assert [capture(t, recorder, recorder) for t in range(7)] == [0, 0, 1, 0, 1, 0, 0]


@pytest.mark.parametrize(
    "fields", [{"total_ticks": 0}, {"total_frames": True}, {"camera_switches": ((1, "main"), (1, "next"))}]
)
def test_invalid_schedule(fields):
    with pytest.raises(ValueError):
        FrameSchedule(**({"total_ticks": 3, "total_frames": 1} | fields))
