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

"""Low-overhead hierarchical performance profiling for LambdaSim v0.7."""

from lambdasim.profiling.display import PlainTextDisplay, RichLiveDisplay, create_display
from lambdasim.profiling.profiler import (
    PhaseStats,
    ProfilingConfig,
    StepProfiler,
    get_active_profiler,
    profile_phase,
    profiling_session,
    record_phase,
    reset_active_profiler,
    set_active_profiler,
)

__all__ = [
    "PhaseStats",
    "PlainTextDisplay",
    "ProfilingConfig",
    "RichLiveDisplay",
    "StepProfiler",
    "create_display",
    "get_active_profiler",
    "profile_phase",
    "profiling_session",
    "record_phase",
    "reset_active_profiler",
    "set_active_profiler",
]
