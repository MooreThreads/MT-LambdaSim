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

"""Unit tests for lambdasim.profiling (StepProfiler, profile_phase, RichLiveDisplay)."""

from __future__ import annotations

import json
import pytest
from pathlib import Path
import time

from lambdasim.profiling import (
    ProfilingConfig,
    RichLiveDisplay,
    StepProfiler,
    get_active_profiler,
    profile_phase,
    profiling_session,
    record_phase,
)


def test_disabled_profiler_is_noop():
    with profiling_session(ProfilingConfig(enabled=False)) as prof:
        assert get_active_profiler() is None
        prof.begin_step()
        with profile_phase("physics.step"):
            pass
        prof.end_step(num_envs=4)
        assert prof.step_count == 0
        assert prof.summary()["phases"] == []


def test_nested_phases_warmup_and_exports(tmp_path: Path):
    out_dir = tmp_path / "perf_out"

    @profile_phase("decorated.sub")
    def _helper() -> None:
        time.sleep(0.001)

    cfg = ProfilingConfig(
        enabled=True,
        sync_device=False,
        warmup_steps=1,
        live_ui=False,
        log_interval_sec=0.0,
        export_dir=str(out_dir),
        record_trace=True,
        title="UnitTest Perf",
        num_envs=8,
    )
    with profiling_session(cfg) as prof:
        assert get_active_profiler() is prof
        for _ in range(4):
            prof.begin_step()
            with profile_phase("world.step"):
                with profile_phase("physics.step"):
                    time.sleep(0.002)
                _helper()
            with profile_phase("planner.curobo"):
                record_phase("planner.curobo.solve", 0.0015)
            prof.end_step(num_envs=8)

    assert get_active_profiler() is None
    summary = prof.summary()
    assert summary["total_steps"] == 4
    assert summary["measured_steps"] == 3
    assert summary["num_envs"] == 8
    assert summary["env_fps"] > 0.0

    by_name = {p["name"]: p for p in summary["phases"]}
    assert by_name["world.step"]["depth"] == 0
    assert by_name["physics.step"]["parent"] == "world.step"
    assert by_name["physics.step"]["depth"] == 1
    assert by_name["decorated.sub"]["parent"] == "world.step"
    assert by_name["planner.curobo.solve"]["parent"] == "planner.curobo"
    assert by_name["planner.curobo.solve"]["mean_ms"] >= 1.4

    summary_file = out_dir / "perf_summary.json"
    trace_file = out_dir / "perf_trace.json"
    assert summary_file.is_file()
    assert trace_file.is_file()
    loaded = json.loads(summary_file.read_text(encoding="utf-8"))
    assert loaded["title"] == "UnitTest Perf"
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert len(trace["traceEvents"]) >= 12


def test_from_env_parses_flags(monkeypatch):
    monkeypatch.setenv("ROBOEVOLVE_PERF", "1")
    monkeypatch.setenv("ROBOEVOLVE_PERF_SYNC", "true")
    monkeypatch.setenv("ROBOEVOLVE_PERF_WARMUP", "3")
    monkeypatch.setenv("ROBOEVOLVE_PERF_TRACE", "1")
    monkeypatch.setenv("ROBOEVOLVE_PERF_OUT", "/tmp/perf_test")
    cfg = ProfilingConfig.from_env(num_envs=16)
    assert cfg.enabled is True
    assert cfg.sync_device is True
    assert cfg.warmup_steps == 3
    assert cfg.record_trace is True
    assert cfg.export_dir == "/tmp/perf_test"
    assert cfg.num_envs == 16
