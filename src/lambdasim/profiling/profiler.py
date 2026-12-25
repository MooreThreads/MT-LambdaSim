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

"""Low-overhead hierarchical step profiler with optional device synchronization."""

from __future__ import annotations

from collections import deque
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from functools import wraps
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, TypeVar

__all__ = [
    "PhaseStats",
    "ProfilingConfig",
    "StepProfiler",
    "get_active_profiler",
    "profile_phase",
    "profiling_session",
    "record_phase",
    "reset_active_profiler",
    "set_active_profiler",
]

_F = TypeVar("_F", bound=Callable[..., Any])


class _NoopContext(AbstractContextManager[None]):
    """Zero-allocation no-op context manager used when profiling is disabled."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


_NOOP_CTX = _NoopContext()
_ACTIVE_PROFILER: ContextVar[StepProfiler | None] = ContextVar("lambdasim_active_profiler", default=None)


def _env_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _make_device_sync_fn(device: str | None) -> Callable[[], None]:
    """Build a lightweight device synchronization callback for Ektro devices."""
    sync_fns: list[Callable[[], None]] = []
    try:
        import ektro as ek

        if hasattr(ek, "synchronize"):
            dev = device
            if dev is not None:
                sync_fns.append(lambda d=dev: ek.synchronize(d))
            else:
                sync_fns.append(ek.synchronize)
    except Exception:
        pass

    if not sync_fns:
        return lambda: None

    def _sync() -> None:
        for fn in sync_fns:
            try:
                fn()
            except Exception:
                pass

    return _sync


@dataclass(frozen=True, slots=True)
class ProfilingConfig:
    """Configuration for ``StepProfiler`` and its optional live terminal display."""

    enabled: bool = False
    """Enable profiling collection and display."""
    sync_device: bool = False
    """Synchronize the compute device before timing reads."""
    device: str | None = None
    """Device used for synchronization, or None for CPU-only synchronization."""
    warmup_steps: int = 5
    """Number of initial steps excluded from statistics."""
    window_size: int = 200
    """Rolling history length in measured steps."""
    log_interval_sec: float = 2.0
    """Minimum seconds between periodic log lines."""
    live_ui: bool = True
    """Use the rich live dashboard when available."""
    export_dir: str | None = None
    """Optional directory for exported profiling artifacts."""
    record_trace: bool = False
    """Record a per-step structured trace."""
    title: str = "LambdaSim Perf"
    """Dashboard and report title."""
    num_envs: int = 1
    """Number of environments used for throughput scaling."""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Optional metadata copied into the profile report."""

    @classmethod
    def from_env(
        cls,
        *,
        prefixes: tuple[str, ...] = ("ROBOEVOLVE_PERF", "LAMBDASIM_PERF"),
        device: str | None = None,
        num_envs: int = 1,
        title: str = "LambdaSim Perf",
        metadata: dict[str, Any] | None = None,
    ) -> ProfilingConfig:
        """Build a ``ProfilingConfig`` from environment variables."""

        def _get(suffix: str = "") -> str | None:
            for prefix in prefixes:
                key = f"{prefix}_{suffix}" if suffix else prefix
                val = os.environ.get(key)
                if val is not None and val != "":
                    return val
            return None

        enabled = _env_truthy(_get())
        sync_device = _env_truthy(_get("SYNC"))
        record_trace = _env_truthy(_get("TRACE"))
        live_raw = _get("LIVE")
        live_ui = True if live_raw is None else _env_truthy(live_raw)
        export_dir = _get("OUT")
        warmup_raw = _get("WARMUP")
        warmup_steps = int(warmup_raw) if warmup_raw is not None else 5
        interval_raw = _get("INTERVAL")
        log_interval_sec = float(interval_raw) if interval_raw is not None else 2.0
        window_raw = _get("WINDOW")
        window_size = int(window_raw) if window_raw is not None else 200
        return cls(
            enabled=enabled,
            sync_device=sync_device,
            device=device,
            warmup_steps=max(0, warmup_steps),
            window_size=max(1, window_size),
            log_interval_sec=max(0.0, log_interval_sec),
            live_ui=live_ui,
            export_dir=export_dir,
            record_trace=record_trace,
            title=title,
            num_envs=max(1, int(num_envs)),
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True, slots=True)
class PhaseStats:
    """Aggregated timing statistics for one phase over the post-warmup window."""

    name: str
    """Hierarchical phase name."""
    parent: str | None
    """Parent phase name, or None for a root phase."""
    depth: int
    """Nesting depth of the phase."""
    steps: int
    """Number of measured steps in the window."""
    total_calls: int
    """Total phase calls recorded in the window."""
    calls_per_step: float
    """Average number of phase calls per measured step."""
    mean_ms: float
    """Mean phase duration [ms]."""
    p50_ms: float
    """Median phase duration [ms]."""
    p95_ms: float
    """95th percentile phase duration [ms]."""
    max_ms: float
    """Maximum phase duration [ms]."""
    total_ms: float
    """Total phase duration [ms]."""
    share_pct: float
    """Percentage of total measured time spent in the phase."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parent": self.parent,
            "depth": self.depth,
            "steps": self.steps,
            "total_calls": self.total_calls,
            "calls_per_step": round(self.calls_per_step, 3),
            "mean_ms": round(self.mean_ms, 4),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "total_ms": round(self.total_ms, 3),
            "share_pct": round(self.share_pct, 2),
        }


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class _ActivePhaseContext(AbstractContextManager[None]):
    """Lightweight per-phase timing context."""

    __slots__ = ("_profiler", "_name", "_parent", "_start")

    def __init__(self, profiler: StepProfiler, name: str) -> None:
        self._profiler = profiler
        self._name = name
        self._parent: str | None = None
        self._start: float = 0.0

    def __enter__(self) -> None:
        self._parent, self._start = self._profiler._enter_phase(self._name)
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._profiler._exit_phase(self._name, self._parent, self._start)
        return None


class StepProfiler:
    """Hierarchical, Genesis-inspired step profiler with optional live Rich display.

    Design goals:
    - Zero hot-path file I/O: all samples are accumulated in memory and exported only on
      explicit ``export_*`` or ``close()``.
    - Zero overhead when disabled: ``phase()`` returns a pre-allocated ``_NOOP_CTX`` singleton.
    - Explicit ``step`` vs ``period`` tracking so external work (for example policy inference)
      is reflected in ``env_fps``.
    - Optional ``sync_device`` mode to attribute asynchronous GPU/MUSA kernel latency accurately.
    """

    def __init__(self, config: ProfilingConfig | None = None) -> None:
        """Initialize profiler configuration and optional display."""
        self.config = config or ProfilingConfig()
        self._enabled = bool(self.config.enabled)
        self._sync_fn = (
            _make_device_sync_fn(self.config.device) if (self._enabled and self.config.sync_device) else None
        )
        self._num_envs = max(1, int(self.config.num_envs))

        self._step_count = 0
        self._measured_steps = 0
        self._in_step = False
        self._step_start: float | None = None
        self._prev_step_start: float | None = None
        self._trace_origin_us = time.perf_counter() * 1e6

        self._stack: list[str] = []
        self._cur_phase_time: dict[str, float] = {}
        self._cur_phase_calls: dict[str, int] = {}

        self._phase_order: list[str] = []
        self._phase_parent: dict[str, str | None] = {}

        w = self.config.window_size
        self._step_times: deque[float] = deque(maxlen=w)
        self._period_times: deque[float] = deque(maxlen=w)
        self._env_fps_history: deque[float] = deque(maxlen=60)
        self._phase_history: dict[str, deque[float]] = {}
        self._phase_total_s: dict[str, float] = {}
        self._phase_total_calls: dict[str, int] = {}
        self._latest: dict[str, float] = {}

        self._step_records: list[dict[str, Any]] = []
        self._trace_events: list[dict[str, Any]] = []
        self._pid = os.getpid()

        self._display: Any = None
        self._closed = False

        if self._enabled:
            from lambdasim.profiling.display import create_display

            self._display = create_display(self.config)
            if self._display is not None:
                self._display.start()

    @property
    def enabled(self) -> bool:
        """Return whether profiling is enabled."""
        return self._enabled

    @property
    def num_envs(self) -> int:
        """Return the environment count used for throughput scaling."""
        return self._num_envs

    @num_envs.setter
    def num_envs(self, value: int) -> None:
        """Set the environment count used for throughput scaling."""
        self._num_envs = max(1, int(value))

    @property
    def step_count(self) -> int:
        """Return the number of completed steps."""
        return self._step_count

    @property
    def measured_steps(self) -> int:
        """Return the number of measured steps after warmup."""
        return self._measured_steps

    @property
    def latest(self) -> dict[str, float]:
        """Wall time in seconds for every phase in the most recently completed step."""
        return dict(self._latest)

    @property
    def env_fps_history(self) -> tuple[float, ...]:
        """Return the rolling environment FPS history."""
        return tuple(self._env_fps_history)

    def _register_phase(self, name: str, parent: str | None) -> None:
        if name not in self._phase_parent:
            self._phase_parent[name] = parent
            self._phase_order.append(name)
            self._phase_history[name] = deque(maxlen=self.config.window_size)
            self._phase_total_s[name] = 0.0
            self._phase_total_calls[name] = 0
        elif self._phase_parent[name] is None and parent is not None:
            self._phase_parent[name] = parent

    def phase(self, name: str) -> AbstractContextManager[None]:
        """Return a context manager timing ``name`` inside the current step."""
        if not self._enabled:
            return _NOOP_CTX
        return _ActivePhaseContext(self, name)

    def _enter_phase(self, name: str) -> tuple[str | None, float]:
        parent = self._stack[-1] if self._stack else None
        self._register_phase(name, parent)
        self._stack.append(name)
        return parent, time.perf_counter()

    def _exit_phase(self, name: str, parent: str | None, start: float) -> None:
        if self._sync_fn is not None:
            self._sync_fn()
        end = time.perf_counter()
        elapsed = max(0.0, end - start)
        if self._stack and self._stack[-1] == name:
            self._stack.pop()
        elif name in self._stack:
            self._stack.remove(name)
        self._accumulate(name, parent, elapsed, start, end)

    def record(self, name: str, duration_s: float, *, parent: str | None = None) -> None:
        """Record an externally measured duration (e.g., from a planner subprocess)."""
        if not self._enabled:
            return
        resolved_parent = parent if parent is not None else (self._stack[-1] if self._stack else None)
        self._register_phase(name, resolved_parent)
        now = time.perf_counter()
        elapsed = max(0.0, float(duration_s))
        self._accumulate(name, resolved_parent, elapsed, now - elapsed, now)

    def _accumulate(self, name: str, parent: str | None, elapsed: float, start: float, end: float) -> None:
        if self._in_step:
            self._cur_phase_time[name] = self._cur_phase_time.get(name, 0.0) + elapsed
            self._cur_phase_calls[name] = self._cur_phase_calls.get(name, 0) + 1
        elif self._step_count == 0:
            self._phase_history[name].append(elapsed)
            self._phase_total_s[name] += elapsed
            self._phase_total_calls[name] += 1
            self._latest[name] = elapsed

        if self.config.record_trace:
            self._trace_events.append(
                {
                    "name": name,
                    "cat": parent or "root",
                    "ph": "X",
                    "ts": round(start * 1e6 - self._trace_origin_us, 1),
                    "dur": round(elapsed * 1e6, 1),
                    "pid": self._pid,
                    "tid": threading.get_ident(),
                }
            )

    def begin_step(self) -> None:
        """Open a new step timing frame."""
        if not self._enabled:
            return
        self._in_step = True
        self._step_start = time.perf_counter()
        self._cur_phase_time.clear()
        self._cur_phase_calls.clear()

    def end_step(self, *, num_envs: int | None = None) -> None:
        """Close the current step frame, update rolling metrics, and refresh display."""
        if not self._enabled or not self._in_step or self._step_start is None:
            return
        if self._sync_fn is not None:
            self._sync_fn()
        end = time.perf_counter()
        if num_envs is not None:
            self._num_envs = max(1, int(num_envs))

        step_s = max(1e-9, end - self._step_start)
        period_s = (self._step_start - self._prev_step_start) if self._prev_step_start is not None else step_s
        period_s = max(step_s, period_s)

        self._step_count += 1
        self._prev_step_start = self._step_start
        self._in_step = False

        latest = dict(self._cur_phase_time)
        latest["step"] = step_s
        latest["period"] = period_s
        self._latest = latest

        is_warmup = self._step_count <= self.config.warmup_steps
        self._step_records.append(
            {
                "step": self._step_count,
                "warmup": is_warmup,
                "step_ms": round(step_s * 1000.0, 4),
                "period_ms": round(period_s * 1000.0, 4),
                "phases_ms": {k: round(v * 1000.0, 4) for k, v in self._cur_phase_time.items()},
                "phase_calls": {k: int(v) for k, v in self._cur_phase_calls.items() if v > 1},
            }
        )

        if not is_warmup:
            self._measured_steps += 1
            self._step_times.append(step_s)
            self._period_times.append(period_s)
            self._env_fps_history.append(self._num_envs / period_s)
            for name, dur in self._cur_phase_time.items():
                self._phase_history[name].append(dur)
                self._phase_total_s[name] += dur
                self._phase_total_calls[name] += self._cur_phase_calls.get(name, 1)

        if self._display is not None:
            self._display.update(self)

    def _ordered_tree(self) -> list[tuple[str, int]]:
        children: dict[str | None, list[str]] = {}
        for name in self._phase_order:
            parent = self._phase_parent.get(name)
            if parent not in self._phase_parent:
                parent = None
            children.setdefault(parent, []).append(name)

        ordered: list[tuple[str, int]] = []
        visited: set[str] = set()

        def _visit(node: str, depth: int) -> None:
            if node in visited:
                return
            visited.add(node)
            ordered.append((node, depth))
            for child in children.get(node, ()):
                _visit(child, depth + 1)

        for root in children.get(None, ()):
            _visit(root, 0)
        for name in self._phase_order:
            if name not in visited:
                _visit(name, 0)
        return ordered

    def phase_stats(self) -> list[PhaseStats]:
        """Compute hierarchical ``PhaseStats`` over the post-warmup rolling window."""
        avg_step_s = (sum(self._step_times) / len(self._step_times)) if self._step_times else 0.0
        denom_ms = avg_step_s * 1000.0
        if denom_ms <= 0.0:
            root_sum = sum(
                (sum(self._phase_history[n]) / len(self._phase_history[n])) * 1000.0
                for n in self._phase_order
                if self._phase_parent.get(n) is None and self._phase_history.get(n)
            )
            denom_ms = root_sum

        stats: list[PhaseStats] = []
        for name, depth in self._ordered_tree():
            samples_s = list(self._phase_history.get(name, ()))
            if not samples_s:
                continue
            samples_ms = sorted(s * 1000.0 for s in samples_s)
            mean_ms = sum(samples_ms) / len(samples_ms)
            total_calls = self._phase_total_calls.get(name, len(samples_s))
            steps = len(samples_s)
            calls_per_step = total_calls / max(1, self._measured_steps or steps)
            share_pct = (mean_ms / denom_ms * 100.0) if denom_ms > 0.0 else 0.0
            stats.append(
                PhaseStats(
                    name=name,
                    parent=self._phase_parent.get(name),
                    depth=depth,
                    steps=steps,
                    total_calls=total_calls,
                    calls_per_step=calls_per_step,
                    mean_ms=mean_ms,
                    p50_ms=_percentile(samples_ms, 0.50),
                    p95_ms=_percentile(samples_ms, 0.95),
                    max_ms=samples_ms[-1],
                    total_ms=self._phase_total_s.get(name, 0.0) * 1000.0,
                    share_pct=share_pct,
                )
            )
        return stats

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of throughput and phase breakdowns."""
        avg_step_ms = (sum(self._step_times) / len(self._step_times) * 1000.0) if self._step_times else 0.0
        avg_period_ms = (
            (sum(self._period_times) / len(self._period_times) * 1000.0) if self._period_times else avg_step_ms
        )
        step_fps = (1000.0 / avg_period_ms) if avg_period_ms > 0.0 else 0.0
        env_fps = step_fps * self._num_envs
        return {
            "title": self.config.title,
            "num_envs": self._num_envs,
            "device": self.config.device,
            "sync_device": self.config.sync_device,
            "total_steps": self._step_count,
            "measured_steps": self._measured_steps,
            "warmup_steps": self.config.warmup_steps,
            "avg_step_ms": round(avg_step_ms, 4),
            "avg_period_ms": round(avg_period_ms, 4),
            "step_fps": round(step_fps, 3),
            "env_fps": round(env_fps, 3),
            "metadata": dict(self.config.metadata),
            "phases": [st.to_dict() for st in self.phase_stats()],
            "steps": list(self._step_records),
        }

    def format_table(self) -> str:
        """Render a clean plain-text hierarchical performance summary table."""
        info = self.summary()
        lines = [
            f"=== {info['title']} (envs={info['num_envs']}, steps={info['measured_steps']}/{info['total_steps']}, "
            f"warmup={info['warmup_steps']}, sync={info['sync_device']}) ===",
            f"Throughput: {info['step_fps']:.2f} step/s | {info['env_fps']:.2f} env-step/s "
            f"(step={info['avg_step_ms']:.2f} ms, period={info['avg_period_ms']:.2f} ms)",
            "",
            f"{'Phase':<36} {'Calls':>6} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} {'Max(ms)':>9} {'Share':>8}",
            "-" * 92,
        ]
        for st in self.phase_stats():
            indent = "  " * st.depth + ("|- " if st.depth > 0 else "")
            label = f"{indent}{st.name}"
            if len(label) > 36:
                label = label[:33] + "..."
            calls_str = (
                f"{st.calls_per_step:.0f}x"
                if abs(st.calls_per_step - round(st.calls_per_step)) < 0.05
                else f"{st.calls_per_step:.1f}x"
            )
            lines.append(
                f"{label:<36} {calls_str:>6} {st.mean_ms:>9.2f} {st.p50_ms:>9.2f} {st.p95_ms:>9.2f} "
                f"{st.max_ms:>9.2f} {st.share_pct:>7.1f}%"
            )
        return "\n".join(lines)

    def export_json(self, path: str | Path) -> Path:
        """Write ``summary()`` to a structured JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    def export_steps_jsonl(self, path: str | Path) -> Path:
        """Write per-step timing records as compact one-JSON-per-line JSONL."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(rec, ensure_ascii=False) for rec in self._step_records]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return target

    def export_chrome_trace(self, path: str | Path) -> Path:
        """Write collected phase spans in Chrome Trace / Perfetto JSON format."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"traceEvents": self._trace_events, "displayTimeUnit": "ms"}
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return target

    def close(self) -> None:
        """Finalize display, print final summary, and flush configured exports."""
        if self._closed:
            return
        self._closed = True
        if not self._enabled:
            return
        if self._display is not None:
            self._display.finish(self)
        if self.config.export_dir:
            out_dir = Path(self.config.export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            self.export_json(out_dir / "perf_summary.json")
            if self._step_records:
                self.export_steps_jsonl(out_dir / "perf_steps.jsonl")
            if self.config.record_trace and self._trace_events:
                self.export_chrome_trace(out_dir / "perf_trace.json")


def get_active_profiler() -> StepProfiler | None:
    """Return the active ``StepProfiler`` in the current execution context, or ``None``."""
    return _ACTIVE_PROFILER.get()


def set_active_profiler(profiler: StepProfiler | None) -> Token[StepProfiler | None]:
    """Bind ``profiler`` to the current execution context."""
    return _ACTIVE_PROFILER.set(profiler)


def reset_active_profiler(token: Token[StepProfiler | None]) -> None:
    """Restore the previous context profiler."""
    _ACTIVE_PROFILER.reset(token)


class _ProfilePhaseHandle(AbstractContextManager[None]):
    """Dual context-manager and decorator for ``profile_phase(name)``."""

    __slots__ = ("_name", "_inner")

    def __init__(self, name: str) -> None:
        self._name = name
        self._inner: AbstractContextManager[None] = _NOOP_CTX

    def __enter__(self) -> None:
        prof = _ACTIVE_PROFILER.get()
        if prof is not None and prof._enabled:
            self._inner = prof.phase(self._name)
            self._inner.__enter__()
        else:
            self._inner = _NOOP_CTX
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._inner is not _NOOP_CTX:
            self._inner.__exit__(exc_type, exc, tb)
            self._inner = _NOOP_CTX
        return None

    def __call__(self, fn: _F) -> _F:
        name = self._name

        @wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            prof = _ACTIVE_PROFILER.get()
            if prof is None or not prof._enabled:
                return fn(*args, **kwargs)
            with prof.phase(name):
                return fn(*args, **kwargs)

        return _wrapped  # type: ignore[return-value]


def profile_phase(name: str) -> _ProfilePhaseHandle:
    """Time a code block or function under ``name`` when a profiler is active.

    Supports both ``with profile_phase("physics.step"):`` and ``@profile_phase("world.render")``.
    When no profiler is active, overhead is a single ``ContextVar.get()`` check.
    """
    return _ProfilePhaseHandle(name)


def record_phase(name: str, duration_s: float, *, parent: str | None = None) -> None:
    """Record an externally measured duration into the active profiler, if any."""
    prof = _ACTIVE_PROFILER.get()
    if prof is not None and prof._enabled:
        prof.record(name, duration_s, parent=parent)


@contextmanager
def profiling_session(
    config: ProfilingConfig | None = None,
    **kwargs: Any,
) -> Iterator[StepProfiler]:
    """Create, activate, and cleanly finalize a ``StepProfiler`` session."""
    cfg = config if config is not None else ProfilingConfig(**kwargs)
    profiler = StepProfiler(cfg)
    token = set_active_profiler(profiler if profiler.enabled else None)
    try:
        yield profiler
    finally:
        reset_active_profiler(token)
        profiler.close()
