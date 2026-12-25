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

"""Modern Rich Live terminal dashboard and non-TTY fallback display for StepProfiler."""

from __future__ import annotations

import sys
import time
from typing import Any

from lambdasim.profiling.profiler import PhaseStats, ProfilingConfig, StepProfiler

__all__ = ["PlainTextDisplay", "RichLiveDisplay", "create_display"]

_SPARK_CHARS = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"


def _sparkline(values: tuple[float, ...], width: int = 24) -> str:
    if not values:
        return "\u2500" * min(8, width)
    tail = values[-width:]
    lo = min(tail)
    hi = max(tail)
    span = hi - lo
    if span <= 1e-9:
        return _SPARK_CHARS[3] * len(tail)
    out = []
    scale = len(_SPARK_CHARS) - 1
    for v in tail:
        idx = int(round((v - lo) / span * scale))
        idx = max(0, min(scale, idx))
        out.append(_SPARK_CHARS[idx])
    return "".join(out)


def _memory_footer() -> str:
    parts: list[str] = []
    try:
        import psutil

        proc = psutil.Process()
        rss_gb = proc.memory_info().rss / (1024**3)
        sys_pct = psutil.virtual_memory().percent
        parts.append(f"RAM {rss_gb:.2f} GiB (sys {sys_pct:.0f}%)")
    except Exception:
        pass
    try:
        import ektro as ek

        for device in ek.get_devices():
            if str(device) == "cpu":
                continue
            total = float(device.total_memory) / (1024**3)
            free = float(device.free_memory) / (1024**3)
            if total <= 0.0:
                continue
            used = max(total - free, 0.0)
            kind = str(device).split(":", 1)[0].upper()
            parts.append(f"{kind} VRAM {used:.2f}/{total:.2f} GiB")
            break
    except Exception:
        pass
    return "  |  ".join(parts) if parts else "Memory: N/A"


def _share_color(share_pct: float) -> str:
    if share_pct >= 50.0:
        return "bold red"
    if share_pct >= 25.0:
        return "bold yellow"
    if share_pct >= 10.0:
        return "cyan"
    return "green"


def _share_bar(share_pct: float, width: int = 12) -> str:
    clamped = max(0.0, min(100.0, share_pct))
    filled = int(round(clamped / 100.0 * width))
    return "\u2588" * filled + "\u2591" * (width - filled)


class PlainTextDisplay:
    """Clean periodic heartbeat + end-of-run table for non-TTY logs and Ray workers."""

    def __init__(self, config: ProfilingConfig) -> None:
        """Store the profiling configuration."""
        self._config = config
        self._last_print = time.perf_counter()

    def start(self) -> None:
        """Start the plain-text display."""
        return None

    def update(self, profiler: StepProfiler) -> None:
        """Print a periodic summary line when the interval has elapsed."""
        interval = self._config.log_interval_sec
        if interval <= 0.0:
            return
        now = time.perf_counter()
        if now - self._last_print < interval:
            return
        self._last_print = now
        info = profiler.summary()
        top_phases = [p for p in info["phases"] if p["depth"] <= 1][:4]
        breakdown = " ".join(f"{p['name']}={p['share_pct']:.1f}%" for p in top_phases)
        print(
            f"[perf] envs={info['num_envs']} step={info['total_steps']} | "
            f"step_fps={info['step_fps']:.2f} | env_fps={info['env_fps']:.1f} | {breakdown}",
            flush=True,
        )

    def finish(self, profiler: StepProfiler) -> None:
        """Print the final phase table."""
        print("\n" + profiler.format_table() + "\n", flush=True)


class RichLiveDisplay:
    """Modern btop-inspired live terminal dashboard powered by ``rich``."""

    def __init__(self, config: ProfilingConfig) -> None:
        """Create the rich console and live display state."""
        from rich.console import Console
        from rich.live import Live

        self._config = config
        self._console = Console()
        self._live: Live | None = None
        self._last_refresh = 0.0
        self._min_refresh_interval = 0.25

    def _build_renderable(self, profiler: StepProfiler, *, final: bool = False) -> Any:
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        info = profiler.summary()
        stats: list[PhaseStats] = profiler.phase_stats()

        status_badge = "[bold green]DONE[/bold green]" if final else "[bold cyan]LIVE[/bold cyan]"
        sync_badge = "[bold yellow]SYNC[/bold yellow]" if info["sync_device"] else "[dim]ASYNC[/dim]"
        spark = _sparkline(profiler.env_fps_history, width=22)

        header = Text.from_markup(
            f"{status_badge}  [bold white]{info['title']}[/bold white]   "
            f"[dim]envs[/dim] [bold magenta]{info['num_envs']}[/bold magenta]  "
            f"[dim]step[/dim] [bold]{info['measured_steps']}/{info['total_steps']}[/bold]  "
            f"[dim]mode[/dim] {sync_badge}\n"
            f"[bold green]{info['env_fps']:,.1f}[/bold green] [dim]env-step/s[/dim]   "
            f"[bold cyan]{info['step_fps']:.2f}[/bold cyan] [dim]step/s[/dim]   "
            f"[dim]step[/dim] {info['avg_step_ms']:.2f}ms  "
            f"[dim]period[/dim] {info['avg_period_ms']:.2f}ms   "
            f"[cyan]{spark}[/cyan]"
        )

        table = Table(expand=True, box=None, pad_edge=False, show_header=True, header_style="bold dim")
        table.add_column("Phase", style="white", no_wrap=True)
        table.add_column("Calls", justify="right", width=6, style="dim")
        table.add_column("Mean", justify="right", width=9)
        table.add_column("P50", justify="right", width=9)
        table.add_column("P95", justify="right", width=9)
        table.add_column("Max", justify="right", width=9)
        table.add_column("Share", justify="left", width=23)

        for st in stats:
            indent = "  " * st.depth + ("\u251c\u2500 " if st.depth > 0 else "")
            color = _share_color(st.share_pct)
            name_style = "bold white" if st.depth == 0 else "white"
            bar = _share_bar(st.share_pct, width=12)
            calls_str = (
                f"{st.calls_per_step:.0f}x"
                if abs(st.calls_per_step - round(st.calls_per_step)) < 0.05
                else f"{st.calls_per_step:.1f}x"
            )
            table.add_row(
                f"[{name_style}]{indent}{st.name}[/{name_style}]",
                calls_str,
                f"{st.mean_ms:.2f}ms",
                f"{st.p50_ms:.2f}ms",
                f"{st.p95_ms:.2f}ms",
                f"{st.max_ms:.2f}ms",
                f"[{color}]{bar} {st.share_pct:5.1f}%[/{color}]",
            )

        if not stats:
            table.add_row("[dim]Warming up...[/dim]", "-", "-", "-", "-", "-", "-")

        footer = Text.from_markup(f"[dim]{_memory_footer()}[/dim]")
        body = Group(header, Text(""), table, Text(""), footer)
        border_style = "green" if final else "bright_blue"
        return Panel(body, border_style=border_style, padding=(0, 1))

    def start(self) -> None:
        """Start the live display refresh loop."""
        from rich.live import Live

        if self._live is None:
            self._live = Live(
                console=self._console,
                refresh_per_second=4,
                transient=False,
                auto_refresh=False,
            )
            self._live.start()

    def update(self, profiler: StepProfiler) -> None:
        """Refresh the live dashboard when the throttle interval elapsed."""
        if self._live is None:
            return
        now = time.perf_counter()
        if now - self._last_refresh < self._min_refresh_interval:
            return
        self._last_refresh = now
        self._live.update(self._build_renderable(profiler, final=False), refresh=True)

    def finish(self, profiler: StepProfiler) -> None:
        """Render the final table and stop the live display."""
        if self._live is not None:
            self._live.update(self._build_renderable(profiler, final=True), refresh=True)
            self._live.stop()
            self._live = None
        else:
            self._console.print(self._build_renderable(profiler, final=True))


def create_display(config: ProfilingConfig) -> RichLiveDisplay | PlainTextDisplay | None:
    """Select ``RichLiveDisplay`` for interactive terminals and ``PlainTextDisplay`` otherwise."""
    if not config.enabled:
        return None
    if config.live_ui and sys.stdout.isatty():
        try:
            import rich  # noqa: F401

            return RichLiveDisplay(config)
        except ImportError:
            pass
    return PlainTextDisplay(config)
