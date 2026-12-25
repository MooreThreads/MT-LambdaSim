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

"""Real-window grid A/B benchmark. Run from the repository root with GUI dependencies."""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import time

from PySide6.QtOpenGL import QOpenGLTimerQuery

from lambda_engine.app import create_application
from lambda_engine.ui import ViewportManager
from lambdasim.scene.scene import Scene
from lambdasim.scene.scene_object import VisualizationSetting


def summarize(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
            "p95_ms": ordered[math.ceil(len(values) * .95) - 1], "count": len(values)}


class Study:
    def __init__(self, scene_name, size):
        self.app = create_application(["viewport-grid-benchmark"])
        scene = Scene()
        if scene_name == "g1_d":
            robot = scene.add_urdf__ektro("assets/robots/g1_d/g1_d_with_dex1_1.urdf", name="g1_d")
            robot.visualization = VisualizationSetting(mode="surface")
        self.instance = ViewportManager.get_instance().create_viewport(scene=scene)
        self.widget = ViewportManager.get_instance().create_qt_widget(self.instance.viewport_id)
        self.widget.resize(*size)
        self.widget.show()
        for _ in range(5):
            self.app.processEvents()
        if not self.widget.isValid():
            raise RuntimeError("benchmark requires a real desktop OpenGL context")
        self.widget.makeCurrent()
        self.functions = self.widget.context().extraFunctions()
        self.grid = self.widget._renderer._grid
        self.in_grid = False
        self.upload_bytes = 0
        self.original_arrays = self.functions.glDrawArrays
        self.functions.glDrawArrays = self.draw_arrays
        self.original_uploads = [(buffer, buffer.allocate) for buffer in self.grid._buffers]
        for buffer, original in self.original_uploads:
            buffer.allocate = partial(self.upload, original)
        self.original_draw = self.grid.draw
        self.grid.draw = self.draw_measured_grid
        self.measuring = False
        self.samples = []
        self.pending = []
        self.pool = []
        for _ in range(32):
            first, last = QOpenGLTimerQuery(), QOpenGLTimerQuery()
            if not first.create() or not last.create():
                raise RuntimeError("GPU timer query unavailable; no GPU result can be reported")
            self.pool.append((first, last))
        self.metadata = {
            "vendor": str(self.functions.glGetString(0x1F00)),
            "renderer": str(self.functions.glGetString(0x1F01)),
            "version": str(self.functions.glGetString(0x1F02)),
            "size": self.widget._framebuffer_size(),
            "logical_size": (self.widget.width(), self.widget.height()),
            "dpi_ratio": self.widget.devicePixelRatioF(), "scene": scene_name,
        }
        paths = [Path("lambda_engine/src/lambda_engine/ui/viewport_grid.py")]
        paths.extend(Path("lambda_engine/src/lambda_engine/engine_asset/ogl/shader").glob("viewport_grid*.glsl"))
        self.metadata["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

    def upload(self, original, data, size):
        if self.measuring:
            self.upload_bytes += size
        return original(data, size)

    def draw_arrays(self, *arguments):
        if self.measuring and self.in_grid:
            self.current["draw_calls"] = self.current.get("draw_calls", 0) + 1
        return self.original_arrays(*arguments)

    def draw_measured_grid(self, *arguments):
        if not self.measuring:
            return self.original_draw(*arguments)
        queries = self.pool.pop() if self.pool else None
        if queries is not None:
            queries[0].recordTimestamp()
        begin = time.perf_counter_ns()
        self.in_grid = True
        self.original_draw(*arguments)
        self.in_grid = False
        self.current["grid_cpu_ms"] = (time.perf_counter_ns() - begin) / 1e6
        if queries is not None:
            queries[1].recordTimestamp()
            self.pending.append((queries, self.current))

    def collect_queries(self):
        remaining = []
        for queries, sample in self.pending:
            if not queries[1].isResultAvailable():
                remaining.append((queries, sample))
                continue
            sample["grid_gpu_ms"] = (queries[1].waitForResult() - queries[0].waitForResult()) / 1e6
            self.pool.append(queries)
        self.pending = remaining

    def trajectory(self, frame):
        phase, t = divmod(frame % 2000, 500)
        t /= 499
        camera = self.instance.viewport.camera
        camera.target = (0., 0., 0.)
        camera.position = (3., -3., 2.5)
        if phase == 1:
            angle = 2 * math.pi * t
            camera.position = (4 * math.cos(angle), 4 * math.sin(angle), 2.5)
        elif phase == 2:
            offset = 100 * t - 50
            camera.target = (offset, offset, 0.)
            camera.position = (offset + 3, offset - 3, 2.5)
        elif phase == 3:
            distance = 10 ** (-1 + 4 * t)
            camera.position = (3 * distance, -3 * distance, 2.5 * distance)
        return ("static", "orbit", "pan", "zoom")[phase]

    def run(self, rounds=3, frames=2000):
        for index in range(200):
            self.trajectory(index)
            self.widget.paintGL()
        identities = (tuple(self.grid._buffers), tuple(self.grid._arrays), self.grid._texture)
        for run in range(rounds):
            for frame in range(frames):
                phase = self.trajectory(frame)
                for enabled in ((True, False) if frame % 2 else (False, True)):
                    self.widget.set_grid_visible(enabled)
                    self.widget.makeCurrent()
                    self.current = {"round": run, "frame": frame, "phase": phase, "enabled": enabled}
                    self.measuring = True
                    begin = time.perf_counter_ns()
                    self.widget.paintGL()
                    self.current["paint_cpu_ms"] = (time.perf_counter_ns() - begin) / 1e6
                    self.measuring = False
                    self.samples.append(self.current)
                    self.functions.glFlush()
                    self.collect_queries()
                if frame % 32 == 0:
                    self.app.processEvents()
            print(f"round {run + 1}/{rounds} complete", flush=True)
        self.widget.makeCurrent()
        self.functions.glFlush()
        deadline = time.monotonic() + 5
        while self.pending and time.monotonic() < deadline:
            self.collect_queries()
        if self.pending:
            raise RuntimeError("GPU query results did not complete")
        assert identities == (tuple(self.grid._buffers), tuple(self.grid._arrays), self.grid._texture)
        assert self.functions.glGetError() == 0
        enabled = [s for s in self.samples if s["enabled"]]
        disabled = [s for s in self.samples if not s["enabled"]]
        pairs = {(s["round"], s["frame"]): s for s in disabled}
        paint_delta = [s["paint_cpu_ms"] - pairs[(s["round"], s["frame"])]["paint_cpu_ms"] for s in enabled]
        result = {"metadata": self.metadata, "samples": self.samples,
                  "grid_cpu": summarize([s["grid_cpu_ms"] for s in enabled]),
                  "grid_gpu_raw": summarize([s["grid_gpu_ms"] for s in enabled if "grid_gpu_ms" in s]),
                  "gpu_empty_query": summarize([s["grid_gpu_ms"] for s in disabled if "grid_gpu_ms" in s]),
                  "gpu_query_missing": {
                      "enabled": sum("grid_gpu_ms" not in s for s in enabled),
                      "disabled": sum("grid_gpu_ms" not in s for s in disabled),
                  },
                  "paint_cpu_paired_delta": summarize(paint_delta),
                  "draw_calls_when_visible": sorted({s.get("draw_calls", 0) for s in enabled}),
                  "draw_calls_when_hidden": sorted({s.get("draw_calls", 0) for s in disabled}),
                  "warm_frame_upload_bytes": self.upload_bytes,
                  "resources_unchanged": True}
        self.grid.draw = self.original_draw
        self.functions.glDrawArrays = self.original_arrays
        for buffer, original in self.original_uploads:
            buffer.allocate = original
        # Qt query destructors release their IDs in the still-current context.
        # Explicit destroy followed by wrapper destruction crashes PySide6 6.11.
        self.pool.clear()
        self.widget.close()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("empty", "g1_d"), default="empty")
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()) / "lambdasim-grid-benchmark.json")
    args = parser.parse_args()
    size = tuple(map(int, args.size.split("x")))
    if len(size) != 2 or min(size) <= 0:
        parser.error("--size must be WIDTHxHEIGHT with positive dimensions")
    start = time.perf_counter_ns()
    study = Study(args.scene, size)
    initialization = (time.perf_counter_ns() - start) / 1e6
    result = study.run()
    result["initialization_ms"] = initialization
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
