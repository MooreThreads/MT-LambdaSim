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

"""Real-window workcell benchmark; FPS uses adjacent completed swaps."""
from __future__ import annotations

import argparse
import ctypes
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import signal
import time

from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from lambda_engine.app import create_application
from lambda_engine.ui import ViewportManager, create_main_window
from lambda_engine.ui.viewport import PickIdCodec
from lambda_engine.ui.qt_viewport import QtViewportWidget
from lambdasim.scene.scene import Scene
from lambdasim.scene.scene_object import VisualizationSetting


class InputIsolation(QObject):
    def eventFilter(self, watched, event):
        return event.type() in (
            QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
            QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove,
            QEvent.Type.Wheel, QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
        )


class WorkcellStudy:
    def __init__(self, scene_path: Path, output: Path, frames: int):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        self.frames = frames
        self.app = create_application(["viewport-workcell-benchmark"])
        self.isolation = InputIsolation(self.app)
        self.app.installEventFilter(self.isolation)
        self.phase = 0
        self.index = 0
        self.pending = False
        self.samples = []
        self.results = {}
        self.paint_ms = 0.
        self.color_calls = []
        self.uploads = []
        self.batch_builds = []
        self.id_passes = []
        self.widget = None
        self.original_paint = QtViewportWidget.paintGL
        QtViewportWidget.paintGL = lambda widget: self.begin(widget)
        self.started = time.perf_counter()
        self.last_swap = self.started
        source_paths = (
            Path("lambda_engine/src/lambda_engine/ui/qt_viewport.py"),
            Path("lambda_engine/src/lambda_engine/ui/viewport_opaque_batches.py"),
            Path("lambda_engine/src/lambda_engine/ui/outliner.py"),
        )
        self.metadata = {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dirty_diff": subprocess.check_output(["git", "diff"], text=True),
            "asset": str(scene_path),
            "asset_sha256": hashlib.sha256(scene_path.read_bytes()).hexdigest(),
            "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in source_paths if p.exists()},
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "warmup_frames": 5,
            "environment": {name: os.environ.get(name) for name in (
                "__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME",
                "__GL_SYNC_TO_VBLANK", "QT_QPA_PLATFORM", "QT_SCALE_FACTOR", "vblank_mode")},
            "cpu": Path("/proc/cpuinfo").read_text().split("model name", 1)[1].splitlines()[0],
            "power_profile": subprocess.run(["powerprofilesctl", "get"], text=True,
                                            capture_output=True).stdout.strip(),
        }
        (output / "benchmark_source.py").write_bytes(Path(__file__).read_bytes())
        scene = Scene()
        scene.device = "cpu"
        obj = scene.add_usd__ektro(str(scene_path), name="Workcell")
        obj.visualization = VisualizationSetting(mode="surface")
        self.instance = ViewportManager.get_instance().create_viewport(
            viewport_id="workcell_performance", scene=scene, render_mode="opengl")
        self.window = create_main_window(viewport_id=self.instance.viewport_id)
        self.window.resize(1700, 1050)
        self.window.viewport_widget.setFixedSize(973, 559)
        self.window.viewport_widget.set_grid_visible(False)
        self.window.setWindowTitle("Viewport workcell benchmark — input isolated")
        self.window.show()

    def begin(self, widget):
        started = time.perf_counter()
        self.original_paint(widget)
        self.paint_ms = (time.perf_counter() - started) * 1000.
        if self.widget is not None:
            return
        self.widget = widget
        if not widget.isValid() or not widget.defaultFramebufferObject():
            raise RuntimeError("Workcell benchmark requires a real OpenGL window")
        renderer = widget._renderer
        draw = renderer._draw_mesh_record
        renderer._draw_mesh_record = lambda *a, **kw: (
            self.color_calls.append(1), draw(*a, **kw))[1]
        object_id = renderer._object_id_pass.render
        renderer._object_id_pass.render = lambda *a, **kw: (
            self.id_passes.append(1), object_id(*a, **kw))[1]
        if hasattr(renderer, "_opaque_batches"):
            build = renderer._opaque_batches._build_batch
            renderer._opaque_batches._build_batch = lambda *a, **kw: (
                self.batch_builds.append(1), build(*a, **kw))[1]
        for resource in renderer._resources.values():
            write = resource.position_buffer.write
            resource.position_buffer.write = lambda *a, original=write: (
                self.uploads.append(a[-1]), original(*a))[1]
        widget.frameSwapped.connect(self.on_swapped)
        functions = widget.context().functions()
        self.metadata.update(
            gl_vendor=str(functions.glGetString(0x1F00)),
            gl_renderer=str(functions.glGetString(0x1F01)),
            gl_version=str(functions.glGetString(0x1F02)),
            swap_interval=widget.context().format().swapInterval(),
            screen_hz=widget.screen().refreshRate(),
            pixels=widget._framebuffer_size(),
            dpr=widget.devicePixelRatioF(),
            window_size=(self.window.width(), self.window.height()),
            records=len(self.instance.viewport.snapshot.records),
            first_paint_s=time.perf_counter() - self.started,
            source_position_bytes=sum(resource.position_count * 12 for resource in renderer._resources.values()),
            source_triangle_count=sum(resource.triangle_index_count // 3 for resource in renderer._resources.values()),
            batch_count=(len(renderer._opaque_batches._batches) if hasattr(renderer, "_opaque_batches") else 0),
            batch_triangle_count=(sum(batch.resource.triangle_index_count // 3
                for batch in renderer._opaque_batches._batches.values()) if hasattr(renderer, "_opaque_batches") else 0),
            batch_gpu_bytes=(sum(batch.resource.position_count * 12 + batch.resource.triangle_index_count * 4
                for batch in renderer._opaque_batches._batches.values()) if hasattr(renderer, "_opaque_batches") else 0),
        )
        (self.output / "metadata.json").write_text(json.dumps(self.metadata, indent=2))
        print("CONTEXT", self.metadata["gl_renderer"], flush=True)
        self.watchdog = QTimer(self.app)
        self.watchdog.setInterval(1000)
        self.watchdog.timeout.connect(self.advance)
        self.watchdog.start()
        QTimer.singleShot(500, self.advance)

    def advance(self):
        if self.pending:
            if time.perf_counter() - self.requested > 2.:
                print("WATCHDOG re-requesting pending frame", flush=True)
                self.widget.update()
            return
        self.color_calls.clear()
        self.uploads.clear()
        self.batch_builds.clear()
        self.id_passes.clear()
        if self.index == 0:
            camera = self.instance.viewport.camera
            camera.position = (-8.5, -10.8, 8.8)
            camera.target = (0., -.7, .65)
            camera.up = (0., 0., 1.)
            camera.fov_y_degrees = 43.
            self.instance.viewport.camera_controller.sync_from_camera()
        assert tuple(self.instance.viewport.camera.target) == (0., -.7, .65)
        self.requested = time.perf_counter()
        if self.phase % 2:
            self.instance.viewport.orbit_by_pixels(.8, .1)
        self.pending = True
        self.widget.update()

    def on_swapped(self):
        if not self.pending:
            return
        now = time.perf_counter()
        interval = (now - self.last_swap) * 1000.
        self.last_swap = now
        self.pending = False
        self.index += 1
        if self.widget.render_callback_error:
            raise RuntimeError(self.widget.render_callback_error)
        if self.index > 5:
            self.samples.append(dict(
                interval_ms=interval, request_ms=(now-self.requested)*1000.,
                paint_ms=self.paint_ms, color_draws=len(self.color_calls),
                position_uploads=len(self.uploads), uploaded_bytes=sum(self.uploads),
                batch_builds=len(self.batch_builds), id_passes=len(self.id_passes)))
        if self.index < self.frames + 5:
            QTimer.singleShot(0, self.advance)
            return
        name = f"round_{self.phase//2+1}_" + ("orbit" if self.phase % 2 else "static")
        summary = {}
        for key in self.samples[0]:
            values = sorted(sample[key] for sample in self.samples)
            summary[key] = dict(mean=statistics.mean(values), median=statistics.median(values),
                                p95=values[math.ceil(.95*len(values))-1])
        summary["fps"] = 1000. / summary["interval_ms"]["mean"]
        self.results[name] = dict(samples=self.samples, summary=summary,
                                  camera=repr(self.widget._active_camera()))
        print(name, json.dumps(summary), flush=True)
        image = self.widget.grabFramebuffer()
        image.save(str(self.output / (name + ".png")))
        renderer = self.widget._renderer
        if self.phase == 0 and hasattr(renderer, "_opaque_batches"):
            cache = renderer._opaque_batches
            sync = cache.sync
            cache.sync = lambda *args: ((), frozenset())
            try:
                reference = self.widget.grabFramebuffer()
            finally:
                cache.sync = sync
            reference.save(str(self.output / "same_context_original.png"))
            a = image.convertToFormat(QImage.Format.Format_RGBA8888)
            b = reference.convertToFormat(QImage.Format.Format_RGBA8888)
            candidate_bytes, original_bytes = bytes(a.constBits()), bytes(b.constBits())
            assert len(candidate_bytes) == len(original_bytes)
            offsets = [i for i, (x, y) in enumerate(zip(candidate_bytes, original_bytes)) if x != y]
            pixels = sorted(set(i // 4 for i in offsets))
            comparison = dict(differing_bytes=len(offsets), compared_bytes=len(candidate_bytes),
                differing_pixels=len(pixels), pixels=[dict(x=i % a.width(), y=i // a.width(),
                    candidate=list(candidate_bytes[i*4:i*4+4]), original=list(original_bytes[i*4:i*4+4]))
                    for i in pixels])
            (self.output / "same_context_comparison.json").write_text(json.dumps(comparison, indent=2))
        (self.output / "results.json").write_text(json.dumps(
            dict(metadata=self.metadata, phases=self.results), indent=2))
        self.phase += 1
        self.index = 0
        self.samples = []
        if self.phase < 6:
            QTimer.singleShot(0, self.advance)
            return
        self.finish()

    def finish(self):
        self.watchdog.stop()
        renderer = self.widget._renderer
        if not hasattr(renderer, "_opaque_batches"):
            QtViewportWidget.paintGL = self.original_paint
            self.window.close()
            self.app.quit()
            return
        self.widget.makeCurrent()
        snapshot, camera = self.instance.viewport.snapshot, self.instance.viewport.camera
        options = dict(restore_framebuffer=self.widget.defaultFramebufferObject())
        started = time.perf_counter()
        renderer.render_object_id(snapshot, camera, **options)
        first_pick_ms = (time.perf_counter() - started) * 1000.
        started = time.perf_counter()
        renderer.render_object_id(snapshot, camera, **options)
        repeat_pick_ms = (time.perf_counter() - started) * 1000.
        width, height = self.widget._framebuffer_size()
        pixels = [(x*width//10, y*height//10) for x in range(1, 10) for y in range(1, 10)]
        tokens = [renderer.read_pick_id(x, y, **options) for x, y in pixels]
        allowed = {PickIdCodec.encode(r.object_id, r.view_id) for r in snapshot.records}
        assert all(token == (0, 0, 0, 0) or token in allowed for token in tokens)
        original_position = camera.position
        selected = next(PickIdCodec.decode(*token) for token in tokens if token != (0, 0, 0, 0))
        cache, selected_timings = renderer._opaque_batches, {}
        sync = cache.sync
        try:
            for mode in ("batched", "original_color"):
                camera.position = original_position
                self.instance.viewport.camera_controller.sync_from_camera()
                if mode == "original_color":
                    cache.sync = lambda *args: ((), frozenset())
                values = []
                for _ in range(30):
                    self.instance.viewport.orbit_by_pixels(.8, .1)
                    started = time.perf_counter()
                    renderer.draw(snapshot, camera, selected_object_id=selected[0],
                                  selected_view_ids=(selected[1],), **options)
                    values.append((time.perf_counter()-started)*1000.)
                selected_timings[mode] = dict(mean_ms=statistics.mean(values),
                    p95_ms=sorted(values)[math.ceil(.95*len(values))-1])
        finally:
            cache.sync = sync
        camera.position = original_position
        renderer.render_object_id(snapshot, camera, **options)
        reference_tokens = [renderer.read_pick_id(x, y, **options) for x, y in pixels]
        assert reference_tokens == tokens
        interaction = dict(first_pick_ms=first_pick_ms, repeat_pick_ms=repeat_pick_ms,
            pick_pixels=pixels, pick_tokens=tokens, pick_reference_equal=True,
            selected_cpu_submission=selected_timings,
            note="Selected timings are CPU submission time, not presented FPS.")
        (self.output / "interactions.json").write_text(json.dumps(interaction, indent=2))
        camera.position, camera.target, camera.up = (-8.5, -10.8, 8.8), (0., -.7, .65), (0., 0., 1.)
        camera.fov_y_degrees = 43.
        comparison = json.loads((self.output / "same_context_comparison.json").read_text())
        depths = {}
        try:
            for mode in ("batched", "original_color"):
                if mode == "original_color":
                    cache.sync = lambda *args: ((), frozenset())
                renderer.draw(snapshot, camera, **options)
                values = []
                for pixel in comparison["pixels"]:
                    depth = ctypes.c_float()
                    renderer._functions.glReadPixels(pixel["x"], height-1-pixel["y"],
                                                      1, 1, 0x1902, 0x1406, depth)
                    values.append(depth.value)
                depths[mode] = values
        finally:
            cache.sync = sync
        renderer.render_object_id(snapshot, camera, **options)
        paths = {(r.object_id, r.view_id): r.source.view.desc.path for r in snapshot.records}
        differences = []
        for index, pixel in enumerate(comparison["pixels"]):
            token = renderer.read_pick_id(pixel["x"], pixel["y"], **options)
            item = dict(pixel, candidate_depth=depths["batched"][index],
                        original_depth=depths["original_color"][index],
                        original_view_path=paths.get(PickIdCodec.decode(*token)))
            differences.append(item)
        (self.output / "difference_depths.json").write_text(json.dumps(differences, indent=2))
        self.widget.doneCurrent()
        QtViewportWidget.paintGL = self.original_paint
        self.window.close()
        self.app.quit()


def main():
    faulthandler.register(signal.SIGUSR1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    if args.frames < 1 or not args.scene.is_file():
        parser.error("requires a real scene file and positive frame count")
    study = WorkcellStudy(args.scene, args.output, args.frames)
    return study.app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
