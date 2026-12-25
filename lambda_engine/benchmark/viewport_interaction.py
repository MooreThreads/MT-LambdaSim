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

"""Measure the actual demo, geometry, Guides and Qt/GL event paths without optimization patches."""
from __future__ import annotations

import argparse
import cProfile
import ctypes
import functools
import hashlib
import json
import math
import pstats
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'lambda_engine/src'), str(ROOT / 'src'), str(ROOT)]

from PySide6.QtCore import QTimer, QEvent, QPointF, Qt, QObject
from PySide6.QtGui import QSurfaceFormat, QMouseEvent
from PySide6.QtWidgets import QApplication

import lambda_engine.ui.qt_viewport as qt_module
import lambdasim.scene.scene_object as object_module
from examples.scene_render_qt import build_scene
from lambda_engine.app import create_application
from lambda_engine.integrations import LambdaRenderViewportDelegate
from lambda_engine.ui import ViewportManager, create_main_window
from lambda_engine.ui.outliner import SceneOutliner
from lambda_engine.ui.scene_viewport_controller import SceneViewportController
from lambda_engine.ui.viewport import SceneViewport
from lambda_engine.ui.qt_viewport import QtOpenGLRenderer, QtViewportWidget
from lambda_engine.ui.gizmo_screen_geometry import resolve_gizmo_screen_layout
from lambda_engine.ui.gizmo_controller import TranslateAxisPick


class InputIsolation(QObject):
    def __init__(self, study):
        super().__init__(study.widget)
        self.study = study
        self.filtered = 0

    def eventFilter(self, watched, event):
        # OS buttons remain released while the harness injects a synthetic
        # drag.  Ignore only unsolicited OS hover moves during that test.
        if (self.study.args.mouse_input and not self.study.injecting
                and self.study.widget._gizmo_drag_active
                and (event.type() in (QEvent.Type.FocusOut, QEvent.Type.Leave, QEvent.Type.MouseButtonRelease)
                     or event.type() == QEvent.Type.MouseMove and event.buttons() == Qt.MouseButton.NoButton)):
            self.filtered += 1
            return True
        return False


def summary(values):
    ordered = sorted(values)
    return {
        'count': len(values),
        'mean_ms': statistics.mean(values) * 1000,
        'median_ms': statistics.median(values) * 1000,
        'p95_ms': ordered[min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)] * 1000,
    }


class Study:
    def __init__(self, args):
        self.args = args
        self.active = False
        self.samples = []
        self.stage_times = defaultdict(list)
        self.phase_samples = {}
        self.phase_stages = {}
        self.phase = 'warmup'
        self.phases = iter(('orbit', 'object_rt', 'camera_rt'))
        self.pending = False
        self.paint_finished = False
        self.profiler = cProfile.Profile() if args.profile else None
        self.output = Path(args.output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.install_hooks()
        if args.swap_interval is not None:
            fmt = QSurfaceFormat.defaultFormat()
            fmt.setSwapInterval(args.swap_interval)
            QSurfaceFormat.setDefaultFormat(fmt)
        self.app = create_application()
        print('IMPORT', qt_module.__file__, object_module.__file__, flush=True)
        assert ROOT in Path(qt_module.__file__).parents
        assert ROOT in Path(object_module.__file__).parents
        started = perf_counter()
        self.scene = build_scene()
        print('SCENE LOADED', perf_counter() - started, flush=True)
        delegate = LambdaRenderViewportDelegate(device='vulkan:0', device_id=0, spp=1)
        self.instance = ViewportManager.get_instance().create_viewport(scene=self.scene, render_mode='opengl', render_callback=delegate)
        self.viewport = self.instance.viewport
        self.viewport.frame_scene()
        self.window = create_main_window(viewport_id=self.instance.viewport_id)
        if args.foreground:
            self.window.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.window.resize(args.width, args.height)
        self.widget = self.window.viewport_widget
        self.controller = self.window.editor_layout.controller
        self.injecting = False
        self.input_isolation = InputIsolation(self)
        self.widget.installEventFilter(self.input_isolation)
        def fail_on_qt_exception(kind, error, traceback):
            sys.__excepthook__(kind, error, traceback)
            self.app.exit(2)
        sys.excepthook = fail_on_qt_exception
        if not args.no_parameter_timer:
            panel = self.window.editor_layout.parameter_panel
            binding = self.controller.parameter_binding
            panel_widget = self.window.editor_layout.parameter_panel_widget
            def sync_parameters():
                selection = panel.selection
                focus = QApplication.focusWidget()
                if selection is None or QApplication.activePopupWidget() is not None:
                    return
                if focus is not None and (focus is panel_widget or panel_widget.isAncestorOf(focus)):
                    return
                binding.sync(selection, panel.editors)
            self.parameter_timer = QTimer(self.window)
            self.parameter_timer.setInterval(30)
            self.parameter_timer.timeout.connect(sync_parameters)
            self.parameter_timer.start()
        self.window.show()
        if args.foreground:
            self.window.raise_()
            self.window.activateWindow()
            self.widget.setFocus()
        self.widget.frameSwapped.connect(self.on_swapped)
        QTimer.singleShot(800, self.begin)

    def install_hooks(self):
        if self.args.stages:
            methods = (
                (SceneViewportController, 'sync'),
                (SceneOutliner, 'snapshot'),
                (SceneOutliner, 'guide_records'),
                (SceneViewport, 'sync_scene_object'),
                (QtOpenGLRenderer, 'draw'),
                (object_module.SceneObject, '_refresh_pose'),
            )
            for cls, name in methods:
                self.wrap_stage(cls, name)
        original_paint = QtViewportWidget.paintGL
        study = self
        @functools.wraps(original_paint)
        def paint(widget):
            started = perf_counter()
            result = original_paint(widget)
            if study.args.gpu_finish and study.active:
                widget.context().functions().glFinish()
            if study.active and study.pending:
                study.paint_time = perf_counter() - started
                study.paint_finished = True
            return result
        QtViewportWidget.paintGL = paint

    def wrap_stage(self, cls, name):
        original = getattr(cls, name)
        study = self
        key = cls.__name__ + '.' + name
        @functools.wraps(original)
        def measured(*args, **kwargs):
            started = perf_counter()
            result = original(*args, **kwargs)
            if study.active:
                study.stage_times[key].append(perf_counter() - started)
            return result
        setattr(cls, name, measured)

    def begin(self):
        self.widget.makeCurrent()
        context = self.widget.context()
        assert context is not None and context.isValid() and self.widget.defaultFramebufferObject() != 0
        functions = context.functions()
        self.metadata = {
            'renderer': functions.glGetString(0x1F01),
            'vendor': functions.glGetString(0x1F00),
            'version': functions.glGetString(0x1F02),
            'screen_hz': self.app.primaryScreen().refreshRate(),
            'swap_interval': context.format().swapInterval(),
            'widget_size': [self.widget.width(), self.widget.height()],
            'window_size': [self.window.width(), self.window.height()],
            'source_root': str(ROOT),
            'args': vars(self.args),
            'objects': [{
                'name': obj.name,
                'nodes': len(obj.model.geo_domain.xform_nodes),
                'views': obj.model.geo_domain.num_geo_views(),
                'points': sum(geo.num_points() for geo in obj.model.geo_domain.geometries),
            } for obj in self.scene.object_list],
        }
        self.widget.doneCurrent()
        print('GL', json.dumps(self.metadata, ensure_ascii=False), flush=True)
        if self.args.render_loop:
            # Keep the real Qt FBO/context but avoid compositor presentation
            # and duplicate native repaint work in this throughput-only test.
            self.window.hide()
        self.next_phase()

    def next_phase(self):
        if self.phase != 'warmup':
            if self.args.mouse_input:
                event = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(*self.last_mouse), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
                self.send_mouse(event)
            if self.profiler:
                self.profiler.disable()
                self.profiler.dump_stats(str(self.output / (self.phase + '.prof')))
                with (self.output / (self.phase + '_profile.txt')).open('w') as f:
                    pstats.Stats(self.profiler, stream=f).strip_dirs().sort_stats('cumtime').print_stats(45)
                self.profiler.clear()
            self.phase_samples[self.phase] = self.samples
            self.phase_stages[self.phase] = {key: summary(values) for key, values in self.stage_times.items()}
            print('PHASE', self.phase, self.phase_summary(), flush=True)
            self.widget.grabFramebuffer().save(str(self.output / (self.phase + '.png')))
            (self.output / (self.phase + '_state.json')).write_text(json.dumps(self.state_signature(), ensure_ascii=False, indent=2))
        self.active = False
        self.samples = []
        self.stage_times.clear()
        self.phase = next(self.phases, 'done')
        if self.phase == 'done':
            self.finish()
            return
        if self.phase == 'orbit':
            self.controller.select(None)
        elif self.phase == 'object_rt':
            self.controller.select(self.scene.get_object(self.args.object_name))
        else:
            snapshot = self.controller.outliner.snapshot()
            node = next(node for node in snapshot.nodes if node.canonical_path and node.canonical_path.endswith('/Camera_X'))
            selection = self.controller.outliner.selection_for_key(node.key)
            self.controller.on_prim_selected(selection)
        if self.phase != 'orbit':
            assert self.controller._gizmo_context is not None
            self.base_transform = tuple(self.controller.selected_object_gizmo.world_xform)
        if self.args.mouse_input:
            self.begin_mouse_interaction()
        self.active = True
        self.phase_started = perf_counter()
        self.last_swapped = self.phase_started
        if self.profiler:
            self.profiler.enable()
        QTimer.singleShot(0, self.advance)

    def advance(self):
        self.started = perf_counter()
        self.pending = True
        self.paint_finished = False
        if self.args.mouse_input:
            index = len(self.samples) + 1
            if self.phase == 'orbit':
                position = (self.drag_start[0] + index * 5, self.drag_start[1] + index)
            else:
                assert self.widget._gizmo_drag_active and self.viewport.gizmo_drag_active, 'synthetic drag ended unexpectedly'
                offset = math.sin(index * 0.15) * 20
                position = (self.drag_start[0] + self.drag_direction[0] * offset, self.drag_start[1] + self.drag_direction[1] * offset)
            self.last_mouse = position
            event = QMouseEvent(QEvent.Type.MouseMove, QPointF(*position), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            self.send_mouse(event)
        elif self.phase == 'orbit':
            self.viewport.orbit_by_pixels(1.0, 0.2)
        else:
            matrix = list(self.base_transform)
            matrix[3] += math.sin(len(self.samples) * 0.15) * 0.025
            self.controller._gizmo_context._on_gizmo_change(tuple(matrix))
        self.action_time = perf_counter() - self.started
        self.widget.update()
        if self.args.render_loop:
            frame = self.widget.grabFramebuffer()
            assert not frame.isNull()
            self.complete_sample()

    def on_swapped(self):
        if self.args.render_loop:
            return
        self.complete_sample()

    def complete_sample(self):
        if not self.active or not self.pending or not self.paint_finished:
            return
        now = perf_counter()
        self.samples.append({'action_s': self.action_time, 'paint_s': self.paint_time, 'wall_s': now - self.started, 'interval_s': now - self.last_swapped})
        self.last_swapped = now
        self.pending = False
        if len(self.samples) >= self.args.frames:
            QTimer.singleShot(0, self.next_phase)
        else:
            QTimer.singleShot(0, self.advance)

    def phase_summary(self):
        return {key: summary([sample[key] for sample in self.samples]) for key in ('action_s', 'paint_s', 'wall_s', 'interval_s')}

    def finish(self):
        results = {'metadata': self.metadata, 'samples': self.phase_samples, 'stages': self.phase_stages}
        results['summary'] = {phase: {key: summary([sample[key] for sample in samples]) for key in ('action_s', 'paint_s', 'wall_s', 'interval_s')} for phase, samples in self.phase_samples.items()}
        results['filtered_external_hover_events'] = self.input_isolation.filtered
        (self.output / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print('RESULT', self.output, flush=True)
        self.window.close()
        self.app.quit()

    def state_signature(self):
        def digest(array):
            assert str(array.device) == 'cpu'
            return hashlib.sha256(ctypes.string_at(array.ptr, array.nbytes)).hexdigest()
        return {
            'camera': repr(self.viewport.camera),
            'diagnostics': self.window.editor_layout.render_diagnostics_overlay.text(),
            'objects': [{
                'name': obj.name,
                'world': digest(obj.geo_pose.world_xforms),
                'points': [digest(geo.point_attribs['P']) for geo in obj.model.geo_domain.geometries],
                'bounds': None if obj.world_bounds is None else (tuple(obj.world_bounds.min), tuple(obj.world_bounds.max)),
            } for obj in self.scene.object_list],
            'guide_points': [tuple(tuple(float(x) for x in point) for point in record.world_points)
                             for record in self.controller.outliner.guide_records(selection=self.controller.selected_prim)],
        }

    def begin_mouse_interaction(self):
        width, height = self.widget.width(), self.widget.height()
        if self.phase == 'orbit':
            self.drag_start = (width * 0.5, height * 0.5)
        else:
            gizmo = self.controller.selected_object_gizmo
            origin = tuple(gizmo.world_xform[i] for i in (3, 7, 11))
            layout = resolve_gizmo_screen_layout(gizmo.size_pixels)
            length = self.viewport.camera_controller.world_length_for_screen_pixels(origin, height, layout.translate_axis_pixels)
            assert length is not None
            for fraction in (0.5, 0.75, 0.95):
                point = self.viewport.camera_controller.project_world_to_screen((origin[0] + length * fraction, origin[1], origin[2]), width, height)
                assert point is not None
                pick = self.viewport._pick_transform_gizmo_handle(*point, width, height)
                if isinstance(pick, TranslateAxisPick) and pick.handle == 'x':
                    self.drag_start = point
                    break
            else:
                raise RuntimeError('real X-axis Gizmo was not hittable')
            end = self.viewport.camera_controller.project_world_to_screen((origin[0] + length * 1.5, origin[1], origin[2]), width, height)
            assert end is not None
            delta = (end[0] - self.drag_start[0], end[1] - self.drag_start[1])
            distance = math.hypot(*delta)
            self.drag_direction = (delta[0] / distance, delta[1] / distance)
        self.last_mouse = self.drag_start
        event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(*self.drag_start), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        self.send_mouse(event)
        if self.phase != 'orbit':
            assert self.widget._gizmo_drag_active

    def send_mouse(self, event):
        self.injecting = True
        try:
            QApplication.sendEvent(self.widget, event)
        finally:
            self.injecting = False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real viewport interaction benchmark; FBO throughput differs from screen FPS")
    parser.add_argument('--output', required=True)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--object-name', default='g1d')
    parser.add_argument('--gpu-finish', action='store_true')
    parser.add_argument('--render-loop', action='store_true')
    parser.add_argument('--mouse-input', action='store_true')
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error('--frames must be positive')
    args.width, args.height = 1500, 900
    args.stages, args.profile, args.foreground = True, False, True
    args.swap_interval, args.no_parameter_timer = None, False
    study = Study(args)
    return study.app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
