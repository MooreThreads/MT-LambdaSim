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

"""Unit and Qt offscreen integration tests for lambda_engine.LambdaRenderViewportDelegate."""

from __future__ import annotations

import ast
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ektro.tests.devices import get_devices
from PySide6.QtGui import QImage
import pytest

import lambda_engine as lev07
import lambda_engine.render_delegate as rd_mod
from lambda_engine.ui.viewport_renderer import (
    ViewportCamera,
    ViewportColorFrame,
    ViewportRenderRequest,
)
from lambdasim import DomeLight, Scene


class _FakeRGBBuffer:
    """Minimal HxWx3 uint8 buffer-protocol array without importing numpy."""

    def __init__(self, width: int, height: int, fill: tuple[int, int, int] = (40, 120, 200)) -> None:
        self.shape = (height, width, 3)
        self.dtype = type("_DType", (), {"name": "uint8"})()
        self._data = bytes(fill) * (width * height)

    def tobytes(self, order: str = "C") -> bytes:
        del order
        return self._data


class _RecordingSync:
    """Stub InteractiveRenderSync recording exact routing calls."""

    instances: list["_RecordingSync"] = []

    def __init__(self, *, scene, device, config, env_index=0, backend="ektro") -> None:
        self.scene = scene
        self.device = device
        self.config = config
        self.env_index = env_index
        self.backend = backend
        self.events: list[tuple] = []
        self.closed = False
        self.transform_sync_needs_rebuild = False
        _RecordingSync.instances.append(self)

    def build(self, *, env_index=None, display_purposes=("default", "render"), camera=None, prepare_backend=True):
        self.transform_sync_needs_rebuild = False
        self.events.append(("build", env_index, display_purposes, camera, prepare_backend, self.config.width, self.config.height))

    def set_config(self, config) -> None:
        self.config = config
        self.events.append(("set_config", config.width, config.height, config.spp, config.max_bounce))

    def sync_transforms(self, *, env_index=None) -> None:
        self.events.append(("sync_transforms", env_index))

    def sync_materials(self) -> None:
        self.events.append(("sync_materials",))

    def sync_lights(self) -> None:
        self.events.append(("sync_lights",))

    def sync_soft_geometry(self, *, env_index=None) -> None:
        self.events.append(("sync_soft_geometry", env_index))

    def sync_transform_previews(self, previews) -> None:
        self.events.append(("sync_transform_previews", tuple(name for name, _ in previews)))

    def set_camera(self, camera) -> None:
        self.events.append(("set_camera", camera.pos, camera.lookat, camera.up))

    def set_backend(self, backend) -> None:
        self.backend = backend
        self.events.append(("set_backend", backend))

    def render(self) -> dict[str, object]:
        self.events.append(("render",))
        return {"color": _FakeRGBBuffer(self.config.width, self.config.height)}

    def close(self) -> None:
        self.closed = True
        self.events.append(("close",))


@pytest.fixture(autouse=True)
def _clean_v07_singletons():
    _RecordingSync.instances.clear()
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    _RecordingSync.instances.clear()


def _make_camera(pos=(2.0, -3.0, 2.0), target=(0.0, 0.0, 0.5)) -> ViewportCamera:
    return ViewportCamera(position=pos, target=target, up=(0.0, 0.0, 1.0), fov_y_degrees=45.0, near=0.05, far=100.0)


def _finalized_scene(device: str = "cpu") -> Scene:
    scene = Scene(num_envs=1)
    scene.add_plane("ground", width=6.0, length=6.0, color=(0.45, 0.48, 0.52), physics=False)
    scene.add_sphere("ball", pos=(0.0, 0.0, 0.5), radius=0.5, color=(0.85, 0.25, 0.15), physics=False)
    scene.add_light(DomeLight(intensity=1.0, color=(1.0, 1.0, 1.0)), name="dome")
    scene.finalize(device=device)
    return scene


def test_render_delegate_has_zero_numpy_imports() -> None:
    source = Path(rd_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "numpy" and not alias.name.startswith("numpy.") for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "numpy" and not node.module.startswith("numpy.")


def test_render_delegate_validation_and_configuring_scene_support(monkeypatch) -> None:
    monkeypatch.setattr(rd_mod, "InteractiveRenderSync", _RecordingSync)
    with pytest.raises(ValueError, match="device"):
        lev07.LambdaRenderViewportDelegate(device="  ")
    with pytest.raises(ValueError, match="spp"):
        lev07.LambdaRenderViewportDelegate(spp=0)
    with pytest.raises(TypeError, match="enable_denoising"):
        lev07.LambdaRenderViewportDelegate(enable_denoising=1)  # type: ignore[arg-type]

    delegate = lev07.LambdaRenderViewportDelegate(device="cpu", backend="ektro", spp=2)
    unfinalized = Scene(num_envs=1)
    try:
        req = ViewportRenderRequest(scene=unfinalized, camera=_make_camera(), resolution=(64, 48), scene_revision=0)
        frame = delegate(req)
        assert isinstance(frame, ViewportColorFrame)
        assert isinstance(frame.color, QImage)
        assert len(_RecordingSync.instances) == 1
        assert _RecordingSync.instances[0].events[0][0] == "build"

        # Configuring -> finalized transition triggers rebuild on the same InteractiveRenderSync.
        unfinalized.finalize(device="cpu")
        _RecordingSync.instances[0].events.clear()
        delegate(ViewportRenderRequest(scene=unfinalized, camera=_make_camera(), resolution=(64, 48), scene_revision=0))
        assert _RecordingSync.instances[0].events[0][0] == "build"
        assert delegate.render_diagnostics()["build_count"] == 2

        # Switching to a new unfinalized configuring Scene (File -> New/Open) recreates InteractiveRenderSync cleanly.
        new_scene = Scene(num_envs=1)
        try:
            delegate(ViewportRenderRequest(scene=new_scene, camera=_make_camera(), resolution=(64, 48), scene_revision=0))
            assert len(_RecordingSync.instances) == 2
            assert _RecordingSync.instances[0].closed
            assert delegate.render_diagnostics()["build_count"] == 3
        finally:
            new_scene.close()

        bad_scene_req = ViewportRenderRequest(scene=object(), camera=_make_camera(), resolution=(64, 48), scene_revision=0)
        with pytest.raises(TypeError, match="Scene"):
            delegate(bad_scene_req)
    finally:
        delegate.close()
        unfinalized.close()


def test_render_delegate_incremental_routing_and_lifecycle(monkeypatch) -> None:
    monkeypatch.setattr(rd_mod, "InteractiveRenderSync", _RecordingSync)
    scene = _finalized_scene("cpu")
    try:
        delegate = lev07.LambdaRenderViewportDelegate(device="cpu", backend="ektro", spp=2, max_bounce=3)
        cam1 = _make_camera()

        # 1. Initial build + render.
        frame = delegate(ViewportRenderRequest(scene=scene, camera=cam1, resolution=(64, 48), scene_revision=1))
        assert isinstance(frame, ViewportColorFrame)
        assert isinstance(frame.color, QImage)
        assert (frame.width, frame.height) == (64, 48)
        sync = _RecordingSync.instances[0]
        assert sync.events[0][0] == "build"
        assert sync.events[-1] == ("render",)

        # 2. Identical camera & revision: no build, no set_camera, only render.
        sync.events.clear()
        delegate(ViewportRenderRequest(scene=scene, camera=cam1, resolution=(64, 48), scene_revision=1))
        assert sync.events == [("render",)]

        # 3. Transform / light / soft_geometry incremental syncs without build.
        for kind, expected in (
            ("transform", ("sync_transforms", 0)),
            ("light", ("sync_lights",)),
            ("soft_geometry", ("sync_soft_geometry", 0)),
        ):
            sync.events.clear()
            rev = 2 + ("transform", "light", "soft_geometry").index(kind)
            delegate(
                ViewportRenderRequest(
                    scene=scene,
                    camera=cam1,
                    resolution=(64, 48),
                    scene_revision=rev,
                    scene_change_kind=kind,
                )
            )
            assert sync.events == [expected, ("render",)]

        # 4. Gizmo transform previews & clear.
        sync.events.clear()
        delta = (1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        delegate(
            ViewportRenderRequest(
                scene=scene,
                camera=cam1,
                resolution=(64, 48),
                scene_revision=4,
                preview_xforms=(("ball", delta),),
            )
        )
        assert sync.events == [("sync_transform_previews", ("ball",)), ("render",)]

        sync.events.clear()
        delegate(ViewportRenderRequest(scene=scene, camera=cam1, resolution=(64, 48), scene_revision=4, preview_xforms=()))
        assert sync.events == [("sync_transform_previews", ()), ("render",)]

        # 5. Resize, camera change, set_quality, set_backend.
        sync.events.clear()
        cam2 = _make_camera(pos=(3.0, -2.0, 1.5))
        delegate(ViewportRenderRequest(scene=scene, camera=cam2, resolution=(128, 96), scene_revision=4))
        assert sync.events[0] == ("set_config", 128, 96, 2, 3)
        assert sync.events[1][0] == "set_camera"
        assert sync.events[2] == ("render",)

        sync.events.clear()
        delegate.set_quality(spp=8, max_bounce=6)
        delegate.set_backend("native")
        assert sync.events == [("set_config", 128, 96, 8, 6), ("set_backend", "native")]

        # 6. Material edits route incrementally via sync_materials(); structure triggers rebuild.
        sync.events.clear()
        delegate(
            ViewportRenderRequest(
                scene=scene,
                camera=cam2,
                resolution=(128, 96),
                scene_revision=5,
                scene_change_kind="material",
            )
        )
        assert sync.events == [("sync_materials",), ("render",)]
        assert len(_RecordingSync.instances) == 1

        sync.events.clear()
        delegate(
            ViewportRenderRequest(
                scene=scene,
                camera=cam2,
                resolution=(128, 96),
                scene_revision=6,
                scene_change_kind="structure",
            )
        )
        assert sync.events[0][0] == "build"
        assert len(_RecordingSync.instances) == 1

        diag = delegate.render_diagnostics()
        assert diag["backend"] == "native"
        assert diag["spp"] == 8
        assert diag["build_count"] == 2
        assert diag["render_count"] == 10

        # 7. Idempotent close and fail-fast after close.
        delegate.close()
        delegate.close()
        assert delegate.closed and sync.closed
        with pytest.raises(RuntimeError, match="closed"):
            delegate(ViewportRenderRequest(scene=scene, camera=cam2, resolution=(128, 96), scene_revision=6))
    finally:
        scene.close()


def test_configuring_scale_fallback_and_internal_node_pose_routing(monkeypatch) -> None:
    monkeypatch.setattr(rd_mod, "InteractiveRenderSync", _RecordingSync)
    scene = Scene(num_envs=1)
    try:
        ball = scene.add_sphere("ball", pos=(0.0, 0.0, 0.5), radius=0.4, physics=False)
        scene.add_light(DomeLight(intensity=1.0), name="dome")
        delegate = lev07.LambdaRenderViewportDelegate(device="cpu", backend="ektro", spp=2)
        app = lev07.create_application(
            scene,
            argv=["test_rd_cfg_pose"],
            render_delegate=delegate,
            activate_render_delegate=True,
        )
        vp = lev07.ViewportManager.get_instance().get_viewport("viewport")
        cam = _make_camera()

        # First frame builds configuring scene; scale change triggers fallback rebuild.
        delegate(ViewportRenderRequest(scene=scene, camera=cam, resolution=(64, 48), scene_revision=1))
        sync = _RecordingSync.instances[0]
        sync.events.clear()
        sync.transform_sync_needs_rebuild = True
        delegate(
            ViewportRenderRequest(
                scene=scene,
                camera=cam,
                resolution=(64, 48),
                scene_revision=2,
                scene_change_kind="transform",
            )
        )
        assert sync.events[0] == ("sync_transforms", 0)
        assert sync.events[1][0] == "build"
        assert sync.events[-1] == ("render",)

        # SceneViewport._on_pose_changed emits "transform" for root and "structure" for internal node.
        vp.viewport._rendered_scene_revision = vp.viewport._source_revision
        vp.viewport._on_pose_changed(ball, None)
        assert vp.viewport._pending_scene_change_kind == "transform"
        vp.viewport._rendered_scene_revision = vp.viewport._source_revision
        vp.viewport._on_pose_changed(ball, (0,))
        assert vp.viewport._pending_scene_change_kind == "structure"

        app.qt_app.aboutToQuit.emit()
        assert delegate.closed
    finally:
        scene.close()


def test_create_application_render_delegate_options_and_about_to_quit(monkeypatch) -> None:
    monkeypatch.setattr(rd_mod, "InteractiveRenderSync", _RecordingSync)
    scene = _finalized_scene("cpu")
    try:
        with pytest.raises(ValueError, match="activate_render_delegate requires render_delegate"):
            lev07.create_application(scene, argv=["test_rd"], activate_render_delegate=True)

        # activate_render_delegate=False keeps OpenGL active while exposing lambda_render mode.
        delegate = lev07.LambdaRenderViewportDelegate(device="cpu", backend="ektro", spp=2)
        app = lev07.create_application(
            scene,
            argv=["test_rd"],
            render_delegate=delegate,
            activate_render_delegate=False,
        )
        vp = lev07.ViewportManager.get_instance().get_viewport("viewport")
        toolbar = app.main_window.viewport_widget.viewport_toolbar
        assert vp.render_callback is delegate
        assert vp.task.render_mode == "opengl"
        assert vp.viewport.render_backend == "opengl"
        assert "lambda_render" in vp.task.available_render_modes
        assert toolbar is not None and toolbar.render_button.text() == "OpenGL"

        # Switching to lambda_render updates toolbar immediately.
        vp.task.set_render_mode("lambda_render")
        assert toolbar.render_button.text() == "Lambda Render"
        assert vp.viewport.render_backend == "delegate"

        # aboutToQuit closes the attached delegate cleanly.
        app.qt_app.aboutToQuit.emit()
        assert delegate.closed
    finally:
        scene.close()


def test_create_application_activate_render_delegate_immediately(monkeypatch) -> None:
    monkeypatch.setattr(rd_mod, "InteractiveRenderSync", _RecordingSync)
    scene = _finalized_scene("cpu")
    try:
        delegate = lev07.LambdaRenderViewportDelegate(device="cpu", backend="ektro", spp=2)
        app = lev07.create_application(
            scene,
            argv=["test_rd_act"],
            render_delegate=delegate,
            activate_render_delegate=True,
        )
        vp = lev07.ViewportManager.get_instance().get_viewport("viewport")
        toolbar = app.main_window.viewport_widget.viewport_toolbar
        assert vp.task.render_mode == "lambda_render"
        assert vp.viewport.render_backend == "delegate"
        assert toolbar is not None and toolbar.render_button.text() == "Lambda Render"
        delegate.close()
    finally:
        scene.close()


@pytest.mark.parametrize("device", get_devices(include_cpu=False))
def test_ektro_render_delegate_gpu_end_to_end(device: str) -> None:
    pytest.importorskip("lambdarenderer")
    if str(device).startswith("musa"):
        pytest.skip("lambdarenderer-ektro wavefront kernels are pending MUSA warp ballot support")

    scene = _finalized_scene(device)
    try:
        delegate = lev07.LambdaRenderViewportDelegate(device=device, backend="ektro", spp=4, max_bounce=4)
        app = lev07.create_application(
            scene,
            argv=["test_rd_gpu"],
            render_delegate=delegate,
            activate_render_delegate=True,
        )
        vp = lev07.ViewportManager.get_instance().get_viewport("viewport")
        request = vp.viewport.build_render_request(160, 120)
        frame = vp.viewport.invoke_render_callback(request)
        assert isinstance(frame, ViewportColorFrame)
        assert isinstance(frame.color, QImage)
        assert (frame.color.width(), frame.color.height()) == (160, 120)
        raw = bytes(frame.color.constBits())
        assert any(byte > 0 for byte in raw)
        assert delegate.render_diagnostics()["render_count"] == 1
        app.qt_app.aboutToQuit.emit()
        assert delegate.closed
    finally:
        scene.close()
