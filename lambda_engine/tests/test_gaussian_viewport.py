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

"""Editor, adapter, parameter panel, and real OpenGL 4.3 render tests for 3DGS in LambdaEngine."""

from __future__ import annotations

import math
from pathlib import Path
import struct

import ektro as ek
import numpy as np
import pytest
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat

import lambdasim as ls
from lambda_engine.editor.asset_library import AssetLibrary
from lambda_engine.editor.outliner import SceneOutliner
from lambda_engine.editor.parameter_binding import SceneParameterBinding
from lambda_engine.editor.qt_viewport import QtViewportWidget
from lambda_engine.editor.scene_viewport_controller import SceneViewportController
from lambda_engine.editor.sim_viewport_sync import SceneSimViewportSync
from lambda_engine.editor.viewport import SceneViewport
from lambda_engine.editor.viewport_adapter import SceneViewportAdapter
from lambda_engine.ui.material_library import ViewportMaterialLibrary
from lambda_engine.ui.qt_opengl_renderer import QtOpenGLRenderer
from lambda_engine.ui.viewport_renderer import ViewportCamera, ViewportGaussianSplat

_SH_C0 = 0.28209479177387814
_DESKTOP_PLY = Path("/home/user/Desktop/point_cloud.ply")


def _make_splat_data(
    *,
    positions: list[tuple[float, float, float]],
    scales: list[tuple[float, float, float]],
    rotations_xyzw: list[tuple[float, float, float, float]],
    opacities: list[float],
    colors_rgb: list[tuple[float, float, float]],
    sh_degree: int = 0,
) -> ls.gaussian.GaussianSplatData:
    pos = np.asarray(positions, dtype=np.float32)
    sc = np.asarray(scales, dtype=np.float32)
    rot = np.asarray(rotations_xyzw, dtype=np.float32)
    rot /= np.linalg.norm(rot, axis=-1, keepdims=True)
    opa = np.asarray(opacities, dtype=np.float32)
    rgb = np.asarray(colors_rgb, dtype=np.float32)
    sh_dc = ((rgb - 0.5) / _SH_C0).astype(np.float32)
    local_aabb, core_aabb = ls.gaussian.compute_gaussian_aabbs(pos)
    sh_rest = None
    if sh_degree > 0:
        k = ls.gaussian.sh_rest_count_for_degree(sh_degree)
        sh_rest = ek.array(np.zeros((len(pos), k, 3), dtype=np.float32), dtype=ek.float32, device="cpu")
    return ls.gaussian.GaussianSplatData(
        positions=ek.array(pos, dtype=ek.vec3f, device="cpu"),
        scales=ek.array(sc, dtype=ek.vec3f, device="cpu"),
        rotations=ek.array(rot, dtype=ek.quatf, device="cpu"),
        opacities=ek.array(opa, dtype=ek.float32, device="cpu"),
        sh_dc=ek.array(sh_dc, dtype=ek.vec3f, device="cpu"),
        sh_rest=sh_rest,
        sh_degree=sh_degree,
        local_aabb=local_aabb,
        core_aabb=core_aabb,
        device="cpu",
    )


def _create_gl_offscreen(qapp, width: int = 256, height: int = 256):
    del qapp
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setVersion(4, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)

    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()

    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create() or not ctx.makeCurrent(surface):
        pytest.skip("OpenGL 4.3 Core offscreen context unavailable in this environment")
    if ctx.format().version() < (4, 3):
        ctx.doneCurrent()
        pytest.skip(f"OpenGL version {ctx.format().version()} < (4, 3)")

    fbo_fmt = QOpenGLFramebufferObjectFormat()
    fbo_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
    fbo = QOpenGLFramebufferObject(width, height, fbo_fmt)
    assert fbo.isValid()
    return surface, ctx, fbo


def _render_snapshot_rgb(
    qapp,
    snapshot,
    camera: ViewportCamera,
    *,
    width: int = 256,
    height: int = 256,
) -> tuple[np.ndarray, bool]:
    surface, ctx, fbo = _create_gl_offscreen(qapp, width, height)
    renderer = QtOpenGLRenderer(ViewportMaterialLibrary())
    try:
        renderer.initialize()
        renderer._gaussian_pass._synchronous_sort = True
        compute_ok = renderer._gaussian_pass.compute_available
        renderer.resize(width, height, logical_size=(width, height))
        fbo.bind()
        ctx.functions().glViewport(0, 0, width, height)
        renderer.draw(snapshot, camera, restore_framebuffer=fbo.handle())
        ctx.functions().glFinish()
        img = fbo.toImage()
        assert not img.isNull()
        rgba = img.convertToFormat(img.Format.Format_RGBA8888)
        raw = bytes(rgba.constBits())
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4).copy()
        return arr[:, :, :3], compute_ok
    finally:
        renderer.release()
        fbo.release()
        ctx.doneCurrent()
        surface.destroy()


def test_adapter_outliner_parameter_panel_and_sim_sync_for_gaussian(tmp_path: Path) -> None:
    splat = _make_splat_data(
        positions=[(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)],
        scales=[(0.1, 0.1, 0.1), (0.1, 0.1, 0.1)],
        rotations_xyzw=[(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
        opacities=[0.95, 0.9],
        colors_rgb=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        sh_degree=2,
    )
    scene = ls.Scene(num_envs=1)
    gs = scene.add_gaussian(splat, name="test_gs")

    # Snapshot adapter
    viewport = SceneViewport(scene)
    try:
        snap = viewport.snapshot
        assert len(snap.gaussian_splats) == 1
        rec = snap.gaussian_splats[0]
        assert isinstance(rec, ViewportGaussianSplat)
        assert rec.object_name == "test_gs"
        assert rec.sh_degree == 2
        assert rec.display_mode == "splat"
        assert snap.bounds_min == pytest.approx((0.0, 0.0, 0.0))
        assert snap.bounds_max == pytest.approx((1.0, 2.0, 3.0))

        # Root transform updates snapshot in-place
        gs.set_world_xform(
            ek.math.transform_compose(ek.vec3(5.0, 0.0, 0.0), ek.quat(0.0, 0.0, 0.0, 1.0), ek.vec3(1.0, 1.0, 1.0))
        )
        updated = viewport.snapshot.gaussian_splats[0]
        assert updated.model_xform[3] == pytest.approx(5.0)
        assert updated.transform_revision > rec.transform_revision

        # Outliner labels the ParticleEntity clearly
        outliner = SceneOutliner(scene)
        out_snap = outliner.snapshot()
        gs_nodes = [n for n in out_snap.nodes if n.entity is gs]
        assert len(gs_nodes) == 1
        assert "3DGS" in gs_nodes[0].type_name

        # Parameter panel exposes Gaussian Splat group and commits edits
        changed_entities: list[ls.ParticleEntity] = []
        binding = SceneParameterBinding(
            scene,
            on_gaussian_display_changed=lambda ent: (changed_entities.append(ent), viewport.refresh_gaussian_splat(ent)),
        )
        selection = outliner.selection_for_key(gs_nodes[0].key)
        groups = binding.build(selection)
        gs_group = next(g for g in groups if g.name == "gaussian")
        by_name = {ed.parameter.name: ed for ed in gs_group.editors}
        assert set(by_name) >= {
            "gaussian.info",
            "gaussian.visible",
            "gaussian.display_mode",
            "gaussian.sh_degree",
            "gaussian.scale_modifier",
            "gaussian.opacity_modifier",
        }
        binding.commit(selection, by_name["gaussian.display_mode"].parameter, "point")
        binding.commit(selection, by_name["gaussian.sh_degree"].parameter, 0)
        binding.commit(selection, by_name["gaussian.scale_modifier"].parameter, 1.5)
        assert len(changed_entities) == 3
        assert viewport.snapshot.gaussian_splats[0].display_mode == "point"
        assert viewport.snapshot.gaussian_splats[0].sh_degree == 0
        assert viewport.snapshot.gaussian_splats[0].scale_modifier == pytest.approx(1.5)
    finally:
        viewport.close()

    # SimViewportSync must skip gaussian particles so they don't emit blue ViewportParticleCloud
    scene.finalize(device="cpu")
    sync = SceneSimViewportSync(scene)
    frame = sync.sync(SceneViewportAdapter.build_snapshot(scene))
    assert frame is not None
    assert frame.particle_clouds == ()
    scene.close()

    # AssetLibrary detects 3DGS PLY and ignores non-3DGS PLY
    gs_ply = tmp_path / "scene_gs.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        + "".join(
            f"property float {p}\n"
            for p in (
                "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2",
                "opacity", "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3",
            )
        )
        + "end_header\n"
    )
    gs_ply.write_bytes(header.encode("ascii") + struct.pack("<14f", *([0.0] * 13 + [1.0])))
    plain_ply = tmp_path / "plain.ply"
    plain_ply.write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        b"property float x\nproperty float y\nproperty float z\nend_header\n"
        + struct.pack("<3f", 0.0, 0.0, 0.0)
    )
    lib = AssetLibrary()
    root = lib.register_favourite(tmp_path)
    children = {item.name: item for item in lib.list_children(root)}
    assert "scene_gs.ply" in children and children["scene_gs.ply"].kind == "gaussian"
    assert "plain.ply" not in children


def test_opengl_anisotropic_rotated_splat_projection(qapp) -> None:
    """Verify EWA 2D projection & XYZW quaternion rotation on a 45-degree elongated splat."""
    # Elongated along local X (0.45 m), thin along Y/Z (0.04 m), rotated +45 deg around Z
    angle = math.radians(45.0)
    q_xyzw = (0.0, 0.0, math.sin(angle * 0.5), math.cos(angle * 0.5))
    splat = _make_splat_data(
        positions=[(0.0, 0.0, 0.0)],
        scales=[(0.45, 0.04, 0.04)],
        rotations_xyzw=[q_xyzw],
        opacities=[0.99],
        colors_rgb=[(1.0, 0.0, 0.0)],
        sh_degree=0,
    )
    scene = ls.Scene()
    scene.add_gaussian(splat, name="needle")
    snap = SceneViewportAdapter.build_snapshot(scene)
    # Camera at +Z looking down -Z with +Y up -> screen +X is world +X, screen +Y is world +Y
    camera = ViewportCamera(position=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y_degrees=45.0)

    rgb, compute_ok = _render_snapshot_rgb(qapp, snap, camera, width=256, height=256)
    if not compute_ok:
        pytest.skip("Compute shader not supported on this offscreen GL driver")

    # Center (128, 128) must be bright red
    center = rgb[128, 128]
    assert int(center[0]) > 200 and int(center[1]) < 40 and int(center[2]) < 40

    # In image coordinates (row 0 = top = +Y), +45 deg major axis goes (+x, -row) -> (128-24, 128+24)
    # Minor (-45 deg) perpendicular axis goes (+x, +row) -> (128+24, 128+24)
    along_major = rgb[128 - 24, 128 + 24]
    along_minor = rgb[128 + 24, 128 + 24]
    assert int(along_major[0]) > 140, f"expected red along +45° major axis, got {along_major}"
    assert int(along_minor[0]) < 60, f"expected background along -45° minor axis, got {along_minor}"
    scene.close()


def test_opengl_back_to_front_depth_sorting(qapp) -> None:
    """Verify front semi-transparent green splat blends over back opaque red splat from both sides."""
    splat = _make_splat_data(
        positions=[(0.0, 0.0, -0.5), (0.0, 0.0, 0.5)],  # 0: red at z=-0.5, 1: green at z=+0.5
        scales=[(0.35, 0.35, 0.35), (0.35, 0.35, 0.35)],
        rotations_xyzw=[(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
        opacities=[0.99, 0.65],
        colors_rgb=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        sh_degree=0,
    )
    scene = ls.Scene()
    scene.add_gaussian(splat, name="pair")
    snap = SceneViewportAdapter.build_snapshot(scene)

    # View from +Z: green (z=+0.5) is in front of red (z=-0.5) -> center should be green-dominant
    cam_front = ViewportCamera(position=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    rgb_front, compute_ok = _render_snapshot_rgb(qapp, snap, cam_front, width=128, height=128)
    if not compute_ok:
        pytest.skip("Compute shader not supported on this offscreen GL driver")
    c_front = rgb_front[64, 64]
    assert int(c_front[1]) > int(c_front[0]) + 40, f"expected green over red, got {c_front}"

    # View from -Z: opaque red (z=-0.5) is in front of green (z=+0.5) -> center should be pure red
    cam_back = ViewportCamera(position=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    rgb_back, _ = _render_snapshot_rgb(qapp, snap, cam_back, width=128, height=128)
    c_back = rgb_back[64, 64]
    assert int(c_back[0]) > 210 and int(c_back[1]) < 30, f"expected opaque red in front, got {c_back}"
    scene.close()


def test_opengl_hybrid_mesh_depth_occlusion_and_point_mode(qapp) -> None:
    """Verify opaque mesh occludes behind-mesh 3DGS while in-front 3DGS renders over mesh."""
    # Red splat at z=-0.6 (behind cube) and green splat at z=+0.6 (in front of cube)
    splat = _make_splat_data(
        positions=[(-0.35, 0.0, -0.6), (0.35, 0.0, 0.6)],
        scales=[(0.25, 0.25, 0.05), (0.25, 0.25, 0.05)],
        rotations_xyzw=[(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
        opacities=[0.99, 0.99],
        colors_rgb=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        sh_degree=0,
    )
    scene = ls.Scene()
    # Wide blue slab at z=0 covering both x=-0.35 and x=+0.35
    scene.add_box(half_extents=(0.8, 0.5, 0.05), name="wall", pos=(0.0, 0.0, 0.0), color=(0.1, 0.2, 0.95), physics=False)
    gs = scene.add_gaussian(splat, name="hybrid_gs")
    snap = SceneViewportAdapter.build_snapshot(scene)

    camera = ViewportCamera(position=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y_degrees=45.0)
    rgb, compute_ok = _render_snapshot_rgb(qapp, snap, camera, width=256, height=256)
    if not compute_ok:
        pytest.skip("Compute shader not supported on this offscreen GL driver")

    # Left side (x=-0.35 -> col ~91): behind wall, blue wall must occlude red splat
    left_px = rgb[128, 91]
    assert int(left_px[2]) > int(left_px[0]) + 40, f"expected blue wall occluding red splat, got {left_px}"

    # Right side (x=+0.35 -> col ~165): in front of wall, green splat must cover blue wall
    right_px = rgb[128, 165]
    assert int(right_px[1]) > int(right_px[2]) + 40, f"expected green splat in front of blue wall, got {right_px}"

    # Point debug mode must also render without error
    gs.gaussian_display = ls.gaussian.GaussianDisplayConfig(display_mode="point")
    snap_pts = SceneViewportAdapter.build_snapshot(scene)
    rgb_pts, _ = _render_snapshot_rgb(qapp, snap_pts, camera, width=128, height=128)
    assert rgb_pts.shape == (128, 128, 3)
    scene.close()


@pytest.mark.skipif(not _DESKTOP_PLY.is_file(), reason="Desktop point_cloud.ply not present")
def test_opengl_render_real_desktop_point_cloud(qapp) -> None:
    """Smoke test full 722K-splat SH3 OpenGL 4.3 render and single-pixel median pick on Desktop PLY."""
    scene = ls.Scene()
    gs = scene.add_gaussian(_DESKTOP_PLY, name="desktop_room", min_opacity=1.0 / 255.0)
    vp = SceneViewport(scene)
    try:
        vp.frame_scene(viewport_aspect=4.0 / 3.0)
        width, height = 320, 240
        surface, ctx, fbo = _create_gl_offscreen(qapp, width, height)
        renderer = QtOpenGLRenderer(ViewportMaterialLibrary())
        try:
            renderer.initialize()
            renderer._gaussian_pass._synchronous_sort = True
            if not renderer._gaussian_pass.compute_available:
                pytest.skip("Compute shader not supported on this offscreen GL driver")
            renderer.resize(width, height, logical_size=(width, height))
            fbo.bind()
            ctx.functions().glViewport(0, 0, width, height)
            renderer.draw(vp.snapshot, vp.camera, restore_framebuffer=fbo.handle())
            ctx.functions().glFinish()
            img = fbo.toImage()
            assert not img.isNull()
            rgba = img.convertToFormat(img.Format.Format_RGBA8888)
            arr = np.frombuffer(bytes(rgba.constBits()), dtype=np.uint8).reshape(height, width, 4).copy()
            assert float(arr[:, :, :3].std()) > 15.0

            # Single-pixel median depth pick at center of framed scene should hit desktop_room
            renderer.render_object_id(vp.snapshot, vp.camera, restore_framebuffer=fbo.handle())
            pick = renderer.pick_scene_pixel(
                vp.snapshot, vp.camera, width // 2, height // 2, restore_framebuffer=fbo.handle(),
            )
            world_pt = renderer.read_depth_world_point(
                width // 2, height // 2, width, height, vp.camera,
                restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
            )
            assert pick == (vp.object_id_for(gs), None)
            assert world_pt is not None and all(math.isfinite(c) for c in world_pt)
        finally:
            renderer.release()
            fbo.release()
            ctx.doneCurrent()
            surface.destroy()
    finally:
        vp.close()
        scene.close()


def test_opengl_single_pixel_median_depth_floater_and_canopy(qapp) -> None:
    """Verify T <= 0.5 median depth skips foreground floaters, accumulates thin layers, and misses faint mist."""
    width, height = 256, 256
    camera = ViewportCamera(position=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y_degrees=45.0)
    surface, ctx, fbo = _create_gl_offscreen(qapp, width, height)
    renderer = QtOpenGLRenderer(ViewportMaterialLibrary())
    try:
        renderer.initialize()
        renderer._gaussian_pass._synchronous_sort = True
        if not renderer._gaussian_pass.compute_available:
            pytest.skip("Compute shader not supported on this offscreen GL driver")
        renderer.resize(width, height, logical_size=(width, height))
        fbo.bind()
        ctx.functions().glViewport(0, 0, width, height)

        # Case 1: Thin floater (opacity=0.15) at z=+1.5 in front of solid wall (opacity=0.95) at z=-0.5
        splat_floater = _make_splat_data(
            positions=[(0.0, 0.0, 1.5), (0.0, 0.0, -0.5)],
            scales=[(0.4, 0.4, 0.02), (0.4, 0.4, 0.02)],
            rotations_xyzw=[(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
            opacities=[0.15, 0.95],
            colors_rgb=[(1.0, 1.0, 1.0), (0.8, 0.2, 0.2)],
        )
        scene1 = ls.Scene()
        gs1 = scene1.add_gaussian(splat_floater, name="floater_scene")
        vp1 = SceneViewport(scene1)
        try:
            renderer.draw(vp1.snapshot, camera, restore_framebuffer=fbo.handle())
            renderer.render_object_id(vp1.snapshot, camera, restore_framebuffer=fbo.handle())
            pt = renderer.read_depth_world_point(
                128, 128, width, height, camera,
                restore_framebuffer=fbo.handle(), snapshot=vp1.snapshot,
            )
            assert pt is not None
            assert pt[2] == pytest.approx(-0.5, abs=0.05), f"expected wall at z=-0.5 (skipping floater), got {pt}"
            assert renderer.pick_scene_pixel(
                vp1.snapshot, camera, 128, 128, restore_framebuffer=fbo.handle(),
            ) == (vp1.object_id_for(gs1), None)
            # Empty corner must miss
            assert renderer.read_depth_world_point(
                4, 4, width, height, camera,
                restore_framebuffer=fbo.handle(), snapshot=vp1.snapshot,
            ) is None
            assert renderer.pick_scene_pixel(
                vp1.snapshot, camera, 4, 4, restore_framebuffer=fbo.handle(),
            ) is None
        finally:
            vp1.close()
            scene1.close()

        # Case 2: 4 semi-transparent layers (each opacity=0.25): T crosses 0.5 at 3rd layer (z=0.0)
        # (1 - 0.25)^2 = 0.5625 > 0.5; (1 - 0.25)^3 = 0.421875 <= 0.5
        splat_canopy = _make_splat_data(
            positions=[(0.0, 0.0, 0.4), (0.0, 0.0, 0.2), (0.0, 0.0, 0.0), (0.0, 0.0, -0.2)],
            scales=[(0.4, 0.4, 0.02)] * 4,
            rotations_xyzw=[(0.0, 0.0, 0.0, 1.0)] * 4,
            opacities=[0.25, 0.25, 0.25, 0.25],
            colors_rgb=[(0.2, 0.8, 0.2)] * 4,
        )
        scene2 = ls.Scene()
        scene2.add_gaussian(splat_canopy, name="canopy")
        vp2 = SceneViewport(scene2)
        try:
            renderer.render_object_id(vp2.snapshot, camera, restore_framebuffer=fbo.handle())
            pt = renderer.read_depth_world_point(
                128, 128, width, height, camera,
                restore_framebuffer=fbo.handle(), snapshot=vp2.snapshot,
            )
            assert pt is not None
            assert pt[2] == pytest.approx(0.0, abs=0.05), f"expected 3rd canopy layer at z=0.0, got {pt}"
        finally:
            vp2.close()
            scene2.close()

        # Case 3: Isolated faint mist (opacity=0.15) never reaches T <= 0.5 -> must return None
        splat_mist = _make_splat_data(
            positions=[(0.0, 0.0, 0.0)],
            scales=[(0.4, 0.4, 0.02)],
            rotations_xyzw=[(0.0, 0.0, 0.0, 1.0)],
            opacities=[0.15],
            colors_rgb=[(0.9, 0.9, 0.9)],
        )
        scene3 = ls.Scene()
        scene3.add_gaussian(splat_mist, name="mist")
        vp3 = SceneViewport(scene3)
        try:
            renderer.render_object_id(vp3.snapshot, camera, restore_framebuffer=fbo.handle())
            assert renderer.read_depth_world_point(
                128, 128, width, height, camera,
                restore_framebuffer=fbo.handle(), snapshot=vp3.snapshot,
            ) is None
            assert renderer.pick_scene_pixel(
                vp3.snapshot, camera, 128, 128, restore_framebuffer=fbo.handle(),
            ) is None
        finally:
            vp3.close()
            scene3.close()
    finally:
        renderer.release()
        fbo.release()
        ctx.doneCurrent()
        surface.destroy()


def test_opengl_gaussian_vs_mesh_and_multi_entity_pick_arbitration(qapp) -> None:
    """Verify nearest-surface arbitration across Mesh, multi-3DGS entities, and point display mode."""
    width, height = 256, 256
    camera = ViewportCamera(position=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y_degrees=45.0)
    surface, ctx, fbo = _create_gl_offscreen(qapp, width, height)
    renderer = QtOpenGLRenderer(ViewportMaterialLibrary())
    try:
        renderer.initialize()
        renderer._gaussian_pass._synchronous_sort = True
        if not renderer._gaussian_pass.compute_available:
            pytest.skip("Compute shader not supported on this offscreen GL driver")
        renderer.resize(width, height, logical_size=(width, height))
        fbo.bind()
        ctx.functions().glViewport(0, 0, width, height)

        # Mesh wall at z=0 (front face z=+0.05).
        # Left (x=-0.35): thin floater in front (z=+0.8, opa=0.15) + opaque splat behind wall (z=-0.6, opa=0.99) -> Mesh wins!
        # Right (x=+0.35): opaque splat in front of wall (z=+0.6, opa=0.99) -> 3DGS wins!
        splat_hybrid = _make_splat_data(
            positions=[(-0.35, 0.0, 0.8), (-0.35, 0.0, -0.6), (0.35, 0.0, 0.6)],
            scales=[(0.25, 0.25, 0.02), (0.25, 0.25, 0.02), (0.25, 0.25, 0.02)],
            rotations_xyzw=[(0.0, 0.0, 0.0, 1.0)] * 3,
            opacities=[0.15, 0.99, 0.99],
            colors_rgb=[(1.0, 1.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        )
        scene = ls.Scene()
        wall = scene.add_box(half_extents=(0.8, 0.5, 0.05), name="wall", pos=(0.0, 0.0, 0.0), physics=False)
        gs = scene.add_gaussian(splat_hybrid, name="hybrid_gs")
        vp = SceneViewport(scene)
        try:
            wall_id = vp.object_id_for(wall)
            gs_id = vp.object_id_for(gs)
            renderer.draw(vp.snapshot, camera, restore_framebuffer=fbo.handle())
            renderer.render_object_id(vp.snapshot, camera, restore_framebuffer=fbo.handle())

            # Left side: Mesh wall occludes behind-wall splat and rejects thin foreground floater
            left_pick = renderer.pick_scene_pixel(vp.snapshot, camera, 91, 128, restore_framebuffer=fbo.handle())
            left_pt = renderer.read_depth_world_point(
                91, 128, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
            )
            assert left_pick is not None and left_pick[0] == wall_id
            assert left_pt is not None and left_pt[2] == pytest.approx(0.05, abs=0.05)

            # Right side: Foreground 3DGS beats Mesh wall for both pick and pivot depth
            right_pick = renderer.pick_scene_pixel(vp.snapshot, camera, 165, 128, restore_framebuffer=fbo.handle())
            right_pt = renderer.read_depth_world_point(
                165, 128, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
            )
            assert right_pick == (gs_id, None)
            assert right_pt is not None and right_pt[2] == pytest.approx(0.6, abs=0.05)

            # Point debug mode: clicking center of right splat (x=+0.35, z=+0.6 -> col ~165, row ~128) picks gs
            gs.gaussian_display = ls.gaussian.GaussianDisplayConfig(display_mode="point")
            vp.refresh_gaussian_splat(gs)
            # Project (0.35, 0, 0.6) analytically to pixel coords: cam at z=3 -> dz=2.4, tan(22.5°)=0.41421356
            px_right = int(round((0.5 + 0.5 * (0.35 / (2.4 * math.tan(math.radians(22.5))))) * width))
            pt_pick = renderer.pick_scene_pixel(vp.snapshot, camera, px_right, 128, restore_framebuffer=fbo.handle())
            pt_world = renderer.read_depth_world_point(
                px_right, 128, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
            )
            assert pt_pick == (gs_id, None)
            assert pt_world is not None and pt_world[2] == pytest.approx(0.6, abs=0.05)
        finally:
            vp.close()
            scene.close()

        # Multi-3DGS overlap: translucent front entity (opa=0.2) over opaque back entity (opa=0.95) -> back wins!
        gs_front_data = _make_splat_data(
            positions=[(0.0, 0.0, 0.5)], scales=[(0.4, 0.4, 0.02)],
            rotations_xyzw=[(0.0, 0.0, 0.0, 1.0)], opacities=[0.2], colors_rgb=[(0.0, 1.0, 0.0)],
        )
        gs_back_data = _make_splat_data(
            positions=[(0.0, 0.0, -0.5)], scales=[(0.4, 0.4, 0.02)],
            rotations_xyzw=[(0.0, 0.0, 0.0, 1.0)], opacities=[0.95], colors_rgb=[(1.0, 0.0, 0.0)],
        )
        scene_multi = ls.Scene()
        ent_front = scene_multi.add_gaussian(gs_front_data, name="gs_front")
        ent_back = scene_multi.add_gaussian(gs_back_data, name="gs_back")
        vp_multi = SceneViewport(scene_multi)
        try:
            renderer.render_object_id(vp_multi.snapshot, camera, restore_framebuffer=fbo.handle())
            pick_back = renderer.pick_scene_pixel(vp_multi.snapshot, camera, 128, 128, restore_framebuffer=fbo.handle())
            pt_back = renderer.read_depth_world_point(
                128, 128, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp_multi.snapshot,
            )
            assert pick_back == (vp_multi.object_id_for(ent_back), None)
            assert pt_back is not None and pt_back[2] == pytest.approx(-0.5, abs=0.05)

            # Raise front opacity_modifier -> front crosses T<=0.5 first -> front wins!
            ent_front.gaussian_display = ls.gaussian.GaussianDisplayConfig(opacity_modifier=4.0)
            vp_multi.refresh_gaussian_splat(ent_front)
            pick_front = renderer.pick_scene_pixel(vp_multi.snapshot, camera, 128, 128, restore_framebuffer=fbo.handle())
            pt_front = renderer.read_depth_world_point(
                128, 128, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp_multi.snapshot,
            )
            assert pick_front == (vp_multi.object_id_for(ent_front), None)
            assert pt_front is not None and pt_front[2] == pytest.approx(0.5, abs=0.05)
        finally:
            vp_multi.close()
            scene_multi.close()
    finally:
        renderer.release()
        fbo.release()
        ctx.doneCurrent()
        surface.destroy()


def test_selection_highlight_target_skips_gaussian_entity(qapp) -> None:
    """Selecting a 3DGS ParticleEntity skips full-screen Object-ID outline while keeping Gizmo active."""
    del qapp
    splat = _make_splat_data(
        positions=[(0.0, 0.0, 0.0)],
        scales=[(0.2, 0.2, 0.2)],
        rotations_xyzw=[(0.0, 0.0, 0.0, 1.0)],
        opacities=[0.95],
        colors_rgb=[(1.0, 0.0, 0.0)],
    )
    scene = ls.Scene()
    box = scene.add_box(half_extents=(0.2, 0.2, 0.2), name="box", pos=(2.0, 0.0, 0.0), physics=False)
    gs = scene.add_gaussian(splat, name="gs_ent")
    viewport = SceneViewport(scene)
    controller = SceneViewportController(viewport)
    widget = QtViewportWidget(viewport, controller=controller)
    try:
        # Mesh entity produces normal selection highlight target
        controller.on_pick_result(viewport.resolve_pick_id(viewport.object_id_for(box), None))
        obj_id, _ = widget._selection_highlight_target()
        assert obj_id == viewport.object_id_for(box)

        # 3DGS entity skips selection highlight pass (returns None, ()) while keeping Gizmo active
        controller.on_pick_result(viewport.resolve_pick_id(viewport.object_id_for(gs), None))
        assert widget._selection_highlight_target() == (None, ())
        assert any(record.visible for record in viewport.gizmo_snapshot.records)
    finally:
        widget.close()
        controller.close()
        viewport.close()
        scene.close()


def test_opengl_dynamic_particles_gpu_buffer_reuse_2x_growth_and_stationary_camera_resort(qapp) -> None:
    """Verify GPU SSBO reuse (0 reallocation within capacity), 2x growth, partial H2D, and stationary re-sort."""
    width, height = 128, 128
    camera = ViewportCamera(position=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_y_degrees=45.0)
    surface, ctx, fbo = _create_gl_offscreen(qapp, width, height)
    renderer = QtOpenGLRenderer(ViewportMaterialLibrary())
    scene = ls.Scene(num_envs=1)
    particles = scene.add_particles(
        None,
        solver=None,
        render_mode="gaussian",
        capacity=4,
        sh_degree=1,
        name="live_gs",
    )
    vp = SceneViewport(scene)

    def _draw_rgb() -> np.ndarray:
        fbo.bind()
        ctx.functions().glViewport(0, 0, width, height)
        renderer.draw(vp.snapshot, camera, restore_framebuffer=fbo.handle())
        ctx.functions().glFinish()
        img = fbo.toImage().convertToFormat(fbo.toImage().Format.Format_RGBA8888)
        return np.frombuffer(bytes(img.constBits()), dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()

    try:
        renderer.initialize()
        renderer._gaussian_pass._synchronous_sort = True
        if not renderer._gaussian_pass.compute_available:
            pytest.skip("Compute shader not supported on this offscreen GL driver")
        renderer.resize(width, height, logical_size=(width, height))

        # Frame 0: empty dynamic 3DGS (count=0, capacity=4) renders cleanly with no pick hit
        rgb0 = _draw_rgb()
        splat_id = vp.snapshot.gaussian_splats[0].splat_id
        res = renderer._gaussian_pass._resources[splat_id]
        orig_pos_id = res.pos_opa_buf.bufferId()
        orig_sh_rest_id = res.sh_rest_buf.bufferId()
        assert res.capacity == 4 and res.count == 0 and res.reallocation_count == 0
        renderer.render_object_id(vp.snapshot, camera, restore_framebuffer=fbo.handle())
        assert renderer.read_depth_world_point(
            64, 64, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
        ) is None

        # Frame 1: populate 2 splats via edit_particles (red back z=-0.5, semi-transparent green front z=+0.5)
        red_dc = (np.array([1.0, 0.0, 0.0], dtype=np.float32) - 0.5) / _SH_C0
        green_dc = (np.array([0.0, 1.0, 0.0], dtype=np.float32) - 0.5) / _SH_C0
        blue_dc = (np.array([0.0, 0.0, 1.0], dtype=np.float32) - 0.5) / _SH_C0
        with particles.edit_particles(count=2) as view:
            view.positions_np[:] = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]], dtype=np.float32)
            view.scales_np[:] = np.array([[0.35, 0.35, 0.05], [0.35, 0.35, 0.05]], dtype=np.float32)
            view.rotations_np[:] = np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=np.float32)
            view.opacities_np[:] = np.array([0.99, 0.65], dtype=np.float32)
            view.sh_dc_np[:] = np.stack([red_dc, green_dc], axis=0)
            assert view.sh_rest_np is not None
            view.sh_rest_np[:] = 0.0

        # SceneViewport auto-subscribed and updated snapshot without manual refresh call
        assert vp.snapshot.gaussian_splats[0].data_revision == 1
        rgb1 = _draw_rgb()
        assert res.pos_opa_buf.bufferId() == orig_pos_id
        assert res.sh_rest_buf.bufferId() == orig_sh_rest_id
        assert res.capacity == 4 and res.count == 2 and res.reallocation_count == 0
        assert res.sh_rest_upload_count == 1
        # Front green over back red
        assert int(rgb1[64, 64, 1]) > int(rgb1[64, 64, 0]) + 40
        pt1 = renderer.read_depth_world_point(
            64, 64, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
        )
        assert pt1 is not None and pt1[2] == pytest.approx(0.5, abs=0.05)

        # Frame 2: STATIONARY camera, partial positions-only update swapping red to front (z=+0.5)
        particles.update_particles(
            positions=np.array([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]], dtype=np.float32),
        )
        rgb2 = _draw_rgb()
        assert res.reallocation_count == 0
        # sh_rest was untouched -> NOT re-uploaded!
        assert res.sh_rest_upload_count == 1
        # Opaque red must now be in front (proving forced re-sort under stationary camera)
        assert int(rgb2[64, 64, 0]) > 210 and int(rgb2[64, 64, 1]) < 30
        pt2 = renderer.read_depth_world_point(
            64, 64, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
        )
        assert pt2 is not None and pt2[2] == pytest.approx(0.5, abs=0.05)

        # Frame 3: shrink count (2 -> 1) within capacity: single blue splat at z=+0.2
        with particles.edit_particles(count=1) as view:
            view.positions_np[0] = np.array([0.0, 0.0, 0.2], dtype=np.float32)
            view.scales_np[0] = np.array([0.35, 0.35, 0.05], dtype=np.float32)
            view.rotations_np[0] = np.array([0, 0, 0, 1], dtype=np.float32)
            view.opacities_np[0] = 0.99
            view.sh_dc_np[0] = blue_dc
        rgb3 = _draw_rgb()
        assert res.reallocation_count == 0 and res.capacity == 4 and res.count == 1
        assert int(rgb3[64, 64, 2]) > 200 and int(rgb3[64, 64, 0]) < 40
        pt3 = renderer.read_depth_world_point(
            64, 64, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
        )
        assert pt3 is not None and pt3[2] == pytest.approx(0.2, abs=0.05)

        # Frame 4: grow beyond capacity (1 -> 5 > 4) triggers 2x GPU growth (capacity == 8)
        with particles.edit_particles(count=5) as view:
            view.positions_np[:] = np.array(
                [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.8]],
                dtype=np.float32,
            )
            view.scales_np[:] = np.array([[0.25, 0.25, 0.05]] * 5, dtype=np.float32)
            view.rotations_np[:] = np.array([[0, 0, 0, 1]] * 5, dtype=np.float32)
            view.opacities_np[:] = 0.99
            view.sh_dc_np[:] = np.stack([red_dc, red_dc, red_dc, red_dc, green_dc], axis=0)
            assert view.sh_rest_np is not None
            view.sh_rest_np[:] = 0.0
        rgb4 = _draw_rgb()
        assert res.reallocation_count == 1 and res.capacity == 8 and res.count == 5
        assert int(rgb4[64, 64, 1]) > 200 and int(rgb4[64, 64, 0]) < 40
        pt4 = renderer.read_depth_world_point(
            64, 64, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
        )
        assert pt4 is not None and pt4[2] == pytest.approx(0.8, abs=0.05)

        # Frame 5: shrink back to empty (count=0)
        particles.update_particles(count=0)
        rgb5 = _draw_rgb()
        assert res.capacity == 8 and res.count == 0 and res.reallocation_count == 1
        assert np.array_equal(rgb5, rgb0)
        assert renderer.read_depth_world_point(
            64, 64, width, height, camera, restore_framebuffer=fbo.handle(), snapshot=vp.snapshot,
        ) is None
    finally:
        renderer.release()
        fbo.release()
        vp.close()
        scene.close()
        ctx.doneCurrent()
        surface.destroy()
