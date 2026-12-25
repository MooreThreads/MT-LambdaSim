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

"""Tests for Design 103: TimeView timeline binding, finalized edit locks, and 3-kind OpenGL sim sync."""

from __future__ import annotations

from collections.abc import Iterator
from math import isclose
import os
from pathlib import Path
import struct

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ektro as ek
import pytest

import lambda_engine as lev07
from lambda_engine.ui.qt_opengl_renderer import _source_cache_key
from lambda_engine.ui.time_view_controller import TimeViewController
from lambda_engine.ui.viewport_renderer import ViewportParticleCloud
from lambda_engine.editor.asset_library import AssetDesc
from lambda_engine.editor.layout import _UsdAssetDropHandler
from lambda_engine.editor.sim_viewport_sync import SceneSimViewportSync, pose7_to_mat44
from lambda_engine.editor.timeline_scene_binding import TimelineSceneBinding
from lambda_engine.editor.viewport import SceneViewport
from lambda_engine.ui.asset_manager_api import AssetDropRequest
import lambdasim as ls
from lambdasim.assets.registry import Asset
from lambdasim.entities.deformable import SoftEntity
from lambdasim.entities.particle import ParticleEntity
from lambdasim.entities.rigid import RigidEntity

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LX_RAW_USDA = _REPO_ROOT / "assets" / "demo" / "factory" / "lx_raw.usda"


@pytest.fixture(autouse=True)
def _clean_v07_singletons() -> Iterator[None]:
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()
    yield
    lev07.SystemModule.shutdown()
    lev07.ViewportManager.get_instance().close_all()


class _FakeRigidSolver:
    """Minimal rigid solver publishing body_q for RigidEntity without external backend version drift."""

    name = "fake_rigid"
    entity_kinds = frozenset({"rigid"})
    supports_selected_step = True
    supports_selected_reset = True

    def __init__(self, *, fail_at_step: int | None = None) -> None:
        self._body_q: ek.EkArray | None = None
        self._initial_z = 1.5
        self._current_z = 1.5
        self._fail_at_step = fail_at_step
        self.step_count = 0
        self.reset_count = 0

    def finalize(self, scene, sim_data, compiled_rigid_by_env) -> None:
        del compiled_rigid_by_env
        rigids = [e for e in scene.entities if isinstance(e, RigidEntity)]
        self._body_q = ek.zeros((scene.num_envs, len(rigids), 7), dtype=ek.float32, device=sim_data.device)
        for idx, entity in enumerate(rigids):
            prim = entity.asset_for(0).metadata.get("primitive") if entity.asset_for(0) is not None else None
            link_path = prim.path if prim is not None else entity.geo_domain.get_xform_node(0).path
            entity._bind_topology_metadata(
                link_paths=(link_path,),
                joint_paths=(),
                actuated_joint_paths=(),
                actuator_paths=(),
                dof_limits=(),
                actuated_dof_limits=(),
            )
            sim_data.bind_group(
                entity.name,
                entity._spec.group_id,
                "body_q",
                self._body_q,
                (idx,),
                owner=self.name,
            )
        self._write_pose(self._initial_z)

    def _write_pose(self, z_value: float) -> None:
        assert self._body_q is not None
        rows = [[0.0, 0.0, z_value, 0.0, 0.0, 0.0, 1.0] for _ in range(int(self._body_q.shape[1]))]
        self._body_q.assign(ek.array([rows], dtype=ek.float32, device=str(self._body_q.device)))

    def reset(self, *, env_ids) -> None:
        del env_ids
        self.reset_count += 1
        self.step_count = 0
        self._current_z = self._initial_z
        self._write_pose(self._initial_z)

    def upload_control(self, *, env_ids) -> None:
        del env_ids

    def step(self, step_ctx) -> None:
        self.step_count += 1
        if self._fail_at_step is not None and self.step_count == self._fail_at_step:
            raise RuntimeError("simulated divergence")
        self._current_z = self._initial_z - 0.1 * float(step_ctx.step_index)
        self._write_pose(self._current_z)

    def close(self) -> None:
        self._body_q = None


class _FakeSoftSolver:
    """Minimal soft solver publishing world-space positions for one SoftEntity."""

    name = "fake_soft"
    entity_kinds = frozenset({"soft"})
    supports_selected_step = True
    supports_selected_reset = True

    def __init__(self) -> None:
        self._positions: ek.EkArray | None = None
        self._base_points: list[list[float]] = []

    def finalize(self, scene, sim_data, compiled_rigid_by_env) -> None:
        del compiled_rigid_by_env
        softs = [e for e in scene.entities if isinstance(e, SoftEntity)]
        assert len(softs) == 1
        soft = softs[0]
        domain = soft.geo_domain
        pts = domain.get_geometry(0).point_attribs["__ektro_origin_P"].to_list()
        self._base_points = [[float(p[0]), float(p[1]), float(p[2]) + 2.0] for p in pts]
        self._positions = ek.array([self._base_points], dtype=ek.float32, device=sim_data.device)
        sim_data.register_field(soft.name, "positions", self._positions, mode="packed_span", owner=self.name)

    def reset(self, *, env_ids) -> None:
        del env_ids
        assert self._positions is not None
        self._positions.assign(ek.array([self._base_points], dtype=ek.float32, device=str(self._positions.device)))

    def upload_control(self, *, env_ids) -> None:
        del env_ids

    def step(self, step_ctx) -> None:
        assert self._positions is not None
        dz = 0.05 * float(step_ctx.step_index)
        shifted = [[p[0], p[1], p[2] + dz] for p in self._base_points]
        self._positions.assign(ek.array([shifted], dtype=ek.float32, device=str(self._positions.device)))

    def close(self) -> None:
        self._positions = None


class _FakeParticleSolver:
    """Minimal particle solver publishing positions and active mask for ParticleEntity."""

    name = "fake_particles"
    entity_kinds = frozenset({"particle"})
    supports_selected_step = True
    supports_selected_reset = True

    class _Cfg:
        particle_radius = 0.02

    config = _Cfg()

    def __init__(self) -> None:
        self._positions: ek.EkArray | None = None
        self._active: ek.EkArray | None = None

    def finalize(self, scene, sim_data, compiled_rigid_by_env) -> None:
        del compiled_rigid_by_env
        particles = [e for e in scene.entities if isinstance(e, ParticleEntity)]
        assert len(particles) == 1
        entity = particles[0]
        init_pos = [[0.0, 0.0, 0.5], [1.0, 2.0, 3.0], [9.0, 9.0, 9.0]]
        init_act = [1, 1, 0]
        self._positions = ek.array(init_pos, dtype=ek.float32, device=sim_data.device)
        self._active = ek.array(init_act, dtype=ek.int32, device=sim_data.device)
        sim_data.register_field(entity.name, "positions", self._positions, mode="packed_span", owner=self.name)
        sim_data.register_field(entity.name, "active", self._active, mode="packed_span", owner=self.name)

    def reset(self, *, env_ids) -> None:
        del env_ids
        assert self._positions is not None
        self._positions.assign(
            ek.array([[0.0, 0.0, 0.5], [1.0, 2.0, 3.0], [9.0, 9.0, 9.0]], dtype=ek.float32, device="cpu"),
        )

    def upload_control(self, *, env_ids) -> None:
        del env_ids

    def step(self, step_ctx) -> None:
        assert self._positions is not None
        dz = 0.25 * float(step_ctx.step_index)
        self._positions.assign(
            ek.array(
                [[0.0, 0.0, 0.5 + dz], [1.0, 2.0, 3.0 + dz], [9.0, 9.0, 9.0]],
                dtype=ek.float32,
                device="cpu",
            ),
        )

    def close(self) -> None:
        self._positions = None
        self._active = None


def _attach_soft_entity(scene: ls.Scene, solver: _FakeSoftSolver) -> SoftEntity:
    domain = ls.procedural_content.create_plane(width=1.0, length=1.0, res_x=2, res_y=2, path="/Cloth", device="cpu")
    asset = Asset.from_geo_domain(domain, source_uri="procedural://cloth", source_format="procedural:plane")
    spec = ls.scene.scene._EntitySpec(  # type: ignore[attr-defined]
        name="cloth",
        kind="soft",
        asset=asset,
        assets_by_env=None,
        filter=None,
        visible=True,
        initial_transform=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        solver=solver,
        material=None,
        group_id="soft",
        tags=(),
    )
    entity = SoftEntity(
        scene,
        spec,
        constraint_asset=asset,
        simulation_mesh_path="/Cloth",
        render_mesh_paths=("/Cloth",),
        render_binding_path=None,
    )
    return scene._add_entity(entity)


def _build_three_kind_scene(*, fail_at_step: int | None = None):
    scene = ls.Scene(num_envs=1)
    box = scene.add_box("box", pos=(0.0, 0.0, 1.5), half_extents=(0.2, 0.2, 0.2), mass=1.0, physics=True)
    rigid_solver = _FakeRigidSolver(fail_at_step=fail_at_step)
    soft_solver = _FakeSoftSolver()
    particle_solver = _FakeParticleSolver()
    cloth = _attach_soft_entity(scene, soft_solver)
    water = scene.add_particles(
        object(),
        solver=particle_solver,
        name="water",
        particle_radius=0.025,
    )
    scene.add_solver(rigid_solver)
    scene.add_solver(soft_solver)
    scene.add_solver(particle_solver)
    scene.finalize(device="cpu")
    return scene, box, cloth, water, rigid_solver


def test_pose7_to_mat44_identity_and_translation() -> None:
    mat = pose7_to_mat44(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0)
    rows = mat.to_list()
    assert isclose(float(rows[0][3]), 1.0, abs_tol=1e-6)
    assert isclose(float(rows[1][3]), 2.0, abs_tol=1e-6)
    assert isclose(float(rows[2][3]), 3.0, abs_tol=1e-6)
    assert isclose(float(rows[0][0]), 1.0, abs_tol=1e-6)


def test_timeline_binding_forward_back_skip_reset_and_error_pause() -> None:
    scene, _, _, _, solver = _build_three_kind_scene(fail_at_step=5)
    controller = TimeViewController(time_range_start=1, time_range_end=20, frame_range_start=1, frame_range_end=20)
    eval_calls = {"count": 0}
    errors: list[Exception] = []

    binding = TimelineSceneBinding(
        controller,
        on_scene_evaluated=lambda _s: eval_calls.__setitem__("count", eval_calls["count"] + 1),
        on_error=errors.append,
    )
    binding.set_scene(scene)
    assert eval_calls["count"] == 1
    assert binding.sim_step_index == 0

    # Forward jump: frame 1 -> 4 runs 3 steps.
    controller.set_current_frame(4)
    assert solver.step_count == 3
    assert binding.sim_step_index == 3

    # Backward scrub to non-start frame 2: skipped without stepping or resetting.
    controller.set_current_frame(2)
    assert solver.step_count == 3
    assert solver.reset_count == 0
    assert binding.sim_step_index == 3

    # Return to frame 1: resets scene cleanly.
    controller.set_current_frame(1)
    assert solver.reset_count == 1
    assert solver.step_count == 0
    assert binding.sim_step_index == 0

    # Trigger solver exception on step 5 while playing: auto-pauses and notifies error callback.
    controller.play()
    with pytest.raises(RuntimeError, match="simulated divergence"):
        controller.set_current_frame(6)
    assert not controller.is_playing
    assert controller.current_frame == 1
    assert len(errors) == 1
    assert "simulated divergence" in str(errors[0])

    binding.close()
    scene.close()


def test_three_kind_opengl_sim_sync_is_zero_cow() -> None:
    scene, box, cloth, water, _ = _build_three_kind_scene()
    box_orig_domain = box.geo_domain
    cloth_orig_domain = cloth.geo_domain
    cloth_orig_z0 = float(cloth_orig_domain.get_geometry(0).point_attribs["__ektro_origin_P"].to_list()[0][2])

    viewport = SceneViewport(scene)
    # Initial sync runs automatically on finalized scene.
    assert len(viewport.snapshot.particle_clouds) == 1
    cloud0 = viewport.snapshot.particle_clouds[0]
    assert isinstance(cloud0, ViewportParticleCloud)
    assert cloud0.cloud_id == water.name
    assert cloud0.point_count == 2  # third particle has active=0 and must be filtered out
    assert isclose(cloud0.point_radius, 0.025, abs_tol=1e-6)

    # Step simulation twice and verify all 3 kinds update without mutating GeoDomain.
    scene.step(dt=1.0 / 24.0)
    scene.step(dt=1.0 / 24.0)
    assert viewport.sync_simulation(env_index=0) is True
    assert viewport.sync_simulation(env_index=0) is False  # same revision is a no-op

    # 1. Rigid body transform override updated to z = 1.5 - 0.2 = 1.3 without touching geo_pose.
    box_record = next(rec for rec in viewport.snapshot.records if rec.object_name == box.name)
    assert viewport.snapshot.transform_state is not None
    model = viewport.snapshot.transform_state.model_for(box_record)
    assert isclose(model[11], 1.3, abs_tol=1e-5)
    assert box._owned_geo_domain is None
    assert box.geo_domain is box_orig_domain

    # 2. Soft body runtime_positions updated to z = 2.0 + 0.1 = 2.1 without mutating GeoDomain.
    cloth_record = next(rec for rec in viewport.snapshot.records if rec.object_name == cloth.name)
    runtime_map = dict(viewport.snapshot.runtime_positions)
    cloth_key = _source_cache_key(cloth_record.source)
    assert cloth_key in runtime_map
    cloth_pos_z0 = float(runtime_map[cloth_key].to_list()[0][2])
    assert isclose(cloth_pos_z0, 2.1, abs_tol=1e-5)
    assert cloth._owned_geo_domain is None
    assert isclose(
        float(cloth.geo_domain.get_geometry(0).point_attribs["__ektro_origin_P"].to_list()[0][2]),
        cloth_orig_z0,
        abs_tol=1e-6,
    )

    # 3. Particle cloud updated to z = 0.5 + 0.5 = 1.0 for particle 0.
    cloud2 = viewport.snapshot.particle_clouds[0]
    assert cloud2.point_count == 2
    p0_x, p0_y, p0_z = struct.unpack_from("3f", cloud2.positions, 0)
    assert isclose(p0_x, 0.0, abs_tol=1e-6)
    assert isclose(p0_y, 0.0, abs_tol=1e-6)
    assert isclose(p0_z, 1.0, abs_tol=1e-5)

    # Frame scene succeeds even with particle bounds merged.
    viewport.frame_scene(viewport_aspect=1.5)
    viewport.close()
    scene.close()


def test_finalized_scene_locks_editing_and_enables_timeline_in_editor_layout() -> None:
    app = lev07.create_application(argv=[])
    window = app.main_window
    layout = window.editor_layout

    # 1. Unfinalized scene: timeline disabled, editing allowed.
    unfinalized = ls.Scene(num_envs=1)
    unfinalized.add_box("box", pos=(0.0, 0.0, 0.5), half_extents=(0.15, 0.15, 0.15), physics=False)
    layout.viewport.set_scene(unfinalized)

    assert not layout._time_view_adapter.isEnabled()

    # 2. Switch to finalized scene: timeline enabled, editing locked across all entry points.
    finalized, box, _, _, solver = _build_three_kind_scene()
    layout.viewport.set_scene(finalized)
    assert layout._time_view_adapter.isEnabled()

    # Driving timeline advances simulation and updates viewport.
    layout.time_view_controller.set_current_frame(3)
    assert solver.step_count == 2
    assert layout.timeline_scene_binding.sim_step_index == 2

    # Gizmo stays hidden when selecting an entity in finalized mode.
    box_sel = layout.outliner.selection_for_entity(box)
    layout.controller.on_prim_selected(box_sel)
    assert not layout.controller.selected_object_gizmo.visible

    # Transform editors are read-only and commit/add_component are rejected.
    translate_editor = next(
        ed for ed in layout.controller.parameter_panel.editors if ed.parameter.name == "transform.translate"
    )
    assert not translate_editor.parameter.editable
    with pytest.raises(RuntimeError, match="finalized"):
        layout.controller.parameter_binding.commit(box_sel, translate_editor.parameter, (1.0, 2.0, 3.0))
    with pytest.raises(RuntimeError, match="finalized"):
        layout.controller.parameter_binding.add_component("lambdasim.camera_sensor", box_sel)

    # Ctrl+D duplicate is a safe no-op in finalized mode.
    entity_count_before = len(finalized.entities)
    window._duplicate_selected_entity()
    assert len(finalized.entities) == entity_count_before

    # USD asset drop is rejected in finalized mode.
    usd_desc = AssetDesc(
        asset_id="usd:lx_raw",
        name="lx_raw",
        path=str(_LX_RAW_USDA),
        relative_path="lx_raw.usda",
        root_id="root",
        parent_id=None,
        is_directory=False,
        kind="usd",
    )
    handler = _UsdAssetDropHandler(layout.viewport, layout.viewport_widget)
    assert not handler.accepts(AssetDropRequest(asset=usd_desc, viewport_position=(10.0, 10.0)))

    window.close()
    finalized.close()
    unfinalized.close()
