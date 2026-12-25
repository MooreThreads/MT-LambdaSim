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

"""Scene lifecycle, public API boundaries, variants validation, lights, and multiphysics groups."""

import ektro as ek
import numpy as np
import pytest

from lambdasim import (
    AssetFilter,
    BaseSolver,
    DirectionalLight,
    DiskLight,
    DomeLight,
    MujocoBuildConfig,
    MujocoEktroSolver,
    MujocoPhysicsOptions,
    PointLight,
    RectLight,
    Scene,
    resolve_asset_path,
)
from lambdasim.assets.registry import Asset


def _soft_asset() -> Asset:
    geometry = ek.Geometry(device="cpu")
    points = ((-0.1, 0.0, 0.5), (0.1, 0.0, 0.5), (0.1, 0.0, 0.7), (-0.1, 0.0, 0.7))
    geometry.point_attribs["P"] = ek.array(points, dtype=ek.vec3, device="cpu")
    geometry.point_attribs["__ektro_origin_P"] = ek.array(points, dtype=ek.vec3, device="cpu")
    geometry.point_attribs["PointXformNodeId"] = ek.zeros((4,), dtype=ek.int32, device="cpu")
    geometry.point_attribs["mass"] = ek.full((4,), 0.1, dtype=ek.float32, device="cpu")
    geometry.point_attribs["pscale"] = ek.zeros((4,), dtype=ek.float32, device="cpu")
    geometry.point_attribs["v"] = ek.zeros((4,), dtype=ek.vec3, device="cpu")
    geometry.intrinsic_attribs["vertex_point_indices"] = ek.array(
        (0, 1, 2, 0, 2, 3),
        dtype=ek.int32,
        device="cpu",
    )
    geometry.intrinsic_attribs["primitive_vertex_offsets"] = ek.array(
        (0, 3, 6),
        dtype=ek.int32,
        device="cpu",
    )
    geometry.intrinsic_attribs["primitive_type"] = ek.full(
        (2,),
        int(ek.Topology.MESH),
        dtype=ek.uint8,
        device="cpu",
    )
    geometry.primitive_attribs["maxEta"] = ek.zeros((2,), dtype=ek.float32, device="cpu")
    domain = ek.GeoDomain(
        source_format="test",
        metadata={"usd_stage": {"meters_per_unit": 1.0, "up_axis": "Z"}},
    )
    geometry_id = domain.add_geometry(geometry)
    domain.add_view(
        geometry_id,
        path="/Cloth/SimMesh",
        attributes={"usd_geometry_type": "Mesh"},
    )
    return Asset.from_geo_domain(domain, source_uri="test://soft")


class RigidFakeSolver(BaseSolver):
    name = "fake-rigid"

    def __init__(self):
        self.resets = []
        self.steps = []
        self.closed = False

    def finalize(self, scene, sim_data, compiled_rigid_by_env):
        del scene, compiled_rigid_by_env
        sim_data.register_field("robot", "qpos", np.zeros((sim_data.num_envs, 2), dtype=np.float32), owner=self.name)
        sim_data.register_field("robot", "qvel", np.zeros((sim_data.num_envs, 2), dtype=np.float32), owner=self.name)
        sim_data.register_field("robot", "ctrl", np.zeros((sim_data.num_envs, 2), dtype=np.float32), owner=self.name)
        sim_data.register_field(
            "robot", "joint_target_pos", np.zeros((sim_data.num_envs, 2), dtype=np.float32), owner=self.name
        )

    def reset(self, *, env_ids):
        self.resets.append(env_ids)

    def step(self, ctx):
        dt, env_ids = ctx.dt, ctx.env_ids
        self.steps.append((dt, env_ids))
        qpos = self._scene.sim_data.storage(self._qpos)
        ctrl = self._scene.sim_data.storage(self._ctrl)
        qpos[list(env_ids)] += ctrl[list(env_ids)] * dt

    def bind(self, scene):
        self._scene = scene
        self._qpos = scene.sim_data.binding("robot", "qpos")
        self._ctrl = scene.sim_data.binding("robot", "ctrl")


class SingleEnvSolver(BaseSolver):
    name = "single-env"
    supports_batch = False


def scene_with_solver(num_envs=3):
    scene = Scene(num_envs=num_envs)
    robot = scene.add_rigid(
        Asset.from_geo_domain(object(), source_uri="robot.usd"),
        name="robot",
        filter=AssetFilter("/robot"),
    )
    solver = RigidFakeSolver()
    scene.add_solver(solver)
    scene.finalize(device="cpu")
    solver.bind(scene)
    return scene, robot, solver


def test_selected_env_control_is_batched_and_isolated():
    scene, robot, solver = scene_with_solver()
    robot.set_control(np.array([[2.0, 3.0]], dtype=np.float32), env_ids=[1])
    scene.step(dt=0.5, env_ids=[1])
    assert np.allclose(robot.get_qpos(env_ids=[1]).numpy(), [[1.0, 1.5]])
    assert np.allclose(robot.get_qpos(env_ids=[0]).numpy(), [[0.0, 0.0]])
    assert solver.steps == [(0.5, (1,))]
    scene.close()


def test_reset_before_finalize_and_duplicate_ids_are_rejected():
    scene = Scene()
    with pytest.raises(RuntimeError, match="finalize"):
        scene.reset()
    scene, _, _ = scene_with_solver()
    with pytest.raises(ValueError, match="duplicates"):
        scene.step(dt=0.1, env_ids=[0, 0])


def test_scene_guards_and_unwired_arguments():
    scene = Scene()
    box = scene.add_box("box", half_extents=(0.1, 0.1, 0.1))
    with pytest.raises(RuntimeError):
        scene.forward()
    with pytest.raises(RuntimeError):
        scene.set_control({"box": np.zeros((1, 0), dtype=np.float32)})
    with pytest.raises(ValueError):
        scene.add_rigid(box._spec.asset, name="bad", initial_transform=(0, 0, 0))
    with pytest.raises(TypeError):
        scene.add_rigid(box._spec.asset, name="bad_group", group_id="physics")


def test_generation_invalidates_borrowed_view():
    scene, robot, _ = scene_with_solver()
    view = robot.get_qpos()
    scene.invalidate()
    with pytest.raises(RuntimeError, match="stale"):
        _ = view.shape
    scene.close()


def test_single_env_capability_fails_at_finalize():
    scene = Scene(num_envs=2)
    scene.add_solver(SingleEnvSolver())
    with pytest.raises(NotImplementedError, match="num_envs=1"):
        scene.finalize(device="cpu")


def test_scene_preserves_solver_registration_order():
    finalized = []

    class OrderedSolver(BaseSolver):
        def __init__(self, name):
            self.name = name

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, sim_data, compiled_rigid_by_env
            finalized.append(self.name)

    scene = Scene()
    scene.add_solver(OrderedSolver("late"))
    scene.add_solver(OrderedSolver("early"))
    ready = scene.finalize(device="cpu")
    assert finalized == ["late", "early"]
    assert ready.plan.solvers == ("late", "early")
    scene.close()


def test_scene_precompiles_rigid_by_env_and_shares_products(monkeypatch):
    class CaptureSolver(BaseSolver):
        entity_kinds = frozenset({"rigid"})

        def __init__(self, name):
            self.name = name
            self.compiled_rigid_by_env = None

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, sim_data
            self.compiled_rigid_by_env = compiled_rigid_by_env

    scene = Scene(num_envs=4)
    first_asset = Asset.from_geo_domain(object(), source_uri="first.usd")
    second_asset = Asset.from_geo_domain(object(), source_uri="second.usd")
    scene.add_rigid(
        variants=(first_asset, second_asset),
        variant_ids=(0, 0, 1, 1),
        name="body",
    )
    first_solver = scene.add_solver(CaptureSolver("first"))
    second_solver = scene.add_solver(CaptureSolver("second"))
    calls = []
    compile_rigid = scene.compile_rigid

    def counted_compile_rigid(*, compiler=None, env_id=0):
        calls.append(env_id)
        return compile_rigid(compiler=compiler, env_id=env_id)

    monkeypatch.setattr(scene, "compile_rigid", counted_compile_rigid)
    scene.finalize(device="cpu")
    try:
        compiled = first_solver.compiled_rigid_by_env
        assert calls == [0, 2]
        assert len(compiled) == 4
        assert compiled[0] is compiled[1]
        assert compiled[2] is compiled[3]
        assert compiled[0] is not compiled[2]
        assert second_solver.compiled_rigid_by_env is compiled
        compositions = scene.physics_groups[0].compositions
        assert compositions[0] is compiled[0].description
        assert compositions[1] is compiled[1].description
        assert compositions[2] is compiled[2].description
        assert compositions[3] is compiled[3].description
    finally:
        scene.close()


def test_rigid_precompile_failure_prevents_solver_finalize(monkeypatch):
    class CaptureSolver(BaseSolver):
        name = "capture"
        entity_kinds = frozenset({"rigid"})

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, sim_data, compiled_rigid_by_env
            pytest.fail("solver finalize must not run before rigid precompilation succeeds")

    scene = Scene()
    scene.add_box("box", half_extents=(0.1, 0.1, 0.1))
    scene.add_solver(CaptureSolver())

    def fail_compile_rigid(**kwargs):
        raise RuntimeError(f"rigid compile failed: {kwargs}")

    monkeypatch.setattr(scene, "compile_rigid", fail_compile_rigid)
    with pytest.raises(RuntimeError, match="rigid compile failed"):
        scene.finalize(device="cpu")
    assert not scene.finalized


def test_finalize_rejects_unmatched_group_before_solver_finalize_and_rolls_back_on_error():
    class WrongKindSolver(BaseSolver):
        name = "wrong-kind"
        entity_kinds = frozenset({"rigid"})

        def __init__(self):
            self.finalized = False
            self.closed = False

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, sim_data, compiled_rigid_by_env
            self.finalized = True

        def close(self):
            self.closed = True

    scene = Scene()
    cloth_asset = _soft_asset()
    scene.add_soft(
        cloth_asset,
        constraints=cloth_asset,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    solver = scene.add_solver(WrongKindSolver())

    with pytest.raises(RuntimeError, match="no matching solver"):
        scene.finalize(device="cpu")
    assert not solver.finalized
    assert not scene.finalized
    with pytest.raises(RuntimeError, match="not finalized"):
        _ = scene.sim_data

    class FailingSoftSolver(BaseSolver):
        name = "failing-soft"
        entity_kinds = frozenset({"soft"})

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, sim_data, compiled_rigid_by_env
            raise RuntimeError("boom")

    scene2 = Scene()
    scene2.add_box("box", half_extents=(0.1, 0.1, 0.1))
    scene2.add_soft(
        cloth_asset,
        constraints=cloth_asset,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    first = scene2.add_solver(WrongKindSolver())
    scene2.add_solver(FailingSoftSolver())
    with pytest.raises(RuntimeError, match="boom"):
        scene2.finalize(device="cpu")
    assert first.finalized
    assert first.closed
    assert not scene2.finalized


def test_scene_rigid_precompile_key_includes_per_env_overrides(monkeypatch):
    class CaptureSolver(BaseSolver):
        name = "capture-overrides"
        entity_kinds = frozenset({"rigid"})

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, sim_data
            self.compiled_rigid_by_env = compiled_rigid_by_env

    scene = Scene(num_envs=2)
    box = scene.add_box("box", half_extents=(0.1, 0.1, 0.1))
    box.set_body_properties(mass=2.0, env_ids=(1,))
    solver = scene.add_solver(CaptureSolver())
    calls = []
    compile_rigid = scene.compile_rigid

    def counted_compile_rigid(*, compiler=None, env_id=0):
        calls.append(env_id)
        return compile_rigid(compiler=compiler, env_id=env_id)

    monkeypatch.setattr(scene, "compile_rigid", counted_compile_rigid)
    scene.finalize(device="cpu")
    try:
        assert calls == [0, 1]
        assert solver.compiled_rigid_by_env[0] is not solver.compiled_rigid_by_env[1]
    finally:
        scene.close()


def test_asset_filter_subtree_and_exclusion():
    rule = AssetFilter("/World/Robot", exclude=("/World/Robot/camera",))
    assert rule.resolve(("/World/Robot", "/World/Robot/link", "/World/Robot/camera", "/World/Table")) == (
        "/World/Robot",
        "/World/Robot/link",
    )


def test_rigid_visual_filter_is_independent_of_collision_filter():
    scene = Scene()
    asset = Asset.from_geo_domain(object(), source_uri="memory://bottle")
    collider = AssetFilter("/Bottle/Collision")
    visual = AssetFilter("/Bottle/Visual")
    entity = scene.add_rigid(asset, name="bottle", filter=collider, visual_filter=visual)
    (source,) = scene.render_sources
    assert source.asset is entity._spec.asset
    assert entity._spec.filter is collider
    assert source.filter is visual


def test_public_api_hides_internal_symbols_and_auto_names_entities():
    import lambdasim as v07

    for hidden in (
        "Asset",
        "AssetKey",
        "AssetLoader",
        "AssetRegistry",
        "EntitySpec",
        "EntityRole",
        "SelectionRule",
        "PhysicsGroup",
        "RenderGroup",
        "EnvRowMap",
        "FieldBinding",
        "CompilePlan",
    ):
        assert not hasattr(v07, hidden), f"{hidden} should not be exported at top level"

    for exported in ("MujocoBuildConfig", "MujocoPhysicsOptions"):
        assert hasattr(v07, exported), f"{exported} should be exported at top level"

    scene = Scene()
    b1 = scene.add_box()
    b2 = scene.add_box()
    assert b1.name == "box"
    assert b2.name == "box_1"


def test_scene_num_envs_and_explicit_variants_validation():
    b0 = resolve_asset_path("objects/001_bottle/0/001_bottle_0.usda")
    b1 = resolve_asset_path("objects/001_bottle/1/001_bottle_1.usda")

    with pytest.raises(ValueError, match="positive integer"):
        Scene(num_envs=0)

    scene = Scene(num_envs=4)
    assert scene.num_envs == 4

    # Passing a list to source= must fail immediately with a helpful TypeError.
    with pytest.raises(TypeError, match="variants="):
        scene.add_rigid([b0, b1, b0, b1], name="bad_source")

    # Passing both source and variants or neither must fail immediately.
    with pytest.raises(ValueError, match="not both"):
        scene.add_rigid(b0, variants=[b0, b1, b0, b1], name="both")
    with pytest.raises(ValueError, match="required"):
        scene.add_rigid(name="neither")

    # Length mismatch without variant_ids must fail immediately on add_rigid.
    with pytest.raises(ValueError, match="expected 4 variants"):
        scene.add_rigid(variants=[b0, b1], name="wrong_len")

    # Out-of-range or mismatched variant_ids must fail immediately.
    with pytest.raises(ValueError, match="variant_ids length"):
        scene.add_rigid(variants=[b0, b1], variant_ids=[0, 1], name="wrong_ids_len")
    with pytest.raises(ValueError, match="variant_ids entries"):
        scene.add_rigid(variants=[b0, b1], variant_ids=[0, 1, 2, 0], name="oob_ids")

    # Valid K=2 variants mapped across num_envs=4 via variant_ids=[0, 0, 1, 1].
    bottle = scene.add_rigid(variants=[b0, b1], variant_ids=[0, 0, 1, 1], name="bottle")
    scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=64, njmax=256)))
    scene.finalize(device="cpu")
    try:
        assert bottle.variant_by_env == (0, 0, 1, 1)
        assert bottle.has_per_env_assets
        assert bottle.asset_for(0).key != bottle.asset_for(2).key
        assert bottle.get_link_poses().shape == (4, 1, 7)
    finally:
        scene.close()


def test_multiphysics_groups_lights_reset_initial_and_row_order():
    class FakeSoftSolver(BaseSolver):
        name = "fake-soft"
        entity_kinds = frozenset({"soft"})

        def finalize(self, scene, sim_data, compiled_rigid_by_env):
            del scene, compiled_rigid_by_env
            sim_data.register_field(
                "cloth",
                "positions",
                np.zeros((4, 3), dtype=np.float32),
                mode="packed_span",
                owner=self.name,
            )

    scene = Scene(num_envs=2)
    box = scene.add_box("box", half_extents=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.5))
    cloth_asset = _soft_asset()
    cloth = scene.add_soft(
        cloth_asset,
        constraints=cloth_asset,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    scene.add_light(DomeLight(), name="dome")
    scene.add_light(PointLight(pos=(1.0, 1.0, 2.0)), name="point")
    scene.add_light(DirectionalLight(dir=(0.0, 0.0, -1.0)), name="dir")
    scene.add_light(RectLight(center=(0.0, 0.0, 2.0)), name="rect")
    scene.add_light(DiskLight(center=(0.0, 0.0, 2.0)), name="disk")
    with pytest.raises(TypeError):
        scene.add_light(object(), name="bad_light")

    # add_soft registers a RenderSource just like add_rigid.
    assert any(source.path == cloth.name for source in scene.render_sources)

    rigid_solver = scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=8, njmax=32)))
    soft_solver = scene.add_solver(FakeSoftSolver())
    scene.finalize(device="cpu")
    try:
        # Visual-only lights must not create a spurious PhysicsGroup.
        assert tuple(group.group_id for group in scene.physics_groups) == ("physics",)
        # Multiphysics group supports disambiguation via kind= and lists all bound solvers.
        assert scene.solvers_for("physics") == (rigid_solver, soft_solver)
        assert scene.solver_for("physics", kind="rigid") is rigid_solver
        assert scene.solver_for("physics", kind="soft") is soft_solver
        with pytest.raises(ValueError):
            scene.solver_for("physics")

        # SimData.bind_group records actual solver owner instead of hardcoded "rigid".
        assert scene.sim_data.binding("box", "qpos").owner == rigid_solver.name
        assert scene.sim_data.group_storage("physics", "body_q", owner=rigid_solver.name) is rigid_solver.body_q

        # Reordered full-batch env_ids must not silently map to ascending all_rows.
        reordered = rigid_solver._device_rows((1, 0))
        assert reordered is not rigid_solver.runtime.all_rows
        assert reordered.numpy().tolist() == [1, 0]

        # Scene.reset(initial=...) applies per-entity initial overrides and refreshes kinematics.
        override_qpos = np.array([[0.3, -0.1, 0.8, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        scene.reset(env_ids=(1,), initial={"box": {"qpos": override_qpos}})
        np.testing.assert_allclose(box.get_qpos(env_ids=(1,)).numpy(), override_qpos, atol=1e-5)
        np.testing.assert_allclose(box.get_link_poses(env_ids=(1,)).numpy()[:, 0, :3], override_qpos[:, :3], atol=1e-5)
        np.testing.assert_allclose(box.get_link_poses(env_ids=(0,)).numpy()[0, 0, :3], [0.0, 0.0, 0.5], atol=1e-5)
    finally:
        scene.close()


def test_finalize_rejects_unmatched_physics_group():
    scene = Scene()
    cloth_asset = _soft_asset()
    scene.add_soft(
        cloth_asset,
        constraints=cloth_asset,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
    )
    with pytest.raises(RuntimeError, match="no matching solver"):
        scene.finalize(device="cpu")


def test_scene_gravity_is_single_source_of_truth_z_up():
    default_scene = Scene()
    assert default_scene.gravity == (0.0, 0.0, -9.81)

    with pytest.raises(TypeError):
        Scene(gravity=None)  # type: ignore[arg-type]
    for bad in ((0.0, -9.81), (0.0, 0.0, float("nan"))):
        with pytest.raises(ValueError, match="gravity"):
            Scene(gravity=bad)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        MujocoPhysicsOptions(gravity=(0.0, 0.0, -1.0))

    zero_g_scene = Scene(num_envs=1, gravity=(0.0, 0.0, 0.0))
    zero_g_scene.add_box("box", half_extents=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.5))
    solver = zero_g_scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=8, njmax=32)))
    zero_g_scene.finalize(device="cpu")
    try:
        np.testing.assert_allclose(solver.runtime.host_model.opt.gravity, [0.0, 0.0, 0.0], atol=1e-6)
    finally:
        zero_g_scene.close()


def test_entity_tags_source_filter_and_scene_lookup():
    scene = Scene(num_envs=2)
    bottle_usd = resolve_asset_path("objects/001_bottle/0/001_bottle_0.usda")
    table = scene.add_table("table", tags=("static", "workspace"))
    bottle = scene.add_rigid(
        bottle_usd,
        name="bottle",
        filter=AssetFilter("/World/Objects/_001_bottle_0"),
        tags=("graspable", "target", "graspable"),
    )
    box = scene.add_box("box", half_extents=(0.05, 0.05, 0.05), tags=("graspable",))
    sphere = scene.add_sphere("sphere", radius=0.05, tags=("ball",))
    cloth_asset = _soft_asset()
    cloth = scene.add_soft(
        cloth_asset,
        constraints=cloth_asset,
        simulation_mesh="/Cloth/SimMesh",
        name="cloth",
        tags=("soft",),
    )
    fluid = scene.add_fluid(name="water", tags=("fluid",))
    visual = scene.add_visual(Asset.from_geo_domain(object(), source_uri="room.usd"), name="room", tags=("static",))
    light = scene.add_light(DomeLight(), name="dome", tags=("lighting",))

    assert table.tags == ("static", "workspace")
    assert bottle.tags == ("graspable", "target")
    assert bottle.source_filter == AssetFilter("/World/Objects/_001_bottle_0")
    assert box.tags == ("graspable",)
    assert sphere.tags == ("ball",)
    assert cloth.tags == ("soft",)
    assert fluid.tags == ("fluid",)
    assert visual.tags == ("static",)
    assert light.tags == ("lighting",)

    assert scene.get_entity("bottle") is bottle
    assert scene.entities_by_tag("graspable") == (bottle, box)
    assert scene.entities_by_tag("static") == (table, visual)
    assert scene.entities_by_tag("nonexistent") == ()

    with pytest.raises(KeyError, match="unknown entity name"):
        scene.get_entity("missing")
    with pytest.raises(ValueError, match="non-empty"):
        scene.get_entity("   ")
    with pytest.raises(TypeError, match="string"):
        scene.entities_by_tag(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        scene.entities_by_tag(" ")
    with pytest.raises(TypeError, match="not a single string"):
        scene.add_box("bad_tag_str", tags="graspable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        scene.add_box("bad_tag_empty", tags=("",))
    with pytest.raises(TypeError, match="strings"):
        scene.add_box("bad_tag_type", tags=(1,))  # type: ignore[arg-type]


def test_scene_gravity_setter_before_and_after_finalize():
    scene = Scene(num_envs=1)
    box = scene.add_box("box", half_extents=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.5))
    scene.gravity = (0.0, 0.0, -1.5)
    assert scene.gravity == (0.0, 0.0, -1.5)

    with pytest.raises(TypeError):
        scene.gravity = None  # type: ignore[assignment]
    for bad in ((0.0, -1.5), (0.0, 0.0, float("inf"))):
        with pytest.raises(ValueError, match="gravity"):
            scene.gravity = bad  # type: ignore[assignment]
    assert scene.gravity == (0.0, 0.0, -1.5)

    solver = scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=8, njmax=32)))
    scene.finalize(device="cpu")
    try:
        np.testing.assert_allclose(solver.runtime.host_model.opt.gravity, [0.0, 0.0, -1.5], atol=1e-6)
        with pytest.raises(RuntimeError, match="before finalize"):
            scene.gravity = (0.0, 0.0, -9.81)
        assert box.name == "box"
    finally:
        scene.close()


def test_solver_bool_flags_and_duplicate_name_rejection():
    class FullBatchOnlySolver(BaseSolver):
        name = "full-batch-only"
        entity_kinds = frozenset({"soft"})
        supports_selected_reset = False
        supports_selected_step = False

    scene = Scene(num_envs=2)
    scene.add_box("box", half_extents=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.5))
    cloth_asset = _soft_asset()
    scene.add_soft(cloth_asset, constraints=cloth_asset, simulation_mesh="/Cloth/SimMesh", name="cloth")
    rigid = scene.add_solver(MujocoEktroSolver(build_config=MujocoBuildConfig(nconmax=8, njmax=32)))
    with pytest.raises(ValueError, match="duplicate solver name"):
        scene.add_solver(MujocoEktroSolver())
    scene.add_solver(FullBatchOnlySolver())
    scene.finalize(device="cpu")
    try:
        scene.reset()
        before = rigid.ektro_data.qpos.numpy().copy()
        with pytest.raises(NotImplementedError, match="reset requires all ENV rows"):
            scene.reset(env_ids=(0,))
        with pytest.raises(NotImplementedError, match="step requires all ENV rows"):
            scene.step(dt=0.01, env_ids=(0,))
        np.testing.assert_array_equal(rigid.ektro_data.qpos.numpy(), before)
    finally:
        scene.close()
