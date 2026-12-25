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

from pathlib import Path

import pytest

from lambdasim import AssetFilter, Scene
from lambdasim.assets.registry import Asset, AssetLoader
from lambdasim.assets.rigid.primitives import RigidImporter


def test_rigid_importer_requires_explicit_compiler_for_opaque_asset():
    with pytest.raises(NotImplementedError):
        RigidImporter().compile(entity_path="robot", asset=Asset.from_geo_domain(object()))


def test_rigid_importer_filter_is_applied_before_reader():
    seen = []

    def compiler(**kwargs):
        seen.append(kwargs["selected_paths"])
        return object()

    asset = Asset.from_geo_domain(object())
    result = RigidImporter(compiler).compile(
        entity_path="robot",
        asset=asset,
        asset_filter=AssetFilter("/World/Robot"),
        source_paths=("/World/Robot", "/World/Table"),
    )
    assert result.selected_paths == ("/World/Robot",) and seen == [("/World/Robot",)]


def test_scene_compiles_only_selected_collision_subtree(tmp_path):
    """Two physics-enabled siblings in raw USD must not both enter the selected mount."""
    from pxr import Usd, UsdGeom, UsdPhysics

    file = tmp_path / "desk.usda"
    stage = Usd.Stage.CreateNew(str(file))
    root = UsdGeom.Xform.Define(stage, "/Desk")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for branch in ("Visuals", "Collisions"):
        cube = UsdGeom.Cube.Define(stage, f"/Desk/{branch}/Top")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()

    scene = Scene()
    scene.add_rigid(file, name="table", static=True, filter=AssetFilter("/Desk/Collisions"))
    compiled = scene.compile_rigid().description
    assert [geom.path for geom in compiled.geoms] == ["/Desk/Collisions/Top"]

    scene = Scene()
    scene.add_rigid(file, name="table", static=True, filter=AssetFilter("/Desk/Missing"))
    with pytest.raises(ValueError, match="matched no|no physics records|matched nothing|did not match"):
        scene.compile_rigid()


def test_usd_hinge_friction_impedance_reaches_mujoco(tmp_path):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from lambdasim.assets.rigid.selection import select_rigid_description
    from lambdasim.solvers.mujoco.compiler import _build_mujoco_spec
    from lambdasim.solvers.mujoco.options import MujocoBuildConfig, MujocoPhysicsOptions

    file = tmp_path / "hinge.usda"
    stage = Usd.Stage.CreateNew(str(file))
    root = UsdGeom.Xform.Define(stage, "/Fixture")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    link = UsdGeom.Xform.Define(stage, "/Fixture/Lid")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Fixture/Lid/Collider")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Fixture/Hinge")
    hinge.CreateAxisAttr("X")
    hinge.CreateBody1Rel().SetTargets([link.GetPath()])
    solimp = (0.999, 0.9999, 0.001, 0.5, 2.0)
    hinge.GetPrim().CreateAttribute("mjc:solimpfriction", Sdf.ValueTypeNames.FloatArray).Set(solimp)
    stage.GetRootLayer().Save()

    scene = Scene()
    entity = scene.add_rigid(file, name="fixture")
    entity.set_joint_properties(friction=0.48)
    desc = scene.compile_rigid().description
    model = _build_mujoco_spec(
        desc, select_rigid_description(desc), MujocoPhysicsOptions(), MujocoBuildConfig()
    ).compile()
    assert model.nv == 1
    assert model.dof_frictionloss[0] == pytest.approx(0.48)
    assert model.dof_solimp[0] == pytest.approx(solimp)


def test_scene_excludes_inactive_usd_prims_and_descendants(tmp_path):
    """Prims deactivated via USD active=false (and their descendants) must be skipped by rigid import."""
    from pxr import Usd, UsdGeom, UsdPhysics

    file = tmp_path / "inactive_joint.usda"
    stage = Usd.Stage.CreateNew(str(file))
    root = UsdGeom.Xform.Define(stage, "/Desk")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    top = UsdGeom.Cube.Define(stage, "/Desk/Top")
    UsdPhysics.CollisionAPI.Apply(top.GetPrim())

    # Deactivated subtree containing a rigid body and a dangling joint targeting it.
    drawer = UsdGeom.Xform.Define(stage, "/Desk/Drawer")
    UsdPhysics.RigidBodyAPI.Apply(drawer.GetPrim())
    drawer_box = UsdGeom.Cube.Define(stage, "/Desk/Drawer/Box")
    UsdPhysics.CollisionAPI.Apply(drawer_box.GetPrim())
    drawer.GetPrim().SetActive(False)

    joint = UsdPhysics.FixedJoint.Define(stage, "/Desk/InactiveJoint")
    joint.CreateBody1Rel().SetTargets([drawer.GetPath()])
    joint.GetPrim().SetActive(False)

    stage.GetRootLayer().Save()

    scene = Scene()
    scene.add_rigid(file, name="desk", static=True)
    compiled = scene.compile_rigid().description
    assert [geom.path for geom in compiled.geoms] == ["/Desk/Top"]
    assert compiled.joints == ()


def test_asset_loader_from_urdf_deduplicates_by_resolved_path(tmp_path):
    """AssetLoader.from_urdf must cache by resolved path and dependency revision."""
    urdf_file = tmp_path / "robot.urdf"
    urdf_file.write_text("<robot name='stub'/>", encoding="utf-8")
    calls = []

    def fake_importer(source: str):
        calls.append(source)
        return object()

    loader = AssetLoader()
    first = loader.from_urdf(urdf_file, importer=fake_importer)
    second = loader.from_urdf(str(tmp_path / "." / "robot.urdf"), importer=fake_importer)
    third = loader.from_urdf(urdf_file, dependency_revision="rev2", importer=fake_importer)

    assert first is second
    assert first is not third
    assert first.key.source_format == "urdf"
    assert first.key.source_uri == str(urdf_file.resolve())
    assert len(calls) == 2


def test_scene_loads_urdf_path_for_rigid_and_visual_with_registry_reuse():
    """Scene.add_rigid and Scene.add_visual must accept .urdf paths and share the cached Asset."""
    urdf_path = Path(__file__).resolve().parents[2] / "assets" / "robots" / "g1_d" / "g1_d_mobile_with_dex1_1.urdf"
    scene = Scene()
    robot = scene.add_rigid(str(urdf_path), name="g1_d", kinematic=True)
    ghost = scene.add_visual(urdf_path, name="g1_d_visual")

    robot_asset = robot.asset_for(0)
    ghost_asset = ghost.asset_for(0)
    assert robot_asset is not None
    assert robot_asset is ghost_asset
    assert robot_asset.key.source_format == "urdf"

    scene.finalize(device="cpu")
    try:
        assert "/G1_D_with_DEX1_1/AGV_link" in robot.link_paths
        assert "/G1_D_with_DEX1_1/joints/Left_Wheel_Joint" in robot.joint_paths
        assert "/G1_D_with_DEX1_1/joints/Right_Wheel_Joint" in robot.joint_paths
    finally:
        scene.close()


def test_urdf_loader_normalizes_materials_extensions_and_local_collision_meshes():
    """URDF import must normalize UsdPreviewSurface materials, lambda_sim drives, and local mesh colliders."""
    import mujoco
    from lambdasim import MujocoBuildConfig, SolverMuJoCo

    urdf_path = Path(__file__).resolve().parents[2] / "assets" / "robots" / "g1_d" / "g1_d_mobile_with_dex1_1.urdf"
    scene = Scene()
    robot = scene.add_rigid(urdf_path, name="g1_d")
    scene.add_plane(name="ground", pos=(0.0, 0.0, -0.1112771), width=6.0, length=6.0)

    domain = robot.geo_domain
    assert domain.num_materials() > 0
    assert all(mat.model_id == "UsdPreviewSurface" for mat in domain.materials())
    assert all("usd_type_name" in node.metadata for node in domain.xform_nodes)

    compiled = scene.compile_rigid().description
    act_by_joint = {act.joint_path: act for act in compiled.actuators}
    assert act_by_joint["/G1_D_with_DEX1_1/joints/LZ_mt_Joint"].stiffness == pytest.approx(50000.0)
    assert act_by_joint["/G1_D_with_DEX1_1/joints/LZ_mt_Joint"].damping == pytest.approx(1000.0)
    assert act_by_joint["/G1_D_with_DEX1_1/joints/Left_Wheel_Joint"].mode == "velocity"
    assert act_by_joint["/G1_D_with_DEX1_1/joints/Left_Wheel_Joint"].damping == pytest.approx(30.0)

    scene.add_solver(
        SolverMuJoCo(
            build_config=MujocoBuildConfig(
                nconmax=1024,
                njmax=2048,
                mocap_body_paths=("/G1_D_with_DEX1_1/AGV_link",),
            ),
        ),
    )
    scene.finalize(device="cpu")
    try:
        runtime = scene._solvers[0].runtime
        model = runtime.host_model
        data = runtime.host_data
        mujoco.mj_forward(model, data)

        # Verify collision meshes sit near their owning links rather than collapsing to the world origin.
        lz_body_id = model.body("/G1_D_with_DEX1_1/LZ_ot_Link").id
        lz_geoms = [gid for gid in range(model.ngeom) if model.geom_bodyid[gid] == lz_body_id]
        assert lz_geoms
        assert float(data.geom_xpos[lz_geoms[0]][2]) > 0.2

        finger_body_id = model.body("/G1_D_with_DEX1_1/left_dex1_1_link1_3").id
        finger_geoms = [gid for gid in range(model.ngeom) if model.geom_bodyid[gid] == finger_body_id]
        assert finger_geoms
        assert float(data.geom_xpos[finger_geoms[0]][2]) > 0.4

        # Verify no link penetrates the floor at t=0.
        for idx in range(data.ncon):
            contact = data.contact[idx]
            body_pair = {
                model.body(model.geom_bodyid[contact.geom1]).name,
                model.body(model.geom_bodyid[contact.geom2]).name,
            }
            assert "world" not in body_pair or float(contact.dist) > -0.01
    finally:
        scene.close()
