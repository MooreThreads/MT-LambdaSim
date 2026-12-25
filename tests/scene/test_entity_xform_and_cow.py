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

"""L3 headless tests for v0.7 Entity independent root_xform, COW, bounds, and clone."""

from __future__ import annotations

from math import isclose
import os
from pathlib import Path

import ektro as ek
from pxr import Gf, Usd, UsdGeom
import pytest

from lambdasim import Entity, Scene, VisualizationSetting

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _require_assetdock_asset(rel_path: str) -> Path:
    env_dir = os.environ.get("LAMBDA_ASSETDOCK_DIR")
    if env_dir:
        base = Path(env_dir).expanduser().resolve()
        asset_root = base / "asset" if (base / "asset").is_dir() else base
    else:
        asset_root = _REPO_ROOT / "assets" / "lambda-assetdock" / "asset"
    path = asset_root / rel_path
    if not path.exists():
        pytest.skip(
            f"MT-LambdaAssetDock asset not found at {path}; "
            "run 'python assets/download_assets.py' or set LAMBDA_ASSETDOCK_DIR."
        )
    return path


def _mat44_close(first: ek.mat44, second: ek.mat44, *, tol: float = 1.0e-4) -> bool:
    a = first.to_list()
    b = second.to_list()
    return all(
        isclose(float(a[r][c]), float(b[r][c]), rel_tol=tol, abs_tol=tol)
        for r in range(4)
        for c in range(4)
    )


def _write_scaled_two_node_usd(path: Path) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    asset_root = UsdGeom.Xform.Define(stage, "/AssetRoot")
    asset_root.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5))
    asset_root.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 2.0))

    child = UsdGeom.Xform.Define(stage, "/AssetRoot/Child")
    child.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))

    mesh = UsdGeom.Mesh.Define(stage, "/AssetRoot/Child/BoxMesh")
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(-0.5, -0.5, -0.5),
            Gf.Vec3f(0.5, -0.5, -0.5),
            Gf.Vec3f(0.5, 0.5, -0.5),
            Gf.Vec3f(-0.5, 0.5, -0.5),
            Gf.Vec3f(-0.5, -0.5, 0.5),
            Gf.Vec3f(0.5, -0.5, 0.5),
            Gf.Vec3f(0.5, 0.5, 0.5),
            Gf.Vec3f(-0.5, 0.5, 0.5),
        ],
    )
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr(
        [
            0, 1, 2, 3,
            4, 7, 6, 5,
            0, 4, 5, 1,
            1, 5, 6, 2,
            2, 6, 7, 3,
            3, 7, 4, 0,
        ],
    )
    stage.SetDefaultPrim(asset_root.GetPrim())
    stage.GetRootLayer().Save()
    return path


def test_root_xform_preserves_usd_root_scale_and_zero_cow(tmp_path: Path) -> None:
    usd_path = _write_scaled_two_node_usd(tmp_path / "scaled_asset.usda")
    scene = Scene()
    try:
        entity = scene.add_visual(
            usd_path,
            name="scaled_box",
            initial_transform=ek.transform(
                ek.vec3(1.0, 2.0, 3.0),
                ek.quat(0.0, 0.0, 0.0, 1.0),
            ),
        )
        asset = entity.asset_for(0)
        assert asset is not None
        assert entity.geo_domain is asset.geo_domain

        expected_root = ek.math.transform_compose(
            ek.vec3(1.0, 2.0, 3.0),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(1.0, 1.0, 1.0),
        )
        assert _mat44_close(entity.root_xform, expected_root)
        assert _mat44_close(entity.get_world_xform(), expected_root)

        # AssetRoot had translate(0, 0, 0.5) and scale(2, 2, 2); world_xform left-multiplies it.
        node0_world = entity.get_world_xform(xform_node_id=0)
        assert isclose(float(node0_world[0, 0]), 2.0, abs_tol=1e-4)
        assert isclose(float(node0_world[0, 3]), 1.0, abs_tol=1e-4)
        assert isclose(float(node0_world[1, 3]), 2.0, abs_tol=1e-4)
        assert isclose(float(node0_world[2, 3]), 3.5, abs_tol=1e-4)

        events: list[tuple[Entity, tuple[int, ...] | None]] = []
        entity.subscribe_pose_changed(lambda ent, nodes: events.append((ent, nodes)))

        # Moving entity root_xform must be 0 COW and emit (entity, None).
        new_root = ek.math.transform_compose(
            ek.vec3(5.0, -1.0, 2.0),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(1.5, 2.0, 0.5),
        )
        entity.set_world_xform(new_root)
        assert entity.geo_domain is asset.geo_domain
        assert _mat44_close(entity.root_xform, new_root)
        assert events == [(entity, None)]

        # world_xforms[0] must reflect entity.root_xform @ local_bind_xform[0].
        moved_node0 = entity.get_world_xform(xform_node_id=0)
        assert isclose(float(moved_node0[0, 0]), 3.0, abs_tol=1e-4)
        assert isclose(float(moved_node0[1, 1]), 4.0, abs_tol=1e-4)
        assert isclose(float(moved_node0[2, 2]), 1.0, abs_tol=1e-4)
        assert isclose(float(moved_node0[0, 3]), 5.0, abs_tol=1e-4)
        assert isclose(float(moved_node0[1, 3]), -1.0, abs_tol=1e-4)
        assert isclose(float(moved_node0[2, 3]), 2.25, abs_tol=1e-4)
    finally:
        scene.close()


def test_internal_node_edit_triggers_cow_and_updates_bounds(tmp_path: Path) -> None:
    usd_path = _write_scaled_two_node_usd(tmp_path / "cow_asset.usda")
    scene = Scene()
    try:
        entity = scene.add_visual(usd_path, name="box_a")
        asset = entity.asset_for(0)
        assert asset is not None
        original_domain = asset.geo_domain
        orig_node1_local = ek.mat44(original_domain.xform_nodes[1].local_bind_xform.to_list())

        bounds_before = entity.world_bounds
        assert bounds_before is not None
        view_bounds_before = entity.world_bounds_for_views((0,))
        node_bounds_before = entity.world_bounds_for_node(1)
        assert view_bounds_before is not None
        assert node_bounds_before is not None

        events: list[tuple[Entity, tuple[int, ...] | None]] = []
        entity.subscribe_pose_changed(lambda ent, nodes: events.append((ent, nodes)))

        target_world = ek.math.transform_compose(
            ek.vec3(10.0, 0.0, 0.5),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(2.0, 2.0, 2.0),
        )
        entity.set_world_xform(target_world, xform_node_id=1)

        # COW triggered; read-only Asset.geo_domain untouched.
        assert entity.geo_domain is not original_domain
        assert _mat44_close(
            ek.mat44(original_domain.xform_nodes[1].local_bind_xform.to_list()),
            orig_node1_local,
        )
        assert events == [(entity, (1,))]
        assert _mat44_close(entity.get_world_xform(xform_node_id=1), target_world)

        bounds_after = entity.world_bounds
        assert bounds_after is not None
        assert float(bounds_after.min[0]) > float(bounds_before.min[0]) + 5.0
        assert float(bounds_after.max[0]) > float(bounds_before.max[0]) + 5.0
    finally:
        scene.close()


def test_clone_entity_zero_cow_and_preserves_non_unit_scale() -> None:
    usd_path = _require_assetdock_asset(
        "facotry/Power_Battery_Factory/catl_a_314ah_lfp/usd/catl_a_314ah_lfp.usd"
    )
    scene = Scene()
    try:
        source = scene.add_visual(usd_path, name="battery_0")
        scaled = ek.math.transform_compose(
            ek.vec3(0.5, -0.25, 1.0),
            ek.quat(0.0, 0.0, 0.0, 1.0),
            ek.vec3(1.2, 0.8, 2.0),
        )
        source.set_world_xform(scaled)
        source.visualization = VisualizationSetting(
            color=(0.2, 0.6, 0.9),
            mode="wire_surface",
            shading="unlit",
            visible=True,
        )

        clone = scene.clone_entity(source, name="battery_0_copy")
        assert clone is not source
        assert clone.name == "battery_0_copy"
        assert clone.geo_domain is source.geo_domain
        assert _mat44_close(clone.root_xform, scaled)
        assert clone.visualization == source.visualization

        with pytest.raises(ValueError):
            scene.clone_entity(source, name="battery_0_copy")
    finally:
        scene.close()
