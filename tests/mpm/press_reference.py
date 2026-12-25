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

"""Generate a one-ENV reference with native ACE only, not a Scene adapter or a timing benchmark.

Run in the feature/mpm reference environment: python press_reference.py --device vulkan:0
"""

import argparse
import json
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path

import ektro as ek
from geometric import sdf
from mpm import create_grid
from mpm.data_types import BOUNDARY_MODE_STICKY, MPMParticle_Data, MultiEnvRigidBoundaryView
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from alphacore_ektro.solid_dynamics import mpm
from alphacore_ektro.solid_dynamics.mpm.data_types import SolidMaterialSpec, SolidMaterialStateView, SolidMPMParams

FIXTURES = Path(__file__).with_name("fixtures")


def bake(mesh, local_from_mesh, spacing, device):
    """Bake authored triangles in the receiving wall's coordinate frame; pad by two SDF voxels."""
    points = [local_from_mesh.Transform(Gf.Vec3d(p)) for p in mesh.GetPointsAttr().Get()]
    assert all(n == 3 for n in mesh.GetFaceVertexCountsAttr().Get())
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    faces = list(zip(*[iter(indices)] * 3, strict=True))
    tri = sdf.TriangleMeshView(
        ek.array([tuple(p) for p in points], dtype=ek.vec3, device=device),
        ek.array(faces, dtype=ek.vec3i, device=device),
    )
    lo = tuple((math.floor(min(p[k] for p in points) / spacing) - 2) * spacing for k in range(3))
    res = tuple(math.ceil((max(p[k] for p in points) - lo[k]) / spacing) + 2 for k in range(3))
    field = sdf.create_field(res, lo, (spacing,) * 3, device=device)
    workspace = sdf.create_workspace(tri, field)
    try:
        report = sdf.read_report(sdf.build_sdf(tri, field, workspace))
        assert report == {"status": 0, "processed": math.prod(res), "degenerate_triangles": 0}, report
    finally:
        sdf.release(workspace)
    return field


@contextmanager
def open_press(case, stage, device, *, num_envs=1, enable_reset=False, reorder_interval=0, execution="eager"):
    """Build one grouped native MPM runtime; all rows start at the same coordinates and share both SDF assets."""
    cache = UsdGeom.XformCache()
    body = stage.GetPrimAtPath(case["moving_body"])
    body_world = cache.GetLocalToWorldTransform(body)
    com = Gf.Vec3d(UsdPhysics.MassAPI(body).GetCenterOfMassAttr().Get())
    initial = case["initial_state"]
    x = UsdGeom.Points.Get(stage, case["particle_source"]).GetPointsAttr().Get()
    n = num_envs * len(x)

    def full(dtype, value, count=n):
        return ek.full(count, value, dtype=dtype, device=device)

    def array(values, dtype):
        return ek.array(values, dtype=dtype, device=device)

    points = MPMParticle_Data(
        array([tuple(p) for p in x] * num_envs, ek.vec3),
        full(ek.vec3, ek.vec3(*initial["velocity_m_s"])),
        full(ek.mat33, ek.mat33(*initial["affine_s_inv"])),
        full(ek.float32, initial["reference_volume_m3"] * initial["density_kg_m3"]),
        full(ek.float32, initial["reference_volume_m3"]),
        full(ek.int32, 1),
        n,
    )
    state = SolidMaterialStateView(
        full(ek.int32, initial["material_slot"]),
        full(ek.mat33, ek.mat33(*initial["elastic_F"])),
        full(ek.float32, initial["logJp"]),
    )
    m = case["material"]
    table = mpm.create_material_table(
        (SolidMaterialSpec(m["model_kind"], m["mu_pa"], m["lambda_pa"], m["wave_speed_bound_m_s"]),), device=device
    )
    g = case["grid"]
    grid = create_grid(tuple(g["cells"]), spacing=g["spacing_m"], origin=tuple(g["origin_m"]))
    bc = case["boundary"]
    walls = [UsdGeom.Mesh.Get(stage, case[key]) for key in ("static_mesh", "moving_mesh")]
    frames = [Gf.Matrix4d(1), body_world.GetInverse() * Gf.Matrix4d().SetTranslate(-com)]
    fields = [
        bake(wall, cache.GetLocalToWorldTransform(wall.GetPrim()) * frame, bc["sdf_voxel_m"], device)
        for wall, frame in zip(walls, frames, strict=True)
    ]
    assert bc["mode"] == "sticky"
    origin = body_world.ExtractTranslation()
    assert body_world.ExtractRotationQuat().GetReal() == 1.0  # Fixture starts with identity body rotation.
    slots = 2 * num_envs
    walls_view = MultiEnvRigidBoundaryView(
        array([0, 1] * num_envs, ek.int32),
        array([(0, 0, 0), tuple(origin + com)] * num_envs, ek.vec3),
        full(ek.vec4, ek.vec4(0, 0, 0, 1), slots),
        full(ek.vec3, ek.vec3(0), slots),
        full(ek.vec3, ek.vec3(0), slots),
        full(ek.float32, bc["friction"], slots),
        full(ek.int32, BOUNDARY_MODE_STICKY, slots),
        full(ek.float32, bc["thickness_m"], slots),
        full(ek.vec3, ek.vec3(0), slots),
        full(ek.vec3, ek.vec3(0), slots),
        num_envs,
        2,
    )
    params = SolidMPMParams(
        ek.vec3(*case["gravity_m_s2"]),
        case["max_substep_dt_s"],
        enable_reset=enable_reset,
        reorder_interval=reorder_interval,
        execution=execution,
    )
    with ExitStack() as resources:
        pool = sdf.pack_sdf_assets(fields, device=device)
        resources.callback(pool.release)
        sim = mpm.create_sim_data(
            points,
            grid,
            None,
            table,
            state,
            params,
            device=device,
            num_envs=num_envs,
            max_blocks_per_group=g["max_blocks_per_group"],
            boundary_pool=pool,
            rigid_boundary=walls_view,
        )
        resources.callback(mpm.release, sim)
        mpm.initialize(sim)
        yield sim, walls_view


def run(device, *, moving, capture):
    case = json.loads((FIXTURES / "press.json").read_text())
    stage = Usd.Stage.Open(str(FIXTURES / case["asset"]))
    body = stage.GetPrimAtPath(case["moving_body"])
    cache = UsdGeom.XformCache()
    body_world = cache.GetLocalToWorldTransform(body)
    origin = body_world.ExtractTranslation()
    com = Gf.Vec3d(UsdPhysics.MassAPI(body).GetCenterOfMassAttr().Get())
    motion = case["prescribed_motion"]
    omega = Gf.Vec3d(*motion["world_angular_velocity_rad_s"]) * int(moving)
    v = Gf.Vec3d(*motion["world_body_origin_velocity_m_s"]) * int(moving)
    probe_mesh = Gf.Vec3d(*motion["probe_mesh_local_m"])
    mesh_in_body = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(case["moving_mesh"])) * body_world.GetInverse()
    probe_body = mesh_in_body.Transform(probe_mesh)
    h = case["coupling_interval_s"]
    with open_press(case, stage, device) as (sim, walls_view):
        walls_view.body_ang_vel.assign([(0, 0, 0), tuple(omega)])
        checkpoints = []
        for tick in range(1, motion["intervals"] + 1):
            t = tick * h
            angle = omega.GetLength() * t
            axis = omega.GetNormalized() if moving else Gf.Vec3d(0, 1, 0)
            rotation = Gf.Rotation(axis, math.degrees(angle))
            arm = rotation.TransformDir(com)
            # The oracle writes the analytic wall end state once per interval, outside both native substeps.
            walls_view.body_pos.assign([(0, 0, 0), tuple(origin + v * t + arm)])
            walls_view.body_quat.assign([(0, 0, 0, 1), (*tuple(axis * math.sin(angle / 2)), math.cos(angle / 2))])
            walls_view.body_lin_vel.assign([(0, 0, 0), tuple(v + Gf.Cross(omega, arm))])
            mpm.step(sim, frame_dt=h)
            report = mpm.read_step_report(sim, env=0)
            assert report.status == 0 and report.completed_substeps == math.ceil(h / case["max_substep_dt_s"]), report
            if capture and tick in (1, motion["intervals"] // 2, motion["intervals"]):
                probe_arm = rotation.TransformDir(probe_body)
                checkpoints.append(
                    {
                        "tick": tick,
                        "time_s": report.sim_time,
                        "accepted_substeps": report.completed_substeps,
                        "wall_probe_world_m": tuple(origin + t * v + probe_arm),
                        "wall_probe_velocity_m_s": tuple(v + Gf.Cross(omega, probe_arm)),
                        "fields": {
                            name: getattr(sim.fields, name).values.to_numpy().tolist()
                            for name in ("positions", "velocities", "active", "affine", "elastic_F")
                        },
                    }
                )
        positions = sim.fields.positions.values.to_list()
        n = len(positions)
        assert all(math.isfinite(a) for p in positions for a in p)
        assert math.isclose(report.sim_time, motion["intervals"] * h, abs_tol=1e-7)
        return {
            "time_s": report.sim_time,
            "mean_z_m": math.fsum(p[2] for p in positions) / n,
            "particles": n,
        }, checkpoints


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, help="Write per-particle checkpoints for subsequent adapter comparisons")
    args = parser.parse_args()
    static, static_steps = run(args.device, moving=False, capture=args.output is not None)
    moving, moving_steps = run(args.device, moving=True, capture=args.output is not None)
    assert moving["mean_z_m"] < static["mean_z_m"], (static, moving)
    summary = {"device": args.device, "static": static, "moving": moving}
    if args.output is not None:
        args.output.write_text(
            json.dumps({"summary": summary, "static": static_steps, "moving": moving_steps}, allow_nan=False) + "\n"
        )
    print(json.dumps(summary, indent=2))
