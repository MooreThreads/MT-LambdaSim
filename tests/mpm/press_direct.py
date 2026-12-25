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

"""One-ENV F0: compare device-coupled MPM with native MPM replaying recorded MuJoCo motion.

Run in the isolated MPM candidate environment: python tests/mpm/press_direct.py --device vulkan:0
The CPU reads below are reference/diagnostic checkpoints, not part of a production or captured step.
"""

import argparse
import json
import math
from contextlib import contextmanager

import ektro as ek
from press_reference import FIXTURES, open_press
from press_reference import run as prescribed_press
from pxr import Gf, Usd
from alphacore_ektro.solid_dynamics import mpm

from lambdasim import MujocoEktroSolver, Scene
from lambdasim.solvers.couplers.rigid_continuum import _write_boundary_motion


def reset_press(scene, case, device, *, selected, driven):
    """Restore only the named rigid rows, including each free joint's episode-start velocity."""
    motion = case["prescribed_motion"]
    # Only the driven rows receive an impulse. At the authored identity pose, body and world axes coincide.
    twist = [*motion["world_body_origin_velocity_m_s"], *motion["world_angular_velocity_rad_s"]]
    velocities = ek.array([twist if driven[row] else [0.0] * 6 for row in selected], dtype=ek.float32, device=device)
    scene.reset(env_ids=selected, initial={"press": {"qvel": velocities}})


@contextmanager
def rigid_press(case, device, *, driven=(True,), use_graph=False):
    scene = Scene(num_envs=len(driven), gravity=tuple(case["gravity_m_s2"]))
    press = scene.add_rigid(FIXTURES / case["asset"], name="press")
    scene.add_solver(MujocoEktroSolver(use_graph=use_graph))
    desc = scene.compile_rigid().description
    owner = {b.path: b for b in desc.bodies}[case["moving_body"]]
    assert owner.center_of_mass is not None
    geoms = {g.path: g for g in desc.geoms}
    assert geoms[case["moving_mesh"]].body_path == owner.path and geoms[case["static_mesh"]].body_path is None
    scene.finalize(device=device)
    try:
        reset_press(scene, case, device, selected=tuple(range(len(driven))), driven=driven)
        data = scene.sim_data
        pose, twist = (data.binding(press.path, field) for field in ("body_q", "body_qd"))
        assert pose.offsets == twist.offsets and pose.owner == twist.owner
        column = pose.offsets[press.link_paths.index(owner.path)]
        yield scene, data.storage(pose), data.storage(twist), column, owner.center_of_mass
    finally:
        scene.close()


def bind_press_motion(q, qd, col, com, walls, mask, device):
    """Bind the fixture's static base and one moving platen per row, once at initialization."""
    rows = walls.num_envs
    assert walls.body_stride == 2 and rows == q.shape[0] == qd.shape[0]
    sources = ek.array(tuple(range(rows)), dtype=ek.int32, device=device)
    columns = ek.array([-1, col] * rows, dtype=ek.int32, device=device)
    offsets = ek.array([(0, 0, 0), com] * rows, dtype=ek.vec3, device=device)
    return [
        q,
        qd,
        sources,
        columns,
        offsets,
        walls.body_asset_id,
        mask,
        walls.body_stride,
        walls.body_pos,
        walls.body_quat,
        walls.body_lin_vel,
        walls.body_ang_vel,
    ]


def host_endpoint(q, qd, com):
    """Independent double-precision position/twist at the SDF origin, from the recorded body origin."""
    arm = Gf.Quatd(q[6], Gf.Vec3d(*q[3:6])).Transform(Gf.Vec3d(*com))
    omega = Gf.Vec3d(*qd[3:])
    return tuple(Gf.Vec3d(*q[:3]) + arm), tuple(q[3:]), tuple(Gf.Vec3d(*qd[:3]) + Gf.Cross(omega, arm)), tuple(omega)


def sample_fields(sim):
    return {
        k: getattr(sim.fields, k).values.to_numpy().copy()
        for k in ("positions", "velocities", "active", "affine", "elastic_F")
    }


def run(device):
    case = json.loads((FIXTURES / "press.json").read_text())
    stage = Usd.Stage.Open(str(FIXTURES / case["asset"]))
    h = case["coupling_interval_s"]
    ticks = case["prescribed_motion"]["intervals"]
    checkpoints = {1, ticks // 2, ticks}
    n = math.ceil(h / case["max_substep_dt_s"])

    # Independent rigid-only run; keep the raw body state, not the result of the coupler under test.
    trajectory = []
    with rigid_press(case, device) as (scene, q, qd, col, com):
        for _ in range(ticks):
            scene.step(dt=h)
            trajectory.append((q.to_list()[0][col], qd.to_list()[0][col]))
    assert trajectory[-1][0][2] < trajectory[0][0][2] and abs(trajectory[-1][0][4]) > 0.01

    expected = {}
    with open_press(case, stage, device) as (sim, walls):
        destinations = (walls.body_pos, walls.body_quat, walls.body_lin_vel, walls.body_ang_vel)
        for tick, (pose, twist) in enumerate(trajectory, 1):
            endpoint = host_endpoint(pose, twist, com)
            for array, static, end in zip(
                destinations, ((0, 0, 0), (0, 0, 0, 1), (0, 0, 0), (0, 0, 0)), endpoint, strict=True
            ):
                array.assign([static, end])
            mpm.step(sim, frame_dt=h)
            report = mpm.read_step_report(sim, env=0)
            assert report.status == 0 and report.completed_substeps == n, (tick, report)
            if tick in checkpoints:
                expected[tick] = sample_fields(sim)

    errors = {"positions": 0.0, "velocities": 0.0, "affine": 0.0, "elastic_F": 0.0}
    with rigid_press(case, device) as (scene, q, qd, col, com), open_press(case, stage, device) as (sim, walls):
        outputs = (walls.body_pos, walls.body_quat, walls.body_lin_vel, walls.body_ang_vel)
        args = bind_press_motion(q, qd, col, com, walls, ek.ones(1, dtype=ek.int32, device=device), device)
        for tick in range(1, ticks + 1):
            # The real handoff: one rigid integration, one device gather, one native MPM frame, same default stream.
            scene.step(dt=h)
            ek.launch(_write_boundary_motion, dim=(1, 2), args=args, device=device)
            mpm.step(sim, frame_dt=h)
            report = mpm.read_step_report(sim, env=0)
            assert report.status == 0 and report.completed_substeps == n, (tick, report)
            if tick not in checkpoints:
                continue
            pose, twist = trajectory[tick - 1]
            assert (q.to_list()[0][col], qd.to_list()[0][col]) == (pose, twist), (
                "particle path changed rigid trajectory"
            )
            for array, end in zip(outputs, host_endpoint(pose, twist, com), strict=True):
                assert max(abs(a - b) for a, b in zip(array.to_list()[1], end, strict=True)) < 1e-6
            actual = sample_fields(sim)
            assert (actual["active"] == expected[tick]["active"]).all() and actual["active"].sum() == 27
            for name, previous_max in errors.items():
                err = float(abs(actual[name] - expected[tick][name]).max())
                assert math.isfinite(err), (tick, name)
                errors[name] = max(previous_max, err)
        assert math.isclose(report.sim_time, ticks * h, abs_tol=1e-7)
    dx = case["grid"]["spacing_m"]
    assert max(errors["positions"] / dx, errors["velocities"], errors["affine"] * dx, errors["elastic_F"]) < 2e-4, (
        errors
    )
    # Matching two runs with an ignored wall is not evidence of coupling. Keep gravity and bake unchanged.
    static, _ = prescribed_press(device, moving=False, capture=False)
    final_z = math.fsum(actual["positions"][:, 2]) / len(actual["positions"])
    assert static["mean_z_m"] - final_z > 2e-4 * dx, (static, final_z)
    return {
        "device": device,
        "intervals": ticks,
        "accepted_substeps_per_interval": n,
        "max_abs_errors": errors,
        "moving_mean_z_m": final_z,
        "static_mean_z_m": static["mean_z_m"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    print(json.dumps(run(parser.parse_args().device), indent=2))
