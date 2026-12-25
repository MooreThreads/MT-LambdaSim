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

"""Real overlapping-ENV isolation gate. Enable with LAMBDASIM_TEST_MPM_CANDIDATE=1 in the MPM candidate environment."""

import json
import math
import os
from contextlib import ExitStack

import ektro as ek
import pytest
from ektro.tests.devices import get_devices
from pxr import Usd

from lambdasim.solvers.couplers.rigid_continuum import _write_boundary_motion

pytestmark = pytest.mark.skipif(
    os.environ.get("LAMBDASIM_TEST_MPM_CANDIDATE") != "1",
    reason="requires the ACE grouped MPM candidate (not yet in the production lock)",
)
PARTICLE_FIELDS = (
    "positions",
    "velocities",
    "active",
    "affine",
    "elastic_F",
    "logJp",
    "material_slot",
    "mass",
    "rest_volume",
)
WALL_FIELDS = ("body_asset_id", "body_pos", "body_quat", "body_lin_vel", "body_ang_vel")


class PressBatch:
    """Test harness for one rigid runtime and one native particle runtime, independent of their row count."""

    def __init__(self, stack, case, stage, device, driven, *, reorder_interval=0, use_graph=False):
        from press_direct import bind_press_motion, rigid_press
        from press_reference import open_press

        self.case = case
        self.device = device
        self.driven = driven
        self.rows = tuple(range(len(driven)))
        self.h = case["coupling_interval_s"]
        self.n = math.ceil(self.h / case["max_substep_dt_s"])
        self.scene, self.q, self.qd, col, com = stack.enter_context(
            rigid_press(case, device, driven=driven, use_graph=use_graph)
        )
        self.sim, self.walls = stack.enter_context(
            open_press(
                case,
                stage,
                device,
                num_envs=len(driven),
                enable_reset=True,
                reorder_interval=reorder_interval,
                execution="graph" if use_graph else "eager",
            )
        )
        self.rigid = self.scene.solver_for("physics", kind="rigid").ektro_data
        self.run_mask = ek.ones(len(driven), dtype=ek.int32, device=device)
        self.reset_mask = ek.zeros(len(driven), dtype=ek.int32, device=device)
        self.run_args = bind_press_motion(self.q, self.qd, col, com, self.walls, self.run_mask, device)
        self.reset_args = bind_press_motion(self.q, self.qd, col, com, self.walls, self.reset_mask, device)
        assert self.sim.boundary_pool.asset_count == 2 and self.sim.env_capacity == 27
        self.publish_walls(self.run_args)  # Publish episode-start twist as well as pose, without advancing time.

    def publish_walls(self, args):
        ek.launch(_write_boundary_motion, dim=(len(self.rows), self.walls.body_stride), args=args, device=self.device)

    def step(self, selected):
        from alphacore_ektro.solid_dynamics import mpm

        self.run_mask.assign([int(r in selected) for r in self.rows])
        self.scene.step(dt=self.h, env_ids=selected)
        self.publish_walls(self.run_args)
        mpm.step(self.sim, frame_dt=self.h, execution_mask=self.run_mask)
        reports = mpm.read_step_report(self.sim)
        if len(self.rows) == 1:  # ACE returns one report rather than a tuple for W=1.
            reports = (reports,)
        for r, report in zip(self.rows, reports, strict=True):
            assert (report.status, report.pool_overflow, report.completed_substeps) == (
                0,
                0,
                self.n * int(r in selected),
            )

    def reset(self, selected):
        from press_direct import reset_press
        from alphacore_ektro.solid_dynamics import mpm

        self.reset_mask.assign([int(r in selected) for r in self.rows])
        reset_press(self.scene, self.case, self.device, selected=selected, driven=self.driven)
        self.publish_walls(self.reset_args)
        mpm.reset(self.sim, env_mask=self.reset_mask)

    def storage_addresses(self):
        """Check that a local episode restart did not rebind canonical, atlas, wall or mask storage."""
        return (
            self.q.ptr,
            self.qd.ptr,
            self.sim.boundary_pool.sdf_atlas.ptr,
            self.run_mask.ptr,
            self.reset_mask.ptr,
            *(getattr(self.sim.fields, name).values.ptr for name in PARTICLE_FIELDS),
            *(getattr(self.walls, name).ptr for name in WALL_FIELDS),
        )

    def snapshot(self):
        # Host copies for the oracle only. Preserve row/slot order and float bits, independent of device backing.
        w = len(self.rows)
        result = {}
        for name in PARTICLE_FIELDS:
            array = getattr(self.sim.fields, name).values.to_numpy()
            result[name] = array.reshape(w, self.sim.env_capacity, *array.shape[1:]).copy()
        for name in WALL_FIELDS:
            array = getattr(self.walls, name).to_numpy()
            result[name] = array.reshape(w, self.walls.body_stride, *array.shape[1:]).copy()
        for name in ("qpos", "qvel", "qacc_warmstart", "time"):
            result[name] = getattr(self.rigid, name).to_numpy().copy()
        result.update(
            body_q=self.q.to_numpy().copy(),
            body_qd=self.qd.to_numpy().copy(),
            sim_time=self.sim.report.sim_time.to_numpy().copy(),
        )
        return result


def assert_unchanged(before, after, row):
    for name, old in before.items():
        assert old[row].tobytes() == after[name][row].tobytes(), (row, name)


def check_against_standalone(batch, singles, ages, max_error):
    actual = batch.snapshot()
    dx = batch.case["grid"]["spacing_m"]
    scales = {"positions": 1 / dx, "velocities": 1, "affine": dx, "elastic_F": 1}
    for row, single in enumerate(singles):
        expected = single.snapshot()
        for clock in ("time", "sim_time"):
            assert math.isclose(float(actual[clock][row]), ages[row] * batch.h, abs_tol=1e-7), (row, clock, ages)
        for name, values in actual.items():
            if name not in scales:
                assert values[row].tobytes() == expected[name][0].tobytes(), (row, ages, name)
                continue
            err = float(abs(values[row] - expected[name][0]).max())
            assert math.isfinite(err) and err * scales[name] < 2e-4, (row, ages, name, err)
            max_error[name] = max(max_error[name], err)
        assert int(actual["active"][row].sum()) == 27
    return actual


@pytest.mark.parametrize("device", get_devices())
def test_overlapping_press_pause_and_reset_against_independent_rows(device):
    # Import after the opt-in marker: the default lock intentionally has no grouped MPM runtime yet.
    from press_reference import FIXTURES

    case = json.loads((FIXTURES / "press.json").read_text())
    stage = Usd.Stage.Open(str(FIXTURES / case["asset"]))
    with ExitStack() as stack:
        batch = PressBatch(stack, case, stage, device, (True, False))
        singles = [PressBatch(stack, case, stage, device, (drive,)) for drive in batch.driven]
        ages = [0, 0]
        errors = dict.fromkeys(("positions", "velocities", "affine", "elastic_F"), 0.0)
        initial = check_against_standalone(batch, singles, ages, errors)
        addresses = batch.storage_addresses()
        assert initial["positions"][0].tobytes() == initial["positions"][1].tobytes()
        assert initial["body_q"][0].tobytes() == initial["body_q"][1].tobytes()
        assert initial["body_qd"][0].tobytes() != initial["body_qd"][1].tobytes()

        def advance(selected, ticks):
            for _ in range(ticks):
                batch.step(selected)
                for row in selected:  # Independent W=1 oracles only; the batch above executes exactly once.
                    singles[row].step((0,))
                    ages[row] += 1
            return check_against_standalone(batch, singles, ages, errors)

        both = (0, 1)
        loaded = advance(both, case["prescribed_motion"]["intervals"])
        diff_z = float(loaded["positions"][1, :, 2].mean() - loaded["positions"][0, :, 2].mean())
        assert diff_z > 2e-4 * case["grid"]["spacing_m"], "both worlds ignored the asymmetric wall drive"

        for reset_row in both:
            peer = 1 - reset_row
            before = batch.snapshot()
            first = advance((reset_row,), 1)
            assert_unchanged(before, first, peer)
            # Resume the peer and freeze the other row. The ensuing reset selects the opposite of the last run mask.
            paused = advance((peer,), 1)
            assert_unchanged(first, paused, reset_row)
            assert paused["affine"][reset_row].tobytes() != initial["affine"][reset_row].tobytes()
            batch.reset((reset_row,))
            singles[reset_row].reset((0,))  # No step, reset, or rebuild on the peer oracle.
            ages[reset_row] = 0
            restored = check_against_standalone(batch, singles, ages, errors)
            assert batch.storage_addresses() == addresses
            assert_unchanged(paused, restored, peer)
            assert_unchanged(initial, restored, reset_row)
            advance(both, 1)  # Exercise surviving history and the first interval of the restarted episode.
        print(f"{device} W=2: driven/undriven mean z gap={diff_z:.9g} m; max W=1 deviations: {errors}")
