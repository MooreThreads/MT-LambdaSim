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

"""Candidate-only capture experiment, not a public Scene scheduler or throughput benchmark."""

import json
import math
import os
from contextlib import ExitStack

import ektro as ek
import pytest
from ektro.tests.devices import get_devices
from pxr import Usd


@pytest.mark.skipif(os.environ.get("LAMBDASIM_TEST_MPM_CANDIDATE") != "1", reason="requires grouped MPM candidate")
@pytest.mark.parametrize("device", [d for d in get_devices() if d != "cpu"])
@pytest.mark.parametrize("with_reset", [False, True], ids=["continuous", "reset"])
def test_two_phase_coupled_replay(device, with_reset):
    from press_reference import FIXTURES
    from alphacore_ektro.solid_dynamics.mpm import grouped, reorder
    from test_press_isolation import PressBatch

    case = json.loads((FIXTURES / "press.json").read_text())
    stage = Usd.Stage.Open(str(FIXTURES / case["asset"]))
    with ExitStack() as stack:
        ref, batch = [PressBatch(stack, case, stage, device, (True, False), reorder_interval=4) for _ in range(2)]
        # Initialization/warmup is the first actual interval, not a hidden extra step.
        for b in (ref, batch):
            b.step((0, 1))
            assert all(math.isclose(t, b.h, abs_tol=1e-10) for t in b.rigid.time.to_list())
            assert all(math.isclose(t, b.h, abs_tol=1e-10) for t in b.sim.report.sim_time.to_list())
        start = batch.snapshot()
        solver = batch.scene.solver_for("physics", kind="rigid")
        solver._ensure_frozen_buffers()
        rt = solver.runtime
        assert solver.substep_count == 1 and not rt.selection.actuator_paths and rt.body_target_pose is None
        plans = []
        for sorted_step in (False, True):
            with ek.ScopedCapture(device=device, force_module_load=False) as capture:
                for name in ("time", "qpos", "qvel", "qacc_warmstart", "qacc"):
                    ek.copy(getattr(rt, "frozen_" + name), getattr(batch.rigid, name))
                solver._step_with_control_limits()
                solver._restore_inactive_state()
                solver._run_kinematics_and_writeback_kernels()
                batch.publish_walls(batch.run_args)
                grouped._publish_inputs(batch.sim, batch.h, batch.h / batch.n, batch.run_mask)
                grouped._frame(batch.sim, batch.n)
                if sorted_step:
                    reorder.apply(batch.sim)
            plans.append(capture.graph)
            stack.callback(capture.graph.close)
        stack.callback(ek.synchronize, device)
        for name, value in batch.snapshot().items():
            assert value.tobytes() == start[name].tobytes(), ("capture changed state", name)
        addresses = batch.storage_addresses()
        identity = batch.sim.orig_id.to_list()
        mismatches = []
        for tick, rows in enumerate(((0,), (1,), (0, 1), (0,), (1,), (0, 1), (0, 1), (1,)), 2):
            if tick == 6 and with_reset:
                for b in (ref, batch):
                    b.reset((0,))
                assert batch.rigid.qacc_warmstart.to_list() == ref.rigid.qacc_warmstart.to_list()
            frozen = batch.snapshot()
            ref.step(rows)
            mask = [row in rows for row in batch.rows]
            rt.active_mask.assign(mask)
            batch.run_mask.assign([int(v) for v in mask])
            ek.capture_launch(plans[int(tick % 4 == 0)])
            assert batch.sim.report.status.to_list() == [0, 0]
            assert batch.sim.report.completed_substeps.to_list() == [int(v) * batch.n for v in mask]
            ids = batch.sim.orig_id.to_list()
            assert ids == ref.sim.orig_id.to_list()
            if tick == 4:
                assert ids != identity, "reorder did not move any particle"
            a, r = batch.snapshot(), ref.snapshot()
            for key in a:
                for paused in set(batch.rows).difference(rows):
                    assert a[key][paused].tobytes() == frozen[key][paused].tobytes(), (tick, paused, key)
                scale = {
                    "positions": 1 / case["grid"]["spacing_m"],
                    "affine": case["grid"]["spacing_m"],
                    "elastic_F": 1,
                    "velocities": 1,
                }.get(key)
                if scale is None:
                    if a[key].tobytes() != r[key].tobytes():
                        for row in batch.rows:
                            if a[key][row].tobytes() != r[key][row].tobytes():
                                mismatches.append((tick, row, key, float(abs(a[key][row] - r[key][row]).max())))
                else:
                    assert float(abs(a[key] - r[key]).max()) * scale < 2e-4, (tick, key)
            assert batch.storage_addresses() == addresses
        assert not mismatches, f"non-particle state differed from eager replay: {mismatches}"
