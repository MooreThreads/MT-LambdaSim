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

"""End-to-end Scene tests for MPMCuttingSolver (multi-env, slicing, tool toggle, partial reset)."""

from __future__ import annotations

import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import (
    BoxSampling,
    CuttingConfig,
    MPMCuttingSolver,
    MujocoEktroSolver,
    Scene,
    elastic_material,
)


def _gpu_devices() -> list[str]:
    return [d for d in get_devices() if d.startswith("musa:")]


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("execution", ["eager", "graph"])
def test_mpm_cutting_solver_scene_slice_toggle_and_partial_reset(device: str, execution: str) -> None:
    pitch = 0.00375
    nx, ny, nz = 12, 12, 8
    ref_lo = np.array([-0.0225, -0.0225, 0.0], dtype=np.float32)
    pts_cfg = BoxSampling(
        lower=tuple(ref_lo + 0.5 * pitch),
        upper=tuple(ref_lo + pitch * np.array([nx - 0.5, ny - 0.5, nz - 0.5]) - 1e-5),
        spacing=pitch,
        density=1100.0,
    )

    scene = Scene(num_envs=2, gravity=(0.0, 0.0, -9.81))
    board = scene.add_box(name="board", half_extents=(0.06, 0.06, 0.006), pos=(0.0, 0.0, -0.006), static=True)
    blade = scene.add_box(name="blade", half_extents=(0.0005, 0.032, 0.020), pos=(0.0, 0.0, 0.062), static=False)
    scene.add_solver(MujocoEktroSolver(use_graph=False))
    cut = scene.add_solver(
        MPMCuttingSolver(
            config=CuttingConfig(
                grid_spacing=2.0 * pitch,
                materials=(elastic_material(youngs_modulus=1.2e4, poissons_ratio=0.35, density=1100.0),),
                max_substep_dt=0.00025,
                max_cuts=2,
                max_active_codes=6,
                enable_reset=True,
                execution=execution,
            )
        )
    )
    cut.bind_boundary(board, mode=0, friction=0.35)
    h_blade = cut.bind_cutting_tool(blade, cut_index=0, cutting_energy=0.5, sharpness=0.9)
    block = scene.add_particles(name="block", source=pts_cfg, solver=cut)
    scene.finalize(device=device)
    try:
        init_pos = block.get_positions().numpy().reshape(2, -1, 3).copy()
        n_pts = init_pos.shape[1]
        assert n_pts == 11 * 11 * 7

        # Disable cutting in env 1 before stepping: env 1's blade falls and collides as a rigid box
        # without splitting side codes, while env 0 slices cleanly.
        cut.set_tool_cut_index(h_blade, -1, env_ids=(1,))
        qvel0 = blade.read("qvel").numpy().copy()
        qvel0[0, 2] = -0.10
        qvel0[1, 2] = -0.10
        blade.write("qvel", qvel0)
        scene.forward()

        for _ in range(30):
            scene.step(dt=1.0 / 60.0)
            qvel_now = blade.read("qvel").numpy().copy()
            qvel_now[:, 2] = -0.10
            blade.write("qvel", qvel_now)

        codes = block.read("side_code").numpy().reshape(2, n_pts)
        # Env 0 should have cleanly split particles into side 1 and side 2; env 1 had cut_index=-1
        assert (codes[0] == 1).sum() > 300
        assert (codes[0] == 2).sum() > 300
        assert (codes[1] == 0).sum() == n_pts

        # Disabling cutting on env 0 preserves committed side codes across further steps
        cut.set_tool_cut_index(h_blade, -1, env_ids=(0,))
        scene.step(dt=1.0 / 60.0)
        codes_after_disable = block.read("side_code").numpy().reshape(2, n_pts)
        np.testing.assert_array_equal(codes_after_disable[0], codes[0])

        # Selected step (env_ids=(0,)) leaves env 1 frozen
        pos_env1_frozen = block.get_positions().numpy().reshape(2, n_pts, 3)[1].copy()
        scene.step(dt=1.0 / 60.0, env_ids=(0,))
        np.testing.assert_array_equal(
            block.get_positions().numpy().reshape(2, n_pts, 3)[1],
            pos_env1_frozen,
        )

        # Reordered subset read (1, 0) must match swapped rows
        reordered = block.read("side_code", env_ids=(1, 0)).numpy().reshape(2, n_pts)
        np.testing.assert_array_equal(reordered[0], codes_after_disable[1])
        np.testing.assert_array_equal(reordered[1], codes_after_disable[0])

        # Partial reset of env 0 clears env 0 side codes & restores positions without disturbing env 1
        pos_env1_before_reset = block.get_positions().numpy().reshape(2, n_pts, 3)[1].copy()
        scene.reset(env_ids=(0,))
        codes_after_reset = block.read("side_code").numpy().reshape(2, n_pts)
        pos_after_reset = block.get_positions().numpy().reshape(2, n_pts, 3)
        np.testing.assert_array_equal(codes_after_reset[0], np.zeros(n_pts, dtype=np.int32))
        np.testing.assert_allclose(pos_after_reset[0], init_pos[0], atol=1e-6)
        np.testing.assert_allclose(pos_after_reset[1], pos_env1_before_reset, atol=1e-6)
    finally:
        scene.close()
