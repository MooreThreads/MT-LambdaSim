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

"""Keep integrator scratch ownership consistent across graph rebuilds."""

from dataclasses import replace

import ektro as ek
import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import MujocoBuildConfig, Scene, SolverMuJoCo
from lambdasim.assets.rigid.description import Actuator


def _drive(desc):
    joint = replace(desc.joints[0], joint_type="hinge", axis=(0.0, 0.0, 1.0), initial_position=(0.25,))
    drive = Actuator("/motor", joint.path, "position", stiffness=10.0, damping=1.0, target_position=(0.8,))
    initial = replace(desc.initial_state, joint_positions=((joint.path, (0.25,)),))
    return replace(desc, joints=(joint,), actuators=(drive,), initial_state=initial)


def _graph_devices():
    return [d for d in get_devices() if ek.graph_capabilities(d).capture_replay]


def _scene(integrator, device):
    scene = Scene(num_envs=2)
    entity = scene.add_box("driven", half_extents=(0.04, 0.02, 0.03), pos=(0, 0, 0.5))
    solver = scene.add_solver(
        SolverMuJoCo(
            configure_dynamics=_drive,
            build_config=MujocoBuildConfig(nconmax=8, njmax=32),
            physics_options={"integrator": integrator},
            use_graph=True,
        )
    )
    scene.finalize(device=device)
    return scene, entity, solver


@pytest.mark.parametrize("integrator", ["implicitfast", "implicit", "euler"])
@pytest.mark.parametrize("device", _graph_devices())
def test_rebuilding_graph_preserves_joint_motion_and_other_scene(integrator, device):
    reference, reference_body, reference_solver = _scene(integrator, device)
    rebuilt, rebuilt_body, rebuilt_solver = _scene(integrator, device)
    try:
        reference_graph = reference_solver.runtime.step_graph
        for _ in range(3):
            reference.step(dt=0.005)
            rebuilt_solver.invalidate_graph()
            rebuilt.step(dt=0.005)
            assert reference_solver.runtime.step_graph is reference_graph
            np.testing.assert_allclose(rebuilt_body.get_qpos().numpy(), reference_body.get_qpos().numpy(), atol=1e-6)
            np.testing.assert_allclose(rebuilt_body.get_qvel().numpy(), reference_body.get_qvel().numpy(), atol=1e-6)
        assert np.all(rebuilt_body.get_qpos().numpy() > 0.25)
    finally:
        rebuilt.close()
        reference.close()
