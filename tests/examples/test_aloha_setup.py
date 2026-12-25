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

"""Exercise scene declaration, calibrated contacts, IK initialization and target-only tracking."""

from dataclasses import replace

import numpy as np
import pytest
from ektro.tests.devices import get_devices
from scipy.spatial.transform import Rotation

from examples._common.aloha import AlohaTabletop
from lambdasim import Scene
from lambdasim.kinematics import IKControlError, ToolPose


@pytest.mark.parametrize("device", get_devices())
def test_tabletop_and_target_only_tracking(device):
    calibrated = []

    def extend(desc):
        calibrated.extend(j.armature for j in desc.joints if j.path.endswith("/fl_joint1"))
        return replace(desc)

    with Scene(num_envs=2) as scene:
        rig = AlohaTabletop.declare(
            scene,
            table={"length": 0.82},
            substeps=2,
            finger_gains=(500, 55),
            configure_dynamics=extend,
            use_graph=False,
        )
        assert rig.solver.mujoco_model is None
        assert tuple(scene.entities) == (rig.robot, rig.table)
        scene.add_box("tool", half_extents=(0.01, 0.01, 0.01), pos=(0.55, 0.335, 0.85))
        scene.finalize(device=device)
        model = rig.solver.mujoco_model
        assert calibrated and calibrated[0] == (0.03,)
        assert rig.solver.substep_count == 2
        assert model.opt.impratio == pytest.approx(1000)
        assert model.geom_friction[0] == pytest.approx((2, 0.04, 0.0001))
        assert model.geom_condim[0] == 6
        assert model.body("tool").mass[0] == pytest.approx(1000 * 0.02**3)
        hand = rig.bind_gripper(arm="left", env_id=1)
        right = rig.bind_gripper(arm="right", env_id=1)
        assert hand.link_path.endswith("/fl_link6") and right.link_path.endswith("/fr_link6")
        assert tuple(p.rsplit("/", 1)[-1] for p in hand.joint_paths) == tuple(f"fl_joint{i}" for i in range(1, 9))
        cols = [rig.robot.actuated_joint_paths.index(p) for p in hand.joint_paths]
        right_cols = [rig.robot.actuated_joint_paths.index(p) for p in right.joint_paths]
        qcols = [rig.robot.joint_paths.index(p) for p in hand.joint_paths]
        for joint, gains in (
            (hand.joint_paths[0], (1000, 100)),
            (hand.joint_paths[6], (500, 55)),
            (right.joint_paths[7], (500, 55)),
        ):
            (drive_id,) = np.flatnonzero(model.actuator_trnid[:, 0] == model.joint(joint).id)
            actuator = model.actuator(drive_id)
            assert actuator.gainprm[0] == pytest.approx(gains[0])
            assert actuator.biasprm[2] == pytest.approx(-gains[1])
        start = ToolPose((0.55, 0.335, 0.8923), Rotation.identity())
        state = hand.initial_state(start, 0.032)
        assert set(state) == {rig.robot.path}
        scene.reset(env_ids=(1,), initial=state)
        qpos = rig.robot.get_qpos().numpy().copy()
        targets = rig.robot.read("joint_target_pos").numpy().copy()
        np.testing.assert_array_equal(qpos[1, qcols], targets[1, cols])
        hand.track(ToolPose((0.55, 0.335, 0.895), Rotation.identity()), 0.018)
        changed = rig.robot.read("joint_target_pos").numpy().copy()
        np.testing.assert_array_equal(rig.robot.get_qpos().numpy(), qpos)
        np.testing.assert_array_equal(changed[0], targets[0])
        np.testing.assert_array_equal(changed[1, right_cols], targets[1, right_cols])
        assert changed[1, cols[-2:]] == pytest.approx((0.018, -0.018))
        with pytest.raises(IKControlError, match="residual"):
            hand.track(ToolPose((100, 100, 100), Rotation.identity()), 0.02)
        np.testing.assert_array_equal(rig.robot.read("joint_target_pos").numpy(), changed)
        hand.set_aperture(0.005)
        changed[1, cols[-2:]] = (0.005, -0.005)
        np.testing.assert_array_equal(rig.robot.read("joint_target_pos").numpy(), changed)
        np.testing.assert_array_equal(rig.robot.get_qpos().numpy(), qpos)
        with pytest.raises(ValueError, match="arm"):
            rig.bind_gripper(arm="middle")
