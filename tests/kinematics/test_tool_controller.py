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

"""Exercise the gripper's drive binding and Cartesian tracking without a physics model."""

from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lambdasim import RigidEntity
from lambdasim.kinematics import GripperToolController, IKControlError, ToolPose


class RobotNames:
    link_paths = ("/robot/a/end", "/robot/b/end", "/robot/wrist")
    actuated_joint_paths = tuple(f"/robot/j{i}" for i in range(8)) + ("/other/j0",)


@pytest.mark.parametrize(
    "link,joints,error",
    [
        ("end", tuple(f"j{i}" for i in range(8)), "one binding"),
        ("wrist", tuple(f"j{i}" for i in range(8)), "one binding"),
        ("wrist", ("j1",) * 8, "distinct"),
        ("missing", tuple(f"j{i}" for i in range(8)), "one binding"),
    ],
)
def test_unique_named_joints(link, joints, error):
    with pytest.raises(ValueError, match=error):
        GripperToolController(RobotNames(), ik_solver=Mock(), link=link, joints=joints)


def test_track_with_injected_ik():
    robot = Mock(spec=RigidEntity)
    robot.link_paths = ("/wrist",)
    robot.actuated_joint_paths = tuple(f"/arm/j{i}" for i in range(9))
    robot.joint_paths = robot.actuated_joint_paths
    drive_row = np.arange(9.0)[None, :]
    robot.read.return_value.numpy.return_value = drive_row
    pose = ToolPose((0.2, 0.3, 0.4), Rotation.from_euler("y", 0.4))
    angles = np.linspace(-0.5, 0.5, 6)
    ik = Mock(spec=["solve"])
    ik.solve.return_value = angles, 0.001, 0.02
    hand = GripperToolController(robot, ik_solver=ik, link="wrist", joints=robot.joint_paths[:8], env_id=2)

    hand.track(pose, 0.015)
    (seed, position, rotation), _ = ik.solve.call_args
    np.testing.assert_array_equal(seed, drive_row[0, :6])
    assert position == pose.position
    np.testing.assert_allclose(rotation, pose.rotation.as_matrix())
    robot.read.assert_called_once_with("joint_target_pos", env_ids=(2,))
    (targets,), kwargs = robot.set_joint_targets.call_args
    assert kwargs == {"env_ids": (2,)}
    np.testing.assert_allclose(targets[0], [*angles, 0.015, -0.015, 8.0])

    ik.solve.return_value = angles, 0.002, 0.02
    with pytest.raises(IKControlError, match="wrist.*residuals"):
        hand.track(pose, 0.01)
    robot.set_joint_targets.assert_called_once()
    np.testing.assert_array_equal(drive_row[0], np.arange(9.0))
