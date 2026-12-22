from unittest.mock import patch

import numpy as np

from swatter.contracts import TargetEstimate
from swatter.sim.camera_demo import CameraWorld, _CameraAim
from swatter.stage1_demo import DEFAULT_MODEL_PATH


def test_detected_turn_keeps_a_revalidated_joint_goal() -> None:
    world = CameraWorld(str(DEFAULT_MODEL_PATH), 640, 360)
    try:
        world.reset(42)
        pose = world.arm_reset()
        aim = _CameraAim(world)
        position = (0.20, 0.14, 0.52)
        prior = TargetEstimate(40, position, (0.0, -0.5, 0.0), ())
        rotated = TargetEstimate(50, position, (0.32, -0.38, 0.0), ())
        prior_goal = world.data.qpos[:6].copy() + 0.25
        with (
            patch.object(world, "_adaptive_aim", return_value=None),
            patch.object(world, "_existing_aim_valid", create=True, return_value=True) as validate,
        ):
            aim.aim(prior, pose)
            world._last_q = prior_goal.copy()
            command = aim.aim(rotated, pose)
        validate.assert_called_once_with(rotated)
        assert command is None
        np.testing.assert_array_equal(world._last_q, prior_goal)
    finally:
        world.close()
