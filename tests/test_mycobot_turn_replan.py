from unittest.mock import patch

import numpy as np

from swatter.contracts import TargetEstimate
from swatter.sim.camera_demo import CameraWorld, _CameraAim
from swatter.stage1_demo import DEFAULT_MODEL_PATH


def test_detected_turn_replans_and_releases_an_unreachable_previous_command() -> None:
    world = CameraWorld(str(DEFAULT_MODEL_PATH), 640, 360)
    try:
        world.reset(42)
        pose = world.arm_reset()
        aim = _CameraAim(world)
        position = (0.20, 0.14, 0.52)
        prior = TargetEstimate(40, position, (0.0, -0.5, 0.0), ())
        rotated = TargetEstimate(50, position, (0.32, -0.38, 0.0), ())
        with patch.object(world, "_adaptive_aim", return_value=None) as planner:
            aim.aim(prior, pose)
            world._last_q = world.data.qpos[:6].copy() + 0.25
            aim.aim(rotated, pose)
        assert planner.call_count == 2
        np.testing.assert_allclose(world._last_q, world.data.qpos[:6])
    finally:
        world.close()
