import mujoco
import numpy as np

from swatter import constants

XML = "<mujoco><worldbody><body><freejoint/><geom size='0.01'/></body></worldbody></mujoco>"


def _roll(steps):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return data.qpos.copy()


def test_mujoco_same_run_is_bitwise_repeatable():
    assert np.array_equal(_roll(500), _roll(500))


def test_constants_match_plan():
    assert constants.TICK_S == 0.002
    assert constants.MAX_TICKS == 5000
    assert constants.LOCK_TIMEOUT_TICKS == 250
    assert constants.SWATTER_HALF_EXTENTS_M == (0.10, 0.125, 0.01)
