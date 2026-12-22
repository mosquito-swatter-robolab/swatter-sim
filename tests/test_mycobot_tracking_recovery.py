import mujoco

from swatter.stage1_demo import DEFAULT_MODEL_PATH, run_demo


def test_handle_points_down_from_the_head_in_the_home_pose() -> None:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    grip_height = data.geom("swatter_grip").xpos[2]
    head_height = data.site("demo_swatter_site").xpos[2]
    assert grip_height < head_height


def test_tracking_recovers_a_previously_missed_maneuver() -> None:
    outcome = run_demo(DEFAULT_MODEL_PATH, (2, 3, 5), width_px=640, height_px=360)

    assert all(result.lock_tick is not None for result in outcome.tracking.results)
    assert outcome.tracking.hits >= 1
    assert outcome.baseline.hits == 0
