import numpy as np

from swatter.sim.bedroom_demo import build_bedroom_scene, run_episode


def test_approach_arrival_uses_clearance_scene_and_existing_sensor_delay() -> None:
    model, _ = build_bedroom_scene(arm_count=4, pillow_layout="clearance")
    result = run_episode(424005, "robot", arm_count=4, pillow_layout="clearance", model=model,
                         physical_policy="approach_arrival", max_ticks=4, include_trace=True)
    assert result["physical_policy"] == "approach_arrival"
    assert result["physical_parameters"]["sensor_extra_delay_s"] == 0.05
    assert result["physical_parameters"]["assumed_joint_acceleration_limit_deg_s2"] == 360.0
    assert result["arm_intrusion_events"] == result["inter_arm_contact_events"] == 0
    assert all(frame["arm_command_xyz_m"] is None for frame in result["trace"])


def test_staged_west_layout_repositions_only_the_left_robot() -> None:
    _, original = build_bedroom_scene(arm_count=4, pillow_layout="clearance")
    model, staged = build_bedroom_scene(arm_count=4, pillow_layout="clearance", west_layout="staged")
    assert model.nu == 24
    assert not np.allclose(staged.body("left_base").xpos, original.body("left_base").xpos)
    for arm in ("right", "pillow", "overhead"):
        np.testing.assert_array_equal(staged.body(f"{arm}_base").xpos, original.body(f"{arm}_base").xpos)


def test_staged_west_approach_rollout_avoids_self_contact_and_motion_limit_spikes() -> None:
    result = run_episode(410030, "robot", arm_count=4, pillow_layout="clearance", west_layout="staged",
                         physical_policy="approach_arrival")

    assert result["arm_self_contact_events"] == 0
    assert result["arm_self_contact_ticks"] == 0
    assert result["joint_speed_violation"] is False
    assert result["joint_acceleration_violation"] is False
