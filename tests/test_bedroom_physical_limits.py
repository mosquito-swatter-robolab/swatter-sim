import numpy as np

from swatter.sim.bedroom_demo import run_episode


def test_physical_trial_declares_and_audits_measured_limits() -> None:
    result = run_episode(420003, "robot", max_ticks=30, physical_policy="capped_chase")
    assert result["physical_parameters"]
    assert np.asarray(result["max_joint_speed_rad_s"]).size == 12
    assert np.asarray(result["max_joint_acceleration_rad_s2"]).size == 12
    assert result["max_face_speed_m_s"] >= 0.0
    assert not result["valid_arm_capture"] or not any(
        result[key]
        for key in ("joint_speed_violation", "joint_acceleration_violation", "face_speed_violation", "arm_intrusion")
    )


def test_delayed_observation_cannot_move_the_arm_before_delivery() -> None:
    args = {"max_ticks": 4, "physical_policy": "capped_chase", "include_trace": True}
    robot = run_episode(420003, "robot", physical_sensor_delay_s=0.05, **args)
    assert all(frame["arm_command_xyz_m"] is None for frame in robot["trace"])
