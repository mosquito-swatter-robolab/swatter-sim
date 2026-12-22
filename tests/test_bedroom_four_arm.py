from swatter.sim.bedroom_demo import build_bedroom_scene, run_episode


def test_sector_layout_has_four_independent_ur10e_arms() -> None:
    model, _ = build_bedroom_scene(arm_count=4)
    assert model.nu == model.nv == 24
    assert len(set(model.actuator_trnid[:, 0])) == 24


def test_four_arm_trial_audits_every_arm_before_first_observation() -> None:
    result = run_episode(420004, "robot", arm_count=4, physical_policy="feasible_arrival", max_ticks=4, include_trace=True)
    assert len(result["max_joint_speed_rad_s"]) == 24
    assert len(result["max_joint_acceleration_rad_s2"]) == 24
    assert not result["arm_intrusion"]
    assert result["inter_arm_contact_events"] == 0
    assert all(len(frame["racket_face_centers_xyz_m"]) == 4 for frame in result["trace"])
    assert all(frame["arm_command_xyz_m"] is None for frame in result["trace"])
