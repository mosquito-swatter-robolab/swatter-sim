from swatter.sim.bedroom_demo import build_bedroom_scene, run_episode


def test_pillow_guard_brakes_before_seed_410042_reaches_protected_zone() -> None:
    model, _ = build_bedroom_scene(arm_count=4, pillow_layout="clearance")
    result = run_episode(410042, "robot", arm_count=4, pillow_layout="clearance", model=model,
                         physical_policy="feasible_arrival")
    assert result["arm_intrusion_events"] == result["inter_arm_contact_events"] == 0
    assert not result["joint_speed_violation"]
    assert not result["joint_acceleration_violation"]
    assert not result["face_speed_violation"]
