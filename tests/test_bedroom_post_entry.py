from swatter.sim.bedroom_demo import build_bedroom_scene, run_episode


def test_entry_still_ends_the_default_episode() -> None:
    result = run_episode(410007, "robot", arm_count=4, pillow_layout="clearance", physical_policy="feasible_arrival")
    assert result["outcome"] == "protected_entry"
    assert result["ticks"] == 195


def test_clearance_episode_can_continue_after_frozen_entry() -> None:
    model, _ = build_bedroom_scene(arm_count=4, pillow_layout="clearance")
    result = run_episode(410007, "robot", arm_count=4, pillow_layout="clearance", physical_policy="feasible_arrival",
                         model=model, include_trace=True, continue_after_entry=True)
    assert result["entered"]
    assert result["first_protected_entry_tick"] == 195
    assert 195 < result["ticks"] <= 500
    assert bool(result["post_entry_capture"]) == bool(result["arm_capture"])
    assert result["arm_intrusion_events"] == result["inter_arm_contact_events"] == 0
