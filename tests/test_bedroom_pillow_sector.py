import numpy as np

from swatter.sim.bedroom_demo import PROTECTED_CENTER_XYZ_M, PROTECTED_HALF_SIZE_M, build_bedroom_scene, run_episode


def test_revised_pillow_base_moves_without_relocating_other_arms() -> None:
    _, baseline = build_bedroom_scene(arm_count=4)
    model, revised = build_bedroom_scene(arm_count=4, pillow_layout="revised")
    assert model.nu == 24
    assert not np.allclose(baseline.body("pillow_base").xpos, revised.body("pillow_base").xpos)
    for prefix in ("left_", "right_", "overhead_"):
        np.testing.assert_array_equal(baseline.body(f"{prefix}base").xpos, revised.body(f"{prefix}base").xpos)
    face = revised.site("pillow_racket_face_site").xpos
    assert face[1] < PROTECTED_CENTER_XYZ_M[1] - PROTECTED_HALF_SIZE_M[1]


def test_revised_scene_starts_clear_with_the_same_sensor_delay() -> None:
    result = run_episode(422002, "robot", arm_count=4, pillow_layout="revised",
                         physical_policy="feasible_arrival", max_ticks=4, include_trace=True)
    assert result["inter_arm_contact_events"] == result["arm_intrusion_events"] == 0
    assert all(frame["arm_command_xyz_m"] is None for frame in result["trace"])
