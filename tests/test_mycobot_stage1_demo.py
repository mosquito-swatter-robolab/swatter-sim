import pytest

from swatter.eval.runner import paired_hits


@pytest.mark.integration
def test_default_mycobot_demo_intercepts_with_camera_tracking() -> None:
    from swatter.stage1_demo import DEFAULT_MODEL_PATH, run_demo

    outcome = run_demo(DEFAULT_MODEL_PATH, (0,), width_px=640, height_px=360)
    assert paired_hits(outcome.tracking, outcome.baseline) == ((True,), (False,))
    tracking, = outcome.tracking.results
    baseline, = outcome.baseline.results
    assert tracking.lock_tick is not None
    assert tracking.hit_tick is not None
    assert tracking.lock_tick < tracking.hit_tick
    assert baseline.lock_tick is not None
    assert outcome.tracking_render_calls >= 2
    assert outcome.baseline_render_calls >= 2
