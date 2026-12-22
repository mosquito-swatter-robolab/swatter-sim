from swatter.stage1_demo import DEFAULT_MODEL_PATH, run_demo


def test_mycobot_intercepts_seed_two_without_changing_scoring() -> None:
    outcome = run_demo(DEFAULT_MODEL_PATH, (2,))
    tracked, = outcome.tracking.results
    baseline, = outcome.baseline.results
    assert tracked.lock_tick is not None
    assert tracked.hit_tick is not None
    assert tracked.hit_tick > tracked.lock_tick
    assert baseline.lock_tick is not None
    assert not baseline.hit
