from pathlib import Path

import pytest

from swatter.eval.runner import paired_hits
from swatter.stage1_demo import run_demo


@pytest.mark.integration
def test_camera_demo_records_a_paired_interception() -> None:
    model = Path(__file__).resolve().parent / "fixtures/menagerie_ur5e/ur5e.xml"

    outcome = run_demo(model, (0,), width_px=640, height_px=360)
    assert paired_hits(outcome.tracking, outcome.baseline) == ((True,), (False,))
    tracking, = outcome.tracking.results
    baseline, = outcome.baseline.results
    assert tracking.lock_tick is not None
    assert tracking.hit_tick is not None
    assert tracking.lock_tick < tracking.hit_tick
    assert baseline.lock_tick is not None
    assert outcome.tracking_render_calls >= 2
    assert outcome.baseline_render_calls >= 2
