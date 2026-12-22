import math

import pytest
import render_throughput


@pytest.mark.integration
@pytest.mark.parametrize("active_cameras", [1, 2, 16])
def test_measure_returns_median_and_95th_percentile_in_milliseconds(active_cameras):
    result = render_throughput.measure(active_cameras, 320, 180, 12)
    assert type(result) is tuple
    median_ms, p95_ms = result
    assert type(median_ms) is float and type(p95_ms) is float
    assert math.isfinite(median_ms) and math.isfinite(p95_ms)
    assert 0.0 < median_ms <= p95_ms < 5000.0


@pytest.mark.integration
def test_sixteen_cameras_cost_more_than_one():
    one, _ = render_throughput.measure(1, 640, 360, 20)
    sixteen, _ = render_throughput.measure(16, 640, 360, 20)
    assert sixteen > 3.0 * one


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [(0, 320, 180, 10), (17, 320, 180, 10), (-1, 320, 180, 10), (2, 0, 180, 10), (2, 320, 0, 10), (2, 320, 180, 0)],
)
def test_measure_rejects_values_outside_its_range(arguments):
    with pytest.raises(ValueError):
        render_throughput.measure(*arguments)


@pytest.mark.unit
def test_importing_the_module_runs_no_measurement(capsys):
    import importlib

    importlib.reload(render_throughput)
    assert capsys.readouterr().out == ""
