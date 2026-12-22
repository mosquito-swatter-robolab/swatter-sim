import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from swatter.eval.stats import paired_bootstrap_diff, wilson_interval

MIXED_A = (True, True, False, True, False)
MIXED_B = (False, False, True, True, False)


@pytest.mark.unit
def test_wilson_matches_hand_calculation():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)


@pytest.mark.unit
def test_wilson_zero_successes():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=1e-4)


@pytest.mark.unit
def test_wilson_all_successes():
    lo, hi = wilson_interval(10, 10)
    assert lo == pytest.approx(0.7224598312333834, abs=1e-12)
    assert hi == 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "successes, trials, expected",
    [
        (2, 7, (0.15055038261413344, 0.47444961738586656)),
        (1, 3, (0.13564322306091547, 0.61435677693908453)),
    ],
)
def test_wilson_matches_score_roots_at_nondefault_z(successes, trials, expected):
    assert wilson_interval(successes, trials, z=1.0) == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.unit
def test_wilson_rejects_empty_and_invalid():
    for k, n in ((0, 0), (5, 3), (-1, 10)):
        with pytest.raises(ValueError):
            wilson_interval(k, n)


@pytest.mark.unit
def test_wilson_rejects_negative_trials():
    with pytest.raises(ValueError):
        wilson_interval(0, -1)


@pytest.mark.unit
@pytest.mark.parametrize("z", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_wilson_rejects_nonpositive_or_nonfinite_z(z):
    with pytest.raises(ValueError):
        wilson_interval(2, 7, z=z)


@pytest.mark.unit
def test_wilson_returns_a_tuple_of_python_floats():
    for k in (0, 2, 7):
        interval = wilson_interval(k, 7)
        assert type(interval) is tuple
        assert len(interval) == 2
        assert all(type(bound) is float for bound in interval)


@pytest.mark.property
@given(trials=st.integers(min_value=1, max_value=10_000), data=st.data())
def test_wilson_contains_the_observed_proportion(trials, data):
    successes = data.draw(st.integers(min_value=0, max_value=trials))
    lo, hi = wilson_interval(successes, trials)
    assert 0 <= lo <= successes / trials <= hi <= 1


@pytest.mark.unit
def test_bootstrap_identical_series_is_exactly_zero():
    a = [True, False] * 50
    assert paired_bootstrap_diff(a, a, 2000, seed=1) == (0.0, 0.0, 0.0)


@pytest.mark.unit
def test_bootstrap_detects_clear_difference():
    mean, lo, hi = paired_bootstrap_diff([True] * 100, [False] * 100, 2000, seed=1)
    assert (mean, lo, hi) == (1.0, 1.0, 1.0)


@pytest.mark.unit
def test_bootstrap_is_seed_deterministic_and_length_checked():
    a, b = [True, False, True, True], [False, False, True, False]
    assert paired_bootstrap_diff(a, b, 500, seed=7) == paired_bootstrap_diff(a, b, 500, seed=7)
    with pytest.raises(ValueError):
        paired_bootstrap_diff(a, b[:-1], 500, seed=7)


@pytest.mark.unit
@pytest.mark.parametrize(
    "resamples, seed, expected",
    [
        (8, 7, (0.2, -0.565, 0.6)),
        (8, 2, (0.2, -0.295, 0.73)),
        (1, 7, (0.2, -0.2, -0.2)),
    ],
)
def test_bootstrap_matches_seeded_pair_draws_and_linear_percentiles(resamples, seed, expected):
    result = paired_bootstrap_diff(MIXED_A, MIXED_B, resamples, seed=seed)
    assert result == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.unit
@pytest.mark.parametrize("sequence_type", [list, tuple, np.array])
def test_bootstrap_returns_a_tuple_of_python_floats_for_supported_inputs(sequence_type):
    result = paired_bootstrap_diff(sequence_type(MIXED_A), sequence_type(MIXED_B), 8, seed=7)
    assert type(result) is tuple
    assert all(type(value) is float for value in result)
    assert result == pytest.approx((0.2, -0.565, 0.6), abs=1e-12, rel=0)


@pytest.mark.metamorphic
def test_bootstrap_swapping_series_negates_and_mirrors_result():
    mean, lo, hi = paired_bootstrap_diff(MIXED_A, MIXED_B, 8, seed=7)
    reversed_result = paired_bootstrap_diff(MIXED_B, MIXED_A, 8, seed=7)
    assert reversed_result == pytest.approx((-mean, -hi, -lo), abs=1e-12, rel=0)


@pytest.mark.unit
@pytest.mark.parametrize("a, b, resamples", [((), (), 8), (MIXED_A, MIXED_B, 0), (MIXED_A, MIXED_B, -1)])
def test_bootstrap_rejects_empty_series_or_nonpositive_resamples(a, b, resamples):
    with pytest.raises(ValueError):
        paired_bootstrap_diff(a, b, resamples, seed=7)
