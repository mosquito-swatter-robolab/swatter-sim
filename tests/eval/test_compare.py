import dataclasses
import math
import statistics

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from swatter.eval.compare import (
    NON_INFERIORITY_Z,
    Comparison,
    beats,
    compare,
    format_p,
    holm,
    lock_delay_summary,
    non_inferior,
    non_inferiority_z,
)
from swatter.eval.runner import EpisodeResult, Report
from swatter.eval.stats import mcnemar_exact, paired_bootstrap_diff, wilson_interval


def report_of(hits, first_seed=100_000, timings=None):
    results = []
    for index, hit in enumerate(hits):
        mic_tick, lock_tick = (None, None) if timings is None else timings[index]
        results.append(EpisodeResult(first_seed + index, hit, 5 if hit else None, mic_tick, lock_tick, 0, 12, 600))
    hit_count = sum(hits)
    return Report(
        episodes=len(hits),
        hits=hit_count,
        hit_rate=hit_count / len(hits),
        hit_rate_ci=wilson_interval(hit_count, len(hits)),
        mean_lock_delay_ticks=None,
        false_alarms=0,
        frames_processed=12 * len(hits),
        results=tuple(results),
    )


def series(both, first_only, second_only, neither):
    first = [True] * both + [True] * first_only + [False] * second_only + [False] * neither
    second = [True] * both + [False] * first_only + [True] * second_only + [False] * neither
    return first, second


def comparison_of(both, first_only, second_only, neither, **options):
    first, second = series(both, first_only, second_only, neither)
    return compare(report_of(first), report_of(second), **options)


BASE = Comparison(
    episodes=200,
    first_hit_rate=0.5,
    first_hit_rate_ci=(0.4, 0.6),
    second_hit_rate=0.5,
    second_hit_rate_ci=(0.4, 0.6),
    first_only=0,
    second_only=0,
    p_value=1.0,
    difference=0.0,
    difference_ci=(0.0, 0.0),
)
BAD_FRACTIONS = [-0.1, 1.1, float("nan"), float("inf"), float("-inf")]


@pytest.mark.unit
def test_compare_reports_every_number_of_the_comparison_rule():
    first, second = series(both=90, first_only=30, second_only=10, neither=70)
    result = compare(report_of(first), report_of(second), resamples=2_000, seed=7)
    observed, lower, upper = paired_bootstrap_diff(first, second, 2_000, 7)
    assert result == Comparison(
        episodes=200,
        first_hit_rate=0.6,
        first_hit_rate_ci=wilson_interval(120, 200),
        second_hit_rate=0.5,
        second_hit_rate_ci=wilson_interval(100, 200),
        first_only=30,
        second_only=10,
        p_value=mcnemar_exact(first, second)[2],
        difference=observed,
        difference_ci=(lower, upper),
    )
    assert result.difference == pytest.approx(0.1, abs=1e-15)
    assert result.difference_ci[0] < 0.1 < result.difference_ci[1]


@pytest.mark.unit
def test_compare_uses_ten_thousand_resamples_and_seed_zero_unless_told_otherwise():
    first, second = series(both=40, first_only=12, second_only=9, neither=39)
    default = compare(report_of(first), report_of(second))
    assert default == compare(report_of(first), report_of(second), resamples=10_000, seed=0)
    assert default.difference_ci == paired_bootstrap_diff(first, second, 10_000, 0)[1:]
    few = paired_bootstrap_diff(first, second, 20, 0)[1:]
    other_seed = paired_bootstrap_diff(first, second, 20, 1)[1:]
    one_more = paired_bootstrap_diff(first, second, 21, 0)[1:]
    assert few != other_seed and few != one_more
    assert compare(report_of(first), report_of(second), resamples=20).difference_ci == few
    assert compare(report_of(first), report_of(second), resamples=20, seed=1).difference_ci == other_seed
    assert compare(report_of(first), report_of(second), resamples=21).difference_ci == one_more


@pytest.mark.unit
def test_compare_has_hand_computed_exact_p_values():
    assert comparison_of(50, 10, 0, 40, resamples=10).p_value == 2 * 0.5**10
    assert comparison_of(50, 6, 0, 44, resamples=10).p_value == 0.03125
    assert comparison_of(50, 5, 0, 45, resamples=10).p_value == 0.0625
    assert comparison_of(50, 3, 3, 44, resamples=10).p_value == 1.0
    assert comparison_of(50, 0, 0, 50, resamples=10).p_value == 1.0


@pytest.mark.unit
def test_compare_swapped_exchanges_the_sides_and_negates_the_difference():
    first, second = series(both=20, first_only=14, second_only=3, neither=63)
    forward = compare(report_of(first), report_of(second), resamples=500, seed=3)
    backward = compare(report_of(second), report_of(first), resamples=500, seed=3)
    assert (backward.first_hit_rate, backward.first_hit_rate_ci) == (forward.second_hit_rate, forward.second_hit_rate_ci)
    assert (backward.second_hit_rate, backward.second_hit_rate_ci) == (forward.first_hit_rate, forward.first_hit_rate_ci)
    assert (backward.first_only, backward.second_only) == (forward.second_only, forward.first_only)
    assert backward.p_value == forward.p_value
    assert backward.difference == -forward.difference
    assert backward.difference_ci == pytest.approx((-forward.difference_ci[1], -forward.difference_ci[0]), abs=1e-15)


@pytest.mark.unit
def test_compare_counts_hits_from_the_episode_results():
    first, second = series(both=10, first_only=5, second_only=5, neither=80)
    honest = report_of(first)
    inflated = dataclasses.replace(honest, hits=99, hit_rate=0.99, hit_rate_ci=(0.9, 1.0))
    assert compare(inflated, report_of(second), resamples=10) == compare(honest, report_of(second), resamples=10)


@pytest.mark.unit
def test_compare_rejects_reports_over_different_seeds():
    hits = [True, False, True, False]
    with pytest.raises(ValueError):
        compare(report_of(hits), report_of(hits, first_seed=100_001))
    with pytest.raises(ValueError):
        compare(report_of(hits), report_of(hits[:3]))
    reordered = report_of(hits)
    reordered = dataclasses.replace(reordered, results=tuple(reversed(reordered.results)))
    with pytest.raises(ValueError):
        compare(report_of(hits), reordered)


@pytest.mark.unit
def test_comparison_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        BASE.p_value = 0.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first_only", "second_only", "expected"),
    [(10, 0, True), (6, 0, True), (5, 0, False), (0, 10, False), (0, 6, False), (5, 5, False), (0, 0, False), (30, 10, True), (10, 30, False)],
)
def test_beats_needs_more_wins_and_a_p_value_below_alpha(first_only, second_only, expected):
    assert beats(comparison_of(40, first_only, second_only, 60, resamples=10)) is expected
    assert beats(comparison_of(40, first_only, second_only, 60, resamples=10), 0.05) is expected


@pytest.mark.unit
def test_beats_is_strict_at_alpha():
    six_to_nothing = comparison_of(40, 6, 0, 54, resamples=10)
    assert beats(six_to_nothing, 0.03125) is False
    assert beats(six_to_nothing, 0.03126) is True
    assert beats(six_to_nothing, 0.01) is False
    assert beats(dataclasses.replace(BASE, first_only=3, second_only=1, p_value=0.049), 0.05) is True
    assert beats(dataclasses.replace(BASE, first_only=1, second_only=3, p_value=0.001), 0.05) is False
    assert beats(dataclasses.replace(BASE, first_only=3, second_only=3, p_value=0.001), 0.05) is False


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [0.0, 1.0, *BAD_FRACTIONS])
def test_beats_and_holm_reject_an_alpha_outside_zero_to_one_exclusive(alpha):
    with pytest.raises(ValueError):
        beats(BASE, alpha)
    with pytest.raises(ValueError):
        holm([0.01], alpha)
    with pytest.raises(ValueError):
        holm([], alpha)


def _log_likelihood(first_only, second_only, episodes, tolerance, second_only_rate):
    cells = (
        (first_only, second_only_rate - tolerance),
        (second_only, second_only_rate),
        (episodes - first_only - second_only, 1.0 + tolerance - 2.0 * second_only_rate),
    )
    total = 0.0
    for count, probability in cells:
        if count > 0:
            if probability <= 0.0:
                return -math.inf
            total += count * math.log(probability)
    return total


def _z_by_search(first_only, second_only, episodes, tolerance):
    low, high = tolerance, (1.0 + tolerance) / 2.0
    for _ in range(300):
        left = low + (high - low) / 3.0
        right = high - (high - low) / 3.0
        if _log_likelihood(first_only, second_only, episodes, tolerance, left) < _log_likelihood(
            first_only, second_only, episodes, tolerance, right
        ):
            low = left
        else:
            high = right
    rate = (low + high) / 2.0
    variance = episodes * (2.0 * rate - tolerance - tolerance * tolerance)
    return (first_only - second_only + episodes * tolerance) / math.sqrt(variance)


def _binomial_tail(trials, probability, at_most):
    return sum(
        math.comb(trials, count) * probability**count * (1.0 - probability) ** (trials - count)
        for count in range(at_most + 1)
    )


@pytest.mark.unit
def test_non_inferiority_level_is_one_sided_two_and_a_half_percent():
    assert NON_INFERIORITY_Z == pytest.approx(statistics.NormalDist().inv_cdf(0.975), abs=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first_only", "second_only", "episodes", "tolerance", "expected"),
    [
        (0, 38, 1000, 0.05, 12.0 / math.sqrt(47.5)),
        (0, 36, 1000, 0.05, 14.0 / math.sqrt(47.5)),
        (0, 0, 1000, 0.05, 50.0 / math.sqrt(47.5)),
        (0, 0, 20, 0.05, 1.0 / math.sqrt(0.95)),
        (0, 100, 1000, 0.05, -50.0 / math.sqrt(1000 * (2 * 0.0525 - 0.05 - 0.0025))),
        (50, 0, 1000, 0.05, 100.0 / math.sqrt(95.0)),
    ],
)
def test_non_inferiority_z_hand_values(first_only, second_only, episodes, tolerance, expected):
    assert non_inferiority_z(first_only, second_only, episodes, tolerance) == pytest.approx(expected, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("tolerance", [0.001, 0.02, 0.05, 0.1, 0.3, 0.9])
@pytest.mark.parametrize(
    ("first_only", "second_only", "episodes"),
    [(0, 0, 50), (3, 0, 50), (0, 3, 50), (7, 9, 50), (25, 25, 50), (50, 0, 50), (0, 50, 50), (12, 30, 1000), (171, 143, 997), (1, 1, 2)],
)
def test_non_inferiority_z_is_the_score_statistic_at_the_restricted_maximum(first_only, second_only, episodes, tolerance):
    expected = _z_by_search(first_only, second_only, episodes, tolerance)
    assert non_inferiority_z(first_only, second_only, episodes, tolerance) == pytest.approx(expected, rel=1e-6, abs=1e-6)


@pytest.mark.property
@given(st.integers(1, 2000), st.data(), st.floats(0.001, 0.5))
def test_non_inferiority_z_agrees_with_a_search_and_rises_with_wins(episodes, data, tolerance):
    first_only = data.draw(st.integers(0, episodes))
    second_only = data.draw(st.integers(0, episodes - first_only))
    z = non_inferiority_z(first_only, second_only, episodes, tolerance)
    assert z == pytest.approx(_z_by_search(first_only, second_only, episodes, tolerance), rel=1e-5, abs=1e-5)
    if first_only + second_only < episodes:
        assert non_inferiority_z(first_only + 1, second_only, episodes, tolerance) > z
    if second_only > 0:
        assert non_inferiority_z(first_only, second_only - 1, episodes, tolerance) > z


@pytest.mark.unit
def test_non_inferior_accepts_a_loss_just_beyond_the_margin_no_more_often_than_its_level():
    decisions = [non_inferior(dataclasses.replace(BASE, episodes=1000, first_only=0, second_only=misses), 0.05) for misses in range(80)]
    assert decisions == [misses <= 36 for misses in range(80)]
    size = _binomial_tail(1000, 0.05001, 36)
    assert 0.015 < size < 0.025
    assert _binomial_tail(1000, 0.05001, 38) > 0.04


@pytest.mark.mc
@pytest.mark.parametrize(
    ("both", "first_only_rate", "second_only_rate", "episodes"),
    [(0.70, 0.05, 0.10, 400), (0.20, 0.10, 0.15, 1000), (0.90, 0.0, 0.05, 1000), (0.45, 0.20, 0.25, 250)],
)
def test_non_inferior_rejection_rate_at_the_margin_is_near_its_level(both, first_only_rate, second_only_rate, episodes):
    generator = np.random.default_rng(20261121)
    neither = 1.0 - both - first_only_rate - second_only_rate
    draws = generator.multinomial(episodes, [both, first_only_rate, second_only_rate, neither], size=20_000)
    accepted = sum(
        non_inferior(dataclasses.replace(BASE, episodes=episodes, first_only=int(row[1]), second_only=int(row[2])), 0.05)
        for row in draws
    )
    assert 0.017 < accepted / 20_000 < 0.033


@pytest.mark.unit
def test_non_inferior_reads_the_counts_and_ignores_the_bootstrap_interval():
    clear = dataclasses.replace(BASE, episodes=1000, first_only=10, second_only=12)
    assert non_inferior(dataclasses.replace(clear, difference=-0.9, difference_ci=(-0.95, -0.85)), 0.05) is True
    lost = dataclasses.replace(BASE, episodes=1000, first_only=0, second_only=60)
    assert non_inferior(dataclasses.replace(lost, difference=0.5, difference_ci=(0.4, 0.6)), 0.05) is False


@pytest.mark.unit
def test_non_inferior_is_strict_at_the_critical_value_and_cautious_with_few_episodes():
    assert non_inferior(dataclasses.replace(BASE, episodes=20, first_only=0, second_only=0), 0.05) is False
    assert non_inferior(dataclasses.replace(BASE, episodes=1000, first_only=0, second_only=0), 0.05) is True
    assert non_inferior(dataclasses.replace(BASE, episodes=1000, first_only=0, second_only=36), 0.05) is True
    assert non_inferior(dataclasses.replace(BASE, episodes=1000, first_only=0, second_only=37), 0.05) is False
    assert non_inferior(dataclasses.replace(BASE, episodes=1000, first_only=30, second_only=67), 0.05) is False
    assert non_inferior(dataclasses.replace(BASE, episodes=1000, first_only=30, second_only=60), 0.05) is True


@pytest.mark.unit
def test_non_inferior_through_compare_on_whole_reports():
    first, second = series(both=900, first_only=10, second_only=30, neither=60)
    assert non_inferior(compare(report_of(first), report_of(second), resamples=10), 0.05) is True
    assert non_inferior(compare(report_of(first), report_of(second), resamples=10), 0.01) is False
    assert non_inferior(compare(report_of(second), report_of(first), resamples=10), 0.01) is True


@pytest.mark.unit
@pytest.mark.parametrize("tolerance", [0.0, 1.0, *BAD_FRACTIONS])
def test_non_inferiority_rejects_a_tolerance_outside_zero_to_one_exclusive(tolerance):
    with pytest.raises(ValueError):
        non_inferior(BASE, tolerance)
    with pytest.raises(ValueError):
        non_inferiority_z(1, 1, 10, tolerance)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first_only", "second_only", "episodes"),
    [(-1, 0, 10), (-1, 5, 10), (-1, 9, 10), (0, -1, 10), (5, -1, 10), (6, 5, 10), (0, 11, 10), (0, 0, 0), (1, 0, 0), (0, 0, -5)],
)
def test_non_inferiority_z_rejects_counts_that_do_not_fit_the_episodes(first_only, second_only, episodes):
    with pytest.raises(ValueError):
        non_inferiority_z(first_only, second_only, episodes, 0.05)
    with pytest.raises(ValueError):
        non_inferior(dataclasses.replace(BASE, episodes=episodes, first_only=first_only, second_only=second_only), 0.05)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("p_values", "expected"),
    [
        ([], ()),
        ([0.01], (True,)),
        ([0.05], (False,)),
        ([0.049999], (True,)),
        ([0.01, 0.04], (True, True)),
        ([0.04, 0.01], (True, True)),
        ([0.03, 0.04], (False, False)),
        ([0.025, 0.01], (True, True)),
        ([0.025, 0.9], (False, False)),
        ([0.9, 0.024999], (False, True)),
        ([0.2, 0.001, 0.03], (False, True, False)),
        ([0.2, 0.001, 0.02], (False, True, True)),
        ([0.02, 0.02], (True, True)),
        ([0.03, 0.03], (False, False)),
        ([0.0, 0.0, 0.0], (True, True, True)),
        ([1.0, 1.0], (False, False)),
        ([0.012, 0.012, 0.012, 0.012], (True, True, True, True)),
        ([0.0125, 0.001, 0.001, 0.001], (True, True, True, True)),
        ([0.013, 0.0125, 0.001, 0.001], (True, True, True, True)),
        ([0.001, 0.02, 0.02, 0.02], (True, False, False, False)),
    ],
)
def test_holm_step_down_at_the_default_level(p_values, expected):
    assert holm(p_values) == expected
    assert holm(tuple(p_values), 0.05) == expected
    assert all(type(decision) is bool for decision in holm(p_values))


@pytest.mark.unit
def test_holm_uses_the_given_level():
    assert holm([0.04, 0.06], 0.1) == (True, True)
    assert holm([0.04, 0.06], 0.05) == (False, False)
    assert holm([0.004, 0.04], 0.01) == (True, False)


@pytest.mark.unit
@pytest.mark.parametrize("p_value", [-0.1, 1.1, -1e-300, float("nan"), float("inf"), float("-inf")])
def test_holm_and_format_p_reject_a_p_value_outside_zero_to_one(p_value):
    with pytest.raises(ValueError):
        holm([0.01, p_value])
    with pytest.raises(ValueError):
        holm([p_value, 0.9])
    with pytest.raises(ValueError):
        format_p(p_value)


def _holm_by_adjusted_p_values(p_values, alpha):
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    decisions = [False] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * p_values[index])
        decisions[index] = running < alpha
    return tuple(decisions)


@pytest.mark.property
@given(
    st.lists(st.one_of(st.floats(0.0, 1.0), st.sampled_from([0.0, 0.01, 0.0125, 0.025, 0.05, 1.0])), max_size=8),
    st.sampled_from([0.01, 0.05, 0.1, 0.5]),
)
def test_holm_agrees_with_adjusted_p_values_and_never_rejects_at_or_above_alpha(p_values, alpha):
    decisions = holm(p_values, alpha)
    assert len(decisions) == len(p_values)
    for p_value, decision in zip(p_values, decisions, strict=True):
        if decision:
            assert p_value < alpha
    if all(abs((len(p_values) - rank) * p - alpha) > 1e-12 for rank, p in enumerate(sorted(p_values))):
        assert decisions == _holm_by_adjusted_p_values(p_values, alpha)
    rejected = [p for p, decision in zip(p_values, decisions, strict=True) if decision]
    kept = [p for p, decision in zip(p_values, decisions, strict=True) if not decision]
    if rejected and kept:
        assert max(rejected) <= min(kept)


@pytest.mark.property
@given(st.floats(0.0, 1.0), st.sampled_from([0.01, 0.05, 0.1]))
def test_holm_of_one_p_value_is_the_plain_test(p_value, alpha):
    assert holm([p_value], alpha) == (p_value < alpha,)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("p_value", "text"),
    [
        (0.0, "< 1e-300"),
        (1e-301, "< 1e-300"),
        (5e-324, "< 1e-300"),
        (1e-300, "1e-300"),
        (2.5e-290, "2.5e-290"),
        (1.9073486328125e-06, "1.91e-06"),
        (0.0012345, "0.00123"),
        (0.03125, "0.0312"),
        (0.05, "0.05"),
        (0.125, "0.125"),
        (0.99999, "1"),
        (1.0, "1"),
    ],
)
def test_format_p_keeps_three_significant_digits_and_never_prints_zero(p_value, text):
    assert format_p(p_value) == text


@pytest.mark.property
@given(st.floats(0.0, 1.0))
def test_format_p_never_claims_a_p_value_of_zero(p_value):
    text = format_p(p_value)
    if p_value < 1e-300:
        assert text == "< 1e-300"
    else:
        assert text == format(p_value, ".3g")
        assert float(text) > 0.0


@pytest.mark.unit
def test_lock_delay_summary_averages_only_episodes_with_a_mic_event_and_a_lock():
    timings = [(10, 16), (None, 40), (20, None), (None, None), (30, 37), (50, 48)]
    report = report_of([True, False, True, False, True, True], timings=timings)
    mean, count = lock_delay_summary(report)
    assert count == 3
    assert mean == (6 + 7 - 2) / 3
    assert lock_delay_summary(report_of([True, True], timings=[(3, 3), (4, 9)])) == (2.5, 2)
    assert lock_delay_summary(report_of([True], timings=[(0, 4)])) == (4.0, 1)


@pytest.mark.unit
def test_lock_delay_summary_without_any_such_episode_is_none_and_zero():
    assert lock_delay_summary(report_of([True, False])) == (None, 0)
    assert lock_delay_summary(report_of([True, False], timings=[(None, 5), (7, None)])) == (None, 0)


@pytest.mark.unit
def test_lock_delay_summary_reads_the_results_not_the_stored_mean():
    report = dataclasses.replace(report_of([True, True], timings=[(1, 4), (2, 9)]), mean_lock_delay_ticks=123.0)
    assert lock_delay_summary(report) == (5.0, 2)
    assert math.isclose(lock_delay_summary(report)[0], 5.0)


@pytest.mark.unit
def test_compare_passes_its_resamples_and_seed_to_the_bootstrap(monkeypatch):
    calls = []

    def recording_bootstrap(first, second, resamples, seed):
        calls.append((resamples, seed))
        return (0.25, -0.5, 0.75)

    monkeypatch.setattr("swatter.eval.compare.paired_bootstrap_diff", recording_bootstrap)
    hits = [True, False, True, True]
    default = compare(report_of(hits), report_of(hits))
    compare(report_of(hits), report_of(hits), resamples=321, seed=9)
    compare(report_of(hits), report_of(hits), 12, 3)
    assert calls == [(10_000, 0), (321, 9), (12, 3)]
    assert (default.difference, default.difference_ci) == (0.25, (-0.5, 0.75))


@pytest.mark.unit
def test_non_inferior_needs_a_statistic_above_the_critical_value_not_equal_to_it(monkeypatch):
    comparison = dataclasses.replace(BASE, episodes=1000, first_only=12, second_only=30)
    statistic = non_inferiority_z(12, 30, 1000, 0.05)
    monkeypatch.setattr("swatter.eval.compare.NON_INFERIORITY_Z", statistic)
    assert non_inferior(comparison, 0.05) is False
    monkeypatch.setattr("swatter.eval.compare.NON_INFERIORITY_Z", math.nextafter(statistic, 0.0))
    assert non_inferior(comparison, 0.05) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first_only", "second_only", "episodes", "tolerance", "expected"),
    [
        (0, 28, 294, 0.05, (294 * 0.05 - 28) / math.sqrt(294 * 0.05 * 0.95)),
        (0, 0, 1000, 1e-200, math.sqrt(1000 * 1e-200 / (1.0 - 1e-200))),
        (0, 0, 1000, 0.0005, math.sqrt(1000 * 0.0005 / 0.9995)),
        (0, 0, 7, 1e-9, math.sqrt(7 * 1e-9 / (1.0 - 1e-9))),
        (0, 10, 200, 0.05, (200 * 0.05 - 10) / math.sqrt(200 * 0.05 * 0.95)),
        (1000, 0, 1000, 0.05, 33.2455),
        (0, 1000, 1000, 0.05, -30.0793),
    ],
)
def test_non_inferiority_z_is_stable_where_the_discriminant_vanishes(first_only, second_only, episodes, tolerance, expected):
    relative = 1e-5 if abs(expected) > 30 else 1e-9
    assert non_inferiority_z(first_only, second_only, episodes, tolerance) == pytest.approx(expected, rel=relative, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("tolerance", [0.05, 0.001, 1e-9, 0.5, 0.999])
@pytest.mark.parametrize("episodes", [1, 2, 3, 7, 20, 60, 294])
def test_non_inferiority_z_is_finite_and_ordered_for_every_count(episodes, tolerance):
    for second_only in range(episodes + 1):
        previous = -math.inf
        for first_only in range(episodes - second_only + 1):
            z = non_inferiority_z(first_only, second_only, episodes, tolerance)
            assert math.isfinite(z)
            assert z > previous
            previous = z


@pytest.mark.unit
@pytest.mark.parametrize("tolerance", [0.05, 0.001])
@pytest.mark.parametrize("episodes", [10, 60, 294])
def test_non_inferiority_z_falls_with_every_extra_loss(episodes, tolerance):
    for first_only in range(0, episodes + 1, max(1, episodes // 12)):
        previous = math.inf
        for second_only in range(episodes - first_only + 1):
            z = non_inferiority_z(first_only, second_only, episodes, tolerance)
            assert z < previous
            previous = z


@pytest.mark.property
@given(st.integers(1, 3000), st.data(), st.one_of(st.floats(1e-12, 0.001), st.floats(0.001, 0.999)))
def test_non_inferiority_z_agrees_with_a_search_at_any_tolerance(episodes, data, tolerance):
    first_only = data.draw(st.integers(0, episodes))
    second_only = data.draw(st.integers(0, episodes - first_only))
    z = non_inferiority_z(first_only, second_only, episodes, tolerance)
    expected = _z_by_search(first_only, second_only, episodes, tolerance)
    assert z == pytest.approx(expected, rel=1e-4, abs=1e-6)


def _size_when_every_pair_disagrees(episodes, first_only_rate):
    accepted = [
        first_only
        for first_only in range(episodes + 1)
        if non_inferior(dataclasses.replace(BASE, episodes=episodes, first_only=first_only, second_only=episodes - first_only), 0.05)
    ]
    cutoff = accepted[0]
    assert accepted == list(range(cutoff, episodes + 1))
    tail = sum(
        math.comb(episodes, count) * first_only_rate**count * (1.0 - first_only_rate) ** (episodes - count)
        for count in range(cutoff, episodes + 1)
    )
    return cutoff, tail


@pytest.mark.unit
def test_exact_size_of_the_non_inferiority_test_in_its_least_favourable_checked_case():
    cutoff, size = _size_when_every_pair_disagrees(1000, 0.475)
    assert cutoff == 506
    assert size == pytest.approx(0.0267783, abs=5e-7)
    cutoff, size = _size_when_every_pair_disagrees(200, 0.475)
    assert cutoff == 109
    assert size == pytest.approx(0.0280305, abs=5e-7)
    assert _binomial_tail(1000, 0.05, 36) == pytest.approx(0.021155, abs=5e-6)
    assert _binomial_tail(400, 0.05, 10) < 0.025
