import itertools
import math
import sys
import time
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from swatter.eval.stats import mcnemar_exact, paired_bootstrap_diff, wilson_interval

getcontext().prec = 80

Z_EXACT = Fraction(49, 25)
RARE_A = [True] * 3 + [False] * 197
RARE_B = [False] * 200
BALANCED_A = [True] * 100 + [False] * 100 + [True] * 100 + [False] * 100
BALANCED_B = [False] * 100 + [True] * 100 + [True] * 100 + [False] * 100
RESAMPLES = 20_000
RANK_SIGMAS = 4.9


def _score_roots(successes: int, trials: int, z: str) -> tuple[Decimal, Decimal]:
    n = Decimal(trials)
    p = Decimal(successes) / n
    zz = Decimal(z) ** 2
    a = 1 + zz / n
    b = -(2 * p + zz / n)
    c = p * p
    root = (b * b - 4 * a * c).sqrt()
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


def _rank_band(level: float) -> tuple[float, float]:
    width = RANK_SIGMAS * math.sqrt(level * (1.0 - level) / RESAMPLES) + 1.0 / RESAMPLES
    return level - width, level + width


def _quantile_band(cumulative, level: float) -> tuple[int, int]:
    low_level, high_level = _rank_band(level)
    return int(np.searchsorted(cumulative, low_level)), int(np.searchsorted(cumulative, high_level))


def _binomial_cumulative(trials: int, numerator: int):
    probability = Fraction(numerator, trials)
    mass = [
        float(math.comb(trials, count) * probability**count * (1 - probability) ** (trials - count))
        for count in range(trials + 1)
    ]
    return np.cumsum(mass)


def _signed_sum_cumulative(pairs: int):
    mass = np.array([1.0])
    for _ in range(pairs):
        mass = np.convolve(mass, np.array([0.25, 0.5, 0.25]))
    return np.cumsum(mass)


def _exact_mcnemar(a_only: int, b_only: int) -> Fraction:
    discordant = a_only + b_only
    if discordant == 0:
        return Fraction(1)
    tail = sum(math.comb(discordant, count) for count in range(min(a_only, b_only) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**discordant))


def _series(a_only: int, b_only: int, both: int, neither: int) -> tuple[list[bool], list[bool]]:
    a = [True] * a_only + [False] * b_only + [True] * both + [False] * neither
    b = [False] * a_only + [True] * b_only + [True] * both + [False] * neither
    return a, b


@pytest.mark.property
@given(
    trials=st.integers(1, 10_000),
    thousandths=st.integers(1, 999),
    data=st.data(),
)
def test_wilson_contains_exactly_the_proportions_the_score_test_accepts(trials, thousandths, data):
    successes = data.draw(st.integers(0, trials))
    proportion = Fraction(thousandths, 1000)
    gap = (Fraction(successes, trials) - proportion) ** 2 - Z_EXACT**2 * proportion * (1 - proportion) / trials
    assume(abs(gap) > Fraction(1, 10**12))
    lo, hi = wilson_interval(successes, trials, z=1.96)
    assert (lo <= float(proportion) <= hi) is (gap < 0)


@pytest.mark.unit
@pytest.mark.parametrize("trials", [50, 200])
@pytest.mark.parametrize("ten_thousandths", [8, 50, 500, 2500, 5000, 9992])
def test_wilson_matches_the_score_test_at_rare_and_common_proportions(trials, ten_thousandths):
    proportion = Fraction(ten_thousandths, 10_000)
    for successes in range(trials + 1):
        gap = (Fraction(successes, trials) - proportion) ** 2 - Z_EXACT**2 * proportion * (1 - proportion) / trials
        lo, hi = wilson_interval(successes, trials, z=1.96)
        assert (lo <= float(proportion) <= hi) is (gap <= 0)


@pytest.mark.unit
@pytest.mark.parametrize("z", ["0.5", "1.96", "10"])
@pytest.mark.parametrize(
    "successes, trials",
    [(1, 10**9), (10**9 - 1, 10**9), (5 * 10**8, 10**9), (37, 10**9), (1, 10), (3, 7), (999, 1000)],
)
def test_wilson_matches_high_precision_score_roots(successes, trials, z):
    exact_lo, exact_hi = _score_roots(successes, trials, z)
    lo, hi = wilson_interval(successes, trials, z=float(z))
    assert math.isfinite(lo) and math.isfinite(hi)
    assert lo == pytest.approx(float(exact_lo), rel=1e-9, abs=0)
    assert hi == pytest.approx(float(exact_hi), rel=0, abs=1e-15)
    assert 0.0 < lo <= successes / trials <= hi < 1.0


@pytest.mark.unit
@pytest.mark.parametrize("z", [0.5, 1.96, 10.0])
def test_wilson_end_counts_at_a_billion_trials(z):
    lo, hi = wilson_interval(0, 10**9, z=z)
    assert lo == 0.0
    assert hi == pytest.approx(float(_score_roots(0, 10**9, str(z))[1]), rel=1e-9, abs=0)
    lo, hi = wilson_interval(10**9, 10**9, z=z)
    assert hi == 1.0
    assert lo == pytest.approx(float(_score_roots(10**9, 10**9, str(z))[0]), rel=0, abs=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("z", [10.0001, 1e9, 1e155, 1e308, 9.99e-7, 1e-30, 5e-324])
def test_wilson_rejects_z_outside_one_millionth_to_ten(z):
    with pytest.raises(ValueError):
        wilson_interval(1, 10**9, z=z)
    with pytest.raises(ValueError):
        wilson_interval(3, 7, z=z)


@pytest.mark.unit
@pytest.mark.parametrize("trials", [10**12 + 1, 10**18, 10**309, 10**400])
def test_wilson_rejects_more_than_a_trillion_trials(trials):
    with pytest.raises(ValueError):
        wilson_interval(1, trials)
    with pytest.raises(ValueError):
        wilson_interval(trials, trials)


@pytest.mark.unit
@pytest.mark.parametrize("trials", [1, 2, 3, 7, 10, 97, 1000, 10**6, 10**12])
@pytest.mark.parametrize("z", [1e-6, 2.015631015773827e-06, 1.0699647629362694e-03, 0.05908200012912489, 0.28313980434816427, 1.96, 10])
def test_wilson_with_every_trial_a_success_has_an_upper_bound_of_exactly_one(trials, z):
    lo, hi = wilson_interval(trials, trials, z=z)
    assert hi == 1.0
    assert 0.0 < lo <= 1.0
    mirrored_lo, mirrored_hi = wilson_interval(0, trials, z=z)
    assert mirrored_lo == 0.0
    assert mirrored_hi == pytest.approx(1.0 - lo, abs=1e-12)


@pytest.mark.unit
def test_wilson_accepts_a_trillion_trials():
    lo, hi = wilson_interval(1, 10**12)
    assert 0.0 < lo < 1e-12 < hi < 1e-11


@pytest.mark.property
@given(
    trials=st.integers(1, 10**12),
    exponent=st.floats(-6.0, 1.0),
    data=st.data(),
)
def test_wilson_bounds_are_ordered_and_contain_the_observed_proportion_for_any_allowed_z(trials, exponent, data):
    successes = data.draw(st.integers(0, trials))
    lo, hi = wilson_interval(successes, trials, z=10.0**exponent)
    assert 0.0 <= lo <= successes / trials <= hi <= 1.0


@pytest.mark.unit
@pytest.mark.parametrize("successes, trials", [(3, 7), (1, 3), (2, 3), (1, 10**9), (10**9 - 1, 10**9)])
@pytest.mark.parametrize("z", [1e-6, 1e-5, 1e-3])
def test_wilson_with_a_tiny_z_stays_ordered_around_the_observed_proportion(successes, trials, z):
    lo, hi = wilson_interval(successes, trials, z=z)
    assert lo <= successes / trials <= hi
    assert hi - lo <= 2.0 * z


@pytest.mark.unit
def test_wilson_accepts_z_of_exactly_ten():
    lo, hi = wilson_interval(3, 7, z=10.0)
    assert 0.0 < lo < 3 / 7 < hi < 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "successes, trials",
    [(0.5, 2), (1, 2.5), (True, 2), (1, True), (1.0, 2), ("1", 2), (None, 2), (np.float64(1.0), 2)],
)
def test_wilson_rejects_counts_that_are_not_plain_integers(successes, trials):
    with pytest.raises(TypeError):
        wilson_interval(successes, trials)


@pytest.mark.unit
@pytest.mark.parametrize("z", [True, "1.96", None, Fraction(1, 2), Decimal("1.96"), np.float32(1.96), np.float64(1.96), np.int64(2)])
def test_wilson_rejects_z_that_is_not_a_number(z):
    with pytest.raises(TypeError):
        wilson_interval(1, 2, z=z)


@pytest.mark.unit
@pytest.mark.parametrize("successes, trials, z", [(11, 10, 3.0), (101, 100, 2.576), (2, 1, 5.0)])
def test_wilson_rejects_more_successes_than_trials_even_when_the_formula_would_evaluate(successes, trials, z):
    with pytest.raises(ValueError):
        wilson_interval(successes, trials, z=z)


@pytest.mark.property
@given(trials=st.integers(1, 10_000), data=st.data())
def test_wilson_mirrors_when_successes_and_failures_swap(trials, data):
    successes = data.draw(st.integers(0, trials))
    lo, hi = wilson_interval(successes, trials)
    mirrored_lo, mirrored_hi = wilson_interval(trials - successes, trials)
    assert mirrored_lo == pytest.approx(1.0 - hi, abs=1e-12)
    assert mirrored_hi == pytest.approx(1.0 - lo, abs=1e-12)


@pytest.mark.property
@given(trials=st.integers(2, 10_000), data=st.data())
def test_wilson_bounds_do_not_decrease_with_more_successes(trials, data):
    successes = data.draw(st.integers(0, trials - 1))
    lo, hi = wilson_interval(successes, trials)
    next_lo, next_hi = wilson_interval(successes + 1, trials)
    assert next_lo >= lo
    assert next_hi >= hi


@pytest.mark.unit
@pytest.mark.parametrize(
    "a, b, pairs, numerator",
    [(RARE_A, RARE_B, 200, 3), (RARE_A * 4, RARE_B * 4, 800, 12)],
)
def test_bootstrap_bounds_fall_in_the_exact_binomial_rank_band(a, b, pairs, numerator):
    cumulative = _binomial_cumulative(pairs, numerator)
    mean, lo, hi = paired_bootstrap_diff(a, b, RESAMPLES, seed=5)
    assert mean == pytest.approx(numerator / pairs, abs=1e-15)
    low_first, low_last = _quantile_band(cumulative, 0.025)
    high_first, high_last = _quantile_band(cumulative, 0.975)
    assert low_first - 1e-9 <= lo * pairs <= low_last + 1e-9
    assert high_first - 1e-9 <= hi * pairs <= high_last + 1e-9


@pytest.mark.unit
@pytest.mark.parametrize("seed", [5, 6])
def test_bootstrap_bounds_fall_in_the_exact_rank_band_for_balanced_disagreements(seed):
    cumulative = _signed_sum_cumulative(400)
    mean, lo, hi = paired_bootstrap_diff(BALANCED_A, BALANCED_B, RESAMPLES, seed=seed)
    assert mean == 0.0
    low_first, low_last = _quantile_band(cumulative, 0.025)
    high_first, high_last = _quantile_band(cumulative, 0.975)
    assert low_first - 400 - 1e-9 <= lo * 400 <= low_last - 400 + 1e-9
    assert high_first - 400 - 1e-9 <= hi * 400 <= high_last - 400 + 1e-9


@pytest.mark.unit
def test_bootstrap_of_series_that_never_disagree_is_zero_whatever_their_hit_rates():
    a, b = _series(0, 0, 120, 80)
    assert paired_bootstrap_diff(a, b, 500, seed=3) == (0.0, 0.0, 0.0)


@pytest.mark.unit
def test_bootstrap_different_seeds_give_different_bounds():
    a, b = _series(30, 20, 100, 50)
    first = paired_bootstrap_diff(a, b, 37, seed=1)
    second = paired_bootstrap_diff(a, b, 37, seed=2)
    assert first[0] == second[0]
    assert first[1:] != second[1:]


@pytest.mark.property
@given(
    pairs=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=60),
    resamples=st.integers(1, 40),
    seed=st.integers(0, 2**32 - 1),
)
def test_bootstrap_result_is_ordered_and_bounded(pairs, resamples, seed):
    a = [pair[0] for pair in pairs]
    b = [pair[1] for pair in pairs]
    mean, lo, hi = paired_bootstrap_diff(a, b, resamples, seed=seed)
    assert -1.0 <= lo <= hi <= 1.0
    assert mean == pytest.approx((sum(a) - sum(b)) / len(pairs), abs=1e-12)


@pytest.mark.unit
def test_bootstrap_does_not_modify_its_inputs():
    a, b = _series(3, 2, 5, 5)
    kept_a, kept_b = list(a), list(b)
    paired_bootstrap_diff(a, b, 50, seed=3)
    assert a == kept_a
    assert b == kept_b


@pytest.mark.unit
@pytest.mark.parametrize("function", [lambda a, b: paired_bootstrap_diff(a, b, 8, seed=7), mcnemar_exact])
@pytest.mark.parametrize(
    "a, b",
    [
        ([2], [False]),
        ([1, 0], [False, True]),
        ([True, False], [0.0, 1.0]),
        (["yes"], [True]),
        ([None], [True]),
        (np.array([1, 0]), np.array([True, False])),
        ([[True]], [False]),
        ([[True, False]], [[True, False]]),
        (np.ma.array([True] * 6, mask=True), np.array([False] * 6)),
        (np.array([True] * 6), np.ma.array([False] * 6, mask=[True, False] * 3)),
        (np.ma.array([True, False], mask=False), np.ma.array([False, False], mask=False)),
        (np.array([True, False]).view(np.matrix), np.array([True, False])),
    ],
)
def test_paired_functions_reject_elements_that_are_not_booleans(function, a, b):
    with pytest.raises(TypeError):
        function(a, b)


@pytest.mark.unit
@pytest.mark.parametrize("function", [lambda a, b: paired_bootstrap_diff(a, b, 8, seed=7), mcnemar_exact])
@pytest.mark.parametrize(
    "a, b",
    [
        (np.array([[True], [False]]), np.array([True, False])),
        (np.array([[True, False]]), np.array([[True, False]])),
        (np.array(True), np.array(True)),
        ([True, False], [True]),
        ([], []),
    ],
)
def test_paired_functions_reject_inputs_that_are_not_two_equal_one_dimensional_series(function, a, b):
    with pytest.raises(ValueError):
        function(a, b)


@pytest.mark.unit
@pytest.mark.parametrize("resamples, seed", [(True, 7), (8.0, 7), (8, True), (8, 7.0), (8, "7")])
def test_bootstrap_rejects_resamples_or_seed_that_are_not_plain_integers(resamples, seed):
    with pytest.raises(TypeError):
        paired_bootstrap_diff([True, False], [False, False], resamples, seed=seed)


@pytest.mark.unit
def test_bootstrap_rejects_a_negative_seed():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([True, False], [False, False], 8, seed=-1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "a_only, b_only, expected",
    [
        (4, 0, 0.125),
        (0, 4, 0.125),
        (0, 0, 1.0),
        (1, 0, 1.0),
        (6, 0, 0.03125),
        (5, 5, 1.0),
        (10, 2, 158 / 4096),
        (2, 10, 158 / 4096),
    ],
)
def test_mcnemar_exact_hand_values(a_only, b_only, expected):
    a, b = _series(a_only, b_only, 50, 146 - a_only - b_only)
    assert mcnemar_exact(a, b) == (a_only, b_only, pytest.approx(expected, rel=1e-12, abs=0))


@pytest.mark.unit
def test_four_one_sided_disagreements_are_not_significant_although_the_bootstrap_excludes_zero():
    a, b = _series(4, 0, 100, 96)
    _, lo, _ = paired_bootstrap_diff(a, b, RESAMPLES, seed=7)
    assert lo > 0.0
    assert mcnemar_exact(a, b) == (4, 0, 0.125)
    more_a, more_b = _series(4, 0, 500, 496)
    assert mcnemar_exact(more_a, more_b) == (4, 0, 0.125)


@pytest.mark.property
@given(st.integers(0, 60), st.integers(0, 60), st.integers(0, 30), st.integers(0, 30), st.randoms(use_true_random=False))
def test_mcnemar_exact_equals_the_two_sided_binomial_tail(a_only, b_only, both, neither, shuffler):
    assume(a_only + b_only + both + neither > 0)
    a, b = _series(a_only, b_only, both, neither)
    order = list(range(len(a)))
    shuffler.shuffle(order)
    result = mcnemar_exact([a[index] for index in order], [b[index] for index in order])
    assert result[:2] == (a_only, b_only)
    assert result[2] == pytest.approx(float(_exact_mcnemar(a_only, b_only)), rel=1e-12, abs=0)
    assert type(result) is tuple
    assert type(result[0]) is int and type(result[1]) is int and type(result[2]) is float


@pytest.mark.unit
def test_mcnemar_exact_with_many_disagreements_stays_finite_and_exact():
    a, b = _series(700, 600, 0, 0)
    a_only, b_only, p_value = mcnemar_exact(a, b)
    assert (a_only, b_only) == (700, 600)
    assert p_value == pytest.approx(float(_exact_mcnemar(700, 600)), rel=1e-9, abs=0)
    assert 0.0 < p_value < 1.0


@pytest.mark.unit
def test_mcnemar_exact_accepts_numpy_boolean_arrays():
    a, b = _series(6, 0, 3, 3)
    assert mcnemar_exact(np.array(a), np.array(b)) == (6, 0, 0.03125)


class _RowsWithAnotherArrayView(list):
    def __array__(self, dtype=None, copy=None):
        return np.ones(len(self), dtype=bool)


class _TupleWithAnotherArrayView(tuple):
    def __array__(self, dtype=None, copy=None):
        return np.zeros(len(self), dtype=bool)


@pytest.mark.unit
def test_paired_functions_compute_from_the_elements_they_validated():
    ties = [False] * 6
    disguised = _RowsWithAnotherArrayView(ties)
    assert mcnemar_exact(disguised, ties) == (0, 0, 1.0)
    assert mcnemar_exact(ties, disguised) == (0, 0, 1.0)
    assert paired_bootstrap_diff(disguised, ties, 8, seed=7) == (0.0, 0.0, 0.0)
    assert paired_bootstrap_diff(ties, disguised, 8, seed=7) == (0.0, 0.0, 0.0)
    wins = _TupleWithAnotherArrayView([True] * 6)
    assert mcnemar_exact(wins, ties) == (6, 0, 0.03125)
    assert paired_bootstrap_diff(wins, ties, 8, seed=7) == (1.0, 1.0, 1.0)


@pytest.mark.unit
def test_paired_functions_take_one_pass_over_an_iterator():
    a, b = _series(6, 0, 3, 3)
    assert mcnemar_exact(iter(a), iter(b)) == (6, 0, 0.03125)
    assert mcnemar_exact((value for value in a), b) == (6, 0, 0.03125)
    assert paired_bootstrap_diff(iter(a), iter(b), 8, seed=7) == paired_bootstrap_diff(a, b, 8, seed=7)


@pytest.mark.unit
@pytest.mark.parametrize(
    "a_only, b_only, expected",
    [
        (1073, 0, 2.0**-1072),
        (1074, 0, 2.0**-1073),
        (1075, 0, 5e-324),
        (1076, 0, 0.0),
        (1077, 0, 0.0),
        (0, 1075, 5e-324),
        (1085, 1, 5e-324),
        (1086, 1, 0.0),
        (1022, 0, 2.0**-1021),
    ],
)
def test_mcnemar_exact_is_the_exact_probability_rounded_to_the_nearest_float(a_only, b_only, expected):
    a, b = _series(a_only, b_only, 0, 0)
    result = mcnemar_exact(a, b)
    assert result[:2] == (a_only, b_only)
    assert result[2] == expected
    assert result[2] == float(_exact_mcnemar(a_only, b_only))


@pytest.mark.unit
@pytest.mark.parametrize("seed", [5, 6])
def test_bootstrap_bounds_for_balanced_disagreements_at_fixed_seeds(seed):
    assert paired_bootstrap_diff(BALANCED_A, BALANCED_B, RESAMPLES, seed=seed) == pytest.approx((0.0, -0.07, 0.07), abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("function", [lambda a, b: paired_bootstrap_diff(a, b, 8, seed=7), mcnemar_exact])
def test_paired_functions_validate_the_single_pass_they_compute_from(function):
    with pytest.raises(TypeError):
        function(iter([2, True]), iter([False, False]))
    with pytest.raises(TypeError):
        function([True, False], (value for value in [False, "no"]))
    with pytest.raises(ValueError):
        function(iter([True, False]), iter([True]))
    with pytest.raises(ValueError):
        function(iter([]), iter([]))


PAIRED_FUNCTIONS = [lambda a, b: paired_bootstrap_diff(a, b, 8, seed=7), mcnemar_exact]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("a_only", "b_only", "expected"),
    [
        (91, 109, 0.22924659725971577),
        (109, 91, 0.22924659725971577),
        (10, 2, 0.03857421875),
        (5000, 5300, 0.003215819673645239),
    ],
)
def test_mcnemar_exact_is_correctly_rounded_in_the_normal_range(a_only, b_only, expected):
    a, b = _series(a_only, b_only, 3, 4)
    assert mcnemar_exact(a, b) == (a_only, b_only, expected)


@pytest.mark.property
@given(st.integers(0, 400), st.integers(0, 400))
def test_mcnemar_exact_equals_the_exact_fraction_rounded_once(a_only, b_only):
    assume(a_only + b_only > 0)
    a, b = _series(a_only, b_only, 0, 0)
    assert mcnemar_exact(a, b)[2] == float(_exact_mcnemar(a_only, b_only))


@pytest.mark.unit
def test_mcnemar_exact_with_ten_thousand_disagreements_takes_under_a_second():
    a, b = _series(5300, 5000, 0, 0)
    first = np.array(a)
    second = np.array(b)
    durations = []
    for _ in range(3):
        started = time.perf_counter()
        result = mcnemar_exact(first, second)
        durations.append(time.perf_counter() - started)
    assert result == (5300, 5000, 0.003215819673645239)
    assert min(durations) < 1.0


@pytest.mark.unit
def test_mcnemar_exact_with_one_hundred_thousand_pairs_takes_under_five_seconds():
    a, b = _series(50500, 49500, 0, 0)
    started = time.perf_counter()
    a_only, b_only, p_value = mcnemar_exact(np.array(a), np.array(b))
    duration = time.perf_counter() - started
    assert (a_only, b_only) == (50500, 49500)
    assert 0.0015 < p_value < 0.0017
    assert duration < 5.0


@pytest.mark.unit
def test_paired_functions_accept_numpy_boolean_scalars_as_elements():
    wins = [np.True_] * 6
    losses = [np.bool_(False)] * 6
    mixed = [True, np.True_, True, np.True_, True, np.True_]
    assert mcnemar_exact(wins, losses) == (6, 0, 0.03125)
    assert mcnemar_exact(losses, mixed) == (0, 6, 0.03125)
    assert mcnemar_exact(list(np.array([True] * 6)), tuple(np.array([False] * 6))) == (6, 0, 0.03125)
    assert paired_bootstrap_diff(wins, losses, 8, seed=7) == (1.0, 1.0, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize("function", PAIRED_FUNCTIONS)
def test_paired_functions_do_not_modify_or_keep_a_numpy_input(function):
    first = np.array([True, False, True, True, False, True])
    second = np.array([False, False, True, False, True, True])
    kept_first, kept_second = first.copy(), second.copy()
    function(first, second)
    assert np.array_equal(first, kept_first)
    assert np.array_equal(second, kept_second)


@pytest.mark.unit
@pytest.mark.parametrize("function", PAIRED_FUNCTIONS)
@pytest.mark.parametrize(
    "view",
    [
        np.broadcast_to(np.bool_(True), (1, 2**62)),
        np.broadcast_to(np.bool_(True), (2**62,)),
        np.broadcast_to(np.bool_(True), (10**7 + 1,)),
    ],
    ids=["two_dimensional", "one_dimensional_huge", "one_over_the_limit"],
)
def test_an_array_of_the_wrong_shape_or_size_is_rejected_promptly(function, view):
    with pytest.raises(ValueError):
        function(view, [False])
    with pytest.raises(ValueError):
        function([False], view)
    with pytest.raises(ValueError):
        function(view, view)


@pytest.mark.unit
def test_paired_functions_accept_ten_million_pairs_and_reject_one_more():
    at_limit = np.broadcast_to(np.bool_(True), (10**7,))
    assert mcnemar_exact(at_limit, at_limit) == (0, 0, 1.0)
    with pytest.raises(ValueError):
        mcnemar_exact([True] * (10**7 + 1), [True] * (10**7 + 1))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (7, (0.1, -0.20125, 0.4)),
        (2**32 + 7, (0.1, -0.2025, 0.35125)),
        (2**64 + 7, (0.1, -0.25125, 0.45)),
        (2**32, (0.1, -0.20375, 0.40125)),
        (0, (0.1, -0.25125, 0.35375)),
    ],
)
def test_bootstrap_uses_every_bit_of_the_seed(seed, expected):
    a, b = _series(7, 5, 4, 4)
    assert paired_bootstrap_diff(a, b, 40, seed=seed) == pytest.approx(expected, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("function", PAIRED_FUNCTIONS)
def test_an_endless_or_overlong_iterator_is_rejected_after_the_limit_is_passed(function):
    with pytest.raises(ValueError):
        function(itertools.repeat(True, sys.maxsize), [False])
    with pytest.raises(ValueError):
        function([False], itertools.repeat(True))
    with pytest.raises(ValueError):
        function(itertools.repeat(False, 10**7 + 1), itertools.repeat(False, 10**7 + 1))


@pytest.mark.unit
@pytest.mark.parametrize("resamples", [10**6 + 1, 10**9, 2**56, 10**400])
def test_bootstrap_rejects_resamples_above_one_million(resamples):
    with pytest.raises(ValueError):
        paired_bootstrap_diff([True], [False], resamples, seed=7)


@pytest.mark.slow
def test_bootstrap_accepts_one_million_resamples():
    assert paired_bootstrap_diff([True], [False], 10**6, seed=7) == (1.0, 1.0, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize("function", PAIRED_FUNCTIONS)
@pytest.mark.parametrize(
    "array",
    [
        np.array([b"a", b"b"]),
        np.array(["a", "b"]),
        np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[s]"),
        np.array([1.0, 0.0]),
        np.array([1, 0], dtype=np.int8),
        np.array([True, False], dtype=object),
    ],
    ids=["bytes", "text", "datetime", "float", "int8", "object"],
)
def test_paired_functions_reject_an_array_that_is_not_boolean_dtype(function, array):
    with pytest.raises(TypeError):
        function(array, np.array([True, False]))
    with pytest.raises(TypeError):
        function(np.array([True, False]), array)


@pytest.mark.unit
@pytest.mark.parametrize("z", [1e-6, 1.96, 10, 10.0])
@pytest.mark.parametrize(("successes", "trials"), [(-1, 10), (-1, 1), (-2, 10**6), (11, 10), (2, 1)])
def test_wilson_rejects_counts_outside_the_trials_at_every_z(successes, trials, z):
    with pytest.raises(ValueError):
        wilson_interval(successes, trials, z)


@pytest.mark.unit
@pytest.mark.parametrize("function", PAIRED_FUNCTIONS)
def test_paired_functions_reject_a_first_series_shorter_than_the_second(function):
    with pytest.raises(ValueError):
        function([True], [True, False])
    with pytest.raises(ValueError):
        function(np.array([True]), np.array([True, False]))
    with pytest.raises(ValueError):
        function(iter([True]), [True, False, True])


@pytest.mark.unit
def test_an_iterator_of_exactly_ten_million_observations_is_accepted():
    at_limit = np.broadcast_to(np.bool_(True), (10**7,))
    assert mcnemar_exact(itertools.repeat(True, 10**7), at_limit) == (0, 0, 1.0)
