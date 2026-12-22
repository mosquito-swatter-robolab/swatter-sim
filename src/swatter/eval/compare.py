from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt

from swatter.eval.runner import Report, paired_hits
from swatter.eval.stats import mcnemar_exact, paired_bootstrap_diff, wilson_interval

NON_INFERIORITY_Z: float = 1.959963984540054


@dataclass(frozen=True)
class Comparison:
    episodes: int
    first_hit_rate: float
    first_hit_rate_ci: tuple[float, float]
    second_hit_rate: float
    second_hit_rate_ci: tuple[float, float]
    first_only: int
    second_only: int
    p_value: float
    difference: float
    difference_ci: tuple[float, float]


def compare(first: Report, second: Report, resamples: int = 10_000, seed: int = 0) -> Comparison:
    first_series, second_series = paired_hits(first, second)
    episodes = len(first_series)
    first_count = sum(first_series)
    second_count = sum(second_series)
    first_ci = wilson_interval(first_count, episodes)
    second_ci = wilson_interval(second_count, episodes)
    first_only, second_only, p_value = mcnemar_exact(first_series, second_series)
    difference, lower, upper = paired_bootstrap_diff(first_series, second_series, resamples, seed)
    return Comparison(
        episodes, first_count / episodes, first_ci, second_count / episodes, second_ci,
        first_only, second_only, p_value, difference, (lower, upper),
    )


def beats(comparison: Comparison, alpha: float = 0.05) -> bool:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    return comparison.first_only > comparison.second_only and comparison.p_value < alpha


def non_inferiority_z(first_only: int, second_only: int, episodes: int, tolerance: float) -> float:
    if not 0 < tolerance < 1:
        raise ValueError("tolerance must be between zero and one")
    if first_only < 0 or second_only < 0 or episodes < 1 or first_only + second_only > episodes:
        raise ValueError("counts must fit the episodes")
    spread = tolerance * (1 - tolerance)
    linear = 4 * episodes * tolerance - (first_only + second_only) - tolerance * (
        2 * episodes - first_only + second_only
    )
    root = sqrt(linear * linear + 8 * episodes * first_only * spread)
    if linear > 0:
        excess = 2 * first_only * spread / (linear + root)
    else:
        excess = (root - linear) / (4 * episodes)
    variance = episodes * (2 * excess + spread)
    return (first_only - second_only + episodes * tolerance) / sqrt(variance)


def non_inferior(comparison: Comparison, tolerance: float) -> bool:
    return non_inferiority_z(comparison.first_only, comparison.second_only, comparison.episodes, tolerance) > NON_INFERIORITY_Z


def holm(p_values: Sequence[float], alpha: float = 0.05) -> tuple[bool, ...]:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not all(0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be between zero and one")
    decisions = [False] * len(p_values)
    for rank, index in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        if not p_values[index] < alpha / (len(p_values) - rank):
            break
        decisions[index] = True
    return tuple(decisions)


def format_p(p_value: float) -> str:
    if not 0 <= p_value <= 1:
        raise ValueError("p-value must be between zero and one")
    return "< 1e-300" if p_value < 1e-300 else format(p_value, ".3g")


def lock_delay_summary(report: Report) -> tuple[float | None, int]:
    delays = [
        result.lock_tick - result.first_mic_tick
        for result in report.results
        if result.lock_tick is not None and result.first_mic_tick is not None
    ]
    return (sum(delays) / len(delays), len(delays)) if delays else (None, 0)
