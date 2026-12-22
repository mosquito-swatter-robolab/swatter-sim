import itertools
import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

MAX_SERIES_LENGTH = 10**7
MAX_RESAMPLES = 10**6


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if type(successes) is not int or type(trials) is not int:
        raise TypeError("successes and trials must be plain int")
    if type(z) is not int and type(z) is not float:
        raise TypeError("z must be a plain int or float")
    if trials <= 0:
        raise ValueError("trials must be positive")
    if trials > 10**12:
        raise ValueError("trials must be at most 10**12")
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between 0 and trials inclusive")
    if not 1e-6 <= z <= 10:
        raise ValueError("z must satisfy 1e-6 <= z <= 10")
    z_value = float(z)
    z_squared = z_value * z_value
    root_term = math.sqrt(z_squared + 4 * successes * (trials - successes) / trials)
    upper_denominator = 2.0 * (trials + z_squared)
    upper_bound = (2.0 * successes + z_squared + z_value * root_term) / upper_denominator
    lower_bound = 0.0
    if successes > 0:
        lower_bound = 2 * successes * successes / trials / (2.0 * successes + z_squared + z_value * root_term)
    proportion = successes / trials
    lower_bound = min(max(lower_bound, 0.0), proportion)
    upper_bound = max(min(upper_bound, 1.0), proportion)
    return (lower_bound, upper_bound)


def _boolean_series(series: Iterable[bool] | NDArray[np.bool_]) -> NDArray[np.bool_]:
    if isinstance(series, np.ndarray):
        if type(series) is not np.ndarray:
            raise TypeError("numpy series must be exactly numpy.ndarray")
        if series.dtype != np.bool_:
            raise TypeError("numpy series must have boolean dtype")
        if series.ndim != 1:
            raise ValueError("paired series must be one-dimensional")
        if series.size > MAX_SERIES_LENGTH:
            raise ValueError("paired series must have at most 10**7 observations")
        return series
    elements = tuple(itertools.islice(series, MAX_SERIES_LENGTH + 1))
    if not all(type(element) is bool or type(element) is np.bool_ for element in elements):
        raise TypeError("series elements must be bool")
    if len(elements) > MAX_SERIES_LENGTH:
        raise ValueError("paired series must have at most 10**7 observations")
    return np.array(elements, dtype=np.bool_)


def _paired_boolean_series(
    a: Iterable[bool] | NDArray[np.bool_],
    b: Iterable[bool] | NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    first = _boolean_series(a)
    second = _boolean_series(b)
    if first.shape[0] != second.shape[0]:
        raise ValueError("paired series must have equal length")
    if first.shape[0] == 0:
        raise ValueError("paired series must not be empty")
    return first, second


def paired_bootstrap_diff(
    a: Iterable[bool],
    b: Iterable[bool],
    resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    first, second = _paired_boolean_series(a, b)
    if type(resamples) is not int or type(seed) is not int:
        raise TypeError("resamples and seed must be plain int")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if resamples > MAX_RESAMPLES:
        raise ValueError("resamples must be at most 10**6")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    pair_count = first.shape[0]
    differences: NDArray[np.int64] = first.astype(np.int64) - second.astype(np.int64)
    generator = np.random.default_rng(seed)
    resampled_means: NDArray[np.float64] = np.empty(resamples, dtype=np.float64)
    for resample_index in range(resamples):
        drawn_indices = generator.integers(0, pair_count, size=pair_count)
        resampled_means[resample_index] = differences[drawn_indices].mean()
    lower_percentile, upper_percentile = np.percentile(resampled_means, [2.5, 97.5])
    observed_mean = float(differences.mean())
    return (observed_mean, float(lower_percentile), float(upper_percentile))


def mcnemar_exact(
    a: Iterable[bool],
    b: Iterable[bool],
) -> tuple[int, int, float]:
    first, second = _paired_boolean_series(a, b)
    a_only = int(np.count_nonzero(first & ~second))
    b_only = int(np.count_nonzero(second & ~first))
    discordant_count = a_only + b_only
    if discordant_count == 0:
        return (a_only, b_only, 1.0)
    tail_count = 0
    coefficient = 1
    for count in range(min(a_only, b_only) + 1):
        tail_count += coefficient
        coefficient = coefficient * (discordant_count - count) // (count + 1)
    p_value = min(1.0, 2 * tail_count / 2**discordant_count)
    return (a_only, b_only, float(p_value))
