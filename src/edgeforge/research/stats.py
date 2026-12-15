"""Statistics for EdgeForge experiments (docs/research, ADR 0020).

What the research methodology asks for:

- medians with 95% bootstrap confidence intervals;
- the coefficient of variation, to decide whether five repeats are enough;
- paired Wilcoxon signed-rank tests with Holm correction across the comparisons of one
  hypothesis;
- effect sizes: the median paired difference with its interval, and the matched-pairs
  rank-biserial correlation;
- the device-level cluster bootstrap: with one physical unit per device model, devices,
  not runs, are the unit of analysis, so intervals resample whole devices.

Every function rejects empty, non-finite or mismatched input rather than returning a
misleading number. Resampling is seeded, so results are reproducible.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats as scipy_stats

FloatArray = npt.NDArray[np.float64]
Statistic = Callable[[FloatArray], float]

DEFAULT_RESAMPLES = 10_000
MIN_RESAMPLES = 1_000


@dataclass(frozen=True)
class Interval:
    """A point estimate with a two-sided confidence interval."""

    estimate: float
    low: float
    high: float
    confidence: float


@dataclass(frozen=True)
class WilcoxonResult:
    """Result of a paired, two-sided Wilcoxon signed-rank test."""

    statistic: float
    p_value: float
    n: int
    """Number of pairs, including pairs with zero difference."""
    rank_biserial: float
    """Matched-pairs rank-biserial correlation, in [-1, 1]; positive means x > y."""


def _as_array(values: Sequence[float], name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional"
        raise ValueError(msg)
    if array.size == 0:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} must contain only finite numbers"
        raise ValueError(msg)
    return array


def _check_confidence(confidence: float) -> None:
    if not 0 < confidence < 1:
        msg = f"confidence must be in (0, 1), got {confidence}"
        raise ValueError(msg)


def _check_resamples(resamples: int) -> None:
    if resamples < MIN_RESAMPLES:
        msg = f"resamples must be at least {MIN_RESAMPLES}, got {resamples}"
        raise ValueError(msg)


def median(values: FloatArray) -> float:
    """Median of a non-empty array."""
    return float(np.median(values))


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Sample standard deviation divided by the mean (needs 2+ values, positive mean)."""
    array = _as_array(values, "values")
    if array.size < 2:  # noqa: PLR2004
        msg = "the coefficient of variation needs at least 2 values"
        raise ValueError(msg)
    mean = float(np.mean(array))
    if mean <= 0:
        msg = f"the coefficient of variation needs a positive mean, got {mean}"
        raise ValueError(msg)
    return float(np.std(array, ddof=1)) / mean


def _percentile_interval(estimate: float, replicates: FloatArray, confidence: float) -> Interval:
    alpha = (1 - confidence) / 2
    low, high = np.quantile(replicates, [alpha, 1 - alpha])
    return Interval(estimate=estimate, low=float(low), high=float(high), confidence=confidence)


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Statistic = median,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int,
) -> Interval:
    """Percentile bootstrap interval of ``statistic`` over independent ``values``.

    Use it only where the values are independent units (for example per-model medians
    on one device); for repeated runs of the same unit, reduce them first.
    """
    array = _as_array(values, "values")
    _check_confidence(confidence)
    _check_resamples(resamples)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    replicates = np.array([statistic(array[row]) for row in indices], dtype=np.float64)
    return _percentile_interval(statistic(array), replicates, confidence)


def cluster_bootstrap_ci(
    clusters: Mapping[str, Sequence[float]],
    *,
    statistic: Statistic = median,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int,
) -> Interval:
    """Bootstrap interval that resamples whole clusters (devices), not observations.

    Each replicate draws as many clusters as there are, with replacement, pools their
    observations and applies ``statistic``. With few clusters (the lab has one unit per
    device model, three at first) the interval is coarse and can be no wider than the
    spread between clusters: report it as exploratory, alongside per-cluster results.
    """
    if not clusters:
        msg = "clusters must not be empty"
        raise ValueError(msg)
    arrays = [_as_array(values, f"cluster {name!r}") for name, values in sorted(clusters.items())]
    _check_confidence(confidence)
    _check_resamples(resamples)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(arrays), size=(resamples, len(arrays)))
    replicates = np.array(
        [statistic(np.concatenate([arrays[i] for i in row])) for row in picks], dtype=np.float64
    )
    return _percentile_interval(statistic(np.concatenate(arrays)), replicates, confidence)


def median_paired_difference(
    x: Sequence[float],
    y: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int,
) -> Interval:
    """Median of ``x - y`` over pairs, with a bootstrap interval over pairs."""
    differences = _paired_differences(x, y)
    return bootstrap_ci(differences.tolist(), confidence=confidence, resamples=resamples, seed=seed)


def _paired_differences(x: Sequence[float], y: Sequence[float]) -> FloatArray:
    first = _as_array(x, "x")
    second = _as_array(y, "y")
    if first.size != second.size:
        msg = f"x and y must pair up: {first.size} vs {second.size} values"
        raise ValueError(msg)
    return first - second


def rank_biserial(x: Sequence[float], y: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation of ``x - y``.

    (sum of ranks of positive differences - sum of ranks of negative differences) /
    sum of all ranks, ranking absolute differences with ties averaged and zero
    differences dropped. 1 means every pair has x > y; 0 if every difference is zero.
    """
    differences = _paired_differences(x, y)
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = scipy_stats.rankdata(np.abs(nonzero))
    total = float(np.sum(ranks))
    positive = float(np.sum(ranks[nonzero > 0]))
    negative = float(np.sum(ranks[nonzero < 0]))
    return (positive - negative) / total


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> WilcoxonResult:
    """Paired, two-sided Wilcoxon signed-rank test of ``x`` against ``y``.

    Zero differences are kept in the ranking (Pratt's method), so pairs where the methods
    tie are not silently discarded. SciPy picks the exact distribution for small samples
    without ties or zeros and the normal approximation otherwise. If every difference is
    zero there is no evidence of a difference and the p-value is 1.
    """
    differences = _paired_differences(x, y)
    n = int(differences.size)
    if np.all(differences == 0):
        return WilcoxonResult(statistic=0.0, p_value=1.0, n=n, rank_biserial=0.0)
    result = scipy_stats.wilcoxon(differences, zero_method="pratt", alternative="two-sided")
    p_value = float(result.pvalue)
    if math.isnan(p_value):
        msg = "the Wilcoxon test is undefined for these differences"
        raise ValueError(msg)
    return WilcoxonResult(
        statistic=float(result.statistic),
        p_value=min(1.0, p_value),
        n=n,
        rank_biserial=rank_biserial(x, y),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order.

    The k-th smallest p-value of m is multiplied by (m - k + 1); adjusted values are
    made non-decreasing in that order and capped at 1. Reject where adjusted < alpha.
    """
    array = _as_array(p_values, "p_values")
    if np.any((array < 0) | (array > 1)):
        msg = "p-values must be in [0, 1]"
        raise ValueError(msg)
    m = array.size
    order = np.argsort(array, kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, float(array[index]) * (m - position)))
        adjusted[index] = running
    return adjusted.tolist()


def compare_paired(
    x: Sequence[float],
    y: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int,
) -> tuple[WilcoxonResult, Interval]:
    """Wilcoxon test and median paired difference with its interval, for one comparison."""
    return (
        wilcoxon_signed_rank(x, y),
        median_paired_difference(x, y, confidence=confidence, resamples=resamples, seed=seed),
    )
