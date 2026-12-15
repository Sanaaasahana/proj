"""Statistics helpers, checked against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from edgeforge.research.stats import (
    MIN_RESAMPLES,
    bootstrap_ci,
    cluster_bootstrap_ci,
    coefficient_of_variation,
    compare_paired,
    holm,
    median_paired_difference,
    rank_biserial,
    wilcoxon_signed_rank,
)

# -- coefficient of variation ----------------------------------------------------------


def test_coefficient_of_variation() -> None:
    assert coefficient_of_variation([10.0, 10.0, 10.0]) == 0.0
    assert coefficient_of_variation([1.0, 2.0, 3.0]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([], "empty"),
        ([1.0], "at least 2"),
        ([1.0, -1.0], "positive mean"),
        ([1.0, math.nan], "finite"),
    ],
)
def test_coefficient_of_variation_rejects(values: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        coefficient_of_variation(values)


# -- Holm --------------------------------------------------------------------------------


def test_holm_matches_hand_computation() -> None:
    # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> made monotone: 0.06.
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_keeps_single_value() -> None:
    assert holm([0.5, 0.6]) == [1.0, 1.0]
    assert holm([0.2]) == [0.2]


@pytest.mark.parametrize(
    ("values", "match"),
    [([], "empty"), ([1.5], r"\[0, 1\]"), ([-0.1], r"\[0, 1\]"), ([math.nan], "finite")],
)
def test_holm_rejects(values: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        holm(values)


# -- Wilcoxon and effect size ----------------------------------------------------------


def test_wilcoxon_exact_when_all_pairs_favour_x() -> None:
    x = [11.0, 12.0, 13.5, 14.0, 15.25, 16.0]
    y = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    result = wilcoxon_signed_rank(x, y)
    # Exact two-sided p for n = 6 with every rank positive: 2 / 2**6.
    assert result.p_value == pytest.approx(2 / 64)
    assert result.n == 6
    assert result.rank_biserial == 1.0


def test_wilcoxon_is_symmetric() -> None:
    x = [1.0, 2.5, 3.0, 4.75, 2.0, 6.0, 1.5]
    y = [1.5, 2.0, 3.5, 3.0, 2.25, 4.0, 0.5]
    forward = wilcoxon_signed_rank(x, y)
    backward = wilcoxon_signed_rank(y, x)
    assert forward.p_value == pytest.approx(backward.p_value)
    assert forward.rank_biserial == pytest.approx(-backward.rank_biserial)


def test_wilcoxon_with_identical_inputs_finds_nothing() -> None:
    result = wilcoxon_signed_rank([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert result.p_value == 1.0
    assert result.rank_biserial == 0.0


def test_wilcoxon_keeps_zero_differences() -> None:
    result = wilcoxon_signed_rank([1.0, 2.0, 3.0, 5.0, 6.0], [1.0, 1.0, 1.0, 1.0, 1.0])
    assert result.n == 5
    assert 0 < result.p_value <= 1


def test_rank_biserial_by_hand() -> None:
    # Differences 3, -1, 2 -> ranks 3, 1, 2 -> (3 + 2 - 1) / 6.
    assert rank_biserial([4.0, 1.0, 5.0], [1.0, 2.0, 3.0]) == pytest.approx(4 / 6)


@pytest.mark.parametrize(
    ("x", "y", "match"),
    [([1.0, 2.0], [1.0], "pair up"), ([], [], "empty"), ([1.0, math.inf], [1.0, 2.0], "finite")],
)
def test_paired_inputs_are_checked(x: list[float], y: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        wilcoxon_signed_rank(x, y)


# -- bootstrap ---------------------------------------------------------------------------


def test_bootstrap_is_reproducible_and_contains_estimate() -> None:
    values = [float(v) for v in np.random.default_rng(1).normal(20, 2, size=40)]
    first = bootstrap_ci(values, seed=7, resamples=2000)
    second = bootstrap_ci(values, seed=7, resamples=2000)
    assert first == second
    assert first.low <= first.estimate <= first.high
    assert first.confidence == 0.95
    assert bootstrap_ci(values, seed=8, resamples=2000) != first


def test_bootstrap_of_constant_data_is_a_point() -> None:
    interval = bootstrap_ci([5.0, 5.0, 5.0], seed=0, resamples=MIN_RESAMPLES)
    assert (interval.low, interval.estimate, interval.high) == (5.0, 5.0, 5.0)


def test_bootstrap_interval_narrows_with_more_data() -> None:
    rng = np.random.default_rng(3)
    small = bootstrap_ci([float(v) for v in rng.normal(0, 1, 10)], seed=0, resamples=2000)
    large = bootstrap_ci([float(v) for v in rng.normal(0, 1, 1000)], seed=0, resamples=2000)
    assert (large.high - large.low) < (small.high - small.low)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"confidence": 1.0}, "confidence"),
        ({"confidence": 0.0}, "confidence"),
        ({"resamples": 999}, "resamples"),
    ],
)
def test_bootstrap_arguments_are_checked(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bootstrap_ci([1.0, 2.0], seed=0, **kwargs)  # type: ignore[arg-type]


def test_cluster_bootstrap_resamples_devices_not_runs() -> None:
    # Many identical runs per device: a run-level bootstrap would give a tiny interval;
    # resampling devices must span the device-to-device spread.
    clusters = {"laptop": [10.0] * 50, "pi": [30.0] * 50, "rtx": [20.0] * 50}
    device_level = cluster_bootstrap_ci(clusters, seed=0, resamples=2000)
    run_level = bootstrap_ci([v for vs in clusters.values() for v in vs], seed=0, resamples=2000)
    assert device_level.estimate == 20.0
    assert device_level.low == 10.0
    assert device_level.high == 30.0
    assert (run_level.high - run_level.low) < (device_level.high - device_level.low)


def test_cluster_bootstrap_does_not_depend_on_mapping_order() -> None:
    a = cluster_bootstrap_ci({"a": [1.0, 2.0], "b": [5.0]}, seed=4, resamples=MIN_RESAMPLES)
    b = cluster_bootstrap_ci({"b": [5.0], "a": [1.0, 2.0]}, seed=4, resamples=MIN_RESAMPLES)
    assert a == b


@pytest.mark.parametrize(
    ("clusters", "match"),
    [
        ({}, "must not be empty"),
        ({"pi": []}, "'pi' must not be empty"),
        ({"pi": [math.nan]}, "finite"),
    ],
)
def test_cluster_bootstrap_rejects(clusters: dict[str, list[float]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        cluster_bootstrap_ci(clusters, seed=0)


def test_median_paired_difference_and_compare() -> None:
    x = [12.0, 14.0, 11.0, 15.0, 13.0]
    y = [10.0, 10.0, 10.0, 10.0, 10.0]
    interval = median_paired_difference(x, y, seed=0, resamples=MIN_RESAMPLES)
    assert interval.estimate == 3.0
    assert 1.0 <= interval.low <= interval.high <= 5.0
    test, effect = compare_paired(x, y, seed=0, resamples=MIN_RESAMPLES)
    assert test.rank_biserial == 1.0
    assert effect == interval
