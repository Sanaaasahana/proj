from __future__ import annotations

import pytest

from edgeforge.agent.microbench import copy_bandwidth, matmul_gflops, run_microbenchmarks


def test_matmul_reports_median_of_positive_samples() -> None:
    result = matmul_gflops(size=64, repeats=3)
    assert result.name == "matmul_f32"
    assert result.unit == "GFLOP/s"
    assert len(result.samples) == 3
    assert all(s > 0 for s in result.samples)
    assert min(result.samples) <= result.median <= max(result.samples)
    assert result.parameters == {"size": 64, "repeats": 3}


def test_copy_bandwidth_reports_positive_samples() -> None:
    result = copy_bandwidth(megabytes=1, repeats=2)
    assert result.unit == "GB/s"
    assert len(result.samples) == 2
    assert result.median > 0


def test_default_suite_runs_both() -> None:
    assert [m.name for m in run_microbenchmarks(repeats=1)] == ["matmul_f32", "memory_copy"]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: matmul_gflops(size=0), "size"),
        (lambda: matmul_gflops(size=8, repeats=0), "repeats"),
        (lambda: copy_bandwidth(megabytes=0), "megabytes"),
        (lambda: copy_bandwidth(megabytes=1, repeats=0), "repeats"),
    ],
)
def test_invalid_parameters_are_rejected(call: object, message: str) -> None:
    assert callable(call)
    with pytest.raises(ValueError, match=message):
        call()
