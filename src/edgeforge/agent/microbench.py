"""Short CPU microbenchmarks reported alongside discovery.

They give a first, rough speed figure for a device (dense float32 matrix multiply and
memory copy bandwidth) in about a second. They are not part of the fingerprint:
measured numbers vary from run to run, and the fingerprint must not. They are not
benchmark results either; those come from the runner under a manifest.

NumPy uses its default BLAS thread count, so the matmul figure is for all cores.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

import numpy as np

DEFAULT_REPEATS: Final = 5
DEFAULT_MATMUL_SIZE: Final = 512
DEFAULT_COPY_MEGABYTES: Final = 64


@dataclass(frozen=True)
class Microbenchmark:
    """The median of ``repeats`` timed runs, after one untimed warm-up run."""

    name: str
    unit: str
    median: float
    samples: tuple[float, ...]
    parameters: dict[str, int] = field(default_factory=dict)


def _timed(work: Callable[[], object], repeats: int) -> tuple[float, ...]:
    if repeats < 1:
        msg = "repeats must be at least 1"
        raise ValueError(msg)
    work()  # Warm-up: page faults, BLAS thread start-up, caches.
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        durations.append(time.perf_counter() - start)
    return tuple(durations)


def matmul_gflops(
    size: int = DEFAULT_MATMUL_SIZE, repeats: int = DEFAULT_REPEATS
) -> Microbenchmark:
    """float32 ``size`` x ``size`` matrix multiply, in GFLOP/s (2 n^3 operations)."""
    if size < 1:
        msg = "size must be at least 1"
        raise ValueError(msg)
    rng = np.random.default_rng(0)
    a = rng.random((size, size), dtype=np.float32)
    b = rng.random((size, size), dtype=np.float32)
    out = np.empty((size, size), dtype=np.float32)
    durations = _timed(lambda: np.matmul(a, b, out=out), repeats)
    flops = 2.0 * size**3
    samples = tuple(flops / d / 1e9 for d in durations)
    return Microbenchmark(
        name="matmul_f32",
        unit="GFLOP/s",
        median=statistics.median(samples),
        samples=samples,
        parameters={"size": size, "repeats": repeats},
    )


def copy_bandwidth(
    megabytes: int = DEFAULT_COPY_MEGABYTES, repeats: int = DEFAULT_REPEATS
) -> Microbenchmark:
    """Copy of a ``megabytes`` MiB buffer, in GB/s counting read plus write (as STREAM)."""
    if megabytes < 1:
        msg = "megabytes must be at least 1"
        raise ValueError(msg)
    nbytes = megabytes * 1024 * 1024
    source = np.ones(nbytes, dtype=np.uint8)
    target = np.empty_like(source)
    durations = _timed(lambda: np.copyto(target, source), repeats)
    samples = tuple(2.0 * nbytes / d / 1e9 for d in durations)
    return Microbenchmark(
        name="memory_copy",
        unit="GB/s",
        median=statistics.median(samples),
        samples=samples,
        parameters={"megabytes": megabytes, "repeats": repeats},
    )


def run_microbenchmarks(repeats: int = DEFAULT_REPEATS) -> tuple[Microbenchmark, ...]:
    """All microbenchmarks with their default sizes."""
    return (matmul_gflops(repeats=repeats), copy_bandwidth(repeats=repeats))
