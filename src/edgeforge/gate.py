"""Phase 1 measurement gate, run on a real device (ADR 0036).

Two checks, each through the same job runner the benchmarks use:

* **Latency stability.** One model on ONNX Runtime CPU at FP32, ``repeats`` repeats,
  each in a fresh process. Passes when the coefficient of variation (sample standard
  deviation / mean) of the per-repeat p50 latency is at most ``max_cv`` (5%).
* **Memory accuracy.** A runner child allocates and writes ``allocation_mib`` MiB, and
  a control child allocates nothing. Passes when the difference between the runner's
  peak-memory readings of the two is within ``tolerance`` (5%) of the allocation. The
  control removes the interpreter (and, on Windows, the venv launcher) from the reading.

Nothing starts when free memory is below the floor, and the checks run one at a time.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from edgeforge import __version__
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.benchmark.run import run_benchmark
from edgeforge.contracts.agent import DeviceFingerprint
from edgeforge.contracts.benchmark import BenchmarkManifest, BenchmarkResult, Metric, MetricValue
from edgeforge.profile import GIB, Cell, ProfileModel, Protocol, build_manifest, free_memory_bytes
from edgeforge.research.stats import coefficient_of_variation
from edgeforge.runner import Limits, RunOutcome, TaskSpec, run_task

MIB: Final = 1024 * 1024
ALLOCATE_TARGET: Final = "edgeforge.gate:allocate_task"
PAGE_BYTES: Final = 4096
HOLD_S: Final = 1.0
"""How long the child holds the allocation, so the runner's sampling sees it."""
DEFAULT_MAX_CV: Final = 0.05
DEFAULT_TOLERANCE: Final = 0.05
DEFAULT_ALLOCATION_MIB: Final = 500
DEFAULT_REPEATS: Final = 10
DEFAULT_MIN_FREE_BYTES: Final = 3 * GIB


def allocate_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner task: hold ``mib`` MiB of written memory for :data:`HOLD_S` seconds.

    Every page is written, because untouched pages of a zeroed allocation are not
    resident and would not count.
    """
    size = int(payload["mib"]) * MIB
    hold = float(payload.get("hold_s", HOLD_S))
    buffer = bytearray(size)
    if size:
        buffer[::PAGE_BYTES] = b"\x01" * len(range(0, size, PAGE_BYTES))
    time.sleep(hold)
    return {"bytes": len(buffer), "checksum": sum(buffer[::PAGE_BYTES])}


class GateError(RuntimeError):
    """The gate cannot run here (not enough memory, runtime missing, a run failed)."""


@dataclass(frozen=True)
class CheckResult:
    """One gate check: its verdict and the numbers behind it."""

    name: str
    passed: bool
    summary: str
    data: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready view."""
        return {"name": self.name, "passed": self.passed, "summary": self.summary, **self.data}


def latency_check(result: BenchmarkResult, max_cv: float = DEFAULT_MAX_CV) -> CheckResult:
    """Judge the per-repeat p50 latencies of ``result``."""
    p50 = result.metrics.get(Metric.LATENCY_MS_P50)
    if not isinstance(p50, MetricValue) or p50.repeat_values is None:
        msg = "the benchmark has no per-repeat p50 latency"
        raise GateError(msg)
    values = list(p50.repeat_values)
    cv = coefficient_of_variation(values)
    passed = cv <= max_cv
    return CheckResult(
        name="latency_p50_cv",
        passed=passed,
        summary=(
            f"p50 CV {cv:.2%} over {len(values)} repeats (limit {max_cv:.0%}); "
            f"median p50 {p50.value:.2f} ms"
        ),
        data={"cv": cv, "max_cv": max_cv, "p50_ms_per_repeat": values, "p50_ms": p50.value},
    )


def memory_check(
    control: RunOutcome,
    allocated: RunOutcome,
    allocation_mib: int,
    tolerance: float = DEFAULT_TOLERANCE,
) -> CheckResult:
    """Judge the runner's reading of a known allocation against a control run."""
    peaks = []
    for what, outcome in (("control", control), ("allocation", allocated)):
        if not outcome.ok:
            failure = outcome.error
            detail = f"{failure.type}: {failure.message}" if failure is not None else "no error"
            msg = f"the {what} run ended {outcome.status.value}: {detail}"
            raise GateError(msg)
        if outcome.peak_rss_bytes is None:
            msg = f"the runner reported no peak memory for the {what} run"
            raise GateError(msg)
        peaks.append(outcome.peak_rss_bytes)
    control_peak, allocation_peak = peaks
    measured_mib = (allocation_peak - control_peak) / MIB
    error = abs(measured_mib - allocation_mib) / allocation_mib
    passed = error <= tolerance
    return CheckResult(
        name="memory_allocation",
        passed=passed,
        summary=(
            f"{allocation_mib} MiB allocation measured as {measured_mib:.1f} MiB "
            f"({error:.2%} off, limit {tolerance:.0%})"
        ),
        data={
            "allocation_mib": allocation_mib,
            "measured_mib": measured_mib,
            "relative_error": error,
            "tolerance": tolerance,
            "control_peak_bytes": control_peak,
            "allocation_peak_bytes": allocation_peak,
        },
    )


Runner = Callable[[TaskSpec, Limits], RunOutcome]
Benchmark = Callable[[BenchmarkManifest, Path, Limits], BenchmarkResult]


@dataclass
class Phase1Gate:
    """Settings of one gate run."""

    model: ProfileModel
    fingerprint: DeviceFingerprint
    repeats: int = DEFAULT_REPEATS
    threads: int | None = 4
    warmup_runs: int = 10
    measured_runs: int = 50
    max_cv: float = DEFAULT_MAX_CV
    allocation_mib: int = DEFAULT_ALLOCATION_MIB
    tolerance: float = DEFAULT_TOLERANCE
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES
    memory_limit_bytes: int = 2 * GIB
    timeout_s: float = 600.0
    run: Runner = run_task
    benchmark: Benchmark = run_benchmark
    free_memory: Callable[[], int] = free_memory_bytes
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.repeats < 2:  # noqa: PLR2004 - a CV needs two values
            msg = "the latency check needs at least 2 repeats"
            raise ValueError(msg)
        if self.allocation_mib <= 0:
            msg = "the allocation must be positive"
            raise ValueError(msg)
        if self.allocation_mib * MIB >= self.memory_limit_bytes:
            msg = "the allocation must be below the per-run memory limit"
            raise ValueError(msg)

    def _check_memory(self) -> None:
        free = self.free_memory()
        if free < self.min_free_bytes:
            msg = (
                f"only {free / GIB:.1f} GiB free; the gate needs "
                f"{self.min_free_bytes / GIB:.1f} GiB, so close something first"
            )
            raise GateError(msg)

    def run_all(self) -> list[CheckResult]:
        """Run the latency check, then the memory check."""
        self._check_memory()
        backend = OnnxRuntimeBackend()
        if backend.version() is None:
            msg = "the gate needs ONNX Runtime: install edgeforge[onnxruntime]"
            raise GateError(msg)
        protocol = Protocol(
            warmup_runs=self.warmup_runs,
            measured_runs=self.measured_runs,
            repeats=self.repeats,
            threads=self.threads,
            metrics=(Metric.LATENCY_MS_P50, Metric.PEAK_RSS_MB),
        )
        from edgeforge.contracts.benchmark import Precision  # noqa: PLC0415

        cell = Cell(self.model, backend, "CPU", Precision.FP32)
        manifest = build_manifest(cell, self.model.path, self.fingerprint, protocol, self.clock())
        limits = Limits(timeout_s=self.timeout_s, memory_bytes=self.memory_limit_bytes)
        try:
            result = self.benchmark(manifest, self.model.path, limits)
        except (RuntimeError, OSError, ValueError) as exc:
            msg = f"the latency benchmark failed: {exc}"
            raise GateError(msg) from exc
        checks = [latency_check(result, self.max_cv)]
        self._check_memory()
        control = self.run(TaskSpec(ALLOCATE_TARGET, {"mib": 0}), limits)
        allocated = self.run(TaskSpec(ALLOCATE_TARGET, {"mib": self.allocation_mib}), limits)
        checks.append(memory_check(control, allocated, self.allocation_mib, self.tolerance))
        return checks

    def report(self, checks: list[CheckResult]) -> dict[str, Any]:
        """The JSON document the CLI writes."""
        return {
            "gate": "phase1",
            "passed": all(c.passed for c in checks),
            "checks": [c.to_json() for c in checks],
            "model": {"name": self.model.name, "path": str(self.model.path)},
            "fingerprint": self.fingerprint.model_dump(mode="json"),
            "edgeforge_version": __version__,
            "run_at": self.clock().isoformat(),
        }
