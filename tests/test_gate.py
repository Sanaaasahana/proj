"""Phase 1 measurement gate (ADR 0036)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    Metric,
    MetricValue,
    NotMeasured,
)
from edgeforge.gate import (
    ALLOCATE_TARGET,
    MIB,
    GateError,
    Phase1Gate,
    allocate_task,
    latency_check,
    memory_check,
)
from edgeforge.profile import GIB, ProfileModel
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskError, TaskSpec, run_task
from tests.benchmark.models import relu_model
from tests.db.test_devices import _fingerprint

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def _result(p50s: list[float]) -> BenchmarkResult:
    return BenchmarkResult(
        schema_version=2,
        manifest_hash="sha256:" + "a" * 64,
        kind="measured",  # type: ignore[arg-type]
        metrics={
            Metric.LATENCY_MS_P50: MetricValue(
                value=sorted(p50s)[len(p50s) // 2], repeat_values=tuple(p50s)
            ),
        },
        created_at=NOW,
    )


def _ok(peak: int | None) -> RunOutcome:
    return RunOutcome(status=RunStatus.SUCCEEDED, result={}, duration_s=1.0, peak_rss_bytes=peak)


def test_allocate_task_writes_every_page() -> None:
    answer = allocate_task({"mib": 2, "hold_s": 0})
    assert answer == {"bytes": 2 * MIB, "checksum": 2 * MIB // 4096}
    assert allocate_task({"mib": 0, "hold_s": 0}) == {"bytes": 0, "checksum": 0}


def test_latency_check() -> None:
    steady = latency_check(_result([10.0, 10.1, 9.9, 10.0, 10.05]))
    assert steady.passed
    assert steady.data["cv"] < 0.01
    noisy = latency_check(_result([10.0, 12.0, 8.0, 11.0, 9.0]))
    assert not noisy.passed
    assert "limit 5%" in noisy.summary
    missing = BenchmarkResult(
        schema_version=2,
        manifest_hash="sha256:" + "a" * 64,
        kind="measured",  # type: ignore[arg-type]
        metrics={
            Metric.LATENCY_MS_P50: NotMeasured(not_measured="failed"),
            Metric.PEAK_RSS_MB: MetricValue(value=100.0, repeat_values=(100.0, 100.0)),
        },
        created_at=NOW,
    )
    with pytest.raises(GateError, match="no per-repeat p50"):
        latency_check(missing)


def test_memory_check() -> None:
    base = 40 * MIB
    good = memory_check(_ok(base), _ok(base + 510 * MIB), 500)
    assert good.passed
    assert good.data["measured_mib"] == pytest.approx(510)
    assert good.data["relative_error"] == pytest.approx(0.02)
    bad = memory_check(_ok(base), _ok(base + 400 * MIB), 500)
    assert not bad.passed
    with pytest.raises(GateError, match="no peak memory for the control run"):
        memory_check(_ok(None), _ok(base), 500)
    killed = RunOutcome(
        status=RunStatus.MEMORY_EXCEEDED,
        error=TaskError(type="MemoryLimitExceeded", message="over"),
        duration_s=1.0,
    )
    with pytest.raises(GateError, match="allocation run ended memory_exceeded"):
        memory_check(_ok(base), killed, 500)


def test_the_runner_reads_a_real_allocation(tmp_path: Path) -> None:
    """The memory check end to end on this machine, with a looser bound than the gate.

    The test process holds more memory than the children use: on Linux a child's
    ``ru_maxrss`` would report that (it survives exec), which made both readings equal.
    """
    big = bytearray(384 * MIB)
    big[::4096] = b"\x01" * len(range(0, len(big), 4096))
    limits = Limits(timeout_s=120.0, memory_bytes=2 * GIB)
    control = run_task(TaskSpec(ALLOCATE_TARGET, {"mib": 0, "hold_s": 0.5}), limits)
    allocated = run_task(TaskSpec(ALLOCATE_TARGET, {"mib": 256, "hold_s": 0.5}), limits)
    check = memory_check(control, allocated, 256, tolerance=0.10)
    assert check.passed, check.summary
    assert big[0] == 1


def _gate(tmp_path: Path, **overrides: Any) -> tuple[Phase1Gate, list[TaskSpec]]:
    model = relu_model(tmp_path / "relu.onnx", [1, 3, 8, 8])
    specs: list[TaskSpec] = []

    def run(spec: TaskSpec, limits: Limits) -> RunOutcome:
        specs.append(spec)
        return _ok(50 * MIB + spec.payload["mib"] * MIB)

    def benchmark(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
        assert manifest.runtime.backend == "onnxruntime"
        assert manifest.runtime.threads == 4
        assert manifest.protocol.repeats == 10
        return _result([5.0, 5.1, 4.9, 5.0, 5.0, 5.05, 4.95, 5.0, 5.0, 5.0])

    settings: dict[str, Any] = {
        "model": ProfileModel("relu", model, {"x": (1, 3, 8, 8)}),
        "fingerprint": _fingerprint(),
        "run": run,
        "benchmark": benchmark,
        "free_memory": lambda: 8 * GIB,
        "clock": lambda: NOW,
    }
    settings.update(overrides)
    return Phase1Gate(**settings), specs


def test_gate_runs_both_checks(tmp_path: Path) -> None:
    gate, specs = _gate(tmp_path)
    checks = gate.run_all()
    assert [(c.name, c.passed) for c in checks] == [
        ("latency_p50_cv", True),
        ("memory_allocation", True),
    ]
    assert [s.payload for s in specs] == [{"mib": 0}, {"mib": 500}]
    report = gate.report(checks)
    assert report["passed"] is True
    assert report["gate"] == "phase1"
    assert report["fingerprint"]["fingerprint_id"] == _fingerprint().fingerprint_id


def test_gate_refuses_low_memory_and_bad_settings(tmp_path: Path) -> None:
    gate, specs = _gate(tmp_path, free_memory=lambda: 2 * GIB)
    with pytest.raises(GateError, match=r"only 2\.0 GiB free"):
        gate.run_all()
    assert specs == []
    with pytest.raises(ValueError, match="at least 2 repeats"):
        _gate(tmp_path, repeats=1)
    with pytest.raises(ValueError, match="below the per-run memory limit"):
        _gate(tmp_path, allocation_mib=4096)


def test_gate_reports_a_failed_benchmark(tmp_path: Path) -> None:
    def broken(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
        raise RuntimeError("repeat 1 crashed")

    gate, _ = _gate(tmp_path, benchmark=broken)
    with pytest.raises(GateError, match="latency benchmark failed: repeat 1 crashed"):
        gate.run_all()
