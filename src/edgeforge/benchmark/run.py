"""Run a benchmark manifest with ONNX Runtime on the CPU and build its result.

Each repeat runs in a fresh child process under the job runner's time and memory
limits (ADR 0015), as the manifest's ``repeats`` field promises. The parent checks the
manifest can be honoured before starting anything, then aggregates the raw timings:
per repeat it computes each metric, and the reported value is the median over repeats
with every repeat's value kept (``MetricValue.repeat_values``).

Metric definitions:

* ``latency_ms_p50/p95/p99``: percentiles (linear interpolation) of the per-call
  ``session.run`` times of the measured runs, model only.
* ``throughput_fps``: measured runs divided by the wall time of the whole measured loop.
* ``peak_rss_mb``: peak resident memory of the repeat's process tree (interpreter,
  runtime and model together), in MiB (2**20 bytes).
* ``load_time_ms``: time to create the inference session from the model file.
* ``peak_accelerator_memory_mb``: recorded as not measured (``unavailable``): the CPU
  backend has no accelerator.

Not supported yet, and refused rather than ignored: dataset input (and with it the
end-to-end and per-stage metrics), concurrency above 1, background load and thermal
sampling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np

from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    DatasetInput,
    Metric,
    MetricOutcome,
    MetricValue,
    NotMeasured,
    ResultKind,
    check_result_matches_manifest,
)
from edgeforge.contracts.research import hash_file
from edgeforge.runner import Limits, RunOutcome, TaskSpec, run_task

BACKEND: Final = "onnxruntime"
DEVICE: Final = "cpu"
TARGET: Final = "edgeforge.benchmark.onnxruntime_cpu:measure_repeat"
MIB: Final = 1024 * 1024

MEASURED_METRICS: Final = frozenset(
    {
        Metric.LATENCY_MS_P50,
        Metric.LATENCY_MS_P95,
        Metric.LATENCY_MS_P99,
        Metric.THROUGHPUT_FPS,
        Metric.PEAK_RSS_MB,
        Metric.LOAD_TIME_MS,
    }
)
UNAVAILABLE_METRICS: Final = {
    Metric.PEAK_ACCELERATOR_MEMORY_MB: "the CPU backend uses no accelerator memory",
}
PERCENTILES: Final = {
    Metric.LATENCY_MS_P50: 50.0,
    Metric.LATENCY_MS_P95: 95.0,
    Metric.LATENCY_MS_P99: 99.0,
}


class UnsupportedManifestError(ValueError):
    """The manifest asks for something this backend cannot honour (yet)."""


class ModelMismatchError(ValueError):
    """The model file is not the artifact the manifest names."""


class BenchmarkFailedError(RuntimeError):
    """A repeat did not finish; no result is produced from partial repeats."""

    def __init__(self, repeat: int, outcome: RunOutcome) -> None:
        error = outcome.error
        detail = f"{error.type}: {error.message}" if error is not None else "no error recorded"
        super().__init__(f"repeat {repeat + 1} ended {outcome.status.value}: {detail}")
        self.repeat = repeat
        self.outcome = outcome


@dataclass(frozen=True)
class RepeatMeasurement:
    """Raw timings of one repeat."""

    load_ms: float
    latencies_ms: tuple[float, ...]
    loop_s: float
    peak_rss_bytes: int | None


def check_supported(manifest: BenchmarkManifest, installed_version: str | None) -> None:
    """Raise :class:`UnsupportedManifestError` unless this runner can honour ``manifest``."""
    runtime = manifest.runtime
    protocol = manifest.protocol
    problems: list[str] = []
    if runtime.backend != BACKEND:
        problems.append(f"backend is {runtime.backend!r}, this runner is {BACKEND!r}")
    if runtime.device.lower() != DEVICE:
        problems.append(f"device is {runtime.device!r}, this runner supports only 'CPU'")
    if installed_version is None:
        problems.append("onnxruntime is not installed (pip install 'edgeforge[onnxruntime]')")
    elif runtime.version != installed_version:
        problems.append(
            f"manifest pins onnxruntime {runtime.version}, installed is {installed_version}"
        )
    if isinstance(protocol.input, DatasetInput):
        problems.append("dataset input is not supported yet (random input only)")
    if protocol.concurrency != 1:
        problems.append(f"concurrency {protocol.concurrency} is not supported yet (only 1)")
    if protocol.background is not None:
        problems.append("background load is not supported yet")
    if protocol.thermal_sample_interval_s is not None:
        problems.append("thermal sampling is not supported yet")
    unknown = sorted(
        m.value for m in manifest.measured if m not in MEASURED_METRICS | set(UNAVAILABLE_METRICS)
    )
    if unknown:
        problems.append(f"metrics not supported: {', '.join(unknown)}")
    if problems:
        raise UnsupportedManifestError("; ".join(problems))


def installed_onnxruntime() -> str | None:
    """The installed onnxruntime version, without importing it."""
    try:
        return metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        return None


Runner = Callable[[TaskSpec, Limits], RunOutcome]


def run_benchmark(
    manifest: BenchmarkManifest,
    model_path: Path,
    limits: Limits,
    *,
    run: Runner = run_task,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> BenchmarkResult:
    """Run every repeat of ``manifest`` on ``model_path`` and return the measured result.

    Raises :class:`UnsupportedManifestError` or :class:`ModelMismatchError` before
    running anything, and :class:`BenchmarkFailedError` if any repeat fails.
    """
    installed = installed_onnxruntime()
    check_supported(manifest, installed)
    actual = hash_file(model_path)
    if actual != manifest.model.artifact:
        msg = f"{model_path} has hash {actual}, the manifest names {manifest.model.artifact}"
        raise ModelMismatchError(msg)
    protocol = manifest.protocol
    payload: dict[str, Any] = {
        "model_path": str(model_path.resolve()),
        "input_shapes": {name: list(shape) for name, shape in manifest.model.input_shapes.items()},
        "seed": protocol.input.seed if not isinstance(protocol.input, DatasetInput) else 0,
        "warmup_runs": protocol.warmup_runs,
        "measured_runs": protocol.measured_runs,
        "threads": manifest.runtime.threads,
    }
    repeats: list[RepeatMeasurement] = []
    for index in range(protocol.repeats):
        outcome = run(TaskSpec(target=TARGET, payload=payload), limits)
        if not outcome.ok:
            raise BenchmarkFailedError(index, outcome)
        repeats.append(_parse_repeat(outcome, manifest, index))
    return aggregate(manifest, repeats, clock())


def _parse_repeat(
    outcome: RunOutcome, manifest: BenchmarkManifest, index: int
) -> RepeatMeasurement:
    report = outcome.result
    if not isinstance(report, dict):
        msg = f"repeat {index + 1} returned {type(report).__name__}, expected an object"
        raise TypeError(msg)
    version = report.get("runtime_version")
    if version != manifest.runtime.version:
        msg = (
            f"repeat {index + 1} ran onnxruntime {version}, "
            f"manifest pins {manifest.runtime.version}"
        )
        raise RuntimeError(msg)
    if report.get("providers") != ["CPUExecutionProvider"]:
        msg = f"repeat {index + 1} used providers {report.get('providers')}, expected CPU only"
        raise RuntimeError(msg)
    latencies = report.get("latencies_ns")
    if not isinstance(latencies, list) or len(latencies) != manifest.protocol.measured_runs:
        msg = f"repeat {index + 1} returned the wrong number of timed runs"
        raise RuntimeError(msg)
    loop_ns = report.get("loop_ns")
    load_ns = report.get("load_ns")
    if not isinstance(loop_ns, int) or loop_ns <= 0 or not isinstance(load_ns, int) or load_ns < 0:
        msg = f"repeat {index + 1} returned invalid timings"
        raise RuntimeError(msg)
    latencies_ns = [v for v in latencies if isinstance(v, int) and v >= 0]
    if len(latencies_ns) != len(latencies):
        msg = f"repeat {index + 1} returned invalid latencies"
        raise RuntimeError(msg)
    return RepeatMeasurement(
        load_ms=load_ns / 1e6,
        latencies_ms=tuple(v / 1e6 for v in latencies_ns),
        loop_s=loop_ns / 1e9,
        peak_rss_bytes=outcome.peak_rss_bytes,
    )


def repeat_metric(metric: Metric, repeat: RepeatMeasurement) -> float | None:
    """One repeat's value of ``metric``; None when the repeat has no data for it."""
    if metric in PERCENTILES:
        return float(np.percentile(repeat.latencies_ms, PERCENTILES[metric], method="linear"))
    if metric is Metric.THROUGHPUT_FPS:
        return len(repeat.latencies_ms) / repeat.loop_s
    if metric is Metric.LOAD_TIME_MS:
        return repeat.load_ms
    if metric is Metric.PEAK_RSS_MB:
        return None if repeat.peak_rss_bytes is None else repeat.peak_rss_bytes / MIB
    msg = f"{metric.value} is not a per-repeat metric"
    raise ValueError(msg)


def aggregate(
    manifest: BenchmarkManifest, repeats: Sequence[RepeatMeasurement], created_at: datetime
) -> BenchmarkResult:
    """Build the measured result from every repeat of ``manifest``."""
    if len(repeats) != manifest.protocol.repeats:
        msg = f"expected {manifest.protocol.repeats} repeats, got {len(repeats)}"
        raise ValueError(msg)
    metrics: dict[Metric, MetricOutcome] = {}
    for metric in manifest.measured:
        if metric in UNAVAILABLE_METRICS:
            metrics[metric] = NotMeasured(
                not_measured="unavailable", detail=UNAVAILABLE_METRICS[metric]
            )
            continue
        values = [repeat_metric(metric, r) for r in repeats]
        present = [v for v in values if v is not None]
        if len(present) != len(values):
            metrics[metric] = NotMeasured(
                not_measured="unavailable",
                detail=f"{len(values) - len(present)} of {len(values)} repeats had no value",
            )
            continue
        metrics[metric] = MetricValue(value=float(np.median(present)), repeat_values=tuple(present))
    result = BenchmarkResult(
        schema_version=2,
        manifest_hash=manifest.conditions_hash(),
        kind=ResultKind.MEASURED,
        metrics=metrics,
        created_at=created_at,
    )
    check_result_matches_manifest(result, manifest)
    return result
