"""Run a benchmark manifest on its backend adapter and build its result (ADR 0028).

Each repeat runs in a fresh child process under the job runner's time and memory
limits (ADR 0015), as the manifest's ``repeats`` field promises. The parent checks the
manifest can be honoured before starting anything, then aggregates the raw timings:
per repeat it computes each metric, and the reported value is the median over repeats
with every repeat's value kept (``MetricValue.repeat_values``).

Metric definitions:

* ``latency_ms_p50/p95/p99``: percentiles (linear interpolation) of the per-call
  inference times of the measured runs, model only.
* ``throughput_fps``: measured runs divided by the wall time of the whole measured loop.
* ``peak_rss_mb``: peak resident memory of the repeat's process tree (interpreter,
  runtime and model together), in MiB (2**20 bytes).
* ``load_time_ms``: time to load (and, where the runtime does it then, compile) the
  model from its file.
* ``peak_accelerator_memory_mb``: recorded as not measured (``unavailable``) on CPU
  devices; accelerator backends report it when their runtime exposes it.
* ``temperature_c_max`` and ``throttled_time_fraction``: from thermal readings taken
  every ``thermal_sample_interval_s`` during the repeat, counting only those inside the
  measured loop (:mod:`edgeforge.benchmark.thermal`). The fraction is the share of
  those readings that saw throttling.

A ``background`` load is started before each repeat and stopped after it
(:mod:`edgeforge.benchmark.background`); if a load process dies during the repeat, the
benchmark fails, because the condition it promised was not held.

Not supported yet, and refused rather than ignored: dataset input (and with it the
end-to-end and per-stage metrics) and concurrency above 1.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from edgeforge.backends import (
    Backend,
    BackendError,
    UnsupportedError,
    check_precision,
    get_backend,
    normalize_device,
)
from edgeforge.benchmark.background import CpuLoad
from edgeforge.benchmark.thermal import (
    Missing,
    ThermalSampler,
    ThermalSource,
    ThermalSummary,
    default_thermal_source,
    summarize,
)
from edgeforge.contracts.benchmark import (
    THERMAL_METRICS,
    BenchmarkManifest,
    BenchmarkResult,
    DatasetInput,
    Metric,
    MetricOutcome,
    MetricValue,
    NotMeasured,
    Precision,
    ResultKind,
    check_result_matches_manifest,
)
from edgeforge.contracts.research import hash_file
from edgeforge.modelio.inspect import DEFAULT_LIMITS as INSPECT_LIMITS
from edgeforge.modelio.inspect import InspectionError, inspect_model
from edgeforge.runner import Limits, RunOutcome, TaskSpec, run_task

MIB: Final = 1024 * 1024

MEASURED_METRICS: Final = frozenset(
    {
        Metric.LATENCY_MS_P50,
        Metric.LATENCY_MS_P95,
        Metric.LATENCY_MS_P99,
        Metric.THROUGHPUT_FPS,
        Metric.PEAK_RSS_MB,
        Metric.LOAD_TIME_MS,
        *THERMAL_METRICS,
    }
)
UNAVAILABLE_METRICS: Final = {
    Metric.PEAK_ACCELERATOR_MEMORY_MB: "not reported by this backend and device",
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


class BenchmarkCancelledError(RuntimeError):
    """``should_stop`` asked to stop; checked before each repeat."""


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
    thermal: ThermalSummary | None = None
    """Present when the protocol sampled thermal data."""


def check_supported(manifest: BenchmarkManifest, backend: Backend | None = None) -> Backend:
    """The manifest's backend, or :class:`UnsupportedManifestError` if it cannot run it here."""
    runtime = manifest.runtime
    protocol = manifest.protocol
    problems: list[str] = []
    if backend is None:
        try:
            backend = get_backend(runtime.backend)
        except BackendError as exc:
            raise UnsupportedManifestError(str(exc)) from exc
    elif backend.name != runtime.backend:
        problems.append(f"backend is {runtime.backend!r}, this adapter is {backend.name!r}")
    installed = backend.version()
    if installed is None:
        problems.append(f"{backend.name} is not installed here")
    else:
        if runtime.version != installed:
            problems.append(
                f"manifest pins {backend.name} {runtime.version}, installed is {installed}"
            )
        device = normalize_device(runtime.device)
        if device not in backend.devices():
            available = ", ".join(backend.devices()) or "none"
            problems.append(f"device {runtime.device!r} is not available (available: {available})")
        elif not _may_run(backend, device, manifest.model.precision):
            problems.append(
                f"{backend.name} on {device} cannot run precision {manifest.model.precision.value}"
            )
    if isinstance(protocol.input, DatasetInput):
        problems.append("dataset input is not supported yet (random input only)")
    if protocol.concurrency != 1:
        problems.append(f"concurrency {protocol.concurrency} is not supported yet (only 1)")
    unknown = sorted(
        m.value for m in manifest.measured if m not in MEASURED_METRICS | set(UNAVAILABLE_METRICS)
    )
    if unknown:
        problems.append(f"metrics not supported: {', '.join(unknown)}")
    if problems:
        raise UnsupportedManifestError("; ".join(problems))
    return backend


Runner = Callable[[TaskSpec, Limits], RunOutcome]


def _may_run(backend: Backend, device: str, precision: Precision) -> bool:
    """Whether some model could run at ``precision``: converted to it, or quantized to it.

    Which of the two applies depends on the file, checked by :func:`check_model`.
    """
    if precision in backend.precisions(device):
        return True
    return precision is Precision.INT8 and bool(backend.quantized_formats)


def check_model(
    manifest: BenchmarkManifest,
    model_path: Path,
    backend: Backend,
    limits: Limits = INSPECT_LIMITS,
) -> None:
    """:class:`UnsupportedManifestError` unless the file can run at the manifest's precision.

    ONNX files are inspected in a child process (ADR 0030) before any runtime opens
    them. A model already reduced (quantized, or stored in FP16) runs only at that
    precision, and INT8 needs a model quantized in a format the backend runs (ADR 0034).
    Other files (an OpenVINO IR) carry their precision themselves and are checked by
    the adapter.
    """
    if model_path.suffix.lower() != ".onnx":
        return
    try:
        summary = inspect_model(model_path, limits)
    except InspectionError as exc:
        raise UnsupportedManifestError(str(exc)) from exc
    numerics = summary.numerics
    precision = manifest.model.precision
    try:
        check_precision(backend, manifest.runtime.device, precision, numerics)
    except UnsupportedError as exc:
        raise UnsupportedManifestError(str(exc)) from exc
    stored_only = numerics.quantization is None and not backend.converts_on_load
    if stored_only and numerics.weights is not precision:
        msg = (
            f"{backend.name} runs the file as stored, and it stores "
            f"{numerics.weights.value}; make a {precision.value} file first "
            f"(edgeforge quantize --precision {precision.value})"
        )
        raise UnsupportedManifestError(msg)


def run_benchmark(
    manifest: BenchmarkManifest,
    model_path: Path,
    limits: Limits,
    *,
    run: Runner = run_task,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    thermal_source: ThermalSource | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    backend: Backend | None = None,
) -> BenchmarkResult:
    """Run every repeat of ``manifest`` on ``model_path`` and return the measured result.

    Raises :class:`UnsupportedManifestError` or :class:`ModelMismatchError` before
    running anything, and :class:`BenchmarkFailedError` if any repeat fails.
    ``thermal_source`` defaults to this platform's sensors. ``should_stop`` is checked
    before every repeat (an agent sets it when its job is cancelled or its lease is
    lost); a running repeat is bounded by ``limits``. ``backend`` defaults to the
    adapter registered under the manifest's backend name.
    """
    backend = check_supported(manifest, backend)
    actual = hash_file(model_path)
    if actual != manifest.model.artifact:
        msg = f"{model_path} has hash {actual}, the manifest names {manifest.model.artifact}"
        raise ModelMismatchError(msg)
    check_model(manifest, model_path, backend)
    protocol = manifest.protocol
    payload: dict[str, Any] = {
        "model_path": str(model_path.resolve()),
        "input_shapes": {name: list(shape) for name, shape in manifest.model.input_shapes.items()},
        "seed": protocol.input.seed if not isinstance(protocol.input, DatasetInput) else 0,
        "warmup_runs": protocol.warmup_runs,
        "measured_runs": protocol.measured_runs,
        "threads": manifest.runtime.threads,
        "device": normalize_device(manifest.runtime.device),
        "precision": manifest.model.precision.value,
    }
    interval = protocol.thermal_sample_interval_s
    source = None
    if interval is not None:
        source = thermal_source if thermal_source is not None else default_thermal_source()
    repeats: list[RepeatMeasurement] = []
    for index in range(protocol.repeats):
        if should_stop():
            msg = f"stopped before repeat {index + 1} of {protocol.repeats}"
            raise BenchmarkCancelledError(msg)
        with ExitStack() as stack:
            load = None
            if protocol.background is not None:
                load = stack.enter_context(
                    CpuLoad(protocol.background.threads, protocol.background.duty_cycle)
                )
            sampler = None
            if source is not None and interval is not None:
                sampler = stack.enter_context(ThermalSampler(source, interval))
            outcome = run(TaskSpec(target=backend.repeat_target, payload=payload), limits)
            if load is not None:
                load.check()
        if not outcome.ok:
            raise BenchmarkFailedError(index, outcome)
        measurement = _parse_repeat(outcome, manifest, backend, index)
        if sampler is not None:
            start_ns, end_ns = _loop_window(outcome, index)
            thermal = summarize(sampler.readings, start_ns, end_ns, error=sampler.error)
            measurement = RepeatMeasurement(
                load_ms=measurement.load_ms,
                latencies_ms=measurement.latencies_ms,
                loop_s=measurement.loop_s,
                peak_rss_bytes=measurement.peak_rss_bytes,
                thermal=thermal,
            )
        repeats.append(measurement)
    return aggregate(manifest, repeats, clock())


def _loop_window(outcome: RunOutcome, index: int) -> tuple[int, int]:
    report = outcome.result
    start = report.get("loop_start_ns") if isinstance(report, dict) else None
    end = report.get("loop_end_ns") if isinstance(report, dict) else None
    if not isinstance(start, int) or not isinstance(end, int) or end < start:
        msg = f"repeat {index + 1} did not report its measured loop window"
        raise RuntimeError(msg)
    return start, end


def _parse_repeat(
    outcome: RunOutcome, manifest: BenchmarkManifest, backend: Backend, index: int
) -> RepeatMeasurement:
    report = outcome.result
    if not isinstance(report, dict):
        msg = f"repeat {index + 1} returned {type(report).__name__}, expected an object"
        raise TypeError(msg)
    version = report.get("runtime_version")
    if version != manifest.runtime.version:
        msg = (
            f"repeat {index + 1} ran {backend.name} {version}, "
            f"manifest pins {manifest.runtime.version}"
        )
        raise RuntimeError(msg)
    try:
        backend.check_repeat(report, normalize_device(manifest.runtime.device))
    except BackendError as exc:
        msg = f"repeat {index + 1} {exc}"
        raise RuntimeError(msg) from exc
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


def repeat_metric(metric: Metric, repeat: RepeatMeasurement) -> float | Missing:
    """One repeat's value of ``metric``, or why it has none."""
    if metric in PERCENTILES:
        return float(np.percentile(repeat.latencies_ms, PERCENTILES[metric], method="linear"))
    if metric is Metric.THROUGHPUT_FPS:
        return len(repeat.latencies_ms) / repeat.loop_s
    if metric is Metric.LOAD_TIME_MS:
        return repeat.load_ms
    if metric is Metric.PEAK_RSS_MB:
        if repeat.peak_rss_bytes is None:
            return Missing("unavailable", "the OS reported no peak memory for the process")
        return repeat.peak_rss_bytes / MIB
    if metric in THERMAL_METRICS:
        return _thermal_metric(metric, repeat)
    msg = f"{metric.value} is not a per-repeat metric"
    raise ValueError(msg)


def _thermal_metric(metric: Metric, repeat: RepeatMeasurement) -> float | Missing:
    if repeat.thermal is None:
        msg = f"{metric.value} needs thermal sampling"
        raise ValueError(msg)
    if metric is Metric.TEMPERATURE_C_MAX:
        return repeat.thermal.temperature_c_max
    return repeat.thermal.throttled_fraction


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
        present = [v for v in values if not isinstance(v, Missing)]
        missing = [v for v in values if isinstance(v, Missing)]
        if missing:
            first = missing[0]
            detail = f"{len(missing)} of {len(values)} repeats: {first.detail}"
            metrics[metric] = NotMeasured(not_measured=first.kind, detail=detail[:500])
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
