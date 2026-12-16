from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest
from pydantic import JsonValue

from edgeforge.backends import TensorInfo
from edgeforge.backends.inputs import InputMismatchError, random_inputs
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.benchmark.background import BackgroundLoadError
from edgeforge.benchmark.run import (
    BenchmarkFailedError,
    ModelMismatchError,
    RepeatMeasurement,
    UnsupportedManifestError,
    aggregate,
    check_supported,
    run_benchmark,
)
from edgeforge.benchmark.thermal import NullThermalSource, ThermalReading
from edgeforge.contracts.benchmark import (
    Metric,
    MetricValue,
    NotMeasured,
    ResultKind,
)
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskError, TaskSpec
from tests.benchmark.models import ORT_VERSION, manifest_for, relu_model

MIB = 1024 * 1024
LIMITS = Limits(timeout_s=120, memory_bytes=2048 * MIB)
NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


# ------------------------------------------------------------------ random inputs


def test_random_inputs_are_seeded_and_typed() -> None:
    declared = [
        TensorInfo("image", "float32", ("N", 3, 4, 4)),
        TensorInfo("mask", "int64", (1, None)),
        TensorInfo("flag", "bool", (2,)),
        TensorInfo("half", "float16", (3,)),
    ]
    shapes = {"image": [2, 3, 4, 4], "mask": [1, 9], "flag": [2], "half": [3]}
    first = random_inputs(declared, shapes, seed=1)
    second = random_inputs(declared, shapes, seed=1)
    other = random_inputs(declared, shapes, seed=2)
    assert first["image"].shape == (2, 3, 4, 4)
    assert first["image"].dtype == np.float32
    assert first["mask"].dtype == np.int64
    assert set(np.unique(first["mask"])) <= {0, 1}
    assert first["flag"].dtype == np.bool_
    assert first["half"].dtype == np.float16
    assert float(first["image"].min()) >= 0
    assert float(first["image"].max()) < 1
    for name in shapes:
        np.testing.assert_array_equal(first[name], second[name])
    assert not np.array_equal(first["image"], other["image"])


@pytest.mark.parametrize(
    ("declared", "shapes", "message"),
    [
        ([TensorInfo("x", "float32", (1,))], {}, "no shape for model inputs x"),
        ([TensorInfo("x", "float32", (1,))], {"x": [1], "z": [1]}, "no inputs named z"),
        ([TensorInfo("x", "float32", (1, 3))], {"x": [1]}, "rank 2 in the model but 1"),
        ([TensorInfo("x", "float32", (1, 3))], {"x": [1, 4]}, "axis 1 is fixed at 3"),
        ([TensorInfo("x", "str", (1,))], {"x": [1]}, "type str"),
    ],
)
def test_random_input_mismatches(
    declared: list[TensorInfo],
    shapes: dict[str, list[int]],
    message: str,
) -> None:
    with pytest.raises(InputMismatchError, match=message):
        random_inputs(declared, shapes, seed=0)


# --------------------------------------------------------------- manifest checks


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"runtime": {"backend": "tensorrt"}}, "backend is 'tensorrt'"),
        ({"runtime": {"device": "cuda:0"}}, "device 'cuda:0' is not available"),
        ({"runtime": {"version": "0.0.1"}}, "pins onnxruntime 0.0.1"),
        ({"concurrency": 2}, "concurrency 2"),
        (
            {
                "input": {"kind": "dataset", "artifact": "sha256:" + "b" * 64, "sample_count": 5},
                "measured": ["e2e_latency_ms_p50"],
            },
            "dataset input",
        ),
    ],
)
def test_unsupported_manifests_are_refused(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    manifest = manifest_for(relu_model(tmp_path / "m.onnx"), **changes)
    with pytest.raises(UnsupportedManifestError, match=message):
        check_supported(manifest, OnnxRuntimeBackend())


class _Uninstalled(OnnxRuntimeBackend):
    def version(self) -> str | None:
        return None


def test_missing_onnxruntime_is_refused(tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "m.onnx"))
    with pytest.raises(UnsupportedManifestError, match="onnxruntime is not installed"):
        check_supported(manifest, _Uninstalled())


def test_unregistered_backend_is_refused(tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "m.onnx"), runtime={"backend": "nope"})
    with pytest.raises(UnsupportedManifestError, match="no backend named 'nope'"):
        check_supported(manifest)


def test_lower_case_cpu_device_is_accepted(tmp_path: Path) -> None:
    backend = check_supported(
        manifest_for(relu_model(tmp_path / "m.onnx"), runtime={"device": "cpu"})
    )
    assert backend.name == "onnxruntime"


def _never_run(spec: TaskSpec, limits: Limits) -> RunOutcome:
    pytest.fail("no repeat should start")


def test_model_file_must_match_the_manifest(tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "m.onnx"))
    other = relu_model(tmp_path / "other.onnx", ["N", 3, 8, 9])
    with pytest.raises(ModelMismatchError, match=r"other\.onnx"):
        run_benchmark(manifest, other, LIMITS, run=_never_run)


def test_unsupported_manifest_starts_nothing(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    with pytest.raises(UnsupportedManifestError):
        run_benchmark(manifest_for(model, concurrency=2), model, LIMITS, run=_never_run)


# ------------------------------------------------------------------- real runs


def test_real_benchmark_produces_a_valid_measured_result(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model)
    result = run_benchmark(manifest, model, LIMITS, clock=lambda: NOW)
    assert result.kind is ResultKind.MEASURED
    assert result.manifest_hash == manifest.conditions_hash()
    assert result.created_at == NOW
    for metric in (
        Metric.LATENCY_MS_P50,
        Metric.LATENCY_MS_P95,
        Metric.THROUGHPUT_FPS,
        Metric.PEAK_RSS_MB,
        Metric.LOAD_TIME_MS,
    ):
        outcome = result.metrics[metric]
        assert isinstance(outcome, MetricValue), metric
        assert outcome.repeat_values is not None
        assert len(outcome.repeat_values) == 2
        assert outcome.value > 0
    p50 = result.metrics[Metric.LATENCY_MS_P50]
    p95 = result.metrics[Metric.LATENCY_MS_P95]
    assert isinstance(p50, MetricValue)
    assert isinstance(p95, MetricValue)
    assert p50.value <= p95.value
    rss = result.metrics[Metric.PEAK_RSS_MB]
    assert isinstance(rss, MetricValue)
    assert rss.value > 10  # interpreter + numpy + onnxruntime are well above 10 MiB
    assert result.metrics[Metric.PEAK_ACCELERATOR_MEMORY_MB] == NotMeasured(
        not_measured="unavailable", detail="not reported by this backend and device"
    )


def test_real_p99_needs_and_uses_100_runs(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(
        model, measured_runs=100, repeats=1, warmup_runs=0, measured=["latency_ms_p99"]
    )
    result = run_benchmark(manifest, model, LIMITS, clock=lambda: NOW)
    assert isinstance(result.metrics[Metric.LATENCY_MS_P99], MetricValue)


def test_shape_the_model_rejects_fails_the_repeat(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx", [1, 3, 8, 8])
    manifest = manifest_for(model, input_shapes={"x": [2, 3, 8, 8]})
    with pytest.raises(BenchmarkFailedError, match="InputMismatchError: input x axis 0") as info:
        run_benchmark(manifest, model, LIMITS)
    assert info.value.repeat == 0
    assert info.value.outcome.status is RunStatus.FAILED


def test_memory_limit_fails_the_benchmark(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    tiny = Limits(timeout_s=120, memory_bytes=5 * MIB)
    with pytest.raises(BenchmarkFailedError, match="memory_exceeded"):
        run_benchmark(manifest_for(model), model, tiny)


# ------------------------------------------------------------ fake child reports


def _reporting(
    report: JsonValue, peak: int | None = 64 * MIB
) -> Callable[[TaskSpec, Limits], RunOutcome]:
    def run(spec: TaskSpec, limits: Limits) -> RunOutcome:
        assert spec.target == "edgeforge.backends.onnxruntime:measure_repeat"
        assert spec.payload["seed"] == 7
        assert spec.payload["threads"] == 1
        return RunOutcome(
            status=RunStatus.SUCCEEDED,
            result=report,
            duration_s=0.1,
            peak_rss_bytes=peak,
        )

    return run


def _report(**changes: JsonValue) -> dict[str, JsonValue]:
    report: dict[str, JsonValue] = {
        "runtime_version": ORT_VERSION,
        "providers": ["CPUExecutionProvider"],
        "load_ns": 3_000_000,
        "latencies_ns": [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
        "loop_ns": 20_000_000,
    }
    report.update(changes)
    return report


def test_fake_report_is_aggregated_exactly(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    result = run_benchmark(manifest_for(model), model, LIMITS, run=_reporting(_report()))
    assert result.metrics[Metric.LATENCY_MS_P50] == MetricValue(value=3.0, repeat_values=(3.0, 3.0))
    p95 = result.metrics[Metric.LATENCY_MS_P95]
    assert isinstance(p95, MetricValue)
    assert p95.value == pytest.approx(4.8)  # linear: 4 + 0.8 * (5 - 4)
    assert result.metrics[Metric.THROUGHPUT_FPS] == MetricValue(
        value=250.0, repeat_values=(250.0, 250.0)
    )
    assert result.metrics[Metric.LOAD_TIME_MS] == MetricValue(value=3.0, repeat_values=(3.0, 3.0))
    assert result.metrics[Metric.PEAK_RSS_MB] == MetricValue(value=64.0, repeat_values=(64.0, 64.0))


def test_missing_peak_memory_is_not_measured_never_zero(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    result = run_benchmark(manifest_for(model), model, LIMITS, run=_reporting(_report(), peak=None))
    assert result.metrics[Metric.PEAK_RSS_MB] == NotMeasured(
        not_measured="unavailable",
        detail="2 of 2 repeats: the OS reported no peak memory for the process",
    )


@pytest.mark.parametrize(
    ("report", "message"),
    [
        (_report(runtime_version="0.0.1"), "ran onnxruntime 0.0.1"),
        (_report(providers=["CUDAExecutionProvider"]), "expected CPUExecutionProvider only"),
        (_report(latencies_ns=[1, 2]), "wrong number of timed runs"),
        (_report(latencies_ns=[1, 2, 3, 4, -5]), "invalid latencies"),
        (_report(latencies_ns=[1, 2, 3, 4, 5.5]), "invalid latencies"),
        (_report(loop_ns=0), "invalid timings"),
        ([1, 2, 3], "expected an object"),
    ],
)
def test_bad_child_reports_are_rejected(tmp_path: Path, report: JsonValue, message: str) -> None:
    model = relu_model(tmp_path / "m.onnx")
    with pytest.raises((RuntimeError, TypeError), match=message):
        run_benchmark(manifest_for(model), model, LIMITS, run=_reporting(report))


def test_failed_repeat_names_its_number(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    calls = 0

    def run(spec: TaskSpec, limits: Limits) -> RunOutcome:
        nonlocal calls
        calls += 1
        if calls == 2:
            return RunOutcome(
                status=RunStatus.TIMED_OUT,
                error=TaskError(type="timeout", message="took too long"),
                duration_s=120,
            )
        return _reporting(_report())(spec, limits)

    with pytest.raises(
        BenchmarkFailedError, match="repeat 2 ended timed_out: timeout: took too long"
    ):
        run_benchmark(manifest_for(model), model, LIMITS, run=run)


def test_aggregate_needs_every_repeat(tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "m.onnx"))
    one = RepeatMeasurement(load_ms=1, latencies_ms=(1.0,) * 5, loop_s=1, peak_rss_bytes=MIB)
    with pytest.raises(ValueError, match="expected 2 repeats, got 1"):
        aggregate(manifest, [one], NOW)


# ------------------------------------------------------ thermal and background


class _AlwaysThrottled:
    def read(self) -> ThermalReading:
        return ThermalReading(temperature_c=84.5, throttled=True)


def _sleeping_reporter(seconds: float) -> Callable[[TaskSpec, Limits], RunOutcome]:
    """A fake repeat whose measured loop is a real sleep, so samplers can see it."""

    def run(spec: TaskSpec, limits: Limits) -> RunOutcome:
        start = time.perf_counter_ns()
        time.sleep(seconds)
        end = time.perf_counter_ns()
        report = _report(loop_ns=end - start, loop_start_ns=start, loop_end_ns=end)
        return RunOutcome(
            status=RunStatus.SUCCEEDED, result=report, duration_s=seconds, peak_rss_bytes=MIB
        )

    return run


THERMAL = ["temperature_c_max", "throttled_time_fraction", "latency_ms_p50"]


def test_forced_throttling_run_is_detected(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model, thermal_sample_interval_s=0.01, measured=THERMAL)
    result = run_benchmark(
        manifest, model, LIMITS, run=_sleeping_reporter(0.2), thermal_source=_AlwaysThrottled()
    )
    assert result.metrics[Metric.TEMPERATURE_C_MAX] == MetricValue(
        value=84.5, repeat_values=(84.5, 84.5)
    )
    assert result.metrics[Metric.THROTTLED_TIME_FRACTION] == MetricValue(
        value=1.0, repeat_values=(1.0, 1.0)
    )


def test_device_without_sensors_reports_thermal_as_unavailable(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model, thermal_sample_interval_s=0.01, measured=THERMAL)
    result = run_benchmark(
        manifest, model, LIMITS, run=_sleeping_reporter(0.1), thermal_source=NullThermalSource()
    )
    outcome = result.metrics[Metric.TEMPERATURE_C_MAX]
    assert isinstance(outcome, NotMeasured)
    assert outcome.not_measured == "unavailable"
    assert isinstance(result.metrics[Metric.LATENCY_MS_P50], MetricValue)


def test_real_run_with_thermal_sampling_and_background_load(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(
        model,
        thermal_sample_interval_s=0.005,
        background={"kind": "cpu", "threads": 1, "duty_cycle": 0.5},
        measured_runs=20000,
        repeats=1,
        measured=THERMAL,
    )
    result = run_benchmark(manifest, model, LIMITS, thermal_source=_AlwaysThrottled())
    fraction = result.metrics[Metric.THROTTLED_TIME_FRACTION]
    # 20,000 calls take far longer than the 5 ms interval (even at Windows' ~16 ms
    # timer resolution), so readings land inside the loop.
    assert fraction == MetricValue(value=1.0, repeat_values=(1.0,))
    assert not [
        p
        for p in psutil.Process().children(recursive=True)
        if p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    ]


def test_background_load_that_dies_fails_the_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class DyingLoad:
        def __init__(self, threads: int, duty_cycle: float) -> None:
            assert (threads, duty_cycle) == (2, 0.25)

        def __enter__(self) -> DyingLoad:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def check(self) -> None:
            raise BackgroundLoadError("1 of 2 background load processes exited ([1])")

    monkeypatch.setattr("edgeforge.benchmark.run.CpuLoad", DyingLoad)
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model, background={"kind": "cpu", "threads": 2, "duty_cycle": 0.25})
    with pytest.raises(BackgroundLoadError, match="1 of 2"):
        run_benchmark(manifest, model, LIMITS, run=_reporting(_report()))


def test_missing_loop_window_is_rejected(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model, thermal_sample_interval_s=0.01, measured=THERMAL)
    with pytest.raises(RuntimeError, match="did not report its measured loop window"):
        run_benchmark(
            manifest, model, LIMITS, run=_reporting(_report()), thermal_source=_AlwaysThrottled()
        )
