"""Collecting a frozen protocol on one device (edgeforge.research.collect, ADR 0039)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import statistics
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine

from edgeforge.backends import Backend
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.benchmark.run import BenchmarkFailedError, Runner
from edgeforge.cli import main
from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    Metric,
    MetricValue,
    NotMeasured,
)
from edgeforge.db import make_engine, sqlite_url, upgrade
from edgeforge.db.devices import DeviceRegistry
from edgeforge.db.experiments import ExperimentStore
from edgeforge.db.results import ResultStore
from edgeforge.profile import GIB, ProfileModel, Variants
from edgeforge.research.attempts import Attempt, AttemptRole, AttemptStatus
from edgeforge.research.collect import (
    P2_H1,
    PROTOCOLS,
    CollectionError,
    CollectionProtocol,
    Collector,
    Planned,
    VariantStatus,
    check_consistency,
    find_protocol_file,
    missing_calibration,
    pending,
    plan_collection,
    resolve_protocol,
    verify_protocol_file,
)
from edgeforge.research.configurations import Configuration, h1_configurations
from edgeforge.research.environment import EnvironmentProbe, PowerSource, ProcessSample
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskError, TaskSpec
from edgeforge.storage.local import LocalArtifactStore
from tests.benchmark.models import relu_model
from tests.db.test_devices import _fingerprint
from tests.test_profile import FakeBackend

REPO = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
FAST = dataclasses.replace(
    P2_H1, warmup_runs=1, measured_runs=3, repeats=2, remeasure_repeats=3, first_wait_s=30.0
)


# The frozen protocol ------------------------------------------------------------------


def test_p2_h1_is_pinned_to_its_file() -> None:
    path = find_protocol_file(P2_H1, REPO / "src")
    assert path == REPO / "docs" / "research" / "protocols" / "P2-H1-forgepredict.md"
    assert verify_protocol_file(P2_H1, path) == P2_H1.sha256
    text = path.read_text(encoding="utf-8")
    assert "- Supersedes: [P1-H1](P1-H1-forgepredict.md)" in text
    # The values the collector carries out are the ones the protocol states.
    assert f"random.Random({P2_H1.order_seed})" in text
    assert "5 repeats, each in a fresh process; 10 warm-up runs and 50 timed runs" in text
    assert "above 5%" in text
    assert "with 10\n  repeats straight away" in text
    assert "the floor is 3 GiB" in text
    assert "30 s, then doubling up to 10 min between checks, for at most 2 hours" in text
    assert (P2_H1.warmup_runs, P2_H1.measured_runs, P2_H1.repeats) == (10, 50, 5)
    assert (P2_H1.remeasure_repeats, P2_H1.max_cv, P2_H1.max_attempts) == (10, 0.05, 2)
    assert (P2_H1.min_free_bytes, P2_H1.first_wait_s) == (3 * GIB, 30.0)
    assert (P2_H1.longest_pause_s, P2_H1.max_wait_s) == (600.0, 7200.0)
    for name in P2_H1.devices + P2_H1.models:
        assert f"`{name}`" in text


def test_protocol_resolution() -> None:
    assert resolve_protocol("p2-h1") is P2_H1
    assert set(PROTOCOLS) == {"P2-H1"}
    with pytest.raises(CollectionError, match="superseded by P2-H1"):
        resolve_protocol("P1-H1")
    with pytest.raises(CollectionError, match="known: P2-H1"):
        resolve_protocol("P9-H9")


def test_a_changed_or_missing_protocol_file_is_refused(tmp_path: Path) -> None:
    edited = tmp_path / "P2-H1-forgepredict.md"
    edited.write_text("# edited\n", encoding="utf-8")
    with pytest.raises(CollectionError, match="never edited"):
        verify_protocol_file(P2_H1, edited)
    with pytest.raises(CollectionError, match="cannot read"):
        verify_protocol_file(P2_H1, tmp_path / "absent.md")
    with pytest.raises(CollectionError, match="--protocol-file"):
        find_protocol_file(P2_H1, tmp_path)


# Planning -----------------------------------------------------------------------------


def _models(tmp_path: Path, calibration: Path | None = None) -> dict[str, ProfileModel]:
    path = relu_model(tmp_path / "relu.onnx", [1, 3, 8, 8])
    return {
        name: ProfileModel(name, path, {"x": (1, 3, 8, 8)}, calibration_dir=calibration)
        for name in P2_H1.models
    }


def test_plan_covers_what_the_device_offers_in_a_fixed_shuffled_order(tmp_path: Path) -> None:
    from edgeforge.contracts.benchmark import Precision  # noqa: PLC0415

    ort = FakeBackend("onnxruntime", {"CPU": frozenset({Precision.FP32})}, frozenset({"qdq"}))
    ov = FakeBackend(
        "openvino",
        {"CPU": frozenset({Precision.FP32}), "GPU.0": frozenset(Precision)},
        frozenset({"qdq"}),
        converts_on_load=True,
    )
    cuda = FakeBackend("onnxruntime-cuda", {"GPU": frozenset(Precision)}, installed=None)
    backends: dict[str, Backend] = {b.name: b for b in (ort, ov, cuda)}  # type: ignore[misc]
    models = _models(tmp_path)
    planned, skipped = plan_collection(P2_H1, models, backends)
    everything = h1_configurations(P2_H1.models)
    assert len(planned) + len(skipped) == len(everything)
    assert {p.configuration for p in planned} | {s.configuration for s in skipped} == set(
        everything
    )
    by_backend = {(p.configuration.backend, p.device) for p in planned}
    assert by_backend == {("onnxruntime", "CPU"), ("openvino", "CPU"), ("openvino", "GPU.0")}
    # OpenVINO CPU lists only FP32 here: FP16 is not offered, INT8 runs quantized files.
    reasons = {s.configuration.backend: s.reason for s in skipped}
    assert reasons["onnxruntime-cuda"] == "onnxruntime-cuda is not installed"
    assert "does not run fp16" in reasons["openvino"]
    assert reasons["onnxruntime-tensorrt"] == "onnxruntime-tensorrt is not installed"
    # The order is shuffled, and the same every time (so a resumed run keeps it).
    keys = [p.configuration.key for p in planned]
    assert keys != sorted(keys)
    again, _ = plan_collection(P2_H1, models, backends)
    assert [p.configuration.key for p in again] == keys
    other, _ = plan_collection(dataclasses.replace(P2_H1, order_seed=1), models, backends)
    assert [p.configuration.key for p in other] != keys
    # Thread counts are interleaved in one run, not one run per thread count.
    threads = [p.configuration.threads for p in planned if p.device == "CPU"][:12]
    assert len(set(threads)) == 3
    assert missing_calibration(planned) == sorted(P2_H1.models)
    assert missing_calibration([p for p in planned if p.precision.value != "int8"]) == []


def test_two_numbered_gpus_are_not_guessed(tmp_path: Path) -> None:
    from edgeforge.contracts.benchmark import Precision  # noqa: PLC0415

    ov = FakeBackend("openvino", {"GPU.0": frozenset(Precision), "GPU.1": frozenset(Precision)})
    planned, skipped = plan_collection(P2_H1, _models(tmp_path), {"openvino": ov})  # type: ignore[dict-item]
    assert planned == []
    assert any("no single GPU here (has: GPU.0, GPU.1)" in s.reason for s in skipped)


def test_missing_models_are_an_error(tmp_path: Path) -> None:
    models = _models(tmp_path)
    del models["yolox-s"]
    with pytest.raises(CollectionError, match="not loaded: yolox-s"):
        plan_collection(P2_H1, models, {})


# What a variant still needs ---------------------------------------------------------


def _attempt(
    role: AttemptRole,
    status: AttemptStatus,
    *,
    used: bool = False,
    device_name: str = "laptop-i5-1135g7",
    fingerprint_id: str = "sha256:" + "a" * 64,
    backend: str = "onnxruntime",
    version: str = "1.32.0",
) -> Attempt:
    measured = status is AttemptStatus.MEASURED
    return Attempt(
        protocol="P2-H1",
        protocol_hash=P2_H1.sha256,
        device_name=device_name,
        device_id=uuid.uuid4(),
        fingerprint_id=fingerprint_id,
        configuration_key="sha256:" + "c" * 64,
        model="yolox-nano",
        backend=backend,
        runtime_version=version,
        role=role,
        status=status,
        result_id=uuid.uuid4() if measured else None,
        used=used,
        error=None if measured else "boom",
        id=uuid.uuid4(),
    )


def test_pending_states() -> None:
    initial, remeasure = AttemptRole.INITIAL, AttemptRole.REMEASURE
    ok, failed = AttemptStatus.MEASURED, AttemptStatus.FAILED
    assert pending([], 2).initial_left == 2
    assert pending([_attempt(initial, failed)], 2).initial_left == 1
    gave_up = pending([_attempt(initial, failed), _attempt(initial, failed)], 2)
    assert gave_up.gave_up
    assert gave_up.errors == ("boom", "boom")
    assert pending([_attempt(initial, ok, used=True)], 2).settled
    noisy = _attempt(initial, ok)
    waiting = pending([noisy, _attempt(remeasure, failed)], 2)
    assert (waiting.remeasure_of, waiting.remeasure_left) == (noisy.id, 1)
    exhausted = pending([noisy, _attempt(remeasure, failed), _attempt(remeasure, failed)], 2)
    assert (exhausted.remeasure_of, exhausted.remeasure_left) == (noisy.id, 0)
    assert pending([noisy, _attempt(remeasure, ok, used=True)], 2).settled
    with pytest.raises(ValueError, match="needs its result id"):
        Attempt(**{**dataclasses.asdict(noisy), "result_id": None})
    failed_used = dataclasses.asdict(_attempt(initial, failed)) | {"used": True}
    with pytest.raises(ValueError, match="only a measured attempt"):
        Attempt(**failed_used)


def test_consistency_refuses_mixed_machines_and_versions() -> None:
    mine = "sha256:" + "a" * 64
    ok = [_attempt(AttemptRole.INITIAL, AttemptStatus.MEASURED, used=True)]
    check_consistency(P2_H1, "laptop-i5-1135g7", mine, {"onnxruntime": "1.32.0"}, ok)
    with pytest.raises(CollectionError, match="defines devices"):
        check_consistency(P2_H1, "my-laptop", mine, {}, [])
    with pytest.raises(CollectionError, match="collects it again"):
        check_consistency(P2_H1, "laptop-i5-1135g7", "sha256:" + "b" * 64, {}, ok)
    with pytest.raises(CollectionError, match="never mixes versions"):
        check_consistency(P2_H1, "laptop-i5-1135g7", mine, {"onnxruntime": "1.33.0"}, ok)
    with pytest.raises(CollectionError, match="it is now not installed"):
        check_consistency(P2_H1, "laptop-i5-1135g7", mine, {"onnxruntime": None}, ok)
    with pytest.raises(CollectionError, match="cannot also be 'raspberry-pi'"):
        check_consistency(P2_H1, "raspberry-pi", mine, {}, ok)
    elsewhere = [
        dataclasses.replace(ok[0], device_name="rtx5080-box", fingerprint_id="sha256:" + "e" * 64)
    ]
    check_consistency(P2_H1, "laptop-i5-1135g7", mine, {}, elsewhere)


# Collecting ---------------------------------------------------------------------------


def _result(manifest: BenchmarkManifest, p50s: list[float]) -> BenchmarkResult:
    metrics: dict[Metric, MetricValue | NotMeasured] = {}
    for metric in manifest.measured:
        scale = {Metric.LATENCY_MS_P50: 1.0, Metric.LATENCY_MS_P95: 1.2}.get(metric)
        values = tuple(v * scale for v in p50s) if scale else tuple(2.0 for _ in p50s)
        metrics[metric] = MetricValue(value=statistics.median(values), repeat_values=values)
    metrics[Metric.PEAK_ACCELERATOR_MEMORY_MB] = NotMeasured(not_measured="unavailable")
    return BenchmarkResult(
        schema_version=2,
        manifest_hash=manifest.conditions_hash(),
        kind="measured",  # type: ignore[arg-type]
        metrics=metrics,
        created_at=NOW,
    )


TICKS = itertools.count()
"""Shared by every collector in a test, so stored attempts keep their order on resume."""
QUIET = [10.0, 10.1, 9.9, 10.0, 10.05, 9.95, 10.0, 10.0, 10.1, 9.9]
NOISY = [10.0, 14.0, 8.0, 12.0, 9.0, 13.0, 10.0, 8.0, 12.0, 15.0]


def _failure() -> BenchmarkFailedError:
    outcome = RunOutcome(
        status=RunStatus.TIMED_OUT,
        error=TaskError(type="Timeout", message="too slow"),
        duration_s=1.0,
    )
    return BenchmarkFailedError(0, outcome)


class Script:
    """A fake benchmark: each call takes the next step (p50s to report, or a failure),
    and runs one runner task per repeat so the environment is observed as in real use."""

    def __init__(self, steps: list[list[float] | BaseException]) -> None:
        self.steps: Iterator[list[float] | BaseException] = iter(steps)
        self.calls: list[BenchmarkManifest] = []

    def __call__(
        self, manifest: BenchmarkManifest, path: Path, limits: Limits, run: Runner
    ) -> BenchmarkResult:
        self.calls.append(manifest)
        step = next(self.steps)
        repeats = manifest.protocol.repeats
        for _ in range(repeats if not isinstance(step, BaseException) else 1):
            run(TaskSpec(target="unused:unused", payload={}), limits)
        if isinstance(step, BaseException):
            raise step
        return _result(manifest, step[:repeats])


def _fake_probe() -> EnvironmentProbe:
    clock = iter(float(t) for t in range(1000))
    cpu = iter((float(10 * t), float(5 * t)) for t in range(1000))
    browser = iter(float(t) for t in range(1000))

    def processes() -> tuple[dict[int, ProcessSample], int]:
        return {7: ProcessSample("chrome", 1.0, next(browser))}, 0

    return EnvironmentProbe(
        processes=processes,
        power=lambda: (PowerSource.AC, 90.0),
        cpu_counters=lambda: next(cpu),
        excluded=set,
        available_memory=lambda: 8 * GIB,
        cpu_count=4,
        wall=lambda: next(clock),
    )


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Engine, LocalArtifactStore, Path]:
    engine = make_engine(sqlite_url(tmp_path / "db.sqlite"))
    upgrade(engine)
    return engine, LocalArtifactStore(tmp_path / "store"), tmp_path


def _collector(
    setup: tuple[Engine, LocalArtifactStore, Path],
    script: Script,
    protocol: CollectionProtocol = FAST,
    **overrides: object,
) -> Collector:
    engine, store, tmp_path = setup
    fingerprint = _fingerprint()
    settings: dict[str, object] = {
        "protocol": protocol,
        "protocol_hash": P2_H1.sha256,
        "device_name": "laptop-i5-1135g7",
        "fingerprint": fingerprint,
        "device_id": DeviceRegistry(engine).register(fingerprint, name="laptop"),
        "results": ResultStore(engine),
        "experiments": ExperimentStore(engine, clock=lambda: NOW + timedelta(seconds=next(TICKS))),
        "store": store,
        "variants": Variants(tmp_path / "variants"),
        "benchmark": script,
        "run_task": lambda spec, limits: RunOutcome(status=RunStatus.SUCCEEDED, duration_s=0.1),
        "probe": _fake_probe(),
        "free_memory": lambda: 8 * GIB,
        "sleep": lambda _s: None,
        "clock": lambda: NOW,
    }
    settings.update(overrides)
    return Collector(**settings)  # type: ignore[arg-type]


def _planned(tmp_path: Path, names: tuple[str, ...] = ("yolox-nano",)) -> list[Planned]:
    models = _models(tmp_path)
    return [
        Planned(
            Configuration(n, "onnxruntime", "CPU", "fp32", 2),
            OnnxRuntimeBackend(),
            "CPU",
            models[n],
        )
        for n in names
    ]


def _stored(setup: tuple[Engine, LocalArtifactStore, Path]) -> list[Attempt]:
    return ExperimentStore(setup[0]).attempts("P2-H1", "laptop-i5-1135g7")


def test_a_quiet_variant_is_measured_once_and_tagged(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    script = Script([QUIET])
    collector = _collector(setup, script)
    (item,) = _planned(setup[2])
    (outcome,) = collector.run([item])
    assert outcome.status is VariantStatus.MEASURED, outcome.detail
    assert outcome.detail.startswith("p50 10.05 ms, CV 0.7%, background CPU up to 25%")
    (manifest,) = script.calls
    assert manifest.protocol.repeats == 2
    assert manifest.runtime.threads == 2
    (attempt,) = _stored(setup)
    assert attempt.protocol_hash == P2_H1.sha256
    assert attempt.configuration_key == item.configuration.key
    assert (attempt.role, attempt.status, attempt.used, attempt.noisy) == (
        AttemptRole.INITIAL,
        AttemptStatus.MEASURED,
        True,
        False,
    )
    assert attempt.p50_cv is not None
    assert attempt.p50_cv < 0.05
    assert attempt.runtime_version == OnnxRuntimeBackend().version()
    assert len(attempt.environment) == 2
    first = attempt.environment[0]
    assert first.power is PowerSource.AC
    assert first.top_processes[0].name == "chrome"
    assert first.background_cpu == pytest.approx(0.25)  # 1 CPU-second per second of 4
    results = ResultStore(setup[0]).for_device(collector.device_id)
    assert [m.conditions_hash() for m, _ in results] == [manifest.conditions_hash()]
    # Resuming skips it.
    (again,) = _collector(setup, Script([])).run([item])
    assert again.status is VariantStatus.SETTLED_BEFORE


def test_a_noisy_variant_is_measured_again_with_more_repeats(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    script = Script([NOISY, QUIET])
    messages: list[str] = []
    (item,) = _planned(setup[2])
    (outcome,) = _collector(setup, script, log=messages.append).run([item])
    assert outcome.status is VariantStatus.MEASURED
    assert "(re-measured)" in outcome.detail
    assert [m.protocol.repeats for m in script.calls] == [2, 3]
    assert any("measuring again with 3 repeats" in m for m in messages)
    first, second = _stored(setup)
    assert (first.role, first.used, first.noisy) == (AttemptRole.INITIAL, False, True)
    assert (second.role, second.used, second.noisy) == (AttemptRole.REMEASURE, True, False)
    assert len(second.environment) == 3


def test_still_noisy_is_kept_and_flagged(setup: tuple[Engine, LocalArtifactStore, Path]) -> None:
    (item,) = _planned(setup[2])
    (outcome,) = _collector(setup, Script([NOISY, NOISY])).run([item])
    assert outcome.status is VariantStatus.NOISY
    assert "flagged noisy" in outcome.detail
    _, second = _stored(setup)
    assert (second.used, second.noisy) == (True, True)


def test_failed_remeasurement_falls_back_to_the_flagged_first_result(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    (item,) = _planned(setup[2])
    (outcome,) = _collector(setup, Script([NOISY, _failure(), _failure()])).run([item])
    assert outcome.status is VariantStatus.NOISY
    assert "5-repeat result is used and flagged" in outcome.detail
    first, *failures = _stored(setup)
    assert (first.used, first.noisy) == (True, True)
    assert [(a.role, a.status) for a in failures] == [
        (AttemptRole.REMEASURE, AttemptStatus.FAILED)
    ] * 2


def test_interrupted_before_remeasuring_resumes_with_the_remeasurement(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    (item,) = _planned(setup[2])
    stop = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        list(_collector(setup, Script([NOISY, stop])).run([item]))
    resumed = Script([QUIET])
    (outcome,) = _collector(setup, resumed).run([item])
    assert outcome.status is VariantStatus.MEASURED
    assert [m.protocol.repeats for m in resumed.calls] == [3]


def test_failures_are_recorded_retried_once_then_reported(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    first, second = _planned(setup[2], ("yolox-nano", "yolox-s"))
    script = Script([_failure(), QUIET, _failure(), _failure()])
    outcomes = list(_collector(setup, script).run([first, second]))
    assert [o.status for o in outcomes] == [VariantStatus.MEASURED, VariantStatus.FAILED]
    assert "failed twice" in outcomes[1].detail
    assert "timed_out" in outcomes[1].detail
    stored = _stored(setup)
    failed = [a for a in stored if a.status is AttemptStatus.FAILED]
    assert len(failed) == 3
    assert all(a.error and "BenchmarkFailedError" in a.error for a in failed)
    assert all(len(a.environment) == 1 for a in failed)  # conditions kept for failures too
    # A variant that failed twice stays failed on resume, without running again.
    later = Script([])
    resumed = list(_collector(setup, later).run([first, second]))
    assert [o.status for o in resumed] == [VariantStatus.SETTLED_BEFORE, VariantStatus.FAILED]
    assert later.calls == []


def test_one_failure_then_resume_gets_the_second_try(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    (item,) = _planned(setup[2])
    with pytest.raises(KeyboardInterrupt):
        list(_collector(setup, Script([_failure(), KeyboardInterrupt()])).run([item]))
    (outcome,) = _collector(setup, Script([QUIET])).run([item])
    assert outcome.status is VariantStatus.MEASURED
    assert [a.status for a in _stored(setup)] == [AttemptStatus.FAILED, AttemptStatus.MEASURED]


def test_low_memory_waits_with_backoff_then_continues(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    readings = iter([1 * GIB, 2 * GIB, 2 * GIB, 8 * GIB])
    pauses: list[float] = []
    (item,) = _planned(setup[2])
    collector = _collector(
        setup, Script([QUIET]), free_memory=lambda: next(readings), sleep=pauses.append
    )
    (outcome,) = collector.run([item])
    assert outcome.status is VariantStatus.MEASURED
    assert pauses == [30.0, 60.0, 120.0]


def test_low_memory_for_too_long_stops_and_leaves_the_rest_unrun(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    protocol = dataclasses.replace(FAST, max_wait_s=100.0, longest_pause_s=40.0)
    pauses: list[float] = []
    items = _planned(setup[2], ("yolox-nano", "yolox-s"))
    collector = _collector(
        setup, Script([]), protocol, free_memory=lambda: 1 * GIB, sleep=pauses.append
    )
    outcomes = list(collector.run(items))
    assert [o.status for o in outcomes] == [VariantStatus.NOT_RUN] * 2
    assert "run again to resume" in outcomes[0].detail
    assert pauses == [30.0, 40.0, 30.0]  # capped pauses, never past the total
    assert _stored(setup) == []


def test_int8_without_calibration_fails_the_attempt(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    models = _models(setup[2])
    item = Planned(
        Configuration("yolox-nano", "onnxruntime", "CPU", "int8", 1),
        OnnxRuntimeBackend(),
        "CPU",
        models["yolox-nano"],
    )
    (outcome,) = _collector(setup, Script([])).run([item])
    assert outcome.status is VariantStatus.FAILED
    assert "calibration set" in outcome.detail


# The commands -------------------------------------------------------------------------


def _run_cli(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_refuses_superseded_and_unknown_devices(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run_cli(
        ["experiment", "collect", "P1-H1", "--device-name", "laptop-i5-1135g7", "--dry-run"],
        capsys,
    )
    assert code == 1
    assert "superseded by P2-H1" in err
    code, _, err = _run_cli(
        ["experiment", "collect", "P2-H1", "--device-name", "my-pc", "--dry-run"], capsys
    )
    assert code == 1
    assert "not 'my-pc'" in err


def test_cli_status_counts_settled_variants(
    setup: tuple[Engine, LocalArtifactStore, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    items = _planned(setup[2], ("yolox-nano", "yolox-s", "yolox-tiny"))
    script = Script([QUIET, NOISY, NOISY, _failure(), _failure()])
    list(_collector(setup, script).run(items))
    db = str(setup[2] / "db.sqlite")
    code, out, _ = _run_cli(["experiment", "status", "P2-H1", "--db", db], capsys)
    assert code == 0
    assert out.strip() == (
        "laptop-i5-1135g7: 2 variants settled (1 flagged noisy), 1 failed twice, 0 unfinished"
    )
    code, out, _ = _run_cli(
        ["experiment", "status", "P2-H1", "--db", db, "--device-name", "rtx5080-box"], capsys
    )
    assert (code, out.strip()) == (0, "no P2-H1 attempts recorded")


def test_cli_dry_run_writes_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from edgeforge import cli_experiment, profile  # noqa: PLC0415

    models = _models(tmp_path)
    monkeypatch.setattr(profile, "zoo_model", lambda name, cache, calibration=None: models[name])
    monkeypatch.chdir(REPO)
    out = tmp_path / "plan.json"
    code, stdout, err = _run_cli(
        [
            "experiment",
            "collect",
            "P2-H1",
            "--device-name",
            "laptop-i5-1135g7",
            "--dry-run",
            "--out",
            str(out),
        ],
        capsys,
    )
    assert code == 0, err
    assert "warning: INT8 configurations need a calibration set" in err
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["protocol_hash"] == P2_H1.sha256
    total = len(document["planned"]) + len(document["not_offered"])
    assert total == len(h1_configurations(P2_H1.models))
    assert f"{len(document['planned'])} configurations planned" in stdout
    assert cli_experiment is not None
    # Without --dry-run the missing calibration sets are an error, before anything runs.
    code, _, err = _run_cli(
        ["experiment", "collect", "P2-H1", "--device-name", "laptop-i5-1135g7", "--db", "x"],
        capsys,
    )
    assert code == 1
    assert "need a calibration set" in err


def test_real_benchmark_records_every_repeats_conditions(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    """End to end on ONNX Runtime: real child processes, real process sweeps."""
    from edgeforge.research.collect import _default_benchmark  # noqa: PLC0415
    from edgeforge.runner import run_task  # noqa: PLC0415

    (item,) = _planned(setup[2])
    collector = _collector(
        setup,
        Script([]),
        benchmark=_default_benchmark,
        run_task=run_task,
        probe=EnvironmentProbe(),
        limits=Limits(timeout_s=120.0, memory_bytes=2 * GIB),
    )
    (outcome,) = collector.run([item])
    assert outcome.status in {VariantStatus.MEASURED, VariantStatus.NOISY}, outcome.detail
    used = [a for a in _stored(setup) if a.used]
    assert len(used) == 1
    expected = FAST.repeats if used[0].role is AttemptRole.INITIAL else FAST.remeasure_repeats
    assert len(used[0].environment) == expected
    assert all(e.duration_s > 0 for e in used[0].environment)
