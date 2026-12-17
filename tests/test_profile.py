"""Device profiling: the grid, variants, resuming and the free-memory floor (ADR 0036)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import Engine

from edgeforge.backends import Backend, UnsupportedError
from edgeforge.backends.conformance import AFFINE_ONNX
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.benchmark.run import BenchmarkFailedError, UnsupportedManifestError
from edgeforge.cli import main
from edgeforge.contracts.agent import DeviceFingerprint, FingerprintBody
from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    Metric,
    MetricValue,
    NotMeasured,
    Precision,
)
from edgeforge.db import make_engine, sqlite_url, upgrade
from edgeforge.db.devices import DeviceRegistry
from edgeforge.db.results import ResultStore
from edgeforge.profile import (
    GIB,
    Cell,
    CellStatus,
    ProfileError,
    ProfileModel,
    Profiler,
    Protocol,
    Variants,
    build_manifest,
    device_info,
    file_model,
    plan_grid,
)
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskError
from edgeforge.storage.local import LocalArtifactStore
from tests.benchmark.models import relu_model
from tests.db.test_devices import _fingerprint

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
FAST = Protocol(warmup_runs=1, measured_runs=3, repeats=2, threads=1)


@dataclass
class FakeBackend:
    """Just enough of a backend for planning."""

    name: str
    listed: dict[str, frozenset[Precision]]
    quantized_formats: frozenset[str] = frozenset()
    converts_on_load: bool = False
    installed: str | None = "1.0"
    repeat_target: str = "unused:unused"

    def version(self) -> str | None:
        return self.installed

    def devices(self) -> tuple[str, ...]:
        return tuple(self.listed)

    def precisions(self, device: str) -> frozenset[Precision]:
        if device not in self.listed:
            raise UnsupportedError(device)
        return self.listed[device]


def _model(tmp_path: Path, name: str = "relu", calibration: Path | None = None) -> ProfileModel:
    path = relu_model(tmp_path / f"{name}.onnx", [1, 3, 8, 8])
    return ProfileModel(name, path, {"x": (1, 3, 8, 8)}, calibration_dir=calibration)


def test_plan_grid_keeps_only_runnable_cells(tmp_path: Path) -> None:
    cpu = FakeBackend("cpu-rt", {"CPU": frozenset({Precision.FP32})}, frozenset({"qdq"}))
    gpu = FakeBackend("gpu-rt", {"CPU": frozenset({Precision.FP32}), "GPU": frozenset(Precision)})
    absent = FakeBackend("absent", {"CPU": frozenset(Precision)}, installed=None)
    model = _model(tmp_path)
    backends: list[Backend] = [cpu, gpu, absent]  # type: ignore[list-item]
    three = [Precision.FP32, Precision.FP16, Precision.INT8]
    labels = [c.label for c in plan_grid([model], backends, three)]
    assert labels == [
        "relu cpu-rt/CPU fp32",
        "relu cpu-rt/CPU int8",  # quantized files run, though the CPU lists only FP32
        "relu gpu-rt/CPU fp32",
        "relu gpu-rt/GPU fp32",
        "relu gpu-rt/GPU fp16",
        "relu gpu-rt/GPU int8",
    ]
    only_gpu = plan_grid([model], backends, [Precision.FP16, Precision.FP32], ["gpu"])
    assert [c.label for c in only_gpu] == ["relu gpu-rt/GPU fp16", "relu gpu-rt/GPU fp32"]


def test_device_info_names_the_accelerator() -> None:
    fingerprint = _fingerprint(ram_gb=8)
    cpu = device_info(fingerprint, "CPU")
    assert (cpu.os, cpu.cpu, cpu.ram_gb, cpu.accelerator) == (
        "Debian GNU/Linux 12",
        "Cortex-A76",
        8.0,
        None,
    )
    assert device_info(fingerprint, "GPU").accelerator == "GPU"  # none discovered
    body = fingerprint.model_dump(mode="json", exclude={"fingerprint_id"})
    body["accelerators"] = [{"kind": "gpu", "vendor": "NVIDIA", "model": "GeForce RTX 5080"}]
    with_gpu = DeviceFingerprint.from_body(FingerprintBody.model_validate(body))
    assert device_info(with_gpu, "GPU").accelerator == "NVIDIA GeForce RTX 5080"
    assert device_info(with_gpu, "NPU").accelerator == "NPU"
    assert device_info(with_gpu, "CPU").accelerator is None


def _measured(manifest: BenchmarkManifest) -> BenchmarkResult:
    metrics: dict[Metric, MetricValue | NotMeasured] = {
        m: MetricValue(value=2.0, repeat_values=(2.0, 2.0)) for m in manifest.measured
    }
    metrics[Metric.PEAK_ACCELERATOR_MEMORY_MB] = NotMeasured(not_measured="unavailable")
    return BenchmarkResult(
        schema_version=2,
        manifest_hash=manifest.conditions_hash(),
        kind="measured",  # type: ignore[arg-type]
        metrics=metrics,
        created_at=NOW,
    )


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Engine, LocalArtifactStore, Path]:
    engine = make_engine(sqlite_url(tmp_path / "db.sqlite"))
    upgrade(engine)
    return engine, LocalArtifactStore(tmp_path / "store"), tmp_path


def _profiler(
    setup: tuple[Engine, LocalArtifactStore, Path], **overrides: object
) -> tuple[Profiler, list[Path]]:
    engine, store, tmp_path = setup
    fingerprint = _fingerprint()
    ran: list[Path] = []

    def benchmark(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
        ran.append(path)
        return _measured(manifest)

    settings: dict[str, object] = {
        "fingerprint": fingerprint,
        "device_id": DeviceRegistry(engine).register(fingerprint, name="lab-pi"),
        "results": ResultStore(engine),
        "store": store,
        "variants": Variants(tmp_path / "variants"),
        "protocol": FAST,
        "benchmark": benchmark,
        "free_memory": lambda: 8 * GIB,
        "clock": lambda: NOW,
    }
    settings.update(overrides)
    return Profiler(**settings), ran  # type: ignore[arg-type]


def test_measured_cells_are_stored_and_resumed(
    setup: tuple[Engine, LocalArtifactStore, Path],
) -> None:
    engine, store, tmp_path = setup
    model = _model(tmp_path)
    cell = Cell(model, OnnxRuntimeBackend(), "CPU", Precision.FP32)
    profiler, ran = _profiler(setup)
    (first,) = profiler.run([cell])
    assert first.status is CellStatus.MEASURED, first.detail
    assert first.detail == "p50 2.0 ms, 2.0 fps, peak 2.0 MiB"
    assert ran == [model.path]
    stored = ResultStore(engine).for_device(profiler.device_id)
    ((manifest, result),) = stored
    assert manifest.model.artifact == store.put_file(model.path).digest
    assert manifest.runtime.threads == 1
    assert manifest.protocol.repeats == FAST.repeats
    assert result.manifest_hash == first.manifest_hash
    assert first.to_json()["record_id"] == str(first.record_id)

    (again,) = profiler.run([cell])
    assert again.status is CellStatus.ALREADY_RECORDED
    assert len(ran) == 1
    forced, _ = _profiler(setup, again=True)
    (repeat,) = forced.run([cell])
    assert repeat.status is CellStatus.MEASURED


def test_low_memory_stops_the_profile(setup: tuple[Engine, LocalArtifactStore, Path]) -> None:
    tmp_path = setup[2]
    cells = [
        Cell(_model(tmp_path, name), OnnxRuntimeBackend(), "CPU", Precision.FP32)
        for name in ("a", "b", "c")
    ]
    readings = iter([8 * GIB, 2 * GIB])
    profiler, ran = _profiler(setup, free_memory=lambda: next(readings))
    outcomes = list(profiler.run(cells))
    assert [o.status for o in outcomes] == [
        CellStatus.MEASURED,
        CellStatus.NOT_RUN,
        CellStatus.NOT_RUN,
    ]
    assert "2.0 GiB free, below the 3.0 GiB floor" in outcomes[1].detail
    assert len(ran) == 1


def test_skips_and_failures_are_reported(setup: tuple[Engine, LocalArtifactStore, Path]) -> None:
    tmp_path = setup[2]
    model = _model(tmp_path)
    ort = OnnxRuntimeBackend()
    no_calibration = Cell(model, ort, "CPU", Precision.INT8)
    profiler, ran = _profiler(setup)
    (skipped,) = profiler.run([no_calibration])
    assert skipped.status is CellStatus.SKIPPED
    assert "calibration set" in skipped.detail
    assert ran == []

    def unsupported(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
        raise UnsupportedManifestError("device 'CPU' is not available")

    def failing(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
        outcome = RunOutcome(
            status=RunStatus.MEMORY_EXCEEDED,
            error=TaskError(type="MemoryLimitExceeded", message="too much"),
            duration_s=1.0,
        )
        raise BenchmarkFailedError(0, outcome)

    cell = Cell(model, ort, "CPU", Precision.FP32)
    (refused,) = _profiler(setup, benchmark=unsupported)[0].run([cell])
    assert refused.status is CellStatus.SKIPPED
    (failed,) = _profiler(setup, benchmark=failing)[0].run([cell])
    assert failed.status is CellStatus.FAILED
    assert "memory_exceeded" in failed.detail
    assert ResultStore(setup[0]).recorded([failed.manifest_hash or ""]) == set()


def test_fp16_variants_are_made_once_and_checked(tmp_path: Path) -> None:
    path = tmp_path / "affine.onnx"
    path.write_bytes(AFFINE_ONNX)  # has weights to convert
    model = ProfileModel("affine", path, {"x": (2, 4)})
    variants = Variants(tmp_path / "variants")
    stored_as_is = FakeBackend("ov", {"CPU": frozenset(Precision)}, converts_on_load=True)
    converting = Cell(model, stored_as_is, "CPU", Precision.FP16)  # type: ignore[arg-type]
    assert variants.file_for(converting) == model.path
    plain = FakeBackend("ort", {"CPU": frozenset(Precision)})
    cell = Cell(model, plain, "CPU", Precision.FP16)  # type: ignore[arg-type]
    made = variants.file_for(cell)
    assert isinstance(made, Path)
    assert made.parent == tmp_path / "variants"
    assert made.name.startswith("affine-")
    assert made.name.endswith("-fp16.onnx")
    stamp = made.stat().st_mtime_ns
    assert variants.file_for(cell) == made
    assert made.stat().st_mtime_ns == stamp  # reused, not remade
    made.chmod(0o644)
    made.write_bytes(made.read_bytes() + b"\0")
    with pytest.raises(ProfileError, match="does not match its record"):
        variants.file_for(cell)


def test_file_model_needs_fixed_inputs(tmp_path: Path) -> None:
    fixed = file_model(relu_model(tmp_path / "fixed.onnx", [1, 3, 8, 8]))
    assert (fixed.name, fixed.input_shapes) == ("fixed", {"x": (1, 3, 8, 8)})
    with pytest.raises(ProfileError, match="fixed input sizes"):
        file_model(relu_model(tmp_path / "dynamic.onnx"))
    with pytest.raises(ProfileError, match="only supported for curated models"):
        file_model(tmp_path / "fixed.onnx", tmp_path / "calibration")


def test_manifest_is_v2_with_every_metric(tmp_path: Path) -> None:
    cell = Cell(_model(tmp_path), OnnxRuntimeBackend(), "CPU", Precision.FP32)
    manifest = build_manifest(cell, cell.model.path, _fingerprint(), FAST, NOW)
    assert manifest.schema_version == 2
    assert Metric.PEAK_ACCELERATOR_MEMORY_MB in manifest.measured
    assert Metric.LATENCY_MS_P99 not in manifest.measured  # 3 runs: too few for p99
    many = Protocol(measured_runs=100)
    with_p99 = build_manifest(cell, cell.model.path, _fingerprint(), many, NOW)
    assert Metric.LATENCY_MS_P99 in with_p99.measured
    assert manifest.model.input_shapes == {"x": (1, 3, 8, 8)}
    assert manifest.provenance.started_at == NOW


def test_cli_profiles_a_model_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = relu_model(tmp_path / "relu.onnx", [1, 3, 8, 8])
    db = tmp_path / "profile.sqlite"
    common = [
        "profile",
        "--db",
        str(db),
        "--store",
        str(tmp_path / "store"),
        "--model",
        str(model),
        "--backend",
        "onnxruntime",
        "--precision",
        "fp32",
        "--repeats",
        "2",
        "--runs",
        "3",
        "--warmup",
        "1",
        "--threads",
        "1",
        "--home",
        str(tmp_path / "home"),
        "--min-free-gb",
        "0",
    ]
    assert main([*common, "--dry-run"]) == 0
    assert capsys.readouterr().out.splitlines() == ["relu onnxruntime/CPU fp32", "1 cells"]
    out = tmp_path / "outcomes.json"
    assert main([*common, "--out", str(out)]) == 0, capsys.readouterr().err
    printed = capsys.readouterr().out
    assert "[1/1] relu onnxruntime/CPU fp32 measured: p50" in printed
    document = json.loads(out.read_text(encoding="utf-8"))
    assert [o["status"] for o in document["outcomes"]] == ["measured"]
    engine = make_engine(sqlite_url(db))
    import uuid  # noqa: PLC0415

    ((manifest, result),) = ResultStore(engine).for_device(uuid.UUID(document["device_id"]))
    assert result.manifest_hash == manifest.conditions_hash()
    p50 = result.metrics[Metric.LATENCY_MS_P50]
    assert isinstance(p50, MetricValue)
    assert p50.value > 0
    assert main(common) == 0  # second run: already recorded
    assert "already_recorded" in capsys.readouterr().out


def test_cli_rejects_bad_arguments(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["profile", "--db", str(tmp_path / "db"), "--store", str(tmp_path / "s")]
    assert main([*base, "--model", "no-such-model", "--dry-run"]) == 1
    assert "unknown model" in capsys.readouterr().err
    model = str(relu_model(tmp_path / "relu.onnx", [1, 3, 8, 8]))
    assert main([*base, "--model", model, "--calibration", "broken", "--dry-run"]) == 1
    assert "MODEL=DIR" in capsys.readouterr().err
    assert main([*base, "--model", model, "--calibration", "other=dir", "--dry-run"]) == 1
    assert "models not profiled" in capsys.readouterr().err
    assert main([*base, "--model", model, "--repeats", "0", "--dry-run"]) == 1
    assert "--repeats" in capsys.readouterr().err
