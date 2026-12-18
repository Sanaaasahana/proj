"""``edgeforge fit``: staged measuring, prediction at the interval bound, one report (ADR 0042)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

from edgeforge.backends import Backend
from edgeforge.cli import main
from edgeforge.cli_fit import calibration_dirs
from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    Metric,
    MetricValue,
    NotMeasured,
    Precision,
)
from edgeforge.contracts.plan import PlanSpec
from edgeforge.contracts.research import hash_file
from edgeforge.db import make_engine, sqlite_url, upgrade
from edgeforge.db.devices import DeviceRegistry
from edgeforge.db.results import ResultStore
from edgeforge.fit import (
    Evidence,
    FitError,
    TrainingData,
    fit_measured,
    fit_predicted,
    prediction_setups,
)
from edgeforge.plan import Verdict
from edgeforge.predict.dataset import configuration_roles
from edgeforge.predict.devices import DeviceProfile
from edgeforge.profile import GIB, ProfileModel, Profiler, Protocol, Variants
from edgeforge.runner import Limits
from edgeforge.storage.local import LocalArtifactStore
from tests.benchmark.models import relu_model
from tests.db.test_devices import _fingerprint
from tests.predict.test_model import DEVICES, FAST_GRID, MODELS, _examples
from tests.test_profile import FakeBackend

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
FAST = Protocol(warmup_runs=1, measured_runs=3, repeats=2, threads=1)
LATENCY_MS = {"fp32": 10.0, "fp16": 7.0, "int8": 4.0}
TRAINING = {m: MODELS[m] for m in ("yolox-nano", "yolox-tiny", "yolox-s")}


def _spec(latency: float, **extra: Any) -> PlanSpec:
    return PlanSpec.model_validate(
        {
            "schema_version": 1,
            "limits": {"latency_ms_p50": latency, **extra},
            "objective": "latency_ms_p50",
        }
    )


def _result(manifest: BenchmarkManifest) -> BenchmarkResult:
    elements = math.prod(math.prod(shape) for shape in manifest.model.input_shapes.values())
    latency = LATENCY_MS[manifest.model.precision.value] * elements / (3 * 8 * 8)
    values = {
        Metric.THROUGHPUT_FPS: 1000.0 / latency,
        Metric.PEAK_RSS_MB: 100.0,
        Metric.LOAD_TIME_MS: 50.0,
    }
    metrics: dict[Metric, MetricValue | NotMeasured] = {}
    for metric in manifest.measured:
        if metric is Metric.PEAK_ACCELERATOR_MEMORY_MB:
            metrics[metric] = NotMeasured(not_measured="unavailable")
        else:
            value = values.get(metric, latency)
            metrics[metric] = MetricValue(value=value, repeat_values=(value, value))
    return BenchmarkResult(
        schema_version=2,
        manifest_hash=manifest.conditions_hash(),
        kind="measured",  # type: ignore[arg-type]
        metrics=metrics,
        created_at=NOW,
    )


class FakeVariants(Variants):
    """Makes an INT8 'copy' without a real calibration run, and counts the copies made."""

    def __init__(self, work_dir: Path) -> None:
        super().__init__(work_dir)
        self.made: list[Precision] = []

    def variant(self, model: ProfileModel, precision: Precision) -> Path:
        out = self.path_for(model, precision)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(model.path.read_bytes() + precision.value.encode())
            self.made.append(precision)
        return out


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    engine = make_engine(sqlite_url(tmp_path / "db.sqlite"))
    upgrade(engine)
    return engine


def _profiler(
    engine: Engine, tmp_path: Path, free: list[int] | None = None
) -> tuple[Profiler, FakeVariants, list[str]]:
    fingerprint = _fingerprint()
    ran: list[str] = []
    readings = iter(free or [])

    def benchmark(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
        ran.append(manifest.model.precision.value)
        return _result(manifest)

    variants = FakeVariants(tmp_path / "variants")
    profiler = Profiler(
        fingerprint=fingerprint,
        device_id=DeviceRegistry(engine).register(fingerprint, name="lab-pi"),
        results=ResultStore(engine),
        store=LocalArtifactStore(tmp_path / "store"),
        variants=variants,
        protocol=FAST,
        benchmark=benchmark,
        free_memory=lambda: next(readings, 8 * GIB),
        clock=lambda: NOW,
    )
    return profiler, variants, ran


def _model(
    tmp_path: Path, calibration: Path | None = None, name: str = "relu", side: int = 8
) -> ProfileModel:
    shape = (1, 3, side, side)
    path = relu_model(tmp_path / f"{name}.onnx", list(shape))
    return ProfileModel(name, path, {"x": shape}, calibration_dir=calibration)


CPU: list[Backend] = [
    FakeBackend("cpu-rt", {"CPU": frozenset({Precision.FP32})}, frozenset({"qdq"}))  # type: ignore[list-item]
]


def test_feasible_without_quantizing(engine: Engine, tmp_path: Path) -> None:
    profiler, variants, ran = _profiler(engine, tmp_path)
    model = _model(tmp_path, calibration=tmp_path)
    report = fit_measured(_spec(12.0), [model], CPU, profiler)
    assert report.ok
    assert report.evidence is Evidence.MEASURED
    assert ran == ["fp32"]
    assert variants.made == []
    assert [s.name for s in report.stages] == ["fp32-fp16"]
    assert report.result.plan is not None
    assert report.result.plan.label == "relu cpu-rt/CPU fp32 t1"
    assert report.model_file is not None
    assert report.model_file.path == model.path
    assert "INT8 was not tried" in report.notes[0]
    document = json.loads(json.dumps(report.to_json()))
    assert document["fit_report_version"] == 2
    assert document["result"]["verdict"] == "feasible"
    assert document["models"] == [{"name": "relu", "sha256": hash_file(model.path)}]


def test_quantizes_only_when_needed(engine: Engine, tmp_path: Path) -> None:
    profiler, variants, ran = _profiler(engine, tmp_path)
    model = _model(tmp_path, calibration=tmp_path)
    report = fit_measured(_spec(5.0), [model], CPU, profiler)
    assert ran == ["fp32", "int8"]
    assert variants.made == [Precision.INT8]
    assert [(s.name, s.verdict) for s in report.stages] == [
        ("fp32-fp16", Verdict.INFEASIBLE),
        ("int8", Verdict.FEASIBLE),
    ]
    assert report.result.plan is not None
    assert report.result.plan.precision == "int8"
    assert report.model_file is not None
    assert report.model_file.path == variants.path_for(model, Precision.INT8)
    assert report.model_file.sha256 == hash_file(report.model_file.path)

    again = fit_measured(_spec(5.0), [model], CPU, profiler)  # recorded before: nothing reruns
    assert ran == ["fp32", "int8"]
    assert again.result.plan is not None
    assert again.result.plan.label == report.result.plan.label
    assert {o.status.value for s in again.stages for o in s.outcomes} == {"already_recorded"}


def test_without_calibration_int8_is_suggested(engine: Engine, tmp_path: Path) -> None:
    profiler, _, ran = _profiler(engine, tmp_path)
    report = fit_measured(_spec(5.0), [_model(tmp_path)], CPU, profiler)
    assert not report.ok
    assert report.result.verdict is Verdict.INFEASIBLE
    assert ran == ["fp32"]
    assert any("--calibration" in note for note in report.notes)
    assert report.model_file is None


def test_low_memory_stops_before_int8(engine: Engine, tmp_path: Path) -> None:
    profiler, variants, ran = _profiler(engine, tmp_path, free=[2 * GIB])
    report = fit_measured(_spec(5.0), [_model(tmp_path, calibration=tmp_path)], CPU, profiler)
    assert ran == []
    assert variants.made == []
    assert any("low free memory" in note for note in report.notes)
    assert report.result.verdict is Verdict.INFEASIBLE


def test_old_records_of_other_conditions_are_not_planned_on(engine: Engine, tmp_path: Path) -> None:
    profiler, _, _ = _profiler(engine, tmp_path)
    model = _model(tmp_path)
    fit_measured(_spec(12.0), [model], CPU, profiler)
    profiler.protocol = Protocol(warmup_runs=1, measured_runs=4, repeats=2, threads=1)
    report = fit_measured(_spec(12.0), [model], CPU, profiler)
    assert len(report.candidates) == 1  # the earlier protocol's record is left out


def test_nothing_runnable_is_an_error(engine: Engine, tmp_path: Path) -> None:
    profiler, _, _ = _profiler(engine, tmp_path)
    with pytest.raises(FitError, match="no installed backend"):
        fit_measured(_spec(5.0), [_model(tmp_path)], CPU, profiler, devices=["GPU"])


def _family_spec(latency: float) -> PlanSpec:
    return PlanSpec.model_validate(
        {
            "schema_version": 1,
            "limits": {"latency_ms_p50": latency},
            "objective": "coco_map50_95",
        }
    )


def test_a_family_is_planned_together(engine: Engine, tmp_path: Path) -> None:
    profiler, variants, ran = _profiler(engine, tmp_path)
    small = _model(tmp_path, name="small", side=8)  # 10 ms at FP32
    big = _model(tmp_path, calibration=tmp_path, name="big", side=16)  # 40 ms, 16 ms INT8
    quality = {
        hash_file(small.path): {"coco_map50_95": 0.25},
        hash_file(big.path): {"coco_map50_95": 0.40},
    }
    roomy = fit_measured(_family_spec(50.0), [small, big], CPU, profiler, quality=quality)
    assert roomy.result.plan is not None
    assert roomy.result.plan.label == "big cpu-rt/CPU fp32 t1"  # the more accurate one fits
    assert roomy.model_file is not None
    assert roomy.model_file.path == big.path
    assert list(roomy.models) == ["small", "big"]

    tight = fit_measured(_family_spec(20.0), [small, big], CPU, profiler, quality=quality)
    assert tight.result.plan is not None
    assert tight.result.plan.label == "small cpu-rt/CPU fp32 t1"
    assert variants.made == []  # FP32 of the small model fits: nothing quantized
    assert ran == ["fp32", "fp32"]

    tighter = fit_measured(_family_spec(5.0), [small, big], CPU, profiler, quality=quality)
    assert variants.made == [Precision.INT8]  # only the calibrated model is quantized
    assert any("calibration set for small" in note for note in tighter.notes)
    assert tighter.result.verdict is Verdict.INFEASIBLE  # big INT8 is 16 ms


def test_a_model_named_twice_is_refused(engine: Engine, tmp_path: Path) -> None:
    profiler, _, _ = _profiler(engine, tmp_path)
    model = _model(tmp_path)
    with pytest.raises(FitError, match="named twice"):
        fit_measured(_spec(5.0), [model, model], CPU, profiler)
    with pytest.raises(FitError, match="no model"):
        fit_measured(_spec(5.0), [], CPU, profiler)


def test_calibration_dirs() -> None:
    assert calibration_dirs(["cal"], ["a"]) == {"a": Path("cal")}
    assert calibration_dirs(["a=x", "b=y"], ["a", "b"]) == {"a": Path("x"), "b": Path("y")}
    assert calibration_dirs(["odd=name"], ["a"]) == {"a": Path("odd=name")}
    assert calibration_dirs([], ["a", "b"]) == {}
    with pytest.raises(ValueError, match="MODEL=DIR"):
        calibration_dirs(["cal"], ["a", "b"])
    with pytest.raises(ValueError, match="twice"):
        calibration_dirs(["a=x", "a=y"], ["a", "b"])
    with pytest.raises(ValueError, match="no folder"):
        calibration_dirs(["a="], ["a", "b"])


# Predicting ---------------------------------------------------------------------------


def _data(devices: dict[str, DeviceProfile] | None = None) -> TrainingData:
    return TrainingData(_examples(), configuration_roles(), TRAINING, devices or DEVICES)


def _predict(tmp_path: Path, spec: PlanSpec, **kwargs: Any) -> Any:
    variants = kwargs.pop("variants", FakeVariants(tmp_path / "variants"))
    return fit_predicted(
        spec,
        kwargs.pop("model", _model(tmp_path)),
        MODELS["nanodet-plus-m-320"],
        kwargs.pop("data", _data()),
        target=kwargs.pop("target", "raspberry-pi"),
        variants=variants,
        grid=FAST_GRID,
        **kwargs,
    )


def test_predicted_limits_use_the_interval_upper_bound(tmp_path: Path) -> None:
    report = _predict(tmp_path, _spec(1e6), backends=["onnxruntime"])
    assert report.evidence is Evidence.PREDICTED
    assert report.result.verdict is Verdict.FEASIBLE
    assert {c.backend for c in report.candidates} == {"onnxruntime"}
    for candidate in report.candidates:
        predicted = report.predictions[candidate.label.removeprefix("relu ")]
        for metric in ("latency_ms_p50", "peak_rss_mb"):
            bounds = predicted[metric]
            if bounds["high"] is None:
                assert metric not in candidate.values
            else:
                assert candidate.values[metric] == bounds["high"]
                assert bounds["low"] <= bounds["value"] <= bounds["high"]
    assert any("upper end of the 90% interval" in note for note in report.notes)


def test_unpredicted_metric_means_insufficient_evidence(tmp_path: Path) -> None:
    report = _predict(tmp_path, _spec(1e6, throughput_fps=1.0), backends=["onnxruntime"])
    assert report.result.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assessment = report.result.undecided[0]
    assert "throughput_fps" in assessment.unknown
    assert "measure it" in assessment.candidate.why_missing("throughput_fps")
    assert report.model_file is None


def test_int8_plan_needs_a_calibration_set(tmp_path: Path) -> None:
    report = _predict(tmp_path, _spec(1e6), backends=["onnxruntime"])
    assert report.result.plan is not None
    assert report.result.plan.precision == "int8"  # the fastest under the synthetic law
    assert report.model_file is None
    assert any("calibration" in note for note in report.notes)

    variants = FakeVariants(tmp_path / "made")
    calibrated = _model(tmp_path, calibration=tmp_path)
    made = _predict(
        tmp_path, _spec(1e6), backends=["onnxruntime"], model=calibrated, variants=variants
    )
    assert variants.made == [Precision.INT8]
    assert made.model_file is not None
    assert made.model_file.made_now
    assert any("eval quantized" in note for note in made.notes)

    skipped = _predict(
        tmp_path,
        _spec(1e6),
        backends=["onnxruntime"],
        model=calibrated,
        variants=FakeVariants(tmp_path / "skipped"),
        make_file=False,
    )
    assert skipped.model_file is None
    assert any("--no-make" in note for note in skipped.notes)


def test_new_device_gets_only_cpu_setups(tmp_path: Path) -> None:
    new = DeviceProfile("jetson", "sha256:" + "4" * 64, 6, 6, 8 * 1024**3, 60.0, 8.0, 3)
    setups, notes = prediction_setups(_examples(), "jetson")
    assert setups
    assert {s.device for s in setups} == {"CPU"}
    assert "no data from jetson" in notes[0]
    report = _predict(tmp_path, _spec(1e6), data=_data({**DEVICES, "jetson": new}), target="jetson")
    assert report.device == "jetson"
    assert {c.device for c in report.candidates} == {"CPU"}


def test_predict_refusals(tmp_path: Path) -> None:
    with pytest.raises(FitError, match="no discovery profile"):
        _predict(tmp_path, _spec(1.0), target="unknown")
    with pytest.raises(FitError, match="no setup"):
        _predict(tmp_path, _spec(1.0), backends=["not-a-backend"])


# The command --------------------------------------------------------------------------


def test_cli_argument_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(_spec(5.0).model_dump_json(), encoding="utf-8")
    model = relu_model(tmp_path / "relu.onnx", [1, 3, 8, 8])
    db = str(tmp_path / "db.sqlite")
    assert main(["fit", str(spec), "--model", str(model), "--db", db]) == 1
    assert "needs --store" in capsys.readouterr().err
    assert main(["fit", str(spec), "--model", str(model), "--db", db, "--evidence", "predict"]) == 1
    assert "needs --target" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version": 1}', encoding="utf-8")
    assert main(["fit", str(bad), "--model", str(model), "--db", db]) == 1
    assert "objective" in capsys.readouterr().err
    other = relu_model(tmp_path / "other.onnx", [1, 3, 4, 4])
    two = ["--model", str(model), "--model", str(other)]
    assert main(["fit", str(spec), *two, "--db", db, "--evidence", "predict"]) == 1
    assert "one model at a time" in capsys.readouterr().err


def test_int8_slower_than_fp32_is_set_aside(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(LATENCY_MS, "int8", 20.0)  # e.g. signed QDQ on ORT CPU (x86)
    profiler, _, ran = _profiler(engine, tmp_path)
    model = _model(tmp_path, calibration=tmp_path)
    by_memory = PlanSpec.model_validate(
        {"schema_version": 1, "limits": {"latency_ms_p50": 30.0}, "objective": "peak_rss_mb"}
    )
    report = fit_measured(by_memory, [model], CPU, profiler)
    assert ran == ["fp32"]  # FP32 already fits: INT8 is not made
    tight = fit_measured(_spec(5.0), [model], CPU, profiler)
    assert ran == ["fp32", "int8"]
    assert [a.candidate.precision for a in tight.result.set_aside] == ["int8"]
    assert tight.result.verdict is Verdict.INFEASIBLE
    assert report.result.set_aside == ()
    assert {c.source for c in tight.candidates} == {hash_file(model.path)}
