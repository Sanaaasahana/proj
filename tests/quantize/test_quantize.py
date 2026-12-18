"""Post-training quantization: mechanics, refusals, limits and the accuracy record (ADR 0034).

CI checks the mechanics on tiny models and synthetic images; real accuracy needs COCO.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

import edgeforge.zoo
from edgeforge.backends import Numerics, check_precision, file_numerics, get_backend
from edgeforge.backends.conformance import QDQ_AFFINE_ONNX
from edgeforge.calibration import build_calibration_set, load_calibration_set
from edgeforge.cli import main
from edgeforge.contracts.benchmark import Precision
from edgeforge.contracts.io import ContractError, load_file, validate_document
from edgeforge.contracts.model_io import ModelIOContract
from edgeforge.contracts.quantization import QuantizationRecord
from edgeforge.contracts.research import DatasetSplit, SplitRole, hash_file
from edgeforge.contracts.zoo import ImageInput, LabelSet, ModelEntry, ModelRegistry
from edgeforge.doctor import Verdict, diagnose
from edgeforge.quantize import (
    QuantizationError,
    compare_accuracy,
    quantize_model,
    record_path,
)
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskError, TaskSpec
from tests.eval.helpers import fake_entry, fake_model, write_dataset

FIXTURES = Path(__file__).parents[1] / "fixtures" / "contracts" / "v1"
CONTRACT = load_file(ModelIOContract, FIXTURES / "model-io-contract.yaml")
IMAGE_INPUT = CONTRACT.image_input  # 64x64 letterbox, tensor "images"
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
LIMITS = Limits(timeout_s=300, memory_bytes=4 * 1024**3)


def conv_model(path: Path, *, opset: int = 11, name: str = "images", size: int = 64) -> Path:
    """Conv(3->4, 3x3) + Relu, then a 1x1 Conv: weights to quantize, image-shaped input."""
    rng = np.random.default_rng(1)
    w1 = numpy_helper.from_array(rng.normal(0, 0.05, (4, 3, 3, 3)).astype(np.float32), "w1")
    b1 = numpy_helper.from_array(rng.normal(0, 0.1, (4,)).astype(np.float32), "b1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.3, (2, 4, 1, 1)).astype(np.float32), "w2")
    graph = helper.make_graph(
        [
            helper.make_node("Conv", [name, "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1"], ["r1"]),
            helper.make_node("Conv", ["r1", "w2"], ["out"]),
        ],
        "conv",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2, size, size])],
        initializer=[w1, b1, w2],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def calibration_set(folder: Path, image_input: ImageInput = IMAGE_INPUT, count: int = 6) -> Path:
    images = folder / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(0)
    digests = []
    for n in range(count):
        pixels = rng.integers(0, 256, size=(40 + n, 70 + n, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        path = images / f"{n:03d}.png"
        path.write_bytes(encoded.tobytes())
        digests.append(hash_file(path))
    split = DatasetSplit.from_samples(SplitRole.CALIBRATION, digests)
    out = folder / "calibration"
    build_calibration_set(images, "synthetic", split, image_input, out)
    return out


def _run(path: Path, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.asarray(session.run(None, {"images": x})[0])


def _opsets(path: Path) -> dict[str, int]:
    model = onnx.load(str(path))
    return {o.domain: o.version for o in model.opset_import}


@pytest.fixture(scope="module")
def calibration(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return calibration_set(tmp_path_factory.mktemp("cal"))


# --------------------------------------------------------------------- INT8 and FP16


def test_int8_per_channel(tmp_path: Path, calibration: Path) -> None:
    source = conv_model(tmp_path / "m.onnx")
    out = tmp_path / "out" / "m.int8.onnx"
    record = quantize_model(
        source,
        out,
        Precision.INT8,
        calibration_dir=calibration,
        image_input=IMAGE_INPUT,
        reduce_range=True,  # numbers below must not depend on the CPU having VNNI
        clock=lambda: NOW,
    )
    assert record.precision == "int8"
    assert record.method == "onnxruntime-static-qdq"
    assert record.source_sha256 == hash_file(source)
    assert record.output_sha256 == hash_file(out)
    assert record.int8 is not None
    assert record.int8.per_channel
    assert record.int8.reduce_range
    assert record.int8.calibration_samples == 6
    assert record.tool == f"onnxruntime {ort.__version__}"
    assert record.created_at == NOW
    assert load_file(QuantizationRecord, record_path(out)) == record
    assert record_path(out).name == "m.int8.quantization.yaml"
    assert not list(out.parent.glob(".*part*"))

    assert file_numerics(out) == Numerics("qdq")
    # Per-axis scales need opset 13; unused domains from ORT's pre-processing are dropped.
    assert _opsets(out) == {"": 13}
    # Inputs from the calibrated range (pixels 0-255 with this preprocessing).
    x = np.ascontiguousarray(load_calibration_set(calibration, IMAGE_INPUT)[1][:1])
    expected, got = _run(source, x), _run(out, x)
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() < 0.05 * np.abs(expected).max()
    check_precision(get_backend("onnxruntime"), "CPU", Precision.INT8, file_numerics(out))


def test_int8_per_tensor_keeps_the_opset(tmp_path: Path, calibration: Path) -> None:
    source = conv_model(tmp_path / "m.onnx")
    out = tmp_path / "m.int8.onnx"
    record = quantize_model(
        source,
        out,
        Precision.INT8,
        calibration_dir=calibration,
        image_input=IMAGE_INPUT,
        per_channel=False,
    )
    assert record.int8 is not None
    assert not record.int8.per_channel
    assert not record.int8.reduce_range
    assert _opsets(out) == {"": 11}
    assert file_numerics(out) == Numerics("qdq")


def test_fp16_keeps_float32_inputs_and_outputs(tmp_path: Path) -> None:
    source = conv_model(tmp_path / "m.onnx", opset=17)
    out = tmp_path / "m.fp16.onnx"
    record = quantize_model(source, out, Precision.FP16)
    assert record.method == "onnxruntime-float16"
    assert record.int8 is None
    assert file_numerics(out) == Numerics(None, Precision.FP16)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert [i.type for i in session.get_inputs()] == ["tensor(float)"]
    assert [o.type for o in session.get_outputs()] == ["tensor(float)"]
    x = np.random.default_rng(3).random((1, 3, 64, 64), dtype=np.float32)
    np.testing.assert_allclose(_run(out, x), _run(source, x), atol=1e-2, rtol=1e-2)


def test_quantized_model_passes_the_doctor_at_int8_only(tmp_path: Path, calibration: Path) -> None:
    out = tmp_path / "m.int8.onnx"
    quantize_model(
        conv_model(tmp_path / "m.onnx"),
        out,
        Precision.INT8,
        calibration_dir=calibration,
        image_input=IMAGE_INPUT,
    )
    arm = diagnose(out, "onnxruntime", precision=Precision.INT8, machine="aarch64")
    assert arm.verdict is Verdict.RUNS
    # Our files have signed activations (TensorRT needs them): slow on x86 ORT CPU (ADR 0043).
    x86 = diagnose(out, "onnxruntime", precision=Precision.INT8, machine="x86_64")
    assert x86.verdict is Verdict.RUNS_WITH_WARNINGS
    assert "int8_signed_activations_slow_on_x86_cpu" in {f.code for f in x86.findings}
    assert diagnose(out, "onnxruntime").verdict is Verdict.WILL_NOT_RUN


# ---------------------------------------------------------------------------- refusals


def test_refusals(tmp_path: Path, calibration: Path) -> None:
    source = conv_model(tmp_path / "m.onnx")
    cases: list[tuple[dict[str, Any], str]] = [
        ({"out": tmp_path / "x.int8.bin"}, "must be an .onnx file"),
        ({"precision": Precision.BF16}, "cannot quantize to bf16"),
        ({"calibration_dir": None}, "needs a calibration set"),
        ({"image_input": None}, "needs a calibration set"),
        ({"calibration_dir": tmp_path / "missing"}, "cannot read the calibration manifest"),
    ]
    other = IMAGE_INPUT.model_dump(mode="json")
    other["preprocessing"]["scale"] = 0.5
    cases.append(({"image_input": ImageInput.model_validate(other)}, "different preprocessing"))
    for override, message in cases:
        kwargs: dict[str, Any] = {
            "out": tmp_path / "x.int8.onnx",
            "precision": Precision.INT8,
            "calibration_dir": calibration,
            "image_input": IMAGE_INPUT,
        }
        kwargs.update(override)
        out, precision = kwargs.pop("out"), kwargs.pop("precision")
        with pytest.raises(QuantizationError, match=message):
            quantize_model(source, out, precision, **kwargs)
        assert not out.exists()


@pytest.mark.parametrize(
    ("model_kwargs", "message"),
    [
        ({"name": "input"}, "feeds 'images', the model's input is 'input'"),
        ({"size": 32}, r"input is \[1, 3, 32, 32\], calibration samples are \[1, 3, 64, 64\]"),
    ],
)
def test_calibration_must_fit_the_model(
    tmp_path: Path, calibration: Path, model_kwargs: dict[str, Any], message: str
) -> None:
    source = conv_model(tmp_path / "m.onnx", **model_kwargs)
    with pytest.raises(QuantizationError, match=message):
        quantize_model(
            source,
            tmp_path / "q.onnx",
            Precision.INT8,
            calibration_dir=calibration,
            image_input=IMAGE_INPUT,
        )


def test_source_must_be_fp32_without_external_data(tmp_path: Path) -> None:
    qdq = tmp_path / "qdq.onnx"
    qdq.write_bytes(QDQ_AFFINE_ONNX)
    with pytest.raises(QuantizationError, match="already qdq"):
        quantize_model(qdq, tmp_path / "again.onnx", Precision.FP16)
    half = tmp_path / "half.onnx"
    quantize_model(conv_model(tmp_path / "m.onnx", opset=17), half, Precision.FP16)
    with pytest.raises(QuantizationError, match="already fp16"):
        quantize_model(half, tmp_path / "again.onnx", Precision.FP16)
    model = onnx.load(str(conv_model(tmp_path / "ext" / "m.onnx")))
    onnx.save(
        model,
        str(tmp_path / "ext" / "e.onnx"),
        save_as_external_data=True,
        location="e.data",
        size_threshold=0,
    )
    with pytest.raises(QuantizationError, match="external data"):
        quantize_model(tmp_path / "ext" / "e.onnx", tmp_path / "e16.onnx", Precision.FP16)
    with pytest.raises(QuantizationError, match="failed inspection"):
        quantize_model(tmp_path / "missing.onnx", tmp_path / "x.onnx", Precision.FP16)


def test_never_overwrites(tmp_path: Path) -> None:
    source = conv_model(tmp_path / "m.onnx", opset=17)
    out = tmp_path / "m.fp16.onnx"
    record_path(out).write_text("old", encoding="utf-8")
    with pytest.raises(QuantizationError, match="already exists"):
        quantize_model(source, out, Precision.FP16)
    assert record_path(out).read_text(encoding="utf-8") == "old"


def test_nothing_to_quantize_is_an_error(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [helper.make_node("Relu", ["images"], ["out"])],
        "relu",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 64, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(tmp_path / "relu.onnx"))
    calibration = calibration_set(tmp_path / "cal", count=2)
    with pytest.raises(QuantizationError, match="quantized nothing"):
        quantize_model(
            tmp_path / "relu.onnx",
            tmp_path / "q.onnx",
            Precision.INT8,
            calibration_dir=calibration,
            image_input=IMAGE_INPUT,
        )
    assert not (tmp_path / "q.onnx").exists()
    assert not list(tmp_path.glob(".*part*"))


# ------------------------------------------------------------------------- limits


def test_memory_limit_stops_the_child(tmp_path: Path) -> None:
    source = conv_model(tmp_path / "m.onnx", opset=17)
    out = tmp_path / "m.fp16.onnx"
    tiny = Limits(timeout_s=120, memory_bytes=40 * 1024**2)  # less than ONNX Runtime needs
    with pytest.raises(QuantizationError, match="more memory than its limit"):
        quantize_model(source, out, Precision.FP16, limits=tiny)
    assert not out.exists()
    assert not record_path(out).exists()


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        (
            RunOutcome(
                status=RunStatus.TIMED_OUT,
                error=TaskError(type="timeout", message="killed after 1800 s"),
                duration_s=1.0,
            ),
            "longer than its time limit",
        ),
        (
            RunOutcome(
                status=RunStatus.FAILED,
                error=TaskError(type="ValueError", message="boom"),
                exit_code=1,
                duration_s=1.0,
            ),
            "failed: boom",
        ),
    ],
)
def test_child_failures_are_reported(tmp_path: Path, outcome: RunOutcome, message: str) -> None:
    source = conv_model(tmp_path / "m.onnx", opset=17)
    out = tmp_path / "m.fp16.onnx"

    def runner(spec: TaskSpec, limits: Limits) -> RunOutcome:
        Path(spec.payload["out"]).write_bytes(b"half-written")
        return outcome

    with pytest.raises(QuantizationError, match=message):
        quantize_model(source, out, Precision.FP16, runner=runner)
    assert not out.exists()
    assert not list(tmp_path.glob(".*part*"))


# ------------------------------------------------------------------------ accuracy


def test_record_rejects_inconsistent_fields() -> None:
    data = load_file(QuantizationRecord, FIXTURES / "quantization-record.yaml").model_dump(
        mode="json"
    )
    for change, message in (
        ({"method": "onnxruntime-float16"}, "int8 is made by"),
        ({"precision": "fp16", "method": "onnxruntime-float16"}, "int8 settings are required"),
        ({"output_sha256": data["source_sha256"]}, "same file"),
        ({"accuracy": {**data["accuracy"], "delta": 0.0}}, "delta is"),
    ):
        broken = {**data, **change}
        with pytest.raises(ContractError, match=message):
            validate_document(QuantizationRecord, broken)


@pytest.fixture
def detector(tmp_path: Path) -> tuple[Path, ModelEntry, tuple[str, ...], Path, Path]:
    """The fake 64x64 detector, its entry, its FP16 version, and a dataset it scores 1.0 on."""
    model = fake_model(tmp_path / "fake.onnx")
    entry, labels = fake_entry(model)
    images, annotations = write_dataset(tmp_path / "coco", count=3)
    return model, entry, labels, images, annotations


def test_compare_accuracy_records_both_scores(
    tmp_path: Path, detector: tuple[Path, ModelEntry, tuple[str, ...], Path, Path]
) -> None:
    model, entry, labels, images, annotations = detector
    half = tmp_path / "fake.fp16.onnx"
    record = quantize_model(model, half, Precision.FP16)
    scored = compare_accuracy(
        record,
        entry,
        labels,
        fp32_path=model,
        reduced_path=half,
        annotations=annotations,
        images_dir=images,
        limits=LIMITS,
    )
    accuracy = scored.accuracy
    assert accuracy is not None
    assert accuracy.model_id == "fake"
    assert accuracy.images == 3
    assert accuracy.split is None
    assert not accuracy.limited
    assert accuracy.fp32 == pytest.approx(1.0)
    assert accuracy.reduced == pytest.approx(1.0)
    assert accuracy.delta == pytest.approx(0.0, abs=1e-9)
    assert scored.model_dump(exclude={"accuracy"}) == record.model_dump(exclude={"accuracy"})

    limited = compare_accuracy(
        record,
        entry,
        labels,
        fp32_path=model,
        reduced_path=half,
        annotations=annotations,
        images_dir=images,
        limit=1,
    )
    assert limited.accuracy is not None
    assert limited.accuracy.limited
    assert limited.accuracy.images == 1


def test_compare_accuracy_refusals(
    tmp_path: Path, detector: tuple[Path, ModelEntry, tuple[str, ...], Path, Path]
) -> None:
    model, entry, labels, images, annotations = detector
    half = tmp_path / "fake.fp16.onnx"
    record = quantize_model(model, half, Precision.FP16)
    common: dict[str, Any] = {
        "fp32_path": model,
        "reduced_path": half,
        "annotations": annotations,
        "images_dir": images,
    }
    other = entry.model_copy(update={"sha256": "sha256:" + "0" * 64})
    cases: list[tuple[ModelEntry, dict[str, Any], str]] = [
        (other, {}, "not the registry model fake"),
        (entry, {"reduced_path": model}, "reduced model .* has hash"),
        (entry, {"fp32_path": half}, "FP32 model .* has hash"),
        (entry, {"split": "toy/tuning"}, "go together"),
        (entry, {"limit": 0}, "at least 1"),
    ]
    for chosen, change, message in cases:
        with pytest.raises(QuantizationError, match=message):
            compare_accuracy(record, chosen, labels, **{**common, **change})

    def broken(spec: TaskSpec, limits: Limits) -> RunOutcome:
        return RunOutcome(
            status=RunStatus.MEMORY_EXCEEDED,
            error=TaskError(type="memory_exceeded", message="over 4 GiB"),
            duration_s=1.0,
        )

    with pytest.raises(QuantizationError, match="evaluating the FP32 model needed more memory"):
        compare_accuracy(record, entry, labels, runner=broken, **common)


def test_cli_quantize_and_eval_quantized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    detector: tuple[Path, ModelEntry, tuple[str, ...], Path, Path],
) -> None:
    model, entry, labels, images, annotations = detector
    registry = ModelRegistry(
        schema_version=1, label_sets=(LabelSet(id="pets", names=labels),), models=(entry,)
    )
    monkeypatch.setattr(edgeforge.zoo, "load_registry", lambda: registry)
    monkeypatch.setattr(edgeforge.zoo, "fetch_model", lambda found, cache_dir: model)
    out = tmp_path / "fake.fp16.onnx"
    data = ["--annotations", str(annotations), "--images", str(images)]
    args = ["quantize", "--model-id", "fake", "--precision", "fp16", "--out", str(out)]
    assert main([*args, *data]) == 0, capsys.readouterr().err
    record = load_file(QuantizationRecord, record_path(out))
    assert record.accuracy is not None
    assert record.accuracy.reduced == pytest.approx(1.0)
    assert "accuracy:" in capsys.readouterr().out

    # Scoring again (e.g. on another split) rewrites the record's accuracy only.
    assert main(["eval", "quantized", str(out), "--model-id", "fake", *data, "--limit", "2"]) == 0
    again = load_file(QuantizationRecord, record_path(out))
    assert again.accuracy is not None
    assert again.accuracy.images == 2
    assert again.output_sha256 == record.output_sha256

    assert main([*args, *data]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main([*args[:-1], str(tmp_path / "x.onnx"), "--annotations", str(annotations)]) == 1
    assert "go together" in capsys.readouterr().err
    custom = ["quantize", "--model", str(model), "--precision", "fp16", "--out", str(out)]
    assert main([*custom, *data]) == 1
    assert "needs a registry model" in capsys.readouterr().err
    assert main([*args[:-1], str(tmp_path / "y.onnx"), "--memory-mb", "10"]) == 1
    assert "at least 256" in capsys.readouterr().err


def test_cli_int8_with_a_contract(
    tmp_path: Path, calibration: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = conv_model(tmp_path / "m.onnx")
    out = tmp_path / "m.int8.onnx"
    args = ["quantize", "--model", str(source), "--precision", "int8", "--out", str(out)]
    contract = ["--contract", str(FIXTURES / "model-io-contract.yaml")]
    assert main([*args, "--calibration", str(calibration), *contract]) == 0
    assert "precision: int8" in capsys.readouterr().out
    assert file_numerics(out) == Numerics("qdq")
    assert main([*args[:-1], str(tmp_path / "n.onnx"), "--calibration", str(calibration)]) == 1
    assert "needs a calibration set" in capsys.readouterr().err
