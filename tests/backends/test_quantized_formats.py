"""Which precision a quantized or float model may run at (ADR 0034)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import pytest

from edgeforge.backends import (
    BackendError,
    Numerics,
    UnsupportedError,
    check_precision,
    file_numerics,
    quantization_format,
    weight_precision,
)
from edgeforge.backends.conformance import AFFINE_ONNX, QDQ_AFFINE_ONNX
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.benchmark.run import UnsupportedManifestError, run_benchmark
from edgeforge.contracts.benchmark import Precision, ResultKind
from edgeforge.runner import Limits
from tests.benchmark.models import manifest_for

ORT = OnnxRuntimeBackend()
LIMITS = Limits(timeout_s=300, memory_bytes=4 * 1024**3)


@pytest.mark.parametrize(
    ("operators", "expected"),
    [
        ([], None),
        (["Conv", "Relu"], None),
        (["QuantizeLinear", "DequantizeLinear", "Conv"], "qdq"),
        (["com.microsoft::DequantizeLinear", "MatMul"], "qdq"),
        (["QLinearConv"], "qoperator"),
        (["DynamicQuantizeLinear", "MatMulInteger"], "qoperator"),
        (["QuantizeLinear", "DequantizeLinear", "com.microsoft::QLinearAdd"], "qoperator"),
        (["com.microsoft::QuickGelu"], None),
    ],
)
def test_quantization_format(operators: list[str], expected: str | None) -> None:
    assert quantization_format(operators) == expected


@pytest.mark.parametrize(
    ("elements", "expected"),
    [
        ({}, Precision.FP32),
        ({"int64": 10}, Precision.FP32),
        ({"float32": 10, "float16": 1000}, Precision.FP16),
        ({"float32": 1000, "float16": 10}, Precision.FP32),
        ({"float32": 10, "float16": 10}, Precision.FP32),
        ({"bfloat16": 5, "int8": 500}, Precision.BF16),
    ],
)
def test_weight_precision(elements: dict[str, int], expected: Precision) -> None:
    assert weight_precision(elements) is expected


def test_file_numerics(tmp_path: Path) -> None:
    float_model = tmp_path / "f.onnx"
    float_model.write_bytes(AFFINE_ONNX)
    qdq = tmp_path / "q.onnx"
    qdq.write_bytes(QDQ_AFFINE_ONNX)
    half = tmp_path / "h.onnx"
    model = onnx.load(str(float_model))
    for tensor in model.graph.initializer:
        values = onnx.numpy_helper.to_array(tensor).astype(np.float16)
        tensor.CopyFrom(onnx.numpy_helper.from_array(values, tensor.name))
    onnx.save(model, str(half))
    assert file_numerics(float_model) == Numerics()
    assert file_numerics(qdq) == Numerics("qdq", Precision.FP32)
    assert file_numerics(half) == Numerics(None, Precision.FP16)
    assert file_numerics(tmp_path / "model.xml") == Numerics()
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    with pytest.raises(BackendError, match="not a readable ONNX model"):
        file_numerics(broken)


QDQ = Numerics("qdq")


@pytest.mark.parametrize(
    ("device", "precision", "numerics", "message"),
    [
        ("cpu", Precision.FP32, Numerics(), None),
        ("CPU", Precision.INT8, QDQ, None),
        ("CPU", Precision.INT8, Numerics(), "quantized first"),
        ("CPU", Precision.FP16, Numerics(), "does not offer fp16"),
        ("CPU", Precision.FP32, QDQ, r"already quantized \(qdq\); run it as int8"),
        ("CPU", Precision.INT8, Numerics("qoperator"), "does not run qoperator-quantized"),
        ("CPU", Precision.FP32, Numerics(None, Precision.FP16), "stores fp16 weights"),
        ("CPU", Precision.FP16, Numerics(None, Precision.FP16), "does not offer fp16"),
        ("GPU", Precision.FP32, Numerics(), "cannot use device"),
    ],
)
def test_check_precision(
    device: str, precision: Precision, numerics: Numerics, message: str | None
) -> None:
    if message is None:
        check_precision(ORT, device, precision, numerics)
    else:
        with pytest.raises(UnsupportedError, match=message):
            check_precision(ORT, device, precision, numerics)


def test_onnxruntime_benchmarks_a_qdq_model_as_int8_only(tmp_path: Path) -> None:
    model = tmp_path / "qdq.onnx"
    model.write_bytes(QDQ_AFFINE_ONNX)
    shapes = {"x": [2, 4]}
    manifest = manifest_for(model, model_fields={"precision": "int8"}, input_shapes=shapes)
    assert run_benchmark(manifest, model, LIMITS).kind is ResultKind.MEASURED
    with pytest.raises(UnsupportedManifestError, match="already quantized"):
        run_benchmark(manifest_for(model, input_shapes=shapes), model, LIMITS)
    assert ORT.compile(model, "CPU", Precision.INT8, tmp_path) == model
    with pytest.raises(UnsupportedError, match="already quantized"):
        ORT.compile(model, "CPU", Precision.FP32, tmp_path)


def test_benchmark_refuses_a_model_that_fails_inspection(tmp_path: Path) -> None:
    model = tmp_path / "broken.onnx"
    model.write_bytes(b"not a model")
    with pytest.raises(UnsupportedManifestError, match="not a readable ONNX model"):
        run_benchmark(manifest_for(model), model, LIMITS)
