"""OpenVINO specifics the shared conformance suite does not cover."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from edgeforge.backends import UnsupportedError, get_backend
from edgeforge.backends import openvino as openvino_module
from edgeforge.backends.base import BackendError
from edgeforge.backends.conformance import AFFINE_ONNX, QDQ_AFFINE_ONNX
from edgeforge.backends.openvino import OpenVinoBackend
from edgeforge.benchmark.run import UnsupportedManifestError, check_supported, run_benchmark
from edgeforge.contracts.benchmark import Precision, ResultKind
from edgeforge.runner import Limits
from tests.benchmark.models import manifest_for, relu_model

BACKEND = OpenVinoBackend()
VERSION = BACKEND.version()
assert VERSION is not None, "tests need openvino (in the dev dependency group)"
LIMITS = Limits(timeout_s=300, memory_bytes=4 * 1024**3)


def _affine(tmp_path: Path) -> Path:
    path = tmp_path / "affine.onnx"
    path.write_bytes(AFFINE_ONNX)
    return path


def test_registered() -> None:
    assert isinstance(get_backend("openvino"), OpenVinoBackend)
    assert "CPU" in BACKEND.devices()


def test_importing_sends_no_telemetry_and_writes_nothing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"OPENVINO_TELEMETRY_OPTOUT", "CI", "TF_BUILD", "JENKINS_URL"}
    }
    # If the opt-out ever regressed, the event must still not leave this machine.
    dead_proxy = "http://127.0.0.1:9"
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        LOCALAPPDATA=str(home),
        HTTPS_PROXY=dead_proxy,
        HTTP_PROXY=dead_proxy,
        https_proxy=dead_proxy,
        http_proxy=dead_proxy,
    )
    code = (
        "import os\n"
        "from edgeforge.backends.openvino import OpenVinoBackend\n"
        "assert 'CPU' in OpenVinoBackend().devices()\n"
        "print(os.environ['OPENVINO_TELEMETRY_OPTOUT'])\n"
    )
    done = subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "1"
    assert list(home.iterdir()) == []  # no consent file, client id or usage stats


def test_only_onnx_and_ir_files_are_read(tmp_path: Path) -> None:
    other = tmp_path / "model.pb"
    other.write_bytes(b"x")
    with pytest.raises(UnsupportedError, match=r"\.onnx or \.xml"):
        BACKEND.inspect(other)


def test_corrupt_onnx_error_is_one_readable_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"garbage")
    with pytest.raises(BackendError, match=r"cannot read bad\.onnx") as info:
        BACKEND.inspect(bad)
    assert "\n" not in str(info.value)


@pytest.mark.parametrize("precision", sorted(BACKEND.precisions("CPU")))
def test_compiled_ir_records_and_runs_at_its_precision(
    tmp_path: Path, precision: Precision
) -> None:
    compiled = BACKEND.compile(_affine(tmp_path), "cpu", precision, tmp_path)
    assert compiled.name == f"affine.{precision.value}.xml"
    assert compiled.with_suffix(".bin").is_file()
    ov = pytest.importorskip("openvino")
    model = ov.Core().read_model(str(compiled))
    assert str(model.get_rt_info(["edgeforge", "precision"]).astype(str)) == precision.value
    constants = {
        str(op.get_element_type())
        for op in model.get_ops()
        if op.get_type_name() == "Constant" and op.get_element_type().is_real()
    }
    assert constants == (
        {"<Type: 'float16'>"} if precision is Precision.FP16 else {"<Type: 'float32'>"}
    )
    outputs = BACKEND.infer(compiled, "CPU", {"x": np.ones((2, 4), dtype=np.float32)})
    assert outputs["y"].shape == (2, 3)


def test_int8_needs_a_quantized_model(tmp_path: Path) -> None:
    assert Precision.INT8 not in BACKEND.precisions("CPU")
    with pytest.raises(UnsupportedError, match="quantized first"):
        BACKEND.compile(_affine(tmp_path), "CPU", Precision.INT8, tmp_path)
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(
        model,
        runtime={"backend": "openvino", "version": VERSION, "threads": 1},
        model_fields={"precision": "int8"},
    )
    check_supported(manifest)  # some model could run as INT8; this one cannot
    with pytest.raises(UnsupportedManifestError, match="quantized first"):
        run_benchmark(manifest, model, LIMITS)


def test_quantized_model_benchmarks_as_int8_only(tmp_path: Path) -> None:
    model = tmp_path / "qdq.onnx"
    model.write_bytes(QDQ_AFFINE_ONNX)
    runtime = {"backend": "openvino", "version": VERSION, "threads": 1}
    shapes = {"x": [2, 4]}
    manifest = manifest_for(
        model, runtime=runtime, model_fields={"precision": "int8"}, input_shapes=shapes
    )
    assert run_benchmark(manifest, model, LIMITS).kind is ResultKind.MEASURED
    as_fp32 = manifest_for(model, runtime=runtime, input_shapes=shapes)
    with pytest.raises(UnsupportedManifestError, match="already quantized"):
        run_benchmark(as_fp32, model, LIMITS)
    compiled = BACKEND.compile(model, "CPU", Precision.INT8, tmp_path)
    assert compiled.name == "qdq.int8.xml"
    assert BACKEND.infer(compiled, "CPU", {"x": np.ones((2, 4), dtype=np.float32)})["y"].shape == (
        2,
        3,
    )


def test_unknown_recorded_precision_is_refused(tmp_path: Path) -> None:
    compiled = BACKEND.compile(_affine(tmp_path), "CPU", Precision.FP32, tmp_path)
    compiled.write_text(
        compiled.read_text().replace('precision value="fp32"', 'precision value="fp8"')
    )
    with pytest.raises(BackendError, match="unknown precision 'fp8'"):
        BACKEND.infer(compiled, "CPU", {"x": np.ones((2, 4), dtype=np.float32)})


def test_dynamic_batch_follows_the_feeds(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "m.onnx")
    for batch in (1, 3):
        x = np.full((batch, 3, 8, 8), -1.0, dtype=np.float32)
        assert BACKEND.infer(model, "CPU", {"x": x})["y"].shape == (batch, 3, 8, 8)


@pytest.mark.parametrize("precision", sorted(BACKEND.precisions("CPU")))
def test_benchmark_runs_at_the_requested_precision(tmp_path: Path, precision: Precision) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(
        model,
        runtime={"backend": "openvino", "version": VERSION, "threads": 1},
        model_fields={"precision": precision.value},
    )
    result = run_benchmark(manifest, model, LIMITS)
    assert result.kind is ResultKind.MEASURED


@pytest.mark.parametrize(
    ("report", "message"),
    [
        ({"device": "GPU", "requested_precision": "f32", "inference_precision": "f32"}, "ran on"),
        (
            {"device": "CPU", "requested_precision": "f32", "inference_precision": "bf16"},
            "ran at 'bf16', expected 'f32'",
        ),
    ],
)
def test_repeat_reports_are_checked(report: dict[str, str], message: str) -> None:
    with pytest.raises(BackendError, match=message):
        BACKEND.check_repeat(report, "CPU")


def test_compile_passes_streams_as_a_streams_num(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GPU plugin rejects NUM_STREAMS as a plain int (found on an Iris Xe)."""
    ov = openvino_module._ov()
    real_core = openvino_module._core()
    configs: list[dict[object, object]] = []

    class _Recording:
        def compile_model(self, model: object, device: str, config: dict[object, object]) -> object:
            configs.append(dict(config))
            return real_core.compile_model(model, device, config)

        def __getattr__(self, name: str) -> object:
            return getattr(real_core, name)

    monkeypatch.setattr(openvino_module, "_core", _Recording)
    BACKEND.infer(_affine(tmp_path), "CPU", {"x": np.ones((2, 4), dtype=np.float32)})
    assert configs
    for config in configs:
        streams = config[ov.properties.num_streams]
        assert isinstance(streams, ov.properties.streams.Num), type(streams)
        assert streams.to_integer() == 1
