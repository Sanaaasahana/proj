"""ONNX Runtime CUDA and TensorRT adapters (ADR 0035).

CI has no NVIDIA GPU, so beyond the "not installed" paths these tests simulate one:
the GPU provider is reported available and sessions run on the CPU while reporting
the GPU provider first. That exercises everything except the GPU itself; the real
conformance run happens on the RTX 5080 box (tests/backends/test_conformance.py
picks the adapters up there automatically).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from edgeforge.agent.access import Status, check_nvidia_backends
from edgeforge.backends import BackendError, Numerics, UnsupportedError, file_numerics
from edgeforge.backends import onnxruntime as cpu
from edgeforge.backends import onnxruntime_gpu as gpu
from edgeforge.backends.conformance import AFFINE_ONNX, CASES, QDQ_AFFINE_ONNX, CaseStatus, run_case
from edgeforge.backends.onnxruntime import ort_version
from edgeforge.benchmark.run import UnsupportedManifestError, check_model
from edgeforge.contracts.benchmark import Precision
from tests.benchmark.models import manifest_for

CUDA = gpu.OnnxRuntimeCudaBackend()
TRT = gpu.OnnxRuntimeTensorRtBackend()


def test_not_offered_without_the_gpu_build() -> None:
    if "CUDAExecutionProvider" in gpu.available_providers():
        pytest.skip("this machine has the GPU build")
    for backend in (CUDA, TRT):
        assert backend.version() is None
        assert backend.devices() == ()
        assert "not in the installed ONNX Runtime" in (backend.unavailable_reason() or "")
        with pytest.raises(UnsupportedError, match="cannot use device"):
            backend.precisions("GPU")
    checks = check_nvidia_backends()
    assert [(c.name, c.status) for c in checks] == [
        ("onnxruntime-cuda", Status.SKIP),
        ("onnxruntime-tensorrt", Status.SKIP),
    ]
    assert "onnxruntime-gpu" in checks[0].detail


class _Simulated:
    """A CPU session that reports the requested providers, as a working GPU would."""

    def __init__(self, inner: Any, providers: list[str]) -> None:
        self._inner = inner
        self._providers = providers

    def get_providers(self) -> list[str]:
        return self._providers

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@pytest.fixture
def simulated_gpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[list[Any]]]:
    """Every GPU session asked for, by provider list."""
    requested: list[list[Any]] = []
    real_session = cpu.session

    def fake_session(model: Any, threads: int = 0, providers: list[Any] | None = None) -> Any:
        if providers is None:
            return real_session(model, threads)
        requested.append(providers)
        names = [p[0] if isinstance(p, tuple) else p for p in providers]
        return _Simulated(real_session(model, threads), names)

    monkeypatch.setattr(gpu, "available_providers", lambda: (gpu.TENSORRT, gpu.CUDA, cpu.PROVIDER))
    monkeypatch.setattr(gpu, "session", fake_session)
    gpu._probe.cache_clear()
    yield requested
    gpu._probe.cache_clear()


def test_cpu_fallback_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    real_session = cpu.session

    def falls_back(model: Any, threads: int = 0, providers: list[Any] | None = None) -> Any:
        return _Simulated(real_session(model, threads), [cpu.PROVIDER])

    monkeypatch.setattr(gpu, "session", falls_back)
    with pytest.raises(BackendError, match="did not start CUDAExecutionProvider"):
        gpu.gpu_session(AFFINE_ONNX, gpu.CUDA, Precision.FP32)


def test_tensorrt_options_follow_the_precision() -> None:
    def options(precision: Precision) -> dict[str, Any]:
        first = gpu._provider_list(gpu.TENSORRT, precision)[0]
        assert first[0] == gpu.TENSORRT
        return dict(first[1])

    assert options(Precision.FP32)["trt_fp16_enable"] is False
    assert options(Precision.FP16)["trt_fp16_enable"] is True
    assert options(Precision.INT8)["trt_int8_enable"] is True
    assert options(Precision.FP32)["trt_engine_cache_enable"] is False
    assert [
        p if isinstance(p, str) else p[0] for p in gpu._provider_list(gpu.CUDA, Precision.FP32)
    ] == [
        gpu.CUDA,
        cpu.PROVIDER,
    ]


@pytest.mark.usefixtures("simulated_gpu")
@pytest.mark.parametrize("backend", [CUDA, TRT], ids=lambda b: b.name)
@pytest.mark.parametrize("case", sorted(set(CASES) - {"benchmark_repeat"}))
def test_conformance_on_a_simulated_gpu(backend: Any, case: str, tmp_path: Path) -> None:
    assert backend.version() == ort_version()
    assert backend.devices() == ("GPU",)
    result = run_case(case, backend, "GPU", tmp_path)
    assert result.status is not CaseStatus.FAILED, result.detail


def test_cuda_compiles_fp16_by_converting(simulated_gpu: list[list[Any]], tmp_path: Path) -> None:
    model = tmp_path / "affine.onnx"
    model.write_bytes(AFFINE_ONNX)
    assert CUDA.compile(model, "gpu", Precision.FP32, tmp_path) == model
    half = CUDA.compile(model, "GPU", Precision.FP16, tmp_path)
    assert half.name == "affine.fp16.onnx"
    assert file_numerics(half) == Numerics(None, Precision.FP16)
    assert CUDA.compile(half, "GPU", Precision.FP16, tmp_path / "again") == half
    with pytest.raises(UnsupportedError, match="stores fp16 weights"):
        CUDA.compile(half, "GPU", Precision.FP32, tmp_path)
    qdq = tmp_path / "qdq.onnx"
    qdq.write_bytes(QDQ_AFFINE_ONNX)
    with pytest.raises(UnsupportedError, match="does not run qdq-quantized models"):
        CUDA.compile(qdq, "GPU", Precision.INT8, tmp_path)
    assert all(p[0][0] == gpu.CUDA for p in simulated_gpu)


def test_tensorrt_builds_with_the_right_flags(
    simulated_gpu: list[list[Any]], tmp_path: Path
) -> None:
    model = tmp_path / "affine.onnx"
    model.write_bytes(AFFINE_ONNX)
    qdq = tmp_path / "qdq.onnx"
    qdq.write_bytes(QDQ_AFFINE_ONNX)
    half = TRT.compile(model, "GPU", Precision.FP16, tmp_path)
    assert half.name == "affine.fp16.onnx"
    assert file_numerics(half) == Numerics()  # weights stay FP32; TensorRT converts on load
    simulated_gpu.clear()
    TRT.infer(half, "GPU", {"x": np.ones((2, 4), dtype=np.float32)})
    assert simulated_gpu[-1][0][1]["trt_fp16_enable"] is True
    TRT.infer(qdq, "GPU", {"x": np.ones((2, 4), dtype=np.float32)})
    assert simulated_gpu[-1][0][1]["trt_int8_enable"] is True
    TRT.infer(model, "GPU", {"x": np.ones((2, 4), dtype=np.float32)})
    assert simulated_gpu[-1][0][1]["trt_fp16_enable"] is False


@pytest.mark.usefixtures("simulated_gpu")
def test_benchmark_needs_a_file_stored_at_the_precision(tmp_path: Path) -> None:
    model = tmp_path / "affine.onnx"
    model.write_bytes(AFFINE_ONNX)
    runtime = {"backend": "onnxruntime-cuda", "version": "1.32.0", "device": "GPU"}
    manifest = manifest_for(
        model, runtime=runtime, model_fields={"precision": "fp16"}, input_shapes={"x": [2, 4]}
    )
    with pytest.raises(
        UnsupportedManifestError, match="runs the file as stored, and it stores fp32"
    ):
        check_model(manifest, model, CUDA)
    trt_manifest = manifest_for(
        model,
        runtime={**runtime, "backend": "onnxruntime-tensorrt"},
        model_fields={"precision": "fp16"},
        input_shapes={"x": [2, 4]},
    )
    check_model(trt_manifest, model, TRT)  # TensorRT converts while it builds the engine
    half = CUDA.compile(model, "GPU", Precision.FP16, tmp_path)
    stored = manifest_for(
        half, runtime=runtime, model_fields={"precision": "fp16"}, input_shapes={"x": [2, 4]}
    )
    check_model(stored, half, CUDA)


def test_measure_and_check_repeat(simulated_gpu: list[list[Any]], tmp_path: Path) -> None:
    model = tmp_path / "affine.onnx"
    model.write_bytes(AFFINE_ONNX)
    payload = {
        "model_path": str(model),
        "input_shapes": {"x": [2, 4]},
        "seed": 0,
        "warmup_runs": 1,
        "measured_runs": 3,
        "threads": 1,
        "device": "GPU",
        "precision": "fp16",
    }
    report = gpu.measure_repeat_tensorrt(payload)
    assert simulated_gpu[-1][0][1]["trt_fp16_enable"] is True
    assert len(report["latencies_ns"]) == 3
    TRT.check_repeat(report, "GPU")
    with pytest.raises(BackendError, match="expected TensorrtExecutionProvider first"):
        TRT.check_repeat({**report, "providers": [gpu.CUDA, cpu.PROVIDER]}, "GPU")
    with pytest.raises(BackendError, match="expected 0"):
        TRT.check_repeat({**report, "device_id": 1}, "GPU")
    CUDA.check_repeat(gpu.measure_repeat_cuda(payload), "GPU")


def test_device_check_reports_a_simulated_gpu(simulated_gpu: list[list[Any]]) -> None:
    checks = check_nvidia_backends()
    assert [(c.name, c.status) for c in checks] == [
        ("onnxruntime-cuda GPU", Status.OK),
        ("onnxruntime-tensorrt GPU", Status.OK),
    ]


@pytest.mark.parametrize(
    ("version", "problem"),
    [
        (None, None),
        ("10.8.0.43", None),
        ("10.16.1.11", None),
        ("10.7.0", ">=10.8,<11"),
        ("11.5.0.63", ">=10.8,<11"),
        ("eleven", "cannot read"),
    ],
)
def test_tensorrt_range(version: str | None, problem: str | None) -> None:
    found = gpu.tensorrt_problem(version)
    if problem is None:
        assert found is None
    else:
        assert found is not None
        assert problem in found


def test_tensorrt_11_is_refused_before_probing(
    simulated_gpu: list[list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu, "tensorrt_version", lambda: "11.5.0.63")
    gpu._probe.cache_clear()
    assert TRT.devices() == ()
    assert "TensorRT 11.5.0.63 is installed" in (TRT.unavailable_reason() or "")
    assert CUDA.devices() == ("GPU",)  # the CUDA provider does not use TensorRT
    assert not any(p[0][0] == gpu.TENSORRT for p in simulated_gpu)
