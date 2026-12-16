"""ONNX Runtime adapter, CPU execution provider (ADR 0022, ADR 0028).

Fixed session settings (recorded here because the manifest does not carry them):
sequential execution, one inter-op thread, all graph optimisations, the CPU execution
provider only, and ``intra_op_num_threads`` from the manifest (0, ONNX Runtime's
default of one thread per physical core, when the manifest leaves it null).

:func:`measure_repeat` is the runner target for one benchmark repeat. It loads the
model, builds seeded random inputs for the manifest's static shapes, runs the warm-up
and timed runs, and returns raw timings; the parent aggregates them
(:mod:`edgeforge.benchmark.run`), so a crash or limit kill loses only this repeat.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np

from edgeforge.backends.base import (
    Array,
    BackendError,
    BackendNotInstalledError,
    ModelIO,
    TensorInfo,
    UnsupportedError,
    check_precision,
    file_numerics,
    require_device,
)
from edgeforge.backends.inputs import random_inputs
from edgeforge.contracts.benchmark import Precision

ORT_TYPES: Final[Mapping[str, str]] = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(double)": "float64",
    "tensor(bfloat16)": "bfloat16",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
    "tensor(int16)": "int16",
    "tensor(uint16)": "uint16",
    "tensor(int32)": "int32",
    "tensor(uint32)": "uint32",
    "tensor(int64)": "int64",
    "tensor(uint64)": "uint64",
    "tensor(bool)": "bool",
    "tensor(string)": "str",
}
PROVIDER: Final = "CPUExecutionProvider"


def _ort() -> Any:  # noqa: ANN401 - onnxruntime ships no type information
    try:
        import onnxruntime  # noqa: PLC0415 - optional extra
    except ImportError as exc:
        msg = "onnxruntime is not installed (pip install 'edgeforge[onnxruntime]')"
        raise BackendNotInstalledError(msg) from exc
    return onnxruntime


def _session(model_path: Path | str, threads: int = 0) -> Any:  # noqa: ANN401
    ort = _ort()
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = threads
    options.log_severity_level = 3  # errors only; warnings would flood stderr
    try:
        return ort.InferenceSession(str(model_path), sess_options=options, providers=[PROVIDER])
    except Exception as exc:  # ONNX Runtime raises its own exception types
        msg = f"ONNX Runtime cannot load {Path(model_path).name}: {exc}"
        raise BackendError(msg) from exc


def _tensors(items: Any) -> tuple[TensorInfo, ...]:  # noqa: ANN401
    return tuple(
        TensorInfo(item.name, ORT_TYPES.get(item.type, item.type), tuple(item.shape))
        for item in items
    )


class OnnxRuntimeBackend:
    """ONNX Runtime on the CPU."""

    name = "onnxruntime"
    repeat_target = "edgeforge.backends.onnxruntime:measure_repeat"
    quantized_formats = frozenset({"qdq"})

    def version(self) -> str | None:
        """Installed onnxruntime version, read from package metadata (no import)."""
        try:
            return metadata.version("onnxruntime")
        except metadata.PackageNotFoundError:
            return None

    def devices(self) -> tuple[str, ...]:
        """``CPU`` when ONNX Runtime is installed; other providers are other adapters."""
        return ("CPU",) if self.version() is not None else ()

    def precisions(self, device: str) -> frozenset[Precision]:
        """The CPU provider runs the ONNX file as it is: its own precision, FP32 here."""
        require_device(self, device)
        return frozenset({Precision.FP32})

    def inspect(self, model_path: Path) -> ModelIO:
        """Inputs and outputs as ONNX Runtime reads them (initializers are not inputs)."""
        session = _session(model_path)
        return ModelIO(_tensors(session.get_inputs()), _tensors(session.get_outputs()))

    def compile(self, model_path: Path, device: str, precision: Precision, out_dir: Path) -> Path:
        """ONNX Runtime runs ONNX directly, so 'compilation' is the file itself.

        That is FP32 for a float model, and INT8 for a QDQ-quantized one (ADR 0034).
        """
        require_device(self, device)
        if precision not in {Precision.FP32, Precision.INT8}:
            msg = f"onnxruntime on CPU does not convert models to {precision.value} (yet)"
            raise UnsupportedError(msg)
        check_precision(self, device, precision, file_numerics(model_path))
        _session(model_path)  # fail here, not at run time, if it cannot load
        return model_path

    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Array]) -> dict[str, Array]:
        """One inference; outputs by name."""
        require_device(self, device)
        session = _session(model_path)
        names = [o.name for o in session.get_outputs()]
        try:
            values = session.run(names, dict(feeds))
        except Exception as exc:  # ONNX Runtime raises its own exception types
            msg = f"ONNX Runtime failed to run {model_path.name}: {exc}"
            raise BackendError(msg) from exc
        return {name: np.asarray(value) for name, value in zip(names, values, strict=True)}

    def check_repeat(self, report: Mapping[str, Any], device: str) -> None:
        """The repeat must have used the CPU provider and nothing else."""
        if report.get("providers") != [PROVIDER]:
            msg = f"used providers {report.get('providers')}, expected {PROVIDER} only"
            raise BackendError(msg)


def measure_repeat(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: one repeat. Returns load time, per-run latencies and loop time."""
    ort = _ort()
    start = time.perf_counter_ns()
    session = _session(payload["model_path"], int(payload["threads"] or 0))
    load_ns = time.perf_counter_ns() - start

    feeds = random_inputs(
        _tensors(session.get_inputs()), payload["input_shapes"], int(payload["seed"])
    )
    for _ in range(int(payload["warmup_runs"])):
        session.run(None, feeds)
    latencies_ns: list[int] = []
    loop_start = time.perf_counter_ns()
    for _ in range(int(payload["measured_runs"])):
        run_start = time.perf_counter_ns()
        session.run(None, feeds)
        latencies_ns.append(time.perf_counter_ns() - run_start)
    loop_ns = time.perf_counter_ns() - loop_start
    return {
        "runtime_version": ort.__version__,
        "providers": session.get_providers(),
        "load_ns": load_ns,
        "latencies_ns": latencies_ns,
        "loop_ns": loop_ns,
        # perf_counter_ns is system-wide monotonic on Linux and Windows, so the parent's
        # thermal sampler can place its readings inside this window.
        "loop_start_ns": loop_start,
        "loop_end_ns": loop_start + loop_ns,
    }
