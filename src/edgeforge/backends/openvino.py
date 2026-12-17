"""OpenVINO adapter: Intel CPUs and Intel GPUs (integrated and discrete) (ADR 0029).

Precision is always set explicitly. OpenVINO otherwise picks one per device: bf16 on
CPUs with AMX, f16 on GPUs, so an "FP32" run would silently be something else. After
compiling, the adapter reads the precision back from the compiled model and refuses
to run if the device did not honour it.

* FP32: weights stay FP32, ``INFERENCE_PRECISION_HINT=f32``.
* FP16: :meth:`OpenVinoBackend.compile` stores weights as FP16 in the IR;
  inference runs with ``INFERENCE_PRECISION_HINT=f16``. Benchmarks read the ONNX file,
  so there the weights are converted by the device plugin at load time instead.
* BF16: FP32 weights, ``INFERENCE_PRECISION_HINT=bf16``.
* INT8: not a conversion here. A model quantized beforehand to QDQ format
  (``edgeforge quantize``, ADR 0034) runs as it is, its quantized operators in int8.

FP16 and BF16 are offered on a device only when the device lists them in
``OPTIMIZATION_CAPABILITIES`` and a probe compile confirms the device honours them.

Compiled models are OpenVINO IR (``.xml`` plus ``.bin``) carrying their precision
in the model's runtime info under ``edgeforge/precision``, so :meth:`infer` runs an IR
at the precision it was compiled for. ONNX files run at FP32.

Benchmarks (:func:`measure_repeat`) read the ONNX file, fix its input shapes to the
manifest's, and compile it with the latency hint and one stream. On the CPU,
``INFERENCE_NUM_THREADS`` comes from the manifest (OpenVINO's default when null).
Load time therefore includes OpenVINO's conversion of the ONNX graph.

OpenVINO's Python package sends a usage event to Google Analytics when it is
imported, unless ``OPENVINO_TELEMETRY_OPTOUT=1``. The adapter sets that variable
before the first import, so EdgeForge never sends it, unless the user set the variable
to something else themselves.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from functools import cache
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
    normalize_device,
    require_device,
)
from edgeforge.backends.inputs import random_inputs
from edgeforge.contracts.benchmark import Precision

TELEMETRY_OPTOUT: Final = "OPENVINO_TELEMETRY_OPTOUT"
RT_INFO_KEY: Final = ("edgeforge", "precision")
_HINTS: Final = {
    Precision.FP32: "f32",
    Precision.FP16: "f16",
    Precision.BF16: "bf16",
    # A QDQ model runs its quantized parts in int8 through OpenVINO's low-precision
    # transformations; the hint covers the operators left in float.
    Precision.INT8: "f32",
}
_CAPABILITY: Final = {Precision.FP16: "FP16", Precision.BF16: "BF16"}
_SUFFIXES: Final = frozenset({".onnx", ".xml"})


def _ov() -> Any:  # noqa: ANN401 - openvino's type information is incomplete
    os.environ.setdefault(TELEMETRY_OPTOUT, "1")
    try:
        import openvino  # noqa: PLC0415 - optional extra
    except ImportError as exc:
        msg = "openvino is not installed (pip install 'edgeforge[openvino]')"
        raise BackendNotInstalledError(msg) from exc
    return openvino


@cache
def _core() -> Any:  # noqa: ANN401
    """One OpenVINO Core per process: creating one probes every device plugin."""
    return _ov().Core()


def _read(path: Path | str, shapes: Mapping[str, list[int]] | None = None) -> Any:  # noqa: ANN401
    """Read an ONNX file or an OpenVINO IR, optionally fixing input shapes."""
    path = Path(path)
    if path.suffix.lower() not in _SUFFIXES:
        msg = f"OpenVINO reads .onnx or .xml files here, not {path.name}"
        raise UnsupportedError(msg)
    if not path.is_file():
        msg = f"model file {path} does not exist"
        raise BackendError(msg)
    try:
        if path.suffix.lower() == ".xml":
            model = _core().read_model(str(path))
        else:
            # The ONNX front end only: read_model would also try every other
            # framework's parser on a corrupt file and log their errors.
            frontend = _ov().frontend.FrontEndManager().load_by_framework("onnx")
            model = frontend.convert(frontend.load(str(path)))
        if shapes:
            model.reshape({name: list(shape) for name, shape in shapes.items()})
    except Exception as exc:  # OpenVINO raises RuntimeError and its own types
        msg = f"OpenVINO cannot read {path.name}: {_first_line(exc)}"
        raise BackendError(msg) from exc
    return model


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    lines = [line for line in text.splitlines() if line.strip()]
    # OpenVINO prefixes messages with "Exception from src/...cpp:NN:"; the cause is last.
    return lines[-1] if lines else type(exc).__name__


def _model_precision(model: Any) -> Precision:  # noqa: ANN401
    if not model.has_rt_info(list(RT_INFO_KEY)):
        return Precision.FP32
    value = str(model.get_rt_info(list(RT_INFO_KEY)).astype(str))
    try:
        return Precision(value)
    except ValueError as exc:
        msg = f"model records unknown precision {value!r}"
        raise BackendError(msg) from exc


def _name(port: Any, index: int, kind: str) -> str:  # noqa: ANN401
    try:
        return str(port.get_any_name())
    except RuntimeError:
        return f"{kind}{index}"  # an unnamed tensor; ONNX always names them


def _tensors(ports: Any, kind: str) -> tuple[TensorInfo, ...]:  # noqa: ANN401
    result = []
    for index, port in enumerate(ports):
        dims = tuple(int(d.get_length()) if d.is_static else None for d in port.get_partial_shape())
        dtype = np.dtype(port.get_element_type().to_dtype()).name
        result.append(TensorInfo(_name(port, index, kind), dtype, dims))
    return tuple(result)


def _compile(model: Any, device: str, precision: Precision, threads: int | None = None) -> Any:  # noqa: ANN401
    ov = _ov()
    hints = ov.properties.hint
    config: dict[Any, Any] = {
        hints.inference_precision: getattr(ov.Type, _HINTS[precision]),
        hints.performance_mode: hints.PerformanceMode.LATENCY,
        # A streams.Num, not a plain int: the GPU plugin rejects 1 ("Invalid value: 1 for
        # property: NUM_STREAMS", OpenVINO 2026.5.1 on Iris Xe); the CPU accepts both.
        ov.properties.num_streams: ov.properties.streams.Num(1),
    }
    if threads and device == "CPU":
        config[ov.properties.inference_num_threads] = threads
    try:
        compiled = _core().compile_model(model, device, config)
    except Exception as exc:  # OpenVINO raises RuntimeError and its own types
        msg = f"OpenVINO cannot compile the model for {device}: {_first_line(exc)}"
        raise BackendError(msg) from exc
    actual = str(compiled.get_property(hints.inference_precision))
    wanted = str(getattr(ov.Type, _HINTS[precision]))
    if actual != wanted:
        msg = f"{device} ran at {actual} when {precision.value} was requested"
        raise UnsupportedError(msg)
    return compiled


@cache
def _precisions(device: str) -> frozenset[Precision]:
    """FP32, plus FP16 and BF16 where the device lists them and honours the hint.

    Some CPUs list FP16 as a capability (they can read FP16 models) but run it at
    FP32, so each candidate is confirmed by compiling a one-node model.
    """
    ov = _ov()
    try:
        capabilities = set(_core().get_property(device, ov.properties.device.capabilities))
    except Exception as exc:  # OpenVINO raises RuntimeError and its own types
        msg = f"OpenVINO cannot query {device}: {_first_line(exc)}"
        raise BackendError(msg) from exc
    found = {Precision.FP32}
    for precision, capability in _CAPABILITY.items():
        if capability not in capabilities:
            continue
        x = ov.opset13.parameter([1, 8], ov.Type.f32, name="x")
        probe = ov.Model([ov.opset13.relu(x)], [x], "edgeforge-precision-probe")
        try:
            _compile(probe, device, precision)
        except UnsupportedError:
            continue
        found.add(precision)
    return frozenset(found)


class OpenVinoBackend:
    """OpenVINO on the CPU and on Intel GPUs."""

    name = "openvino"
    repeat_target = "edgeforge.backends.openvino:measure_repeat"
    quantized_formats = frozenset({"qdq"})
    converts_on_load = True

    def version(self) -> str | None:
        """Installed openvino version, read from package metadata (no import)."""
        try:
            return metadata.version("openvino")
        except metadata.PackageNotFoundError:
            return None

    def devices(self) -> tuple[str, ...]:
        """Devices OpenVINO can use here, e.g. ``CPU``, ``GPU`` or ``GPU.0``, ``GPU.1``."""
        if self.version() is None:
            return ()
        try:
            found = _core().available_devices
        except Exception:  # a broken device plugin means no devices, not a crash
            return ()
        return tuple(normalize_device(d) for d in found)

    def precisions(self, device: str) -> frozenset[Precision]:
        """FP32 everywhere; FP16 and BF16 where the device lists them as capabilities."""
        return _precisions(require_device(self, device))

    def inspect(self, model_path: Path) -> ModelIO:
        """Inputs and outputs as OpenVINO reads them; symbolic dimensions are None."""
        model = _read(model_path)
        return ModelIO(_tensors(model.inputs, "input"), _tensors(model.outputs, "output"))

    def compile(self, model_path: Path, device: str, precision: Precision, out_dir: Path) -> Path:
        """Write an OpenVINO IR for ``precision`` and check the device accepts it."""
        wanted = require_device(self, device)
        check_precision(self, wanted, precision, file_numerics(model_path))
        model = _read(model_path)
        _compile(model, wanted, precision)  # fail now, not at run time
        model.set_rt_info(precision.value, list(RT_INFO_KEY))
        target = out_dir / f"{Path(model_path).stem}.{precision.value}.xml"
        try:
            _ov().save_model(model, str(target), compress_to_fp16=precision is Precision.FP16)
        except Exception as exc:  # OpenVINO raises RuntimeError and its own types
            msg = f"OpenVINO cannot write {target}: {_first_line(exc)}"
            raise BackendError(msg) from exc
        return target

    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Array]) -> dict[str, Array]:
        """One inference at the precision the model was compiled for (FP32 for ONNX)."""
        wanted = require_device(self, device)
        model = _read(model_path)
        precision = _model_precision(model)
        # INT8 is recorded only by compile(), after it checked the model is QDQ.
        if precision is not Precision.INT8 and precision not in self.precisions(wanted):
            msg = f"{Path(model_path).name} is {precision.value}, which {wanted} does not offer"
            raise UnsupportedError(msg)
        declared = _tensors(model.inputs, "input")
        names = [t.name for t in declared]
        missing = sorted(set(names) - set(feeds))
        extra = sorted(set(feeds) - set(names))
        if missing or extra:
            msg = f"inputs do not match the model: missing {missing}, unexpected {extra}"
            raise BackendError(msg)
        if any(d is None for t in declared for d in t.shape):
            # GPUs compile static shapes far better than dynamic ones; fix them to the feeds.
            try:
                model.reshape({name: list(np.shape(feeds[name])) for name in names})
            except Exception as exc:  # OpenVINO raises RuntimeError and its own types
                msg = f"inputs do not fit {Path(model_path).name}: {_first_line(exc)}"
                raise BackendError(msg) from exc
        compiled = _compile(model, wanted, precision)
        try:
            results = compiled.create_infer_request().infer(
                {name: np.ascontiguousarray(feeds[name]) for name in names}
            )
        except Exception as exc:  # OpenVINO raises RuntimeError and its own types
            msg = f"OpenVINO failed to run {Path(model_path).name}: {_first_line(exc)}"
            raise BackendError(msg) from exc
        outputs = _tensors(compiled.outputs, "output")
        return {
            info.name: np.array(results[port])
            for info, port in zip(outputs, compiled.outputs, strict=True)
        }

    def check_repeat(self, report: Mapping[str, Any], device: str) -> None:
        """The repeat must have run on ``device`` at the precision asked for."""
        if report.get("device") != device:
            msg = f"ran on {report.get('device')!r}, expected {device!r}"
            raise BackendError(msg)
        if report.get("inference_precision") != report.get("requested_precision"):
            msg = (
                f"ran at {report.get('inference_precision')!r}, "
                f"expected {report.get('requested_precision')!r}"
            )
            raise BackendError(msg)


def measure_repeat(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: one repeat. Returns load time, per-run latencies and loop time."""
    ov = _ov()
    device = str(payload["device"])
    precision = Precision(payload["precision"])
    start = time.perf_counter_ns()
    model = _read(payload["model_path"], payload["input_shapes"])
    compiled = _compile(model, device, precision, int(payload["threads"] or 0))
    request = compiled.create_infer_request()
    load_ns = time.perf_counter_ns() - start

    feeds = random_inputs(
        _tensors(compiled.inputs, "input"), payload["input_shapes"], int(payload["seed"])
    )
    for _ in range(int(payload["warmup_runs"])):
        request.infer(feeds)
    latencies_ns: list[int] = []
    loop_start = time.perf_counter_ns()
    for _ in range(int(payload["measured_runs"])):
        run_start = time.perf_counter_ns()
        request.infer(feeds)
        latencies_ns.append(time.perf_counter_ns() - run_start)
    loop_ns = time.perf_counter_ns() - loop_start
    actual = str(compiled.get_property(ov.properties.hint.inference_precision))
    return {
        "runtime_version": metadata.version("openvino"),
        "device": device,
        "requested_precision": str(getattr(ov.Type, _HINTS[precision])),
        "inference_precision": actual,
        "execution_devices": [str(d) for d in compiled.get_property("EXECUTION_DEVICES")],
        "load_ns": load_ns,
        "latencies_ns": latencies_ns,
        "loop_ns": loop_ns,
        "loop_start_ns": loop_start,
        "loop_end_ns": loop_start + loop_ns,
    }
