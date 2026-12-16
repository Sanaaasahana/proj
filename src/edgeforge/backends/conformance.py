"""The conformance suite every backend adapter must pass (ADR 0028).

Run it for each device an adapter claims::

    report = run_conformance(get_backend("openvino"), "GPU", work_dir)
    report.raise_for_failures()

It needs no ONNX tooling: its two models are embedded below. They are small on
purpose, so the suite runs in seconds on any device, and their exact outputs are
computed with NumPy:

* ``relu``: ``y = relu(x)`` with ``x`` float32 ``[N, 3, 4, 4]`` (symbolic batch);
* ``affine``: ``y = x @ W + b`` and ``label = argmax(y, axis=1, keepdims)`` with ``x``
  float32 ``[2, 4]``, ``W`` and ``b`` stored as initializers, ``y`` float32 ``[2, 3]``
  and ``label`` int64 ``[2, 1]``.

Numerical parity is checked at a tolerance per precision. INT8 outputs are checked
for names, shapes and types only, because their error depends on calibration data
the adapter chose and not on the adapter's correctness.
"""

from __future__ import annotations

import base64
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Final

import numpy as np

from edgeforge.backends.base import (
    Array,
    Backend,
    BackendError,
    ModelIO,
    TensorInfo,
    UnsupportedError,
    normalize_device,
)
from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    Metric,
    MetricValue,
    Precision,
    ResultKind,
)
from edgeforge.contracts.research import hash_file
from edgeforge.runner import Limits

RELU_ONNX: Final = base64.b64decode(
    "CAgSFWVkZ2Vmb3JnZS1jb25mb3JtYW5jZTpQCgwKAXgSAXkiBFJlbHUSBHJlbHVaHAoBeBIXChUIARIRCgMSAU4K"
    "AggDCgIIBAoCCARiHAoBeRIXChUIARIRCgMSAU4KAggDCgIIBAoCCARCBAoAEBE="
)
AFFINE_ONNX: Final = base64.b64decode(
    "CAgSFWVkZ2Vmb3JnZS1jb25mb3JtYW5jZTr2AQoSCgF4CgFXEgJ4dyIGTWF0TXVsCg8KAnh3CgFiEgF5IgNBZGQK"
    "MAoBeRIFbGFiZWwiBkFyZ01heCoLCgRheGlzGAGgAQIqDwoIa2VlcGRpbXMYAaABAhIGYWZmaW5lKjsIBAgDEAFC"
    "AVdKMAAAsL8AAJC/AABgvwAAIL8AAMC+AAAAvgAAAD4AAMA+AAAgPwAAYD8AAJA/AACwPyoVCAMQAUIBYkoMAACA"
    "PgAAAL8AAIA/WhMKAXgSDgoMCAESCAoCCAIKAggEYhMKAXkSDgoMCAESCAoCCAIKAggDYhcKBWxhYmVsEg4KDAgH"
    "EggKAggCCgIIAUIECgAQEQ=="
)
QDQ_AFFINE_ONNX: Final = base64.b64decode(
    "CAgSFWVkZ2Vmb3JnZS1jb25mb3JtYW5jZRoAOuUKCmUKC1dfcXVhbnRpemVkCgdXX3NjYWxlCgxXX3plcm9fcG9p"
    "bnQSGVdfRGVxdWFudGl6ZUxpbmVhcl9PdXRwdXQaEldfRGVxdWFudGl6ZUxpbmVhciIQRGVxdWFudGl6ZUxpbmVh"
    "cgplCgtiX3F1YW50aXplZAoHYl9zY2FsZQoMYl96ZXJvX3BvaW50EhliX0RlcXVhbnRpemVMaW5lYXJfT3V0cHV0"
    "GhJiX0RlcXVhbnRpemVMaW5lYXIiEERlcXVhbnRpemVMaW5lYXIKVQoBeAoHeF9zY2FsZQoMeF96ZXJvX3BvaW50"
    "Ehd4X1F1YW50aXplTGluZWFyX091dHB1dBoQeF9RdWFudGl6ZUxpbmVhciIOUXVhbnRpemVMaW5lYXIKcQoXeF9R"
    "dWFudGl6ZUxpbmVhcl9PdXRwdXQKB3hfc2NhbGUKDHhfemVyb19wb2ludBIZeF9EZXF1YW50aXplTGluZWFyX091"
    "dHB1dBoSeF9EZXF1YW50aXplTGluZWFyIhBEZXF1YW50aXplTGluZWFyCkIKGXhfRGVxdWFudGl6ZUxpbmVhcl9P"
    "dXRwdXQKGVdfRGVxdWFudGl6ZUxpbmVhcl9PdXRwdXQSAnh3IgZNYXRNdWwKWgoCeHcKCHh3X3NjYWxlCg14d196"
    "ZXJvX3BvaW50Ehh4d19RdWFudGl6ZUxpbmVhcl9PdXRwdXQaEXh3X1F1YW50aXplTGluZWFyIg5RdWFudGl6ZUxp"
    "bmVhcgp2Chh4d19RdWFudGl6ZUxpbmVhcl9PdXRwdXQKCHh3X3NjYWxlCg14d196ZXJvX3BvaW50Ehp4d19EZXF1"
    "YW50aXplTGluZWFyX091dHB1dBoTeHdfRGVxdWFudGl6ZUxpbmVhciIQRGVxdWFudGl6ZUxpbmVhcgpUChp4d19E"
    "ZXF1YW50aXplTGluZWFyX091dHB1dAoZYl9EZXF1YW50aXplTGluZWFyX091dHB1dBIWeV9RdWFudGl6ZUxpbmVh"
    "cl9JbnB1dCIDQWRkCmoKFnlfUXVhbnRpemVMaW5lYXJfSW5wdXQKB3lfc2NhbGUKDHlfemVyb19wb2ludBIXeV9R"
    "dWFudGl6ZUxpbmVhcl9PdXRwdXQaEHlfUXVhbnRpemVMaW5lYXIiDlF1YW50aXplTGluZWFyClkKF3lfUXVhbnRp"
    "emVMaW5lYXJfT3V0cHV0Cgd5X3NjYWxlCgx5X3plcm9fcG9pbnQSAXkaEnlfRGVxdWFudGl6ZUxpbmVhciIQRGVx"
    "dWFudGl6ZUxpbmVhcgowCgF5EgVsYWJlbCIGQXJnTWF4KgsKBGF4aXMYAaABAioPCghrZWVwZGltcxgBoAECEgZh"
    "ZmZpbmUqExADKgEAQgx4X3plcm9fcG9pbnQqERABIgQGg0E9Qgd4X3NjYWxlKhMQAyoBAEIMV196ZXJvX3BvaW50"
    "KhEQASIEAACwPEIHV19zY2FsZSohCAQIAxADQgtXX3F1YW50aXplZEoMwMzX4+/6BhEdKTRAKhQQAyoBAEINeHdf"
    "emVyb19wb2ludCoSEAEiBMb0nj1CCHh3X3NjYWxlKhMQAyoBAEIMYl96ZXJvX3BvaW50KhEQASIEAACAPEIHYl9z"
    "Y2FsZSoWCAMQA0ILYl9xdWFudGl6ZWRKAxDgQCoTEAMqAQBCDHlfemVyb19wb2ludCoREAEiBAUVrz1CB3lfc2Nh"
    "bGVaEwoBeBIOCgwIARIICgIIAgoCCARiEwoBeRIOCgwIARIICgIIAgoCCANiFwoFbGFiZWwSDgoMCAcSCAoCCAIK"
    "AggBahQKAnh3Eg4KDAgBEggKAggCCgIIA0IECgAQEXIfCgpvbm54LmluZmVyEhFvbm54cnVudGltZS5xdWFudA=="
)
"""``affine`` quantized to QDQ by ONNX Runtime as ``edgeforge quantize`` does: symmetric
int8 activations and weights, MinMax; weights in 7 bits (``reduce_range``) so x86 CPUs
without VNNI compute it without saturating."""
AFFINE_W: Final = (np.arange(12, dtype=np.float32).reshape(4, 3) - 5.5) / 4
AFFINE_B: Final = np.array([0.25, -0.5, 1.0], dtype=np.float32)

TOLERANCES: Final[Mapping[Precision, tuple[float, float] | None]] = {
    Precision.FP32: (1e-5, 1e-5),
    Precision.FP16: (1e-2, 1e-2),
    Precision.BF16: (2e-2, 5e-2),
    Precision.INT8: None,
}
"""(relative, absolute) tolerance per precision; None checks shapes and types only."""

BAD_DEVICE: Final = "NO-SUCH-DEVICE"
BENCHMARK_LIMITS: Final = Limits(timeout_s=300, memory_bytes=4 * 1024**3)


class ConformanceError(AssertionError):
    """An adapter failed one or more conformance cases."""


class CaseStatus(StrEnum):
    """Outcome of one conformance case."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class CaseResult:
    """One case's outcome and, unless it passed, why."""

    name: str
    status: CaseStatus
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ConformanceReport:
    """Every case run for one backend and device."""

    backend: str
    device: str
    results: tuple[CaseResult, ...]

    @property
    def failures(self) -> tuple[CaseResult, ...]:
        """Cases that failed."""
        return tuple(r for r in self.results if r.status is CaseStatus.FAILED)

    def raise_for_failures(self) -> None:
        """Raise :class:`ConformanceError` listing every failed case."""
        if self.failures:
            lines = [f"{r.name}: {r.detail}" for r in self.failures]
            msg = f"{self.backend} on {self.device} failed conformance:\n" + "\n".join(lines)
            raise ConformanceError(msg)


class _Skip(Exception):  # noqa: N818 - control flow, not an error
    """Raised by a case that does not apply to this adapter."""


@dataclass(slots=True)
class Context:
    """What a case gets: the adapter, the device, and a private work folder."""

    backend: Backend
    device: str
    work_dir: Path
    _models: dict[str, Path] = field(default_factory=dict)

    def model(self, name: str) -> Path:
        """Path of an embedded model (``relu``, ``affine``) written into the work folder."""
        if name not in self._models:
            data = {"relu": RELU_ONNX, "affine": AFFINE_ONNX, "qdq_affine": QDQ_AFFINE_ONNX}[name]
            path = self.work_dir / f"{name}.onnx"
            path.write_bytes(data)
            self._models[name] = path
        return self._models[name]


def _fail(message: str) -> ConformanceError:
    return ConformanceError(message)


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise _fail(message)


def _expect_raises(
    error: type[BackendError], call: Callable[[], object], what: str
) -> BackendError:
    try:
        call()
    except error as exc:
        return exc
    except Exception as exc:  # the adapter raised the wrong kind of error
        msg = f"{what} raised {type(exc).__name__}: {exc}, expected {error.__name__}"
        raise _fail(msg) from exc
    msg = f"{what} raised nothing, expected {error.__name__}"
    raise _fail(msg)


def _affine_reference(x: Array) -> dict[str, Array]:
    y = x.astype(np.float64) @ AFFINE_W.astype(np.float64) + AFFINE_B.astype(np.float64)
    return {
        "y": y.astype(np.float32),
        "label": np.argmax(y, axis=1, keepdims=True).astype(np.int64),
    }


def _affine_input() -> Array:
    # Well separated logits, so argmax does not depend on rounding at any precision.
    return np.array([[1.0, -2.0, 0.5, 3.0], [-1.5, 2.5, -0.25, 0.75]], dtype=np.float32)


def _compare(
    outputs: Mapping[str, Array],
    expected: Mapping[str, Array],
    tolerance: tuple[float, float] | None,
    what: str,
) -> None:
    missing = sorted(set(expected) - set(outputs))
    _expect(not missing, f"{what}: missing outputs {missing} (got {sorted(outputs)})")
    for name, want in expected.items():
        got = np.asarray(outputs[name])
        _expect(got.shape == want.shape, f"{what}: {name} has shape {got.shape}, want {want.shape}")
        if np.issubdtype(want.dtype, np.integer):
            _expect(
                np.issubdtype(got.dtype, np.integer),
                f"{what}: {name} has type {got.dtype}, want an integer type",
            )
            if tolerance is not None:
                _expect(np.array_equal(got, want), f"{what}: {name} is {got}, want {want}")
            continue
        _expect(
            np.issubdtype(got.dtype, np.floating),
            f"{what}: {name} has type {got.dtype}, want a floating type",
        )
        _expect(bool(np.all(np.isfinite(got))), f"{what}: {name} has non-finite values")
        if tolerance is not None:
            rtol, atol = tolerance
            close = np.allclose(got.astype(np.float64), want, rtol=rtol, atol=atol)
            worst = float(np.max(np.abs(got.astype(np.float64) - want)))
            _expect(close, f"{what}: {name} differs from the reference by up to {worst:.3g}")


def _is_symbolic(dim: object) -> bool:
    return dim is None or isinstance(dim, str) or (isinstance(dim, int) and dim <= 0)


# ---------------------------------------------------------------------------- cases


def case_identity(ctx: Context) -> None:
    """Version, the device and FP32 are reported; the device is not case-sensitive."""
    backend = ctx.backend
    _expect(bool(backend.name), "name is empty")
    _expect(
        backend.quantized_formats <= {"qdq"},
        f"unknown quantized formats {sorted(backend.quantized_formats)}",
    )
    _expect(
        isinstance(backend.converts_on_load, bool),
        f"converts_on_load is {backend.converts_on_load!r}, not a bool",
    )
    _expect(":" in backend.repeat_target, f"repeat_target {backend.repeat_target!r} is not a:b")
    _expect(backend.version() is not None, "version() is None although the suite is running")
    devices = backend.devices()
    _expect(ctx.device in devices, f"devices() is {devices}, missing {ctx.device}")
    _expect(all(d == normalize_device(d) for d in devices), f"devices() {devices} not normalised")
    _expect(
        Precision.FP32 in backend.precisions(ctx.device.lower()),
        "precisions() lacks FP32 or rejects a lower-case device name",
    )


def case_inspect(ctx: Context) -> None:
    """Inputs and outputs match the graph; initializers are not inputs."""
    relu = ctx.backend.inspect(ctx.model("relu"))
    _expect(isinstance(relu, ModelIO), f"inspect returned {type(relu).__name__}")
    _expect([t.name for t in relu.inputs] == ["x"], f"relu inputs are {relu.inputs}")
    _expect([t.name for t in relu.outputs] == ["y"], f"relu outputs are {relu.outputs}")
    x = relu.inputs[0]
    _expect(x.dtype == "float32", f"relu x has type {x.dtype!r}, want 'float32'")
    _expect(len(x.shape) == 4, f"relu x has rank {len(x.shape)}, want 4")  # noqa: PLR2004
    _expect(_is_symbolic(x.shape[0]), f"relu batch dimension {x.shape[0]!r} is not symbolic")
    _expect(tuple(x.shape[1:]) == (3, 4, 4), f"relu x shape is {x.shape}")

    affine = ctx.backend.inspect(ctx.model("affine"))
    want_inputs = (TensorInfo("x", "float32", (2, 4)),)
    want_outputs = (
        TensorInfo("y", "float32", (2, 3)),
        TensorInfo("label", "int64", (2, 1)),
    )
    _expect(affine.inputs == want_inputs, f"affine inputs are {affine.inputs}")
    _expect(affine.outputs == want_outputs, f"affine outputs are {affine.outputs}")


def case_infer_fp32(ctx: Context) -> None:
    """Outputs of the ONNX file match NumPy within FP32 tolerance."""
    x = np.random.default_rng(3).standard_normal((2, 3, 4, 4)).astype(np.float32)
    got = ctx.backend.infer(ctx.model("relu"), ctx.device, {"x": x})
    _compare(got, {"y": np.maximum(x, 0)}, TOLERANCES[Precision.FP32], "relu")
    one = x[:1]
    got = ctx.backend.infer(ctx.model("relu"), ctx.device, {"x": one})
    _compare(got, {"y": np.maximum(one, 0)}, TOLERANCES[Precision.FP32], "relu batch 1")
    feed = _affine_input()
    got = ctx.backend.infer(ctx.model("affine"), ctx.device, {"x": feed})
    _compare(got, _affine_reference(feed), TOLERANCES[Precision.FP32], "affine")


def case_compile_each_precision(ctx: Context) -> None:
    """Every claimed precision compiles, runs, and stays within its tolerance."""
    feed = _affine_input()
    for precision in sorted(ctx.backend.precisions(ctx.device)):
        out_dir = ctx.work_dir / f"compiled-{precision.value}"
        out_dir.mkdir()
        compiled = ctx.backend.compile(ctx.model("affine"), ctx.device, precision, out_dir)
        _expect(compiled.exists(), f"compile at {precision.value} returned missing {compiled}")
        got = ctx.backend.infer(compiled, ctx.device, {"x": feed})
        _compare(got, _affine_reference(feed), TOLERANCES[precision], f"{precision.value} affine")


def case_unsupported_precision(ctx: Context) -> None:
    """Asking for a precision the adapter does not claim raises UnsupportedError."""
    claimed = ctx.backend.precisions(ctx.device)
    missing = [p for p in Precision if p not in claimed]
    if not missing:
        raise _Skip("the adapter claims every precision")
    for precision in missing:
        out_dir = ctx.work_dir / f"unsupported-{precision.value}"
        out_dir.mkdir()
        _expect_raises(
            UnsupportedError,
            partial(ctx.backend.compile, ctx.model("affine"), ctx.device, precision, out_dir),
            f"compile at unclaimed {precision.value}",
        )


def case_unknown_device(ctx: Context) -> None:
    """Every device-taking method refuses a device the adapter does not have."""
    feeds = {"x": _affine_input()}
    model = ctx.model("affine")
    _expect_raises(
        UnsupportedError, lambda: ctx.backend.precisions(BAD_DEVICE), "precisions(bad device)"
    )
    _expect_raises(
        UnsupportedError,
        lambda: ctx.backend.compile(model, BAD_DEVICE, Precision.FP32, ctx.work_dir),
        "compile(bad device)",
    )
    _expect_raises(
        UnsupportedError, lambda: ctx.backend.infer(model, BAD_DEVICE, feeds), "infer(bad device)"
    )


def case_invalid_models(ctx: Context) -> None:
    """Corrupt and missing files, and wrong inputs, raise BackendError, not crashes."""
    corrupt = ctx.work_dir / "corrupt.onnx"
    corrupt.write_bytes(b"this is not an ONNX model")
    missing = ctx.work_dir / "missing.onnx"
    for path, what in ((corrupt, "a corrupt file"), (missing, "a missing file")):
        _expect_raises(BackendError, partial(ctx.backend.inspect, path), f"inspect({what})")
        _expect_raises(
            BackendError,
            partial(ctx.backend.compile, path, ctx.device, Precision.FP32, ctx.work_dir),
            f"compile({what})",
        )
    model = ctx.model("affine")
    _expect_raises(
        BackendError, lambda: ctx.backend.infer(model, ctx.device, {}), "infer without inputs"
    )
    wrong = {"x": np.zeros((2, 5), dtype=np.float32)}
    _expect_raises(
        BackendError, lambda: ctx.backend.infer(model, ctx.device, wrong), "infer, wrong shape"
    )


def case_benchmark_repeat(ctx: Context) -> None:
    """One benchmark through the runner gives measured latency, throughput and memory."""
    from edgeforge.benchmark.run import run_benchmark  # noqa: PLC0415 - avoids an import cycle

    model = ctx.model("relu")
    version = ctx.backend.version()
    _expect(version is not None, "version() is None")
    manifest = BenchmarkManifest.model_validate(
        {
            "schema_version": 2,
            "device": {
                "fingerprint_id": "sha256:" + "0" * 64,
                "os": "conformance",
                "cpu": "conformance",
                "ram_gb": 1.0,
            },
            "runtime": {
                "backend": ctx.backend.name,
                "version": version,
                "device": ctx.device,
                "threads": 1,
            },
            "model": {
                "artifact": hash_file(model),
                "precision": "fp32",
                "input_shapes": {"x": [2, 3, 4, 4]},
            },
            "protocol": {
                "warmup_runs": 1,
                "measured_runs": 3,
                "repeats": 1,
                "input": {"kind": "random", "seed": 1},
            },
            "measured": ["latency_ms_p50", "throughput_fps", "load_time_ms", "peak_rss_mb"],
            "provenance": {
                "edgeforge_version": "conformance",
                "started_at": datetime.now(UTC).isoformat(),
            },
        }
    )
    result = run_benchmark(manifest, model, BENCHMARK_LIMITS, backend=ctx.backend)
    _expect(result.kind is ResultKind.MEASURED, f"result kind is {result.kind}")
    for metric in (Metric.LATENCY_MS_P50, Metric.THROUGHPUT_FPS, Metric.LOAD_TIME_MS):
        value = result.metrics.get(metric)
        _expect(isinstance(value, MetricValue), f"{metric.value} is {value!r}")
        if isinstance(value, MetricValue):
            _expect(value.value > 0, f"{metric.value} is {value.value}")


def case_runs_prequantized(ctx: Context) -> None:
    """A QDQ model runs as it is and stays close to the float reference."""
    if "qdq" not in ctx.backend.quantized_formats:
        raise _Skip("the adapter runs no pre-quantized format")
    io = ctx.backend.inspect(ctx.model("qdq_affine"))
    _expect([t.name for t in io.inputs] == ["x"], f"QDQ affine inputs are {io.inputs}")
    feed = _affine_input()
    model = ctx.model("qdq_affine")
    # Calibrated on |x| up to about 6, so one int8 step is about 0.05 on y.
    tolerance = (0.0, 0.25)
    got = ctx.backend.infer(model, ctx.device, {"x": feed})
    _compare(got, _affine_reference(feed), tolerance, "QDQ affine")
    out_dir = ctx.work_dir / "compiled-qdq"
    out_dir.mkdir()
    compiled = ctx.backend.compile(model, ctx.device, Precision.INT8, out_dir)
    _expect(compiled.exists(), f"compile of the QDQ model returned missing {compiled}")
    got = ctx.backend.infer(compiled, ctx.device, {"x": feed})
    _compare(got, _affine_reference(feed), tolerance, "compiled QDQ affine")
    for precision in sorted(ctx.backend.precisions(ctx.device)):
        float_dir = ctx.work_dir / f"qdq-as-{precision.value}"
        float_dir.mkdir()
        _expect_raises(
            UnsupportedError,
            partial(ctx.backend.compile, model, ctx.device, precision, float_dir),
            f"compile of a quantized model at {precision.value}",
        )


Case = Callable[[Context], None]
CASES: Final[Mapping[str, Case]] = {
    "identity": case_identity,
    "inspect": case_inspect,
    "infer_fp32": case_infer_fp32,
    "compile_each_precision": case_compile_each_precision,
    "unsupported_precision": case_unsupported_precision,
    "unknown_device": case_unknown_device,
    "invalid_models": case_invalid_models,
    "runs_prequantized": case_runs_prequantized,
    "benchmark_repeat": case_benchmark_repeat,
}


def run_case(name: str, backend: Backend, device: str, work_dir: Path) -> CaseResult:
    """Run one case in its own subfolder of ``work_dir``; never raises for adapter faults."""
    case = CASES[name]
    folder = work_dir / name
    folder.mkdir(parents=True, exist_ok=False)
    ctx = Context(backend, normalize_device(device), folder)
    try:
        case(ctx)
    except _Skip as skip:
        return CaseResult(name, CaseStatus.SKIPPED, str(skip))
    except ConformanceError as exc:
        return CaseResult(name, CaseStatus.FAILED, str(exc))
    except Exception as exc:  # an adapter bug must be reported, not abort the suite
        detail = f"unexpected {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"
        return CaseResult(name, CaseStatus.FAILED, detail)
    return CaseResult(name, CaseStatus.PASSED)


def run_conformance(backend: Backend, device: str, work_dir: Path) -> ConformanceReport:
    """Run every case for ``backend`` on ``device``; ``work_dir`` must be empty or absent."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        msg = f"conformance work folder {work_dir} is not empty"
        raise ValueError(msg)
    results = tuple(run_case(name, backend, device, work_dir) for name in CASES)
    return ConformanceReport(backend.name, normalize_device(device), results)
