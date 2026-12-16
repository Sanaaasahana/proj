"""The backend adapter interface every runtime implements (ADR 0011, ADR 0028).

An adapter wraps one inference runtime (ONNX Runtime, OpenVINO, later TensorRT and the
NPU SDKs) behind the same operations:

* ``version`` and ``devices``: what is installed and usable on this machine now;
* ``inspect``: the model's inputs and outputs as the runtime sees them;
* ``compile``: turn an ONNX file into what the runtime executes, at a precision;
* ``infer``: one inference on given inputs (used for output parity checks);
* ``repeat_target`` and ``check_repeat``: one benchmark repeat, run in a runner child
  process (ADR 0015), and validation of what that child reports.

Adapters are found through the ``edgeforge.backends`` entry point group, so adapters
for SDKs with restrictive terms can live in their own packages. Every adapter must
pass the shared conformance suite (:mod:`edgeforge.backends.conformance`) on each
device it claims.

Element types are NumPy dtype names (``float32``, ``int64``, ...), whatever the
runtime calls them, so results compare across backends.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.benchmark import Precision

Array = NDArray[Any]
Dim = int | str | None
"""A dimension: a fixed size, a symbolic name, or unknown."""


class BackendError(RuntimeError):
    """The runtime failed on a model it was asked to handle (load, compile, run)."""


class UnsupportedError(BackendError):
    """The request is valid but this backend cannot do it (device, precision, type)."""


class BackendNotInstalledError(UnsupportedError):
    """The runtime this adapter wraps is not installed."""


@dataclass(frozen=True, slots=True)
class TensorInfo:
    """One model input or output as the runtime reports it."""

    name: str
    dtype: str
    shape: tuple[Dim, ...]


@dataclass(frozen=True, slots=True)
class ModelIO:
    """A model's inputs and outputs, in graph order."""

    inputs: tuple[TensorInfo, ...]
    outputs: tuple[TensorInfo, ...]


@runtime_checkable
class Backend(Protocol):
    """What every adapter provides. Methods raise :class:`BackendError` subclasses."""

    name: str
    """Identifier used in manifests and capabilities, e.g. ``onnxruntime``."""

    repeat_target: str
    """Runner target ``module:function`` that runs one benchmark repeat."""

    quantized_formats: frozenset[str]
    """Pre-quantized ONNX formats the runtime executes as they are, e.g. ``{"qdq"}``
    (QuantizeLinear/DequantizeLinear pairs from post-training quantization)."""

    converts_on_load: bool
    """True when a benchmark repeat runs an FP32 file at any offered precision by
    converting it while loading (OpenVINO's precision hint, TensorRT's FP16 mode).
    False when the runtime runs the file as stored, so a benchmark at FP16 needs a
    file stored in FP16 (made by :meth:`compile` or ``edgeforge quantize``)."""

    def version(self) -> str | None:
        """Installed runtime version, or None when it is not installed."""
        ...

    def devices(self) -> tuple[str, ...]:
        """Devices usable now, upper-case runtime names such as ``CPU`` or ``GPU``."""
        ...

    def precisions(self, device: str) -> frozenset[Precision]:
        """Precisions :meth:`compile` can produce for ``device``."""
        ...

    def inspect(self, model_path: Path) -> ModelIO:
        """Inputs and outputs of an ONNX model as this runtime reads them."""
        ...

    def compile(self, model_path: Path, device: str, precision: Precision, out_dir: Path) -> Path:
        """Return the file the runtime runs for ``model_path`` at ``precision``.

        May return ``model_path`` itself when the runtime executes ONNX directly at
        that precision; otherwise writes into ``out_dir``.
        """
        ...

    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Array]) -> dict[str, Array]:
        """Run one inference and return every output by name."""
        ...

    def check_repeat(self, report: Mapping[str, Any], device: str) -> None:
        """Raise :class:`BackendError` unless a repeat's report shows it ran as asked."""
        ...


def normalize_device(device: str) -> str:
    """Device names compare case-insensitively; adapters report them upper-case."""
    return device.strip().upper()


def require_device(backend: Backend, device: str) -> str:
    """The normalised device, or :class:`UnsupportedError` if the backend cannot use it."""
    wanted = normalize_device(device)
    available = backend.devices()
    if wanted not in available:
        shown = ", ".join(available) or "none"
        msg = f"{backend.name} cannot use device {device!r} here (available: {shown})"
        raise UnsupportedError(msg)
    return wanted


QDQ_OPERATORS: Final = frozenset(
    {
        "QuantizeLinear",
        "DequantizeLinear",
        "com.microsoft::QuantizeLinear",
        "com.microsoft::DequantizeLinear",
    }
)
"""Operators of the QDQ format: float operators between quantize/dequantize pairs."""
QOPERATOR_OPERATORS: Final = frozenset(
    {
        "ConvInteger",
        "DynamicQuantizeLinear",
        "MatMulInteger",
        "QLinearConv",
        "QLinearMatMul",
        "com.microsoft::DynamicQuantizeLSTM",
        "com.microsoft::DynamicQuantizeMatMul",
        "com.microsoft::MatMulIntegerToFloat",
        "com.microsoft::QAttention",
        "com.microsoft::QGemm",
        "com.microsoft::QLinearAdd",
        "com.microsoft::QLinearAveragePool",
        "com.microsoft::QLinearConcat",
        "com.microsoft::QLinearConv",
        "com.microsoft::QLinearGlobalAveragePool",
        "com.microsoft::QLinearLeakyRelu",
        "com.microsoft::QLinearMul",
        "com.microsoft::QLinearReduceMean",
        "com.microsoft::QLinearSigmoid",
        "com.microsoft::QLinearSoftmax",
        "com.microsoft::QLinearWhere",
    }
)
"""Integer operators of ONNX Runtime's QOperator format and of dynamic quantization."""


def quantization_format(operators: Iterable[str]) -> str | None:
    """``qoperator``, ``qdq`` or None (a float model), from the model's operator names.

    Names are as :class:`edgeforge.modelio.inspect.OnnxSummary` counts them:
    ``op_type`` for the standard domain, ``domain::op_type`` otherwise. Any integer
    operator makes the model ``qoperator``, even when it also has QDQ pairs.
    """
    names = set(operators)
    if names & QOPERATOR_OPERATORS:
        return "qoperator"
    if names & QDQ_OPERATORS:
        return "qdq"
    return None


FLOAT_WEIGHT_TYPES: Final = {
    "float32": Precision.FP32,
    "float16": Precision.FP16,
    "bfloat16": Precision.BF16,
}
"""Stored float element types (NumPy names) and the precision a model stored in them has."""


def weight_precision(weight_elements: Mapping[str, int]) -> Precision:
    """The float type most of a model's float weights are stored in; FP32 if it has none.

    ``weight_elements`` counts stored tensor elements by NumPy type name.
    """
    floats = {
        FLOAT_WEIGHT_TYPES[name]: count
        for name, count in weight_elements.items()
        if name in FLOAT_WEIGHT_TYPES and count > 0
    }
    if not floats:
        return Precision.FP32
    # Ties go to FP32, so a model is never called reduced-precision on a coin flip.
    return max(floats, key=lambda p: (floats[p], p is Precision.FP32))


@dataclass(frozen=True, slots=True)
class Numerics:
    """How a model file stores its numbers, which fixes the precisions it may run at."""

    quantization: str | None = None
    """``qdq``, ``qoperator``, or None for a float model."""
    weights: Precision = Precision.FP32
    """Storage type of the float weights; FP16 for a model converted to half precision."""


def check_precision(
    backend: Backend, device: str, precision: Precision, numerics: Numerics = Numerics()
) -> None:
    """:class:`UnsupportedError` unless ``backend`` can run the model at ``precision``.

    An FP32 model runs at the precisions the adapter converts to
    (:meth:`Backend.precisions`). A model already reduced is fixed at that precision: a
    quantized one runs only as INT8, on adapters listing its format; one stored in FP16
    (or BF16) runs only at that precision, where the adapter offers it. Anything else
    would label a benchmark with a precision the model did not run at.
    """
    wanted = require_device(backend, device)
    quantization = numerics.quantization
    if quantization is not None:
        if precision is not Precision.INT8:
            msg = f"the model is already quantized ({quantization}); run it as int8"
            raise UnsupportedError(msg)
        if quantization not in backend.quantized_formats:
            shown = ", ".join(sorted(backend.quantized_formats)) or "none"
            msg = f"{backend.name} does not run {quantization}-quantized models (runs: {shown})"
            raise UnsupportedError(msg)
        return
    stored = numerics.weights
    if stored is not Precision.FP32 and precision is not stored:
        msg = f"the model stores {stored.value} weights; run it as {stored.value}"
        raise UnsupportedError(msg)
    if precision not in backend.precisions(wanted):
        msg = f"{backend.name} on {wanted} does not offer {precision.value}"
        if precision is Precision.INT8:
            msg += "; INT8 needs a model quantized first (edgeforge quantize)"
        raise UnsupportedError(msg)


def file_numerics(model_path: Path) -> Numerics:
    """:class:`Numerics` of an ONNX file, read in this process.

    For adapters, which open the file in this process anyway; use
    :func:`edgeforge.modelio.inspect.inspect_model` on untrusted files elsewhere.
    Files that are not ONNX (an OpenVINO IR records its precision itself) count as FP32.
    """
    if Path(model_path).suffix.lower() != ".onnx":
        return Numerics()
    # Imported here: edgeforge.modelio.inspect imports this module.
    from edgeforge.modelio.inspect import InspectionError, inspect_in_process  # noqa: PLC0415

    try:
        return inspect_in_process(Path(model_path)).numerics
    except InspectionError as exc:
        raise BackendError(str(exc)) from exc


def numpy_dtype(name: str) -> np.dtype[Any]:
    """The NumPy dtype for a dtype name used in :class:`TensorInfo`."""
    try:
        return np.dtype(name)
    except TypeError as exc:
        msg = f"unknown element type {name!r}"
        raise UnsupportedError(msg) from exc
