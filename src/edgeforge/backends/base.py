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

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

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


def numpy_dtype(name: str) -> np.dtype[Any]:
    """The NumPy dtype for a dtype name used in :class:`TensorInfo`."""
    try:
        return np.dtype(name)
    except TypeError as exc:
        msg = f"unknown element type {name!r}"
        raise UnsupportedError(msg) from exc
