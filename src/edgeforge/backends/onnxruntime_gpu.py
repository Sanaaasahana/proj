"""NVIDIA GPUs through ONNX Runtime: the CUDA and TensorRT execution providers (ADR 0035).

Both need the ``onnxruntime-gpu`` package instead of the CPU-only ``onnxruntime``
(both install the same module, so only one can be present): ``pip uninstall
onnxruntime`` then ``pip install 'onnxruntime-gpu[cuda,cudnn]'``. It is not an
EdgeForge extra, because the lock file would then have to hold both packages. The
TensorRT provider also needs TensorRT 10 (>=10.8 for RTX 50-series, <11: the 1.32
build loads ``nvinfer_10``), e.g. ``pip install 'tensorrt-cu13>=10.8,<11'``;
whether those support an RTX 50-series GPU is only known from a run there, so the
adapter offers the GPU only after a probe model ran on it.

* ``onnxruntime-cuda`` runs the ONNX file as stored: FP32, or FP16 for a file stored
  in FP16 (:meth:`OnnxRuntimeCudaBackend.compile` converts FP32 files). It runs no
  quantized formats: the CUDA provider would execute QDQ pairs in float, so calling
  that INT8 would be wrong.
* ``onnxruntime-tensorrt`` builds a TensorRT engine when the session loads: FP32,
  FP16 (TensorRT's FP16 mode, converting on load) and INT8 from QDQ files (explicit
  quantization, ADR 0034). Nodes TensorRT cannot take run on the CUDA provider.
  Engines are not cached, so every repeat's load time includes the engine build.

Only device 0 is used, named ``GPU``. ONNX Runtime silently falls back to the CPU when
a GPU provider fails to start, so every session is checked to have the GPU provider
first, and a probe on a tiny model decides whether ``GPU`` is offered at all.

The CUDA, cuDNN and TensorRT libraries usually come from pip wheels (``nvidia-*``,
``tensorrt-cu13-libs``), whose folders are not on the library search path. Before the
first GPU session :func:`load_gpu_libraries` calls ``onnxruntime.preload_dlls()`` (CUDA
and cuDNN) and, on Windows, adds the wheels' DLL folders, TensorRT's included, with
``os.add_dll_directory`` and to ``PATH`` (found on the RTX 5080 box, 17 Dec).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import logging
import os
import re
import time
from collections.abc import Mapping
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from edgeforge.backends.base import (
    Array,
    BackendError,
    ModelIO,
    Numerics,
    check_precision,
    file_numerics,
    require_device,
)
from edgeforge.backends.onnxruntime import (
    PROVIDER as CPU_PROVIDER,
)
from edgeforge.backends.onnxruntime import (
    _ort,
    ort_version,
    run_once,
    session,
    tensors,
    time_runs,
)
from edgeforge.contracts.benchmark import Precision

CUDA: Final = "CUDAExecutionProvider"
TENSORRT: Final = "TensorrtExecutionProvider"
DEVICE: Final = "GPU"
DEVICE_ID: Final = 0
PRECISION_KEY: Final = "edgeforge.precision"
"""Model metadata recording the precision a file was compiled for."""
TRT_WORKSPACE_BYTES: Final = 2 * 1024**3
TENSORRT_SUPPORTED: Final = ((10, 8), (11, 0))
"""TensorRT versions the ONNX Runtime path accepts: >=10.8 (RTX 50-series support),
<11. onnxruntime-gpu 1.32's TensorRT provider is built against TensorRT 10 (it loads
``nvinfer_10``), so TensorRT 11 does not work with it (found on the RTX 5080, 17 Dec)."""
TENSORRT_DISTRIBUTIONS: Final = ("tensorrt-cu13", "tensorrt-cu12", "tensorrt")
LIBRARY_PACKAGES: Final = (("nvidia", ("*/bin", "*/bin/*")), ("tensorrt_libs", ("",)))
"""Packages whose folders hold the pip wheels' DLLs, with the sub-folders to look in:
``nvidia/<component>/bin`` (CUDA 12, cuDNN), ``nvidia/cu13/bin/x86_64`` (CUDA 13) and
``tensorrt_libs`` itself (TensorRT 10)."""

log = logging.getLogger(__name__)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_dll_directories: list[Any] = []
"""Handles from ``os.add_dll_directory``: closing one removes its folder again."""


def tensorrt_version() -> str | None:
    """Version of a pip-installed TensorRT package; None if TensorRT came another way."""
    for distribution in TENSORRT_DISTRIBUTIONS:
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    return None


def tensorrt_problem(version: str | None) -> str | None:
    """Why a TensorRT version cannot work with the ONNX Runtime provider; None if it can.

    An unknown version (system libraries, not pip) is left to the probe.
    """
    if version is None:
        return None
    parts = version.split(".")
    try:
        found = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except ValueError:
        return f"cannot read TensorRT version {version!r}"
    low, high = TENSORRT_SUPPORTED
    if not low <= found < high:
        return (
            f"TensorRT {version} is installed; ONNX Runtime's TensorRT provider needs "
            f">={low[0]}.{low[1]},<{high[0]} (pip install 'tensorrt-cu13>=10.8,<11')"
        )
    return None


def available_providers() -> tuple[str, ...]:
    """Providers the installed ONNX Runtime was built with; () when it is not installed."""
    if ort_version() is None:
        return ()
    try:
        return tuple(str(p) for p in _ort().get_available_providers())
    except BackendError:
        return ()


def package_dirs(package: str) -> list[Path]:
    """Folders of an installed top-level package (several for a namespace package).

    Uses the import system without importing the package, so nothing in it runs.
    """
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return []
    if spec is None or spec.submodule_search_locations is None:
        return []
    return [Path(location) for location in spec.submodule_search_locations]


def windows_library_dirs() -> list[Path]:
    """Folders holding DLLs of the NVIDIA and TensorRT wheels, in a stable order."""
    found: dict[Path, None] = {}
    for package, patterns in LIBRARY_PACKAGES:
        for root in package_dirs(package):
            for pattern in patterns:
                candidates = list(root.glob(pattern)) if pattern else [root]
                for folder in sorted(candidates):
                    if folder.is_dir() and any(folder.glob("*.dll")):
                        found[folder] = None
    return list(found)


def _add_windows_library_dirs() -> list[str]:
    """Add the wheels' DLL folders to the DLL search path and to PATH (Windows only).

    Both, because ``os.add_dll_directory`` only reaches loads that ask for the default
    directories, and libraries such as TensorRT load their dependencies by name.
    """
    add = getattr(os, "add_dll_directory", None)
    if add is None:
        return []
    notes: list[str] = []
    path = os.environ.get("PATH", "")
    present = {os.path.normcase(os.path.normpath(p)) for p in path.split(os.pathsep) if p}
    new: list[str] = []
    for folder in windows_library_dirs():
        try:
            _dll_directories.append(add(str(folder)))
        except OSError as exc:
            notes.append(f"cannot add DLL folder {folder}: {exc}")
            continue
        if os.path.normcase(os.path.normpath(str(folder))) not in present:
            new.append(str(folder))
    if new:
        os.environ["PATH"] = os.pathsep.join([*new, path] if path else new)
        log.info("added GPU library folders to PATH: %s", ", ".join(new))
    return notes


@cache
def load_gpu_libraries() -> tuple[str, ...]:
    """Make the pip wheels' CUDA, cuDNN and TensorRT libraries loadable; once per process.

    Returns what went wrong or what ONNX Runtime warned about (empty when nothing did);
    those notes are logged and added to the error of a GPU session that fails to start.
    """
    notes = _add_windows_library_dirs()
    try:
        ort = _ort()
    except BackendError as exc:
        notes.append(str(exc))
    else:
        preload = getattr(ort, "preload_dlls", None)
        if preload is None:
            notes.append(
                "this ONNX Runtime has no preload_dlls; CUDA and cuDNN must be on the "
                "library search path"
            )
        else:
            printed = io.StringIO()
            try:
                with contextlib.redirect_stdout(printed):  # it reports by printing
                    preload()
            except Exception as exc:  # reported below; never fatal by itself
                notes.append(f"onnxruntime.preload_dlls failed: {type(exc).__name__}: {exc}")
            notes.extend(
                f"onnxruntime.preload_dlls: {_ANSI.sub('', line).strip()}"
                for line in printed.getvalue().splitlines()
                if line.strip()
            )
    for note in notes:
        log.warning("GPU libraries: %s", note)
    return tuple(notes)


def _provider_list(provider: str, precision: Precision) -> list[Any]:
    cuda = (CUDA, {"device_id": DEVICE_ID})
    if provider == CUDA:
        return [cuda, CPU_PROVIDER]
    options = {
        "device_id": DEVICE_ID,
        "trt_max_workspace_size": TRT_WORKSPACE_BYTES,
        "trt_fp16_enable": precision is Precision.FP16,
        "trt_int8_enable": precision is Precision.INT8,
        "trt_engine_cache_enable": False,
    }
    return [(TENSORRT, options), cuda, CPU_PROVIDER]


def gpu_session(
    model: Path | str | bytes, provider: str, precision: Precision, threads: int = 0
) -> Any:  # noqa: ANN401 - onnxruntime ships no type information
    """A session whose first provider is ``provider``, or :class:`BackendError`."""
    notes = load_gpu_libraries()
    hint = f" (GPU libraries: {'; '.join(notes)})" if notes else ""
    try:
        loaded = session(model, threads, _provider_list(provider, precision))
    except BackendError as exc:
        if not hint:
            raise
        raise BackendError(f"{exc}{hint}") from exc
    used = list(loaded.get_providers())
    if not used or used[0] != provider:
        msg = (
            f"ONNX Runtime did not start {provider} (it would run on {used}); check the "
            f"driver and the CUDA/cuDNN/TensorRT libraries{hint}"
        )
        raise BackendError(msg)
    return loaded


@cache
def _probe(provider: str) -> str | None:
    """None when ``provider`` loads and runs a tiny model on device 0; else why not."""
    if provider not in available_providers():
        return f"{provider} is not in this ONNX Runtime build"
    if provider == TENSORRT:
        problem = tensorrt_problem(tensorrt_version())
        if problem is not None:
            return problem
    import numpy as np  # noqa: PLC0415

    from edgeforge.backends.conformance import RELU_ONNX  # noqa: PLC0415

    try:
        loaded = gpu_session(RELU_ONNX, provider, Precision.FP32)
        x = np.linspace(-1, 1, 2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
        (y,) = run_once(loaded, {"x": x}, "the probe model").values()
    except BackendError as exc:
        return str(exc)
    if not np.allclose(y, np.maximum(x, 0)):
        return f"{provider} computed a wrong result on the probe model"
    return None


def _recorded_precision(loaded: Any) -> Precision | None:  # noqa: ANN401
    value = loaded.get_modelmeta().custom_metadata_map.get(PRECISION_KEY)
    if value is None:
        return None
    try:
        return Precision(value)
    except ValueError as exc:
        msg = f"model records unknown precision {value!r}"
        raise BackendError(msg) from exc


def _copy_with_precision(source: Path, out: Path, precision: Precision) -> None:
    import onnx  # noqa: PLC0415

    model = onnx.load(str(source))
    props = {p.key: p.value for p in model.metadata_props}
    onnx.helper.set_model_props(model, {**props, PRECISION_KEY: precision.value})
    onnx.save(model, str(out))


class _GpuBackend:
    """What the CUDA and TensorRT adapters share."""

    name: str
    repeat_target: str
    provider: str
    quantized_formats: frozenset[str]
    converts_on_load: bool

    def version(self) -> str | None:
        """ONNX Runtime's version when its build has this provider; None otherwise."""
        return ort_version() if self.provider in available_providers() else None

    def devices(self) -> tuple[str, ...]:
        """``GPU`` (device 0) when the provider starts and runs a probe model there."""
        if self.version() is None:
            return ()
        return (DEVICE,) if _probe(self.provider) is None else ()

    def unavailable_reason(self) -> str | None:
        """Why no device is offered, for `edgeforge device check`; None if one is."""
        if self.version() is None:
            return f"{self.provider} is not in the installed ONNX Runtime"
        return _probe(self.provider)

    def precisions(self, device: str) -> frozenset[Precision]:
        """FP32 and FP16 (see the module docstring for how each adapter gets FP16)."""
        require_device(self, device)
        return frozenset({Precision.FP32, Precision.FP16})

    def inspect(self, model_path: Path) -> ModelIO:
        """Inputs and outputs as ONNX Runtime reads them (a CPU session, no GPU needed)."""
        loaded = session(model_path)
        return ModelIO(tensors(loaded.get_inputs()), tensors(loaded.get_outputs()))

    def compile(self, model_path: Path, device: str, precision: Precision, out_dir: Path) -> Path:
        """Each adapter compiles differently."""
        raise NotImplementedError

    def _run_precision(self, model_path: Path) -> Precision:
        raise NotImplementedError

    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Array]) -> dict[str, Array]:
        """One inference on the GPU at the precision the file was compiled for."""
        require_device(self, device)
        loaded = gpu_session(model_path, self.provider, self._run_precision(model_path))
        return run_once(loaded, feeds, Path(model_path).name)

    def check_repeat(self, report: Mapping[str, Any], device: str) -> None:
        """The repeat must have run on this provider, on device 0."""
        providers = report.get("providers")
        if not isinstance(providers, list) or not providers or providers[0] != self.provider:
            msg = f"used providers {providers}, expected {self.provider} first"
            raise BackendError(msg)
        if report.get("device_id") != DEVICE_ID:
            msg = f"ran on device {report.get('device_id')!r}, expected {DEVICE_ID}"
            raise BackendError(msg)


class OnnxRuntimeCudaBackend(_GpuBackend):
    """ONNX Runtime's CUDA provider: runs the file as stored."""

    name = "onnxruntime-cuda"
    repeat_target = "edgeforge.backends.onnxruntime_gpu:measure_repeat_cuda"
    provider = CUDA
    quantized_formats: frozenset[str] = frozenset()
    converts_on_load = False

    def compile(self, model_path: Path, device: str, precision: Precision, out_dir: Path) -> Path:
        """FP32: the file itself. FP16: the file if stored in FP16, else a converted copy."""
        wanted = require_device(self, device)
        numerics = file_numerics(model_path)
        check_precision(self, wanted, precision, numerics)
        target = Path(model_path)
        if precision is Precision.FP16 and numerics == Numerics():
            from edgeforge.quantize import convert_to_fp16  # noqa: PLC0415

            target = out_dir / f"{target.stem}.fp16.onnx"
            convert_to_fp16(Path(model_path), target, {PRECISION_KEY: Precision.FP16.value})
        gpu_session(target, self.provider, precision)  # fail now, not at run time
        return target

    def _run_precision(self, model_path: Path) -> Precision:
        # The CUDA provider runs the stored types whatever is asked; this only labels.
        weights = file_numerics(model_path).weights
        return Precision.FP16 if weights is Precision.FP16 else Precision.FP32


class OnnxRuntimeTensorRtBackend(_GpuBackend):
    """ONNX Runtime's TensorRT provider: builds an engine on load."""

    name = "onnxruntime-tensorrt"
    repeat_target = "edgeforge.backends.onnxruntime_gpu:measure_repeat_tensorrt"
    provider = TENSORRT
    quantized_formats = frozenset({"qdq"})
    converts_on_load = True

    def compile(self, model_path: Path, device: str, precision: Precision, out_dir: Path) -> Path:
        """Check TensorRT builds the file at ``precision``; FP16 copies record it."""
        wanted = require_device(self, device)
        check_precision(self, wanted, precision, file_numerics(model_path))
        target = Path(model_path)
        if precision is Precision.FP16 and file_numerics(target) == Numerics():
            target = out_dir / f"{Path(model_path).stem}.fp16.onnx"
            _copy_with_precision(Path(model_path), target, Precision.FP16)
        gpu_session(target, self.provider, precision)  # builds the engine: fail now
        return target

    def _run_precision(self, model_path: Path) -> Precision:
        numerics = file_numerics(model_path)
        if numerics.quantization is not None:
            return Precision.INT8
        loaded = session(model_path)
        return _recorded_precision(loaded) or numerics.weights


def _measure(payload: dict[str, Any], provider: str) -> dict[str, Any]:
    ort = _ort()
    precision = Precision(payload["precision"])
    start = time.perf_counter_ns()
    loaded = gpu_session(payload["model_path"], provider, precision, int(payload["threads"] or 0))
    load_ns = time.perf_counter_ns() - start
    return {
        "runtime_version": ort.__version__,
        "providers": list(loaded.get_providers()),
        "device_id": DEVICE_ID,
        "precision": precision.value,
        "load_ns": load_ns,
        **time_runs(loaded, payload),
    }


def measure_repeat_cuda(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: one repeat on the CUDA provider."""
    return _measure(payload, CUDA)


def measure_repeat_tensorrt(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: one repeat on the TensorRT provider (load includes the engine build)."""
    return _measure(payload, TENSORRT)


__all__ = [
    "CUDA",
    "DEVICE",
    "TENSORRT",
    "OnnxRuntimeCudaBackend",
    "OnnxRuntimeTensorRtBackend",
    "available_providers",
    "gpu_session",
    "load_gpu_libraries",
]
