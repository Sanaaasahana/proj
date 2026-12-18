"""Profile a device: run a model x backend x precision grid and store every result (ADR 0036).

Each cell of the grid is one benchmark manifest (schema v2) run by
:func:`edgeforge.benchmark.run.run_benchmark`, so every repeat runs in a fresh child
process under the job runner's limits. A measured result is stored with its manifest
in the job database, and the exact model file it ran in the artifact store. These
records are the training data of the latency and memory predictor (ForgePredict, H1).

What a cell runs:

* FP32: the model file as given.
* FP16: the same file on a backend that converts when it loads (OpenVINO, TensorRT);
  otherwise an FP16 copy made once with :func:`edgeforge.quantize.convert_to_fp16`.
* INT8: a QDQ copy made once with :func:`edgeforge.quantize.quantize_model`, which needs
  a calibration set made for that model; without one the cell is skipped and says so.

Cells a backend cannot run on a device are left out of the grid, never stored as zero.
A cell whose conditions already have a measured record is skipped unless asked to
measure again, so an interrupted profile resumes where it stopped. Before every cell
the free memory is checked; below the floor the profile stops instead of risking the
machine.
"""

from __future__ import annotations

import enum
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

import psutil

from edgeforge import __version__
from edgeforge.backends import Backend, UnsupportedError
from edgeforge.benchmark.run import (
    BenchmarkCancelledError,
    BenchmarkFailedError,
    ModelMismatchError,
    UnsupportedManifestError,
    run_benchmark,
)
from edgeforge.contracts.agent import DeviceFingerprint
from edgeforge.contracts.benchmark import (
    MIN_RUNS_FOR_P99,
    P99_METRICS,
    BenchmarkManifest,
    BenchmarkResult,
    DeviceInfo,
    Metric,
    Precision,
)
from edgeforge.contracts.research import hash_file
from edgeforge.contracts.zoo import ImageInput
from edgeforge.runner import Limits
from edgeforge.storage.base import ArtifactStore

if TYPE_CHECKING:
    from edgeforge.db.results import ResultStore  # the database loads only when used

GIB: Final = 1024**3
DEFAULT_METRICS: Final = (
    Metric.LATENCY_MS_P50,
    Metric.LATENCY_MS_P95,
    Metric.LATENCY_MS_P99,
    Metric.THROUGHPUT_FPS,
    Metric.PEAK_RSS_MB,
    Metric.LOAD_TIME_MS,
    Metric.PEAK_ACCELERATOR_MEMORY_MB,
)
"""Every metric a profile records. Accelerator memory is stored as not measured where
the backend cannot report it, so a missing value is explicit. p99 is left out when a
repeat has fewer than 100 timed runs (the manifest contract refuses it then)."""
DEFAULT_MIN_FREE_BYTES: Final = 3 * GIB


class ProfileError(RuntimeError):
    """The profile cannot start (bad model, no device, nothing to run)."""


@dataclass(frozen=True)
class ProfileModel:
    """A model to profile: a name, its FP32 ONNX file and fixed input shapes."""

    name: str
    path: Path
    input_shapes: dict[str, tuple[int, ...]]
    family: str | None = None
    image_input: ImageInput | None = None
    """Preprocessing the model expects; INT8 calibration sets must match it."""
    calibration_dir: Path | None = None
    """Calibration set for INT8 (``edgeforge data calibration``); None skips INT8."""


@dataclass(frozen=True)
class Protocol:
    """How each cell is measured."""

    warmup_runs: int = 10
    measured_runs: int = 50
    repeats: int = 5
    threads: int | None = None
    seed: int = 0
    metrics: tuple[Metric, ...] = DEFAULT_METRICS


@dataclass(frozen=True)
class Cell:
    """One point of the grid."""

    model: ProfileModel
    backend: Backend
    device: str
    precision: Precision

    @property
    def label(self) -> str:
        """``model backend/device precision``, for progress lines."""
        return f"{self.model.name} {self.backend.name}/{self.device} {self.precision.value}"


class CellStatus(enum.StrEnum):
    """How a cell ended."""

    MEASURED = "measured"
    ALREADY_RECORDED = "already_recorded"
    SKIPPED = "skipped"
    FAILED = "failed"
    NOT_RUN = "not_run"


@dataclass(frozen=True)
class CellOutcome:
    """What happened to one cell."""

    label: str
    status: CellStatus
    detail: str = ""
    manifest_hash: str | None = None
    record_id: uuid.UUID | None = None

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "cell": self.label,
            "status": self.status.value,
            "detail": self.detail,
            "manifest_hash": self.manifest_hash,
            "record_id": None if self.record_id is None else str(self.record_id),
        }


@dataclass
class ProfileReport:
    """Every cell's outcome, in grid order."""

    outcomes: list[CellOutcome] = field(default_factory=list)

    def count(self, status: CellStatus) -> int:
        """How many cells ended with ``status``."""
        return sum(1 for o in self.outcomes if o.status is status)

    @property
    def ok(self) -> bool:
        """No cell failed and none was left unrun."""
        return self.count(CellStatus.FAILED) == 0 and self.count(CellStatus.NOT_RUN) == 0


def device_info(fingerprint: DeviceFingerprint, device: str) -> DeviceInfo:
    """The manifest's description of the machine, for a run on ``device``."""
    accelerator = None
    if device.upper() != "CPU":
        kinds = {"GPU": "gpu", "NPU": "npu"}
        wanted = kinds.get(device.upper().split(".")[0].split(":")[0])
        named = [a for a in fingerprint.accelerators if a.kind == wanted]
        accelerator = f"{named[0].vendor} {named[0].model}" if named else device
    return DeviceInfo(
        fingerprint_id=fingerprint.fingerprint_id,
        os=f"{fingerprint.os.name} {fingerprint.os.version}",
        cpu=fingerprint.cpu.model,
        ram_gb=fingerprint.ram_bytes / GIB,
        accelerator=accelerator,
    )


def runs_at(backend: Backend, device: str, precision: Precision) -> bool:
    """Whether ``backend`` can run some file at ``precision`` on ``device``."""
    try:
        listed = backend.precisions(device)
    except UnsupportedError:
        return False
    return precision in listed or (precision is Precision.INT8 and bool(backend.quantized_formats))


def plan_grid(
    models: Sequence[ProfileModel],
    backends: Sequence[Backend],
    precisions: Sequence[Precision],
    devices: Iterable[str] | None = None,
) -> list[Cell]:
    """Every runnable (model, backend, device, precision), in a stable order.

    ``devices`` limits the devices (names as the backends report them, e.g. CPU, GPU);
    None means every device each backend offers.
    """
    wanted = None if devices is None else {d.upper() for d in devices}
    cells: list[Cell] = []
    for model in models:
        for backend in backends:
            if backend.version() is None:
                continue
            for device in backend.devices():
                if wanted is not None and device.upper() not in wanted:
                    continue
                cells.extend(
                    Cell(model, backend, device, precision)
                    for precision in precisions
                    if runs_at(backend, device, precision)
                )
    return cells


def measured_metrics(protocol: Protocol) -> list[Metric]:
    """The protocol's metrics, without p99 when there are too few runs per repeat for it."""
    if protocol.measured_runs >= MIN_RUNS_FOR_P99:
        return list(protocol.metrics)
    return [m for m in protocol.metrics if m not in P99_METRICS]


def build_manifest(
    cell: Cell,
    model_file: Path,
    fingerprint: DeviceFingerprint,
    protocol: Protocol,
    started_at: datetime,
) -> BenchmarkManifest:
    """The v2 manifest for one cell run on ``model_file``."""
    version = cell.backend.version()
    if version is None:
        msg = f"{cell.backend.name} is not installed"
        raise ProfileError(msg)
    return BenchmarkManifest.model_validate(
        {
            "schema_version": 2,
            "device": device_info(fingerprint, cell.device).model_dump(mode="json"),
            "runtime": {
                "backend": cell.backend.name,
                "version": version,
                "device": cell.device,
                "threads": protocol.threads,
            },
            "model": {
                "artifact": hash_file(model_file),
                "precision": cell.precision.value,
                "input_shapes": {k: list(v) for k, v in cell.model.input_shapes.items()},
            },
            "protocol": {
                "warmup_runs": protocol.warmup_runs,
                "measured_runs": protocol.measured_runs,
                "repeats": protocol.repeats,
                "input": {"kind": "random", "seed": protocol.seed},
            },
            "measured": [m.value for m in measured_metrics(protocol)],
            "provenance": {"edgeforge_version": __version__, "started_at": started_at.isoformat()},
        }
    )


class Variants:
    """FP16 and INT8 copies of each model, made once and kept in ``work_dir``.

    An existing copy is reused only when its quantization record names the same source
    file (by hash); anything else is an error rather than a silent overwrite.
    """

    def __init__(self, work_dir: Path, *, reduce_range: bool = False) -> None:
        self.work_dir = work_dir
        self.reduce_range = reduce_range

    def file_for(self, cell: Cell) -> Path | str:
        """The file to run, or why the cell cannot run (a string)."""
        precision = cell.precision
        model = cell.model
        if precision is Precision.FP32:
            return model.path
        if precision is Precision.FP16 and cell.backend.converts_on_load:
            return model.path
        if precision is Precision.INT8 and model.calibration_dir is None:
            return "INT8 needs a calibration set for this model (--calibration MODEL=DIR)"
        return self.variant(model, precision)

    def path_for(self, model: ProfileModel, precision: Precision) -> Path:
        """Where the FP16 or INT8 copy of ``model`` is (or will be) kept."""
        source_hash = hash_file(model.path)
        return self.work_dir / f"{model.name}-{source_hash[7:19]}-{precision.value}.onnx"

    def variant(self, model: ProfileModel, precision: Precision) -> Path:
        """The FP16 or INT8 copy of ``model``, made now unless a matching one exists."""
        from edgeforge.contracts.io import load_file  # noqa: PLC0415
        from edgeforge.contracts.quantization import QuantizationRecord  # noqa: PLC0415
        from edgeforge.quantize import quantize_model, record_path  # noqa: PLC0415

        if precision is Precision.FP32:
            msg = "FP32 is the model file itself, not a copy"
            raise ValueError(msg)
        if precision is Precision.INT8 and model.calibration_dir is None:
            msg = f"INT8 needs a calibration set for {model.name}"
            raise ProfileError(msg)
        source_hash = hash_file(model.path)
        out = self.path_for(model, precision)
        record_file = record_path(out)
        if out.exists() or record_file.exists():
            record = load_file(QuantizationRecord, record_file)
            if record.source_sha256 != source_hash or record.output_sha256 != hash_file(out):
                msg = f"{out} does not match its record or source; remove it to remake it"
                raise ProfileError(msg)
            return out
        quantize_model(
            model.path,
            out,
            precision,
            calibration_dir=model.calibration_dir if precision is Precision.INT8 else None,
            image_input=model.image_input if precision is Precision.INT8 else None,
            reduce_range=self.reduce_range,
        )
        return out


BenchmarkFn = Callable[[BenchmarkManifest, Path, Limits], BenchmarkResult]


def _default_benchmark(manifest: BenchmarkManifest, path: Path, limits: Limits) -> BenchmarkResult:
    return run_benchmark(manifest, path, limits)


def free_memory_bytes() -> int:
    """Memory available to new processes without swapping."""
    return int(psutil.virtual_memory().available)


@dataclass
class Profiler:
    """Runs a grid on this machine and records what it measured."""

    fingerprint: DeviceFingerprint
    device_id: uuid.UUID
    results: ResultStore
    store: ArtifactStore
    variants: Variants
    protocol: Protocol = field(default_factory=Protocol)
    limits: Limits = field(default_factory=lambda: Limits(timeout_s=600.0, memory_bytes=4 * GIB))
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES
    again: bool = False
    benchmark: BenchmarkFn = _default_benchmark
    free_memory: Callable[[], int] = free_memory_bytes
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def run(self, cells: Sequence[Cell]) -> Iterator[CellOutcome]:
        """Run ``cells`` in order, yielding each outcome as soon as it is known.

        Stops (the rest become ``not_run``) when free memory falls below the floor.
        """
        for index, cell in enumerate(cells):
            free = self.free_memory()
            if free < self.min_free_bytes:
                reason = (
                    f"stopped: {free / GIB:.1f} GiB free, below the "
                    f"{self.min_free_bytes / GIB:.1f} GiB floor"
                )
                for rest in cells[index:]:
                    yield CellOutcome(rest.label, CellStatus.NOT_RUN, reason)
                return
            yield self._run_cell(cell)

    def _run_cell(self, cell: Cell) -> CellOutcome:
        try:
            chosen = self.variants.file_for(cell)
        except Exception as exc:
            return CellOutcome(cell.label, CellStatus.FAILED, f"making the model: {exc}")
        if isinstance(chosen, str):
            return CellOutcome(cell.label, CellStatus.SKIPPED, chosen)
        manifest = build_manifest(cell, chosen, self.fingerprint, self.protocol, self.clock())
        conditions = manifest.conditions_hash()
        if not self.again and conditions in self.results.recorded([conditions]):
            return CellOutcome(
                cell.label,
                CellStatus.ALREADY_RECORDED,
                "same conditions measured before",
                conditions,
            )
        try:
            result = self.benchmark(manifest, chosen, self.limits)
        except UnsupportedManifestError as exc:
            return CellOutcome(cell.label, CellStatus.SKIPPED, str(exc), conditions)
        except (
            BenchmarkFailedError,
            BenchmarkCancelledError,
            ModelMismatchError,
            RuntimeError,
            OSError,
            ValueError,
            TypeError,
        ) as exc:
            return CellOutcome(cell.label, CellStatus.FAILED, str(exc), conditions)
        stored = self.store.put_file(chosen)
        record_id = self.results.add(manifest, result, stored, device_id=self.device_id)
        return CellOutcome(cell.label, CellStatus.MEASURED, _summary(result), conditions, record_id)


def _summary(result: BenchmarkResult) -> str:
    from edgeforge.contracts.benchmark import MetricValue  # noqa: PLC0415

    parts = []
    for metric, label, unit in (
        (Metric.LATENCY_MS_P50, "p50", "ms"),
        (Metric.THROUGHPUT_FPS, "", "fps"),
        (Metric.PEAK_RSS_MB, "peak", "MiB"),
    ):
        value = result.metrics.get(metric)
        if isinstance(value, MetricValue):
            parts.append(f"{label} {value.value:.1f} {unit}".strip())
    return ", ".join(parts)


def zoo_model(model_id: str, cache_dir: Path, calibration_dir: Path | None = None) -> ProfileModel:
    """A curated model, fetched (or found in the cache) and checked against its hash."""
    from edgeforge.zoo import DownloadError, IntegrityError, fetch_model, load_registry  # noqa: PLC0415

    registry = load_registry()
    entry = registry.model(model_id)
    if entry is None:
        known = ", ".join(m.id for m in registry.models)
        msg = f"unknown model {model_id!r}; known: {known}"
        raise ProfileError(msg)
    try:
        path = fetch_model(entry, cache_dir)
    except (DownloadError, IntegrityError) as exc:
        raise ProfileError(str(exc)) from exc
    shapes = {}
    for tensor in entry.inputs:
        if not all(isinstance(d, int) for d in tensor.shape):
            msg = f"{model_id} input {tensor.name} has dynamic dimensions {list(tensor.shape)}"
            raise ProfileError(msg)
        shapes[tensor.name] = tuple(int(d) for d in tensor.shape)
    return ProfileModel(
        name=entry.id,
        path=path,
        input_shapes=shapes,
        family=entry.family,
        image_input=entry.image_input,
        calibration_dir=calibration_dir,
    )


def file_model(path: Path, calibration_dir: Path | None = None) -> ProfileModel:
    """Your own ONNX file, inspected in a child process; every input must be fixed-size.

    INT8 for such a model is skipped: its preprocessing is not known, so no calibration
    set can be checked against it.
    """
    from edgeforge.modelio.inspect import InspectionError, inspect_model  # noqa: PLC0415

    if calibration_dir is not None:
        msg = f"{path.name}: INT8 calibration is only supported for curated models"
        raise ProfileError(msg)
    try:
        summary = inspect_model(path)
    except InspectionError as exc:
        raise ProfileError(str(exc)) from exc
    shapes = {}
    for tensor in summary.inputs:
        if not all(isinstance(d, int) and d > 0 for d in tensor.shape):
            msg = (
                f"{path.name} input {tensor.name} has shape {list(tensor.shape)}; "
                "profiling needs fixed input sizes"
            )
            raise ProfileError(msg)
        shapes[tensor.name] = tuple(int(d) for d in tensor.shape if isinstance(d, int))
    return ProfileModel(name=path.stem, path=path, input_shapes=shapes)
