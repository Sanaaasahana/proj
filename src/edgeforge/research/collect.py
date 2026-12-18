"""Collect a frozen protocol's measurements on one device (ADR 0039).

``edgeforge experiment collect P2-H1`` measures every configuration of the protocol that
this device's installed backends offer, and records each attempt against the protocol
and its file hash, so the analysis can prove which rules every number was taken under.

What the protocol fixes, the collector enforces:

* **The protocol file.** It must hash to the value pinned here; a superseded protocol is
  refused and the one replacing it is named.
* **Order.** Configurations run in a random order fixed by the protocol's seed, so
  slow drift (a warming laptop, a browser opened at lunch) spreads over every
  configuration instead of piling onto the last ones measured.
* **5 x 50, then 10 when noisy.** Each variant gets 5 repeats of 50 timed runs. When its
  per-repeat p50 has a coefficient of variation above 5%, it is measured again with 10
  repeats and that result is used; if that is still above 5% it is flagged noisy and
  kept. Nothing is dropped.
* **Conditions per repeat.** Every repeat records CPU load, the busiest other processes,
  the power source and free memory (:mod:`edgeforge.research.environment`).
* **Failures.** A failed attempt is stored with its error and tried once more. A
  variant that fails twice is reported, never counted as zero.
* **Memory.** Below the free-memory floor the collector waits, with backoff, instead of
  stopping; only after the longest wait does it stop, and a later run resumes.
* **Resuming.** Variants already settled for this protocol and device are skipped, so
  the same command continues where it stopped.
* **Same machine, same versions.** If this device's fingerprint or a backend's version
  differs from the attempts already stored, collection refuses to mix them: the
  protocol says that device's data is collected again.
"""

from __future__ import annotations

import enum
import random
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

import psutil

from edgeforge.backends import Backend
from edgeforge.benchmark.run import (
    BenchmarkCancelledError,
    BenchmarkFailedError,
    ModelMismatchError,
    Runner,
    UnsupportedManifestError,
    run_benchmark,
)
from edgeforge.contracts.agent import DeviceFingerprint
from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    Metric,
    MetricValue,
    Precision,
)
from edgeforge.contracts.research import hash_file
from edgeforge.profile import (
    GIB,
    Cell,
    ProfileModel,
    Variants,
    build_manifest,
    free_memory_bytes,
    runs_at,
)
from edgeforge.profile import Protocol as MeasureProtocol
from edgeforge.research.attempts import Attempt, AttemptRole, AttemptStatus
from edgeforge.research.configurations import Configuration, h1_configurations
from edgeforge.research.environment import EnvironmentProbe, RepeatEnvironment
from edgeforge.research.stats import coefficient_of_variation
from edgeforge.runner import Limits, RunOutcome, TaskSpec, run_task
from edgeforge.storage.base import ArtifactStore

if TYPE_CHECKING:
    from edgeforge.db.experiments import ExperimentStore
    from edgeforge.db.results import ResultStore

PROTOCOLS_DIR: Final = Path("docs") / "research" / "protocols"


class CollectionError(RuntimeError):
    """Collection cannot start, or must not continue, as asked."""


@dataclass(frozen=True)
class CollectionProtocol:
    """What a frozen protocol fixes for collection. The file is the authority; these
    values are the parts of it the collector carries out, checked by tests."""

    id: str
    file_name: str
    sha256: str
    models: tuple[str, ...]
    devices: tuple[str, ...]
    """Device names the protocol defines (its holdout names)."""
    order_seed: int
    warmup_runs: int = 10
    measured_runs: int = 50
    repeats: int = 5
    remeasure_repeats: int = 10
    max_cv: float = 0.05
    max_attempts: int = 2
    """Tries per measurement: a failed one is tried once more."""
    min_free_bytes: int = 3 * GIB
    first_wait_s: float = 30.0
    longest_pause_s: float = 600.0
    max_wait_s: float = 2 * 3600.0
    """Longest total wait for free memory before one variant; then collection stops."""


P2_H1: Final = CollectionProtocol(
    id="P2-H1",
    file_name="P2-H1-forgepredict.md",
    sha256="sha256:874eac7a972466b14c3aeed4af273cfbaa0119d7b0d0a158f1f309eb800d0ae8",
    models=("yolox-nano", "yolox-tiny", "yolox-s", "nanodet-plus-m-320", "nanodet-plus-m-416"),
    devices=("laptop-i5-1135g7", "raspberry-pi", "rtx5080-box"),
    order_seed=20261218,
)
PROTOCOLS: Final[Mapping[str, CollectionProtocol]] = {P2_H1.id: P2_H1}
SUPERSEDED: Final[Mapping[str, str]] = {"P1-H1": "P2-H1"}


def resolve_protocol(protocol_id: str) -> CollectionProtocol:
    """The protocol to collect; a superseded one is refused with its replacement named."""
    wanted = protocol_id.strip().upper()
    if wanted in SUPERSEDED:
        msg = (
            f"{wanted} is superseded by {SUPERSEDED[wanted]} and must not collect data; "
            f"run: edgeforge experiment collect {SUPERSEDED[wanted]}"
        )
        raise CollectionError(msg)
    found = PROTOCOLS.get(wanted)
    if found is None:
        known = ", ".join(sorted(PROTOCOLS)) or "none"
        msg = f"no collectable protocol {protocol_id!r} (known: {known})"
        raise CollectionError(msg)
    return found


def find_protocol_file(protocol: CollectionProtocol, start: Path) -> Path:
    """The protocol's file in the repository that contains ``start`` (or a parent)."""
    for folder in (start.resolve(), *start.resolve().parents):
        candidate = folder / PROTOCOLS_DIR / protocol.file_name
        if candidate.is_file():
            return candidate
    msg = (
        f"{PROTOCOLS_DIR / protocol.file_name} not found from {start}; run from the "
        "repository checkout or pass --protocol-file"
    )
    raise CollectionError(msg)


def verify_protocol_file(protocol: CollectionProtocol, path: Path) -> str:
    """The file's hash, or :class:`CollectionError` if it is not the frozen protocol."""
    try:
        digest = hash_file(path)
    except OSError as exc:
        msg = f"cannot read {path}: {exc}"
        raise CollectionError(msg) from exc
    if digest != protocol.sha256:
        msg = (
            f"{path} hashes to {digest}, but frozen {protocol.id} is {protocol.sha256}; "
            "a frozen protocol is never edited (check out the matching commit)"
        )
        raise CollectionError(msg)
    return digest


def label(configuration: Configuration) -> str:
    """``model backend/DEVICE precision threads``, for progress lines."""
    threads = "auto" if configuration.threads is None else f"{configuration.threads}t"
    return (
        f"{configuration.model} {configuration.backend}/{configuration.device} "
        f"{configuration.precision} {threads}"
    )


@dataclass(frozen=True)
class Planned:
    """A configuration this device will measure, with the adapter and device to use."""

    configuration: Configuration
    backend: Backend
    device: str
    model: ProfileModel

    @property
    def label(self) -> str:
        """Progress label."""
        return label(self.configuration)

    @property
    def precision(self) -> Precision:
        """The configuration's precision."""
        return Precision(self.configuration.precision)


@dataclass(frozen=True)
class NotOffered:
    """A configuration of the protocol this device does not measure, and why."""

    configuration: Configuration
    reason: str


def _device_for(backend: Backend, device_type: str) -> str | None:
    """The backend's device of ``device_type``: exact name, or its only numbered one."""
    devices = backend.devices()
    if device_type in devices:
        return device_type
    numbered = [d for d in devices if d.split(".")[0].split(":")[0] == device_type]
    return numbered[0] if len(numbered) == 1 else None


def plan_collection(
    protocol: CollectionProtocol,
    models: Mapping[str, ProfileModel],
    backends: Mapping[str, Backend],
) -> tuple[list[Planned], list[NotOffered]]:
    """Every protocol configuration this device can measure, in the protocol's order,
    and every one it cannot, with the reason."""
    missing = sorted(set(protocol.models) - set(models))
    if missing:
        msg = f"models of {protocol.id} not loaded: {', '.join(missing)}"
        raise CollectionError(msg)
    planned: list[Planned] = []
    skipped: list[NotOffered] = []
    for configuration in h1_configurations(protocol.models):
        backend = backends.get(configuration.backend)
        if backend is None or backend.version() is None:
            skipped.append(NotOffered(configuration, f"{configuration.backend} is not installed"))
            continue
        device = _device_for(backend, configuration.device)
        if device is None:
            shown = ", ".join(backend.devices()) or "none"
            reason = f"{backend.name} has no single {configuration.device} here (has: {shown})"
            skipped.append(NotOffered(configuration, reason))
            continue
        if not runs_at(backend, device, Precision(configuration.precision)):
            reason = f"{backend.name} on {device} does not run {configuration.precision}"
            skipped.append(NotOffered(configuration, reason))
            continue
        planned.append(Planned(configuration, backend, device, models[configuration.model]))
    planned.sort(key=lambda p: p.configuration.key)
    random.Random(protocol.order_seed).shuffle(planned)  # noqa: S311 - an order, not a secret
    return planned, skipped


def missing_calibration(planned: Sequence[Planned]) -> list[str]:
    """Models with INT8 configurations planned but no calibration set given."""
    return sorted(
        {
            p.model.name
            for p in planned
            if p.precision is Precision.INT8 and p.model.calibration_dir is None
        }
    )


class VariantStatus(enum.StrEnum):
    """How a variant ended in this run."""

    MEASURED = "measured"
    NOISY = "noisy"
    """Measured, still above the CV limit after re-measurement; kept and flagged."""
    SETTLED_BEFORE = "settled_before"
    FAILED = "failed"
    """Every allowed attempt failed; reported with its errors."""
    NOT_RUN = "not_run"


@dataclass(frozen=True)
class VariantOutcome:
    """What happened to one variant."""

    label: str
    configuration_key: str
    status: VariantStatus
    detail: str = ""

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "configuration": self.label,
            "configuration_key": self.configuration_key,
            "status": self.status.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class _Pending:
    """What a variant still needs, from the attempts stored so far."""

    settled: bool = False
    gave_up: bool = False
    initial_left: int = 0
    remeasure_of: uuid.UUID | None = None
    remeasure_left: int = 0
    errors: tuple[str, ...] = ()


def pending(attempts: Sequence[Attempt], max_attempts: int) -> _Pending:
    """What one variant still needs, given its stored attempts (any order)."""
    errors = tuple(a.error or "no error recorded" for a in attempts if a.error is not None)
    if any(a.used for a in attempts):
        return _Pending(settled=True, errors=errors)
    measured = [
        a for a in attempts if a.role is AttemptRole.INITIAL and a.status is AttemptStatus.MEASURED
    ]
    if measured:
        failed = sum(
            1
            for a in attempts
            if a.role is AttemptRole.REMEASURE and a.status is AttemptStatus.FAILED
        )
        return _Pending(
            remeasure_of=measured[-1].id,
            remeasure_left=max(max_attempts - failed, 0),
            errors=errors,
        )
    failed = sum(
        1 for a in attempts if a.role is AttemptRole.INITIAL and a.status is AttemptStatus.FAILED
    )
    if failed >= max_attempts:
        return _Pending(gave_up=True, errors=errors)
    return _Pending(initial_left=max_attempts - failed, errors=errors)


def check_consistency(
    protocol: CollectionProtocol,
    device_name: str,
    fingerprint_id: str,
    versions: Mapping[str, str | None],
    stored: Sequence[Attempt],
) -> None:
    """Refuse to mix machines or runtime versions within one device's data.

    ``stored`` is every attempt for the protocol (all devices); ``versions`` maps each
    backend name to its installed version (None if not installed).
    """
    if device_name not in protocol.devices:
        msg = f"{protocol.id} defines devices {', '.join(protocol.devices)}, not {device_name!r}"
        raise CollectionError(msg)
    for attempt in stored:
        if attempt.device_name != device_name:
            if attempt.fingerprint_id == fingerprint_id:
                msg = (
                    f"this machine already collected {protocol.id} as {attempt.device_name!r}; "
                    f"it cannot also be {device_name!r}"
                )
                raise CollectionError(msg)
            continue
        if attempt.fingerprint_id != fingerprint_id:
            msg = (
                f"{device_name}'s {protocol.id} data was collected on fingerprint "
                f"{attempt.fingerprint_id}, this machine is {fingerprint_id}. The protocol "
                "discards that device's data and collects it again: use a new database "
                "and keep the old one as the record"
            )
            raise CollectionError(msg)
        installed = versions.get(attempt.backend)
        if installed != attempt.runtime_version:
            now = "not installed" if installed is None else installed
            msg = (
                f"{device_name}'s {protocol.id} data used {attempt.backend} "
                f"{attempt.runtime_version}, it is now {now}. The protocol never mixes "
                f"versions: reinstall {attempt.runtime_version}, or collect this device "
                "again in a new database"
            )
            raise CollectionError(msg)


BenchmarkFn = Callable[[BenchmarkManifest, Path, Limits, Runner], BenchmarkResult]


def _default_benchmark(
    manifest: BenchmarkManifest, path: Path, limits: Limits, run: Runner
) -> BenchmarkResult:
    return run_benchmark(manifest, path, limits, run=run)


ATTEMPT_ERRORS: Final = (
    BenchmarkFailedError,
    BenchmarkCancelledError,
    ModelMismatchError,
    UnsupportedManifestError,
    RuntimeError,
    OSError,
    ValueError,
    TypeError,
    psutil.Error,
)
"""Errors that fail one attempt. Anything else is a bug and stops the collection
(which resumes after the fix) rather than using up a variant's attempts."""


class _AttemptError(Exception):
    def __init__(self, message: str, environment: tuple[RepeatEnvironment, ...]) -> None:
        super().__init__(message)
        self.environment = environment


class _MemoryWaitError(Exception):
    pass


@dataclass(frozen=True)
class _Measured:
    manifest: BenchmarkManifest
    path: Path
    result: BenchmarkResult
    environment: tuple[RepeatEnvironment, ...]
    p50_cv: float


@dataclass
class Collector:
    """Runs a protocol's planned variants on this machine and records every attempt."""

    protocol: CollectionProtocol
    protocol_hash: str
    device_name: str
    fingerprint: DeviceFingerprint
    device_id: uuid.UUID
    results: ResultStore
    experiments: ExperimentStore
    store: ArtifactStore
    variants: Variants
    limits: Limits = field(default_factory=lambda: Limits(timeout_s=600.0, memory_bytes=4 * GIB))
    benchmark: BenchmarkFn = _default_benchmark
    run_task: Runner = run_task
    probe: EnvironmentProbe = field(default_factory=EnvironmentProbe)
    free_memory: Callable[[], int] = free_memory_bytes
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    log: Callable[[str], None] = lambda _message: None

    def run(self, planned: Sequence[Planned]) -> Iterator[VariantOutcome]:
        """Measure ``planned`` in order, yielding each variant's outcome when known.

        When free memory stays below the floor past the longest wait, the rest are
        yielded as ``not_run`` and the run ends; running again resumes.
        """
        stored = self.experiments.attempts(self.protocol.id, self.device_name)
        by_key: dict[str, list[Attempt]] = {}
        for attempt in stored:
            by_key.setdefault(attempt.configuration_key, []).append(attempt)
        for index, item in enumerate(planned):
            state = pending(by_key.get(item.configuration.key, []), self.protocol.max_attempts)
            try:
                yield self._variant(item, state)
            except _MemoryWaitError as exc:
                for rest in planned[index:]:
                    yield VariantOutcome(
                        rest.label, rest.configuration.key, VariantStatus.NOT_RUN, str(exc)
                    )
                return

    def _variant(self, item: Planned, state: _Pending) -> VariantOutcome:
        key = item.configuration.key
        if state.settled:
            return VariantOutcome(item.label, key, VariantStatus.SETTLED_BEFORE, "recorded before")
        if state.gave_up:
            detail = "failed twice before: " + " | ".join(state.errors[-2:])
            return VariantOutcome(item.label, key, VariantStatus.FAILED, detail)
        errors = list(state.errors)
        remeasure_of = state.remeasure_of
        remeasure_left = state.remeasure_left
        if remeasure_of is None:
            first: _Measured | None = None
            for _ in range(state.initial_left):
                try:
                    first = self._measure(item, self.protocol.repeats)
                except _AttemptError as exc:
                    errors.append(str(exc))
                    self._record_failure(item, AttemptRole.INITIAL, exc)
                    continue
                break
            if first is None:
                detail = "failed twice: " + " | ".join(errors[-2:])
                return VariantOutcome(item.label, key, VariantStatus.FAILED, detail)
            noisy = first.p50_cv > self.protocol.max_cv
            record = self._record_measured(item, AttemptRole.INITIAL, first, used=not noisy)
            if not noisy:
                return VariantOutcome(item.label, key, VariantStatus.MEASURED, _summary(first))
            self.log(
                f"{item.label}: p50 CV {first.p50_cv:.1%} above "
                f"{self.protocol.max_cv:.0%}, measuring again with "
                f"{self.protocol.remeasure_repeats} repeats"
            )
            remeasure_of = record
            remeasure_left = self.protocol.max_attempts
        for _ in range(remeasure_left):
            try:
                again = self._measure(item, self.protocol.remeasure_repeats)
            except _AttemptError as exc:
                errors.append(str(exc))
                self._record_failure(item, AttemptRole.REMEASURE, exc)
                continue
            noisy = again.p50_cv > self.protocol.max_cv
            self._record_measured(item, AttemptRole.REMEASURE, again, used=True)
            status = VariantStatus.NOISY if noisy else VariantStatus.MEASURED
            detail = _summary(again) + (" (flagged noisy)" if noisy else " (re-measured)")
            return VariantOutcome(item.label, key, status, detail)
        self.experiments.mark_used(remeasure_of)
        detail = (
            "re-measurement failed twice, the noisy 5-repeat result is used and flagged: "
            + " | ".join(errors[-2:])
        )
        return VariantOutcome(item.label, key, VariantStatus.NOISY, detail)

    def _wait_for_memory(self) -> None:
        floor = self.protocol.min_free_bytes
        waited = 0.0
        pause = self.protocol.first_wait_s
        while True:
            free = self.free_memory()
            if free >= floor:
                return
            if waited >= self.protocol.max_wait_s:
                msg = (
                    f"stopped: free memory stayed below {floor / GIB:.1f} GiB for "
                    f"{waited / 60:.0f} min ({free / GIB:.1f} GiB free); run again to resume"
                )
                raise _MemoryWaitError(msg)
            step = min(pause, self.protocol.max_wait_s - waited)
            self.log(
                f"waiting {step:.0f} s: {free / GIB:.1f} GiB free, "
                f"below the {floor / GIB:.1f} GiB floor"
            )
            self.sleep(step)
            waited += step
            pause = min(pause * 2, self.protocol.longest_pause_s)

    def _measure(self, item: Planned, repeats: int) -> _Measured:
        self._wait_for_memory()
        cell = Cell(item.model, item.backend, item.device, item.precision)
        try:
            chosen = self.variants.file_for(cell)
        except Exception as exc:  # quantization can fail in many ways; each is an attempt
            msg = f"making the {item.precision.value} model: {exc}"
            raise _AttemptError(msg, ()) from exc
        if isinstance(chosen, str):
            raise _AttemptError(chosen, ())
        measure = MeasureProtocol(
            warmup_runs=self.protocol.warmup_runs,
            measured_runs=self.protocol.measured_runs,
            repeats=repeats,
            threads=item.configuration.threads,
        )
        manifest = build_manifest(cell, chosen, self.fingerprint, measure, self.clock())
        environment: list[RepeatEnvironment] = []
        try:
            result = self.benchmark(manifest, chosen, self.limits, self._observed(environment))
            p50 = result.metrics.get(Metric.LATENCY_MS_P50)
            if not isinstance(p50, MetricValue) or p50.repeat_values is None:
                msg = "the result has no per-repeat p50 latency"
                raise RuntimeError(msg)
            cv = coefficient_of_variation(list(p50.repeat_values))
        except ATTEMPT_ERRORS as exc:
            raise _AttemptError(f"{type(exc).__name__}: {exc}", tuple(environment)) from exc
        if len(environment) != repeats:
            msg = f"observed {len(environment)} repeats' conditions, expected {repeats}"
            raise _AttemptError(msg, tuple(environment))
        return _Measured(manifest, chosen, result, tuple(environment), cv)

    def _observed(self, sink: list[RepeatEnvironment]) -> Runner:
        def run(spec: TaskSpec, limits: Limits) -> RunOutcome:
            snapshot = self.probe.start()
            try:
                return self.run_task(spec, limits)
            finally:
                sink.append(self.probe.finish(snapshot))

        return run

    def _attempt(
        self,
        item: Planned,
        role: AttemptRole,
        status: AttemptStatus,
        environment: tuple[RepeatEnvironment, ...],
        *,
        result_id: uuid.UUID | None = None,
        used: bool = False,
        p50_cv: float | None = None,
        error: str | None = None,
    ) -> Attempt:
        version = item.backend.version()
        return Attempt(
            protocol=self.protocol.id,
            protocol_hash=self.protocol_hash,
            device_name=self.device_name,
            device_id=self.device_id,
            fingerprint_id=self.fingerprint.fingerprint_id,
            configuration_key=item.configuration.key,
            model=item.configuration.model,
            backend=item.backend.name,
            runtime_version=version if version is not None else "not installed",
            role=role,
            status=status,
            result_id=result_id,
            used=used,
            noisy=p50_cv is not None and p50_cv > self.protocol.max_cv,
            p50_cv=p50_cv,
            environment=environment,
            error=error,
        )

    def _record_failure(self, item: Planned, role: AttemptRole, exc: _AttemptError) -> None:
        self.log(f"{item.label}: attempt failed: {exc}")
        self.experiments.add(
            self._attempt(item, role, AttemptStatus.FAILED, exc.environment, error=str(exc))
        )

    def _record_measured(
        self, item: Planned, role: AttemptRole, measured: _Measured, *, used: bool
    ) -> uuid.UUID:
        stored = self.store.put_file(measured.path)
        result_id = self.results.add(
            measured.manifest, measured.result, stored, device_id=self.device_id
        )
        return self.experiments.add(
            self._attempt(
                item,
                role,
                AttemptStatus.MEASURED,
                measured.environment,
                result_id=result_id,
                used=used,
                p50_cv=measured.p50_cv,
            )
        )


def _summary(measured: _Measured) -> str:
    p50 = measured.result.metrics.get(Metric.LATENCY_MS_P50)
    value = f"p50 {p50.value:.2f} ms, " if isinstance(p50, MetricValue) else ""
    load = max((e.background_cpu for e in measured.environment), default=0.0)
    return f"{value}CV {measured.p50_cv:.1%}, background CPU up to {load:.0%}"
