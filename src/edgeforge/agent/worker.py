"""Agent v0: register, heartbeat, take benchmark jobs, run them, report.

One :class:`Agent` runs one job at a time:

1. On start it discovers the device (:mod:`edgeforge.agent.fingerprint`), lists the
   backends it can run, and registers.
2. A background thread sends a heartbeat every interval the control plane asks for,
   busy or idle, listing the running job.
3. The main loop long-polls for a job, downloads and verifies its artifacts into a
   local cache, runs the benchmark (:func:`edgeforge.benchmark.run.run_benchmark`)
   while another thread renews the lease, and reports a measured result or a
   structured failure. Reports are retried until delivered or refused for good.

Every failure maps to a :class:`~edgeforge.contracts.agent.FailureCode`; whether it is
retryable says whether running the same job again could succeed.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from edgeforge import __version__
from edgeforge.agent.control import (
    ControlPlane,
    ControlPlaneError,
    LeaseLostError,
    ReportRejectedError,
)
from edgeforge.agent.fingerprint import discover
from edgeforge.agent.identity import load_or_create_machine_id
from edgeforge.backends import installed_backends
from edgeforge.benchmark.background import BackgroundLoadError
from edgeforge.benchmark.run import (
    BenchmarkCancelledError,
    BenchmarkFailedError,
    ModelMismatchError,
    UnsupportedManifestError,
    run_benchmark,
)
from edgeforge.contracts.agent import (
    NEVER_RETRYABLE,
    AgentHeartbeat,
    AgentRegistration,
    ArtifactRef,
    Capability,
    FailureCode,
    JobAssignment,
    JobFailed,
    JobReport,
    JobSucceeded,
    LeaseRenewal,
    RegistrationAccepted,
    RunningJob,
)
from edgeforge.contracts.benchmark import BenchmarkResult
from edgeforge.contracts.research import hash_file
from edgeforge.runner import Limits, RunStatus

log = logging.getLogger(__name__)

REPORT_ATTEMPTS: Final = 5
RETRY_BASE_S: Final = 1.0
HEARTBEAT_RETRY_S = 5.0
"""Wait before the next heartbeat after a failed one."""
MAX_ERROR_DETAIL: Final = 4000

_RUN_FAILURES: Final = {
    RunStatus.TIMED_OUT: (FailureCode.TIMEOUT, True),
    RunStatus.MEMORY_EXCEEDED: (FailureCode.MEMORY_LIMIT, False),
    RunStatus.CRASHED: (FailureCode.CRASHED, True),
    RunStatus.FAILED: (FailureCode.TASK_ERROR, False),
    RunStatus.LAUNCH_FAILED: (FailureCode.AGENT_ERROR, True),
}
"""Runner outcome to failure code and retryability. A memory-limit kill or a task
error would happen again with the same model and limits; a timeout or crash may not."""


def local_capabilities() -> tuple[Capability, ...]:
    """Every installed backend and device pair this machine can run now."""
    capabilities: list[Capability] = []
    for backend in installed_backends():
        version = backend.version()
        if version is None:  # uninstalled since the registry was read
            continue
        capabilities.extend(
            Capability(backend=backend.name, device=device, version=version)
            for device in backend.devices()
        )
    return tuple(capabilities)


class DownloadError(RuntimeError):
    """An artifact could not be fetched, or did not match its hash or size."""


class _JobFailedError(Exception):
    """Why a job produced no result, in the terms of the job report."""

    def __init__(self, code: FailureCode, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable

    def report(self, duration_s: float, *, cancelled: bool) -> JobFailed:
        code, message, retryable = self.code, self.message, self.retryable
        if cancelled:
            code, message, retryable = FailureCode.CANCELLED, "job was cancelled", False
        return JobFailed(
            outcome="failed",
            failure=code,
            message=(message or code.value)[:MAX_ERROR_DETAIL],
            retryable=retryable and code not in NEVER_RETRYABLE,
            duration_s=duration_s,
        )


_SIMPLE_FAILURES: Final[tuple[tuple[type[Exception], FailureCode, bool], ...]] = (
    (DownloadError, FailureCode.DOWNLOAD_FAILED, True),
    (UnsupportedManifestError, FailureCode.UNSUPPORTED, False),
    (ModelMismatchError, FailureCode.CHECKSUM_MISMATCH, True),
    (BackgroundLoadError, FailureCode.AGENT_ERROR, True),
)


def _classify(exc: Exception, running: _Running) -> _JobFailedError:
    """Map an exception from running a job to a failure code and retryability."""
    if isinstance(exc, _JobFailedError):
        return exc
    if isinstance(exc, BenchmarkCancelledError):
        if running.cancelled:
            return _JobFailedError(FailureCode.CANCELLED, str(exc), retryable=False)
        reason = "lease lost" if running.lease_lost else "agent stopping"
        return _JobFailedError(FailureCode.AGENT_ERROR, f"{reason}: {exc}", retryable=True)
    if isinstance(exc, BenchmarkFailedError):
        code, retryable = _RUN_FAILURES[exc.outcome.status]
        return _JobFailedError(code, str(exc), retryable=retryable)
    for kind, code, retryable in _SIMPLE_FAILURES:
        if isinstance(exc, kind):
            return _JobFailedError(code, str(exc), retryable=retryable)
    log.error("unexpected error while running a job", exc_info=exc)
    return _JobFailedError(FailureCode.AGENT_ERROR, f"{type(exc).__name__}: {exc}", retryable=True)


@dataclass
class _Running:
    assignment: JobAssignment
    stop: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    lease_lost: bool = False


class Agent:
    """A device agent bound to one control plane."""

    def __init__(
        self,
        control: ControlPlane,
        home: Path,
        *,
        capabilities: tuple[Capability, ...] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.control = control
        self.home = home
        self.cache = home / "artifacts"
        self._capabilities = capabilities
        self._clock = clock
        self._sleep = sleep
        self._running: _Running | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self.registration: AgentRegistration | None = None
        self.accepted: RegistrationAccepted | None = None

    # -- lifecycle ------------------------------------------------------------------

    def register(self) -> RegistrationAccepted:
        """Discover the device and register it."""
        capabilities = (
            self._capabilities if self._capabilities is not None else local_capabilities()
        )
        if not capabilities:
            msg = (
                "no runnable backend found; "
                "install 'edgeforge[onnxruntime]' or 'edgeforge[openvino]'"
            )
            raise RuntimeError(msg)
        machine_id = load_or_create_machine_id(self.home)
        found = discover(machine_id)
        for warning in found.warnings:
            log.warning("discovery: %s", warning)
        self.registration = AgentRegistration(
            schema_version=1,
            agent_version=__version__,
            fingerprint=found.fingerprint,
            capabilities=capabilities,
        )
        self.accepted = self.control.register(self.registration)
        log.info(
            "registered device %s as agent %s", self.accepted.device_id, self.accepted.agent_id
        )
        return self.accepted

    def start_heartbeats(self) -> None:
        """Send heartbeats on a daemon thread until :meth:`stop`."""
        # Under the lock, and started before it is published, so a concurrent stop()
        # never sees a thread it cannot join (or misses one that is about to run).
        with self._lock:
            if self._heartbeat_thread is not None or self._stop.is_set():
                return
            thread = threading.Thread(
                target=self._heartbeat_loop, name="agent-heartbeat", daemon=True
            )
            thread.start()
            self._heartbeat_thread = thread

    def stop(self) -> None:
        """Stop the loops; a running job stops before its next repeat."""
        self._stop.set()
        with self._lock:
            if self._running is not None:
                self._running.stop.set()
            thread, self._heartbeat_thread = self._heartbeat_thread, None
        # stop() can run on two threads at once (the caller and run()'s finally); only
        # the one that took the thread joins it.
        if thread is not None:
            thread.join()

    def run(self, *, once: bool = False) -> None:
        """Register, then take jobs until :meth:`stop` (or after one job with ``once``)."""
        if self.accepted is None:
            self.register()
        self.start_heartbeats()
        try:
            while not self._stop.is_set():
                handled = self.run_one()
                if once and handled:
                    return
        finally:
            self.stop()

    def run_one(self) -> bool:
        """Poll once; run and report a job if one comes. Returns True if one did."""
        accepted, registration = self._registered()
        try:
            assignment = self.control.next_job(accepted, registration)
        except ControlPlaneError as exc:
            log.warning("polling for jobs failed: %s", exc)
            self._sleep(RETRY_BASE_S)
            return False
        if assignment is None:
            return False
        report = self.execute(assignment)
        self.deliver(report)
        return True

    # -- one job --------------------------------------------------------------------

    def execute(self, assignment: JobAssignment) -> JobReport:
        """Run one assignment and build its report; never raises for job problems."""
        accepted, registration = self._registered()
        running = _Running(assignment)
        with self._lock:
            self._running = running
        renewer = threading.Thread(
            target=self._renew_loop, args=(running, accepted), name="agent-lease", daemon=True
        )
        started = time.monotonic()
        renewer.start()
        body: JobSucceeded | JobFailed
        try:
            result = self._run(assignment, registration, running)
        except _JobFailedError as failure:
            body = failure.report(time.monotonic() - started, cancelled=running.cancelled)
        else:
            body = JobSucceeded(
                outcome="succeeded", result=result, duration_s=time.monotonic() - started
            )
        finally:
            running.stop.set()
            renewer.join()
            with self._lock:
                self._running = None
        return JobReport(
            schema_version=2, job_id=assignment.job_id, attempt=assignment.attempt, report=body
        )

    def _run(
        self, assignment: JobAssignment, registration: AgentRegistration, running: _Running
    ) -> BenchmarkResult:
        """The measured result; raises :class:`_JobFailedError` for anything else."""
        runtime = assignment.manifest.runtime
        if not any(
            c.backend == runtime.backend and c.device.lower() == runtime.device.lower()
            for c in registration.capabilities
        ):
            msg = f"this agent cannot run {runtime.backend} on {runtime.device}"
            raise _JobFailedError(FailureCode.UNSUPPORTED, msg, retryable=False)
        try:
            paths = {ref.digest: self._artifact(ref) for ref in assignment.artifacts}
            limits = Limits(
                timeout_s=assignment.limits.timeout_s,
                memory_bytes=assignment.limits.memory_bytes,
            )
            return run_benchmark(
                assignment.manifest,
                paths[assignment.manifest.model.artifact],
                limits,
                should_stop=running.stop.is_set,
            )
        except Exception as exc:  # the agent must report, not die, on any job problem
            raise _classify(exc, running) from exc

    def _artifact(self, ref: ArtifactRef) -> Path:
        """A verified local copy of ``ref`` from the cache, fetching it if needed."""
        path = self.cache / ref.digest.removeprefix("sha256:")
        if (
            path.is_file()
            and path.stat().st_size == ref.size_bytes
            and hash_file(path) == ref.digest
        ):
            return path
        self.cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".download")
        try:
            self.control.fetch_artifact(ref, partial)
            size = partial.stat().st_size
            if size != ref.size_bytes:
                msg = f"artifact {ref.digest} is {size} bytes, expected {ref.size_bytes}"
                raise DownloadError(msg)
            actual = hash_file(partial)
            if actual != ref.digest:
                msg = f"artifact {ref.digest} arrived with hash {actual}"
                raise DownloadError(msg)
            partial.replace(path)
        except DownloadError:
            raise
        except Exception as exc:
            msg = f"could not fetch artifact {ref.digest}: {type(exc).__name__}: {exc}"
            raise DownloadError(msg) from exc
        finally:
            partial.unlink(missing_ok=True)
        return path

    def deliver(self, report: JobReport) -> bool:
        """Send a report, retrying with backoff. True if it was accepted."""
        accepted, _ = self._registered()
        for attempt in range(REPORT_ATTEMPTS):
            try:
                self.control.report(accepted, report)
            except ReportRejectedError as exc:
                log.warning("report for job %s refused: %s", report.job_id, exc)
                return False
            except ControlPlaneError as exc:
                log.warning("report for job %s not delivered (%s); retrying", report.job_id, exc)
                self._sleep(RETRY_BASE_S * 2**attempt)
                continue
            return True
        log.error(
            "giving up on the report for job %s; its lease will expire and it will be retried",
            report.job_id,
        )
        return False

    # -- background loops -----------------------------------------------------------

    def _renew_loop(self, running: _Running, accepted: RegistrationAccepted) -> None:
        interval = accepted.lease_renew_interval_s
        assignment = running.assignment
        while not running.stop.wait(interval):
            try:
                answer = self.control.renew(
                    accepted,
                    LeaseRenewal(
                        schema_version=1, job_id=assignment.job_id, attempt=assignment.attempt
                    ),
                )
            except LeaseLostError as exc:
                log.warning("%s; stopping the job", exc)
                running.lease_lost = True
                running.stop.set()
                return
            except ControlPlaneError as exc:
                log.warning("lease renewal failed (%s); will retry", exc)
                continue
            if answer.cancel:
                log.info("job %s was cancelled", assignment.job_id)
                running.cancelled = True
                running.stop.set()
                return

    def _heartbeat_loop(self) -> None:
        accepted, _ = self._registered()
        interval = 0.0
        while not self._stop.wait(interval):
            with self._lock:
                running = self._running
            jobs = (
                (RunningJob(job_id=running.assignment.job_id, attempt=running.assignment.attempt),)
                if running is not None
                else ()
            )
            try:
                ack = self.control.heartbeat(
                    AgentHeartbeat(
                        schema_version=1,
                        device_id=accepted.device_id,
                        sent_at=self._clock(),
                        running=jobs,
                    )
                )
                interval = ack.heartbeat_interval_s
            except ControlPlaneError as exc:
                log.warning("heartbeat failed: %s", exc)
                interval = HEARTBEAT_RETRY_S

    def _registered(self) -> tuple[RegistrationAccepted, AgentRegistration]:
        if self.accepted is None or self.registration is None:
            msg = "the agent is not registered; call register() first"
            raise RuntimeError(msg)
        return self.accepted, self.registration
