"""How an agent talks to whatever hands it work: the control plane.

:class:`ControlPlane` is the agent's whole view of the outside world, in the agent
protocol's own messages (``edgeforge.contracts.agent``). The server's HTTPS client
(ADR 0007) implements it in Phase 4. Until then :class:`LocalControlPlane` implements
it directly on the job database and a local artifact store (ADR 0024), so the laptop
and the Raspberry Pi can run benchmark jobs now, against SQLite on the same machine or
a PostgreSQL database on the lab network.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Protocol

from pydantic import ValidationError
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from edgeforge.contracts._base import canonical_json, sha256_digest
from edgeforge.contracts.agent import (
    HEARTBEAT_INTERVAL_S,
    AgentHeartbeat,
    AgentRegistration,
    ArtifactRef,
    FailureCode,
    HeartbeatAck,
    JobAssignment,
    JobFailed,
    JobLimits,
    JobReport,
    LeaseRenewal,
    LeaseRenewed,
    RegistrationAccepted,
)
from edgeforge.contracts.benchmark import BenchmarkManifest, DatasetInput
from edgeforge.db.coltypes import utcnow
from edgeforge.db.devices import DeviceRegistry, UnknownDeviceError
from edgeforge.db.queue import ClaimedJob, JobQueue, LeaseState, SubmissionState
from edgeforge.storage.base import ArtifactStore

BENCHMARK_JOB: Final = "benchmark"
LEASE_S: Final = 60.0
LEASE_RENEW_INTERVAL_S: Final = 20.0
LONG_POLL_TIMEOUT_S: Final = 30.0
POLL_INTERVAL_S: Final = 1.0


class ControlPlaneError(RuntimeError):
    """The control plane could not be reached or refused a request; may be retried."""


class LeaseLostError(ControlPlaneError):
    """The agent no longer holds the job's lease: stop, and do not expect the report
    to be accepted."""


class ReportRejectedError(ControlPlaneError):
    """The report was refused for good (stale attempt or a different report already
    stored); retrying cannot help."""


class ControlPlane(Protocol):
    """Everything an agent needs from the outside world."""

    def register(self, registration: AgentRegistration) -> RegistrationAccepted:
        """Register the device; returns the ids and timings to use."""
        ...

    def heartbeat(self, heartbeat: AgentHeartbeat) -> HeartbeatAck:
        """Say the device is alive; returns when to send the next one."""
        ...

    def next_job(
        self, accepted: RegistrationAccepted, registration: AgentRegistration
    ) -> JobAssignment | None:
        """Wait up to the long-poll timeout for a job this agent can run."""
        ...

    def renew(self, accepted: RegistrationAccepted, renewal: LeaseRenewal) -> LeaseRenewed:
        """Extend a running job's lease; raises :class:`LeaseLostError` if it is gone."""
        ...

    def report(self, accepted: RegistrationAccepted, report: JobReport) -> None:
        """Deliver a job's report. Idempotent: sending it twice records it once."""
        ...

    def fetch_artifact(self, ref: ArtifactRef, destination: Path) -> None:
        """Download ``ref`` to ``destination``. The caller verifies the hash."""
        ...


@contextmanager
def _database_errors(action: str) -> Iterator[None]:
    """Database and registry failures become :class:`ControlPlaneError`, which the agent
    retries, instead of killing the agent's threads."""
    try:
        yield
    except (SQLAlchemyError, UnknownDeviceError) as exc:
        msg = f"{action} failed: {type(exc).__name__}: {exc}"
        raise ControlPlaneError(msg) from exc


def report_digest(report: JobReport) -> str:
    """Identity of a report, for idempotent delivery (ADR 0016)."""
    return sha256_digest(canonical_json(report.model_dump(mode="json")))


def benchmark_job_payload(
    manifest: BenchmarkManifest, store: ArtifactStore, limits: JobLimits
) -> dict[str, Any]:
    """The queue payload for a benchmark job; every file it needs must be stored."""
    needed = [manifest.model.artifact]
    if isinstance(manifest.protocol.input, DatasetInput):
        needed.append(manifest.protocol.input.artifact)
    artifacts = []
    for digest in needed:
        if not store.exists(digest):
            msg = f"artifact {digest} is not in the store; add it before submitting the job"
            raise ValueError(msg)
        artifacts.append({"digest": digest, "size_bytes": store.size(digest)})
    return {
        "manifest": manifest.model_dump(mode="json"),
        "artifacts": artifacts,
        "limits": limits.model_dump(mode="json"),
    }


class LocalControlPlane:
    """The control plane as direct calls on the job database and artifact store.

    The lease owner is the agent id, which is new for every agent process, so a
    restarted agent never holds a lease from before its restart. Because no server
    runs here, each poll also returns expired leases to the queue.
    """

    def __init__(
        self,
        engine: Engine,
        store: ArtifactStore,
        *,
        clock: Callable[[], datetime] = utcnow,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval_s: float = POLL_INTERVAL_S,
        long_poll_timeout_s: float = LONG_POLL_TIMEOUT_S,
    ) -> None:
        if not 0 < poll_interval_s <= long_poll_timeout_s:
            msg = "poll_interval_s must be positive and at most long_poll_timeout_s"
            raise ValueError(msg)
        self.queue = JobQueue(engine, clock=clock)
        self.devices = DeviceRegistry(engine, clock=clock)
        self.store = store
        self._clock = clock
        self._sleep = sleep
        self._poll_interval_s = poll_interval_s
        self._long_poll_timeout_s = long_poll_timeout_s

    def register(self, registration: AgentRegistration) -> RegistrationAccepted:
        """Create or refresh the device row for the fingerprint."""
        fingerprint = registration.fingerprint
        with _database_errors("registration"):
            device_id = self.devices.register(fingerprint, name=fingerprint.hostname)
        return RegistrationAccepted(
            schema_version=1,
            agent_id=uuid.uuid4(),
            device_id=device_id,
            long_poll_timeout_s=self._long_poll_timeout_s,
            lease_renew_interval_s=LEASE_RENEW_INTERVAL_S,
        )

    def heartbeat(self, heartbeat: AgentHeartbeat) -> HeartbeatAck:
        """Record contact."""
        with _database_errors("heartbeat"):
            self.devices.heartbeat(heartbeat.device_id)
        return HeartbeatAck(schema_version=1, heartbeat_interval_s=HEARTBEAT_INTERVAL_S)

    def next_job(
        self, accepted: RegistrationAccepted, registration: AgentRegistration
    ) -> JobAssignment | None:
        """Poll the queue until a job is claimed or the long-poll timeout passes.

        A claimed job whose payload is not a valid assignment is failed at once as
        ``invalid_job`` (never retried) and polling goes on.
        """
        backends = sorted({c.backend for c in registration.capabilities})
        deadline = time.monotonic() + self._long_poll_timeout_s
        while True:
            with _database_errors("polling for jobs"):
                self.queue.requeue_expired()
                claimed = self.queue.claim(
                    owner=str(accepted.agent_id),
                    kinds=[BENCHMARK_JOB],
                    backends=backends,
                    device_id=accepted.device_id,
                    lease_seconds=LEASE_S,
                )
            if claimed is not None:
                assignment = self._assignment(claimed, accepted)
                if assignment is not None:
                    return assignment
                continue
            if time.monotonic() + self._poll_interval_s > deadline:
                return None
            self._sleep(self._poll_interval_s)

    def _assignment(
        self, claimed: ClaimedJob, accepted: RegistrationAccepted
    ) -> JobAssignment | None:
        try:
            return JobAssignment.model_validate(
                {
                    **claimed.payload,
                    "schema_version": 2,
                    "job_id": str(claimed.id),
                    "kind": claimed.kind,
                    "attempt": claimed.attempt,
                    "lease_expires_at": claimed.lease_expires_at.isoformat(),
                }
            )
        except ValidationError as exc:
            report = JobReport(
                schema_version=2,
                job_id=claimed.id,
                attempt=claimed.attempt,
                report=JobFailed(
                    outcome="failed",
                    failure=FailureCode.INVALID_JOB,
                    message=f"job payload is not a valid assignment: {exc}"[:4000],
                    retryable=False,
                    duration_s=0.0,
                ),
            )
            self.report(accepted, report)
            return None

    def renew(self, accepted: RegistrationAccepted, renewal: LeaseRenewal) -> LeaseRenewed:
        """Extend the lease by another :data:`LEASE_S` seconds."""
        with _database_errors("lease renewal"):
            answer = self.queue.renew(
                renewal.job_id,
                owner=str(accepted.agent_id),
                attempt=renewal.attempt,
                lease_seconds=LEASE_S,
            )
        if answer.state is LeaseState.RENEWED and answer.lease_expires_at is not None:
            return LeaseRenewed(
                schema_version=1, cancel=False, lease_expires_at=answer.lease_expires_at
            )
        if answer.state is LeaseState.CANCELLED:
            return LeaseRenewed(schema_version=1, cancel=True, lease_expires_at=self._clock())
        msg = f"lease on job {renewal.job_id} attempt {renewal.attempt} is lost"
        raise LeaseLostError(msg)

    def report(self, accepted: RegistrationAccepted, report: JobReport) -> None:
        """Record the report on the job; a repeat of the same report is accepted."""
        owner = str(accepted.agent_id)
        digest = report_digest(report)
        outcome = report.report
        with _database_errors("report"):
            if outcome.outcome == "succeeded":
                submission = self.queue.complete(
                    report.job_id,
                    owner=owner,
                    attempt=report.attempt,
                    result=report.model_dump(mode="json"),
                    report_digest=digest,
                )
            else:
                submission = self.queue.fail(
                    report.job_id,
                    owner=owner,
                    attempt=report.attempt,
                    error=report.model_dump(mode="json"),
                    retryable=outcome.retryable,
                    report_digest=digest,
                )
        if submission.state in {SubmissionState.CONFLICT, SubmissionState.REJECTED}:
            msg = (
                f"report for job {report.job_id} attempt {report.attempt} was "
                f"{submission.state.value}"
            )
            raise ReportRejectedError(msg)

    def fetch_artifact(self, ref: ArtifactRef, destination: Path) -> None:
        """Copy from the store; the store verifies the hash on the way."""
        self.store.copy_to(ref.digest, destination)


def submit_benchmark(
    queue: JobQueue,
    store: ArtifactStore,
    manifest: BenchmarkManifest,
    model_path: Path,
    limits: JobLimits,
    *,
    device_id: uuid.UUID | None = None,
    max_attempts: int = 3,
) -> uuid.UUID:
    """Store the model and queue a benchmark job for any matching agent (or one device).

    The model file must be the artifact the manifest names. Returns the job id.
    """
    stored = store.put_file(model_path)
    if stored.digest != manifest.model.artifact:
        msg = (
            f"{model_path} has hash {stored.digest}, but the manifest names "
            f"{manifest.model.artifact}"
        )
        raise ValueError(msg)
    return queue.enqueue(
        BENCHMARK_JOB,
        benchmark_job_payload(manifest, store, limits),
        device_id=device_id,
        backend=manifest.runtime.backend,
        max_attempts=max_attempts,
    )
