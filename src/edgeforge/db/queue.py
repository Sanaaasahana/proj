"""Job queue on the ``jobs`` table, with leases (ADR 0006).

Workers and device agents *pull* work. A claim atomically moves one matching job from
``queued`` to ``running`` and gives the claimant a lease. The claimant renews the lease
while it works and finishes the job with :meth:`JobQueue.complete` or
:meth:`JobQueue.fail`. A job whose lease expires goes back to the queue (or fails, once
it has used all its attempts) when :meth:`JobQueue.requeue_expired` runs.

Every state change is a single conditional ``UPDATE`` that checks the job's current
status, lease owner and attempt number, so a late message from a claimant that lost its
lease can never overwrite newer state. Claims use ``FOR UPDATE SKIP LOCKED`` on
PostgreSQL so concurrent claimants never wait on each other; SQLite serialises writers,
which is enough for local mode.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from sqlalchemy import Connection, Engine, and_, insert, or_, select, update
from sqlalchemy.sql.elements import ColumnElement

from edgeforge.db.coltypes import utcnow
from edgeforge.db.devices import touch_device
from edgeforge.db.models import Job, JobStatus

MAX_LEASE_SECONDS = 24 * 3600
_NAME_WIDTH = 64  # width of the ``kind`` and ``backend`` columns
_OWNER_WIDTH = 200  # width of the ``lease_owner`` column


@dataclass(frozen=True)
class ClaimedJob:
    """A job handed to a claimant, with the lease it now holds."""

    id: uuid.UUID
    kind: str
    payload: dict[str, Any]
    device_id: uuid.UUID | None
    backend: str | None
    attempt: int
    max_attempts: int
    lease_owner: str
    lease_expires_at: datetime


class LeaseState(StrEnum):
    """Answer to a lease renewal."""

    RENEWED = "renewed"
    """The lease was extended; keep working."""
    CANCELLED = "cancelled"
    """The job was cancelled; stop and report."""
    LOST = "lost"
    """The claimant no longer holds this job (expired, requeued or finished)."""


class SubmissionState(StrEnum):
    """What happened to a submitted job report."""

    RECORDED = "recorded"
    """The report was stored and the job moved on."""
    DUPLICATE = "duplicate"
    """The same report was already stored for this attempt; nothing changed."""
    CONFLICT = "conflict"
    """A different report was already stored for this attempt; nothing changed."""
    REJECTED = "rejected"
    """The claimant no longer holds the job (stale attempt, expired lease that was
    reclaimed, cancelled or unknown job); nothing changed."""


@dataclass(frozen=True)
class Submission:
    """Result of :meth:`JobQueue.complete` and :meth:`JobQueue.fail`."""

    state: SubmissionState
    status: JobStatus | None = None
    """The job's new status when ``state`` is ``RECORDED``, otherwise None."""

    @property
    def accepted(self) -> bool:
        """True when the agent can forget the report: stored now or before."""
        return self.state in {SubmissionState.RECORDED, SubmissionState.DUPLICATE}


@dataclass(frozen=True)
class JobSnapshot:
    """A job's state as stored, for display."""

    id: uuid.UUID
    kind: str
    status: JobStatus
    attempts: int
    max_attempts: int
    device_id: uuid.UUID | None
    backend: str | None
    result: dict[str, Any] | None
    error: dict[str, Any] | None
    created_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True)
class Renewal:
    """Result of :meth:`JobQueue.renew`."""

    state: LeaseState
    lease_expires_at: datetime | None = None


def _check_lease_seconds(lease_seconds: float) -> None:
    if not 0 < lease_seconds <= MAX_LEASE_SECONDS:
        msg = f"lease_seconds must be in (0, {MAX_LEASE_SECONDS}], got {lease_seconds}"
        raise ValueError(msg)


_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def _check_digest(digest: str) -> None:
    if not _DIGEST.fullmatch(digest):
        msg = "report_digest must be 'sha256:' followed by 64 lowercase hex digits"
        raise ValueError(msg)


def _check_owner(owner: str) -> None:
    if not 0 < len(owner) <= _OWNER_WIDTH:
        msg = f"owner must be 1 to {_OWNER_WIDTH} characters"
        raise ValueError(msg)


class JobQueue:
    """Queue operations against one database."""

    def __init__(self, engine: Engine, *, clock: Callable[[], datetime] = utcnow) -> None:
        self._engine = engine
        self._clock = clock

    # -- producing ------------------------------------------------------------------

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        device_id: uuid.UUID | None = None,
        backend: str | None = None,
        priority: int = 0,
        max_attempts: int = 3,
    ) -> uuid.UUID:
        """Add a job; return its id. ``device_id``/``backend`` restrict who may run it."""
        if not 0 < len(kind) <= _NAME_WIDTH:
            msg = f"kind must be 1 to {_NAME_WIDTH} characters"
            raise ValueError(msg)
        if backend is not None and not 0 < len(backend) <= _NAME_WIDTH:
            msg = f"backend must be 1 to {_NAME_WIDTH} characters"
            raise ValueError(msg)
        if max_attempts < 1:
            msg = f"max_attempts must be at least 1, got {max_attempts}"
            raise ValueError(msg)
        now = self._clock()
        job_id = uuid.uuid4()
        with self._engine.begin() as conn:
            conn.execute(
                insert(Job).values(
                    id=job_id,
                    kind=kind,
                    status=JobStatus.QUEUED.value,
                    payload=payload,
                    device_id=device_id,
                    backend=backend,
                    priority=priority,
                    attempts=0,
                    max_attempts=max_attempts,
                    created_at=now,
                    updated_at=now,
                )
            )
        return job_id

    def cancel(self, job_id: uuid.UUID) -> bool:
        """Cancel a queued or running job; return False if it had already ended.

        A running job keeps its lease fields, so its claimant learns about the
        cancellation at its next renewal.
        """
        now = self._clock()
        with self._engine.begin() as conn:
            result = conn.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
                )
                .values(status=JobStatus.CANCELLED.value, updated_at=now, finished_at=now)
            )
        return result.rowcount == 1

    def get(self, job_id: uuid.UUID) -> JobSnapshot | None:
        """The stored state of one job, or None if there is no such job."""
        with self._engine.connect() as conn:
            row = conn.execute(select(Job).where(Job.id == job_id)).mappings().one_or_none()
        if row is None:
            return None
        return JobSnapshot(
            id=row["id"],
            kind=row["kind"],
            status=JobStatus(row["status"]),
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            device_id=row["device_id"],
            backend=row["backend"],
            result=row["result"],
            error=row["error"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )

    # -- consuming ------------------------------------------------------------------

    def claim(
        self,
        *,
        owner: str,
        kinds: Sequence[str],
        backends: Sequence[str] = (),
        device_id: uuid.UUID | None = None,
        lease_seconds: float = 60.0,
    ) -> ClaimedJob | None:
        """Claim the most urgent job this claimant can run, or return None.

        A job is eligible when it is queued, its kind is in ``kinds``, it is bound to
        no device or to ``device_id``, and it needs no backend or one in ``backends``.
        Higher ``priority`` goes first, then older jobs.

        A claim that names ``device_id`` also counts as contact from that device (ADR
        0016) and raises :class:`UnknownDeviceError` if it is not registered.

        On PostgreSQL, None can also mean every eligible job was locked by another
        claimant at that instant; callers poll, so the next poll picks up what is left.
        """
        _check_owner(owner)
        _check_lease_seconds(lease_seconds)
        if not kinds:
            return None
        device_match: ColumnElement[bool] = (
            Job.device_id.is_(None)
            if device_id is None
            else or_(Job.device_id.is_(None), Job.device_id == device_id)
        )
        backend_match: ColumnElement[bool] = (
            Job.backend.is_(None)
            if not backends
            else or_(Job.backend.is_(None), Job.backend.in_(list(backends)))
        )
        now = self._clock()
        expires = now + timedelta(seconds=lease_seconds)
        candidate = (
            select(Job.id)
            .where(
                Job.status == JobStatus.QUEUED.value,
                Job.kind.in_(list(kinds)),
                device_match,
                backend_match,
            )
            .order_by(Job.priority.desc(), Job.created_at.asc(), Job.id.asc())
            .limit(1)
        )
        if self._engine.dialect.name == "postgresql":
            candidate = candidate.with_for_update(skip_locked=True)
        statement = (
            update(Job)
            .where(
                Job.id == candidate.scalar_subquery(),
                # Re-checked by the UPDATE itself: a job claimed by someone else between
                # the subquery and the update is never claimed twice.
                Job.status == JobStatus.QUEUED.value,
            )
            .values(
                status=JobStatus.RUNNING.value,
                lease_owner=owner,
                lease_expires_at=expires,
                attempts=Job.attempts + 1,
                updated_at=now,
                started_at=now,
            )
            .returning(
                Job.id,
                Job.kind,
                Job.payload,
                Job.device_id,
                Job.backend,
                Job.attempts,
                Job.max_attempts,
            )
        )
        with self._engine.begin() as conn:
            if device_id is not None:
                touch_device(conn, device_id, now)
            row = conn.execute(statement).one_or_none()
        if row is None:
            return None
        return ClaimedJob(
            id=row.id,
            kind=row.kind,
            payload=row.payload,
            device_id=row.device_id,
            backend=row.backend,
            attempt=row.attempts,
            max_attempts=row.max_attempts,
            lease_owner=owner,
            lease_expires_at=expires,
        )

    def _held(self, job_id: uuid.UUID, owner: str, attempt: int) -> ColumnElement[bool]:
        return and_(
            Job.id == job_id,
            Job.status == JobStatus.RUNNING.value,
            Job.lease_owner == owner,
            Job.attempts == attempt,
        )

    def renew(
        self, job_id: uuid.UUID, *, owner: str, attempt: int, lease_seconds: float = 60.0
    ) -> Renewal:
        """Extend a lease. Says whether to keep working, stop (cancelled) or give up."""
        _check_lease_seconds(lease_seconds)
        now = self._clock()
        expires = now + timedelta(seconds=lease_seconds)
        with self._engine.begin() as conn:
            renewed = conn.execute(
                update(Job)
                .where(self._held(job_id, owner, attempt), Job.lease_expires_at > now)
                .values(lease_expires_at=expires, updated_at=now)
            )
            if renewed.rowcount == 1:
                return Renewal(LeaseState.RENEWED, expires)
            cancelled = conn.execute(
                select(Job.id).where(
                    Job.id == job_id,
                    Job.status == JobStatus.CANCELLED.value,
                    Job.lease_owner == owner,
                    Job.attempts == attempt,
                )
            ).first()
        return Renewal(LeaseState.CANCELLED if cancelled else LeaseState.LOST)

    def complete(
        self,
        job_id: uuid.UUID,
        *,
        owner: str,
        attempt: int,
        result: dict[str, Any],
        report_digest: str,
    ) -> Submission:
        """Record a held job's success.

        ``report_digest`` identifies the report (the SHA-256 of its canonical JSON), so
        a report sent twice is recorded once: the second call returns ``DUPLICATE`` and
        changes nothing. A lease that has expired but not yet been reclaimed by
        :meth:`requeue_expired` still counts as held: the work is done, so accepting it
        wastes nothing.
        """
        _check_digest(report_digest)
        now = self._clock()
        with self._engine.begin() as conn:
            done = conn.execute(
                update(Job)
                .where(self._held(job_id, owner, attempt))
                .values(
                    status=JobStatus.SUCCEEDED.value,
                    result=result,
                    error=None,
                    lease_owner=None,
                    lease_expires_at=None,
                    report_attempt=attempt,
                    report_digest=report_digest,
                    updated_at=now,
                    finished_at=now,
                )
            )
            if done.rowcount == 1:
                return Submission(SubmissionState.RECORDED, JobStatus.SUCCEEDED)
            return self._not_held(conn, job_id, attempt, report_digest)

    def fail(
        self,
        job_id: uuid.UUID,
        *,
        owner: str,
        attempt: int,
        error: dict[str, Any],
        retryable: bool,
        report_digest: str,
    ) -> Submission:
        """Record a failure of a held job.

        A retryable failure with attempts left puts the job back in the queue;
        otherwise it fails for good. Repeats are handled as in :meth:`complete`.
        """
        _check_digest(report_digest)
        now = self._clock()
        recorded = {
            "error": error,
            "lease_owner": None,
            "lease_expires_at": None,
            "report_attempt": attempt,
            "report_digest": report_digest,
            "updated_at": now,
        }
        with self._engine.begin() as conn:
            if retryable:
                requeued = conn.execute(
                    update(Job)
                    .where(self._held(job_id, owner, attempt), Job.attempts < Job.max_attempts)
                    .values(status=JobStatus.QUEUED.value, **recorded)
                )
                if requeued.rowcount == 1:
                    return Submission(SubmissionState.RECORDED, JobStatus.QUEUED)
            failed = conn.execute(
                update(Job)
                .where(self._held(job_id, owner, attempt))
                .values(status=JobStatus.FAILED.value, finished_at=now, **recorded)
            )
            if failed.rowcount == 1:
                return Submission(SubmissionState.RECORDED, JobStatus.FAILED)
            return self._not_held(conn, job_id, attempt, report_digest)

    @staticmethod
    def _not_held(
        conn: Connection, job_id: uuid.UUID, attempt: int, report_digest: str
    ) -> Submission:
        """Classify a report from a claimant that no longer holds the job."""
        row = conn.execute(
            select(Job.report_attempt, Job.report_digest).where(Job.id == job_id)
        ).one_or_none()
        if row is None or row.report_attempt != attempt:
            return Submission(SubmissionState.REJECTED)
        if row.report_digest == report_digest:
            return Submission(SubmissionState.DUPLICATE)
        return Submission(SubmissionState.CONFLICT)

    def requeue_expired(self) -> tuple[int, int]:
        """Return expired-lease jobs to the queue, or fail those out of attempts.

        Returns ``(requeued, failed)``. Run it periodically (the server will run it on
        a timer); it is safe to run concurrently.
        """
        now = self._clock()
        expired = and_(Job.status == JobStatus.RUNNING.value, Job.lease_expires_at <= now)
        error = {"type": "LeaseExpired", "message": "the claimant stopped renewing its lease"}
        with self._engine.begin() as conn:
            requeued = conn.execute(
                update(Job)
                .where(expired, Job.attempts < Job.max_attempts)
                .values(
                    status=JobStatus.QUEUED.value,
                    error=error,
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=now,
                )
            ).rowcount
            failed = conn.execute(
                update(Job)
                .where(expired, Job.attempts >= Job.max_attempts)
                .values(
                    status=JobStatus.FAILED.value,
                    error=error,
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=now,
                    finished_at=now,
                )
            ).rowcount
        return requeued, failed
