"""Phase 0 tables: devices, artifacts, jobs and benchmark results.

Users, invitations and tokens arrive with the server. Job claiming, leases and
idempotent reports live in :mod:`edgeforge.db.queue`, device heartbeats in
:mod:`edgeforge.db.devices`; this module only defines the schema and its invariants.

String columns that hold enumerations use CHECK constraints rather than native enum
types, so adding a value is a one-line migration on both databases.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from edgeforge.db.base import Base
from edgeforge.db.coltypes import JSONDocument, UTCDateTime, utcnow
from edgeforge.research.attempts import AttemptRole, AttemptStatus

DIGEST_LENGTH = len("sha256:") + 64


def _digest_check(column: str) -> str:
    return f"length({column}) = {DIGEST_LENGTH} AND {column} LIKE 'sha256:%'"


def _in(column: str, values: type[StrEnum]) -> str:
    quoted = ", ".join(f"'{v.value}'" for v in values)
    return f"{column} IN ({quoted})"


class JobStatus(StrEnum):
    """Lifecycle of a job. ``queued`` -> ``running`` -> a final state."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ResultKindColumn(StrEnum):
    """Mirror of ``edgeforge.contracts.ResultKind`` for the database constraint."""

    MEASURED = "measured"
    PREDICTED = "predicted"
    SIMULATED = "simulated"


class Device(Base):
    """A device registered by an agent, identified by its fingerprint hash."""

    __tablename__ = "devices"
    __table_args__ = (CheckConstraint(_digest_check("fingerprint_id"), name="fingerprint_digest"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    fingerprint_id: Mapped[str] = mapped_column(String(DIGEST_LENGTH), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    fingerprint: Mapped[dict[str, Any]] = mapped_column(JSONDocument)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_seen_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)

    jobs: Mapped[list[Job]] = relationship(back_populates="device")


class Artifact(Base):
    """Metadata for a file in the content-addressed artifact store (ADR 0005)."""

    __tablename__ = "artifacts"
    __table_args__ = (
        CheckConstraint(_digest_check("digest"), name="digest_format"),
        CheckConstraint("size_bytes >= 0", name="size_not_negative"),
    )

    digest: Mapped[str] = mapped_column(String(DIGEST_LENGTH), primary_key=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    media_type: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class Job(Base):
    """A unit of work pulled by a worker or device agent (ADR 0006)."""

    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint(_in("status", JobStatus), name="status_valid"),
        CheckConstraint("attempts >= 0", name="attempts_not_negative"),
        CheckConstraint("max_attempts >= 1", name="max_attempts_positive"),
        CheckConstraint("attempts <= max_attempts", name="attempts_within_max"),
        CheckConstraint(
            "(lease_owner IS NULL) = (lease_expires_at IS NULL)", name="lease_complete"
        ),
        CheckConstraint("status != 'running' OR lease_owner IS NOT NULL", name="running_has_lease"),
        CheckConstraint(
            "(report_attempt IS NULL) = (report_digest IS NULL)", name="report_complete"
        ),
        CheckConstraint(_digest_check("report_digest"), name="report_digest_format"),
        Index("ix_jobs_claim", "status", "priority", "created_at"),
        Index("ix_jobs_lease_expires_at", "lease_expires_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(64))
    status: Mapped[JobStatus] = mapped_column(
        String(16), default=JobStatus.QUEUED, server_default=JobStatus.QUEUED.value
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSONDocument)
    device_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("devices.id", ondelete="RESTRICT"), default=None, index=True
    )
    backend: Mapped[str | None] = mapped_column(String(64), default=None)
    priority: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, server_default="3")
    lease_owner: Mapped[str | None] = mapped_column(String(200), default=None)
    lease_expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONDocument, default=None)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONDocument, default=None)
    report_attempt: Mapped[int | None] = mapped_column(Integer, default=None)
    """Attempt whose report was last recorded; with ``report_digest``, makes reports
    idempotent (ADR 0016)."""
    report_digest: Mapped[str | None] = mapped_column(String(DIGEST_LENGTH), default=None)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)

    device: Mapped[Device | None] = relationship(back_populates="jobs")


class BenchmarkResultRecord(Base):
    """A stored benchmark result with the manifest that produced it."""

    __tablename__ = "benchmark_results"
    __table_args__ = (
        CheckConstraint(_digest_check("manifest_hash"), name="manifest_hash_format"),
        CheckConstraint(_in("kind", ResultKindColumn), name="kind_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    manifest_hash: Mapped[str] = mapped_column(String(DIGEST_LENGTH), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    manifest: Mapped[dict[str, Any]] = mapped_column(JSONDocument)
    result: Mapped[dict[str, Any]] = mapped_column(JSONDocument)
    device_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("devices.id", ondelete="RESTRICT"), default=None, index=True
    )
    model_artifact: Mapped[str | None] = mapped_column(
        ForeignKey("artifacts.digest", ondelete="RESTRICT"), default=None, index=True
    )
    job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("jobs.id", ondelete="SET NULL"), default=None, index=True
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class ExperimentRecord(Base):
    """One attempt at a variant of a frozen experiment protocol (ADR 0039).

    A measured attempt points at its benchmark result; ``used`` marks the one result per
    variant the analysis takes. Failed attempts are kept with their error, never dropped.
    ``environment`` holds the conditions observed during each repeat.
    """

    __tablename__ = "experiment_records"
    __table_args__ = (
        CheckConstraint(_in("role", AttemptRole), name="role_valid"),
        CheckConstraint(_in("status", AttemptStatus), name="status_valid"),
        CheckConstraint(
            "(status = 'measured') = (result_id IS NOT NULL)", name="measured_has_result"
        ),
        CheckConstraint("status = 'measured' OR NOT used", name="used_is_measured"),
        CheckConstraint(_digest_check("protocol_hash"), name="protocol_hash_format"),
        CheckConstraint(_digest_check("fingerprint_id"), name="fingerprint_id_format"),
        CheckConstraint(_digest_check("configuration_key"), name="configuration_key_format"),
        Index(None, "protocol", "device_name", "configuration_key"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    protocol: Mapped[str] = mapped_column(String(32))
    protocol_hash: Mapped[str] = mapped_column(String(DIGEST_LENGTH))
    device_name: Mapped[str] = mapped_column(String(64))
    device_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("devices.id", ondelete="RESTRICT"), index=True
    )
    fingerprint_id: Mapped[str] = mapped_column(String(DIGEST_LENGTH))
    configuration_key: Mapped[str] = mapped_column(String(DIGEST_LENGTH))
    model: Mapped[str] = mapped_column(String(64))
    backend: Mapped[str] = mapped_column(String(64))
    runtime_version: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    result_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("benchmark_results.id", ondelete="RESTRICT"), default=None, index=True
    )
    used: Mapped[bool] = mapped_column(Boolean, default=False)
    noisy: Mapped[bool] = mapped_column(Boolean, default=False)
    p50_cv: Mapped[float | None] = mapped_column(Float, default=None)
    environment: Mapped[list[Any] | None] = mapped_column(JSONDocument, default=None)
    error: Mapped[str | None] = mapped_column(String(2000), default=None)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
