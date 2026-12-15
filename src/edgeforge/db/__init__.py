"""Metadata store: one schema on SQLite (local mode) and PostgreSQL (server mode)."""

from edgeforge.db.base import Base
from edgeforge.db.devices import DeviceRegistry, DeviceState, UnknownDeviceError
from edgeforge.db.engine import UnsupportedDatabaseError, make_engine, sqlite_url
from edgeforge.db.migrate import current_revision, downgrade, head_revision, upgrade
from edgeforge.db.models import Artifact, BenchmarkResultRecord, Device, Job, JobStatus
from edgeforge.db.queue import (
    ClaimedJob,
    JobQueue,
    LeaseState,
    Renewal,
    Submission,
    SubmissionState,
)

__all__ = [
    "Artifact",
    "Base",
    "BenchmarkResultRecord",
    "ClaimedJob",
    "Device",
    "DeviceRegistry",
    "DeviceState",
    "Job",
    "JobQueue",
    "JobStatus",
    "LeaseState",
    "Renewal",
    "Submission",
    "SubmissionState",
    "UnknownDeviceError",
    "UnsupportedDatabaseError",
    "current_revision",
    "downgrade",
    "head_revision",
    "make_engine",
    "sqlite_url",
    "upgrade",
]
