"""Metadata store: one schema on SQLite (local mode) and PostgreSQL (server mode)."""

from edgeforge.db.base import Base
from edgeforge.db.engine import UnsupportedDatabaseError, make_engine, sqlite_url
from edgeforge.db.migrate import current_revision, downgrade, head_revision, upgrade
from edgeforge.db.models import Artifact, BenchmarkResultRecord, Device, Job, JobStatus
from edgeforge.db.queue import ClaimedJob, JobQueue, LeaseState, Renewal

__all__ = [
    "Artifact",
    "Base",
    "BenchmarkResultRecord",
    "ClaimedJob",
    "Device",
    "Job",
    "JobQueue",
    "JobStatus",
    "LeaseState",
    "Renewal",
    "UnsupportedDatabaseError",
    "current_revision",
    "downgrade",
    "head_revision",
    "make_engine",
    "sqlite_url",
    "upgrade",
]
