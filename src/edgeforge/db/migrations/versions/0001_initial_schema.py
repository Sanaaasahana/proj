"""Create devices, artifacts, jobs and benchmark results.

Revision ID: 0001
Revises:
Create Date: 2026-12-15

Migrations use plain SQLAlchemy types rather than EdgeForge's Python classes, so that
later changes to application code can never change what an old migration does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TS = sa.DateTime(timezone=True)


def _json() -> sa.types.TypeEngine[Any]:
    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _digest_check(column: str) -> str:
    return f"length({column}) = 71 AND {column} LIKE 'sha256:%'"


def upgrade() -> None:
    op.create_table(
        "artifacts",
        sa.Column("digest", sa.String(71), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("media_type", sa.String(100), nullable=False),
        sa.Column("created_at", _TS, nullable=False),
        sa.CheckConstraint(_digest_check("digest"), name=op.f("ck_artifacts_digest_format")),
        sa.CheckConstraint("size_bytes >= 0", name=op.f("ck_artifacts_size_not_negative")),
        sa.PrimaryKeyConstraint("digest", name=op.f("pk_artifacts")),
    )
    op.create_table(
        "devices",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("fingerprint_id", sa.String(71), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("fingerprint", _json(), nullable=False),
        sa.Column("created_at", _TS, nullable=False),
        sa.Column("last_seen_at", _TS, nullable=True),
        sa.CheckConstraint(
            _digest_check("fingerprint_id"), name=op.f("ck_devices_fingerprint_digest")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_devices")),
        sa.UniqueConstraint("fingerprint_id", name=op.f("uq_devices_fingerprint_id")),
    )
    op.create_table(
        "jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), server_default="queued", nullable=False),
        sa.Column("payload", _json(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=True),
        sa.Column("backend", sa.String(64), nullable=True),
        sa.Column("priority", sa.Integer(), server_default="0", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False),
        sa.Column("lease_owner", sa.String(200), nullable=True),
        sa.Column("lease_expires_at", _TS, nullable=True),
        sa.Column("result", _json(), nullable=True),
        sa.Column("error", _json(), nullable=True),
        sa.Column("created_at", _TS, nullable=False),
        sa.Column("updated_at", _TS, nullable=False),
        sa.Column("started_at", _TS, nullable=True),
        sa.Column("finished_at", _TS, nullable=True),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name=op.f("ck_jobs_status_valid"),
        ),
        sa.CheckConstraint("attempts >= 0", name=op.f("ck_jobs_attempts_not_negative")),
        sa.CheckConstraint("max_attempts >= 1", name=op.f("ck_jobs_max_attempts_positive")),
        sa.CheckConstraint("attempts <= max_attempts", name=op.f("ck_jobs_attempts_within_max")),
        sa.CheckConstraint(
            "(lease_owner IS NULL) = (lease_expires_at IS NULL)",
            name=op.f("ck_jobs_lease_complete"),
        ),
        sa.CheckConstraint(
            "status != 'running' OR lease_owner IS NOT NULL",
            name=op.f("ck_jobs_running_has_lease"),
        ),
        sa.ForeignKeyConstraint(
            ["device_id"],
            ["devices.id"],
            name=op.f("fk_jobs_device_id_devices"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_jobs")),
    )
    op.create_index("ix_jobs_claim", "jobs", ["status", "priority", "created_at"])
    op.create_index(op.f("ix_jobs_device_id"), "jobs", ["device_id"])
    op.create_index("ix_jobs_lease_expires_at", "jobs", ["lease_expires_at"])

    op.create_table(
        "benchmark_results",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("manifest_hash", sa.String(71), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("manifest", _json(), nullable=False),
        sa.Column("result", _json(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=True),
        sa.Column("model_artifact", sa.String(71), nullable=True),
        sa.Column("job_id", sa.Uuid(), nullable=True),
        sa.Column("created_at", _TS, nullable=False),
        sa.CheckConstraint(
            "kind IN ('measured', 'predicted', 'simulated')",
            name=op.f("ck_benchmark_results_kind_valid"),
        ),
        sa.CheckConstraint(
            _digest_check("manifest_hash"),
            name=op.f("ck_benchmark_results_manifest_hash_format"),
        ),
        sa.ForeignKeyConstraint(
            ["device_id"],
            ["devices.id"],
            name=op.f("fk_benchmark_results_device_id_devices"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["jobs.id"],
            name=op.f("fk_benchmark_results_job_id_jobs"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["model_artifact"],
            ["artifacts.digest"],
            name=op.f("fk_benchmark_results_model_artifact_artifacts"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_benchmark_results")),
    )
    for column in ("device_id", "job_id", "manifest_hash", "model_artifact"):
        op.create_index(op.f(f"ix_benchmark_results_{column}"), "benchmark_results", [column])


def downgrade() -> None:
    op.drop_table("benchmark_results")
    op.drop_table("jobs")
    op.drop_table("devices")
    op.drop_table("artifacts")
