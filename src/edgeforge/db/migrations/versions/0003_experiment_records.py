"""Experiment records: which benchmark result belongs to which frozen protocol.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-18
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TS = sa.DateTime(timezone=True)


def _json() -> sa.types.TypeEngine[Any]:
    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _digest_check(column: str) -> str:
    return f"length({column}) = 71 AND {column} LIKE 'sha256:%'"


def upgrade() -> None:
    op.create_table(
        "experiment_records",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("protocol", sa.String(32), nullable=False),
        sa.Column("protocol_hash", sa.String(71), nullable=False),
        sa.Column("device_name", sa.String(64), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("fingerprint_id", sa.String(71), nullable=False),
        sa.Column("configuration_key", sa.String(71), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("backend", sa.String(64), nullable=False),
        sa.Column("runtime_version", sa.String(64), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result_id", sa.Uuid(), nullable=True),
        sa.Column("used", sa.Boolean(), nullable=False),
        sa.Column("noisy", sa.Boolean(), nullable=False),
        sa.Column("p50_cv", sa.Float(), nullable=True),
        sa.Column("environment", _json(), nullable=True),
        sa.Column("error", sa.String(2000), nullable=True),
        sa.Column("created_at", _TS, nullable=False),
        sa.CheckConstraint(
            "role IN ('initial', 'remeasure')", name=op.f("ck_experiment_records_role_valid")
        ),
        sa.CheckConstraint(
            "status IN ('measured', 'failed')", name=op.f("ck_experiment_records_status_valid")
        ),
        sa.CheckConstraint(
            "(status = 'measured') = (result_id IS NOT NULL)",
            name=op.f("ck_experiment_records_measured_has_result"),
        ),
        sa.CheckConstraint(
            "status = 'measured' OR NOT used", name=op.f("ck_experiment_records_used_is_measured")
        ),
        sa.CheckConstraint(
            _digest_check("protocol_hash"), name=op.f("ck_experiment_records_protocol_hash_format")
        ),
        sa.CheckConstraint(
            _digest_check("fingerprint_id"),
            name=op.f("ck_experiment_records_fingerprint_id_format"),
        ),
        sa.CheckConstraint(
            _digest_check("configuration_key"),
            name=op.f("ck_experiment_records_configuration_key_format"),
        ),
        sa.ForeignKeyConstraint(
            ["device_id"],
            ["devices.id"],
            name=op.f("fk_experiment_records_device_id_devices"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["result_id"],
            ["benchmark_results.id"],
            name=op.f("fk_experiment_records_result_id_benchmark_results"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_experiment_records")),
    )
    op.create_index(
        op.f("ix_experiment_records_protocol_device_name_configuration_key"),
        "experiment_records",
        ["protocol", "device_name", "configuration_key"],
    )
    op.create_index(op.f("ix_experiment_records_device_id"), "experiment_records", ["device_id"])
    op.create_index(op.f("ix_experiment_records_result_id"), "experiment_records", ["result_id"])


def downgrade() -> None:
    op.drop_table("experiment_records")
