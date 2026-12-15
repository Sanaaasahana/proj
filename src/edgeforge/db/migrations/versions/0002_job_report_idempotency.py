"""Record which attempt's report was stored, so repeated reports are idempotent.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-15
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Batch mode rebuilds the table on SQLite, which cannot add table constraints in
    # place; on PostgreSQL it issues plain ALTER TABLE statements.
    with op.batch_alter_table("jobs") as batch:
        batch.add_column(sa.Column("report_attempt", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("report_digest", sa.String(71), nullable=True))
        batch.create_check_constraint(
            op.f("ck_jobs_report_complete"),
            "(report_attempt IS NULL) = (report_digest IS NULL)",
        )
        batch.create_check_constraint(
            op.f("ck_jobs_report_digest_format"),
            "length(report_digest) = 71 AND report_digest LIKE 'sha256:%'",
        )


def downgrade() -> None:
    with op.batch_alter_table("jobs") as batch:
        batch.drop_constraint(op.f("ck_jobs_report_digest_format"), type_="check")
        batch.drop_constraint(op.f("ck_jobs_report_complete"), type_="check")
        batch.drop_column("report_digest")
        batch.drop_column("report_attempt")
