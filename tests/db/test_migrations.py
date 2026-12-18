from __future__ import annotations

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, inspect

from edgeforge.db import Base, current_revision, downgrade, head_revision, upgrade

TABLES = {"artifacts", "benchmark_results", "devices", "experiment_records", "jobs"}


def _tables(engine: Engine) -> set[str]:
    return set(inspect(engine).get_table_names()) - {"alembic_version"}


def test_fresh_database_has_no_revision(engine: Engine) -> None:
    assert current_revision(engine) is None


def test_upgrade_creates_all_tables(migrated: Engine) -> None:
    assert _tables(migrated) == TABLES
    assert current_revision(migrated) == head_revision(migrated)


def test_upgrade_is_idempotent(migrated: Engine) -> None:
    upgrade(migrated)
    assert current_revision(migrated) == head_revision(migrated)


def test_migrations_match_the_models(migrated: Engine) -> None:
    """If this fails, a model changed without a migration: add one."""
    with migrated.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        diff = compare_metadata(context, Base.metadata)
    assert diff == []


def test_downgrade_to_base_and_back(migrated: Engine) -> None:
    downgrade(migrated, "base")
    assert _tables(migrated) == set()
    assert current_revision(migrated) is None
    upgrade(migrated)
    assert _tables(migrated) == TABLES


def test_check_constraints_exist(migrated: Engine) -> None:
    names = {c["name"] for c in inspect(migrated).get_check_constraints("jobs")}
    assert {
        "ck_jobs_status_valid",
        "ck_jobs_attempts_within_max",
        "ck_jobs_lease_complete",
        "ck_jobs_running_has_lease",
        "ck_jobs_report_complete",
        "ck_jobs_report_digest_format",
    } <= names


def test_downgrade_one_step_and_back(migrated: Engine) -> None:
    head = head_revision(migrated)
    downgrade(migrated, "-1")
    assert current_revision(migrated) == "0002"
    assert "experiment_records" not in _tables(migrated)
    upgrade(migrated)
    assert current_revision(migrated) == head


def test_downgrade_0002_and_back(migrated: Engine) -> None:
    head = head_revision(migrated)
    downgrade(migrated, "0001")
    assert current_revision(migrated) == "0001"
    assert "report_digest" not in {c["name"] for c in inspect(migrated).get_columns("jobs")}
    names = {c["name"] for c in inspect(migrated).get_check_constraints("jobs")}
    assert "ck_jobs_running_has_lease" in names
    assert "ck_jobs_report_complete" not in names
    upgrade(migrated)
    assert current_revision(migrated) == head
