"""Database fixtures: every test runs on SQLite, and on PostgreSQL when one is available.

Set ``EDGEFORGE_TEST_POSTGRES_URL`` (for example
``postgresql+psycopg://postgres:postgres@localhost:5432/postgres``) to run the PostgreSQL
cases. Each test gets its own freshly created database. CI also sets
``EDGEFORGE_REQUIRE_POSTGRES=1`` on Linux, which turns a missing URL into an error so the
PostgreSQL cases cannot be skipped silently.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url

from edgeforge.db import make_engine, sqlite_url

POSTGRES_URL = os.environ.get("EDGEFORGE_TEST_POSTGRES_URL", "")
REQUIRE_POSTGRES = os.environ.get("EDGEFORGE_REQUIRE_POSTGRES") == "1"


def _postgres_engine() -> Iterator[Engine]:
    if not POSTGRES_URL:
        if REQUIRE_POSTGRES:
            pytest.fail("EDGEFORGE_REQUIRE_POSTGRES=1 but EDGEFORGE_TEST_POSTGRES_URL is unset")
        pytest.skip("set EDGEFORGE_TEST_POSTGRES_URL to run PostgreSQL tests")
    admin = make_engine(POSTGRES_URL, isolation_level="AUTOCOMMIT")
    name = f"edgeforge_test_{uuid.uuid4().hex}"
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    engine = make_engine(make_url(POSTGRES_URL).set(database=name))
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture(params=["sqlite", "postgresql"])
def engine(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Engine]:
    """An empty database, never migrated."""
    if request.param == "sqlite":
        eng = make_engine(sqlite_url(tmp_path / "edgeforge.db"))
        try:
            yield eng
        finally:
            eng.dispose()
    else:
        yield from _postgres_engine()


@pytest.fixture
def migrated(engine: Engine) -> Engine:
    """A database upgraded to the latest migration."""
    from edgeforge.db import upgrade  # noqa: PLC0415

    upgrade(engine)
    return engine
