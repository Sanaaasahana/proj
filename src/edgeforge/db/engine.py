"""Create SQLAlchemy engines for SQLite (local mode) and PostgreSQL (server mode)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.pool import ConnectionPoolEntry

SUPPORTED_BACKENDS: Final = ("sqlite", "postgresql")
SQLITE_BUSY_TIMEOUT_MS: Final = 5_000


class UnsupportedDatabaseError(ValueError):
    """The database URL names a backend EdgeForge does not support."""


def sqlite_url(path: Path) -> URL:
    """Return a SQLite URL for a database file, creating its parent directory."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return URL.create("sqlite+pysqlite", database=str(path))


def _configure_sqlite(dbapi_connection: DBAPIConnection, _record: ConnectionPoolEntry) -> None:
    cursor = dbapi_connection.cursor()
    try:
        # SQLite ignores foreign keys unless asked, per connection.
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
        cursor.execute("PRAGMA journal_mode")
        mode = cursor.fetchone()
        # WAL lets readers proceed during a write; not available for in-memory databases.
        if mode is not None and str(mode[0]).lower() != "memory":
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("PRAGMA synchronous = NORMAL")
    finally:
        cursor.close()


def make_engine(url: str | URL, **kwargs: object) -> Engine:
    """Create an engine with the settings EdgeForge relies on.

    SQLite: foreign keys enforced, WAL journal for file databases, a busy timeout so
    concurrent writers wait instead of failing at once. PostgreSQL: connections are
    checked before use, so a restarted server does not break the pool.
    """
    parsed = make_url(url)
    backend = parsed.get_backend_name()
    if backend not in SUPPORTED_BACKENDS:
        msg = f"unsupported database {backend!r}; use one of {', '.join(SUPPORTED_BACKENDS)}"
        raise UnsupportedDatabaseError(msg)
    if backend == "postgresql":
        kwargs.setdefault("pool_pre_ping", True)
    engine = create_engine(parsed, **kwargs)
    if backend == "sqlite":
        event.listen(engine, "connect", _configure_sqlite)
    return engine
