from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text

from edgeforge.db import UnsupportedDatabaseError, make_engine, sqlite_url


def test_sqlite_pragmas(tmp_path: Path) -> None:
    engine = make_engine(sqlite_url(tmp_path / "a" / "b" / "x.db"))
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000
    engine.dispose()
    assert (tmp_path / "a" / "b" / "x.db").exists()


def test_in_memory_sqlite_works() -> None:
    engine = make_engine("sqlite+pysqlite:///:memory:")
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "memory"


@pytest.mark.parametrize("url", ["mysql://u@h/db", "oracle://u@h/db"])
def test_unsupported_databases_are_rejected(url: str) -> None:
    with pytest.raises(UnsupportedDatabaseError, match="unsupported database"):
        make_engine(url)
