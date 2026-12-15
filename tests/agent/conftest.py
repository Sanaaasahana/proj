"""Local-mode fixtures: a migrated SQLite job database and an artifact store."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from edgeforge.db import make_engine, sqlite_url, upgrade
from edgeforge.storage.local import LocalArtifactStore


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Engine]:
    engine = make_engine(sqlite_url(tmp_path / "jobs.db"))
    upgrade(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def store(tmp_path: Path) -> LocalArtifactStore:
    return LocalArtifactStore(tmp_path / "store")
