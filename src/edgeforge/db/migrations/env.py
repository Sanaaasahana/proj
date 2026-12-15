"""Alembic environment. Uses the engine passed in by ``edgeforge.db.migrate``."""

from __future__ import annotations

from alembic import context
from sqlalchemy import Engine

from edgeforge.db import models  # noqa: F401 - register tables on Base.metadata
from edgeforge.db.base import Base

config = context.config
engine = config.attributes.get("engine")
if not isinstance(engine, Engine):
    msg = "run migrations through edgeforge.db.migrate, which supplies the engine"
    raise RuntimeError(msg)

with engine.connect() as connection:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        # SQLite cannot ALTER most things in place; batch mode rebuilds the table.
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()
