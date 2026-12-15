# 0004. PostgreSQL in server mode, SQLite in local mode, one schema

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

The hosted server has several users, workers and device agents writing concurrently,
and needs row locking for the job queue (ADR 0006). Local mode (ADR 0002) should install
with one command and need no database server.

## Decision

We will use PostgreSQL in server mode and SQLite in local mode, through one set of
SQLAlchemy 2 models and one chain of Alembic migrations. CI runs the database tests on
both. Code may use a PostgreSQL-only feature only behind a function with an equivalent
SQLite path and tests for both. Timestamps are stored in UTC.

## Consequences

- One schema and one migration history to maintain.
- Some SQL must avoid dialect-specific features or branch explicitly; SQLite has no
  `SELECT ... FOR UPDATE SKIP LOCKED`, so local mode serialises writers instead, which
  is fine for a single machine.
- SQLite schema changes need Alembic batch mode for column alterations.

## Alternatives considered

- **PostgreSQL everywhere**: one dialect, but local mode would need a database server.
- **SQLite everywhere**: no concurrent writers or row-level locks for a multi-user
  server.
- **A document store**: results and manifests are relational (devices, models, jobs,
  results), and SQL queries are what the planner and reports need.

## Revisit when

Not expected.
