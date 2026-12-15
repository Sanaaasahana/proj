# 0002. One core library, run as a hosted server or a local CLI

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

The goal is a tool people use, hosted by Sahana, not only a research report. Users of
a hosted tool need accounts, a web UI and a shared job queue. The same features (inspect,
benchmark, plan, compile, package) must also work on one machine without a server, for
development, for tests, and for people who keep models on their own hardware.

## Decision

We will build one core Python library (`edgeforge`) with no web dependencies, and two
ways to run it:

- **Server mode**: a FastAPI server and web UI on top of the core, with PostgreSQL, an
  object store, a job queue, workers and device agents.
- **Local mode**: a CLI and Python SDK calling the core directly, with SQLite and a
  local directory, and no server process.

The CLI and SDK expose the same operations in both modes; in server mode they talk to
the API with a token.

## Consequences

- Every feature is written once in the core and is testable without a server.
- The core must not import FastAPI, the web UI or server-only services. Server code
  lives in its own subpackage with its own optional dependencies, and when it arrives
  (Phase 2) a test will check that importing the core loads no server module.
- Two storage back ends (see ADR 0004 and ADR 0005) must both be tested in CI.

## Alternatives considered

- **Server only**: simpler, but forces anyone trying EdgeForge to run PostgreSQL and an
  object store, and makes unit tests depend on services.
- **CLI only**: cannot become the hosted tool that is the project's goal.

## Revisit when

Not expected.
