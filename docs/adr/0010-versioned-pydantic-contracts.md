# 0010. Versioned data contracts as Pydantic models with JSON Schema

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Four formats tie the system together and outlive any one release: the benchmark
manifest and result, the deployment spec (user-written YAML), the Model Passport, and
the agent job protocol. Files written by one version must load in later versions, and
the web UI, agents and other tools need to validate them too.

## Decision

We will define each contract as a Pydantic v2 model that forbids unknown fields and
carries a `schema_version` integer. JSON Schema files are generated from the models,
committed under `schemas/`, and CI fails if they are out of date. Each contract has
round-trip tests (load, dump, load gives an identical object) and keeps fixtures of every
released version, which must keep loading. A breaking change bumps `schema_version`
and ships a migration from the previous version. The benchmark manifest and the job
protocol are frozen at the end of Phase 1; the deployment spec and the Model Passport at
the end of Phase 4.

## Consequences

- Validation errors name the exact field, for users and for agents.
- Rejecting unknown fields catches typos in hand-written YAML, at the cost of needing a
  schema version bump to add a field that older readers must ignore.
- Non-Python consumers validate against the committed JSON Schema.

## Alternatives considered

- **Plain dataclasses with hand-written validation**: more code and no schema export.
- **Protocol Buffers**: compact and versioned, but awkward for hand-written YAML and
  adds a code generation step.

## Revisit when

Not expected.
