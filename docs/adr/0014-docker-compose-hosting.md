# 0014. Self-hosting with Docker Compose and Caddy

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Sahana will host EdgeForge herself, either on a machine at home or on a small cloud
server (not decided yet). The deployment has to come up with one command and be backed
up and restored easily.

## Decision

We will ship a Docker Compose deployment with these services: API with the built UI,
worker, PostgreSQL, MinIO, and Caddy as the reverse proxy with automatic TLS
certificates. A backup and restore script covers the database and the object store.
Device agents run outside Compose on each lab machine and connect out to the server
(ADR 0007), so the choice of home or cloud hosting does not affect them.

## Consequences

- `docker compose up` on a clean Ubuntu machine gives a working instance with TLS (the
  Phase 2 gate checks exactly this).
- One server node only; no high availability.
- Vendor compiler containers (ADR 0009) run on the compile host, not in this stack.

## Alternatives considered

- **Kubernetes**: far more to operate than one node needs.
- **A managed platform**: ties a self-hostable tool to one provider and its pricing.

## Revisit when

More than one server node is needed.
