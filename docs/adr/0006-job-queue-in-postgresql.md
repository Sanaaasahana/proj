# 0006. Job queue as a PostgreSQL table, pulled by workers and agents

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

The design document proposed Celery with Redis. In EdgeForge a benchmark job must run on
the one machine that owns the target device, and Sahana's lab machines sit behind a home
router, so the server cannot connect to them. Job volume is low (tens to thousands of
jobs a day, each seconds to minutes long). A job lost to a network drop or a crashed
device must come back, not disappear.

## Decision

We will keep jobs in a PostgreSQL table. Compile workers and device agents **pull** jobs
that match their device and capabilities, claiming them with
`SELECT ... FOR UPDATE SKIP LOCKED`. A claim is a lease with an expiry; the holder
renews it while working, and a job whose lease expires returns to the queue, up to a
maximum number of attempts. In local mode the same table lives in SQLite, where
claims are serialised by a write transaction.

## Consequences

- No Redis or Celery to deploy, monitor and back up; job state is transactional with
  the rest of the data.
- Pull fits agents that can only make outbound connections (ADR 0007).
- Polling adds latency of up to one poll interval; long polling keeps it low.
- Throughput is bounded by PostgreSQL row locking, far above expected load.

## Alternatives considered

- **Celery + Redis (design document)**: push-based routing to a specific device behind
  NAT is awkward, and it adds two services for a small load.
- **A hosted queue (SQS and similar)**: ties the self-hosted tool to a cloud provider.

## Revisit when

Job volume reaches thousands of jobs a minute.
