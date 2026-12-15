# 0024. Agent v0 with a local database control plane

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Phase 1 needs the agent running on the laptop and the Raspberry Pi so that real
benchmarks can be measured there: register the device, send heartbeats, claim jobs
under fenced leases, run them and report idempotently (ADR 0016). The agent is meant
to talk to the server over outbound HTTPS (ADR 0007), but the server arrives in
Phase 4.

## Decision

- The agent (`edgeforge.agent.worker.Agent`) talks only to a `ControlPlane` interface
  in the agent protocol's own messages: register, heartbeat, next job, renew, report,
  fetch artifact. The HTTPS client will implement it in Phase 4 without touching the
  agent.
- Until then, `LocalControlPlane` implements it directly on the job database
  (`JobQueue`, `DeviceRegistry`) and the local artifact store. A machine can use SQLite
  on its own disk, or the lab machines can share one PostgreSQL database.
  - Devices are registered by fingerprint hash (`DeviceRegistry.register`):
    registering again keeps the device id and refreshes the stored fingerprint.
  - Each agent process gets a new agent id, which is the lease owner, so a restarted
    agent never holds a lease from before its restart.
  - Each poll also returns expired leases to the queue, since no server does it yet.
  - A claimed job whose payload is not a valid assignment is failed at once as
    `invalid_job` and never retried.
  - Database errors become `ControlPlaneError`, which the agent retries, so they never
    kill its threads.
- `ArtifactRef.url` is now optional (null): local mode serves artifacts by digest.
  Every existing version 2 document stays valid.
- The agent runs one job at a time:
  - Artifacts are cached by digest and their hash and size are checked before use. A
    bad cache entry is fetched again, and an unverified download is never kept.
  - A lease-renewal thread runs while the job does; heartbeats run on their own
    thread, busy or idle.
  - Cancellation or a lost lease stops the benchmark before its next repeat. A running
    repeat is bounded by the job's limits.
  - Reports are retried with backoff (5 tries) unless refused for good.
- Failure codes and whether they are retryable:

  | Failure | Code | Retryable |
  | --- | --- | --- |
  | Timeout | `timeout` | yes |
  | Crash | `crashed` | yes |
  | Memory limit | `memory_limit` | no: same model, same limit |
  | Task error | `task_error` | no |
  | Unsupported backend or manifest | `unsupported` | no |
  | Hash mismatch | `checksum_mismatch` | yes |
  | Bad download | `download_failed` | yes |
  | Cancelled | `cancelled` | no |
  | Lost lease or the agent stopping | `agent_error` | yes |
- CLI:
  - `edgeforge db upgrade --db URL|FILE`
  - `edgeforge jobs submit --db ... --store DIR MANIFEST MODEL`
  - `edgeforge jobs show --db ... JOB_ID`
  - `edgeforge agent run --db ... --store DIR [--once]`

## Consequences

- The laptop and the Pi can measure now, with the same agent code that will later talk
  to the server.
- Local mode gives every agent direct database access, which is only acceptable on
  Sahana's own lab network. It must not be offered to other people's devices: they
  get the HTTPS control plane with revocable agent tokens (ADR 0007, ADR 0013).
- Results stay in the job row (`jobs show`). Copying them into `benchmark_results` is
  the server's job and arrives with it.

## Alternatives considered

- **Build a minimal HTTP server now**: it would duplicate Phase 4 work and need the
  security design (pairing, tokens) to be done first.
- **Run benchmarks only through `edgeforge bench run`**: no queue, leases or reports,
  so the agent protocol would go untested until Phase 4.

## Revisit when

- The Phase 4 server ships: add the HTTPS control plane and restrict local mode to
  development.
- More than one job at a time per device is needed (`max_concurrent_jobs`).
