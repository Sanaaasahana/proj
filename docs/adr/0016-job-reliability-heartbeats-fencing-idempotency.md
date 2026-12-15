# 0016. Job reliability: device heartbeats, fenced leases and idempotent reports

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Revision 4 of the plan requires, from Phase 1 on: heartbeats every 15 seconds with a
device shown offline after 3 misses; 60-second job leases renewed by progress
heartbeats, with the agent and attempt number as a fencing token; and idempotent
result submission. Agents sit behind home routers on flaky links (ADR 0007), so a
report may arrive twice (the agent retries after a timeout whose response was lost),
late (after its lease was reclaimed) or never. The Phase 1 gate checks that a device
missing 3 heartbeats shows offline, an expired lease returns its job, a stale attempt
cannot report, and a repeated submission changes nothing.

## Decision

We will keep two separate signals:

- **Device heartbeat** (`AgentHeartbeat`, every 15 s, busy or idle) updates the
  device's `last_seen_at`. A device is offline when its last contact is more than
  45 s old (3 intervals). Any contact counts: a job claim by the device's agent also
  refreshes it. The heartbeat does not renew leases.
- **Lease renewal** (`LeaseRenewal`, carrying progress) extends one job's lease.
  Every lease-holder operation (renew, complete, fail) is a single conditional
  `UPDATE` that matches job id, status `running`, lease owner and attempt number, so
  a stale claimant, including the same agent on an older attempt, changes nothing.

Reports are idempotent by **attempt plus report digest**. When a report is recorded,
the job stores the attempt and the SHA-256 of the report's canonical JSON. A later
report from a claimant that no longer holds the job is classified as:
`DUPLICATE` (same attempt, same digest: accepted, nothing changes), `CONFLICT` (same
attempt, different content: refused), or `REJECTED` (any other attempt, or a
cancelled or unknown job). The agent may forget a report once it is `RECORDED` or
`DUPLICATE`.

## Consequences

- Retrying a report is always safe for the agent, so it can retry until it gets an
  answer.
- A late report that arrives after the lease expired but before the job was
  reclaimed is still accepted: the work is done and throwing it away would waste a
  device run.
- Only the most recent recorded report is remembered per job. If attempt 1 failed
  and attempt 2 later reported, a resend of attempt 1's report is `REJECTED` rather
  than `DUPLICATE`; either way nothing changes.
- An offline device's running jobs still wait for their 60 s leases to expire before
  being requeued; going offline does not by itself cancel work.
- One new migration (0002) adds `report_attempt` and `report_digest` to `jobs`.

## Alternatives considered

- **One heartbeat for both device liveness and leases**: simpler wire format, but an
  agent with several jobs could keep a hung job alive just by being reachable.
- **A client-generated idempotency key per request**: needs a separate table of
  seen keys; the attempt number already identifies the submission, and the digest
  detects conflicting content.
- **Treat any report after lease expiry as stale**: safer in theory, but it discards
  finished measurements for no benefit, since fencing still protects newer attempts.

## Revisit when

Agents run several jobs at once on one device and need per-job liveness beyond lease
renewal, or the server is replicated and clocks across instances can disagree.
