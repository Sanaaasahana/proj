# 0007. Device agents that connect out over HTTPS

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

The lab spans several machines (an Intel laptop, an RTX 5080 machine, a Raspberry Pi and
NPU hosts) on a home network. Later, other people may contribute their own devices.
Opening inbound ports on home networks is unsafe and often impossible.

## Decision

We will run a small Python agent on each lab machine. It registers its device
fingerprint and capabilities (for example `backend: tensorrt`, `device: cuda:0`) with
the server using an API token, long-polls for the next matching job, downloads the
job's artifacts and verifies their hashes, runs the job in a child process with time
and memory limits, and posts back a result or a structured failure. All traffic is
outbound HTTPS. Live telemetry from runtimes is posted the same way and pushed to the UI
with server-sent events.

## Consequences

- No inbound ports on any lab machine; works behind NAT and on mobile connections.
- Each agent holds a token that must be revocable; tokens are scoped to agent
  operations only.
- The job protocol (registration, claim, lease renewal, result, failure) is a versioned
  contract and is frozen at the end of Phase 1.

## Alternatives considered

- **Server connects to devices over SSH**: needs inbound access to every lab machine and
  stores SSH credentials on the server.
- **A VPN between server and lab**: works for Sahana's lab but not for other people's
  devices later, and adds a network dependency.
- **WebSockets instead of long polling and server-sent events**: two-way, but harder to
  run through proxies; not needed while control is one-way.

## Revisit when

Two-way control from the UI to a running device is needed.
