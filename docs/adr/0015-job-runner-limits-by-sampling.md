# 0015. Job runner enforces memory limits by sampling the process tree

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Every compile and benchmark runs in a child process with a wall-clock limit and a
memory limit, and must end in a structured result or a structured failure (Phase 0
gate). The runner must behave the same on Linux and on Windows, because Sahana's
development laptop may run either. Operating-system limits differ: `RLIMIT_AS` exists
only on POSIX and counts reserved virtual memory, which inference runtimes reserve in
large amounts without using; cgroups need Linux and usually root; Windows job objects
need a different code path.

## Decision

We will run each task as `python -m edgeforge.runner._child` in a fresh temporary
working directory with a minimal environment (no inherited secrets), and have the
parent poll the child every 20 ms by default with `psutil`. Each poll sums the resident
memory of the child and all its descendants. When the sum passes the limit, or the
wall-clock limit passes, the runner terminates the whole process tree, force-kills
anything still alive after a grace period, and returns `memory_exceeded` or
`timed_out`. Descendants left running after a task returns are killed too. The task's
result travels in a JSON file written atomically by the child, never through stdout,
and is capped at 16 MiB.

## Consequences

- One code path for Linux and Windows, tested on both in CI.
- Memory counts what a task really uses (resident memory), including processes it
  starts, so a task cannot escape the limit by forking.
- A task that allocates very fast can overshoot the limit by what it allocates within
  one poll interval before it is killed. Hard limits come from the job containers in
  ADR 0013, which will wrap this runner on the server.
- A descendant that starts and detaches between two polls can escape tracking; the
  container boundary covers this case on the server.

## Alternatives considered

- **`RLIMIT_AS` or `RLIMIT_DATA`**: exact and immediate, but POSIX-only and they reject
  runtimes that reserve large virtual address ranges.
- **cgroups v2**: exact and covers the whole tree, but Linux-only and needs privileges
  that a laptop install should not ask for.
- **Running the task in the parent process with threads**: cannot be killed safely and
  shares memory with the runner.

## Revisit when

The server runs jobs in containers; then the container's hard memory limit becomes the
primary control and this sampling becomes the reporting path.
