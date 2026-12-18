# 0041. Basic runtime adaptation: window verdicts, a bounded ladder, explicit events

- Status: Accepted
- Date: 2026-12-18
- Deciders: Sahana

## Context

Plan revision 4 fixed the constraint semantics: hard limits, permitted degradations, and
a runtime violation ladder. H7 defines how runtime violations are counted: windows of W
seconds, a window violated when any hard limit breaks, unmeasured memory reported as
unevaluated and never as met, and violation-seconds per 10 minutes. The 18 Dec plan
asked for basic runtime adaptation built on that: sliding-window violation detection,
an ordered and bounded degradation ladder, and explicit violation events with
violation-seconds.

## Decision

- **Windows** (`edgeforge.runtime.windows`): consecutive, non-overlapping windows of W
  seconds of stream time. Each window is judged on its own frames:
  - latency p95 against `latency_p95_ms`;
  - frames emitted per expected stream against `min_fps_per_stream`;
  - the share of dropped frames, when a permitted share is given;
  - peak resident memory against `memory_budget_mb`. It is read in MiB, the unit of
    the `peak_rss_mb` metric it is planned against.
  - A quantity with no reading in the window is unevaluated. A window with no frames
    at all is a stall: zero throughput, so violated.
- **Ladder** (`edgeforge.runtime.adapt`): full rungs from full quality to most degraded,
  at most 16. Each rung is a complete configuration: variant, detect every n-th frame
  (n at most 8), shed normal streams.
  - Validation refuses a first rung that is not the full configuration, a rung that
    undoes an earlier degradation, a rung that repeats the one before it, and
    duplicate names.
  - `ladder_from_spec` builds only what the spec permits, in a fixed order:
    1. cheaper prevalidated variants;
    2. sparser detection on the cheapest variant (every 2, 3, 4 frames by default);
    3. shedding normal streams, when any exist. Critical streams are never shed.
- **Controller:** judges each window as it closes, then decides. A decision applies
  from the next window, so every window is judged under one rung.
  - **Degrade** after `degrade_after` consecutive violated windows (default 1).
  - **Recover** one rung after `recover_after` consecutive windows (default 3) that met
    every check with headroom: latency and memory at most 0.8 x their limits.
    Throughput is excluded from headroom, because a stream cannot exceed its input
    rate. A window with an unevaluated check never counts toward recovery or
    degradation.
  - **Ladder exhausted** is reported once per violation episode.
  - **Events:** violation started, violation ended (with the episode's length,
    including a run that ends mid-violation), degraded, recovered, and ladder
    exhausted. Each carries the running violation-seconds.
  - `adaptive=False` judges and accounts without moving: the static baseline of H7.
- **Command:** `edgeforge runtime replay TRACE --spec SPEC --window W [--variant ...]
  [--static]` judges a recorded JSON-lines frame trace. It writes events and a summary
  with violation-seconds per 10 minutes. Exit status is 1 when any window was
  violated. Because the trace is fixed, its ladder moves are the decisions the
  controller would take, not their effect.

## Consequences

- The accounting H7 needs exists before its protocol is frozen. The protocol can fix
  W, the hysteresis and the headroom, and cite this code.
- The controller is pure logic over frame observations, so it is tested with a
  simulated system: under a 2.5x slowdown from 20 s to 60 s, the static deployment
  has 40 violation-seconds and the adaptive one has 2, one window to react. It
  recovers 6 s after the load ends.
- Executing rung changes (swapping sessions, tracking between detections, stopping
  streams) belongs to the full runtime of Phase 5. This decides what to change, and
  the runtime carries it out.

## Alternatives considered

- **Overlapping sliding windows for the verdicts.** One bad second would then count in
  several windows, and violation-seconds would no longer mean what H7 defines.
  Hysteresis over consecutive windows gives the sliding behaviour for decisions
  instead.
- **Jumping several rungs at once in proportion to the overshoot.** That reacts faster,
  but the gain per rung is unknown until measured. One rung per window is
  predictable, and ForgePredict can inform bigger steps later.
- **Counting unevaluated memory as met.** H7 forbids it: a budget that cannot be
  measured is reported as such.

## Revisit when

- The full runtime measures real switching costs: account the switch itself (a
  window spanning a session swap) and consider a minimum dwell time per rung.
- H7's protocol fixes W, hysteresis or headroom differently: change the defaults to
  match.
- Power budgets become measurable on a device: add a power check per window.
