# 0039. Collecting a frozen protocol on a machine in daily use

- Status: Accepted
- Date: 2026-12-18
- Deciders: Sahana

## Context

H1's data comes from three devices, one of which is Sahana's laptop: her daily machine,
with Chrome and other applications open. P1-H1 (ADR 0038) required "no other heavy
work", and the Phase 1 gate showed what background load does: the first laptop run
failed at a p50 CV of 16.8%, the second passed at 2.67%, about a 40% swing in latency.
Sahana asked (18 Dec) that collection adapt to the machine rather than ask her to
close anything: interleave configurations, record load, power and the busiest processes
per repeat, re-measure noisy cells and flag those still noisy, and wait when memory is
low instead of exiting. Records must also prove which protocol they were taken under,
and collection must resume after an interruption.

## Decision

- **Protocol P2-H1 supersedes P1-H1** before any data exists. It records conditions
  instead of requiring them, fixes a seeded random order (`random.Random(20261218)` over
  the configurations sorted by key, every thread count in one run), waits for memory
  with backoff (30 s doubling to 10 min, at most 2 h, then stops; a rerun resumes), and
  adds a sensitivity analysis without busy variants (any repeat with background CPU
  above 25%, or on battery). Data, splits, workloads and the primary analysis are
  unchanged.
- **`edgeforge experiment collect P2-H1 --device-name <holdout name>`** carries it out
  (`edgeforge.research.collect`). The collector refuses a superseded protocol and a
  protocol file whose SHA-256 differs from the value pinned in code (a test checks the
  pin and that the constants match the protocol's text).
- **Per-repeat conditions** (`edgeforge.research.environment.RepeatEnvironment`): the
  runner callable of `run_benchmark` is wrapped so a process sweep runs just before
  each repeat's child starts and just after it exits. Other processes' CPU time gained
  in between gives `background_cpu` and the five busiest names; system CPU counters
  give `system_cpu`; psutil gives power source, battery charge and free memory. The
  sweeps sit outside the timed loop, so observing adds no load to it. The benchmark's
  own processes never appear in either sweep. Processes born and gone within a repeat
  are missed, so background load is a lower bound.
- **Experiment attempts** get a table, `experiment_records` (migration 0003,
  `edgeforge.db.experiments.ExperimentStore`). One row per attempt: protocol id and
  file hash, holdout device name, device id and fingerprint, configuration key, model,
  backend and runtime version, role (`initial` or `remeasure`), status (`measured`
  with its benchmark result, or `failed` with its error), the per-repeat conditions,
  the p50 CV, `noisy`, and `used`, the one result per variant the analysis takes.
  CHECK constraints keep a measured row tied to its result and only measured rows used.
- **Resume and failure rules** come from the stored attempts alone (`pending`): a
  variant is settled once a row is used; a failed attempt is retried once; a noisy
  initial result is re-measured with 10 repeats (two tries), and if both fail the noisy
  5-repeat result is used and flagged. Unexpected exceptions stop the run instead of
  using up a variant's attempts.
- **Same machine, same versions.** Before collecting, stored attempts for the device
  name must have this fingerprint and every backend's installed version; one machine
  cannot collect under two device names. Otherwise collection refuses and says to use a
  new database, as the protocol requires.

## Consequences

- The laptop collects while in use, and the analysis can measure how much background
  load mattered instead of assuming it away.
- Every number in the analysis can be traced to a protocol hash, a configuration key
  and the conditions of each repeat.
- Process names are stored in the local database. They stay on the machine that
  collected them; anything shared (a technical report) uses aggregates.
- `experiment status` shows progress per device without reading the data itself.
- The environment documents are validated on read but are not a registered contract
  yet: nothing outside the database reads them. They become one if collected data is
  exported.

## Alternatives considered

- **Pause while the machine is busy.** Rejected: on a daily machine collection might
  never finish, and the threshold would be arbitrary. Recording load and analysing it
  is more informative.
- **Interleave repeats across configurations** (repeat 1 of everything, then repeat 2).
  Better against slow drift, but a variant's repeats would then span the whole
  collection, so its CV would measure hours of changing conditions rather than
  repeatability, and the 5%-CV re-measure rule would lose its meaning. A random
  configuration order spreads drift across configurations instead.
- **Sample load continuously during the repeat.** A sampler thread sweeping processes
  every second would itself load the CPU during the timed loop. Two sweeps outside it
  measure the same CPU time exactly.
- **Store attempts as a JSON column on `benchmark_results`.** Failed attempts have no
  result, and resume needs to query by protocol, device and configuration; a table
  does both.

## Revisit when

- Collected data is exported or shared: register the environment as a contract.
- A device has many short-lived background processes: add a continuous low-rate
  system CPU sample to bound what the sweeps miss.
- A protocol other than H1's needs collection: generalise `CollectionProtocol` beyond
  the H1 configuration space.
