# H6. ForgeSearch v0: does guided search beat random search at an equal budget?

- Registered: 2026-12-15
- Supersedes: H3 (defines how searches that find no feasible configuration are scored)

## Question

With the same number of on-device benchmarks, does ForgeSearch v0 (Optuna TPE) find
better feasible configurations than random search, and at what time and compute cost?

## Settings and units of analysis

- Search space: backend, precision, input resolution and thread count, per device.
- Each (device, evaluation workload) pair is searched with at least 10 seeds per method;
  the number of seeds, the budget and the workloads are fixed in the protocol.
- Unit of analysis: the (device, workload) pair, with each method's result reduced to
  its median over seeds. Seeds are not independent units.
- Search settings are tuned only on tuning workloads; evaluation workloads are used
  once, for the reported run.

## Scoring searches that find nothing

A seed whose search finds no feasible configuration within the budget is an
unsuccessful search. It is never dropped and never given an invented objective value.
For each (device, workload) pair, the outcomes of all seeds of both methods are ranked
together from best to worst objective, and every unsuccessful search shares the worst
rank (ties take their average rank). Each method's score for the pair is its median
rank over seeds. If every seed of both methods is unsuccessful, the pair contributes a
difference of zero and is counted and reported.

## Primary outcomes and success thresholds

- Search outcome, scored by rank as above: ForgeSearch better than random search
  (lower median rank), with Holm-corrected p below 0.05 (paired Wilcoxon on per-pair
  rank differences across workload pairs, per device).

## Secondary outcomes (reported, no pass threshold)

- Optimality gap: distance of the best feasible objective from the true optimum, which
  is computed by exhaustive search where the space is small enough.
- Feasible-search success rate: share of seeds that find any feasible configuration
  within the budget.
- Best feasible objective among successful searches only, as a sensitivity analysis
  alongside the rank-based primary outcome.
- Benchmarks used until the first feasible configuration.
- Optimisation time (wall clock) and compute cost: device-seconds spent benchmarking
  plus optimiser CPU-seconds.

## Baselines

Random search over the same space, with the same budget, the same seeds list and the
same feasibility checks.

## Analysis

Per device: paired Wilcoxon across workload pairs on per-pair medians, Holm-corrected
across the primary comparisons; effect sizes as in the shared rules; success rate with
a 95% interval over seeds, per pair. Pooled results across devices are descriptive.

## Data

Wave 1 devices, tuning and evaluation workloads as fixed in the protocol.
