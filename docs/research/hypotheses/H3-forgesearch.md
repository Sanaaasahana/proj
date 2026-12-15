# H3. ForgeSearch v0: does guided search beat random search at an equal budget?

- Registered: 2026-12-15
- Supersedes: none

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

## Primary outcomes and success thresholds

- Best feasible objective found within the budget: ForgeSearch better than random
  search in median, with Holm-corrected p below 0.05 (paired Wilcoxon across workload
  pairs, per device).

## Secondary outcomes (reported, no pass threshold)

- Optimality gap: distance of the best feasible objective from the true optimum, which
  is computed by exhaustive search where the space is small enough.
- Feasible-search success rate: share of seeds that find any feasible configuration
  within the budget.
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
