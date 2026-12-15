# Pre-registered hypotheses

Each entry is written before its experiment runs. Status is `Draft` until Sahana agrees
the threshold, then `Registered` in its own commit; after that an entry is never edited.
A changed hypothesis is a new entry that names the one it replaces. Results link back
to their entry and are reported whatever the outcome.

Template:

```text
## H<n>. <component>: <one-line question>
- Status: Draft | Registered (commit) | Reported (link)
- Question:
- Metric:
- Comparison and test:
- Success threshold:
- Data: which split registry datasets and holdouts
- Conditions: in-distribution and shifted conditions reported separately
```

## H1. ForgePredict v0: does it predict latency on hardware and models it has not seen?

- Status: Draft
- Question: trained on the wave 1 sweep, how accurate are latency predictions for a
  held-out model family and for a held-out device (leave one device out)?
- Metric: median absolute percentage error of p50 latency; empirical coverage of the
  90% conformal intervals.
- Comparison and test: against a per-device FLOPs-scaling baseline; paired Wilcoxon
  across models, Holm-corrected; intervals by cluster bootstrap over devices.
- Success threshold (draft): error at most 20% on the held-out family and at most 30%
  on the held-out device, and lower than the baseline; coverage between 85% and 95%.
- Data: sweep results; holdouts from the split registry.
- Conditions: seen vs unseen family; seen vs unseen device; cold vs hot thermal state.

## H2. ForgePlan v0: are its feasibility answers exact?

- Status: Draft
- Question: does the planner agree with exhaustive search on whether a deployment spec
  is feasible, and is its chosen plan optimal?
- Metric: agreement rate with brute force; hard-constraint violations among returned
  plans.
- Comparison and test: brute force on the same candidate space.
- Success threshold (draft): agreement on all of 50 random specs; zero returned plans
  that break a hard constraint.
- Data: generated specs over measured configurations only.
- Conditions: feasible and infeasible specs reported separately.

## H3. ForgeSearch v0: does guided search beat random search at equal budget?

- Status: Draft
- Question: with the same number of on-device benchmarks, does Optuna (TPE) find better
  feasible configurations than random search?
- Metric: objective value of the best feasible configuration found; benchmarks used
  until the first feasible one.
- Comparison and test: paired Wilcoxon across workloads and devices, Holm-corrected;
  effect size reported.
- Success threshold (draft): better median objective with corrected p below 0.05.
- Data: wave 1 devices; tuning split only.
- Conditions: each device reported separately as well as pooled.

## H4. Adaptive runtime: does adaptation reduce constraint violations under contention?

- Status: Draft
- Question: under CPU contention, does the adaptive runtime (variant switching and
  detection-rate adaptation with hysteresis) keep the deployment within its constraints
  for longer than the best static configuration?
- Metric: violation-seconds per 10 minutes of video; quality on the labelled video.
- Comparison and test: against the best static configuration chosen with hindsight;
  cluster bootstrap over devices.
- Success threshold (draft): at least 30% fewer violation-seconds, with the 95% interval
  excluding zero, and quality within the deployment spec's permitted degradation.
- Data: labelled video not used for tuning.
- Conditions: tuned scene types vs unseen scene types reported separately.
