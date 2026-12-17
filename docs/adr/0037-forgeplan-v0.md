# 0037. ForgePlan v0: exhaustive planning over profiled variants

- Status: Accepted
- Date: 2026-12-17
- Deciders: Sahana

## Context

ForgePlan turns hard limits into a choice of variant, or says why it cannot (H5). With
`edgeforge profile` (ADR 0036), each device now has measured records for every model
file, backend, precision and thread setting it ran. H5 fixes three verdicts (feasible,
infeasible, insufficient evidence) and requires exact answers against an exhaustive
oracle. Its minimal relaxation is "minimal under the measure defined in the deployment
spec semantics", which no document defined yet. The deployment spec (ADR 0010 draft)
has hard constraints but no permitted degradations, and it limits end-to-end, workload
level numbers that a single benchmark does not measure.

## Decision

- **Plan spec, schema v1** (`edgeforge.contracts.plan.PlanSpec`, `schemas/plan-spec.v1`).
  - Hard `limits` per metric. Any benchmark metric works except the run-condition ones
    (temperature, throttling), and so do `coco_map50_95` and `coco_map50`.
  - Each metric has a fixed good direction: latency, memory and load time are maxima;
    throughput and accuracy are minima.
  - One `objective` metric, an ordered list of bounded `degradations`
    (`{metric, to}`: a limit in the spec, and the loosest value it may take), and
    optional `pareto` metrics (default: the objective, then every limit).
- **Accuracy evidence, schema v1** (`QualityEvidence`). Benchmarks do not measure
  accuracy, so accuracy is given per exact model file (by hash) from evaluation runs.
  Backend-level numeric differences are not modelled in v0.
- **Candidates** are a device's stored records, the latest per conditions hash.
  `edgeforge plan SPEC --db DB [--device-id] [--quality FILE] [--variants-dir DIR]`
  names files after curated models, and FP16/INT8 copies after their source (from the
  quantization records).
- **Evidence semantics.** A value equal to a limit meets it. A missing or
  `not_measured` value neither meets nor breaks a limit. A variant that breaks one
  limit on evidence is out, whatever else is missing.
- **Verdicts** (H5):
  - **feasible**: some variant meets every limit. The plan is the best on the
    objective (ties go to the label that sorts first), and the Pareto front of the
    feasible variants is listed.
  - **insufficient evidence**: nothing is proven feasible, but some variant breaks no
    limit and lacks a measurement. Those variants and what they lack are listed, and
    no relaxation is proposed.
  - **infeasible**: every variant breaks a limit on evidence.
- **Minimal relaxation** (the measure H5 refers to) is a ladder.
  - Rung `k` is used only if relaxing rungs `1..k-1` to their bounds makes nothing
    feasible.
  - Among the variants feasible with rungs `1..k` at their bounds, each needs every
    rung moved to exactly its own value, or not at all. The relaxation chosen
    minimises the amount on rung `k`, then `k-1`, and so on to rung 1: the least
    preferred concession is the smallest.
  - It is reported in the spec's terms ("allow latency_ms_p95 <= 17 instead of 8"),
    with the variants it makes feasible.
- **Exhaustive by design.** Every variant is checked. The test suite holds an
  independent oracle: it enumerates every combination of relaxed values instead of
  following the ladder. On 600 seeded random specs, the planner matches it on the
  verdict, the optimum, the relaxation and the Pareto front.
- Exit status of `edgeforge plan` is 0 only when a plan is returned.

## Consequences

- Planning works now on profiled records. The H5 experiment still needs its frozen
  protocol and the wave 1 sweep data.
- The plan spec is per device and per benchmark metric. Mapping a deployment spec
  (streams, per-frame end-to-end latency, power) onto it is the next ForgePlan step.
- Accuracy comes from outside the database. A plan on accuracy is only as good as the
  evidence file, and a model file with no entry is "no evidence", never zero.
- Records measured under different protocols (repeats, runs) are separate candidates
  with distinct labels.

## Alternatives considered

- **CP-SAT or MILP.** It is exact as well, but it needs a solver dependency and
  hand-built infeasibility explanations, for candidate sets of hundreds where
  enumeration is instant. Revisit for multi-stage pipelines.
- **Weighted-sum relaxation** (relative change times a weight). It needs weights users
  would have to invent. The ladder uses the order they already gave.
- **Extend the deployment spec now.** Its limits are workload-level numbers that no
  benchmark measures yet, so the planner would have to guess.

## Revisit when

- Pipelines (several models per device) or multi-device plans make the candidate set
  a product of sets too large to enumerate.
- Predicted results (ForgePredict) become candidates. Their intervals then decide
  between feasible and insufficient evidence.
