# H5. ForgePlan v0: are its feasibility answers, plans and relaxations exact?

- Registered: 2026-12-15
- Supersedes: H2 (adds a separate "insufficient evidence" verdict)

## Question

Does ForgePlan v0 give exactly the answers of an independently implemented exhaustive
search on whether a deployment spec is feasible, which plan is optimal, and what the
minimal relaxation of an infeasible spec is, including at constraint boundaries and
when evidence is missing?

## Settings and units of analysis

- **Oracle:** a separate exhaustive-search implementation that enumerates every
  candidate configuration and evaluates every constraint and the objective directly.
  It shares no planning code with ForgePlan, only the data contracts, and lives in the
  test suite.
- **Spec sets** (unit: one spec):
  - 50 random specs over measured configurations, generated with a seed fixed in the
    protocol;
  - a boundary suite: limits exactly equal to a measured value, just above and just
    below it, ties in the objective, and empty candidate sets;
  - a missing-evidence suite: configurations without a measurement for a constrained
    metric, or with a `not_measured` value.

## Verdicts

Evidence means measured benchmark results; a metric that is missing or recorded as
`not_measured` is no evidence. Every spec gets exactly one of three verdicts:

- **Feasible:** at least one candidate satisfies every hard constraint on evidence.
- **Infeasible:** every candidate breaks at least one hard constraint on evidence; no
  missing measurement could change that.
- **Insufficient evidence:** no candidate is proven feasible, and at least one
  candidate is not proven infeasible because a measurement a constraint needs is
  missing. The planner lists those candidates and the missing measurements; it does not
  propose a relaxation, because one may not be needed.

## Primary outcomes and success thresholds

All must hold on every spec in every set:

- Verdict: the same one of the three verdicts as the oracle.
- Objective optimality: the plan's objective equals the oracle's optimum (relative
  tolerance 1e-9); when several plans tie, any of them is accepted.
- Missing measurements: for insufficient-evidence specs, the same set of candidates and
  missing measurements as the oracle.
- Minimal relaxation: for infeasible specs only, the proposed relaxation is minimal under
  the measure defined in the deployment spec semantics, and equal in size to the
  oracle's.
- Hard constraints: zero returned plans that break a hard constraint.
- Missing evidence: a configuration whose constrained metric is missing or not
  measured is never treated as satisfying or as breaking that constraint.

## Secondary outcomes (reported, no pass threshold)

Planner time per spec against the oracle's.

## Baselines

The oracle is the reference; there is no other baseline.

## Analysis

Counts of agreement per check, per verdict and per spec set; every disagreement is
listed with its spec. The missing-evidence suite includes specs whose verdict is each of
the three, so that insufficient evidence is never confused with infeasibility.

## Data

Measured configurations from the wave 1 sweep; specs generated as fixed in the protocol.
