# 0012. Measure before predicting, and keep measured, predicted and simulated apart

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

The research components (ForgePredict, ForgePlan, the capacity simulator, ForgeSearch,
ForgeRoute) all depend on benchmark data. The design document requires measured,
predicted and simulated results to be kept distinct and forbids presenting hypothetical
numbers as results. Laptop measurements in particular are noisy (turbo boost, thermal
throttling, background load).

## Decision

We will build the benchmark harness and its manifest first (Phase 1), before anything
that predicts, plans or adapts. Every result records the manifest that produced it, and
results are only compared when their manifests match on everything except the variable
under test. Every result is tagged `measured`, `predicted` or `simulated`; the three are
never mixed in one column, and the UI and reports label them. Every measured result
reports its spread, and Phase 1 measures each device's noise before any gate relies on
it.

## Consequences

- Predictions and plans rest on data whose collection is reproducible.
- Research claims cannot quietly mix estimates with measurements.
- Prediction and simulation work starts later (Phase 7), once there is data.

## Alternatives considered

- **Start with the predictor on public benchmark data**: faster to a demo, but public
  data does not match the lab's devices, runtime versions or measurement method.

## Revisit when

Not expected.
