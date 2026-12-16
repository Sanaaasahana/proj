# ForgePlan: prior work

- Status: draft, references unchecked
- Supports: H5 (exact feasibility, optimal plan, minimal relaxation, insufficient evidence)

## Problem

Given a deployment spec (hard constraints, permitted degradation, objective) and the
evidence available (measured or predicted), decide one of three things:

- the spec is feasible, and here is the optimal plan;
- it is infeasible, and here is the smallest change to the constraints that makes it
  feasible;
- the evidence is insufficient to decide.

## Closest prior work

- **Constraint-driven model selection.** Once-for-All (Cai et al., ICLR 2020) picks a
  subnetwork that meets a latency target. Model-less serving systems pick a variant
  that meets a request's latency and accuracy needs: INFaaS (Romero et al., USENIX ATC
  2021). Both assume the constraints can be met and do not explain infeasibility.
- **Explaining infeasibility.** Irreducible infeasible subsystems (Chinneck,
  *Feasibility and Infeasibility in Optimization*, 2008) and minimal correction sets
  (Liffiton and Sakallah, J. Automated Reasoning 2008) find which constraints conflict
  and the least that must be dropped. ForgePlan's relaxation is a weighted minimal
  change to the constraints in this family.
- **Solvers.** CP-SAT (OR-Tools) and MILP solvers return a model or "infeasible"; IIS
  extraction is built into commercial MILP solvers.

## Baselines to include in H5

1. The exhaustive oracle in the test suite (already part of H5's design).
2. "Drop the hardest constraint" heuristic relaxation, which shows that minimality
   matters.
3. A solver-only plan without the insufficient-evidence verdict, which shows how often
   it would give a confident wrong answer.

## What EdgeForge claims differently

- A three-way verdict: an answer derived from predictions with uncertainty can be
  "insufficient evidence". It is never forced into feasible or infeasible.
- The relaxation is expressed in the user's own spec terms ("allow p95 latency of 48
  ms instead of 40 ms"), not as solver constraint indices.

## Risks

- Exactness against the oracle only holds for search spaces small enough to enumerate.
  The protocol states the sizes.
