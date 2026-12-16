# ForgeSearch: prior work

- Status: draft, references unchecked
- Supports: H6 (guided search against random search at equal budget)

## Problem

Find the best feasible configuration (backend, precision, input resolution, threads)
for a device with as few on-device benchmarks as possible. Cheap low-fidelity
measurements (fewer repeats, smaller inputs, predictions) can stand in for expensive
ones.

## Closest prior work

- **Random search** (Bergstra and Bengio, JMLR 2012): a strong baseline at small
  budgets. It is H6's comparator.
- **TPE** (Bergstra et al., NeurIPS 2011), as implemented in Optuna (Akiba et al.,
  KDD 2019): ForgeSearch v0.
- **Multi-fidelity methods.** Hyperband (Li et al., JMLR 2018), BOHB (Falkner et al.,
  ICML 2018) and ASHA (Li et al., MLSys 2020) stop poor configurations early using
  low-fidelity results.
- **Constraints and multiple objectives.** Constrained Bayesian optimisation
  (Gardner et al., ICML 2014; Gelbart et al., UAI 2014) models the probability that a
  configuration is feasible. NSGA-II (Deb et al., 2002) and qEHVI (Daulton et al.,
  NeurIPS 2020) search for Pareto fronts.
- **Hardware-aware compression and NAS.** MnasNet (Tan et al., CVPR 2019) puts
  measured latency into the reward. AMC (He et al., ECCV 2018) and HAQ (Wang et al.,
  CVPR 2019) search compression policies with hardware feedback.

## Baselines to include in H6

1. Random search at the same benchmark budget (registered).
2. Grid search over the same space, when it fits the budget, which gives the true
   optimum for scoring.
3. Later (multi-fidelity, Phase 8): ASHA or Hyperband at equal compute.

## What EdgeForge claims differently

- Searches that find no feasible configuration are scored, by rank (registered in H6).
  They are not dropped, which would favour methods that fail often.
- Fidelities include predictions from ForgePredict, with their uncertainty. A
  configuration is only promoted to an on-device run when the prediction cannot rule
  it out.

## Risks

- The search space is small (tens to hundreds of configurations per device), where
  random search is hard to beat. H6 reports that honestly, as a possible negative
  result.
