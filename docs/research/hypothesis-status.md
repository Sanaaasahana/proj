# Hypothesis status

The registered hypotheses in [`hypotheses/`](hypotheses/) are immutable. Their status,
protocol and results are tracked here; this file is updated as work proceeds.

| Hypothesis | Registered | Protocol | Status | Results |
| --- | --- | --- | --- | --- |
| [H1](hypotheses/H1-forgepredict.md) ForgePredict v0 | 2026-12-15 | [P1-H1](protocols/P1-H1-forgepredict.md) | protocol frozen; data collection not started | none |
| [H2](hypotheses/H2-forgeplan.md) ForgePlan v0 | 2026-12-15 | none | superseded by H5 | none |
| [H3](hypotheses/H3-forgesearch.md) ForgeSearch v0 | 2026-12-15 | none | superseded by H6 | none |
| [H4](hypotheses/H4-adaptive-runtime.md) Adaptive runtime | 2026-12-15 | none | superseded by H7 | none |
| [H5](hypotheses/H5-forgeplan.md) ForgePlan v0 | 2026-12-15 | not yet frozen | registered | none |
| [H6](hypotheses/H6-forgesearch.md) ForgeSearch v0 | 2026-12-15 | not yet frozen | registered | none |
| [H7](hypotheses/H7-adaptive-runtime.md) Adaptive runtime | 2026-12-15 | not yet frozen | registered | none |

## Log

- 2026-12-15: H1 to H4 registered after Sahana approved the initial targets with
  methodological adjustments (memory and interval width, zero- and few-shot hardware
  and fair baselines for H1; an independent oracle for H2; time, cost, success rate,
  optimality gap and seeds for H3; explicit violation-seconds and extra runtime metrics
  for H4; exploratory three-device scope; frozen protocols; video split by sequence).
- 2026-12-15: Sahana confirmed the secondary outcomes stay without pass thresholds
  until exploratory experiments show realistic targets. H2, H3 and H4 superseded before
  any experiment: H5 separates infeasible from insufficient evidence; H6 defines how
  searches that find nothing are scored (rank-based, failures share the worst rank);
  H7 adds memory-budget violations and scores quality on every labelled frame,
  including skipped and dropped ones.
- 2026-12-17: P1-H1 frozen for H1 before any data collection. The split registry gains
  the `h1-configurations` dataset (configuration keys of the YOLOX models, 41 train /
  14 calibration / 14 final_test) and its holdouts: model family `nanodet-plus`, and
  devices `laptop-i5-1135g7`, `raspberry-pi` and `rtx5080-box`, each left out in turn.
