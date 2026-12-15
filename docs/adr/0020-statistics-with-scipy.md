# 0020. Experiment statistics on NumPy and SciPy, resampling devices

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

The registered hypotheses (H1, H5 to H7 and their shared rules) require medians with
95% bootstrap intervals, the coefficient of variation, paired Wilcoxon signed-rank
tests with Holm correction, effect sizes (median paired difference, matched-pairs
rank-biserial correlation) and a device-level cluster bootstrap, because the lab has one
physical unit per device model. Hand-written significance tests are an easy place for
subtle errors.

## Decision

We will implement these in `edgeforge.research.stats` on NumPy and SciPy (core
dependencies; `scipy-stubs` for type checking). The Wilcoxon test is SciPy's, two-sided,
keeping zero differences in the ranking (Pratt), with p = 1 when every difference is
zero. Holm adjustment, rank-biserial correlation and the percentile bootstraps are
small, tested functions of our own. Every resampling takes an explicit seed and at
least 1,000 resamples (10,000 by default); every function rejects empty, non-finite or
mismatched input. The cluster bootstrap resamples whole devices and pools their
observations.

## Consequences

- NumPy is needed by the benchmark runner and ForgePredict anyway; SciPy adds about
  40 MB to an install.
- With three devices a cluster-bootstrap interval cannot be wider than the spread
  between devices: results are exploratory, as the shared rules already say.
- Results are reproducible from the seed recorded in each protocol.

## Alternatives considered

- **statsmodels / pingouin**: more dependencies for functions we need only a few of.
- **Own Wilcoxon implementation**: exact and tie-corrected distributions are easy to
  get subtly wrong; SciPy's is widely checked.

## Revisit when

An analysis needs mixed-effects models or other methods beyond these.
