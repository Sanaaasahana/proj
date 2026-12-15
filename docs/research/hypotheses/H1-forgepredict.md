# H1. ForgePredict v0: does it predict latency and memory on models and hardware it has not seen?

- Registered: 2026-12-15
- Supersedes: none

## Question

Trained on the wave 1 benchmark sweep, how accurate and how well calibrated are
ForgePredict v0's predictions of latency and peak memory for a held-out model family
and for a held-out device?

## Settings and units of analysis

- **Held-out model family:** one model family is excluded from training; evaluated on
  the seen devices. Unit: model variant, per device.
- **Zero-shot hardware:** leave one device out. The held-out device contributes only its
  fingerprint and profiling microbenchmarks, no model benchmark results. Unit: model
  variant, per held-out device.
- **Few-shot hardware:** as zero-shot, plus k model benchmark results from the held-out
  device, with k and the choice of those k models fixed in the protocol. The k models
  are excluded from evaluation. Unit: model variant, per held-out device.

## Primary outcomes and success thresholds

- p50 latency, median absolute percentage error (MdAPE):
  - held-out model family: at most 20%;
  - zero-shot held-out device: at most 30%;
  - in both settings, lower than each baseline (paired test as below).
- Coverage of the nominal 90% prediction intervals on in-distribution data (seen
  devices and families, test split): between 85% and 95%.

## Secondary outcomes (reported, no pass threshold)

- Peak memory MdAPE (host resident memory; accelerator memory where it is measured).
- Few-shot latency MdAPE, and its change from zero-shot.
- Median relative interval width (interval width divided by the measured value), so
  that coverage cannot be bought with wide intervals.
- Interval coverage on held-out families and devices. Conformal guarantees assume
  exchangeability, which a held-out family or device breaks, so this coverage is
  reported as an empirical result, not a guaranteed one.

## Baselines

Every baseline gets exactly the information ForgePredict gets in each setting: the same
training results, the same device fingerprint and microbenchmarks, and in few-shot the
same k measurements, nothing more.

- FLOPs scaling: latency = a device-specific rate times model FLOPs, fitted per device
  (zero-shot: rate taken from the most similar seen device by microbenchmark profile).
- Nearest neighbour: the measured value of the most similar seen model on the most
  similar seen device.

## Analysis

Per device and per setting: MdAPE with 95% bootstrap intervals over model variants;
paired Wilcoxon of absolute percentage errors (ForgePredict vs each baseline) across
model variants, Holm-corrected; effect sizes as in the shared rules. Repeated
measurements of one variant on one device are reduced to their median first.

## Data

Wave 1 sweep results (manifest v2), the split registry's held-out model family and
held-out devices, and the frozen protocol in `protocols/`.
