# ForgePredict: prior work

- Status: draft, references unchecked
- Supports: H1 (held-out model family, zero-shot and few-shot hardware)

## Problem

Predict a model variant's latency and peak memory on a device, with calibrated
uncertainty, without running it there. The hard cases are unseen devices, given only
a fingerprint and microbenchmarks, and unseen model families.

## Closest prior work

- **Per-operator lookup tables.** ProxylessNAS (Cai et al., ICLR 2019) and FBNet
  (Wu et al., CVPR 2019) sum measured per-operator latencies. Cheap, but they ignore
  operator fusion and runtime effects.
- **Kernel-level prediction.** nn-Meter (Zhang et al., MobiSys 2021) detects the
  kernels a runtime fuses and predicts each with its own model. It is the reference
  for accuracy on seen devices.
- **Graph neural network predictors.** BRP-NAS (Dudziak et al., NeurIPS 2020) predicts
  latency from the architecture graph.
- **Adapting to new hardware.** HELP (Lee et al., NeurIPS 2021) meta-learns a
  predictor that adapts to a new device from about 10 measurements. MAPLE
  (Abbasi et al., 2022) describes devices with hardware counters measured by
  microbenchmarks. Both are the closest work to our zero-shot and few-shot settings.
- **Benchmarks.** HW-NAS-Bench (Li et al., ICLR 2021) gives measured latency and energy
  across devices for NAS search spaces.
- **Memory.** DNNMem (Gao et al., ESEC/FSE 2020) estimates GPU memory for training.
  Inference peak memory on edge runtimes has little prior work: check this claim with
  a recorded search before stating it.

## Baselines to include in H1

1. Sum of per-operator latencies (lookup table) measured on the same device.
2. FLOPs or parameter-count regression per device.
3. A gradient-boosted model on graph features without the hardware fingerprint, which
   shows what the fingerprint adds.
4. For few-shot hardware: fine-tuning on the k measurements, against HELP-style
   adaptation if it can be reproduced within the time box.

## What EdgeForge claims differently

- Uncertainty is a deliverable: coverage of the predicted intervals is reported, not
  only point error.
- Peak memory is predicted alongside latency, because memory budgets are hard
  constraints in deployment specs.
- Devices are described by the same fingerprint and microbenchmarks the agent already
  collects (ADR 0021). The predictor needs no device-specific code.

## Risks

- With only 3 to 8 devices, leave-one-device-out results are exploratory. They are
  reported per device, as decided on 15 Dec.
- Runtimes change kernels between versions, so the runtime version is part of the
  benchmark conditions (manifest v2).
