# 0038. Configuration keys as split samples, and the H1 holdouts

- Status: Accepted
- Date: 2026-12-17
- Deciders: Sahana

## Context

H1 must be frozen before any data is collected (ADR 0019). Its splits must follow the
split registry (ADR 0018), which so far held only image datasets and empty holdouts.
The predictor's training examples are measurements, not files. Whether a measurement
may train a predictor or is kept for the final test has to be fixed before it exists,
and it has to be the same on every device, or the in-distribution test would leak.

## Decision

- A **configuration** is (curated model id, backend, device type, precision, threads).
  Its key is the SHA-256 of its canonical JSON
  (`edgeforge.research.configurations.configuration_key`). Keys exist before any
  measurement, do not depend on model files (INT8 files may differ between
  quantizer versions) and are equal across devices.
- The split registry gains the dataset `h1-configurations`: the keys of the training
  family's configurations, split 60/20/20 into `train`, `calibration` and `final_test`
  by `assign_splits` with salt `P1-H1 2026-12-17`. `h1_splits` regenerates it, and a
  test checks the committed file against it. The leakage check covers these keys like
  any sample.
- Holdouts:
  - Model family `nanodet-plus`. Its two models are evaluation-only, so the three
    YOLOX models (nano, tiny, s) train.
  - Devices `laptop-i5-1135g7`, `raspberry-pi` and `rtx5080-box`, each left out in
    turn.
- Protocol P1-H1 (`docs/research/protocols/`) fixes the rest: the configuration space,
  measurement settings, few-shot k = 2, baselines, failures and analysis. It is
  pinned like the hypotheses, and a test checks that every protocol has the required
  sections.

## Consequences

- Any record can be placed in its split from its manifest plus the curated model id
  (`manifest_configuration`).
- The held-out family is small: two models. The protocol says in advance that results
  per model are descriptive, and that Wilcoxon cells with fewer than 6 pairs are
  underpowered.
- Growing the zoo (Phase 6) means a new protocol with a new split dataset. P1-H1 and
  its splits stay as they are.

## Alternatives considered

- **Hold out YOLOX instead.** Only the two NanoDet-Plus models would be left to train
  on, too few to learn scaling across model size.
- **Split by measured record.** The split could only be made after data exists, and
  one configuration could land in different splits on different devices.
- **Split by model file hash.** INT8 and FP16 files are made later, and their bytes
  depend on tool versions.

## Revisit when

- The zoo gains model families, or devices are added to the experiment.
