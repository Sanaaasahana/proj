# P2-H1. Protocol for H1 (ForgePredict v0), collection on daily-use machines

- Frozen: 2026-12-18, before any H1 data is collected
- Hypothesis: [H1](../hypotheses/H1-forgepredict.md) ForgePredict v0
- Supersedes: [P1-H1](P1-H1-forgepredict.md). No data was collected under P1-H1.
- Scope: exploratory. Results from the three devices below are reported per device
  with effect sizes. Nothing is generalised beyond these devices or their classes.

## Changes from P1-H1

The laptop is its owner's daily machine: a browser and other applications stay open
during collection, and the Phase 1 gate showed background load can move latency by
about 40%. P1-H1 required "no other heavy work", which cannot be guaranteed there. This
protocol replaces that condition with measurement of the conditions themselves:

1. **Conditions per repeat** are recorded (section Devices) instead of required.
2. **Order:** configurations run in one random order fixed by a seed, with every thread
   count and backend interleaved in a single run, instead of one run per thread count.
3. **Low memory** makes collection wait with backoff instead of stopping.
4. **Collection command:** `edgeforge experiment collect P2-H1`, which records every
   attempt against this protocol's file hash.
5. **Sensitivity analyses** add exclusion of variants measured under high background
   load or on battery.

Everything else (data, splits, holdouts, workloads, sample sizes, metrics, baselines,
settings and primary analysis) is unchanged from P1-H1.

## Data

- **Split registry:** `docs/research/split-registry.yaml`, file SHA-256
  `5789cf2f362f463ec741c6e979d11ad7aa07a8935f8922843cde1a7b9a8a7d5e`, as committed with
  this protocol.
- **Holdouts** (registry `holdouts`):
  - Held-out model family: `nanodet-plus`. It is never used for training, tuning or
    calibration, in any setting.
  - Held-out devices, each left out in turn: `laptop-i5-1135g7`, `raspberry-pi`,
    `rtx5080-box`.
- **Configuration splits:** registry dataset `h1-configurations`. These are the
  configuration keys of the training family's models (`yolox-nano`, `yolox-tiny`,
  `yolox-s`) over the configuration space below, split 41 `train` / 14 `calibration` /
  14 `final_test` by `assign_splits` with salt `P1-H1 2026-12-17` (unchanged: the
  splits were frozen with P1-H1 and stay as committed).
  - A configuration key is `edgeforge.research.configurations.configuration_key(model,
    backend, device type, precision, threads)`. It is independent of files and devices,
    so one configuration falls in the same split on every device.
  - `edgeforge.research.configurations.h1_splits` regenerates the dataset exactly, and
    a test checks the committed registry against it.
- **Input data:** random input (`kind: random`, seed 0) at each model's fixed input
  shape. Latency and memory do not depend on image content for these models.
- **INT8 calibration:** for each model, a calibration set from the
  `coco-val2017-a/calibration` split (`edgeforge data calibration`, first 256 sample
  hashes, the model's own preprocessing). Quantization uses the ADR 0034 settings:
  symmetric S8S8, per-channel, MinMax, and `--reduce-range` only on CPUs without VNNI.

## Workloads

- **Models:** the five curated models: `yolox-nano`, `yolox-tiny`, `yolox-s`,
  `nanodet-plus-m-320`, `nanodet-plus-m-416`.
- **Configuration space** (`edgeforge.research.configurations.H1_SPACE`): each device
  measures the subset its installed backends offer.

| Backend | Device | Precisions | Threads |
| --- | --- | --- | --- |
| onnxruntime | CPU | fp32, int8 | 1, 2, 4 |
| openvino | CPU | fp32, fp16, int8 | 1, 2, 4 |
| openvino | GPU | fp32, fp16, int8 | runtime default |
| onnxruntime-cuda | GPU | fp32, fp16 | runtime default |
| onnxruntime-tensorrt | GPU | fp32, fp16, int8 | runtime default |

- A **variant** (H1's unit) is one configuration measured on one device.
- **Model features** for predictors and baselines are computed from the ONNX graph only:
  parameter count, multiply-accumulate count of Conv, ConvTranspose, Gemm and MatMul
  nodes times 2 (FLOPs), operator counts and input size. The FP32 file of each model
  is used for every precision of that model.

## Devices

| Holdout name | Machine | Backends measured |
| --- | --- | --- |
| `laptop-i5-1135g7` | Windows 11 Pro laptop, Intel i5-1135G7 (4 cores, 8 threads), 16 GB, Iris Xe | onnxruntime CPU, openvino CPU and GPU |
| `raspberry-pi` | Raspberry Pi with a 64-bit OS (model taken from its fingerprint) | onnxruntime CPU |
| `rtx5080-box` | Windows 11 PC, NVIDIA RTX 5080 (driver 610.88 as of 17 Dec) | onnxruntime CPU, onnxruntime-cuda, onnxruntime-tensorrt |

- Each device's fingerprint (`edgeforge device discover --bench`) is recorded before
  its first measurement. If the fingerprint id changes during collection (hardware, OS
  or driver), that device's data is discarded and collected again.
- Runtime versions are recorded in every manifest. A backend whose version changes
  mid-collection has all its data on that device collected again. Versions are never
  mixed.
- **Conditions:** default power mode, one EdgeForge job at a time. Other applications
  may run: the owner uses the machine as usual and is never asked to close anything.
  Mains power is intended, not required.
- **Recorded for every repeat** (`edgeforge.research.environment.RepeatEnvironment`,
  stored with each attempt):
  - `system_cpu`: share of all CPU time busy during the repeat, the benchmark included.
  - `background_cpu`: share of all CPU time used by other processes, from their CPU
    time gained between a process sweep just before the repeat and one just after it.
    The benchmark's own processes are excluded. Processes that start and end within
    the repeat are missed, so this is a lower bound.
  - `top_processes`: the five busiest other process names with their shares.
  - `power`: `ac`, `battery`, `no_battery` (a machine without one) or `unknown`, and
    the battery charge when known.
  - `available_memory_bytes` when the repeat ended.
- **Free memory:** the floor is 3 GiB. Below it, collection waits before the next
  attempt: 30 s, then doubling up to 10 min between checks, for at most 2 hours in
  total. After that it stops, and running the same command resumes.
- **Order:** the device's planned configurations are sorted by configuration key and
  shuffled with `random.Random(20261218)`. Collection follows that order; on resume,
  settled variants are skipped and the order is otherwise unchanged.
- **Microbenchmarks** for zero-shot settings: `edgeforge device discover --bench` run
  three times per device. Each microbenchmark's median over the three runs is used.

## Sample sizes and seeds

- Each variant: 5 repeats, each in a fresh process; 10 warm-up runs and 50 timed runs
  per repeat.
- **Noisy variants:** if the per-repeat p50 has a coefficient of variation (sample
  standard deviation over mean) above 5%, the variant is measured once more with 10
  repeats straight away, and the 10-repeat record is used. If it is still above 5%, it
  is kept and flagged. If the 10-repeat measurement fails twice, the 5-repeat record is
  used and flagged. The count of flagged variants is reported per device, and none is
  dropped.
- The value of a variant is the median over its repeats, as stored in the result
  (`MetricValue.value`). Repeats are never separate units.
- **Few-shot k = 2:** `yolox-nano` and `yolox-s`, onnxruntime CPU, fp32, 4 threads,
  measured on the held-out device. Both are excluded from few-shot evaluation, and
  from the zero-shot versus few-shot comparison.
- Seeds:
  - Predictor training: 0. Seeds 1 to 4 are a sensitivity analysis, reported
    separately.
  - Bootstrap: 20261217, with 10,000 resamples.

## Settings

All three settings use only variants of the training family (`yolox`) for training.
Within a setting, the predictor and every baseline get exactly the same information.

1. **Held-out family.**
   - Train on `train` configurations, on all three devices. Conformal calibration uses
     `calibration` configurations, on all three devices.
   - Evaluate on every `nanodet-plus` variant on each device.
2. **Zero-shot device.** For each held-out device D in turn:
   - Train and calibrate on `yolox` variants of the other two devices (`train` and
     `calibration` configurations respectively).
   - D contributes only its fingerprint and microbenchmarks.
   - Evaluate on every `yolox` variant measured on D.
3. **Few-shot device.** As zero-shot, plus D's k = 2 variants above in training.
   Evaluate on D's `yolox` variants except those two.
- **In-distribution** (interval coverage): train on `train` and calibrate on
  `calibration` configurations of all three devices. Evaluate on `final_test`
  configurations of all three devices.
- `final_test` configurations are evaluated once, for the reported run. Hyperparameters
  are tuned only by 5-fold cross-validation within `train` configurations, grouped by
  model.
- The held-out family on the held-out device (a double shift) is reported separately,
  as a secondary result.

## Metrics

- **Measured values:** `latency_ms_p50` and `peak_rss_mb` from manifest v2 results.
  `peak_accelerator_memory_mb` is recorded as not measured by every current backend,
  so accelerator memory has no outcome in this protocol.
- **APE** = |predicted − measured| / measured, per variant. MdAPE is the median APE over
  a device's evaluated variants.
- **Coverage:** the share of in-distribution `final_test` variants whose measured value
  lies inside the nominal 90% interval.
- **Relative interval width:** (upper − lower) / measured, reported as a median.

## Baselines

- **FLOPs scaling:**
  - Predicted latency = rate × FLOPs.
  - Rate = the median of measured latency / FLOPs over the training variants of the
    same device, backend, precision and threads.
  - Zero-shot uses the rate of the most similar seen device: smallest Euclidean
    distance between the log10 of the matmul GFLOP/s and copy-bandwidth
    microbenchmarks.
- **Nearest neighbour:**
  - The measured value of the most similar seen model on the most similar seen device,
    in the same backend, precision and threads.
  - Model similarity is the Euclidean distance of log10 FLOPs and log10 parameter
    count. Device similarity is as above.
- If no training variant shares the configuration, a baseline has no prediction for
  that variant. Such variants are counted, and they are excluded only from that
  baseline's paired comparison.

## Stopping criteria and failures

- Collection on a device ends when every configuration in its subset has a used
  record, or a final failure. A failed attempt is stored with its error and tried once
  more. A variant that fails twice is listed with its errors in the report and is
  missing from the analysis. It is never silently dropped, and never counted as zero.
- Configurations a backend cannot run on a device (not offered by the adapter) are not
  measured and not counted as failures. Per device, the planned order and the list of
  configurations not offered, with reasons, come from
  `edgeforge experiment collect P2-H1 --dry-run --out <file>` and are saved with the
  data.
- If a device's fingerprint or a backend's version differs from its attempts already
  stored, the collector refuses to continue in that database. The device is collected
  again in a new database, as above.

## Analysis

For each setting and each device separately:

- MdAPE of ForgePredict and of each baseline, with a 95% bootstrap interval over
  variants.
- Paired Wilcoxon signed-rank test of ForgePredict's APE against each baseline's APE
  across variants, two-sided. Holm correction runs over every test in this protocol:
  2 baselines × 3 settings × 3 devices, latency only.
- Effect sizes: median paired difference in APE with a 95% bootstrap interval, and the
  matched-pairs rank-biserial correlation.
- **H1 primary outcomes, judged per device:**
  - Held-out family latency MdAPE <= 20%.
  - Zero-shot latency MdAPE <= 30%.
  - In both settings, a Holm-corrected p < 0.05 with ForgePredict's median APE lower
    than each baseline's.
  - In-distribution 90% interval coverage between 85% and 95%.
- **Secondary outcomes (no thresholds):**
  - Peak memory MdAPE.
  - Few-shot MdAPE and its change from zero-shot.
  - Relative interval width.
  - Coverage outside the distribution.
  - The double shift.
- **Sensitivity analyses:**
  - Training seeds 1 to 4.
  - Results with flagged noisy variants excluded.
  - Results with busy variants excluded: a variant is busy when any repeat of its used
    record had `background_cpu` above 0.25 or `power` = `battery`. The count of busy
    variants is reported per device.
  - Descriptive: the Spearman correlation, per device, between a variant's median
    `background_cpu` over its repeats and its APE under ForgePredict.
  - MdAPE computed per model (median over each model's variants) before taking the
    device median. Variants of one model are not independent, and with two held-out
    models this is descriptive only.
- **Known limits, stated in advance:**
  - The held-out family has only two models.
  - Each device has one physical unit.
  - A Wilcoxon test on fewer than 6 paired variants cannot reach p < 0.05, so such
    cells are reported as underpowered, not as failures of ForgePredict.
- The analysis code and the command that produces every table are committed before
  the `final_test` evaluation. The commit that runs it is recorded in
  `hypothesis-status.md`.

## Collection commands (per device, from the repository)

```text
python -m edgeforge device discover --bench > fingerprint-1.json   (three times)
python -m edgeforge experiment collect P2-H1 --device-name <name> --dry-run --out plan.json \
    --calibration <model>=<dir> ...
python -m edgeforge experiment collect P2-H1 --device-name <name> --db <db> --store <store> \
    --calibration <model>=<dir> ... --out run-<n>.json
python -m edgeforge experiment status P2-H1 --db <db>
```

- `<name>` is the device's holdout name. One command covers every backend, device type
  and thread count the device offers. Running it again resumes.
- `--reduce-range` is given only on CPUs without VNNI.
