# 0036. Device profiling and the Phase 1 measurement gate

- Status: Accepted
- Date: 2026-12-17
- Deciders: Sahana

## Context

ForgePredict (hypothesis H1) learns latency and memory from measurements, so it needs
many benchmark records taken the same way: each model on each backend, device and
precision a machine can run. Until now a benchmark meant writing one manifest by hand
and running `edgeforge bench run`. Nothing stored results: the `benchmark_results`
table existed but no code wrote to it.

The Phase 1 gate also asks for two numbers from a real device. The p50 latency must
vary by at most 5% (coefficient of variation) over repeats, and a known 500 MB
allocation must be measured within 5%. No command produced either verdict.

## Decision

- **`edgeforge profile`** plans a grid of models (curated ids or your own fixed-size
  ONNX files) x installed backends x their devices x precisions. It keeps only cells
  the backend can run there and runs them one at a time through `run_benchmark`, so
  every repeat is still a fresh child under the job runner's limits.
  - FP32 runs the file as given. FP16 runs the same file on backends that convert on
    load (OpenVINO, TensorRT); elsewhere it runs an FP16 copy. INT8 runs a QDQ copy,
    which needs a calibration set for that model (`--calibration MODEL=DIR`). Without
    one the cell is skipped and says why. Copies are made once in a work folder, and
    one is reused only when its quantization record matches the source hash and the
    file.
  - Each measured result is stored with its v2 manifest (`edgeforge.db.results.
    ResultStore`, table `benchmark_results`). The device is registered from its
    fingerprint, and the exact model file goes into the artifact store (with its
    `artifacts` row). No migration is needed.
  - A cell whose conditions hash already has a measured record is skipped
    (`already_recorded`), so an interrupted profile resumes. `--again` measures it
    again.
  - Before each cell, free memory is checked. Below `--min-free-gb` (default 3 GiB)
    the profile stops, and the remaining cells are reported `not_run`. Defaults are 5
    repeats x (10 warm-up + 50 timed runs) and 4 GiB / 600 s per repeat. p99 is
    recorded only with at least 100 timed runs, which the manifest contract requires.
    Accelerator memory is stored as "not measured" where the backend cannot report it.
  - Exit status is 1 if any cell failed or was not run.
- **`edgeforge gate phase1`** runs both gate checks, one at a time, after the same
  free-memory floor:
  - Latency: a curated model (default `yolox-nano`) on ONNX Runtime CPU at FP32,
    10 repeats, 4 threads. It passes when the CV (sample sd / mean) of the per-repeat
    p50 is at most 5%.
  - Memory: a runner child allocates and writes 500 MiB, and a control child allocates
    nothing. It passes when the difference between the runner's peak readings is
    within 5% of 500 MiB. The control removes the interpreter (and, on Windows, the
    venv launcher) from the reading. Every page is written, because untouched pages of
    a zeroed allocation are not resident.
  - Writing the memory check found a runner bug, fixed here. On Linux the child
    reported `ru_maxrss` as its own peak, but Linux carries that value across `exec`
    from the process that forked the child, so a child of a large parent reported the
    parent's size. The child now reports `VmHWM` from `/proc/self/status`, the
    high-water mark of its own address space. Windows (`peak_wset`) was not affected.
  - It prints PASS/FAIL per check, exits 1 on any failure, and `--out` writes the raw
    numbers with the device fingerprint.

## Consequences

- Profiles feed the predictor directly: every record has a full v2 manifest (device,
  runtime version, threads, precision, protocol) and the hash of the exact file run.
- A smoke run in the cloud development container (4 shared cores) measured the
  500 MiB allocation as 497.8 MiB (0.4% off), but the p50 CV was 8.5% with 20 timed
  runs per repeat. The latency gate is only meaningful on the real device, with the
  default 50 runs.
- Linux `peak_rss_mb` values measured before this change may be too high when the
  parent process was larger than the repeat. No stored records exist yet, and the
  laptop runs (Windows) were not affected.
- INT8 cells for your own ONNX files are always skipped, because their preprocessing
  is unknown and a calibration set cannot be checked against them.
- Variant copies and stored model files use disk: about one extra file per model and
  reduced precision.

## Alternatives considered

- **Queue the grid as agent jobs.** It reuses leases and reports, but a profile is
  run by hand on the machine being profiled, and the queue adds a database round trip
  per cell with no gain yet. Results use the same table, so agent runs can write
  there later.
- **Store results as JSON files only.** Simpler, but the predictor and the planner
  need to query by device and conditions. `--out` still writes a JSON summary.
- **Measure the allocation inside the child.** The child sees only its own process.
  The gate is about what the runner reports, which includes the process tree.

## Revisit when

- The predictor's training needs inputs the profile does not vary (batch size,
  input resolution, thread counts). Add them as grid axes.
- Agent-run benchmarks start writing results, and the two paths should share one
  writer.
