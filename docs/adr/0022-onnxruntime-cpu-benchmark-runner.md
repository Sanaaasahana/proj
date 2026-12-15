# 0022. ONNX Runtime CPU benchmark runner

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Phase 1 needs real measurements on the laptop and the Raspberry Pi: model-only latency
percentiles including p99, throughput, peak memory and load time, recorded as
version 2 benchmark results. The manifest says each repeat runs in a fresh process,
and the job runner (ADR 0015) already gives a child process with time and memory
limits.

## Decision

`edgeforge.benchmark.run.run_benchmark(manifest, model_path, limits)` runs a manifest
with ONNX Runtime on the CPU and returns a `BenchmarkResult` of kind `measured`.

- **Checks first, then runs**: the backend must be `onnxruntime`, the device `CPU`, the
  installed onnxruntime version exactly the manifest's, and the model file's SHA-256
  the manifest's artifact. Anything the runner cannot honour yet is refused before a
  process starts, never silently ignored: dataset input (so no end-to-end or per-stage
  metrics yet), concurrency above 1, background load and thermal sampling.
- **One child process per repeat** under the runner's limits. A failed, killed or
  timed-out repeat fails the whole benchmark (`BenchmarkFailedError` naming the
  repeat); no result is built from some of the repeats.
- **Fixed session settings**: CPU execution provider only (checked in every repeat),
  sequential execution, one inter-op thread, all graph optimisations, intra-op threads
  from the manifest (ORT's default when null).
- **Inputs**: seeded random tensors in the manifest's static shapes; fixed model
  dimensions must match. Floats are uniform on [0, 1), integers 0 or 1 (valid as masks
  and as indices into any embedding), booleans random. The same seed is used in every
  repeat, so repeats differ only in timing.
- **Metrics**, computed per repeat; the reported value is the median over repeats with
  every repeat's value kept:
  - `latency_ms_p50/p95/p99`: linear-interpolation percentiles of per-call
    `session.run` times, model only;
  - `throughput_fps`: measured runs over the wall time of the whole measured loop;
  - `peak_rss_mb`: peak resident memory of the repeat's process tree (interpreter,
    runtime and model), in MiB (2^20 bytes); not measured, never zero, when the OS
    gives no figure;
  - `load_time_ms`: inference session creation from the file;
  - `peak_accelerator_memory_mb`: `not_measured: unavailable` on this backend.
- **Dependency**: `onnxruntime>=1.32` as the optional extra `edgeforge[onnxruntime]`
  (the server does not need it) and in the dev group, with `onnx` for building test
  models.
- CLI: `edgeforge bench run MANIFEST MODEL [--timeout S] [--memory-mb N] [--out FILE]`.

## Consequences

- Peak memory includes the Python interpreter and the runtime, so it is the real cost
  of running the model this way, not the model's tensors alone.
- onnxruntime 1.32 publishes wheels for x86-64 and 64-bit Arm only: the Raspberry Pi
  needs a 64-bit OS (Raspberry Pi OS 64-bit, glibc 2.28 or newer).
- Thermal sampling, background load, dataset pipelines and concurrency each arrive as
  their own change, and remove their refusal when they do.

## Alternatives considered

- **Run all repeats in one process**: faster, but repeats would share caches, allocator
  state and JIT warm-up, which the manifest says they must not.
- **onnxruntime's own profiler for timings**: adds per-node overhead to every run; a
  wall-clock timer around `session.run` is what a user of the model experiences.
- **Make onnxruntime a core dependency**: every server install would carry a runtime
  it never uses.

## Revisit when

- A backend other than ONNX Runtime CPU arrives: the checks and aggregation here should
  move behind a backend interface rather than be copied.
- Latency at the p99 tail turns out to be dominated by timer or Python overhead on the
  Pi; measure that overhead with an empty model and record it.
