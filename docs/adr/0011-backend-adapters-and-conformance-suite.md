# 0011. One backend interface with a shared conformance suite

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

v1 targets nine runtimes and toolchains: ONNX Runtime (CPU and CUDA), OpenVINO, TensorRT,
Hailo (two chip generations), Axelera, DeepX and EdgeCortix. The design document asks
each adapter to expose inspect, compile, benchmark and package operations. Without a
common contract and test suite, nine adapters cannot be kept correct by one reviewer.

## Decision

We will define one `Backend` interface with `inspect`, `compile`, `benchmark` and
`package` operations, load adapters through Python entry points, and maintain one
conformance test suite that every adapter must pass on its real device: compile, run,
output parity against FP32 within a tolerance per precision, and structured failure
reporting. Adapters for wave 1 (ONNX Runtime, OpenVINO, TensorRT) arrive in Phase 3 and
NPU adapters in Phase 6, one vendor at a time.

## Consequences

- A new backend is accepted when it passes the suite, not by reviewing every line.
- Adapters can live outside this repository (for SDKs with restrictive terms) and
  still plug in.
- The interface must stay general enough for both CPU runtimes and NPU compilers; it is
  finalised in Phase 3 after the first three adapters exist.

## Alternatives considered

- **Hard-coded backends**: simpler at first, unworkable at nine targets.
- **A third-party abstraction layer**: none covers all lab NPUs with benchmarking.

## Revisit when

Not expected.
