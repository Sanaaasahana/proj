# 0028. Backend adapter interface and conformance suite

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

ADR 0011 decided on one backend interface, loaded through entry points, with a shared
conformance suite. Until now the only runtime was ONNX Runtime on the CPU, wired
straight into the benchmark runner (ADR 0022). OpenVINO is next, then TensorRT and the
NPU SDKs, so the interface has to exist before the second runtime arrives.

## Decision

- `edgeforge.backends.Backend` is a protocol with: `name`, `repeat_target`,
  `version()`, `devices()`, `precisions(device)`, `inspect(path)`,
  `compile(path, device, precision, out_dir)`, `infer(path, device, feeds)` and
  `check_repeat(report, device)`.
- ADR 0011's `benchmark` operation is `repeat_target`: a `module:function` the job
  runner calls in a child process for each repeat (ADR 0015), so limits and crash
  isolation stay the same for every backend. `check_repeat` lets the adapter confirm
  in the parent that the repeat ran as asked (for ONNX Runtime: the CPU provider only).
- ADR 0011's `package` operation is deferred to Phase 5, where signed deployment
  packages are designed; adding it then is an additive change.
- Element types are NumPy dtype names and devices are upper-case runtime names
  (`CPU`, `GPU`), compared case-insensitively, so results compare across backends.
- Errors: `BackendError` when the runtime fails on a model; its subclass
  `UnsupportedError` for valid requests the adapter cannot do (device, precision);
  `BackendNotInstalledError` when the runtime is missing.
- Adapters register under the `edgeforge.backends` entry point group; EdgeForge's own
  adapters are registered the same way in `pyproject.toml`. Two packages registering
  the same name with different targets is an error; an adapter that fails to load is
  logged and skipped when listing installed backends, never a crash.
- The benchmark runner resolves the adapter from the manifest's `runtime.backend`
  and refuses manifests whose device or precision the adapter does not offer here.
  Agents advertise one capability per installed backend and device.
- The conformance suite (`edgeforge.backends.conformance`) is a package module, so
  out-of-tree adapters run the same checks. It embeds two tiny ONNX models with NumPy
  references and checks: identity and device naming, inspect (initializers are not
  inputs), FP32 output parity, every claimed precision compiles and stays within its
  tolerance (FP32 1e-5, FP16 1e-2, BF16 2e-2/5e-2; INT8 shapes and types only, as its
  error depends on calibration), refusal of unclaimed precisions and unknown devices,
  structured errors for corrupt or missing files and wrong inputs, and one real
  benchmark repeat through the runner. CI runs it for every installed backend and
  device; the suite also has tests that broken adapters fail it.
- The ONNX Runtime CPU runner moved to `edgeforge.backends.onnxruntime` unchanged in
  behaviour. Only the not-measured detail for accelerator memory changed wording.

## Consequences

- OpenVINO, TensorRT and the NPU adapters plug in without touching the runner.
- The interface is still provisional until three adapters exist (ADR 0011).
- An adapter for a device CI does not have (Intel GPU, NPUs) is only proven when the
  suite runs on that device; hardware status records will hold that evidence.

## Alternatives considered

- **Running repeats in-process through the adapter**: simpler, but loses the
  per-repeat time and memory limits and crash isolation of ADR 0015.
- **Conformance as tests only**: out-of-tree adapters could not run them.

## Revisit when

Phase 5 adds `package`, or an NPU SDK cannot fit the compile-then-infer split.
