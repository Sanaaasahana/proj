# 0029. OpenVINO backend for Intel CPUs and GPUs

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

The plan's wave-1 backends are ONNX Runtime, OpenVINO and TensorRT. Sahana's
development laptop has an i5-1135G7 with Iris Xe graphics, so OpenVINO is the first
backend that reaches a GPU in the lab. Two things in OpenVINO's defaults would
quietly harm EdgeForge:

- **Precision.** OpenVINO picks an inference precision per device: bf16 on CPUs with
  AMX (seen on the cloud development host, a Xeon with AMX) and f16 on GPUs.
  A manifest saying FP32 would measure something else.
- **Telemetry.** `import openvino` sends a usage event to Google Analytics and writes
  a client id under the user's home folder, unless `OPENVINO_TELEMETRY_OPTOUT=1`
  (checked in `openvino-telemetry` 2026.5.1: the import calls `send_event`; the
  variable stops both sending and the files).

## Decision

- `edgeforge.backends.openvino.OpenVinoBackend`, registered as `openvino`, installed
  with the `edgeforge[openvino]` extra (`openvino>=2026.5`, Apache-2.0); also in the
  dev group so CI runs the conformance suite on CPU.
- Devices are whatever OpenVINO lists (`CPU`, `GPU`, or `GPU.0`, `GPU.1`).
- Precision is always pinned with `INFERENCE_PRECISION_HINT` and read back from the
  compiled model; a mismatch is an `UnsupportedError`, and in benchmarks a failed
  repeat. FP32 everywhere; FP16 and BF16 only where the device lists the capability
  and a probe compile shows it honours the hint. INT8 waits for post-training
  quantization.
- `compile` writes OpenVINO IR (`<name>.<precision>.xml/.bin`), with weights stored
  as FP16 for FP16, and records the precision in the IR's runtime info
  (`edgeforge/precision`), so `infer` runs an IR at its own precision.
- Only `.onnx` (through the ONNX front end alone) and `.xml` IR files are read.
- Benchmarks: ONNX read, inputs fixed to the manifest's shapes, latency hint, one
  stream; `INFERENCE_NUM_THREADS` from the manifest on the CPU. Load time includes
  OpenVINO's ONNX conversion. Each repeat reports device, requested and actual
  precision, and OpenVINO's execution devices.
- The adapter sets `OPENVINO_TELEMETRY_OPTOUT=1` before its first import of
  OpenVINO unless the user set the variable themselves; CI sets it too. A test
  imports the adapter with a fresh home folder and a dead proxy and checks that
  nothing is written.
- `edgeforge device check` runs a test model on every OpenVINO device and lists the
  precisions each one offers. OpenVINO missing is a skip, not a failure.

## Consequences

- Intel GPUs are reachable. The conformance suite has only run on CPU so far; the
  Iris Xe run on Sahana's laptop is what shows the GPU path works.
- Checked on real models (YOLOX-nano, NanoDet-Plus-m 320): OpenVINO FP32 matches ONNX
  Runtime to 2e-5 and 1.4e-4 absolute on outputs up to 3 and 140.
- Code that imports `openvino` directly, outside the adapter, must set the
  variable itself.

## Alternatives considered

- **ONNX Runtime's OpenVINO execution provider**: a separate wheel that replaces the
  stock `onnxruntime` and lags OpenVINO releases; the native API gives precision
  control and IR export.
- **Leave OpenVINO's default precision**: faster numbers, but not the precision the
  manifest records.

## Revisit when

Post-training quantization lands (INT8), or the NPU device in newer Intel chips is
needed.
