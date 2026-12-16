# 0032. Hardware Compatibility Doctor

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

The design document's Hardware Compatibility Doctor answers one question: will this
model run on this backend and device, and if not, what should the user change? Users
otherwise see raw runtime errors, often several lines of C++ source paths. The
pieces it needs now exist:
- sandboxed inspection (ADR 0030);
- backend adapters that report their devices and precisions (ADR 0028);
- hardware status records (ADR 0031).

## Decision

- `edgeforge.doctor.diagnose(model, backend, device, precision)` returns a
  `Diagnosis` made of findings. Each finding has a code, a severity (error, warning
  or info), a message, a suggested fix and the evidence.
- **The verdict:**
  - any error means will not run;
  - with no trial, the verdict is unknown, because running is not proven;
  - warnings mean runs with warnings;
  - otherwise, runs.
- **Sources, cheapest first:**
  1. Sandboxed inspection. If it fails, nothing else runs.
  2. The backend and device:
     - unknown, broken or uninstalled backend;
     - device not available;
     - precision not offered (for INT8, the fix points to quantization);
     - the hardware status record, when given. Unsupported is an error. Untested,
       stale (another runtime version) or missing is a warning.
  3. Static model checks:
     - ONNX Runtime contrib operators on another backend is an error;
     - dynamic input dimensions are info on CPU and a warning on accelerators;
     - model files larger than half the machine's RAM get a warning.
     The inspection summary now counts operators per type for this.
  4. A trial in a child process. The backend compiles at the requested precision and
     runs once on random inputs, with symbolic dimensions set to 1. The limits are
     300 s and 4 GiB, so a diagnosis cannot take a laptop down.
- **Runtime errors are translated by patterns** taken from real messages: ONNX
  Runtime 1.32 "Could not find an implementation", "is not a registered function/op",
  the opset guarantee and the IR version; OpenVINO 2026.5 "No conversion rule found
  for operations"; and our own precision read-back. An unmatched message is still a
  `runtime_error` finding that carries the raw text.
- `edgeforge doctor MODEL [--backend --device --precision --status FILE --no-trial
  --json]` exits 1 unless the verdict is runs or runs with warnings.

## Consequences

- New adapters (TensorRT, NPUs) only add error patterns; the flow stays the same.
- A passing trial proves one run on random inputs, not accuracy. The golden samples
  (ADR 0030) and the evaluator cover accuracy.
- The patterns can break when a runtime rewords its messages. The fallback keeps the
  raw message, so nothing is lost, and the pattern tests show the change.

## Alternatives considered

- **Static operator support tables per backend**: they go stale with every runtime
  release. The trial asks the installed runtime itself.
- **Running the trial in-process**: a crash or memory blow-up in the runtime would
  take the caller down.

## Revisit when

NPU adapters arrive. Their compilers report partial support per operator, which
deserves its own findings.
