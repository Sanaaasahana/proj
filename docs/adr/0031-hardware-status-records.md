# 0031. Hardware status records

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Plan revision 4 gives every device and backend pair a status: supported, discovered,
untested or unsupported. The lab mixes runtimes that work (ONNX Runtime and OpenVINO
on CPUs), a GPU that has not been tried yet (the laptop's Iris Xe), and accelerators
EdgeForge has no adapter for yet (RTX 5080, the NPUs). Planning, experiments and the
UI need to tell these apart from evidence, not from memory.

## Decision

- **Contract.** `HardwareStatusReport` (`hardware-status.v1`) is one record per
  machine. It carries the fingerprint id, the hostname, the time it was generated and
  the EdgeForge version. It has one entry per installed backend and device pair,
  plus one per accelerator that no adapter covers.
- **What each status means.** The contract enforces these:
  - **supported**: the conformance suite (ADR 0028) passed on this device with this
    runtime version. The entry carries the evidence: when the suite ran, and which
    cases passed, failed or were skipped. At least one case must have passed and
    none failed.
  - **untested**: the runtime is installed, it lists the device, and its access
    check did not fail, but the suite has not run. The entry carries no evidence.
  - **discovered**: the hardware is present but EdgeForge has no adapter. The entry
    has no backend or device. This holds even when the hardware's own check failed
    (driver not bound); the reason says so.
  - **unsupported**: the suite failed, or the runtime's access check for that device
    failed. The reason names the failed cases or the check.
- **Derived, never typed in.** `edgeforge.agent.hardware_status.derive_status`
  builds the record from the access checks (ADR 0027), the installed adapters and,
  if they ran, the conformance reports. A failed access check outranks a passing
  suite. `edgeforge device status [--conformance] [--out FILE] [--json]` runs it.
- **Versions.** A record is evidence for the runtime versions it names. After an
  upgrade, the pair counts as untested until the suite runs again.

## Consequences

- Experiments and the Phase 3 prototype can pick devices whose status is supported.
- The record is a file for now. When the server and device registry arrive
  (Phase 4), agents send it at registration, and the server keeps the history.
- Accelerators move from discovered to untested when their adapter lands (TensorRT,
  the NPU SDKs), without any change to this contract.

## Alternatives considered

- **Status from access checks only**: an access check runs one tiny model and
  proves little about compile, precision or benchmark behaviour.
- **A hand-kept compatibility table in the docs**: it goes stale silently, and it
  cannot tell two machines of the same model apart.

## Revisit when

The server starts storing records, or an adapter needs a per-model status (an NPU
that compiles only some operators).
