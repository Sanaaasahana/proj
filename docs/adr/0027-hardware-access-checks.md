# 0027. Hardware access checks before any device joins an experiment

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Plan revision 4 requires hardware access, model redistribution and SDK licensing to
be verified before devices are relied on. The lab has a Windows laptop, a Raspberry
Pi, an RTX 5080 box and five PCIe/M.2 NPU cards. Each one can fail in a different way:
32-bit Pi OS, a missing driver, no temperature sensor, a vendor tool not installed.
Finding that out in the middle of an experiment wastes the hardware slot.

## Decision

- `edgeforge device check` runs discovery (ADR 0021) plus these checks:
  - Python version and 64-bit architecture;
  - ONNX Runtime, by running a one-node model embedded in the code, plus its
    execution providers;
  - OpenCV for accuracy evaluation;
  - temperature and throttling sensors;
  - NVIDIA GPUs through nvidia-smi;
  - each known PCIe NPU by vendor id: device present, kernel driver bound, vendor
    tool on PATH;
  - free disk space in the model cache.
- Each check ends as `ok`, `warn`, `fail` or `skip`, and never raises. The command
  exits with status 1 if any check fails. `--json` gives the full report, including
  the fingerprint, to attach to an experiment record.
- NPU vendor ids come from the pci.ids database:
  - Hailo `1e60` (Hailo-8 `2864`, Hailo-10H `45c4`);
  - Axelera `1f9d`;
  - DEEPX `1ff4`.
  EdgeCortix has no entry yet, so it is not detected by id.
- SDK licensing is tracked in `docs/licensing/sdks.md`, with a checklist that must
  be complete before an NPU joins an experiment.

## Consequences

- Each lab machine gets a one-command readiness report that can be repeated after
  any driver change.
- NPU checks run on Linux only, where the vendor SDKs run. Windows reports them as
  skipped.
- A `warn` must be carried into results: for example, no temperature sensor means
  thermal fields are recorded as not measured, never as zero.

## Alternatives considered

- **A shell script per platform**: it duplicates discovery logic and can't share the
  fingerprint with the agent.
- **Ask each vendor tool for device status**: those commands differ by SDK version.
  The PCI id and driver binding are stable, and the tools are only checked for being
  on PATH.

## Revisit when

- Vendor runtimes are integrated (Phase 7): replace the PATH check with a real
  inference on each NPU.
- EdgeCortix gets a PCI id in pci.ids, or Sahana confirms the device.
