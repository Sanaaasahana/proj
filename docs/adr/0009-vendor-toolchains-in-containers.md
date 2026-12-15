# 0009. Vendor compilers in per-vendor containers, SDKs supplied by the user

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

Each NPU vendor ships its own compiler and runtime with pinned, often conflicting
versions, usually behind a developer-account download and under licence terms that may
forbid redistribution. Known constraints in the lab: Hailo-8 needs HailoRT 4.x and
Hailo-10H needs HailoRT 5.x, and the two drivers cannot be loaded on one host; DeepX
DX-COM needs an x86 Ubuntu host; Axelera Voyager builds on Ubuntu 22.04 or 24.04;
TensorRT 10.8 or later is needed for RTX 50-series GPUs.

## Decision

We will run each vendor's compiler in its own container image on a compile host (the
RTX 5080 machine running Ubuntu is the natural one). EdgeForge provides the Dockerfiles
and adapters but never bundles or redistributes a vendor SDK: the user downloads it with
their own account and builds the image locally. Runtimes for devices run on the
device's own host through its agent. Hailo-8 and Hailo-10H go in different hosts.

## Consequences

- Conflicting SDK versions cannot break each other or the core.
- Sahana must download each SDK with her developer accounts.
- Until each vendor's terms are checked, NPU compile jobs on the hosted server run only
  for Sahana's own account; CPU and GPU backends are unaffected.
- A vendor whose SDK stalls moves after v1.0 without blocking the release.

## Alternatives considered

- **Install all SDKs on one host**: version conflicts (the Hailo drivers cannot coexist)
  and no isolation from untrusted models.
- **Bundle SDKs in EdgeForge images**: not permitted by most vendor licences.

## Revisit when

Not expected.
