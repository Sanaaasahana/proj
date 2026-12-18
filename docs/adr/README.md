# Architecture decision records

Each significant decision is recorded here as a short ADR, so that anyone can see what
was decided, why, and what would make us revisit it.

## Process

1. Copy [`0000-template.md`](0000-template.md) to `NNNN-short-title.md`, using the next
   free four-digit number. Numbers are never reused.
2. Fill it in and open a pull request. While the pull request is open the status is
   `Proposed`.
3. Merging the pull request accepts the decision: set the status to `Accepted` and the
   date in the same pull request before merge.
4. Decisions are never edited after acceptance except to change their status. To change
   a decision, write a new ADR and mark the old one `Superseded by NNNN`.

## Index

| No. | Title | Status |
| --- | ----- | ------ |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-one-core-library-two-modes.md) | One core library, run as a hosted server or a local CLI | Accepted |
| [0003](0003-fastapi-and-react-spa.md) | FastAPI for the API and a React single-page app for the web UI | Accepted |
| [0004](0004-postgresql-and-sqlite.md) | PostgreSQL in server mode, SQLite in local mode, one schema | Accepted |
| [0005](0005-content-addressed-artifact-store.md) | Content-addressed artifact store | Accepted |
| [0006](0006-job-queue-in-postgresql.md) | Job queue as a PostgreSQL table, pulled by workers and agents | Accepted |
| [0007](0007-device-agents-outbound-only.md) | Device agents that connect out over HTTPS | Accepted |
| [0008](0008-onnx-input-and-ptq-only.md) | ONNX-only model input and post-training quantization only in v1 | Accepted |
| [0009](0009-vendor-toolchains-in-containers.md) | Vendor compilers in per-vendor containers, SDKs supplied by the user | Accepted |
| [0010](0010-versioned-pydantic-contracts.md) | Versioned data contracts as Pydantic models with JSON Schema | Accepted |
| [0011](0011-backend-adapters-and-conformance-suite.md) | One backend interface with a shared conformance suite | Accepted |
| [0012](0012-measured-predicted-simulated.md) | Measure before predicting, and keep measured, predicted and simulated apart | Accepted |
| [0013](0013-security-baseline.md) | Security baseline for a server that runs untrusted models | Accepted |
| [0014](0014-docker-compose-hosting.md) | Self-hosting with Docker Compose and Caddy | Accepted |
| [0015](0015-job-runner-limits-by-sampling.md) | Job runner enforces memory limits by sampling the process tree | Accepted |
| [0016](0016-job-reliability-heartbeats-fencing-idempotency.md) | Job reliability: device heartbeats, fenced leases and idempotent reports | Accepted |
| [0017](0017-benchmark-manifest-v2.md) | Benchmark manifest and result version 2, and how old versions upgrade | Accepted |
| [0018](0018-split-registry-and-content-hashed-splits.md) | Split registry with content-hashed, frozen dataset splits | Accepted |
| [0019](0019-immutable-research-records.md) | Registered hypotheses and protocols are immutable, hash-pinned records | Accepted |
| [0020](0020-statistics-with-scipy.md) | Experiment statistics on NumPy and SciPy, resampling devices | Accepted |
| [0021](0021-device-fingerprint-discovery.md) | Device fingerprint and basic hardware discovery | Accepted |
| [0022](0022-onnxruntime-cpu-benchmark-runner.md) | ONNX Runtime CPU benchmark runner | Accepted |
| [0023](0023-thermal-sampling-and-background-load.md) | Thermal sampling, throttling detection and background CPU load | Accepted |
| [0024](0024-agent-v0-local-control-plane.md) | Agent v0 with a local database control plane | Accepted |
| [0025](0025-curated-model-registry.md) | Curated model registry pinned by hash, permissive licences only | Accepted |
| [0026](0026-coco-evaluator-and-frozen-coco-splits.md) | Own COCO box evaluator, checked against pycocotools, and frozen COCO splits | Accepted |
| [0027](0027-hardware-access-checks.md) | Hardware access checks before any device joins an experiment | Accepted |
| [0028](0028-backend-adapter-interface.md) | Backend adapter interface and conformance suite | Accepted |
| [0029](0029-openvino-backend.md) | OpenVINO backend for Intel CPUs and GPUs | Accepted |
| [0030](0030-custom-model-io-contract-and-sandboxed-inspection.md) | Custom model I/O contract and sandboxed inspection | Accepted |
| [0031](0031-hardware-status-records.md) | Hardware status records | Accepted |
| [0032](0032-compatibility-doctor.md) | Hardware Compatibility Doctor | Accepted |
| [0033](0033-calibration-sets.md) | Calibration sets | Accepted |
| [0034](0034-post-training-quantization.md) | Post-training quantization (FP16 and INT8) | Accepted |
| [0035](0035-nvidia-backends-onnxruntime-cuda-tensorrt.md) | NVIDIA backends: ONNX Runtime CUDA and TensorRT providers | Accepted |
| [0036](0036-device-profiling-and-phase1-gate.md) | Device profiling and the Phase 1 measurement gate | Accepted |
| [0037](0037-forgeplan-v0.md) | ForgePlan v0: exhaustive planning over profiled variants | Accepted |
| [0038](0038-h1-protocol-configuration-splits.md) | Configuration keys as split samples, and the H1 holdouts | Accepted |
| [0039](0039-protocol-collection-on-daily-use-machines.md) | Collecting a frozen protocol on a machine in daily use | Accepted |
| [0040](0040-forgepredict-v0.md) | ForgePredict v0: boosted trees on a latency prior, with split-conformal intervals | Accepted |
| [0041](0041-runtime-adaptation-v0.md) | Basic runtime adaptation: window verdicts, a bounded ladder, explicit events | Accepted |
| [0042](0042-fit-command.md) | `edgeforge fit`: evidence, plan, file, one report | Accepted |
| [0043](0043-int8-slower-than-fp32.md) | INT8 that runs slower than FP32: cause, Doctor warning, ForgePlan rule | Accepted |
| [0044](0044-exploratory-within-device-analysis.md) | An exploratory within-device analysis, kept apart from the registered H1 analysis | Accepted |
