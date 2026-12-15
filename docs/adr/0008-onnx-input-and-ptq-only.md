# 0008. ONNX-only model input and post-training quantization only in v1

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

Uploaded models are untrusted input on a shared server. PyTorch checkpoints can execute
code when loaded. Every vendor compiler in the lab (TensorRT, OpenVINO, Hailo Dataflow
Compiler, Axelera Voyager, DeepX DX-COM, EdgeCortix MERA) accepts ONNX. The design
document also lists pruning, mixed precision and quantization-aware training, each of
which needs a training loop and a large validation effort.

## Decision

In v1 we will accept models only as ONNX, and compress them only with post-training
quantization (FP16 and INT8) and input resolution changes. On NPUs the backend adapter
maps EdgeForge's request onto the vendor's own quantizer and calibration flow.
Calibration data is always kept separate from evaluation data.

## Consequences

- No user-supplied Python code is executed to load a model.
- ONNX files are still untrusted: they can reference external data files by path,
  declare huge tensors or use custom operator domains. Inspection must reject external
  data paths outside the upload, enforce size limits and run in the isolated job
  sandbox (ADR 0013).
- Users with PyTorch models must export to ONNX themselves until a sandboxed import
  exists.
- Models whose accuracy drops too far under PTQ have no fix in v1.

## Alternatives considered

- **PyTorch import in v1**: convenient, but loading arbitrary checkpoints is code
  execution; deferred to an allowlisted, sandboxed importer after v1.0.
- **Mixed precision and QAT in v1**: more accuracy headroom, but each adds a training
  stack and validation burden that would delay the hosted beta.

## Revisit when

PTQ misses the accuracy limit on the target models: then mixed precision, then QAT.
