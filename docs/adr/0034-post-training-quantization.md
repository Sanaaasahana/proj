# 0034. Post-training quantization (FP16 and INT8)

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Phase 2 asks for FP16 and INT8 versions of a model, with the accuracy they cost
against FP32. Until now INT8 was refused everywhere ("needs post-training
quantization"), and nothing stopped a reduced model from being benchmarked under the
wrong label: an INT8 file run as "fp32" would report INT8 speed as FP32 speed. On
Sahana's laptop every heavy step must stay within bounded memory and time.

## Decision

- **Tool.** ONNX Runtime's own tools (1.32):
  - FP16: `convert_float_to_float16` with `keep_io_types`, so inputs and outputs stay
    float32 and callers feed the same tensors.
  - INT8: static quantization to the **QDQ** format (QuantizeLinear/DequantizeLinear
    around float operators), symmetric int8 activations and weights (S8S8, all zero
    points 0), MinMax calibration on a calibration set (ADR 0033), per-channel weight
    scales by default (`--no-per-channel` for per-tensor). QDQ is the format ONNX
    Runtime, OpenVINO and TensorRT all read, and S8S8 with zero points of 0 is what
    TensorRT and ONNX Runtime's GPU path require, so one INT8 file serves the CPU,
    Intel and NVIDIA backends.
  - `--reduce-range` keeps weights in 7 bits. ONNX Runtime documents that its int8
    kernels on x86 CPUs without VNNI (AVX2, AVX-512 without VNNI) can saturate; CI
    hit this: on a Windows runner the first QDQ test model (uint8 activations, full
    int8 weights) was off by 2.5 where VNNI machines were within 0.1. Sahana's
    laptop (i5-1135G7) has VNNI; agents on older x86 CPUs should use the flag. The
    conformance suite's QDQ model uses 7-bit weights so it tests running a QDQ
    model, not the CPU's int8 instruction set.
- **Preparing the model, in the child:**
  - graph inputs that are initializers (old exporters list every weight there) are
    dropped; the quantizer otherwise built a NanoDet-Plus graph that does not run;
  - for per-channel scales the opset is raised to 13 (all five registry models are
    opset 11), since the `axis` attribute needs it;
  - the prepared model must give the source's outputs (1e-4) on a calibration sample;
  - ONNX Runtime's pre-processing (shape inference, graph optimisation) runs without
    symbolic shape inference, which would need sympy and only matters for dynamic
    shapes;
  - operator-set imports no node uses are removed afterwards: the pre-processing
    declares domains such as `org.pytorch.aten` that inspection (ADR 0030) refuses.
- **Not used:** `CalibMaxIntermediateOutputs`. In ONNX Runtime 1.32 it throws the
  collected ranges away instead of merging them (`collect_data` clears the list
  without computing it). MinMax keeps two numbers per tensor per sample, so memory
  stays small without it.
- **Bounded runs.** Quantizing runs in a runner child (ADR 0015), default 4 GiB and
  30 minutes (`--memory-mb`, `--timeout-s`). YOLOX-s, the largest registry model,
  peaked at 1.2 GiB. The output is written as a hidden `.part` file, inspected in
  another child, checked (INT8 must be QDQ, FP16 must store FP16 weights; inputs and
  outputs unchanged; one smoke inference with finite outputs), then renamed. Nothing
  is overwritten; a failed run leaves no file.
- **Record.** `<out stem>.quantization.yaml` (`quantization-record.v1`): source and
  output SHA-256, precision, method, INT8 settings with the calibration id and sample
  count, tool and EdgeForge versions, time, and optional accuracy.
- **Accuracy delta.** For registry models, `--annotations/--images` on
  `edgeforge quantize`, or `edgeforge eval quantized` afterwards, scores the FP32
  source and the reduced model on the same images (a frozen split with
  `--split`), each in its own limited child, and records COCO box AP for both and
  `delta = reduced - fp32`. A run with `--limit` is marked `limited` (a quick check,
  not a result). Evaluation uses half the cores by default so the laptop stays usable.
  Custom models have no decoder in EdgeForge, so they get no accuracy delta yet.
- **A model's stored precision is now checked everywhere.** Inspection reports the
  quantization format (`qdq`, `qoperator`, or none) and the float type most weights
  are stored in. The rule (`check_precision`):
  - an FP32 model runs at the precisions the adapter converts to;
  - a quantized model runs only as INT8, and only on adapters listing its format in
    the new `Backend.quantized_formats` (ONNX Runtime and OpenVINO: `{"qdq"}`);
    QOperator and dynamically quantized models are refused for now;
  - an FP16 (or BF16) model runs only at that precision, where the adapter offers it.

  Adapters apply it in `compile`; benchmarks inspect the ONNX file in a child before
  any repeat (`check_model`), which also means a benchmark never opens an uninspected
  model; the Doctor reports it as `precision_unsupported` with a fix. The conformance
  suite gains `runs_prequantized`: an embedded QDQ model runs, compiles at INT8 and
  is refused at float precisions.

## Consequences

- FP16 files run where FP16 is offered: OpenVINO on GPUs and FP16-capable CPUs, and
  the NVIDIA backends next. ONNX Runtime CPU does not claim FP16, so on Sahana's
  laptop (i5-1135G7, no FP16 on CPU) an FP16 model benchmarks only on the Iris Xe GPU.
  Its accuracy is still measured, since evaluation runs ONNX Runtime directly.
- CI checks mechanics on tiny models and synthetic images. The real accuracy deltas
  need the COCO images on Sahana's laptop: for each registry model, a calibration set
  (`edgeforge data calibration`), then `edgeforge quantize --model-id ... --precision
  int8 --calibration ... --annotations ... --images ... --split ...`.
- Benchmarks now start one extra short child per run (the inspection).

## Alternatives considered

- **OpenVINO's quantizer (NNCF).** OpenVINO already runs the QDQ file in int8, and a
  second tool would double the variants to evaluate. Reconsider if OpenVINO-specific
  accuracy recovery is needed.
- **uint8 activations (U8S8).** ONNX Runtime's CPU default in older releases, but
  TensorRT needs zero points of 0 and it saturates more easily without VNNI.
- **QOperator format** (QLinearConv and friends). Only ONNX Runtime runs it well;
  QDQ is read by ONNX Runtime, OpenVINO and TensorRT.
- **Dynamic quantization.** Meant for transformer-style matrix multiplications; for
  convolutional detectors static calibration is the standard and is what the
  calibration sets exist for.
- **Labelling only, no stored-precision checks.** Cheaper, but a QDQ file benchmarked
  as "fp32" would publish INT8 speed as FP32 speed.

## Revisit when

- A registry or custom model exceeds 2 GiB (external-data output is needed).
- Accuracy deltas on COCO are too large for a model: try percentile or entropy
  calibration, or keep sensitive layers in float (`nodes_to_exclude`).
- ONNX Runtime fixes `CalibMaxIntermediateOutputs`, or its quantizer API changes.
- Custom models need an accuracy delta: that needs a decoder from their I/O contract.
