# 0043. INT8 that runs slower than FP32: cause, Doctor warning, ForgePlan rule

- Status: Accepted
- Date: 2026-12-18
- Deciders: Sahana

## Context

The P2-H1 collection on the development laptop (i5-1135G7, which has AVX-512 VNNI)
measured yolox-s on ONNX Runtime CPU at INT8 with 4 threads at p50 277.7 ms. FP32 with 2
threads took 175.6 ms, and OpenVINO INT8 with 4 threads took 48.2 ms. The 18 Dec evening
plan asked for the cause, a Doctor warning and a ForgePlan rule based on evidence rather
than a list of models.

## Investigation

The run was reproduced in the cloud VM: Linux, 4 vCPUs with AVX-512 VNNI and AMX,
ONNX Runtime 1.32.0. yolox-s was quantized to QDQ the way `edgeforge quantize` does it:
per-channel, MinMax, opset 13, weights int8 symmetric. The calibration samples were
random, which does not affect operator fusion. Each file was timed at 2 threads, and
ONNX Runtime's optimized graph and per-operator profile were read.

| File | p50 | Optimized graph | Time by operator |
|---|---|---|---|
| FP32 | 104 ms | 83 Conv (fused SiLU) | Conv 87% |
| INT8, signed activations (S8S8, what we make) | 230 ms | 80 float Conv, 494 DequantizeLinear, 246 QuantizeLinear | Conv 58%, DQ 22%, Q 8% |
| INT8, unsigned activations (U8S8) | 47 ms | 83 QLinearConv, QLinearSigmoid/Mul/Concat/Add | QLinearConv 58% |
| S8S8 with `session.qdqisint8allowed=1` | 573 ms | 83 QLinearConv | QLinearConv 96% |

At 4 threads S8S8 took 152 ms and U8S8 took 25 ms.

**Cause.** On x86, ONNX Runtime's CPU provider does not fuse QDQ node groups whose
activations are signed int8. The convolutions therefore run in float, and every tensor
is also dequantized and quantized again, which is slower than plain FP32. Forcing the
fusion with the session option produces integer kernels, but its signed x signed
convolution path on x86 is slower still. With unsigned activations, the same graph
fuses fully and runs 2.2x faster than FP32.

We quantize activations as signed int8 with zero point 0 (ADR 0034) because TensorRT
requires it. OpenVINO handles that format well, as the laptop's 48.2 ms shows. ONNX
Runtime CPU on x86 does not.

## Decision

- **Doctor warning** `int8_signed_activations_slow_on_x86_cpu`. It fires for a QDQ file
  diagnosed on onnxruntime CPU at INT8 on an x86 machine when the file stores no uint8
  tensor. Unsigned activations store uint8 zero points, so no uint8 tensor means signed
  activations. It is a warning, not an error, because the file runs correctly. The fix
  it suggests is OpenVINO on Intel CPUs, or FP32 on onnxruntime.
- **ForgePlan rule (evidence, not names).** Before limits are checked, an INT8 variant is
  set aside when an FP32 variant of the same source model, on the same backend, device
  and threads, has a p50 latency no higher and is no worse on every other non-accuracy
  metric the spec uses that the INT8 variant measured. Quantization only pays through
  speed or size. An INT8 file that gives neither is dominated, since post-training
  quantization does not improve accuracy. Set-aside variants and the reason are listed
  in the plan result (`set_aside`) and printed by `plan` and `fit`. An INT8 variant that
  is slower but smaller stays in the plan, because a memory limit may need it.
- **Source identity.** Candidates now carry the hash of the float model their file was
  made from (`source`). It is read from quantization records (`plan --variants-dir`)
  or from fit's own variant files. A file without a record is its own source. When the
  source is unknown, the rule does not apply.

## Consequences

- On x86 laptops, ForgePlan stops picking ONNX Runtime INT8 files that are slower than
  FP32. The Doctor explains why before anything is measured.
- The P2-H1 data stays valid. ORT CPU INT8 cells measured what the format really does,
  and they are kept as they are.
- ONNX Runtime CPU on x86 still gets no fast INT8 from EdgeForge. That needs
  activation-unsigned (U8S8) files made per backend.

## Alternatives considered

- **Hard-code "no ORT CPU INT8 on x86".** Simple, but wrong on ARM, where ONNX Runtime
  fuses signed QDQ by default, and wrong for U8S8 files. The measurement-based rule
  covers every backend.
- **Set `session.qdqisint8allowed=1` in the ORT adapter.** It fuses, but measured 2.5x
  slower than leaving it unfused.
- **Switch all INT8 to U8S8.** It would break TensorRT, which needs zero points of 0.

## Revisit when

- Per-backend activation types are added: U8S8 files for ONNX Runtime CPU on x86, S8S8
  for TensorRT and OpenVINO. That needs a quantization-record field and an INT8 variant
  per activation type in profiling.
- ONNX Runtime fuses or speeds up S8S8 on x86. Re-run this table on each ONNX Runtime
  upgrade.
