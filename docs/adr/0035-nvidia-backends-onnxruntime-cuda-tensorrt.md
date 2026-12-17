# 0035. NVIDIA backends: ONNX Runtime CUDA and TensorRT providers

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

The lab has an RTX 5080 (Blackwell). The plan's Phase 2 asks for an NVIDIA backend
using CUDA and TensorRT (10.8 or newer for RTX 50-series), with conformance tests that
skip where there is no GPU and the hardware status left "untested" until a run on that
machine. The cloud CI and Sahana's laptop have no NVIDIA GPU, so nothing GPU-side can
be run before then. Checked on 16 Dec: `onnxruntime-gpu` 1.32 on PyPI is built for
CUDA 13 (its `cuda`/`cudnn` extras pull the CUDA 13 runtime and cuDNN 9); TensorRT's
current release is 11.5, and TensorRT 11 removed the FP16/INT8 builder flags and
implicit calibration in favour of strongly typed networks and explicit Q/DQ.

## Decision

- **Two adapters over ONNX Runtime's GPU build**, in
  `edgeforge.backends.onnxruntime_gpu`, registered as `onnxruntime-cuda` and
  `onnxruntime-tensorrt`. Both use device 0, named `GPU`.
  - `onnxruntime-cuda` runs the file as stored: FP32, or FP16 for a file stored in
    FP16; `compile` converts an FP32 file to FP16 with the converter from ADR 0034.
    It claims no quantized format: the CUDA provider would run QDQ pairs in float,
    and calling that INT8 would be false.
  - `onnxruntime-tensorrt` builds a TensorRT engine when the session loads: FP32,
    FP16 (`trt_fp16_enable`), and INT8 for QDQ files (`trt_int8_enable`, explicit
    quantization). Nodes TensorRT rejects run on the CUDA provider. Engines are not
    cached, so each repeat's load time includes the build and repeats stay alike.
- **TensorRT through ONNX Runtime, not the TensorRT Python API, for now.** The
  provider handles engine building, device buffers and CUDA streams, and the same
  QDQ files from ADR 0034 work unchanged. A direct adapter would need a CUDA memory
  library and code for TensorRT 10 and 11 separately, none of which can be tested
  before the RTX run.
- **No silent CPU fallback.** ONNX Runtime quietly runs on the CPU when a GPU
  provider fails to start. Every session must report the GPU provider first, or it
  is an error; `GPU` is offered only after a probe model ran correctly on it; each
  repeat reports its providers and device id and `check_repeat` verifies them.
- **Stored precision in benchmarks.** `Backend.converts_on_load` is new: True for
  OpenVINO and TensorRT (they convert FP32 while loading), False for the ONNX
  Runtime CPU and CUDA adapters. For the latter a benchmark at FP16 needs a file
  stored in FP16, so the label always matches what ran.
- **Installation.** `onnxruntime-gpu` replaces `onnxruntime` (same module), so it is
  not an EdgeForge extra (the lock file would have to hold both). On the RTX box:
  `pip uninstall onnxruntime`, `pip install 'onnxruntime-gpu[cuda,cudnn]'`, then
  `pip install 'tensorrt-cu13>=10.8,<11'`. The ONNX Runtime CPU adapter now reads its
  version from either package.
- **Supported TensorRT: >=10.8,<11 (added 17 Dec).** Found while setting up the RTX
  5080 (Windows 11, driver 610.88, CUDA 13.3): onnxruntime-gpu 1.32's TensorRT
  provider is built against TensorRT 10 and loads `nvinfer_10.dll`, so TensorRT 11.5
  does not work with it; TensorRT 10.16.1 (`tensorrt-cu13`) installs and loads. The
  adapter refuses a pip-installed TensorRT outside the range before probing, and
  `edgeforge device check` names the range. TensorRT from system libraries (no pip
  package) is left to the probe.
- **Device check.** `edgeforge device check` reports both adapters: skipped when the
  GPU build is absent, failed with the probe's reason when it is present but the GPU
  does not start, OK with the precisions when a test model ran.
- **Libraries from pip wheels.** On Windows ONNX Runtime does not find the CUDA,
  cuDNN and TensorRT DLLs of the pip wheels unless their folders are on `PATH`, and
  the GPU probe then fails (found on the RTX 5080, 17 Dec). Before the first GPU
  session in a process the adapter calls `onnxruntime.preload_dlls()` (CUDA and cuDNN;
  its printed warnings are captured and logged) and, on Windows, adds the wheels' DLL
  folders (`nvidia/*/bin`, `nvidia/cu13/bin/x86_64`, `tensorrt_libs`; preload_dlls does
  not cover TensorRT) with `os.add_dll_directory` and to the front of `PATH`. Problems
  are not fatal by themselves but are appended to the error of a GPU session that
  fails to start.
- **Status.** Hardware status stays "untested" until the conformance suite runs on
  the RTX 5080 (`edgeforge device status --conformance`).
- **Evidence, 17 Dec 2026, RTX 5080 box** (Windows 11, driver 610.88, onnxruntime-gpu
  1.32.0, TensorRT 10.16.1 via `tensorrt-cu13`, CUDA runtime 13.5, cuDNN 9.29):
  `onnxruntime-cuda` GPU passed 8/8 conformance cases, `onnxruntime-tensorrt` GPU
  9/9, `onnxruntime` CPU 9/9, so all three are supported there. The status records
  themselves are not committed.

## Consequences

- CI checks everything except the GPU: the adapters' logic runs against a simulated
  GPU (CPU sessions that report the GPU provider), including the conformance cases
  other than the timed benchmark repeat.
- Peak accelerator memory is still reported as not measured; ONNX Runtime does not
  expose it per session. NVML sampling is a later step.
- Load times on TensorRT include engine builds (seconds to minutes per model).
- TensorRT stays under NVIDIA's licence on the user's machine; EdgeForge does not
  redistribute it (docs/licensing/sdks.md).

## Alternatives considered

- **Direct TensorRT Python API.** More control (timing caches, profiles, layer
  precisions) but two API generations and a CUDA buffer library, untestable now.
  Revisit after the first RTX run.
- **TensorRT for RTX** (NVIDIA's consumer-GPU variant with its own ONNX Runtime
  plugin package). Aimed at RTX cards, but newer and a separate install; worth
  comparing once the RTX box runs the standard providers.
- **One adapter with a provider option.** Results must name what ran; two backend
  names keep CUDA and TensorRT numbers apart in manifests and status records.

## Revisit when

- The RTX 5080 conformance run fails for a version reason (CUDA, cuDNN or TensorRT
  mismatch), or passes and status can become "supported".
- Multi-GPU machines need devices other than 0.
- Engine build time dominates benchmarks: add a hash-keyed engine cache as an
  artifact, measured separately from load time.
