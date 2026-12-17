# Vendor SDK licensing checklist

This lists what EdgeForge needs from each accelerator vendor, under which terms, and
what is still open. Nothing here is legal advice. Each row says whether its terms
were read at the source (**Read**) or only located (**To read**). Checked on
16 December 2026.

EdgeForge uses each SDK in two places:

- **Host runtime**: the library that runs a compiled model. It is installed on the
  lab machine next to the agent.
- **Compiler**: the tool that turns ONNX into the vendor's format. It runs in a
  build step.

EdgeForge never bundles vendor SDKs in its own packages. Each lab machine installs
them from the vendor. That keeps redistribution questions out of EdgeForge's
releases, but the hosted service's use of compilers still needs the terms below.

| Vendor / device | Component | Terms | Status | Source |
| --- | --- | --- | --- | --- |
| Hailo-8, Hailo-10H | HailoRT (`libhailort`, `pyhailort`, `hailortcli`) | MIT | Read | [HailoRT README, Licenses](https://github.com/hailo-ai/hailort) |
| Hailo-8, Hailo-10H | HailoRT GStreamer plugin (`hailonet`) | LGPL-2.1-or-later | Read | same |
| Hailo-8, Hailo-10H | Hailo Model Zoo | MIT (code; each model keeps its own licence) | Read | [hailo_model_zoo LICENSE](https://github.com/hailo-ai/hailo_model_zoo) |
| Hailo-8, Hailo-10H | Dataflow Compiler (DFC) | Download from the Hailo Developer Zone (account needed) | To read | [Developer Zone](https://hailo.ai/developer-zone/), [community thread on DFC licence](https://community.hailo.ai/t/dataflow-compiler-license/5413) |
| Hailo-10H | Firmware | Vendor terms | To read | [community thread](https://community.hailo.ai/t/hailo-10h-firmware-license/18747) |
| Axelera Metis (M.2, PCIe) | Voyager SDK (runtime and compiler) | Axelera EULA ("by using this Software you accept the End User License Agreement"); open-source parts licensed separately | To read (EULA text) | [voyager-sdk LICENSE.txt](https://github.com/axelera-ai-hub/voyager-sdk), [Axelera EULA](https://axelera.ai/eula) |
| DEEPX DX-M1 | DX-RT runtime, DX-COM compiler | Proprietary. Provided only to customers supplied with DEEPX NPUs; a licence must be obtained from DEEPX or an authorised distributor | Read (DX-RT) | [dx_rt LICENSE](https://github.com/DEEPX-AI/dx_rt) |
| EdgeCortix SAKURA | MERA SDK | MERA Software EULA | To read | [MERA EULA](https://www.edgecortix.com/en/software-licensing-agreement) |
| NVIDIA RTX 5080 | TensorRT (>=10.8,<11 with onnxruntime-gpu 1.32, ADR 0035) | NVIDIA TensorRT Software License Agreement | To read | [TensorRT SLA](https://docs.nvidia.com/deeplearning/tensorrt/sla/index.html) |
| Any | ONNX Runtime | MIT | Read (already a dependency) | [onnxruntime LICENSE](https://github.com/microsoft/onnxruntime) |
| Intel CPU, Intel GPU | OpenVINO (`openvino` on PyPI, optional extra) | Apache-2.0 (package metadata; third-party notices ship in the wheel). Its `openvino-telemetry` dependency (Apache-2.0) sends usage events unless `OPENVINO_TELEMETRY_OPTOUT=1`; the EdgeForge adapter sets it (ADR 0029) | Read (package metadata) | [openvino on PyPI](https://pypi.org/project/openvino/) |

## Before an NPU joins an experiment

For each vendor, every box must be ticked. Record the date and the answer in the
row above.

- [ ] Sahana has a developer account and can download the SDK (Hailo Developer
      Zone; Axelera, DEEPX and EdgeCortix customer portals).
- [ ] The EULA allows benchmarking and publishing results. Some EULAs restrict
      publishing benchmark numbers.
- [ ] The EULA allows running the compiler as part of a hosted service for other
      users, or EdgeForge limits that vendor to users' own machines.
- [ ] The runtime can be installed on the lab host's OS. Already known: HailoRT 4.x
      (Hailo-8) and 5.x (Hailo-10H) drivers cannot both load on one host; DX-COM
      needs x86 Ubuntu; Voyager compiles on Ubuntu 22.04/24.04 (x86 or ARM64).
- [ ] `edgeforge device check` on that host shows the device with a bound driver
      and the vendor tool on PATH.

## DEEPX in particular

DEEPX's runtime licence forbids use outside licensed customers and authorised
organisations. EdgeForge can support DEEPX only on machines whose owners hold that
licence. It must never fetch, mirror or ship DX-RT or DX-COM itself.
