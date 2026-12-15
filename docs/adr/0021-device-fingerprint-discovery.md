# 0021. Device fingerprint and basic hardware discovery

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Every benchmark result must name the exact machine it ran on, and the agent registers
with a `DeviceFingerprint` (agent protocol, `edgeforge.contracts.agent`). Phase 1 needs the agent to fill
it in on the laptop and the Raspberry Pi, and later on the lab PCs with the RTX 5080
and the NPU cards. The fingerprint hash must change when hardware, OS or drivers change
(those change measurements) and must not change for reasons that do not.

## Decision

`edgeforge.agent.fingerprint.discover()` builds the fingerprint on Linux and Windows,
plus a discovery report with what the fingerprint leaves out.

- **Machine id**: a random UUID created once in the agent's state directory
  (`EDGEFORGE_AGENT_HOME`, else `$XDG_STATE_HOME/edgeforge/agent` or
  `%LOCALAPPDATA%\EdgeForge\agent`), written atomically. A corrupt id file is an error,
  never a reason to make a new id, because a new id splits the device's history.
- **CPU flags**: only the instruction sets that change inference speed (SSE4, AVX,
  AVX2, FMA, F16C, AVX-512 subsets, AVX-VNNI, AMX; Arm ASIMD, dot product, FP16, I8MM,
  BF16, SVE; NEON and VFPv4 on 32-bit Arm). Security-mitigation flags would change the
  hash after a microcode update with no effect on speed.
- **CPU model**: Linux `model name` on x86; on Arm the core name from the implementer
  and part ids (Cortex-A76 for a Pi 5), since `model name` there is only the ISA.
  Windows reads the registry name and `IsProcessorFeaturePresent`.
- **Architecture**: a 32-bit Python on a 64-bit Arm kernel (32-bit Raspberry Pi OS) is
  `armv7l`, because that is what it can run.
- **Accelerators**: PCI display controllers are GPUs; processing accelerators (class
  0x12) and co-processors (0x0b40, how Hailo-8 enumerates) are NPUs. Names come from
  pci.ids when installed, else raw ids. NVIDIA name, driver and memory come from
  `nvidia-smi` (20 s timeout), matched by PCI address. Out-of-tree drivers report their
  module version. Accelerators are sorted by content so bus order does not change the
  hash. On Windows only PCI display adapters are listed (no NPUs yet), and memory only
  where nvidia-smi gives it, because `AdapterRAM` is capped at 4 GiB.
- **Not in the fingerprint**: board name (device-tree model), PCI and USB inventory,
  warnings and microbenchmarks (float32 matmul GFLOP/s, memory copy GB/s, median of 5
  after a warm-up; opt-in with `--bench`). Measured numbers vary run to run; identity
  must not.
- **No silent failures**: anything that blocks the fingerprint (no /proc/cpuinfo,
  unsupported architecture or OS) raises `DiscoveryError`; anything that only makes it
  less complete (nvidia-smi failing, no os-release, no physical core count) is a
  warning in the report.

`edgeforge device discover [--home DIR] [--bench]` prints the report as JSON.

## Consequences

- A kernel, OS or driver upgrade gives the machine a new fingerprint, so results from
  before and after are not pooled by mistake. The machine id stays, so the server can
  still show them as one device's history.
- macOS is not supported. Windows NPU discovery (PnP `ComputeAccelerator` devices) and
  per-vendor NPU details (HailoRT, Axelera, DeepX tools) are left for the NPU phase.
- Tests cover the parsers and Linux discovery on fake sysfs trees; the Windows path is
  exercised for real by the Windows CI job.

## Alternatives considered

- **Hash the full CPU flag list**: simpler, but unstable across microcode updates.
- **py-cpuinfo / GPUtil**: extra dependencies that still need the same per-platform
  fallbacks and do not cover NPUs.
- **Generate a new machine id when the file is unreadable**: hides the problem and
  silently forks the device's history.

## Revisit when

- The NPU phase needs vendor tools (HailoRT, Axelera Voyager, DeepX) to name cards and
  read firmware versions that PCI ids cannot give.
- A supported device turns out to change its fingerprint without a hardware, OS or
  driver change; the flag list or the fields hashed would then need narrowing.
