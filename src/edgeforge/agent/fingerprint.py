"""Device fingerprint and basic hardware discovery.

``discover()`` builds the :class:`~edgeforge.contracts.agent.DeviceFingerprint` that an
agent registers with, plus a :class:`Discovery` report that carries what the
fingerprint deliberately leaves out: the board name, the raw PCI and USB inventory and
every warning raised while collecting.

What goes into the fingerprint, and why:

* CPU flags are limited to :data:`INFERENCE_CPU_FLAGS`, the instruction sets that
  change inference speed. Full flag lists also carry security-mitigation bits that a
  microcode update can flip, which would give a machine a new identity for no
  measurable reason.
* Accelerators are GPUs (PCI class 0x03) and NPUs (processing accelerators, class
  0x12, and co-processors, class 0x0b40, which is how Hailo-8 enumerates). They are
  sorted by content so the hash does not depend on bus order.
* Runtimes are the installed versions of :data:`RUNTIME_DISTRIBUTIONS`. They are not
  part of the hash (see ``FingerprintBody.compute_fingerprint_id``).

Nothing here fails silently: a source that cannot be read either raises
:class:`DiscoveryError` (when the fingerprint cannot be built without it) or adds a
warning to the report (when a field is only less complete).

Linux and Windows are supported, matching the agent's targets (laptop, Raspberry Pi,
lab PCs). Other platforms raise :class:`DiscoveryError`.
"""

from __future__ import annotations

import importlib
import json
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Final, Literal

import psutil

from edgeforge.contracts.agent import (
    Accelerator,
    Cpu,
    DeviceFingerprint,
    FingerprintBody,
    OperatingSystem,
)

Architecture = Literal["x86_64", "aarch64", "armv7l"]
AcceleratorKind = Literal["gpu", "npu"]

MAX_LABEL: Final = 256
POINTER_BYTES_64: Final = 8
NVIDIA_VENDOR_ID: Final = 0x10DE
USB_ROOT_HUB_VENDOR_ID: Final = 0x1D6B  # Linux Foundation
PCI_CLASS_DISPLAY: Final = 0x03
PCI_CLASS_PROCESSING_ACCELERATOR: Final = 0x12
PCI_SUBCLASS_COPROCESSOR: Final = 0x0B40
COMMAND_TIMEOUT_S: Final = 20.0

INFERENCE_CPU_FLAGS: Final = frozenset(
    {
        # x86
        "sse4_1",
        "sse4_2",
        "avx",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512_bf16",
        "avx512_fp16",
        "avx_vnni",
        "amx_tile",
        "amx_int8",
        "amx_bf16",
        # 64-bit Arm
        "asimd",
        "asimdhp",
        "asimddp",
        "fphp",
        "i8mm",
        "bf16",
        "sve",
        "sve2",
        # 32-bit Arm
        "neon",
        "vfpv4",
    }
)
"""CPU flags kept in the fingerprint, named as Linux names them in /proc/cpuinfo."""

RUNTIME_DISTRIBUTIONS: Final = (
    "ai-edge-litert",
    "hailort",
    "onnxruntime",
    "onnxruntime-directml",
    "onnxruntime-gpu",
    "onnxruntime-openvino",
    "openvino",
    "tensorrt",
    "tflite-runtime",
    "torch",
)
"""Python distributions whose versions are reported as runtimes, when installed."""

PCI_VENDORS: Final = {
    NVIDIA_VENDOR_ID: "NVIDIA",
    0x1002: "AMD",
    0x8086: "Intel",
}
"""Vendor names used when no pci.ids database is installed."""

PCI_IDS_PATHS: Final = (
    Path("/usr/share/hwdata/pci.ids"),
    Path("/usr/share/misc/pci.ids"),
    Path("/usr/share/pci.ids"),
)

# ARM main-id register values (implementer 0x41 = Arm Ltd) for the cores found in
# Raspberry Pi boards and common Arm SoCs. Names follow util-linux lscpu.
ARM_CORES: Final = {
    0xB76: "ARM1176",
    0xC07: "Cortex-A7",
    0xC09: "Cortex-A9",
    0xC0F: "Cortex-A15",
    0xD03: "Cortex-A53",
    0xD04: "Cortex-A35",
    0xD05: "Cortex-A55",
    0xD07: "Cortex-A57",
    0xD08: "Cortex-A72",
    0xD09: "Cortex-A73",
    0xD0A: "Cortex-A75",
    0xD0B: "Cortex-A76",
    0xD0D: "Cortex-A77",
    0xD41: "Cortex-A78",
    0xD44: "Cortex-X1",
    0xD46: "Cortex-A510",
    0xD47: "Cortex-A710",
    0xD48: "Cortex-X2",
    0xD4D: "Cortex-A715",
    0xD4E: "Cortex-X3",
}
ARM_IMPLEMENTER: Final = 0x41

# Windows IsProcessorFeaturePresent ids (winnt.h), mapped to Linux flag names.
WINDOWS_X86_FEATURES: Final = {37: "sse4_1", 38: "sse4_2", 39: "avx", 40: "avx2", 41: "avx512f"}
WINDOWS_ARM64_FEATURES: Final = {
    43: "asimddp",
    46: "sve",
    47: "sve2",
    66: "i8mm",
    67: "fphp",
    68: "bf16",
}


class DiscoveryError(RuntimeError):
    """The fingerprint cannot be built on this machine."""


class CommandError(RuntimeError):
    """An external command was missing, failed or timed out."""


CommandRunner = Callable[[Sequence[str], float], str]
"""Runs ``argv`` with a timeout in seconds and returns stdout; raises CommandError."""


def run_command(argv: Sequence[str], timeout: float) -> str:
    """Default :data:`CommandRunner`: no shell, captured output, bounded time."""
    executable = shutil.which(argv[0])
    if executable is None:
        msg = f"{argv[0]} is not installed"
        raise CommandError(msg)
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv from this module, no shell
            [executable, *argv[1:]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"{argv[0]} did not finish within {timeout:g} s"
        raise CommandError(msg) from exc
    except OSError as exc:
        msg = f"{argv[0]} could not be started: {exc}"
        raise CommandError(msg) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()[-1:] or ["no error output"]
        msg = f"{argv[0]} exited with status {completed.returncode}: {detail[0]}"
        raise CommandError(msg)
    return completed.stdout


@dataclass(frozen=True)
class PciDevice:
    """One PCI function as sysfs reports it."""

    address: str
    class_code: int
    vendor_id: int
    device_id: int
    driver: str | None = None
    driver_version: str | None = None
    memory_bytes: int | None = None


@dataclass(frozen=True)
class UsbDevice:
    """One USB device as sysfs reports it."""

    vendor_id: int
    product_id: int
    manufacturer: str | None = None
    product: str | None = None


@dataclass(frozen=True)
class NvidiaGpu:
    """One row of ``nvidia-smi --query-gpu`` output."""

    bus_id: str
    vendor_id: int
    device_id: int
    name: str
    driver_version: str | None
    memory_bytes: int | None


@dataclass(frozen=True)
class WindowsAdapter:
    """One Win32_VideoController that sits on the PCI bus."""

    name: str
    vendor_id: int
    device_id: int
    vendor_name: str | None
    driver_version: str | None


@dataclass(frozen=True)
class Discovery:
    """The fingerprint plus everything discovery found but the fingerprint leaves out."""

    fingerprint: DeviceFingerprint
    board: str | None = None
    pci: tuple[PciDevice, ...] = ()
    usb: tuple[UsbDevice, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view, with ids as lower-case hex like lspci and lsusb print them."""
        return {
            "fingerprint": self.fingerprint.model_dump(mode="json"),
            "board": self.board,
            "pci": [
                {
                    **asdict(d),
                    "class_code": f"{d.class_code:06x}",
                    "vendor_id": f"{d.vendor_id:04x}",
                    "device_id": f"{d.device_id:04x}",
                }
                for d in self.pci
            ],
            "usb": [
                {
                    **asdict(d),
                    "vendor_id": f"{d.vendor_id:04x}",
                    "product_id": f"{d.product_id:04x}",
                }
                for d in self.usb
            ],
            "warnings": list(self.warnings),
        }


@dataclass
class _Warnings:
    items: list[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        self.items.append(message)


# --------------------------------------------------------------------------- parsers


def normalize_architecture(machine: str, pointer_bytes: int) -> Architecture:
    """Map ``platform.machine()`` to the contract's names.

    ``pointer_bytes`` is the running Python's pointer size. A 32-bit userland on a
    64-bit Arm kernel (common on Raspberry Pi OS) reports ``aarch64`` but can only run
    armv7l binaries, so it is reported as ``armv7l``.
    """
    name = machine.strip().lower()
    if name in {"x86_64", "amd64"}:
        if pointer_bytes != POINTER_BYTES_64:
            msg = "32-bit Python on an x86-64 machine is not supported; install 64-bit Python"
            raise DiscoveryError(msg)
        return "x86_64"
    if name in {"aarch64", "arm64", "armv8l"}:
        return "aarch64" if pointer_bytes == POINTER_BYTES_64 else "armv7l"
    if name == "armv7l":
        return "armv7l"
    msg = f"unsupported CPU architecture {machine!r} (supported: x86_64, aarch64, armv7l)"
    raise DiscoveryError(msg)


@dataclass(frozen=True)
class CpuInfo:
    """What /proc/cpuinfo says about the CPU."""

    model: str | None
    flags: frozenset[str]


def parse_cpuinfo(text: str) -> CpuInfo:
    """Parse Linux /proc/cpuinfo for x86 and Arm.

    x86 gives ``model name`` and ``flags``. Arm gives ``Features`` and, per core, the
    implementer and part number, which name the core (``model name`` on Arm is only
    the ISA, such as "ARMv7 Processor rev 3 (v7l)"). Heterogeneous Arm SoCs list each
    core type once, in order, joined with " + ".
    """
    model_names: list[str] = []
    flags: set[str] = set()
    arm_cores: list[str] = []
    implementer: int | None = None
    for raw in text.splitlines():
        key, sep, value = raw.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        value = value.strip()
        if key == "model name" and value:
            model_names.append(value)
        elif key in {"flags", "features"}:
            flags.update(value.lower().split())
        elif key == "cpu implementer":
            implementer = _parse_int(value)
        elif key == "cpu part":
            part = _parse_int(value)
            if part is not None:
                arm_cores.append(_arm_core_name(implementer, part))
    model: str | None
    if arm_cores:
        model = " + ".join(dict.fromkeys(arm_cores))
    elif model_names:
        model = model_names[0]
    else:
        model = None
    return CpuInfo(model=model, flags=frozenset(flags))


def _arm_core_name(implementer: int | None, part: int) -> str:
    if implementer == ARM_IMPLEMENTER and part in ARM_CORES:
        return ARM_CORES[part]
    who = "unknown" if implementer is None else f"0x{implementer:02x}"
    return f"Arm core (implementer {who}, part 0x{part:03x})"


def _parse_int(value: str) -> int | None:
    try:
        return int(value, 0)
    except ValueError:
        return None


def inference_flags(flags: Iterable[str]) -> tuple[str, ...]:
    """The subset of ``flags`` that goes into the fingerprint, sorted."""
    return tuple(sorted(INFERENCE_CPU_FLAGS.intersection(flags)))


def parse_os_release(text: str) -> dict[str, str]:
    """Parse an os-release file (shell-style KEY=value, optionally quoted)."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key.strip()] = value.replace('\\"', '"').replace("\\\\", "\\")
    return values


@dataclass(frozen=True)
class PciIds:
    """Vendor and device names from a pci.ids database."""

    vendors: Mapping[int, str]
    devices: Mapping[tuple[int, int], str]

    @classmethod
    def parse(cls, text: str) -> PciIds:
        """Parse the vendor/device part of pci.ids; the class list at the end is skipped."""
        vendors: dict[int, str] = {}
        devices: dict[tuple[int, int], str] = {}
        vendor: int | None = None
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            if line.startswith("C "):
                break  # Device classes follow; nothing more to read.
            if line.startswith("\t\t"):
                continue  # Subsystem entries.
            if line.startswith("\t"):
                if vendor is not None:
                    ident, name = _split_id_line(line[1:])
                    if ident is not None:
                        devices[(vendor, ident)] = name
                continue
            ident, name = _split_id_line(line)
            vendor = ident
            if ident is not None:
                vendors[ident] = name
        return cls(vendors=vendors, devices=devices)

    @classmethod
    def load(cls, paths: Iterable[Path] = PCI_IDS_PATHS) -> PciIds | None:
        """Load the first readable pci.ids, or None when none is installed."""
        for path in paths:
            text = _read_text(path, strip=False)
            if text is not None:
                return cls.parse(text)
        return None


def _split_id_line(line: str) -> tuple[int | None, str]:
    ident, _, name = line.partition("  ")
    try:
        return int(ident, 16), name.strip()
    except ValueError:
        return None, ""


def accelerator_kind(class_code: int) -> AcceleratorKind | None:
    """GPU for display controllers, NPU for processing accelerators and co-processors."""
    if class_code >> 16 == PCI_CLASS_DISPLAY:
        return "gpu"
    if (
        class_code >> 16 == PCI_CLASS_PROCESSING_ACCELERATOR
        or class_code >> 8 == PCI_SUBCLASS_COPROCESSOR
    ):
        return "npu"
    return None


def scan_pci(root: Path) -> tuple[PciDevice, ...]:
    """Read every PCI function under ``root`` (normally /sys/bus/pci/devices)."""
    if not root.is_dir():
        return ()
    found: list[PciDevice] = []
    for entry in sorted(root.iterdir()):
        class_code = _read_hex(entry / "class")
        vendor_id = _read_hex(entry / "vendor")
        device_id = _read_hex(entry / "device")
        if class_code is None or vendor_id is None or device_id is None:
            continue
        driver_link = entry / "driver"
        driver = driver_link.resolve().name if driver_link.exists() else None
        # Out-of-tree drivers (nvidia, hailo_pci) publish a module version; in-tree
        # drivers do not, and their version is the kernel's, already in the OS field.
        driver_version = (
            _read_text(driver_link / "module" / "version") if driver is not None else None
        )
        found.append(
            PciDevice(
                address=entry.name,
                class_code=class_code,
                vendor_id=vendor_id,
                device_id=device_id,
                driver=driver,
                driver_version=driver_version,
                memory_bytes=_read_positive_int(entry / "mem_info_vram_total"),  # amdgpu
            )
        )
    return tuple(found)


def scan_usb(root: Path) -> tuple[UsbDevice, ...]:
    """Read every USB device under ``root`` (normally /sys/bus/usb/devices).

    Interfaces (names containing ':') and root hubs (vendor 1d6b, Linux Foundation)
    are skipped.
    """
    if not root.is_dir():
        return ()
    found: list[UsbDevice] = []
    for entry in sorted(root.iterdir()):
        if ":" in entry.name:
            continue
        vendor_id = _read_hex(entry / "idVendor")
        product_id = _read_hex(entry / "idProduct")
        if vendor_id is None or product_id is None or vendor_id == USB_ROOT_HUB_VENDOR_ID:
            continue
        found.append(
            UsbDevice(
                vendor_id=vendor_id,
                product_id=product_id,
                manufacturer=_read_text(entry / "manufacturer"),
                product=_read_text(entry / "product"),
            )
        )
    return tuple(found)


NVIDIA_SMI_FIELDS: Final = ("pci.bus_id", "pci.device_id", "name", "driver_version", "memory.total")
NVIDIA_SMI_QUERY: Final = (
    "nvidia-smi",
    "--query-gpu=" + ",".join(NVIDIA_SMI_FIELDS),
    "--format=csv,noheader,nounits",
)


def parse_nvidia_smi(text: str) -> tuple[NvidiaGpu, ...]:
    """Parse :data:`NVIDIA_SMI_QUERY` output; memory.total is in MiB."""
    gpus: list[NvidiaGpu] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != len(NVIDIA_SMI_FIELDS):
            msg = f"unexpected nvidia-smi line: {raw!r}"
            raise ValueError(msg)
        bus_id, combined, name, driver, memory = parts
        combined_id = int(combined, 16)
        gpus.append(
            NvidiaGpu(
                bus_id=normalize_pci_address(bus_id),
                vendor_id=combined_id & 0xFFFF,
                device_id=combined_id >> 16,
                name=name,
                driver_version=None if _not_available(driver) else driver,
                memory_bytes=None if _not_available(memory) else int(memory) * 1024 * 1024,
            )
        )
    return tuple(gpus)


def _not_available(value: str) -> bool:
    return not value or value.startswith("[") or value.upper() == "N/A"


def normalize_pci_address(address: str) -> str:
    """``00000000:01:00.0`` (nvidia-smi) and ``0000:01:00.0`` (sysfs) to one form."""
    domain, sep, rest = address.strip().lower().rpartition(":")
    domain_part, _, bus = domain.rpartition(":")
    if not sep or not domain_part:
        msg = f"not a PCI address: {address!r}"
        raise ValueError(msg)
    return f"{int(domain_part, 16):04x}:{bus}:{rest}"


WINDOWS_VIDEO_QUERY: Final = (
    "powershell.exe",
    "-NoProfile",
    "-NonInteractive",
    "-Command",
    "Get-CimInstance -ClassName Win32_VideoController | "
    "Select-Object Name,AdapterCompatibility,DriverVersion,PNPDeviceID | "
    "ConvertTo-Json -Compress",
)

_PNP_PCI = re.compile(r"^PCI\\VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", re.IGNORECASE)


def parse_video_controllers(text: str) -> tuple[WindowsAdapter, ...]:
    """Parse :data:`WINDOWS_VIDEO_QUERY` output, keeping adapters on the PCI bus.

    Virtual and software adapters (Hyper-V, Microsoft Basic Display) have no PCI
    device id and are dropped.
    """
    if not text.strip():
        return ()
    data = json.loads(text)
    rows = data if isinstance(data, list) else [data]
    adapters: list[WindowsAdapter] = []
    for row in rows:
        if not isinstance(row, dict):
            msg = f"unexpected Win32_VideoController entry: {row!r}"
            raise TypeError(msg)
        match = _PNP_PCI.match(str(row.get("PNPDeviceID") or ""))
        name = str(row.get("Name") or "").strip()
        if match is None or not name:
            continue
        vendor_name = str(row.get("AdapterCompatibility") or "").strip() or None
        driver = str(row.get("DriverVersion") or "").strip() or None
        adapters.append(
            WindowsAdapter(
                name=name,
                vendor_id=int(match.group(1), 16),
                device_id=int(match.group(2), 16),
                vendor_name=vendor_name,
                driver_version=driver,
            )
        )
    return tuple(adapters)


# ------------------------------------------------------------------ accelerators


def linux_accelerators(
    pci: Iterable[PciDevice],
    *,
    pci_ids: PciIds | None,
    nvidia: Sequence[NvidiaGpu],
    warnings: _Warnings,
) -> tuple[Accelerator, ...]:
    """Accelerators from the PCI scan, with names and memory from nvidia-smi."""
    by_bus = {gpu.bus_id: gpu for gpu in nvidia}
    found: list[Accelerator] = []
    for device in pci:
        kind = accelerator_kind(device.class_code)
        if kind is None:
            continue
        vendor = _vendor_name(device.vendor_id, pci_ids)
        model = _device_name(device.vendor_id, device.device_id, pci_ids)
        driver_version = device.driver_version
        memory = device.memory_bytes
        smi = by_bus.get(normalize_pci_address(device.address))
        if smi is not None:
            model = smi.name
            driver_version = smi.driver_version or driver_version
            memory = smi.memory_bytes or memory
        elif device.vendor_id == NVIDIA_VENDOR_ID and device.driver == "nvidia":
            warnings.add(
                f"NVIDIA device {device.address} is not listed by nvidia-smi; "
                "its memory size is unknown"
            )
        found.append(
            Accelerator(
                kind=kind,
                vendor=_label(vendor),
                model=_label(model),
                driver_version=_label(driver_version) if driver_version else None,
                memory_bytes=memory,
            )
        )
    return _sorted_accelerators(found)


def windows_accelerators(
    adapters: Iterable[WindowsAdapter], *, nvidia: Sequence[NvidiaGpu]
) -> tuple[Accelerator, ...]:
    """GPUs from Win32_VideoController, with memory from nvidia-smi.

    Win32_VideoController.AdapterRAM is a 32-bit value capped at 4 GiB, so memory is
    only reported where nvidia-smi gives it. Identical cards are matched in order.
    """
    remaining = list(nvidia)
    found: list[Accelerator] = []
    for adapter in adapters:
        match = next(
            (
                g
                for g in remaining
                if (g.vendor_id, g.device_id) == (adapter.vendor_id, adapter.device_id)
            ),
            None,
        )
        memory = None
        driver_version = adapter.driver_version
        if match is not None:
            remaining.remove(match)
            memory = match.memory_bytes
            driver_version = match.driver_version or driver_version
        vendor = PCI_VENDORS.get(adapter.vendor_id) or adapter.vendor_name
        found.append(
            Accelerator(
                kind="gpu",
                vendor=_label(vendor or f"PCI vendor 0x{adapter.vendor_id:04x}"),
                model=_label(adapter.name),
                driver_version=_label(driver_version) if driver_version else None,
                memory_bytes=memory,
            )
        )
    return _sorted_accelerators(found)


def _sorted_accelerators(items: Iterable[Accelerator]) -> tuple[Accelerator, ...]:
    return tuple(
        sorted(
            items,
            key=lambda a: (a.kind, a.vendor, a.model, a.driver_version or "", a.memory_bytes or 0),
        )
    )


def _vendor_name(vendor_id: int, pci_ids: PciIds | None) -> str:
    if vendor_id in PCI_VENDORS:
        return PCI_VENDORS[vendor_id]
    if pci_ids is not None and vendor_id in pci_ids.vendors:
        return pci_ids.vendors[vendor_id]
    return f"PCI vendor 0x{vendor_id:04x}"


def _device_name(vendor_id: int, device_id: int, pci_ids: PciIds | None) -> str:
    if pci_ids is not None and (vendor_id, device_id) in pci_ids.devices:
        return pci_ids.devices[(vendor_id, device_id)]
    return f"PCI device 0x{vendor_id:04x}:0x{device_id:04x}"


# -------------------------------------------------------------------- collection


@dataclass(frozen=True)
class LinuxPaths:
    """Where Linux discovery reads from; tests point these at a fake tree."""

    proc: Path = Path("/proc")
    sys: Path = Path("/sys")
    os_release: tuple[Path, ...] = (Path("/etc/os-release"), Path("/usr/lib/os-release"))
    pci_ids: tuple[Path, ...] = PCI_IDS_PATHS


def discover(
    machine_id: uuid.UUID,
    *,
    run: CommandRunner = run_command,
    linux_paths: LinuxPaths | None = None,
    system: str | None = None,
) -> Discovery:
    """Discover this machine and build its fingerprint.

    ``system`` overrides ``sys.platform``; only tests should pass it.
    """
    warnings = _Warnings()
    current = sys.platform if system is None else system
    if current.startswith("linux"):
        return _discover_linux(machine_id, linux_paths or LinuxPaths(), run, warnings)
    if current == "win32":  # pragma: no cover - exercised by the Windows CI job
        return _discover_windows(machine_id, run, warnings)
    msg = f"device discovery does not support {current!r} yet (Linux and Windows only)"
    raise DiscoveryError(msg)


def _discover_linux(
    machine_id: uuid.UUID, paths: LinuxPaths, run: CommandRunner, warnings: _Warnings
) -> Discovery:
    cpuinfo_text = _read_text(paths.proc / "cpuinfo", strip=False)
    if cpuinfo_text is None:
        msg = f"cannot read {paths.proc / 'cpuinfo'}"
        raise DiscoveryError(msg)
    cpuinfo = parse_cpuinfo(cpuinfo_text)
    architecture = normalize_architecture(platform.machine(), struct.calcsize("P"))
    model = cpuinfo.model
    if model is None:
        model = platform.processor() or f"{architecture} CPU"
        warnings.add(f"/proc/cpuinfo names no CPU model; using {model!r}")

    os_release = _first_readable(paths.os_release)
    if os_release is None:
        warnings.add("no os-release file found; OS reported as 'Linux'")
        operating_system = OperatingSystem(
            name="Linux", version=_label(platform.release()), kernel=_label(platform.release())
        )
    else:
        operating_system = linux_operating_system(
            parse_os_release(os_release), platform.release(), warnings
        )

    # Device-tree strings end in NUL. Present on Raspberry Pi and other Arm boards.
    board_text = _read_text(paths.proc / "device-tree" / "model")
    board = _label(board_text.replace("\x00", "")) if board_text else ""
    pci = scan_pci(paths.sys / "bus" / "pci" / "devices")
    usb = scan_usb(paths.sys / "bus" / "usb" / "devices")
    nvidia = _nvidia(run, warnings) if any(d.vendor_id == NVIDIA_VENDOR_ID for d in pci) else ()
    accelerators = linux_accelerators(
        pci, pci_ids=PciIds.load(paths.pci_ids), nvidia=nvidia, warnings=warnings
    )
    body = FingerprintBody(
        machine_id=machine_id,
        hostname=_hostname(),
        os=operating_system,
        cpu=_cpu(model, architecture, inference_flags(cpuinfo.flags), warnings),
        ram_bytes=psutil.virtual_memory().total,
        accelerators=accelerators,
        runtimes=installed_runtimes(),
    )
    return Discovery(
        fingerprint=DeviceFingerprint.from_body(body),
        board=board or None,
        pci=pci,
        usb=usb,
        warnings=tuple(warnings.items),
    )


def linux_operating_system(
    release: Mapping[str, str], kernel: str, warnings: _Warnings
) -> OperatingSystem:
    """Name and version from os-release; the kernel release from uname."""
    name = release.get("NAME") or release.get("ID") or "Linux"
    version = release.get("VERSION_ID") or release.get("VERSION") or release.get("BUILD_ID")
    if not version:
        warnings.add(f"os-release for {name!r} has no VERSION_ID, VERSION or BUILD_ID")
        version = "unversioned"
    return OperatingSystem(
        name=_label(name), version=_label(version), kernel=_label(kernel) if kernel else None
    )


def _discover_windows(  # pragma: no cover - exercised by the Windows CI job
    machine_id: uuid.UUID, run: CommandRunner, warnings: _Warnings
) -> Discovery:
    architecture = normalize_architecture(platform.machine(), struct.calcsize("P"))
    model = _windows_cpu_name(warnings) or platform.processor() or f"{architecture} CPU"
    features = WINDOWS_X86_FEATURES if architecture == "x86_64" else WINDOWS_ARM64_FEATURES
    flags = _windows_cpu_flags(features)
    if architecture == "aarch64":
        flags = (*flags, "asimd")  # Windows on Arm requires Advanced SIMD.
    try:
        adapters = parse_video_controllers(run(WINDOWS_VIDEO_QUERY, COMMAND_TIMEOUT_S))
    except (CommandError, ValueError, TypeError) as exc:
        warnings.add(f"could not list display adapters: {exc}")
        adapters = ()
    nvidia = (
        _nvidia(run, warnings) if any(a.vendor_id == NVIDIA_VENDOR_ID for a in adapters) else ()
    )
    body = FingerprintBody(
        machine_id=machine_id,
        hostname=_hostname(),
        os=OperatingSystem(name="Windows", version=_label(platform.version())),
        cpu=_cpu(model, architecture, inference_flags(flags), warnings),
        ram_bytes=psutil.virtual_memory().total,
        accelerators=windows_accelerators(adapters, nvidia=nvidia),
        runtimes=installed_runtimes(),
    )
    return Discovery(fingerprint=DeviceFingerprint.from_body(body), warnings=tuple(warnings.items))


def _windows_cpu_name(warnings: _Warnings) -> str | None:  # pragma: no cover - Windows
    # Imported by name: the module exists only on Windows, and mypy checks on Linux.
    winreg = importlib.import_module("winreg")

    key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    except OSError as exc:
        warnings.add(f"cannot read the CPU name from the registry: {exc}")
        return None
    name = " ".join(str(value).split())
    return name or None


def _windows_cpu_flags(features: Mapping[int, str]) -> tuple[str, ...]:  # pragma: no cover
    # ctypes.windll exists only on Windows; looked up through the module object so
    # that mypy, which checks on Linux, accepts it.
    present = importlib.import_module("ctypes").windll.kernel32.IsProcessorFeaturePresent
    return tuple(name for ident, name in features.items() if present(ident))


def _nvidia(run: CommandRunner, warnings: _Warnings) -> tuple[NvidiaGpu, ...]:
    try:
        return parse_nvidia_smi(run(NVIDIA_SMI_QUERY, COMMAND_TIMEOUT_S))
    except (CommandError, ValueError) as exc:
        warnings.add(f"NVIDIA GPU found but nvidia-smi gave no details: {exc}")
        return ()


def _cpu(
    model: str, architecture: Architecture, flags: tuple[str, ...], warnings: _Warnings
) -> Cpu:
    logical = psutil.cpu_count(logical=True)
    if not logical:
        msg = "cannot count logical CPUs"
        raise DiscoveryError(msg)
    physical = psutil.cpu_count(logical=False)
    if not physical:
        warnings.add("physical core count unavailable; using the logical count")
        physical = logical
    return Cpu(
        model=_label(model),
        architecture=architecture,
        physical_cores=physical,
        logical_cores=logical,
        flags=flags,
    )


def installed_runtimes(
    distributions: Iterable[str] = RUNTIME_DISTRIBUTIONS,
) -> dict[str, str]:
    """Versions of the installed inference runtimes, by distribution name."""
    found: dict[str, str] = {}
    for name in distributions:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        if version:
            found[name] = _label(version)
    return found


def _hostname() -> str:
    name = socket.gethostname().strip() or platform.node().strip()
    if not name:
        msg = "the machine has no hostname"
        raise DiscoveryError(msg)
    return _label(name)


def _label(value: str) -> str:
    """Collapse whitespace and clip to the contract's label length."""
    return " ".join(value.split())[:MAX_LABEL]


def _first_readable(paths: Iterable[Path]) -> str | None:
    for path in paths:
        text = _read_text(path, strip=False)
        if text is not None:
            return text
    return None


def _read_text(path: Path, *, strip: bool = True) -> str | None:
    """File text, or None when it is missing or unreadable (optional sysfs attributes)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return text.strip() if strip else text


def _read_positive_int(path: Path) -> int | None:
    text = _read_text(path)
    if text is None or not text.isdigit():
        return None
    value = int(text)
    return value if value > 0 else None


def _read_hex(path: Path) -> int | None:
    text = _read_text(path)
    if not text:
        return None
    try:
        return int(text, 16)
    except ValueError:
        return None
